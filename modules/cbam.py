"""
Attention-based Patch Selector (ABPS).

CBAM (Woo et al., ECCV 2018) on the stage-4 token map, with the backbone's
stage-3 pruning decision injected into the spatial gate, followed by top-K
patch selection.

Design notes
  * SpatialGate multiplies the decision mask *after* the sigmoid, so a pruned
    position gets weight 0.
  * No BatchNorm in the spatial conv: training batches are 2 classes x 10 images,
    BN statistics on a (B,1,7,7) map would be class-correlated.
  * No 1x1 channel-reduction conv at the end; the output keeps C channels.

Shapes
  input  patches       (B, N, C)   N = H*W stage-4 tokens (49 for 224 input)
  input  decision_mask (B, L, 1)   L = stage-3 tokens (196 for 224 input), or (B, L)
  output selected      (B, K, C)   K = top_k
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=('avg', 'max')):
        super().__init__()
        self.pool_types = tuple(pool_types)
        self.mlp = nn.Sequential(
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(gate_channels // reduction_ratio, gate_channels),
        )

    def forward(self, x):  # x: (B, C, H, W)
        att = None
        for pool_type in self.pool_types:
            if pool_type == 'avg':
                pooled = F.adaptive_avg_pool2d(x, 1).flatten(1)
            elif pool_type == 'max':
                pooled = F.adaptive_max_pool2d(x, 1).flatten(1)
            else:
                raise ValueError(f"unknown pool type {pool_type}")
            raw = self.mlp(pooled)
            att = raw if att is None else att + raw
        scale = torch.sigmoid(att)[:, :, None, None]
        return x * scale


class SpatialGate(nn.Module):
    """[mean_c(x); max_c(x)] -> conv(2->1) -> sigmoid -> (x) decision_mask."""

    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x, decision_mask=None):  # x: (B, C, H, W); mask: (B, H*W) or (B,1,H,W) or None
        B, C, H, W = x.shape
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_att = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))  # (B,1,H,W)
        if decision_mask is not None:
            if decision_mask.dim() == 2:
                decision_mask = decision_mask.view(B, 1, H, W)
            spatial_att = spatial_att * decision_mask.to(spatial_att.dtype)
        return x * spatial_att, spatial_att


class PatchCBAM(nn.Module):
    """CBAM on a token sequence.  (B,N,C) -> weighted (B,N,C), scores (B,N)."""

    def __init__(self, channels, reduction_ratio=16, kernel_size=3, pool_types=('avg', 'max')):
        super().__init__()
        self.channel_gate = ChannelGate(channels, reduction_ratio, pool_types)
        self.spatial_gate = SpatialGate(kernel_size)

    def forward(self, patches, decision_mask=None):
        B, N, C = patches.shape
        H = W = int(math.sqrt(N))
        assert H * W == N, f"patch number {N} must be a perfect square"
        x = patches.transpose(1, 2).reshape(B, C, H, W)
        x = self.channel_gate(x)
        x, spatial_att = self.spatial_gate(x, decision_mask)
        weighted = x.reshape(B, C, N).transpose(1, 2)  # (B, N, C)
        scores = spatial_att.reshape(B, N)
        return weighted, scores


class AttentionBasedPatchSelector(nn.Module):
    """ABPS (was ``PatchImportanceSelector``): stage-4 tokens -> PatchCBAM(+decision mask) -> top-K.

    Returns
        selected     (B, K, C)  CBAM-weighted features of the K highest-scoring patches
        topk_indices (B, K)     indices into the N input patches (descending score)
        scores       (B, N)     spatial-gate score (after masking) of every patch
        patch_mask   (B, N)     decision mask resampled to the patch grid, or None
    Gradient reaches the CBAM through the multiplicative weighting of the
    selected patches; the index selection itself is not differentiable.
    """

    def __init__(self, channels, top_k=32, reduction_ratio=16, kernel_size=3,
                 use_mask=True, first_k=False):
        super().__init__()
        self.top_k = top_k
        self.use_mask = use_mask  # --no_decision_mask: CBAM without the stage-3 decision mask
        self.first_k = first_k    # --selector raster: take the first K patches in raster order
        self.cbam = PatchCBAM(channels, reduction_ratio, kernel_size)

    @staticmethod
    def adapt_decision_mask(decision_mask, B, H, W):
        """(B,L,1) / (B,L) / (B,Cm,h,w) stage-3 mask -> (B, H*W) in [0,1] on the stage-4 grid.

        Bilinear resampling from 14x14 to 7x7 (align_corners=False) is exactly
        a 2x2 block average, so values are in {0, .25, .5, .75, 1}.
        """
        if decision_mask.dim() == 2:
            decision_mask = decision_mask.unsqueeze(-1)
        if decision_mask.dim() == 3:
            L, Cm = decision_mask.shape[1], decision_mask.shape[2]
            h = w = int(math.sqrt(L))
            assert h * w == L, f"mask length {L} must be a perfect square"
            m = decision_mask.permute(0, 2, 1).reshape(B, Cm, h, w)
        elif decision_mask.dim() == 4:
            m = decision_mask
        else:
            raise ValueError(f"Unsupported decision_mask dim: {decision_mask.dim()}")
        m = m.float()
        if m.shape[-2:] != (H, W):
            m = F.interpolate(m, size=(H, W), mode='bilinear', align_corners=False)
        return m.mean(dim=1).reshape(B, H * W)

    def forward(self, patches, decision_mask=None):
        B, N, C = patches.shape
        H = W = int(math.sqrt(N))
        assert H * W == N, f"patch number {N} must be a perfect square"

        patch_mask = None
        if self.use_mask and decision_mask is not None:
            patch_mask = self.adapt_decision_mask(decision_mask, B, H, W).to(patches.device)

        weighted, scores = self.cbam(patches, patch_mask)

        K = min(self.top_k, N)
        if self.first_k:
            topk_indices = torch.arange(K, device=patches.device).unsqueeze(0).expand(B, K)
        else:
            topk_indices = torch.topk(scores, k=K, dim=1)[1]
        selected = torch.gather(weighted, dim=1, index=topk_indices.unsqueeze(-1).expand(B, K, C))
        return selected, topk_indices, scores, patch_mask
