"""PIDG

    backbone (network/DSwin.py)                  -> global feature X_g, patch tokens,
                                                    stage-3 decision mask
    Attention-based Patch Selector (ABPS)        -> K selected patches
    Intra Graph Learning + Inter Graph Learning  -> local feature X_l
    Gated Graph Fusion (GGF)                     -> graph branch output
    Adaptive Feature Fusion (AFF)                -> F = alpha * X_g + beta * P X_l
    classifier                                   -> logits

    Ranking Loss (MarginRankingLoss on same-class / different-class pairs of the
    fused features) is added to the cross-entropy during training.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from network.DSwin import AdaSwinTransformer, SwinTransformer_Teacher

from network.GraphBranch import IntraInterGraphBranch
from modules.cbam import AttentionBasedPatchSelector


def pdist(vectors):
    """
    vectors: (batch, 2048)
    distance: EuclideanDistance
    The more similar two images are, the higher the similarity is and the smaller the distance is
    """
    distance_matrix = -2 * vectors.mm(torch.t(vectors)) + vectors.pow(2).sum(dim=1).view(1, -1) + vectors.pow(2).sum(
        dim=1).view(-1, 1)
    return distance_matrix


def create_backbone(cfg: dict, only_teacher_model: bool = False):

    embed_dim = 128
    depth = [2, 2, 18, 2]
    num_heads = [4, 8, 16, 32]
    pruning_loc = cfg["pruning_loc"]
    keep_rate = cfg["keep_rate"]
    pretrained_path = cfg['pretrain_path']


    if only_teacher_model:
        teacher_model = SwinTransformer_Teacher(
            img_size=cfg["image_size"], num_classes=0, window_size=cfg["window_size"],
            embed_dim=embed_dim, depths=depth, num_heads=num_heads,
        )
        checkpoint = torch.load(pretrained_path, map_location="cpu")["model"]
        teacher_model.load_state_dict(checkpoint, strict=False)
        return teacher_model
    else:

        model = AdaSwinTransformer(
            img_size=cfg["image_size"], num_classes=0, window_size=cfg["window_size"],
            embed_dim=embed_dim, depths=depth, num_heads=num_heads,
            keep_rate=keep_rate, pruning_loc=pruning_loc
        )
        global_feature_dim = model.num_features
        if cfg["load_pretrained"]:
            checkpoint = torch.load(pretrained_path, map_location="cpu")["model"]
            model.load_state_dict(checkpoint, strict=False)
        num_patches = model.layers[-1].input_resolution[0] * model.layers[-1].input_resolution[1]  # type: ignore
        return model, pruning_loc, global_feature_dim


class AdaptiveFeatureFusion(nn.Module):
    """AFF: adaptive fusion of the global and local features.

        [X_g ; P X_l] -> Linear(2D -> 128) -> ReLU -> Linear(128 -> 2) -> Sigmoid -> alpha, beta
        F = alpha * X_g + beta * P X_l

    The two weights are independent sigmoids (they do not sum to 1), so the module can
    down-weight either branch for a given image.
    """

    def __init__(self, input_dim):
        super(AdaptiveFeatureFusion, self).__init__()
        self.input_dim = input_dim
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Sigmoid()
        )

    def forward(self, global_features, local_features):
        combined_feats = torch.cat([global_features, local_features], dim=1)
        weights = self.fc(combined_feats)
        alpha, beta = weights[:, 0].unsqueeze(1), weights[:, 1].unsqueeze(1)
        return alpha, beta


class PIDG(nn.Module):

    def __init__(self, model_cfg, local_cfg, backbone_only=False, no_aff=False, no_rank_loss=False):
        super(PIDG, self).__init__()

        self.backbone_only = backbone_only
        self.no_aff = no_aff
        self.no_rank_loss = no_rank_loss

        self.keep_rate = model_cfg["keep_rate"]

        self.has_cls_token = False

        self.backbone, self.pruning_loc, global_feature_dim = create_backbone(cfg={
                **model_cfg,
            })  # type: ignore

        GNN_channels = 1024
        self.feature_stage = 4
        # local branch:
        #   Attention-based Patch Selector (ABPS: CBAM + stage-3 decision mask, top-K)
        #                 -> Intra Graph Learning (per image) + Inter Graph Learning (cross image,
        #                    top-k neighbours, --inter_topk, default 4)
        #                 -> Gated Graph Fusion (GGF).  Fusion with the global feature is AFF.
        #
        # Module ablation switches (defaults = full model; disabled modules are not built):
        #   selector          'abps'    CBAM + decision mask, top-K (default)
        #                     'all'     w/o ABPS: all N stage-4 tokens, raw (no CBAM), K = N (49 at 224)
        #                     'raster'  CBAM-weighted, first K patches in raster order (w/o top-K)
        #   graph_paths / graph_fusion  see IntraInterGraphBranch
        #   backbone_only   no ABPS / graph / AFF modules built (global branch only)
        #   no_aff          F = X_g + P X_l (no alpha/beta module built)
        self.selector = local_cfg.get("selector", "abps")
        if self.selector not in ("abps", "all", "raster"):
            raise ValueError(f"unknown selector {self.selector!r}")
        self.abps = None
        self.graph_branch = None
        if not backbone_only:
            if self.selector == "all":
                num_nodes = (model_cfg["image_size"] // 32) ** 2  # stage-4 grid, 7x7 = 49 at 224
            else:
                num_nodes = local_cfg.get("top_patches", 32)
                self.abps = AttentionBasedPatchSelector(
                    GNN_channels,
                    top_k=local_cfg.get("top_patches", 32),
                    reduction_ratio=local_cfg.get("cbam_reduction", 16),
                    kernel_size=local_cfg.get("cbam_kernel", 3),
                    use_mask=local_cfg.get("decision_mask", True),
                    first_k=self.selector == "raster",
                )
            self.graph_branch = IntraInterGraphBranch(
                GNN_channels, depth=local_cfg["depth"],
                intra_depth=local_cfg.get("intra_depth"),  # None -> local_cfg["depth"]
                inter_depth=local_cfg.get("inter_depth"),  # None -> local_cfg["depth"]
                intra_adj=local_cfg.get("intra_adj", "gcn"),
                drop_rate=model_cfg.get("drop_rate", 0.2),
                num_nodes=num_nodes,
                topk=local_cfg.get("inter_topk", 4),  # cross-image neighbours per node
                graph_paths=local_cfg.get("graph_paths", "both"),
                graph_fusion=local_cfg.get("graph_fusion", "gated"),
            )
        # filled on every forward for the analysis scripts; all detached
        self.last_selection = None      # dict(topk_indices (B,K), patch_scores (B,N), patch_mask (B,N) or None)
        self.last_attention = None      # backbone aggregated attention (B,N,1)
        self.last_decision_mask = None  # stage-3 decision mask (B,L,1)
        # AFF: global/local feature fusion; P = local_proj_layer is needed for both AFF and plain addition
        self.local_proj_layer = None
        self.aff = None
        if not backbone_only:
            self.local_proj_layer = nn.Linear(GNN_channels, global_feature_dim)
            if not no_aff:
                self.aff = AdaptiveFeatureFusion(2 * global_feature_dim)

        ### classifier
        self.classifier = nn.Linear(global_feature_dim, model_cfg["num_classes"])

        self.softmax_layer = nn.LogSoftmax(dim=1)

    def get_param_groups(self):
        param_groups = [[], []]  # backbone, otherwise
        for name, param in super().named_parameters():
            if name.startswith("backbone") and "score_predictor" not in name:
                param_groups[0].append(param)
            else:
                param_groups[1].append(param)
        return param_groups

    def fuse_feature(self, global_feature, local_feature=None, use_aff=True):
        """Adaptive Feature Fusion of the global and the local feature.

        global_feature: produced by the backbone
        local_feature:  produced by the graph branch (X_l)
        use_aff=False : plain addition F = X_g + P X_l (the --no_aff ablation)
        """
        feature = global_feature
        if local_feature is not None:
            local_feature = self.local_proj_layer(local_feature)
            if use_aff:
                alpha, beta = self.aff(global_feature, local_feature)
                feature = alpha * global_feature + beta * local_feature
            else:
                feature = global_feature + local_feature

        return feature

    def forward(self, images, targets=None, flag=None):
        ### global features
        # global_features:B,C global_patch_features:B,N,C
        global_features, global_patch_features, global_attentions, decision_mask, decision_mask_list, feature_list = self.backbone.forward_features(
            images)

        self.last_attention = global_attentions.detach() if global_attentions is not None else None
        self.last_decision_mask = decision_mask.detach() if decision_mask is not None else None

        local_features = None
        if not self.backbone_only:
            stage_tokens = feature_list[self.feature_stage-1]  # B,N,C
            if self.abps is None:  # selector 'all': every raw stage-4 token is a node
                selected = stage_tokens
                self.last_selection = None
            else:
                # ABPS (B,N,C) -> (B,K,C): CBAM with the stage-3 decision mask in the spatial gate, then top-K
                selected, topk_indices, patch_scores, patch_mask = self.abps(stage_tokens, decision_mask)
                self.last_selection = {
                    "topk_indices": topk_indices.detach(),
                    "patch_scores": patch_scores.detach(),
                    "patch_mask": patch_mask.detach() if patch_mask is not None else None,
                }
            local_features = self.graph_branch(selected)  # B,C

        features = self.fuse_feature(global_feature=global_features, local_feature=local_features,
                                     use_aff=not self.no_aff)
        logits = self.classifier(features)

        ### global feature interaction
        if self.training and not self.no_rank_loss:
            with torch.no_grad():

                intra_pairs, inter_pairs, intra_labels, inter_labels = self.get_pairs(global_features, targets)

            features1_self = torch.cat([features[intra_pairs[:, 0]], features[inter_pairs[:, 0]]], dim=0)
            features2_other = torch.cat([features[intra_pairs[:, 1]], features[inter_pairs[:, 1]]], dim=0)

            # obtain classification probability
            logit1_self = self.classifier(features1_self)
            logit2_other = self.classifier(features2_other)

            labels1 = torch.cat([intra_labels[:, 0], inter_labels[:, 0]], dim=0)  # ori samples and ori samples
            labels2 = torch.cat([intra_labels[:, 1], inter_labels[:, 1]], dim=0)  # intra and inter samples
            self_logits = logit1_self
            other_logits = logit2_other

            # prepare margin rank loss calculation
            self_scores = self.softmax_layer(self_logits)
            self_scores = self_scores[
                torch.arange(self_scores.shape[0]), labels1.to(torch.long)]

            other_scores = self.softmax_layer(other_logits)
            other_scores = other_scores[
                torch.arange(other_scores.shape[0]), labels2.to(torch.long)]

            return logits, self_scores, other_scores, global_features, decision_mask_list
        else:
            # without feature interaction
            if self.training and self.no_rank_loss:
                return logits, global_features, decision_mask_list
            else:
                return logits

    def get_pairs(self, embeddings, labels):
        """
        embeddings: B,C
        labels: B,1

        Returns the index pairs and labels of the closest same-class pair (intra) and
        the closest different-class pair (inter) of every sample: the Ranking Loss
        pushes the fused feature towards the former and away from the latter.
        """
        distance_matrix = pdist(embeddings)  # similarity between the images of a batch

        labels = labels.unsqueeze(dim=1)
        batch_size = embeddings.shape[0]
        lb_eqs = (labels == torch.t(labels))

        dist_same = distance_matrix.clone()
        lb_eqs = lb_eqs.fill_diagonal_(fill_value=False,
                                       wrap=False)  # same class True, different class False, self False
        dist_same[lb_eqs == False] = float(
            "inf")  # only same-class pairs keep a finite distance
        intra_idxs = torch.argmin(dist_same, dim=1)  # intra: closest image of the same class

        dist_diff = distance_matrix.clone()
        lb_eqs = lb_eqs.fill_diagonal_(fill_value=True,
                                       wrap=False)  # same class True, self True
        dist_diff[lb_eqs == True] = float(
            "inf")  # only different-class pairs keep a finite distance
        inter_idxs = torch.argmin(dist_diff, dim=1)  # inter: closest image of another class

        intra_labels = torch.cat([labels[:], labels[intra_idxs]], dim=1)
        inter_labels = torch.cat([labels[:], labels[inter_idxs]], dim=1)
        intra_pairs = torch.cat(
            [torch.arange(0, batch_size).unsqueeze(dim=1).to(embeddings.device), intra_idxs.unsqueeze(dim=1)], dim=1)
        inter_pairs = torch.cat(
            [torch.arange(0, batch_size).unsqueeze(dim=1).to(embeddings.device), inter_idxs.unsqueeze(dim=1)], dim=1)

        # pairs: original sample index - corresponding similar sample index
        return intra_pairs, inter_pairs, intra_labels, inter_labels
