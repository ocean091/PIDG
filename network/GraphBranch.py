"""Local graph branch built on the K patches chosen by ABPS.

Pipeline
    selected patches (B, K, C) from the Attention-based Patch Selector (ABPS, modules/cbam.py)
      -> IntraInterGraphBranch
           shared downsample C -> 256
           IntraGraphLearning : B graphs (one per image) of K nodes, fully connected
           InterGraphLearning : K graphs (one per patch slot) of B nodes, cosine top-k across images
                                (k = --inter_topk, default 4)
           GatedGraphFusion (GGF): mean over K per branch, MLP + softmax gate -> (B, C)

Building blocks
    IntraGraphConv / IntraGraphBlock    fully-connected conv, attn / uniform / cos edge weights
    SharedEdgeGCNBlock                  GCNConv pair on a fully-connected K-node graph with
                                        one set of learnable static edge weights (--intra_adj gcn)
    InterGraphConv / InterGraphBlock    cross-image top-k conv
"""
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


# =========================================================================== #
#  Inter-image graph convolution
# =========================================================================== #

class InterGraphConv(nn.Module):
    """Cross-image graph conv for Inter Graph Learning.

    Input (B, N, C) is read as N graphs of B nodes: node b of graph n is token n of image b.
    Each node aggregates its top-k most similar nodes (self excluded) with softmax
    weights, concatenates the k weighted neighbours and maps them back with Linear+LN+GELU.
    """

    def __init__(self, feature_dim, topk):
        super().__init__()
        self.topk = topk
        self.nn = nn.Sequential(
            nn.Linear(feature_dim * self.topk, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU()
        )

    def forward(self, x):  # x: (B, N, C)
        B, N, C = x.shape
        x = x.permute(1, 0, 2)  # (N, B, C)

        # similarity = dot product of the un-normalised features, i.e. a cosine
        # similarity up to the two norms of the pair
        cos_sim = x.bmm(x.permute(0, 2, 1).contiguous())  # (N, B, B)

        topk_weight, topk_index = torch.topk(cos_sim, k=self.topk + 1, dim=-1)
        topk_weight = topk_weight[:, :, 1:]  # (N, B, k), drop the self-loop
        topk_index = topk_index[:, :, 1:].to(torch.long)  # (N, B, k)

        graph_indices = torch.arange(N, device=topk_index.device).view(-1, 1, 1)  # (N, 1, 1)
        neighbours = x[graph_indices, topk_index, :]  # (N, B, k, C)

        topk_weight = F.softmax(topk_weight, dim=2)  # (N, B, k)
        x = topk_weight.unsqueeze(-1) * neighbours  # (N, B, k, C)
        x = self.nn(x.reshape(N, B, -1))  # (N, B, C)
        return x.permute(1, 0, 2)  # (B, N, C)


class InterGraphBlock(nn.Module):
    """fc1 -> InterGraphConv -> fc2."""

    def __init__(self, in_channels, topk=4):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(in_channels, in_channels))
        self.graph_conv = InterGraphConv(feature_dim=in_channels, topk=topk)
        self.fc2 = nn.Sequential(nn.Linear(in_channels, in_channels))

    def forward(self, x):
        return self.fc2(self.graph_conv(self.fc1(x)))


# =========================================================================== #
#  Intra-image graph convolution
# =========================================================================== #

class IntraGraphConv(nn.Module):
    """Fully-connected graph convolution on (G, M, C): G graphs with M nodes each.

    Every node receives a weighted sum of all *other* nodes (self-loop excluded, as in
    InterGraphConv) and is updated with the same Linear+LN+GELU head, plus a residual
    so nodes stay distinct under 'uniform' weights.

        out = x + GELU(LN(Linear(A @ x)))

    Edge weights A (``adj``)
        'attn'    learned single-head scaled dot-product attention on the all-ones
                  adjacency; lets the edge between any two patches be learned
        'uniform' constant 1/(M-1)  (normalised all-ones adjacency)
        'cos'     softmax over cosine similarity (same rule as InterGraphConv with
                  top-k = all neighbours; kept as a control)
    """

    def __init__(self, feature_dim, adj='attn'):
        super().__init__()
        assert adj in ('attn', 'uniform', 'cos'), adj
        self.adj = adj
        if adj == 'attn':
            self.q = nn.Linear(feature_dim, feature_dim, bias=False)
            self.k = nn.Linear(feature_dim, feature_dim, bias=False)
        self.nn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU()
        )
        self.last_adj = None  # (G, M, M) edge weights of the last forward, for analysis

    def forward(self, x):  # x: (G, M, C)
        G, M, C = x.shape
        if M == 1:
            return x + self.nn(x)
        eye = torch.eye(M, dtype=torch.bool, device=x.device).unsqueeze(0)  # (1, M, M)
        if self.adj == 'uniform':
            A = torch.full((1, M, M), 1.0 / (M - 1), dtype=x.dtype, device=x.device)
            A = A.masked_fill(eye, 0.0).expand(G, M, M)
        else:
            if self.adj == 'attn':
                logits = self.q(x) @ self.k(x).transpose(1, 2) / math.sqrt(C)  # (G, M, M)
            else:  # cos
                xn = F.normalize(x, dim=-1)
                logits = xn @ xn.transpose(1, 2)
            logits = logits.masked_fill(eye, float('-inf'))
            A = F.softmax(logits, dim=-1)
        self.last_adj = A.detach()
        return x + self.nn(A @ x)


class IntraGraphBlock(nn.Module):
    """fc1 -> IntraGraphConv -> fc2 (same sandwich as InterGraphBlock)."""

    def __init__(self, in_channels, adj='attn'):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(in_channels, in_channels))
        self.graph_conv = IntraGraphConv(feature_dim=in_channels, adj=adj)
        self.fc2 = nn.Sequential(nn.Linear(in_channels, in_channels))

    def forward(self, x):
        return self.fc2(self.graph_conv(self.fc1(x)))


class SharedEdgeGCNBlock(nn.Module):
    """GCN block on B fully-connected graphs of K nodes (``--intra_adj gcn``).

    Layers: GCNConv -> LN -> GELU -> GCNConv -> LN -> + shortcut -> GELU,
    hidden = (in+out)//2.  Both convs use the same learnable edge weights sigmoid(w),
    one set of K(K-1) weights shared by every image.

    Batch graph (PyG batching): image b owns nodes b*K .. b*K+K-1 and the K(K-1)
    directed edges i -> j (i != j) among them, offset by + b*K; there are no
    cross-image edges.  The edge_index is built for the actual B on every forward,
    so any batch size works without padding.
    """

    def __init__(self, num_nodes, in_channels, out_channels):
        super().__init__()
        hidden_channels = (in_channels + out_channels) // 2
        self.num_nodes = num_nodes
        # complete directed graph of one image, edge i -> j for all i != j
        src = [i for i in range(num_nodes) for j in range(num_nodes) if i != j]
        dst = [j for i in range(num_nodes) for j in range(num_nodes) if i != j]
        self.register_buffer("edge_index", torch.tensor([src, dst], dtype=torch.long), persistent=False)  # (2, K(K-1))
        self.edge_weight = nn.Parameter(torch.ones(len(src), dtype=torch.float32))
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels, eps=1e-6)
        self.act1 = nn.GELU()
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels, eps=1e-6)
        self.act2 = nn.GELU()
        if in_channels != out_channels:
            self.downsample = nn.Sequential(nn.Linear(in_channels, out_channels, bias=False),
                                            nn.LayerNorm(out_channels, eps=1e-6))
        else:
            self.downsample = nn.Identity()

    def batch_graph(self, B):
        """edge_index (2, B*K(K-1)) and edge_weight (B*K(K-1),) of B disjoint complete graphs."""
        offset = torch.arange(B, device=self.edge_index.device) * self.num_nodes             # (B,)
        edge_index = (self.edge_index.unsqueeze(1) + offset.view(1, B, 1)).reshape(2, -1)   # image-major
        edge_weight = self.edge_weight.sigmoid().repeat(B)
        return edge_index, edge_weight

    def forward(self, x):  # x: (B, K, C)
        B, K, C = x.shape
        assert K == self.num_nodes, f"expected {self.num_nodes} nodes, got {K}"
        edge_index, edge_weight = self.batch_graph(B)
        x = x.reshape(B * K, C)
        shortcut = x
        x = self.act1(self.norm1(self.conv1(x, edge_index, edge_weight)))
        x = self.norm2(self.conv2(x, edge_index, edge_weight))
        x = x + self.downsample(shortcut)
        x = self.act2(x)
        return x.view(B, K, -1)


# =========================================================================== #
#  Intra / Inter Graph Learning and their fusion
# =========================================================================== #

class IntraGraphLearning(nn.Module):
    """Intra Graph Learning: one fully-connected graph per image (B graphs of K nodes).

    (B, K, hidden) -> blocks x depth -> up Linear(hidden->C)+LN -> (B, K, C)
    adj in {'attn', 'uniform', 'cos'}: IntraGraphBlock; adj == 'gcn': SharedEdgeGCNBlock.
    """

    def __init__(self, in_channels, hidden=256, depth=1, adj='attn', num_nodes=None):
        super().__init__()
        if adj == 'gcn':
            assert num_nodes is not None, "intra_adj='gcn' needs num_nodes (= top_patches K)"
            self.blocks = nn.ModuleList([SharedEdgeGCNBlock(num_nodes, hidden, hidden) for _ in range(depth)])
        else:
            self.blocks = nn.ModuleList([IntraGraphBlock(hidden, adj=adj) for _ in range(depth)])
        self.up = nn.Sequential(nn.Linear(hidden, in_channels, bias=False), nn.LayerNorm(in_channels))

    def forward(self, h):  # h: (B, K, hidden)
        for block in self.blocks:
            h = block(h)
        return self.up(h)


class InterGraphLearning(nn.Module):
    """Inter Graph Learning: a cross-image graph per patch slot (K graphs of B nodes).

    (B, K, hidden) -> [zero-pad batch to topk+1] -> InterGraphBlock x depth -> [unpad]
                   -> up Linear(hidden->C)+LN -> (B, K, C)

    The padding keeps topk + 1 <= B, so that dropping the self-loop still leaves k
    neighbours per node.  Note that after ABPS node k of different images is each
    image's k-th highest-scoring patch, not the same spatial position.
    """

    def __init__(self, in_channels, hidden=256, depth=1, topk=4):
        super().__init__()
        self.batch_size_padding = topk + 1
        self.blocks = nn.ModuleList([InterGraphBlock(hidden, topk=topk) for _ in range(depth)])
        self.up = nn.Sequential(nn.Linear(hidden, in_channels, bias=False), nn.LayerNorm(in_channels))

    def forward(self, h):  # h: (B, K, hidden)
        B = h.shape[0]
        padding = B < self.batch_size_padding
        if padding:
            pad = torch.zeros((self.batch_size_padding - B, *h.shape[1:]), dtype=h.dtype, device=h.device)
            h = torch.cat([h, pad], dim=0)
        for block in self.blocks:
            h = block(h)
        if padding:
            h = h[:B]
        return self.up(h)


class GatedGraphFusion(nn.Module):
    """Gated Graph Fusion (GGF): fuse the Intra and Inter Graph Learning outputs.

    Mean-pool each (B, K, C) branch over K, then an MLP + Softmax gate on the
    concatenation gives two weights [intra, inter]:  2C -> 128 -> ReLU -> 2 -> Softmax.
    Returns the weighted sum (B, C) and the weights (B, 2).
    """

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * channels, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Softmax(dim=1),
        )

    def forward(self, intra, inter):
        avg_intra = intra.mean(dim=1)  # (B, C)
        avg_inter = inter.mean(dim=1)  # (B, C)
        weights = self.gate(torch.cat([avg_intra, avg_inter], dim=1))
        fused = weights[:, :1] * avg_intra + weights[:, 1:] * avg_inter
        return fused, weights


class IntraInterGraphBranch(nn.Module):
    """Local branch: Intra + Inter Graph Learning on the K patches chosen by ABPS.

        x (B, K, C)
          -> downsample Linear(C->256)+LN, shared by both paths     -> h (B, K, 256)
          -> intra: IntraGraphLearning(h)                            -> (B, K, C)
          -> inter: InterGraphLearning(h)                            -> (B, K, C)
          -> Dropout on each, GatedGraphFusion                       -> (B, C), gate (B, 2)
          -> LN -> + mean_K(x) shortcut                              -> (B, C)

    Module ablation switches (defaults = full model; disabled modules are not built, so
    Params/FLOPs shrink accordingly)
        graph_paths  'both'   intra + inter (default)
                     'intra'  w/o Inter Graph Learning: z = mean_K(Dropout(H_intra))
                     'inter'  w/o Intra Graph Learning: z = mean_K(Dropout(H_inter))
                     'none'   w/o both graphs: returns mean_K(x) only (no downsample / LN either)
        graph_fusion 'gated'  GGF (default, only meaningful for 'both')
                     'mean'   w/o GGF: z = 0.5 * mean_K(H_intra) + 0.5 * mean_K(H_inter), parameter-free
    With a single path there is nothing to fuse, so no fusion module is built either way.
    """

    def __init__(self, in_channels, depth=1, intra_adj='gcn', drop_rate=0.2, hidden=256, topk=4,
                 num_nodes=None, intra_depth=None, inter_depth=None,
                 graph_paths='both', graph_fusion='gated'):
        super().__init__()
        if graph_paths not in ('both', 'intra', 'inter', 'none'):
            raise ValueError(f"unknown graph_paths {graph_paths!r}")
        if graph_fusion not in ('gated', 'mean'):
            raise ValueError(f"unknown graph_fusion {graph_fusion!r}")
        self.graph_paths = graph_paths
        self.graph_fusion = graph_fusion
        self.use_intra = graph_paths in ('both', 'intra')
        self.use_inter = graph_paths in ('both', 'inter')
        # intra_depth / inter_depth = None -> both paths use the joint `depth`
        self.intra_depth = depth if intra_depth is None else intra_depth
        self.inter_depth = depth if inter_depth is None else inter_depth

        if graph_paths != 'none':
            self.downsample = nn.Sequential(nn.Linear(in_channels, hidden, bias=False), nn.LayerNorm(hidden))
        if self.use_intra:
            self.intra = IntraGraphLearning(in_channels, hidden=hidden, depth=self.intra_depth, adj=intra_adj,
                                            num_nodes=num_nodes)
        if self.use_inter:
            self.inter = InterGraphLearning(in_channels, hidden=hidden, depth=self.inter_depth, topk=topk)
        self.dropout = nn.Dropout(drop_rate)
        # GGF only when both paths exist and the learned gate is requested
        self.fusion = GatedGraphFusion(in_channels) if (graph_paths == 'both' and graph_fusion == 'gated') else None
        if graph_paths != 'none':
            self.norm_out = nn.LayerNorm(in_channels)

        self.last_gate = None  # (B, 2), [intra, inter] fusion weights of the last forward, for analysis

    def forward(self, x):  # x: (B, K, C)
        short_cut = x.mean(dim=1)  # (B, C)
        if self.graph_paths == 'none':
            return short_cut
        h = self.downsample(x)     # (B, K, 256)

        h_intra = self.intra(h) if self.use_intra else None  # (B, K, C)
        h_inter = self.inter(h) if self.use_inter else None  # (B, K, C)

        if self.fusion is not None:
            fused, gate = self.fusion(self.dropout(h_intra), self.dropout(h_inter))
            self.last_gate = gate.detach()
        elif self.graph_paths == 'both':  # graph_fusion == 'mean'
            fused = 0.5 * self.dropout(h_intra).mean(dim=1) + 0.5 * self.dropout(h_inter).mean(dim=1)
        else:  # single path
            fused = self.dropout(h_intra if self.use_intra else h_inter).mean(dim=1)
        return self.norm_out(fused) + short_cut
