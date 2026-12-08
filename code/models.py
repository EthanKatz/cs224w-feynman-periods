"""GNN architectures for graph-level regression of log Feynman periods.

All three models share the same skeleton so that only the message-passing
operator differs:

    node features --Linear--> h^0 --[conv -> BatchNorm -> ReLU (+res)] x K-->
    [sum-pool || mean-pool] (|| graph-level inputs) --MLP--> scalar
                                              (standardised log period)

Sum pooling is important here: with mean pooling alone a GNN fed constant
features on a 4-regular graph could not even recover the graph size (and
hence the loop number L, which explains most of the variance in log P).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import (GCNConv, GINConv, GINEConv, SAGEConv, global_add_pool,
                                global_mean_pool)
from torch_geometric.utils import degree


def make_norm(norm: str, dim: int) -> nn.Module:
    """BatchNorm by default.  'none' is needed for constant input features:
    every node embedding is then identical, BatchNorm's running variance
    collapses to ~0 and eval-mode outputs explode."""
    return nn.BatchNorm1d(dim) if norm == "batch" else nn.Identity()


def make_conv(kind: str, dim: int, norm: str = "batch", edge_dim: int = 0) -> nn.Module:
    """Return one message-passing layer of the requested type."""
    if kind == "gcn":    # Kipf & Welling 2017: symmetric-normalised neighbourhood mean
        return GCNConv(dim, dim)
    if kind == "sage":   # Hamilton et al. 2017: [h_v || mean_{u in N(v)} h_u] W
        return SAGEConv(dim, dim, aggr="mean")
    if kind == "gin":    # Xu et al. 2019: MLP((1+eps) h_v + sum_{u in N(v)} h_u)
        mlp = nn.Sequential(nn.Linear(dim, dim), make_norm(norm, dim), nn.ReLU(), nn.Linear(dim, dim))
        return GINConv(mlp, train_eps=True)
    if kind == "gine":   # Hu et al. 2020: GIN with edge features added to each message
        mlp = nn.Sequential(nn.Linear(dim, dim), make_norm(norm, dim), nn.ReLU(), nn.Linear(dim, dim))
        return GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
    raise ValueError(kind)


class PeriodGNN(nn.Module):
    """Graph-level regressor: predicts standardised log(period) of a graph.

    Args:
        in_dim: node-feature dimension.
        kind: 'gcn' | 'sage' | 'gin' | 'gine' (GINE uses ``edge_attr``).
        hidden: hidden width.
        layers: number of message-passing layers.
        dropout: dropout in the readout MLP.
        norm: 'batch' (default) or 'none'.
        pool: 'sum+mean' (default), 'sum', 'mean', or 'mean+logn' (mean pooling
            plus log(#nodes); size-aware without sums that grow with L).
        g_dim: width of optional graph-level inputs (e.g. log Hepp bound),
            concatenated to the pooled embedding ("late fusion").
        edge_dim: edge-feature width for GINE.
    """

    def __init__(self, in_dim: int, kind: str = "gin", hidden: int = 64,
                 layers: int = 4, dropout: float = 0.0, norm: str = "batch",
                 pool: str = "sum+mean", g_dim: int = 0, edge_dim: int = 0):
        super().__init__()
        self.kind, self.pool = kind, pool
        self.encoder = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(make_conv(kind, hidden, norm, edge_dim) for _ in range(layers))
        self.norms = nn.ModuleList(make_norm(norm, hidden) for _ in range(layers))
        pool_dim = {"sum+mean": 2 * hidden, "sum": hidden, "mean": hidden,
                    "mean+logn": hidden + 1}[pool]
        self.head = nn.Sequential(
            nn.Linear(pool_dim + g_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def readout(self, h, batch):
        if self.pool == "sum":
            return global_add_pool(h, batch)
        if self.pool == "mean":
            return global_mean_pool(h, batch)
        if self.pool == "mean+logn":
            logn = degree(batch, dtype=h.dtype).log().unsqueeze(-1)
            return torch.cat([global_mean_pool(h, batch), logn], dim=-1)
        return torch.cat([global_add_pool(h, batch), global_mean_pool(h, batch)], dim=-1)

    def forward(self, x, edge_index, batch, edge_attr=None, g=None):
        h = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            m = conv(h, edge_index, edge_attr) if self.kind == "gine" else conv(h, edge_index)
            h = h + torch.relu(norm(m))   # residual connection
        out = self.readout(h, batch)
        if g is not None:
            out = torch.cat([out, g], dim=-1)
        return self.head(out).squeeze(-1)
