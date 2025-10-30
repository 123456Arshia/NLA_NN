"""
Shared neural layers for graph-based linear solver models.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn as nn


def build_mlp(in_dim: int, hidden_dims: Iterable[int], out_dim: int, *, activation=nn.ReLU, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    dims = [in_dim, *hidden_dims, out_dim]
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(activation())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def message_sum(
    msg_mlp: nn.Module,
    h: torch.Tensor,
    x: torch.Tensor,
    r: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    node_feat: torch.Tensor,
) -> torch.Tensor:
    src, dst = edge_index
    src_feat = torch.cat([h[src], x[src].unsqueeze(-1), r[src].unsqueeze(-1), node_feat[src], edge_attr], dim=-1)
    messages = msg_mlp(src_feat)
    agg = torch.zeros_like(h)
    agg.index_add_(0, dst, messages)
    return agg


def safe_step(dx: torch.Tensor, diag: torch.Tensor, clamp: float = 1.0) -> torch.Tensor:
    scaled = dx / torch.clamp(diag, min=1e-6)
    return torch.clamp(scaled, -clamp, clamp)


def init_node_state(node_feat: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return torch.cat([node_feat, residual.unsqueeze(-1)], dim=-1)
