"""
Recurrent Graph Solver (RGS): message-passing GNN with GRU updates.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn

from data.graph_loader import GraphBatch, sparse_matvec
from .layers import build_mlp, init_node_state, message_sum, safe_step


class RecurrentGraphSolver(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int = 128,
        state_dim: Optional[int] = None,
        horizon: int = 8,
        *,
        use_gru: bool = True,
        max_step: float = 0.3,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        state_dim = state_dim or (node_dim + 1)
        self.use_gru = use_gru
        self.max_step = float(max_step)

        msg_in_dim = hidden_dim + 2 + node_dim + edge_dim
        self.msg_mlp = build_mlp(msg_in_dim, [hidden_dim], hidden_dim)
        if self.use_gru:
            self.gru = nn.GRUCell(hidden_dim + 1 + node_dim, hidden_dim)
        else:
            self.update_mlp = build_mlp(hidden_dim + 1 + node_dim, [hidden_dim], hidden_dim)
        self.head = build_mlp(hidden_dim, [hidden_dim], 1)
        init_alpha = 0.2
        init_logit = math.log(init_alpha / (1.0 - init_alpha))
        self.alpha = nn.Parameter(torch.full((horizon,), init_logit))
        self.state_proj = build_mlp(node_dim + 1, [hidden_dim], hidden_dim)

    def forward(
        self,
        graph: GraphBatch,
        A_csr,
        b: torch.Tensor,
        *,
        Aop: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        initial_x: Optional[torch.Tensor] = None,
        return_residuals: bool = False,
        alpha_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        device = b.device
        node_feat = graph.node_feat.to(device)
        edge_index = graph.edge_index.to(device)
        edge_attr = graph.edge_attr.to(device)
        diag = graph.diag.to(device)
        if Aop is None:
            if A_csr is None:
                raise ValueError("Either A_csr or Aop must be provided.")
            Aop = lambda x: sparse_matvec(A_csr, x).to(device)

        x = initial_x if initial_x is not None else torch.zeros_like(b)
        r = b - Aop(x)
        h = self.state_proj(init_node_state(node_feat, r))

        residuals = []
        if not hasattr(self, "_alpha_mode"):
            with torch.no_grad():
                legacy = torch.all((self.alpha >= 0.0) & (self.alpha <= 1.0)).item()
            self._alpha_mode = "legacy" if legacy else "logit"

        if getattr(self, "_alpha_mode", "logit") == "legacy":
            alpha_vals = torch.clamp(self.alpha, 0.0, min(1.0, self.max_step))
        else:
            alpha_vals = torch.sigmoid(self.alpha) * self.max_step
        if alpha_scale is not None:
            # Allow per-step scaling of the step sizes for proposal jittering
            alpha_vals = alpha_vals * alpha_scale.to(alpha_vals)

        for t in range(self.horizon):
            agg = message_sum(self.msg_mlp, h, x, r, edge_index, edge_attr, node_feat)
            gru_in = torch.cat([agg, r.unsqueeze(-1), node_feat], dim=-1)
            if self.use_gru:
                h = self.gru(gru_in, h)
            else:
                h = self.update_mlp(gru_in)
            dx = self.head(h).squeeze(-1)
            alpha_t = torch.clamp(alpha_vals[t], 0.0, self.max_step)
            x = x + safe_step(dx, diag) * alpha_t
            r = b - Aop(x)
            residuals.append(r)
        if return_residuals:
            return x, residuals
        return x
