"""
Utilities for converting sparse CSR matrices into graph tensors suitable for GNNs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from scipy import sparse


@dataclass
class GraphBatch:
    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    diag: torch.Tensor
    b: torch.Tensor
    scaling: Dict[str, torch.Tensor]


def csr_to_graph(A: sparse.csr_matrix, b: np.ndarray) -> GraphBatch:
    A = sparse.csr_matrix(A, dtype=np.float64, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    diag = A.diagonal()
    safe_diag = np.where(np.abs(diag) > 0, diag, 1.0)
    # Use diagonal magnitudes for real-valued edge scaling on indefinite systems.
    D_inv_sqrt = 1.0 / np.sqrt(np.abs(safe_diag))
    D_inv = 1.0 / safe_diag

    A_scaled = A
    rows, cols = A_scaled.nonzero()
    A_scaled.data *= D_inv_sqrt[rows] * D_inv_sqrt[cols]

    b = b.astype(np.float64)
    b_norm = np.linalg.norm(b)
    if b_norm == 0:
        b_norm = 1.0
    b_scaled = b / b_norm

    row_l1 = np.abs(A_scaled).sum(axis=1).A1
    row_l2 = np.sqrt((A_scaled.multiply(A_scaled)).sum(axis=1).A1)
    degree = np.array(A_scaled.getnnz(axis=1), dtype=np.float64)
    inv_diag = D_inv  # informative across domains even after scaling
    node_feat = np.stack([np.abs(b_scaled), row_l1, row_l2, degree, inv_diag], axis=1)

    data = A_scaled.data
    edge_index = np.stack([rows, cols], axis=0)
    edge_attr = np.stack(
        [
            data,
            np.abs(data),
            np.sign(data),
        ],
        axis=1,
    )

    return GraphBatch(
        node_feat=torch.from_numpy(node_feat).double(),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr).double(),
        diag=torch.ones(A.shape[0], dtype=torch.double),
        b=torch.from_numpy(b_scaled).double(),
        scaling={
            "D_inv_sqrt": torch.from_numpy(D_inv_sqrt).double(),
            "D_inv": torch.from_numpy(D_inv).double(),
            "b_norm": torch.tensor(b_norm, dtype=torch.double),
        },
    )


def collate_graphs(batches: Tuple[GraphBatch, ...]) -> GraphBatch:
    node_offset = 0
    node_feats = []
    edge_indices = []
    edge_attrs = []
    diags = []
    b_vecs = []
    D_inv = []
    D_inv_sqrt = []
    b_norms = []

    for batch in batches:
        node_feats.append(batch.node_feat)
        edge_indices.append(batch.edge_index + node_offset)
        edge_attrs.append(batch.edge_attr)
        diags.append(batch.diag)
        b_vecs.append(batch.b)
        D_inv.append(batch.scaling["D_inv"])
        D_inv_sqrt.append(batch.scaling["D_inv_sqrt"])
        b_norms.append(batch.scaling["b_norm"])
        node_offset += batch.node_feat.size(0)

    return GraphBatch(
        node_feat=torch.cat(node_feats, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_attr=torch.cat(edge_attrs, dim=0),
        diag=torch.cat(diags, dim=0),
        b=torch.cat(b_vecs, dim=0),
        scaling={
            "D_inv": torch.cat(D_inv, dim=0),
            "D_inv_sqrt": torch.cat(D_inv_sqrt, dim=0),
            "b_norm": torch.stack(b_norms),
        },
    )


def sparse_matvec(A: sparse.csr_matrix, x: torch.Tensor) -> torch.Tensor:
    device = x.device
    dtype = x.dtype
    crow = torch.from_numpy(A.indptr).to(device=device, dtype=torch.long)
    col = torch.from_numpy(A.indices).to(device=device, dtype=torch.long)
    data = torch.from_numpy(A.data).to(device=device, dtype=dtype)
    torch_A = torch.sparse_csr_tensor(crow, col, data, size=A.shape, dtype=dtype, device=device)
    result = torch.sparse.mm(torch_A, x.unsqueeze(-1))
    return result.squeeze(-1)
