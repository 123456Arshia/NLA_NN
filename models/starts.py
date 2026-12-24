"""Networks that propose a starting guess, behind one interface.

Each network maps a System, one matrix with several loads, to one guess per
load. All of them work on the scaled system (SAS) y = Sb / ||Sb||, which has a
unit diagonal, so units never matter. The guess is then multiplied by the
factor that minimises its energy error, which costs one matrix product.

Apart from the repository's recurrent network, no layer has a bias, and fixed
information about the matrix only multiplies the load. A zero load therefore
gives a zero guess.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F

from data.graph_loader import EQUILIBRATED, GraphBatch, symmetric_scale
from .layers import build_mlp
from .rgs import RecurrentGraphSolver


class _Product(torch.autograd.Function):
    """A @ X for a constant symmetric sparse matrix, with an exact and cheap gradient."""

    @staticmethod
    def forward(ctx, A, X):
        ctx.A = A
        return A @ X.contiguous()

    @staticmethod
    def backward(ctx, gradient):
        return None, ctx.A @ gradient.contiguous()


def torch_csr(A: sparse.csr_matrix, device, dtype) -> torch.Tensor:
    A = sparse.csr_matrix(A)
    A.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)), torch.from_numpy(A.indices.astype(np.int64)),
                                   torch.from_numpy(A.data), size=A.shape, dtype=dtype, device=device)


@dataclass
class Level:
    """One graph of the multiscale hierarchy. parent maps its nodes to the next coarser level."""
    source: torch.Tensor
    target: torch.Tensor
    edge: torch.Tensor
    node: torch.Tensor
    parent: Optional[torch.Tensor] = None
    parents: int = 0


@dataclass
class System:
    """One symmetric matrix, scaled to a unit diagonal, with unit loads as columns."""
    A: torch.Tensor
    b: torch.Tensor
    shape: Optional[tuple[int, ...]]        # Grid shape when the unknowns form a regular grid.
    excess: torch.Tensor                    # Row sums of the scaled matrix, zero for pure diffusion inside the domain.
    source: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    levels: list[Level] = field(default_factory=list)

    def apply(self, X: torch.Tensor) -> torch.Tensor:
        return _Product.apply(self.A, X)

    def with_loads(self, b: torch.Tensor) -> "System":
        return System(self.A, b, self.shape, self.excess, self.source, self.target, self.weight, self.levels)


def _aggregates(A: sparse.csr_matrix) -> np.ndarray:
    """Group strongly connected neighbours, with PyAMG's compiled routine when it is installed."""
    strength = abs(sparse.csr_matrix(A))
    strength.setdiag(0)
    strength.eliminate_zeros()
    if strength.nnz:
        peak = strength.max(axis=1).toarray().ravel()
        entries = strength.tocoo()
        keep = entries.data >= 0.25 * np.minimum(peak[entries.row], peak[entries.col])
        strength = sparse.csr_matrix((np.ones(keep.sum()), (entries.row[keep], entries.col[keep])), shape=A.shape)
    try:
        from pyamg.aggregation import standard_aggregation
        groups = standard_aggregation(sparse.csr_matrix(strength + sparse.identity(A.shape[0])))[0].tocoo()
        label = np.full(A.shape[0], -1)
        label[groups.row] = groups.col
    except ImportError:
        label, count = np.full(A.shape[0], -1), 0
        for free_only in (True, False):
            for i in range(A.shape[0]):
                near = strength.indices[strength.indptr[i]:strength.indptr[i + 1]]
                if label[i] < 0 and (not free_only or np.all(label[near] < 0)):
                    taken = near[label[near] >= 0]
                    if not free_only and taken.size:
                        label[i] = label[taken[0]]
                    else:
                        label[i] = count
                        label[near[label[near] < 0]] = count
                        count += 1
    alone = label < 0
    label[alone] = label.max(initial=-1) + 1 + np.arange(alone.sum())
    return np.unique(label, return_inverse=True)[1]


def build_levels(A: sparse.csr_matrix, device, dtype, coarsest: int = 6) -> list[Level]:
    """Repeatedly merge neighbours into aggregates until only a few nodes are left."""
    levels, size = [], np.ones(A.shape[0])
    while True:
        diagonal = np.sqrt(A.diagonal())
        entries = sparse.coo_matrix(A)
        off = entries.row != entries.col
        weight = entries.data[off] / (diagonal[entries.row[off]] * diagonal[entries.col[off]])
        excess = np.asarray(A.sum(axis=1)).ravel() / A.diagonal()
        node = np.stack([np.ones_like(size), np.log2(size) / 6, np.tanh(excess), np.full(size.size, np.log2(A.shape[0]) / 12)], axis=1)
        tensor = lambda values, kind=dtype: torch.as_tensor(np.ascontiguousarray(values), dtype=kind, device=device)
        level = Level(tensor(entries.col[off], torch.long), tensor(entries.row[off], torch.long),
                      tensor(np.stack([weight, np.abs(weight)], axis=1)), tensor(node))
        levels.append(level)
        if A.shape[0] <= coarsest:
            return levels
        label = _aggregates(A)
        count = int(label.max()) + 1
        if count >= A.shape[0]:
            return levels
        level.parent, level.parents = tensor(label, torch.long), count
        P = sparse.csr_matrix((np.ones(label.size), (np.arange(label.size), label)), shape=(label.size, count))
        size = P.T @ size
        A = sparse.csr_matrix(P.T @ A @ P)


def prepare(A: sparse.csr_matrix, B: np.ndarray, *, shape=None, hierarchy: bool = False, device="cpu", dtype=torch.float32):
    """Scale one symmetric system. Returns it with the factors that map a guess back to x."""
    scale = symmetric_scale(A)
    S = sparse.diags(scale)
    operator = sparse.csr_matrix(S @ sparse.csr_matrix(A, dtype=np.float64) @ S)
    operator.sort_indices()
    loads = scale[:, None] * np.asarray(B, dtype=np.float64).reshape(A.shape[0], -1)
    norms = np.linalg.norm(loads, axis=0)
    norms = np.where(norms > 0, norms, 1.0)
    entries = operator.tocoo()
    system = System(
        torch_csr(operator, device, dtype), torch.as_tensor(loads / norms, dtype=dtype, device=device),
        None if shape is None else tuple(int(n) for n in shape),
        torch.as_tensor(np.asarray(operator.sum(axis=1)).ravel(), dtype=dtype, device=device),
        torch.as_tensor(entries.col.astype(np.int64), device=device), torch.as_tensor(entries.row.astype(np.int64), device=device),
        torch.as_tensor(entries.data, dtype=dtype, device=device),
        build_levels(operator, device, dtype) if hierarchy else [])
    return system, scale, norms


def energy_scale(system: System, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale each column to its smallest energy error. Returns the guess and its residual."""
    Ay = system.apply(y)
    energy = (y * Ay).sum(0)
    factor = (y * system.b).sum(0) / energy.clamp_min(torch.finfo(y.dtype).tiny)
    factor = torch.where(energy > 0, factor, torch.zeros_like(factor))
    return factor * y, system.b - factor * Ay


class RootMeanSquare(nn.Module):
    """Divide each load's features by their overall size. Keeps zeros and does not add a bias."""

    def forward(self, x: torch.Tensor, dims) -> torch.Tensor:
        return x / (x.square().mean(dim=dims, keepdim=True).sqrt() + 1e-6)


class LocalGraph(nn.Module):
    """The repository's recurrent graph network, unchanged inside. It sees 2 * steps - 1 hops."""

    needs_levels = needs_grid = False

    def __init__(self, width: int = 32, steps: int = 4):
        super().__init__()
        self.network = RecurrentGraphSolver(5, 3, width, horizon=steps)
        self.network._alpha_mode = "logit"

    def forward(self, system: System) -> torch.Tensor:
        n, loads = system.b.shape
        offsets = (torch.arange(loads, device=system.b.device) * n).repeat_interleave(system.source.numel())
        edge_index = torch.stack([system.source.repeat(loads), system.target.repeat(loads)]) + offsets
        weight, target = system.weight, system.target
        ones = torch.ones_like(system.excess)
        total = lambda values: torch.zeros_like(ones).index_add_(0, target, values)
        diagonal = total(torch.where(system.source == target, weight, torch.zeros_like(weight)))
        fixed = torch.stack([total(weight.abs()), total(weight.square()).sqrt(), total(torch.ones_like(weight)), diagonal], dim=1)
        b = system.b.T.reshape(-1)
        features = torch.cat([b.abs()[:, None], fixed.repeat(loads, 1)], dim=1)
        edges = torch.stack([weight, weight.abs(), weight.sign()], dim=1).repeat(loads, 1)
        graph = GraphBatch(features, edge_index, edges, ones.repeat(loads), b, {}, EQUILIBRATED)
        product = lambda x: system.apply(x.reshape(loads, n).T).T.reshape(-1)
        return self.network(graph, None, b, Aop=product).reshape(loads, n).T


class GraphLayer(nn.Module):
    """Messages are linear in the features and gated by fixed edge and node information."""

    def __init__(self, width: int):
        super().__init__()
        self.gate = build_mlp(10, [32], width, activation=nn.SiLU)
        self.send, self.keep = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.normalise = RootMeanSquare()

    def forward(self, h: torch.Tensor, level: Level) -> torch.Tensor:
        x = self.normalise(h, (0, 2))
        gate = self.gate(torch.cat([level.edge, level.node[level.source], level.node[level.target]], dim=1))
        received = torch.zeros_like(x).index_add_(0, level.target, gate[:, None] * self.send(x)[level.source])
        return h + self.mix(F.gelu(self.keep(x) + received))


class MultiscaleGraph(nn.Module):
    """Message passing down and up a hierarchy of merged nodes, so every load reaches every unknown.

    All levels share weights, so larger matrices only add levels.
    """

    needs_levels, needs_grid = True, False

    def __init__(self, width: int = 48, layers: int = 2):
        super().__init__()
        self.lift = nn.Linear(4, width, bias=False)
        self.down = nn.ModuleList(GraphLayer(width) for _ in range(layers))
        self.up = nn.ModuleList(GraphLayer(width) for _ in range(layers))
        self.restrict, self.prolong = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)
        self.scale = nn.Linear(4, width)
        self.project = nn.Linear(width, 1, bias=False)

    def forward(self, system: System) -> torch.Tensor:
        h = self.lift(system.b[:, :, None] * system.levels[0].node[:, None])
        saved = []
        for level in system.levels:
            for layer in self.down:
                h = layer(h, level)
            saved.append(h)
            if level.parent is not None:
                merged = h.new_zeros(level.parents, *h.shape[1:]).index_add_(0, level.parent, self.restrict(h))
                h = merged / math.sqrt(h.shape[0] / level.parents)
        for level, skip in zip(reversed(system.levels), reversed(saved)):
            if level.parent is not None:
                # Coarse corrections matter more on finer grids. The factor is learned from the level's size.
                h = skip + self.scale(level.node).exp()[:, None] * self.prolong(h[level.parent])
            for layer in self.up:
                h = layer(h, level)
        return self.project(h).squeeze(-1)


def grid_channels(system: System) -> torch.Tensor:
    """The load times 1, both coordinates and the matrix's reaction strength, as images."""
    rows, cols = system.shape
    b = system.b.T.reshape(-1, 1, rows, cols) * math.sqrt(rows * cols)
    x = torch.linspace(-1, 1, rows + 2, device=b.device, dtype=b.dtype)[1:-1, None].expand(rows, cols)
    y = torch.linspace(-1, 1, cols + 2, device=b.device, dtype=b.dtype)[None, 1:-1].expand(rows, cols)
    # The middle of the excess ignores boundary rows. Multiplying by the grid size removes the spacing.
    reaction = torch.log1p(system.excess.median().clamp_min(0) * rows * cols).expand(rows, cols) / 5
    aspect = torch.full_like(x, math.log2(rows / cols))
    return b * torch.stack([torch.ones_like(x), x, y, reaction, aspect])


class Block(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.first, self.second = (nn.Conv2d(a, outputs, 3, padding=1, bias=False) for a in (inputs, outputs))
        self.shortcut = nn.Conv2d(inputs, outputs, 1, bias=False) if inputs != outputs else nn.Identity()
        self.normalise = RootMeanSquare()

    def forward(self, x):
        return self.shortcut(x) + self.second(F.gelu(self.first(self.normalise(x, (1, 2, 3)))))


class UNet(nn.Module):
    """Convolutions on five grids, each half as fine as the one before."""

    needs_levels, needs_grid = False, True

    def __init__(self, width: int = 24, depth: int = 5):
        super().__init__()
        widths = [width * min(2**d, 8) for d in range(depth)]
        self.lift = nn.Conv2d(5, width, 1, bias=False)
        self.down = nn.ModuleList(Block(widths[max(d - 1, 0)], widths[d]) for d in range(depth))
        self.up = nn.ModuleList(Block(widths[d + 1] + widths[d], widths[d]) for d in reversed(range(depth - 1)))
        self.project = nn.Conv2d(width, 1, 1, bias=False)
        self.multiple = 2 ** (depth - 1)

    def forward(self, system: System) -> torch.Tensor:
        rows, cols = system.shape
        x = self.lift(grid_channels(system))
        x = F.pad(x, (0, -cols % self.multiple, 0, -rows % self.multiple))
        saved = []
        for d, block in enumerate(self.down):
            x = block(F.avg_pool2d(x, 2) if d else x)
            saved.append(x)
        for block, skip in zip(self.up, reversed(saved[:-1])):
            x = block(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), skip], dim=1))
        return self.project(x)[..., :rows, :cols].reshape(system.b.shape[1], -1).T


class Fourier(nn.Module):
    """A Fourier neural operator. Zero padding to twice the box keeps the modes tied to physical length."""

    needs_levels, needs_grid = False, True

    def __init__(self, width: int = 32, modes: int = 16, layers: int = 4):
        super().__init__()
        self.modes = modes
        self.lift, self.project = nn.Conv2d(5, width, 1, bias=False), nn.Conv2d(width, 1, 1, bias=False)
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1, bias=False) for _ in range(layers))
        self.mix = nn.ModuleList(nn.Conv2d(width, width, 1, bias=False) for _ in range(layers))
        # Real and imaginary parts are stored separately, so every optimiser and precision works.
        self.spectral = nn.ParameterList(nn.Parameter(torch.randn(2, 2, width, width, modes, modes) / width) for _ in range(layers))
        self.normalise = RootMeanSquare()

    def forward(self, system: System) -> torch.Tensor:
        rows, cols = system.shape
        x = self.lift(grid_channels(system))
        size = (2 * (rows + 1), 2 * (cols + 1))
        m0, m1 = min(self.modes, rows + 1), min(self.modes, cols + 1)
        for local, mix, weight in zip(self.local, self.mix, self.spectral):
            u = self.normalise(x, (1, 2, 3))
            # Transforms run in single precision or better even when the rest uses less.
            spectrum = torch.fft.rfft2(u.float() if u.dtype == torch.half else u, s=size, norm="forward")
            out = torch.zeros_like(spectrum)
            for half, index in ((0, slice(0, m0)), (1, slice(size[0] - m0, size[0]))):
                w = torch.complex(weight[0, half], weight[1, half])[:, :, :m0, :m1].to(spectrum.dtype)
                out[:, :, index, :m1] = torch.einsum("bixy,ioxy->boxy", spectrum[:, :, index, :m1], w)
            field = torch.fft.irfft2(out, s=size, norm="forward")[..., :rows, :cols].to(u.dtype)
            x = x + mix(F.gelu(field + local(u)))
        return self.project(x).reshape(system.b.shape[1], -1).T


NETWORKS = {
    "local_8": lambda: LocalGraph(8),
    "local_32": lambda: LocalGraph(32),
    "local_128": lambda: LocalGraph(128),
    "multiscale": lambda: MultiscaleGraph(),
    "unet": lambda: UNet(),
    "fourier": lambda: Fourier(),
}


def build(name: str) -> nn.Module:
    return NETWORKS[name]()


def propose(network: nn.Module, system: System) -> tuple[torch.Tensor, torch.Tensor]:
    """The network's guess at its best scale, with the residual of the scaled system."""
    return energy_scale(system, network(system))
