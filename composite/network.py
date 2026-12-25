"""Networks that choose the numbers inside a box multigrid, and a differentiable copy of it for training.

On every grid the network looks at the matrix and returns, for each 2 x 2 block of cells,
  * four relaxations between 0 and 2, one per cell (a learned smoother), and
  * factors for the eight interpolation weights (a learned grid transfer).
The coarse matrices are the Galerkin products of whatever transfer it picks. The conditioner is therefore
symmetric positive definite for any network output, and plain CG stays valid. With outputs of zero it is the
standard box multigrid.

Stencils are tensors of shape (batch, 5, n, n): c, e, s, se, sw as in composite.kernels.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

FEATURES, TRANSFER, RELAX = 4 * 10 + 8, 8, 4


def move(v, rows: int, columns: int):
    """v at (i + rows, j + columns), zero outside."""
    n, m = v.shape[-2:]
    out = F.pad(v, (max(-columns, 0), max(columns, 0), max(-rows, 0), max(rows, 0)))
    return out[..., max(rows, 0):max(rows, 0) + n, max(columns, 0):max(columns, 0) + m]


def neighbours(A):
    """Couplings to the eight neighbours, (batch, 8, n, n): west, east, north, south, nw, ne, sw, se."""
    c, e, s, se, sw = A.unbind(1)
    return torch.stack([move(e, 0, -1), e, move(s, -1, 0), s, move(se, -1, -1), move(sw, -1, 1), sw, se], 1)


OFFSETS = ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))


class Level:
    def __init__(self, A, finest: bool):
        self.A, self.c, self.near, self.finest = A, A[:, 0], neighbours(A), finest
        self.count = 4 if finest else 8

    def around(self, x):
        """Sum over the neighbours of coupling times x."""
        n, m = x.shape[-2:]
        p = F.pad(x, (1, 1, 1, 1))
        total = 0.0
        for k in range(self.count):
            a, b = OFFSETS[k]
            total = total + self.near[:, k] * p[:, 1 + a:1 + a + n, 1 + b:1 + b + m]
        return total

    def residual(self, f, x):
        return f - self.c * x + self.around(x)


def standard_transfer(A):
    """The lumped weights of composite.kernels.interpolation, (batch, 8, m, m)."""
    c = A[:, 0]
    w, e, n, s, nw, ne, sw, se = neighbours(A).unbind(1)
    slack = 1e-3

    def split(first, second, total, size):
        total = torch.where(first + second > slack * total, first + second, total)
        total = torch.maximum(torch.maximum(total, first.abs() + second.abs()), 1e-12 * size)
        return first / total, second / total

    pick = lambda v, a, b: v[..., a::2, b::2]
    size = pick(c, 0, 1)
    left, right = split(pick(w + nw + sw, 0, 1), pick(e + ne + se, 0, 1), size - pick(n + s, 0, 1), size)
    size = pick(c, 1, 0)
    top, bottom = split(pick(n + nw + ne, 1, 0), pick(s + sw + se, 1, 0), size - pick(w + e, 1, 0), size)
    m = left.shape[-1]
    inside = (torch.arange(m, device=A.device) < m - 1).to(A.dtype)
    right, bottom = right * inside, bottom * inside[:, None]
    return torch.stack([left, right, top, bottom], 1), (w, e, n, s, nw, ne, sw, se), inside


def corner_transfer(A, edges, around, inside):
    """The diagonal cell of each block, from the stencil and the weights already chosen for the edge cells."""
    c = A[:, 0, 1::2, 1::2]
    w, e, n, s, nw, ne, sw, se = (v[:, 1::2, 1::2] for v in around)
    left, right, top, bottom = edges.unbind(1)
    joined = w + e + n + s + nw + ne + sw + se
    size = w.abs() + e.abs() + n.abs() + s.abs() + nw.abs() + ne.abs() + sw.abs() + se.abs()
    total = torch.maximum(torch.where(joined > 1e-3 * c, joined, c), size)
    out = [nw + n * left + w * top, ne + n * right + e * move(top, 0, 1), sw + w * bottom + s * move(left, 1, 0),
           se + e * move(bottom, 0, 1) + s * move(right, 1, 0)]
    column, row = inside, inside[:, None]
    return torch.stack([out[0] / total, out[1] / total * column, out[2] / total * row, out[3] / total * row * column], 1)


def patterns(W):
    """The 3 x 3 values that a one at each kept cell spreads to, as a list of rows."""
    return [[move(W[:, 7], -1, -1), move(W[:, 3], -1, 0), move(W[:, 6], -1, 0)],
            [move(W[:, 1], 0, -1), torch.ones_like(W[:, 0]), W[:, 0]],
            [move(W[:, 5], 0, -1), W[:, 2], W[:, 4]]]


def galerkin(A, near, W):
    """P'AP for all kept cells at once, following composite.kernels.galerkin."""
    p = patterns(W)
    m = W.shape[-1]
    padded = F.pad(torch.cat([A[:, :1], near], 1), (1, 1, 1, 1))
    y = [[0.0] * 5 for _ in range(5)]
    for a in range(3):
        for b in range(3):
            # The fine cell at offset (a - 1, b - 1) from the kept cell (2 I, 2 J).
            part = padded[:, :, a:a + 2 * m - 1:2, b:b + 2 * m - 1:2] * p[a][b][:, None]
            y[a + 1][b + 1] = y[a + 1][b + 1] + part[:, 0]
            for k, (i, j) in enumerate(OFFSETS):
                y[a + 1 + i][b + 1 + j] = y[a + 1 + i][b + 1 + j] - part[:, 1 + k]
    C = sum(p[a][b] * y[a + 1][b + 1] for a in range(3) for b in range(3))

    def meet(rows, columns):
        total = 0.0
        for a in range(3):
            for b in range(3):
                i, j = a + 1 + 2 * rows, b + 1 + 2 * columns
                if 0 <= i < 5 and 0 <= j < 5:
                    total = total - move(p[a][b], rows, columns) * y[i][j]
        return total
    inside = (torch.arange(m, device=A.device) < m - 1).to(A.dtype)
    below = inside[:, None]
    left = (torch.arange(m, device=A.device) > 0).to(A.dtype)
    return torch.stack([C, meet(0, 1) * inside, meet(1, 0) * below, meet(1, 1) * below * inside, meet(1, -1) * below * left], 1)


def prolong(W, X):
    fine = torch.stack([X, W[:, 0] * X + W[:, 1] * move(X, 0, 1), W[:, 2] * X + W[:, 3] * move(X, 1, 0),
                        W[:, 4] * X + W[:, 5] * move(X, 0, 1) + W[:, 6] * move(X, 1, 0) + W[:, 7] * move(X, 1, 1)], 1)
    return F.pixel_shuffle(fine, 2)[:, 0]


def restrict(W, r):
    kept, a, b, g = F.pixel_unshuffle(r[:, None], 2).unbind(1)
    return (kept + W[:, 0] * a + W[:, 2] * b + W[:, 4] * g + move(W[:, 1] * a + W[:, 5] * g, 0, -1)
            + move(W[:, 3] * b + W[:, 6] * g, -1, 0) + move(W[:, 7] * g, -1, -1))


def pictures(A, near, W):
    """Unitless inputs: ten numbers per cell of a block, and the standard weights."""
    c = A[:, :1]
    slack = c - near.sum(1, keepdim=True)
    root = lambda v: v.sign() * (v.abs() + 1e-12).sqrt().sqrt()
    size = c.log10() - c.log10().mean((-2, -1), keepdim=True)
    cells = torch.cat([root(near / c), root(slack / c), 0.3 * size], 1)
    return torch.cat([F.pixel_unshuffle(cells, 2), root(W)], 1)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 1))

    def forward(self, x):
        return x + self.body(x)


SIZES = {"constant": (0, 0), "small": (32, 0), "medium": (48, 2), "large": (96, 5)}


def body(width: int, blocks: int, outputs: int) -> nn.Sequential:
    if blocks:
        net = nn.Sequential(nn.Conv2d(FEATURES, width, 1), *(Residual(width) for _ in range(blocks)), nn.ReLU(), nn.Conv2d(width, outputs, 1))
    else:
        net = nn.Sequential(nn.Conv2d(FEATURES, width, 1), nn.ReLU(), nn.Conv2d(width, width, 1), nn.ReLU(), nn.Conv2d(width, outputs, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Designer(nn.Module):
    """size sets how large the networks are. learn says which numbers they may change:

    settings    one relaxation per grid, from the average over the grid
    smoother    one relaxation per cell
    transfer    the interpolation weights
    both        smoother and transfer
    free        the same, but the weights of a cell need not keep their sum
    """

    def __init__(self, size: str = "medium", learn: str = "both", relax: float = 1.15):
        super().__init__()
        self.settings = dict(size=size, learn=learn, relax=relax)
        self.learn, self.base = learn, math.log(relax / (2 - relax))
        width, blocks = SIZES[size]
        if width:
            self.nets = nn.ModuleList(body(width, blocks, TRANSFER + RELAX) for _ in range(2))
        else:
            self.constants = nn.Parameter(torch.zeros(2, TRANSFER + RELAX))

    def raw(self, A, near, W, finest: bool):
        if self.settings["size"] == "constant":
            return self.constants[0 if finest else 1][None, :, None, None].expand(A.shape[0], -1, *W.shape[-2:]).to(A.dtype)
        net = self.nets[0 if finest else 1]
        return net(pictures(A, near, W).to(next(net.parameters()).dtype)).to(A.dtype)

    def level(self, A, finest: bool):
        """The transfer weights (batch, 8, m, m) and relaxations (batch, n, n) of one grid."""
        edges, around, inside = standard_transfer(A)
        W = torch.cat([edges, corner_transfer(A, edges, around, inside)], 1)
        t = self.raw(A, torch.stack(around, 1), W, finest)
        relax = t[:, TRANSFER:]
        if self.learn == "settings":
            relax = relax.mean((1, 2, 3), keepdim=True).expand_as(relax)
        elif self.learn == "transfer":
            relax = torch.zeros_like(relax)
        relax = F.pixel_shuffle(2 * torch.sigmoid(relax + self.base), 2)[:, 0]
        if self.learn in ("transfer", "both", "free"):
            # Unless free, each cell keeps the sum of its weights, so constant temperatures still pass between grids exactly.
            grow = torch.exp(3 * torch.tanh(t[:, :TRANSFER] / 3))
            out = []
            for group in (slice(0, 2), slice(2, 4), slice(4, 8)):
                old, new = W[:, group], W[:, group] * grow[:, group]
                size, whole = new.abs().sum(1, keepdim=True), old.abs().sum(1, keepdim=True)
                keep = torch.where(size > 1e-30, whole / size.clamp_min(1e-30), 1.0)
                out.append(new if self.learn == "free" else new * keep)
            W = torch.cat(out, 1)
        return W, relax


class BoxMultigrid:
    """The conditioner for a batch of matrices. Differentiable. Coarse grids relax in four colours."""

    def __init__(self, A, designer: Designer, cycles: int = 2, twice_from: int = 2, smallest: int = 8):
        self.levels, self.cycles, self.twice_from = [], cycles, twice_from
        while A.shape[-1] > smallest:
            finest = not self.levels
            level = Level(A, finest)
            W, relax = designer.level(A, finest)
            level.W, level.w = W, relax / level.c
            n = A.shape[-1]
            i = torch.arange(n, device=A.device)
            row, column = i[:, None] % 2, i[None] % 2
            colours = ((0, 0), (1, 1), (0, 1), (1, 0))
            masks = [((row == a) & (column == b)).to(A.dtype) for a, b in colours]
            level.masks = [masks[0] + masks[1], masks[2] + masks[3]] if finest else masks
            self.levels.append(level)
            A = galerkin(A, level.near, W)
        n = A.shape[-1]
        last = Level(A, False)
        unit = torch.eye(n * n, dtype=A.dtype, device=A.device).reshape(-1, n, n)
        columns = [last.residual(torch.zeros_like(last.c), -u[None].expand_as(last.c)).flatten(1) for u in unit]
        dense = torch.stack(columns, 2)
        self.factor = torch.linalg.cholesky(0.5 * (dense + dense.mT))

    def __call__(self, f, k: int = 0, x=None):
        if k == len(self.levels):
            return torch.cholesky_solve(f.flatten(1)[..., None], self.factor)[..., 0].reshape(f.shape)
        level = self.levels[k]
        for visit in range(self.cycles if k >= self.twice_from else 1):
            for number, mask in enumerate(level.masks):
                x = mask * level.w * f if x is None else x + mask * level.w * level.residual(f, x)
            x = x + prolong(level.W, self(restrict(level.W, level.residual(f, x)), k + 1))
            for mask in level.masks[::-1]:
                x = x + mask * level.w * level.residual(f, x)
        return x


def cg_errors(A, residual, error, precondition, steps: int):
    """Energy error after each CG step, relative to the starting guess."""
    level = Level(A, True)
    product = lambda v: level.c * v - level.around(v)
    inner = lambda u, v: (u * v).sum((1, 2), keepdim=True)
    first = inner(error, residual).clamp_min(1e-300)
    r, p, out = residual, None, []
    for _ in range(steps):
        z = precondition(r)
        rz = inner(r, z)
        p = z if p is None else z + rz / old * p
        q = product(p)
        alpha = rz / inner(p, q).clamp_min(1e-300)
        error, r, old = error - alpha * p, r - alpha * q, rz.clamp_min(1e-300)
        out.append((inner(error, product(error)).clamp_min(0) / first)[:, 0, 0])
    return torch.stack(out, 1).clamp_min(1e-24).sqrt()


@torch.no_grad()
def design(designer: Designer, d, e, s, smallest: int = 8):
    """Weights and relaxations for composite.kernels.box_setup, from padded NumPy arrays."""
    A = torch.zeros(1, 5, d.shape[0] - 2, d.shape[1] - 2, dtype=torch.float64)
    for k, part in enumerate((d, e, s)):
        A[0, k] = torch.from_numpy(part)[1:-1, 1:-1]
    weights, relaxations = [], []
    while A.shape[-1] > smallest:
        W, relax = designer.level(A, not weights)
        weights.append(W[0].permute(1, 2, 0).numpy())
        relaxations.append(relax[0].numpy())
        A = galerkin(A, neighbours(A), W)
    return weights, relaxations
