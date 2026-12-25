"""Networks that choose the numbers inside a box multigrid, and a differentiable copy of it for training.

On every grid the network looks at the matrix and returns, for each 2 x 2 block of cells,
  * four relaxations between 0 and 2, one per cell (a learned smoother), and
  * factors for the eight interpolation weights (a learned grid transfer), and
  * how much of the heat capacity counts in the divisor of those weights, for each of the three new cells.
The coarse matrices are the Galerkin products of whatever transfer it picks. The conditioner is therefore
symmetric positive definite for any network output, and plain CG stays valid. With outputs of zero it is the
standard box multigrid.

Stencils are tensors of shape (batch, 5, n, n): c, e, s, se, sw as in composite.kernels.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from composite import kernels

FEATURES, TRANSFER, RELAX, KEEP = 4 * 11 + 8, 8, 4, 3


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


def standard_transfer(A, mass):
    """The weights of composite.kernels.interpolation with keep = "losses", (batch, 8, m, m).

    Also returns the couplings to the neighbours, the losses, and the heat capacity over each of the three divisors.
    """
    c, near = A[:, 0], neighbours(A)
    w, e, n, s, nw, ne, sw, se = near.unbind(1)
    sums = c - near.sum(1)
    loss = torch.where(sums > 1e-10 * c, sums, 0.0) - mass
    loss = torch.where(loss > 1e-9 * c, loss, 0.0)

    def split(first, second, a, b):
        first, second = first[:, a::2, b::2], second[:, a::2, b::2]
        total = torch.maximum(first + second + loss[:, a::2, b::2], first.abs() + second.abs())
        total = torch.maximum(total, 1e-12 * c[:, a::2, b::2])
        return first / total, second / total, total

    left, right, across = split(w + nw + sw, e + ne + se, 0, 1)
    top, bottom, along = split(n + nw + ne, s + sw + se, 1, 0)
    inside = (torch.arange(left.shape[-1], device=A.device) < left.shape[-1] - 1).to(A.dtype)
    row = inside[:, None]
    right, bottom = right * inside, bottom * row
    # The diagonal cell of each block, from its stencil and the weights already chosen for the edge cells.
    pick = lambda v: v[:, 1::2, 1::2]
    size = pick(near.abs().sum(1))
    w, e, n, s, nw, ne, sw, se = (pick(v) for v in (w, e, n, s, nw, ne, sw, se))
    total = torch.maximum(torch.maximum(pick(near.sum(1) + loss), size), 1e-12 * pick(c))
    corner = [nw + n * left + w * top, (ne + n * right + e * move(top, 0, 1)) * inside, (sw + w * bottom + s * move(left, 1, 0)) * row,
              (se + e * move(bottom, 0, 1) + s * move(right, 1, 0)) * row * inside]
    return torch.stack([left, right, top, bottom, *(v / total for v in corner)], 1), near, loss, torch.stack([
        mass[:, 0::2, 1::2] / across, mass[:, 1::2, 0::2] / along, mass[:, 1::2, 1::2] / total], 1)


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


def pictures(A, near, loss, mass, W):
    """Unitless inputs: eleven numbers per cell of a block, and the standard weights."""
    c = A[:, :1]
    root = lambda v: v.sign() * (v.abs() + 1e-12).sqrt().sqrt()
    size = (c / mass[:, None].mean((-2, -1), keepdim=True)).log10()  # How far heat spreads in one step, in cells.
    cells = torch.cat([root(near / c), root(loss[:, None] / c), root(mass[:, None] / c), 0.3 * size], 1)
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
    keep        the same, and how much of the heat capacity the weights feel
    """

    def __init__(self, size: str = "medium", learn: str = "both", relax: float = 1.0):
        super().__init__()
        self.settings = dict(size=size, learn=learn, relax=relax)
        self.learn, self.base = learn, math.log(relax / (2 - relax))
        width, blocks = SIZES[size]
        if width:
            self.nets = nn.ModuleList(body(width, blocks, TRANSFER + RELAX + KEEP) for _ in range(2))
        else:
            self.constants = nn.Parameter(torch.zeros(2, TRANSFER + RELAX + KEEP))

    def raw(self, A, near, loss, mass, W, finest: bool):
        if self.settings["size"] == "constant":
            return self.constants[0 if finest else 1][None, :, None, None].expand(A.shape[0], -1, *W.shape[-2:]).to(A.dtype)
        net = self.nets[0 if finest else 1]
        return net(pictures(A, near, loss, mass, W).to(next(net.parameters()).dtype)).to(A.dtype)

    def level(self, A, mass, finest: bool):
        """The transfer weights (batch, 8, m, m) and relaxations (batch, n, n) of one grid. mass is the heat capacity of its cells."""
        W, near, loss, share = standard_transfer(A, mass)
        t = self.raw(A, near, loss, mass, W, finest)
        relax = t[:, TRANSFER:TRANSFER + RELAX]
        if self.learn == "settings":
            relax = relax.mean((1, 2, 3), keepdim=True).expand_as(relax)
        elif self.learn == "transfer":
            relax = torch.zeros_like(relax)
        relax = F.pixel_shuffle(2 * torch.sigmoid(relax + self.base), 2)[:, 0]
        if self.learn in ("transfer", "both", "keep"):
            # Each cell keeps the sum of its weights, so constant temperatures still pass between grids exactly.
            grow = torch.exp(3 * torch.tanh(t[:, :TRANSFER] / 3))
            keep = t[:, TRANSFER + RELAX:] if self.learn == "keep" else torch.zeros_like(share)
            shrink = 1 / (1 + share * torch.where(keep >= 0, keep, 0.0))
            out = []
            for k, group in enumerate((slice(0, 2), slice(2, 4), slice(4, 8))):
                old, new = W[:, group], W[:, group] * grow[:, group]
                size, whole = new.abs().sum(1, keepdim=True), old.abs().sum(1, keepdim=True)
                out.append(new * torch.where(size > 1e-30, whole / size.clamp_min(1e-30), 1.0) * shrink[:, k:k + 1])
            W = torch.cat(out, 1)
        return W, relax


class BoxMultigrid:
    """The conditioner for a batch of matrices. Differentiable. Coarse grids relax in four colours."""

    def __init__(self, A, designer: Designer, cycles: int = 2, twice_from: int = 3, smallest: int = 8):
        self.levels, self.cycles, self.twice_from = [], cycles, twice_from
        mass = torch.ones_like(A[:, 0])
        while A.shape[-1] > smallest:
            finest = not self.levels
            level = Level(A, finest)
            W, relax = designer.level(A, mass, finest)
            level.W, level.w = W, relax / level.c
            n = A.shape[-1]
            i = torch.arange(n, device=A.device)
            row, column = i[:, None] % 2, i[None] % 2
            colours = ((0, 0), (1, 1), (0, 1), (1, 0))
            masks = [((row == a) & (column == b)).to(A.dtype) for a, b in colours]
            level.masks = [masks[0] + masks[1], masks[2] + masks[3]] if finest else masks
            self.levels.append(level)
            A, mass = galerkin(A, level.near, W), restrict(W, mass).clamp_min(0)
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
    weights, relaxations, mass = [], [], torch.ones_like(A[:, 0])
    while A.shape[-1] > smallest:
        W, relax = designer.level(A, mass, not weights)
        weights.append(W[0].permute(1, 2, 0).numpy())
        relaxations.append(relax[0].numpy())
        A, mass = galerkin(A, neighbours(A), W), restrict(W, mass).clamp_min(0)
    return weights, relaxations


class Chooser:
    """The same choices as design, made while composite.kernels.box_setup builds the grids. Compiled around the network.

    spent is the time in seconds that the network and its inputs and outputs took.
    """

    def __init__(self, designer: Designer):
        self.designer, self.learn, self.spent = designer, designer.learn, 0.0

    @torch.no_grad()
    def __call__(self, k, stencil, mass, loss, W):
        begin = time.perf_counter()
        net, m = self.designer, W.shape[0] - 2
        X, share = np.zeros((m, m, FEATURES), np.float32), np.zeros((m, m, 3))
        kernels.pictures(*stencil, mass, loss, W, X, share)
        if net.settings["size"] == "constant":
            t = net.constants[min(k, 1)].expand(m, m, -1)
        else:
            t = net.nets[min(k, 1)](torch.from_numpy(X).permute(2, 0, 1)[None])[0].permute(1, 2, 0)
        relax = t[..., TRANSFER:TRANSFER + RELAX]
        if self.learn == "settings":
            relax = relax.mean().expand_as(relax)
        elif self.learn == "transfer":
            relax = torch.zeros_like(relax)
        relax = (2 * torch.sigmoid(relax + net.base)).reshape(m, m, 2, 2).permute(0, 2, 1, 3).reshape(2 * m, 2 * m).numpy()
        if self.learn in ("transfer", "both", "keep"):
            grow = torch.exp(3 * torch.tanh(t[..., :TRANSFER] / 3)).contiguous().numpy()
            keep = t[..., TRANSFER + RELAX:].contiguous().numpy() if self.learn == "keep" else np.zeros((m, m, 3), np.float32)
            kernels.reweigh(W, grow, keep, share)
        self.spent += time.perf_counter() - begin
        return relax
