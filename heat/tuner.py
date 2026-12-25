"""A very small network that tunes a multigrid preconditioner to each matrix.

Multigrid makes a chain of smaller and smaller grids. The standard recipe in heat.fast decides, for
every 2 x 2 block of cells, how strongly the coarse cells are joined, how coarse values are spread to
fine cells, and how far each cell moves in a sweep. The network adjusts those numbers. It looks at one
block of cells at a time, so it runs on a grid of any size.

With all outputs zero this is exactly the standard recipe. For any weights the preconditioner stays
symmetric positive definite, so CG always converges to the right answer: relaxations stay between 0 and
2, couplings stay positive, and restriction is the transpose of prolongation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

INPUTS, OUTPUTS = 20, 15
TINY = 1e-15  # Small beside any coupling of a scaled matrix, and its inverse square still fits in float32.


def shift(v, rows, columns):
    """v at (i + rows, j + columns), zero outside."""
    n = v.shape[-1]
    out = F.pad(v, (max(-columns, 0), max(columns, 0), max(-rows, 0), max(rows, 0)))
    return out[..., max(rows, 0):max(rows, 0) + n, max(columns, 0):max(columns, 0) + n]


def blocks(v):
    """(batch, n, n) to (batch, 4, n/2, n/2). The four cells of a block in reading order."""
    return F.pixel_unshuffle(v[:, None], 2)


def cells(v):
    return F.pixel_shuffle(v, 2)[:, 0]


def positive(v):
    """A cheap positive factor that is 1 at zero."""
    return torch.where(v >= 0, 1 + v, 1 / (1 - v.clamp_max(0)))


def relaxation(v):
    """Between 0 and 2, and 1 at zero."""
    return 1 + v / (1 + v.abs())


def small_network(width: int) -> nn.Sequential:
    net = nn.Sequential(nn.Conv2d(INPUTS, width, 1), nn.ReLU(), nn.Conv2d(width, width, 1), nn.ReLU(), nn.Conv2d(width, OUTPUTS, 1))
    nn.init.zeros_(net[4].weight)
    nn.init.zeros_(net[4].bias)
    return net


class Tuner(nn.Module):
    """One network for the finest grid, where most of the cost is, and a wider one shared by all other grids.

    width 0 learns fifteen constants and ignores the matrix, as a control for the network.
    """

    def __init__(self, width: int = 8, coarse_width: int = 24):
        super().__init__()
        self.settings = dict(width=width, coarse_width=coarse_width)
        if width:
            self.fine, self.coarse = small_network(width), small_network(coarse_width)
        else:
            self.constants = nn.Parameter(torch.zeros(OUTPUTS))

    def forward(self, x, finest: bool):
        if not self.settings["width"]:
            return self.constants[None, :, None, None].expand(x.shape[0], -1, *x.shape[2:])
        return (self.fine if finest else self.coarse)(x)


def features(d, e, s, slack):
    parts = torch.stack([e, s, shift(e, 0, -1), shift(s, -1, 0), slack], 1) / d[:, None]
    n = d.shape[-1]
    return F.pixel_unshuffle((parts + 1e-12).sqrt().sqrt(), 2).reshape(-1, INPUTS, n // 2, n // 2)


def coarsen(d, e, s, slack, net, finest):
    """The same recipe as heat.fast.coarsen, times the network's factors."""
    t = net(features(d, e, s, slack), finest)
    e4, s4 = blocks(e), blocks(s)  # e4[:, 0] and e4[:, 2] lie inside a block, e4[:, 1] and e4[:, 3] cross to the next.
    n = d.shape[-1]
    m = n // 2
    has_right = torch.arange(m, device=d.device) < m - 1
    a4, b4 = torch.zeros_like(e4), torch.zeros_like(e4)
    b, a = [None] * 4, [None] * 4
    E = S = 0.0
    for top in (0, 2):
        here, there = 0.5 / (e4[:, top] + TINY), 0.5 / (shift(e4[:, top], 0, 1) + TINY)
        g = torch.where(has_right[None, None, :], 1 / (here + 1 / (e4[:, top + 1] + TINY) + there), 0.0)
        E = E + g
        b[top + 1], b[top] = here * g, shift(torch.where(has_right[None, None, :], there * g, 0.0), 0, -1)
    for side in (0, 1):
        here, there = 0.5 / (s4[:, side] + TINY), 0.5 / (shift(s4[:, side], 1, 0) + TINY)
        g = torch.where(has_right[None, :, None], 1 / (here + 1 / (s4[:, side + 2] + TINY) + there), 0.0)
        S = S + g
        a[side + 2], a[side] = here * g, shift(torch.where(has_right[None, :, None], there * g, 0.0), -1, 0)
    a, b = torch.stack(a, 1), torch.stack(b, 1)
    E, S = E * positive(t[:, 0]), S * positive(t[:, 1])
    T = blocks(slack).sum(1) * positive(t[:, 2])
    w = relaxation(t[:, 3:7])
    a, b = a * positive(t[:, 7:11]), b * positive(t[:, 11:15])
    total = (a + b).clamp_min(1.0)
    D = T + E + S + shift(E, 0, -1) + shift(S, -1, 0)
    return (D, E, S, T), cells(w) / d, a / total, b / total


def multiply(d, e, s, v):
    return d * v - e * shift(v, 0, 1) - s * shift(v, 1, 0) - shift(e * v, 0, -1) - shift(s * v, -1, 0)


SIGN = ((-1, 0), (-1, 1), (1, 0), (1, 1))


def prolong(a, b, X):
    up, down, left, right = shift(X, -1, 0), shift(X, 1, 0), shift(X, 0, -1), shift(X, 0, 1)
    vertical, horizontal = torch.stack([up, up, down, down], 1), torch.stack([left, right, left, right], 1)
    return cells((1 - a - b) * X[:, None] + a * vertical + b * horizontal)


def restrict(a, b, r):
    r4 = blocks(r)
    ar, br = a * r4, b * r4
    out = ((1 - a - b) * r4).sum(1)
    out = out + shift(ar[:, 0] + ar[:, 1], 1, 0) + shift(ar[:, 2] + ar[:, 3], -1, 0)
    return out + shift(br[:, 0] + br[:, 2], 0, 1) + shift(br[:, 1] + br[:, 3], 0, -1)


class Multigrid:
    """The tuned preconditioner for a batch of matrices. Differentiable."""

    def __init__(self, right, down, slack, net, smallest: int = 4):
        e, s = right, down
        d = slack + e + s + shift(e, 0, -1) + shift(s, -1, 0)
        self.levels = []
        while d.shape[-1] > smallest:
            coarse, w, a, b = coarsen(d, e, s, slack, net, not self.levels)
            self.levels.append((d, e, s, w, a, b))
            d, e, s, slack = coarse
        n = d.shape[-1]
        unit = torch.eye(n * n, dtype=d.dtype, device=d.device).reshape(1, n * n, n, n)
        columns = [multiply(d, e, s, unit[:, k].expand_as(d)).flatten(1) for k in range(n * n)]
        self.factor = torch.linalg.cholesky(torch.stack(columns, 2))
        n = right.shape[-1]
        i = torch.arange(n, device=d.device)
        self.red = ((i[:, None] + i[None]) % 2 == 0).to(d.dtype)

    def __call__(self, f, depth: int = 0):
        if depth == len(self.levels):
            return torch.cholesky_solve(f.flatten(1)[..., None], self.factor)[..., 0].reshape(f.shape)
        d, e, s, w, a, b = self.levels[depth]
        n = f.shape[-1]
        red = self.red[:n, :n]
        sweep = lambda x, mask: x + mask * w * (f - multiply(d, e, s, x))
        x = sweep(red * w * f, 1 - red)
        x = x + prolong(a, b, self(restrict(a, b, f - multiply(d, e, s, x)), depth + 1))
        return sweep(sweep(x, 1 - red), red)


def cg_errors(right, down, slack, residual, change, precondition, steps: int):
    """Relative energy error after each CG step, from the previous temperature."""
    d = slack + right + down + shift(right, 0, -1) + shift(down, -1, 0)
    A = lambda v: multiply(d, right, down, v)
    inner = lambda u, v: (u * v).sum((1, 2), keepdim=True)
    first = inner(change, A(change)).clamp_min(1e-30)
    error, r, p, out = change, residual, None, []
    for _ in range(steps):
        z = precondition(r)
        rz = inner(r, z)
        p = z if p is None else z + rz / old * p
        q = A(p)
        alpha = rz / inner(p, q).clamp_min(1e-30)
        error, r, old = error - alpha * p, r - alpha * q, rz.clamp_min(1e-30)
        out.append((inner(error, A(error)).clamp_min(0) / first)[:, 0, 0])
    return torch.stack(out, 1).clamp_min(1e-14).sqrt()
