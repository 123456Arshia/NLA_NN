"""The 3D version of composite.network: networks that choose the numbers inside a box multigrid, and its differentiable copy.

For each 2 x 2 x 2 block of cells a network returns eight relaxations between 0 and 2 (a learned smoother) and factors for
the 26 interpolation weights (a learned grid transfer). It runs once per matrix. The conditioner is symmetric positive
definite for any output, and outputs of zero give the standard box multigrid of composite.kernels3.

Stencils are tensors of shape (batch, 27, n, n, n) with the ordering of composite.kernels3.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from composite.kernels3 import OFFSETS, widen

ORDER = (1, 2, 4, 3, 5, 6, 7)  # Kinds of cells between kept cells. The bits 4, 2, 1 mark the axes with an odd index.
PAIRS = [(kind, q) for kind in ORDER for q in range(8) if q & kind == q]  # Each weight: kind of fine cell and corner.
PLACE = {pair: k for k, pair in enumerate(PAIRS)}
RELAX = 8
bits = lambda q: (q >> 2 & 1, q >> 1 & 1, q & 1)


def move(v, a: int, b: int, c: int):
    """v at (i + a, j + b, k + c), zero outside."""
    if a == b == c == 0:
        return v
    n, m, o = v.shape[-3:]
    out = F.pad(v, (max(-c, 0), max(c, 0), max(-b, 0), max(b, 0), max(-a, 0), max(a, 0)))
    return out[..., max(a, 0):max(a, 0) + n, max(b, 0):max(b, 0) + m, max(c, 0):max(c, 0) + o]


def split(v):
    """(batch, n, n, n) to (batch, 8, n/2, n/2, n/2): the eight cells of every block."""
    b, n = v.shape[0], v.shape[-1] // 2
    return v.reshape(b, n, 2, n, 2, n, 2).permute(0, 2, 4, 6, 1, 3, 5).reshape(b, 8, n, n, n)


def join(v):
    b, n = v.shape[0], v.shape[-1]
    return v.reshape(b, 2, 2, 2, n, n, n).permute(0, 4, 1, 5, 2, 6, 3).reshape(b, 2 * n, 2 * n, 2 * n)


def standard_transfer(C, mass):
    """The weights of composite.kernels3.interpolation as (batch, 26, m, m, m), and the losses through held sides."""
    centre = C[:, 13]
    loss = 2 * centre - C.sum(1) - mass
    loss = torch.where(loss > 1e-9 * centre, loss, 0.0)
    found = {(0, 0): torch.ones_like(centre[:, ::2, ::2, ::2])}
    for kind in ORDER:
        odd = bits(kind)
        cells = tuple(slice(o, None, 2) for o in odd)
        g = C[(slice(None), slice(None), *cells)]
        g = g.reshape(g.shape[0], 3, 3, 3, *g.shape[2:])
        for axis in range(3):
            if not odd[axis]:
                g = g.sum(axis + 1, keepdim=True)
        total, size, out = loss[(slice(None), *cells)], 0.0, {}
        for place in np.ndindex(*(3 if o else 1 for o in odd)):
            step = tuple(p - 1 if o else 0 for p, o in zip(place, odd))
            if step == (0, 0, 0):
                continue
            v = g[(slice(None), *place)]
            total, size = total + v, size + v.abs()
            ahead = tuple(int(s == 1) for s in step)
            mark, still = 4 * ahead[0] + 2 * ahead[1] + ahead[2], sum(b for b, o, s in zip((4, 2, 1), odd, step) if o and s == 0)
            for q in range(8):
                if q & still == q:
                    out[q | mark] = out.get(q | mark, 0.0) + v * move(found[still, q], *ahead)
        total = torch.maximum(torch.maximum(total, size), 1e-12 * centre[(slice(None), *cells)])
        for q, v in out.items():
            found[kind, q] = v / total
    return torch.stack([found[pair] for pair in PAIRS], 1), loss


def patterns(W):
    """The 27 fine values that a one at each kept cell spreads to, (batch, 27, m, m, m)."""
    out = []
    for step in OFFSETS:
        kind, q = (sum(b for b, s in zip((4, 2, 1), step) if test(s)) for test in (lambda s: s != 0, lambda s: s == -1))
        out.append(move(W[:, PLACE[kind, q]], *(-int(s == -1) for s in step)) if kind else torch.ones_like(W[:, 0]))
    return torch.stack(out, 1)


SEVEN = (4, 10, 12, 13, 14, 16, 22)


def _tables():
    """Where products land: for 27 spots around a kept cell and 27 stencil entries, the cell of the 5 x 5 x 5 box."""
    spots = OFFSETS
    into = lambda v: (v[..., 0] + 2) * 25 + (v[..., 1] + 2) * 5 + v[..., 2] + 2
    first = into(spots[:, None] + OFFSETS[None])
    pick, take = [], []
    for J in OFFSETS:
        reach = spots + 2 * J
        inside = (np.abs(reach) <= 2).all(1)
        pick.append(torch.from_numpy(np.flatnonzero(inside)))
        take.append(torch.from_numpy(into(reach[inside])))
    return torch.from_numpy(first), pick, take


FIRST, PICK, TAKE = _tables()


def galerkin(S, W, finest: bool):
    """P'AP as a stencil in the storage of composite.kernels3. S has the true signs."""
    P, m, b = patterns(W), W.shape[-1], W.shape[0]
    entries = list(SEVEN) if finest else list(range(27))
    padded = F.pad(S[:, entries], (1, 0, 1, 0, 1, 0))
    y = P.new_zeros(b, 125, m, m, m)
    for k, (u, v, w) in enumerate(OFFSETS):
        # The fine cell at this offset from every kept cell.
        near = padded[:, :, 1 + u:1 + u + 2 * m - 1:2, 1 + v:1 + v + 2 * m - 1:2, 1 + w:1 + w + 2 * m - 1:2]
        y = y.index_add(1, FIRST[k, entries].to(y.device), near * P[:, k:k + 1])
    out = []
    for t, J in enumerate(OFFSETS):
        other = move(P[:, PICK[t].to(y.device)], *map(int, J))
        value = (other * y[:, TAKE[t].to(y.device)]).sum(1)
        out.append(value if t == 13 else -value)
    return torch.stack(out, 1)


def prolong(W, X):
    out = [X]
    for kind in range(1, 8):
        out.append(sum(W[:, PLACE[kind, q]] * move(X, *bits(q)) for q in range(8) if q & kind == q))
    return join(torch.stack(out, 1))


def restrict(W, r):
    r = split(r)
    out = r[:, 0]
    for q in range(8):
        part = sum(W[:, PLACE[kind, q]] * r[:, kind] for kind in ORDER if q & kind == q)
        out = out + move(part, *(-v for v in bits(q)))
    return out


SIGNS = -torch.ones(27)
SIGNS[13] = 1


def signed(C):
    return C * SIGNS.to(C)[None, :, None, None, None]


class Level:
    """One grid. The finest is relaxed in two colours, the others in eight."""

    def __init__(self, C, finest: bool):
        self.finest, self.c, self.S = finest, C[:, 13], signed(C)
        n = C.shape[-1]
        if finest:
            grid = torch.arange(n, device=C.device)
            red = ((grid[:, None, None] + grid[:, None] + grid) % 2 == 0).to(C.dtype)
            self.masks = [red, 1 - red]
        else:
            self.parts = [self.S[:, :, a::2, b::2, c::2].permute(0, 2, 3, 4, 1).unflatten(-1, (3, 3, 3)) for a, b, c in map(bits, range(8))]
            self.whole = self.S.permute(0, 2, 3, 4, 1).unflatten(-1, (3, 3, 3))

    def product(self, x):
        p = F.pad(x, (1,) * 6)
        if self.finest:
            n = x.shape[-1]
            total = 0.0
            for t in SEVEN:
                a, b, c = OFFSETS[t] + 1
                total = total + self.S[:, t] * p[:, a:a + n, b:b + n, c:c + n]
            return total
        return (self.whole * p.unfold(1, 3, 1).unfold(2, 3, 1).unfold(3, 3, 1)).sum((-3, -2, -1))

    def relax(self, w, f, x, backward: bool):
        if self.finest:
            for mask in self.masks[::-1] if backward else self.masks:
                x = mask * w * f if x is None else x + mask * w * (f - self.product(x))
            return x
        f, w = split(f), split(w)
        parts = [torch.zeros_like(f[:, 0])] * 8 if x is None else list(split(x).unbind(1))
        for q in range(7, -1, -1) if backward else range(8):
            a, b, c = bits(q)
            p = F.pad(join(torch.stack(parts, 1)), (1,) * 6)[:, a:, b:, c:]
            near = p.unfold(1, 3, 2).unfold(2, 3, 2).unfold(3, 3, 2)
            parts[q] = parts[q] + w[:, q] * (f[:, q] - (self.parts[q] * near).sum((-3, -2, -1)))
        return join(torch.stack(parts, 1))


class BoxMultigrid:
    """The conditioner for a batch of matrices. choose(C, mass, loss, W, k) returns new weights and relaxations of grid k."""

    def __init__(self, C, choose=None, cycles: int = 1, twice_from: int = 1, smallest: int = 4):
        self.levels, self.cycles, self.twice_from = [], cycles, twice_from
        mass = torch.ones_like(C[:, 13])
        while C.shape[-1] > smallest:
            k = len(self.levels)
            level = Level(C, k == 0)
            W, loss = standard_transfer(C, mass)
            relax = torch.ones_like(mass)
            if choose:
                W, relax = choose(C, mass, loss, W, k)
            level.W, level.w = W, relax / level.c
            self.levels.append(level)
            C, mass = galerkin(level.S, W, k == 0), restrict(W, mass).clamp_min(0)
        n = C.shape[-1]
        last = Level(C, False)
        unit = torch.eye(n**3, dtype=C.dtype, device=C.device).reshape(-1, 1, n, n, n).expand(-1, C.shape[0], -1, -1, -1)
        dense = torch.stack([last.product(u).flatten(1) for u in unit], 2)
        self.factor = torch.linalg.cholesky(0.5 * (dense + dense.mT))

    def __call__(self, f, k: int = 0, x=None):
        if k == len(self.levels):
            return torch.cholesky_solve(f.flatten(1)[..., None], self.factor)[..., 0].reshape(f.shape)
        level = self.levels[k]
        for _ in range(self.cycles if k >= self.twice_from else 1):
            x = level.relax(level.w, f, x, False)
            x = x + prolong(level.W, self(restrict(level.W, f - level.product(x)), k + 1))
            x = level.relax(level.w, f, x, True)
        return x


def cg_errors(C, residual, error, precondition, steps: int, save: bool = False):
    """Energy error after each CG step, relative to the starting guess. save trades time for memory."""
    level = Level(C, True)
    inner = lambda u, v: (u * v).sum((1, 2, 3), keepdim=True)
    apply = (lambda r: checkpoint(precondition, r, use_reentrant=False)) if save else precondition
    first = inner(error, residual).clamp_min(1e-300)
    r, p, out = residual, None, []
    for _ in range(steps):
        z = apply(r)
        rz = inner(r, z)
        p = z if p is None else z + rz / old * p
        q = level.product(p)
        alpha = rz / inner(p, q).clamp_min(1e-300)
        error, r, old = error - alpha * p, r - alpha * q, rz.clamp_min(1e-300)
        out.append((inner(error, level.product(error)).clamp_min(0) / first).flatten())
    return torch.stack(out, 1).clamp_min(1e-24).sqrt()


def stencil(d, x, y, z):
    """The finest matrix of composite.problems3 as a tensor with a batch of one."""
    C = np.zeros(d.shape + (27,))
    widen(d, x, y, z, C)
    return torch.from_numpy(C[1:-1, 1:-1, 1:-1].copy()).permute(3, 0, 1, 2)[None]


def reweigh(W, factors):
    """Multiply the weights by exp(factors), bounded to a factor of 20, keeping the sum of sizes of every cell."""
    grow, out = torch.exp(3 * torch.tanh(factors / 3)), []
    start = 0
    for kind in ORDER:
        count = 2 ** bin(kind).count("1")
        old = W[:, start:start + count]
        new = old * grow[:, start:start + count]
        whole, size = old.abs().sum(1, keepdim=True), new.abs().sum(1, keepdim=True)
        out.append(new * torch.where(size > 1e-30, whole / size.clamp_min(1e-30), 1.0))
        start += count
    return torch.cat(out, 1)


def relaxations(raw, base: float = 0.0):
    return join(2 * torch.sigmoid(raw + base))


def pictures(C, mass, loss, W, finest: bool):
    """Unitless inputs for every block: the couplings, losses and heat capacity of its eight cells, and the standard weights."""
    root = lambda v: v.sign() * (v.abs() + 1e-12).sqrt().sqrt()
    c = C[:, 13:14]
    entries = [t for t in (SEVEN if finest else range(27)) if t != 13]
    size = 0.3 * (c / mass.mean((1, 2, 3), keepdim=True)[:, None]).log10()  # How far heat spreads in one step, in cells.
    cells = torch.cat([root(C[:, entries] / c), root(loss[:, None] / c), root(mass[:, None] / c), size], 1)
    b, k = cells.shape[:2]
    return torch.cat([split(cells.flatten(0, 1)).unflatten(0, (b, k)).flatten(1, 2), root(W)], 1)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv3d(width, width, 3, padding=1), nn.ReLU(), nn.Conv3d(width, width, 1))

    def forward(self, x):
        return x + self.body(x)


SIZES = {"constant": (0, 0), "small": (32, 0), "light": (24, 1), "medium": (32, 2), "large": (64, 3)}
LEARN = ("settings", "smoother", "transfer", "both")


def body(inputs: int, width: int, blocks: int) -> nn.Sequential:
    middle = [Residual(width) for _ in range(blocks)] or [nn.ReLU(), nn.Conv3d(width, width, 1)]
    net = nn.Sequential(nn.Conv3d(inputs, width, 1), *middle, nn.ReLU(), nn.Conv3d(width, len(PAIRS) + RELAX, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Designer(nn.Module):
    """size and learn are as in composite.network. One net serves the finest grid and one all coarser grids."""

    def __init__(self, size: str = "medium", learn: str = "both", relax: float = 1.0):
        super().__init__()
        self.settings = dict(size=size, learn=learn, relax=relax)
        self.learn, self.base = learn, math.log(relax / (2 - relax))
        width, blocks = SIZES[size]
        if width:
            self.nets = nn.ModuleList(body(inputs * 8 + len(PAIRS), width, blocks) for inputs in (9, 29))
        else:
            self.constants = nn.Parameter(torch.zeros(2, len(PAIRS) + RELAX))

    def forward(self, C, mass, loss, W, k):
        if self.settings["size"] == "constant":
            raw = self.constants[min(k, 1)][None, :, None, None, None].expand(W.shape[0], -1, *W.shape[-3:]).to(W.dtype)
        else:
            net = self.nets[min(k, 1)]
            raw = net(pictures(C, mass, loss, W, k == 0).to(next(net.parameters()).dtype)).to(W.dtype)
        relax = raw[:, len(PAIRS):]
        if self.learn == "settings":
            relax = relax.mean((1, 2, 3, 4), keepdim=True).expand_as(relax)
        elif self.learn == "transfer":
            relax = torch.zeros_like(relax)
        return (reweigh(W, raw[:, :len(PAIRS)]) if self.learn in ("transfer", "both") else W), relaxations(relax, self.base)


def design(designer: Designer):
    """A choose function for composite.kernels3.box_setup that writes the network's weights and returns its relaxations."""
    @torch.no_grad()
    def choose(k, C, mass, loss, W):
        inner = lambda v: torch.from_numpy(v[1:-1, 1:-1, 1:-1])
        now = torch.stack([inner(W)[a::2, b::2, c::2, q] for kind, q in PAIRS for a, b, c in [bits(kind)]])[None]
        new, relax = designer(inner(C).permute(3, 0, 1, 2)[None], inner(mass)[None], inner(loss)[None], now, k)
        for (kind, q), v in zip(PAIRS, new[0].numpy()):
            a, b, c = bits(kind)
            W[1 + a:-1:2, 1 + b:-1:2, 1 + c:-1:2, q] = v
        return relax[0].numpy()
    return choose
