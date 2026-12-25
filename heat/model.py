"""The warm-start network.

The network never sees temperatures in physical units. It receives the matrix, and the residual of
the previous temperature, and returns a few directions in which to correct that temperature. A tiny
exact solve then picks the best mix of those directions:

    guess = previous + V c,   where c minimises the energy error of the guess.

Three properties hold by construction, trained or not:
  * the guess is never worse than the previous temperature, in the energy norm;
  * scaling or flipping the residual does the same to the correction, and a zero residual gives zero;
  * multiplying the matrix by a constant does not change the guess.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def apply_matrix(diag, right, down, v):
    """A v for the five-diagonal matrices of heat.equations. v may have extra channels."""
    out = diag * v
    east, south = right[..., :, :-1], down[..., :-1, :]
    out = out - F.pad(east * v[..., :, 1:], (0, 1)) - F.pad(south * v[..., 1:, :], (0, 0, 0, 1))
    return out - F.pad(east * v[..., :, :-1], (1, 0)) - F.pad(south * v[..., :-1, :], (0, 0, 1, 0))


def describe(diag, right, down):
    """Six unitless pictures of the matrix: four scaled couplings, the slack of each row, and the diagonal."""
    root = diag.sqrt()
    east = F.pad(right[..., :, :-1] / (root[..., :, :-1] * root[..., :, 1:]), (0, 1))
    south = F.pad(down[..., :-1, :] / (root[..., :-1, :] * root[..., 1:, :]), (0, 0, 0, 1))
    west, north = F.pad(east[..., :, :-1], (1, 0)), F.pad(south[..., :-1, :], (0, 0, 1, 0))
    neighbours = right + down + F.pad(right[..., :, :-1], (1, 0)) + F.pad(down[..., :-1, :], (0, 0, 1, 0))
    slack = torch.log10(((diag - neighbours) / diag).clamp_min(1e-6))
    size = torch.log10(diag)
    size = size - size.mean((-2, -1), keepdim=True)
    return torch.cat([4 * torch.cat([east, south, west, north], 1), slack / 3 + 1, size], 1)


class Mix(nn.Module):
    """Convolutions on the residual, with strengths set by the matrix. Linear in the residual."""

    def __init__(self, width: int, matrix_width: int):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.gate = nn.Conv2d(matrix_width, width, 1)
        self.last = nn.Conv2d(width, width, 3, padding=1, bias=False)

    def forward(self, v, matrix):
        return v + self.last(self.gate(matrix) * self.first(v))


class WarmStart(nn.Module):
    def __init__(self, width: int = 24, directions: int = 4, levels: int = 5):
        super().__init__()
        self.settings = dict(width=width, directions=directions, levels=levels)
        widths = [width * min(2**level, 4) for level in range(levels)]
        self.enter = nn.Conv2d(1, widths[0], 3, padding=1, bias=False)
        self.leave = nn.Conv2d(widths[0], directions, 1, bias=False)
        self.matrix_in = nn.Conv2d(6, widths[0], 3, padding=1)
        self.matrix_blocks = nn.ModuleList(nn.Conv2d(w, w, 3, padding=1) for w in widths)
        self.matrix_down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.descend = nn.ModuleList(Mix(w, w) for w in widths)
        self.ascend = nn.ModuleList(Mix(w, w) for w in widths[:-1])
        self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2, bias=False) for a, b in zip(widths, widths[1:]))
        self.grow = nn.ModuleList(nn.Conv2d(b, a, 1, bias=False) for a, b in zip(widths, widths[1:]))

    def propose(self, diag, right, down, residual):
        """The directions V. Every input has shape (batch, 1, n, n), with n a multiple of 2^(levels - 1)."""
        root = diag.sqrt()
        m, pictures = F.gelu(self.matrix_in(describe(diag, right, down))), []
        for level, block in enumerate(self.matrix_blocks):
            if level:
                m = F.gelu(self.matrix_down[level - 1](m))
            m = m + F.gelu(block(m))
            pictures.append(m)
        v, saved = self.enter(residual / root), []
        for level, mix in enumerate(self.descend):
            if level:
                v = self.shrink[level - 1](v)
            v = mix(v, pictures[level])
            saved.append(v)
        for level in reversed(range(len(self.ascend))):
            up = F.interpolate(self.grow[level](v), scale_factor=2, mode="bilinear", align_corners=False)
            v = self.ascend[level](saved[level] + up, pictures[level])
        return self.leave(v) / root

    def forward(self, diag, right, down, residual):
        """The correction to add to the previous temperature, and the energy it removes."""
        size = residual.square().mean((-2, -1), keepdim=True).sqrt()
        size = torch.where(size > 0, size, torch.ones_like(size))
        V = self.propose(diag, right, down, residual / size)
        return combine(diag, right, down, residual / size, V, size)


def combine(diag, right, down, residual, V, size):
    """Best mix of the directions: solve the small system (V'AV) c = V'r."""
    V = V / (V.square() * diag).sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-20)
    AV = apply_matrix(diag, right, down, V)
    small = torch.einsum("bixy,bjxy->bij", V, AV)
    small = 0.5 * (small + small.mT)
    ridge = 1e-5 * small.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-12
    small = small + ridge * torch.eye(V.shape[1], device=V.device, dtype=V.dtype)
    right_side = torch.einsum("bixy,bxy->bi", V, residual[:, 0])
    c = torch.linalg.solve(small, right_side)
    gain = (c * right_side).sum(1)
    return torch.einsum("bi,bixy->bxy", c, V)[:, None] * size, gain * size[:, 0, 0, 0] ** 2


def energy_error(correction, change, diag, right, down):
    """Energy error of the guess divided by that of the previous temperature."""
    error = change - correction
    square = lambda v: (v * apply_matrix(diag, right, down, v)).sum((-3, -2, -1))
    return (square(error).clamp_min(0) / square(change).clamp_min(1e-30)).sqrt()
