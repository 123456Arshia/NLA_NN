"""Compiled multigrid conditioners and the time-stepping loop. One thread, float64.

Stencils of the box multigrid are stored as five padded arrays: the diagonal c and the couplings to the
right (e), down (s), down-right (se) and down-left (sw). Couplings are the negatives of the matrix entries.

Box multigrid keeps every second cell. The cells in between interpolate from their kept neighbours with
weights taken from the matrix, and each coarse matrix is the Galerkin product P'AP. For the block of
fine cells whose first cell is kept, W[I, J] holds the eight weights
    0, 1: cell to the right, from the left and right        2, 3: cell below, from above and below
    4..7: diagonal cell, from the four corners in reading order.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from heat.fast import coarsen, dot, finish, inverse_of, jit, level, limit, product, residual

# Box multigrid: set-up ------------------------------------------------------------------------


@jit
def row_sums(c, e, s, se, sw, out):
    """What is left of the diagonal after all couplings: heat capacity plus losses through held sides."""
    n = c.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            v = c[i, j] - e[i, j - 1] - e[i, j] - s[i - 1, j] - s[i, j] - se[i, j] - se[i - 1, j - 1] - sw[i, j] - sw[i - 1, j + 1]
            out[i, j] = v if v > 1e-10 * c[i, j] else 0.0  # Below this it is rounding.


@jit
def losses(sums, mass, c, out):
    n = c.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            v = sums[i, j] - mass[i, j]
            out[i, j] = v if v > 1e-9 * c[i, j] else 0.0


@jit
def interpolation(c, e, s, se, sw, keep, W):
    """The standard weights. keep is the part of each row sum that counts in the divisor.

    Keeping none makes the weights of every cell add up to one. Keeping all of it is the textbook choice for a
    steady problem. Keeping only the losses through held sides leaves out the heat capacity.
    """
    m = W.shape[0] - 2
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            i, j = 2 * I - 1, 2 * J
            west = e[i, j - 1] + se[i - 1, j - 1] + sw[i, j]
            east = e[i, j] + sw[i - 1, j + 1] + se[i, j]
            total = max(west + east + keep[i, j], abs(west) + abs(east), 1e-12 * c[i, j])
            W[I, J, 0], W[I, J, 1] = west / total, east / total
            i, j = 2 * I, 2 * J - 1
            north = s[i - 1, j] + se[i - 1, j - 1] + sw[i - 1, j + 1]
            south = s[i, j] + sw[i, j] + se[i, j]
            total = max(north + south + keep[i, j], abs(north) + abs(south), 1e-12 * c[i, j])
            W[I, J, 2], W[I, J, 3] = north / total, south / total
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            i, j = 2 * I, 2 * J
            n, s_, w, e_ = s[i - 1, j], s[i, j], e[i, j - 1], e[i, j]
            nw, ne, sw_, se_ = se[i - 1, j - 1], sw[i - 1, j + 1], sw[i, j], se[i, j]
            size = abs(n) + abs(s_) + abs(w) + abs(e_) + abs(nw) + abs(ne) + abs(sw_) + abs(se_)
            total = 1.0 / max(n + s_ + w + e_ + nw + ne + sw_ + se_ + keep[i, j], size, 1e-12 * c[i, j])
            W[I, J, 4] = (nw + n * W[I, J, 0] + w * W[I, J, 2]) * total
            W[I, J, 5] = (ne + n * W[I, J, 1] + e_ * W[I, J + 1, 2]) * total
            W[I, J, 6] = (sw_ + w * W[I, J, 3] + s_ * W[I + 1, J, 0]) * total
            W[I, J, 7] = (se_ + e_ * W[I, J + 1, 3] + s_ * W[I + 1, J, 1]) * total
    # Kept cells outside the square do not exist.
    for J in range(m + 2):
        W[0, J] = 0.0
        W[m + 1, J] = 0.0
        W[m, J, 3] = W[m, J, 6] = W[m, J, 7] = 0.0
    for I in range(m + 2):
        W[I, 0] = 0.0
        W[I, m + 1] = 0.0
        W[I, m, 1] = W[I, m, 5] = W[I, m, 7] = 0.0


@jit
def pictures(c, e, s, se, sw, mass, loss, W, X, share):
    """What the network sees, as in composite.network.pictures, and the heat capacity over the three divisors of each block."""
    n, m = c.shape[0] - 2, W.shape[0] - 2
    typical = 0.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            typical += mass[i, j]
    typical /= n * n
    near = np.zeros(10)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            I, J, part = (i - 1) // 2, (j - 1) // 2, 2 * ((i - 1) % 2) + (j - 1) % 2
            near[0], near[1], near[2], near[3] = e[i, j - 1], e[i, j], s[i - 1, j], s[i, j]
            near[4], near[5], near[6], near[7] = se[i - 1, j - 1], sw[i - 1, j + 1], sw[i, j], se[i, j]
            near[8], near[9] = loss[i, j], mass[i, j]
            scale = 1.0 / c[i, j]
            for k in range(10):
                v = near[k] * scale
                X[I, J, 4 * k + part] = np.copysign(np.sqrt(np.sqrt(abs(v) + 1e-12)), v) if v != 0.0 else 0.0
            X[I, J, 40 + part] = 0.3 * np.log10(c[i, j] / typical)
            if part:
                if part == 1:
                    first, second = near[0] + near[4] + near[6], near[1] + near[5] + near[7]
                    total = max(first + second + near[8], abs(first) + abs(second))
                elif part == 2:
                    first, second = near[2] + near[4] + near[5], near[3] + near[6] + near[7]
                    total = max(first + second + near[8], abs(first) + abs(second))
                else:
                    first = second = 0.0
                    for k in range(8):
                        first += near[k]
                        second += abs(near[k])
                    total = max(first + near[8], second)
                share[I, J, part - 1] = near[9] / max(total, 1e-12 * c[i, j])
    for I in range(m):
        for J in range(m):
            for k in range(8):
                v = W[I + 1, J + 1, k]
                X[I, J, 44 + k] = np.copysign(np.sqrt(np.sqrt(abs(v) + 1e-12)), v) if v != 0.0 else 0.0


@jit
def reweigh(W, grow, keep, share):
    """Multiply the weights by grow, keeping the sum of their sizes, then let the heat capacity shrink them."""
    m = W.shape[0] - 2
    for I in range(m):
        for J in range(m):
            for k, (a, b) in enumerate(((0, 2), (2, 4), (4, 8))):
                old = new = 0.0
                for q in range(a, b):
                    v = W[I + 1, J + 1, q]
                    old += abs(v)
                    v *= grow[I, J, q]
                    new += abs(v)
                    W[I + 1, J + 1, q] = v
                factor = (old / new if new > 1e-30 else 1.0) / (1.0 + share[I, J, k] * max(keep[I, J, k], 0.0))
                for q in range(a, b):
                    W[I + 1, J + 1, q] *= factor


@jit
def pattern(W, I, J, p):
    """The 3 x 3 fine values that a one at kept cell (I, J) spreads to."""
    p[0, 0], p[0, 1], p[0, 2] = W[I - 1, J - 1, 7], W[I - 1, J, 3], W[I - 1, J, 6]
    p[1, 0], p[1, 1], p[1, 2] = W[I, J - 1, 1], 1.0, W[I, J, 0]
    p[2, 0], p[2, 1], p[2, 2] = W[I, J - 1, 5], W[I, J, 2], W[I, J, 4]


@jit
def galerkin(c, e, s, se, sw, W, C, E, S, SE, SW):
    """P'AP, one column at a time. y holds A times a column on the 5 x 5 cells that it can reach."""
    m = W.shape[0] - 2
    p, q, y = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((5, 5))
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            pattern(W, I, J, p)
            y[:] = 0.0
            for a in range(3):
                for b in range(3):
                    v = p[a, b]
                    if v == 0.0:
                        continue
                    i, j = 2 * I - 2 + a, 2 * J - 2 + b
                    y[a + 1, b + 1] += c[i, j] * v
                    y[a + 1, b + 2] -= e[i, j] * v
                    y[a + 1, b] -= e[i, j - 1] * v
                    y[a + 2, b + 1] -= s[i, j] * v
                    y[a, b + 1] -= s[i - 1, j] * v
                    y[a + 2, b + 2] -= se[i, j] * v
                    y[a, b] -= se[i - 1, j - 1] * v
                    y[a + 2, b] -= sw[i, j] * v
                    y[a, b + 2] -= sw[i - 1, j + 1] * v
            total = 0.0
            for a in range(3):
                for b in range(3):
                    total += p[a, b] * y[a + 1, b + 1]
            C[I, J] = total
            if J < m:
                pattern(W, I, J + 1, q)
                E[I, J] = -(q[0, 0] * y[1, 3] + q[1, 0] * y[2, 3] + q[2, 0] * y[3, 3] + q[0, 1] * y[1, 4] + q[1, 1] * y[2, 4] + q[2, 1] * y[3, 4])
            if I < m:
                pattern(W, I + 1, J, q)
                S[I, J] = -(q[0, 0] * y[3, 1] + q[0, 1] * y[3, 2] + q[0, 2] * y[3, 3] + q[1, 0] * y[4, 1] + q[1, 1] * y[4, 2] + q[1, 2] * y[4, 3])
                if J < m:
                    pattern(W, I + 1, J + 1, q)
                    SE[I, J] = -(q[0, 0] * y[3, 3] + q[0, 1] * y[3, 4] + q[1, 0] * y[4, 3] + q[1, 1] * y[4, 4])
                if J > 1:
                    pattern(W, I + 1, J - 1, q)
                    SW[I, J] = -(q[0, 2] * y[3, 1] + q[0, 1] * y[3, 0] + q[1, 2] * y[4, 1] + q[1, 1] * y[4, 0])


@jit
def dense_inverse(c, e, s, se, sw):
    n = c.shape[0] - 2
    A = np.zeros((n * n, n * n))
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            k = (i - 1) * n + j - 1
            A[k, k] = c[i, j]
            if j < n:
                A[k, k + 1] = A[k + 1, k] = -e[i, j]
            if i < n:
                A[k, k + n] = A[k + n, k] = -s[i, j]
                if j < n:
                    A[k, k + n + 1] = A[k + n + 1, k] = -se[i, j]
                if j > 1:
                    A[k, k + n - 1] = A[k + n - 1, k] = -sw[i, j]
    return np.linalg.inv(A)


@jit
def over(w, c):
    out = np.zeros_like(c)
    n = c.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            out[i, j] = w[i, j] / c[i, j]
    return out


def box_setup(d, e, s, relax=1.0, coarse_relax=None, keep="losses", sweeps=1, coarse_sweeps=None, cycles=1, twice_from=1,
              smallest=8, weights=None, relaxations=None, choose=None):
    """weights and relaxations are lists with one entry per level, and replace the standard choices.

    keep is "none", "losses" or "all", see interpolation. The heat capacity of every fine cell is one.
    choose(k, stencil, mass, loss, W) may instead change the standard weights W of level k and return its relaxations.
    cycles = 2 visits every level from twice_from downwards twice. With twice_from = 1 that is a W-cycle.
    """
    c, se, sw = d, np.zeros_like(d), np.zeros_like(d)
    levels, mass = [], np.zeros_like(d)
    mass[1:-1, 1:-1] = 1.0
    while c.shape[0] - 2 > smallest:
        m = (c.shape[0] - 1) // 2
        k = len(levels)
        W = np.zeros((m + 2, m + 2, 8))
        if weights is None:
            kept = np.zeros_like(c)
            if keep != "none":
                row_sums(c, e, s, se, sw, kept)
            if keep == "losses":
                losses(kept, mass, c, kept)
            interpolation(c, e, s, se, sw, kept, W)
            picked = choose(k, (c, e, s, se, sw), mass, kept, W) if choose else None
            if keep == "losses":
                fine, mass = mass, np.zeros((m + 2, m + 2))
                box_restrict(W, fine, mass)
                mass = np.maximum(mass, 0.0)  # Negative weights can make it negative.
        else:
            W[1:-1, 1:-1], picked = weights[k], None
        w = np.full_like(c, coarse_relax if k and coarse_relax else relax)
        if relaxations is not None:
            w[1:-1, 1:-1] = relaxations[k]
        elif picked is not None:
            w[1:-1, 1:-1] = picked
        levels.append((c, e, s, se, sw, over(w, c), W, np.zeros_like(c), np.zeros_like(c), np.zeros_like(c)))
        coarse = tuple(np.zeros((m + 2, m + 2)) for _ in range(5))
        galerkin(c, e, s, se, sw, W, *coarse)
        c, e, s, se, sw = coarse
    levels.append((c, e, s, se, sw, np.zeros_like(c), np.zeros((1, 1, 8)), np.zeros_like(c), np.zeros_like(c), np.zeros_like(c)))
    return tuple(levels), dense_inverse(c, e, s, se, sw), sweeps, coarse_sweeps or sweeps, cycles, twice_from


# Box multigrid: one cycle ---------------------------------------------------------------------

@jit
def half_sweep(d, e, s, w, f, x, colour):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1 + (i + 1 + colour) % 2, n + 1, 2):
            x[i, j] += w[i, j] * (f[i, j] - d[i, j] * x[i, j] + e[i, j] * x[i, j + 1] + e[i, j - 1] * x[i, j - 1] + s[i, j] * x[i + 1, j] + s[i - 1, j] * x[i - 1, j])


@jit
def nine(c, e, s, se, sw, f, x, i, j):
    return (f[i, j] - c[i, j] * x[i, j] + e[i, j] * x[i, j + 1] + e[i, j - 1] * x[i, j - 1] + s[i, j] * x[i + 1, j] + s[i - 1, j] * x[i - 1, j]
            + se[i, j] * x[i + 1, j + 1] + se[i - 1, j - 1] * x[i - 1, j - 1] + sw[i, j] * x[i + 1, j - 1] + sw[i - 1, j + 1] * x[i - 1, j + 1])


@jit
def forward(c, e, s, se, sw, w, f, x):
    n = c.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            x[i, j] += w[i, j] * nine(c, e, s, se, sw, f, x, i, j)


@jit
def backward(c, e, s, se, sw, w, f, x):
    n = c.shape[0] - 2
    for i in range(n, 0, -1):
        for j in range(n, 0, -1):
            x[i, j] += w[i, j] * nine(c, e, s, se, sw, f, x, i, j)


@jit
def residual_nine(c, e, s, se, sw, f, x, r):
    n = c.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            r[i, j] = nine(c, e, s, se, sw, f, x, i, j)


@jit
def box_restrict(W, r, F):
    m, n = W.shape[0] - 2, r.shape[0] - 2
    F[:] = 0.0
    for I in range(1, m + 1):
        i = 2 * I - 1
        for J in range(1, m + 1):
            j = 2 * J - 1
            w = W[I, J]
            a, b = r[i, j + 1], r[i + 1, j]
            g = r[i + 1, j + 1]
            F[I, J] += r[i, j] + w[0] * a + w[2] * b + w[4] * g
            F[I, J + 1] += w[1] * a + w[5] * g
            F[I + 1, J] += w[3] * b + w[6] * g
            F[I + 1, J + 1] += w[7] * g


@jit
def box_prolong(W, X, x):
    m = W.shape[0] - 2
    for I in range(1, m + 1):
        i = 2 * I - 1
        for J in range(1, m + 1):
            j = 2 * J - 1
            w = W[I, J]
            a, b, p, q = X[I, J], X[I, J + 1], X[I + 1, J], X[I + 1, J + 1]
            x[i, j] += a
            x[i, j + 1] += w[0] * a + w[1] * b
            x[i + 1, j] += w[2] * a + w[3] * p
            x[i + 1, j + 1] += w[4] * a + w[5] * b + w[6] * p + w[7] * q


@jit
def coarsest(inverse, f, x):
    n = f.shape[0] - 2
    for i in range(n * n):
        v = 0.0
        for j in range(n * n):
            v += inverse[i, j] * f[1 + j // n, 1 + j % n]
        x[1 + i // n, 1 + i % n] = v


@njit(fastmath=True)
def box_descend(levels, k, sweeps):
    c, e, s, se, sw, w, W, f, x, r = levels[k]
    for _ in range(sweeps):
        if k == 0:
            half_sweep(c, e, s, w, f, x, 0)
            half_sweep(c, e, s, w, f, x, 1)
        else:
            forward(c, e, s, se, sw, w, f, x)
    if k == 0:
        residual(c, e, s, f, x, r)
    else:
        residual_nine(c, e, s, se, sw, f, x, r)
    box_restrict(W, r, levels[k + 1][7])
    levels[k + 1][8][:] = 0.0


@njit(fastmath=True)
def box_ascend(levels, k, sweeps):
    c, e, s, se, sw, w, W, f, x, r = levels[k]
    box_prolong(W, levels[k + 1][8], x)
    if k == 0:
        for _ in range(sweeps):
            half_sweep(c, e, s, w, f, x, 1)
            half_sweep(c, e, s, w, f, x, 0)
    else:
        for _ in range(sweeps):
            backward(c, e, s, se, sw, w, f, x)


@njit(fastmath=True)
def box_apply(data, r, z):
    """A V-cycle, or with cycles = 2 a W-cycle, written with a counter for each level instead of recursion."""
    levels, inverse, sweeps, coarse_sweeps, cycles, twice_from = data
    last = len(levels) - 1
    levels[0][7][:] = r
    levels[0][8][:] = 0.0
    if last == 0:
        coarsest(inverse, levels[0][7], z)
        return
    visits, k, down = np.zeros(last + 1, np.int64), 0, True
    while True:
        if down:
            box_descend(levels, k, coarse_sweeps if k else sweeps)
            k += 1
            visits[k] = 1
            if k == last:
                coarsest(inverse, levels[k][7], levels[k][8])
                down = False
        else:
            k -= 1
            box_ascend(levels, k, coarse_sweeps if k else sweeps)
            if k == 0:
                break
            if k >= twice_from and visits[k] < cycles:  # A second visit works on what the first one left.
                visits[k] += 1
                down = True
    z[:] = levels[0][8]


# Multigrid with coarse grids by resistances in series, from heat.fast ----------------------------

def series_setup(d, e, s, relax=1.0, smallest=4):
    """heat.fast.multigrid_setup, but a held side is twice as far from a coarse cell, so it takes half the loss per fine cell."""
    levels, mass, loss = [], np.zeros_like(d), np.zeros_like(d)
    mass[1:-1, 1:-1] = 1.0
    zero, sums = np.zeros_like(d), np.zeros_like(d)
    row_sums(d, e, s, zero, zero, sums)
    losses(sums, mass, d, loss)
    while d.shape[0] - 2 > smallest:
        E, S, M, a, b = coarsen(d, e, s, mass)
        L = coarsen(d, e, s, loss)[2] / 2
        levels.append(level(d, e, s, limit(a, b, d, relax), a, b))
        d, e, s, mass, loss = finish(E, S, M + L), E, S, M, L
    zero = np.zeros_like(d)
    levels.append(level(d, e, s, zero, zero, zero))
    return tuple(levels), inverse_of(d, e, s)


# Algebraic multigrid, on hierarchies built by PyAMG ---------------------------------------------

@jit
def csr_forward(ptr, col, val, inv, f, x):
    for i in range(f.shape[0]):
        v = f[i]
        for k in range(ptr[i], ptr[i + 1]):
            v -= val[k] * x[col[k]]
        x[i] += inv[i] * v


@jit
def csr_backward(ptr, col, val, inv, f, x):
    for i in range(f.shape[0] - 1, -1, -1):
        v = f[i]
        for k in range(ptr[i], ptr[i + 1]):
            v -= val[k] * x[col[k]]
        x[i] += inv[i] * v


@jit
def csr_product(ptr, col, val, x, y, sign, start):
    """y = start * y + sign * M x"""
    for i in range(y.shape[0]):
        v = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            v += val[k] * x[col[k]]
        y[i] = start * y[i] + sign * v


def algebraic_setup(matrix, build, relax=1.0, sweeps=1, cycles=1):
    """matrix is a SciPy matrix and build makes a PyAMG hierarchy from it."""
    np.random.seed(0)  # PyAMG estimates spectral radii with NumPy's global generator.
    found = build(matrix).levels
    parts = lambda M: (M.indptr.astype(np.int32), M.indices.astype(np.int32), M.data.astype(np.float64))
    levels = []
    for k, item in enumerate(found):
        A = item.A.tocsr()
        size = A.shape[0]
        if k + 1 < len(found):
            P, R = item.P.tocsr(), item.R.tocsr()
        else:
            P = R = A[:1]
        levels.append(parts(A) + parts(P) + parts(R) + (relax / A.diagonal(), np.zeros(size), np.zeros(size), np.zeros(size)))
    inverse = np.linalg.pinv(found[-1].A.toarray(), hermitian=True)
    return tuple(levels), np.ascontiguousarray(inverse), sweeps, cycles


@njit(fastmath=True)
def algebraic_apply(data, r, z):
    levels, inverse, sweeps, cycles = data
    last, n = len(levels) - 1, r.shape[0] - 2
    f, x = levels[0][10], levels[0][11]
    for i in range(n):
        for j in range(n):
            f[i * n + j] = r[i + 1, j + 1]
    x[:] = 0.0
    visits, k, down = np.zeros(last + 1, np.int64), 0, True
    while last:
        if down:
            ap, ac, av, pp, pc, pv, rp, rc, rv, inv, f, x, rest = levels[k]
            for _ in range(sweeps):
                csr_forward(ap, ac, av, inv, f, x)
            rest[:] = f
            csr_product(ap, ac, av, x, rest, -1.0, 1.0)
            k += 1
            csr_product(rp, rc, rv, rest, levels[k][10], 1.0, 0.0)
            levels[k][11][:] = 0.0
            visits[k] = 1
            if k == last:
                levels[k][11][:] = np.dot(inverse, levels[k][10])
                down = False
        else:
            k -= 1
            ap, ac, av, pp, pc, pv, rp, rc, rv, inv, f, x, rest = levels[k]
            csr_product(pp, pc, pv, levels[k + 1][11], x, 1.0, 1.0)
            for _ in range(sweeps):
                csr_backward(ap, ac, av, inv, f, x)
            if k == 0:
                break
            if visits[k] < cycles:
                visits[k] += 1
                down = True
    x = levels[0][11]
    for i in range(n):
        for j in range(n):
            z[i + 1, j + 1] = x[i * n + j]


# Time stepping ----------------------------------------------------------------------------------

def make_simulation(apply):
    """The whole simulation with one conditioner, compiled. Every step ends with a check of the true residual."""

    @njit(fastmath=True)
    def simulate(d, e, s, loads, amplitude, start, data, guess, tol, most):
        """guess is -1 for zero, 0 for the previous solution, 1 or 2 to extrapolate from the last 2 or 3.

        Returns the iterations and the true relative residual of every step, and the last solution.
        """
        n, steps = d.shape[0] - 2, amplitude.shape[0]
        counts, residuals = np.zeros(steps, np.int64), np.zeros(steps)
        x, u1, u2, u3 = start.copy(), start.copy(), np.zeros_like(d), np.zeros_like(d)
        f, r, z, p, q = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
        for t in range(steps):
            order = min(guess, t)
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    v = u1[i, j]
                    for l in range(loads.shape[0]):
                        v += amplitude[t, l] * loads[l, i, j]
                    f[i, j] = v
                    if order == 0:
                        x[i, j] = u1[i, j]
                    elif order == 1:
                        x[i, j] = 2 * u1[i, j] - u2[i, j]
                    elif order == 2:
                        x[i, j] = 3 * (u1[i, j] - u2[i, j]) + u3[i, j]
                    else:
                        x[i, j] = 0.0
            whole = np.sqrt(dot(f, f))
            k = 0
            while True:
                residual(d, e, s, f, x, r)
                size = np.sqrt(dot(r, r))
                residuals[t] = size / whole
                if size <= tol * whole or k >= most:
                    break
                first, rz = True, 0.0
                while size > 0.99 * tol * whole and k < most:
                    apply(data, r, z)
                    old, rz = rz, dot(r, z)
                    beta = 0.0 if first else rz / old
                    first = False
                    for i in range(1, n + 1):
                        for j in range(1, n + 1):
                            p[i, j] = z[i, j] + beta * p[i, j]
                    alpha = rz / product(d, e, s, p, q)
                    total = 0.0
                    for i in range(1, n + 1):
                        for j in range(1, n + 1):
                            x[i, j] += alpha * p[i, j]
                            v = r[i, j] - alpha * q[i, j]
                            r[i, j] = v
                            total += v * v
                    size = np.sqrt(total)
                    k += 1
            counts[t] = k
            u3, u2, u1, x = u2, u1, x, u3
        return counts, residuals, u1
    return simulate


def make_choosing_simulation(apply):
    """make_simulation with several conditioners. It tries them in turn on early steps, then keeps the fastest."""

    @njit(fastmath=True)
    def simulate(d, e, s, loads, amplitude, start, options, costs, rounds, guess, tol, most):
        """guess is -1 for zero, 0 for the previous solution, 1 or 2 to extrapolate from the last 2 or 3.

        options is a tuple of conditioners and costs the relative time of one iteration with each. Steps 0 to 2
        use the first one, because their guesses are poor. Then each option gets one step in each of the rounds.
        The winner shrinks the residual most per unit of time.
        Returns the iterations and the true relative residual of every step, the last solution and the winner.
        """
        n, steps = d.shape[0] - 2, amplitude.shape[0]
        counts, residuals = np.zeros(steps, np.int64), np.zeros(steps)
        x, u1, u2, u3 = start.copy(), start.copy(), np.zeros_like(d), np.zeros_like(d)
        f, r, z, p, q = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
        many, winner = len(options), 0
        gained, paid = np.zeros(many), np.full(many, 1e-300)
        for t in range(steps):
            trying = 3 <= t < 3 + many * rounds and many > 1
            if t == 3 + many * rounds:
                winner = int(np.argmax(gained / paid))
            now = (t - 3) % many if trying else winner
            order = min(guess, t)
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    v = u1[i, j]
                    for l in range(loads.shape[0]):
                        v += amplitude[t, l] * loads[l, i, j]
                    f[i, j] = v
                    if order == 0:
                        x[i, j] = u1[i, j]
                    elif order == 1:
                        x[i, j] = 2 * u1[i, j] - u2[i, j]
                    elif order == 2:
                        x[i, j] = 3 * (u1[i, j] - u2[i, j]) + u3[i, j]
                    else:
                        x[i, j] = 0.0
            whole = np.sqrt(dot(f, f))
            k, begin = 0, 0.0
            while True:
                residual(d, e, s, f, x, r)
                size = np.sqrt(dot(r, r))
                residuals[t] = size / whole
                if k == 0:
                    begin = size
                if size <= tol * whole or k >= most:
                    break
                first, rz = True, 0.0
                while size > 0.99 * tol * whole and k < most:
                    apply(options[now], r, z)
                    old, rz = rz, dot(r, z)
                    beta = 0.0 if first else rz / old
                    first = False
                    for i in range(1, n + 1):
                        for j in range(1, n + 1):
                            p[i, j] = z[i, j] + beta * p[i, j]
                    alpha = rz / product(d, e, s, p, q)
                    total = 0.0
                    for i in range(1, n + 1):
                        for j in range(1, n + 1):
                            x[i, j] += alpha * p[i, j]
                            v = r[i, j] - alpha * q[i, j]
                            r[i, j] = v
                            total += v * v
                    size = np.sqrt(total)
                    k += 1
            counts[t] = k
            if trying and k:
                gained[now] += np.log(begin / max(size, 1e-300))
                paid[now] += k * costs[now]
            u3, u2, u1, x = u2, u1, x, u3
        return counts, residuals, u1, winner
    return simulate
