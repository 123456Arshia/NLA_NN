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

from heat.fast import dot, jit, product, residual

# Box multigrid: set-up ------------------------------------------------------------------------


@jit
def interpolation(c, e, s, se, sw, lump, W):
    """The standard weights. lump leaves the row sum out of the divisor, so weights add up to one."""
    m = W.shape[0] - 2
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            i, j = 2 * I - 1, 2 * J
            west = e[i, j - 1] + se[i - 1, j - 1] + sw[i, j]
            east = e[i, j] + sw[i - 1, j + 1] + se[i, j]
            total = west + east if lump else c[i, j] - s[i - 1, j] - s[i, j]
            total = max(total, 1e-300)
            W[I, J, 0], W[I, J, 1] = west / total, east / total
            i, j = 2 * I, 2 * J - 1
            north = s[i - 1, j] + se[i - 1, j - 1] + sw[i - 1, j + 1]
            south = s[i, j] + sw[i, j] + se[i, j]
            total = north + south if lump else c[i, j] - e[i, j - 1] - e[i, j]
            total = max(total, 1e-300)
            W[I, J, 2], W[I, J, 3] = north / total, south / total
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            i, j = 2 * I, 2 * J
            n, s_, w, e_ = s[i - 1, j], s[i, j], e[i, j - 1], e[i, j]
            nw, ne, sw_, se_ = se[i - 1, j - 1], sw[i - 1, j + 1], sw[i, j], se[i, j]
            total = n + s_ + w + e_ + nw + ne + sw_ + se_ if lump else c[i, j]
            total = 1.0 / max(total, 1e-300)
            right = J + 1 if J < m else J + 1
            W[I, J, 4] = (nw + n * W[I, J, 0] + w * W[I, J, 2]) * total
            W[I, J, 5] = (ne + n * W[I, J, 1] + e_ * W[I, right, 2]) * total
            W[I, J, 6] = (sw_ + w * W[I, J, 3] + s_ * W[I + 1, J, 0]) * total
            W[I, J, 7] = (se_ + e_ * W[I, right, 3] + s_ * W[I + 1, J, 1]) * total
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
def parents(W, i, j, where, weight):
    """The kept cells that fine cell (i, j) takes from. Returns how many."""
    I, J = (i + 1) // 2, (j + 1) // 2
    if i % 2 == 1:
        where[0, 0], where[0, 1] = I, J
        if j % 2 == 1:
            weight[0] = 1.0
            return 1
        where[1, 0], where[1, 1] = I, J + 1
        weight[0], weight[1] = W[I, J, 0], W[I, J, 1]
        return 2
    where[0, 0], where[0, 1] = I, J
    if j % 2 == 1:
        where[1, 0], where[1, 1] = I + 1, J
        weight[0], weight[1] = W[I, J, 2], W[I, J, 3]
        return 2
    where[1, 0], where[1, 1] = I, J + 1
    where[2, 0], where[2, 1] = I + 1, J
    where[3, 0], where[3, 1] = I + 1, J + 1
    for q in range(4):
        weight[q] = W[I, J, 4 + q]
    return 4


@jit
def galerkin(c, e, s, se, sw, W, C, E, S, SE, SW):
    n = c.shape[0] - 2
    at, wt, to, wo = np.zeros((4, 2), np.int64), np.zeros(4), np.zeros((4, 2), np.int64), np.zeros(4)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            count = parents(W, i, j, at, wt)
            # Each coupling is visited once and stands for itself and its mirror image.
            for g in range(5):
                if g == 0:
                    a, k, l = c[i, j], i, j
                elif g == 1:
                    a, k, l = -e[i, j], i, j + 1
                elif g == 2:
                    a, k, l = -s[i, j], i + 1, j
                elif g == 3:
                    a, k, l = -se[i, j], i + 1, j + 1
                else:
                    a, k, l = -sw[i, j], i + 1, j - 1
                if a == 0.0:
                    continue
                if g == 0:
                    for p in range(count):
                        for q in range(count):
                            add(C, E, S, SE, SW, at[p, 0], at[p, 1], at[q, 0], at[q, 1], a * wt[p] * wt[q])
                    continue
                other = parents(W, k, l, to, wo)
                for p in range(count):
                    for q in range(other):
                        v = a * wt[p] * wo[q]
                        add(C, E, S, SE, SW, at[p, 0], at[p, 1], to[q, 0], to[q, 1], v)
                        add(C, E, S, SE, SW, to[q, 0], to[q, 1], at[p, 0], at[p, 1], v)


@jit
def add(C, E, S, SE, SW, I, J, K, L, v):
    """Adds v to entry (I, J), (K, L). The lower half is dropped, because the matrix is symmetric."""
    if K == I:
        if L == J:
            C[I, J] += v
        elif L == J + 1:
            E[I, J] -= v
    elif K == I + 1:
        if L == J:
            S[I, J] -= v
        elif L == J + 1:
            SE[I, J] -= v
        elif L == J - 1:
            SW[I, J] -= v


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


def box_setup(d, e, s, relax=1.0, lump=False, sweeps=1, cycles=1, smallest=8, weights=None, relaxations=None):
    """weights and relaxations are lists with one entry per level, and replace the standard choices."""
    c, se, sw = d, np.zeros_like(d), np.zeros_like(d)
    levels = []
    while c.shape[0] - 2 > smallest:
        n = c.shape[0] - 2
        m = (n + 1) // 2
        k = len(levels)
        W = np.zeros((m + 2, m + 2, 8))
        if weights is None:
            interpolation(c, e, s, se, sw, lump, W)
        else:
            W[1:-1, 1:-1] = weights[k]
        w = np.full_like(c, relax)
        if relaxations is not None:
            w[1:-1, 1:-1] = relaxations[k]
        levels.append((c, e, s, se, sw, over(w, c), W, np.zeros_like(c), np.zeros_like(c), np.zeros_like(c)))
        coarse = tuple(np.zeros((m + 2, m + 2)) for _ in range(5))
        galerkin(c, e, s, se, sw, W, *coarse)
        c, e, s, se, sw = coarse
    levels.append((c, e, s, se, sw, np.zeros_like(c), np.zeros((1, 1, 8)), np.zeros_like(c), np.zeros_like(c), np.zeros_like(c)))
    return tuple(levels), dense_inverse(c, e, s, se, sw), sweeps, cycles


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
    levels, inverse, sweeps, cycles = data
    last = len(levels) - 1
    levels[0][7][:] = r
    levels[0][8][:] = 0.0
    if last == 0:
        coarsest(inverse, levels[0][7], z)
        return
    visits, k, down = np.zeros(last + 1, np.int64), 0, True
    while True:
        if down:
            box_descend(levels, k, sweeps)
            k += 1
            visits[k] = 1
            if k == last:
                coarsest(inverse, levels[k][7], levels[k][8])
                down = False
        else:
            k -= 1
            box_ascend(levels, k, sweeps)
            if k == 0:
                break
            if visits[k] < cycles:  # A second visit works on what the first one left.
                visits[k] += 1
                down = True
    z[:] = levels[0][8]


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
