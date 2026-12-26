"""Box multigrid for seven-point problems on a cube, compiled. One thread, float64. The 3D version of composite.kernels.

The finest matrix is d, x, y, z as in composite.problems3. Every coarse matrix is a 27-point stencil C[i, j, k, t]:
t = 9 (a + 1) + 3 (b + 1) + (c + 1) is the entry for the cell at offset (a, b, c). C[..., 13] is the diagonal and
all others are couplings, the negatives of the matrix entries. Arrays are padded by one cell on every side.

Every second cell along each axis is kept. W[i, j, k, q] is the weight of fine cell (i, j, k) for corner q of the block of
kept cells around it. The bits 4, 2 and 1 of q say whether the corner is the next one along the first, middle and last axis.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from heat.fast import jit

OFFSETS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])


@jit
def widen(d, x, y, z, C):
    """The seven-point matrix as a 27-point stencil."""
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v = C[i, j, k]
                v[13], v[12], v[14] = d[i, j, k], x[i, j, k - 1], x[i, j, k]
                v[10], v[16], v[4], v[22] = y[i, j - 1, k], y[i, j, k], z[i - 1, j, k], z[i, j, k]


@jit
def losses(C, mass, out):
    """The heat lost through held sides: what is left of the diagonal after the couplings and the heat capacity."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v = 2 * C[i, j, k, 13]
                for t in range(27):
                    v -= C[i, j, k, t]
                v -= mass[i, j, k]
                out[i, j, k] = v if v > 1e-9 * C[i, j, k, 13] else 0.0


@jit
def interpolation(C, loss, W):
    """Operator-dependent weights. Cells between two kept cells come first, then face centres, then cube centres.

    The stencil is summed over the axes along which the cell is itself kept, as in 2D.
    """
    n = C.shape[0] - 2
    g = np.zeros(27)
    for i in range(1, n + 1, 2):
        for j in range(1, n + 1, 2):
            for k in range(1, n + 1, 2):
                W[i, j, k, 0] = 1.0
    for odd in (1, 2, 4, 3, 5, 6, 7):
        u, v, w = odd >> 2 & 1, odd >> 1 & 1, odd & 1
        for i in range(1 + u, n + 1, 2):
            for j in range(1 + v, n + 1, 2):
                for k in range(1 + w, n + 1, 2):
                    g[:] = 0.0
                    for t in range(27):
                        g[9 * (u * (t // 9 - 1) + 1) + 3 * (v * (t // 3 % 3 - 1) + 1) + w * (t % 3 - 1) + 1] += C[i, j, k, t]
                    total, size, out = loss[i, j, k], 0.0, W[i, j, k]
                    for t in range(27):
                        if t == 13 or g[t] == 0.0:
                            continue
                        a, b, c = t // 9 - 1, t // 3 % 3 - 1, t % 3 - 1
                        total += g[t]
                        size += abs(g[t])
                        ahead = 4 * (a == 1) + 2 * (b == 1) + (c == 1)
                        for q in range(8):
                            if W[i + a, j + b, k + c, q] != 0.0:
                                out[q | ahead] += g[t] * W[i + a, j + b, k + c, q]
                    scale = 1.0 / max(total, size, 1e-12 * C[i, j, k, 13])
                    for q in range(8):
                        out[q] *= scale


@jit
def galerkin(C, W, D):
    """D = P'CP."""
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                for t in range(27):
                    v = C[i, j, k, t]
                    if v == 0.0:
                        continue
                    if t != 13:
                        v = -v
                    a, b, c = i + t // 9 - 1, j + t // 3 % 3 - 1, k + t % 3 - 1
                    for q in range(8):
                        left = W[i, j, k, q] * v
                        if left == 0.0:
                            continue
                        I, J, K = (i + 1) // 2 + (q >> 2), (j + 1) // 2 + (q >> 1 & 1), (k + 1) // 2 + (q & 1)
                        for p in range(8):
                            right = W[a, b, c, p]
                            if right != 0.0:
                                s = (9 * ((a + 1) // 2 + (p >> 2) - I + 1) + 3 * ((b + 1) // 2 + (p >> 1 & 1) - J + 1)
                                     + (c + 1) // 2 + (p & 1) - K + 1)
                                D[I, J, K, s] += left * right
    for I in range(1, n // 2 + 1):
        for J in range(1, n // 2 + 1):
            for K in range(1, n // 2 + 1):
                for s in range(27):
                    if s != 13:
                        D[I, J, K, s] = -D[I, J, K, s]


@jit
def restrict(W, r, F):
    """F = P'r. Goes block by block, and skips the weights that are always zero."""
    m = (r.shape[0] - 2) // 2
    F[:] = 0.0
    for I in range(1, m + 1):
        i = 2 * I - 1
        for J in range(1, m + 1):
            j = 2 * J - 1
            for K in range(1, m + 1):
                k = 2 * K - 1
                a, b, c = r[i, j, k + 1], r[i, j + 1, k], r[i + 1, j, k]
                d, e, f, g = r[i, j + 1, k + 1], r[i + 1, j, k + 1], r[i + 1, j + 1, k], r[i + 1, j + 1, k + 1]
                A, B, C = W[i, j, k + 1], W[i, j + 1, k], W[i + 1, j, k]
                D, E, G, H = W[i, j + 1, k + 1], W[i + 1, j, k + 1], W[i + 1, j + 1, k], W[i + 1, j + 1, k + 1]
                F[I, J, K] += r[i, j, k] + A[0] * a + B[0] * b + C[0] * c + D[0] * d + E[0] * e + G[0] * f + H[0] * g
                F[I, J, K + 1] += A[1] * a + D[1] * d + E[1] * e + H[1] * g
                F[I, J + 1, K] += B[2] * b + D[2] * d + G[2] * f + H[2] * g
                F[I + 1, J, K] += C[4] * c + E[4] * e + G[4] * f + H[4] * g
                F[I, J + 1, K + 1] += D[3] * d + H[3] * g
                F[I + 1, J, K + 1] += E[5] * e + H[5] * g
                F[I + 1, J + 1, K] += G[6] * f + H[6] * g
                F[I + 1, J + 1, K + 1] += H[7] * g


@jit
def prolong(W, X, x):
    """x += P X."""
    m = (x.shape[0] - 2) // 2
    for I in range(1, m + 1):
        i = 2 * I - 1
        for J in range(1, m + 1):
            j = 2 * J - 1
            for K in range(1, m + 1):
                k = 2 * K - 1
                a, b, c, d = X[I, J, K], X[I, J, K + 1], X[I, J + 1, K], X[I, J + 1, K + 1]
                e, f, g, h = X[I + 1, J, K], X[I + 1, J, K + 1], X[I + 1, J + 1, K], X[I + 1, J + 1, K + 1]
                x[i, j, k] += a
                w = W[i, j, k + 1]
                x[i, j, k + 1] += w[0] * a + w[1] * b
                w = W[i, j + 1, k]
                x[i, j + 1, k] += w[0] * a + w[2] * c
                w = W[i + 1, j, k]
                x[i + 1, j, k] += w[0] * a + w[4] * e
                w = W[i, j + 1, k + 1]
                x[i, j + 1, k + 1] += w[0] * a + w[1] * b + w[2] * c + w[3] * d
                w = W[i + 1, j, k + 1]
                x[i + 1, j, k + 1] += w[0] * a + w[1] * b + w[4] * e + w[5] * f
                w = W[i + 1, j + 1, k]
                x[i + 1, j + 1, k] += w[0] * a + w[2] * c + w[4] * e + w[6] * g
                w = W[i + 1, j + 1, k + 1]
                x[i + 1, j + 1, k + 1] += w[0] * a + w[1] * b + w[2] * c + w[3] * d + w[4] * e + w[5] * f + w[6] * g + w[7] * h


@jit
def seven(d, x, y, z, f, u, i, j, k):
    """The residual of one cell of the finest grid."""
    return (f[i, j, k] - d[i, j, k] * u[i, j, k] + x[i, j, k] * u[i, j, k + 1] + x[i, j, k - 1] * u[i, j, k - 1] + y[i, j, k] * u[i, j + 1, k]
            + y[i, j - 1, k] * u[i, j - 1, k] + z[i, j, k] * u[i + 1, j, k] + z[i - 1, j, k] * u[i - 1, j, k])


@jit
def half_sweep(d, x, y, z, w, f, u, colour):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1 + (i + j + colour) % 2, n + 1, 2):
                u[i, j, k] += w[i, j, k] * seven(d, x, y, z, f, u, i, j, k)


@jit
def first_sweeps(d, x, y, z, w, f, u):
    """Both half sweeps from a guess of zero. The first colour has nothing to subtract yet."""
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1 + (i + j) % 2, n + 1, 2):
                u[i, j, k] = w[i, j, k] * f[i, j, k]
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1 + (i + j + 1) % 2, n + 1, 2):
                u[i, j, k] = w[i, j, k] * (f[i, j, k] + x[i, j, k] * u[i, j, k + 1] + x[i, j, k - 1] * u[i, j, k - 1] + y[i, j, k] * u[i, j + 1, k]
                                           + y[i, j - 1, k] * u[i, j - 1, k] + z[i, j, k] * u[i + 1, j, k] + z[i - 1, j, k] * u[i - 1, j, k])


@jit
def residual(d, x, y, z, f, u, r):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                r[i, j, k] = seven(d, x, y, z, f, u, i, j, k)


@jit
def around(C, f, u, i, j, k):
    """The residual of one cell of a coarse grid."""
    v, t = f[i, j, k] - 2 * C[i, j, k, 13] * u[i, j, k], 0
    for a in range(i - 1, i + 2):
        for b in range(j - 1, j + 2):
            v += C[i, j, k, t] * u[a, b, k - 1] + C[i, j, k, t + 1] * u[a, b, k] + C[i, j, k, t + 2] * u[a, b, k + 1]
            t += 3
    return v


@jit
def sweep(C, w, f, u, backward):
    n = C.shape[0] - 2
    order = range(n, 0, -1) if backward else range(1, n + 1)
    for i in order:
        for j in order:
            for k in order:
                u[i, j, k] += w[i, j, k] * around(C, f, u, i, j, k)


@jit
def coarse_residual(C, f, u, r):
    n = C.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                r[i, j, k] = around(C, f, u, i, j, k)


@jit
def dense_inverse(C):
    n = C.shape[0] - 2
    A = np.zeros((n**3, n**3))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for t in range(27):
                    a, b, c = i + t // 9 - 1, j + t // 3 % 3 - 1, k + t % 3 - 1
                    if 0 <= a < n and 0 <= b < n and 0 <= c < n:
                        v = C[i + 1, j + 1, k + 1, t]
                        A[(i * n + j) * n + k, (a * n + b) * n + c] = v if t == 13 else -v
    return np.linalg.inv(A)


def box_setup(d, x, y, z, relax=1.0, keep="losses", cycles=1, twice_from=1, smallest=4, choose=None):
    """keep, cycles and twice_from are as in composite.kernels.box_setup.

    choose(k, C, mass, loss, W) may change the standard weights W of grid k and returns its relaxations.
    """
    empty = np.zeros((1, 1, 1))
    C = np.zeros(d.shape + (27,))
    widen(d, x, y, z, C)
    mass = np.pad(np.ones(tuple(n - 2 for n in d.shape)), 1)
    levels, fine = [], (d, x, y, z)
    while True:
        n = C.shape[0] - 2
        work = [np.zeros((n + 2,) * 3) for _ in range(3)]
        weight = np.zeros((n + 2,) * 3)
        weight[1:-1, 1:-1, 1:-1] = relax / C[1:-1, 1:-1, 1:-1, 13]
        if n <= smallest:
            levels.append((*fine, C, weight, np.zeros((1, 1, 1, 8)), *work))
            return tuple(levels), dense_inverse(C), cycles, twice_from
        loss = np.zeros((n + 2,) * 3)
        if keep != "none":
            losses(C, mass if keep == "losses" else np.zeros_like(mass), loss)
        W = np.zeros((n + 2,) * 3 + (8,))
        interpolation(C, loss, W)
        if choose:
            weight[1:-1, 1:-1, 1:-1] = choose(len(levels), C, mass, loss, W) / C[1:-1, 1:-1, 1:-1, 13]
        levels.append((*fine, C if len(levels) else np.zeros((1, 1, 1, 27)), weight, W, *work))
        D, coarse = np.zeros((n // 2 + 2,) * 3 + (27,)), np.zeros((n // 2 + 2,) * 3)
        galerkin(C, W, D)
        restrict(W, mass, coarse)
        C, mass, fine = D, np.maximum(coarse, 0.0), (empty,) * 4


@njit(fastmath=True)
def box_apply(data, r, out):
    """One V-cycle, or a W-cycle from grid twice_from downwards. Symmetric."""
    levels, inverse, cycles, twice_from = data
    last = len(levels) - 1
    levels[0][7][:] = r
    visits, k, down = np.zeros(last + 1, np.int64), 0, True
    while True:
        if down:
            d, x, y, z, C, w, W, f, u, rest = levels[k]
            if k == 0:
                first_sweeps(d, x, y, z, w, f, u)
                residual(d, x, y, z, f, u, rest)
            else:
                sweep(C, w, f, u, False)
                coarse_residual(C, f, u, rest)
            k += 1
            restrict(W, rest, levels[k][7])
            levels[k][8][:] = 0.0
            visits[k] = 1
            if k == last:
                m = levels[k][7].shape[0] - 2
                solution = np.dot(inverse, levels[k][7][1:-1, 1:-1, 1:-1].copy().reshape(m**3))
                levels[k][8][1:-1, 1:-1, 1:-1] = solution.reshape((m, m, m))
                down = False
        else:
            k -= 1
            d, x, y, z, C, w, W, f, u, rest = levels[k]
            prolong(W, levels[k + 1][8], u)
            if k == 0:
                half_sweep(d, x, y, z, w, f, u, 1)
                half_sweep(d, x, y, z, w, f, u, 0)
                out[:] = u
                return
            sweep(C, w, f, u, True)
            if k >= twice_from and visits[k] < cycles:
                visits[k] += 1
                down = True


@jit
def dot(a, b):
    n, total = a.shape[0] - 2, 0.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                total += a[i, j, k] * b[i, j, k]
    return total


@jit
def advance(d, x, y, z, h, beta, p, q):
    """p = h + beta p and q = A p. Returns p'q."""
    n, total = d.shape[0] - 2, 0.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                p[i, j, k] = h[i, j, k] + beta * p[i, j, k]
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                v = (d[i, j, k] * p[i, j, k] - x[i, j, k] * p[i, j, k + 1] - x[i, j, k - 1] * p[i, j, k - 1] - y[i, j, k] * p[i, j + 1, k]
                     - y[i, j - 1, k] * p[i, j - 1, k] - z[i, j, k] * p[i + 1, j, k] - z[i - 1, j, k] * p[i - 1, j, k])
                q[i, j, k] = v
                total += v * p[i, j, k]
    return total


@jit
def update(alpha, p, q, u, r):
    """u += alpha p and r -= alpha q. Returns r'r."""
    n, total = u.shape[0] - 2, 0.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            for k in range(1, n + 1):
                u[i, j, k] += alpha * p[i, j, k]
                v = r[i, j, k] - alpha * q[i, j, k]
                r[i, j, k] = v
                total += v * v
    return total


@njit(fastmath=True)
def simulate(d, x, y, z, loads, amplitude, start, data, guess, tol, most):
    """The whole simulation, as in composite.kernels.make_simulation."""
    steps = amplitude.shape[0]
    counts, residuals = np.zeros(steps, np.int64), np.zeros(steps)
    u, u1, u2, u3 = start.copy(), start.copy(), np.zeros_like(d), np.zeros_like(d)
    f, r, h, p, q = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
    for t in range(steps):
        order = min(guess, t)
        f[:] = u1
        for l in range(loads.shape[0]):
            f += amplitude[t, l] * loads[l]
        if order == 0:
            u[:] = u1
        elif order == 1:
            u[:] = 2 * u1 - u2
        elif order == 2:
            u[:] = 3 * (u1 - u2) + u3
        else:
            u[:] = 0.0
        whole, k = np.sqrt(dot(f, f)), 0
        while True:
            residual(d, x, y, z, f, u, r)
            size = np.sqrt(dot(r, r))
            residuals[t] = size / whole
            if size <= tol * whole or k >= most:
                break
            first, rz = True, 0.0
            while size > 0.99 * tol * whole and k < most:
                box_apply(data, r, h)
                old, rz = rz, dot(r, h)
                beta = 0.0 if first else rz / old
                first = False
                size = np.sqrt(update(rz / advance(d, x, y, z, h, beta, p, q), p, q, u, r))
                k += 1
        counts[t] = k
        u3, u2, u1, u = u2, u1, u, u3
    return counts, residuals, u1
