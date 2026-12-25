"""Compiled solvers for the five-diagonal matrices of heat.equations. One thread, no Python inside.

Every method here shares the same CG loop and the same matrix product, so their times are comparable.
Fields carry a border of zeros, so loops need no special cases at the edges of the square.
"""
from __future__ import annotations

import numpy as np
from numba import njit

jit = njit(cache=True, fastmath=True)
TINY = 1e-300


def pad(field):
    out = np.zeros((field.shape[0] + 2, field.shape[1] + 2))
    out[1:-1, 1:-1] = field
    return out


@jit
def residual(d, e, s, f, x, r):
    """r = f - A x"""
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            r[i, j] = f[i, j] - d[i, j] * x[i, j] + e[i, j] * x[i, j + 1] + e[i, j - 1] * x[i, j - 1] + s[i, j] * x[i + 1, j] + s[i - 1, j] * x[i - 1, j]


@jit
def product(d, e, s, p, q):
    """q = A p, returns p'q"""
    n, total = d.shape[0] - 2, 0.0
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            v = d[i, j] * p[i, j] - e[i, j] * p[i, j + 1] - e[i, j - 1] * p[i, j - 1] - s[i, j] * p[i + 1, j] - s[i - 1, j] * p[i - 1, j]
            q[i, j] = v
            total += v * p[i, j]
    return total


@jit
def dot(a, b):
    total = 0.0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            total += a[i, j] * b[i, j]
    return total


# Jacobi --------------------------------------------------------------------------------------

@jit
def jacobi_setup(d, e, s):
    out = np.zeros_like(d)
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            out[i, j] = 1.0 / d[i, j]
    return (out,)


@jit
def jacobi_apply(data, r, z):
    inverse = data[0]
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            z[i, j] = inverse[i, j] * r[i, j]


# Modified incomplete Cholesky, the classical choice for five-point problems ------------------

@jit
def cholesky_setup(d, e, s, relax=0.97):
    n = d.shape[0] - 2
    pivot = np.zeros_like(d)  # Inverse pivots.
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            left, up = e[i, j - 1], s[i - 1, j]
            v = d[i, j] - left * pivot[i, j - 1] * (left + relax * s[i, j - 1]) - up * pivot[i - 1, j] * (up + relax * e[i - 1, j])
            pivot[i, j] = 1.0 / v
    return pivot, e, s


@jit
def cholesky_apply(data, r, z):
    pivot, e, s = data
    n = r.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            z[i, j] = pivot[i, j] * (r[i, j] + e[i, j - 1] * z[i, j - 1] + s[i - 1, j] * z[i - 1, j])
    for i in range(n, 0, -1):
        for j in range(n, 0, -1):
            z[i, j] += pivot[i, j] * (e[i, j] * z[i, j + 1] + s[i, j] * z[i + 1, j])


# Geometric multigrid on 2 x 2 blocks ---------------------------------------------------------
# A level is (d, e, s, w, a, b, f, x, r). w holds w/d, the relaxation of each cell. a and b say how
# much a cell takes from the neighbouring block above or below, and to its left or right.

@jit
def coarsen(d, e, s, slack):
    """Blocks joined by resistances in series, which is exact for heat flow in one direction."""
    n = d.shape[0] - 2
    m = n // 2
    E, S, T = np.zeros((m + 2, m + 2)), np.zeros((m + 2, m + 2)), np.zeros((m + 2, m + 2))
    a, b = np.zeros_like(d), np.zeros_like(d)
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            i, j = 2 * I - 1, 2 * J - 1
            T[I, J] = slack[i, j] + slack[i + 1, j] + slack[i, j + 1] + slack[i + 1, j + 1]
            if J < m:
                for k in (i, i + 1):
                    here, there = 0.5 / (e[k, j] + TINY), 0.5 / (e[k, j + 2] + TINY)
                    g = 1.0 / (here + 1.0 / (e[k, j + 1] + TINY) + there)
                    E[I, J] += g
                    b[k, j + 1], b[k, j + 2] = here * g, there * g
            if I < m:
                for k in (j, j + 1):
                    here, there = 0.5 / (s[i, k] + TINY), 0.5 / (s[i + 2, k] + TINY)
                    g = 1.0 / (here + 1.0 / (s[i + 1, k] + TINY) + there)
                    S[I, J] += g
                    a[i + 1, k], a[i + 2, k] = here * g, there * g
    return E, S, T, a, b


@jit
def finish(E, S, T):
    m = E.shape[0] - 2
    D = np.zeros_like(E)
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            D[I, J] = T[I, J] + E[I, J] + E[I, J - 1] + S[I, J] + S[I - 1, J]
    return D


@jit
def slack_of(d, e, s):
    n = d.shape[0] - 2
    out = np.zeros_like(d)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            out[i, j] = max(d[i, j] - e[i, j] - e[i, j - 1] - s[i, j] - s[i - 1, j], 1e-12 * d[i, j])
    return out


@jit
def limit(a, b, d, w):
    """Weights that sum to at most one, and the relaxation divided by the diagonal."""
    n = a.shape[0] - 2
    out = np.zeros_like(d)
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            total = a[i, j] + b[i, j]
            if total > 1.0:
                a[i, j] /= total
                b[i, j] /= total
            out[i, j] = w / d[i, j]
    return out


def level(d, e, s, w, a, b):
    return d, e, s, w, a, b, np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)


@jit
def inverse_of(d, e, s):
    """Dense inverse on the coarsest grid."""
    n = d.shape[0] - 2
    A = np.zeros((n * n, n * n))
    for i in range(n):
        for j in range(n):
            k = i * n + j
            A[k, k] = d[i + 1, j + 1]
            if j + 1 < n:
                A[k, k + 1] = A[k + 1, k] = -e[i + 1, j + 1]
            if i + 1 < n:
                A[k, k + n] = A[k + n, k] = -s[i + 1, j + 1]
    return np.linalg.inv(A)


def multigrid_setup(d, e, s, w=1.0, smallest=4):
    levels, slack = [], slack_of(d, e, s)
    while d.shape[0] - 2 > smallest:
        E, S, T, a, b = coarsen(d, e, s, slack)
        levels.append(level(d, e, s, limit(a, b, d, w), a, b))
        d, e, s, slack = finish(E, S, T), E, S, T
    zero = np.zeros_like(d)
    levels.append(level(d, e, s, zero, zero, zero))
    return tuple(levels), inverse_of(d, e, s)


@jit
def sweep(d, e, s, w, f, x, colour):
    n = d.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1 + (i + 1 + colour) % 2, n + 1, 2):
            x[i, j] += w[i, j] * (f[i, j] - d[i, j] * x[i, j] + e[i, j] * x[i, j + 1] + e[i, j - 1] * x[i, j - 1] + s[i, j] * x[i + 1, j] + s[i - 1, j] * x[i - 1, j])


@jit
def first_sweep(w, f, x):
    """The red half from a zero start. The black cells are cleared."""
    n = x.shape[0] - 2
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            x[i, j] = w[i, j] * f[i, j] if (i + j) % 2 == 0 else 0.0


@jit
def restrict(a, b, r, F):
    m = F.shape[0] - 2
    F[:] = 0.0
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            for p in range(2):
                for q in range(2):
                    i, j = 2 * I - 1 + p, 2 * J - 1 + q
                    v = r[i, j]
                    F[I, J] += (1.0 - a[i, j] - b[i, j]) * v
                    F[I + 2 * p - 1, J] += a[i, j] * v
                    F[I, J + 2 * q - 1] += b[i, j] * v


@jit
def prolong(a, b, X, x):
    m = X.shape[0] - 2
    for I in range(1, m + 1):
        for J in range(1, m + 1):
            for p in range(2):
                for q in range(2):
                    i, j = 2 * I - 1 + p, 2 * J - 1 + q
                    x[i, j] += (1.0 - a[i, j] - b[i, j]) * X[I, J] + a[i, j] * X[I + 2 * p - 1, J] + b[i, j] * X[I, J + 2 * q - 1]


@jit
def multigrid_apply(data, r, z):
    levels, inverse = data
    last = len(levels) - 1
    levels[0][6][:] = r
    for k in range(last):
        d, e, s, w, a, b, f, x, rest = levels[k]
        first_sweep(w, f, x)
        sweep(d, e, s, w, f, x, 1)
        residual(d, e, s, f, x, rest)
        restrict(a, b, rest, levels[k + 1][6])
    f, x = levels[last][6], levels[last][7]
    n = f.shape[0] - 2
    for i in range(n * n):
        v = 0.0
        for j in range(n * n):
            v += inverse[i, j] * f[1 + j // n, 1 + j % n]
        x[1 + i // n, 1 + i % n] = v
    for k in range(last - 1, -1, -1):
        d, e, s, w, a, b, f, x, rest = levels[k]
        prolong(a, b, levels[k + 1][7], x)
        sweep(d, e, s, w, f, x, 1)
        sweep(d, e, s, w, f, x, 0)
    z[:] = levels[0][7]


# CG ------------------------------------------------------------------------------------------

def make_cg(apply):
    @njit(fastmath=True)
    def cg(d, e, s, f, x, data, tol, most):
        """Improves x in place. Returns the iterations and the relative residual, recomputed at the end."""
        n = d.shape[0] - 2
        r, z, p, q = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
        residual(d, e, s, f, x, r)
        whole = np.sqrt(dot(f, f))
        size, rz, k = np.sqrt(dot(r, r)), 0.0, 0
        while size > 0.99 * tol * whole and k < most:
            apply(data, r, z)
            old, rz = rz, dot(r, z)
            beta = rz / old if k else 0.0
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
        residual(d, e, s, f, x, r)
        return k, np.sqrt(dot(r, r)) / whole
    return cg


jacobi_cg = make_cg(jacobi_apply)
cholesky_cg = make_cg(cholesky_apply)
multigrid_cg = make_cg(multigrid_apply)


# The tuned multigrid: heat.tuner's small network, compiled -----------------------------------

@jit
def roots(top, scale, out):
    for j in range(out.shape[0]):
        out[j] = np.sqrt(np.sqrt(np.float32(top[j] * scale[j]) + np.float32(1e-12)))


@jit
def factors(v, out):
    """1 + v above zero and 1 / (1 - v) below it."""
    for j in range(v.shape[0]):
        out[j] = (np.float32(1) + max(v[j], np.float32(0))) / (np.float32(1) - min(v[j], np.float32(0)))


@jit
def tune(d, e, s, slack, E, S, T, a, b, net):
    """Multiplies the standard recipe by the network's factors. Returns the relaxation of each cell over its diagonal.

    Works on one row of blocks at a time, so that the compiler can use wide registers.
    """
    W1, B1, W2, B2, W3, B3 = net
    m = E.shape[0] - 2
    n = 2 * m
    x, y = np.empty((20, m), np.float32), np.empty((W1.shape[0], m), np.float32)
    z, t = np.empty((W2.shape[0], m), np.float32), np.empty((15, m), np.float32)
    line, move, up, side = np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32)
    scale = np.empty(n)
    g = np.empty((3, m), np.float32)
    w = np.empty_like(d)
    w[0], w[-1], w[:, 0], w[:, -1] = 0.0, 0.0, 0.0, 0.0
    for I in range(1, m + 1):
        for half in range(2):
            i = 2 * I - 1 + half
            for j in range(n):
                scale[j] = 1.0 / d[i, j + 1]
            tops = (e[i, 1:-1], s[i, 1:-1], e[i, :-2], s[i - 1, 1:-1], slack[i, 1:-1])
            for k in range(5):
                roots(tops[k], scale, line)
                left, right = x[4 * k + 2 * half], x[4 * k + 2 * half + 1]
                for J in range(m):
                    left[J], right[J] = line[2 * J], line[2 * J + 1]
        np.dot(W1, x, y)
        for k in range(y.shape[0]):
            row = y[k]
            for J in range(m):
                row[J] = max(row[J] + B1[k], np.float32(0))
        np.dot(W2, y, z)
        for k in range(z.shape[0]):
            row = z[k]
            for J in range(m):
                row[J] = max(row[J] + B2[k], np.float32(0))
        np.dot(W3, z, t)
        for k in range(15):
            row = t[k]
            for J in range(m):
                row[J] += B3[k]
        for k in range(3):
            factors(t[k], g[k])
        for J in range(m):
            E[I, J + 1] *= g[0, J]
            S[I, J + 1] *= g[1, J]
            T[I, J + 1] *= g[2, J]
        for half in range(2):
            i, c = 2 * I - 1 + half, 2 * half
            for J in range(m):
                move[2 * J], move[2 * J + 1] = t[3 + c, J], t[4 + c, J]
                up[2 * J], up[2 * J + 1] = t[7 + c, J], t[8 + c, J]
                side[2 * J], side[2 * J + 1] = t[11 + c, J], t[12 + c, J]
            factors(up, up)
            factors(side, side)
            for j in range(n):
                p, q = a[i, j + 1] * up[j], b[i, j + 1] * side[j]
                shrink = 1.0 / max(p + q, 1.0)
                a[i, j + 1], b[i, j + 1] = p * shrink, q * shrink
                w[i, j + 1] = (1.0 + move[j] / (np.float32(1) + abs(move[j]))) / d[i, j + 1]
    return w


def compiled(net):
    """The weights of a heat.tuner.Tuner in the form that tuned_setup takes: one network for the finest grid, one for the rest."""
    if not net.settings["width"]:
        zero, constants = np.zeros((1, 20), np.float32), net.constants.detach().numpy().astype(np.float32)
        same = zero, zero[0, :1].copy(), zero[:, :1].copy(), zero[0, :1].copy(), np.zeros((15, 1), np.float32), constants.copy()
        return same, same
    result = []
    for part in (net.fine, net.coarse):
        arrays = []
        for k in (0, 2, 4):
            weight = part[k].weight.detach().numpy().astype(np.float32)
            arrays += [np.ascontiguousarray(weight.reshape(weight.shape[:2])), part[k].bias.detach().numpy().astype(np.float32)]
        result.append(tuple(arrays))
    return tuple(result)


def tuned_setup(d, e, s, nets, smallest=4):
    levels, slack = [], slack_of(d, e, s)
    while d.shape[0] - 2 > smallest:
        E, S, T, a, b = coarsen(d, e, s, slack)
        w = tune(d, e, s, slack, E, S, T, a, b, nets[bool(levels)])
        levels.append(level(d, e, s, w, a, b))
        d, e, s, slack = finish(E, S, T), E, S, T
    zero = np.zeros_like(d)
    levels.append(level(d, e, s, zero, zero, zero))
    return tuple(levels), inverse_of(d, e, s)
