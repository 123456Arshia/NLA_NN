import numpy as np
import pytest
import torch

from composite.baseline import BASELINE, candidates, measure
from composite.evaluate import COSTS, saving, simulate_choosing
from composite.kernels import box_apply, box_prolong, box_restrict, box_setup
from composite.network import BoxMultigrid, Chooser, Designer, cg_errors, design
from composite.problems import HELD_OUT, PATTERNS, make
from composite.train import flip, sample
from composite.verdict import judge
from heat.fast import residual

N = 32


def problem(number=0, window=N):
    return make("train", number, 256, window)


def scrambled(learn="keep"):
    """A designer with random weights, far from the standard recipe."""
    torch.manual_seed(0)
    net = Designer("medium", learn)
    for part in net.nets:
        torch.nn.init.normal_(part[-1].weight, 0, 0.3)
    return net


def stencil(p):
    A = torch.zeros(1, 5, *p.k.shape, dtype=torch.float64)
    for k, part in enumerate((p.d, p.e, p.s)):
        A[0, k] = torch.from_numpy(part[1:-1, 1:-1].copy())
    return A


def dense(apply, n):
    """The matrix of a linear map on padded n x n fields."""
    columns = []
    for k in range(n * n):
        r, z = np.zeros((n + 2, n + 2)), np.zeros((n + 2, n + 2))
        r[1 + k // n, 1 + k % n] = 1
        apply(r, z)
        columns.append(z[1:-1, 1:-1].ravel().copy())
    return np.stack(columns, 1)


@pytest.mark.parametrize("number", range(len(PATTERNS)))
def test_matrix_is_symmetric_positive_definite_with_large_jumps(number):
    p = problem(number, 24)
    A = p.matrix().toarray()
    assert np.array_equal(A, A.T)
    assert np.linalg.eigvalsh(A)[0] >= 1 - 1e-9  # Heat capacity one, plus diffusion.
    assert 1e2 <= p.contrast <= 1e6
    whole = make("train", number)
    assert whole.k.max() == 1 and np.isclose(whole.k.min(), 1 / whole.contrast)


def test_sets_do_not_share_layouts():
    seen = [make(split, 5, 64).k for split in ("train", "val", "test", "size")]
    assert all(not np.array_equal(a, b) for i, a in enumerate(seen) for b in seen[:i])
    assert make("pattern", 0, 64).pattern == HELD_OUT and HELD_OUT not in PATTERNS
    assert np.array_equal(make("val", 5, 64).d, make("val", 5, 64).d)


@pytest.mark.parametrize("name", [BASELINE, "box, keeps all, V, relax 1.0", "series, relax 1.0", "classical AMG, theta 0.25", "smoothed aggregation, theta 0.08"])
def test_every_standard_method_reaches_the_direct_solution(name):
    p = problem(1)
    setup, simulate = candidates()[name]
    amplitude = p.amplitude(4)
    counts, residuals, last = simulate(p.d, p.e, p.s, p.loads, amplitude, p.start, setup(p), 2, 1e-10, 500)
    x = p.start[1:-1, 1:-1].ravel()
    for row in amplitude:
        x = np.linalg.solve(p.matrix().toarray(), x + sum(a * load[1:-1, 1:-1].ravel() for a, load in zip(row, p.loads)))
    assert residuals.max() <= 1e-10
    assert np.linalg.norm(last[1:-1, 1:-1].ravel() - x) < 1e-6 * np.linalg.norm(x)


def test_reported_residual_is_the_true_one():
    p = problem(2)
    setup, simulate = candidates()[BASELINE]
    _, residuals, last = simulate(p.d, p.e, p.s, p.loads, p.amplitude(1), p.start, setup(p), 0, 1e-8, 500)
    b = p.start + np.einsum("l,lij->ij", p.amplitude(1)[0], p.loads)
    r = np.zeros_like(b)
    residual(p.d, p.e, p.s, b, last, r)
    assert np.isclose(np.linalg.norm(r) / np.linalg.norm(b), residuals[0], rtol=1e-6)


def test_failure_to_converge_is_reported():
    p = problem(0)
    setup, simulate = candidates()[BASELINE]
    _, residuals, _ = simulate(p.d, p.e, p.s, p.loads, p.amplitude(2), p.start, setup(p), 0, 1e-8, 1)
    assert residuals.max() > 1e-8


@pytest.mark.parametrize("net", [None, "both", "keep"])
def test_conditioner_is_symmetric_positive_definite_for_any_network(net):
    p = problem(3, 16)
    options = dict(relax=1.15)
    if net:
        weights, relaxations = design(scrambled(net), p.d, p.e, p.s)
        options = dict(weights=weights, relaxations=relaxations)
    data = box_setup(p.d, p.e, p.s, cycles=2, twice_from=1, smallest=4 if not net else 8, **options)
    M = dense(lambda r, z: box_apply(data, r, z), 16)
    assert np.allclose(M, M.T, atol=1e-10 * abs(M).max())
    assert np.linalg.eigvalsh(0.5 * (M + M.T))[0] > 0


def test_coarse_matrix_is_the_galerkin_product():
    p = problem(4)
    weights, relaxations = design(scrambled(), p.d, p.e, p.s)
    levels = box_setup(p.d, p.e, p.s, weights=weights, relaxations=relaxations)[0]
    W, m = levels[0][6], N // 2
    P = np.zeros((N * N, m * m))
    for k in range(m * m):
        X, x = np.zeros((m + 2, m + 2)), np.zeros((N + 2, N + 2))
        X[1 + k // m, 1 + k % m] = 1
        box_prolong(W, X, x)
        P[:, k] = x[1:-1, 1:-1].ravel()
    r, F = np.zeros((N + 2, N + 2)), np.zeros((m + 2, m + 2))
    r[1:-1, 1:-1] = np.random.default_rng(0).standard_normal((N, N))
    box_restrict(W, r, F)
    assert np.allclose(F[1:-1, 1:-1].ravel(), P.T @ r[1:-1, 1:-1].ravel())
    product = P.T @ (p.matrix() @ P)
    c, e = levels[1][0][1:-1, 1:-1], levels[1][1][1:-1, 1:-1]
    assert np.allclose(np.diag(product), c.ravel())
    assert np.allclose(-np.diag(product, 1), e.ravel()[:-1], atol=1e-9 * c.max())


def test_held_sides_are_felt_by_the_interpolation():
    """Next to a held side the last cell lies between a kept cell and the side, so it takes a third. An insulated side gives one."""
    n = 32
    d, e, s = np.full((n, n), 1.0), np.full((n, n), 1e6), np.full((n, n), 1e6)
    e[:, -1], s[-1] = 0, 0
    d += e + s
    d[:, 1:] += e[:, :-1]
    d[1:] += s[:-1]
    held = d.copy()
    held[:, -1] += 2e6
    for diagonal, expected in ((d, 1), (held, 1 / 3)):
        W = box_setup(*(np.pad(v, 1) for v in (diagonal, e, s)))[0][0][6]
        assert np.allclose(W[1:-1, n // 2, 0], expected, rtol=1e-4)
        assert np.allclose(W[1:-1, 1, :2], 0.5, rtol=1e-4)


def test_untrained_network_is_the_standard_recipe():
    p = problem(1, 64)
    weights, relaxations = design(Designer("medium", "keep"), p.d, p.e, p.s)
    learned = box_setup(p.d, p.e, p.s, weights=weights, relaxations=relaxations)
    standard = box_setup(p.d, p.e, p.s, keep="losses")
    for a, b in zip(learned[0][:-1], standard[0][:-1]):
        assert np.allclose(a[5], b[5]) and np.allclose(a[6], b[6])


@pytest.mark.parametrize("learn", ("settings", "smoother", "transfer", "both", "keep"))
def test_compiled_choices_equal_the_ones_used_in_training(learn):
    p, net = problem(3, 64), scrambled(learn)
    weights, relaxations = design(net, p.d, p.e, p.s)
    slow = box_setup(p.d, p.e, p.s, weights=weights, relaxations=relaxations)
    fast = box_setup(p.d, p.e, p.s, choose=Chooser(net))
    for a, b in zip(slow[0][:-1], fast[0][:-1]):
        assert np.allclose(a[6], b[6], atol=1e-4) and np.allclose(a[5] * a[0], b[5] * b[0], atol=1e-4)


def test_training_copy_predicts_the_compiled_solver():
    """The copy relaxes coarse grids in four colours and the solver row by row, so counts may differ a little."""
    net, batch = Designer("medium", "keep"), torch.from_numpy(np.stack([sample(("train", k, 64)) for k in range(3)]))
    A = torch.cat([batch[:, :3], torch.zeros_like(batch[:, :2])], 1)
    with torch.no_grad():
        errors = cg_errors(A, batch[:, 3], batch[:, 4], BoxMultigrid(A, net), 8)
    assert (errors[:, 1:] < errors[:, :-1]).all() and (errors[:, -1] < 1e-2).all()


def test_loss_has_gradients():
    net, p = Designer("small", "keep"), sample(("train", 0, 32))
    batch = torch.from_numpy(p)[None]
    A = torch.cat([batch[:, :3], torch.zeros_like(batch[:, :2])], 1)
    cg_errors(A, batch[:, 3], batch[:, 4], BoxMultigrid(A, net), 3)[:, -1].log().mean().backward()
    assert all(torch.isfinite(v.grad).all() for v in net.parameters())
    assert net.nets[0][-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", range(8))
def test_flips_keep_the_equation_true(kind):
    d, e, s, r, x = flip(torch.from_numpy(sample(("train", 1, 32)))[None], kind)[0].numpy()
    padded = [np.pad(v, 1) for v in (d, e, s, np.zeros_like(r), x)]
    out = np.zeros_like(padded[0])
    residual(*padded, out)
    assert np.allclose(-out[1:-1, 1:-1], r, atol=1e-9 * abs(r).max())


def test_saving_is_a_paired_difference_of_medians():
    base = np.array([10.0, 20.0, 30.0])
    middle, low, high = saving(base, 0.8 * base)
    assert np.isclose(middle, 20) and np.isclose(low, 20) and np.isclose(high, 20)


def test_measure_counts_every_step():
    assert measure(problem(0), candidates()[BASELINE], 5)["converged"]


def test_choice_by_trial_drops_a_bad_conditioner_and_still_converges():
    p = problem(2, 64)
    good, bad = box_setup(p.d, p.e, p.s, cycles=2), box_setup(p.d, p.e, p.s, relax=0.1, cycles=2)
    amplitude = p.amplitude(12)
    run = lambda *options: simulate_choosing(p.d, p.e, p.s, p.loads, amplitude, p.start, options, np.ones(len(options)), 1, 2, 1e-8, 500)
    alone = run(good)
    for options, right in (((bad, good), 1), ((good, bad), 0)):
        counts, residuals, last, winner = run(*options)
        assert winner == right and residuals.max() <= 1e-8
        assert np.abs(counts[5:] - alone[0][5:]).max() <= 1
        assert np.allclose(last, alone[2], atol=1e-5 * np.abs(last).max())
    assert COSTS[3] == 1.0


@pytest.mark.parametrize("iterations, solve, failed, expected", ((89, 88, 0, True), (91, 80, 0, False), (80, 91, 0, False), (80, 80, 1, False)))
def test_verdict_needs_both_savings_and_no_failures(iterations, solve, failed, expected):
    row = lambda i, s, f, network: [dict(iterations=i, solve=float(s), setup=0.0, network=network, failed=f)]
    found = {"baseline": [row(100, 100, 0, 0.0)] * 5, "net": [row(iterations, solve, failed, 1.0)] * 5}
    verdict = judge(found, "net", 100)
    assert verdict["yes"] is expected and verdict["runs"] == 5
    assert verdict["even"] == np.ceil(1.0 / ((100 - solve) / 100))
