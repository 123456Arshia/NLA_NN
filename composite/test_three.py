import numpy as np
import pytest
import torch
from scipy.sparse.linalg import spsolve

from composite.kernels3 import OFFSETS, box_apply, box_setup, interpolation, losses, prolong, restrict, simulate, widen
from composite.network3 import PAIRS, SIGNS, BoxMultigrid, Designer, Level, bits, cg_errors, design, relaxations, reweigh, stencil
from composite.problems3 import HELD_OUT, INNER, PATTERNS, make
from composite import train3
from composite.train3 import flip, rate, sample


def dense(apply, n):
    """The matrix of a linear map on padded cubes."""
    columns = []
    for k in range(n**3):
        r, z = np.zeros((n + 2,) * 3), np.zeros((n + 2,) * 3)
        r[INNER].reshape(-1)[:] = 0
        r[1 + k // n**2, 1 + k // n % n, 1 + k % n] = 1
        apply(r, z)
        columns.append(z[INNER].ravel().copy())
    return np.stack(columns, 1)


@pytest.mark.parametrize("number", range(len(PATTERNS)))
def test_matrix_is_symmetric_positive_definite(number):
    p = make("train", number, 8)
    A = p.matrix().toarray()
    assert np.array_equal(A, A.T) and np.linalg.eigvalsh(A)[0] >= 1 - 1e-9
    assert p.pattern == PATTERNS[number] and 1e2 <= p.contrast <= 1e6
    assert 0.02 < (make("train", number, 32).k == 1).mean() < 0.98


@pytest.mark.parametrize("cycles", (1, 2))
def test_conditioner_is_symmetric_positive_definite(cycles):
    p = make("train", 3, 8)
    M = dense(lambda r, z: box_apply(box_setup(p.d, p.x, p.y, p.z, cycles=cycles, smallest=2), r, z), 8)
    assert np.allclose(M, M.T, atol=1e-10 * np.abs(M).max())
    values = np.linalg.eigvals(M @ p.matrix().toarray()).real
    assert values.min() > 0.2 and values.max() < 1 + 1e-9


def test_coarse_matrix_is_the_galerkin_product_and_weights_keep_constants():
    p = make("train", 1, 8)
    data = box_setup(p.d, p.x, p.y, p.z, smallest=2)
    W, C = data[0][0][6], data[0][1][4]
    P = np.zeros((512, 64))
    for k in range(64):
        X, x = np.zeros((6, 6, 6)), np.zeros((10, 10, 10))
        X[1 + k // 16, 1 + k // 4 % 4, 1 + k % 4] = 1
        prolong(W, X, x)
        P[:, k] = x[INNER].ravel()
    wanted, found = P.T @ p.matrix().toarray() @ P, np.zeros((64, 64))
    for i, (a, b, c) in enumerate(np.ndindex(4, 4, 4)):
        for t, (u, v, w) in enumerate(OFFSETS):
            q = np.array([a + u, b + v, c + w])
            if (q >= 0).all() and (q < 4).all():
                found[i, (q[0] * 4 + q[1]) * 4 + q[2]] = C[a + 1, b + 1, c + 1, t] * (1 if t == 13 else -1)
    assert np.allclose(found, wanted, atol=1e-10 * np.abs(wanted).max())
    r = np.pad(np.random.default_rng(0).standard_normal((8, 8, 8)), 1)
    F = np.zeros((6, 6, 6))
    restrict(W, r, F)
    assert np.allclose(F[INNER].ravel(), P.T @ r[INNER].ravel())
    # Without held sides, cells away from the far faces keep constant temperatures exactly.
    full, loss, free = np.zeros((10, 10, 10, 27)), np.zeros((10, 10, 10)), np.zeros((10, 10, 10, 8))
    widen(p.d, p.x, p.y, p.z, full)
    interpolation(full, loss, free)
    assert np.allclose(free[1:-1, 1:-1, 1:-1].sum(-1), 1)


@pytest.mark.parametrize("split, number", (("val", 0), ("val", 1), ("pattern", 0)))
def test_simulation_reaches_the_direct_solution(split, number):
    p = make(split, number, 16)
    assert (p.pattern == HELD_OUT) == (split == "pattern")
    amplitude = p.amplitude(4)
    counts, residuals, last = simulate(p.d, p.x, p.y, p.z, p.loads, amplitude, p.start, box_setup(p.d, p.x, p.y, p.z), 2, 1e-10, 200)
    u, A = p.start[INNER].ravel(), p.matrix().tocsc()
    for row in amplitude:
        u = spsolve(A, u + sum(a * load[INNER].ravel() for a, load in zip(row, p.loads)))
    assert residuals.max() <= 1e-10 and counts.min() >= 1
    assert np.allclose(last[INNER].ravel(), u, atol=1e-7 * np.abs(u).max())


def copies(number, n, cycles=1):
    p = make("train", number, n)
    data = box_setup(p.d, p.x, p.y, p.z, cycles=cycles)
    return p, data, BoxMultigrid(stencil(p.d, p.x, p.y, p.z), cycles=cycles)


@pytest.mark.parametrize("number", range(len(PATTERNS)))
def test_training_copy_builds_the_same_grids(number):
    _, data, copy = copies(number, 16)
    for a, b in zip(data[0], copy.levels):
        W = a[6][1:-1, 1:-1, 1:-1]
        for k, (kind, q) in enumerate(PAIRS):
            u, v, w = bits(kind)
            assert np.allclose(W[u::2, v::2, w::2, q], b.W[0, k].numpy(), atol=1e-9)
    coarse = data[0][1][4][1:-1, 1:-1, 1:-1]
    assert np.allclose(coarse, copy.levels[1].S.mul(SIGNS[None, :, None, None, None])[0].permute(1, 2, 3, 0).numpy(), atol=1e-9 * coarse.max())


def test_training_copy_is_the_compiled_cycle_on_two_grids():
    p = make("train", 4, 16)
    data = box_setup(p.d, p.x, p.y, p.z, smallest=8)
    r, z = np.pad(np.random.default_rng(0).standard_normal((16,) * 3), 1), np.zeros((18,) * 3)
    box_apply(data, r, z)
    copy = BoxMultigrid(stencil(p.d, p.x, p.y, p.z), smallest=8)(torch.from_numpy(r[INNER].copy())[None])[0].numpy()
    assert np.allclose(copy, z[INNER], atol=1e-9 * np.abs(copy).max())


@pytest.mark.parametrize("cycles", (1, 2))
def test_training_copy_is_symmetric_and_close_to_the_compiled_cycle(cycles):
    p, data, copy = copies(1, 16, cycles)
    rng = np.random.default_rng(1)
    a, b = (torch.from_numpy(rng.standard_normal((1, 16, 16, 16))) for _ in range(2))
    assert torch.allclose((a * copy(b)).sum(), (b * copy(a)).sum(), rtol=1e-9)
    z = np.zeros((18,) * 3)
    box_apply(data, np.pad(a[0].numpy(), 1), z)
    assert np.linalg.norm(copy(a)[0].numpy() - z[INNER]) < 0.05 * np.linalg.norm(z)  # Only the order of coarse sweeps differs.


def test_gradients_reach_every_number():
    p = make("train", 1, 8)
    C = stencil(p.d, p.x, p.y, p.z)
    free = [torch.zeros(1, len(PAIRS) + 8, 4, 4, 4, dtype=torch.float64, requires_grad=True)]
    choose = lambda C, mass, loss, W, k: (reweigh(W, free[k][:, :-8]), relaxations(free[k][:, -8:]))
    error = torch.from_numpy(np.random.default_rng(0).standard_normal((1, 8, 8, 8)))
    cg_errors(C, Level(C, True).product(error), error, BoxMultigrid(C, choose), 3)[:, -1].log().sum().backward()
    assert torch.isfinite(free[0].grad).all() and (free[0].grad.abs().sum((0, 2, 3, 4)) > 0).all()


@pytest.mark.parametrize("kind", (1, 6, 8, 19, 29, 47))
def test_turned_and_mirrored_problems_keep_their_equation(kind):
    batch = torch.from_numpy(sample(("train", 2, 16)))[None]
    turned = flip(batch, kind)
    assert torch.allclose(rate(None, batch, 1, (1, 1, 16)), rate(None, turned, 1, (1, 1, 16)), rtol=1e-9)
    n, energies = 16, []
    for data in (batch, turned):
        d, x, y, z, u = data[0, :5].numpy()
        wanted = d * u
        for v, axis in ((x, 2), (y, 1), (z, 0)):
            assert not np.take(v, n - 1, axis).any()
            wanted -= v * np.roll(u, -1, axis) + np.roll(v, 1, axis) * np.roll(u, 1, axis)
        energies.append(float((wanted * u).sum()))
    assert np.isclose(*energies)


@pytest.mark.parametrize("learn", ("settings", "smoother", "transfer", "both"))
def test_compiled_solver_uses_the_choices_of_the_training_copy(learn):
    torch.manual_seed(0)
    net = Designer("small", learn).double()
    for part in net.nets:
        torch.nn.init.normal_(part[-1].weight, 0, 0.3)
    p = make("train", 1, 16)
    data, copy = box_setup(p.d, p.x, p.y, p.z, choose=design(net)), BoxMultigrid(stencil(p.d, p.x, p.y, p.z), net)
    for a, b in zip(data[0], copy.levels):
        assert np.allclose(a[5][INNER], b.w[0].detach().numpy(), rtol=1e-6)
        assert np.allclose(a[6][INNER][1::2, 1::2, 1::2, 5], b.W[0, PAIRS.index((7, 5))].detach().numpy(), atol=1e-6)
    p = make("train", 1, 8)
    small = box_setup(p.d, p.x, p.y, p.z, choose=design(net))
    M = dense(lambda r, z: box_apply(small, r, z), 8)
    assert np.allclose(M, M.T, atol=1e-10 * np.abs(M).max()) and np.linalg.eigvalsh(0.5 * (M + M.T))[0] > 0


def test_untrained_network_is_the_standard_recipe():
    p = make("train", 3, 16)
    a, b = box_setup(p.d, p.x, p.y, p.z), box_setup(p.d, p.x, p.y, p.z, choose=design(Designer("medium")))
    for u, v in zip(a[0], b[0]):
        assert np.allclose(u[5], v[5], rtol=1e-6) and np.allclose(u[6], v[6], atol=1e-9)


def test_training_continues_and_splits_batches_without_changing_the_result(tmp_path, monkeypatch):
    def run(name, *extra):
        monkeypatch.setattr("sys.argv", ["train3", "--data", str(tmp_path), "--output", str(tmp_path / name), "--size", "small", "--train", "3", "--checks", "2",
                                         "--window", "16", "--batch", "4", "--cg-steps", "2", "--every", "2", *extra])
        train3.main()
        return torch.load(tmp_path / name / "last.pt", weights_only=True)
    whole = run("whole", "--steps", "4")
    small = run("small", "--steps", "4", "--micro", "1", "--save-memory")
    assert whole["step"] == 4 and whole["best"] == pytest.approx(small["best"], rel=1e-4)
    for a, b in zip(whole["net"].values(), small["net"].values()):
        assert torch.allclose(a, b, atol=1e-4)
    # Interrupt after the first save, then continue.
    (tmp_path / "cut").mkdir()
    step = torch.optim.Adam.step

    def stopping(self, *a, **k):
        stopping.count += 1
        if stopping.count == 4:
            raise KeyboardInterrupt
        return step(self, *a, **k)
    stopping.count = 0
    monkeypatch.setattr(torch.optim.Adam, "step", stopping)
    with pytest.raises(KeyboardInterrupt):
        run("cut", "--steps", "4")
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    again = run("cut", "--steps", "4")
    for a, b in zip(whole["net"].values(), again["net"].values()):
        assert torch.equal(a, b)


def test_training_recovers_when_the_gpu_is_full(tmp_path, monkeypatch, capsys):
    real = train3.rate

    def full(net, batch, *rest):
        if torch.is_grad_enabled() and (len(batch) > 1 or not train3.SAVE_MEMORY):
            raise torch.cuda.OutOfMemoryError("full")
        return real(net, batch, *rest)
    found = {}
    for name, function in (("normal", real), ("full", full)):
        monkeypatch.setattr(train3, "rate", function)
        monkeypatch.setattr("sys.argv", ["train3", "--data", str(tmp_path), "--output", str(tmp_path / name), "--size", "small", "--train", "2", "--checks", "1",
                                         "--window", "16", "--batch", "4", "--cg-steps", "1", "--every", "2", "--steps", "2"])
        train3.main()
        found[name] = torch.load(tmp_path / name / "last.pt", weights_only=True)["net"]
    assert "continuing with 1 at once and less stored" in capsys.readouterr().out
    for a, b in zip(found["normal"].values(), found["full"].values()):
        assert torch.allclose(a, b, atol=1e-4)
