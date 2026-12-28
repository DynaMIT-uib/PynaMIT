"""Magnetic Green work and the coupled whole-line current solve."""

import numpy as np
import pytest
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.current_green import CurrentGreen, solve_currents
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.weak_study import COARSE
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def chart():
    """Use a dipole with resolved longitude phases."""
    return background("dipole", 12)


@pytest.fixture(scope="module", params=[None, 3])
def matched(chart, request):
    """Include both caps, fast channels, sheet and unweighted probes."""
    options = dict(
        grid_options("budget"),
        degree=3,
        rows=18,
        cells=12,
        radial=3,
        order=4,
        fast_modes=(2, 1),
        sheet_panels=COARSE,
        radial_shells=[0, 0.17, 0.62, 1],
        radial_quadrature=request.param,
        regular_current=True,
        sample_apex=RI * np.array([1.2, 3.8]),
    )
    return CurrentGreen(assemble(chart, **options, speed=0, incoming=smooth_wave))


def test_free_green(chart):
    """Check kernel normalization and all endpoint interactions."""
    model = assemble(
        chart, rm=2.98 * RI, light_background=True, degree=4, radial_shells=[0, 0.15, 0.33, 0.7, 1]
    )
    green = CurrentGreen(model)
    space = model["space"]
    edges = space["shell_edges"]
    n = np.asarray(space["basis"].n)
    # Place independent sources on every radial node, including RI.
    # In Schmidt normalization 2a times the angular norm equals 4 pi.
    for i in [0, len(n) - 1]:
        jumps = np.zeros((green.width, len(edges)))
        jumps[np.arange(len(edges)) * len(n) + i, np.arange(len(edges))] = 1
        columns = green.factor(jumps)
        expected = np.exp(-(n[i] + 0.5) * abs(edges[:, None] - edges)) / (4 * np.pi * MU0 * RI)
        np.testing.assert_allclose(columns.T @ columns, expected, rtol=3e-14)


def test_current_reciprocity(matched):
    """Test reciprocity off shell, before enforcing any junction law."""
    model = matched.model
    m = matched.width
    rng = np.random.default_rng(2)

    def sample(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    H = model["H"][:m, :m]
    loads = sample((m, 3))
    projected = matched.factor(matched.factor(loads), transpose=True)
    np.testing.assert_allclose(H @ projected, loads, atol=1e-8)
    legs = model["legs"]

    def draw():
        x = [sample(leg["f"].shape) / np.sqrt(leg["L"].diagonal(axis1=1, axis2=2)) for leg in legs]
        return x, sample(model["f"].shape)

    def work(x, y):
        j, chi = x
        ray, sheet = matched.inductance(*y)
        return np.vdot(chi, sheet) + sum(
            np.vdot(i, leg["w"][:, None] * b) for i, leg, b in zip(j, legs, ray, strict=True)
        )

    x, y = draw(), draw()
    np.testing.assert_allclose(work(x, y), work(y, x).conjugate(), rtol=1e-11)
    assert work(x, x).real > 0
    # Off-grid sources do no work even when given large values.
    only_probes = [xj * (leg["w"] == 0)[:, None] for xj, leg in zip(x[0], legs, strict=True)]
    assert work(x, (only_probes, np.zeros_like(x[1]))) == 0


@pytest.mark.parametrize("profiles", [0, 1])
def test_kinetic_currents(matched, profiles):
    """Recover the independent sheet and all current components."""
    model = matched.model
    s = (1 + 2j * np.pi) / 10
    delay = delays(model)
    direct = solve(model, s, return_time=delay)
    state = solve_currents(matched, s, delay, profiles=profiles, rtol=1e-11)
    d = diagnose(model, state, s)
    assert state["current_residual"] < 1e-10
    assert d["error"] < 1e-9 and d["div"] < 1e-9
    for old, new in zip(direct["current"], state["current"], strict=True):
        assert np.linalg.norm(new - old) < 1e-7 * np.linalg.norm(old)
    stream = state["z"][matched.width :]
    ray, sheet = matched.inductance(state["current"], stream)
    magnetic = np.vdot(stream, sheet)
    for leg, i, b in zip(model["legs"], state["current"], ray, strict=True):
        magnetic += np.vdot(i, leg["w"][:, None] * b)
    np.testing.assert_allclose(magnetic, d["magnetic"], rtol=1e-10)


def test_invalid_current_solve(matched):
    """Reject incomplete or unconverged solves."""
    s = 1 + 1j
    time = delays(matched.model)
    for options in (dict(profiles=4), dict(rtol=0), dict(maxiter=0)):
        with pytest.raises(ValueError):
            solve_currents(matched, s, time, **options)
    with pytest.raises(ArithmeticError, match="failed to converge"):
        solve_currents(matched, s, time, maxiter=1)


def test_passive_projection(matched):
    """Bound removed work over the entire weighted current space."""
    from scipy.linalg import orth

    model = matched.model
    space = model["space"]
    m = matched.width
    # Orthonormalize the free sheet traces in the inner vacuum.
    root = np.sqrt(space["inner"])[:, None]
    sheet = orth(root * space["stream_projection"])
    v = sheet.T @ (root * (space["projection"] @ space["low"]))
    gram = MU0 * RI * (v.T @ v)
    for leg in model["legs"]:
        w = leg["w"]
        y = np.linalg.solve(np.linalg.cholesky(leg["L"]), leg["B"])
        v = (np.sqrt(w)[:, None, None] * y).reshape(-1, m)
        gram += v.T @ v
    removed = matched.factor(matched.factor(gram).T)
    assert np.linalg.eigvalsh(removed)[-1] <= 1 + 1e-10


def test_dipole_mutual_work(chart):
    """Couple a sloping sectoral current to a separate RI sheet."""
    n = 4
    b = 2.98
    model = assemble(
        chart,
        rm=b * RI,
        degree=n,
        radial_shells=4,
        radial_quadrature=3,
        rows=24,
        cells=24,
        order=2,
        light_background=True,
    )
    basis = model["space"]["basis"]
    col = np.flatnonzero((np.asarray(basis.n) == n) & (np.asarray(basis.m) == n))[0]
    lines = []
    for leg in model["legs"]:
        q = leg["foot"]
        i = np.zeros_like(leg["f"])
        i[:, :2] = np.linalg.solve(q["jump"], q["stream"][:, :, col : col + 1])[..., 0]
        lines.append(i)
    green = CurrentGreen(model)
    _, sheet = green.inductance(lines, np.zeros_like(model["f"]))
    exact = MU0 * RI * 4 * np.pi * n * (n + 1) / (2 * n + 1) ** 2 * (1 - b ** (-1.5 * n))
    np.testing.assert_allclose(sheet[col], exact, rtol=0.001)
