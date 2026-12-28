"""Magnetic near-sheet Green functions and a reciprocal field trace."""

import numpy as np
import pytest
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.global_fields import RI, background, interior_field, regular_field
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover, solve
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.surface_modes import current_trace, line_moments, radial_green
from experiments.gap_native.weak_study import COARSE, degree_mask
from kompe import SHBasis, SphericalGrid
from numpy.polynomial import legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_radial_response():
    """The RI Riesz column approaches the analytic decaying field."""
    degree = np.arange(1, 7)
    r = np.linspace(1.0, 3.92, 100)
    u = 1 - 2 * (1 - 1 / r) / (1 - 1 / r[-1])
    p = radial_green(degree, r[-1], 18, 1)
    y = (legendre.legvander(u, 18) @ p)[..., 0]
    np.testing.assert_allclose(y / y[:, :1], r[None, :] ** (-degree[:, None] - 1), atol=1e-10)


def test_line_reciprocity():
    """Check a uniform auxiliary field and a radial dipole shell."""
    basis = SHBasis(2, 0)
    c, w = legendre.leggauss(12)
    theta = np.arccos(c)
    leg = dict(
        theta=np.degrees(theta)[:, None],
        phi=np.zeros((12, 1)),
        weight=w * 2 * np.pi,
        radius=np.ones((12, 1)) * RI,
        area=np.ones((12, 1)),
        length=np.ones((12, 1)) * RI,
    )
    h = np.stack((c, -np.sin(theta), np.zeros_like(c)), axis=1)
    leg["H"] = h[:, None, :, None]
    mean = np.ones((12, 1, 1, 1))
    np.testing.assert_allclose(line_moments(leg, mean, basis).sum(axis=0), 0, atol=1e-14)
    # A radial P1 auxiliary field gives -2 ∫P1² / 4π.
    leg["H"][:, :, 1] = 0
    np.testing.assert_allclose(
        line_moments(leg, mean, basis).sum(axis=0), [[-2 / 3, 0]], atol=1e-14
    )


@pytest.fixture(scope="module")
def chart():
    """Make one chart for the space comparisons."""
    return background("dipole", 12)


def small(chart, **args):
    """Keep source, stream and two-component dynamics fixed."""
    opts = dict(
        grid_options("budget"),
        rows=18,
        degree=3,
        radial=3,
        cells=12,
        order=4,
        speed=0,
        fast_modes=(2, 1),
        sheet_panels=COARSE,
        incoming=smooth_wave,
    )
    opts.update(args)
    return assemble(chart, **opts)


def test_full_radial_subspace_and_restriction(chart):
    """All Green columns span the ordinary high-degree solution."""
    high = small(chart, degree=7)
    low = small(chart)
    tail = small(chart, surface_modes=(7, 4), trace_modes=(16, 4))
    grid = SphericalGrid(theta=np.arange(10.0, 90.0, 10.0), phi=np.arange(0.0, 80.0, 10.0))
    s = (1 + 2j * np.pi) / 10
    system = condense(tail, s, return_time=delays(tail))
    for model, n in [(low, 3), (high, 7)]:
        control = solve(model, s, return_time=delays(model))
        keep = degree_mask(tail["space"], n, len(tail["f"]))
        actual = recover(*system, keep=keep)
        assert keep.sum() == len(model["H"])
        for x, y in zip(actual["current"], control["current"], strict=True):
            assert np.linalg.norm(x - y) < 1e-8 * np.linalg.norm(y)
        np.testing.assert_allclose(
            interior_field(tail["space"], actual["z"], grid),
            interior_field(model["space"], control["z"], grid),
            rtol=1e-8,
            atol=1e-20,
        )
        assert diagnose(tail, actual, s)["error"] < 1e-11
        c = current_trace(tail, actual)
        assert c.shape == tail["space"]["trace_basis"].n.shape
        assert np.isfinite(regular_field(tail["space"]["trace_basis"], c, grid)).all()


def test_sheet_only(chart):
    """Use both cosine and sine modes of the actual sheet."""
    model = small(chart, surface_modes=(6, 2), trace_modes=(12, 4))
    space = model["space"]
    z = np.zeros(len(model["H"]))
    z[-len(model["f"]) :] = np.random.default_rng(570).standard_normal(len(model["f"]))
    currents = [np.zeros_like(leg["f"]) for leg in model["legs"]]
    actual = current_trace(model, dict(z=z, current=currents))
    basis = space["interior_basis"]
    n = np.asarray(basis.n)
    mask = (n <= 12) & (np.asarray(basis.m) <= 4)
    chi = space["stream_projection"] @ z[-len(model["f"]) :]
    np.testing.assert_allclose(actual, ((n + 1) / (2 * n + 1) * chi)[mask], atol=1e-15)


def test_invalid_subspaces(chart):
    """Reject overlapping or unresolved modes."""
    for args in [
        dict(surface_modes=(3, 1)),
        dict(surface_modes=(5, 5)),
        dict(trace_modes=(10, 6)),
        dict(trace_modes=(40, 2)),
    ]:
        with pytest.raises(ValueError):
            small(chart, **args)


def test_reciprocity_in_resolved_band():
    """For n+1 ≤ radial, the exact exterior test is in the volume space.

    Its trace must agree with the current integral up to midpoint
    quadrature on the legs. Halving the cell size should quarter the
    residual without changing the spherical or line trial spaces.
    """
    from experiments.gap_native.global_fields import interior_coefficients

    chart = background("dipole", 4)
    s = (1 + 2j * np.pi) / 10
    errors = []
    for cells in (24, 48):
        model = small(
            chart,
            rows=24,
            degree=5,
            max_order=1,
            radial=6,
            cells=cells,
            order=6,
            flux_modes=(2, 1),
            vacuum_degree=24,
            fast_modes=None,
            trace_modes=(5, 1),
        )
        solution = solve(model, s, return_time=delays(model))
        space = model["space"]
        basis = space["interior_basis"]
        keep = (np.asarray(basis.n) <= 5) & (np.asarray(basis.m) <= 1)
        trial = interior_coefficients(space, solution["z"])[keep]
        trace = current_trace(model, solution)
        errors.append(np.linalg.norm(trial - trace) / np.linalg.norm(trace))
    assert 3.8 < errors[0] / errors[1] < 4.2
    assert errors[1] < 0.003


def test_solid_harmonic_work():
    """Include both vacuum energies in the sheet Green identity."""
    from experiments.gap_native.surface_modes import solid_profiles

    n = np.array([1, 7, 17, 32])
    u, w = legendre.leggauss(96)
    top = 3.92
    r = 1 + (u + 1) * (top - 1) / 2
    p, dp = solid_profiles(n, r, 2)
    ends, _ = solid_profiles(n, [1.0, top], 2)
    np.testing.assert_array_equal(ends[0], np.r_[np.ones(len(n)), np.zeros(len(n))])
    for j in (0, 1):
        other = slice(j * len(n), (j + 1) * len(n))
        density = (
            r[:, None] ** 2 * dp[:, : len(n)] * dp[:, other]
            + n * (n + 1) * p[:, : len(n)] * p[:, other]
        )
        total = (
            (top - 1) / 2 * (w @ density)
            + n * ends[0, other]
            + (n + 1) * top * ends[1, : len(n)] * ends[1, other]
        )
        np.testing.assert_allclose(total, (2 * n + 1) * ends[0, other], atol=1e-11)


def test_free_space_work_and_restriction(chart):
    """Eliminating all extra modes recovers the original response."""
    low = small(chart)
    tail = small(chart, surface_modes=(7, 2), surface_kernel="free_space")
    s = (1 + 2j * np.pi) / 10
    system = condense(tail, s, return_time=delays(tail))
    full = recover(*system)
    assert diagnose(tail, full, s)["error"] < 1e-11
    keep = degree_mask(tail["space"], 3, len(tail["f"]))
    actual = recover(*system, keep=keep)
    control = solve(low, s, return_time=delays(low))
    for x, y in zip(actual["current"], control["current"], strict=True):
        assert np.linalg.norm(x - y) < 1e-8 * np.linalg.norm(y)
    with pytest.raises(ValueError):
        small(chart, surface_kernel="free_space")
    with pytest.raises(ValueError):
        small(chart, surface_modes=(7, 2), surface_kernel="unknown")


def test_separated_field():
    """Check a current element and a dipole against Biot–Savart."""
    from experiments.gap_native.surface_modes import (
        curl_kernel,
        separated_field,
        shifted_green,
        solid_field,
    )

    x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y = np.array([[-2.0, 1.0, 2.0], [1.0, -2.0, -2.0]])
    h = np.array([[1j, 2, 3], [0, 1, 0]])
    j = np.array([[3, 1, 0], [2, -1j, 1]])
    d = x[:, None] - y
    r = np.linalg.norm(d, axis=-1)[..., None]
    exact = (np.cross(j, d) + 3 * d * (h * d).sum(axis=-1, keepdims=True) / r**2 - h) / (
        4 * np.pi * r**3
    )
    args = (x, y, h[..., None], j[..., None])
    expected = exact.sum(axis=1)
    np.testing.assert_allclose(separated_field(*args)[..., 0], expected, atol=1e-16)
    np.testing.assert_allclose(solid_field(*args, 32)[..., 0], expected, atol=1e-13)
    series = shifted_green(0.3, 24)
    np.testing.assert_allclose(separated_field(*args, series)[..., 0], expected, atol=1e-13)
    for series in (None, shifted_green(0.3, 5)):
        _, M = curl_kernel(x[:, None], y, series)
        _, reverse = curl_kernel(y, x[:, None], series)
        np.testing.assert_allclose(M, reverse.swapaxes(-1, -2), atol=1e-15)
        with pytest.raises(ValueError):
            curl_kernel(x, x, series)
    with pytest.raises(ValueError):
        shifted_green(1.0, 16)


def test_shifted_sheet_self_energy():
    """The separated expansion cannot replace near or self work."""
    from experiments.gap_native.surface_modes import shifted_green

    c, n = 0.77288, 16
    series = shifted_green(c, n)
    # On a unit sphere 4πG=F(cos γ)/√2. Each Cartesian component
    # of rhat × grad Y_nm has degree n. Its exact coefficient is 1.
    x, w = legendre.leggauss(n + 1)
    ratio = (n + 0.5) * (w * series(x)) @ legendre.legval(x, np.eye(n + 1)[-1]) / np.sqrt(2)
    t = (1 + c) / (3 - c + np.sqrt(8 * (1 - c)))
    np.testing.assert_allclose(ratio, (2 * t / (1 + c)) ** (n + 0.5), atol=2e-13)
    assert 0 < ratio < 1e-4


@pytest.mark.parametrize("degree", [None, 5])
def test_volume_gradient_and_surface_jump_cancel(degree):
    """A pure gradient on a box makes no field with its return."""
    from experiments.gap_native.surface_modes import separated_field, shifted_green

    # curl(1_box grad f) = -n × grad f on the boundary.
    x = np.array([[-1.0, 0.0, 0.0], [-0.6, 0.0, 0.8]])
    series = None if degree is None else shifted_green(0.5, degree)
    mid = np.array([1.5, 0.2, -0.1])
    h = np.array([0.2, 1.0, 0.3])
    u, w = legendre.leggauss(10)
    u, w = u / 3, w / 3
    box = mid + np.stack(np.meshgrid(u, u, u), axis=-1).reshape(-1, 3)
    volume = np.einsum("i,j,k->ijk", w, w, w).reshape(-1, 1, 1) * h[:, None]
    field = separated_field(x, box, volume, np.zeros_like(volume), series)
    surface = np.zeros_like(field)
    for axis in range(3):
        for sign in (-1, 1):
            normal = sign * np.eye(3)[axis]
            y = np.insert(
                np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2), axis, sign / 3, axis=1
            )
            j = np.outer(w, w).reshape(-1, 1, 1) * np.cross(normal, h)[:, None]
            surface += separated_field(x, mid + y, None, j, series)
    assert np.linalg.norm(field) > 1e-4
    assert np.linalg.norm(field + surface) < 1e-12 * np.linalg.norm(field)


def test_separated_hemispheric_sheet():
    """Check the analytic field opposite a hemispheric current."""
    from experiments.gap_native.surface_modes import separated_field, shifted_green

    # Axis +x, μ = cos θ. For K = μ³ sin θ e_phi on μ > 0,
    # H_x(-xhat) = ∫₀¹ μ³(1−μ)/√(1+μ) dμ / (4√2).
    u, w = legendre.leggauss(24)
    u, w = (1 + u) / 2, w / 2
    phi = np.arange(12) * (2 * np.pi / 12)
    r = np.sqrt(1 - u**2)[:, None]
    x = np.array([[-1.0, 0.0, 0.0]])
    y = np.stack((u[:, None] + np.zeros_like(phi), r * np.cos(phi), r * np.sin(phi)), axis=-1)
    j = np.cross(-x[0], y) * (w * u**3 * 2 * np.pi / len(phi))[:, None, None]
    args = (x, y.reshape(-1, 3), None, j.reshape(-1, 3, 1))
    expected = (68 * np.sqrt(2) - 94) / 315
    for series in (None, shifted_green(0.0, 4)):
        field = separated_field(*args, series)
        np.testing.assert_allclose(field[0, :, 0], [expected, 0, 0], atol=1e-15)


def test_radial_projection():
    """Check the arbitrary shell kernel and volume work together."""
    from experiments.gap_native.surface_modes import radial_projection

    n = 32
    r = np.array([1.0, 1.00000001, 1.05, 1.19, 2.0, 3.92])
    h = np.diff(np.log(r))
    # A unit load on ψ has weight 1/√r on u. Evaluate each load
    # separately and include a uniform source on the entire interval.
    jumps = np.diag(1 / np.sqrt(r))
    q = np.column_stack((jumps, np.zeros(len(r))))
    f = np.zeros_like(q[:-1])
    f[:, -1] = 1
    u, integral = radial_projection(n, r, q, f)
    lo = np.minimum.outer(r, r)
    hi = np.maximum.outer(r, r)
    exact = (lo / hi) ** n / ((2 * n + 1) * hi)
    np.testing.assert_allclose(u[:, :-1] / np.sqrt(r[:, None]), exact, atol=1e-16)
    a = n + 0.5
    z = np.log(r)
    field = (2 - np.exp(-a * z) - np.exp(-a * (z[-1] - z))) / (2 * a * a)
    np.testing.assert_allclose(u[:, -1], field, atol=1e-16)
    work = q.T @ u + f.T @ integral
    np.testing.assert_allclose(work, work.T, atol=1e-16)
    assert np.linalg.eigvalsh(work).min() > 0
    expected = (h.sum() + np.expm1(-a * h.sum()) / a) / a**2
    np.testing.assert_allclose(work[-1, -1], expected, atol=1e-16)
    # Subdivision of a uniformly loaded cell preserves its work.
    v, avg = radial_projection(n, r[[0, -1]], np.zeros(2), np.array([1j]))
    np.testing.assert_allclose(v, 1j * field[[0, -1]], atol=1e-16)
    np.testing.assert_allclose(avg, 1j * expected, atol=1e-16)


def test_cap_volume_deposition():
    """Preserve distributed loads under cell subdivision."""
    from experiments.gap_native.igrf_sweep import cap_radial_test

    xyz = np.array([[1.1, 0.0, 0.4]])
    h = np.array([[1 + 1j, 0.3, 0.2]])[..., None]
    limits = np.array([[0.0, 0.7]])
    one = cap_radial_test([(xyz, h, limits)], 3.92)
    # Keep the same angular quadrature point and divide its weak
    # loads in proportion to the lengths of two unequal subcells.
    split = (
        xyz.repeat(2, axis=0),
        h * np.array([0.3, 0.7])[:, None, None],
        np.array([[0.0, 0.21], [0.21, 0.7]]),
    )
    two = cap_radial_test([split], 3.92)
    for key, fraction in one.items():
        np.testing.assert_allclose(two[key], fraction, atol=1e-14)
        assert 0 < fraction[0, 0] < fraction[1, 0] < 1


def test_shell_operator_against_radial_inverse():
    """Check the coupled inverse for arbitrary complex weak loads."""
    from experiments.gap_native.surface_modes import radial_projection, shell_forms

    rng = np.random.default_rng(20261228)
    for cells in (1, 4, 12):
        edges = np.linspace(0, np.log(3.92), cells + 1)
        n = np.array([1, 7, 32])
        diag, off, radial, mean = shell_forms(n, edges)
        h = np.diff(edges)
        q = rng.normal(size=(cells + 1, 3)) + 1j * rng.normal(size=(cells + 1, 3))
        f = rng.normal(size=(cells, 3)) + 1j * rng.normal(size=(cells, 3))
        b = rng.normal(size=(cells, 3))
        for j, degree in enumerate(n):
            # A derivative load adds opposite endpoint jumps.
            u, integral = radial_projection(
                degree, np.exp(edges), q - np.diff(np.pad(b, ((1, 1), (0, 0))), axis=0), f
            )
            size = 2 * cells + 1
            G = np.eye(size)
            G[: cells + 1, : cells + 1] = 0.0
            G[0, 0] = G[cells, cells] = degree + 0.5
            rhs = np.zeros((size, 3), complex)
            rhs[: cells + 1] = q
            rows = []
            for i in range(cells):
                ix = [i, i + 1, cells + 1 + i]
                rows.append(ix)
                G[i, i] += diag[i, j]
                G[i + 1, i + 1] += diag[i, j]
                G[i, i + 1] = G[i + 1, i] = off[i, j]
                dv = radial[i, j] + 0.5 * mean[i, j]
                rhs[ix] += h[i] * (mean[i, j, :, None] * f[i] + dv[:, None] * b[i])
            z = np.linalg.solve(G, rhs)
            value = h[:, None] * (mean[:, j, None, :] @ z[np.array(rows)])[:, 0]
            np.testing.assert_allclose(z[: cells + 1], u, atol=1e-13)
            np.testing.assert_allclose(value, integral, atol=1e-13)


@pytest.mark.parametrize("quadrature", [None, 3])
def test_shell_projection_work(chart, quadrature):
    """All independent line and sheet currents have nonnegative work."""
    from experiments.gap_native.global_induction import angular_state, angular_system, exchange
    from kompe.constants import MU0
    from scipy.linalg import eigvalsh, orth

    model = small(
        chart, radial_shells=4, radial_quadrature=quadrature, cut=1.65 * RI, regular_current=True
    )
    space = model["space"]
    m = space["low"].shape[1]
    H = model["H"]
    G = H[:m, :m]
    # First minimize over the stream, including rank deficiency.
    W = np.sqrt(space["inner"])[:, None]
    U = orth(W * space["stream_projection"])
    C = U.T @ (W * (space["projection"] @ space["low"]))
    S = G - MU0 * RI * (C.T @ C)
    for leg in model["legs"]:
        take = leg["w"] > 0
        B = np.linalg.solve(np.linalg.cholesky(leg["L"][take]), leg["B"][take])
        P = (B * np.sqrt(leg["w"][take, None, None])).reshape(-1, m)
        S -= P.T @ P
    assert eigvalsh(S, G, subset_by_index=[0, 0])[0] > -1e-11
    s = (1 + 2j * np.pi) / 10
    delay = delays(model)
    result = solve(model, s, return_time=delay)
    d = diagnose(model, result, s)
    assert d["error"] < 1e-11 and d["div"] < 1e-9
    assert d["magnetic"] > 0 and d["joule"] > 0
    for leg in exchange(model, result, s):
        if leg["error"].size:
            assert max(leg["error"]) < 1e-9
    A, h = angular_system(model, s, delay, columns=71)
    scale = np.sqrt(abs(A.diagonal()))
    z = np.linalg.solve(A / np.outer(scale, scale), h / scale) / scale
    state = angular_state(model, s, delay, z)
    for actual, control in zip(state["current"], result["current"], strict=True):
        assert np.linalg.norm(actual - control) < 1e-8 * np.linalg.norm(control)


def test_shell_stream_and_internal_cut(chart):
    """Recover the free-space sheet field on every shell grid."""
    opts = dict(rows=14, cells=16, degree=4, max_order=3, order=4, light_background=True)
    for count in (1, np.linspace(0, 1, 5) ** 2, 5):
        model = assemble(chart, **opts, radial_shells=count)
        n = np.asarray(model["space"]["basis"].n)
        width = model["space"]["low"].shape[1]
        H = model["H"]
        field = -np.linalg.solve(H[:width, :width], H[:width, width:])
        inner = model["space"]["low"] @ field
        np.testing.assert_allclose(inner, np.diag(-n / (2 * n + 1)), atol=1e-14)

    cut = assemble(chart, **opts, radial_shells=5, cut=1.55 * RI)
    np.testing.assert_allclose(cut["H"], model["H"], rtol=1e-12, atol=1e-12)
    for a, b in zip(cut["legs"], model["legs"], strict=True):
        np.testing.assert_allclose(a["B"], b["B"], rtol=1e-11, atol=1e-12)
    for bad in (0, -1, 1.5, [0, 0.3, 0.3, 1], [0, 1.2], [0.1, 1]):
        with pytest.raises(ValueError):
            assemble(chart, **opts, radial_shells=bad)


def dipole_sheets(chart, resolution, shells, *, degree=1, quadrature=None):
    """Eliminate the scalar field for two independent physical sheets.

    On a dipole f = r^(-n/2) Y_nn is constant along a field
    line. The constant line current generating grad(f) gives just
    two opposite jumps at the surfaces. Compare their mutual work
    with the degree-n vacuum kernel, allowing a separate sheet at RI.
    """
    from kompe.constants import MU0

    top = 2.98
    model = assemble(
        chart,
        rm=top * RI,
        degree=max(2, degree),
        max_order=degree,
        radial_quadrature=quadrature,
        radial_shells=shells,
        rows=resolution,
        cells=resolution,
        order=2,
        light_background=True,
    )
    space = model["space"]
    width = space["low"].shape[1]
    n = np.asarray(space["basis"].n)
    m = np.asarray(space["basis"].m)
    i = np.flatnonzero((n == degree) & (m == degree))[0]
    H = model["H"]
    work = np.diag([0.0, H[width + i, width + i]])
    C = np.zeros((width, 2))
    C[:, 1] = H[:width, width + i]
    for leg in model["legs"]:
        foot = leg["foot"]
        J = np.linalg.solve(foot["jump"], foot["stream"][:, :, i : i + 1])
        t = (J[:, :, 0] * leg["w"][:, None]).ravel()
        work[0, 0] += t @ (leg["L"][:, :2, :2] @ J).ravel()
        C[:, 0] += t @ leg["B"][:, :2].reshape(-1, width)
    projected = (work - C.T @ np.linalg.solve(H[:width, :width], C)) / (
        MU0 * RI * 4 * np.pi / (2 * degree + 1)
    )
    # The two jumps in sqrt(r) f have amplitudes 1 and -c.
    c = top ** ((1 - degree) / 2)
    mutual = c * top ** (-degree - 0.5)
    exact = (
        degree
        * (degree + 1)
        / (2 * degree + 1)
        * np.array([[1 + c * c - 2 * mutual, 1 - mutual], [1 - mutual, 1]])
    )
    return projected / exact - 1


def test_coupled_dipole_sheets(chart):
    """Refine the same physical jumps on two independent shell grids."""
    for shells in (1, 4):
        coarse, fine = [np.max(abs(dipole_sheets(chart, n, shells))) for n in (12, 36)]
        assert fine < 0.3 * coarse
        assert fine < 0.001


def test_direct_sectoral_sheets():
    """The free sheet tests the exact radial variation in the leg."""
    chart = background("dipole", 16)
    mean = dipole_sheets(chart, 24, 4, degree=6)
    direct = dipole_sheets(chart, 24, 4, degree=6, quadrature=3)
    assert -0.10 < mean[0, 1] < -0.07
    assert abs(direct[0, 1]) < 0.001
    assert np.max(abs(direct)) < 0.005

    # The homogeneous columns also span the sheet field on a single
    # shell. The self work has a finite excess from the missing part
    # of u = exp(-2.5 z) orthogonal to both endpoints and the bubble.
    one = dipole_sheets(chart, 24, 1, degree=6, quadrature=3)
    q, a, d = 2.5, 6.5, np.log(2.98)
    c, x = np.exp(-q * d), a * d
    integral = (1 - c) / q
    w = np.tanh(x / 2) / a
    norm = (a * a + q * q) * (1 - c * c) / (2 * q)
    endpoints = a * ((1 + c * c) / np.tanh(x) - 2 * c / np.sinh(x))
    bubble = (integral - w * (1 + c)) ** 2 * a * a / (d - 2 * w)
    exact = 42 / 13 * (1 + c * c - 2 * c * np.exp(-x))
    np.testing.assert_allclose(one[0, 0], (norm - endpoints - bubble) / exact, atol=0.001)
    assert abs(one[0, 1]) < 0.001


def test_green_profile_work():
    """Check the radial Green functions and all three local energies."""
    from experiments.gap_native.surface_modes import shell_forms, shell_profiles

    n = np.array([1, 6, 16, 32])
    a = n + 0.5
    x, weights = legendre.leggauss(48)
    for lo, hi in [(0.0, 0.83), (0.2, 0.201)]:
        z = lo + (hi - lo) * (x + 1) / 2
        r, t = shell_profiles(n, lo, hi, z)
        for rate, origin in [(-a, lo), (a, hi)]:
            u = np.exp(rate * (z[:, None] - origin) - 1.5 * z[:, None])
            ends = np.exp(rate * (np.array([lo, hi])[:, None] - origin))
            np.testing.assert_allclose((t[:, :2] * ends).sum(axis=1), u, atol=1e-13)
            np.testing.assert_allclose((r[:, :2] * ends).sum(axis=1), (rate - 0.5) * u, atol=1e-12)
        w = weights * np.exp(3 * z) * (hi - lo) / 2
        G = np.einsum("i,ijn,ikn->njk", w, r, r)
        G += (n * (n + 1))[:, None, None] * np.einsum("i,ijn,ikn->njk", w, t, t)
        diag, off, _, _ = shell_forms(n, np.array([lo, hi]))
        expected = np.zeros_like(G)
        expected[:, 0, 0] = diag[0] + 0.5
        expected[:, 1, 1] = diag[0] - 0.5
        expected[:, 1, 0] = expected[:, 0, 1] = off[0]
        expected[:, 2, 2] = 1
        np.testing.assert_allclose(G, expected, atol=1e-10, rtol=1e-10)


def test_direct_cut(chart):
    """Splitting a sloping current preserves cross work."""
    opts = dict(
        radial_shells=[0.0, 0.15, 0.5, 1.0],
        radial_quadrature=7,
        degree=4,
        rows=14,
        cells=12,
        order=4,
        light_background=True,
    )
    a = assemble(chart, **opts)
    b = assemble(chart, **opts, cut=1.55 * RI)
    for first, second in zip(a["legs"], b["legs"], strict=True):
        assert np.linalg.norm(first["B"] - second["B"]) < 1e-10 * np.linalg.norm(first["B"])
    np.testing.assert_allclose(a["H"], b["H"], rtol=1e-10, atol=1e-10)
    for bad in [dict(radial_quadrature=3), dict(radial_quadrature=1, radial_shells=2)]:
        with pytest.raises(ValueError, match="Gauss"):
            assemble(chart, **bad)


def test_vacuum_crossings(chart):
    """Resolve derivative jumps inside the shaped vacuum remainder."""
    from experiments.gap_native.global_fields import geometry, harmonics
    from experiments.gap_native.matched_arc import vacuum_remainder
    from experiments.gap_native.surface_modes import shell_space

    from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

    rm, top = 2.6 * RI, 3.9 * RI
    space = harmonics(4, 3, top, max_order=2)
    space.update(rm=rm, arc_top=top)
    space = shell_space(space, [0, 0.6, 0.79, 0.91, 1])
    space["shell_rule"] = _unit_gauss(3)
    leg = geometry(chart, rm, 18, 12, True, 1, arc_top=top)
    a, b = (vacuum_remainder(chart, leg, space, nodes=q) for q in (10, 20))
    assert np.linalg.norm(a - b) < 1e-8 * np.linalg.norm(b)
