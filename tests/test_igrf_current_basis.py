"""Stable coordinates retain the physical FAC and interface space."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests.test_igrf_boundary_current import sources as sources
from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def basis_module(monkeypatch):
    """Load the experimental current-coordinate implementation."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    return importlib.import_module("current_basis")


def test_localized_upper_currents_balance_globally_not_in_each_patch(basis_module):
    """Keep cross-cap transport, all local lobes, and no net charge."""
    from localized_cap_currents import CapFootprints

    caps, labels = CapFootprints.ring({"cap": None}, 8, 16, quadratic=True)
    assert caps.count == 2 * 8 * 6 - 1
    np.testing.assert_allclose(caps.charge, 0, atol=2e-14)
    # A constant potential on leg one measures its net current. Each
    # remote unit patch returns through leg zero, not via its own leg.
    charge_leg_one = np.concatenate([w.sum(0) * leg for leg, _, _, w in caps.patches])
    np.testing.assert_allclose(
        caps.balanced(charge_leg_one), (labels[:, 1] == 1) & (labels[:, 2] == 2), atol=2e-14
    )
    for _, _, _, w in caps.patches:
        np.testing.assert_allclose(w.sum(0), [0, 0, 1, 0, 0, 0], atol=2e-14)


def test_cap_flux_separates_meridional_and_longitude_quadrature(basis_module):
    """Compare ∫ a² exp(i m v) dI with exact moments on both axes."""
    from localized_cap_currents import cell_fourier_moments, ring_pairs

    modes = [(0, 0, 1), (1, 1, 2), (0, 2, -0.5)]
    mid, half, width, m = 0.6, 0.2, 0.72, 20
    patches = ring_pairs(4, 8, modes, (mid - half, mid + half), width, longitude_order=28)
    fourier = cell_fourier_moments(np.arange(4) * np.pi / 2, width, m)
    # The even flux profile has unit integral and <z²> = 1/9.
    radial = mid**2 + half**2 / 9
    factors = np.array([radial, 2 * (2 * mid * half / 9), -0.5 * radial])
    for k, (_, a, v, flux) in enumerate(patches):
        angular = fourier[k // 2, m] + 1j * fourier[k // 2, 2 * m]
        assert len(a) == 8 * 28
        np.testing.assert_allclose(
            (a**2 * np.exp(1j * m * v)) @ flux, factors * angular, atol=2e-14
        )


@pytest.mark.parametrize("twist", [0.0, 0.4])
def test_localized_shell_current_follows_the_tilted_line(basis_module, monkeypatch, twist):
    """Recover the sign and size of j_r and j_DF for Y10 by hand."""
    pytest.importorskip("ducc0")
    import localized_cap_currents as lc
    from kompe import SHBasis

    def helical_line(_, points):
        a, v, f = points.T
        r, slope = lc.tube_radius("cap", a, f)
        theta = np.column_stack((0.6 + a, 2.2 - a))
        phi = (v + twist * np.log(r / lc.OUTER))[:, None]
        ct, st = np.cos(theta), np.sin(theta)
        cp, sp = np.cos(phi), np.sin(phi)
        n = np.stack((st * cp, st * sp, ct), axis=-1)
        east = np.stack(
            (-np.broadcast_to(sp, ct.shape), np.broadcast_to(cp, ct.shape), 0 * ct), axis=-1
        )
        tangent = slope[:, None, None] * (n + twist * st[..., None] * east)
        return r[:, None, None] * n, tangent

    monkeypatch.setattr(lc, "tube_curve", helical_line)
    caps, labels = lc.CapFootprints.ring({"cap": None}, 4, 10, quadratic=True)
    h = SHBasis(2, 2, legendre_method="scipy")
    ix = np.flatnonzero((h.n == 1) & (h.m == 0)).item()
    for r in (1.06, 1.39):
        jr, df = caps.shell_harmonics(h, r)
        # Angular norm 4π/3, gradient norm twice as large for l=1.
        expected = []
        for leg, a, _, w in caps.patches:
            theta = 2.2 - a if leg else 0.6 + a
            expected.append(np.vstack((np.cos(theta) @ w, -twist * np.sin(theta) ** 2 @ w / 2)))
        ref = expected[0][:, 2]
        want = np.stack(
            [expected[2 * k + leg][:, s] - (ref if s == 2 else 0) for k, leg, s in labels], axis=1
        )
        np.testing.assert_allclose(
            np.stack((jr[ix], df[ix])), want / (r * r * 4 * np.pi / 3), rtol=1e-10, atol=2e-12
        )
        if twist == 0:
            np.testing.assert_allclose(df, 0, atol=2e-12)
        # Observing a few harmonic test fields at all current elements
        # must equal reconstructing the full field of every current.
        T, P = np.random.default_rng(56).normal(size=(2, len(h.n), 3))
        np.testing.assert_allclose(
            caps.harmonic_work(h, r, T, P), T.T @ jr + P.T @ df, rtol=1e-10, atol=2e-12
        )
        np.testing.assert_allclose(caps.harmonic_work(h, r, T, None), T.T @ jr, atol=2e-12)
        np.testing.assert_allclose(caps.harmonic_work(h, r, None, P), P.T @ df, atol=2e-12)


def test_full_cap_cover_preserves_the_inner_trial_and_total_flux(basis_module):
    """New bands preserve the existing patch currents."""
    from localized_cap_currents import CapFootprints

    inner, old = CapFootprints.ring({"cap": None}, 16, 10, quadratic=True)
    full, labels = CapFootprints.ring({"cap": None}, 16, 10, quadratic=True, whole=True)
    np.testing.assert_array_equal(labels[: len(old), :3], old)
    np.testing.assert_array_equal(labels[: len(old), 3], 0)
    np.testing.assert_allclose(full.charge, 0, atol=2e-14)
    for a, b in zip(inner.patches, full.patches[: len(inner.patches)], strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    # Flux exchanged between disjoint bands is physical. Requiring
    # neutrality separately in each band would lose these currents.
    edge = sum(len(w.T) for _, _, _, w in inner.patches)
    raw = np.r_[np.zeros(edge), np.ones(full.count + 1 - edge)]
    before = raw.copy()
    transferred = full.balanced(raw)
    np.testing.assert_array_equal(raw, before)
    assert np.all(transferred[(labels[:, 2] == 2) & (labels[:, 3] > 0)] == 1)


def test_compact_cell_loads_resolve_native_spline_knots_and_fourier_modes(basis_module):
    """Compare factored loads to a direct physical source integral."""
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from surface_form import SurfaceForm, fourier

    m = 40
    y, w = roots_legendre(96)
    density = 35 / 32 * (1 - y * y) ** 3
    centres, half_width = np.array([0.3, 5.7]), 2 * np.pi / 3
    wave = cell_fourier_moments(centres, half_width, m)
    for v, exact in zip(centres, wave, strict=True):
        value = fourier(v + half_width * y, m)[0]
        np.testing.assert_allclose(
            exact,
            value.T
            @ (
                (w * density)[:, None] * np.column_stack((np.ones_like(y), y, (9 * y * y - 1) / 8))
            ),
            atol=2e-14,
        )
    form = SurfaceForm(
        np.array([0, 1]),
        np.array([0.3, 0.6]),
        None,
        None,
        np.ones((2, 2 * m + 1)),
        charts=(("cap", 0), ("cap", 1)),
        intervals=18,
        m=m,
        degree=7,
    )
    cell, _ = CapFootprints.ring({"cap": None}, 4, 14, quadratic=True, whole=True)
    direct, _ = CapFootprints.ring({"cap": None}, 4, 96, quadratic=True, whole=True)
    exact = cell.shell_load(form, 1.24, panel_order=14)
    np.testing.assert_allclose(exact, cell.shell_load(form, 1.24, panel_order=10), atol=7e-12)
    np.testing.assert_allclose(exact, direct.shell_load(form, 1.24, panel_order=None), atol=2e-10)
    # An independent two-leg observer is not a trial polynomial.
    held = [(1, np.array([0.18, 0.41]), np.array([0.37, 0.91]), np.array([1.0, -1.0]))]
    both, _ = CapFootprints.ring({"cap": None}, 4, 14, quadratic=True, whole=True, held=held)
    measured = CapFootprints({"cap": None}, held).shell_load(form, 1.24)
    np.testing.assert_allclose(both.shell_load(form, 1.24)[..., -1:], measured, atol=2e-14)


def test_tensor_refinement_is_neutral_nested_and_uses_the_same_physical_cells(basis_module):
    """New powers resolve the current, not its support or net flux."""
    from localized_cap_currents import CapFootprints, cell_modes, cell_polynomials

    old, original = CapFootprints.ring({"cap": None}, 16, 18, quadratic=True, whole=True)
    full, labels = CapFootprints.ring(
        {"cap": None}, 16, 18, quadratic=True, whole=True, refinement=(1, 5)
    )
    np.testing.assert_array_equal(labels[: old.count], original)
    assert full.count - old.count == (6**2 - 6) * 8 * 2
    np.testing.assert_allclose(full.charge, 0, atol=2e-14)
    degree = np.array(cell_modes(5))[:, :2].astype(int)
    for k in range(8):
        for leg in (0, 1):
            old_patch = old.patches[32 + 2 * k + leg]
            patch = full.patches[len(old.patches) + 2 * k + leg]
            assert patch[0] == old_patch[0] == leg
            np.testing.assert_array_equal(patch[1:3], old_patch[1:3])
            lab = labels[old.count :][
                (labels[old.count :, 0] == 2 * k) & (labels[old.count :, 1] == leg)
            ]
            assert np.all(lab[:, 3] == 1)
            selected = degree[lab[:, 2]]
            assert len(np.unique(selected, axis=0)) == 30
            assert np.all(selected.sum(1) > 2)
            np.testing.assert_allclose(patch[-1].sum(0), 0, atol=2e-14)
    z, w = roots_legendre(10)
    J = cell_polynomials(z, 5)
    metric = J.T @ ((w * 35 / 32 * (1 - z * z) ** 3)[:, None] * J)
    np.testing.assert_allclose(metric, np.diag(metric.diagonal()), atol=2e-15)
    assert np.all(metric.diagonal() > 0)


def test_new_current_modes_have_the_same_native_and_direct_shell_loads(basis_module):
    """Test all mixed modes against independent direct integration."""
    from localized_cap_currents import CapFootprints
    from surface_form import SurfaceForm

    form = SurfaceForm(
        np.array([0, 1]),
        np.array([0.3, 0.6]),
        None,
        None,
        np.ones((2, 49)),
        charts=(("cap", 0), ("cap", 1)),
        intervals=12,
        m=24,
        degree=5,
    )
    cap, _ = CapFootprints.ring(
        {"cap": None}, 4, 120, quadratic=True, whole=True, refinement=(1, 5)
    )
    narrow = CapFootprints({"cap": None}, cap.patches[-4:], bands=cap.bands[-1:])
    actual = narrow.shell_load(form, 1.24)
    direct = narrow.shell_load(form, 1.24, panel_order=None)
    np.testing.assert_allclose(actual, direct, atol=2e-9)


def test_grazing_fac_adds_only_the_two_missing_traces(basis_module):
    """Both profiles are neutral and complete the bounded edge space."""
    from localized_cap_currents import meridional_flux

    z, w = roots_legendre(18)
    s = (1 + z) / 2
    edge = meridional_flux(z, np.ones_like(z), np.array([1, 2]), grazing=True)
    np.testing.assert_allclose(w @ edge, 0, atol=1e-14)
    # Removing (1-s)^3 gives a linear and a quadratic leading term,
    # both with exactly the normalized old cubic subtracted.
    np.testing.assert_allclose(
        edge / (1 - s[:, None]) ** 3,
        np.column_stack((10 * s - 70 * s**3, 30 * s**2 - 70 * s**3)),
        atol=2e-12,
    )
    interior = meridional_flux(z, np.ones_like(z), np.arange(3))
    span = np.column_stack((edge, interior))
    # Manufacture all bounded currents of the same polynomial degree.
    target = (1 - s[:, None]) ** 3 * s[:, None] ** np.arange(1, 6)
    coeff, _, rank, _ = np.linalg.lstsq(span, target, rcond=None)
    assert rank == 5
    np.testing.assert_allclose(span @ coeff, target, atol=2e-15)


@pytest.mark.parametrize("radius", [1.08, 1.30, 1.49])
def test_closed_shell_source_rule_recovers_degree_64_flux_integral(radius):
    """Integrate native closed FAC profiles against known flux."""
    from scipy.special import eval_legendre
    from scripts.tools.check_igrf_spectral_energy import shell_volume_rule

    # z=2 sin(a)^2-1; the sphere is reached only above its
    # turning angle, where z=z0. The upper limit is z=1.
    p = np.arange(1, 65)
    z0 = 2 * (radius - INNER) / (OUTER - INNER) - 1
    expected = (eval_legendre(p - 1, z0) - eval_legendre(p + 1, z0)) / (2 * (2 * p + 1))
    rules, _ = shell_volume_rule(radius, 96, logarithmic=True)
    _, a, w, _ = rules[0]
    actual = (w * np.sin(2 * a)) @ eval_legendre(p, 2 * np.sin(a[:, None]) ** 2 - 1)
    np.testing.assert_allclose(actual, expected, atol=3e-13, rtol=0)


def test_grazing_fac_native_work_uses_the_same_signed_volume_flux(basis_module):
    """Check both legs' shell loads by direct surface integration."""
    from localized_cap_currents import CapFootprints, ring_pairs
    from surface_form import SurfaceForm

    b, h = (0, np.pi / 8), np.pi / 6
    modes = [(i, j, 1) for i in (1, 2) for j in range(3)]
    cap = CapFootprints(
        {"cap": None}, ring_pairs(1, 88, modes, b, h, grazing=True), bands=[(1, b, h, modes, True)]
    )
    form = SurfaceForm(
        np.array([0, 1]),
        np.array([0.3, 0.6]),
        None,
        None,
        np.ones((2, 25)),
        charts=(("cap", 0), ("cap", 1)),
        intervals=12,
        m=12,
        degree=5,
    )
    for r in (1.12, 1.43, OUTER - 1e-5):
        np.testing.assert_allclose(
            cap.shell_load(form, r), cap.shell_load(form, r, panel_order=None), atol=3e-9
        )


@pytest.mark.parametrize("leg", [0, 1])
def test_finite_grazing_patch_current_matches_exact_primitive(basis_module, leg):
    """Clipped edges, periodic footprints and the global return."""
    from grazing_current_contours import cap_patch_current
    from localized_cap_currents import CapFootprints, ring_pairs
    from scipy.special import betainc

    b, h = (0, np.pi / 8), np.pi / 6
    bands = [(1, b, h, [(0, 0, 1)], False), (1, b, h, [(1, 0, 1), (2, 0, 1)], True)]
    patches = []
    for count, bounds, half, modes, edge in bands:
        patches.extend(ring_pairs(count, 14, modes, bounds, half, grazing=edge))
    cap = CapFootprints({"cap": None}, patches, transfers=[0, 1], bands=bands)
    s = 0.47
    ub = [OUTER - 0.02, OUTER / np.cos(s * b[1]) ** 2]
    vb = h * np.array([-1.3, 0.72])
    # Signed beta(2,4) and beta(3,4) profiles, each returned
    # through beta(4,4). Longitude has the same beta(4,4) envelope.
    base = betainc(4, 4, s)
    trace = betainc([2, 3], 4, s) - base
    expected = np.zeros(5)
    expected[0] = (2 * leg - 1) * base
    expected[1 + 2 * leg : 3 + 2 * leg] = trace
    expected *= betainc(4, 4, (1 + vb[1] / h) / 2)
    for turns in (-1, 0, 1):
        np.testing.assert_allclose(
            cap_patch_current(cap, leg, ub, vb + turns * 2 * np.pi), expected, atol=5e-14
        )


@pytest.mark.parametrize("radius", [INNER, OUTER])
def test_compact_fac_endpoints_use_the_actual_boundary_scalar_charts(basis_module, radius):
    """Pair the same travelling current with each boundary's scalar."""
    from closed_hodge_check import meridian as lower_meridian
    from localized_cap_currents import CapFootprints, ring_pairs
    from surface_form import SurfaceForm
    from upper_chart_hodge import meridian as upper_meridian

    b, h = (0, np.pi / 8), np.pi / 6
    modes = [(1, 0, 1), (2, 0, 1)]
    cap = CapFootprints(
        {"cap": None}, ring_pairs(1, 48, modes, b, h, grazing=True), bands=[(1, b, h, modes, True)]
    )
    charts = (
        (("cap", 1), ("cap", 0))
        if radius == OUTER
        else (("cap", 1), ("closed", 1), ("closed", 0), ("cap", 0))
    )
    form = SurfaceForm(
        np.array([0]),
        np.array([0.5]),
        None,
        None,
        np.ones((1, 9)),
        charts=charts,
        intervals=6,
        m=3,
        degree=3,
    )
    loads = cap.shell_load(form, radius)
    for patch, (region, leg) in enumerate(charts):
        if region != "cap":
            continue
        # Greville coefficients reproduce the scalar q. It vanishes
        # at the shared edge and is regular at the pole.
        coeff = np.zeros(form.shape)
        k = form.bases[patch].k
        q = np.convolve(form.bases[patch].t[1:-1], np.ones(k) / k, mode="valid")
        start = patch * (len(q) - 1)
        coeff[start : start + len(q), 0] = q[::-1] if patch < len(charts) // 2 else q
        to_q = upper_meridian if radius == OUTER else lower_meridian
        expected = np.concatenate(
            [
                to_q(a, "cap")[0] @ w if side == leg else np.zeros(w.shape[1])
                for side, a, _, w in cap.patches
            ]
        )
        np.testing.assert_allclose(np.einsum("nm,nmf->f", coeff, loads), expected, atol=3e-14)


def test_spectral_flux_increments_preserve_closed_returns(basis_module, geometry):
    """Split by degree and recover direct flux on curved legs."""
    pytest.importorskip("ducc0")
    from grazing_current_observation import grouped_flux
    from kompe import SHBasis
    from localized_cap_currents import CapFootprints, ring_pairs

    b = (0, np.pi / 8)
    modes = [(0, 0, 1), (1, 0, 1)]
    patches = ring_pairs(3, 9, modes, b, np.pi / 6)
    extra = ring_pairs(3, 9, [(2, 1, 1)], b, np.pi / 6, grazing=True)
    cap = CapFootprints(geometry, patches + extra, transfers=np.arange(0, 12, 2))
    pair = grouped_flux(cap)
    full = SHBasis(9, 9, legendre_method="scipy")
    rng = np.random.default_rng(33)
    T, P = rng.normal(size=(2, len(full.n), 2))
    radius = 1.27
    jr, df = cap.shell_harmonics(full, radius)
    expected = T.T @ jr + P.T @ df
    parts = 0
    for lo, hi in ((1, 4), (5, 9)):
        h = SHBasis(hi, hi, min_degree=lo, legendre_method="scipy")
        keep = (full.n >= lo) & (full.n <= hi)
        np.testing.assert_array_equal(full.m[keep], h.m)
        parts += pair(h, radius, T[keep], P[keep])
    np.testing.assert_allclose(parts, expected, rtol=1e-10, atol=4e-12)


@pytest.mark.parametrize("longitudes", [67, 80])
def test_cap_ring_harmonic_work_matches_direct_tilted_line_flux(
    basis_module, geometry, longitudes
):
    """Integrate both field components on balanced, curved cap lines."""
    from cap_ring_work import ring_work
    from kompe import SHBasis
    from localized_cap_currents import CapFootprints, ring_pairs

    r = (INNER + OUTER) / 2
    bands = [
        (2, (0.13, 0.66), 1.9, [(0, 0, 1), (2, 1, 2), (1, 3, 3)], False),
        (2, (0.0, 0.39), 0.74, [(1, 1, 2), (2, 0, 1)], True),
    ]
    patches = []
    for count, bounds, width, modes, edge in bands:
        patches.extend(ring_pairs(count, 48, modes, bounds, width, grazing=edge))
    cap = CapFootprints(geometry, patches, transfers=[0, 3, 6, 9], bands=bands)
    h = SHBasis(20, 17, legendre_method="scipy")
    rng = np.random.default_rng(403)
    T, P = rng.normal(size=(2, len(h.n), 2))
    ft = ring_work(cap, h, r, T, None, 36, longitudes)
    fp = ring_work(cap, h, r, None, P, 36, longitudes)
    np.testing.assert_allclose(ft, cap.harmonic_work(h, r, T, None), atol=2e-11)
    np.testing.assert_allclose(fp, cap.harmonic_work(h, r, None, P), atol=2e-11)
    np.testing.assert_allclose(ring_work(cap, h, r, T, P, 36, longitudes), ft + fp, atol=2e-11)
    assert max(abs(fp.ravel())) > 0.1


@pytest.mark.parametrize("coordinate", ["angle", "sine"])
def test_cap_phase_selection_keeps_profiles_without_repeated_storage(basis_module, coordinate):
    """Selected, repeated and unsorted phases retain exact values."""
    cap = basis_module.CapPolynomials(12, 4, coordinate=coordinate)
    angle = np.linspace(0, np.pi / 2, 17)
    selected = [7, 0, 2, 7]
    full = cap.values(angle)
    values = cap.values(angle, phases=selected)
    np.testing.assert_array_equal(values, full[..., selected])
    assert values.nbytes == full.nbytes * len(selected) // full.shape[-1]


def test_restricted_currents_keep_tied_boundary_potentials(basis_module, geometry):
    """Restrict the physical subspace, including the sheet lifting."""
    basis = basis_module.CurrentBasis(
        geometry, closed=(4, 2), cap=(6, 3), log_order=2, paired_log=True
    )
    old = basis.coordinates()
    trial = np.random.default_rng(371).normal(size=(basis.count, 3))
    chosen = basis.coordinates(trial)
    assert chosen["count"] == 3
    for key in ("regular", "logarithmic", "lifting"):
        np.testing.assert_allclose(chosen[key], old[key] @ trial)
        assert np.linalg.norm(chosen[key]) > 0


@pytest.mark.parametrize("coordinate", ["angle", "sine"])
def test_regular_cap_modes_span_the_balanced_physical_profiles(basis_module, geometry, coordinate):
    """Verify the physical span and the global flux constraint."""
    basis = basis_module.CurrentBasis(
        geometry,
        closed=(4, 2),
        cap=(6, 3),
        log_order=2,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    degree, order = 3, 2
    A = basis.regular_cap_modes(degree, order)
    width = 2 * order + 1
    count = (degree + 1) * width
    assert A.shape == (basis.count, 2 * count - 1)
    primitive = basis.embedding @ A
    np.testing.assert_allclose(basis.net_flux @ primitive, 0, atol=2e-14)
    for key in ("closed", "sheet0", "sheet1", "logarithm"):
        np.testing.assert_array_equal(primitive[basis.slices[key]], 0)
    rng = np.random.default_rng(702)
    a, v = rng.uniform(0, np.pi / 2, 110), rng.uniform(0, 2 * np.pi, 110)
    q = 2 * a / np.pi if coordinate == "angle" else np.sin(a)
    # These Legendre polynomials span every polynomial through degree
    # three, independent of the recurrence that constructs the modes.
    powers = basis.cap_polynomials.powers[(np.arange(width) + 1) // 2]
    raw = (
        q[:, None, None]
        * np.sin(a)[:, None, None]
        * np.cos(a)[:, None, None] ** powers
        * legvander(2 * q - 1, degree)[:, :, None]
        * basis_module.labels_fourier(v, order)[:, None, :]
    ).reshape(len(a), count)
    expected = np.kron(np.eye(2), raw)
    observed = []
    for leg in (0, 1):
        # The value of beta at grazing is solely the singular row.
        np.testing.assert_array_equal(
            primitive[basis.slices[f"cap{leg}"]][: 2 * basis.cap[1] + 1], 0
        )
        beta, log = basis.source_profiles(A, "cap", a, v, leg=leg)
        np.testing.assert_array_equal(log, 0)
        observed.append(beta)
    observed = np.vstack(observed)
    coefficients = np.linalg.lstsq(expected, observed, rcond=None)[0]
    np.testing.assert_allclose(expected @ coefficients, observed, rtol=5e-13, atol=3e-13)
    assert np.linalg.matrix_rank(coefficients) == 2 * count - 1


def test_regular_cap_toroidal_work_and_ribbon_reciprocity(basis_module, geometry):
    """Sphere harmonics and a closed circuit test the toroidal field."""
    from experiments.igrf.current_harmonics import shell_current_operator
    from kompe import SHBasis
    from regular_cap_magnetic_work import shell_work
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
    from scripts.tools.observe_native_ribbon_flux import ribbon_edges

    current = basis_module.CurrentBasis(
        geometry, closed=(4, 2), cap=(6, 2), log_order=2, paired_log=True, cap_coordinate="angle"
    )
    modes = current.regular_cap_modes(0, 1)
    src = current.coordinates()
    for part in ("regular", "logarithmic", "lifting"):
        src[part] = src[part] @ modes
    src["count"] = modes.shape[1]
    radius = 1.22
    endpoint = dict(
        region="closed", leg=None, apex_bounds=[1.39, 1.39], longitude_bounds=[0.5, 0.7]
    )
    edges, incidence = ribbon_edges([endpoint])
    # Zero averaging width: the finite observer must give precisely
    # the oriented difference of the same four field-line legs.
    circuit = ClosedRibbonBundle(1.39, 0.6, 0.2, 0.0, 0.0)
    w = shell_work(
        geometry, src, 1, radius, (12, 16, 80, 6), [circuit], [circuit], edges, incidence
    )
    np.testing.assert_allclose(w["sharp_flux"], w["finite_flux"], atol=2e-12)
    np.testing.assert_allclose(w["field_work"], w["self_work"], rtol=4e-8, atol=1e-10)
    np.testing.assert_allclose(w["closed_control"], w["reversed_closed_control"], atol=2e-11)
    np.testing.assert_allclose(w["raw_net_current"], 0, atol=1e-12)
    # Both old and new currents must be represented on one shell:
    # self energies alone cannot detect an inconsistent mutual work.
    n = len(w["self_work"])
    np.testing.assert_allclose(w["all_current_gram"][-n:, -n:], w["field_work"], atol=2e-10)
    np.testing.assert_allclose(w["all_current_gram"][:-n, -n:], w["parent_mutual"], atol=2e-10)
    np.testing.assert_allclose(
        w["all_circuit_flux"][:, -n:], np.vstack((w["sharp_flux"], w["finite_flux"])), atol=2e-10
    )

    harmonics = SHBasis(32, 32, legendre_method="scipy")
    ell = np.asarray(harmonics.n)
    operator, _ = shell_current_operator(
        geometry, harmonics, radius, src, order=36, longitudes=96, method="direct"
    )
    jr = operator(np.eye(src["count"]))[0, :, 1:]
    errors = []
    for cutoff in (8, 16, 32):
        take = ell <= cutoff
        degree = ell[take]
        psi = (radius**2 / (degree * (degree + 1)))[:, None] * jr[take]
        area = radius**2 * 4 * np.pi / (2 * degree + 1)
        H = psi.T @ (area[:, None] * jr[take])
        errors.append(np.linalg.norm(H - w["self_work"]) / np.linalg.norm(w["self_work"]))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 5e-4


def test_zero_normal_restriction_uses_current_sources_not_magnetic_roundoff(basis_module):
    """Do not lose a small FAC or give a pure potential a current."""
    from unrestricted_boundary_rate import zero_normal_current_indices

    # The first slot is a pure potential, the second a small FAC,
    # the third a sheet, the fourth an excluded dependent direction.
    # The last two are explicitly appended physical current returns.
    native = dict(regular=np.array([[0, 1e-23, 0, 1]]), logarithmic=np.array([[0, 0, 1, 0]]))
    ids = np.array([3, 8, 10, 11, 21, 22])
    np.testing.assert_array_equal(
        zero_normal_current_indices(native, ids, [3, 8, 10, 21, 22]), [1, 2, 4, 5]
    )


def test_smooth_cap_test_is_the_unrepresented_part_of_the_voltage(basis_module):
    """Compare surface work with a direct sampled projection."""
    from regular_cap_weak_faraday import voltage_probes

    rng = np.random.default_rng(2478)
    labels = np.array([(0, 0, 0), (0, 1, 1), (1, 2, 5), (0, 3, 2), (1, 1, 8)])
    jr = rng.normal(size=(31, len(labels)))
    phi = rng.normal(size=(31, 2))
    f = -jr.T @ phi
    coverage = dict(
        current_gram=jr.T @ jr, upper_and_lower_work=np.stack((f, f)), labels_leg_p_phase=labels
    )
    probes, _ = voltage_probes(coverage, np.eye(2), np.sum(phi**2, axis=0))
    kept = (labels[:, 1] <= 2) & (labels[:, 2] <= 6)
    ref = jr[:, kept] @ np.linalg.lstsq(jr[:, kept], phi, rcond=None)[0]
    full = jr @ np.linalg.lstsq(jr, phi, rcond=None)[0]
    np.testing.assert_allclose(jr @ probes[:, :2], ref, atol=3e-14)
    np.testing.assert_allclose(jr @ probes[:, 2:], full - ref, atol=3e-14)
    np.testing.assert_allclose(jr[:, kept].T @ (jr @ probes[:, 2:]), 0, atol=3e-14)


@pytest.mark.parametrize("pmax", [2, 3, 4, 5])
def test_broad_cap_polynomial_intersection_preserves_the_full_balanced_span(basis_module, pmax):
    """Prove the quotient against independently sampled polynomials."""
    from regular_cap_switch import common_cap_coordinates
    from scipy.linalg import block_diag, orth

    q = np.linspace(0.025, 0.975, 18)
    # Ten independent cap/phase channels. Use a nontrivial common net
    # flux functional; balancing each leg separately must fail.
    w = np.tile(1 + q, 10) * np.repeat(
        [1, 0.2, -0.3, 0.12, 0.35, -1, 0.4, 0.1, -0.25, 0.3], len(q)
    )
    old = block_diag(
        *(
            [
                np.column_stack(
                    [q**2 * (1 - q) ** 2 * t for t in ((1 - q) ** 2, q * (1 - q), q * q)]
                )
            ]
            * 10
        )
    )
    new = block_diag(*([np.column_stack([q ** (k + 1) for k in range(pmax + 1)])] * 10))

    def balanced(a):
        net = w @ a
        return a[:, 1:] - a[:, :1] * (net[1:] / net[0])

    broad, regular = balanced(old), balanced(new)
    lab = np.array([(leg, k, m) for leg in range(2) for m in range(5) for k in range(pmax + 1)])[
        1:
    ]
    keep = common_cap_coordinates(lab)
    assert np.sum(~keep) == max(0, 10 * (pmax - 2) - 1)
    if np.any(~keep):
        Q = orth(np.column_stack((broad, regular[:, keep])))
        missing = regular[:, ~keep]
        np.testing.assert_allclose(Q @ (Q.T @ missing), missing, atol=2e-13)


def test_finite_open_ribbon_preserves_charge_orientation_and_voltage(basis_module, geometry):
    """Averaging translates both endpoints; it does not clip a cap."""
    from open_cap_observer import footprints

    paths = [
        ("cap", 0, "apex", 0.6, [1.56, 1.70], [0.6, 0.6]),
        ("cap", 1, "longitude", 0.9, [1.62, 1.62], [0.81, 0.99]),
    ]
    nodes, span = footprints(geometry, paths, 250, 6371200, 8)
    assert span.shape == (2, 2) and np.all(span > 0)
    for thin, wide in zip(nodes[:2], nodes[2:], strict=True):

        def voltage(row):
            _, a, v, w = row
            np.testing.assert_allclose([w[w < 0].sum(), w[w > 0].sum()], [-1, 1], atol=2e-14)
            return -w @ (a * a + v)

        np.testing.assert_allclose(voltage(thin), voltage(wide), atol=2e-14)
    with pytest.raises(ValueError, match="fit within"):
        footprints(geometry, paths, 10000, 6371200, 8)


def test_reciprocal_ribbon_load_matches_the_full_signed_footprints(basis_module, geometry):
    """Preserve both circuit orientations on the two hemispheres."""
    from cap_toroidal_observer import footprint_loads
    from localized_cap_currents import CapFootprints
    from open_cap_observer import footprints
    from surface_form import SurfaceForm

    paths = [
        ("cap", 0, "apex", 0.4, [1.55, 1.7], [0.4, 0.4]),
        ("cap", 1, "longitude", 2.1, [1.8, 1.8], [2.2, 1.9]),
    ]
    nodes, _ = footprints(geometry, paths, 250, 6371200, 12)
    z, w = roots_legendre(12)
    w *= (35 / 32) * (1 - z**2) ** 3
    form = SurfaceForm(
        np.array([0, 1]),
        np.array([0.3, 0.6]),
        None,
        None,
        np.ones((2, 17)),
        charts=(("cap", 0), ("cap", 1)),
        intervals=8,
        m=8,
        degree=3,
    )
    for r in (1.04, 1.3, OUTER - 1e-6):
        native = footprint_loads(form, r, nodes[2:], w)
        direct = CapFootprints(geometry, nodes[2:]).shell_load(form, r)
        np.testing.assert_allclose(native, direct, atol=3e-15)


@pytest.mark.parametrize("radius", [1.12, 1.37, OUTER - 1e-7])
@pytest.mark.parametrize("method", ["direct", "ducc"])
@pytest.mark.parametrize("coordinate", ["sine", "angle"])
def test_cached_current_shell_is_the_same_field_and_exact_adjoint(
    basis_module, geometry, monkeypatch, radius, method, coordinate
):
    """Retain all currents without caching their unit fields."""
    from experiments.igrf import current_harmonics
    from kompe import SHBasis
    from scripts.tools.check_igrf_spectral_energy import shell_current_moments

    if method == "ducc":
        pytest.importorskip("ducc0")
    current = basis_module.CurrentBasis(
        geometry,
        closed=(4, 3),
        cap=(3, 2),
        log_order=2,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    maps = current.coordinates()
    harmonics = SHBasis(6, 4, min_degree=2, legendre_method="scipy")
    operator, sizes = current_harmonics.shell_current_operator(
        geometry, harmonics, radius, maps, order=16, longitudes=24, method=method
    )
    rng = np.random.default_rng(131)
    amplitudes = rng.normal(size=(current.count, 3))
    expected = shell_current_moments(
        geometry,
        harmonics,
        radius,
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        coordinates=maps["regular"] @ amplitudes,
        closed_log_coordinates=maps["logarithmic"] @ amplitudes,
        cap_basis=maps["cap_basis"],
        order=16,
        longitudes=24,
    )

    def no_repreparation(*args, **kwargs):
        raise AssertionError("Geometry must be prepared once, not per action.")

    monkeypatch.setattr(current_harmonics, "tube_jacobian", no_repreparation)
    monkeypatch.setattr(current_harmonics, "current_flux_density", no_repreparation)
    actual = operator(amplitudes)
    np.testing.assert_allclose(actual, expected, rtol=5e-11, atol=2e-10)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 3e-13
    probe = rng.normal(size=actual.shape)
    adjoint = operator.adjoint()(probe)
    left = probe.reshape(-1, 3).T @ actual.reshape(-1, 3)
    right = adjoint.T @ amplitudes
    np.testing.assert_allclose(left, right, rtol=2e-12, atol=4e-11)
    # Pure radial and tangential work still obey reciprocity, without
    # transforming a zero field of the other kind at every chart.
    synth = current_harmonics.source_synthesis
    calls = set()

    def record(*args, **kwargs):
        calls.add(kwargs.get("vector", False))
        return synth(*args, **kwargs)

    monkeypatch.setattr(current_harmonics, "source_synthesis", record)
    for horizontal in (False, True):
        part = probe.copy()
        part[0 if horizontal else slice(1, None)] = 0
        calls.clear()
        paired = operator.adjoint()(part)
        assert calls == {horizontal}
        np.testing.assert_allclose(
            paired.T @ amplitudes,
            part.reshape(-1, 3).T @ actual.reshape(-1, 3),
            rtol=2e-12,
            atol=4e-11,
        )
    np.testing.assert_allclose(operator(amplitudes[:, 0]), actual[..., 0], atol=2e-11)
    assert sizes["geometry_profile_bytes"] > 0


@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_radial_current_observes_charge_before_discarding_the_monopole(
    basis_module, geometry, method, monkeypatch
):
    """Check balanced and unbalanced currents against endpoint flux."""
    from experiments.igrf import current_harmonics as ch
    from kompe import SHBasis

    if method == "ducc":
        pytest.importorskip("ducc0")
    currents = basis_module.CurrentBasis(
        geometry, closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True
    )
    sources = currents.coordinates(primitive=True)
    r = 1.28
    rule = dict(order=48, longitudes=32, method=method)
    mean_free = SHBasis(5, 4, legendre_method="scipy")
    basis = SHBasis(5, 4, mean_free=False, legendre_method="scipy")
    rng = np.random.default_rng(47615)
    x = rng.normal(size=(currents.primitive_count, 2))
    x[:, 1] = currents.embedding @ rng.normal(size=currents.count)
    assert abs(currents.net_flux @ x[:, 0]) > 0.1
    full, _ = ch.shell_current_operator(geometry, mean_free, r, sources, **rule)
    reference = full(x)[0]

    pairing = ch.source_pairings

    def scalar_pairing(*args, vector=False, **kwargs):
        assert not vector, "No vector transform is needed for j_r."
        return pairing(*args, **kwargs)

    monkeypatch.setattr(ch, "source_pairings", scalar_pairing)
    radial, _ = ch.shell_current_operator(geometry, basis, r, sources, radial_only=True, **rule)
    jr = radial(x)
    keep = np.asarray(basis.n) > 0
    np.testing.assert_allclose(jr[keep], reference, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(4 * np.pi * r**2 * jr[~keep][0], currents.net_flux @ x, atol=3e-10)
    probe = rng.normal(size=jr.shape)
    np.testing.assert_allclose(radial.adjoint()(probe).T @ x, probe.T @ jr, atol=4e-10)


@pytest.mark.parametrize("radius", [1.020225, 1.37, OUTER - 1e-7])
def test_disk_backed_current_geometry_preserves_fields_and_work(
    basis_module, geometry, tmp_path, radius
):
    """Keep all currents without keeping every shell in RAM."""
    from experiments.igrf.current_harmonics import shell_current_operator
    from kompe import SHBasis

    current = basis_module.CurrentBasis(
        geometry, closed=(4, 3), cap=(3, 2), log_order=2, paired_log=True, cap_coordinate="angle"
    )
    arguments = (geometry, SHBasis(6, 4, legendre_method="scipy"), radius, current.coordinates())
    options = dict(order=16, longitudes=24, method="direct")
    memory, resident = shell_current_operator(*arguments, **options)
    mapped, storage = shell_current_operator(*arguments, **options, storage=tmp_path / "shell")
    rng = np.random.default_rng(228)
    state = rng.normal(size=(current.count, 3))
    work = rng.normal(size=(*memory.output_shape, 3))
    np.testing.assert_allclose(mapped(state), memory(state), rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(
        mapped.adjoint()(work), memory.adjoint()(work), rtol=2e-13, atol=2e-13
    )
    assert resident["mapped_geometry_bytes"] == 0
    assert 0 < storage["mapped_geometry_bytes"] < storage["geometry_profile_bytes"]
    assert storage["geometry_profile_bytes"] == resident["geometry_profile_bytes"]
    assert (
        sum(p.stat().st_size for p in (tmp_path / "shell").glob("*.npy"))
        >= storage["mapped_geometry_bytes"]
    )


@pytest.mark.parametrize("coordinate", ["angle", "sine"])
def test_cached_current_shell_shares_identical_cap_profiles(
    basis_module, geometry, monkeypatch, coordinate
):
    """Prepare each meridional profile once, retaining all phases."""
    from experiments.igrf.current_harmonics import shell_current_operator
    from kompe import SHBasis

    current = basis_module.CurrentBasis(
        geometry,
        closed=(4, 4),
        cap=(3, 3),
        log_order=2,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    maps = current.coordinates()
    cap, observed = maps["cap_basis"], []
    evaluate = cap.values

    def record(angle, *, phases=None):
        observed.append(phases)
        return evaluate(angle, phases=phases)

    monkeypatch.setattr(cap, "values", record)
    shell_current_operator(
        geometry,
        SHBasis(4, 4, legendre_method="scipy"),
        1.23,
        maps,
        order=12,
        longitudes=24,
        method="direct",
    )
    powers = cap.powers[np.r_[0, np.repeat(np.arange(1, cap.order + 1), 2)]]
    first = np.unique(powers, return_index=True)[1]
    assert len(observed) == 2  # Volume profiles and their grazing trace.
    for phases in observed:
        np.testing.assert_array_equal(phases, first)


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_coupled_magnetic_potential_signs_from_physical_fields(
    basis_module, geometry, monkeypatch, upper, method
):
    """Fix both potential signs with independent Cartesian fields."""
    from kompe import SHBasis

    if method == "ducc":
        pytest.importorskip("ducc0")
    observer = importlib.import_module("coupled_magnetic_check")
    radius = OUTER if upper else INNER
    source_cf, source_df, free_df = 0.7, -0.2, 0.4

    def physical_fields(coeff, table, intervals, m, **kwargs):
        n = table["points"] / radius
        value = n[:, 2]
        gradient = (np.array([0, 0, 1]) - value[:, None] * n) / radius
        a, b = (source_cf, source_df) if intervals == 4 else (0, free_df)
        return (
            value[:, None] * np.array([a, b]),
            a * gradient[..., None],
            b * np.cross(n, gradient)[..., None],
        )

    monkeypatch.setattr(observer, "hodge_fields", physical_fields)
    basis = SHBasis(3, 3, legendre_method="scipy")
    name = "upper" if upper else "lower"
    saved = {name + "_source": np.zeros(1), name + "_scalar": np.zeros((1, 1, 1))}
    options = {name + "_source": [4, 1, 24, 8, 3], name + "_scalar": [6, 1, 3]}
    actual = observer.boundary_moments(
        saved,
        options,
        geometry,
        basis,
        upper=upper,
        order=24,
        longitudes=64,
        harmonic_method=method,
    )
    expected = np.zeros_like(actual)
    index = np.flatnonzero((np.asarray(basis.n) == 1) & (np.asarray(basis.m) == 0))[0]
    expected[:2, index, 0] = source_df + (-free_df if upper else free_df)
    expected[2, index, 0] = (-1 if upper else 1) * source_cf
    np.testing.assert_allclose(actual, expected, atol=2e-10)


def test_coupled_magnetic_green_energy_keeps_all_cross_terms(basis_module):
    """Check mixed fields, both boundary traces and independent curl."""
    from kompe import SHBasis

    observer = importlib.import_module("coupled_magnetic_check")
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    rng = np.random.default_rng(593)
    jr, jdf = rng.normal(size=(2, len(ell), 2))
    half_span = np.sqrt(OUTER - INNER) / 2
    coefficients = np.zeros((2, 3, len(ell), 2))
    coefficients[0, 0] = jr
    coefficients[:, 1] = half_span * 2 * jr / N[:, None]
    coefficients[:, 2] = half_span * jdf
    currents = dict(
        basis=basis, coefficients=coefficients, source="independent-segments", current_field="free"
    )
    chi, upper = rng.normal(size=(2, len(ell), 2))
    radius, step = 1.24, 0.0003
    stencils = radius + step * np.array([-2, -1, 0, 1, 2])
    values, _, energy = observer.field_and_energy(
        currents, chi, upper, radii=np.r_[INNER, OUTER, stencils], green_order=48, energy_order=48
    )
    np.testing.assert_allclose(
        INNER * (values[0, 1] - values[0, 0] / ell[:, None]), chi, atol=2e-14
    )
    np.testing.assert_allclose(OUTER * values[1, 1], upper, atol=2e-14)
    assert energy["relative_identity_error"] < 2e-14
    assert np.linalg.norm(energy["current_potential_twice"]) > 0.1
    assert energy["normal_coordinates"]["relative_cross"] < 2e-14
    assert energy["normal_coordinates"]["relative_energy_change"] < 2e-14
    derivative = np.einsum("s,sckf->ckf", np.array([1, -8, 0, 8, -1]) / (12 * step), values[2:])
    b = values[4]
    curl = np.stack(
        (
            -N[:, None] * b[2] / radius,
            -derivative[2] - b[2] / radius,
            derivative[1] + (b[1] - b[0]) / radius,
        )
    )
    np.testing.assert_allclose(curl, np.stack((jr, 2 * jr / N[:, None], jdf)), atol=3e-10)
    np.testing.assert_allclose(
        derivative[0] + (2 * b[0] - N[:, None] * b[1]) / radius, 0, atol=3e-10
    )


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("repeated", [False, True])
def test_factorized_hodge_evaluation_retains_arbitrary_paths(basis_module, upper, repeated):
    """Check unsorted charts, repeated rings, batches and blocking."""
    observer = importlib.import_module("coupled_magnetic_check")
    hodge = importlib.import_module("closed_hodge_check")
    rng = np.random.default_rng(22)
    charts = observer.UPPER_CHARTS if upper else observer.CHARTS
    coordinate = observer.upper_meridian if upper else observer.meridian
    radius = OUTER if upper else INNER
    intervals, m, degree, count = 7, 4, 3, 2301
    spline = hodge.splines(intervals, degree)
    local = len(spline.c)
    coefficients = rng.normal(size=(len(charts) * (local - 1) + 1, 2 * m + 1, 6))
    patch = np.arange(count) % len(charts)
    rng.shuffle(patch)
    angles = rng.uniform(0.1, 1.4, 13 if repeated else count)
    a = angles[np.arange(count) % len(angles)]
    v = rng.uniform(0, 2 * np.pi, count)
    s, c = np.sin(a), np.cos(a)
    normal = np.column_stack((s * np.cos(v), s * np.sin(v), c))
    ja = radius * np.column_stack((c * np.cos(v), c * np.sin(v), -s))
    jv = radius * np.column_stack((-s * np.sin(v), s * np.cos(v), np.zeros(count)))
    table = dict(
        points=radius * normal,
        surface_jacobian=np.stack((ja, jv), axis=1),
        labels=np.column_stack((a, v, np.ones(count))),
        region=np.array([charts[i][0] == "cap" for i in patch]),
        leg=np.array([charts[i][1] for i in patch]),
    )
    values, gradient = np.empty((count, 6)), np.empty((count, 3, 6))
    for i, (region, _) in enumerate(charts):
        take = patch == i
        q, dq = coordinate(a[take], region)
        block = coefficients[i * (local - 1) : i * (local - 1) + local]
        if i < len(charts) // 2:
            block = block[::-1]
        V, Vv = hodge.fourier(v[take], m)
        values[take] = np.einsum("pi,imf,pm->pf", spline(q), block, V)
        da = np.einsum("pi,imf,pm->pf", spline(q, nu=1), block, V) * dq[:, None]
        dv = np.einsum("pi,imf,pm->pf", spline(q), block, Vv)
        dual = hodge.dual_vectors(table["surface_jacobian"][take])[0]
        gradient[take] = dual[:, 0, :, None] * da[:, None] + dual[:, 1, :, None] * dv[:, None]
    cf, stream = np.split(gradient, 2, axis=-1)
    expected = values, cf, np.cross(normal[..., None], stream, axis=1)
    actual = hodge.hodge_fields(
        coefficients,
        table,
        intervals,
        m,
        charts=charts,
        coordinate=coordinate,
        radius=radius,
        degree=degree,
    )
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, target, rtol=3e-14, atol=3e-14)


def test_current_moments_reconstruct_weighted_voltage_with_one_gauge(basis_module):
    """Recover independently specified voltages from current moments."""
    observer = importlib.import_module("current_voltage_spectrum")
    basis = basis_module.CapPolynomials(8, 4, coordinate="angle")
    z, w = roots_legendre(96)
    angle, weight = (z + 1) * np.pi / 4, w * np.pi / 4
    longitude = 2 * np.pi * (np.arange(64) + 0.5) / 64
    flux = 2 + 0.2 * np.sin(2 * angle[:, None]) + 0.1 * np.cos(longitude[None])
    expected = np.zeros((2, 9, 9))
    expected[0, 2, 0], expected[0, 7, 5] = 0.8, -0.3
    expected[1, 4, 6], expected[1, 8, 2] = 0.2, 0.5
    beta = basis.values(angle)
    phases = observer.labels_fourier(longitude, basis.order)
    # Prescribe F*(delta-c) independently, including nonuniform F.
    delta = 7.3 + np.einsum("apm,lpm,vm->lav", beta, expected, phases) / flux[None]
    actual, gauge = observer.weighted_voltage_projection(
        delta, flux, angle, weight, longitude, basis
    )
    np.testing.assert_allclose(gauge, 7.3, atol=2e-14)
    np.testing.assert_allclose(actual, expected, atol=5e-14)
    probe_a, probe_v = np.array([0.16, 0.29, 1.1]), np.array([0.7, 2.6, 4.6])
    probe_flux = 2 + 0.2 * np.sin(2 * probe_a[:, None]) + 0.1 * np.cos(probe_v[None])
    independently_evaluated = (
        np.einsum(
            "apm,lpm,vm->lav",
            basis.values(probe_a),
            expected,
            observer.labels_fourier(probe_v, basis.order),
        )
        / probe_flux[None]
    )
    np.testing.assert_allclose(
        observer.projected_voltage(actual, basis, probe_a, probe_v, probe_flux),
        independently_evaluated,
        atol=5e-14,
    )
    shifted, shifted_gauge = observer.weighted_voltage_projection(
        delta + 22, flux, angle, weight, longitude, basis
    )
    np.testing.assert_allclose(shifted, actual, atol=5e-14)
    np.testing.assert_allclose(shifted_gauge, gauge + 22, atol=2e-14)
    # An independent shift of cap1 is a physical mismatch, not gauge.
    delta[1] += 0.2
    unequal, unequal_gauge = observer.weighted_voltage_projection(
        delta, flux, angle, weight, longitude, basis
    )
    np.testing.assert_allclose(unequal_gauge, gauge, atol=2e-14)
    assert np.linalg.norm(unequal[1] - actual[1]) > 0.1


def test_voltage_spectrum_preserves_hodge_direction_and_phase_order(basis_module):
    """Read different endpoint Fourier orders without changing signs."""
    observer = importlib.import_module("current_voltage_spectrum")
    rules = [[5, 3, 32, 8, 3], [7, 4, 32, 8, 3]]
    coefficients = []
    for upper, rule in enumerate(rules):
        spline = observer.splines(rule[0], rule[-1])
        n, m = len(spline.c), rule[1]
        q = np.array([np.mean(spline.t[i + 1 : i + rule[-1] + 1]) for i in range(n)])
        charts = observer.UPPER_CHARTS if upper else observer.CHARTS
        C = np.zeros((len(charts) * (n - 1) + 1, 2 * m + 1, 2))
        patch = charts.index(("cap", 0))
        C[patch * (n - 1) : patch * (n - 1) + n, 2, 0] = (upper + 1) * q
        C[patch * (n - 1) : patch * (n - 1) + n, m + 1, 0] = 3 * (upper + 1) * q
        coefficients.append(C)
    angle = np.array([0.1, 0.3, 1.2])
    result = observer.voltage_coefficients(coefficients, rules, angle)
    expected = observer.UNIT * (
        observer.meridian(angle, "cap")[0] - 2 * observer.upper_meridian(angle, "cap")[0]
    )
    np.testing.assert_allclose(result[0, :, 3], expected, rtol=2e-15)
    np.testing.assert_allclose(result[0, :, 2], 3 * expected, rtol=2e-15)
    np.testing.assert_array_equal(result[1], 0)
    np.testing.assert_array_equal(result[0, :, [0, 1, 4, 5, 6, 7, 8]], 0)


def test_voltage_partition_retains_the_physical_grazing_mode(basis_module):
    """Enrichment changes a basis vector, not the old physical space."""
    observer = importlib.import_module("current_voltage_spectrum")
    low = basis_module.CapPolynomials(8, 3, coordinate="angle")
    high = basis_module.CapPolynomials(16, 5, coordinate="angle")
    z, w = roots_legendre(192)
    a = (z + 1) * np.pi / 4
    original = np.zeros((2, 9, 7))
    original[0, 0, 5], original[1, 0, 0], original[0, 6, 3] = 1.2, -0.7, 0.4
    prescribed = np.einsum("qpm,lpm->lqm", low.values(a), original)
    coefficients = np.zeros((2, 17, 11))
    coefficients[:, :, :7] = np.einsum(
        "qpm,lqm,q->lpm", high.values(a)[:, :, :7], prescribed, w / 2
    )
    # The former index cutoff incorrectly called these retained fields
    # omitted: the grazing vector changes when reorthogonalized.
    assert np.linalg.norm(coefficients[:, 9:, :7]) > 0.5
    parts = observer.current_space_parts(coefficients, high, 8, 3)
    np.testing.assert_allclose(parts["retained"], coefficients, atol=2e-12, rtol=2e-12)
    for name in ("first_five_omitted", "higher_meridional", "higher_longitude"):
        np.testing.assert_allclose(parts[name], 0, atol=2e-12)
    reconstructed = np.einsum("qpm,lpm->lqm", high.values(a), parts["retained"])
    np.testing.assert_allclose(reconstructed[:, :, :7], prescribed, atol=3e-11, rtol=3e-12)


def test_voltage_space_increments_are_orthogonal_and_complete(basis_module):
    """Check actual projectors, not just a sum of coefficient slices."""
    observer = importlib.import_module("current_voltage_spectrum")
    basis = basis_module.CapPolynomials(18, 6, coordinate="angle")
    coefficients = np.random.default_rng(46).normal(size=(2, 19, 13))
    parts = observer.current_space_parts(coefficients, basis, 8, 3)
    values = [value for name, value in parts.items() if name != "all"]
    np.testing.assert_allclose(np.sum(values, axis=0), coefficients, atol=1e-15)
    for i, value in enumerate(values):
        for other in values[:i]:
            assert abs(np.sum(value * other)) < 3e-10
    projected = observer.retained_voltage_projection(parts["retained"], basis, 8, 3)
    np.testing.assert_allclose(projected, parts["retained"], atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize(("degree", "order"), [(8, 15), (24, 32), (40, 48)])
def test_angle_cap_orthogonality_and_grazing_residue(basis_module, degree, order):
    """Use the angle measure; retain physical pole and seam traces."""
    cap = basis_module.CapPolynomials(degree, order, coordinate="angle")
    z, w = roots_legendre(192)
    values = cap.values((z + 1) * np.pi / 4)
    gram = np.einsum("qpm,qlm,q->mpl", values, values, w / 2)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(degree + 1), gram.shape), atol=2e-11)
    grazing, pole = cap.values([0, np.pi / 2])
    modes = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    np.testing.assert_allclose(grazing[0], cap.residue[modes], atol=1e-14)
    np.testing.assert_array_equal(grazing[1:], 0)
    # cos(pi/2) is not exactly zero in floating point; the highest
    # normalized polynomial amplifies that endpoint roundoff.
    np.testing.assert_allclose(pole[:, 1:], 0, atol=1e-12)


@pytest.mark.parametrize("power", [1, 2, 3])
def test_angle_currents_represent_smooth_tilted_dipole_polar_fields(basis_module, power):
    """alpha=(sqrt(R_M)*(e1.x)/r**1.5)**power is constant along B0.

    Its linear, quadratic and cubic polar terms mix geographic Fourier
    orders. Neither the pole power nor its parity follows that order.
    """
    tilt, m = np.pi / 6, 15
    v = np.arange(512) * 2 * np.pi / 512
    w = np.arctan2(np.cos(tilt) * np.sin(v), np.cos(v))
    F = np.column_stack(
        [np.ones(len(v))] + [f(k * v) for k in range(1, m + 1) for f in (np.cos, np.sin)]
    )
    phase_norm = np.r_[1.0, np.full(2 * m, 0.5)]
    fourier = F.T @ np.cos(w) ** power / len(v) / phase_norm
    np.testing.assert_allclose(F @ fourier, np.cos(w) ** power, atol=2e-8)
    cap = basis_module.CapPolynomials(16, m, coordinate="angle")
    z, weight = roots_legendre(128)
    angle = (z + 1) * np.pi / 4
    beta = np.sin(angle) * np.cos(angle) ** power
    values = cap.values(angle)
    coefficients = np.einsum("qpm,q,q,m->pm", values, beta, weight / 2, fourier)
    coefficients[0] = 0  # Exact bounded current; never fit a grazing residue.
    rho = np.array([0.02, 0.05, 0.1, 0.3, 0.7, 0.99])
    if power == 1:
        rho = np.r_[1e-8, rho]
    angle = np.arccos(rho)
    actual = np.einsum("qpm,pm->qm", cap.values(angle), coefficients) @ F.T
    actual /= (np.sin(angle) * np.cos(angle) ** power)[:, None]
    np.testing.assert_allclose(actual, np.broadcast_to(F @ fourier, actual.shape), atol=2e-8)


def test_cap_space_projection_preserves_currents_and_reports_approximation(basis_module, geometry):
    """Do not call a change of polar space an exact restart."""
    old = basis_module.CurrentBasis(
        geometry, closed=(8, 7), cap=(8, 7), log_order=4, paired_log=True
    )
    new = basis_module.CurrentBasis(
        geometry, closed=(8, 7), cap=(12, 7), log_order=4, paired_log=True, cap_coordinate="angle"
    )
    alpha = np.random.default_rng(844).normal(size=old.count)
    projected, balance, errors = new.project(alpha, old)
    before, after = old.embedding @ alpha, new.embedding @ projected
    for name in ("closed", "logarithm", "sheet0", "sheet1"):
        np.testing.assert_allclose(
            after[new.slices[name]], before[old.slices[name]], rtol=5e-16, atol=0
        )
    np.testing.assert_allclose(new.net_flux @ after, 0, atol=3e-14)
    assert np.count_nonzero(balance) <= 1
    width = 2 * old.cap[1] + 1
    orders = np.r_[0, np.repeat(np.arange(1, old.cap[1] + 1), 2)]
    z, weights = roots_legendre(512)
    angle = (z + 1) * np.pi / 4
    phases = np.r_[1.0, np.full(width - 1, 0.5)]
    for leg in (0, 1):
        name = f"cap{leg}"
        old_c = before[old.slices[name]].reshape(old.shapes[name])
        new_c = after[new.slices[name]].reshape(new.shapes[name])
        np.testing.assert_allclose(
            new_c[0] * new.cap_polynomials.residue[orders],
            old_c[0] * old.cap_polynomials.residue[orders],
            atol=3e-14,
        )
        expected = np.einsum("qpm,pm->qm", old.cap_polynomials.values(angle), old_c)
        actual = np.einsum("qpm,pm->qm", new.cap_polynomials.values(angle), new_c)
        norm = np.sum(weights[:, None] * phases * expected**2) / 2
        error = np.sum(weights[:, None] * phases * (actual - expected) ** 2) / 2
        np.testing.assert_allclose(errors[leg]["absolute_rms"], np.sqrt(error), rtol=2e-10)
        np.testing.assert_allclose(errors[leg]["relative_rms"], np.sqrt(error / norm), rtol=2e-10)
        assert errors[leg]["relative_rms"] > 1e-5


@pytest.mark.parametrize(
    ("degree", "order"), [(24, 0), (24, 1), (24, 8), (24, 32), (32, 40), (40, 48)]
)
def test_cap_numerators_are_orthogonal_and_keep_their_residues(basis_module, degree, order):
    """Check Gram orthogonality and the actual grazing residues."""
    cap = basis_module.CapPolynomials(degree, order)
    z, w = roots_legendre(128)
    q, w = (z + 1) / 2, w / 2
    values = cap.values(np.arcsin(q))
    gram = np.einsum("qpm,qlm,q->mpl", values, values, w)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(degree + 1), gram.shape), atol=2e-11)
    endpoint = cap.values(np.array([0.0]))[0]
    modes = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    np.testing.assert_allclose(endpoint[0], cap.residue[modes], atol=1e-14)
    np.testing.assert_array_equal(endpoint[1:], 0)


@pytest.mark.parametrize("order", [2, 32])
def test_cap_coordinate_analysis_preserves_old_functions_without_an_inverse(basis_module, order):
    """Compare values and residues away from the analysis quadrature."""
    cap = basis_module.CapPolynomials(24, order)
    raw = np.random.default_rng(31).normal(size=(25, 2 * order + 1))
    new = np.einsum("mpl,lm->pm", cap.analysis(), raw)
    angles = np.linspace(0, np.pi / 2, 193)
    modes = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    old = (legvander(2 * np.sin(angles) - 1, 24) @ raw) * np.cos(angles[:, None]) ** modes
    actual = np.einsum("qpm,pm->qm", cap.values(angles), new)
    np.testing.assert_allclose(actual, old, atol=2e-11, rtol=2e-11)
    residue = np.einsum("p,pm->m", (-1.0) ** np.arange(25), raw)
    np.testing.assert_allclose(new[0] * cap.residue[modes], residue, atol=2e-10)


@pytest.mark.parametrize(("degree", "order"), [(24, 32), (32, 40), (40, 48)])
def test_cap_highest_mode_matches_independent_exact_beta_moments(basis_module, degree, order):
    """Check the highest mode against high-precision exact moments."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(100):
        moments = [mp.beta(mp.mpf(k + 3) / 2, order + 1) / 2 for k in range(2 * degree - 1)]
        gram = mp.matrix([[moments[i + j] for j in range(degree)] for i in range(degree)])
        L = mp.cholesky(gram)
        rhs = mp.matrix([int(i == degree - 1) for i in range(degree)])
        coefficient = mp.lu_solve(L.T, rhs)
        q = np.array([0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 0.95])
        expected = np.array(
            [
                float(
                    mp.fsum(coefficient[k] * mp.mpf(float(t)) ** k for k in range(degree))
                    * mp.mpf(float(t))
                    * (1 - mp.mpf(float(t)) ** 2) ** (mp.mpf(order) / 2)
                )
                for t in q
            ]
        )
    cap = basis_module.CapPolynomials(degree, order)
    actual = cap.values(np.arcsin(q))[:, -1, -1]
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-11)


@pytest.mark.parametrize("coordinate", ["sine", "angle"])
@pytest.mark.parametrize("refined", [False, True])
def test_nested_current_embedding_preserves_profiles_and_traces(
    basis_module, geometry, refined, coordinate
):
    """Keep physical volume, residue, logarithm and sheet functions."""
    old = basis_module.CurrentBasis(
        geometry,
        closed=(32, 40),
        cap=(24, 32),
        log_order=32,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    new = (
        basis_module.CurrentBasis(
            geometry,
            closed=(40, 48),
            cap=(32, 40),
            log_order=40,
            paired_log=True,
            cap_coordinate=coordinate,
        )
        if refined
        else old
    )
    amplitudes = np.random.default_rng(38).normal(size=old.count)
    embedded, balance_change, error = new.project(amplitudes, old)
    assert max(row["relative_rms"] for row in error) < 1e-11
    np.testing.assert_allclose(balance_change, 0, atol=2e-10)
    if not refined:
        np.testing.assert_array_equal(embedded, amplitudes)
    a, v = np.meshgrid(np.linspace(0, 1.55, 127), np.linspace(0.1, 6.2, 29), indexing="ij")
    for region in ("closed", "cap", "sheet"):
        for leg in (0, 1):
            expected, log = old.source_profiles(amplitudes, region, a, v, leg=leg)
            actual, new_log = new.source_profiles(embedded, region, a, v, leg=leg)
            np.testing.assert_allclose(new_log, log, atol=3e-11, rtol=3e-12)
            np.testing.assert_allclose(
                actual, expected, atol=2e-11 * np.max(np.abs(expected)), rtol=2e-11
            )
    old_primitive, new_primitive = old.embedding @ amplitudes, new.embedding @ embedded
    width = 2 * old.cap[1] + 1
    orders = np.r_[0, np.repeat(np.arange(1, old.cap[1] + 1), 2)]
    for leg in (0, 1):
        name = f"cap{leg}"
        residue = old_primitive[old.slices[name]][:width] * old.cap_polynomials.residue[orders]
        actual = new_primitive[new.slices[name]][:width] * new.cap_polynomials.residue[orders]
        np.testing.assert_allclose(actual, residue, atol=3e-14, rtol=3e-15)


@pytest.mark.parametrize("coordinate", ["sine", "angle"])
@pytest.mark.parametrize("upper", [False, True])
def test_nested_current_embedding_preserves_boundary_fields_and_work(
    basis_module, sources, geometry, upper, coordinate
):
    """Keep the warm start, including both interface liftings."""
    old = basis_module.CurrentBasis(
        geometry,
        closed=(4, 3),
        cap=(3, 2),
        log_order=1,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    new = basis_module.CurrentBasis(
        geometry,
        closed=(7, 5),
        cap=(6, 4),
        log_order=3,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    amplitudes = np.random.default_rng(39).normal(size=old.count)
    embedded, balance_change, _ = new.project(amplitudes, old)
    np.testing.assert_allclose(balance_change, 0, atol=1e-12)
    h = complete_legacy_trial(geometry)
    fields, work = [], []
    for basis, alpha in ((old, amplitudes), (new, embedded)):
        boundary = (
            sources.upper_current(geometry, basis.coordinates(), (4, 8, 24, 12), degree=5)
            if upper
            else sources.lower_current(
                h, geometry, basis.coordinates(), dipole, (4, 8, 24, 12), degree=5
            )
        )
        boundary.form.factor()
        fields.append(boundary.current(alpha))
        n, axis = boundary.form.normal, np.array([0.2, 0.4, -0.3])
        electric = (axis - n * (n @ axis)[..., None])[..., None]
        work.append(alpha @ boundary.work(electric))
    for before, after in zip(*fields, strict=True):
        np.testing.assert_allclose(after, before, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(work[1], work[0], atol=2e-10, rtol=2e-10)


def test_current_embedding_rejects_non_nested_spaces(basis_module, geometry):
    """Do not discard physical current modes or change the lifting."""
    small = basis_module.CurrentBasis(
        geometry, closed=(3, 2), cap=(3, 2), log_order=1, paired_log=True
    )
    large = basis_module.CurrentBasis(
        geometry, closed=(4, 3), cap=(4, 3), log_order=2, paired_log=True
    )
    with pytest.raises(ValueError, match="nondecreasing"):
        small.project(np.zeros(large.count), large)


def complete_legacy_trial(geometry):
    """Construct a complete balanced space, not random columns."""
    from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
    from scripts.tools.check_igrf_source_solve import current_coordinates

    Q, _ = current_coordinates(geometry, radial_degree=3, longitude_degree=2)
    lifting = np.vstack(
        (cap_residue_lifting(Q[20:60].reshape(2, 4, 5, -1)).reshape(40, -1), Q[-10:])
    )
    logs = np.zeros((15, 3))
    logs[:3] = np.eye(3)
    return dict(
        current_amplitudes=Q,
        current_degree=3,
        current_longitude_degree=2,
        coordinates=Q,
        lifting=lifting,
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=1,
        closed_log_steady_lifting=True,
        steady=np.zeros(Q.shape[1] + 3),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=2,
    )


@pytest.mark.parametrize("upper", [False, True])
def test_current_coordinates_preserve_both_boundary_fields_and_work(
    basis_module, sources, geometry, upper
):
    """Preserve full CF/DF fields, charges and their work adjoint."""
    h = complete_legacy_trial(geometry)
    old = sources.source_coordinates(h, closed=(5, 3))
    basis = basis_module.CurrentBasis(
        geometry, closed=(5, 3), cap=(3, 2), log_order=1, paired_log=True
    )
    new = basis.coordinates()
    assert new["count"] == old["count"]
    np.testing.assert_allclose(basis.net_flux @ basis.embedding, 0, atol=2e-15)
    alpha = np.random.default_rng(32).normal(size=old["count"])
    beta, balance_change = basis.project_saved(h, alpha, added_closed=old["added"])
    np.testing.assert_allclose(balance_change, 0, atol=2e-12)
    boundaries = [
        sources.upper_current(geometry, coordinates, (4, 6, 16, 10), degree=4)
        if upper
        else sources.lower_current(h, geometry, coordinates, dipole, (4, 6, 16, 10), degree=4)
        for coordinates in (old, new)
    ]
    results = []
    for boundary, value in zip(boundaries, (alpha, beta), strict=True):
        boundary.form.factor()
        results.append(boundary.current(value))
    for old_value, new_value in zip(*results, strict=True):
        np.testing.assert_allclose(new_value, old_value, rtol=5e-11, atol=5e-11)
    n, axis = boundaries[0].form.normal, np.array([0.2, 0.4, -0.3])
    electric = (axis - n * (n @ axis)[..., None])[..., None]
    np.testing.assert_allclose(
        beta @ boundaries[1].work(electric),
        alpha @ boundaries[0].work(electric),
        rtol=3e-11,
        atol=3e-11,
    )
    arbitrary = np.random.default_rng(33).normal(size=(*boundaries[1].form.shape, 2))
    rhs = boundaries[1].source_rhs(beta)[0]
    np.testing.assert_allclose(
        np.sum(rhs * arbitrary),
        beta @ boundaries[1].source_adjoint(arbitrary),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("coordinate", ["sine", "angle"])
def test_primitive_constraint_preserves_maps_and_adjoint(
    basis_module, sources, geometry, coordinate
):
    """Apply the same current constraint to primal and dual maps."""
    basis = basis_module.CurrentBasis(
        geometry,
        closed=(4, 3),
        cap=(3, 2),
        log_order=1,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    boundary = sources.upper_current(
        geometry, basis.coordinates(primitive=True), (3, 4, 12, 8), degree=3
    )
    alpha = np.random.default_rng(34).normal(size=basis.count)
    rhs, charge = boundary.source_rhs(basis.embedding @ alpha)
    arbitrary = np.random.default_rng(35).normal(size=(*boundary.form.shape, 2))
    dual = basis.embedding.T @ boundary.source_adjoint(arbitrary)
    boundary.transform(basis.embedding)
    actual, actual_charge = boundary.source_rhs(alpha)
    np.testing.assert_allclose(actual, rhs, atol=1e-12)
    np.testing.assert_allclose(actual_charge, charge, atol=1e-12)
    np.testing.assert_allclose(boundary.source_adjoint(arbitrary), dual, atol=1e-12)


def test_full_refinement_retains_the_original_current_count(basis_module, geometry):
    """Retain every current degree of freedom exactly once."""
    basis = basis_module.CurrentBasis(
        geometry, closed=(32, 40), cap=(24, 32), log_order=32, paired_log=True
    )
    assert basis.count == 6117
    groups = np.concatenate([basis.mode_indices(m) for m in range(41)])
    np.testing.assert_array_equal(np.sort(groups), np.arange(basis.primitive_count))


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("bounds", [(1.3, 1.49), (1.3, 1.5), (1.49, 1.51), (1.51, 1.6)])
def test_stable_observer_preserves_volume_log_and_sheet_flux(
    basis_module, sources, geometry, leg, bounds
):
    """Check independent flux integration and exact log weights."""
    from coupled_current_checks import contracted_sources, stable_current_flux, upper_flux
    from potential_space_check import normal_current_flux
    from steady_check import INNER, OUTER

    h = complete_legacy_trial(geometry)
    old = sources.source_coordinates(h, closed=(5, 3))
    basis = basis_module.CurrentBasis(
        geometry, closed=(5, 3), cap=(3, 2), log_order=1, paired_log=True
    )
    alpha = np.random.default_rng(37).normal(size=old["count"])
    beta, _ = basis.project_saved(h, alpha, added_closed=old["added"])
    compact = contracted_sources(h, alpha, (5, 3), old["added"])
    longitudes = (0.6, 0.8)
    lower = stable_current_flux(
        basis, beta, geometry, leg, bounds, longitudes, radius=INNER, order=24
    )
    expected = normal_current_flux(compact, geometry, leg, bounds, longitudes, order=24)
    np.testing.assert_allclose(lower, expected, atol=1e-12, rtol=1e-12)
    other = np.random.default_rng(318).normal(size=len(beta))
    batch = stable_current_flux(
        basis,
        np.column_stack((other, beta)),
        geometry,
        leg,
        bounds,
        longitudes,
        radius=INNER,
        order=24,
    )
    alone = stable_current_flux(
        basis, other, geometry, leg, bounds, longitudes, radius=INNER, order=24
    )
    np.testing.assert_allclose(batch, np.stack((alone, lower)), atol=1e-12, rtol=1e-12)
    if bounds[0] > OUTER:
        upper = stable_current_flux(
            basis, beta, geometry, leg, bounds, longitudes, radius=OUTER, order=24
        )
        expected = upper_flux(compact, geometry, leg, bounds, longitudes, order=24)
        np.testing.assert_allclose(upper[0], expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("radius", [INNER, 1.27, OUTER])
def test_stable_volume_moments_preserve_existing_currents(basis_module, geometry, radius):
    """A coordinate change preserves FAC, logarithm and sheet fields."""
    from kompe import SHBasis
    from scripts.tools.check_igrf_spectral_energy import (
        boundary_flux_moments,
        shell_current_moments,
    )

    h = complete_legacy_trial(geometry)
    basis = basis_module.CurrentBasis(
        geometry, closed=(3, 2), cap=(3, 2), log_order=1, paired_log=True
    )
    count = h["current_amplitudes"].shape[1]
    alpha = np.random.default_rng(43).normal(size=count + 3)
    beta, balance_change = basis.project_saved(h, alpha)
    np.testing.assert_allclose(balance_change, 0, atol=3e-12)
    coordinates = basis.coordinates()
    old = dict(
        coordinates=(h["current_amplitudes"] @ alpha[:count])[:, None],
        closed_log_coordinates=(h["closed_log_amplitudes"][:3] @ alpha[count:])[:, None],
    )
    new = dict(
        coordinates=(coordinates["regular"] @ beta)[:, None],
        closed_log_coordinates=(coordinates["logarithmic"] @ beta)[:, None],
        cap_basis=basis.cap_polynomials,
    )
    evaluate = shell_current_moments if INNER < radius < OUTER else boundary_flux_moments
    options = dict(radial_degree=3, longitude_degree=2, order=32, longitudes=32)
    harmonics = SHBasis(6, 6, legendre_method="scipy")
    expected = evaluate(geometry, harmonics, radius, **old, **options)
    actual = evaluate(geometry, harmonics, radius, **new, **options)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("radius", [1.12, 1.37, 1.49998])
@pytest.mark.parametrize("coordinate", ["sine", "angle"])
def test_stable_current_shells_recover_analytic_dipole(basis_module, geometry, radius, coordinate):
    """For independently prescribed alpha=1, the full current is B0."""
    from kompe import SHBasis
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from scripts.tools.check_igrf_spectral_energy import (
        boundary_flux_moments,
        shell_current_moments,
    )

    basis = basis_module.CurrentBasis(
        geometry,
        closed=(3, 2),
        cap=(4, 3),
        log_order=1,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    primitive = np.zeros(basis.primitive_count)
    primitive[0] = np.sqrt(2)
    for leg in (0, 1):
        start = basis.slices[f"cap{leg}"].start + basis.shapes[f"cap{leg}"][1]
        primitive[start] = np.sqrt(basis.cap_polynomials.recurrences[0][2])
    alpha = primitive[basis.keep]
    np.testing.assert_allclose(basis.embedding @ alpha, primitive, atol=3e-14)
    maps = basis.coordinates()
    options = dict(
        coordinates=(maps["regular"] @ alpha)[:, None],
        cap_basis=basis.cap_polynomials,
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        order=48,
        longitudes=32,
    )
    harmonics = SHBasis(6, 6, legendre_method="scipy")
    current = shell_current_moments(geometry, harmonics, radius, **options)[..., 0]
    index = harmonics.cosine_index_pairs.index((1, 0))
    expected = np.zeros_like(current)
    expected[:, index] = [2 / radius**3, -1 / radius**3, 0]
    np.testing.assert_allclose(current, expected, atol=4e-7, rtol=5e-7)
    points = np.array([[0.3, 0.7, 0.4], [-0.8, 0.2, -0.1]])
    points *= radius / np.linalg.norm(points, axis=1)[:, None]
    _, normal, Y, gradient = spherical_arrays(points, harmonics)
    represented = (
        normal * (Y @ current[0])[:, None]
        + gradient @ current[1]
        + np.cross(normal, gradient @ current[2])
    )
    np.testing.assert_allclose(represented, dipole(points)[0], atol=2e-6, rtol=2e-6)
    for boundary in (INNER, OUTER):
        flux = boundary_flux_moments(geometry, harmonics, boundary, **options)[..., 0]
        expected_flux = np.zeros_like(flux)
        expected_flux[index] = 8 * np.pi / (3 * boundary)
        np.testing.assert_allclose(flux, expected_flux, atol=4e-7, rtol=5e-7)


@pytest.mark.parametrize("radius", [INNER, 1.27, OUTER - 1e-7, OUTER])
def test_fast_volume_moments_keep_fac_log_and_sheet_cross_directions(
    basis_module, geometry, radius
):
    """Compare whole physical measures, not only a transform kernel."""
    pytest.importorskip("ducc0")
    from kompe import SHBasis
    from scripts.tools.check_igrf_spectral_energy import (
        boundary_flux_moments,
        shell_current_moments,
    )

    basis = basis_module.CurrentBasis(
        geometry, closed=(7, 5), cap=(6, 4), log_order=3, paired_log=True, cap_coordinate="angle"
    )
    amplitudes = np.random.default_rng(55).normal(size=(basis.count, 3))
    maps = basis.coordinates()
    options = dict(
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        order=24,
        longitudes=40,
        coordinates=maps["regular"] @ amplitudes,
        closed_log_coordinates=maps["logarithmic"] @ amplitudes,
        cap_basis=basis.cap_polynomials,
    )
    harmonic = SHBasis(9, 7, min_degree=2, legendre_method="scipy")
    observe = shell_current_moments if INNER < radius < OUTER else boundary_flux_moments
    direct = observe(geometry, harmonic, radius, **options)
    fast = observe(geometry, harmonic, radius, harmonic_method="ducc", **options)
    assert np.linalg.norm(fast - direct) / np.linalg.norm(direct) < 5e-13
    np.testing.assert_allclose(fast, direct, rtol=3e-11, atol=3e-11)


def test_angle_volume_logarithm_uses_actual_grazing_residue(basis_module, geometry):
    """The singular coefficient follows the physical grazing trace."""
    from kompe import SHBasis
    from scripts.tools.check_igrf_spectral_energy import grazing_current_log_coefficients

    basis = basis_module.CurrentBasis(
        geometry, closed=(5, 4), cap=(6, 3), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    alpha = np.random.default_rng(44).normal(size=basis.count)
    maps = basis.coordinates()
    harmonics = SHBasis(5, 5, legendre_method="scipy")
    actual = grazing_current_log_coefficients(
        geometry,
        harmonics,
        (maps["regular"] @ alpha)[:, None],
        radial_degree=maps["degree"],
        longitude_degree=maps["m"],
        longitudes=32,
        cap_basis=basis.cap_polynomials,
    )
    primitive = basis.embedding @ alpha
    width = 2 * basis.cap[1] + 1
    old = np.zeros((5 * width, 1))
    phases = np.r_[0, np.repeat(np.arange(1, basis.cap[1] + 1), 2)]
    for leg in (0, 1):
        residue = primitive[basis.slices[f"cap{leg}"]][:width]
        old[(1 + leg) * width : (2 + leg) * width, 0] = (
            residue * basis.cap_polynomials.residue[phases]
        )
    expected = grazing_current_log_coefficients(
        geometry, harmonics, old, radial_degree=0, longitude_degree=basis.cap[1], longitudes=32
    )
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


def test_angle_volume_curve_preserves_nonaxisymmetric_current(basis_module, geometry):
    """Transport a prescribed angle polynomial, not an old sine fit."""
    from experiments.igrf.toroidal_energy import volume_current_curve
    from scripts.tools.check_igrf_boundary_field import current_flux_density

    basis = basis_module.CapPolynomials(5, 3, coordinate="angle")
    z, w = roots_legendre(64)
    q = (z + 1) / 2
    angle = np.pi * q / 2
    beta = np.sin(angle) * np.cos(angle) * q
    coefficients = basis.values(angle)[:, :, 5].T @ (w / 2 * beta)
    amplitudes = np.zeros((2, 6, 7, 1))
    amplitudes[:, :, 5, 0] = np.array([1.0, -0.4])[:, None] * coefficients
    v = 2 * np.pi * (np.arange(32) + 0.31) / 32
    for a in (0.07, 0.61, 1.48):
        _, _, density = volume_current_curve(
            geometry["cap"],
            1.27,
            a,
            v,
            amplitudes.reshape(2, -1, 1),
            radial_degree=5,
            longitude_degree=3,
            cap_basis=basis,
        )
        beta = np.sin(a) * np.cos(a) * (2 * a / np.pi) * np.cos(3 * v)
        geometric_flux = current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            a,
            v,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )[:, 0]
        np.testing.assert_allclose(
            density[..., 0] / geometric_flux,
            np.array([1.0, 0.4])[:, None] * beta,
            atol=3e-14,
            rtol=3e-13,
        )
        # Unit-dipole tube flux is du/u^2; grazing cancellation gives
        # 2*cos(a)*beta/R. The second leg has opposite orientation.
        # This independent comparison includes traced-geometry error.
        expected = np.array([1.0, 0.4])[:, None] * (2 * np.cos(a) / OUTER * beta)
        np.testing.assert_allclose(density[..., 0], expected, atol=2e-11, rtol=2e-10)


def test_stable_current_energy_retains_all_cross_pairings(basis_module, geometry):
    """Keep directed volume/log/sheet pairs in the new coordinates."""
    from experiments.igrf.toroidal_energy import current_shell_pairings

    h = complete_legacy_trial(geometry)
    basis = basis_module.CurrentBasis(
        geometry, closed=(3, 2), cap=(3, 2), log_order=1, paired_log=True
    )
    count = h["current_amplitudes"].shape[1]
    alpha = np.random.default_rng(45).normal(size=(count + 3, 2))
    beta = np.column_stack([basis.project_saved(h, a)[0] for a in alpha.T])
    maps = basis.coordinates()
    options = dict(radial_degree=3, longitude_degree=2, order=6, longitudes=16)
    old = current_shell_pairings(
        geometry,
        1.27,
        h["current_amplitudes"] @ alpha[:count],
        closed_log_amplitudes=h["closed_log_amplitudes"][:3] @ alpha[count:],
        **options,
    )
    new = current_shell_pairings(
        geometry,
        1.27,
        maps["regular"] @ beta,
        closed_log_amplitudes=maps["logarithmic"] @ beta,
        cap_basis=basis.cap_polynomials,
        **options,
    )
    for actual, expected in zip(new, old, strict=True):
        np.testing.assert_allclose(actual, expected, atol=8e-12, rtol=8e-12)
    # Compare each direction, not just the self energies or their sum.
    assert np.all(np.abs(new[0][:, :, 0, 1]) > 1e-3)
