"""Load inverses and field-line potentials for the static reference."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def reference():
    """Import the audit without making it production API."""
    return importlib.import_module("experiments.igrf.steady_voltage")


@pytest.fixture
def historical_controls(monkeypatch):
    """Make the separate historical control commands importable."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )


@pytest.mark.parametrize("rotated", [False, True])
def test_potential_work_is_the_weak_surface_faraday_equation(rotated):
    """Verify weak Faraday with analytic SH curl and orthogonality."""
    from experiments.igrf.boundary_geometry import potential_work_moments
    from kompe import SHBasis
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_source_solve import spherical_arrays

    mu, w = roots_legendre(8)
    phi = np.arange(16) * 2 * np.pi / 16
    mu, phi = np.broadcast_arrays(mu[:, None], phi)
    n = np.column_stack(
        (
            np.sqrt(1 - mu.ravel() ** 2) * np.cos(phi.ravel()),
            np.sqrt(1 - mu.ravel() ** 2) * np.sin(phi.ravel()),
            mu.ravel(),
        )
    )
    weights = np.repeat(w, 16) * 2 * np.pi / 16 * INNER**2
    basis = SHBasis(2, 2, legendre_method="scipy")
    ell = np.asarray(basis.n)
    _, _, Y, G = spherical_arrays(INNER * n, basis)
    h = dict(lower_potential_degree=2, lower_interface_coordinates=np.empty((0, 0)))
    table = dict(points=INNER * n, weights=weights)
    for j in range(basis.coefficient_count):
        E = G[..., j] / INNER
        if rotated:
            E = np.cross(n, E)
        work = potential_work_moments(h, {}, table, None, E, lower=True)
        expected = np.zeros_like(work)
        if rotated:
            # curl_S(n cross grad_S Y) = Delta_S Y. With the
            # lower trace chi=-(2l+1)*a/[l(l+1)] Y, integration
            # by parts gives integral K_test.E = -integral chi curl E.
            expected[j] = -(2 * ell[j] + 1) / INNER * np.sum(weights * Y[:, j] ** 2)
        np.testing.assert_allclose(work, expected, atol=5e-14, rtol=2e-14)


def test_additional_closed_fac_work_matches_analytic_dipole(historical_controls, geometry):
    """Check flux signs and spherical gradient norms independently."""
    from kompe import SHBasis
    from scipy.integrate import quad
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from steady_work_check import closed_test_moments

    basis = SHBasis(4, 4, legendre_method="scipy")
    moments = closed_test_moments(
        geometry["closed"]["boundaries"][INNER], basis, order=16, longitudes=16
    )
    ell = np.asarray(basis.n)
    # On a unit-z dipole, jr=2*mu/a^3 and u=a/(1-mu^2).
    mu_max = np.sqrt(1 - INNER / OUTER)
    expected = [
        8 * np.pi / INNER * mu_max**3 / 3,
        8
        * np.pi
        / INNER
        * quad(
            lambda mu: mu**2 * (2 * INNER / (1 - mu**2) - INNER - OUTER) / (OUTER - INNER),
            0,
            mu_max,
        )[0],
    ]
    mu, w = roots_legendre(8)
    phi = np.arange(16) * 2 * np.pi / 16
    mu, phi = np.broadcast_arrays(mu[:, None], phi)
    n = np.column_stack(
        (
            np.sqrt(1 - mu.ravel() ** 2) * np.cos(phi.ravel()),
            np.sqrt(1 - mu.ravel() ** 2) * np.sin(phi.ravel()),
            mu.ravel(),
        )
    )
    weights = np.repeat(w, 16) * 2 * np.pi / 16 * INNER**2
    _, _, Y, G = spherical_arrays(INNER * n, basis)
    z_mode = np.argmin(np.linalg.norm(Y - n[:, 2, None], axis=0))
    np.testing.assert_allclose(Y[:, z_mode], n[:, 2], atol=1e-14)
    np.testing.assert_allclose(moments[z_mode, [0, 3]], expected, rtol=2e-8)
    norm = ell * (ell + 1) * 4 * np.pi / (2 * ell + 1)
    psi = moments / norm[:, None]
    E = -(np.array([0, 0, 1]) - n * n[:, 2, None]) / INNER
    work_moments = np.einsum("pci,pc,p->i", G / INNER, E, weights)
    np.testing.assert_allclose(psi.T @ work_moments, -moments[z_mode], atol=2e-14)
    rotated = np.cross(n, E)
    np.testing.assert_allclose(
        psi.T @ np.einsum("pci,pc,p->i", G / INNER, rotated, weights), 0, atol=2e-14
    )


@pytest.mark.parametrize(("region", "angle"), [("closed", 0.4), ("closed", 1.45), ("cap", 0.03)])
def test_direct_closed_fac_currents_match_axisymmetric_continuity(
    historical_controls, geometry, region, angle
):
    """Integrate div(K)=-jr analytically, independently of Green."""
    from scipy.integrate import quad
    from steady_work_check import PROFILE_BOUNDS, closed_test_current, closed_test_profiles

    longitude = 0.7
    points = tube_jacobian(geometry[region], np.array([[angle, longitude, 1.0]]))[0][0]
    n = points / INNER
    mu = abs(n[0, 2])
    mu_max = np.sqrt(1 - INNER / OUTER)
    expected = np.zeros((2, 3, 5))
    if region == "closed":

        def source(t, k):
            a = np.arcsin(np.sqrt(INNER / (OUTER - INNER)) * t / np.sqrt(1 - t**2))
            return t * closed_test_profiles(np.array([a]), np.array([0.0]))[0, 3 * k]

        a = PROFILE_BOUNDS.ravel()
        joins = np.sqrt(
            (OUTER - INNER) * np.sin(a) ** 2 / (INNER + (OUTER - INNER) * np.sin(a) ** 2)
        )
        integral = np.array(
            [
                -quad(
                    source,
                    mu,
                    mu_max,
                    args=(k,),
                    points=joins[(joins > mu) & (joins < mu_max)],
                    epsabs=1e-13,
                )[0]
                for k in range(5)
            ]
        )
        theta = np.column_stack(
            (n[:, 2] * np.cos(longitude), n[:, 2] * np.sin(longitude), -np.sqrt(1 - n[:, 2] ** 2))
        )
        expected = theta[..., None] * (2 * integral / (INNER**2 * np.sqrt(1 - mu**2)))
    errors = []
    for order in (8, 16):
        actual = closed_test_current(
            geometry["closed"]["boundaries"][INNER],
            points,
            angle=angle if region == "closed" else np.pi / 2,
            longitude=longitude,
            order=order,
        )
        np.testing.assert_allclose(np.einsum("pc,pck->pk", n, actual), 0, atol=2e-14)
        errors.append(np.max(abs(actual[..., ::3] - expected)))
    assert errors[-1] < 2e-7
    assert errors[-1] < errors[0] / 20


def test_direct_closed_fac_longitude_modes_rotate_consistently(historical_controls, geometry):
    """A dipole rotation mixes cos/sin amplitudes consistently."""
    from steady_work_check import closed_test_current

    angle, longitude, rotation = 0.9, 0.4, 0.63
    c, s = np.cos(rotation), np.sin(rotation)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    points = tube_jacobian(geometry["closed"], np.array([[angle, longitude, 1.0]]))[0][0]
    first = closed_test_current(
        geometry["closed"]["boundaries"][INNER], points, angle=angle, longitude=longitude, order=12
    )
    second = closed_test_current(
        geometry["closed"]["boundaries"][INNER],
        points @ R.T,
        angle=angle,
        longitude=longitude + rotation,
        order=12,
    ).reshape(2, 3, 5, 3)
    rotated = np.einsum("ij,pjk->pik", R, first).reshape(2, 3, 5, 3)
    expected = np.stack(
        (
            rotated[..., 0],
            c * rotated[..., 1] - s * rotated[..., 2],
            s * rotated[..., 1] + c * rotated[..., 2],
        ),
        axis=-1,
    )
    np.testing.assert_allclose(second, expected, atol=2e-12)


def test_current_work_dual_norm_detects_overlapping_tests(historical_controls):
    """Tiny individual work can hide an order-one linear combination."""
    from steady_work_check import current_work_residual

    currents = np.array([[1.0, 1.0], [0.0, 0.001], [0.0, 0.0]])
    electric = np.array([0.0, 1.0, 0.2])
    expected = 1 / np.linalg.norm(electric)
    for transform in (np.eye(2), np.array([[2.0, -0.3], [0.2, 0.4]])):
        K = currents @ transform
        result = current_work_residual(K.T @ electric, K.T @ K, electric @ electric)
        assert max(abs(np.asarray(result["relative_work"]))) < 0.01
        assert result["relative_test_space_dual_norm"] == pytest.approx(expected, rel=2e-9)
    # Dependent tests must not be silently truncated to produce a norm.
    with pytest.raises(np.linalg.LinAlgError):
        current_work_residual(np.ones(2), np.ones((2, 2)), 1.0)


@pytest.mark.parametrize("prepared_only", [False, True])
def test_reference_compares_prepared_steady_fields_without_claiming_a_trajectory(
    reference, tmp_path, monkeypatch, prepared_only
):
    """Check both report contracts without a large experiment."""
    geometry = tmp_path / "geometry.npz"
    np.savez_compressed(
        geometry,
        **{
            f"{region}_{key}": np.ones(1)
            for region in ("closed", "cap")
            for key in ("coefficients", "derivatives", "orders")
        },
    )
    steady = tmp_path / "steady.json"
    steady.write_text(
        json.dumps(
            dict(
                options=dict(geometry=str(geometry)),
                provenance={str(geometry): hashlib.sha256(geometry.read_bytes()).hexdigest()},
            )
        )
    )
    history = tmp_path / "history.npz"
    history.write_bytes(b"Only the provenance is read by this reference.")
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest,
                options=dict(steady=str(steady)),
                provenance={str(steady): hashlib.sha256(steady.read_bytes()).hexdigest()},
            )
        )
    )
    checks = tmp_path / "checks.json"
    row = dict(region="closed", angle=0.7, longitude=1.2, leg=0, electric=[[2, 2, 2]])
    checks.write_text(
        json.dumps(
            dict(source_sha256=digest, history_sha256=None, interpolation_results=[row])
            if prepared_only
            else dict(history_sha256=digest, boundaries=[dict(row, lower=True)])
        )
    )
    output = tmp_path / "reference.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reference",
            "--history",
            str(history),
            "--boundary-checks",
            str(checks),
            "--intervals",
            "1",
            "--longitude-degree",
            "1",
            "--order",
            "4",
            "--longitudes",
            "8",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(reference, "assemble", lambda *a, **k: (np.eye(1), np.array([2.0])))
    monkeypatch.setattr(reference, "igrf_snapshot", lambda: None)
    monkeypatch.setattr(reference, "current_continuity_checks", lambda *a, **k: [])
    monkeypatch.setattr(reference, "junction_current_checks", lambda *a, **k: [])
    monkeypatch.setattr(reference, "tube_jacobian", lambda *a: (np.ones((1, 2, 3)), None))
    monkeypatch.setattr(reference, "electric_modes", lambda *a, **k: np.ones((1, 3, 1)))
    reference.main()
    report = json.loads(output.read_text())
    assert report["source_sha256"] == (digest if prepared_only else None)
    assert report["history_sha256"] == (None if prepared_only else digest)
    assert report["full_model_accepted"] is False
    assert report["comparisons"][0]["relative_electric_difference"] == 0


@pytest.mark.parametrize("upper_factor", [1.0, 0.75])
def test_independent_gradient_detects_incompatible_boundary_currents(
    reference, tmp_path, monkeypatch, upper_factor
):
    """Opposite work cancels, but a source defect remains visible."""
    source = dict(
        points=np.tile([0.0, 0.0, OUTER], (2, 1)),
        labels=np.array([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        region=np.ones(2, dtype=int),
        leg=np.arange(2),
        weights=np.ones(2),
    )
    options = dict(closed_degree=3, closed_longitude_degree=12)
    for name in ("lower", "upper", "cap_current_sources"):
        path = tmp_path / f"{name}.npz"
        np.savez_compressed(path, **source, upper_cap_current=np.empty((2, 3, 0)))
        options[name] = str(path)
    h = dict(
        D=np.eye(3),
        coordinates=np.eye(3),
        lower_source_breakpoints=[],
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
    )
    K = np.broadcast_to(np.diag([1.0, 1.0, 0.0]), (2, 3, 3))
    B = -upper_factor * np.cross([0, 0, 1], K.transpose(2, 0, 1)).transpose(1, 2, 0)

    def scalar(h, table, *, kind="lifting", amplitudes):
        return (K if kind == "current" else np.zeros_like(K)) @ amplitudes, None, {}

    monkeypatch.setattr(reference, "lower_scalar_source", scalar)
    monkeypatch.setattr(reference, "lower_surface_jacobian", lambda *a: None)
    monkeypatch.setattr(reference, "interpolate_lower_potential_gradient", lambda v, *a, **k: v)
    monkeypatch.setattr(reference, "upper_boundary_source_field", lambda table: B)
    monkeypatch.setattr(reference, "interpolate_upper_sources", lambda values, *a: values)
    monkeypatch.setattr(reference, "igrf_snapshot", lambda: None)
    monkeypatch.setattr(reference, "chart_quadrature", lambda *a, **k: source)
    monkeypatch.setattr(
        reference, "electric_modes", lambda *a, **k: np.tile([[[1.0], [2.0], [0.0]]], (2, 1, 1))
    )
    rows = reference.magnetic_current_work(
        h, options, {}, np.array([2.0]), dict(intervals=1), [0, 1], [4], 1
    )
    row = rows[0]
    np.testing.assert_allclose(row["inner_work"], [4, 8])
    np.testing.assert_allclose(row["upper_work"], -upper_factor * np.array([4, 8]))
    np.testing.assert_allclose(row["residual"], (1 - upper_factor) * np.array([4, 8]))
    np.testing.assert_allclose(
        row["relative_to_absolute_boundary_pairings"], (1 - upper_factor) / (1 + upper_factor)
    )


@pytest.mark.parametrize("lower", [True, False])
def test_load_inverse_preserves_hall_sign_and_full_ideal_field(reference, lower):
    """Invert independently generated tangential-current columns."""
    rng = np.random.default_rng(124)
    n = rng.normal(size=(30, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    points = (INNER if lower else OUTER) * n
    current = rng.normal(size=(30, 3, 4))
    current -= n[..., None] * np.einsum("pc,pck->pk", n, current)[:, None]
    magnetic = np.cross(n, current.transpose(2, 0, 1)).transpose(1, 2, 0)
    _, electric, _ = boundary_electric(
        dipole, points, magnetic, sheet_current=current if lower else None
    )
    actual = reference.boundary_current(dipole, points, electric, lower=lower)
    np.testing.assert_allclose(actual, current, rtol=2e-12, atol=2e-12)


def test_upper_inverse_cancels_grazing_division(reference):
    """The full ideal field supplies the finite grazing limit."""
    c = np.array([-1e-9, -1e-5, 1e-5, 1e-9])
    b = np.column_stack((np.sqrt(1 - c**2), np.zeros(4), c))

    def field(points):
        return b, None

    points = np.tile([0.0, 0.0, OUTER], (4, 1))
    current = np.broadcast_to(np.array([[2.0, 1.0], [-1.0, 3.0], [0.0, 0.0]]), (4, 3, 2))
    magnetic = np.cross(points / OUTER, current.transpose(2, 0, 1)).transpose(1, 2, 0)
    _, electric, _ = boundary_electric(field, points, magnetic)
    actual = reference.boundary_current(field, points, electric, lower=False)
    np.testing.assert_allclose(actual, current, rtol=1e-14, atol=1e-14)


def test_potential_traces_share_junction_values_without_sharing_slopes(reference):
    """One voltage joins three independently varying regions."""
    table = dict(
        labels=np.array([[np.pi / 2, 0.7, 1], [0, 0.7, 1], [0, 0.7, 1]]),
        region=np.array([0, 1, 1]),
        leg=np.array([0, 0, 1]),
    )
    value, _, dv = reference.potential_traces(table, intervals=3, longitude_degree=3)
    np.testing.assert_allclose(value[0], value[1], atol=1e-14)
    np.testing.assert_allclose(value[0], value[2], atol=1e-14)
    np.testing.assert_allclose(dv[0], dv[1], atol=1e-14)
    np.testing.assert_allclose(dv[0], dv[2], atol=1e-14)


def test_cap_voltage_has_independent_quadratic_and_cubic_grazing_terms(reference):
    """Keep zero grazing slope without excluding odd endpoint powers."""
    a, v = np.meshgrid(np.linspace(0, 1.5, 18), np.arange(12) * 2 * np.pi / 12, indexing="ij")
    table = dict(
        labels=np.column_stack((a.ravel(), v.ravel(), np.ones(a.size))),
        region=np.ones(a.size, dtype=int),
        leg=np.zeros(a.size, dtype=int),
    )
    space = dict(intervals=3, longitude_degree=2, radial_degree=3)
    Y = reference.potential_traces(table, **space)[0]
    for quadratic, cubic in ((0.3, 0.7), (-0.4, -1.1)):
        target = np.cos(a) * (1 + quadratic * a**2 + cubic * a**3) * np.cos(2 * v)
        state = np.linalg.lstsq(Y, target.ravel(), rcond=None)[0]
        probe = dict(table, labels=table["labels"].copy())
        probe["labels"][:, 0] = 0.003
        values, da, _ = reference.potential_traces(probe, **space)
        q = probe["labels"][:, 0]
        phase = np.cos(2 * v.ravel())
        scalar = 1 + quadratic * q**2 + cubic * q**3
        derivative = 2 * quadratic * q + 3 * cubic * q**2
        np.testing.assert_allclose(values @ state, np.cos(q) * scalar * phase, atol=2e-13)
        np.testing.assert_allclose(
            da @ state, (np.cos(q) * derivative - np.sin(q) * scalar) * phase, atol=2e-13
        )
    probe["labels"][:, 0] = 0
    np.testing.assert_allclose(reference.potential_traces(probe, **space)[1], 0, atol=1e-15)


@pytest.mark.parametrize("radial_degree", [3, 5])
def test_chart_derivatives_and_global_gauge(reference, radial_degree):
    """Compare analytic covectors against scalar differences."""
    table = dict(
        labels=np.array([[0.31, 0.7, 1], [0.41, 2.0, 1], [0.83, 0.1, 0], [0.67, 3.1, 0]]),
        region=np.array([0, 0, 1, 1]),
        leg=np.array([0, 1, 0, 1]),
    )
    space = dict(intervals=3, longitude_degree=3, radial_degree=radial_degree)
    _, da, dv = reference.potential_traces(table, **space)
    for coordinate, expected in enumerate((da, dv)):
        samples = []
        for shift in (-1e-6, 1e-6):
            labels = table["labels"].copy()
            labels[:, coordinate] += shift
            samples.append(reference.potential_traces(dict(table, labels=labels), **space)[0])
        np.testing.assert_allclose(
            (samples[1] - samples[0]) / 2e-6, expected, atol=1e-9, rtol=1e-8
        )
    # The removed coordinate is the equatorial m=0 value, not an
    # electric/current mode selected by a numerical rank threshold.
    table = dict(
        table, labels=np.array([[0.0, 0.7, 1.0]]), region=np.array([0]), leg=np.array([0])
    )
    _, da, _ = reference.potential_traces(table, **space)
    np.testing.assert_allclose(da, 0, atol=1e-15)


def test_electric_covectors_match_at_both_ends_and_are_ideal(reference, geometry):
    """Mapping is shared while physical Cartesian components change."""
    for region in ("closed", "cap"):
        labels = np.array([[0.7, 0.9, 0.0], [0.7, 0.9, 1.0]])
        points, J = tube_jacobian(geometry[region], labels)
        covectors = []
        for leg in (0, 1):
            table = dict(
                points=points[:, leg],
                labels=labels,
                region=np.full(2, int(region == "cap")),
                leg=np.full(2, leg),
            )
            E = reference.electric_modes(dipole, table, geometry, intervals=3, longitude_degree=3)
            B = dipole(table["points"])[0]
            np.testing.assert_allclose(np.einsum("pc,pck->pk", B, E), 0, atol=1e-13)
            covectors.append(np.einsum("pac,pck->pak", J[:, :2, leg], E))
        if region == "closed":
            np.testing.assert_allclose(covectors[0], covectors[1], atol=1e-13)
        for covector in covectors:
            np.testing.assert_allclose(covector[0], covector[1], atol=1e-13)


def test_junction_flux_signs_cancel_for_a_smooth_lower_current(reference, monkeypatch, geometry):
    """A shrinking strip contains O(distance²) current divergence."""
    monkeypatch.setattr(
        reference,
        "electric_modes",
        lambda field, table, geometry, **space: np.zeros((len(table["points"]), 3, 1)),
    )

    def current(field, points, electric, *, lower):
        n = points / np.linalg.norm(points, axis=1)[:, None]
        values = n[:, 2, None] * (np.array([0.0, 0.0, 1.0]) - n * n[:, 2, None])
        return values[..., None] if lower else np.zeros_like(electric)

    monkeypatch.setattr(reference, "boundary_current", current)
    rows = reference.junction_current_checks(dipole, geometry, np.zeros(1))
    for start in (0, 4):
        residual = [row["relative_to_sum_absolute_flux"] for row in rows[start : start + 4]]
        assert np.all(np.asarray(residual[1:]) < 0.26 * np.asarray(residual[:-1]))


def test_current_resolution_retains_potentials_caps_and_sheets(historical_controls):
    """Only the declared extra closed radial degrees are omitted."""
    select = importlib.import_module("current_space").retained_closed_coordinates
    # 12 free potentials, 349 balanced base currents (including sheets),
    # 146 added closed modes and 28 added cap modes.
    h = dict(
        trial_upper_interface_start=7,
        trial_upper_potential_coordinates=np.empty((5, 5)),
        coordinates=np.empty((350, 349)),
        D=np.empty((535, 0)),
    )
    options = dict(closed_degree=5, closed_longitude_degree=20)
    for degree, omitted in ((3, 82), (4, 41)):
        indices = select(h, options, degree)
        np.testing.assert_array_equal(indices[:361], np.arange(361))
        np.testing.assert_array_equal(indices[-28:], np.arange(507, 535))
        assert len(indices) == 535 - omitted
    with pytest.raises(ValueError, match="3 <= degree"):
        select(h, options, 2)
    np.testing.assert_array_equal(select(h, options, 5), np.arange(535))


def test_native_resolution_retains_regional_potentials_and_all_currents(historical_controls):
    """Select SH degree in the stored (low-degree first) ordering."""
    control = importlib.import_module("current_space")
    from kompe import SHBasis

    ell = np.asarray(SHBasis(32, 32, legendre_method="scipy").n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    h = dict(trial_lower_potential_degree=32, D=np.empty((1400, 0)))
    selected = control.retained_native_coordinates(h, 24)
    np.testing.assert_array_equal(selected[:624], np.flatnonzero(ell[ordering] <= 24))
    np.testing.assert_array_equal(selected[624:], np.arange(1088, 1400))
    np.testing.assert_array_equal(control.retained_native_coordinates(h, 32), np.arange(1400))
    with pytest.raises(ValueError, match="12 <= native"):
        control.retained_native_coordinates(h, 33)


def test_cap_resolution_keeps_complete_balanced_columns_on_both_legs(historical_controls):
    """Cap refinement changes radial order, not endpoint balance."""
    control = importlib.import_module("current_space")
    h = dict(D=np.empty((535, 0)))
    options = dict(cap_degree=5, cap_longitude_degree=3)
    np.testing.assert_array_equal(
        control.retained_cap_coordinates(h, options, 4), np.r_[np.arange(514), np.arange(521, 528)]
    )
    np.testing.assert_array_equal(control.retained_cap_coordinates(h, options, 3), np.arange(507))
    np.testing.assert_array_equal(control.retained_cap_coordinates(h, options, 5), np.arange(535))
    with pytest.raises(ValueError, match="3 <= cap degree"):
        control.retained_cap_coordinates(h, options, 6)


def test_refinement_evidence_rejects_another_history_or_time_axis(historical_controls, tmp_path):
    """Diagnostics must identify exactly the states they checked."""
    read = importlib.import_module("trial_refinement_check").matched_record
    path = tmp_path / "check.json"
    path.write_text(json.dumps(dict(history_sha256="own", times=[0, 1])))
    assert read(path, "own", [0, 1])["times"] == [0, 1]
    with pytest.raises(ValueError, match="Different trajectory"):
        read(path, "other", [0, 1])
    with pytest.raises(AssertionError):
        read(path, "own", [0, 2])


@pytest.mark.parametrize("region,leg", [("closed", 0), ("cap", 0), ("cap", 1)])
def test_ribbon_comparison_reuses_flux_not_an_older_electric_residual(
    historical_controls, monkeypatch, region, leg
):
    """Constant charts provide an independent Faraday-loop sign test."""
    check = importlib.import_module("trial_refinement_check")
    jac = np.broadcast_to(np.eye(3)[:, None], (3, 2, 3))[None].copy()
    monkeypatch.setattr(
        check, "tube_jacobian", lambda geometry, labels: (np.array([[[0, 0, 1], [0, 0, 1]]]), jac)
    )

    def field(points):
        return np.broadcast_to([0.0, 0.0, 1.0], points.shape).copy(), None

    row = dict(region=region, angle=0.8, longitude=1.3, leg=leg, degree=96)
    start, end = np.array([[1, 1, 0], [1, 2, 0]]), np.array([[2, 3, 0], [3, 4, 0]])
    boundaries = [
        dict(row, leg=0 if region == "closed" else leg, lower=region == "closed", electric=start),
        dict(row, leg=1 if region == "closed" else leg, lower=True, electric=end),
    ]
    flux = -(end - start).T[:2]
    np.testing.assert_array_equal(
        check.relative_ribbon_defect(flux, row, {region: {}}, field, boundaries), 0
    )
    flux[0] += 1
    np.testing.assert_allclose(
        check.relative_ribbon_defect(flux, row, {region: {}}, field, boundaries),
        1 / np.linalg.norm(end, axis=1),
    )


def test_current_control_resolves_its_own_history_and_diagnostics(
    historical_controls, tmp_path, monkeypatch
):
    """A diagonal manufactured ODE exposes stale states and metadata."""
    control = importlib.import_module("current_space")
    steady = tmp_path / "steady.json"
    steady.write_text(json.dumps(dict(options=dict(closed_degree=5, closed_longitude_degree=20))))
    parent = tmp_path / "parent.npz"
    forcing = np.arange(1, 536) / 535
    np.savez_compressed(
        parent,
        trial_lower_potential_degree=32,
        trial_upper_interface_start=7,
        trial_upper_potential_coordinates=np.zeros((5, 5)),
        coordinates=np.zeros((350, 349)),
        H=np.eye(535),
        D=2 * np.eye(535),
        f=forcing,
        times=np.array([0, 1]),
        state=np.full((2, 535), 999.0),
        rate=np.full((2, 535), -999.0),
    )
    parent.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                provenance={str(steady): hashlib.sha256(steady.read_bytes()).hexdigest()},
                options=dict(steady=str(steady)),
                energy_bands=[],
                radial_current_interpolation="continuity-hermite",
                lower_energy_representation="surface-green",
                elapsed_seconds=999,
                algebraic_energy="not the new trajectory",
            )
        )
    )
    output = tmp_path / "control.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["current_space.py", "--history", str(parent), "--degree", "4", "--output", str(output)],
    )
    control.main()
    report = json.loads(output.read_text())
    with np.load(output.with_suffix(".npz")) as result:
        kept = result["evolved_coordinates"]
        omitted = np.setdiff1d(np.arange(535), kept)
        assert len(omitted) == 41
        np.testing.assert_array_equal(result["state"][:, omitted], 0)
        np.testing.assert_array_equal(result["rate"][:, omitted], 0)
        np.testing.assert_allclose(result["state"][0, kept], -forcing[kept] / 2)
        drive = 1.5 - 0.5 * np.exp(-result["times"] / 20)
        residual = result["rate"] + 2 * result["state"] + drive[:, None] * forcing
        np.testing.assert_allclose(residual[:, kept], 0, atol=2e-15)
    assert max(report["algebraic_energy"]["relative_defect"]) < 2e-15
    assert report["full_model_accepted"] is False
    assert "elapsed_seconds" not in report
    assert report["sha256"] == hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest()
