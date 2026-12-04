"""Independent flux identities for the complete toroidal observer."""

import hashlib
import json
import sys

import numpy as np
import pytest
from numpy.polynomial.legendre import legvander
from scipy.integrate import quad
from scipy.special import roots_legendre, xlogy
from scripts.tools import observe_native_ribbon_flux as native
from scripts.tools.prepare_toroidal_ribbon_flux import toroidal_flux_weights

from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def ribbons():
    """Both transverse directions on closed and both open segments."""
    rows = []
    for region, leg, bounds in (
        ("closed", None, (1.25, 1.43)),
        ("cap", 0, (1.55, 1.9)),
        ("cap", 1, (1.55, 1.9)),
    ):
        for ub, vb in ((bounds, (0.7, 0.7)), ((np.mean(bounds),) * 2, (0.4, 1.1))):
            rows.append(dict(region=region, leg=leg, apex_bounds=ub, longitude_bounds=vb))
    return rows


@pytest.fixture
def analytic_currents(basis_module):
    """Constant alpha and an independent separating current sheet."""
    cap = basis_module.CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 2))
    regular[0, 0] = 1
    regular[[4, 7], 0] = np.sqrt(cap.recurrences[0][2])
    regular[-2:, 1] = 1
    return dict(degree=2, m=0, regular=regular, logarithmic=np.zeros((1, 2)), cap_basis=cap)


def test_radial_flux_matches_cartesian_perimeter_with_nonaxisymmetric_field(
    monkeypatch, geometry, ribbons
):
    """Check both labels, orientation and radial-gauge cancellation."""
    from scripts.tools.observe_coupled_faraday import ribbon_paths

    def scalar(normal, radius):
        return (
            normal[..., 2] / radius
            + 0.3 * radius * normal[..., 0]
            + 0.2 * normal[..., 1] ** 2
            + 0.17 * normal[..., 0] * normal[..., 2]
        )

    def exact_shell(geometry, coordinates, radius, edges, rule):
        u, v = np.asarray([(edge[2], edge[3]) for edge in edges]).T
        mu = np.sqrt(1 - radius / u) * np.asarray([1 - 2 * edge[1] for edge in edges])
        sine = np.sqrt(radius / u)
        normal = np.column_stack((sine * np.cos(v), sine * np.sin(v), mu))
        value = scalar(normal, radius)
        return np.column_stack(
            (value, value + 3 * np.exp(radius), radius * np.ones(len(edges)))
        ), {}

    monkeypatch.setattr(native, "shell_potential", exact_shell)
    coordinates = dict(regular=np.eye(3), logarithmic=np.zeros((1, 3)))
    observed, report = native.toroidal_ribbon_flux(
        geometry, coordinates, np.eye(3), ribbons, {}, radial_order=32
    )
    for row, flux in zip(ribbons, observed, strict=True):
        _, points, radius, dl = ribbon_paths(
            geometry,
            row["region"],
            row["leg"],
            row["apex_bounds"],
            row["longitude_bounds"],
            (np.array([]), np.array([])),
            order=64,
        )
        normal = points / radius[:, None]
        A = scalar(normal, radius)[:, None] * normal
        exact = np.einsum("pc,pc->", A, dl)
        np.testing.assert_allclose(flux[:2], exact, rtol=2e-9, atol=2e-10)
        assert abs(flux[2]) < 2e-15
    assert len(report["shells"]) == 32 * (len(report["radial_breaks"]) - 1)
    assert min(abs(observed[:, 0])) > 1e-5


@pytest.mark.parametrize("radius", [1.12, 1.37])
def test_native_scalar_values_match_analytic_volume_and_sheet_fields(
    geometry, analytic_currents, radius
):
    """Check off-grid values without pairing with their Poisson load."""
    edges = [
        ("closed", 0, 1.42, 0.3),
        ("closed", 1, 1.42, 0.7),
        ("cap", 0, 1.9, 2.1),
        ("cap", 1, 1.9, 4.2),
    ]
    rule = dict(intervals=24, m=0, longitudes=8, order=12, degree=7, rtol=1e-13)
    observed, detail = native.shell_potential(geometry, analytic_currents, radius, edges, rule)
    mu = np.asarray([(1 - 2 * leg) * np.sqrt(1 - radius / u) for _, leg, u, _ in edges])
    c = np.sqrt(1 - radius / native.OUTER)
    # The sheet field vanishes on the caps, so its potential is
    # constant there and continuous with atanh(mu)/R^2 on the belt.
    sheet = np.where(abs(mu) < c, np.arctanh(mu), np.sign(mu) * np.arctanh(c)) / native.OUTER**2
    expected = np.column_stack((mu / radius, sheet))
    np.testing.assert_allclose(
        observed - observed[:1], expected - expected[:1], atol=3e-8, rtol=3e-8
    )
    np.testing.assert_allclose(detail["net_current"], 0, atol=2e-12)


def test_complete_ribbon_flux_matches_analytic_volume_sheet_and_mixed_columns(
    geometry, analytic_currents, ribbons
):
    """Analytic radial antiderivatives include both hemispheres."""
    a, R = native.INNER, native.OUTER
    expected = []
    for row in ribbons:
        edge_values = []
        for u in row["apex_bounds"]:
            top = u if row["region"] == "closed" else R
            ya, yt = np.sqrt(1 - a / u), np.sqrt(1 - top / u)
            volume = 2 * (np.arctanh(ya) - ya - np.arctanh(yt) + yt)
            sheet = (
                (u * ya - a * np.arctanh(ya)) / R**2
                if row["region"] == "closed"
                else (R * np.sqrt(1 - a / R) - a * np.arctanh(np.sqrt(1 - a / R))) / R**2
            )
            edge_values.append(np.array([volume, sheet]))
        orientation = 2 if row["region"] == "closed" else -(1 - 2 * row["leg"])
        expected.append(orientation * (edge_values[0] - edge_values[1]))
    amplitudes = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, -1.0, 0.0]])
    expected = np.asarray(expected) @ amplitudes
    errors = []
    for intervals in (4, 16):
        rule = dict(intervals=intervals, m=0, longitudes=8, order=12, degree=7, rtol=1e-12)
        observed, _ = native.toroidal_ribbon_flux(
            geometry, analytic_currents, amplitudes, ribbons, rule, radial_order=12
        )
        errors.append(np.max(abs(observed - expected)))
        np.testing.assert_array_equal(observed[:, 0], observed[:, 3])
    assert errors[-1] < 2e-8
    assert errors[-1] < errors[0] / 5


def test_reciprocal_toroidal_flux_matches_independent_forward_currents(
    geometry, analytic_currents, ribbons
):
    """Volume, sheet and mixed currents on closed and cap ribbons."""
    rule = dict(intervals=7, m=2, longitudes=16, order=7, degree=5, rtol=1e-12)
    currents = np.array([[0.19, -1.0, 3.0], [1.4, 0.33, -0.8]])
    weights, residual = toroidal_flux_weights(
        geometry, analytic_currents, ribbons, rule, radial_order=5
    )
    forward, _ = native.toroidal_ribbon_flux(
        geometry, analytic_currents, currents, ribbons, rule, radial_order=5
    )
    np.testing.assert_allclose(weights @ currents, forward, rtol=2e-10, atol=2e-12)
    assert residual < 2e-11


def test_pointwise_induction_matches_volume_and_sheet_through_a_moving_apex(
    geometry, analytic_currents
):
    """Check moving apices, fixed cap ends and partial legs."""
    from scripts.tools.observe_native_toroidal_electric import native_covectors

    lo, R = native.INNER, native.OUTER
    legs, tops, exact = [], [], []
    for region, u, du_da in (
        ("closed", 1.43, 2 * np.sqrt((1.43 - lo) * (R - 1.43))),
        ("cap", 1.9, 2 * 1.9 * np.sqrt(1.9 / R - 1)),
    ):
        for leg in (0, 1):
            for top in (1.31, min(u, R)):
                legs.append((region, leg, u, 0.8))
                tops.append(top)
                dmu = np.sqrt(1 - lo / u) - np.sqrt(1 - top / u)
                volume = (1 - 2 * leg) * du_da * dmu / u
                sheet = (1 - 2 * leg) * du_da * dmu / R**2 if region == "closed" else 0
                exact.append([[volume, sheet], [0, 0]])
    rule = dict(intervals=20, m=0, longitudes=8, order=12, degree=7, rtol=1e-12)
    observed = native_covectors(geometry, analytic_currents, legs, np.array(tops), rule, 12)
    np.testing.assert_allclose(observed, exact, atol=4e-7, rtol=4e-7)


@pytest.mark.parametrize("region,u", [("closed", 1.43), ("cap", 1.9)])
def test_harmonic_area_has_same_sign_and_apex_limit_as_label_derivative(geometry, region, u):
    """Differentiate psi=r²*cos(theta) at fixed radius."""
    from kompe import SHBasis
    from scripts.tools.check_igrf_tube_field import tube_radius
    from scripts.tools.observe_coupled_electric import leg_ribbon
    from scripts.tools.observe_native_toroidal_electric import harmonic_covectors

    lo, R = native.INNER, native.OUTER
    a = np.arcsin(np.sqrt((u - lo) / (R - lo) if region == "closed" else 1 - R / u))
    du_da = 2 * np.sqrt((u - lo) * (R - u)) if region == "closed" else 2 * u * np.tan(a)
    basis = SHBasis(1, 0, legendre_method="scipy")
    np.testing.assert_array_equal(basis.n, [1])
    coeff = np.array([[[2.0, -6.0]]])
    y = np.sqrt(1 - lo / u)
    for side in (0, 1):
        for end in (0.0, 0.4):
            ribbon, _, points, radii = leg_ribbon(
                geometry, region, side, [a], [0.7], 1, end, order=48
            )
            top = tube_radius(region, a, end)[0]
            # y=sqrt(1-r/u) removes the turning-point singularity.
            lower_y = 0.0 if region == "closed" and end == 0 else np.sqrt(1 - top / u)
            value = (1 - 2 * side) * du_da * u**2 * quad(lambda t: (1 - t * t) ** 3, lower_y, y)[0]
            area = harmonic_covectors(ribbon, points, radii, basis, coeff)
            np.testing.assert_allclose(
                area[0], [[value, -3 * value], [0, 0]], rtol=2e-7, atol=2e-8
            )


@pytest.mark.parametrize("radius", [1.12, 1.37, 1.4999])
def test_nonaxisymmetric_fac_has_analytic_degree_two_toroidal_scalar(
    basis_module, geometry, radius
):
    """alpha=cos(phi)/sqrt(u) gives psi=n_x*n_z/(3*r^1.5)."""
    p, m = 16, 1
    a, R = native.INNER, native.OUTER
    cap = basis_module.CapPolynomials(p, m, coordinate="angle")
    size = (p + 1) * (2 * m + 1)
    raw = np.zeros((3 * size + 2 * (2 * m + 1), 2))
    z, w = roots_legendre(48)
    profile = 1 / np.sqrt(a + (R - a) * (z + 1) / 2)
    coefficients = (2 * np.arange(p + 1) + 1) / 2 * (legvander(z, p).T @ (w * profile))
    for phase in (1, 2):
        raw[3 * np.arange(p + 1) + phase, phase - 1] = coefficients
        raw[[size + 3 + phase, 2 * size + 3 + phase], phase - 1] = np.sqrt(
            cap.recurrences[1][2] / R
        )
    amplitudes = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])
    coordinates = dict(
        degree=p, m=m, regular=raw @ amplitudes, logarithmic=np.zeros((1, 3)), cap_basis=cap
    )
    edges = [
        (region, leg, u, v)
        for region, u in (("closed", (radius + R) / 2), ("cap", 1.9))
        for leg in (0, 1)
        for v in (0.3, 1.2, 4.7)
    ]
    rule = dict(intervals=24, m=2, longitudes=16, order=14, degree=7, rtol=1e-13)
    observed, _ = native.shell_potential(geometry, coordinates, radius, edges, rule)
    u, v = np.asarray([(edge[2], edge[3]) for edge in edges]).T
    mu = np.sqrt(1 - radius / u) * np.asarray([1 - 2 * edge[1] for edge in edges])
    angular = mu * np.sqrt(radius / u) / (3 * radius**1.5)
    expected = angular[:, None] * np.column_stack((np.cos(v), np.sin(v))) @ amplitudes
    np.testing.assert_allclose(
        observed - observed[:1], expected - expected[:1], atol=2e-8, rtol=2e-8
    )

    # Both label derivatives are nonzero in this analytic field.
    from scripts.tools.observe_native_toroidal_electric import shell_covectors

    signs = np.array([1 - 2 * edge[1] for edge in edges])
    du_da = np.array(
        [
            2 * np.sqrt((ui - a) * (R - ui)) if reg == "closed" else 2 * ui * np.sqrt(ui / R - 1)
            for reg, _, ui, _ in edges
        ]
    )
    slope = signs * (2 * radius - u) * du_da / (6 * radius * u**2 * np.sqrt(u - radius))
    expected_da = (slope[:, None] * np.column_stack((np.cos(v), np.sin(v)))) @ amplitudes
    expected_dv = (angular[:, None] * np.column_stack((-np.sin(v), np.cos(v)))) @ amplitudes
    derivative = shell_covectors(geometry, coordinates, radius, edges, rule)
    np.testing.assert_allclose(
        derivative, np.stack((expected_da, expected_dv), axis=1), atol=4e-7, rtol=5e-6
    )


def test_logarithmic_current_scalar_matches_independent_angular_integral(
    geometry, analytic_currents
):
    """Retain the integrable footprint singularity in the source."""
    r, R, a = 1.25, native.OUTER, native.INNER
    coordinates = dict(analytic_currents, regular=np.zeros((11, 1)), logarithmic=np.ones((1, 1)))
    edges = [
        (region, leg, u, 0.4) for region, u in (("closed", 1.43), ("cap", 1.9)) for leg in (0, 1)
    ]
    rule = dict(intervals=32, m=0, longitudes=8, order=14, degree=7, rtol=1e-13)
    observed, _ = native.shell_potential(geometry, coordinates, r, edges, rule)
    c = np.sqrt(1 - r / R)

    def derivative(mu):
        poloidal_flux = (1 - mu**2) / r
        delta = poloidal_flux - 1 / R
        F = xlogy(delta, R**2 * delta / (R - a)) - poloidal_flux * np.log1p(R * delta)
        return F / (1 - mu**2)

    expected = []
    for _, leg, u, _ in edges:
        mu = np.sqrt(1 - r / u)
        value, uncertainty = quad(derivative, 0, min(mu, c), epsabs=1e-13, epsrel=1e-13)
        assert uncertainty < 2e-12
        expected.append((1 - 2 * leg) * value)
    expected = np.asarray(expected)[:, None]
    np.testing.assert_allclose(
        observed - observed[:1], expected - expected[:1], atol=2e-8, rtol=2e-8
    )


@pytest.mark.parametrize(
    "row",
    [
        dict(region="closed", leg=None, apex_bounds=(1.25, 1.43), longitude_bounds=(0.4, 1.1)),
        dict(region="closed", leg=None, apex_bounds=(1.25, 1.25), longitude_bounds=(0.4, 0.4)),
        dict(region="closed", leg=None, apex_bounds=(1.25, 1.6), longitude_bounds=(0.4, 0.4)),
        dict(region="cap", leg=None, apex_bounds=(1.6, 1.9), longitude_bounds=(0.4, 0.4)),
    ],
)
def test_ribbon_input_rejects_incompatible_paths(row):
    """Reject ambiguous or out-of-domain physical paths explicitly."""
    with pytest.raises(ValueError):
        native.ribbon_edges([row])


def test_observation_uses_saved_rates_and_preserves_other_sectors(
    basis_module, geometry, ribbons, tmp_path, monkeypatch
):
    """Keep the history, poloidal flux and boundary E unchanged."""
    current_options = dict(
        closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    current = basis_module.CurrentBasis(geometry, **current_options)
    rates = np.random.default_rng(701).normal(size=(current.count, 2))
    trajectory = tmp_path / "trajectory.npz"
    np.savez(trajectory, times=[0, 5], amplitude_rates=rates, amplitudes=2 * rates + 3)
    gp = tmp_path / "geometry.npz"
    np.savez(gp, description="same physical geometry")
    report = dict(
        sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        geometry=str(gp),
        current_basis=current_options,
        provenance={str(gp): hashlib.sha256(gp.read_bytes()).hexdigest()},
    )
    trajectory.with_suffix(".json").write_text(json.dumps(report))
    row = dict(
        ribbons[0],
        order=6,
        flux_order=8,
        electric_voltage_V=[1, 2],
        poloidal_flux_rate_V=[4, 5],
        toroidal_flux_rate_V=[6, 7],
    )
    observation = tmp_path / "faraday.json"
    observation.write_text(
        json.dumps(
            dict(
                trajectory_sha256=report["sha256"],
                times_s=[0, 5],
                options=dict(trajectory=str(trajectory), orders=[4, 6], flux_orders=[6, 8]),
                ribbons=[dict(row, order=4, flux_order=6), row],
                provenance={
                    str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (gp, trajectory, trajectory.with_suffix(".json"))
                },
            )
        )
    )
    controls, output = tmp_path / "controls.json", tmp_path / "native.json"
    controls.write_text(json.dumps(dict(toroidal={})))
    monkeypatch.setattr(native, "load_tube_geometry", lambda _: geometry)

    def flux(geometry, coordinates, amplitudes, rows, rule, *, radial_order):
        np.testing.assert_array_equal(amplitudes[:, :2], rates)
        np.testing.assert_array_equal(amplitudes[:, 2:], np.diff(2 * rates + 3, axis=1))
        assert rows == json.loads(json.dumps([row]))
        assert radial_order == 12
        return np.array([[0.1, 0.2, -0.35]]), {}

    monkeypatch.setattr(native, "toroidal_ribbon_flux", flux)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe_native_ribbon_flux",
            "--observation",
            str(observation),
            "--controls",
            str(controls),
            "--radial-orders",
            "12",
            "--output",
            str(output),
        ],
    )
    native.main()
    result = json.loads(output.read_text())
    observed = result["refinements"][0]["rows"][0]
    for key, value in row.items():
        assert observed[key] == json.loads(json.dumps(value))
    unit = native.MAGNETIC_SCALE_T * native.REFERENCE_RADIUS_M**2
    np.testing.assert_allclose(
        observed["native_toroidal_faraday_defect_V"], unit * np.array([0.1, 0.2]) + [5, 7]
    )
    np.testing.assert_allclose(observed["native_toroidal_endpoint_flux_change_Wb"], [-0.35 * unit])
    assert result["completed"]
    assert not result["full_model_accepted"]

    # A new metadata hash must not overwrite the original provenance
    # before checking that the trajectory definition is unchanged.
    report["geometry"] = "different geometry"
    trajectory.with_suffix(".json").write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(tmp_path / "changed.json")])
    with pytest.raises(ValueError, match="Changed observation"):
        native.main()


def test_pointwise_observer_replaces_the_signed_sector_on_the_saved_state(
    tmp_path, monkeypatch, geometry, analytic_currents
):
    """Replace only the toroidal part of a nonzero baseline."""
    from unittest.mock import Mock

    from kompe import SHBasis
    from scripts.tools import observe_native_toroidal_electric as observer

    def artifact(name, metadata, **arrays):
        path = tmp_path / (name + ".npz")
        np.savez(path, **arrays)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".json").write_text(json.dumps(dict(metadata, sha256=sha)))
        return path, sha

    geom = tmp_path / "geometry.npz"
    np.savez(geom, analytic_dipole=True)
    provenance = {str(geom): hashlib.sha256(geom.read_bytes()).hexdigest()}
    times = np.array([0.0, 1.0])
    trajectory, trsha = artifact(
        "trajectory",
        dict(
            geometry=str(geom),
            provenance=provenance,
            units=dict(magnetic_scale_T=1, reference_radius_m=1),
            current_basis={},
        ),
        times=times,
        amplitude_rates=np.array([[1.0, -2.0], [0.0, 1.0]]),
    )
    harmonics = SHBasis(1, 1, legendre_method="scipy")
    modes = np.zeros((1, 3, len(harmonics.n), 4))
    modes[0, 0, list(harmonics.cosine_index_pairs).index((1, 0))] = [8.0, 11.0, 2.0, -6.0]
    magnetic, msha = artifact(
        "magnetic",
        dict(trajectory_sha256=trsha, options=dict(degree=1)),
        times=times,
        degrees=harmonics.n,
        coefficients=modes,
    )
    u, leg = 1.9, 1
    a = np.arccos(np.sqrt(native.OUTER / u))
    _, ends, _, _ = observer.leg_ribbon(geometry, "cap", leg, [a], [0.7], 1, 0, order=32)
    key = "q32_cap_leg1_rNone"
    original = np.arange(6, dtype=float).reshape(1, 3, 2) + 2
    electric, _ = artifact(
        "electric",
        dict(
            options=dict(
                trajectory=str(trajectory),
                magnetic=str(magnetic.with_suffix(".json")),
                orders=[32],
            ),
            trajectory_sha256=trsha,
            magnetic_sha256=msha,
            provenance=provenance,
            rows=[dict(order=32, region="cap", leg=leg, radius=None, apex=[u], longitude=[0.7])],
        ),
        times=times,
        **{key + "_points": ends["points"][1], key + "_electric_V_per_m": original},
    )
    rule = tmp_path / "rule.json"
    rule.write_text(
        json.dumps(
            dict(toroidal=dict(intervals=20, m=0, longitudes=8, order=12, degree=7, rtol=1e-12))
        )
    )
    output = tmp_path / "observed.json"
    monkeypatch.setattr(observer, "load_tube_geometry", lambda path: geometry)
    constructor = Mock()
    constructor.return_value.coordinates.return_value = analytic_currents
    monkeypatch.setattr(observer, "CurrentBasis", constructor)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe_native_toroidal_electric",
            "--electric",
            str(electric),
            "--controls",
            str(rule),
            "--radial-orders",
            "12",
            "--output",
            str(output),
        ],
    )
    observer.main()
    result = json.loads(output.read_text())
    assert result["completed"] and not result["full_model_accepted"]
    assert result["trajectory_sha256"] == trsha
    entry = result["refinements"][0]["fields"][key]
    du = 2 * u * np.tan(a)
    low, high = np.sqrt(1 - native.INNER / u), np.sqrt(1 - native.OUTER / u)
    expected_native = -(low - high) * du / u * np.array([1.0, -2.0])
    expected_finite = (
        -du * u**2 * quad(lambda t: (1 - t * t) ** 3, high, low)[0] * np.array([1.0, -3.0])
    )
    np.testing.assert_allclose(
        entry["native_T_covector_V_per_rad"][0][0], expected_native, atol=4e-7
    )
    np.testing.assert_allclose(
        entry["finite_T_covector_V_per_rad"][0][0], expected_finite, atol=2e-8
    )
    change = np.array(entry["with_native_T_V_per_m"]) - original
    # Test with physical tangents, independently of the mapping dual.
    components = ends["jacobian"][1, 0] @ change[0]
    np.testing.assert_allclose(components[0], expected_native - expected_finite, atol=4e-7)
    np.testing.assert_allclose(components[1:], 0, atol=2e-10)
