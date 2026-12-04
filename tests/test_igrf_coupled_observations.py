"""Independent observations retain every value, rate and trace sign."""

import numpy as np
import pytest
from kompe import SHBasis

from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_total_ribbon_comparison_requires_the_same_oriented_circuits():
    """Two circuits at one longitude need not enclose the same flux."""
    from scripts.tools.check_total_ribbon_faraday import matched_rows, path_key

    closed = dict(
        region="closed",
        leg=None,
        direction="apex",
        longitude=0.7,
        apex_bounds=[1.42, 1.48],
        longitude_bounds=[0.7, 0.7],
        order=24,
    )
    upper = dict(closed, region="cap", leg=0, apex_bounds=[1.52, 1.58])
    paths = list(map(path_key, (closed, upper)))
    assert matched_rows(paths, [upper, closed, dict(closed, order=12)], order=24) == [
        closed,
        upper,
    ]
    with pytest.raises(ValueError, match="physical paths"):
        matched_rows(paths, [closed, dict(upper, leg=1)])
    with pytest.raises(ValueError, match="physical paths"):
        matched_rows(paths, [closed, closed])


def test_boundary_work_integrates_affine_drive_and_fast_transients():
    """Check the work against integrals of known time functions."""
    from scripts.tools.observe_coupled_boundary_work import quadratic_time_moment

    # c=(1, 2 exp(-kt), -3 exp(-ft)). Include all cross terms, even
    # when the fast mode dies long before the first saved output.
    rates, initial, dt = np.array([0, 0.8, 8e3]), np.array([1, 2, -3]), 3.0
    total = rates[:, None] + rates[None, :]
    integrals = np.full_like(total, dt)
    np.divide(-np.expm1(-dt * total), total, out=integrals, where=total != 0)
    np.testing.assert_allclose(
        quadratic_time_moment(-np.diag(rates), initial, dt),
        np.outer(initial, initial) * integrals,
        rtol=1e-11,
    )
    # A constant drive produces x=t. Integrating a quadratic load
    # gives dt^3/3, not dt times the squared mean (dt^3/4).
    G = np.array([[0, 0], [1, 0]])
    np.testing.assert_allclose(
        quadratic_time_moment(G, np.array([1, 0]), dt),
        [[dt, dt**2 / 2], [dt**2 / 2, dt**3 / 3]],
        rtol=1e-14,
    )


def test_resolved_boundary_magnetic_field_from_manufactured_ampere_currents():
    """Construct B first; divergence and Ampère supply its inputs."""
    from scripts.tools.observe_resolved_faraday import INNER, OUTER, boundary_normal_field

    degrees = np.array([1, 3, 3, 8])
    ell = degrees[:, None]
    N = ell * (ell + 1)
    # Include both solid harmonics as well as volume currents.
    power = np.column_stack((degrees - 1, -degrees - 2, [4, 1, 6, -2]))
    amplitude = np.array([[1.1, 0.7, -0.2], [-2.3, 1.2, 0.1], [0.1, -1.5, -0.4], [1.7, -0.8, 1.3]])

    def br(r):
        return amplitude * r**power

    def bcf(r):
        # div B=0: N B_cf = (r^2 B_r)'/r.
        return (power + 2) * br(r) / N

    def jdf(r):
        # r (curl B)_df = (r B_cf)' - B_r.
        return ((power + 1) * bcf(r) - br(r)) / r

    chi = INNER * (bcf(INNER) - br(INNER) / ell)  # regular lower ball
    upper = OUTER * bcf(OUTER)  # whole magnetic trace, not the free potential alone
    got = boundary_normal_field(degrees, np.stack((chi, upper)), jdf, radial_order=32)
    np.testing.assert_allclose(got, [br(INNER), br(OUTER)], atol=4e-14, rtol=3e-13)


def test_electric_path_scale_uses_tangential_field_and_positive_length():
    """Use analytic circles, reversal, zero fields and split arcs."""
    from scripts.tools.observe_coupled_faraday import electric_path_integrals

    radius, theta = 3.4, 0.9
    phi = 2 * np.pi * np.arange(128) / 128
    normal = np.column_stack(
        (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.full_like(phi, np.cos(theta)),
        )
    )
    azimuth = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    tangent = radius * np.sin(theta) * (2 * np.pi / len(phi)) * azimuth
    amplitude = np.array([2.0, -3.0, 0.0])
    electric = (azimuth + 5 * normal)[..., None] * amplitude
    voltage, length, square = electric_path_integrals(
        radius * normal, tangent, electric, radius=radius
    )
    expected_length = 2 * np.pi * radius * np.sin(theta)
    np.testing.assert_allclose(length, expected_length, rtol=2e-15)
    np.testing.assert_allclose(voltage, amplitude * expected_length, rtol=3e-15)
    np.testing.assert_allclose(square, amplitude**2 * expected_length, rtol=3e-15)
    np.testing.assert_allclose(np.sqrt(length * square), np.abs(voltage), rtol=3e-15)
    assert voltage[-1] == square[-1] == 0
    reverse = electric_path_integrals(radius * normal, -tangent, electric, radius=radius)
    np.testing.assert_allclose(reverse[0], -voltage, rtol=2e-15)
    assert reverse[1] == length
    np.testing.assert_array_equal(reverse[2], square)
    halves = [
        electric_path_integrals(
            radius * normal[take], tangent[take], electric[take], radius=radius
        )
        for take in (slice(0, 64), slice(64, None))
    ]
    for i, whole in enumerate((voltage, length, square)):
        np.testing.assert_allclose(halves[0][i] + halves[1][i], whole, rtol=3e-15)
    cancelling = azimuth[..., None] * np.cos(phi)[:, None, None]
    voltage, length, square = electric_path_integrals(
        radius * normal, tangent, cancelling, radius=radius
    )
    assert abs(voltage[0]) < 1e-14 * expected_length
    np.testing.assert_allclose(np.sqrt(length * square), expected_length / np.sqrt(2), rtol=3e-15)


def test_initial_rotation_keeps_schmidt_phase_and_absent_modes():
    """Only the rotating degree-two pair contributes to the RMS."""
    from scripts.tools.check_coupled_initial_rate import rigid_rotation_rate, rms_by_degree

    background, observed = SHBasis(3, 3), SHBasis(6, 6)
    radial = np.zeros(background.coefficient_count)
    radial[background.cosine_index_pairs.index((3, 0))] = 19
    radial[background.cosine_index_pairs.index((2, 1))] = 3
    radial[len(background.cosine_index_pairs) + background.sine_index_pairs.index((2, 1))] = -4
    rate = rigid_rotation_rate(background, radial, observed, 0.5)
    expected = np.zeros(observed.coefficient_count)
    expected[observed.cosine_index_pairs.index((2, 1))] = 2
    expected[len(observed.cosine_index_pairs) + observed.sine_index_pairs.index((2, 1))] = 1.5
    np.testing.assert_array_equal(rate, expected)
    np.testing.assert_allclose(
        rms_by_degree(observed.n, rate[None])[0], [0, 2.5 / np.sqrt(5), 0, 0, 0, 0]
    )


@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_actual_upper_drive_curl_is_rigid_rotation_of_igrf_normal_field(method, record_property):
    """Check the benchmark's initial normal-rate target independently.

    With v=100*z_cross_n, induction on the fixed outer sphere gives
    Brdot=-omega*d_phi(B0r), with omega=100/(R*reference_radius).
    Differentiate IGRF Fourier coefficients, not an observed E.
    The physical weak curl of the actual -v cross B0 drive must agree.
    """
    from scripts.tools.check_coupled_initial_rate import rigid_rotation_rate
    from scripts.tools.check_igrf_currents import OUTER
    from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
    from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from scripts.tools.check_igrf_spectral_energy import source_pairings

    basis, coefficients = igrf_coefficients()
    degrees = np.asarray(basis.n)
    omega = 100 / (OUTER * REFERENCE_RADIUS_M)
    radial = (degrees + 1) * OUTER ** (-degrees - 2) * coefficients
    mu, w = np.polynomial.legendre.leggauss(32)
    longitude = 2 * np.pi * np.arange(64) / 64
    mu, phi = np.broadcast_arrays(mu[:, None], longitude)
    normal = np.column_stack(
        (
            (np.sqrt(1 - mu**2) * np.cos(phi)).ravel(),
            (np.sqrt(1 - mu**2) * np.sin(phi)).ravel(),
            mu.ravel(),
        )
    )
    points = OUTER * normal
    measure = np.repeat(w, len(longitude)) * 2 * np.pi / len(longitude)
    _, homogeneous, drive = boundary_electric(
        igrf_snapshot(), points, np.zeros((len(points), 3, 1))
    )
    np.testing.assert_array_equal(homogeneous, 0)
    rotated_work = source_pairings(
        points, basis, (measure[:, None] * drive)[..., None], vector=True, method=method
    )[1, :, 0]
    curl = -rotated_work / (OUTER * 4 * np.pi / (2 * degrees + 1))
    expected = -rigid_rotation_rate(basis, radial, basis, omega)
    # NUFFT accuracy controls a whole-field norm, not relative errors
    # of nearly zero individual coefficients. Retain every mode.
    difference = (curl - expected) / np.sqrt(2 * degrees + 1)
    relative = np.linalg.norm(difference) / np.linalg.norm(expected / np.sqrt(2 * degrees + 1))
    record_property("relative_curl_rms_error", float(relative))
    record_property("maximum_absolute_curl_error_per_s", float(np.max(abs(curl - expected))))
    assert relative < 3e-11


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_boundary_curl_moments_include_interface_jump(monkeypatch, upper, method):
    """Check sign/radius and a delta curl from an equatorial jump.

    E=sin(theta)*e_phi has curl=2*cos(theta)/r. Multiplying E by
    sign(cos(theta)) gives curl=(2*|mu|-2*delta(mu))/r. The degree-two
    coefficient is 15/(4*r), not the 5/(4*r) smooth-part value.
    """
    from scripts.tools import observe_coupled_faraday as observer

    radius = observer.OUTER if upper else observer.INNER
    z, w = np.polynomial.legendre.leggauss(12)
    mu, weights = np.r_[(z - 1) / 2, (z + 1) / 2], np.tile(w / 2, 2)
    longitude = np.arange(32) * 2 * np.pi / 32
    mu, phi = np.broadcast_arrays(mu[:, None], longitude)
    normal = np.column_stack(
        (
            (np.sqrt(1 - mu**2) * np.cos(phi)).ravel(),
            (np.sqrt(1 - mu**2) * np.sin(phi)).ravel(),
            mu.ravel(),
        )
    )
    area = radius**2 * np.repeat(weights, len(longitude)) * 2 * np.pi / len(longitude)

    def quadrature(*args, **kwargs):
        yield dict(points=radius * normal), area

    def boundary_fields(*args, **kwargs):
        electric = np.zeros((len(normal), 3, 4))
        electric[:, 0, 0], electric[:, 1, 0] = -normal[:, 1], normal[:, 0]
        electric[..., 1] = electric[..., 0] * np.sign(normal[:, 2, None])
        return None, electric, None

    monkeypatch.setattr(observer, "boundary_quadrature", quadrature)
    monkeypatch.setattr(observer, "boundary_fields", boundary_fields)
    basis = SHBasis(3, 3)
    actual = observer.boundary_curl_moments(
        dict(times=np.array([0.0, 1.0])),
        {},
        None,
        basis,
        upper=upper,
        field=None,
        drive_scale=1,
        order=12,
        longitudes=32,
        method=method,
    )
    expected = np.zeros_like(actual)
    expected[(basis.n == 1) & (basis.m == 0), 0] = 2 / radius
    expected[(basis.n == 2) & (basis.m == 0), 1] = 15 / (4 * radius)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)


@pytest.fixture
def trajectory(basis_module):
    """Use distinct values and rates to expose axis mistakes."""
    from closed_hodge_check import splines

    k, m, p, nt = 2, 2, 3, 2
    rng = np.random.default_rng(3391)
    saved = dict(times=np.array([0.0, 2.0]))
    options = {}
    for name, count in (("lower", 4), ("upper", 2)):
        nodes = count * (len(splines(k, p).c) - 1) + 1
        saved[name + "_source"] = rng.normal(size=(nodes, 2 * m + 1, 2, 2, nt))
        saved[name + "_scalar"] = rng.normal(size=(nodes, 2 * m + 1, nt))
        saved[name + "_scalar_rate"] = rng.normal(size=(nodes, 2 * m + 1, nt))
        options[name + "_source"] = [k, m, 16, 8, p]
        options[name + "_scalar"] = [k, m, p]
    return saved, options


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("drive_scale", [1.2, np.array([1.2, -0.4])])
def test_batched_boundary_observer_keeps_rates_and_drive_separate(
    trajectory, geometry, upper, drive_scale
):
    """Check both current signs and the separate affine drive."""
    from coupled_current_checks import fields
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from scripts.tools.observe_coupled_fields import boundary_fields

    saved, options = trajectory
    name = "upper" if upper else "lower"
    labels = np.array([[0.3, 0.7, not upper], [0.8, 1.9, not upper]])
    x, J = tube_jacobian(geometry["cap"], labels)
    table = dict(
        points=x[:, 0],
        labels=labels,
        leg=np.zeros(2, int),
        region=np.ones(2, int),
        surface_jacobian=J[:, :2, 0],
    )
    K, E, potential = boundary_fields(
        saved, options, table, upper=upper, field=dipole, drive_scale=drive_scale
    )
    multipliers = np.broadcast_to(drive_scale, (2,))
    for part in (0, 1):
        for time in range(2):
            column = 2 * part + time
            scalar_key = "_scalar" if part == 0 else "_scalar_rate"
            single = {
                name + "_source": saved[name + "_source"][..., part, time],
                name + "_scalar": saved[name + scalar_key][..., time, None],
            }
            j, e = fields(single, options, table, dipole, upper=upper)
            _, _, drive = boundary_electric(dipole, table["points"], np.zeros((2, 3, 1)))
            if not upper:
                drive *= 0
            np.testing.assert_allclose(K[..., column], j, rtol=3e-14, atol=2e-14)
            np.testing.assert_allclose(
                E[..., column],
                e + (multipliers[time] - 1 if part == 0 else -1) * drive,
                rtol=3e-14,
                atol=2e-14,
            )
    assert potential.shape == (2, 4)


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("method", ["direct", "ducc"])
def test_batched_magnetic_traces_match_separate_physical_observations(
    trajectory, geometry, upper, method
):
    """Preserve the scalar and both current projections in batches."""
    from coupled_magnetic_check import boundary_moments as single_moments
    from scripts.tools.observe_coupled_fields import boundary_moments

    saved, options = trajectory
    name = "upper" if upper else "lower"
    basis = SHBasis(3, 3, legendre_method="scipy")
    result = boundary_moments(
        saved, options, geometry, basis, upper=upper, order=8, longitudes=16, method=method
    )
    for part in (0, 1):
        for time in range(2):
            scalar_key = "_scalar" if part == 0 else "_scalar_rate"
            single = {
                name + "_source": saved[name + "_source"][..., part, time],
                name + "_scalar": saved[name + scalar_key][..., time, None],
            }
            expected = single_moments(
                single,
                options,
                geometry,
                basis,
                upper=upper,
                order=8,
                longitudes=16,
                harmonic_method=method,
            )
            np.testing.assert_allclose(
                result[..., 2 * part + time], expected[..., 0], rtol=3e-10, atol=2e-11
            )


@pytest.mark.parametrize("upper", [False, True])
def test_boundary_power_matches_exact_surface_integral(trajectory, monkeypatch, upper):
    """Retain the drive and Hall field, and exclude rate columns."""
    from scripts.tools import observe_coupled_fields as observer

    from tests.test_igrf_field_line_geometry import exact_dipole_map

    saved, options = trajectory
    geometry = {region: dict(region=region) for region in ("closed", "cap")}
    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    radius = observer.OUTER if upper else observer.INNER
    vectors = np.array([[0.3, -0.2, 0.7], [0.2, 0.4, -0.1]])
    drive = np.array([0.2, 0.3, -0.4])

    def fields(saved, options, table, *, drive_scale, **kwargs):
        n = table["points"] / radius
        current = np.cross(n[..., None], vectors.T[None], axis=1)
        electric = (
            2 * current
            + 7 * np.cross(n[..., None], current, axis=1)
            + drive_scale * np.cross(n, drive)[..., None]
        )
        return (
            np.concatenate((current, 100 * current), axis=-1),
            np.concatenate((electric, 100 * electric), axis=-1),
            None,
        )

    monkeypatch.setattr(observer, "boundary_fields", fields)
    expected = 8 * np.pi * radius**2 / 3 * (2 * np.sum(vectors**2, axis=1) + 1.2 * vectors @ drive)
    for order in (12, 24):
        actual = observer.boundary_power(
            saved,
            options,
            geometry,
            None,
            upper=upper,
            order=order,
            longitudes=128,
            drive_scale=1.2,
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)


def test_total_field_subtracts_particular_upper_trace_once(basis_module):
    """The total upper scalar is prescribed by the saved free trace."""
    from experiments.igrf.spectral_energy import potential_modes
    from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from scripts.tools.observe_coupled_fields import total_modes

    basis = SHBasis(4, 3, legendre_method="scipy")
    rng = np.random.default_rng(11)
    coefficients = rng.normal(size=(5, 3, basis.coefficient_count, 4))
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    traces = rng.normal(size=(2, 3, basis.coefficient_count, 4))
    radii = [INNER, 1.28, OUTER]
    actual = total_modes(currents, traces, radii, green_order=40)
    particular = magnetic_field_coefficients(currents, radii, quadrature_order=40)
    expected = particular.copy()
    for i, r in enumerate(radii):
        expected[i] += potential_modes(
            np.asarray(basis.n), r, traces[0, 0], traces[1, 0] - OUTER * particular[-1, 1]
        )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(OUTER * actual[-1, 1], traces[1, 0], atol=2e-15)


def test_ribbon_vector_potential_curls_to_the_complete_field(basis_module):
    """Differentiate A independently in Cartesian space."""
    from scripts.tools.check_igrf_source_solve import spherical_arrays
    from scripts.tools.observe_coupled_faraday import vector_potential
    from scripts.tools.observe_coupled_fields import total_modes

    basis = SHBasis(5, 4, legendre_method="scipy")
    rng = np.random.default_rng(112)
    coefficients = rng.normal(size=(6, 3, basis.coefficient_count, 3))
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    traces = rng.normal(size=(2, 3, basis.coefficient_count, 3))
    points = np.array([[0.8, 0.6, 0.4], [-1.1, 0.4, -0.3]])
    radius, normal, Y, G = spherical_arrays(points, basis)
    modes = total_modes(currents, traces, radius, green_order=64)
    expected = normal[..., None] * np.einsum("pk,pkf->pf", Y, modes[:, 0])[:, None]
    expected += np.einsum("pck,pkf->pcf", G, modes[:, 1])
    expected += np.einsum("pck,pkf->pcf", np.cross(normal[..., None], G, axis=1), modes[:, 2])
    step = 2e-5
    derivatives = []
    for direction in np.eye(3):
        values = []
        for multiple in (-2, -1, 1, 2):
            x = points + multiple * step * direction
            values.append(
                vector_potential(
                    currents, traces, x, np.linalg.norm(x, axis=1), green_order=64
                ).sum(axis=0)
            )
        derivatives.append(
            np.einsum("s,spcf->pcf", np.array([1, -8, 8, -1]) / (12 * step), values)
        )
    d = np.asarray(derivatives)
    curl = np.stack(
        (d[1, :, 2] - d[2, :, 1], d[2, :, 0] - d[0, :, 2], d[0, :, 1] - d[1, :, 0]), axis=1
    )
    np.testing.assert_allclose(curl, expected, rtol=2e-8, atol=2e-9)


def test_ribbon_reuses_boundary_modes_without_merging_interior_radii(basis_module, monkeypatch):
    """Reuse the two boundary radii only within this observation."""
    from scripts.tools import observe_coupled_faraday as observer
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from scripts.tools.observe_coupled_fields import total_modes

    basis = SHBasis(3, 3, legendre_method="scipy")
    rng = np.random.default_rng(734)
    currents = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=rng.normal(size=(4, 3, basis.coefficient_count, 1)),
    )
    traces = rng.normal(size=(2, 3, basis.coefficient_count, 1))
    radii = np.r_[np.repeat(INNER, 65), 1.2, 1.2 + 1e-12, np.repeat(OUTER, 65)]
    direction = np.array([0.3, 0.4, np.sqrt(0.75)])
    points = radii[:, None] * direction
    evaluated = []

    def counted(*args, **kwargs):
        evaluated.extend(args[2])
        return total_modes(*args, **kwargs)

    monkeypatch.setattr(observer, "total_modes", counted)
    result = observer.vector_potential(currents, traces, points, radii, green_order=32)
    assert evaluated.count(INNER) == evaluated.count(OUTER) == 1
    assert 1.2 in evaluated and 1.2 + 1e-12 in evaluated
    for i in (0, 64, 65, 66, 67, 131):
        single = observer.vector_potential(
            currents, traces, points[i : i + 1], radii[i : i + 1], green_order=32
        )
        np.testing.assert_allclose(result[:, i : i + 1], single, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize(("region", "leg"), [("closed", None), ("cap", 0), ("cap", 1)])
@pytest.mark.parametrize("direction", ["apex", "longitude"])
def test_ribbon_perimeter_matches_independent_inductive_dipole_flux(
    basis_module, monkeypatch, region, leg, direction
):
    """Use an analytic ideal, inductive field on tilted dipole lines."""
    import patch_grid
    import steady_check
    from scipy.special import roots_legendre
    from scripts.tools import observe_coupled_faraday as observer
    from scripts.tools.check_igrf_currents import INNER, OUTER
    from scripts.tools.observe_coupled_faraday import ribbon_paths

    from tests.test_igrf_field_line_geometry import AXIS, exact_dipole_map, tilted_dipole

    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(patch_grid, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(steady_check, "tube_jacobian", exact_dipole_map)
    geometry = {k: dict(region=k) for k in ("closed", "cap")}
    bounds = OUTER + np.array([-0.075, -0.0125] if region == "closed" else [0.0125, 0.075])
    longitude = 0.7
    longitude_bounds = (longitude, longitude)
    if direction == "longitude":
        bounds = np.repeat(np.mean(bounds), 2)
        longitude_bounds = (longitude - 0.15, longitude + 0.15)
    knots = (np.array([]), np.array([]))
    endpoints, points, radius, dl = ribbon_paths(
        geometry, region, leg, bounds, longitude_bounds, knots, order=28
    )

    def fields(x):
        r = np.linalg.norm(x, axis=1)
        z = x @ AXIS
        rho2 = r**2 - z**2
        if direction == "apex":
            grad = (
                2 * (x - z[:, None] * AXIS) / r[:, None] ** 3
                - 3 * rho2[:, None] * x / r[:, None] ** 5
            )
        else:
            # Magnetic azimuth is constant along a dipole field line.
            # A=z grad(phi), E=-A, Bdot=curl(A) tests the second
            # transverse mapping component with nonzero flux.
            grad = np.cross(AXIS, x) / rho2[:, None]
        return z[:, None] * grad, np.cross(AXIS, grad)

    A, _ = fields(points)
    line_flux = np.einsum("pc,pc->", A, dl)
    electric = sum(
        -np.einsum("pc,pc->", fields(table["points"])[0], tangent)
        for _, table, tangent in endpoints
    )
    np.testing.assert_allclose(electric + line_flux, 0, atol=2e-13)
    np.testing.assert_allclose(np.sum(dl, axis=0), 0, atol=3e-13)
    np.testing.assert_allclose(radius, np.linalg.norm(points, axis=1), atol=1e-14)
    np.testing.assert_allclose(np.einsum("pc,pc->p", A, tilted_dipole(points)[0]), 0, atol=2e-15)
    z, w = roots_legendre(28)
    a0, a1 = np.arcsin(
        np.sqrt((bounds - INNER) / (OUTER - INNER) if region == "closed" else 1 - OUTER / bounds)
    )
    if direction == "apex":
        angle, f = np.broadcast_arrays(
            ((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], (z[None] + 1) / 2
        )
        v = np.full_like(angle, longitude)
        width, axis = a1 - a0, 0
    else:
        v0, v1 = longitude_bounds
        v, f = np.broadcast_arrays(((v0 + v1) / 2 + (v1 - v0) / 2 * z)[:, None], (z[None] + 1) / 2)
        angle = np.full_like(v, a0)
        width, axis = v1 - v0, 1
    labels = np.column_stack((angle.ravel(), v.ravel(), f.ravel()))
    x, J = exact_dipole_map(geometry[region], labels)
    weight = (width / 4 * w[:, None] * w[None]).ravel()
    flux = 0.0
    for side, sign in ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),):
        area = np.cross(J[:, 2, side], J[:, axis, side])
        flux += sign * np.einsum("p,pc,pc->", weight, area, fields(x[:, side])[1])
    assert abs(flux) > 1e-4
    np.testing.assert_allclose(line_flux, flux, rtol=2e-12, atol=1e-13)

    # A deliberate nonzero lower-load error must appear with the
    # predicted sign both in the mapped endpoint E and in the loop.
    from scripts.tools import observe_coupled_electric as electric_observer
    from scripts.tools.check_coupled_ribbon_pullback import label_quadrature, mapped_arc_voltages

    monkeypatch.setattr(electric_observer, "tube_jacobian", exact_dipole_map)
    a, v, axis, weights = label_quadrature(
        dict(
            region=region,
            direction=direction,
            apex_bounds=bounds,
            longitude_bounds=longitude_bounds,
        ),
        24,
    )
    terms, imposed = np.zeros(5), 0.0
    for side, sign in ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),):
        ribbon, ends, x, _ = electric_observer.leg_ribbon(
            geometry, region, side, a, v, 1, 0, order=28
        )
        offset = 0.2 + 0.3 * side
        lower = -fields(ends["points"][0])[0] + offset * ribbon["endpoint_gradients"][0, axis].T
        upper = -fields(ends["points"][1])[0] if region == "cap" else np.zeros_like(lower)
        terms += (
            sign
            * mapped_arc_voltages(
                ribbon,
                ends,
                fields(x)[1][..., None],
                lower[..., None],
                upper[..., None],
                axis,
                weights,
            )[:, 0]
        )
        imposed += sign * offset * weights.sum()
    bottom, transported, top, induced, endpoint_defect = terms
    np.testing.assert_allclose([transported, induced], [bottom, line_flux], atol=2e-13)
    assert abs(imposed) > 1e-3
    np.testing.assert_allclose([endpoint_defect, bottom - top + line_flux], imposed, atol=2e-13)

    # Set b(t)=exp(-k*t) curl A. Its electric field is k exp(-k*t) A.
    # Compare the change of the independent area flux with the arc
    # voltage integrated over two unequal time intervals, in both
    # directions and on both types of field lines.
    from scripts.tools.check_coupled_flux_change import interval_means

    k, t = 1.7, np.array([0, 0.5, 5.0])
    _, mean = interval_means(np.array([[-k]]), np.ones(1), t)
    voltage_integral = (-k * electric) * np.diff(t) * mean[0]
    flux_change = flux * np.diff(np.exp(-k * t))
    np.testing.assert_allclose(flux_change + voltage_integral, 0, atol=3e-13)


@pytest.mark.parametrize("leg", [0, 1])
def test_cap_path_resolves_square_root_radial_field(basis_module, monkeypatch, leg):
    """Integrate a nonsmooth toroidal field without endpoint offsets.

    A=-r sqrt(R-r) (n.z) n gives B=sqrt(R-r) n cross z. An
    independent surface integral checks the graded perimeter rule.
    No boundary law or evolution equation supplies either flux.
    """
    import patch_grid
    import steady_check
    from scipy.special import roots_legendre
    from scripts.tools import observe_coupled_faraday as observer
    from scripts.tools.check_igrf_currents import OUTER
    from scripts.tools.check_igrf_tube_field import tube_radius

    from tests.test_igrf_field_line_geometry import exact_dipole_map

    monkeypatch.setattr(observer, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(patch_grid, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(steady_check, "tube_jacobian", exact_dipole_map)
    geometry = {k: dict(region=k) for k in ("closed", "cap")}
    bounds, longitude = OUTER + np.array([0.0125, 0.075]), 0.7
    _, x, r, dl = observer.ribbon_paths(
        geometry,
        "cap",
        leg,
        bounds,
        (longitude, longitude),
        (np.array([]), np.array([])),
        order=24,
    )
    n = x / r[:, None]
    A = -(r * np.sqrt(OUTER - r) * n[:, 2])[:, None] * n
    perimeter = np.einsum("pc,pc->", A, dl)

    z, w = roots_legendre(64)
    a0, a1 = np.arcsin(np.sqrt(1 - OUTER / bounds))
    s = (z + 1) / 2
    angle, f = np.broadcast_arrays(((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], s[None] ** 2)
    labels = np.column_stack((angle.ravel(), np.full(angle.size, longitude), f.ravel()))
    x, J = exact_dipole_map(geometry["cap"], labels)
    r = tube_radius("cap", labels[:, 0], labels[:, 2])[0]
    n = x[:, leg] / r[:, None]
    B = np.sqrt(OUTER - r)[:, None] * np.cross(n, [0, 0, 1])
    area = np.cross(J[:, 2, leg], J[:, 0, leg])
    weights = ((a1 - a0) / 2 * w[:, None] * (s * w)[None]).ravel()
    surface = np.einsum("p,pc,pc->", weights, area, B)
    assert abs(surface) > 1e-4
    np.testing.assert_allclose(perimeter, surface, rtol=3e-12, atol=1e-14)


def test_observer_workflow_rejects_wrong_trajectory_and_exposes_unbalanced_fields(
    trajectory, geometry, basis_module, tmp_path, monkeypatch
):
    """Check physical paths without manufacturing acceptance."""
    import hashlib
    import json
    import sys

    from scripts.tools import observe_coupled_faraday as faraday
    from scripts.tools import observe_coupled_fields as fields

    saved, options = trajectory
    current_options = dict(
        closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    basis = basis_module.CurrentBasis(geometry, **current_options)
    rng = np.random.default_rng(3921)
    # Deliberately unrelated physical currents, boundary traces and
    # rates. The observer must report their mismatch, not fit it away.
    saved.update(
        amplitudes=rng.normal(size=(basis.count, 2)),
        amplitude_rates=rng.normal(size=(basis.count, 2)),
        boundary_power=np.ones((2, 2)),
        energy_rate=np.zeros(2),
    )
    history, gp = tmp_path / "trajectory.npz", tmp_path / "geometry.npz"
    np.savez(history, **saved)
    np.savez(gp, placeholder="exact same dipole fixture in both observers")
    report = dict(
        sha256=hashlib.sha256(history.read_bytes()).hexdigest(),
        geometry=str(gp),
        current_basis=current_options,
        options=options,
        controls=dict(drive_scale=1.2),
        provenance={str(gp): hashlib.sha256(gp.read_bytes()).hexdigest()},
    )
    history.with_suffix(".json").write_text(json.dumps(report))
    magnetic, result = tmp_path / "magnetic.json", tmp_path / "checks.json"
    monkeypatch.setattr(fields, "load_tube_geometry", lambda _: geometry)
    monkeypatch.setattr(fields, "igrf_snapshot", lambda: dipole)
    reference_dct, transformed = fields.dct, []

    def checked_dct(samples, *, overwrite_x, **kwargs):
        expected = reference_dct(samples.copy(), overwrite_x=False, **kwargs)
        actual = reference_dct(samples, overwrite_x=overwrite_x, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        transformed.append(overwrite_x)
        return actual

    monkeypatch.setattr(fields, "dct", checked_dct)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe_fields",
            "--trajectory",
            str(history),
            "--degree",
            "3",
            "--radial-order",
            "4",
            "--source-order",
            "8",
            "--boundary-order",
            "8",
            "--longitudes",
            "16",
            "--green-order",
            "24",
            "--energy-order",
            "24",
            "--method",
            "direct",
            "--output",
            str(magnetic),
        ],
    )
    fields.main()
    assert transformed == [True]
    observed = json.loads(magnetic.read_text())
    assert observed["trajectory_sha256"] == report["sha256"]
    assert not observed["full_model_accepted"]
    assert np.max(observed["checks"]["boundary_current_absolute"]) > 0.1
    assert np.max(abs(np.array(observed["checks"]["finite_band_energy_rate"]))) > 1e-3
    assert observed["boundary_power_orders"] == [8, 16]
    power = np.asarray(observed["checks"]["independent_boundary_power_by_order"])
    assert power.shape == (2, 2, 2)
    assert np.linalg.norm(power[-1] - saved["boundary_power"]) > 1
    np.testing.assert_allclose(
        observed["checks"]["boundary_power_assembly_difference"],
        power[-1] - saved["boundary_power"],
    )
    np.testing.assert_allclose(
        observed["checks"]["finite_band_energy_balance"],
        np.asarray(observed["checks"]["finite_band_energy_rate"]) + power[-1].sum(axis=0),
    )
    monkeypatch.setattr(faraday, "load_tube_geometry", lambda _: geometry)
    monkeypatch.setattr(faraday, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe_faraday",
            "--trajectory",
            str(history),
            "--magnetic",
            str(magnetic),
            "--orders",
            "4",
            "6",
            "--flux-orders",
            "8",
            "12",
            "--longitudes",
            "0.7",
            "--green-order",
            "24",
            "--output",
            str(result),
        ],
    )
    faraday.main()
    checked = json.loads(result.read_text())
    assert checked["trajectory_sha256"] == report["sha256"]
    assert len(checked["patches"]) == 56
    assert len(checked["ribbons"]) == 24
    assert len(checked["weak_faraday"]) == 4
    for row in checked["weak_faraday"]:
        (band,) = row["bands"]
        assert band["degree"] == 3
        assert np.shape(band["normal_rate_rms_T_per_s"]) == (2,)
        assert np.max(band["defect_rms_T_per_s"]) > 1e-8
    assert {r["direction"] for r in checked["ribbons"]} == {"apex", "longitude"}
    assert not checked["full_model_accepted"]
    assert np.max(abs(np.array([r["faraday_defect_V"] for r in checked["ribbons"]]))) > 1e-3
    assert {p["upper"] for p in checked["patches"]} == {False, True}
    for row in checked["ribbons"]:
        same_region = [
            r
            for r in checked["ribbons"]
            if (r["region"], r["leg"], r["direction"])
            == (row["region"], row["leg"], row["direction"])
        ]
        for other in same_region:
            if other["order"] == row["order"]:
                np.testing.assert_array_equal(
                    other["electric_voltage_V"], row["electric_voltage_V"]
                )
            if other["flux_order"] == row["flux_order"]:
                for key in ("poloidal_flux_rate_V", "toroidal_flux_rate_V"):
                    np.testing.assert_array_equal(other[key], row[key])
    voltage_unit = faraday.MAGNETIC_SCALE_T * faraday.REFERENCE_RADIUS_M**2
    current_unit = faraday.MAGNETIC_SCALE_T * faraday.REFERENCE_RADIUS_M / faraday.MU0
    for row in checked["patches"] + checked["ribbons"]:
        np.testing.assert_allclose(
            (np.asarray(row["faraday_defect_V"]) - row["reference_defect_V"]) / voltage_unit,
            np.asarray(row["response_faraday_defect_V"]) / voltage_unit,
            rtol=2e-14,
            atol=2e-14,
        )
        electric = np.asarray(
            row["electric_circulation_V"] if "upper" in row else row["electric_voltage_V"]
        )
        scale = np.asarray(row["electric_scale_V"])
        response_scale = np.asarray(row["response_electric_scale_V"])
        assert row["electric_path_length_m"] > 0
        assert row["reference_electric_scale_V"] >= abs(row["reference_defect_V"])
        assert np.all(np.abs(electric) <= scale * (1 + 2e-14))
        assert np.all(
            np.abs(electric - row["reference_defect_V"])
            <= response_scale * (1 + 2e-14) + 2e-14 * voltage_unit
        )
        if row.get("region") == "closed":
            assert response_scale[0] / voltage_unit < 2e-14
    for row in checked["patches"]:
        assert np.shape(row["volume_sheet_rate_A_per_s"]) == (2, 2)
        assert np.shape(row["current_rate_defect_A_per_s"]) == (2,)
        np.testing.assert_allclose(
            (np.asarray(row["current_defect_A"]) - row["reference_current_defect_A"])
            / current_unit,
            np.asarray(row["response_current_defect_A"]) / current_unit,
            rtol=2e-14,
            atol=2e-14,
        )
        if not row["upper"]:
            # The magnetic state and lower E are continuous at the
            # drive step. The initial upper E changes immediately.
            assert row["response_electric_scale_V"][0] / voltage_unit < 2e-14

    # Independently observe each saved rate as a single current field.
    # Include the lower separator-crossing patch and the upper cap.
    from coupled_current_checks import fields as single_fields

    for upper, bounds in ((False, [1.4875, 1.5125]), (True, [1.5125, 1.575])):
        name = "upper" if upper else "lower"
        row = next(
            r
            for r in checked["patches"]
            if r["upper"] == upper
            and r["leg"] == 0
            and r["order"] == 6
            and r["flux_order"] == 12
            and r["apex_bounds"] == bounds
        )
        v = (0.7 - np.pi / 48, 0.7 + np.pi / 48)
        tab, tangent, incidence, _ = faraday.patch_grid(
            geometry, 0, np.array(bounds), v, faraday.observation_knots(options), order=6
        )
        tangent *= incidence[:, 0, None]
        if upper:
            tab, tangent = faraday.map_upper(geometry, tab, tangent)
        radius = faraday.OUTER if upper else faraday.INNER
        for time in range(2):
            single = {
                name + "_source": saved[name + "_source"][..., 1, time],
                name + "_scalar": saved[name + "_scalar_rate"][..., time, None],
            }
            J, _ = single_fields(single, options, tab, dipole, upper=upper)
            outflow = np.einsum("pc,pc->", np.cross(tangent, tab["points"] / radius), J)
            flux = faraday.stable_current_flux(
                basis,
                saved["amplitude_rates"][:, time],
                geometry,
                0,
                bounds,
                v,
                radius=radius,
                order=12,
            )
            np.testing.assert_allclose(
                np.asarray(row["volume_sheet_rate_A_per_s"])[time] / current_unit,
                flux,
                rtol=2e-14,
                atol=2e-14,
            )
            np.testing.assert_allclose(
                row["current_rate_defect_A_per_s"][time] / current_unit,
                outflow + (-1 if upper else 1) * flux.sum(),
                rtol=2e-14,
                atol=2e-14,
            )
    # An observer from any other trajectory must fail before field work.
    observed["trajectory_sha256"] = "a different history"
    magnetic.write_text(json.dumps(observed))
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(tmp_path / "other-check.json")])
    with pytest.raises(ValueError, match="different trajectory"):
        faraday.main()


def test_reference_observation_does_not_change_the_actual_initial_rates(trajectory):
    """Keep reference rates separate from the actual post-step rates."""
    from scripts.tools.observe_coupled_faraday import steady_reference

    saved, _ = trajectory
    original = {k: v.copy() for k, v in saved.items()}
    reference = steady_reference(saved)
    for name in ("lower", "upper"):
        np.testing.assert_array_equal(
            reference[name + "_source"][..., 0, 0], saved[name + "_source"][..., 0, 0]
        )
        np.testing.assert_array_equal(reference[name + "_source"][..., 1, :], 0)
        np.testing.assert_array_equal(reference[name + "_scalar_rate"], 0)
    for key in saved:
        np.testing.assert_array_equal(saved[key], original[key])


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("leg", [0, 1])
def test_surface_area_and_loop_orientations_obey_stokes(basis_module, monkeypatch, upper, leg):
    """Check both surface orientations with curl(E)=-constant Bdot."""
    import patch_grid as patches
    import steady_check
    from scripts.tools.check_igrf_currents import OUTER
    from scripts.tools.observe_coupled_faraday import map_upper, map_upper_area

    from tests.test_igrf_field_line_geometry import exact_dipole_map

    monkeypatch.setattr(patches, "tube_jacobian", exact_dipole_map)
    monkeypatch.setattr(steady_check, "tube_jacobian", exact_dipole_map)
    geometry = {k: dict(region=k) for k in ("closed", "cap")}
    edges = OUTER + np.array([0.0125, 0.075] if upper else [-0.075, -0.0125, 0.0125, 0.075])
    knots, bounds = (np.array([]), np.array([])), (0.6, 0.8)
    table, dl, incidence, cells = patches.patch_grid(geometry, leg, edges, bounds, knots, order=24)
    if upper:
        table, dl = map_upper(geometry, table, dl)
    Bdot = np.array([0.3, -0.2, 0.7])
    E = -0.5 * np.cross(Bdot, table["points"])
    for column, (i, j) in enumerate(cells):
        points, area = patches.patch_area(geometry, leg, edges[[i, j]], bounds, knots, order=24)
        if upper:
            points, area = map_upper_area(geometry, points, area)
        flux = area.sum(axis=0) @ Bdot
        circulation = np.einsum("p,pc,pc->", incidence[:, column], dl, E)
        assert abs(flux) > 1e-5
        np.testing.assert_allclose(circulation + flux, 0, atol=2e-13)
