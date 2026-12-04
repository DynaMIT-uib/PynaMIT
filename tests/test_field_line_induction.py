"""Dipole ribbons, analytic inductance, and Faraday mapping signs."""

import numpy as np
import pytest
from kompe.math import LinearMap, as_linear_map, get_array_module, get_backend
from scipy.special import eval_legendre

from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
    ribbon_flux_operator,
)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("segment", ["conjugate", "north_cap", "south_cap"])
def test_torsional_ribbon_flux_matches_analytic_dipole_inductance(polarity, segment):
    """For b_phi=F/varpi, flux_psi = F ∫dtheta M sin(theta)/psi²."""
    xp = get_array_module()
    radius = 6.5e6
    moment = polarity * 8e15
    theta_north = np.array([0.35, 0.6, 0.9])
    psi = moment * np.sin(theta_north) ** 2 / radius
    if segment == "conjugate":
        theta_start, theta_end = theta_north, np.pi - theta_north
    elif segment == "north_cap":
        theta_start = theta_north
        theta_end = np.arcsin(np.sqrt(1.2) * np.sin(theta_north))
    else:
        theta_start = np.pi - theta_north
        theta_end = np.pi - np.arcsin(np.sqrt(1.2) * np.sin(theta_north))
    geometry = dipole_ribbon_quadrature(
        xp.asarray(psi),
        [10, 90, 170],
        np.rad2deg(theta_start),
        np.rad2deg(theta_end),
        dipole_moment=moment,
    )
    r, theta = geometry["r"], xp.deg2rad(geometry["theta"])
    F = xp.asarray([0.2, -0.4, 0.5])[:, None]
    magnetic = xp.stack((xp.zeros_like(r), xp.zeros_like(r), F / (r * xp.sin(theta))))
    flux = ribbon_flux_operator(geometry["area_weights"])(magnetic.reshape(3, -1))
    expected = np.asarray(F[:, 0]) * moment / psi**2 * (np.cos(theta_start) - np.cos(theta_end))
    np.testing.assert_allclose(flux[0], expected, rtol=2e-14, atol=1e-14)
    np.testing.assert_array_equal(flux[1], 0)
    np.testing.assert_allclose(geometry["endpoint_r"][0], radius, rtol=3e-15)


def test_dipole_field_has_zero_flux_through_its_own_ribbons():
    """A field-line tangent lies in both ribbon surfaces."""
    xp = get_array_module()
    moment = 8e15
    geometry = dipole_ribbon_quadrature(
        [2e8, 4e8], [10, 140], [25, 35], [150, 135], dipole_moment=moment
    )
    r, theta = geometry["r"], xp.deg2rad(geometry["theta"])
    magnetic = moment / r**3 * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
    flux = ribbon_flux_operator(geometry["area_weights"])(magnetic.reshape(3, -1))
    np.testing.assert_allclose(flux, 0, atol=2e-7)


@pytest.mark.parametrize("reverse", [False, True])
def test_manufactured_faraday_field_matches_endpoint_covectors(reverse):
    """E=-cos(theta)∇psi gives bdot=-psi*sin(theta)/r² e_phi."""
    xp = get_array_module()
    psi = xp.asarray([2e8, 4e8])
    theta_start = xp.asarray([25, 35])
    theta_end = xp.asarray([150, 135])
    if reverse:
        theta_start, theta_end = theta_end, theta_start
    geometry = dipole_ribbon_quadrature(psi, [10, 140], theta_start, theta_end, dipole_moment=8e15)
    r, theta = geometry["r"], xp.deg2rad(geometry["theta"])
    magnetic_rate = xp.stack(
        (xp.zeros_like(r), xp.zeros_like(r), -psi[:, None] * xp.sin(theta) / r**2)
    )
    flux_rate = ribbon_flux_operator(geometry["area_weights"])(magnetic_rate.reshape(3, -1))

    r, theta = geometry["endpoint_r"], xp.deg2rad(geometry["endpoint_theta"])
    grad_psi = xp.stack((-psi / r, 2 * psi / r / xp.tan(theta), xp.zeros_like(r)), axis=1)
    electric = -xp.cos(theta)[:, None] * grad_psi
    covectors = xp.einsum("eacn,ecn->ean", geometry["endpoint_tangents"], electric)
    np.testing.assert_allclose(covectors[1] - covectors[0], -flux_rate, rtol=3e-14, atol=1e-14)


def test_azimuthal_ribbon_flux_retains_a_potential_magnetic_field():
    """A uniform vertical potential field crosses dipole ribbons."""
    xp = get_array_module()
    psi, moment = 3e8, 8e15
    theta_start, theta_end = 0.4, 1.8
    strength = 1e-8
    geometry = dipole_ribbon_quadrature(
        psi, 60, np.rad2deg(theta_start), np.rad2deg(theta_end), dipole_moment=moment
    )
    theta = xp.deg2rad(geometry["theta"])
    magnetic = strength * xp.stack((xp.cos(theta), -xp.sin(theta), xp.zeros_like(theta)))
    flux = ribbon_flux_operator(geometry["area_weights"])(magnetic.reshape(3, -1))
    # B dot (x_theta × x_phi) = 3 B (M/psi)² sin⁵(theta) cos(theta).
    expected = (
        strength * (moment / psi) ** 2 / 2 * (np.sin(theta_end) ** 6 - np.sin(theta_start) ** 6)
    )
    np.testing.assert_allclose(flux[1, 0], expected, rtol=2e-14)
    np.testing.assert_array_equal(flux[0], 0)

    # With this B as bdot, E_phi=-Bdot_z*r*sin(theta)/2 satisfies
    # curl E = -bdot and E·B0=0 everywhere, including both endpoints.
    endpoint_r = geometry["endpoint_r"]
    endpoint_theta = xp.deg2rad(geometry["endpoint_theta"])
    endpoint_electric = xp.stack(
        (
            xp.zeros_like(endpoint_r),
            xp.zeros_like(endpoint_r),
            -strength * endpoint_r * xp.sin(endpoint_theta) / 2,
        ),
        axis=1,
    )
    covectors = xp.einsum("eacn,ecn->ean", geometry["endpoint_tangents"], endpoint_electric)
    np.testing.assert_allclose(covectors[1] - covectors[0], -flux, rtol=2e-14)


def test_ribbon_area_weights_match_cartesian_geometry_derivatives():
    """Cartesian displacements independently determine oriented area."""
    from scipy.special import roots_legendre

    moment, psi, phi = 8e15, 3e8, 43
    order = 7
    geometry = dipole_ribbon_quadrature(
        psi, phi, 35, 145, dipole_moment=moment, quadrature_order=order
    )
    theta = np.deg2rad(np.asarray(geometry["theta"][0]))
    longitude = np.deg2rad(phi)

    def position(psi, theta, longitude):
        r = moment * np.sin(theta) ** 2 / psi
        return r * np.stack(
            (np.sin(theta) * np.cos(longitude), np.sin(theta) * np.sin(longitude), np.cos(theta))
        )

    angular_step, flux_step = 1e-5, psi * 1e-5
    x_theta = (
        position(psi, theta + angular_step, longitude)
        - position(psi, theta - angular_step, longitude)
    ) / (2 * angular_step)
    x_psi = (
        position(psi + flux_step, theta, longitude) - position(psi - flux_step, theta, longitude)
    ) / (2 * flux_step)
    x_phi = (
        position(psi, theta, longitude + angular_step)
        - position(psi, theta, longitude - angular_step)
    ) / (2 * angular_step)
    e_r = position(psi, theta, longitude) / np.asarray(geometry["r"][0])
    e_theta = np.stack(
        (np.cos(theta) * np.cos(longitude), np.cos(theta) * np.sin(longitude), -np.sin(theta))
    )
    e_phi = np.broadcast_to(
        np.array([-np.sin(longitude), np.cos(longitude), 0])[:, None], e_r.shape
    )
    frame = np.stack((e_r, e_theta, e_phi))
    _, quadrature_weights = roots_legendre(order)
    dtheta = np.deg2rad(145 - 35) / 2 * quadrature_weights
    for label, x_label in enumerate((x_psi, x_phi)):
        area_cartesian = np.cross(x_theta, x_label, axis=0)
        area_spherical = np.einsum("icq,cq->iq", frame, area_cartesian)
        expected = area_spherical * dtheta
        scale = np.max(np.abs(expected))
        np.testing.assert_allclose(
            geometry["area_weights"][label, :, 0] / scale, expected / scale, rtol=1e-9, atol=1e-10
        )


def test_segment_reversal_reverses_flux_and_zero_length_has_zero_flux():
    """Reversing integration reverses flux; null segments have none."""
    xp = get_array_module()
    arguments = dict(psi=[2e8, 4e8], phi=[20, 80], dipole_moment=8e15)
    forward = dipole_ribbon_quadrature(**arguments, theta_start=25, theta_end=135)
    reverse = dipole_ribbon_quadrature(**arguments, theta_start=135, theta_end=25)
    zero_length = dipole_ribbon_quadrature(**arguments, theta_start=35, theta_end=35)
    np.testing.assert_allclose(reverse["r"], forward["r"][:, ::-1], rtol=2e-15)
    np.testing.assert_allclose(
        reverse["area_weights"], -forward["area_weights"][:, :, :, ::-1], rtol=2e-14
    )
    np.testing.assert_array_equal(zero_length["area_weights"], 0)
    zero_map = ribbon_flux_operator(zero_length["area_weights"])
    np.testing.assert_array_equal(zero_map(xp.ones(zero_map.input_shape)), 0)


def test_ribbon_operator_batches_adjoints_composition_and_materialization():
    """Reuse matrix-free quadrature, including JAX compilation."""
    xp = get_array_module()
    rng = np.random.default_rng(155)
    weights = xp.asarray(rng.normal(size=(2, 3, 3, 5)))
    values = xp.asarray(rng.normal(size=(3, 15, 2, 4)))
    dual = xp.asarray(rng.normal(size=(2, 3, 2, 4)))
    operator = ribbon_flux_operator(weights)
    expected = np.einsum("acnq,cnqij->anij", weights, values.reshape(3, 3, 5, 2, 4))
    np.testing.assert_allclose(operator(values), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        np.vdot(operator(values), dual), np.vdot(values, operator.adjoint()(dual)), rtol=2e-14
    )
    reconstruction = as_linear_map(xp.asarray(rng.normal(size=(3, 15, 7))), input_shape=(7,))
    coefficients = xp.asarray(rng.normal(size=(7, 2)))
    np.testing.assert_allclose(
        (operator @ reconstruction)(coefficients),
        operator(reconstruction(coefficients)),
        rtol=2e-14,
    )
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(operator)(values), expected, rtol=1e-13, atol=1e-14)
    dense = operator.to_matrix()
    np.testing.assert_allclose(
        (dense @ values.reshape(45, -1)).reshape(expected.shape), expected, rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(operator(values), expected, rtol=1e-13, atol=1e-14)


def test_prepared_ribbon_induction_reuses_the_full_magnetic_reconstruction():
    """Reuse both potential and current flux for every time sample."""
    xp = get_array_module()
    a, M = 6.5e6, 8e15
    start = xp.asarray([30.0, 140.0, 45.0])
    end = xp.asarray([150.0, 110.0, 90.0])
    psi = M / a * xp.sin(xp.deg2rad(start)) ** 2
    ribbon = dipole_ribbon_quadrature(psi, [17, 123, 278], start, end, dipole_moment=M)
    r, theta = ribbon["r"], xp.deg2rad(ribbon["theta"])
    # Independent magnetic amplitudes: uniform vertical potential B
    # and the torsional current field F/(r*sin(theta)).
    potential = xp.stack((xp.cos(theta), -xp.sin(theta), xp.zeros_like(theta)))
    torsional = xp.stack((xp.zeros_like(r), xp.zeros_like(r), 1 / (r * xp.sin(theta))))
    array = xp.stack((potential, torsional), axis=-1).reshape(3, -1, 2)
    matrix = array.reshape(-1, 2)
    calls = []

    def forward(values):
        calls.append("magnetic reconstruction")
        return matrix @ values

    magnetic = LinearMap(
        matrix.shape,
        matrix.dtype,
        forward,
        lambda values: matrix.T @ values,
        matmat=forward,
        rmatmat=lambda values: matrix.T @ values,
        input_shape=(2,),
        output_shape=array.shape[:2],
        backend_operands=(array,),
    )
    _, induction = ribbon_electric_field_operators(ribbon)
    prepared = induction @ magnetic
    prepared.to_array()  # Retain the compact (3, Nlines, Nstate) map.
    setup_calls = len(calls)
    assert setup_calls > 0
    assert prepared.input_shape == (2,) and prepared.output_shape == (3, 3)

    s, t = xp.deg2rad(start), xp.deg2rad(end)
    radius = M / psi * xp.sin(t) ** 2
    # Analytic ribbon integrals, not another evaluation of quadrature.
    flux_psi = M / psi**2 * (xp.cos(s) - xp.cos(t))
    flux_phi = (M / psi) ** 2 / 2 * (xp.sin(t) ** 6 - xp.sin(s) ** 6)
    expected = xp.stack(
        (
            xp.stack((xp.zeros_like(t), xp.zeros_like(t), -flux_phi / (radius * xp.sin(t)))),
            xp.stack(
                (
                    psi / radius * flux_psi,
                    -2 * psi / radius / xp.tan(t) * flux_psi,
                    xp.zeros_like(t),
                )
            ),
        ),
        axis=-1,
    )
    # The two input amplitudes have different physical units. Normalize
    # their columns separately, including the zero-flux conjugate path.
    column_scale = xp.max(abs(expected), axis=(0, 1))
    np.testing.assert_allclose(
        prepared.to_array() / column_scale, expected / column_scale, rtol=2e-13, atol=2e-14
    )
    for factor in (1, -3):
        rate = factor * xp.asarray([1e-9, 0.2])[:, None, None] * xp.arange(1, 7).reshape(2, 3)
        actual = prepared(rate)
        analytic = xp.einsum("cpk,kij->cpij", expected, rate)
        field_scale = xp.max(abs(analytic), axis=(0, 1))
        np.testing.assert_allclose(
            actual / field_scale, analytic / field_scale, rtol=2e-13, atol=2e-14
        )
        dual = xp.ones(actual.shape)
        np.testing.assert_allclose(
            xp.vdot(actual, dual), xp.vdot(rate, prepared.adjoint()(dual)), rtol=2e-13
        )
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(prepared)(rate), actual, rtol=2e-13, atol=1e-16)
    assert len(calls) == setup_calls


def _manufactured_electric_and_rate(radius, theta, phi, moment):
    """Ideal E with all components, and its independently derived -curl.

    E=-omega*cos(theta)*cos(phi)*grad(psi)-grad(V*f²*cos(2phi))
      -Bz_dot*r*sin(theta)/2 e_phi, where f=a*psi/M.
    The first and last terms are inductive; the middle is electrostatic.
    The mapping requires div(B_dot)=0, not force-free current.
    """
    xp = get_array_module(radius)
    a, omega, voltage, vertical_rate = 6.5e6, 2e-6, 400, 3e-10
    r, t, p = xp.asarray(radius), xp.deg2rad(theta), xp.deg2rad(phi)
    sine, cosine = xp.sin(t), xp.cos(t)
    flux = a / r * sine**2
    grad_psi = moment / r**2 * xp.stack((-(sine**2), 2 * sine * cosine, xp.zeros_like(r)))
    E = -(omega * cosine * xp.cos(p) + 2 * voltage * flux * a / moment * xp.cos(2 * p)) * grad_psi
    E += xp.stack(
        (
            xp.zeros_like(r),
            xp.zeros_like(r),
            2 * voltage * flux**2 * xp.sin(2 * p) / (r * sine) - vertical_rate * r * sine / 2,
        )
    )
    rate = (
        omega
        * moment
        / r**3
        * xp.stack((2 * cosine**2 * xp.sin(p), sine * cosine * xp.sin(p), -(sine**3) * xp.cos(p)))
    )
    rate += vertical_rate * xp.stack((cosine, -sine, xp.zeros_like(r)))
    return E, rate


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("start_south", [False, True])
def test_interior_E_recovers_manufactured_field_including_apex(polarity, start_south):
    """Recover full ideal E, not only its endpoint covectors."""
    xp = get_array_module()
    moment, a = polarity * 8e15, 6.5e6
    r = a * xp.asarray([1.2, 1.1, 1.4, 1.1, 1.2])
    theta, phi = xp.asarray([30, 65, 90, 115, 150]), xp.asarray([13, 52, 83, 140, 270])
    psi = moment / r * xp.sin(xp.deg2rad(theta)) ** 2
    start = xp.rad2deg(xp.arcsin(xp.sqrt(a * psi / moment)))
    start = 180 - start if start_south else start
    ribbon = dipole_ribbon_quadrature(psi, phi, start, theta, dipole_moment=moment)
    transport, induction = ribbon_electric_field_operators(ribbon)
    start_E, _ = _manufactured_electric_and_rate(ribbon["endpoint_r"][0], start, phi, moment)
    _, rate = _manufactured_electric_and_rate(ribbon["r"], ribbon["theta"], ribbon["phi"], moment)
    actual = transport(start_E) + induction(rate.reshape(3, -1))
    expected, _ = _manufactured_electric_and_rate(r, theta, phi, moment)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=2e-17)
    t = xp.deg2rad(theta)
    direction = xp.stack((2 * xp.cos(t), xp.sin(t), xp.zeros_like(t)))
    np.testing.assert_allclose(xp.sum(actual * direction, axis=0), 0, atol=2e-18)


def test_reconstructed_interior_E_satisfies_all_faraday_components():
    """Differentiate reconstructed E in spherical coordinates."""
    xp = get_array_module()
    moment, a, step = 8e15, 6.5e6, 2e-4
    r = a * xp.asarray([1.2, 1.4, 1.6, 1.1])
    theta, phi = xp.asarray([40.0, 75.0, 105.0, 135.0]), xp.asarray([31, 54, 102, 150])

    def electric(r, theta, phi):
        psi = moment / r * xp.sin(xp.deg2rad(theta)) ** 2
        start = xp.rad2deg(xp.arcsin(xp.sqrt(a * psi / moment)))
        ribbon = dipole_ribbon_quadrature(psi, phi, start, theta, dipole_moment=moment)
        transport, induction = ribbon_electric_field_operators(ribbon)
        E_start, _ = _manufactured_electric_and_rate(ribbon["endpoint_r"][0], start, phi, moment)
        _, rate = _manufactured_electric_and_rate(
            ribbon["r"], ribbon["theta"], ribbon["phi"], moment
        )
        return transport(E_start) + induction(rate.reshape(3, -1))

    dr, dt, dp = (xp.zeros((3, r.size)) for _ in range(3))
    sin_t = xp.sin(xp.deg2rad(theta))
    for offset, weight in ((-2, 1), (-1, -8), (1, 8), (2, -1)):
        shifted_r = r * (1 + offset * step)
        dr += weight * shifted_r * electric(shifted_r, theta, phi)
        angle = theta + np.rad2deg(offset * step)
        shifted = electric(r, angle, phi)
        dt += weight * xp.stack((shifted[0], shifted[1], xp.sin(xp.deg2rad(angle)) * shifted[2]))
        dp += weight * electric(r, theta, phi + np.rad2deg(offset * step))
    dr, dt, dp = dr / (12 * step * r), dt / (12 * step), dp / (12 * step)
    curl = xp.stack(
        ((dt[2] - dp[1]) / (r * sin_t), (dp[0] / sin_t - dr[2]) / r, (dr[1] - dt[0]) / r)
    )
    _, expected_rate = _manufactured_electric_and_rate(r, theta, phi, moment)
    np.testing.assert_allclose(-curl, expected_rate, rtol=2e-9, atol=1e-20)


def test_electric_maps_preserve_batches_adjoints_and_materialization():
    """Electric reconstruction retains ordinary map operations."""
    xp = get_array_module()
    ribbon = dipole_ribbon_quadrature(
        [2e8, 4e8], [25, 80], [30, 135], [110, 90], dipole_moment=8e15
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    rng = np.random.default_rng(721)
    for op in (transport, induction):
        values = xp.asarray(rng.normal(size=op.input_shape + (2, 3)))
        dual = xp.asarray(rng.normal(size=op.output_shape + (2, 3)))
        expected = op(values)
        np.testing.assert_allclose(
            xp.vdot(expected, dual), xp.vdot(values, op.adjoint()(dual)), rtol=2e-13
        )
        if get_backend() == "jax":
            from jax import jit

            np.testing.assert_allclose(jit(op)(values), expected, rtol=2e-13, atol=1e-14)
        matrix = op.to_matrix()
        np.testing.assert_allclose(
            (matrix @ values.reshape(op.shape[1], -1)).reshape(expected.shape),
            expected,
            rtol=2e-13,
            atol=1e-14,
        )
        np.testing.assert_allclose(op(values), expected, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("polarity", [-1, 1])
@pytest.mark.parametrize("theta_breaks", [None, [], [15, 45, 90, 135, 170]])
def test_radial_cell_splitting_preserves_full_E_and_reversed_and_null_paths(
    polarity, theta_breaks
):
    """Split both branches, ignoring spheres above the line's apex."""
    xp = get_array_module()
    M = polarity * 8e15
    start, end = xp.asarray([30, 145, 90]), xp.asarray([150, 35, 90])
    ribbon = dipole_ribbon_quadrature(
        xp.asarray([4e8, 6e8, 8e8]) * polarity,
        [22, 83, 135],
        start,
        end,
        dipole_moment=M,
        quadrature_order=12,
        radial_breaks=[4e6, 6.5e6, 1e7, 1.3e7, 1.8e7, 4e7],
        theta_breaks=theta_breaks,
    )
    transport, induction = ribbon_electric_field_operators(ribbon)
    E_start, _ = _manufactured_electric_and_rate(
        ribbon["endpoint_r"][0], start, ribbon["endpoint_phi"][0], M
    )
    expected, _ = _manufactured_electric_and_rate(
        ribbon["endpoint_r"][1], end, ribbon["endpoint_phi"][1], M
    )
    _, rate = _manufactured_electric_and_rate(ribbon["r"], ribbon["theta"], ribbon["phi"], M)
    np.testing.assert_allclose(
        transport(E_start) + induction(rate.reshape(3, -1)), expected, rtol=3e-13, atol=2e-17
    )
    np.testing.assert_array_equal(ribbon["area_weights"][:, :, 2], 0)
    for edges in (None, [], [1e6, 1e7]):
        zero = dipole_ribbon_quadrature(
            [polarity * 4e8],
            22,
            45,
            45,
            dipole_moment=M,
            radial_breaks=edges,
            theta_breaks=theta_breaks,
        )
        np.testing.assert_array_equal(zero["area_weights"], 0)


@pytest.mark.parametrize("polarity", [-1, 1])
def test_angular_splitting_resolves_high_degree_induction_across_apex(polarity):
    """Radial knots need not resolve angular poloidal oscillations.

    For arbitrary S(r), Br=N*S*Y/r², Btheta=S'*dtheta(Y)/r is
    solenoidal and has exact ideal Ephi=S*dtheta(Y)/r. Choosing S=0
    at the sheet gives a zero starting E. No magnetic or evolution
    assembly supplies this independent Faraday solution.
    """
    xp = get_array_module()
    a, R, M = 6.5e6, 9567149.797516344, polarity * 8e15
    degree = 384
    radius, theta = 8.6e6, 100.0
    psi = M / radius * np.sin(np.deg2rad(theta)) ** 2
    start = np.rad2deg(np.arcsin(np.sqrt(a * psi / M)))
    edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, 129))) / 2

    def exact_fields(r, theta):
        # SciPy supplies an independent CPU reference, not Kompe's
        # harmonic derivative or the ribbon's geometric equations.
        r, t = np.asarray(r), np.deg2rad(np.asarray(theta))
        mu = np.cos(t)
        Y = eval_legendre(degree, mu)
        dY = degree * (mu * Y - eval_legendre(degree - 1, mu)) / np.sin(t)
        z = (r - a) / (R - a)
        S = 1e-10 * a**2 * z**2 * (1 - z) ** 2
        derivative = 2e-10 * a**2 * z * (1 - z) * (1 - 2 * z) / (R - a)
        rate = np.stack(
            (degree * (degree + 1) * S / r**2 * Y, derivative / r * dY, np.zeros_like(r))
        )
        electric = np.stack((np.zeros_like(r), np.zeros_like(r), S / r * dY))
        return xp.asarray(rate), xp.asarray(electric)

    errors = []
    for intervals, order in ((None, 4), (degree, 6), (2 * degree, 6)):
        ribbon = dipole_ribbon_quadrature(
            [psi, psi],
            [153, 153],
            [start, theta],
            [theta, start],
            dipole_moment=M,
            quadrature_order=order,
            radial_breaks=edges[1:-1],
            theta_breaks=None if intervals is None else np.linspace(0, 180, intervals + 1)[1:-1],
        )
        transport, induction = ribbon_electric_field_operators(ribbon)
        rate, _ = exact_fields(ribbon["r"], ribbon["theta"])
        _, E0 = exact_fields(ribbon["endpoint_r"][0], ribbon["endpoint_theta"][0])
        _, expected = exact_fields(ribbon["endpoint_r"][1], ribbon["endpoint_theta"][1])
        actual = transport(E0) + induction(rate.reshape(3, -1))
        errors.append(float(xp.linalg.norm(actual - expected) / xp.linalg.norm(expected)))
    assert errors[0] > 0.1
    assert errors[1] < 2e-9
    assert errors[2] < 2e-11


@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("psi", 0, "psi"),
        ("psi", -1, "sign"),
        ("psi", np.nan, "finite"),
        ("psi", [], "nonempty"),
        ("psi", [[2e8]], "1D"),
        ("phi", np.inf, "phi"),
        ("theta_start", 0, "Endpoint theta"),
        ("theta_end", 180, "Endpoint theta"),
        ("dipole_moment", 0, "dipole_moment"),
        ("dipole_moment", np.inf, "dipole_moment"),
        ("quadrature_order", 0, "positive integer"),
        ("radial_breaks", [-1], "positive increasing radii"),
        ("radial_breaks", [2, 1], "positive increasing radii"),
        ("theta_breaks", [70, 40], "increasing colatitudes"),
        ("theta_breaks", [0, 90], "between 0 and 180"),
    ],
)
def test_invalid_geometry_fails_at_construction(argument, value, message):
    """Reject undefined coordinates without singularity offsets."""
    arguments = dict(psi=2e8, phi=20, theta_start=25, theta_end=135, dipole_moment=8e15)
    arguments[argument] = value
    with pytest.raises(ValueError, match=message):
        dipole_ribbon_quadrature(**arguments)


@pytest.mark.parametrize("shape", [(3, 4), (3, 2, 4, 5), (2, 3, 0, 5)])
def test_invalid_ribbon_weights_fail_at_construction(shape):
    """Check the sampled-field contract at operator construction."""
    with pytest.raises(ValueError, match="area_weights"):
        ribbon_flux_operator(np.ones(shape))
