"""Tangential impedance: wave limit, passive work and grazing trace."""

import numpy as np
import pytest
from kompe.constants import MU0
from kompe.math import get_array_module, get_backend

from pynamit.simulation.electrodynamics.alfven import (
    alfven_impedance_operator,
    cold_plasma_half_space_admittance,
)


@pytest.mark.parametrize("boris_speed", [None, 8e5])
@pytest.mark.parametrize("polarity", [-1, 1])
def test_impedance_inverts_uniform_normal_incidence_response(boris_speed, polarity):
    """Both decaying plasma modes satisfy the k_t=0 load."""
    xp = get_array_module()
    B_ref = polarity * np.array([3e-5, -2e-5, 4e-5])
    density = 2e-18
    load = alfven_impedance_operator(
        xp.asarray(B_ref[:, None]), density, xp.asarray([[0], [0], [1]]), boris_speed=boris_speed
    )
    tangent_embedding = xp.asarray([[1, 0], [0, 1], [0, 0]])[:, None, :]
    Z = np.asarray(load(tangent_embedding))[:2, 0]
    for frequency in (0.003, 0.2 + 0.7j, 1.4 - 0.9j):
        Y = cold_plasma_half_space_admittance(
            xp.asarray(B_ref), density, [0, 0], frequency, boris_speed=boris_speed
        )
        np.testing.assert_allclose(Z @ np.asarray(Y.to_matrix()), np.eye(2), atol=7e-16)


@pytest.mark.parametrize("boris_speed", [None, 1e6])
def test_radial_impedance_is_mu0_times_alfven_speed(boris_speed):
    """Both transverse polarizations have the same radial impedance."""
    xp = get_array_module()
    field_strength = np.array([1e-5, 2e-5, 5e-5])
    density = np.array([1e-18, 2e-18, 7e-18])
    B_ref = np.array([np.zeros(3), np.zeros(3), field_strength])
    normal = np.broadcast_to([[0], [0], [1]], B_ref.shape)
    speed = field_strength / np.sqrt(MU0 * density)
    if boris_speed is not None:
        speed = 1 / np.sqrt(1 / speed**2 + 1 / boris_speed**2)
    load = alfven_impedance_operator(
        xp.asarray(B_ref), xp.asarray(density), xp.asarray(normal), boris_speed=boris_speed
    )
    g = np.array([[1, 2, 3], [-2, 3, -1], [4, 5, 6]])
    expected = MU0 * speed * g
    expected[2] = 0
    np.testing.assert_allclose(load(xp.asarray(g)), expected, rtol=3e-15, atol=1e-15)


def test_impedance_power_matches_outward_poynting_flux_and_is_nonnegative():
    """Both tangential eigenvectors dissipate oblique fields."""
    xp = get_array_module()
    rng = np.random.default_rng(961)
    count = 12
    normal = rng.normal(size=(3, count))
    normal /= np.linalg.norm(normal, axis=0)
    B_ref = 4e-5 * rng.normal(size=(3, count))
    direction = B_ref / np.linalg.norm(B_ref, axis=0)
    c = np.sum(direction * normal, axis=0)
    tangent = direction - c * normal
    tangent /= np.linalg.norm(tangent, axis=0)
    across = np.cross(normal.T, tangent.T).T
    density = np.geomspace(1e-19, 1e-17, count)
    speed = np.linalg.norm(B_ref, axis=0) / np.sqrt(MU0 * density)
    load = alfven_impedance_operator(xp.asarray(B_ref), xp.asarray(density), xp.asarray(normal))

    np.testing.assert_allclose(
        load(xp.asarray(tangent)), MU0 * speed * np.abs(c) * tangent, rtol=2e-13, atol=2e-15
    )
    np.testing.assert_allclose(load(xp.asarray(across)), MU0 * speed * across, rtol=2e-13)
    np.testing.assert_allclose(np.asarray(load(xp.asarray(normal))) / (MU0 * speed), 0, atol=5e-16)

    b = 1e-9 * rng.normal(size=(3, count))
    g = -np.cross(normal.T, b.T).T / MU0
    E = np.asarray(load(xp.asarray(g)))
    flux = np.sum(np.cross(E.T, b.T).T * normal, axis=0) / MU0
    work = np.sum(E * g, axis=0)
    np.testing.assert_allclose(work, flux, rtol=2e-14)
    np.testing.assert_allclose(
        np.sum(E * normal, axis=0) / (MU0 * speed * np.linalg.norm(g, axis=0)), 0, atol=5e-16
    )
    assert np.all(work > 0)


def test_exact_grazing_is_finite_and_enforces_tangential_ideality_without_a_floor():
    """Grazing loses one impedance eigenvalue, not all loading."""
    xp = get_array_module()
    load = alfven_impedance_operator([[3e-5], [0], [0]], 2e-18, [[0], [0], [1]])
    basis = xp.eye(3)[:, None, :]
    output = np.asarray(load(basis))[:, 0]
    expected = np.zeros((3, 3))
    expected[1, 1] = MU0 * 3e-5 / np.sqrt(MU0 * 2e-18)
    np.testing.assert_array_equal(output[[0, 2]], 0)
    np.testing.assert_allclose(output, expected, rtol=3e-15)
    # E_t.B_ref=0 does not determine E_n when B_ref.n=0.
    g = xp.asarray([[[1, 2]], [[3, 4]], [[5, 6]]])
    np.testing.assert_array_equal(np.asarray(load(g))[0], 0)


def test_driven_normal_electric_field_retains_small_grazing_eigenvalue():
    """Include the drive in ideality, for both signs and tiny B_n.

    The reference lies in the x-z plane, with boundary normal z.
    The x drive is proportional to c, so its normal ideal extension
    stays bounded. No division at exact tangency or angular floor.
    """
    xp = get_array_module()
    c = np.r_[-np.array([1, 0.3, 1e-4, 1e-8, 1e-12]), [1e-12, 1e-8, 1e-4, 0.3, 1]]
    h = np.stack((np.sqrt(1 - c**2), np.zeros_like(c), c))
    speed, strength = 7e5, 3e-5
    density = (strength / speed) ** 2 / MU0
    normal = xp.broadcast_to(xp.asarray([[0], [0], [1]]), h.shape)
    load = alfven_impedance_operator(xp.asarray(strength * h), density, normal)
    g = np.broadcast_to([[0.04], [0.02], [0]], h.shape)
    drive = np.stack((0.003 * c, np.full_like(c, -0.002), np.zeros_like(c)))
    homogeneous = np.asarray(load(xp.asarray(g)))
    np.testing.assert_allclose(homogeneous[0], MU0 * speed * abs(c) * g[0], rtol=3e-15)
    electric = homogeneous + drive
    normal_electric = -h[0] * electric[0] / c
    expected = -MU0 * speed * np.sign(c) * h[0] * g[0] - h[0] * drive[0] / c
    np.testing.assert_allclose(normal_electric, expected, rtol=5e-15, atol=1e-17)
    np.testing.assert_allclose(h[0] * electric[0], -c * normal_electric, rtol=3e-16, atol=0)
    assert np.max(abs(expected + MU0 * speed * np.sign(c) * h[0] * g[0])) > 0.002


@pytest.mark.parametrize("boris_speed", [None, 8e5])
@pytest.mark.parametrize("polarity", [-1, 1])
def test_driven_dipole_grazing_limit_includes_voltage_curvature(boris_speed, polarity):
    """Independent smooth voltage and a permitted magnetic trace jump.

    Phi=sin(theta)^m*(A+D*cos(theta)^2)*cos(m*phi) has vanishing
    theta derivative at the equator. Its ideal normal field tends to
    -Phi_mumu/(2R), which is generally nonzero. A magnetic Bphi jump
    gives distinct one-sided normal E limits, not tangential E jumps.
    """
    xp = get_array_module()
    mu = xp.asarray([-1e-3, -1e-5, -1e-7, 1e-7, 1e-5, 1e-3])
    sine, side = xp.sqrt(1 - mu**2), xp.sign(mu)
    radius, strength, density = 9e6, 1e-5, 2e-18
    m, phi, A, D = 3, 0.37, 11.0, 47.0
    B0 = polarity * strength * xp.stack((2 * mu, sine, xp.zeros_like(mu)))
    normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), B0.shape)
    Z = alfven_impedance_operator(B0, density, normal, boris_speed=boris_speed)
    speed = strength / np.sqrt(MU0 * density)
    if boris_speed is not None:
        speed = 1 / np.sqrt(1 / speed**2 + 1 / boris_speed**2)
    btheta = 5e-9 + 2e-9 * mu
    bphi = -4e-9 + 3e-9 * side
    reference_theta, reference_phi = 2e-9, -1e-9
    g = xp.stack((xp.zeros_like(mu), bphi, -btheta)) / MU0
    gref = xp.broadcast_to(xp.asarray([[0.0], [reference_phi], [-reference_theta]]) / MU0, g.shape)
    Etheta = (
        (-m * mu * sine ** (m - 1) * (A + D * mu**2) + 2 * D * mu * sine ** (m + 1))
        * np.cos(m * phi)
        / radius
    )
    Ephi = m * sine ** (m - 1) * (A + D * mu**2) * np.sin(m * phi) / radius
    Eref = xp.stack((xp.zeros_like(mu), Etheta, Ephi))
    electric = np.asarray(Z(g - gref) + Eref).copy()
    electric[0] = -np.asarray(sine * electric[1] / (2 * mu))
    curvature = (2 * D - m * A) * np.cos(m * phi)
    limit = np.stack(
        (
            -speed * np.asarray(side) * (np.asarray(bphi) - reference_phi)
            - curvature / (2 * radius),
            np.zeros(len(mu)),
            np.full(len(mu), -speed * (5e-9 - reference_theta) + m * A * np.sin(m * phi) / radius),
        )
    )
    error = np.max(abs(electric - limit), axis=0).reshape(2, 3)
    # Two decreasing distances on each physical side, then its limit.
    assert np.all(error[0, 1:] < error[0, :-1] / 50)
    assert np.all(error[1, :-1] < error[1, 1:] / 50)
    np.testing.assert_allclose(electric[[0, 2], 2:4], limit[[0, 2], 2:4], atol=2e-9, rtol=0)
    products = np.asarray(B0) * electric
    np.testing.assert_allclose(
        np.sum(products, axis=0) / np.sum(abs(products), axis=0), 0, atol=4e-16
    )
    omitted_drive = -speed * np.asarray(side) * (np.asarray(bphi) - reference_phi)
    assert np.min(abs(limit[0] - omitted_drive)) > 1e-6


def test_impedance_is_frame_covariant_and_independent_of_field_polarity():
    """Coordinate rotation and magnetic polarity preserve the load."""
    xp = get_array_module()
    rng = np.random.default_rng(375)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    B_ref = 4e-5 * rng.normal(size=(3, 5))
    normal = rng.normal(size=B_ref.shape)
    normal /= np.linalg.norm(normal, axis=0)
    g = rng.normal(size=B_ref.shape)
    load = alfven_impedance_operator(xp.asarray(B_ref), 2e-18, xp.asarray(normal))
    result = np.asarray(load(xp.asarray(g)))
    rotated = alfven_impedance_operator(
        xp.asarray(rotation @ B_ref), 2e-18, xp.asarray(rotation @ normal)
    )
    np.testing.assert_allclose(
        rotated(xp.asarray(rotation @ g)), rotation @ result, rtol=2e-13, atol=2e-14
    )
    for B, n in ((-B_ref, normal), (B_ref, -normal)):
        reversed_load = alfven_impedance_operator(xp.asarray(B), 2e-18, xp.asarray(n))
        np.testing.assert_allclose(reversed_load(xp.asarray(g)), result, rtol=2e-14)


def test_impedance_preserves_batches_adjoint_and_backend_before_and_after_materialization():
    """Pointwise application needs no dense matrix."""
    xp = get_array_module()
    rng = np.random.default_rng(219)
    B_ref = xp.asarray([[1e-5, 2e-5], [-2e-5, 0], [3e-5, 0]])
    load = alfven_impedance_operator(B_ref, 2e-18, xp.asarray([[0, 0], [0, 0], [1, 1]]))
    assert load.input_shape == load.output_shape == (3, 2)
    g = xp.asarray(rng.normal(size=(3, 2, 4, 5)) + 1j * rng.normal(size=(3, 2, 4, 5)))
    dual = xp.asarray(rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape))
    expected = load(g)
    assert type(expected).__module__.split(".")[0] == type(xp.asarray(0)).__module__.split(".")[0]
    np.testing.assert_allclose(
        xp.vdot(dual, expected), xp.vdot(load.adjoint()(dual), g), rtol=2e-14
    )
    np.testing.assert_allclose(load.adjoint()(g), expected, rtol=2e-14)
    if get_backend() == "jax":
        from jax import jit

        np.testing.assert_allclose(jit(load)(g), expected, rtol=2e-14, atol=2e-14)
    matrix = load.to_matrix()
    np.testing.assert_allclose((matrix @ g.reshape(6, -1)).reshape(g.shape), expected, rtol=2e-14)
    np.testing.assert_allclose(load(g), expected, rtol=2e-14)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"B_ref": [0, 0, 1e-5]}, "shape"),
        ({"B_ref": [[0], [0], [0]]}, "nonzero"),
        ({"mass_density": 0}, "positive"),
        ({"mass_density": [[1e-18]]}, "shape"),
        ({"outward_normal": [[0], [0], [2]]}, "unit"),
        ({"boris_speed": 0}, "positive"),
    ],
)
def test_impedance_validates_reference_at_construction(overrides, message):
    """Validate once, not in repeated map application."""
    inputs = dict(B_ref=[[0], [0], [1e-5]], mass_density=1e-18, outward_normal=[[0], [0], [1]])
    with pytest.raises(ValueError, match=message):
        alfven_impedance_operator(**(inputs | overrides))
