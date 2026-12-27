"""Current, parallel energy and chart checks for uniform pressure."""

import numpy as np
import pytest
from experiments.gap_native.boris_sound import prepare_sound, pressure_admittance
from experiments.gap_native.mage_lateral import GAMMA, acoustic_impedance, sound_modes

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def tubes():
    """Construct two irregular tubes and three work voltages."""
    z = np.linspace(0, 1, 23)[None] ** np.array([[1.2], [0.9]])
    ray = dict(
        z=z,
        B=1.2 + z,
        V=np.array([1.0, 1.8]),
        dlogV=np.array([[0.1, -0.4], [0.7, 1.3]]),
        weight=np.array([0.2, 0.7]),
        flux=np.array([2.0, 3.0]),
        h=np.stack((np.sin(z * 5) + 0.2, z**2 - 0.7), axis=-1),
        G=np.array([[[0.2, 0.5, 0.0], [0.8, 0.1, 0.0]], [[0.9, -1.0, 0.0], [1.1, 0.3, 0.0]]]),
    )
    return ray, 1.5 + 2 * z, 4.3


@pytest.mark.parametrize("s", [0.03 + 0.8j, 0.4, 2.2j])
def test_nodal_force_and_work(tubes, s):
    """Solve for both displacements directly and balance the work."""
    ray, rho, P = tubes
    sound = prepare_sound(ray, rho, P)
    Y = pressure_admittance(ray, sound, s)
    v = np.array([1.0 + 0.5j, -0.4j, 8.0])
    energy = 0
    current = np.zeros_like(v)
    for i, z in enumerate(ray["z"]):
        G = ray["G"][i]
        F = ray["flux"][i]
        V = ray["V"][i]
        h = ray["h"][i]
        dv = ray["dlogV"][i]
        weight = F * ray["weight"][i]
        velocity = np.stack((-G[1], G[0])) / F
        u = velocity @ v
        # Matrix A maps interior shifts to longitudinal metres.
        A = (ray["B"][i] * V)[:, None] * np.eye(len(z))[:, 1:-1]
        D = np.diff(np.eye(len(z)), axis=0)[:, 1:-1]
        S = GAMMA * P * V * D.T @ (D / np.diff(z)[:, None])
        mass = rho[i] * V * np.diff(np.r_[0, (z[:-1] + z[1:]) / 2, 1.0])
        eta = np.linalg.solve(S + s**2 * A.T @ (mass[:, None] * A), -s * A.T @ (mass * (h @ u)))
        speed = h @ u + s * A @ eta
        compression = dv @ u / s
        force = GAMMA * P * V * dv * compression + s * h.T @ (mass * speed)
        current += weight * velocity.T @ force
        energy += weight * (
            GAMMA * P * V * abs(compression) ** 2
            + np.vdot(eta, S @ eta).real
            + mass @ abs(speed) ** 2
        )
    np.testing.assert_allclose(Y @ v, current, rtol=1e-10, atol=1e-11)
    assert np.vdot(v, Y @ v).real == pytest.approx(s.real * energy, rel=1e-10, abs=1e-11)
    np.testing.assert_allclose(Y, Y.T, atol=1e-12)
    np.testing.assert_array_equal(Y[:, 2], 0.0)
    assert np.linalg.eigvalsh(Y.real).min() >= -1e-12


def test_nonorthogonal_relabeling(tubes):
    """Changing both labels must preserve the terminal operator."""
    ray, rho, P = tubes
    # Columns of T are the new coordinate directions in old labels.
    T = np.array([[1.5, 0.3], [-0.4, 0.7]])
    change = np.linalg.det(T)
    other = dict(
        ray,
        h=ray["h"] @ T,
        dlogV=ray["dlogV"] @ T,
        G=T.T @ ray["G"],
        flux=ray["flux"] * change,
        weight=ray["weight"] / change,
    )
    for static in (False, True):
        original = pressure_admittance(
            ray, prepare_sound(ray, rho, P), 0.05 + 1.1j, spring_only=static
        )
        transformed = pressure_admittance(
            other, prepare_sound(other, rho, P), 0.05 + 1.1j, spring_only=static
        )
        np.testing.assert_allclose(transformed, original, atol=1e-12)


def test_ring_limit(tubes):
    """Recover the radial ring spring and scalar acoustic response."""
    ray, rho, P = tubes
    ray["h"][:, :, 1] = 0
    ray["dlogV"][:, 1] = 0
    s = 0.09 + 1.8j
    expected = np.zeros((3, 3), complex)
    for i, V in enumerate(ray["V"]):
        spectrum = sound_modes(ray["z"][i], ray["B"][i], rho[i], ray["h"][i, :, 0], V, P)
        Z = GAMMA * P * V * ray["dlogV"][i, 0] ** 2 / s + acoustic_impedance(s, *spectrum)
        grad = ray["G"][i, 1]
        expected += np.outer(grad, grad) * Z * ray["weight"][i] / ray["flux"][i]
    result = pressure_admittance(ray, prepare_sound(ray, rho, P), s)
    np.testing.assert_allclose(result, expected, atol=1e-13)


def test_isovolume_voltage(tubes):
    """A voltage depending on V alone excites no static spring."""
    ray, rho, P = tubes
    ray["G"][:, :, 1] = ray["dlogV"]
    sound = prepare_sound(ray, rho, P)
    static = pressure_admittance(ray, sound, 1.0, spring_only=True)
    np.testing.assert_allclose(static[:, 1], 0.0, atol=1e-14)
    with pytest.raises(ValueError, match="nonzero"):
        pressure_admittance(ray, sound, 0.0)
    with pytest.raises(ValueError, match="positive"):
        prepare_sound(ray, rho, 0.0)
