"""The factored load is the same passive, affine boundary equation."""

import numpy as np
import pytest
from experiments.igrf.boundary_work import rotation_drive_derivatives, upper_work_factor


def test_rotation_drive_divergence_and_curl_equal_cap_edge_integrals():
    """Check signs and radius by Stokes and the surface flux theorem."""
    radius, rate, mu0 = 2.35, 0.16, 0.3
    B = np.array([0.2, -0.7, 1.1])
    phi = 2 * np.pi * np.arange(32) / 32
    dphi = 2 * np.pi / len(phi)
    c, s = np.cos(phi), np.sin(phi)
    x, w = np.polynomial.legendre.leggauss(12)
    mu = mu0 + (1 - mu0) * (1 + x) / 2
    area = np.repeat(radius**2 * dphi * (1 - mu0) * w / 2, len(phi))

    def normals(z):
        z, az = np.broadcast_arrays(np.asarray(z)[:, None], phi)
        horizontal = np.sqrt(1 - z * z)
        return np.stack((horizontal * np.cos(az), horizontal * np.sin(az), z), axis=-1).reshape(
            -1, 3
        )

    n = normals(mu)
    br = n @ B
    div, curl = rotation_drive_derivatives(n, br, B - br[:, None] * n, radius, rate)
    n = normals([mu0])
    h = np.sqrt(1 - mu0**2)
    tangent = np.column_stack((-s, c, 0 * s))
    outward = np.column_stack((mu0 * c, mu0 * s, np.full_like(s, -h)))
    for i, axis in enumerate(np.eye(3)):
        # Evaluate the actual vector -v x B, not the surface formula.
        field = -rate * np.cross(np.cross(axis, n), B)
        ds = radius * h * dphi
        np.testing.assert_allclose(area @ div[:, i], ds * np.sum(outward * field), atol=2e-13)
        np.testing.assert_allclose(area @ curl[:, i], ds * np.sum(tangent * field), atol=2e-13)


@pytest.mark.parametrize("incidence", [0.0, 1e-14, 0.2, -0.7, 1.0, -1.0])
def test_upper_factor_matches_impedance_and_ideal_drive(incidence):
    """Preserve the affine load at all incidence angles."""
    rng = np.random.default_rng(471)
    normal = np.array([[0.0, 0.0, 1.0]])
    direction = np.array([[np.sqrt(1 - incidence**2), 0.0, incidence]])
    current = rng.normal(size=(1, 3, 7))
    current[:, 2] = 0
    drive = np.cross(rng.normal(size=(1, 3)), direction)
    rate, weights = np.array([0.31]), np.array([2.3])
    F, d = upper_work_factor(normal, direction, rate, weights, current, drive)
    t = direction - incidence * normal
    # Independent original impedance, without its square-root identity.
    electric = rate[:, None, None] * (
        current
        - t[..., None] * np.einsum("pc,pck->pk", t, current)[:, None] / (1 + abs(incidence))
    )
    gram = np.einsum("pci,pcj,p->ij", current, electric, weights)
    forcing = np.einsum("pci,pc,p->i", current, drive, weights)
    np.testing.assert_allclose(F.T @ F, gram, rtol=2e-14, atol=5e-16)
    np.testing.assert_allclose(F.T @ d, forcing, rtol=2e-14, atol=5e-16)
    assert np.all(np.isfinite(F)) and np.all(np.isfinite(d))


def test_factored_work_preserves_small_positive_load():
    """Preserve small positive work lost by the normal matrix."""
    # Nearly cancelling current coordinates are legitimate; a formed
    # Gram matrix can lose their small dissipation; F preserves it.
    normal = np.tile([0.0, 0.0, 1.0], (2, 1))
    direction = normal.copy()
    current = np.array(
        [[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 1e-9], [0.0, 0.0], [0.0, 0.0]]]
    )
    F, d = upper_work_factor(normal, direction, np.ones(2), np.ones(2), current, np.zeros((2, 3)))
    state = np.array([1.0, -1.0])
    value = F @ state
    np.testing.assert_allclose(value @ value, 1e-18, rtol=1e-14)
    np.testing.assert_allclose(state @ (F.T @ (value + d)), 1e-18, rtol=1e-14)
    assert state @ (F.T @ F) @ state == 0


def test_upper_factor_is_rotation_invariant():
    """Cartesian orientation cannot change the boundary work."""
    rng = np.random.default_rng(614)
    normal = rng.normal(size=(11, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    direction = rng.normal(size=(11, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    current = rng.normal(size=(11, 3, 5))
    current -= normal[..., None] * np.einsum("pc,pck->pk", normal, current)[:, None]
    drive = np.cross(rng.normal(size=(11, 3)), direction)
    rate, weights = np.exp(rng.normal(size=(2, 11)))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    F, d = upper_work_factor(normal, direction, rate, weights, current, drive)
    G, e = upper_work_factor(
        normal @ rotation,
        direction @ rotation,
        rate,
        weights,
        np.einsum("pck,cd->pdk", current, rotation),
        drive @ rotation,
    )
    np.testing.assert_allclose(G.T @ G, F.T @ F, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(G.T @ e, F.T @ d, rtol=2e-14, atol=2e-14)


def test_upper_factor_matches_declared_physical_load():
    """Match the experiment's impedance, units and imposed drive."""
    from kompe.constants import MU0
    from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
    from scripts.tools.check_igrf_source_solve import boundary_electric

    rng = np.random.default_rng(317)
    points = rng.normal(size=(13, 3))
    normal = points / np.linalg.norm(points, axis=1)[:, None]
    background = rng.normal(size=(13, 3))
    magnitude = np.linalg.norm(background, axis=1)
    magnetic = rng.normal(size=(13, 3, 4))
    current, electric, drive = boundary_electric(lambda _: (background,), points, magnetic)
    weights = np.exp(rng.normal(size=13))
    speed = (
        MAGNETIC_SCALE_T
        * magnitude
        / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
    )
    F, d = upper_work_factor(
        normal,
        background / magnitude[:, None],
        speed / REFERENCE_RADIUS_M,
        weights,
        current,
        drive,
    )
    np.testing.assert_allclose(
        F.T @ F, np.einsum("pci,pcj,p->ij", current, electric, weights), rtol=2e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        F.T @ d, np.einsum("pci,pc,p->i", current, drive, weights), rtol=2e-14, atol=1e-14
    )
