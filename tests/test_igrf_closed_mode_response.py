"""Mode attribution preserves the coupled Hall equations."""

import runpy
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def attribution(monkeypatch):
    """Load the diagnostic without starting a calculation."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "closed_mode_response.py"))


def test_mode_responses_sum_to_full_coupled_increment(attribution):
    """Retained currents and potentials respond; the drive cancels."""
    rng = np.random.default_rng(981)
    A, hall = rng.normal(size=(2, 19, 19))
    D, f = A.T @ A + np.eye(19) + hall - hall.T, rng.normal(size=19)
    added = np.array([8, 10, 16, 18])
    keep = np.setdiff1d(np.arange(19), added)
    coarse = np.zeros(19)
    coarse[keep] = np.linalg.solve(D[np.ix_(keep, keep)], -f[keep])
    fine = np.linalg.solve(D, -f)
    groups = [(0, 1, np.array([0, 1])), (2, 3, np.array([2, 3]))]
    responses, checks = attribution["coupled_mode_response"](D, coarse, fine, added, groups)
    np.testing.assert_allclose(responses.sum(axis=1), fine - coarse, atol=4e-15)
    np.testing.assert_allclose((D @ responses)[keep], 0, atol=4e-15)
    assert max(checks.values()) < 1e-14
    # An arbitrary linear field operator has the same decomposition.
    field = rng.normal(size=(7, 19))
    np.testing.assert_allclose(
        (field @ responses).sum(axis=-1), field @ (fine - coarse), atol=5e-15
    )


def test_added_closed_test_labels_are_physical_not_column_positions(attribution):
    """Recover Legendre/Fourier labels after arbitrary column order."""
    width = 57
    raw = np.zeros((3 * 8 * width + 2 * width, 4))
    rows = np.array([7 * width + 30, 6 * width + 2, 6 * width, 7 * width + 33])
    raw[rows, np.arange(4)] = [1, -2, 3, 4]
    h = dict(
        current_amplitudes=raw,
        current_degree=7,
        current_longitude_degree=28,
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.eye(3),
    )
    p, m, kind, groups = attribution["closed_mode_groups"](h, np.arange(5, 9))
    np.testing.assert_array_equal(p, [7, 6, 6, 7])
    np.testing.assert_array_equal(m, [15, 1, 0, 17])
    np.testing.assert_array_equal(kind, ["sin", "sin", "constant", "cos"])
    assert [(lo, hi) for lo, hi, _ in groups] == [(0, 0), (1, 1), (13, 15), (16, 28)]
    np.testing.assert_array_equal(np.sort(np.concatenate([g[2] for g in groups])), np.arange(4))
    raw[0, 0] = 1
    with pytest.raises(ValueError, match="independent pure"):
        attribution["closed_mode_groups"](h, np.arange(5, 9))


def test_current_work_tests_voltage_not_rotational_electric_field():
    """Independent spherical Hodge identity, including its sign."""
    from scipy.special import roots_legendre

    mu, w = roots_legendre(12)
    longitude = 2 * np.pi * np.arange(32) / 32
    z, v = np.broadcast_arrays(mu[:, None], longitude)
    n = np.stack((np.sqrt(1 - z * z) * np.cos(v), np.sqrt(1 - z * z) * np.sin(v), z), axis=-1)
    x, y, z = np.moveaxis(n, -1, 0)
    radius = 1.7
    area = np.broadcast_to(radius**2 * w[:, None] * 2 * np.pi / 32, x.shape)

    def gradient(cartesian):
        return (cartesian - n * np.sum(n * cartesian, axis=-1)[..., None]) / radius

    # psi=z+x*z contains l=1 and l=2 harmonics. -Delta psi=jr.
    K = gradient(np.stack((z, 0 * x, 1 + x), axis=-1))
    jr = (2 * z + 6 * x * z) / radius**2
    phi = 2 * z - 0.4 * x * z + y
    E_cf = -gradient(np.stack((-0.4 * z, 1 + 0 * x, 2 - 0.4 * x), axis=-1))
    E_df = np.cross(n, gradient(np.stack((y, x, 0 * x), axis=-1)))
    expected = -np.sum(area * phi * jr)
    for rotation in (0.0, 17.0):
        work = np.sum(area * np.sum(K * (E_cf + rotation * E_df), axis=-1))
        np.testing.assert_allclose(work, expected, atol=4e-14)
    assert abs(expected) > 1
