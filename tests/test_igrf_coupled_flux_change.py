"""Time integrals and native sources for the ribbon induction check."""

import hashlib

import numpy as np
import pytest
from scipy.special import roots_legendre
from scripts.tools.check_coupled_flux_change import interval_means, mean_boundary_sources

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_interval_mean_preserves_neutral_mode_and_short_decay_interval():
    """x'=k(y-x), y'=0 has an independent exact integral."""
    k = 1.8
    times = np.array([0, 1e-13, 0.37, 8.0])
    initial = np.array([3.7, -1.2])
    ends, means = interval_means(np.array([[-k, k], [0, 0]]), initial, times)
    decay = np.exp(-k * times)
    np.testing.assert_allclose(ends[0], initial[1] + (initial[0] - initial[1]) * decay, atol=1e-14)
    average = decay[:-1] * (-np.expm1(-k * np.diff(times))) / (k * np.diff(times))
    np.testing.assert_allclose(
        means[0], initial[1] + (initial[0] - initial[1]) * average, atol=1e-14
    )
    np.testing.assert_allclose(means[1], initial[1], atol=1e-14)


def test_mean_sources_equal_time_quadrature_of_real_dipole_sources(geometry, tmp_path):
    """Rebuild the two Hodge sources on mean states and rates."""
    from coupled_dynamics import boundary_observations
    from coupled_work import prepare_boundary
    from current_basis import CurrentBasis

    basis = dict(closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle")
    currents = CurrentBasis(geometry, **basis)
    source, scalar = (4, 2, 16, 12, 3), (1, 1, 3)
    breaks = dict(
        trial_lower_interface_intervals=1,
        trial_lower_closed_knots=np.array([0.875]),
        trial_lower_cap_knots=np.array([0.125]),
    )
    preparation = tmp_path / "source.npz"
    np.savez(preparation, **breaks)
    report = dict(
        current_basis=basis,
        options=dict(
            steady=str(preparation),
            lower_source=source,
            upper_source=source,
            lower_scalar=scalar,
            upper_scalar=scalar,
        ),
        provenance={str(preparation): hashlib.sha256(preparation.read_bytes()).hexdigest()},
    )
    boundaries, scalars, tensors, drives = zip(
        *[
            prepare_boundary(
                breaks,
                geometry,
                currents.coordinates(),
                dipole,
                upper=upper,
                source_rule=source,
                scalar_rule=scalar,
            )
            for upper in (False, True)
        ],
        strict=True,
    )
    size = currents.count + sum(np.prod(s.shape) - len(s.fixed) for s in scalars)
    fields = np.random.default_rng(20261117).normal(size=(size, 3))
    t = np.array([0, 0.5, 5.0])
    dt = np.diff(t)
    z, w = roots_legendre(16)
    q = np.r_[0, ((t[1:] + t[:-1])[:, None] / 2 + dt[:, None] * z / 2).ravel()]
    physical, _ = boundary_observations(
        boundaries,
        scalars,
        tensors,
        drives,
        fields @ np.stack((np.exp(-q), np.cos(q), np.ones_like(q))),
        fields @ np.stack((-np.exp(-q), -np.sin(q), np.zeros_like(q))),
        1.2,
    )
    expmean = -np.diff(np.exp(-t)) / dt
    mean = np.vstack((np.r_[1, expmean], np.r_[1, np.diff(np.sin(t)) / dt], np.ones(len(t))))
    rate = np.vstack((np.r_[-1, -expmean], np.r_[0, np.diff(np.cos(t)) / dt], np.zeros(len(t))))
    native, _ = mean_boundary_sources(
        physical, report, fields @ mean, fields @ rate, geometry, dipole, {}
    )
    for key, value in native.items():
        observations = physical[key][..., 1:].reshape(*value.shape[:-1], len(dt), len(w))
        np.testing.assert_allclose(value[..., 1:], observations @ (w / 2), rtol=3e-12, atol=4e-12)
