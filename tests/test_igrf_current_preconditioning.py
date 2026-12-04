"""Physical work controls for the current Schur inverse."""

import numpy as np
import pytest
from scipy.sparse.linalg import gmres

from tests.test_igrf_boundary_current import sources as sources
from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_current_basis import complete_legacy_trial
from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def schur_inverse(basis_module):
    """Load the current inverse after the experimental path is set."""
    from current_preconditioning import current_schur_inverse

    return current_schur_inverse


@pytest.mark.parametrize("coordinate", ["sine", "angle"])
@pytest.mark.parametrize("hall", [0.0, 0.45])
def test_inverse_matches_independent_axisymmetric_schur(
    schur_inverse, sources, geometry, monkeypatch, coordinate, hall
):
    """Retain both loads, sheets, Hall and exact current balance."""
    from boundary_current import equilibrate_boundary
    from coupled_work import prepare_boundary
    from current_basis import CurrentBasis

    def transmission(field, points, tangent):
        B = field(points)[0]
        b = B / np.linalg.norm(B, axis=-1)[:, None]
        n = points / np.linalg.norm(points, axis=-1)[:, None]
        return 0.6 * np.sum(b * n, axis=-1)

    monkeypatch.setattr(sources, "footprint_transmission_factor", transmission)
    basis = CurrentBasis(
        geometry,
        closed=(4, 2),
        cap=(3, 2),
        log_order=1,
        paired_log=True,
        cap_coordinate=coordinate,
    )
    pieces = [
        prepare_boundary(
            complete_legacy_trial(geometry),
            geometry,
            basis.coordinates(primitive=True),
            dipole,
            upper=upper,
            source_rule=(8, 4, 16, 12, 5),
            scalar_rule=(8, 4, 5),
        )
        for upper in (False, True)
    ]
    boundaries, scalars, _, _ = zip(*pieces, strict=True)
    tensors = []
    for resistance, boundary, scalar in zip((0.7, 2.3), boundaries, scalars, strict=True):
        n = boundary.form.normal
        rotation = np.cross(n[..., None], np.eye(3), axisa=-2, axisb=-2, axisc=-2)
        R = resistance * np.eye(3) + hall * (1 + 0.2 * n[..., 2, None, None]) * rotation
        tensors.append(R)
        scalar.factor(R, rotated=True)
    inverse, scale, conditions = schur_inverse(basis, boundaries, tensors)
    S = np.zeros((basis.count, basis.count))
    coordinates = basis.embedding.toarray()
    for boundary, scalar, R in zip(boundaries, scalars, tensors, strict=True):
        _, electric, _, _, _ = equilibrate_boundary(boundary, scalar, R, coordinates)
        S += basis.embedding.T @ boundary.work(electric)
    scaled = S / scale[:, None] / scale[None]
    # Eliminating free scalar work retains the passive symmetric part;
    # Hall remains in the nonsymmetric operator, not in dissipation.
    assert np.linalg.eigvalsh((scaled + scaled.T) / 2).min() > 0
    rhs = np.random.default_rng(512).normal(size=(basis.count, 3))
    np.testing.assert_allclose(scaled @ (inverse @ rhs), rhs, rtol=3e-7, atol=3e-7)
    assert np.all(np.isfinite(conditions))
    assert np.linalg.norm(S - S.T) > 1e-5 if hall else np.linalg.norm(S - S.T) < 1e-9


@pytest.mark.parametrize("free_intervals", [4, 8])
def test_unequal_potential_space_changes_only_iterative_convergence(
    schur_inverse, sources, geometry, free_intervals
):
    """Retain tied DF currents in the physical work."""
    from boundary_current import equilibrate_boundary
    from coupled_work import prepare_boundary
    from current_basis import CurrentBasis

    basis = CurrentBasis(
        geometry, closed=(4, 2), cap=(3, 2), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    pieces = [
        prepare_boundary(
            complete_legacy_trial(geometry),
            geometry,
            basis.coordinates(primitive=True),
            dipole,
            upper=upper,
            source_rule=(8, 4, 16, 12, 5),
            scalar_rule=(free_intervals, 3, 5),
        )
        for upper in (False, True)
    ]
    boundaries, scalars, tensors, _ = zip(*pieces, strict=True)
    inverse, scale, _ = schur_inverse(basis, boundaries, tensors)
    S = np.zeros((basis.count, basis.count))
    for boundary, scalar, R in zip(boundaries, scalars, tensors, strict=True):
        _, electric, _, _, _ = equilibrate_boundary(boundary, scalar, R, basis.embedding.toarray())
        S += basis.embedding.T @ boundary.work(electric)
    rhs = np.random.default_rng(513).normal(size=basis.count)
    exact = np.linalg.solve(S, rhs)
    A = S / scale[:, None] / scale[None]
    P = inverse @ np.eye(basis.count)
    z, info = gmres(A @ P, rhs / scale, rtol=1e-11, atol=0, restart=60, maxiter=4)
    actual = P @ z / scale
    assert info == 0
    np.testing.assert_allclose(actual, exact, rtol=1e-7, atol=1e-7)
    assert np.linalg.norm((S @ actual - rhs) / scale) / np.linalg.norm(rhs / scale) < 2e-10


def test_unresolved_cf_sources_are_rejected_without_filtering(schur_inverse, sources, geometry):
    """A coarse map aliases a nonzero closed/log/sheet current."""
    from coupled_work import prepare_boundary
    from current_basis import CurrentBasis

    basis = CurrentBasis(
        geometry, closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    h = dict(trial_lower_interface_intervals=1, trial_lower_closed_knots=np.array([0.875]))
    pieces = [
        prepare_boundary(
            h,
            geometry,
            basis.coordinates(primitive=True),
            dipole,
            upper=upper,
            source_rule=(2, 2, 16, 12, 3),
            scalar_rule=(1, 1, 3),
        )
        for upper in (False, True)
    ]
    boundaries, _, tensors, _ = zip(*pieces, strict=True)
    # These are actual weak source maps, not the approximate inverse.
    cf = np.vstack(
        [
            np.split(b.source_rhs(basis.embedding.toarray())[0], 2, axis=-1)[0].reshape(
                -1, basis.count
            )
            for b in boundaries
        ]
    )
    _, singular, modes = np.linalg.svd(cf, full_matrices=False)
    assert singular[-1] < 1e-14 * singular[0]
    amplitude = modes[-1]
    angle = np.linspace(0.1, 1.4, 23)
    smooth, log = basis.source_profiles(amplitude, "closed", angle, 0.6, leg=0)
    assert np.max(np.abs(smooth + log * np.log(np.cos(angle) ** 2))) > 0.01
    with pytest.raises(np.linalg.LinAlgError, match="aliases distinct FAC/sheet modes"):
        schur_inverse(basis, boundaries, tensors)


@pytest.mark.parametrize("zero", [False, True])
def test_work_solve_checks_physical_residual_and_handles_zero_rhs(basis_module, zero):
    """Nonsymmetric work keeps its actual equation and solver budget."""
    from coupled_work import solve_boundary_work
    from scipy.sparse.linalg import LinearOperator

    rng = np.random.default_rng(514)
    matrix = rng.normal(size=(9, 9))
    matrix = matrix - matrix.T + np.diag(np.linspace(0.5, 2.0, 9))
    scale = np.linspace(0.7, 1.7, 9)
    rhs = np.zeros(9) if zero else rng.normal(size=9)
    calls = []

    def inverse(value):
        calls.append(1)
        return value

    value, report = solve_boundary_work(
        matrix,
        LinearOperator(matrix.shape, matvec=inverse, dtype=float),
        scale,
        rhs,
        rtol=1e-12,
        restart=9,
        cycles=2,
    )
    assert report["info"] == 0
    np.testing.assert_allclose(value, np.linalg.solve(matrix, rhs), atol=5e-13)
    if zero:
        assert calls == []
        assert report["iterations"] == 0
    else:
        residual = np.linalg.norm((matrix @ value - rhs) / scale) / np.linalg.norm(rhs / scale)
        assert residual < 1e-12
        np.testing.assert_allclose(report["relative_residual"], residual, atol=5e-16)
