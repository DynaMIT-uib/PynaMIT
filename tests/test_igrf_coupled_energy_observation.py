"""Physical traces and mixed terms in complete trajectory energy."""

import numpy as np
import pytest
from scipy.linalg import eigh
from scipy.special import roots_legendre

from tests.test_igrf_coupled_observations import trajectory as trajectory
from tests.test_igrf_current_basis import basis_module as basis_module
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("upper", [False, True])
def test_total_trace_refines_distinct_spaces_without_refitting(trajectory, geometry, upper):
    """Check independent physical values with different input spaces."""
    from fractional_igrf_check import sphere_form
    from scripts.tools import observe_coupled_energy as energy
    from scripts.tools import observe_coupled_fields as fields

    saved, options = trajectory
    name = "upper" if upper else "lower"
    charts = 2 if upper else 4
    k, m, p = 1, 1, 3
    nodes = charts * (len(energy.splines(k, p).c) - 1) + 1
    rng = np.random.default_rng(669)
    for suffix in ("_scalar", "_scalar_rate"):
        saved[name + suffix] = rng.normal(size=(nodes, 2 * m + 1, 2))
    options[name + "_scalar"] = [k, m, p]
    auxiliary = sphere_form(
        geometry, upper=upper, intervals=4, m=4, degree=3, order=8, longitudes=20
    )
    total = energy.total_scalar_trace(saved, options, auxiliary, upper=upper)
    coordinate = fields.upper_meridian if upper else fields.meridian
    for table, _ in fields.boundary_quadrature(
        options, geometry, upper=upper, order=5, longitudes=20
    ):
        expected = fields.boundary_fields(saved, options, table, upper=upper)[2]
        values = fields.hodge_fields(
            np.concatenate((np.zeros_like(total), total), axis=-1),
            table,
            4,
            4,
            degree=3,
            charts=auxiliary.charts,
            coordinate=coordinate,
            radius=energy.OUTER if upper else energy.INNER,
        )[0][:, 4:]
        np.testing.assert_allclose(values, expected, rtol=5e-13, atol=5e-13)

    auxiliary = sphere_form(
        geometry, upper=upper, intervals=4, m=1, degree=3, order=8, longitudes=20
    )
    with pytest.raises(ValueError, match="retain every"):
        energy.total_scalar_trace(saved, options, auxiliary, upper=upper)


@pytest.mark.parametrize("upper", [False, True])
def test_observed_scalar_energy_matches_independent_spectral_function(trajectory, geometry, upper):
    """Keep constants and compare with a dense Laplacian spectrum."""
    from fractional_igrf_check import sphere_form
    from scripts.tools import observe_coupled_energy as energy
    from surface_resolvent import sphere_operators

    saved, options = trajectory
    name = "upper" if upper else "lower"
    # Physical scalars are single valued at both poles. Preserve a
    # nonzero constant: it is not a Dirichlet condition for the energy.
    for suffix in ("_source", "_scalar", "_scalar_rate"):
        saved[name + suffix][[0, -1], 1:] = 0
    rule = dict(intervals=4, m=3, order=10, longitudes=20, resolvent_order=256, rtol=2e-12)
    actual, report = energy.scalar_energy(saved, options, geometry, rule, upper=upper)
    radius = energy.OUTER if upper else energy.INNER
    form = sphere_form(
        geometry,
        upper=upper,
        degree=3,
        **{key: rule[key] for key in ("intervals", "m", "order", "longitudes")},
    )
    trace = energy.total_scalar_trace(saved, options, form, upper=upper)
    K, M, _, free, _ = sphere_operators(form, radius)
    coefficients = trace.reshape(-1, 4)[free]
    mass, stiffness = M @ np.eye(len(free)), K @ np.eye(len(free))
    constant = np.zeros(form.shape)
    constant[:, 0] = 1
    constant = constant.ravel()[free]
    mean = mass @ constant
    Q = np.eye(len(free))[:, 1:] - constant[:, None] * (mean[1:] / (mean @ constant))
    eigenvalues, vectors = eigh(Q.T @ stiffness @ Q, Q.T @ mass @ Q)
    assert eigenvalues.min() > 0
    modes = vectors.T @ Q.T @ mass @ coefficients
    root = np.sqrt(1 + 4 * eigenvalues)
    symbol = radius * (2 * eigenvalues / (1 + root) if upper else eigenvalues / root)
    expected = modes.T @ (symbol[:, None] * modes)
    np.testing.assert_allclose(actual, expected, rtol=3e-9, atol=3e-9)
    assert report["raw_reciprocity_absolute"] < 3e-9
    assert max(row["residual"] for row in report["solves"]) < 3e-10
    bounds = np.asarray(report["omitted_resolvent_tail_pairing_bound"])
    assert np.all(bounds >= 0)
    np.testing.assert_allclose(bounds**2, np.outer(np.diag(bounds), np.diag(bounds)), atol=1e-30)


def test_streamed_toroidal_energy_preserves_mixed_physical_fields(basis_module, geometry):
    """Compare the complete volume and sheet integrals analytically."""
    from current_basis import CapPolynomials
    from scripts.tools import observe_coupled_energy as energy

    # Independent analytic alpha=1 and separating-sheet fields. Use
    # dependent mixed columns as a time history may be rank deficient.
    cap = CapPolynomials(2, 0, coordinate="angle")
    regular = np.zeros((11, 2))
    regular[0, 0] = 1
    regular[[4, 7], 0] = np.sqrt(cap.recurrences[0][2])
    regular[-2:, 1] = 1
    coordinates = dict(degree=2, m=0, regular=regular, logarithmic=np.zeros((1, 2)), cap_basis=cap)
    amplitudes = np.array([[1, 0, 2, 1], [0, 1, -1, 0]])
    c = np.sqrt(1 - energy.INNER / energy.OUTER)
    a, R = energy.INNER, energy.OUTER
    analytic = np.array(
        [
            [8 * np.pi / 3 * (1 / a - 1 / R), 8 * np.pi / R**2 * (np.arctanh(c) - c)],
            [
                8 * np.pi / R**2 * (np.arctanh(c) - c),
                4 * np.pi / R**3 * (c - a / R * np.arctanh(c)),
            ],
        ]
    )
    rule = dict(radial_order=12, intervals=16, m=0, longitudes=8, order=12, degree=7, rtol=1e-12)
    observed, report = energy.toroidal_energy(geometry, coordinates, amplitudes, rule)
    expected = amplitudes.T @ analytic @ amplitudes
    np.testing.assert_allclose(observed, expected, rtol=2e-8, atol=2e-10)
    np.testing.assert_allclose(observed, report["source_work"], rtol=2e-11, atol=2e-12)
    np.testing.assert_array_equal(observed[:, 0], observed[:, 3])
    assert max(np.max(np.abs(row["net_current"])) for row in report["shells"]) < 2e-12


@pytest.mark.parametrize("upper", [False, True])
def test_constant_and_zero_traces_have_no_magnetic_energy(trajectory, geometry, upper):
    """Keep the gauge nullspace without negative norm clamps."""
    from scripts.tools import observe_coupled_energy as energy

    saved, options = trajectory
    name = "upper" if upper else "lower"
    for suffix in ("_source", "_scalar", "_scalar_rate"):
        saved[name + suffix].fill(0)
    saved[name + "_source"][:, 0, 1, 0, 0] = 3
    saved[name + "_source"][:, 0, 1, 1, 0] = -2
    rule = dict(intervals=4, m=3, order=10, longitudes=20, resolvent_order=256, rtol=2e-12)
    observed, report = energy.scalar_energy(saved, options, geometry, rule, upper=upper)
    np.testing.assert_allclose(observed, 0, atol=4e-12)
    bounds = np.asarray(report["omitted_resolvent_tail_pairing_bound"])
    assert np.all(np.isfinite(bounds))
    assert np.all(bounds >= 0)
    np.testing.assert_array_equal(bounds[[1, 3]], 0)


def test_retained_sectors_do_not_remove_upper_current_cross_terms(basis_module):
    """Integrate the pure scalar and toroidal fields independently."""
    from experiments.igrf.spectral_energy import potential_modes
    from kompe import SHBasis
    from scripts.tools import observe_coupled_energy as energy
    from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients

    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(5321)
    coefficients = rng.normal(size=(3, 3, len(ell), 4))
    traces = rng.normal(size=(2, 3, len(ell), 4))
    observed = dict(degrees=ell, coefficients=coefficients, traces=traces)
    actual = energy.retained_self_energy(observed, radial_order=48)
    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=coefficients
    )
    # Lower self is the free-space decaying field's entire energy;
    # upper self is the regular field inside R. Their remaining mutual
    # and boundary-reflection terms belong to the retained mixed form.
    chi, U = traces[:, 0]
    zero = np.zeros_like(chi)
    decaying_upper = (ell / (2 * ell + 1) * (energy.INNER / energy.OUTER) ** (ell + 1))[
        :, None
    ] * chi
    norm, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)
    expected = np.zeros_like(actual)
    for i, (lower, upper) in enumerate(((chi, decaying_upper), (zero, U))):
        inner = potential_modes(ell, energy.INNER, lower, upper)[0]
        expected[i] = inner.T @ ((energy.INNER**3 * norm / ell)[:, None] * inner)
    z, w = roots_legendre(48)
    t = np.sqrt(energy.OUTER - energy.INNER) * (z + 1) / 2
    for radius, weight in zip(
        energy.OUTER - t**2, np.sqrt(energy.OUTER - energy.INNER) * t * w, strict=True
    ):
        metric = weight * radius**2 * norm * np.stack((np.ones_like(N), N, N))
        for i, (lower, upper) in enumerate(((chi, decaying_upper), (zero, U))):
            field = potential_modes(ell, radius, lower, upper)
            expected[i] += np.einsum("cki,ckj,ck->ij", field, field, metric)
        toroidal = magnetic_field_coefficients(currents, [radius], quadrature_order=32)[0, 2]
        expected[2] += toroidal.T @ (metric[2, :, None] * toroidal)
    # Green's identity for the decaying field outside R. This is only
    # a self-term bookkeeping identity, not exterior model storage.
    expected[0] += decaying_upper.T @ ((energy.OUTER * norm * (ell + 1))[:, None] * decaying_upper)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("degree", [1, 4, 12, 32])
def test_potential_mutual_tail_has_exponential_energy_bound(basis_module, degree):
    """Bound mutual/reflection tails after completing both self terms.

    This does not bound a current-associated field or a local flux.
    Integrate the full mixed potential field independently in radius,
    including the regular lower ball; test both signs of its cross work.
    """
    from experiments.igrf.spectral_energy import potential_modes
    from scripts.tools.check_igrf_currents import INNER, OUTER

    ell = np.array([degree])
    chi, upper = np.array([[0.7, 0, -1.3]]), np.array([[0, 0.4, 0.2]])
    norm = 4 * np.pi / (2 * degree + 1)
    N, rho = degree * (degree + 1), INNER / OUTER
    lower_normal = potential_modes(ell, INNER, chi, upper)[0, 0]
    observed = INNER**3 * norm / degree * np.outer(lower_normal, lower_normal)
    z, w = roots_legendre(96)
    radii = (INNER + OUTER + (OUTER - INNER) * z) / 2
    for radius, weight in zip(radii, (OUTER - INNER) * w / 2, strict=True):
        field = potential_modes(ell, radius, chi, upper)[:, 0]
        observed += weight * radius**2 * norm * (field.T @ (np.array([1, N, N])[:, None] * field))

    lower_self = INNER * norm * N / (2 * degree + 1) * (chi.T @ chi)
    upper_self = OUTER * norm * degree * (upper.T @ upper)
    reflection = (
        INNER * norm * degree**2 / (2 * degree + 1) * rho ** (2 * degree + 1) * (chi.T @ chi)
    )
    mutual = -INNER * norm * degree * rho**degree * (chi.T @ upper + upper.T @ chi)
    np.testing.assert_allclose(
        observed, lower_self + upper_self + reflection + mutual, rtol=2e-12, atol=2e-12
    )

    # For all l > L, the normalized mutual/reflection operator norm
    # is at most sqrt(2)*rho**(L+3/2) + rho**(2*L+3). Cauchy-Schwarz
    # then bounds mixed values/rates, not just positive self energies.
    cutoff = degree - 1
    factor = np.sqrt(2) * rho ** (cutoff + 1.5) + rho ** (2 * cutoff + 3)
    self_norm = np.diag(lower_self + upper_self)
    bound = factor * np.sqrt(self_norm[:, None] * self_norm)
    roundoff = 100 * np.finfo(float).eps * np.max(self_norm)
    assert np.all(np.abs(observed - lower_self - upper_self) <= bound + roundoff)


def test_energy_workflow_preserves_all_pairings_and_checks_trajectory(
    trajectory, geometry, basis_module, tmp_path, monkeypatch
):
    """Expose reciprocal defects and reject unrelated histories."""
    import hashlib
    import json
    import sys

    from scripts.tools import observe_coupled_energy as energy

    saved, options = trajectory
    current_options = dict(
        closed=(2, 1), cap=(2, 1), log_order=1, paired_log=True, cap_coordinate="angle"
    )
    basis = basis_module.CurrentBasis(geometry, **current_options)
    saved.update(
        amplitudes=np.zeros((basis.count, 2)),
        amplitude_rates=np.zeros((basis.count, 2)),
        energy_rate=np.zeros(2),
    )
    gp = tmp_path / "geometry.npz"
    np.savez(gp, placeholder="same physical geometry")
    trajectory_path = tmp_path / "trajectory.npz"
    np.savez(trajectory_path, **saved)
    report = dict(
        sha256=hashlib.sha256(trajectory_path.read_bytes()).hexdigest(),
        geometry=str(gp),
        current_basis=current_options,
        options=options,
        units=dict(time="s", mass="integral |b|^2"),
        provenance={str(gp): hashlib.sha256(gp.read_bytes()).hexdigest()},
    )
    trajectory_path.with_suffix(".json").write_text(json.dumps(report))
    rng = np.random.default_rng(617)
    finite, retained, completed = (
        rng.normal(size=shape) for shape in ((4, 4), (3, 4, 4), (3, 4, 4))
    )
    power = rng.normal(size=(2, 2, 2))
    magnetic_path = tmp_path / "magnetic.npz"
    np.savez(magnetic_path, times=saved["times"])
    magnetic = dict(
        sha256=hashlib.sha256(magnetic_path.read_bytes()).hexdigest(),
        trajectory_sha256=report["sha256"],
        options=dict(energy_order=8),
        finite_band_energy=dict(direct=finite.tolist()),
        checks=dict(independent_boundary_power_by_order=power.tolist()),
    )
    magnetic_path.with_suffix(".json").write_text(json.dumps(magnetic))
    controls_path, output = tmp_path / "controls.json", tmp_path / "energy.json"
    controls_path.write_text(json.dumps(dict(lower={}, upper={}, toroidal={})))
    monkeypatch.setattr(energy, "load_tube_geometry", lambda _: geometry)
    monkeypatch.setattr(energy, "retained_self_energy", lambda *a, **k: retained)
    monkeypatch.setattr(energy, "scalar_energy", lambda *a, upper: (completed[int(upper)], {}))
    monkeypatch.setattr(energy, "toroidal_energy", lambda *a: (completed[2], {}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "observe_energy",
            "--trajectory",
            str(trajectory_path),
            "--magnetic",
            str(magnetic_path),
            "--controls",
            str(controls_path),
            "--output",
            str(output),
        ],
    )
    energy.main()
    result = json.loads(output.read_text())
    total = finite - retained.sum(axis=0) + completed.sum(axis=0)
    forward, reverse = np.diag(total[:2, 2:]), np.diag(total[2:, :2])
    np.testing.assert_array_equal(result["complete_energy_gram"], total)
    np.testing.assert_allclose(result["quadratic_energy_rate"], (forward + reverse) / 2)
    np.testing.assert_allclose(result["reciprocity_rate_difference"], forward - reverse)
    np.testing.assert_allclose(
        result["physical_energy_balance"], (forward + reverse) / 2 + power[-1].sum(axis=0)
    )
    assert result["raw_reciprocity_absolute"] > 1
    assert not result["full_model_accepted"]
    assert result["trajectory_sha256"] == report["sha256"]

    # Preserve the valid result while rejecting an unrelated history.
    magnetic["trajectory_sha256"] = "different trajectory"
    magnetic_path.with_suffix(".json").write_text(json.dumps(magnetic))
    monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(tmp_path / "wrong.json")])
    with pytest.raises(ValueError, match="SAME trajectory"):
        energy.main()
