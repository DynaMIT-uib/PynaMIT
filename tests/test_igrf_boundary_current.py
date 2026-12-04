"""Both cached boundary source maps retain currents, sheets and work."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def sources(monkeypatch):
    """Import the maps and set the analytic dipole field."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    for module in ("circuit_sheet_work", "sheet_source_work"):
        monkeypatch.setattr(importlib.import_module(module), "igrf_snapshot", lambda: dipole)
    return importlib.import_module("boundary_current")


def trial(paired_log=True):
    """Independent current families, including nonzero source means."""
    rng = np.random.default_rng(201)
    regular = rng.normal(size=(70, 4))  # Three P0--3/M0--2 regions and two sheets.
    logs = np.zeros((15, 2))
    logs[:3] = rng.normal(size=(3, 2))
    return dict(
        current_amplitudes=regular,
        current_degree=3,
        current_longitude_degree=2,
        coordinates=regular,
        lifting=rng.normal(size=(50, 4)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=1,
        closed_log_steady_lifting=paired_log,
        steady=np.zeros(6),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_interface_intervals=2,
    )


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("paired_log", [False, True])
def test_cached_boundary_sources_and_work_match_streaming(
    sources, geometry, upper, paired_log, monkeypatch
):
    """Check inversion, signs, line terms and gauge cancellation."""
    from circuit_sheet_work import sheet_current_potentials
    from sheet_source_work import current_work_moments
    from upper_current_poisson import current_potentials
    from upper_source_work import upper_source_work

    h = trial(paired_log)
    coordinates = sources.source_coordinates(h)
    rule, degree = (4, 5, 16, 7), 4
    boundary = (
        sources.upper_current(geometry, coordinates, rule, degree=degree)
        if upper
        else sources.lower_current(h, geometry, coordinates, dipole, rule, degree=degree)
    )
    form = boundary.form
    form.factor()
    amplitudes = np.random.default_rng(202).normal(size=(6, 2))
    current, actual, charge = boundary.current(amplitudes)
    if upper:
        raw = coordinates["regular"] @ amplitudes
        expected, net, _ = current_potentials(geometry, raw, 3, 2, rule, spline_degree=degree)
    else:
        expected, net, _, _ = sheet_current_potentials(
            h, geometry, amplitudes, *rule, degree=degree, qtest=np.zeros(6)
        )
        expected, net = expected[..., 1:], net[1:]
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-11)
    np.testing.assert_allclose(charge.ravel(), net, rtol=3e-13, atol=3e-13)
    # Smooth manufactured E, not a field manufactured from this map.
    n, axis = form.normal, np.array([0.3, -0.2, 0.7])
    electric = np.stack((axis - n * (n @ axis)[..., None], np.cross(n, axis)), axis=-1)
    work = boundary.work(electric)
    np.testing.assert_allclose(
        amplitudes.T @ work,
        np.einsum("qvci,qvcj,qv->ij", current, electric, form.weights),
        rtol=4e-12,
        atol=4e-12,
    )
    rhs = np.concatenate(
        (form.gradient_work(electric), form.gradient_work(electric, rotated=True)), axis=-1
    )
    hodge = form.solve(rhs)
    reference = (
        upper_source_work(
            h, geometry, hodge, rule, degree=degree, potential_work=np.empty((0, 2))
        )[0]
        if upper
        else current_work_moments(h, geometry, hodge, rule, degree=degree)
    )
    np.testing.assert_allclose(work, reference, rtol=4e-12, atol=4e-12)
    shifted = hodge.copy()
    shifted[:, 0] += [0.9, -0.4, 1.3, -2.1]
    np.testing.assert_allclose(
        boundary.sign * boundary.source_adjoint(shifted), work, rtol=4e-12, atol=4e-12
    )
    # Check the transpose before solving, also off the gauge subspace.
    arbitrary = np.random.default_rng(203).normal(size=(*form.shape, 4))
    source_rhs, _ = boundary.source_rhs(amplitudes)
    lhs = np.einsum(
        "nmif,nmig->fg",
        source_rhs.reshape(*form.shape, 2, 2),
        arbitrary.reshape(*form.shape, 2, 2),
    )
    np.testing.assert_allclose(
        lhs, amplitudes.T @ boundary.source_adjoint(arbitrary), rtol=3e-13, atol=3e-13
    )
    # Magnetic continuation needs the tied DF scalar itself, not a
    # statically equilibrated free potential. Its adjoint transposes
    # the same Poisson inverse and all volume/line/mean source terms.
    from experiments.igrf.spectral_energy import source_scalar_operator

    solve, columns = form.solve, []

    def counted(rhs):
        columns.append(rhs.shape[-1])
        return solve(rhs)

    monkeypatch.setattr(form, "solve", counted)
    operator, free = source_scalar_operator(boundary)
    reference = actual[..., 2:].reshape(-1, 2)[free]
    np.testing.assert_allclose(operator(amplitudes), reference, rtol=3e-13, atol=3e-13)
    np.testing.assert_allclose(operator(amplitudes[:, 0]), reference[:, 0], rtol=3e-13, atol=3e-13)
    scalar_work = np.random.default_rng(951).normal(size=reference.shape)
    np.testing.assert_allclose(
        amplitudes.T @ operator.adjoint()(scalar_work),
        reference.T @ scalar_work,
        rtol=3e-12,
        atol=3e-12,
    )
    np.testing.assert_allclose(
        operator.adjoint()(scalar_work[:, 0]),
        operator.adjoint()(scalar_work)[:, 0],
        rtol=3e-13,
        atol=3e-13,
    )
    assert max(columns) == 2  # No unused CF solves alongside DF.


def test_closed_extension_preserves_all_saved_sources_and_endpoint_balance(sources, geometry):
    """Added modes neither change nor freeze cap/sheet coordinates."""
    h = trial()
    old = sources.source_coordinates(h)
    new = sources.source_coordinates(h, closed=(5, 3))
    assert new["old_count"] == 6
    assert new["count"] == 6 + 6 * 7 - 4 * 5
    for key in ("regular", "logarithmic", "lifting"):
        np.testing.assert_array_equal(new[key][:, :6].toarray(), old[key].toarray())
        assert new[key][:, 6:].nnz == 0
    np.testing.assert_array_equal(new["extra"][:, :6].toarray(), 0)
    rule = (4, 6, 16, 8)
    lower = sources.lower_current(h, geometry, new, dipole, rule, degree=4)
    upper = sources.upper_current(geometry, new, rule, degree=4)
    amplitudes = np.zeros((new["count"], 2))
    amplitudes[6:] = np.random.default_rng(204).normal(size=(new["count"] - 6, 2))
    rhs, charge = lower.source_rhs(amplitudes)
    assert np.linalg.norm(rhs) > 0
    np.testing.assert_allclose(charge, 0, atol=3e-14)
    np.testing.assert_array_equal(upper.source_rhs(amplitudes)[0], 0)


def test_both_boundary_scalar_eliminations_match_full_work_system(sources, geometry):
    """Joint FAC/sheet solve equals the full nonsymmetric system."""
    from lower_surface_closure import lower_resistance
    from scipy.linalg import solve
    from scripts.tools.check_igrf_source_solve import boundary_electric
    from steady_check import INNER, OUTER
    from surface_form import SurfaceForm

    h = trial()
    coordinates = sources.source_coordinates(h)
    rule = (3, 4, 16, 7)
    boundaries = (
        sources.lower_current(h, geometry, coordinates, dipole, rule, degree=3),
        sources.upper_current(geometry, coordinates, rule, degree=3),
    )
    count = coordinates["count"]
    D, forcing = np.zeros((count, count)), np.zeros(count)
    uncondensed, responses = [], []
    for upper, boundary in enumerate(boundaries):
        form = boundary.form
        form.factor()
        scalar = SurfaceForm(
            form.patch,
            form.q,
            form.dual,
            form.normal,
            form.weights,
            charts=form.charts,
            intervals=2,
            m=2,
            degree=3,
        )
        points = (OUTER if upper else INNER) * form.normal.reshape(-1, 3)
        if upper:
            n = form.normal.reshape(-1, 3)
            magnetic = np.cross(n[..., None], np.eye(3)[None], axis=1)
            _, tensor, drive = boundary_electric(dipole, points, magnetic)
            tensor, drive = (
                tensor.reshape(*form.weights.shape, 3, 3),
                drive.reshape(*form.weights.shape, 3),
            )
        else:
            tensor = lower_resistance(dipole, points).reshape(*form.weights.shape, 3, 3)
            drive = None
        scalar.factor(tensor, rotated=True)
        free = np.setdiff1d(np.arange(np.prod(scalar.shape)), scalar.fixed)
        J, _, _ = boundary.current(np.eye(count))
        G = scalar.gradient(
            np.eye(np.prod(scalar.shape))[:, free].reshape(*scalar.shape, -1), rotated=True
        )
        # Directly assemble current work, retaining Hall asymmetry.
        all_currents = np.concatenate((J, G), axis=-1)
        dense = np.einsum("qvci,qvcj,qv->ij", all_currents, tensor @ all_currents, form.weights)
        # Dynamics must use this complete operator, not its steady
        # Schur complement. Check both raw Hall work and its transpose
        # against independent physical current-column integration.
        operator, retained = sources.boundary_work_operator(boundary, scalar, tensor)
        np.testing.assert_array_equal(retained, free)
        values = np.random.default_rng(679 + upper).normal(size=(len(dense), 2, 3))
        expected = (dense @ values.reshape(len(dense), -1)).reshape(values.shape)
        expected_adjoint = (dense.T @ values.reshape(len(dense), -1)).reshape(values.shape)
        np.testing.assert_allclose(operator(values), expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            operator.adjoint()(values), expected_adjoint, rtol=2e-12, atol=2e-12
        )
        np.testing.assert_allclose(operator(values[:, 0, 0]), expected[:, 0, 0], atol=2e-12)
        assert operator.materialized_matrix is None
        free_perturbation = np.r_[np.zeros(count), np.ones(len(free))]
        assert np.linalg.norm(operator(free_perturbation)[count:]) > 1e-3
        f = (
            np.zeros(len(dense))
            if drive is None
            else np.einsum("qvci,qvc,qv->i", all_currents, drive, form.weights)
        )
        uncondensed.append((dense, f))
        homogeneous = sources.equilibrate_boundary(boundary, scalar, tensor, np.eye(count))
        driven = sources.equilibrate_boundary(
            boundary, scalar, tensor, np.zeros(count), drive=drive
        )
        D += boundary.work(homogeneous[1])
        forcing += boundary.work(driven[1])[:, 0]
        responses.append((homogeneous, driven))
        for result in (homogeneous, driven):
            residual = scalar.gradient_work(result[1], rotated=True).reshape(
                -1, result[1].shape[-1]
            )
            np.testing.assert_allclose(residual[free], 0, atol=2e-13)
    sizes = [len(block) - count for block, _ in uncondensed]
    full = np.zeros((count + sum(sizes), count + sum(sizes)))
    f = np.zeros(len(full))
    offset = count
    for (block, rhs), size in zip(uncondensed, sizes, strict=True):
        rows = np.r_[np.arange(count), np.arange(offset, offset + size)]
        full[np.ix_(rows, rows)] += block
        f[rows] += rhs
        offset += size
    target = solve(full, -f)
    alpha = solve(D, -forcing)
    np.testing.assert_allclose(alpha, target[:count], rtol=5e-10, atol=2e-12)
    for homogeneous, driven in responses:
        current = homogeneous[0] @ alpha + driven[0][..., 0]
        electric = homogeneous[1] @ alpha + driven[1][..., 0]
        assert np.all(np.isfinite(current)) and np.all(np.isfinite(electric))
    np.testing.assert_allclose(D @ alpha + forcing, 0, atol=2e-20)


@pytest.mark.parametrize("coordinate", ["legacy", "sine", "angle"])
def test_common_ideal_voltage_annihilates_complete_current_work(sources, geometry, coordinate):
    """Distinguish surface curl from full steady endpoint compatibility.

    On a unit dipole, psi=(x*x+y*y)/r**3 and longitude are field-line
    labels. Phi=psi**2*cos(2*longitude)=(x**4-y**4)/r**6 therefore gives
    an analytic curl-free ideal E on both spheres. All transported
    volume, sheet and logarithmic current tests must do zero total
    work. Scaling only the upper Phi preserves its surface curl but
    breaks the cap/sheet endpoint condition.
    """
    from steady_check import INNER, OUTER

    raw = np.zeros((70, 4))  # P0--3/M0--2 in three regions, two sheets.
    raw[[8, 23, 53, 63], np.arange(4)] = 1
    logs = np.zeros((25, 1))
    logs[3] = 1  # Closed log*cos(2*longitude), shared by both legs.
    h = dict(
        current_amplitudes=raw,
        current_degree=3,
        current_longitude_degree=2,
        lifting=np.zeros((50, 4)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=2,
        closed_log_steady_lifting=False,
        trial_lower_interface_intervals=2,
    )
    coordinates = sources.source_coordinates(h)
    if coordinate != "legacy":
        from current_basis import CurrentBasis

        coordinates = CurrentBasis(
            geometry,
            closed=(3, 2),
            cap=(3, 2),
            log_order=2,
            paired_log=True,
            cap_coordinate=coordinate,
        ).coordinates()
    errors = []
    for intervals in (4, 8):
        rule = intervals, 4, 20, 12
        boundaries = (
            sources.lower_current(h, geometry, coordinates, dipole, rule, degree=5),
            sources.upper_current(geometry, coordinates, rule, degree=5),
        )
        work = []
        for radius, boundary in zip((INNER, OUTER), boundaries, strict=True):
            boundary.form.factor()
            points = radius * boundary.form.normal
            x, y, _ = points.transpose(2, 0, 1)
            numerator = x**4 - y**4
            gradient = np.stack((4 * x**3, -4 * y**3, np.zeros_like(x)), axis=-1) / radius**6
            gradient -= 6 * numerator[..., None] * points / radius**8
            electric = -gradient
            B = dipole(points.reshape(-1, 3))[0].reshape(points.shape)
            np.testing.assert_allclose(np.sum(electric * B, axis=-1), 0, atol=3e-15)
            work.append(boundary.work(electric[..., None])[:, 0])
        scale = np.linalg.norm(work[1])
        assert scale > 0.01  # This is not cancellation of two zero loads.
        errors.append(np.linalg.norm(work[0] + work[1]) / scale)
        assert np.linalg.norm(work[0] + 0.75 * work[1]) / scale > 0.24
    assert errors[1] < errors[0] / 8
    assert errors[1] < 2e-7


def test_axisymmetric_hall_elimination_keeps_grazing_resistance(
    sources, geometry, record_property
):
    """Recover the analytic steady load without weakening its equator.

    For axisymmetric K_theta, the free scalar makes E_phi=0, giving
    K_phi=(etaH/etaP)*b_r*K_theta and
    E_theta=(etaP+etaH**2/etaP)*b_r**2*K_theta. In particular, the
    equatorial loss of resistance is physical, not a solver cutoff.
    Record conditioning separately; no singular value is discarded.
    """
    from scipy.linalg import solve_triangular
    from steady_check import INNER
    from surface_form import SurfaceForm

    p = 32
    raw = np.zeros((3 * (p + 1) + 2, p + 1))
    raw[: p + 1] = np.eye(p + 1)
    logs = np.zeros((5, 1))
    logs[0] = 1
    h = dict(
        current_amplitudes=raw,
        current_degree=p,
        current_longitude_degree=0,
        lifting=np.zeros((10, p + 1)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=0,
        closed_log_steady_lifting=False,
        trial_lower_interface_intervals=2,
    )
    coordinates = sources.source_coordinates(h)
    boundary = sources.lower_current(h, geometry, coordinates, dipole, (128, 0, 4, 16), degree=7)
    form = boundary.form
    form.factor()
    b = dipole((INNER * form.normal).reshape(-1, 3))[0].reshape(form.normal.shape)
    b /= np.linalg.norm(b, axis=-1)[..., None]
    etaP, etaH = 1.0, 0.6
    hall = np.cross(np.eye(3)[None, None], b[..., None, :]).swapaxes(-1, -2)
    tensor = etaP * (np.eye(3) - b[..., None] * b[..., None, :]) + etaH * hall
    scalar = SurfaceForm(
        form.patch,
        form.q,
        form.dual,
        form.normal,
        form.weights,
        charts=form.charts,
        intervals=64,
        m=0,
        degree=5,
    )
    scalar.factor(tensor, rotated=True)
    amplitudes = np.eye(coordinates["count"])
    current = boundary.current(amplitudes)[0]
    electric = sources.equilibrate_boundary(boundary, scalar, tensor, amplitudes)[1]
    work = boundary.work(electric)
    resistance = (etaP + etaH**2 / etaP) * np.sum(b * form.normal, axis=-1) ** 2
    expected = np.einsum("qvci,qvcj,qv->ij", current, current, resistance * form.weights)
    assert np.linalg.norm(work - expected) / np.linalg.norm(expected) < 1e-7
    assert np.linalg.eigvalsh((work + work.T) / 2)[0] > 0
    metric = np.einsum("qvci,qvcj,qv->ij", current, current, form.weights)
    for count, name in ((p + 1, "polynomial"), (p + 2, "polynomial_and_log")):
        gram, load = metric[:count, :count], work[:count, :count]
        L = np.linalg.cholesky(gram)
        scaled = solve_triangular(L, load, lower=True)
        scaled = solve_triangular(L, scaled.T, lower=True).T
        record_property(name + "_current_metric_condition", float(np.linalg.cond(gram)))
        record_property(name + "_work_condition", float(np.linalg.cond(load)))
        record_property(name + "_isotropic_scaled_condition", float(np.linalg.cond(scaled)))


def test_contracted_observer_sources_preserve_every_current_family(sources, geometry):
    """Independent raw expansion retains both old and added currents."""
    from coupled_current_checks import contracted_sources
    from scripts.tools.check_igrf_boundary_field import current_flux_density
    from steady_check import INNER

    h = trial()
    coordinates = sources.source_coordinates(h, closed=(5, 3))
    amplitudes = np.random.default_rng(208).normal(size=coordinates["count"])
    compact = contracted_sources(h, amplitudes, (5, 3), coordinates["added"])
    old = h["current_amplitudes"] @ amplitudes[:4]
    new = compact["current_amplitudes"][:, 0]
    a, v = np.array([0.2, 0.7, 1.4]), np.array([0.4, 2.3, 5.0])
    for index, region in enumerate(("closed", "cap", "cap")):
        flux_old = current_flux_density(
            geometry[region]["boundaries"][INNER],
            a,
            v,
            radial_degree=3,
            longitude_degree=2,
            cap_profile="grazing",
        )
        flux_new = current_flux_density(
            geometry[region]["boundaries"][INNER],
            a,
            v,
            radial_degree=5,
            longitude_degree=3,
            cap_profile="grazing",
        )
        expected = flux_old @ old[index * 20 : (index + 1) * 20]
        if index == 0:
            expected += flux_new[:, coordinates["added"]] @ amplitudes[6:]
        np.testing.assert_allclose(
            flux_new @ new[index * 42 : (index + 1) * 42], expected, rtol=3e-14, atol=3e-14
        )
    np.testing.assert_allclose(
        compact["closed_log_amplitudes"][:, 0], h["closed_log_amplitudes"] @ amplitudes[4:6]
    )


@pytest.mark.parametrize("leg", [0, 1])
def test_upper_flux_and_path_mapping_have_independent_dipole_sign(sources, geometry, leg):
    """Analytic constant-alpha g obeys div g=jr on both upper caps."""
    from coupled_current_checks import map_upper, upper_flux
    from patch_grid import patch_grid
    from steady_check import OUTER

    # alpha=1 on both caps is (P0+P1)/(2*sin(angle)).
    raw = np.zeros((14, 1))
    raw[[4, 5, 8, 9]] = 0.5
    h = dict(current_amplitudes=raw, current_degree=3, current_longitude_degree=0)
    bounds, longitudes = (OUTER + 0.1, OUTER + 0.3), (0.4, 0.9)
    table, dl, incidence, _ = patch_grid(
        geometry, leg, bounds, longitudes, (np.empty(0), np.empty(0)), order=20
    )
    upper, tangent = map_upper(geometry, table, dl * incidence[:, 0, None])
    n = upper["points"] / OUTER
    g = -(np.array([0, 0, 1]) - n * n[:, 2, None]) / OUTER**2
    outflow = np.einsum("pc,pc->", g, np.cross(tangent, n))
    expected = upper_flux(h, geometry, leg, bounds, longitudes, order=24)
    np.testing.assert_allclose(outflow, expected, rtol=2e-7, atol=2e-12)
    # With u increasing poleward, B.dS=-du*dv/u**2 on both legs.
    analytic = (longitudes[1] - longitudes[0]) * (1 / bounds[1] - 1 / bounds[0])
    np.testing.assert_allclose(expected, analytic, rtol=2e-7, atol=2e-12)
    # The same label potential has the same signed line integral at
    # both endpoints; use its covariant derivatives, not copied E.
    electric = []
    for tab in (table, upper):
        J = tab["surface_jacobian"]
        gradient = np.stack((np.cos(tab["labels"][:, 0]), np.sin(tab["labels"][:, 1])), axis=-1)
        metric = J @ J.transpose(0, 2, 1)
        electric.append(
            np.einsum("pac,pa->pc", J, np.linalg.solve(metric, gradient[..., None])[..., 0])
        )
    np.testing.assert_allclose(
        np.einsum("pc,pc->p", electric[0], dl * incidence[:, 0, None]),
        np.einsum("pc,pc->p", electric[1], tangent),
        rtol=3e-14,
        atol=3e-14,
    )


@pytest.mark.parametrize("log_m", [0, 2])
def test_logarithmic_inverse_matches_complete_isotropic_current_energy(sources, geometry, log_m):
    """Retain polynomial/log cross terms at each Fourier order."""
    from current_preconditioning import current_preconditioner

    p, m, count = 4, 2, 25
    raw = np.zeros((3 * count + 2 * (2 * m + 1), count))
    raw[:count] = np.eye(count)
    nl = 2 * log_m + 1
    logs = np.zeros((5 * nl, nl))
    logs[:nl] = np.eye(nl)
    h = dict(
        current_amplitudes=raw,
        current_degree=p,
        current_longitude_degree=m,
        lifting=np.zeros((10, count)),
        closed_log_amplitudes=logs,
        closed_log_longitude_degree=log_m,
        closed_log_steady_lifting=False,
        trial_lower_interface_intervals=2,
    )
    coordinates = sources.source_coordinates(h, closed=(p, m))
    boundary = sources.lower_current(h, geometry, coordinates, dipole, (8, 3, 12, 12), degree=5)
    form = boundary.form
    form.factor()
    P = np.zeros((len(form.q), p + 1))
    measure, logarithmic = np.zeros_like(form.weights), np.zeros_like(form.weights)
    for part, rows, values, _, W, C, _ in boundary.volume:
        if part == 0 and C is coordinates["extra"]:
            P[rows], measure[rows] = values[..., 0], W
        elif part == 0 and C is coordinates["logarithmic"]:
            logarithmic[rows] = W
    resistance = 2.3
    inverse, _ = current_preconditioner(
        form, P, measure, m, resistance, logarithmic=(logarithmic, log_m)
    )
    current = boundary.current(np.eye(count + nl))[0]
    gram = resistance * np.einsum("qvci,qvcj,qv->ij", current, current, form.weights)
    np.testing.assert_allclose(inverse @ gram, np.eye(count + nl), atol=2e-8, rtol=2e-8)
    # The appended logarithm is not treated as an independent scalar
    # diagonal: the cross-block changes the polynomial amplitudes.
    response = inverse @ np.eye(count + nl)[:, count]
    assert np.linalg.norm(response[:count]) > 1


def test_overlapping_closed_embedding_preserves_physical_coordinates(sources):
    """Old and new coordinates express the same closed sources."""
    from current_preconditioning import closed_current_embedding

    h = trial()
    h["current_amplitudes"] = np.eye(70)[:, 1:] * np.linspace(0.5, 1.5, 69)
    h["coordinates"] = h["current_amplitudes"]
    h["lifting"] = np.zeros((50, 69))
    h["closed_log_amplitudes"] = np.zeros((15, 3))
    h["closed_log_amplitudes"][:3] = np.diag([0.7, 1.2, 1.8])[:, ::-1]
    coordinates = sources.source_coordinates(h, closed=(5, 3))
    R = closed_current_embedding(coordinates)
    raw = coordinates["regular"] @ R
    actual = np.zeros((42, 45))
    old_indices = np.arange(42).reshape(6, 7)[:4, :5].ravel()
    actual[old_indices] = raw[:20].toarray()
    actual += (coordinates["extra"] @ R).toarray()
    expected = np.eye(42, 45)
    expected[0, 0] = 0  # Its mixed original coordinate is not split.
    np.testing.assert_allclose(actual, expected, rtol=2e-16, atol=2e-16)
    np.testing.assert_array_equal(raw[20:].toarray(), 0)
    np.testing.assert_array_equal((coordinates["lifting"] @ R).toarray(), 0)
    np.testing.assert_allclose(
        (coordinates["logarithmic"] @ R).toarray(), np.column_stack((np.zeros((3, 42)), np.eye(3)))
    )


def test_overlap_resolves_strong_old_new_closed_coupling(sources, monkeypatch):
    """The full closed inverse controls the old/new coupling."""
    import current_preconditioning as preconditioning
    from scipy.linalg import block_diag, inv
    from scipy.sparse import csc_array
    from scipy.sparse.linalg import aslinearoperator, gmres

    # Three old closed coordinates, one other current, two new closed.
    selection = [0, 1, 2, 4, 5]
    R = np.eye(6)[:, selection]
    monkeypatch.setattr(preconditioning, "closed_current_embedding", lambda _: csc_array(R))
    F = np.ones((5, 5)) + 1e-4 * np.eye(5)
    A = R @ F @ R.T
    A[3, 3] = 2
    scale = np.linspace(0.3, 1.7, 6)
    scaled = A / scale[:, None] / scale
    parent = inv(block_diag(np.eye(2), scaled[:4, :4]))
    M = preconditioning.overlapping_inverse(
        lambda rhs: parent @ rhs, 6, dict(old_count=4), scale, aslinearoperator(inv(F))
    )
    dense = np.column_stack([M @ column for column in np.eye(6)])
    eigenvalues = np.linalg.eigvals(dense @ scaled)
    assert np.max(abs(eigenvalues.imag)) < 2e-10
    assert eigenvalues.real.min() >= 1 - 2e-10
    assert eigenvalues.real.max() <= 2 + 2e-10
    target = np.arange(6.0)
    # Use the same right-preconditioned correction as the coupled
    # driver: stopping tolerance is relative to the original forcing.
    seed = np.linspace(0.2, -0.3, 6)
    forcing = scaled @ target
    correction, info = gmres(
        aslinearoperator(scaled) @ M,
        forcing - scaled @ seed,
        atol=1e-11 * np.linalg.norm(forcing),
        rtol=0,
        restart=6,
        maxiter=2,
    )
    actual = seed + M @ correction
    assert info == 0
    assert np.linalg.norm(scaled @ actual - forcing) <= 1e-11 * np.linalg.norm(forcing)
    np.testing.assert_allclose(actual, target, rtol=2e-8, atol=2e-8)
