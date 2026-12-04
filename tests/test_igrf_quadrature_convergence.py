"""Physical norms and equatorial limits of the quadrature study."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from kompe.constants import MU0
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M

from tests.test_igrf_current_projection import dipole
from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def audit(monkeypatch):
    """Import the independent study without running its command line."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    return importlib.import_module("quadrature_convergence")


def test_work_norms_are_invariant_under_invertible_coordinate_changes(audit):
    """Rescaling coefficients must not manufacture error reduction."""
    A = np.array([[3.0, 1.0], [-0.4, 2.0]])
    b = np.array([1.0, 0.2])
    coarse = dict(A=A, rhs=b, state=np.linalg.solve(A, b))
    fine = dict(A=A + [[0.01, 0.02], [-0.01, 0.005]], rhs=b + [0.002, -0.003])
    fine["state"] = np.linalg.solve(fine["A"], fine["rhs"])
    original = audit.work_changes(coarse, fine)
    T = np.array([[2.0, 1.0], [-0.2, 3.0]])
    transformed = [
        dict(A=T.T @ d["A"] @ T, rhs=T.T @ d["rhs"], state=np.linalg.solve(T, d["state"]))
        for d in (coarse, fine)
    ]
    actual = audit.work_changes(*transformed)
    for k in original:
        np.testing.assert_allclose(actual[k], original[k], rtol=2e-12, atol=1e-15)
    assert max(audit.work_changes(fine, fine).values()) < 1e-15


def test_patch_quadrature_uncertainty_retains_sign(audit):
    """Opposite signed residuals must not count as agreement."""
    rows = [
        dict(
            region="closed",
            leg=0,
            angle_bounds=[0.1, 0.2],
            longitude=0.7,
            order=q,
            current_defect=d,
            normalized_current_defect=abs(d),
        )
        for q, d in ((12, 0.01), (24, -0.01))
    ]
    result = audit.patch_checks(rows)
    assert result["maximum_normalized_current_defect"] == 0.01
    assert result["maximum_diagnostic_quadrature_change"] == 0.02
    assert result["patches"][0]["signed_defect"] == -0.01


@pytest.mark.parametrize("samples", [32, 33])
def test_current_residue_spectrum_preserves_parseval_power(audit, samples):
    """Separate unresolved harmonics without double-counting Nyquist."""
    study = importlib.import_module("voltage_refinement")
    v = np.arange(samples) * 2 * np.pi / samples
    y = 1 + 2 * np.cos(7 * v) + 3 * np.sin(4 * v) + 0.5 * np.cos(16 * v)
    result = study.residue_spectrum(y, 6)
    np.testing.assert_allclose(result["mean_square"], np.mean(y**2), rtol=1e-14)
    high = 2 * np.cos(7 * v) + 0.5 * np.cos(16 * v)
    np.testing.assert_allclose(result["outside_space_fraction"], np.mean(high**2) / np.mean(y**2))


def test_longitude_subspace_matches_independent_work_assembly(audit, geometry, monkeypatch):
    """A principal submatrix is the same Galerkin problem, not a fit."""
    study = importlib.import_module("voltage_refinement")
    voltage = study.reference.voltage
    space = dict(intervals=1, radial_degree=3, longitude_degree=4)
    rule = voltage.boundary_quadrature(geometry, intervals=1, order=6, longitudes=24)

    def retrace(*args, **kwargs):
        pytest.fail("Prepared boundary geometry must be reused.")

    monkeypatch.setattr(voltage, "boundary_quadrature", retrace)
    A, rhs = voltage.assemble(dipole, geometry, **space, order=6, longitudes=24, quadrature=rule)
    small = dict(space, longitude_degree=2)
    expected, forcing = voltage.assemble(
        dipole, geometry, **small, order=6, longitudes=24, quadrature=rule
    )
    columns = study.longitude_columns(space, 2)
    np.testing.assert_allclose(A[np.ix_(columns, columns)], expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rhs[columns], forcing, atol=1e-18, rtol=1e-12)
    for table in rule.values():
        for full, reduced in zip(
            voltage.potential_traces(table, **space),
            voltage.potential_traces(table, **small),
            strict=True,
        ):
            np.testing.assert_array_equal(full[:, columns], reduced)


def test_joint_quadrature_keeps_both_cap_endpoints_together(audit, geometry):
    """Reuse cap traces without changing either physical measure."""
    study = importlib.import_module("voltage_refinement")
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    calls = []

    def mapping(region, labels):
        calls.append((region["region"], labels.copy()))
        return tube_jacobian(region, labels)

    voltage = study.reference.voltage
    actual = voltage.boundary_quadrature(
        geometry, intervals=2, order=4, longitudes=12, endpoint_map=mapping
    )
    expected = voltage.boundary_quadrature(geometry, intervals=2, order=4, longitudes=12)
    assert [name for name, _ in calls] == ["closed", "cap"]
    labels = calls[1][1].reshape(-1, 2, 3)
    np.testing.assert_array_equal(labels[:, 0, :2], labels[:, 1, :2])
    np.testing.assert_array_equal(labels[:, :, 2], np.broadcast_to([0, 1], labels.shape[:2]))
    for lower in actual:
        for key in expected[lower]:
            np.testing.assert_allclose(
                actual[lower][key], expected[lower][key], rtol=1e-14, atol=0
            )


@pytest.mark.parametrize("radial_degree", [9, 11])
def test_angle_rule_resolves_high_degree_voltage_work(
    audit, geometry, monkeypatch, radial_degree, record_property
):
    """Integrate both physical loads on exact dipole endpoint geometry.

    This checks the whole nonsymmetric work operator, not just its
    action on a smoothly driven solution. The independent 14/18-point
    comparison must resolve every retained direction without a shift.
    """
    study = importlib.import_module("voltage_refinement")
    from tests import test_igrf_field_line_geometry as exact

    monkeypatch.setattr(exact, "TILT", 0.0)
    monkeypatch.setattr(exact, "AXIS", np.array([0.0, 0.0, 1.0]))
    voltage = study.reference.voltage
    systems = []
    for order in (14, 18):
        rule = voltage.boundary_quadrature(
            geometry, intervals=3, order=order, longitudes=16, endpoint_map=exact.exact_dipole_map
        )
        A, rhs = voltage.assemble(
            dipole,
            geometry,
            intervals=3,
            radial_degree=radial_degree,
            longitude_degree=2,
            order=order,
            longitudes=16,
            quadrature=rule,
        )
        systems.append(dict(A=A, rhs=rhs, state=np.linalg.solve(A, rhs)))
    changes = audit.work_changes(*systems)
    record_property("work_changes", json.dumps(changes))
    assert changes["work_normalized_operator_change"] < 1e-6
    assert changes["relative_state_work_norm"] < 1e-10


def test_refinement_driver_reuses_saved_rule_and_records_each_solve(
    audit, geometry, monkeypatch, tmp_path
):
    """Exercise the complete workflow with cheap dipole geometry."""
    study = importlib.import_module("voltage_refinement")
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    geometry_path = tmp_path / "geometry.npz"
    np.savez(geometry_path, fixture=np.array("dipole"))
    baseline = dict(
        options=dict(case="benchmark", geometry_evaluation="traced", geometry=str(geometry_path)),
        geometry_sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
        space=dict(intervals=1, radial_degree=3, longitude_degree=2),
        probes=[
            dict(
                region="closed",
                lower=True,
                leg=0,
                angle=0.4,
                longitude=0.7,
                electric=[0, 0, 0],
                current=[0, 0, 0],
            )
        ],
    )
    reference_path = tmp_path / "reference.json"
    np.savez(reference_path.with_suffix(".npz"), state=np.ones(44))
    baseline["sha256"] = hashlib.sha256(
        reference_path.with_suffix(".npz").read_bytes()
    ).hexdigest()
    reference_path.write_text(json.dumps(baseline))
    monkeypatch.setattr(study.reference, "load_tube_geometry", lambda _: geometry)
    monkeypatch.setattr(study.reference, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(study.reference, "traced_tube_map", lambda _: tube_jacobian)
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    common = [
        "refinement",
        "--reference",
        str(reference_path),
        "--degrees",
        "2",
        "3",
        "--order",
        "6",
        "--longitudes",
        "16",
    ]
    monkeypatch.setattr(sys, "argv", [*common, "--output", str(first)])
    study.main()
    a = json.loads(first.read_text())
    assert a["complete"] and not a["full_model_accepted"]
    assert [(r["longitudes"], r["longitude_degree"]) for r in a["runs"]] == [
        (8, 2),
        (8, 3),
        (16, 2),
        (16, 3),
    ]
    assert len(a["quadrature_comparisons"]) == 2
    assert len(a["spatial_refinements"]) == 1

    def retrace(*args, **kwargs):
        pytest.fail("Saved geometry must be reused, not prepared again.")

    monkeypatch.setattr(study.reference.voltage, "chart_quadrature", retrace)
    monkeypatch.setattr(
        sys,
        "argv",
        [*common, "--output", str(second), "--quadrature", str(tmp_path / "first.quadrature.npz")],
    )
    study.main()
    b = json.loads(second.read_text())
    assert a["runs"] == b["runs"]

    # Voltage degree and driver edits do not change the traced rule.
    # Geometry-source edits must invalidate that rule.
    quadrature_path = tmp_path / "first.quadrature.npz"
    with np.load(quadrature_path) as saved:
        arrays = dict(saved)
    metadata = json.loads(str(arrays["metadata"]))
    metadata["source_hashes"][str(Path(study.__file__))] = "earlier driver"
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(quadrature_path, **arrays)
    third = tmp_path / "third.json"
    command = [*common, "--radial-degree", "5", "--quadrature", str(quadrature_path)]
    monkeypatch.setattr(sys, "argv", [*command, "--output", str(third)])
    study.main()
    c = json.loads(third.read_text())
    assert c["space"]["radial_degree"] == 5
    assert c["runs"][0]["coordinates"] > a["runs"][0]["coordinates"]

    geometry_source = str(Path(study.__file__).with_name("field_line_geometry.py"))
    metadata["source_hashes"][geometry_source] = "changed field-line equations"
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(quadrature_path, **arrays)
    monkeypatch.setattr(sys, "argv", [*command, "--output", str(tmp_path / "invalid.json")])
    with pytest.raises(SystemExit, match="2"):
        study.main()


def test_equatorial_limit_matches_analytic_dipole_potential(audit, monkeypatch):
    """Recover E_n and E_w without dividing by the vanishing B_r."""
    monkeypatch.syspath_prepend(
        str(
            Path(__file__).parents[1] / "docs/validation/igrf_interface_potential_audit_2026-10-14"
        )
    )
    voltage = importlib.import_module("experiments.igrf.steady_voltage")
    a, v = np.meshgrid(np.linspace(0.05, 1.52, 12), np.arange(12) * 2 * np.pi / 12, indexing="ij")
    labels = np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
    table = dict(
        labels=labels, region=np.zeros(a.size, dtype=int), leg=np.zeros(a.size, dtype=int)
    )
    space = dict(intervals=2, longitude_degree=2, radial_degree=3)
    a, v = table["labels"][:, :2].T
    eta = np.where(
        table["region"] == 0,
        INNER / (INNER + (OUTER - INNER) * np.sin(a) ** 2),
        INNER / OUTER * np.cos(a) ** 2,
    )
    Y = voltage.potential_traces(table, **space)[0]
    state = np.linalg.lstsq(Y, eta * np.cos(2 * v), rcond=None)[0]
    result = audit.equatorial_current_residue(dipole, state, space, longitudes=32)
    v = np.array(result["longitude"])
    En, Ew = np.cos(2 * v) / INNER, 2 * np.sin(2 * v) / INNER
    np.testing.assert_allclose(result["electric_normal"], En, atol=2e-10)
    np.testing.assert_allclose(result["electric_across_field"], Ew, atol=2e-10)
    np.testing.assert_allclose(
        result["residue"], En + 0.6 * (1 + 0.1 * np.cos(v)) * Ew, atol=2e-10
    )

    # Independently differentiate Phi=INNER*(x*x-y*y)/r**3.
    # The inverse sheet law must recover the same 1/(h.n) residue
    # from both hemispheres; this does not assert its admissibility.
    for latitude in (-1e-6, 1e-6):
        n = np.column_stack(
            (
                np.cos(latitude) * np.cos(v),
                np.cos(latitude) * np.sin(v),
                np.full_like(v, np.sin(latitude)),
            )
        )
        points = INNER * n
        E = (
            3 * (n[:, 0] ** 2 - n[:, 1] ** 2)[:, None] * n
            - 2 * np.column_stack((n[:, 0], -n[:, 1], np.zeros_like(v)))
        ) / INNER
        B = dipole(points)[0]
        h = B / np.linalg.norm(B, axis=1)[:, None]
        c = np.einsum("pc,pc->p", h, n)
        K = voltage.boundary_current(dipole, points, E[..., None], lower=True)[..., 0]
        SigmaP = 5 * (1 + 0.2 * n[:, 2])
        actual = -c * np.einsum("pc,pc->p", h, K) / (MU0 * REFERENCE_RADIUS_M * SigmaP)
        np.testing.assert_allclose(actual, result["residue"], atol=5e-7)


def test_nonzero_equatorial_residue_violates_closed_fac_continuity(audit):
    """An ideal smooth voltage alone need not conserve mapped current.

    For Phi=INNER*(x*x-y*y)/r**3 in a dipole, the zero-wind inverse
    load has K_lat ~ N0/(2*latitude). Thus alpha_N-alpha_S has leading
    coefficient N0*INNER**2/(2*latitude**3), not a common FAC amplitude.
    Check that coefficient with independent surface differentiation.
    """
    study = importlib.import_module("voltage_refinement")
    v = 0.7

    def currents(latitude, longitude):
        latitude, longitude = np.broadcast_arrays(latitude, longitude)
        n = np.column_stack(
            (
                np.cos(latitude) * np.cos(longitude),
                np.cos(latitude) * np.sin(longitude),
                np.sin(latitude),
            )
        )
        north = np.column_stack(
            (
                -np.sin(latitude) * np.cos(longitude),
                -np.sin(latitude) * np.sin(longitude),
                np.cos(latitude),
            )
        )
        east = np.column_stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)))
        E = (
            3 * (n[:, 0] ** 2 - n[:, 1] ** 2)[:, None] * n
            - 2 * np.column_stack((n[:, 0], -n[:, 1], np.zeros_like(latitude)))
        ) / INNER
        K = study.reference.voltage.boundary_current(dipole, INNER * n, E[..., None], lower=True)[
            ..., 0
        ]
        return np.sum(K * north, axis=-1), np.sum(K * east, axis=-1)

    def alpha(latitude):
        z, w = np.array([-2, -1, 1, 2]), np.array([1, -8, 8, -1])
        dl, dv = abs(latitude) * 1e-3, 1e-4
        lat = latitude + z * dl
        dlat = w @ (np.cos(lat) * currents(lat, v)[0]) / (12 * dl)
        dlon = w @ currents(np.full(4, latitude), v + z * dv)[1] / (12 * dv)
        divergence = (dlat + dlon) / (INNER * np.cos(latitude))
        Br = 2 * np.sin(latitude) / INNER**3
        return -divergence / Br

    N0 = (
        MU0
        * REFERENCE_RADIUS_M
        * 5
        / INNER
        * (np.cos(2 * v) + 0.6 * (1 + 0.1 * np.cos(v)) * 2 * np.sin(2 * v))
    )
    errors = [
        abs((alpha(a) - alpha(-a)) * a**3 / (N0 * INNER**2 / 2) - 1) for a in (0.03, 0.015, 0.0075)
    ]
    assert errors[-1] < 2e-4
    assert errors[1] < errors[0] / 3.9
    assert errors[2] < errors[1] / 3.9


def test_grazing_cap_current_balance_has_a_cubic_voltage_term(audit, monkeypatch, record_property):
    """Derive cap endpoint balance using both physical boundary loads.

    In an aligned dipole let a be upper magnetic latitude. The joint
    current form has A_aa=D/a+O(a), A_vv=H+O(a), and even A_av.
    Phi=cos(m*v)*(1+b*a**3) therefore has leading current defect
    (3*D*b-H*m**2)*cos(m*v). A cubic term can balance it; an even
    polynomial in a cannot, regardless of its degree. This local
    example is not a global solution or a bounded-FAC assumption.
    """
    study = importlib.import_module("voltage_refinement")
    from tests import test_igrf_field_line_geometry as analytic

    monkeypatch.setattr(analytic, "TILT", 0.0)
    monkeypatch.setattr(analytic, "AXIS", np.array([0.0, 0.0, 1.0]))
    voltage = study.reference.voltage

    def work_tensor(angle, longitude, lower):
        angle, longitude = np.broadcast_arrays(angle, longitude)
        labels = np.column_stack((angle, longitude, np.full(len(angle), lower)))
        points, J = analytic.exact_dipole_map(dict(region="cap"), labels)
        points, tangents = points[:, 0], J[:, :2, 0]
        B = dipole(points)[0]
        h = B / np.linalg.norm(B, axis=1)[:, None]
        matrix = np.concatenate((tangents, h[:, None]), axis=1)
        E = np.linalg.solve(matrix, np.broadcast_to(-np.eye(3)[:, :2], (len(angle), 3, 2)))
        K = voltage.boundary_current(dipole, points, E, lower=lower)
        area = np.linalg.norm(np.cross(tangents[:, 0], tangents[:, 1]), axis=-1)
        return np.einsum("pci,pcj,p->pij", E, K, area)

    m, v = 2, 0.7
    small = np.array([1e-5])
    lower = work_tensor(small, v, True)[0]
    upper = work_tensor(small, v, False)[0]
    D, H = small[0] * (lower[0, 0] + upper[0, 0]), upper[1, 1]
    b = H * m**2 / (3 * D)

    def flux(angle, longitude, cubic):
        angle, longitude = np.broadcast_arrays(angle, longitude)
        gradient = np.column_stack(
            (
                3 * cubic * angle**2 * np.cos(m * longitude),
                -m * (1 + cubic * angle**3) * np.sin(m * longitude),
            )
        )
        A = work_tensor(angle, longitude, True) + work_tensor(angle, longitude, False)
        return np.einsum("pij,pj->pi", A, gradient)

    def defect(angle, cubic):
        z, w = np.array([-2, -1, 1, 2]), np.array([1, -8, 8, -1])
        da, dv = angle * 1e-3, 1e-4
        radial = w @ flux(angle + z * da, v, cubic)[:, 0] / (12 * da)
        azimuthal = w @ flux(np.full(4, angle), v + z * dv, cubic)[:, 1] / (12 * dv)
        return (radial + azimuthal) / (H * m**2 * np.cos(m * v))

    angles = (0.004, 0.002, 0.001)
    even = [defect(a, 0) for a in angles]
    corrected = [abs(defect(a, b)) for a in angles]
    record_property("cubic_coefficient", float(b))
    record_property("angles", json.dumps(angles))
    record_property("even_voltage_defects", json.dumps(even))
    record_property("cubic_voltage_defects", json.dumps(corrected))
    np.testing.assert_allclose(even[-1], -1, atol=0.03)
    assert corrected[-1] < 0.03
    assert corrected[1] < corrected[0] / 1.9
    assert corrected[2] < corrected[1] / 1.9
