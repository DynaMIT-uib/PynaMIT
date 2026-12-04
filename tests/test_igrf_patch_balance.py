"""Independent patch orientation, shared edges and dynamic Faraday."""

import runpy
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def patches(monkeypatch):
    """Use exact dipole endpoints, not interpolated IGRF geometry."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "patch_grid.py"))
    a, R = functions["INNER"], functions["OUTER"]

    def geometry(name, labels):
        name = name["region"] if isinstance(name, dict) else name
        angle, longitude = labels[:, :2].T
        s, c = np.sin(angle), np.cos(angle)
        u, du = (
            (a + (R - a) * s**2, 2 * (R - a) * s * c)
            if name == "closed"
            else (R / c**2, 2 * R * s / c**3)
        )
        rho, z = a * np.sqrt(a / u), a * np.sqrt(1 - a / u)
        rho_u, z_u = -rho / (2 * u), a**2 / (2 * u**2 * np.sqrt(1 - a / u))
        cv, sv = np.cos(longitude), np.sin(longitude)
        x, J = np.empty((len(u), 2, 3)), np.zeros((len(u), 3, 2, 3))
        for leg, sign in enumerate((1, -1)):
            x[:, leg] = np.column_stack((rho * cv, rho * sv, sign * z))
            J[:, 0, leg] = np.column_stack((rho_u * cv, rho_u * sv, sign * z_u)) * du[:, None]
            J[:, 1, leg] = np.column_stack((-rho * sv, rho * cv, np.zeros_like(rho)))
        return x, J

    monkeypatch.setitem(functions["surface_coordinates"].__globals__, "tube_jacobian", geometry)
    return functions


@pytest.mark.parametrize("leg", [0, 1])
def test_shared_patches_match_exact_gradient_and_stokes(patches, leg):
    """Check analytic identities on one-sided and crossing loops."""
    a, R = patches["INNER"], patches["OUTER"]
    edges, v = R + np.array([-0.075, -0.0125, 0.025, 0.075]), (2.6, 2.8)
    knots = (np.array([0.9, 0.99]), np.array([0.05, 0.15]))
    table, dl, incidence, ranges = patches["patch_grid"](
        {"closed": "closed", "cap": "cap"}, leg, edges, v, knots, order=16
    )
    x, y, z = table["points"].T
    gradient = np.column_stack((2 * x, z, y))
    np.testing.assert_allclose(np.einsum("pc,pc,pi->i", gradient, dl, incidence), 0, atol=2e-14)
    electric = np.column_stack((-y / 2, x / 2, np.zeros_like(x)))
    actual = np.einsum("pc,pc,pi->i", electric, dl, incidence)
    exact = a**3 / 2 * (1 / edges[ranges[:, 1]] - 1 / edges[ranges[:, 0]]) * (v[1] - v[0])
    np.testing.assert_allclose(actual, exact, rtol=1e-12, atol=2e-14)
    columns = {tuple(pair): i for i, pair in enumerate(ranges)}
    np.testing.assert_array_equal(
        incidence[:, columns[0, 3]], sum(incidence[:, columns[i, i + 1]] for i in range(3))
    )


@pytest.mark.parametrize("leg", [0, 1])
def test_dynamic_patch_faraday_uses_independent_flux_rate(patches, leg):
    """b=-sin(t) zhat, E=cos(t) (-y,x,0)/2, not a fitted rate."""
    from dynamic_patch_checks import faraday_balance

    R = patches["OUTER"]
    edges, v = R + np.array([-0.075, -0.0125, 0.025, 0.075]), (0.6, 0.8)
    knots = (np.array([0.9, 0.99]), np.array([0.05, 0.15]))
    geometry = {"closed": "closed", "cap": "cap"}
    table, dl, incidence, ranges = patches["patch_grid"](geometry, leg, edges, v, knots, order=16)
    x, y, _ = table["points"].T
    time = 0.73
    electric = np.cos(time) * np.column_stack((-y / 2, x / 2, np.zeros_like(x)))
    circulation = np.einsum("pc,pc,pi->i", electric, dl, incidence)
    for k, (i, j) in enumerate(ranges):
        _, area = patches["patch_area"](geometry, leg, edges[[i, j]], v, knots, order=11)
        flux_rate = -np.cos(time) * area[:, 2].sum()
        assert abs(circulation[k]) > 1e-4
        assert circulation[k] + flux_rate == pytest.approx(0, abs=2e-14)
        selected = incidence[:, k] != 0
        tangent = dl[selected] * incidence[selected, k, None]
        result = faraday_balance(
            table["points"][selected],
            tangent,
            electric[selected, :, None] * np.array([1.0, 2.0]),
            flux_rate * np.array([1.0, 2.0]),
        )
        np.testing.assert_allclose(result["normalized_faraday_defect"], 0, atol=2e-12)
        wrong = faraday_balance(
            table["points"][selected], tangent, electric[selected, :, None], np.array([-flux_rate])
        )
        assert abs(wrong["normalized_faraday_defect"][0]) > 0.01


def test_patch_edges_must_not_run_along_the_singular_interface(patches):
    """A crossing is supported; evaluating the singular trace is not."""
    R = patches["OUTER"]
    with pytest.raises(ValueError, match="off the interface"):
        patches["patch_grid"]({}, 0, [R - 0.1, R], (0, 0.1), ([], []), order=12)


def test_faraday_reports_net_induction_scale_not_only_large_gradient_field(patches):
    """A conservative field must not hide an 11% net induction error."""
    from dynamic_patch_checks import faraday_balance

    radius = patches["INNER"]
    theta = 2 * np.pi * np.arange(64) / 64
    x, y = radius * np.cos(theta), radius * np.sin(theta)
    points = np.column_stack((x, y, np.zeros_like(x)))
    rotation = np.column_stack((-y, x, np.zeros_like(x)))
    tangent = rotation * (2 * np.pi / len(theta))
    electric = (rotation + [1000.0, 0, 0])[..., None] * [1, 0]
    flux = -1.1 * 2 * np.pi * radius**2 * np.array([1, 0])
    result = faraday_balance(points, tangent, electric, flux)
    assert abs(result["normalized_faraday_defect"][0]) < 0.001
    assert result["relative_induction_defect"][0] == pytest.approx(-1 / 11, abs=2e-13)
    assert result["induction_term_scale_V"][0] == abs(result["magnetic_flux_rate_V"][0])
    assert result["relative_induction_defect"][1] is None
    assert result["normalized_faraday_defect"][1] is None


def test_upper_dynamic_workflow_uses_oriented_loops_and_independent_flux(monkeypatch, tmp_path):
    """Exercise both mapped caps, two times and exact Faraday/Ampere."""
    import hashlib
    import json
    import sys
    from types import SimpleNamespace

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    import patch_grid
    import steady_check

    check = runpy.run_path(str(directory / "dynamic_upper_checks.py"))
    a, R = patch_grid.INNER, patch_grid.OUTER

    def chart(name, labels):
        angle, v, depth = labels.T
        upper = depth == 0
        radius = np.where(upper, R, a)
        theta = np.where(upper, 0.5 + 0.3 * angle, 0.2 + 0.6 * angle)
        derivative = np.where(upper, 0.3, 0.6)
        phi = v + 0.1 * angle
        x, J = np.empty((len(v), 2, 3)), np.zeros((len(v), 3, 2, 3))
        for leg, sign in enumerate([1, -1]):
            s, c, cv, sv = np.sin(theta), sign * np.cos(theta), np.cos(phi), np.sin(phi)
            x[:, leg] = radius[:, None] * np.column_stack((s * cv, s * sv, c))
            dt = radius[:, None] * np.column_stack(
                (np.cos(theta) * cv, np.cos(theta) * sv, -sign * s)
            )
            dv = radius[:, None] * np.column_stack((-s * sv, s * cv, np.zeros_like(s)))
            J[:, 0, leg] = dt * derivative[:, None] + 0.1 * dv
            J[:, 1, leg] = dv
        return x, J

    monkeypatch.setattr(patch_grid, "tube_jacobian", chart)
    monkeypatch.setattr(steady_check, "tube_jacobian", chart)
    history, reference, energy, geometry = [
        tmp_path / f"{s}.npz" for s in ("history", "steady", "energy", "geometry")
    ]
    states = np.array([[2.0], [3.0]])
    np.savez(history, state=states, rate=-states, times=[0, 1])
    h = dict(
        steady=states[0],
        trial_lower_interface_intervals=4,
        trial_lower_interface_longitude_degree=12,
        cap_longitude_degree=0,
    )
    np.savez(reference, **h)
    np.savez(
        energy,
        energy_degree=1,
        lower_jump=np.ones((1, 1)),
        upper_trace=np.zeros((1, 1)),
        current_normal=np.zeros((2, 1, 1)),
    )
    np.savez(geometry, data=np.zeros(1))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    parent = dict(sha256=digest(reference), geometry=str(geometry))
    reference.with_suffix(".json").write_text(json.dumps(parent))
    history.with_suffix(".json").write_text(
        json.dumps(
            dict(
                options=dict(reference=str(reference), energy=str(energy)),
                sha256=digest(history),
                reference_sha256=digest(reference),
                provenance={str(energy): digest(energy)},
            )
        )
    )
    monkeypatch.setitem(
        check["main"].__globals__,
        "read_steady",
        lambda p: (h, dict(cap="cap", closed="closed"), parent),
    )
    monkeypatch.setitem(check["main"].__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(
        check["main"].__globals__, "SHBasis", lambda *a, **kw: SimpleNamespace(n=np.array([1]))
    )
    monkeypatch.setitem(
        check["main"].__globals__, "potential_modes", lambda ell, r, chi, U: (chi, None, None)
    )
    monkeypatch.setitem(
        check["main"].__globals__,
        "spherical_arrays",
        lambda points, *a, **kw: (None, None, points[:, 2, None] / R),
    )

    def fields(h, geometry, field, table, *, amplitudes, **kwargs):
        points = table["points"]
        n = points / R
        g = (np.array([0, 0, 1]) - n[:, 2, None] * n) / R
        E = np.column_stack((-points[:, 1] / 2, points[:, 0] / 2, np.zeros(len(points))))
        return g[..., None] * amplitudes[0], E[..., None] * amplitudes[0], None

    monkeypatch.setitem(check["main"].__globals__, "boundary_values", fields)
    monkeypatch.setitem(
        check["main"].__globals__,
        "radial_current",
        lambda h, field, table: -2 * table["points"][:, 2] / R**3 * h["steady"][0],
    )
    output = tmp_path / "checks.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["check", "--history", str(history), "--output", str(output), "--orders", "12", "20"],
    )
    check["main"]()
    rows = json.loads(output.read_text())["rows"]
    assert len(rows) == 8
    for row in rows:
        assert max(abs(np.array(row["circulation_V"]))) > 1
        np.testing.assert_allclose(row["normalized_faraday_defect"], 0, atol=3e-13)
        np.testing.assert_allclose(row["normalized_current_defect"], 0, atol=3e-13)


@pytest.mark.parametrize("leg", [0, 1])
def test_steady_patch_balances_keep_orientation_units_and_nonzero_defects(
    patches, monkeypatch, leg
):
    """An analytic nonzero curl fails even in a nominal steady state."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "steady_patch_checks.py"))
    measure = functions["patch_balances"]
    a, R = patches["INNER"], patches["OUTER"]
    edges, bounds = R + np.array([-0.075, -0.0125, 0.025, 0.075]), (0.6, 0.8)
    table, dl, incidence, ranges = patches["patch_grid"](
        {"closed": "closed", "cap": "cap"},
        leg,
        edges,
        bounds,
        (np.array([]), np.array([])),
        order=20,
    )
    points = table["points"]
    x, y, _ = points.T
    normal = points / a
    electric = np.column_stack((-y / 2, x / 2, np.zeros_like(x)))
    current = (np.array([0, 0, 1]) - normal[:, 2, None] * normal) / a**2
    length_unit, B = functions["REFERENCE_RADIUS_M"], functions["MAGNETIC_SCALE_T"]
    current_unit = B * length_unit / functions["MU0"]
    for column, (i, j) in enumerate(ranges):
        selected = incidence[:, column] != 0
        tangent = dl[selected] * incidence[selected, column, None]
        outflow = np.einsum("pc,pc->", current[selected], np.cross(tangent, normal[selected]))
        flux = np.array([[-outflow, 0], [-outflow + 0.25, 0]])
        result = measure(points[selected], tangent, electric[selected], current[selected], flux)
        exact = a**3 / 2 * (1 / edges[j] - 1 / edges[i]) * (bounds[1] - bounds[0])
        assert result["circulation_V"] == pytest.approx(exact * B * length_unit**2, rel=2e-12)
        np.testing.assert_allclose(
            result["current_balance_A"], [0, 0.25 * current_unit], atol=1e-8
        )
        assert abs(result["normalized_circulation"]) > 0.001
        assert result["normalized_current_balance"][1] > 0
        radial = measure(
            points[selected],
            tangent,
            electric[selected] + 3 * normal[selected],
            current[selected],
            flux,
        )
        for key in ("circulation_V", "normalized_circulation", "tangential_electric_rms_V_per_m"):
            assert radial[key] == pytest.approx(result[key], rel=2e-12)


def test_steady_patch_zero_scales_remain_undefined(monkeypatch):
    """A zero field needs no artificial normalization floor."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "steady_patch_checks.py"))
    result = functions["patch_balances"](
        np.array([[0, 0, functions["INNER"]]]),
        np.array([[1.0, 0, 0]]),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([[0.0, 1.0]]),
    )
    assert result["normalized_circulation"] is None
    assert result["normalized_current_balance"] is None
    assert result["circulation_V"] == 0
    assert result["current_balance_A"][0] > 0  # The absolute failure is not hidden.


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("longitude_degree", [3, 32])
def test_steady_patch_driver_uses_one_complete_state_and_reuses_fields(
    patches, monkeypatch, tmp_path, workers, longitude_degree
):
    """Both integrals receive every saved potential and current."""
    import hashlib
    import json
    import sys

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    main = runpy.run_path(str(path / "steady_patch_checks.py"))["main"]
    state = dict(
        steady=np.arange(1.0, 10.0),
        reference_state=np.full(9, -999.0),
        trial_lower_interface_intervals=2,
        trial_lower_interface_longitude_degree=longitude_degree,
        cap_longitude_degree=2,
        lower_source_representation=np.array("direct-green"),
    )
    original = state["steady"].copy()
    saved, geometry_path, output = (
        tmp_path / "steady.npz",
        tmp_path / "geometry.npz",
        tmp_path / "check.json",
    )
    np.savez(saved, **state)
    np.savez(geometry_path, marker=np.array([1.0]))
    report = dict(
        geometry=str(geometry_path), sha256=hashlib.sha256(saved.read_bytes()).hexdigest()
    )
    saved.with_suffix(".json").write_text(json.dumps(report))
    geometry = {"closed": "closed", "cap": "cap"}
    monkeypatch.setitem(main.__globals__, "read_steady", lambda p: (state, geometry, report))
    monkeypatch.setitem(main.__globals__, "patch_grid", patches["patch_grid"])
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    boundary_calls, flux_calls = [], []

    def evaluate(h, g, field, table, **options):
        assert h is state and g is geometry
        np.testing.assert_array_equal(h["steady"], original)
        assert options == dict(lower=True, source_order=3, cap_m=2)
        assert table["labels"][:, 1].min() == pytest.approx(0.6)
        assert table["labels"][:, 1].max() == pytest.approx(0.8)
        boundary_calls.append(len(table["points"]))
        n = table["points"] / patches["INNER"]
        gradient = np.array([0, 0, 1]) - n[:, 2, None] * n
        return np.cross(n, gradient), gradient, None

    def flux(h, g, leg, bounds, longitude, *, order):
        assert h is state and g is geometry
        np.testing.assert_array_equal(h["steady"], original)
        flux_calls.append(order)
        return np.zeros(2)

    monkeypatch.setitem(main.__globals__, "boundary_values", evaluate)
    monkeypatch.setitem(main.__globals__, "normal_current_flux", flux)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "steady_patch_checks",
            "--steady",
            str(saved),
            "--output",
            str(output),
            "--longitudes",
            "0.7",
            "--longitude-width",
            "0.2",
            "--rules",
            "4:3",
            "--flux-orders",
            "5",
            "7",
            "--workers",
            str(workers),
        ],
    )
    main()
    result = json.loads(output.read_text())
    assert result["steady_sha256"] == report["sha256"]
    assert result["longitude_width"] == 0.2
    assert result["full_model_accepted"] is False and result["dynamic_solve"] is False
    assert len(boundary_calls) == 2
    assert sorted(flux_calls) == [5] * 12 + [7] * 12
    for strip in result["strips"]:
        assert len(strip["rows"]) == 6
        for row in strip["rows"]:
            assert abs(row["normalized_circulation"]) < 2e-5
        assert (
            hashlib.sha256(Path(strip["field_file"]).read_bytes()).hexdigest()
            == strip["field_sha256"]
        )
    # A restarted reporting pass uses exactly the saved physical fields.
    output.rename(tmp_path / "first.json")
    monkeypatch.setitem(
        main.__globals__,
        "boundary_values",
        lambda *a, **k: pytest.fail("Repeated Green integration"),
    )
    monkeypatch.setitem(
        main.__globals__,
        "normal_current_flux",
        lambda *a, **k: pytest.fail("Repeated flux integration"),
    )
    main()
    assert [s["rows"] for s in json.loads(output.read_text())["strips"]] == [
        s["rows"] for s in result["strips"]
    ]
    # The upper check must use this same solved state, and every cap
    # path must keep its lower signed line measure under the mapping.
    import steady_check

    ribbon_main = runpy.run_path(str(path / "steady_ribbon_checks.py"))["main"]
    ribbon_path = tmp_path / "ribbons.json"
    upper_calls = []

    def upper(h, g, field, lower, *, source_order):
        assert h is state and g is geometry and source_order == 3
        np.testing.assert_array_equal(h["steady"], original)
        assert np.all(lower["region"] == 1)
        upper_calls.append(len(lower["points"]))
        n = lower["points"] / patches["INNER"]
        return dict(
            points=2 * lower["points"],
            tangent=2 * lower["tangent"],
            electric=(np.array([0, 0, 1]) - n[:, 2, None] * n) / 2,
            labels=lower["labels"],
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(steady_check, "read_steady", lambda p: (state, geometry, report))
        scoped.setattr(steady_check, "igrf_snapshot", lambda: None)
        scoped.setitem(ribbon_main.__globals__, "upper_endpoint_samples", upper)
        scoped.setattr(
            sys,
            "argv",
            [
                "ribbons",
                "--patch-report",
                str(output),
                "--include-upper",
                "--output",
                str(ribbon_path),
            ],
        )
        ribbon_main()
    ribbons = json.loads(ribbon_path.read_text())
    assert ribbons["steady_sha256"] == report["sha256"]
    assert ribbons["include_upper"] and len(upper_calls) == 2
    assert len(ribbons["rows"]) == 12
    cap = [r for r in ribbons["rows"] if r["region"] == "cap"]
    assert len(cap) == 8
    assert max(abs(r["normalized_defect"]) for r in cap) < 2e-14
    upper_path = ribbon_path.with_suffix(".upper.npz")
    assert (
        ribbons["upper_provenance"][str(upper_path)]
        == hashlib.sha256(upper_path.read_bytes()).hexdigest()
    )
    # Do not combine stored lower fields with changed upper numerics.
    changed = json.loads(output.read_text())
    dependency = next(p for p in changed["provenance"] if p.endswith(".py"))
    changed["provenance"][dependency] = "not-the-recorded-source"
    changed_path = tmp_path / "changed-patch-source.json"
    changed_path.write_text(json.dumps(changed))
    with monkeypatch.context() as scoped:
        scoped.setattr(
            sys,
            "argv",
            [
                "ribbons",
                "--patch-report",
                str(changed_path),
                "--include-upper",
                "--output",
                str(tmp_path / "mixed-numerics.json"),
            ],
        )
        with pytest.raises(SystemExit):
            ribbon_main()
    # A basis checkpoint has no solved equilibrium to check.
    output.rename(tmp_path / "second.json")
    del state["steady"]
    with pytest.raises(SystemExit):
        main()


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("hermite", [False, True])
@pytest.mark.parametrize("axis", ["intervals", "longitude"])
def test_coarse_potential_embedding_preserves_values_and_gradients(
    monkeypatch, logarithmic, hermite, axis
):
    """Restrict the scalar trial, not a sampled electric field."""
    from scripts.tools.check_igrf_interface_potential import lower_interface_traces

    from tests.test_igrf_interface_potential import sphere

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "potential_space_check.py"))
    coarsen = functions["coarser_trial" if axis == "intervals" else "coarser_longitude_trial"]
    rng = np.random.default_rng(86)
    labels = np.column_stack((rng.uniform(0.01, 1.55, 64), rng.uniform(0, 6, 64)))
    regions, legs = np.tile([0, 0, 1, 1], 16), np.tile([0, 1], 32)
    _, jacobian = sphere(labels, legs)
    options = dict(
        radial_degree=5,
        longitude_degree=2,
        logarithmic=logarithmic,
        shared_footprints=True,
        hermite_traces=hermite,
    )
    values, gradients = lower_interface_traces(
        labels, regions, legs, jacobian, radial_intervals=4, **options
    )
    count, native = values.shape[1], 5
    coordinates = np.eye(count) + rng.normal(size=(count, count)) / count
    projection = rng.normal(size=(native, count))
    trial = dict(
        lower_interface_order=5,
        lower_interface_logarithmic=logarithmic,
        lower_interface_shared_footprints=True,
        lower_interface_hermite_traces=hermite,
        lower_interface_longitude_degree=2,
        lower_interface_intervals=4,
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=native + count,
    )
    coarse, transform = coarsen(trial, 2 if axis == "intervals" else 1)
    options["longitude_degree"] = int(coarse["lower_interface_longitude_degree"])
    cv, cg = lower_interface_traces(
        labels,
        regions,
        legs,
        jacobian,
        radial_intervals=int(coarse["lower_interface_intervals"]),
        **options,
    )
    retained = coordinates @ transform[native:, native:]
    np.testing.assert_allclose(values @ retained, cv, atol=2e-15)
    np.testing.assert_allclose(gradients @ retained, cg, atol=4e-14)
    np.testing.assert_allclose(projection @ retained, coarse["projection"], atol=4e-14)
    np.testing.assert_array_equal(transform[:native, :native], np.eye(native))


@pytest.mark.parametrize("coarse_count", [3, 6])
@pytest.mark.parametrize("start", [0, 2, 4])
def test_nested_steady_solve_preserves_hall_and_recouples_currents(
    monkeypatch, coarse_count, start
):
    """Restrict the full work form and allow currents to respond."""
    from scipy.linalg import block_diag

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    coupled_solve = runpy.run_path(str(path / "steady_spatial_check.py"))["coupled_steady_state"]
    rng = np.random.default_rng(831)
    A, hall = rng.normal(size=(2, 10, 10))
    D = A.T @ A + np.eye(10) + hall - hall.T
    f = rng.normal(size=10)
    lower = np.linalg.qr(rng.normal(size=(6, 6)))[0][:, :coarse_count]
    transform = block_diag(np.eye(start), lower, np.eye(4 - start))
    expected = transform @ np.linalg.solve(transform.T @ D @ transform, -transform.T @ f)
    actual, residual = coupled_solve(D, f, lower, block_start=start)
    np.testing.assert_allclose(actual, expected, atol=3e-15)
    unchanged = np.r_[np.arange(start), np.arange(start + 6, 10)]
    np.testing.assert_allclose((D @ actual + f)[unchanged], 0, atol=4e-15)
    assert residual < 2e-15
    full = np.linalg.solve(D, -f)
    if coarse_count == 6:
        np.testing.assert_allclose(actual, full, atol=3e-15)
    else:
        assert np.linalg.norm(actual[unchanged] - full[unchanged]) > 1e-3


@pytest.mark.parametrize("lower_restricted", [False, True])
def test_joint_current_potential_restriction_preserves_the_full_work_form(
    monkeypatch, lower_restricted
):
    """Check the block construction against an explicit congruence."""
    from scipy.linalg import block_diag

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    solve = runpy.run_path(str(path / "steady_spatial_check.py"))["coupled_steady_state"]
    rng = np.random.default_rng(633)
    A, hall = rng.normal(size=(2, 12, 12))
    D, f = A.T @ A + np.eye(12) + hall - hall.T, rng.normal(size=12)
    keep = np.r_[np.arange(7), [9, 11]]
    lower = rng.normal(size=(4, 2)) if lower_restricted else None
    T = np.eye(12)[:, keep]
    if lower is not None:
        T = T @ block_diag(lower, np.eye(5))
    expected = T @ np.linalg.solve(T.T @ D @ T, -T.T @ f)
    retained, residual = solve(D[np.ix_(keep, keep)], f[keep], lower)
    actual = np.zeros(12)
    actual[keep] = retained
    np.testing.assert_allclose(actual, expected, atol=3e-15)
    np.testing.assert_allclose((D @ actual + f)[keep[keep >= 4]], 0, atol=3e-15)
    assert residual < 2e-15


@pytest.mark.parametrize("control", ["intervals", "external", "longitude", "radial"])
def test_spatial_driver_checks_both_boundaries_and_resumes(
    patches, monkeypatch, tmp_path, control
):
    """One chart voltage closes loops and maps between endpoints."""
    import hashlib
    import json
    import sys

    external_batch = control == "external"

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    main = runpy.run_path(str(path / "steady_spatial_check.py"))["main"]
    state = dict(
        steady=np.array([-1.0, 0, 0]),
        trial_lower_interface_intervals=2,
        trial_lower_interface_longitude_degree=2,
        trial_upper_interface_start=1,
        cap_longitude_degree=0,
        trial_upper_potential_coordinates=np.eye(1),
        current_degree=0,
        current_longitude_degree=0,
        current_amplitudes=np.ones((1, 1)),
    )
    saved, geometry_path, patch_path, output = (
        tmp_path / name for name in ("steady.npz", "geometry.npz", "patches.json", "check.json")
    )
    np.savez(saved, D=np.eye(3), f=np.array([1.0, 0, 0]), **state)
    np.savez(geometry_path, marker=1)
    parent = dict(
        sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
        geometry=str(geometry_path),
        provenance={str(geometry_path): hashlib.sha256(geometry_path.read_bytes()).hexdigest()},
    )
    saved.with_suffix(".json").write_text(json.dumps(parent))
    amplitudes = state["steady"][:, None] * np.array([1, 2, 3] if external_batch else [1])
    if external_batch:
        batch_path = tmp_path / "batch.npz"
        np.savez(batch_path, states=amplitudes)
        batch_path.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    sha256=hashlib.sha256(batch_path.read_bytes()).hexdigest(),
                    reference_sha256=parent["sha256"],
                    source_reference_sha256="original",
                    cases=["baseline", "intermediate", "fine"],
                    solves=[],
                )
            )
        )
    history = tmp_path / "history.npz"
    history_metadata = dict(reference_sha256=parent["sha256"])
    if external_batch:
        original = tmp_path / "patch-trial.npz"
        np.savez(original, trial_lower_interface_intervals=4)
        history_metadata = dict(
            reference_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
            geometry_sha256=parent["provenance"][str(geometry_path)],
            options=dict(reference=str(original)),
        )
    history.with_suffix(".json").write_text(json.dumps(history_metadata))
    geometry = dict(closed="closed", cap="cap")
    offsets, provenance = [-0.075, -0.0125, 0.025, 0.075], {}
    patch_path.with_suffix(".parts").mkdir()
    for leg in (0, 1):
        table, dl, incidence, ranges = patches["patch_grid"](
            geometry,
            leg,
            patches["OUTER"] + np.array(offsets),
            (0.6, 0.8),
            (np.array([0.5]),) * 2,
            order=4,
        )
        part = patch_path.with_suffix(".parts") / f"leg{leg}.npz"
        np.savez(part, **table, tangent=dl, incidence=incidence, patches=ranges)
        part.with_suffix(".json").write_text(
            json.dumps([dict(longitude=0.7, leg=leg, perimeter_order=4, source_order=3)])
        )
        provenance[str(part)] = hashlib.sha256(part.read_bytes()).hexdigest()
    patch_path.write_text(
        json.dumps(
            dict(
                options=dict(history=str(history), longitudes=[0.7], offsets=offsets),
                provenance=provenance,
            )
        )
    )
    monkeypatch.setitem(main.__globals__, "read_steady", lambda p: (state, geometry, parent))
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: None)
    monkeypatch.setitem(main.__globals__, "patch_area", patches["patch_area"])
    ratio = patches["OUTER"] / patches["INNER"]
    monkeypatch.setitem(
        main.__globals__,
        "upper_geometry",
        lambda g, t: dict(
            t, points=ratio * t["points"], surface_jacobian=ratio * t["surface_jacobian"]
        ),
    )
    calls = []

    def evaluate(h, g, field, table, *, amplitudes, **options):
        np.testing.assert_array_equal(amplitudes, expected_amplitudes)
        calls.append(options["lower"])
        J = table["surface_jacobian"]
        metric = np.einsum("pac,pbc->pab", J, J)
        covector = np.tile([0.0, 1e-8], (len(J), 1))
        direction = np.linalg.solve(metric, covector[..., None])[..., 0]
        E = np.einsum("pac,pa->pc", J, direction)[..., None] * np.ones(amplitudes.shape[1])
        return np.zeros_like(E), E, None

    monkeypatch.setitem(main.__globals__, "boundary_values", evaluate)
    expected_amplitudes = amplitudes
    monkeypatch.setitem(main.__globals__, "normal_current_flux", lambda *a, **k: np.zeros(2))
    monkeypatch.setitem(
        main.__globals__, "radial_current", lambda h, f, t: np.zeros(len(t["points"]))
    )
    argv = [
        "steady_spatial_check",
        "--steady",
        str(saved),
        "--patch-report",
        str(patch_path),
        "--intervals",
        "2",
        "--perimeter-order",
        "4",
        "--source-order",
        "3",
        "--flux-order",
        "5",
        "--workers",
        "2",
        "--output",
        str(output),
    ]
    if external_batch:
        argv += ["--state-batch", str(batch_path)]
    elif control == "longitude":
        argv += ["--longitude-degrees", "2"]
    elif control == "radial":
        argv += ["--radial-spaces", "2:0"]
    monkeypatch.setattr(sys, "argv", [*argv, "--prepare-only"])
    main()
    assert not calls
    assert not json.loads(output.read_text())["complete"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = json.loads(output.read_text())
    assert result["complete"] and not result["full_model_accepted"]
    assert sorted(calls) == [False, False, True, True]
    assert len(result["ribbons"]) == 12 * amplitudes.shape[1]
    if external_batch:
        assert {r["case"] for r in result["ribbons"]} == {"baseline", "intermediate", "fine"}
    assert (
        max(
            abs(r["normalized_defect"])
            for r in result["ribbons"]
            if r["normalized_defect"] is not None
        )
        < 2e-14
    )
    for strip in result["strips"]:
        assert len(strip["rows"]) == 6 * amplitudes.shape[1] and len(strip["upper_rows"]) == 1
        assert max(abs(r["normalized_circulation"]) for r in strip["rows"]) < 2e-14
        np.testing.assert_allclose(
            strip["upper_rows"][0]["normalized_faraday_defect"], 0, atol=2e-14
        )
        assert all(r["current_balance_A"] == [0.0] for r in strip["rows"])
    # A reporting interruption after the fields need not repeat them.
    result["complete"] = False
    output.write_text(json.dumps(result))
    monkeypatch.setitem(
        main.__globals__,
        "boundary_values",
        lambda *a, **k: pytest.fail("Reevaluated saved fields"),
    )
    main()
    assert json.loads(output.read_text())["ribbons"] == result["ribbons"]


@pytest.mark.parametrize("hermite", [False, True])
def test_unrestricted_potentials_preserve_reference_and_restore_free_logs(monkeypatch, hermite):
    """Dynamic coordinates restore the free logarithmic curvature."""
    from scripts.tools.check_igrf_interface_potential import lower_interface_traces

    from tests.test_igrf_interface_potential import sphere

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    extend = runpy.run_path(str(path / "interface_balance.py"))[
        "unrestricted_potential_coordinates"
    ]
    rng = np.random.default_rng(98)
    labels = np.column_stack((rng.uniform(0.01, 1.55, 80), rng.uniform(0, 6, 80)))
    regions, legs = np.tile([0, 0, 1, 1], 20), np.tile([0, 1], 40)
    _, jacobian = sphere(labels, legs)
    options = dict(
        radial_degree=5,
        radial_intervals=4,
        longitude_degree=2,
        shared_footprints=True,
        hermite_traces=hermite,
    )
    values, gradients = lower_interface_traces(
        labels, regions, legs, jacobian, logarithmic=False, **options
    )
    count = values.shape[1]
    coordinates = np.eye(count) + rng.normal(size=(count, count)) / count
    projection = rng.normal(size=(5, count))
    trial = dict(
        lower_interface_order=5,
        lower_interface_intervals=4,
        lower_interface_longitude_degree=2,
        lower_interface_shared_footprints=True,
        lower_interface_hermite_traces=hermite,
        lower_interface_logarithmic=False,
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=5 + count,
    )
    expanded = extend(trial)
    fv, fg = lower_interface_traces(labels, regions, legs, jacobian, logarithmic=True, **options)
    C = expanded["lower_interface_coordinates"]
    np.testing.assert_allclose(fv @ C[:, :count], values @ coordinates, atol=3e-15)
    np.testing.assert_allclose(fg @ C[:, :count], gradients @ coordinates, atol=5e-14)
    np.testing.assert_allclose(
        expanded["projection"] @ C[:, :count], projection @ coordinates, atol=2e-14
    )
    assert C.shape == (count + 20, count + 20)
    assert np.linalg.matrix_rank(C) == len(C)
    assert np.linalg.norm(fv @ C[:, count:]) > 0
    np.testing.assert_array_equal(expanded["projection"] @ C[:, count:], 0)
    with pytest.raises(ValueError, match="already has"):
        extend(expanded)


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("sheet", [False, True])
def test_patch_current_continuity_includes_line_sources(patches, monkeypatch, leg, sheet):
    """Check dipole FAC and delta-sheet balances independently."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    integrate = runpy.run_path(str(path / "potential_space_check.py"))["normal_current_flux"]
    measure = runpy.run_path(str(path / "steady_patch_checks.py"))["patch_balances"]
    a, R = patches["INNER"], patches["OUTER"]
    geometry = {
        region: dict(region=region, boundaries={a: dict(region=region)})
        for region in ("closed", "cap")
    }

    def dipole_flux(boundary, angle, longitude, **kwargs):
        u, du = (
            (a + (R - a) * np.sin(angle) ** 2, 2 * (R - a) * np.sin(angle) * np.cos(angle))
            if boundary["region"] == "closed"
            else (R / np.cos(angle) ** 2, 2 * R * np.sin(angle) / np.cos(angle) ** 3)
        )
        return (du / u**2).reshape(-1, 1)

    monkeypatch.setitem(
        integrate.__globals__, "surface_coordinates", patches["surface_coordinates"]
    )
    monkeypatch.setitem(integrate.__globals__, "current_flux_density", dipole_flux)
    monkeypatch.setitem(
        integrate.__globals__,
        "tube_sheet_geometry",
        lambda g: dict(orders=np.array([0]), flux=np.array([1.0])),
    )
    raw = np.array([0, 0, 0, 1, 1] if sheet else [1, 1, 1, 0, 0], dtype=float)[:, None]
    state = dict(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_degree=0,
        current_longitude_degree=0,
        current_amplitudes=raw,
        steady=np.array([1.0]),
    )
    edges, v = R + np.array([-0.075, -0.0125, 0.025, 0.075]), (0.6, 0.8)
    table, dl, incidence, ranges = patches["patch_grid"](
        geometry, leg, edges, v, (np.array([]), np.array([])), order=24
    )
    n = table["points"] / a
    if sheet:
        angle, longitude = table["labels"][:, :2].T
        u = np.where(
            table["region"] == 0, a + (R - a) * np.sin(angle) ** 2, R / np.cos(angle) ** 2
        )
        _, du, dv = patches["surface_coordinates"](geometry, leg, u, longitude)
        current = (
            -(1 - 2 * leg)
            * du
            / np.linalg.norm(np.cross(du, dv), axis=1)[:, None]
            * (table["region"] == 1)[:, None]
        )
    else:
        current = (np.array([0, 0, 1]) - n[:, 2, None] * n) / a**2
    outflow = np.einsum("pc,pc,pi->i", current, np.cross(dl, n), incidence)
    for k, (i, j) in enumerate(ranges):
        flux = integrate(state, geometry, leg, edges[[i, j]], v, order=24)
        assert outflow[k] + flux.sum() == pytest.approx(0, abs=2e-14)
        assert flux[int(not sheet)] == 0
        selected = incidence[:, k] != 0
        result = measure(
            table["points"][selected],
            dl[selected] * incidence[selected, k, None],
            np.zeros((np.count_nonzero(selected), 3)),
            current[selected],
            flux[None],
        )
        # Preserve the independently verified physical sign in SI too.
        assert result["current_balance_A"][0] == pytest.approx(0, abs=5e-6)


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize(
    "offsets", [(-0.075, 0.025), (-0.075, -0.0125), (-0.0125, 0.025), (0.025, 0.075)]
)
def test_logarithmic_fac_patch_flux_matches_analytic_primitive(
    patches, monkeypatch, leg, offsets, record_property
):
    """Integrate alpha=log((R-u)/(R-a)) on both sides of the footprint.

    For a dipole the conserved measure is alpha du dv/u**2.
    The independent primitive remains finite at u=R. No magnetic
    Green field or numerical derivative supplies the reference.
    """
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    integrate = runpy.run_path(str(path / "potential_space_check.py"))["normal_current_flux"]
    a, R = patches["INNER"], patches["OUTER"]
    geometry = {r: dict(region=r, boundaries={a: dict(region=r)}) for r in ("closed", "cap")}

    def dipole_flux(boundary, angle, longitude, *, closed_profile="polynomial", **kwargs):
        u, du = (
            (a + (R - a) * np.sin(angle) ** 2, 2 * (R - a) * np.sin(angle) * np.cos(angle))
            if boundary["region"] == "closed"
            else (R / np.cos(angle) ** 2, 2 * R * np.sin(angle) / np.cos(angle) ** 3)
        )
        value = du / u**2
        if closed_profile == "logarithmic":
            value *= 2 * np.log(np.cos(angle))
        return value.reshape(-1, 1)

    monkeypatch.setitem(
        integrate.__globals__, "surface_coordinates", patches["surface_coordinates"]
    )
    monkeypatch.setitem(integrate.__globals__, "current_flux_density", dipole_flux)
    monkeypatch.setitem(
        integrate.__globals__,
        "tube_sheet_geometry",
        lambda g: dict(orders=np.array([0]), flux=np.array([1.0])),
    )
    state = dict(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_degree=0,
        current_longitude_degree=0,
        current_amplitudes=np.zeros((5, 1)),
        closed_log_amplitudes=np.array([[1.0], [0], [0], [0], [0]]),
        closed_log_longitude_degree=0,
        steady=np.array([0.0, 1.0]),
    )
    u0, u1, bounds = R + offsets[0], R + offsets[1], (0.6, 0.8)

    def integral_to_separator(u):
        if u >= R:
            return 0.0  # This closed FAC has no cap support.
        return np.log((R - u) / (R - a)) * (1 / u - 1 / R) + np.log(u / R) / R

    integral = integral_to_separator(u0) - integral_to_separator(u1)
    table, du, dv = patches["surface_coordinates"](geometry, leg, [u0], [0.7])
    orientation = np.sign(np.einsum("pc,pc->", table["points"], np.cross(du, dv)))
    expected = orientation * (1 - 2 * leg) * (bounds[1] - bounds[0]) * integral
    orders = (12, 24, 48)
    results = [integrate(state, geometry, leg, [u0, u1], bounds, order=q) for q in orders]
    errors = [abs(v[0] / expected - 1) if expected != 0 else abs(v[0]) for v in results]
    record_property("orders", list(orders))
    record_property("product_rule_relative_errors", errors)
    if u0 < R:
        # The former point-sampled rule, for a reproducible comparison.
        from scipy.special import roots_legendre

        a0, a1 = np.arcsin(np.sqrt((np.array([u0, min(u1, R)]) - a) / (R - a)))
        ordinary = []
        for q in orders:
            z, w = roots_legendre(q)
            angle = (a0 + a1) / 2 + (a1 - a0) / 2 * z
            values = dipole_flux({"region": "closed"}, angle, 0, closed_profile="logarithmic")[
                :, 0
            ]
            measured = (a1 - a0) / 2 * (w @ values)
            ordinary.append(abs(measured / integral - 1))
        record_property("ordinary_rule_relative_errors", ordinary)
    assert max(errors) < 1e-12, errors
    assert all(v[1] == 0 for v in results)


@pytest.mark.parametrize("orientation", [1, -1])
@pytest.mark.parametrize("change", [0.0, 0.5])
def test_closed_ribbon_compares_covectors_not_cartesian_fields(orientation, change):
    """Different footpoint metrics preserve the mapped voltage."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    audit = runpy.run_path(str(directory / "steady_ribbon_checks.py"))
    weights = np.array([0.2, 0.5, 0.3])
    values = np.array([2.0, 3.0, 4.0])
    north = dict(
        points=np.tile([1.0, 0, 0], (3, 1)),
        tangent=np.column_stack((np.zeros(3), orientation * weights, np.zeros(3))),
        electric=np.column_stack((np.full(3, 1e4), values, np.ones(3))),
    )
    south = dict(
        points=np.tile([0.0, 0, 1.0], (3, 1)),
        tangent=np.column_stack((orientation * 2 * weights, np.zeros((3, 2)))),
        electric=np.column_stack((values / 2 + change, np.ones(3), np.full(3, -1e5))),
    )
    result = audit["ribbon_balance"](north, south)
    unit = audit["MAGNETIC_SCALE_T"] * audit["REFERENCE_RADIUS_M"] ** 2
    expected = -orientation * 2 * change * unit
    assert result["ribbon_defect_V"] == pytest.approx(expected, abs=1e-6)
    assert result["normalized_defect"] == pytest.approx(expected / result["normalization_V"])
    lengths = np.asarray(result["footpoint_path_lengths_km"])
    np.testing.assert_allclose(lengths, np.array([1.0, 2.0]) * audit["REFERENCE_RADIUS_M"] / 1000)
    zero = audit["ribbon_balance"](
        dict(north, electric=np.zeros((3, 3))), dict(south, electric=np.zeros((3, 3)))
    )
    assert zero["ribbon_defect_V"] == 0
    assert zero["normalized_defect"] is None


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("orientation,defect", [(1, 0.0), (-1, 0.4)])
def test_upper_ribbon_transports_line_weights_and_preserves_load_defects(
    monkeypatch, leg, orientation, defect
):
    """A common voltage survives unequal, sheared endpoint metrics."""
    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    monkeypatch.syspath_prepend(str(path))
    functions = runpy.run_path(str(path / "steady_ribbon_checks.py"))
    import sources
    import steady_check

    labels = np.array([[0.1, 0.3, 1], [0.3, 0.5, 1], [0.7, 0.8, 1]])
    weights = orientation * np.array([[0.2, -0.3], [0.4, 0.1], [0.3, 0.4]])
    state = dict(steady=np.array([1.0, -2.0]), cap_longitude_degree=4)
    geometry = dict(cap="upper")

    def chart(labels, leg, *, upper):
        a, v = labels[:, :2].T
        theta = 0.4 + 1.5 * a if upper else a + 0.2
        dtheta = 1.5 if upper else 1.0
        if leg:
            theta, dtheta = np.pi - theta, -dtheta
        phi, shear, radius = (v + 0.3 * a, 0.3, 2.5) if upper else (v, 0.0, 1.0)
        s, c = np.sin(theta), np.cos(theta)
        sv, cv = np.sin(phi), np.cos(phi)
        points = radius * np.column_stack((s * cv, s * sv, c))
        dt = radius * np.column_stack((c * cv, c * sv, -s))
        dv = radius * np.column_stack((-s * sv, s * cv, np.zeros_like(s)))
        return points, np.stack((dtheta * dt + shear * dv, dv), axis=1)

    def trace(g, labels):
        assert g == "upper" and np.all(labels[:, 2] == 0)
        pairs = [chart(labels, k, upper=True) for k in (0, 1)]
        x = np.stack([p[0] for p in pairs], axis=1)
        J = np.zeros((len(labels), 3, 2, 3))
        J[:, :2] = np.stack([p[1] for p in pairs], axis=2)
        return x, J

    def electric(points, J, covector):
        metric = np.einsum("pac,pbc->pab", J, J)
        coefficients = np.linalg.solve(metric, covector[..., None])[..., 0]
        return (
            np.einsum("pac,pa->pc", J, coefficients)
            + 30 * points / np.linalg.norm(points, axis=1)[:, None]
        )

    covector = np.column_stack((-2 * labels[:, 0], -np.cos(labels[:, 1])))

    def evaluate(h, g, field, table, **options):
        assert h is state and g is geometry
        assert options == dict(
            lower=False, source_order=7, cap_m=4, amplitudes=None, drive_scale=1
        )
        upper_covector = covector + np.array([defect, 0])
        return None, electric(table["points"], table["surface_jacobian"], upper_covector), None

    monkeypatch.setattr(steady_check, "tube_jacobian", trace)
    monkeypatch.setattr(sources, "boundary_values", evaluate)
    x, J = chart(labels, leg, upper=False)
    lower = dict(
        points=x,
        labels=labels,
        surface_jacobian=J,
        leg=np.full(len(labels), leg),
        region=np.ones(len(labels), dtype=int),
        tangent=np.einsum("pac,pa->pc", J, weights),
        electric=electric(x, J, covector),
    )
    mapped = functions["upper_endpoint_samples"](state, geometry, None, lower, source_order=7)
    _, upper_J = chart(labels, leg, upper=True)
    np.testing.assert_allclose(
        mapped["tangent"], np.einsum("pac,pa->pc", upper_J, weights), rtol=2e-14, atol=2e-14
    )
    np.testing.assert_array_equal(lower["labels"][:, 2], 1)
    result = functions["ribbon_balance"](mapped, lower)
    unit = functions["MAGNETIC_SCALE_T"] * functions["REFERENCE_RADIUS_M"] ** 2
    # Compare in the manufactured units; the voltage conversion scales
    # unit-size fields (including the large radial component)
    # by about 1e9 and must not turn roundoff into a failed identity.
    assert result["ribbon_defect_V"] / unit == pytest.approx(
        defect * sum(weights[:, 0]), rel=2e-14, abs=2e-14
    )
