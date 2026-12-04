"""Nested cap refinement must preserve every retained physical field."""

import hashlib
import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile

from tests import test_igrf_interface_transmission

endpoint_geometry = test_igrf_interface_transmission.endpoint_geometry
pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def cap_refinement():
    """Load the audit's scientific calculations, without its CLI."""
    import sys

    path = Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location(
        "cap_refinement_test_module", path / "cap_refinement.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_complete_cap_longitude_extension_keeps_low_radial_orders(
    cap_refinement, endpoint_geometry
):
    """New longitude orders also need the missing p=1,2,3 modes."""
    extend = runpy.run_path(
        str(Path(cap_refinement.__file__).with_name("cap_longitude_refinement.py"))
    )["extend_cap_currents"]
    geometry = endpoint_geometry[2]
    cap, _ = cap_refinement.cap_current_coordinates(geometry, 5, 12)
    rng = np.random.default_rng(730)
    Q = rng.normal(size=(350, 4))
    raw, p, m = cap_refinement.refined_current_coordinates(Q, 5, 20, cap, 12)
    h = dict(
        cap_degree=np.array(5),
        cap_longitude_degree=np.array(12),
        cap_coordinates=cap,
        current_amplitudes=raw,
        current_degree=np.array(p),
        current_longitude_degree=np.array(m),
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(7, 3),
        closed_log_amplitudes=np.ones((5, 2)),
        lower_source_representation=np.array("direct-green"),
        steady=rng.normal(size=5 + raw.shape[1] + 2),
    )
    fine, extra, added_raw, kept, added = extend(geometry, h, 5, 14)
    assert extra.shape == (6 * 29, 5 * 4)
    assert len(added) == 40
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(len(kept) + len(added)))
    state = np.zeros(len(kept) + len(added))
    state[kept] = h["steady"]
    np.testing.assert_allclose(
        fine["current_amplitudes"] @ state[5:-2], raw @ h["steady"][5:-2], rtol=3e-15, atol=1e-15
    )
    np.testing.assert_array_equal(state[-2:], h["steady"][-2:])
    np.testing.assert_allclose(fine["cap_balance"] @ fine["cap_coordinates"], 0, atol=3e-14)
    residue = np.einsum("p,pvi->vi", (-1.0) ** np.arange(6), extra.reshape(6, 29, -1))
    np.testing.assert_allclose(residue, 0, atol=2e-15)
    # Each new Fourier component has all five independent bounded
    # polynomials, not just the two p>=4 polynomials.
    for k in range(4):
        np.testing.assert_array_equal(extra.reshape(6, 29, -1)[1:, 25 + k, k::4], np.eye(5))
    width = (p + 1) * (2 * m + 1)
    np.testing.assert_array_equal(added_raw[:width], 0)
    np.testing.assert_array_equal(added_raw[3 * width :], 0)
    assert np.linalg.matrix_rank(extra) == extra.shape[1]
    ladder = runpy.run_path(str(Path(cap_refinement.__file__).with_name("cap_ladder.py")))[
        "nested_cap_space"
    ]
    fine["steady"] = state
    recovered, indices = ladder(fine, 5, 12)
    np.testing.assert_array_equal(recovered["current_amplitudes"], raw)
    np.testing.assert_array_equal(recovered["cap_coordinates"], cap)
    np.testing.assert_array_equal(fine["steady"][indices], h["steady"])
    middle, indices = ladder(fine, 5, 13)
    # Both new m=13 components retain p=1..5, not just p=4,5.
    assert len(indices) == len(h["steady"]) + 20
    np.testing.assert_array_equal(
        middle["cap_coordinates"].reshape(6, 27, -1)[1:, 25, cap.shape[1] :: 2], np.eye(5)
    )


def test_upper_cap_cross_work_matches_explicit_impedance(cap_refinement, endpoint_geometry):
    """Upper work retains all potential/current couplings and drive."""
    from experiments.igrf.boundary_geometry import potential_boundary_modes
    from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature

    from tests.test_igrf_current_projection import dipole

    cross_work = runpy.run_path(
        str(Path(cap_refinement.__file__).with_name("cap_longitude_refinement.py"))
    )["upper_cross_work"]
    geometry = endpoint_geometry[2]
    table = chart_quadrature(geometry, "upper", order=3, longitudes=4)
    trial = dict(
        upper_potential_coordinates=np.eye(338),
        upper_interface_radial_degree=0,
        upper_interface_start=2,
        projection=np.empty((0, 0)),
    )
    h = {"trial_" + k: v for k, v in trial.items()}
    size = 2 + 338 + 3 + 2
    h["steady"] = np.zeros(size)
    rng = np.random.default_rng(196)
    old = rng.normal(size=(len(table["points"]), 3, 3))
    new = rng.normal(size=(len(table["points"]), 3, 4))
    a, b, c, f = cross_work(h, geometry, table, old, new, dipole)
    free = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=False)
    modes = np.concatenate(
        (np.zeros((*old.shape[:2], 2)), free, old, np.zeros((*old.shape[:2], 2)), new), axis=-1
    )
    load, electric, drive = boundary_electric(dipole, table["points"], modes)
    expected = np.einsum("pci,pcj,p->ij", load, electric, table["weights"])
    np.testing.assert_allclose(a, expected[:size, size:], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(b, expected[size:, :size], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(c, expected[size:, size:], rtol=2e-12, atol=2e-13)
    np.testing.assert_allclose(
        f, np.einsum("pci,pc,p->i", load[..., size:], drive, table["weights"]), atol=2e-13
    )


@pytest.mark.parametrize("c", [0.0, 1e-16, -1e-12, 1e-8, 0.3])
def test_lower_cross_work_keeps_grazing_resistance_and_hall_adjoint(cap_refinement, c):
    """Retain tiny positive Pedersen work in both directions."""
    from closed_current_refinement import lower_cross_work
    from kompe.constants import MU0
    from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M

    table = dict(points=np.array([[0.0, 0.0, INNER]]), weights=np.ones(1))
    h = dict(
        steady=np.zeros(2),
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        trial_lower_potential_degree=0,
        trial_lower_interface_coordinates=np.empty((0, 0)),
        trial_projection=np.empty((0, 0)),
    )
    current = np.eye(3)[None, :, :2]

    def field(points):
        return np.broadcast_to([np.sqrt(1 - c**2), 0, c], points.shape), None

    forward, reverse, diagonal, drive = lower_cross_work(h, None, table, current, current, field)
    etaP, etaH = 6 / 45, 3 / 45
    resistance = np.array([[etaP * c**2, etaH * c], [-etaH * c, etaP]]) / (
        MU0 * REFERENCE_RADIUS_M
    )
    for actual in (forward, reverse, diagonal):
        np.testing.assert_allclose(actual, resistance, rtol=8e-15, atol=0)
    np.testing.assert_array_equal(drive, 0)


@pytest.mark.parametrize("explicit", [False, True])
def test_upper_basis_definition_and_work_share_declared_degrees(
    cap_refinement, endpoint_geometry, explicit
):
    """Saved degrees control physical synthesis and dual work."""
    from experiments.igrf.boundary_geometry import (
        potential_work_moments,
        upper_potential_parameters,
        upper_potential_traces,
    )
    from kompe import SHBasis
    from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
    from scripts.tools.check_igrf_source_solve import chart_quadrature
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    trial = dict(upper_interface_radial_degree=2)
    degree, longitude = (5, 3) if explicit else (16, 12)
    if explicit:
        trial.update(upper_potential_degree=degree, upper_interface_longitude_degree=longitude)
    assert upper_potential_parameters(trial) == (degree, 2, longitude)
    with pytest.raises(KeyError):
        upper_potential_parameters(dict(upper_interface_radial_degree=2, upper_potential_degree=5))
    geometry = endpoint_geometry[2]
    table = chart_quadrature(geometry, "upper", order=4, longitudes=7)
    jac = tube_jacobian(geometry["cap"], table["labels"])[1]
    expected = enriched_potential_traces(
        table["points"],
        table["labels"],
        table["leg"],
        jac[np.arange(len(jac)), :, table["leg"]],
        SHBasis(degree, degree, legendre_method="scipy"),
        interface_order=2,
        longitude_degree=longitude,
    )
    actual = upper_potential_traces(trial, geometry, table)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(300)
    C = rng.normal(size=(actual[0].shape[1], 3))
    electric = rng.normal(size=(len(jac), 3, 2))
    trial["upper_potential_coordinates"] = C
    moments = potential_work_moments(trial, geometry, table, None, electric, lower=False)
    g = -np.cross(table["points"][:, :, None] / OUTER, actual[1] @ C, axis=1)
    np.testing.assert_allclose(
        moments, np.einsum("pci,pcj,p->ij", g, electric, table["weights"]), atol=8e-13
    )


def test_upper_extension_retains_old_fields_and_all_new_directions(
    cap_refinement, endpoint_geometry
):
    """Exact raw embedding and invertible QR do not remove any modes."""
    from experiments.igrf.boundary_geometry import upper_potential_traces
    from kompe import SHBasis
    from scripts.tools.check_igrf_source_solve import chart_quadrature

    functions = runpy.run_path(str(Path(cap_refinement.__file__).with_name("upper_refinement.py")))
    geometry = endpoint_geometry[2]
    coarse = dict(
        upper_potential_degree=2,
        upper_interface_longitude_degree=1,
        upper_interface_radial_degree=0,
    )
    fine = dict(coarse, upper_potential_degree=4, upper_interface_longitude_degree=3)
    rows = functions["upper_embedding"](coarse, fine)
    table = chart_quadrature(geometry, "upper", order=12, longitudes=20, coordinate="endpoint_mu")
    small, large = (upper_potential_traces(t, geometry, table) for t in (coarse, fine))
    for a, b in zip(small, large, strict=True):
        np.testing.assert_allclose(a, b[..., rows], atol=1e-14)
    rng = np.random.default_rng(318)
    old = np.eye(len(rows)) + rng.normal(size=(len(rows), len(rows))) / len(rows)
    C, error = functions["extended_coordinates"](large[1], table["weights"], old, rows)
    assert error < 1e-12 and C.shape == (SHBasis(4, 4).coefficient_count + 14,) * 2
    np.testing.assert_array_equal(C[rows, : len(rows)], old)
    np.testing.assert_array_equal(C[np.setdiff1d(np.arange(len(C)), rows), : len(rows)], 0)
    for a, b in zip(small, large, strict=True):
        np.testing.assert_allclose(b @ C[:, : len(rows)], a @ old, atol=1e-14)
    coefficients = rng.normal(size=(len(C), 2))
    recovered = np.linalg.solve(C, coefficients)
    np.testing.assert_allclose(large[1] @ C @ recovered, large[1] @ coefficients, atol=2e-13)


def test_upper_extension_does_not_amplify_old_coordinate_roundoff(cap_refinement):
    """Condition raw fields before mixing nearly overlapping spaces."""
    from scipy.linalg import qr

    extend = runpy.run_path(str(Path(cap_refinement.__file__).with_name("upper_refinement.py")))[
        "extended_coordinates"
    ]
    rng = np.random.default_rng(1254)
    Q = qr(rng.normal(size=(120, 12)), mode="economic")[0]
    U, V = (qr(rng.normal(size=(8, 8)))[0] for _ in range(2))
    raw = U @ np.diag(np.geomspace(1, 1e-6, 8)) @ V.T
    old_fields = Q[:, :8] @ raw
    added_fields = old_fields @ rng.normal(size=(8, 4)) + 1e-6 * Q[:, 8:]
    samples = np.column_stack((old_fields, added_fields))
    old = np.linalg.solve(raw, np.eye(8))
    C, error = extend(samples.reshape(40, 3, 12), np.ones(40), old, np.arange(8))
    assert error < 1e-8
    np.testing.assert_array_equal(C[:8, :8], old)
    np.testing.assert_array_equal(C[8:, :8], 0)
    new_fields = samples @ C[:, 8:]
    np.testing.assert_allclose(new_fields.T @ new_fields, np.eye(4), atol=2e-9)
    np.testing.assert_allclose((samples @ C[:, :8]).T @ new_fields, 0, atol=2e-9)


def test_upper_extension_work_is_the_full_impedance_form(cap_refinement, endpoint_geometry):
    """Cross symmetry comes only from the upper law, not from Hall."""
    from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature

    from tests.test_igrf_current_projection import dipole

    work = runpy.run_path(str(Path(cap_refinement.__file__).with_name("upper_refinement.py")))[
        "upper_work_extension"
    ]
    table = chart_quadrature(endpoint_geometry[2], "upper", order=4, longitudes=5)
    field = np.random.default_rng(92).normal(size=(len(table["points"]), 3, 7))
    cross, block, forcing = work(dipole, table, field[..., :3], field[..., 3:])
    g, E, drive = boundary_electric(dipole, table["points"], field)
    D = np.einsum("pci,pcj,p->ij", g, E, table["weights"])
    np.testing.assert_allclose(cross, D[:3, 3:], atol=2e-14)
    np.testing.assert_allclose(cross.T, D[3:, :3], atol=2e-14)
    np.testing.assert_allclose(block, D[3:, 3:], atol=2e-14)
    np.testing.assert_allclose(
        forcing, np.einsum("pci,pc,p->i", g[..., 3:], drive, table["weights"]), atol=2e-14
    )


@pytest.mark.parametrize("reuse_after_solver_change", [False, True])
@pytest.mark.parametrize("continuation", [False, True])
def test_upper_refinement_driver_preserves_old_form_and_recouples(
    cap_refinement,
    endpoint_geometry,
    monkeypatch,
    tmp_path,
    reuse_after_solver_change,
    continuation,
):
    """Reproduce full assembly, including both old Hall cross terms."""
    from experiments.igrf.boundary_geometry import potential_boundary_modes
    from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature

    from tests.test_igrf_current_projection import dipole

    functions = runpy.run_path(str(Path(cap_refinement.__file__).with_name("upper_refinement.py")))
    main = functions["main"]
    geometry = endpoint_geometry[2]
    trial = dict(
        upper_potential_degree=2,
        upper_interface_longitude_degree=1,
        upper_interface_radial_degree=0,
        upper_interface_start=2,
        upper_potential_coordinates=np.eye(14),
        projection=np.empty((0, 0)),
    )
    table = chart_quadrature(geometry, "upper", order=12, longitudes=20, coordinate="endpoint_mu")

    def currents(g, t, h, **kwargs):
        x = t["points"] / OUTER
        return np.stack((x * x, x[:, [1, 2, 0]]), axis=-1)

    def work(trial, include_lower=True):
        potential = potential_boundary_modes(trial, geometry, table, None, lower=False)
        field = np.concatenate(
            (
                np.zeros((*potential.shape[:2], 2)),
                potential,
                currents(geometry, table, None),
                np.zeros((*potential.shape[:2], 1)),
            ),
            axis=-1,
        )
        g, E, drive = boundary_electric(dipole, table["points"], field)
        D = np.einsum("pci,pcj,p->ij", g, E, table["weights"], optimize=True)
        f = np.einsum("pci,pc,p->i", g, drive, table["weights"])
        # Independent lower load with Hall coupling; upper potentials
        # have no load there. One closed log source has none above.
        rows = np.r_[0, 1, len(D) - 3 : len(D)]
        rng = np.random.default_rng(592)
        A, Hall = rng.normal(size=(2, 5, 5))
        if include_lower:
            D[np.ix_(rows, rows)] += A.T @ A + np.eye(5) + Hall - Hall.T
        return D, f

    D, f = work(trial)
    h = {"trial_" + k: np.asarray(v) for k, v in trial.items()}
    h.update(current_amplitudes=np.eye(2), cap_longitude_degree=1, steady=np.linalg.solve(D, -f))
    reference, geom, output = (
        tmp_path / name for name in ("original.npz", "geometry.npz", "fine.npz")
    )
    np.savez(reference, **h, D=D, f=f)
    np.savez(geom, marker=1)
    parent = dict(
        sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        geometry=str(geom),
        physical_options={},
        work_rule=dict(longitudes=20, upper_order=12, source_order=8),
    )
    if continuation:
        preconditioner = tmp_path / "preconditioner.npz"
        # A deliberately imperfect lower block must not replace the
        # independently converged parent or its physical residual.
        D = D.copy()
        D[0, 0] += 2
        np.savez(preconditioner, **h, D=D, f=f)
        preconditioner.with_suffix(".json").write_text("{}")
        parts = reference.with_suffix(".parts")
        parts.mkdir()
        np.savez(parts / "step-0.npz", state=h["steady"], work=np.zeros_like(f))
        indices = np.arange(2, len(f) - 1)
        np.savez(
            parts / "upper-work.npz",
            indices=indices,
            D=work(trial, False)[0][np.ix_(indices, indices)],
            f=f[indices],
        )

        def digest(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        parent.update(
            complete_work_action=True,
            history=[dict(step=0)],
            physical_upper_work_rule=[12, 20, 8],
            work_checkpoints={str(parts / "step-0.npz"): digest(parts / "step-0.npz")},
            upper_work_sha256=digest(parts / "upper-work.npz"),
        )
    reference.with_suffix(".json").write_text(json.dumps(parent))
    monkeypatch.setitem(main.__globals__, "read_steady", lambda p: (h, geometry, parent))
    monkeypatch.setitem(main.__globals__, "igrf_snapshot", lambda: dipole)
    monkeypatch.setitem(main.__globals__, "upper_current_fields", currents)
    argv = [
        "upper_refinement",
        "--steady",
        str(reference),
        "--output",
        str(output),
        "--spaces",
        "2:1",
        "4:1",
        "2:3",
        "4:3",
        "--workers",
        "1",
    ]
    if continuation:
        argv.remove("4:1")
        argv.remove("2:3")
        argv += ["--preconditioner", str(preconditioner)]
    monkeypatch.setattr(sys, "argv", [*argv, "--prepare", "0"])
    main()
    part = output.with_suffix(".parts") / "longitude-000.npz"
    stamp = part.stat().st_mtime_ns
    if reuse_after_solver_change:
        producer = Path(main.__code__.co_filename)
        original = tmp_path / "original-producer.py"
        original.write_text(
            producer.read_text().replace("Enlarge the upper", "Expand the upper", 1)
        )
        manifest_path = part.parent / "inputs.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["provenance"][str(producer)] = hashlib.sha256(original.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
        argv += ["--preparation-source", str(original)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert part.stat().st_mtime_ns == stamp
    if continuation:
        with np.load(output) as saved:
            assert "D" not in saved and "f" not in saved
            fine = {
                k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")
            }
            state = saved["steady"]
        with np.load(output.with_name(output.stem + "-preconditioner.npz")) as saved:
            new_D, new_f = saved["D"], saved["f"]
            added = len(fine["upper_potential_coordinates"]) - 14
            kept = np.r_[np.arange(16), np.arange(16, len(f)) + added]
            new = np.arange(16, 16 + added)
            np.testing.assert_array_equal(new_D[np.ix_(kept, kept)], D)
            residual = np.zeros(len(new_f))
            residual[new] = new_D[np.ix_(new, kept)] @ h["steady"] + new_f[new]
            expected = -np.linalg.solve(new_D, residual)
            expected[kept] += h["steady"]
            np.testing.assert_allclose(state, expected, atol=1e-18)
            assert np.linalg.norm(new_D @ state + new_f) > 1e-8 * np.linalg.norm(new_f)
        with np.load(output.with_suffix(".parts") / "upper-work.npz") as saved:
            exact_D, exact_f = work(fine, False)
            ids = saved["indices"]
            np.testing.assert_allclose(saved["D"], exact_D[np.ix_(ids, ids)], atol=3e-14)
            np.testing.assert_allclose(saved["f"], exact_f[ids], atol=2e-20)
        report = json.loads(output.with_suffix(".json").read_text())
        assert not report["complete_work_action"] and not report["full_model_accepted"]
        return
    with np.load(output) as saved:
        fine = {k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")}
        expected_D, expected_f = work(fine)
        np.testing.assert_allclose(saved["D"], expected_D, atol=3e-14)
        np.testing.assert_allclose(saved["f"], expected_f, atol=2e-20)
        np.testing.assert_allclose(saved["D"] @ saved["steady"] + saved["f"], 0, atol=1e-19)
        added = len(fine["upper_potential_coordinates"]) - 14
        kept = np.r_[np.arange(16), np.arange(16, len(f)) + added]
        np.testing.assert_array_equal(saved["D"][np.ix_(kept, kept)], D)
    with np.load(output.with_suffix(".states.npz")) as batch:
        np.testing.assert_allclose(batch["states"][kept, 0], h["steady"], atol=1e-19)
        assert len(batch["cases"]) == 4


@pytest.mark.parametrize("change", ["solve", "integral", "coordinates", "trial"])
def test_upper_work_reuse_distinguishes_preparation_from_solve(cap_refinement, change):
    """A solver edit cannot authorize altered integration or fields."""
    path = Path(cap_refinement.__file__).with_name("upper_refinement.py")
    signature = runpy.run_path(str(path))["preparation_signature"]
    original = path.read_text()
    before, after = {
        "solve": ("rtol=2e-8, atol=1e-14", "rtol=1e-8, atol=1e-14"),
        "integral": ('weights = table["weights"]', 'weights = 2 * table["weights"]'),
        "coordinates": ("gradient * np.sqrt(weights)", "gradient * weights"),
        "trial": ("upper_potential_degree=maximum[0]", "upper_potential_degree=maximum[0] + 1"),
    }[change]
    assert before in original
    assert (signature(original) == signature(original.replace(before, after))) == (
        change == "solve"
    )


@pytest.mark.parametrize(
    "family,level", [("upper-degree", 8), ("upper-radial", 2), ("upper-longitude", 6)]
)
def test_upper_subspaces_preserve_scalar_and_gradient(
    cap_refinement, endpoint_geometry, family, level
):
    """Nested upper modes preserve scalar values and gradients."""
    from kompe import SHBasis
    from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
    from scripts.tools.check_igrf_source_solve import chart_quadrature
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    restrict = runpy.run_path(
        str(Path(cap_refinement.__file__).with_name("upper_closure_check.py"))
    )["restricted_space"]
    geometry = endpoint_geometry[2]
    table = chart_quadrature(geometry, "upper", order=3, longitudes=5)
    jac = tube_jacobian(geometry["cap"], table["labels"])[1]
    jac = jac[np.arange(len(jac)), :, table["leg"]]
    native = SHBasis(16, 16, legendre_method="scipy")
    count = native.coefficient_count + 6 * 25
    rng = np.random.default_rng(118)
    coordinates = np.eye(count) + rng.normal(size=(count, count)) / count
    h = dict(
        trial_upper_potential_coordinates=coordinates,
        trial_upper_interface_radial_degree=4,
        trial_upper_interface_start=3,
    )
    start, transform, error = restrict(h, family, level)
    assert start == 3 and error < 2e-14
    args = (table["points"], table["labels"], table["leg"], jac)
    fine = enriched_potential_traces(*args, native, interface_order=4, longitude_degree=12)
    coarse = enriched_potential_traces(
        *args,
        SHBasis(level, level, legendre_method="scipy") if family == "upper-degree" else native,
        interface_order=level if family == "upper-radial" else 4,
        longitude_degree=level if family == "upper-longitude" else 12,
    )
    for a, b in zip(fine, coarse, strict=True):
        np.testing.assert_allclose(a @ coordinates @ transform, b, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize(("longitude_degree", "cosine_only"), [(3, False), (5, False), (5, True)])
def test_closed_longitude_extension_preserves_all_old_fields(
    cap_refinement, longitude_degree, cosine_only
):
    """Fourier padding preserves caps, sheets and logarithmic FACs."""
    extend = runpy.run_path(
        str(Path(cap_refinement.__file__).with_name("closed_longitude_refinement.py"))
    )["extend_closed_longitudes"]
    p, m, closed_p, closed_m = 5, 3, 2, 2
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    rng = np.random.default_rng(780)
    raw = rng.normal(size=(3 * size + 2 * width, 10))
    closed = raw[:size].reshape(p + 1, width, -1)
    closed[closed_p + 1 :] = 0
    closed[:, 2 * closed_m + 1 :] = 0
    if cosine_only:
        closed[:, 2 * closed_m] = 0
    h = dict(
        current_amplitudes=raw,
        current_degree=np.array(p),
        current_longitude_degree=np.array(m),
        cap_coordinates=rng.normal(size=(6, 2)),
        closed_log_amplitudes=rng.normal(size=(5, 2)),
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(3),
        steady=rng.normal(size=17),
    )
    fine, extra, kept, added, degree, previous_m = extend(h, longitude_degree)
    assert (degree, previous_m) == (closed_p, closed_m)
    assert len(added) == (closed_p + 1) * 2 * (longitude_degree - closed_m)
    np.testing.assert_array_equal(np.sort(np.r_[kept, added]), np.arange(17 + len(added)))
    state = np.zeros(len(kept) + len(added))
    state[kept] = h["steady"]
    np.testing.assert_array_equal(state[:5], h["steady"][:5])
    np.testing.assert_array_equal(state[-2:], h["steady"][-2:])
    np.testing.assert_array_equal(fine["closed_log_amplitudes"], h["closed_log_amplitudes"])
    np.testing.assert_array_equal(fine["cap_coordinates"], h["cap_coordinates"])
    angle, v = np.array([0.03, 0.37, 1.2]), np.array([0.19, 1.4, 4.3])
    for region in ("closed", "cap", "sheet"):
        u = (
            INNER + (OUTER - INNER) * np.sin(angle) ** 2
            if region == "closed"
            else OUTER / np.cos(angle) ** 2
        )
        for leg in (0, 1):
            fields = []
            for trial, amplitudes in ((h, h["steady"]), (fine, state)):
                current = trial["current_amplitudes"] @ amplitudes[5:-2]
                nv = 2 * int(trial["current_longitude_degree"]) + 1
                n = (p + 1) * nv
                if region == "sheet":
                    coefficients = current[3 * n + leg * nv : 3 * n + (leg + 1) * nv]
                else:
                    start = 0 if region == "closed" else (leg + 1) * n
                    coefficients = current[start : start + n]
                fields.append(
                    source_profile(region, u, v, p, (nv - 1) // 2, cap_profile="grazing")
                    @ coefficients
                )
            np.testing.assert_allclose(fields[0], fields[1], atol=2e-12, rtol=2e-13)
    nv = 2 * int(fine["current_longitude_degree"]) + 1
    new_closed = extra[: (p + 1) * nv].reshape(p + 1, nv, -1)
    np.testing.assert_array_equal(new_closed[closed_p + 1 :], 0)
    np.testing.assert_array_equal(new_closed[:, : 2 * closed_m + 1], 0)
    np.testing.assert_array_equal(extra[(p + 1) * nv :], 0)
    np.testing.assert_array_equal(extra.T @ extra, np.eye(len(added)))
    np.testing.assert_array_equal(fine["current_amplitudes"][:, added - 5], extra)


@pytest.mark.parametrize("lower", [False, True])
def test_regional_source_block_retains_current_order_and_checks_hashes(
    cap_refinement, tmp_path, lower
):
    """Cached closed, lifted, cap and log fields keep their roles."""
    read = runpy.run_path(
        str(Path(cap_refinement.__file__).with_name("cap_longitude_refinement.py"))
    )["regional_source_block"]
    parts, closed_parts = tmp_path / "old", tmp_path / "closed"
    parts.mkdir()
    closed_parts.mkdir()
    rng = np.random.default_rng(821)
    points = rng.normal(size=(4, 3))
    points *= INNER / np.linalg.norm(points, axis=1)[:, None]
    current, extra = rng.normal(size=(4, 3, 5)), rng.normal(size=(4, 3, 2))
    lifting, log = rng.normal(size=(4, 3, 2)), rng.normal(size=(4, 3, 1))
    table = dict(
        points=points,
        labels=np.zeros((4, 3)),
        weights=np.ones(4),
        region=np.zeros(4),
        leg=np.zeros(4),
    )
    path = parts / f"{'lower' if lower else 'upper'}-000.npz"
    np.savez(
        path,
        **table,
        current_gradients=current,
        current_field=current,
        lifting_gradients=lifting,
        log_current=log,
    )
    added_path = closed_parts / "lower-000.npz"
    np.savez(added_path, current=extra)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, added_path)}
    lineage = dict(
        parts=parts,
        closed_parts=closed_parts,
        insertion=2,
        extra_closed=np.empty((1, 2)),
        parent=dict(provenance=provenance),
    )
    h = dict(coordinates=np.empty((1, 2)))
    result, fields, hashes = read(h, lineage, 0, lower=lower)
    expected = np.concatenate(
        (current[..., :2], extra if lower else np.zeros_like(extra), current[..., 2:]), axis=-1
    )
    if lower:
        expected[..., :2] += np.cross(points[..., None] / INNER, lifting, axis=1)
        expected = np.concatenate((expected, log), axis=-1)
    np.testing.assert_array_equal(fields, expected)
    for key in table:
        np.testing.assert_array_equal(result[key], table[key])
    assert hashes == {
        str(p): provenance[str(p)] for p in ((path, added_path) if lower else (path,))
    }
    if lower:
        np.savez(added_path, current=extra + 1)
        with pytest.raises(ValueError, match="Changed closed source"):
            read(h, lineage, 0, lower=lower)


@pytest.mark.parametrize(
    ("degree", "cap_m"), [(6, 3), (9, 3), (5, 8), (9, 8), (12, 8), (18, 12), (24, 12)]
)
def test_cap_refinement_preserves_old_sources_and_adds_balanced_modes(
    cap_refinement, endpoint_geometry, degree, cap_m
):
    """Compare alpha and sheet flux directly, not matrix dimensions."""
    geometry = endpoint_geometry[2]
    old_cap, _ = cap_refinement.cap_current_coordinates(geometry, 5, 3)
    new_cap, balance = cap_refinement.cap_current_coordinates(geometry, degree, cap_m)
    np.testing.assert_allclose(balance @ new_cap, 0, atol=2e-14)
    rng = np.random.default_rng(8721)
    Q = rng.normal(size=(350, 4))
    old, old_p, m = cap_refinement.refined_current_coordinates(Q, 5, 20, old_cap, 3)
    new, new_p, new_m = cap_refinement.refined_current_coordinates(Q, 5, 20, new_cap, cap_m)
    assert new_m == m
    keep, added = cap_refinement.cap_coordinate_indices(
        old.shape[1], (2, 7), (degree - 3, 2 * cap_m + 1)
    )
    np.testing.assert_array_equal(np.sort(np.r_[keep, added]), np.arange(new.shape[1]))
    assert len(added) == 2 * ((degree - 3) * (2 * cap_m + 1) - 14)
    amplitudes = rng.normal(size=(old.shape[1], 3))
    mapped = np.zeros((new.shape[1], 3))
    mapped[keep] = amplitudes
    angle = np.array([0.01, 0.3, 1.1])
    longitude = np.array([0.13, 1.4, 4.31])
    for region in ("closed", "cap"):
        u = (
            INNER + (OUTER - INNER) * np.sin(angle) ** 2
            if region == "closed"
            else OUTER / np.cos(angle) ** 2
        )
        for leg in (0, 1):
            fields = []
            for matrix, state, p in ((old, amplitudes, old_p), (new, mapped, new_p)):
                width = (p + 1) * (2 * m + 1)
                start = 0 if region == "closed" else (leg + 1) * width
                raw = matrix @ state
                fields.append(
                    source_profile(region, u, longitude, p, m, cap_profile="grazing")
                    @ raw[start : start + width]
                )
            np.testing.assert_allclose(fields[0], fields[1], atol=2e-11, rtol=1e-12)
    np.testing.assert_allclose(
        (old @ amplitudes)[-2 * (2 * m + 1) :], (new @ mapped)[-2 * (2 * m + 1) :], atol=1e-14
    )
    # Added modes neither carry a closed-line source nor a sheet.
    np.testing.assert_array_equal(new[: (new_p + 1) * (2 * m + 1), added], 0)
    np.testing.assert_array_equal(new[-2 * (2 * m + 1) :, added], 0)


@pytest.mark.parametrize(("degree", "m"), [(9, 8), (12, 12), (18, 12), (24, 12)])
@pytest.mark.parametrize("direct", [False, True])
def test_nested_cap_ladder_selects_complete_balanced_coordinates(
    cap_refinement, endpoint_geometry, degree, m, direct
):
    """Whole columns preserve source fields and scalars together."""
    path = Path(cap_refinement.__file__).with_name("cap_ladder.py")
    select = runpy.run_path(str(path))["nested_cap_space"]
    geometry = endpoint_geometry[2]
    cap, balance = cap_refinement.cap_current_coordinates(geometry, 24, 12)
    rng = np.random.default_rng(7163)
    Q = rng.normal(size=(350, 4))
    raw, p, raw_m = cap_refinement.refined_current_coordinates(Q, 5, 20, cap, 12)
    h = dict(
        cap_coordinates=cap,
        cap_balance=balance,
        cap_degree=np.array(24),
        cap_longitude_degree=np.array(12),
        current_degree=np.array(p),
        current_longitude_degree=np.array(raw_m),
        current_amplitudes=raw,
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(3),
        steady=rng.normal(size=5 + raw.shape[1]),
    )
    if direct:
        h["lower_source_representation"] = np.array("direct-green")
    else:
        for key in ("values", "slopes", "endpoints", "footprint_derivatives"):
            h["lower_current_" + key] = rng.normal(size=(7, raw.shape[1]))
    reduced, indices = select(h, degree, m)
    state = rng.normal(size=len(indices))
    embedded = np.zeros_like(h["steady"])
    embedded[indices] = state
    np.testing.assert_allclose(
        raw @ embedded[5:], reduced["current_amplitudes"] @ state[5:], atol=2e-13
    )
    if direct:
        assert str(reduced["lower_source_representation"]) == "direct-green"
        assert not any(key.startswith("lower_current_") for key in reduced)
    else:
        for key in ("values", "slopes", "endpoints", "footprint_derivatives"):
            name = "lower_current_" + key
            np.testing.assert_allclose(
                h[name] @ embedded[5:], reduced[name] @ state[5:], atol=2e-13
            )
    exact_cap = cap_refinement.cap_current_coordinates(geometry, degree, m)[0]
    np.testing.assert_allclose(reduced["cap_coordinates"], exact_cap, atol=2e-14)
    np.testing.assert_allclose(reduced["cap_balance"] @ reduced["cap_coordinates"], 0, atol=2e-14)


@pytest.mark.parametrize("solve_only", [False, True])
@pytest.mark.parametrize("assembled_work", [False, True])
@pytest.mark.parametrize("log_count", [0, 2])
def test_cap_ladder_resolves_each_direct_subspace(
    cap_refinement, tmp_path, monkeypatch, solve_only, assembled_work, log_count
):
    """Re-solve each subspace, rather than slicing the old solution."""
    main = runpy.run_path(str(Path(cap_refinement.__file__).with_name("cap_ladder.py")))["main"]
    rng = np.random.default_rng(2163)
    count = 14 + log_count
    matrix = rng.normal(size=(count, count))
    hall = rng.normal(size=(count, count))
    D = matrix.T @ matrix + np.eye(count) + hall - hall.T
    f = rng.normal(size=count)
    h = dict(
        cap_degree=np.array(6),
        cap_longitude_degree=np.array(0),
        cap_coordinates=np.eye(7)[:, 4:],
        current_amplitudes=np.eye(9),
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.eye(3),
        lower_source_representation=np.array("direct-green"),
        steady=np.full(count, 999.0),
    )
    if log_count:
        h["closed_log_amplitudes"] = rng.normal(size=(7, log_count))
        h["closed_log_steady_lifting"] = np.array(True)
    parent_path, geometry = tmp_path / "parent.npz", tmp_path / "geometry.npz"
    np.savez(parent_path, D=9 * np.eye(count) if assembled_work else D, f=f)
    parent_path.with_suffix(".json").write_text("{}")
    geometry.write_bytes(b"geometry not used by the algebraic subspace test")
    parent = dict(
        geometry=str(geometry),
        physical_options={},
        sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
    )
    monkeypatch.setitem(main.__globals__, "read_steady", lambda path: (h, {}, parent))
    commands = []
    monkeypatch.setattr(
        main.__globals__["subprocess"], "run", lambda command, **kw: commands.append(command)
    )
    command = [
        "cap_ladder",
        "--steady",
        str(parent_path),
        "--degrees",
        "4",
        "6",
        "--longitude-degree",
        "0",
        "--output-prefix",
        str(tmp_path / "nested"),
    ]
    if solve_only:
        command.append("--solve-only")
    if assembled_work:
        work = tmp_path / "direct.work.npz"
        np.savez(work, D=D, f=f)
        manifest = tmp_path / "direct.parts" / "inputs.json"
        manifest.parent.mkdir()
        manifest.write_text(
            json.dumps(
                dict(
                    options=dict(steady=str(parent_path), output=str(tmp_path / "direct.npz")),
                    provenance={str(parent_path): parent["sha256"]},
                )
            )
        )
        h["lower_current_values"] = np.ones((2, 9))
        h["H"] = np.eye(14)
        command.extend(("--assembled-work", str(work)))
    monkeypatch.setattr(sys, "argv", command)
    main()
    assert len(commands) == (0 if solve_only else 2)
    for degree in (4, 6):
        path = tmp_path / f"nested-p{degree}-m0.npz"
        report = json.loads(path.with_suffix(".json").read_text())
        assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert not report["dynamic_solve"] and not report["full_model_accepted"]
        with np.load(path) as saved:
            assert str(saved["lower_source_representation"]) == "direct-green"
            assert saved["D"][0, 0] == D[0, 0]
            np.testing.assert_allclose(saved["D"] @ saved["steady"], -saved["f"], atol=2e-14)
            assert len(saved["steady"]) == 8 + 2 * (degree - 3) + log_count
            if log_count:
                np.testing.assert_array_equal(
                    saved["closed_log_amplitudes"], h["closed_log_amplitudes"]
                )
                np.testing.assert_array_equal(
                    saved["D"][-log_count:, -log_count:], D[-log_count:, -log_count:]
                )
                assert saved["closed_log_steady_lifting"]
            assert "H" not in saved
            assert "lower_current_values" not in saved
