"""Measure Br on the joint lifted histories with independent controls.

The zero-normal current field contributes no normal boundary trace.
Both current-potential lifts do contribute: reconstruct the full lower
normal field from u_tilde+p_I*j and v_tilde+p_M*j. Project the actual
regional potential, not a saved normal-Faraday equation. No electric
field or temporal difference supplies this magnetic observable.

Keep the original C2 windows and frozen scales. Refine the regional
projection, normal-field cutoff and observer quadrature separately.
This CPU audit is not a claim about unresolved pointwise singularities.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_mage_observables import latitude_moments
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import footprint_test_grid
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def main():
    """Refine measurements of fixed magnetic histories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path)
    parser.add_argument("--normal-degrees", type=int, nargs=3, default=[2048, 4096, 5120])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if (
        min(args.normal_degrees) < 6
        or np.any(np.diff(args.normal_degrees) <= 0)
        or args.normal_degrees[-1] != 5120
    ):
        parser.error("Use three increasing normal-field degrees ending at the saved 5120 table.")
    started = perf_counter()
    root = Path("docs/validation")
    with np.load(args.histories) as saved:
        history = json.loads(str(saved["metadata_json"]))
        assert history["completed"]
        values = np.stack(
            [saved["_".join(map(str, row)) + "/state"] for row in history["levels"]], 1
        )
    geometry = Path(history.get("geometry", root / "mage_corrected_sector6_2026-10-07.npz"))
    pilot_path = root / "mage_observables_prepared_2026-10-07.json"
    table_path = Path(
        history.get(
            "boundary_table",
            "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz",
        )
    )
    with np.load(geometry) as saved:
        data = dict(saved)
    geometry_meta = json.loads(str(data["metadata_json"]))
    meta = geometry_meta["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    shape = values.shape[1:]
    values = values.reshape(len(values), -1)
    pilot = json.loads(pilot_path.read_text())
    np.testing.assert_array_equal(
        np.unique([row["time_seconds"] for row in history["samples"]]), pilot["times_seconds"]
    )
    U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
    extra_degrees = np.asarray(history.get("upper_harmonic_degrees", []), dtype=int)
    extra_orders = np.asarray(history.get("upper_harmonic_orders", []), dtype=int)
    assert extra_degrees.shape == extra_orders.shape
    assert len(values) == U + J + V + 2 + len(extra_degrees)
    assert np.all((extra_degrees > 192) & (extra_degrees <= 5120))
    assert np.all(abs(extra_orders) == 6)
    assert len(np.unique(np.stack((extra_degrees, extra_orders), axis=-1), axis=0)) == len(
        extra_degrees
    )
    m = 6
    currents = DipoleCurrentBasis(
        geometry_meta.get("current_degree", 32), m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    closed_degree = geometry_meta.get("closed_degree", 128)
    cap_degree = geometry_meta.get("cap_degree", 64)
    basis = SHBasis(5120, m)
    phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.stack([np.flatnonzero(phases == order) for order in (m, -m)], 1)
    n = np.arange(m, basis.max_degree + 1)
    legendre_rows = np.asarray(basis.index_pairs)[:, 1] == m
    full_labels = regional_state_orders(
        currents,
        closed_degree,
        cap_degree,
        SHBasis(192, m),
        currents.orders,
        equatorial=True,
        signed=True,
    )
    labels = full_labels[data["selected"]]
    lower_columns = [np.flatnonzero(labels[:U] == order) for order in (m, -m)]
    upper_count = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(full_labels) - upper_count)
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(m, m),
        closed_degree,
        cap_degree=cap_degree,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    with np.load(table_path) as saved:
        np.testing.assert_array_equal(
            saved["current_indices"], data["current_indices"][: len(saved["current_indices"])]
        )
        volume = saved["tangential"]
        p = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(saved["source_order"]),
            grazing_orders=currents.orders,
        )
        count = volume.shape[-1]
        columns = np.r_[
            np.arange(count), count + data["current_indices"][count:] - currents.coefficient_count
        ]
        traces = p[..., columns] @ values[U : U + J]
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    fixed = np.asarray(normal(traces))[0][rows]
    del p, traces, volume
    upper, _, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    cusp, _ = equatorial_quadratic_traces(basis, 192, m)
    cusp_start = U + J + V
    upper_field = (
        upper[rows] @ values[U + J : cusp_start] + cusp[rows] @ values[cusp_start : cusp_start + 2]
    )
    # Added upper SH potentials use the same exact solid-harmonic
    # continuation as the original upper trace. Even their very small
    # lower-boundary contribution is retained, not rounded to zero.
    upper_field[extra_degrees - m, (extra_orders < 0).astype(int)] += values[cusp_start + 2 :]
    fixed -= (n * (a / R) ** (n - 1))[:, None, None] * upper_field
    del upper, cusp, upper_field
    normal_factor = n / (2 * n + 1) * (n + 1 + n * (a / R) ** (2 * n + 1))
    projections = []
    manufactured_errors = []
    for order in (4096, 6144, 8192):
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        coefficients = np.zeros((len(n), 2, values.shape[-1]))
        manufactured = np.zeros(len(n))
        for first in range(0, grid.size, 128):
            part = slice(first, first + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            theta = np.deg2rad(points.theta)
            profiles = (
                gradient(points)[1][:, data["inner_indices"][lower_columns[1]]]
                * np.sin(theta)[:, None]
                / m
            )
            fields = np.stack([profiles @ values[ids] for ids in lower_columns], 1)
            L = np.asarray(basis.legendre(theta))[:, legendre_rows]
            weights = np.asarray(grid.area_weights[part]) / (2 * np.pi)
            coefficients += np.einsum("pn,pch,p->nch", L, fields, weights, optimize=True)
            manufactured += L.T @ (weights * L[:, 0])
        normalization = (2 * n + 1) / 4
        error = float(abs(manufactured * normalization - np.eye(1, len(n))[0]).max())
        assert error < 1e-10, error
        manufactured_errors.append(error)
        coefficients *= (normalization * normal_factor)[:, None, None]
        projections.append(coefficients + fixed)
        print("Br projection", order, error, perf_counter() - started, flush=True)
    # All three one-control paths share the same finest evaluation.
    cases = (
        [(q, 5120, 128) for q in (0, 1, 2)]
        + [(2, d, 128) for d in args.normal_degrees[:-1]]
        + [(2, 5120, q) for q in (64, 96)]
    )
    report = dict(
        completed=False,
        full_model_accepted=False,
        comparison_kind="re_solved_state_space_with_fixed_history_observer_refinement",
        scope=__doc__,
        levels=history["levels"],
        samples=history["samples"],
        fields=["B_r"],
        units=["T"],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        axes=["latitude_band", "phase", "refinement", "sample", "state"],
        projection_orders=[4096, 6144, 8192],
        normal_degrees=args.normal_degrees,
        observer_orders=[64, 96, 128],
        manufactured_projection_errors=manufactured_errors,
        increment_fraction=0.0025,
        uncertainty_fraction=0.0001,
        checks=[],
        sources=[],
        qualifications=[
            "Normal magnetic field only, not a full G2/G3 pass.",
            "Source/Green quadratures and a separately finer parent remain independent obligations.",
        ],
    )
    arrays = {"normal_coefficients": np.asarray(projections)}
    for width in (2.0, 5.0):
        original = [r for r in pilot["checks"] if r["half_width_degrees"] == width][-1]
        centres = original["centres_deg"]
        phase_ids = [original["phases"].index(p) for p in (m, -m)]
        with np.load(pilot_path.with_suffix(".npz")) as saved:
            scale = saved[f"{width}/phase_scale"][4][:, phase_ids]
        assert np.all(scale > 0)
        measurements = []
        for projection, degree, order in cases:
            selected = n <= degree
            coefficients = projections[projection][selected]

            def evaluate(points, selected=selected, coefficients=coefficients):
                L = np.asarray(basis.legendre(np.deg2rad(points.theta)))[:, legendre_rows][
                    :, selected
                ]
                return (np.einsum("pn,nch->pch", L, coefficients, optimize=True) * np.pi / 4)[None]

            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=0,
                quadrature_order=order,
                band_half_width_degrees=width,
                extra_colatitudes=centres[2:],
            )
            field, _ = latitude_moments(grid, centres, width, 0, evaluate)
            field = field[0, :, 0].reshape((len(centres), 2) + shape)
            field = np.concatenate((field, field[..., 1:] - field[..., :1]), -1)
            measurements.append(field)
            arrays[f"{width}/{projection}_{degree}_{order}"] = field
            print(
                "Br observer",
                width,
                projection,
                degree,
                order,
                perf_counter() - started,
                flush=True,
            )
        controls = [
            np.asarray([measurements[i] for i in ids]) for ids in ([0, 1, 2], [3, 4, 2], [5, 6, 2])
        ]
        uncertainty = np.sum([abs(np.diff(path, axis=0)).max(axis=0) for path in controls], axis=0)
        increments = abs(np.diff(measurements[2], axis=2))
        pair_error = uncertainty[:, :, :-1] + uncertainty[:, :, 1:]
        denominator = scale[..., None, None, :]
        passed = increments + pair_error <= 0.0025 * denominator
        precise = uncertainty <= 0.0001 * denominator
        arrays[f"{width}/frozen_scale"] = scale
        arrays[f"{width}/uncertainty"] = uncertainty
        arrays[f"{width}/increments"] = increments
        arrays[f"{width}/increment_passed"] = passed
        arrays[f"{width}/uncertainty_passed"] = precise
        report["checks"].append(
            dict(
                half_width_degrees=width,
                centres_deg=centres,
                maximum_increment_plus_uncertainty_fractions=(
                    (increments + pair_error) / denominator
                )
                .max(axis=(0, 1, 3, 4))
                .tolist(),
                maximum_uncertainty_fraction=float((uncertainty / denominator).max()),
                diagnostic_control_maximum_fractions={
                    name: float((abs(np.diff(path, axis=0)).max(axis=0) / denominator).max())
                    for name, path in zip(
                        ("projection", "normal_degree", "observer"), controls, strict=True
                    )
                },
                all_increments_pass=bool(passed.all()),
                all_diagnostic_controls_pass=bool(precise.all()),
                increment_measurements=passed.size,
                failed_increment_measurements=int(np.count_nonzero(~passed)),
            )
        )
    for path in (
        args.histories,
        geometry,
        table_path,
        pilot_path,
        pilot_path.with_suffix(".npz"),
        Path(__file__),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_current_boundary.py"),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_normal_trace.py"),
        Path("scripts/tools/check_mage_observables.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    print(json.dumps(report["checks"]), flush=True)


if __name__ == "__main__":
    main()
