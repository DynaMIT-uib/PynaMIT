"""Compare magnetic steady FACs with independent voltage/current solves.

The magnetic state transports alpha and its sheet measures; the voltage
reference solves current continuity after imposing steady ideal electric
mapping. Compare their integrated currents on identical finite patches.
Two reference resolutions estimate sensitivity, not an exact bound.
Neither automatic current transport nor imposed voltage mapping counts
as independent validation. No new solve, fit, or dynamic claim is made.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_conjugacy_check import patch_currents
from kompe.constants import MU0
from lower_work_fields import digest
from patch_grid import patch_grid
from potential_space_check import normal_current_flux
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_voltage import read_reference, solved_fields, voltage
from volume_sources import saved_current_coordinates


def resolved_patch_currents(h, geometry, states, references, voltages):
    """Check the same finite scales as the coupled ribbon study.

    Split every voltage-reference knot before integrating its current.
    The saved narrow near-interface patches remain a separate check.
    Return outward radial currents, including any represented sheets.
    """
    native = np.arange(1, int(h["trial_lower_interface_intervals"])) / int(
        h["trial_lower_interface_intervals"]
    )
    reference_knots = np.unique(
        np.concatenate(
            [np.arange(1, r["space"]["intervals"]) / r["space"]["intervals"] for r in references]
        )
    )
    knots = (
        np.unique(np.r_[native, h["trial_lower_closed_knots"], reference_knots]),
        np.unique(
            np.r_[
                native,
                h.get("trial_lower_cap_knots", ()),
                np.sqrt(reference_knots * (2 - reference_knots)),
            ]
        ),
    )
    field = igrf_snapshot()
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    rows = []
    for region, bounds in (
        ("closed", [1.425, 1.4875]),
        ("cap", [1.5125, 1.575]),
        ("crossing", [1.4875, 1.5125]),
    ):
        for v in (0.7, 4.6):
            vbounds = (v - np.pi / 48, v + np.pi / 48)
            for leg in (0, 1):
                reference_flows = []
                for order in (12, 24):
                    table, dl, incidence, _ = patch_grid(
                        geometry, leg, bounds, vbounds, knots, order=order
                    )
                    normal = table["points"] / INNER
                    tangents = dl * incidence[:, :1]
                    outward = np.cross(tangents, normal)
                    J = table["surface_jacobian"][0]
                    orientation = np.sign(normal[0] @ np.cross(J[0], J[1]))
                    flows = []
                    for ref, state in zip(references, voltages, strict=True):
                        flow = 0.0
                        for start in range(0, len(normal), 64):
                            sl = slice(start, start + 64)
                            sample = {key: value[sl] for key, value in table.items()}
                            _, K = solved_fields(
                                field,
                                geometry,
                                state,
                                sample,
                                ref["space"],
                                lower=True,
                                drive=voltage.benchmark_drive,
                            )
                            flow += np.einsum("pc,pc->", K, outward[sl])
                        flows.append(float(-orientation * unit * flow))
                    reference_flows.append(flows)
                actual = np.array(
                    [
                        orientation
                        * unit
                        * normal_current_flux(
                            dict(h, steady=state), geometry, leg, bounds, vbounds, order=48
                        )
                        for state in states.T
                    ]
                )
                rows.append(
                    dict(
                        region=region,
                        leg=leg,
                        longitude=v,
                        apex_bounds=bounds,
                        longitude_bounds=vbounds,
                        perimeter_m=float(
                            np.linalg.norm(tangents, axis=1).sum() * REFERENCE_RADIUS_M
                        ),
                        magnetic_A=actual.sum(axis=1).tolist(),
                        magnetic_volume_A=actual[:, 0].tolist(),
                        magnetic_sheet_A=actual[:, 1].tolist(),
                        reference_A=reference_flows[1][-1],
                        reference_coarse_A=reference_flows[1][0],
                        reference_order12_A=reference_flows[0][-1],
                    )
                )
    return rows


def main():
    """Observe saved physical states, preserving their provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--steady", type=Path, nargs="+")
    source.add_argument("--coordinated", type=Path, help="Coordinated report or saved states.npz.")
    parser.add_argument("--voltage", type=Path, nargs=2, required=True)
    parser.add_argument(
        "--cell-reference", type=Path, help="Reuse independent finite-cell currents."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    paths = [Path(__file__), Path(patch_currents.__code__.co_filename)]
    if args.coordinated:
        checkpoint = args.coordinated.suffix == ".npz"
        report_path = args.coordinated.parent / "inputs.json" if checkpoint else args.coordinated
        batch = json.loads(report_path.read_text())
        carrier = Path(batch["options"]["steady"])
        h, geometry, parent = read_steady(carrier)
        state_path = args.coordinated if checkpoint else Path(batch["states"])
        if checkpoint:
            for path, expected in batch["provenance"].items():
                if digest(Path(path)) != expected:
                    parser.error(f"Changed coordinated preparation: {path}")
        elif (
            batch["reference_sha256"] != parent["sha256"]
            or digest(state_path) != batch["states_sha256"]
        ):
            parser.error("Changed coupled states or carrier coordinates.")
        with np.load(state_path) as saved:
            states = saved["states"]
            cases = json.loads(str(saved["cases"])) if checkpoint else batch["cases"]
        names = [case["name"] for case in cases]
        paths += [report_path, state_path, carrier, carrier.with_suffix(".json")]
    else:
        h, geometry, parent = read_steady(args.steady[0])
        states = []
        for path in args.steady:
            other, _, report = read_steady(path)
            if (
                set(other) != set(h)
                or report["provenance"][report["geometry"]]
                != parent["provenance"][parent["geometry"]]
            ):
                parser.error("Use identical physical coordinates and geometry.")
            for key in h:
                if key != "steady":
                    np.testing.assert_array_equal(other[key], h[key], err_msg=key)
            states.append(other["steady"])
            paths += [path, path.with_suffix(".json")]
        states = np.column_stack(states)
        names = [str(path) for path in args.steady]
    references, voltages = [], []
    for path in args.voltage:
        report = json.loads(path.read_text())
        arrays = path.with_suffix(".npz")
        reference = read_reference(path, parent["provenance"][parent["geometry"]])
        references.append(report)
        voltages.append(reference["state"])
        paths += [path, arrays]
    paths += [Path(parent["geometry"]), *sorted(Path("scripts/tools").glob("check_igrf_*.py"))]
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in ("potential_space_check", "patch_grid", "steady_check")
    ]
    paths += [Path(f.__code__.co_filename) for f in (solved_fields, saved_current_coordinates)]
    paths += [Path(voltage.__file__)]
    cell_reference = None
    if args.cell_reference:
        from closed_current_approximation import current_cell_modes

        cell_reference = json.loads(args.cell_reference.read_text())
        arrays = args.cell_reference.with_suffix(".npz")
        if (
            digest(arrays) != cell_reference["sha256"]
            or cell_reference["options"]["voltage"] != [str(p) for p in args.voltage]
            or cell_reference["provenance"][parent["geometry"]]
            != parent["provenance"][parent["geometry"]]
        ):
            parser.error("Cell currents must use these references and geometry.")
        for path in args.voltage:
            if cell_reference["provenance"][str(path)] != digest(path):
                parser.error("Changed cell-current reference.")
        paths += [args.cell_reference, arrays, Path(current_cell_modes.__code__.co_filename)]
    provenance = {str(path): digest(path) for path in paths}
    rows, summary = patch_currents(h, geometry, states, references)
    resolved = resolved_patch_currents(h, geometry, states, references, voltages)
    cells = None
    if cell_reference:
        with np.load(args.cell_reference.with_suffix(".npz")) as saved:
            angles, reference = saved["angles"], saved["reference"]
        rule = cell_reference["options"]
        m, lm = int(h["current_longitude_degree"]), int(h["closed_log_longitude_degree"])
        p = int(h["current_degree"])
        size = (p + 1) * (2 * m + 1)
        first = (
            int(h["trial_upper_interface_start"])
            + h["trial_upper_potential_coordinates"].shape[-1]
        )
        regular, logarithmic = saved_current_coordinates(h)
        coefficients = np.concatenate(
            (regular[:size] @ states[first:], logarithmic @ states[first:])
        )
        modes = current_cell_modes(
            geometry, angles, rule["longitudes"], p, m, lm, order=rule["order"]
        )
        target = (reference[-1, 0] - reference[-1, 1]) / 2
        unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
        errors = (modes @ coefficients - target[..., None]) * unit
        cells = dict(
            error_rms_A=np.sqrt(np.mean(errors**2, axis=(0, 1))).tolist(),
            radial_cell_error_rms_A=np.sqrt(np.mean(errors**2, axis=1)).tolist(),
            apex_edges=(INNER + (OUTER - INNER) * np.sin(angles) ** 2).tolist(),
            reference_rms_A=cell_reference["reference_rms_A"],
            reference_change_rms_A=cell_reference["reference_change_rms_A"],
            endpoint_mismatch_rms_A=cell_reference["endpoint_mismatch_rms_A"],
            apex_bounds=cell_reference["apex_bounds"],
        )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed current-comparison input: {path}")
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        cases=names,
        rows=rows,
        summary=summary,
        resolved_patches=resolved,
        finite_cells=cells,
        options={
            key: [str(p) for p in value]
            if isinstance(value, list)
            else str(value)
            if isinstance(value, Path)
            else value
            for key, value in vars(args).items()
        },
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
