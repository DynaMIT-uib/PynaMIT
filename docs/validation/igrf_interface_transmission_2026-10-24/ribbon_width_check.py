"""Faraday balance of a unit-current bundle of complete closed loops.

Uniformly distribute the observer current in field-line apex longitude
at fixed bounding apex radii. Superpose entire physical loops, not just
their FACs: each keeps both signed ionospheric return arcs. Linearity
then gives the work and flux of the bundle by averaging those terms
separately. The RMS of *individual* defects is not the bundle defect;
we report it to distinguish local agreement from signed cancellation.
No current is projected into the solver's trial space.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import simpson

MAGNETIC_TERMS = (
    "lower_free_V",
    "toroidal_V",
    "poloidal_free_V",
    "upper_image_V",
    "remaining_regular_V",
)
TERMS = ("start_V", "end_V", *MAGNETIC_TERMS, "initial_voltage_difference_V")


def longitude_mean(values, grid):
    """Mean per unit apex longitude; one node is the pencil loop."""
    v = np.asarray(values)
    return simpson(v, x=grid, axis=0) / (grid[-1] - grid[0]) if len(grid) > 1 else v[0]


def bundle_work(rows, center, width, spacing):
    """Integrate loop work and its variation across the band."""
    if width < 0 or spacing <= 0:
        raise ValueError("Use a nonnegative width and positive spacing.")
    n = round(width / (2 * spacing))
    if not np.isclose(width, 2 * n * spacing, atol=1e-12, rtol=0):
        raise ValueError("Both edges and the center must be on the observation grid.")
    grid = center + np.arange(-n, n + 1) * spacing
    vs = np.array([r["longitude"] for r in rows])
    indices = []
    for v in grid:
        found = np.flatnonzero(np.abs(vs - v) < 1e-12)
        if len(found) != 1:
            raise ValueError(f"Expected exactly one complete loop at longitude {v:g}.")
        indices.append(found.item())
    samples = [rows[i] for i in indices]

    def mean(values):
        return longitude_mean(values, grid)

    parts = {key: mean([r[key] for r in samples]) for key in TERMS}
    voltage = parts["end_V"] - parts["start_V"]
    flux = sum(parts[key] for key in MAGNETIC_TERMS)
    defects = np.array([r["defect_V"] for r in samples])
    voltages = np.array([r["end_V"] - r["start_V"] for r in samples])
    np.testing.assert_allclose(flux + voltage, mean(defects), atol=1e-11, rtol=1e-12)
    return dict(
        longitude_width_rad=width,
        loop_count=len(grid),
        footprint_transverse_width_km=width
        * mean([r["footprint_transverse_km_per_rad"] for r in samples]),
        voltage_V=voltage,
        flux_rate_V=flux,
        bundle_defect_V=voltage + flux,
        single_loop_rms_V=np.sqrt(mean(defects**2)),
        voltage_difference_rms_V=np.sqrt(mean(voltages**2)),
        single_loop_range_V=[np.min(defects), np.max(defects)],
        mean_absolute_loop_defect_V=mean(abs(defects)),
        terms=parts,
    )


def sheet_voltage_control(sheet, v, base, time, center, width, direct_voltage):
    """Compare independent leg voltages before and after averaging."""
    selected = abs(v - center) <= width / 2 + 1e-12
    vs = v[selected]
    # Compare independent physical observers first on the
    # very same loops, before refining the angular average.
    coarse, fine = (
        np.asarray(s["leg_voltage_V"])[:, selected, s["times"].index(time)] for s in sheet
    )
    voltage = fine[1] - fine[0]
    raw = sorted(
        (r for r in base if abs(r["longitude"] - center) <= width / 2 + 1e-12),
        key=lambda r: r["longitude"],
    )
    vb = np.array([r["longitude"] for r in raw])
    j = np.argmin(abs(vb[:, None] - vs), axis=1)
    np.testing.assert_allclose(vs[j], vb, rtol=0, atol=1e-12)
    n1, n2 = abs(vs[[0, -1]] - center)
    np.testing.assert_allclose([n1, n2], width / 2, atol=1e-12, rtol=0)
    E_base = np.array([[r["start_V"], r["end_V"]] for r in raw]).T

    return dict(
        finer_voltage=longitude_mean(voltage, vs),
        coarse_to_fine_change=longitude_mean(voltage - (coarse[1] - coarse[0]), vs),
        change_at_matched_longitudes=longitude_mean(voltage[j], vb) - direct_voltage,
        fine_grid_increment=longitude_mean(voltage, vs) - longitude_mean(voltage[j], vb),
        max_abs_individual_leg_difference=np.max(abs(fine[:, j] - E_base), axis=1),
    )


def split_balance(split_rows, full, time, center, bounds, rule_name):
    """Rejoin the subribbons, retaining the sign of the shared side."""
    pieces = sorted(
        (r for r in split_rows if r["time_s"] == time), key=lambda r: r["apex_bounds"][0]
    )
    (nearer_equator, nearer_separator) = pieces
    np.testing.assert_allclose(
        [nearer_equator["apex_bounds"][0], nearer_separator["apex_bounds"][1]],
        bounds,
        atol=1e-14,
        rtol=0,
    )

    if (
        any(r["longitude"] != center for r in pieces)
        or nearer_equator["apex_bounds"][1] != nearer_separator["apex_bounds"][0]
    ):
        raise ValueError("The subribbons must share one side at the center longitude.")
    remainder = {
        k: sum(r[k] for r in pieces) - full[k]
        for k in (*TERMS, "voltage_difference_V", "flux_rate_V", "defect_V")
    }
    return dict(
        time_s=time,
        rule=rule_name,
        pieces=[
            {
                k: r[k]
                for k in (
                    "apex_bounds",
                    "start_V",
                    "end_V",
                    "voltage_difference_V",
                    "flux_rate_V",
                    "defect_V",
                    "initial_voltage_difference_V",
                )
            }
            for r in pieces
        ],
        rejoined_minus_whole_V=remainder,
    )


def main():
    """Separate angular sampling from field quadrature."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--refined", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--center-halves",
        type=Path,
        nargs=2,
        metavar=("BASE", "REFINED"),
        help="Independent center-line subribbons at both field rules.",
    )
    parser.add_argument(
        "--sheet-controls",
        type=Path,
        nargs=2,
        metavar=("COARSE", "FINE"),
        help="Independent two-leg sheet voltages on a finer longitude grid.",
    )
    parser.add_argument("--center", type=float, required=True)
    parser.add_argument(
        "--footprints", type=Path, required=True, help="Traced arc geometry and trial metadata."
    )
    parser.add_argument("--widths", type=float, nargs="+", required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output.")
    provenance = {}
    datasets = []
    histories = set()
    manifest = []
    for paths in (args.samples, args.refined):
        rows = []
        rules = set()
        for path in paths:
            data = path.read_bytes()
            provenance[path.name] = hashlib.sha256(data).hexdigest()
            report = json.loads(data)
            histories.add(report["history_sha256"])
            rules.add(
                tuple(
                    tuple(report[k])
                    for k in ("scalar_rule", "toroidal_rule", "poloidal_rule", "electric_rule")
                )
            )
            rows.extend(report["rows"])
        (rule,) = rules
        manifest.append(rule)
        datasets.append(rows)
    (history,) = histories
    if any(
        a >= b
        for original, refined in zip(*manifest, strict=True)
        for a, b in zip(original, refined, strict=True)
    ):
        parser.error("The refined field rule must increase each quadrature order.")
    (intervals,) = {r["intervals"] for dataset in datasets for r in dataset}
    content = args.footprints.read_bytes()
    footprint = json.loads(content)
    provenance[args.footprints.name] = hashlib.sha256(content).hexdigest()
    if footprint["history_sha256"] != history:
        parser.error("The footprint geometry must refer to the same trajectory.")
    # Some initial raw reports labelled the shared storage degree as
    # the closed degree. The verified reference defines the trial.
    trial = dict(
        lower_intervals=intervals,
        closed_FAC_degree=footprint["closed_degree"],
        raw_report_degree_labels=sorted({r["closed_degree"] for d in datasets for r in d}),
    )
    times, check_times = ({r["time_s"] for r in dataset} for dataset in datasets)
    if times != check_times:
        parser.error("The same times are required in both rule sets.")
    sheet = []
    for path in args.sheet_controls or ():
        data = path.read_bytes()
        provenance[path.name] = hashlib.sha256(data).hexdigest()
        s = json.loads(data)
        if s["history_sha256"] != history or set(s["times"]) != times:
            parser.error("Independent voltages require the identical trajectory and times.")
        sheet.append(s)
    if sheet:
        np.testing.assert_array_equal(sheet[0]["longitudes"], sheet[1]["longitudes"])
        v = np.array(sheet[0]["longitudes"])
        if np.any(np.diff(v) <= 0):
            parser.error("Sheet voltage samples must be ordered.")
    result = []
    for time in sorted(times):
        base, fine = ([r for r in dataset if r["time_s"] == time] for dataset in datasets)
        for width in args.widths:
            row = bundle_work(base, args.center, width, args.spacing)
            coarse = bundle_work(base, args.center, width, 2 * args.spacing)
            check = bundle_work(fine, args.center, width, 2 * args.spacing)
            result.append(
                dict(
                    time_s=time,
                    **row,
                    coarser_angular=coarse,
                    refined_fields_on_coarser_grid=check,
                    angular_change_V=row["bundle_defect_V"] - coarse["bundle_defect_V"],
                    field_rule_change_V=check["bundle_defect_V"] - coarse["bundle_defect_V"],
                )
            )
            if sheet:
                result[-1]["independent_sheet_control_V"] = sheet_voltage_control(
                    sheet, v, base, time, args.center, width, row["voltage_V"]
                )
    splits = []
    for method, path in enumerate(args.center_halves or ()):
        data = path.read_bytes()
        provenance[path.name] = hashlib.sha256(data).hexdigest()
        s = json.loads(data)
        rule = tuple(
            tuple(s[k]) for k in ("scalar_rule", "toroidal_rule", "poloidal_rule", "electric_rule")
        )
        if s["history_sha256"] != history or rule != manifest[method]:
            parser.error("Compare splits on the same trajectory and field quadrature.")
        for time in sorted(times):
            (full,) = [
                r
                for r in datasets[method]
                if r["time_s"] == time and r["longitude"] == args.center
            ]
            splits.append(
                split_balance(
                    s["rows"],
                    full,
                    time,
                    args.center,
                    footprint["apex_bounds_reference_radii"],
                    ("base", "refined")[method],
                )
            )
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=history,
                trial=trial,
                center_rad=args.center,
                footprint_arcs=footprint["rows"],
                angular_spacing_rad=args.spacing,
                field_rules=manifest,
                rows=result,
                center_subribbons=splits,
                description=__doc__,
                arguments=sys.argv[1:],
                input_sha256=provenance,
                full_model_accepted=False,
                executed_source=Path(__file__).read_text(),
            ),
            default=lambda a: a.tolist(),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for row in result:
        print(
            row["time_s"],
            row["longitude_width_rad"],
            "signed / RMS (mV):",
            1000 * np.array([row["bundle_defect_V"], row["single_loop_rms_V"]]),
        )


if __name__ == "__main__":
    main()
