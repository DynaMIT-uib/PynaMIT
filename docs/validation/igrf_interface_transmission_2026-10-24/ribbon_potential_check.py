"""Refine only the lower potential in a saved closed-ribbon balance.

Keep the trajectory, electrical voltages and all other magnetic terms
unchanged. Compare uniform source-longitude summation with quadrature
centered on the physical ribbon. Keep footprints and gap contributions
separate; their sum, not a chosen component, replaces the old free flux.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_ribbon_observer import (
    lower_curve_flux,
    lower_source_flux,
    ribbon_loop,
    ribbon_path_parts,
)
from magnetic_fields import read_arrays
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import INNER, igrf_snapshot, read_steady
from weak_potential_energy import potential_sources


def main():
    """Check the same ribbon rates at independent integration rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--ribbons", type=Path, required=True)
    parser.add_argument(
        "--source-rule", type=int, nargs=3, required=True, metavar=("PANEL", "LONGITUDES", "TIED")
    )
    parser.add_argument("--relative-orders", type=int, nargs="+", default=[64, 96])
    parser.add_argument("--path-order", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}
    history, hr = read_arrays(args.history, provenance)
    baseline = json.loads(args.ribbons.read_text())
    if baseline["history_sha256"] != hr["sha256"]:
        parser.error("The ribbon and source observers must use the same trajectory.")
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different physical trial.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    times = sorted({row["time_s"] for row in baseline["rows"]})
    rates = history["rate"][[history["times"].tolist().index(t) for t in times]].T
    order, n, tied_order = args.source_rule
    p, _, q, _ = potential_sources(
        trial,
        geometry,
        rates[:lc],
        order=order,
        longitudes=n,
        degree=None,
        radial_source="continuous",
    )
    p, q = p.reshape(-1, n, 3), q.reshape(-1, n, len(times))
    y, _, s = lifting_sources(
        h, geometry, igrf_snapshot(), rates[first:], order=tied_order, longitudes=n
    )
    sources, charges = np.concatenate((p, y)), np.concatenate((q, s))
    intervals = int(trial["lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete=False,
        history_sha256=hr["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=[],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    for path in (
        args.ribbons,
        reference,
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_curve_flux.__code__.co_filename),
        Path(potential_sources.__code__.co_filename),
        Path(lifting_sources.__code__.co_filename),
    ):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    loops = sorted({(row["longitude"], tuple(row["apex_bounds"])) for row in baseline["rows"]})
    for longitude, bounds in loops:
        _, points, dl, labels = ribbon_loop(
            geometry, longitude, knots, args.path_order, with_labels=True, apex_bounds=bounds
        )
        segments = ribbon_path_parts(labels).ravel()
        for rule in [None, *args.relative_orders]:
            parts = []
            for part in range(3):
                selected = segments == part
                value = (
                    lower_source_flux(
                        points[selected],
                        dl[selected],
                        sources.reshape(-1, 3),
                        charges.reshape(-1, len(times)),
                        INNER,
                    )
                    if rule is None
                    else lower_curve_flux(
                        points[selected],
                        dl[selected],
                        sources,
                        charges,
                        INNER,
                        longitude,
                        order=rule,
                    )
                )
                parts.append(unit * value)
            parts = np.array(parts)
            for i, time in enumerate(times):
                old = next(
                    row
                    for row in baseline["rows"]
                    if (row["longitude"], tuple(row["apex_bounds"]), row["time_s"])
                    == (longitude, bounds, time)
                )
                value = parts[:, i].sum()
                report["rows"].append(
                    dict(
                        longitude=longitude,
                        apex_bounds=list(bounds),
                        time_s=time,
                        relative_order=rule,
                        lower_free_V=float(value),
                        oriented_footprints_and_gap_V=parts[:, i].tolist(),
                        previous_lower_free_V=old["lower_free_V"],
                        previous_defect_V=old["defect_V"],
                        defect_V=float(old["defect_V"] + value - old["lower_free_V"]),
                    )
                )
            report["elapsed_seconds"] = perf_counter() - started
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(
                "Potential ribbon",
                longitude,
                bounds,
                "relative order",
                rule,
                "residual mV",
                [1000 * row["defect_V"] for row in report["rows"][-len(times) :]],
                "seconds",
                round(report["elapsed_seconds"], 1),
                flush=True,
            )
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
