"""Isolate longitude sampling of fixed potential tests and rates.

Save the actual weighted source curves, before pairing them. Comparing
their Fourier interpolants separates source evaluation/differentiation
from the periodic kernel quadrature. No state or physical space changes.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from magnetic_fields import read_fields
from potential_source_energy import lifting_sources
from scipy.signal import resample
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import igrf_snapshot
from weak_potential_energy import potential_sources


def main():
    """Compare source samples on the same periodic grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--columns", type=int, nargs="+", required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--tied-source-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.output, *(args.output.with_suffix(f".n{n}.npz") for n in args.longitudes)]
    if any(p.exists() for p in paths):
        parser.error("Preserve previous controls; use a fresh output.")
    provenance = {}
    h, fields = read_fields(args.fields, provenance)
    history = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != history["sha256"] or any(
        history[k] != fields[k] for k in ("reference_sha256", "geometry_sha256")
    ):
        parser.error("Fields and history must use identical physical coordinates.")
    provenance[str(args.history)] = digest
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    first_current = count + trial["upper_potential_coordinates"].shape[-1]
    with np.load(args.history) as saved:
        selected = np.flatnonzero(saved["times"] == args.time)
        if len(selected) != 1:
            parser.error("Select an existing trajectory sample.")
        rate = saved["rate"][selected[0]]
    amplitudes = np.zeros((count, len(args.columns) + 1))
    amplitudes[args.columns, np.arange(len(args.columns))] = 1
    amplitudes[:, -1] = rate[:count]
    geometry = load_tube_geometry(fields["geometry"])
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        rules=[],
    )
    previous = None
    for n in args.longitudes:
        started = perf_counter()
        p, t, q, _ = potential_sources(
            trial,
            geometry,
            amplitudes,
            order=args.order,
            longitudes=n,
            degree=1,
            radial_source="continuous",
        )
        free = p.reshape(-1, n, 3), t.reshape(-1, n, 3), q.reshape(-1, n, len(args.columns) + 1)
        tied = lifting_sources(
            h,
            geometry,
            igrf_snapshot(),
            rate[first_current:, None],
            order=args.tied_source_order,
            longitudes=n,
        )
        arrays = dict(zip(("free_points", "free_tangents", "free_charges"), free, strict=True))
        arrays.update(zip(("tied_points", "tied_tangents", "tied_charges"), tied, strict=True))
        path = args.output.with_suffix(f".n{n}.npz")
        np.savez_compressed(path, **arrays)
        row = dict(longitudes=n, file=str(path), seconds=perf_counter() - started, comparisons={})
        for name, values in arrays.items():
            # Remove dv to compare the same density on different grids.
            density = values * n / (2 * np.pi) if "charges" in name else values
            spectrum = np.fft.rfft(density, axis=1) / n
            tail = np.linalg.norm(spectrum[:, n // 4 :], axis=(0, 1))
            norm = np.linalg.norm(spectrum, axis=(0, 1))
            entry = dict(relative_upper_half_spectrum=(tail / norm).tolist())
            if previous is not None:
                old_n, old = previous
                before = old[name] * old_n / (2 * np.pi) if "charges" in name else old[name]
                difference = density - resample(before, n, axis=1)
                entry["relative_previous_difference"] = (
                    np.linalg.norm(difference, axis=(0, 1)) / np.linalg.norm(density, axis=(0, 1))
                ).tolist()
                entry["largest_difference_curve"] = np.argmax(
                    np.linalg.norm(difference, axis=1), axis=0
                ).tolist()
            row["comparisons"][name] = entry
        previous = n, arrays
        report["rules"].append(row)
        print(json.dumps(row), flush=True)
        for path in (
            Path(__file__),
            Path(__file__).with_name("weak_potential_energy.py"),
            Path(__file__).with_name("potential_source_energy.py"),
        ):
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
