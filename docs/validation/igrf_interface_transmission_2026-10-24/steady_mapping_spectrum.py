"""Resolve a steady endpoint-voltage defect into longitude modes.

Compare E.dX at both ends of the SAME field line, in the common
apex-radius/longitude coordinates (u,v). Closed lines compare the two
ionospheres; cap lines compare the upper load and one ionosphere.
Nested observation rules test Fourier sampling without changing the
solved state. This diagnoses representation error, not energy or
dynamic acceptance. Fourier analysis does not modify either field.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from patch_grid import surface_coordinates
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady, tube_jacobian


def endpoint_tables(geometry, apex_radius, longitudes, *, cap_leg):
    """Endpoint positions and common-coordinate tangents."""
    u, v = np.broadcast_arrays(apex_radius, longitudes)
    if not INNER < apex_radius or apex_radius == OUTER:
        raise ValueError("Choose an interior closed or cap ring, not the separator.")
    if apex_radius < OUTER:
        return tuple(surface_coordinates(geometry, leg, u, v) for leg in (0, 1))
    lower, du, dv = surface_coordinates(geometry, cap_leg, u, v)
    labels = lower["labels"].copy()
    labels[:, 2] = 0
    points, jacobian = tube_jacobian(geometry["cap"], labels)
    angle = labels[:, 0]
    da_du = OUTER / apex_radius**2 / (2 * np.sin(angle) * np.cos(angle))
    upper = dict(
        lower, points=points[:, cap_leg], labels=labels, surface_jacobian=jacobian[:, :2, cap_leg]
    )
    return (
        (upper, jacobian[:, 0, cap_leg] * da_du[:, None], jacobian[:, 1, cap_leg]),
        (lower, du, dv),
    )


def fourier_summary(covectors, cutoff):
    """Nested periodic spectra with Parseval-normalized powers."""
    count = len(covectors)
    records, coefficients = [], {}
    for samples in (count // 2, count):
        values = covectors[:: count // samples]
        coefficients[samples] = np.fft.rfft(values, axis=0) / samples
        power = abs(coefficients[samples]) ** 2
        power[1:-1] *= 2
        total = power.sum(axis=0)
        records.append(
            dict(
                samples=samples,
                covector_rms=np.sqrt(np.mean(values**2, axis=0)).tolist(),
                mode_power=power.tolist(),
                fraction_above_current_cutoff=np.divide(
                    power[cutoff + 1 :].sum(axis=0),
                    total,
                    out=np.zeros_like(total),
                    where=total != 0,
                ).tolist(),
            )
        )
    # Exclude the coarse Nyquist mode, whose two signs are aliased.
    stop = count // 4
    difference = coefficients[count][:stop] - coefficients[count // 2][:stop]
    norm = np.linalg.norm(coefficients[count][:stop])
    change = np.linalg.norm(difference)
    return records, float(change / norm if norm else change)


def main():
    """Evaluate both loads and diagnose the mapping defect."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--spatial-report",
        type=Path,
        help="Prepared or completed steady_spatial_check report; evaluate its coupled states together.",
    )
    parser.add_argument(
        "--apex-offset", type=float, required=True, help="u-R_upper, in Earth radii."
    )
    parser.add_argument("--cap-leg", type=int, choices=(0, 1), default=1)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 8 or args.samples % 4 or args.workers < 1 or args.source_order < 2:
        parser.error("Use a multiple of four samples, positive workers and source order >=2.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    states, cases = None, None
    if args.spatial_report is not None:
        spatial = json.loads(args.spatial_report.read_text())
        state_path = args.spatial_report.with_suffix(".npz")
        if (
            spatial["reference_sha256"] != parent["sha256"]
            or hashlib.sha256(state_path.read_bytes()).hexdigest() != spatial["states_sha256"]
        ):
            parser.error("The coupled state batch must use this exact reference trial.")
        with np.load(state_path) as saved:
            states = saved["states"]
        cases = spatial["cases"]
        if states.shape != (len(h["steady"]), len(cases)):
            parser.error("The state batch does not match the reference coordinates and cases.")
    field, u = igrf_snapshot(), OUTER + args.apex_offset
    endpoint_tables(geometry, u, np.array([0.0]), cap_leg=args.cap_leg)
    closed = u < OUTER
    cutoff = int(h["current_longitude_degree"] if closed else h["cap_longitude_degree"])
    largest_degree = max(cutoff, int(h["trial_lower_interface_longitude_degree"]))
    if not closed:
        from experiments.igrf.boundary_geometry import upper_potential_parameters

        trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
        sh_degree, _, interface_degree = upper_potential_parameters(trial)
        largest_degree = max(largest_degree, sh_degree, interface_degree)
    if args.samples // 4 <= largest_degree:
        parser.error("Even the coarse rule must resolve the retained potential and current modes.")
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    if args.spatial_report is not None:
        # The report gains boundary results while this observer runs.
        # Freeze state identity and solve records, not the live file.
        paths.append(args.spatial_report.with_suffix(".npz"))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(options=options, provenance=provenance)
    if args.spatial_report is not None:
        manifest["spatial_states"] = {
            key: spatial[key] for key in ("reference_sha256", "states_sha256", "cases", "solves")
        }
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Changed spectral-control inputs; choose a fresh output.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    def evaluate(index):
        path = directory / f"v{index:03d}.npz"
        if path.exists():
            return
        started, arrays = perf_counter(), {}
        endpoints = endpoint_tables(
            geometry, u, np.array([2 * np.pi * index / args.samples]), cap_leg=args.cap_leg
        )
        for endpoint, (table, du, dv) in enumerate(endpoints):
            _, electric, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=closed or endpoint == 1,
                source_order=args.source_order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=states,
            )
            arrays[f"endpoint{endpoint}_points"] = table["points"]
            arrays[f"endpoint{endpoint}_electric"] = electric
            arrays[f"endpoint{endpoint}_covectors"] = np.stack(
                (
                    np.einsum("pc,pc...->p...", du, electric),
                    np.einsum("pc,pc...->p...", dv, electric),
                ),
                axis=1,
            )
        np.savez_compressed(path, **arrays)
        print("Mapping ring", index, round(perf_counter() - started, 2), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, range(args.samples)))
    arrays = {}
    for index in range(args.samples):
        with np.load(directory / f"v{index:03d}.npz") as saved:
            for key in saved.files:
                arrays.setdefault(key, []).append(saved[key])
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    delta = unit * (arrays["endpoint0_covectors"] - arrays["endpoint1_covectors"])
    if cases is None:
        records, change = fourier_summary(delta, cutoff)
        spectra = dict(records=records, relative_low_mode_sampling_change=change)
    else:
        spectra = dict(case_records=[])
        for index, case in enumerate(cases):
            records, change = fourier_summary(delta[..., index], cutoff)
            spectra["case_records"].append(
                dict(case=case, records=records, relative_low_mode_sampling_change=change)
            )
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Numerical source changed during check: {path}")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, voltage_covector_difference=delta
    )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=parent["sha256"],
        region="closed" if closed else "cap",
        covector_units=["V per Earth-radius apex coordinate", "V per radian longitude"],
        current_longitude_cutoff=cutoff,
        **spectra,
        **manifest,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved mapping spectrum", args.output, flush=True)


if __name__ == "__main__":
    main()
