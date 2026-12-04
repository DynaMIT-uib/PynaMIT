"""Attribute a nested closed-current refinement to physical mode bands.

This is a linear-response diagnostic, not another model or a fit.
Let L be the retained coarse coordinates and H the added currents.
For each band's fine-solution amplitudes dx_H, solve

    D_LL dx_L = -D_LH dx_H.

Every retained potential, cap, sheet and current responds. Summing
the bands must recover x_fine-x_coarse. The drive cancels in these
differences and must NOT be applied to each response. Observe the
endpoint covectors independently, comparing their sum with the saved
fine-minus-coarse observations. Individual bands are not equilibria.
No mode is removed from the fine solution, and no energy is rebuilt.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import closed_degree_indices
from scipy.linalg import solve
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import OUTER, igrf_snapshot, read_steady
from steady_mapping_spectrum import endpoint_tables, fourier_summary


def closed_mode_groups(h, added):
    """Identify pure closed Legendre/Fourier tests in state ordering."""
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    raw = h["current_amplitudes"][:, added - first]
    if not np.all(np.count_nonzero(raw, axis=0) == 1):
        raise ValueError("Attribution requires independent pure closed-mode columns.")
    rows = np.argmax(abs(raw), axis=0)
    width = 2 * int(h["current_longitude_degree"]) + 1
    if np.any(rows >= (int(h["current_degree"]) + 1) * width):
        raise ValueError("The added coordinates include a cap or sheet current.")
    p, k = rows // width, rows % width
    m = (k + 1) // 2
    # Bands isolate the previously observed m=1 and m=13--15 errors.
    # This groups existing responses; it does not construct new modes.
    bands = [(0, 0), (1, 1), (2, 12), (13, 15), (16, int(h["current_longitude_degree"]))]
    groups = [(lo, hi, np.flatnonzero((m >= lo) & (m <= hi))) for lo, hi in bands if hi >= lo]
    groups = [(lo, hi, indices) for lo, hi, indices in groups if len(indices)]
    return p, m, np.where(k == 0, "constant", np.where(k % 2, "cos", "sin")), groups


def coupled_mode_response(D, coarse, fine, added, groups):
    """Recouple each added band with the entire retained Hall system."""
    keep = np.setdiff1d(np.arange(len(coarse)), added)
    scale = np.sqrt(np.diag(D))
    added_values = np.zeros((len(added), len(groups)))
    for column, (_, _, indices) in enumerate(groups):
        added_values[indices, column] = fine[added[indices]] - coarse[added[indices]]
    rhs = -D[np.ix_(keep, added)] @ added_values / scale[keep, None]
    matrix = D[np.ix_(keep, keep)] / scale[keep, None] / scale[keep]
    retained = solve(matrix, rhs) / scale[keep, None]
    responses = np.zeros((len(coarse), len(groups)))
    responses[keep], responses[added] = retained, added_values
    residual = (D @ responses)[keep] / scale[keep, None]
    total_error = scale * (responses.sum(axis=1) - (fine - coarse))
    expected = scale * (fine - coarse)
    return responses, dict(
        retained_equation_relative_residual=float(np.linalg.norm(residual) / np.linalg.norm(rhs)),
        scaled_increment_reconstruction_error=float(
            np.linalg.norm(total_error) / np.linalg.norm(expected)
        ),
    )


def main():
    """Read verified coupled states, attribute modes, then observe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--coarse-case", default="16:5")
    parser.add_argument("--fine-case", default="16:7")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use positive workers.")
    started = perf_counter()
    spectrum = json.loads(args.spectrum.read_text())
    if spectrum["region"] != "closed":
        parser.error("Use a closed-ring spectrum with a saved state batch.")
    steady = Path(spectrum["options"]["steady"])
    h, geometry, parent = read_steady(steady)
    batch = spectrum["spatial_states"]
    state_path = Path(spectrum["options"]["spatial_report"]).with_suffix(".npz")
    if (
        batch["reference_sha256"] != parent["sha256"]
        or hashlib.sha256(state_path.read_bytes()).hexdigest() != batch["states_sha256"]
    ):
        parser.error("Changed reference or coupled states.")
    source_observations = args.spectrum.with_suffix(".npz")
    with np.load(state_path) as saved:
        states = saved["states"]
    i, j = (batch["cases"].index(case) for case in (args.coarse_case, args.fine_case))
    coarse_space, fine_space = (
        tuple(map(int, case.split(":"))) for case in (args.coarse_case, args.fine_case)
    )
    if coarse_space[0] != fine_space[0] or coarse_space[0] != int(
        h["trial_lower_interface_intervals"]
    ):
        parser.error("Hold the unrestricted lower-potential space fixed.")
    keep = closed_degree_indices(h, coarse_space[1])
    if len(closed_degree_indices(h, fine_space[1])) != len(h["steady"]):
        parser.error("The fine case must retain the full reference space.")
    added = np.setdiff1d(np.arange(len(h["steady"])), keep)
    if not len(added) or np.any(states[added, i] != 0):
        parser.error("The coarse state must omit exactly the added closed modes.")
    p, m, kind, groups = closed_mode_groups(h, added)
    paths = [
        steady,
        steady.with_suffix(".json"),
        state_path,
        args.spectrum,
        source_observations,
        Path(parent["geometry"]),
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "prepare_only")
    }
    signature = dict(options=options, provenance=provenance)
    state_output = args.output.with_suffix(".npz")
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report["complete"] or any(report[k] != v for k, v in signature.items()):
            parser.error("Completed or changed experiment; use a fresh output.")
        if hashlib.sha256(state_output.read_bytes()).hexdigest() != report["responses_sha256"]:
            parser.error("Changed saved responses.")
        with np.load(state_output) as saved:
            responses = saved["responses"]
    else:
        if state_output.exists():
            parser.error("Unidentified response file; use a fresh output.")
        with np.load(steady) as saved:
            D, f = saved["D"], saved["f"]
        responses, checks = coupled_mode_response(D, states[:, i], states[:, j], added, groups)
        scale = np.sqrt(np.diag(D))
        r = (D @ states[:, i] + f) / scale
        r_fine = (D @ states[:, j] + f) / scale
        np.savez_compressed(state_output, responses=responses, added=added)
        report = dict(
            scope=__doc__,
            complete=False,
            full_model_accepted=False,
            **signature,
            checks=checks,
            responses_sha256=hashlib.sha256(state_output.read_bytes()).hexdigest(),
            bands=[[lo, hi] for lo, hi, _ in groups],
            added_tests=[
                dict(
                    coordinate=int(a),
                    degree=int(pp),
                    longitude_degree=int(mm),
                    kind=str(kk),
                    coarse_scaled_work_residual=float(r[a]),
                    fine_scaled_work_residual=float(r_fine[a]),
                )
                for a, pp, mm, kk in zip(added, p, m, kind, strict=True)
            ],
            executed_source=Path(__file__).read_text(),
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Prepared current-mode attribution", checks, flush=True)
        del D, f
    if args.prepare_only:
        return
    field = igrf_snapshot()
    samples, order = (spectrum["options"][k] for k in ("samples", "source_order"))
    u = OUTER + spectrum["options"]["apex_offset"]
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)

    def observe(index):
        path = directory / f"v{index:03d}.npz"
        if path.exists():
            return
        began, covectors = perf_counter(), []
        for table, du, dv in endpoint_tables(
            geometry, u, np.array([2 * np.pi * index / samples]), cap_leg=1
        ):
            _, E, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=responses,
                drive_scale=0,
            )
            covectors.append(
                np.stack((np.einsum("pc,pcj->pj", du, E), np.einsum("pc,pcj->pj", dv, E)), axis=1)
            )
        np.savez_compressed(path, delta=unit * (covectors[0] - covectors[1]))
        print("Attributed ring", index, round(perf_counter() - began, 2), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(observe, range(samples)))
    parts = []
    for index in range(samples):
        with np.load(directory / f"v{index:03d}.npz") as saved:
            parts.append(saved["delta"])
    delta = np.concatenate(parts)
    with np.load(source_observations) as saved:
        coarse, fine = (saved["voltage_covector_difference"][..., k] for k in (i, j))
    report["observed_increment_reconstruction_error"] = float(
        np.linalg.norm(delta.sum(axis=-1) - (fine - coarse)) / np.linalg.norm(fine - coarse)
    )
    report["band_spectra"] = []
    for index, (lo, hi, _) in enumerate(groups):
        records, change = fourier_summary(delta[..., index], int(h["current_longitude_degree"]))
        report["band_spectra"].append(
            dict(band=[lo, hi], records=records, relative_low_mode_sampling_change=change)
        )
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed during attribution: {path}")
    np.savez_compressed(
        args.output.with_suffix(".fields.npz"), responses=delta, coarse=coarse, fine=fine
    )
    report.update(complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Completed current-mode attribution", args.output, flush=True)


if __name__ == "__main__":
    main()
