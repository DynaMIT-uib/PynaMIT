"""Independent source-space energy of the toroidal magnetic field.

On a sphere, -Delta_S psi=j_r and b_T=-n cross grad_S psi (mu0=1).
Writing dI=j_r*dS, the squared-field integral per radial interval is

    r^2 integral |b_T|^2 dOmega = double_integral G(n,m) dI(n) dI(m),
    G = -(log(1-n.m) - (log(2)-1))/(4*pi).

There is no extra r^2 on the right: it is already in each physical
current flux. The gauge constant does not remove any source mean;
physical current balance must be checked on the COMPLETE source.
Volume FACs and zero-width sheets enter the same quadratic form.
This CPU audit neither changes a trajectory nor accepts the model.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from experiments.igrf.toroidal_energy import current_shell_pairings
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments


def main():
    """Check selected current tests and one saved magnetic rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--current-indices", type=int, nargs="+")
    selection.add_argument(
        "--all-currents",
        action="store_true",
        help="Save the full current form to NPZ; do not modify the evolution.",
    )
    parser.add_argument("--time-index", type=int, default=1)
    radial = parser.add_mutually_exclusive_group(required=True)
    radial.add_argument(
        "--radii", type=float, nargs="+", help="Interior spheres in audit Earth-radius units."
    )
    radial.add_argument("--radial-order", type=int)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        default=[],
        help="Optional independent harmonic partial-sum checks.",
    )
    parser.add_argument("--moment-order", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite toroidal-energy evidence.")
    if args.all_currents and (
        args.output.with_suffix(".npz").exists()
        or (args.radii is not None and len(args.radii) != 1)
    ):
        parser.error(
            "Full-current output needs a new NPZ and either a gap integral or one sphere."
        )
    if (
        args.order < 1
        or args.longitudes < 3
        or (args.radial_order is not None and args.radial_order < 1)
    ):
        parser.error("Supply positive quadrature orders and at least three longitudes.")
    if args.radii is not None and any(not INNER < r < OUTER for r in args.radii):
        parser.error(f"Shell radii must lie strictly between {INNER} and {OUTER}.")
    started = time.monotonic()
    report_path = args.history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Supply the unchanged saved trajectory.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    source_path = Path(report["options"]["sources"])
    geometry_path = Path(steady["options"]["geometry"])
    for path in (steady_path, source_path, geometry_path):
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    options = steady["options"]
    with np.load(source_path) as source:
        coordinates = source["coordinates"]
        closed_log_coordinates = source.get("closed_log_coordinates")
        degree = (
            int(source["current_degree"])
            if "current_degree" in source
            else max(options["closed_degree"], options["cap_degree"])
        )
        longitude_degree = (
            int(source["current_longitude_degree"])
            if "current_longitude_degree" in source
            else max(options["closed_longitude_degree"], options["cap_longitude_degree"])
        )
    width = 2 * longitude_degree + 1
    size = (degree + 1) * width
    if coordinates.shape[0] != 3 * size + 2 * width:
        parser.error("The prepared sources do not match the declared FAC profiles.")
    current_indices = (
        np.arange(coordinates.shape[1])
        if args.all_currents
        else np.asarray(args.current_indices if args.current_indices is not None else [299, 324])
    )
    if np.any((current_indices < 0) | (current_indices >= coordinates.shape[1])):
        parser.error("Current test indices are outside the saved current space.")
    with np.load(args.history) as h:
        times = h["times"]
        if not 0 <= args.time_index < len(times):
            parser.error("Time index is outside the saved trajectory.")
        rate = h["rate"][args.time_index]
        # These are coordinate tests, so gather their metric rather
        # than multiplying a dense, mostly zero state embedding.
        H = h["H"]
        indices = len(rate) - coordinates.shape[1] + current_indices
        Hrate = H @ rate
        metric = np.empty((len(current_indices) + 1, len(current_indices) + 1))
        metric[:-1, :-1] = H[np.ix_(indices, indices)]
        metric[:-1, -1] = Hrate[indices]
        metric[-1, :-1] = (rate @ H)[indices]
        metric[-1, -1] = rate @ Hrate
    amplitudes = np.column_stack(
        (coordinates[:, current_indices], coordinates @ rate[-coordinates.shape[1] :])
    )
    closed_log = (
        None
        if closed_log_coordinates is None
        else np.column_stack(
            (
                closed_log_coordinates[:, current_indices],
                closed_log_coordinates @ rate[-coordinates.shape[1] :],
            )
        )
    )
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_inner"],
                )
            }
            geometry[region] = g
    paths = [
        args.history,
        report_path,
        steady_path,
        source_path,
        geometry_path,
        Path(__file__),
        *[
            Path("scripts/tools") / f"check_igrf_{name}.py"
            for name in ("boundary_field", "tube_field", "spectral_energy", "currents", "loaded")
        ],
        Path("experiments/igrf/toroidal_energy.py"),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.radial_order:
        z, w = roots_legendre(args.radial_order)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    else:
        radii, weights = args.radii, np.ones(len(args.radii))
    rows = []
    integrated = np.zeros((2, 2, amplitudes.shape[1], amplitudes.shape[1]))
    integrated_partial_sums = np.zeros(
        (len(args.degrees), amplitudes.shape[1], amplitudes.shape[1])
    )
    reported = (
        np.array([0, len(current_indices) - 1, len(current_indices)])
        if args.all_currents
        else np.arange(amplitudes.shape[1])
    )
    for radius, weight in zip(radii, weights, strict=True):
        pairings, flux = current_shell_pairings(
            geometry,
            radius,
            amplitudes,
            radial_degree=degree,
            longitude_degree=longitude_degree,
            order=args.order,
            longitudes=args.longitudes,
            closed_log_amplitudes=closed_log,
        )
        integrated += weight * pairings
        partial_sums = []
        for index, cutoff in enumerate(args.degrees):
            basis = SHBasis(cutoff, cutoff, legendre_method="scipy")
            ell = np.asarray(basis.n)
            jr = shell_current_moments(
                geometry,
                basis,
                radius,
                radial_degree=degree,
                longitude_degree=longitude_degree,
                order=args.moment_order,
                longitudes=args.longitudes,
                coordinates=amplitudes,
                closed_log_coordinates=closed_log,
            )[0]
            factor = radius**4 * 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
            gram = jr.T @ (factor[:, None] * jr)
            integrated_partial_sums[index] += weight * gram
            partial_sums.append(
                dict(degree=cutoff, gram=gram[np.ix_(reported, reported)].tolist())
            )
        rows.append(
            dict(
                radius=float(radius),
                radial_weight=float(weight),
                pairings=pairings[:, :, reported][:, :, :, reported].tolist(),
                flux=flux.tolist(),
                harmonic_partial_sums=partial_sums,
            )
        )
        print(
            "Toroidal source energy",
            len(rows),
            "/",
            len(radii),
            "radius",
            radius,
            "seconds",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        options=vars(args),
        history_sha256=digest,
        time=float(times[args.time_index]),
        current_indices=current_indices.tolist(),
        reported_field_indices=reported.tolist(),
        rows=rows,
        assembled_complete_field_gram=metric[np.ix_(reported, reported)].tolist(),
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
        limitations=[
            "This is only the toroidal magnetic sector; potential/poloidal cross terms belong to the separate full-energy check.",
            "Source-angle, longitude and radial rules require independent refinement; their differences are not rigorous tail bounds.",
            "Directed volume/sheet pairings and physical net-current residuals are retained without repairs.",
            "Harmonic partial sums use directly reintegrated current moments, not the saved radial current interpolation.",
            "No trajectory or evolution matrix was changed.",
        ],
    )
    if args.radial_order:
        result["gap_pairings"] = integrated[:, :, reported][:, :, :, reported].tolist()
        result["gap_harmonic_partial_sums"] = [
            dict(
                degree=cutoff, gram=integrated_partial_sums[i][np.ix_(reported, reported)].tolist()
            )
            for i, cutoff in enumerate(args.degrees)
        ]
    if args.all_currents:
        path = args.output.with_suffix(".npz")
        gram = integrated.sum((0, 1))[:-1, :-1]
        spectrum = np.linalg.eigvalsh((gram + gram.T) / 2)
        np.savez_compressed(
            path,
            toroidal_gram=gram,
            source_pairings=integrated,
            harmonic_partial_sums=integrated_partial_sums,
            harmonic_degrees=args.degrees,
            current_coordinates=coordinates,
            **(
                {"closed_log_coordinates": closed_log_coordinates}
                if closed_log_coordinates is not None
                else {}
            ),
            assembled_complete_field_gram=metric,
        )
        result.update(
            matrix_path=str(path),
            matrix_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            matrix_domain="gap" if args.radial_order else "one sphere per radial interval",
            symmetric_part_eigenvalue_range=[float(spectrum[0]), float(spectrum[-1])],
            relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        )
    args.output.write_text(json.dumps(result, default=str, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
