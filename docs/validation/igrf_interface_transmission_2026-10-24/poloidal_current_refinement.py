"""Joint radial/angular poloidal-current control with bounded storage.

Use exactly the saved current directions, geometry and source integrals.
Store only sqrt(R-r)*j_DF, the component generating the poloidal field.
Disk-backed arrays and blockwise cosine transforms avoid keeping three
full current components and duplicate radial expansions in memory.
Raw source samples remain preserved; no current profile is filtered.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.spectral_energy import poloidal_current_energy
from kompe import SHBasis
from lower_work_fields import digest
from scipy.fft import dct
from scipy.sparse import csc_array
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Checkpoint physical spheres, then evaluate mixed energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, default=384)
    parser.add_argument("--longitudes", type=int, default=1024)
    parser.add_argument("--integration-orders", type=int, nargs="+", default=[256])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or (parts.exists() and not args.resume):
        parser.error("Preserve existing evidence; explicitly resume or use a new output.")
    if min(*args.degrees, args.radial_order, args.source_order, *args.integration_orders) < 1:
        parser.error("Use positive radial, harmonic and integration resolutions.")
    reference = json.loads(args.reference.read_text())
    state_path = Path(reference["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    first = args.reference.with_suffix(".parts") / "shell-00.npz"
    for path, expected in (
        (geometry_path, state["provenance"][str(geometry_path)]),
        (first, reference["checkpoints"][str(first)]),
    ):
        if digest(path) != expected:
            raise ValueError("Changed physical input: " + str(path))
    with np.load(first) as saved:
        amplitudes = saved["amplitudes"]
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **reference["current_basis"])
    if args.longitudes <= 2 * (max(args.degrees) + max(current.closed[1], current.cap[1])):
        parser.error("Resolve both current and observer longitude bandwidths.")
    maps = current.coordinates()
    maps = dict(
        maps,
        **{
            key: csc_array(maps[key] @ amplitudes) for key in ("regular", "logarithmic", "lifting")
        },
    )
    basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    degrees = np.asarray(basis.n)
    shape = args.radial_order, len(degrees), amplitudes.shape[1]
    array_bytes = int(np.prod(shape)) * 8
    # Raw samples and their expansion are deliberately both retained.
    # This explicit resource check preserves evidence on a nearly full
    # validation disk; it is not a numerical fallback.
    if (
        not args.resume
        and shutil.disk_usage(args.output.parent).free < 2 * array_bytes + 2 * 1024**3
    ):
        raise OSError("Insufficient space for both current samples and coefficients.")
    paths = [
        Path(__file__),
        args.reference,
        state_path,
        geometry_path,
        first,
        Path(shell_current_operator.__code__.co_filename),
        Path(poloidal_current_energy.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
    ]
    provenance = {str(path): digest(path) for path in paths}
    options = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "resume"
    }
    manifest = dict(options=options, provenance=provenance)
    if args.resume:
        if json.loads((parts / "inputs.json").read_text()) != manifest:
            raise ValueError("Resume requires identical physical inputs, source and controls.")
    else:
        parts.mkdir()
        (parts / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    samples_path, coefficients_path = parts / "samples.npy", parts / "df-coefficients.npy"
    samples = np.lib.format.open_memmap(
        samples_path, mode="r+" if args.resume else "w+", dtype=float, shape=shape
    )
    if samples.shape != shape:
        raise ValueError("Saved current samples have a different shape.")
    z = np.cos(np.pi * (np.arange(args.radial_order) + 0.5) / args.radial_order)
    t = np.sqrt(OUTER - INNER) * (1 + z) / 2
    started, shell_rows = perf_counter(), []
    for index, (radius, factor) in enumerate(zip(OUTER - t**2, t, strict=True)):
        checkpoint = parts / f"shell-{index:03d}.json"
        if checkpoint.exists():
            row = json.loads(checkpoint.read_text())
            if hashlib.sha256(samples[index].tobytes()).hexdigest() != row["sample_sha256"]:
                raise ValueError("Changed saved current samples: " + str(checkpoint))
        else:
            if shutil.disk_usage(parts).free < 2 * 1024**3:
                raise OSError("Preserved checkpoints; free space before resuming.")
            begin = perf_counter()
            shell, storage = shell_current_operator(
                geometry,
                basis,
                radius,
                maps,
                order=args.source_order,
                longitudes=args.longitudes,
                method="ducc",
            )
            samples[index] = factor * shell(np.eye(shape[-1]))[2]
            samples.flush()
            row = dict(
                index=index,
                radius=float(radius),
                factor=float(factor),
                seconds=perf_counter() - begin,
                storage=storage,
                sample_sha256=hashlib.sha256(samples[index].tobytes()).hexdigest(),
            )
            checkpoint.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            del shell
        shell_rows.append(row)
        print(
            f"Poloidal source {index + 1}/{len(t)}: r={radius:.12g}, seconds={row['seconds']:.1f}",
            flush=True,
        )
    # A cosine transform acts independently on each angular/field
    # column. Blocking only bounds memory; it does not truncate modes.
    coefficients = np.lib.format.open_memmap(
        coefficients_path, mode="w+", dtype=float, shape=shape
    )
    for begin in range(0, len(degrees), 1024):
        take = slice(begin, begin + 1024)
        block = dct(np.asarray(samples[:, take]), type=2, axis=0) / len(t)
        block[0] /= 2
        coefficients[:, take] = block
    coefficients.flush()
    coefficients_hash = digest(coefficients_path)
    rows, grams, traces = [], [], []
    for degree in args.degrees:
        keep = degrees <= degree
        df = coefficients if degree == max(args.degrees) else coefficients[:, keep]
        for order in args.integration_orders:
            begin = perf_counter()
            gram, boundary = poloidal_current_energy(
                degrees[keep],
                df,
                source="independent-segments",
                radial_order=order,
                green_order=order,
            )
            rows.append(
                dict(
                    degree=degree,
                    integration_order=order,
                    seconds=perf_counter() - begin,
                    energy_diagonal=np.diag(gram).tolist(),
                    raw_relative_asymmetry=float(
                        np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)
                    ),
                )
            )
            grams.append(gram)
            traces.append(boundary)
            print("Poloidal energy", rows[-1], flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed validation input: " + path)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays,
        degrees=degrees,
        amplitudes=amplitudes,
        grams=grams,
        **{f"boundary_{i}": value for i, value in enumerate(traces)},
    )
    result = dict(
        scope=__doc__,
        options=options,
        state_sha256=reference["state_sha256"],
        probes=reference["probes"],
        current_basis=reference["current_basis"],
        provenance=provenance,
        samples_path=str(samples_path),
        df_coefficients_path=str(coefficients_path),
        df_coefficients_sha256=coefficients_hash,
        shell_results=shell_rows,
        results=rows,
        elapsed_seconds=perf_counter() - started,
        sha256=digest(arrays),
        full_model_accepted=False,
        adopted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
