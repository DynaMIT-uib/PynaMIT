"""Prepare volume-FAC magnetic reconstruction on the rebuilt geometry.

Integrate the conserved currents, including independent separating
sheets, on radial spheres. These moments supply the poloidal field,
its boundary traces and the potential/current energy cross terms.
They do not replace the complete source-space toroidal energy.
No boundary work, energy matrix or trajectory is inherited.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.fft import dct
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def saved_current_coordinates(trial):
    """Embed the saved regular and log FACs in ONE current field space.

    No current basis is regenerated from old physical options. Log FAC
    coordinates follow the regular ones, exactly as in the saved state.
    Only their closed Fourier rows are nonzero: a cap or sheet in this
    block would describe a different current family and is rejected.
    """
    regular = trial["current_amplitudes"]
    if "closed_log_amplitudes" not in trial:
        return regular, None
    raw = trial["closed_log_amplitudes"]
    width = 2 * int(trial["closed_log_longitude_degree"]) + 1
    if raw.shape[0] != 5 * width or np.any(raw[width:] != 0):
        raise ValueError("Closed logarithmic FAC coordinates must have only closed Fourier rows.")
    count = regular.shape[1]
    return (
        np.pad(regular, ((0, 0), (0, raw.shape[1]))),
        np.pad(raw[:width], ((0, 0), (count, 0))),
    )


def main():
    """Checkpoint each sphere of the unchanged current trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--min-degree", type=int, default=1)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--radial-indices", type=int, nargs="+")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--current-indices",
        type=int,
        nargs="+",
        help="Contract selected unit currents before integration (diagnostic, not full assembly).",
    )
    selection.add_argument(
        "--field-amplitudes",
        type=Path,
        help="Hash-verified diagnostic fields in the saved current coordinates; contract before integration.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite volume sources.")
    reference = json.loads(args.reference.with_suffix(".json").read_text())
    with args.reference.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference["sha256"]:
            parser.error("Changed reference trial.")
    if args.geometry.resolve() != Path(reference["geometry"]).resolve():
        parser.error("Volume currents must use the saved trial's geometry.")
    with args.geometry.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != reference["provenance"][reference["geometry"]]
        ):
            parser.error("Changed current geometry.")
    with np.load(args.reference) as saved:
        trial = {
            key: saved[key]
            for key in (
                "current_amplitudes",
                "current_degree",
                "current_longitude_degree",
                "closed_log_amplitudes",
                "closed_log_longitude_degree",
            )
            if key in saved
        }
    coordinates, closed_log = saved_current_coordinates(trial)
    amplitudes = None
    field_paths = []
    if args.current_indices is not None:
        count = coordinates.shape[1]
        if min(args.current_indices) < 0 or max(args.current_indices) >= count:
            parser.error("Current index outside the saved trial.")
        amplitudes = np.eye(count)[:, args.current_indices]
    elif args.field_amplitudes is not None:
        field_report = json.loads(args.field_amplitudes.with_suffix(".json").read_text())
        with args.field_amplitudes.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            digest != field_report["sha256"]
            or field_report["reference_sha256"] != reference["sha256"]
        ):
            parser.error("Diagnostic fields must belong to the unchanged physical trial.")
        with np.load(args.field_amplitudes) as saved:
            amplitudes = saved["field_amplitudes"]
        if (
            amplitudes.ndim != 2
            or amplitudes.shape[0] != coordinates.shape[1]
            or not np.all(np.isfinite(amplitudes))
        ):
            parser.error("Each diagnostic field must specify all saved current amplitudes.")
        field_paths = [args.field_amplitudes, args.field_amplitudes.with_suffix(".json")]
    if amplitudes is not None:
        coordinates = coordinates @ amplitudes
        closed_log = None if closed_log is None else closed_log @ amplitudes
    geometry = load_tube_geometry(args.geometry)
    basis = SHBasis(args.degree, args.degree, min_degree=args.min_degree, legendre_method="scipy")
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        args.geometry,
        Path(__file__),
        *field_paths,
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    configuration = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("radial_indices", "output")
    }
    manifest = dict(
        options=configuration,
        provenance=provenance,
        current_coordinates=coordinates.shape[1],
        regular_current_coordinates=trial["current_amplitudes"].shape[1],
        logarithmic_current_coordinates=(
            trial["closed_log_amplitudes"].shape[1] if closed_log is not None else 0
        ),
        field_selection="all currents" if amplitudes is None else "specified diagnostic fields",
    )
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("Checkpoint inputs changed; choose a fresh output path.")
    elif any(directory.iterdir()):
        parser.error("Checkpoint files exist without their manifest.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    count = args.radial_order
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(count) + 0.5) / count)) / 2
    radii = OUTER - t**2
    indices = range(count) if args.radial_indices is None else args.radial_indices
    if any(i < 0 or i >= count for i in indices):
        parser.error("Radial index outside this rule.")
    started = perf_counter()
    for index in indices:
        checkpoint = directory / f"sphere-{index:03d}.npy"
        if checkpoint.exists():
            continue
        moments = shell_current_moments(
            geometry,
            basis,
            radii[index],
            radial_degree=int(trial["current_degree"]),
            longitude_degree=int(trial["current_longitude_degree"]),
            order=args.source_order,
            longitudes=args.longitudes,
            coordinates=coordinates,
            closed_log_coordinates=closed_log,
        )
        # Factor out the known turning-point behaviour, as in the
        # independent reconstruction; this is not a fitted radial field.
        moments *= np.array([1, t[index], t[index]])[:, None, None]
        pending = checkpoint.with_suffix(".pending.npy")
        np.save(pending, moments)
        pending.replace(checkpoint)
        print(
            "Prepared current sphere",
            index + 1,
            "/",
            count,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    if args.radial_indices is not None:
        return
    # The full current array is several GB. Transform small harmonic
    # blocks along radius, leaving the checkpoints and output on disk.
    # This is the same Chebyshev interpolation, not a mode truncation.
    shape = (count, 3, basis.coefficient_count, coordinates.shape[1])
    spheres = [np.load(directory / f"sphere-{i:03d}.npy", mmap_mode="r") for i in range(count)]
    with tempfile.TemporaryDirectory(prefix="pynamit-current-coefficients-") as scratch:
        coefficients = np.lib.format.open_memmap(
            Path(scratch) / "coefficients.npy", mode="w+", dtype=float, shape=shape
        )
        for begin in range(0, basis.coefficient_count, 64):
            selected = slice(begin, begin + 64)
            block = np.stack([sphere[:, selected] for sphere in spheres])
            block = dct(block, type=2, axis=0, overwrite_x=True)
            block /= count
            block[0] /= 2
            coefficients[:, :, selected] = block
        coefficients.flush()
        np.savez_compressed(
            args.output,
            coefficients=coefficients,
            coordinates=coordinates,
            **({"closed_log_coordinates": closed_log} if closed_log is not None else {}),
            current_degree=trial["current_degree"],
            current_longitude_degree=trial["current_longitude_degree"],
            degree=args.degree,
            min_degree=args.min_degree,
            **({"field_amplitudes": amplitudes} if amplitudes is not None else {}),
        )
        del coefficients
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                manifest,
                scope=__doc__,
                sha256=digest,
                solved=False,
                full_model_accepted=False,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Completed volume sources", args.output, flush=True)


if __name__ == "__main__":
    main()
