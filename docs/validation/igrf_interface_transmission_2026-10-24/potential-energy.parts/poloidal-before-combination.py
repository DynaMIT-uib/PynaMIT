"""Assemble poloidal current energy from the exact saved current trial.

Disjoint spherical-harmonic bands add by orthogonality. No current
coordinate is removed. This provides the free particular field's
gap-plus-lower-ball energy and boundary traces for potential cross
terms; it does not include toroidal or potential energy or evolve a
trajectory. Harmonic, source, radial and Green quadrature convergence
remain independent numerical checks.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis

AUDIT = Path(__file__).parents[1] / "igrf_interface_potential_audit_2026-10-14"
sys.path.insert(0, str(AUDIT))
from trace_energy import poloidal_current_energy  # noqa: E402


def main():
    """Prepare independent band forms, not a surrogate full energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--green-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite poloidal-energy evidence.")
    started, forms, traces, degrees, rows = perf_counter(), [], [], [], []
    coordinates = closed_log = reference_hash = geometry_hash = None
    paths = [
        Path(__file__),
        AUDIT / "trace_energy.py",
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
    ]
    for path in args.sources:
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
                parser.error(f"Changed volume sources: {path}")
        ref = report["provenance"][report["options"]["reference"]]
        geom = report["provenance"][report["options"]["geometry"]]
        with np.load(path) as source:
            if coordinates is None:
                coordinates, closed_log = source["coordinates"], source["closed_log_coordinates"]
                reference_hash, geometry_hash = ref, geom
            elif (
                ref != reference_hash
                or geom != geometry_hash
                or not np.array_equal(coordinates, source["coordinates"])
                or not np.array_equal(closed_log, source["closed_log_coordinates"])
            ):
                parser.error("Current bands must use identical trials and geometry.")
            lo, hi = int(source["min_degree"]), int(source["degree"])
            if any(not (hi < old_lo or lo > old_hi) for old_lo, old_hi in degrees):
                parser.error("Current bands overlap.")
            basis = SHBasis(hi, hi, min_degree=lo, legendre_method="scipy")
            currents = dict(
                basis=basis,
                coefficients=source["coefficients"],
                source="independent-segments",
                current_field="free",
            )
        gram, boundary = poloidal_current_energy(
            currents, radial_order=args.radial_order, green_order=args.green_order
        )
        forms.append(gram)
        traces.append(boundary)
        degrees.append((lo, hi))
        rows.append(
            dict(
                min_degree=lo,
                degree=hi,
                matrix_norm=float(np.linalg.norm(gram)),
                reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
            )
        )
        paths.extend((path, path.with_suffix(".json")))
        print(
            "Poloidal energy band",
            lo,
            hi,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    saved = dict(
        current_poloidal_energy=np.sum(forms, axis=0),
        current_coordinates=coordinates,
        closed_log_coordinates=closed_log,
        bands=np.asarray(degrees),
    )
    for i, (form, boundary) in enumerate(zip(forms, traces, strict=True)):
        saved[f"band_{i}_energy"] = form
        saved[f"band_{i}_boundary"] = boundary
    np.savez_compressed(args.output, **saved)
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={
            k: (
                [str(x) for x in v]
                if isinstance(v, list)
                else str(v)
                if isinstance(v, Path)
                else v
            )
            for k, v in vars(args).items()
        },
        rows=rows,
        sha256=digest,
        provenance=provenance,
        reference_sha256=reference_hash,
        geometry_sha256=geometry_hash,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
