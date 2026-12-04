"""Refine Green and energy integration of an unchanged current field.

Reuse an existing radial expansion instead of recomputing its sources.
This separates integration error from radial interpolation and harmonic
truncation. Retain the full mixed poloidal gap-plus-ball Gram and both
boundary traces. It is not a complete physical or dynamic acceptance.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import poloidal_current_energy
from kompe import SHBasis
from lower_work_fields import digest
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients


def main():
    """Change only quadrature of the saved current interpolant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a new output.")
    report = json.loads(args.reference.read_text())
    path = args.reference.with_suffix(".parts") / "poloidal.npz"
    if digest(path) != report["checkpoints"][str(path)]:
        parser.error("Changed current reconstruction.")
    if min(args.orders) < 1 or not 0 < args.degree <= max(report["options"]["degrees"]):
        parser.error("Use positive integration orders and a retained harmonic degree.")
    provenance = {
        str(p): digest(p)
        for p in (
            args.reference,
            path,
            Path(__file__),
            Path(poloidal_current_energy.__code__.co_filename),
            Path(magnetic_field_coefficients.__code__.co_filename),
        )
    }
    started = perf_counter()
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    with np.load(path) as saved:
        selected = saved["degrees"] <= args.degree
        np.testing.assert_array_equal(saved["degrees"][selected], np.asarray(basis.n))
        coefficients = saved["coefficients"][:, :, selected]
    grams, traces, rows = [], [], []
    for order in args.orders:
        gram, boundary = poloidal_current_energy(
            basis.n,
            coefficients[:, 2],
            source="independent-segments",
            radial_order=order,
            green_order=order,
        )
        grams.append(gram)
        traces.append(boundary)
        rows.append(
            dict(
                order=order,
                energy_diagonal=np.diag(gram).tolist(),
                elapsed_seconds=perf_counter() - started,
            )
        )
        print("Completed unchanged-source energy quadrature", rows[-1], flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError("Changed audit input: " + path)
    output = args.output.with_suffix(".npz")
    np.savez_compressed(output, grams=grams, traces=traces)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                state_sha256=report["state_sha256"],
                probes=report["probes"],
                provenance=provenance,
                sha256=digest(output),
                results=rows,
                full_model_accepted=False,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
