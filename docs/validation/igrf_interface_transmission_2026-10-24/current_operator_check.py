"""Check reusable full-current harmonics against saved physical sources.

The completed poloidal control contracted eighteen currents before
source integration. This check keeps ALL current coordinates in the
prepared map, applies selected and random full-space directions, and
checks its work adjoint. Only one shell is retained at a time. No
energy tail, boundary law or dynamic degree of freedom is changed.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.prepared_arrays import disk_array
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from toroidal_operator_check import operator_array_bytes


def main():
    """Measure the unchanged current map before caching many spheres."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--source-order", type=int)
    parser.add_argument("--longitudes", type=int)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--probes", type=int, nargs="+", default=[17, 3, 10])
    parser.add_argument(
        "--disk-backed",
        action="store_true",
        help="Back prepared geometry with read-only NPY arrays in the output parts.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve completed evidence; choose a new output.")
    provenance = {}
    saved, report = read_arrays(args.reference.with_suffix(".npz"), provenance)
    source_report_path = Path(report["options"]["reference"])
    source_report = json.loads(source_report_path.read_text())
    state_path = Path(source_report["options"]["solve"])
    state = json.loads(state_path.read_text())
    geometry_path = Path(state["geometry"])
    for path, expected in (
        (source_report_path, report["provenance"][str(source_report_path)]),
        (state_path, report["provenance"][str(state_path)]),
        (geometry_path, report["provenance"][str(geometry_path)]),
    ):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError("Changed physical input: " + str(path))
        provenance[str(path)] = digest
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    keep = saved["degrees"] <= args.degree
    np.testing.assert_array_equal(np.asarray(basis.n), saved["degrees"][keep])
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    coordinates = current.coordinates()
    source_order = (
        report["options"]["source_order"] if args.source_order is None else args.source_order
    )
    longitudes = report["options"]["longitudes"] if args.longitudes is None else args.longitudes
    if source_order < 1 or longitudes <= 2 * (
        args.degree + max(current.closed[1], current.cap[1])
    ):
        parser.error("Resolve the current and observation bandwidths in the source rule.")
    samples = np.load(report["samples_path"], mmap_mode="r")
    rng = np.random.default_rng(825)
    values = np.column_stack(
        (
            saved["amplitudes"][:, args.probes],
            rng.normal(size=current.count) / np.sqrt(current.count),
        )
    )
    for path in (
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(disk_array.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path(load_tube_geometry.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    parts.mkdir()
    started, results = perf_counter(), []
    for index in args.indices:
        reference = report["shell_results"][index]
        raw = np.asarray(samples[index])
        if hashlib.sha256(raw.tobytes()).hexdigest() != reference["sample_sha256"]:
            raise ValueError("Changed physical source sample: " + str(index))
        before = perf_counter()
        operator, storage = shell_current_operator(
            geometry,
            basis,
            reference["radius"],
            coordinates,
            order=source_order,
            longitudes=longitudes,
            method="ducc",
            storage=(parts / f"source-{index:03d}") if args.disk_backed else None,
        )
        preparation = perf_counter() - before
        before = perf_counter()
        observed = operator(values)
        forward_seconds = perf_counter() - before
        expected = raw[keep][:, args.probes]
        difference = reference["factor"] * observed[2, :, : len(args.probes)] - expected
        errors = np.linalg.norm(difference, axis=0) / np.linalg.norm(expected, axis=0)
        work = rng.normal(size=observed.shape)
        before = perf_counter()
        returned = operator.adjoint()(work)
        adjoint_seconds = perf_counter() - before
        lhs = observed.reshape(-1, len(values.T)).T @ work.reshape(-1, len(values.T))
        rhs = values.T @ returned
        pairing_error = np.linalg.norm(lhs - rhs) / (np.linalg.norm(lhs) + np.linalg.norm(rhs))
        coefficients = np.linspace(-0.3, 0.7, len(values.T))
        before = perf_counter()
        single = operator(values @ coefficients)
        single_seconds = perf_counter() - before
        combined = observed @ coefficients
        additivity_error = np.linalg.norm(single - combined) / np.linalg.norm(combined)
        row = dict(
            index=index,
            radius=reference["radius"],
            current_count=current.count,
            harmonic_count=basis.coefficient_count,
            preparation_seconds=preparation,
            forward_seconds=forward_seconds,
            adjoint_seconds=adjoint_seconds,
            single_seconds=single_seconds,
            retained_array_bytes=operator_array_bytes(operator),
            storage=storage,
            df_sample_relative_errors=errors.tolist(),
            adjoint_relative_error=float(pairing_error),
            additivity_relative_error=float(additivity_error),
            passed=bool(max(*errors, pairing_error, additivity_error) < 1e-9),
        )
        # Preserve unfavorable checks before applying acceptance.
        (parts / f"shell-{index:03d}.json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n"
        )
        results.append(row)
        print(json.dumps(row), flush=True)
        del operator, observed, work, returned
        gc.collect()
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed validation input: " + path)
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["state_sha256"],
        source_sample_path=report["samples_path"],
        selected_probes=[report["probes"][i] for i in args.probes],
        source_rule=dict(order=source_order, longitudes=longitudes),
        provenance=provenance,
        results=results,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not all(row["passed"] for row in results):
        raise ArithmeticError("Full-current source/adjoint checks failed; evidence is preserved.")


if __name__ == "__main__":
    main()
