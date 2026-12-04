"""Check reusable energy actions against saved physical fields.

This checks the complete retained harmonic form, including both boundary
scalars, the lower ball and current/potential cross terms. It does NOT
declare that a finite-band observer is a full-trial dynamic mass matrix.
Report that rank distinction explicitly instead of masking null energy
directions with regularization. Preserve the old observer as evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import harmonic_energy_operator, radial_energy_blocks
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import OUTER


def main():
    """Compare repeated actions with saved volume energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnetic", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    provenance = {}
    data, report = read_arrays(args.magnetic.with_suffix(".npz"), provenance)
    solve = Path(report["options"]["solve"])
    state, solve_report = read_arrays(solve.with_suffix(".npz"), provenance)
    if solve_report["sha256"] != report["state_sha256"]:
        parser.error("Magnetic observation and solve refer to different states.")
    for path in (Path(__file__), Path(radial_energy_blocks.__code__.co_filename)):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    ell = data["degrees"]
    coefficients = data["coefficients"]
    nr, nh = len(coefficients), len(ell)
    options = report["options"]
    started = perf_counter()
    blocks = radial_energy_blocks(
        np.unique(ell),
        nr,
        green_order=options["green_order"],
        energy_order=options["energy_order"],
    )
    operator = harmonic_energy_operator(ell, blocks)
    preparation = perf_counter() - started
    # Independent potential and free-current contributions, not two
    # copies of a total state. Their mixed work recovers the original
    # observer's physical cross integral, before the coordinate shift.
    fields = np.zeros((2 + 2 * nr, nh, 2))
    current_upper = OUTER * data["current_boundary"][1, 1, :, 0]
    fields[0, :, 0] = data["traces"][0, 0, :, 0]
    fields[1, :, 0] = data["traces"][1, 0, :, 0] - current_upper
    fields[1, :, 1] = current_upper
    fields[2 : 2 + nr, :, 1] = coefficients[:, 0, :, 0]
    fields[2 + nr :, :, 1] = coefficients[:, 2, :, 0]
    started = perf_counter()
    work = operator(fields)
    first_action = perf_counter() - started
    gram = fields.reshape(-1, 2).T @ work.reshape(-1, 2)
    previous = report["finite_band_energy"]
    expected = np.array(
        [
            [previous["potential"][0][0], previous["current_potential_twice"][0][0] / 2],
            [previous["current_potential_twice"][0][0] / 2, previous["current"][0][0]],
        ]
    )
    started = perf_counter()
    for _ in range(10):
        repeated = operator(fields)
    repeated_action = (perf_counter() - started) / 10
    # An independent direction, with all radial and potential entries,
    # tests the transpose. This is an algebraic test, not a trajectory.
    rng = np.random.default_rng(735)
    probe = rng.normal(size=(*operator.input_shape, 2))
    adjoint = operator.rmatmat(probe.reshape(-1, 2))
    left = probe.reshape(-1, 2).T @ work.reshape(-1, 2)
    right = adjoint.T @ fields.reshape(-1, 2)
    scalar_counts = {}
    for name in ("lower", "upper"):
        nodes, width = state[name + "_scalar"].shape[:2]
        scalar_counts[name] = nodes * width - (2 * width - 1)
    total = gram.sum()
    checks = dict(
        relative_complete_energy_error=float((total - previous["direct"][0][0]) / total),
        relative_mixed_gram_error=float(
            np.linalg.norm(gram - expected) / np.linalg.norm(expected)
        ),
        relative_adjoint_error=float(np.linalg.norm(left - right) / np.linalg.norm(left)),
        repeated_action_bit_identical=bool(np.array_equal(repeated, work)),
    )
    for path, expected_hash in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected_hash:
            raise ValueError("Changed magnetic-action input: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"), degrees=np.unique(ell), blocks=blocks, gram=gram
    )
    result = dict(
        scope=__doc__,
        magnetic_report=str(args.magnetic),
        state_sha256=report["state_sha256"],
        provenance=provenance,
        checks=checks,
        gram_potential_current=gram.tolist(),
        saved_independent_gram=expected.tolist(),
        preparation_seconds=preparation,
        first_action_seconds=first_action,
        repeated_action_seconds=repeated_action,
        stored_radial_block_bytes=blocks.nbytes,
        unexpanded_harmonic_matrix_bytes=(operator.shape[0] ** 2) * 8,
        rank_scope=dict(
            independent_scalar_coordinates=scalar_counts,
            retained_harmonics_per_scalar=nh,
            scalar_nullity_lower_bound={
                name: max(0, count - nh) for name, count in scalar_counts.items()
            },
            explanation="The observer is a quadrature action, not an invertible full-state mass. Scalar harmonics alone cannot cover these full spline trials. This is not a defect in the saved steady solve, which never used this mass.",
        ),
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Magnetic action checks", checks, flush=True)
    print("Preparation/action seconds", preparation, repeated_action, flush=True)
    print("Stored block bytes", blocks.nbytes, flush=True)


if __name__ == "__main__":
    main()
