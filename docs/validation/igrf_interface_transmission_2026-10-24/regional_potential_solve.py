"""Use one local lower-potential space in the coupled steady problem.

Retain all transported FACs, sheets, tied singular potentials, upper
fields and boundary laws. Replace overlapping lower global/regional
potentials by the regional scalar basis alone. Hermite endpoint traces
include the constant exactly; omit that one known gauge, not small
singular values. Keep the same spline mesh and longitude resolution.

This is a different finite trial space, NOT a coordinate change or a
validated dynamic model. Reuse unchanged physical current samples and
their work. Rebuild every affected potential/Hall pairing from fields.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import added_closed_modes
from experiments.igrf.boundary_geometry import lower_surface_jacobian, regional_traces
from scipy.linalg import cho_factor, lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs
from steady_check import INNER, boundary_electric, igrf_snapshot, read_steady


def main():
    """Rebuild potential work and solve the retained coupled model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--intervals", type=int, help="Coarsen on divisors of the saved source mesh."
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence path.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    if "closed_degree" not in parent or h.get("trial_lower_closed_log_remainder", False):
        parser.error("Use the recorded closed-current refinement before remainder enrichment.")
    source_path = Path(parent["options"]["steady"])
    source, _, source_report = read_steady(source_path)
    if parent["parent_steady_sha256"] != source_report["sha256"]:
        raise ValueError("Changed parent source state.")
    added, insertion, _ = added_closed_modes(source, parent["closed_degree"])
    raw = source["current_amplitudes"]
    np.testing.assert_array_equal(
        h["current_amplitudes"], np.column_stack((raw[:, :insertion], added, raw[:, insertion:]))
    )
    parts, added_parts = source_path.with_suffix(".parts"), args.steady.with_suffix(".parts")
    manifest = json.loads((parts / "inputs.json").read_text())
    if manifest["options"] != source_report["options"]:
        raise ValueError("Source samples use a different work rule.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if args.intervals is not None:
        if args.intervals < 1 or int(trial["lower_interface_intervals"]) % args.intervals:
            parser.error("The saved work rule must split at every new spline knot.")
        trial["lower_interface_intervals"] = np.array(args.intervals)
    old_lower = int(trial["upper_interface_start"])
    upper = trial["upper_potential_coordinates"].shape[-1]
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    bubbles = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
    lower = (4 * bubbles + 2 + 4 + 4) * width - 1
    trial.update(
        lower_potential_degree=np.array(0),
        lower_interface_hermite_traces=np.array(True),
        lower_interface_coordinates=np.eye(lower),
        projection=np.empty((0, lower)),
        upper_interface_start=np.array(lower),
    )
    size = lower + len(h["steady"]) - old_lower
    D, f = np.zeros((size, size)), np.zeros(size)
    with np.load(args.steady) as saved:
        D[lower:, lower:] = saved["D"][old_lower:, old_lower:]
        f[lower:] = saved["f"][old_lower:]
    field = igrf_snapshot()
    base = h["coordinates"].shape[1]
    files = [
        args.steady,
        args.steady.with_suffix(".json"),
        source_path,
        source_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        parts / "inputs.json",
        added_parts / "inputs.json",
        Path(regional_traces.__code__.co_filename),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

    def integrate(i):
        old_path, new_path = parts / f"lower-{i:03d}.npz", added_parts / f"lower-{i:03d}.npz"
        digests = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (old_path, new_path)
        }
        if parent["provenance"][str(old_path)] != digests[str(old_path)]:
            raise ValueError(f"Changed source samples: {old_path}")
        with np.load(old_path) as saved, np.load(new_path) as added_fields:
            table = {k: saved[k] for k in ("points", "labels", "weights", "region", "leg")}
            current = np.concatenate(
                (
                    saved["current_gradients"][..., :insertion],
                    added_fields["current"],
                    saved["current_gradients"][..., insertion:],
                ),
                axis=-1,
            )
            current[..., :base] += np.cross(
                table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
            )
            current = np.concatenate((current, saved["log_current"]), axis=-1)
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        _, gradient = regional_traces(
            table,
            geometry,
            int(trial["lower_interface_order"]),
            logarithmic=True,
            shared_footprints=True,
            hermite_traces=True,
            radial_intervals=int(trial["lower_interface_intervals"]),
            longitude_degree=int(trial["lower_interface_longitude_degree"]),
        )
        potential = np.cross(table["points"][..., None] / INNER, gradient, axis=1)
        _, Ep, drive = boundary_electric(
            field, table["points"], potential, sheet_current=potential
        )
        _, Ec, _ = boundary_electric(field, table["points"], current, sheet_current=current)
        w = table["weights"]
        return (
            np.einsum("pci,pcj,p->ij", potential, Ep, w, optimize=True),
            np.einsum("pci,pcj,p->ij", potential, Ec, w, optimize=True),
            np.einsum("pci,pcj,p->ij", current, Ep, w, optimize=True),
            np.einsum("pci,pc,p->i", potential, drive, w, optimize=True),
            digests,
        )

    # Bounded batches; deterministic longitude accumulation.
    longitudes = manifest["options"]["longitudes"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, longitudes, 4):
            for block, forward, reverse, forcing, digests in pool.map(
                integrate, range(start, min(start + 4, longitudes))
            ):
                D[:lower, :lower] += block
                D[:lower, lower + upper :] += forward
                D[lower + upper :, :lower] += reverse
                f[:lower] += forcing
                provenance.update(digests)
            print(
                "Regional potential work",
                start + 4,
                "of",
                longitudes,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    scale = np.sqrt(np.diag(D))
    balanced = D / (scale[:, None] * scale[None, :])
    cho_factor((balanced + balanced.T) / 2)
    factor = lu_factor(balanced)
    state = lu_solve(factor, -f / scale) / scale
    rcond, info = get_lapack_funcs("gecon", (balanced,))(factor[0], np.linalg.norm(balanced, 1))
    if info:
        raise ArithmeticError(f"Condition estimate failed: {info}")
    h.update({f"trial_{k}": v for k, v in trial.items()})
    h.update(D=D, f=f, steady=state)
    np.savez_compressed(args.output, **h)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        parent_steady=str(args.steady),
        parent_steady_sha256=parent["sha256"],
        physical_options=dict(
            parent["physical_options"], lower_intervals=int(trial["lower_interface_intervals"])
        ),
        work_rule=manifest["options"],
        dimension=size,
        lower_potential_dimension=lower,
        scaled_symmetric_work_cholesky=True,
        scaled_reciprocal_condition_estimate=float(rcond),
        relative_steady_residual=float(
            np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
        ),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved regional trial", args.output, "reciprocal condition", rcond, flush=True)


if __name__ == "__main__":
    main()
