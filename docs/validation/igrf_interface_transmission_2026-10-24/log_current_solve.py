"""Couple logarithmic closed FACs to the unchanged magnetic trial.

The new current follows B0 on both legs. Its lower load is the complete
Green CF current; its upper endpoint load is zero. Existing free
potentials, FACs, sheets and both physical boundary laws remain. All
old/new Hall cross terms enter D, with no additional equation or fitted
asymptotic constraint. The result is a steady control, not a trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_log_sources import evaluate_closed_log_sources
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from experiments.igrf.scalar_sources import lower_scalar_source
from scipy.linalg import cho_factor, lu_factor, lu_solve
from steady_check import (
    INNER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    interpolate_lower_potential_gradient,
    read_steady,
)


def main():
    """Assemble cross terms and re-solve the full boundary system."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a fresh output; existing evidence is not overwritten.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    if "closed_log_amplitudes" in h or "lower_current_potential_indices" in h:
        parser.error("Start from a polynomial-current parent without extra state families.")
    prepared = json.loads(args.sources.with_suffix(".json").read_text())
    if hashlib.sha256(args.sources.read_bytes()).hexdigest() != prepared["sha256"]:
        parser.error("Changed logarithmic current sources.")
    geometry_path = Path(parent["geometry"])
    geometry_hash = parent["provenance"][str(geometry_path)]
    if prepared["provenance"][str(geometry_path)] != geometry_hash:
        parser.error("The new currents and old trial must use the same geometry.")
    with np.load(args.sources) as source:
        h.update({k: source[k] for k in source.files})
    with np.load(args.steady) as source:
        old_D, old_f = source["D"], source["f"]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    base = h["coordinates"].shape[1]
    nc = h["current_amplitudes"].shape[1]
    old_count = first + nc
    new_count = h["closed_log_amplitudes"].shape[1]
    active = np.r_[np.arange(lc), first + np.arange(nc)]
    cross = np.zeros((old_count, new_count))
    reverse = np.zeros((new_count, old_count))
    block, force = np.zeros((new_count, new_count)), np.zeros(new_count)
    retained_control = np.zeros(old_count)
    field = igrf_snapshot()
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=np.union1d(h["lower_source_breakpoints"], h["closed_log_breakpoints"]),
    )
    scalar, grid, interpolation = lower_scalar_source(h, {}, kind="current")
    tied_scalar, _, tied_interpolation = lower_scalar_source(h, {}, kind="lifting")
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        jacobian = lower_surface_jacobian(geometry, table)
        table["surface_jacobian"] = jacobian
        current = interpolate_lower_potential_gradient(
            scalar, grid, table, jacobian, **interpolation
        )
        tied = interpolate_lower_potential_gradient(
            tied_scalar, grid, table, jacobian, **tied_interpolation
        )
        current[..., :base] += np.cross(table["points"][..., None] / INNER, tied, axis=1)
        free = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        old_K = np.concatenate((free, current), axis=-1)
        _, new_K = evaluate_closed_log_sources(h, geometry, table)
        _, old_E, drive = boundary_electric(field, table["points"], old_K, sheet_current=old_K)
        _, new_E, _ = boundary_electric(field, table["points"], new_K, sheet_current=new_K)
        weights = table["weights"]
        cross[active] += np.einsum("pci,pcj,p->ij", old_K, new_E, weights, optimize=True)
        reverse[:, active] += np.einsum("pci,pcj,p->ij", new_K, old_E, weights, optimize=True)
        block += np.einsum("pci,pcj,p->ij", new_K, new_E, weights, optimize=True)
        force += np.einsum("pci,pc,p->i", new_K, drive, weights, optimize=True)
        retained_control[active] += np.einsum(
            "pci,pc,p->i", old_K, old_E @ h["steady"][active] + drive, weights, optimize=True
        )
        if start % 8192 == 0:
            print("Coupled work", start, "/", len(rule["points"]), flush=True)
    # Reuse the unchanged old block, not its state. Block elimination
    # solves exactly the FULL nonsymmetric system, retaining both Hall
    # directions. No pseudoinverse, cutoff or new boundary constraint.
    inverse_cross = lu_solve(lu_factor(old_D), cross)
    schur = block - reverse @ inverse_cross
    new_state = np.linalg.solve(schur, -force - reverse @ h["steady"])
    old_state = h["steady"] - inverse_cross @ new_state
    D = np.block([[old_D, cross], [reverse, block]])
    f, state = np.r_[old_f, force], np.r_[old_state, new_state]
    scale = np.sqrt(np.diag(D))
    symmetric = (D + D.T) / (2 * scale[:, None] * scale[None, :])
    cho_factor(symmetric)  # Reject loss of passivity; never repair it.
    retained_work = old_state @ old_D @ old_state
    total_work = state @ D @ state
    h.update(D=D, f=f, steady=state)
    np.savez_compressed(args.output, **h)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.sources,
        args.sources.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("closed_log_sources.py"),
        Path(__file__).with_name("steady_check.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        geometry=str(geometry_path),
        physical_options=parent["physical_options"],
        parent_steady_sha256=parent["sha256"],
        dimension=len(state),
        added_current_count=new_count,
        relative_steady_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        scaled_symmetric_work_cholesky=True,
        schur_condition=float(np.linalg.cond(schur)),
        retained_part_work=float(retained_work),
        coupled_state_work=float(total_work),
        lower_retained_control=retained_control.tolist(),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Saved coupled steady solve; independent closure still required", args.output, flush=True
    )


if __name__ == "__main__":
    main()
