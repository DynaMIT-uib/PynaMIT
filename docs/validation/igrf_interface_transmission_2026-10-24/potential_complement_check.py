"""Resolve added potential work in the independent Pedersen complement.

Raw added tests can overlap the retained space. This diagnostic removes
that overlap in the physical dissipation norm, without changing the
steady state, equations, source functions or trial. No eigenvalue is
clipped and no numerical null direction is discarded.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    potential_work_moments,
    refined_lower_potential_traces,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from scipy.linalg import cho_factor, cho_solve
from sources import boundary_values
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady


def main():
    """Reintegrate independent tests on one unchanged steady state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--weak-report", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite evidence.")
    started = perf_counter()
    h, geometry, metadata = read_steady(args.steady)
    weak_report = json.loads(args.weak_report.read_text())
    if weak_report["steady_sha256"] != metadata["sha256"]:
        parser.error("The weak report belongs to another steady state.")
    weak = max(
        (r for r in weak_report["results"] if r["kind"] == "lower_weak_tests"),
        key=lambda r: r["order"],
    )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    knots = np.asarray(weak["closed_knots"])
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    top = np.argsort(np.abs(weak["added_relative_work"]))[-4:]
    selected = np.union1d(np.arange(2 * len(knots)) * width, top)
    labels = [
        dict(
            index=int(i),
            leg=int(i // (len(knots) * width)),
            knot=float(knots[(i // width) % len(knots)]),
            fourier_index=int(i % width),
        )
        for i in selected
    ]
    with np.load(args.steady) as data:
        block = data["D"][:count, :count]
        retained_gram = (block + block.T) / 2
    factor = cho_factor(retained_gram)
    first = count + trial["upper_potential_coordinates"].shape[-1]
    current = h["steady"][first : first + h["current_amplitudes"].shape[1], None]
    base = h["coordinates"].shape[1]
    lower_sources = {
        kind: lower_scalar_source(h, {}, kind=kind, amplitudes=amplitudes)
        for kind, amplitudes in (("current", current), ("lifting", current[:base]))
    }
    field, rows = igrf_snapshot(), []
    for order in args.orders:
        cross = np.zeros((count, len(selected)))
        gram = np.zeros((len(selected), len(selected)))
        retained_work, added_work = np.zeros(count), np.zeros(len(selected))
        power = 0.0
        adjoint_check = {}
        breakpoints = np.union1d(h["lower_source_breakpoints"], knots)
        if "closed_log_breakpoints" in h:
            breakpoints = np.union1d(breakpoints, h["closed_log_breakpoints"])
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=weak["longitudes"],
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=breakpoints,
        )
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            jacobian = lower_surface_jacobian(geometry, table)
            table["surface_jacobian"] = jacobian
            load, E, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=24,
                cap_m=metadata["physical_options"]["cap_longitude_degree"],
                lower_sources=lower_sources,
            )
            retained = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True
            )
            _, gradient = refined_lower_potential_traces(
                trial,
                table,
                jacobian,
                closed_knots=knots,
                longitude_degree=int(trial["lower_interface_longitude_degree"]),
            )
            normal = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
            added = np.cross(normal[..., None], gradient[..., selected], axis=1)
            # Symmetrize the physical constitutive tensor, not a fitted
            # residual. Its Hall part is skew and contributes no norm.
            identity = np.broadcast_to(np.eye(3), (len(normal), 3, 3))
            _, R, _ = boundary_electric(field, table["points"], identity, sheet_current=identity)
            R = (R + R.swapaxes(1, 2)) / 2
            pedersen = np.einsum("pcd,pdi->pci", R, added)
            weights = table["weights"]
            pairing = np.einsum("pci,pcj,p->ij", retained, pedersen, weights, optimize=True)
            cross += pairing
            gram += np.einsum("pci,pcj,p->ij", added, pedersen, weights, optimize=True)
            retained_work += np.einsum("pci,pc,p->i", retained, E, weights, optimize=True)
            added_work += np.einsum("pci,pc,p->i", added, E, weights, optimize=True)
            power += np.einsum("pc,pc,p->", load, E, weights)
            if len(adjoint_check) < 2:
                for i in (0, len(selected) - 1):
                    if i in adjoint_check or not np.any(pairing[:, i]):
                        continue
                    check = potential_work_moments(
                        trial, geometry, table, trial["projection"], pedersen[..., i], lower=True
                    )
                    adjoint_check[i] = float(
                        np.linalg.norm(pairing[:, i] - check) / np.linalg.norm(check)
                    )
            if start % 8192 == 0:
                print("Complement", order, start, "/", len(rule["points"]), flush=True)
        projection = cho_solve(factor, cross)
        schur = gram - cross.T @ projection
        schur = (schur + schur.T) / 2
        residual = added_work - projection.T @ retained_work
        eigenvalues = np.linalg.eigvalsh(schur)
        row = dict(
            order=order,
            points=len(rule["points"]),
            lower_dissipation=float(power),
            raw_gram=gram.tolist(),
            complement_gram=schur.tolist(),
            complement_eigenvalues=eigenvalues.tolist(),
            raw_work=added_work.tolist(),
            retained_work=retained_work.tolist(),
            complement_work=residual.tolist(),
            raw_relative_work=(added_work / np.sqrt(np.diag(gram) * power)).tolist(),
            complement_to_raw_squared_norm=(np.diag(schur) / np.diag(gram)).tolist(),
            projection_solve_relative_residual=float(
                np.linalg.norm(retained_gram @ projection - cross) / np.linalg.norm(cross)
            ),
            maximum_moment_adjoint_check=max(adjoint_check.values()),
            cross_gram_sha256=hashlib.sha256(cross.tobytes()).hexdigest(),
        )
        try:
            schur_factor = cho_factor(schur)
        except np.linalg.LinAlgError as error:
            row.update(complement_positive=False, failure=str(error))
        else:
            row.update(
                complement_positive=True,
                complement_relative_work=(residual / np.sqrt(np.diag(schur) * power)).tolist(),
                selected_complement_dual_norm=float(
                    np.sqrt(residual @ cho_solve(schur_factor, residual) / power)
                ),
                complement_condition=float(eigenvalues[-1] / eigenvalues[0]),
            )
        rows.append(row)
        print(
            "Complete",
            order,
            row.get("selected_complement_dual_norm", row.get("failure")),
            flush=True,
        )
    files = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.weak_report,
        Path(metadata["geometry"]),
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=metadata["sha256"],
        selected=labels,
        norm="Physical Pedersen work; retained Gpp is sym(Dpp), added tests use identical constitutive law.",
        interpretation="Selected-complement dual residual, NOT pointwise E/curl error or complete coupled-space error bound.",
        retained_gram_sha256=hashlib.sha256(retained_gram.tobytes()).hexdigest(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        rows=rows,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
