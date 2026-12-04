"""Resolve missing cap FAC directions in the coupled boundary solve.

Only the bounded cap-current polynomial/Fourier space increases.
Preserve all old potentials, currents, sheets and physical load laws.
Each added current has zero net flux and zero grazing residue.
It needs neither a new sheet nor a tied potential. Prepare loads on BOTH
spheres, then include every Hall cross term and re-solve the full state.
No electric residual is used to construct a current or boundary field.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    cap_current_coordinates,
    cap_current_modes,
    lower_surface_jacobian,
    potential_boundary_modes,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from experiments.igrf.spectral_energy import refined_current_coordinates
from scipy.linalg import cho_factor, lu_factor, lu_solve
from scripts.tools.check_igrf_tube_field import lower_current_potential
from steady_check import (
    INNER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    interpolate_lower_potential_gradient,
    read_steady,
)
from work import lower_scalar_maps


def cap_coordinate_indices(old_count, old_shape, new_shape):
    """Embed old currents without changing either leg's coordinates."""
    old_cap_count, new_cap_count = np.prod(old_shape), np.prod(new_shape)
    first = old_count - 2 * old_cap_count
    grid = np.arange(new_cap_count).reshape(new_shape)
    old = grid[: old_shape[0], : old_shape[1]].ravel()
    new = np.setdiff1d(grid.ravel(), old)
    retained = np.r_[np.arange(first), first + old, first + new_cap_count + old]
    added = np.r_[first + new, first + new_cap_count + new]
    return retained, added


def main():
    """Prepare once, then compare nested coupled re-solves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--upper", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--longitude-degree", type=int)
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--work-order", type=int, default=16)
    parser.add_argument("--sources", type=Path)
    parser.add_argument(
        "--paired-potentials",
        action="store_true",
        help="Reuse each added CF scalar as an independent lower DF potential too.",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a fresh output; existing evidence is not overwritten.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    if "closed_log_amplitudes" in h or "lower_current_potential_indices" in h:
        parser.error("Use the polynomial-current parent to isolate cap refinement.")
    options = parent["physical_options"]
    old_degree, old_m = options["cap_degree"], options["cap_longitude_degree"]
    m = old_m if args.longitude_degree is None else args.longitude_degree
    if args.degree < old_degree or m < old_m or (args.degree, m) == (old_degree, old_m):
        parser.error("Refinement must retain old degrees and add cap-current directions.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    old_count, base = h["current_amplitudes"].shape[1], h["coordinates"].shape[1]
    cap, cap_balance = cap_current_coordinates(geometry, args.degree, m)
    old_cap_count = h["cap_coordinates"].shape[1]
    old_shape, new_shape = (old_degree - 3, 2 * old_m + 1), (args.degree - 3, 2 * m + 1)
    keep, added = cap_coordinate_indices(old_count, old_shape, new_shape)
    first_cap = old_count - 2 * old_cap_count
    old_columns = keep[first_cap : first_cap + old_cap_count] - first_cap
    old_rows = (
        np.arange(len(cap))
        .reshape(args.degree + 1, 2 * m + 1)[: old_degree + 1, : 2 * old_m + 1]
        .ravel()
    )
    np.testing.assert_allclose(
        cap[np.ix_(old_rows, old_columns)], h["cap_coordinates"], rtol=2e-13, atol=2e-14
    )
    S, degree, current_m = refined_current_coordinates(
        h["coordinates"], options["closed_degree"], options["closed_longitude_degree"], cap, m
    )
    new_count = len(added)
    width = (args.degree + 1) * (2 * m + 1)
    raw = np.zeros((3 * width + 2 * (2 * m + 1), new_count))
    per_leg = new_count // 2
    new_columns = added[:per_leg] - first_cap
    raw[width : 2 * width, :per_leg] = cap[:, new_columns]
    raw[2 * width : 3 * width, per_leg:] = cap[:, new_columns]
    geometry_path = Path(parent["geometry"])
    upper_metadata = json.loads(args.upper.with_suffix(".json").read_text())
    if hashlib.sha256(args.upper.read_bytes()).hexdigest() != upper_metadata["sha256"]:
        parser.error("Changed upper preparation.")
    if (
        upper_metadata["provenance"][str(geometry_path)]
        != parent["provenance"][str(geometry_path)]
    ):
        parser.error("Upper and lower sources must share one geometry.")
    with np.load(args.upper) as data:
        np.testing.assert_array_equal(data["current_amplitudes"], h["current_amplitudes"])
        upper = {k: data[k] for k in ("points", "labels", "region", "leg", "weights")}
        upper_old = data["current_field"]
    lower = {k: h["lower_source_" + k] for k in ("points", "labels", "region", "leg")}
    if args.sources is None:
        values = np.empty((len(lower["points"]), new_count))
        gradients = np.empty((len(values), 3, new_count))
        upper_field = np.empty((len(upper["points"]), 3, new_count))
        for domain, table in (("lower", lower), ("upper", upper)):
            longitudes, membership = np.unique(table["labels"][:, 1], return_inverse=True)
            for i in range(len(longitudes)):
                rows = membership == i
                sample = {k: v[rows] for k, v in table.items()}
                if domain == "lower":
                    values[rows], gradients[rows] = lower_current_potential(
                        geometry,
                        sample,
                        raw,
                        order=args.source_order,
                        radial_degree=args.degree,
                        longitude_degree=m,
                    )
                else:
                    upper_field[rows] = cap_current_modes(
                        geometry,
                        sample,
                        cap[:, new_columns],
                        source_order=args.source_order,
                        longitude_degree=m,
                        lower=False,
                    )
                if i % 16 == 0:
                    print("Cap sources", domain, i + 1, "/", len(longitudes), flush=True)
        prepared = lower_scalar_maps(
            dict(
                lower,
                current_values=values,
                current_gradients=gradients,
                current_amplitudes=raw,
                current_longitude_degree=m,
            ),
            geometry,
            kinds=("current",),
        )
    else:
        metadata = json.loads(args.sources.with_suffix(".json").read_text())
        if hashlib.sha256(args.sources.read_bytes()).hexdigest() != metadata["sha256"]:
            parser.error("Changed cap sources.")
        if (
            metadata["parent_steady_sha256"] != parent["sha256"]
            or metadata["upper_sha256"] != upper_metadata["sha256"]
        ):
            parser.error("Sources belong to another retained trial or upper rule.")
        maximum = metadata["physical_options"]["cap_degree"]
        maximum_m = metadata["physical_options"]["cap_longitude_degree"]
        if args.degree > maximum or m > maximum_m:
            parser.error("Prepared sources do not cover the requested degrees.")
        _, source_added = cap_coordinate_indices(
            old_count, old_shape, (maximum - 3, 2 * maximum_m + 1)
        )
        half = len(source_added) // 2
        rows, columns = np.divmod(new_columns, 2 * m + 1)
        source_columns = rows * (2 * maximum_m + 1) + columns
        indices = np.searchsorted(source_added[:half] - first_cap, source_columns)
        selected = np.r_[indices, half + indices]
        with np.load(args.sources) as data:
            prepared = {
                k: data[k][..., selected] if k.startswith("lower_current_") else data[k]
                for k in data.files
                if k.startswith("lower_")
            }
            upper_field = data["upper_field"][..., selected]
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.upper,
        args.upper.with_suffix(".json"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("work.py"),
        Path(__file__).with_name("steady_check.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/scalar_sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
    ]
    if args.sources is not None:
        paths += [args.sources, args.sources.with_suffix(".json")]
    metadata = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        geometry=str(geometry_path),
        parent_steady_sha256=parent["sha256"],
        upper_sha256=upper_metadata["sha256"],
        physical_options=dict(options, cap_degree=args.degree, cap_longitude_degree=m),
        executed_source=Path(__file__).read_text(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    if args.prepare_only:
        np.savez_compressed(args.output, **prepared, upper_field=upper_field, raw=raw)
    else:
        with np.load(args.steady) as data:
            old_D, old_f = data["D"], data["f"]
        old_size = len(old_f)
        added_count = new_count * (2 if args.paired_potentials else 1)
        cross, reverse = np.zeros((old_size, added_count)), np.zeros((added_count, old_size))
        block, force = np.zeros((added_count, added_count)), np.zeros(added_count)
        scalar, grid, interpolation = lower_scalar_source(h, {}, kind="current")
        tied, _, tied_interpolation = lower_scalar_source(h, {}, kind="lifting")
        new_scalar, new_grid, new_interpolation = lower_scalar_source(prepared, {}, kind="current")
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.work_order,
            longitudes=len(np.unique(lower["labels"][:, 1])),
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=h["lower_source_breakpoints"],
        )
        field = igrf_snapshot()
        for domain, table in (("lower", rule), ("upper", upper)):
            active = np.r_[
                np.arange(lc) if domain == "lower" else np.arange(lc, first),
                first + np.arange(old_count),
            ]
            for start in range(0, len(table["points"]), 256):
                sample = {k: v[start : start + 256] for k, v in table.items()}
                if domain == "lower":
                    jac = lower_surface_jacobian(geometry, sample)
                    sample["surface_jacobian"] = jac
                    old = interpolate_lower_potential_gradient(
                        scalar, grid, sample, jac, **interpolation
                    )
                    lifting = interpolate_lower_potential_gradient(
                        tied, grid, sample, jac, **tied_interpolation
                    )
                    old[..., :base] += np.cross(
                        sample["points"][..., None] / INNER, lifting, axis=1
                    )
                    new = interpolate_lower_potential_gradient(
                        new_scalar, new_grid, sample, jac, **new_interpolation
                    )
                else:
                    old, new = upper_old[start : start + 256], upper_field[start : start + 256]
                if args.paired_potentials:
                    # The same continuous scalar supplies CF and DF
                    # lower currents, with INDEPENDENT amplitudes.
                    # Its potential continuation has zero upper scalar
                    # trace, hence no additional upper tangential load.
                    potential = (
                        np.cross(sample["points"][..., None] / INNER, new, axis=1)
                        if domain == "lower"
                        else np.zeros_like(new)
                    )
                    new = np.concatenate((new, potential), axis=-1)
                free = potential_boundary_modes(
                    trial, geometry, sample, trial["projection"], lower=domain == "lower"
                )
                old = np.concatenate((free, old), axis=-1)
                old_load, old_E, drive = boundary_electric(
                    field, sample["points"], old, sheet_current=old if domain == "lower" else None
                )
                new_load, new_E, _ = boundary_electric(
                    field, sample["points"], new, sheet_current=new if domain == "lower" else None
                )
                weight = sample["weights"]
                cross[active] += np.einsum("pci,pcj,p->ij", old_load, new_E, weight, optimize=True)
                reverse[:, active] += np.einsum(
                    "pci,pcj,p->ij", new_load, old_E, weight, optimize=True
                )
                block += np.einsum("pci,pcj,p->ij", new_load, new_E, weight, optimize=True)
                force += np.einsum("pci,pc,p->i", new_load, drive, weight, optimize=True)
                if start % 8192 == 0:
                    print("Cap work", domain, start, "/", len(table["points"]), flush=True)
        inverse = lu_solve(lu_factor(old_D), cross)
        schur = block - reverse @ inverse
        added_state = np.linalg.solve(schur, -force - reverse @ h["steady"])
        retained_state = h["steady"] - inverse @ added_state
        order = np.r_[np.arange(first), first + keep, first + added]
        if args.paired_potentials:
            order = np.r_[order, len(order) + np.arange(new_count)]
            h["lower_current_potential_indices"] = added
        D, f, state = (
            np.empty((len(order), len(order))),
            np.empty(len(order)),
            np.empty(len(order)),
        )
        D[np.ix_(order, order)] = np.block([[old_D, cross], [reverse, block]])
        f[order], state[order] = np.r_[old_f, force], np.r_[retained_state, added_state]
        scale = np.sqrt(np.diag(D))
        cho_factor((D + D.T) / (2 * scale[:, None] * scale[None, :]))
        for key in ("values", "slopes", "endpoints", "footprint_derivatives"):
            name = "lower_current_" + key
            joined = np.empty((*h[name].shape[:-1], S.shape[1]))
            joined[..., keep], joined[..., added] = h[name], prepared[name]
            h[name] = joined
        h.update(
            cap_coordinates=cap,
            cap_balance=cap_balance,
            cap_degree=np.array(args.degree),
            cap_longitude_degree=np.array(m),
            current_amplitudes=S,
            current_degree=np.array(degree),
            current_longitude_degree=np.array(current_m),
            D=D,
            f=f,
            steady=state,
        )
        np.savez_compressed(args.output, **h)
        metadata.update(
            dimension=len(state),
            added_current_count=new_count,
            added_potential_count=new_count if args.paired_potentials else 0,
            relative_steady_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
            schur_condition=float(np.linalg.cond(schur)),
            scaled_symmetric_work_cholesky=True,
            lower_retained_source_grid_unchanged=True,
            added_net_current_residual=float(np.max(abs(cap_balance @ cap[:, new_columns]))),
        )
    metadata.update(
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    print("Saved cap refinement", args.output, flush=True)


if __name__ == "__main__":
    main()
