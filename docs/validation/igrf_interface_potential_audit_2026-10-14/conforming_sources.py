"""Prepare consistent lower scalar currents, work and magnetic moments.

Keep the FACs, sheets, free potentials and upper load. The paired path
differentiates the scalar CF and transmission potentials, retaining
their source slopes and physical interface traces. Scalar-source
accuracy must be checked independently before a prepared trial is used.
The prepared output has no energy matrix or trajectory: surface_energy
must assemble its matching magnetic energy before it can be evolved.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from experiments.igrf.scalar_sources import (
    lifting_moments,
    lower_footprint_derivatives,
    lower_lifting_columns,
    lower_scalar_source,
)
from experiments.igrf.spectral_energy import refined_current_coordinates
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
    lower_potential_endpoints,
    source_hermite_breaks,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    footprint_transmission_factor,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def lower_work_change(h, options, geometry, source, closed, cap):
    """Replace lower-current work, retaining both Hall directions.

    Subtract old current work on the ORIGINAL rule and add new current
    work on the rule split at its source knots. Keep free/free and upper
    work unchanged. Subtracting the old integrand on a new rule would
    leave its quadrature error inside the supposedly corrected work.
    """
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first, count = lc + len(trial["upper_potential_coordinates"]), h["coordinates"].shape[1]
    paired = "lower_current_values" in h
    changed_count = len(h["D"]) - first if paired else count
    changed = first + np.arange(changed_count)
    fixed = np.r_[np.arange(lc), np.arange(first + changed_count, len(h["D"]))]
    for samples, prefix in ((closed, ""), (cap, "inner_")):
        # Saved charts were evaluated in separate runs. Require the
        # same labels, but allow roundoff in their Cartesian images.
        np.testing.assert_allclose(
            samples[prefix + "points"], source["points"], rtol=0, atol=2e-14
        )
        for key in ("labels", "region", "leg"):
            np.testing.assert_array_equal(samples[prefix + key], source[key])
    particular = np.concatenate(
        (
            source["sheet_current"] @ h["coordinates"],
            closed["closed_current"],
            cap["inner_cap_current"],
        ),
        axis=-1,
    )
    lifting = source["footprint_potential"][:, 3:7] @ h["lifting"]
    endpoints = lower_potential_endpoints(lifting[:, 0], source)
    if paired:
        scalar, source_grid, interpolation = lower_scalar_source(h, source)
        cf_scalar, _, cf_interpolation = lower_scalar_source(h, source, kind="current")
    D, f = h["D"].copy(), h["f"].copy()
    field = igrf_snapshot()
    for sign in (-1, 1):
        rule = chart_quadrature(
            geometry,
            "inner",
            order=options["lower_order"],
            longitudes=options["lower_longitudes"],
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=h.get("lower_source_breakpoints", ()) if sign == 1 else (),
        )
        old_current = (
            interpolate_lower_sources(particular, source, rule)
            if sign == -1 or not paired
            else None
        )
        old_gradient = (
            interpolate_lower_sources(lifting[:, 1:4], source, rule) if sign == -1 else None
        )
        for start in range(0, len(rule["points"]), 256):
            part = slice(start, start + 256)
            table = {k: v[part] for k, v in rule.items()}
            jacobian = lower_surface_jacobian(geometry, table)
            table["surface_jacobian"] = jacobian
            n = table["points"] / INNER
            if sign == 1 and paired:
                currents = interpolate_lower_potential_gradient(
                    cf_scalar, source_grid, table, jacobian, **cf_interpolation
                )
                gradient = interpolate_lower_potential_gradient(
                    scalar, source_grid, table, jacobian, **interpolation
                )
            else:
                currents = old_current[part].copy()
                gradient = (
                    old_gradient[part]
                    if sign == -1
                    else interpolate_lower_potential_gradient(
                        lifting[:, 0], source, table, jacobian, endpoint_values=endpoints
                    )
                )
            currents[..., :count] += np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
            free = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True
            )
            free = np.concatenate((free, currents[..., changed_count:]), axis=-1)
            current = currents[..., :changed_count]
            _, E_free, drive = boundary_electric(field, table["points"], free, sheet_current=free)
            _, E_current, _ = boundary_electric(
                field, table["points"], current, sheet_current=current
            )
            weights = sign * table["weights"]
            D[np.ix_(fixed, changed)] += np.einsum(
                "pci,pcj,p->ij", free, E_current, weights, optimize=True
            )
            D[np.ix_(changed, fixed)] += np.einsum(
                "pci,pcj,p->ij", current, E_free, weights, optimize=True
            )
            D[np.ix_(changed, changed)] += np.einsum(
                "pci,pcj,p->ij", current, E_current, weights, optimize=True
            )
            f[changed] += np.einsum("pci,pc,p->i", current, drive, weights, optimize=True)
            if start % 4096 == 0:
                print(
                    "Lower work",
                    "remove old" if sign == -1 else "add new",
                    start,
                    "/",
                    len(rule["points"]),
                    flush=True,
                )
    return D, f


def main():
    """Prepare the new source definition without evolving an old H."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--orders", nargs="+", type=int, default=[32, 40])
    parser.add_argument("--longitudes", type=int, default=256)
    parser.add_argument(
        "--paired-sources",
        type=Path,
        help="Accurate scalar/gradient operator table for both current potentials.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed preparation.")
    started = perf_counter()
    report = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("Changed parent history.")
    h = dict(np.load(args.history))
    if "lower_lifting_interpolation" in h:
        parser.error("This preparation requires the original component-interpolated work.")
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady assembly.")
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    paths = [
        Path(options[k])
        for k in ("geometry", "lower", "closed_current_sources", "cap_current_sources")
    ]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed physical input: {path}")
    paths += [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        *Path(__file__).parent.glob("*.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(options["geometry"]) as g:
        geometry = {
            region: dict(
                region=region,
                **{k: g[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
        for region, chart in geometry.items():
            chart["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=chart["orders"],
                    coefficients=g[f"{region}_inner"],
                )
            }
    source, closed, cap = [
        dict(np.load(options[k]))
        for k in ("lower", "closed_current_sources", "cap_current_sources")
    ]
    interpolation = None
    if args.paired_sources:
        preparation = json.loads(args.paired_sources.read_text())
        for name in (
            "check_igrf_tube_field.py",
            "check_igrf_boundary_field.py",
            "check_igrf_mapping.py",
        ):
            source_code = Path("scripts/tools") / name
            if (
                preparation["provenance"].get(str(source_code))
                != hashlib.sha256(source_code.read_bytes()).hexdigest()
            ):
                parser.error(
                    "Scalar samples predate the current Green quadrature or field; regenerate them before preparing a new trajectory."
                )
        grid_orders = preparation["options"]["scalar_grid_orders"]
        if not preparation["options"]["prepare_operators"] or len(grid_orders) != 1:
            parser.error("Supply one full scalar/gradient operator table.")
        table_path = args.paired_sources.with_suffix(f".scalar{grid_orders[0]}.npz")
        for path in (table_path, Path(options["geometry"])):
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != preparation["provenance"][str(path)]
            ):
                parser.error(f"Changed scalar source input: {path}")
        for path in (args.paired_sources, table_path):
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        S, _, current_m = refined_current_coordinates(
            h["coordinates"],
            options["closed_degree"],
            options["closed_longitude_degree"],
            h["cap_coordinates"],
            options["cap_longitude_degree"],
        )
        with np.load(table_path) as data:
            np.testing.assert_array_equal(data["current_amplitudes"], S)
            np.testing.assert_array_equal(
                data["transmission_amplitudes"],
                np.vstack((np.zeros((100, h["lifting"].shape[1])), h["lifting"])),
            )
            source_grid = {k: data[k] for k in ("points", "labels", "region", "leg")}
            scalars, gradients = data["potential"], data["current"]
            split = int(data["current_columns"])
        slopes = np.empty_like(scalars)
        for region in ("closed", "cap"):
            selected = source_grid["region"] == int(region == "cap")
            a = source_grid["labels"][selected, 0]
            J = tube_jacobian(geometry[region], source_grid["labels"][selected])[1]
            dmu = np.cos(a)
            if region == "closed":
                dmu *= INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
            slopes[selected] = (
                np.einsum(
                    "pc,pcf->pf",
                    J[np.arange(len(J)), 0, source_grid["leg"][selected]],
                    gradients[selected],
                )
                / dmu[:, None]
            )
        for key, value in source_grid.items():
            h[f"lower_source_{key}"] = value
        nodes = (roots_legendre(grid_orders[0])[0] + 1) / 2
        h["lower_source_breakpoints"] = nodes[source_hermite_breaks(len(nodes))]
        for kind, selection in (("current", slice(None, split)), ("lifting", slice(split, None))):
            h[f"lower_{kind}_values"] = scalars[:, selection]
            h[f"lower_{kind}_slopes"] = slopes[:, selection]
            h[f"lower_{kind}_endpoints"] = lower_potential_endpoints(
                scalars[:, selection], source_grid, mu_derivatives=slopes[:, selection]
            )
            sheet_amplitudes = (
                S[-2 * (2 * current_m + 1) :].reshape(2, 2 * current_m + 1, -1)
                if kind == "current"
                else h["lifting"][-50:].reshape(2, 25, -1)
            )
            h[f"lower_{kind}_footprint_derivatives"] = lower_footprint_derivatives(
                geometry,
                source_grid,
                gradients[:, :, selection],
                h[f"lower_{kind}_endpoints"],
                sheet_amplitudes,
                source_weight=(lambda x, xv: footprint_transmission_factor(igrf_snapshot(), x, xv))
                if kind == "lifting"
                else None,
            )
        del gradients
        scalar_values, moment_source, interpolation = lower_scalar_source(h, source)
        values, coordinate_map = scalar_values[:, None], np.eye(scalar_values.shape[-1])
    else:
        values, coordinate_map = lower_lifting_columns(h, source)
        moment_source = source
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    first = int(h["trial_upper_interface_start"]) + len(h["trial_upper_potential_coordinates"])
    first_columns = slice(first, first + h["coordinates"].shape[1])
    previous, checks = None, []
    for order in args.orders:
        moments = (
            lifting_moments(
                values[:, 0],
                moment_source,
                geometry,
                basis,
                order=order,
                longitudes=args.longitudes,
                intervals=int(h["trial_lower_interface_intervals"]),
                interpolation=interpolation,
                radial_breakpoints=h.get("lower_source_breakpoints", ()),
            )
            @ coordinate_map
        )
        checks.append(
            dict(
                order=order,
                relative_to_previous=None
                if previous is None
                else float(np.linalg.norm(moments - previous) / np.linalg.norm(moments)),
                relative_to_old=float(
                    np.linalg.norm(moments - h["lower_jump"][:, first_columns])
                    / np.linalg.norm(moments)
                ),
            )
        )
        previous = moments
        print("Conforming lifting moments", checks[-1], flush=True)
    h["lower_jump"][:, first_columns] = moments
    h["D"], h["f"] = lower_work_change(h, options, geometry, source, closed, cap)
    # Do not retain any state or acceptance evidence from a different
    # energy/work pair. This file is a preparation, not a trajectory.
    for key in list(h):
        if key.startswith("state") or key in (
            "H",
            "rate",
            "lower_free_space_gram",
            "lower_remainder_moments",
        ):
            del h[key]
    h["lower_lifting_interpolation"] = np.array(
        "conforming-piecewise-hermite" if args.paired_sources else "conforming-scalar"
    )
    np.savez_compressed(destination, **h)
    result = dict(
        report,
        scope=__doc__,
        solved=False,
        full_model_accepted=False,
        lower_lifting_interpolation=str(h["lower_lifting_interpolation"]),
        lower_energy_representation="not-assembled",
        source_preparation_options={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        lifting_moment_checks=checks,
        parent_history_sha256=report["sha256"],
        provenance=report["provenance"] | provenance,
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    for key in ("energy_resolution", "algebraic_energy", "normal_action", "independent_balances"):
        result.pop(key, None)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved conforming source preparation", args.output, flush=True)


if __name__ == "__main__":
    main()
