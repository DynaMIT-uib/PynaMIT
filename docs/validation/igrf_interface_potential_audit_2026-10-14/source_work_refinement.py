"""Re-solve after a compatible scalar-source reconstruction.

Only the numerical representation of the existing current loads changes.
All FACs, sheets, free potentials and physical boundary laws remain.
Reintegrate the whole lower potential block, BOTH Hall cross directions
and the full lower current-current block on the same quadrature;
do not correct a saved solution's plotted field after the solve.

This is a steady control, not an energy assembly or dynamic trajectory.
The output cannot be evolved with the parent history's energy matrix.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import (
    lower_potential_traces,
    refined_lower_potential_traces,
)
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_current,
    interpolate_lower_potential_gradient,
    lower_source_work,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Change source work, solve, and check independent Green probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="Operator preparation report.")
    parser.add_argument("--grid-order", type=int, default=24)
    parser.add_argument("--work-order", type=int, default=20)
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--probe-order", type=int, default=40)
    parser.add_argument(
        "--lower-longitude-degree",
        type=int,
        help="Refine regional potential Fourier modes; all current operators remain unchanged.",
    )
    parser.add_argument(
        "--closed-knots",
        type=float,
        nargs="*",
        help="Potential mesh knots; default to the preparation control's mesh. Source operators are unchanged.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a source-work solve.")
    sources = json.loads(args.sources.read_text())
    if not sources["options"].get("prepare_operators"):
        parser.error("A state-only scalar table cannot define a re-solve.")
    history_path = Path(sources["options"]["history"])
    refinement_path = Path(sources["options"]["refinement"])
    history_report = json.loads(history_path.with_suffix(".json").read_text())
    steady_path = Path(history_report["options"]["steady"])
    options = json.loads(steady_path.read_text())["options"]
    scalar_path = args.sources.with_suffix(f".scalar{args.grid_order}.npz")
    paths = [history_path, refinement_path, refinement_path.with_suffix(".npz"), scalar_path]
    paths += [
        Path(options[k])
        for k in ("geometry", "lower", "closed_current_sources", "cap_current_sources")
    ]
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sources["provenance"][str(path)]:
            parser.error(f"Changed source-work input: {path}")
    paths += [
        args.sources,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(history_path) as saved:
        h = {
            k: saved[k]
            for k in saved.files
            if k.startswith("trial_")
            or k in ("D", "f", "coordinates", "lifting", "cap_coordinates")
        }
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    with np.load(refinement_path.with_suffix(".npz")) as saved:
        preparation_knots = saved["closed_knots"]
    # Source operators depend on current coordinates and geometry,
    # not the free-potential mesh. Reuse them in nested potential
    # spaces without inheriting an old enrichment solve.
    knots = preparation_knots if args.closed_knots is None else np.array(args.closed_knots)
    longitude_degree = args.lower_longitude_degree
    if longitude_degree is None:
        longitude_degree = int(trial["lower_interface_longitude_degree"])
    if longitude_degree < int(trial["lower_interface_longitude_degree"]):
        parser.error("The lower longitude degree must retain all original modes.")
    original = len(h["D"])
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    count, currents = h["coordinates"].shape[1], original - first
    # All lower potential entries are rebuilt below. Old enrichment
    # cross matrices are neither needed nor inherited.
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    scalar = dict(np.load(scalar_path))
    if scalar["potential"].shape[-1] != currents + count:
        parser.error("Source coordinate counts do not match this trial.")

    def added_gradient(table, J):
        return refined_lower_potential_traces(
            trial, table, J, closed_knots=knots, longitude_degree=longitude_degree
        )[1]

    sample = {k: scalar[k][:1] for k in ("points", "labels", "region", "leg")}
    region = "cap" if sample["region"][0] else "closed"
    _, jac = tube_jacobian(geometry[region], sample["labels"])
    added = added_gradient(sample, jac[:, :, sample["leg"][0]]).shape[-1]
    D = np.pad(h["D"], ((0, added), (0, added)))
    f = np.r_[h["f"], np.zeros(added)]
    slopes = np.empty_like(scalar["potential"])
    for region in ("closed", "cap"):
        selected = scalar["region"] == int(region == "cap")
        _, J = tube_jacobian(geometry[region], scalar["labels"][selected])
        a = scalar["labels"][selected, 0]
        dmu = np.cos(a)
        if region == "closed":
            dmu *= INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
        slopes[selected] = (
            np.einsum(
                "pc,pcf->pf",
                J[np.arange(len(J)), 0, scalar["leg"][selected]],
                scalar["current"][selected],
            )
            / dmu[:, None]
        )

    potentials = lc + added
    pp = np.zeros((potentials, potentials))
    pc = np.zeros((potentials, currents))
    cp, cc = np.zeros((currents, potentials)), np.zeros((currents, currents))
    field = igrf_snapshot()

    # Separate the unchanged upper current work using the ORIGINAL
    # lower quadrature. Subtracting the old load on a refined rule
    # instead would leave its inherited quadrature error in Dcc.
    old_lower_cc = np.zeros_like(cc)
    source = dict(np.load(options["lower"]))
    closed, cap = (
        dict(np.load(options[k])) for k in ("closed_current_sources", "cap_current_sources")
    )
    old = np.concatenate(
        (
            source["sheet_current"] @ h["coordinates"],
            closed["closed_current"],
            cap["inner_cap_current"],
            source["footprint_potential"][:, 4:7] @ h["lifting"],
        ),
        axis=-1,
    )
    rule = chart_quadrature(
        geometry,
        "inner",
        order=options["lower_order"],
        longitudes=options["lower_longitudes"],
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
    )
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        previous = interpolate_lower_current(old, source, table, current_columns=currents)
        old_lower_cc += lower_source_work(
            field, table["points"], table["weights"], previous[..., :0], previous
        )[3]
    print("Separated inherited upper current work", flush=True)
    # These prepared vector tables served only to separate the old
    # lower contribution. Keep the scalar interpolant for the new load,
    # not gigabytes of obsolete source samples throughout assembly.
    del source, closed, cap, old, previous

    # Only the closed region has the extra knots. Refine physical work
    # independently of the scalar sampling and current profile degrees.
    for region in ("closed", "cap"):
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.work_order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=knots if region == "closed" else (),
        )
        selected = rule["region"] == int(region == "cap")
        rule = {k: v[selected] for k, v in rule.items()}
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            x, n = table["points"], table["points"] / INNER
            _, jac = tube_jacobian(geometry[region], table["labels"])
            J = jac[np.arange(len(jac)), :, table["leg"]]
            gradients = interpolate_lower_potential_gradient(
                scalar["potential"], scalar, table, J, mu_derivatives=slopes
            )
            new = gradients[..., :currents].copy()
            new[..., :count] += np.cross(
                n, gradients[..., currents:].transpose(2, 0, 1)
            ).transpose(1, 2, 0)
            # Form the physical trial fields BEFORE the quadratic work.
            # A congruence of an already rounded raw Gram matrix loses
            # the small differences between overlapping functions.
            _, gradient = lower_potential_traces(
                trial, geometry, table, trial["projection"], include_scalar=False
            )
            gradient = np.concatenate((gradient, added_gradient(table, J)), axis=-1)
            potential = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
            dpp, dpc, dcp, dcc = lower_source_work(field, x, table["weights"], potential, new)
            pp += dpp
            pc += dpc
            cp += dcp
            cc += dcc
            if start % 8192 == 0:
                print("Source work", region, start, "/", len(rule["points"]), flush=True)
    p, c = np.r_[np.arange(lc), original + np.arange(added)], first + np.arange(currents)
    D[np.ix_(p, p)] = pp
    D[np.ix_(p, c)] = pc
    D[np.ix_(c, p)] = cp
    upper_cc = D[np.ix_(c, c)] - old_lower_cc
    D[np.ix_(c, c)] = upper_cc + cc
    scale = np.sqrt(np.diag(D))
    scaled = D / scale[:, None] / scale[None, :]
    # No positive shift, truncation or fallback if the physical form
    # is unresolved. Coordinate scaling does not change the equations.
    np.linalg.cholesky((scaled + scaled.T) / 2)
    solved = np.linalg.solve(scaled, -f / scale) / scale
    residual = float(np.linalg.norm(D @ solved + f) / np.linalg.norm(f))
    print("Re-solved source work; algebraic residual", residual, flush=True)
    destination = args.output.with_suffix(".npz")
    np.savez_compressed(
        destination,
        state=solved[:original],
        added=solved[original:],
        closed_knots=knots,
        lower_longitude_degree=longitude_degree,
        D=D,
        f=f,
        lower_current_work=cc,
        upper_current_work=upper_cc,
    )

    def extra(table):
        J = np.empty((len(table["points"]), 3, 3))
        for region in ("closed", "cap"):
            selected = table["region"] == int(region == "cap")
            if np.any(selected):
                _, jac = tube_jacobian(geometry[region], table["labels"][selected])
                J[selected] = jac[np.arange(len(jac)), :, table["leg"][selected]]
        return added_gradient(table, J) @ solved[original:]

    checks = steady_checks(
        trial,
        geometry,
        h["trial_projection"],
        h["coordinates"],
        h["lifting"],
        solved[:original],
        source_order=args.probe_order,
        step=2e-4,
        closed_degree=options["closed_degree"],
        closed_longitude_degree=options["closed_longitude_degree"],
        cap_coordinates=h["cap_coordinates"],
        cap_longitude_degree=options["cap_longitude_degree"],
        cap_legs=(0, 1),
        lines=(("closed", 0.8, 1.3), ("closed", 1.3, 2.4), ("cap", 0.15, 1.7), ("cap", 0.4, 0.7)),
        extra_lower_gradient=extra,
    )
    baseline = {(r["region"], r["angle"], r["longitude"], r["leg"]): r for r in sources["checks"]}
    for row in checks:
        if row.get("lower", False):
            previous = baseline[row["region"], row["angle"], row["longitude"], row["leg"]]
            row["previous_direct_source_order"] = sources["options"]["source_order"]
            row["previous_direct_curl"] = previous["curl"]
            row["previous_direct_curl_relative_to_electric_over_radius"] = previous[
                "curl_relative_to_electric_over_radius"
            ]
            row["electric_relative_change"] = float(
                np.linalg.norm(np.asarray(row["electric"]) - previous["electric"])
                / np.linalg.norm(previous["electric"])
            )

    # Check the scalar approximations on THIS new state, including
    # both footprints. Do not infer this from the preparation state.
    combination = np.zeros((currents + count, 2))
    combination[:currents, 0] = solved[first:original]
    combination[currents:, 1] = solved[first : first + count]
    potentials = scalar["potential"] @ combination
    derivatives = slopes @ combination
    gradient = scalar["current"] @ combination
    normalization = INNER * np.sqrt(np.mean(np.sum(gradient**2, axis=1), axis=0))
    interfaces = []
    longitude = np.arange(128) * 2 * np.pi / 128
    for leg in (0, 1):
        traces = []
        for region, angle in ((0, np.pi / 2), (1, 0.0)):
            labels = np.column_stack((np.full(128, angle), longitude, np.ones(128)))
            traces.append(
                evaluate_lower_source_interpolant(
                    potentials,
                    scalar,
                    labels,
                    np.full(128, region),
                    np.full(128, leg),
                    mu_derivatives=derivatives,
                )
            )
        interfaces.append(
            dict(
                leg=leg,
                fields=["current", "transmission"],
                potential_jump_relative_to_radius_times_gradient_rms=(
                    np.sqrt(np.mean((traces[0] - traces[1]) ** 2, axis=0)) / normalization
                ).tolist(),
            )
        )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                coupled_steady=True,
                history_sha256=sources["history_sha256"],
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                algebraic_residual=residual,
                checks=checks,
                scalar_interface_checks=interfaces,
                provenance=provenance,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
