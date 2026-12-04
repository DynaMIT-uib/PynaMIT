"""Localize remaining steady curl after the paired-source re-solve.

Use the saved scalar source interpolants, including their gradients,
and the exact free-potential trial of THIS steady solution. Fourier
power of curl(E)*area separates longitude and transverse errors.
The regional Fourier cutoff is not the whole trial cutoff: native
geographic harmonics also contribute in the apex chart.
This is a source-interpolant diagnostic, not
fresh Green integration or a dynamic/energy acceptance check.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    refined_lower_potential_traces,
)
from scipy.linalg import eigh
from scripts.tools.check_igrf_boundary_work import interpolate_lower_potential_gradient
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian


def surface_curl_on_ring(covariant, area, step):
    """Evaluate curl(E)*area = d_angle(E_v) - d_v(E_angle).

    Covariant components are E dotted with chart tangents. Axes are
    (periodic longitude, five transverse stencil points, component);
    transverse offsets are [0, -2, -1, 1, 2]*step. Area is the signed
    physical chart Jacobian on the central ring. Fourier longitude
    differentiation and fourth-order transverse differences are
    independent of the equations used to obtain the electric field.
    """
    modes = np.fft.fftfreq(len(covariant), 1 / len(covariant))
    da = covariant[:, 1:, 1] @ np.array([1, -8, 8, -1]) / (12 * step)
    dv = np.fft.ifft(1j * modes * np.fft.fft(covariant[:, 0, 0])).real
    density = da - dv
    return density, density / area


def main():
    """Inspect one hash-checked steady state; never refit its fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--longitudes", type=int, default=256)
    parser.add_argument(
        "--compare-to",
        type=Path,
        help="Previous ring report with the same sources/probes, for nested potential-space field changes.",
    )
    parser.add_argument(
        "--work-orders",
        type=int,
        nargs="*",
        default=[],
        help="Also reintegrate all retained lower-potential equations at these independent quadrature orders.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite boundary evidence.")
    report = json.loads(args.steady.read_text())
    if not report["coupled_steady"]:
        parser.error("This check requires a fully coupled source-work solve.")
    sources_path = Path(report["options"]["sources"])
    sources = json.loads(sources_path.read_text())
    history_path = Path(sources["options"]["history"])
    parent = json.loads(history_path.with_suffix(".json").read_text())
    geometry_path = Path(
        json.loads(Path(parent["options"]["steady"]).read_text())["options"]["geometry"]
    )
    scalar_path = sources_path.with_suffix(f".scalar{report['options']['grid_order']}.npz")
    paths = [sources_path, history_path, geometry_path, scalar_path]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed steady input: {path}")
    state_path = args.steady.with_suffix(".npz")
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != report["sha256"]:
        parser.error("Changed steady state.")
    with np.load(history_path) as h:
        trial = {k.removeprefix("trial_"): h[k] for k in h.files if k.startswith("trial_")}
    with np.load(state_path) as h:
        state, added, knots = h["state"], h["added"], h["closed_knots"]
        longitude_degree = int(
            h["lower_longitude_degree"]
            if "lower_longitude_degree" in h
            else trial["lower_interface_longitude_degree"]
        )
    geometry = {}
    with np.load(geometry_path) as h:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: h[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    with np.load(scalar_path) as h:
        scalar = {k: h[k] for k in ("points", "labels", "region", "leg")}
        currents = int(h["current_columns"])
        tied = h["potential"].shape[-1] - currents
        combination = np.zeros((currents + tied, 2))
        combination[:currents, 0] = state[-currents:]
        combination[currents:, 1] = state[-currents:][:tied]
        values, gradients = h["potential"] @ combination, h["current"] @ combination
    slopes = np.empty_like(values)
    for region in ("closed", "cap"):
        selected = scalar["region"] == int(region == "cap")
        a = scalar["labels"][selected, 0]
        _, J = tube_jacobian(geometry[region], scalar["labels"][selected])
        dmu = np.cos(a)
        if region == "closed":
            dmu *= INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
        slopes[selected] = (
            np.einsum(
                "pc,pcf->pf", J[np.arange(len(J)), 0, scalar["leg"][selected]], gradients[selected]
            )
            / dmu[:, None]
        )
    potential_coefficients = lower_potential_coefficients(
        trial, trial["projection"], state[: int(trial["upper_interface_start"])]
    )
    field, rows, fields = igrf_snapshot(), [], []
    v = (np.arange(args.longitudes) + 0.37) * 2 * np.pi / args.longitudes
    modes = np.fft.fftfreq(len(v), 1 / len(v)).astype(int)
    for region, angle in (("closed", 0.8), ("closed", 1.3), ("cap", 0.15), ("cap", 0.4)):
        for leg in (0, 1):
            for step in (2e-4, 1e-4):
                a, longitude = np.broadcast_arrays(
                    angle + step * np.array([0, -2, -1, 1, 2]), v[:, None]
                )
                labels = np.column_stack((a.ravel(), longitude.ravel(), np.ones(a.size)))
                x, jac = tube_jacobian(geometry[region], labels)
                x, J = x[:, leg], jac[:, :, leg]
                table = dict(
                    points=x,
                    labels=labels,
                    region=np.full(len(x), region == "cap"),
                    leg=np.full(len(x), leg),
                )
                g = interpolate_lower_potential_gradient(
                    values, scalar, table, J, mu_derivatives=slopes
                )
                potential = lower_potential_traces(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    coefficients=potential_coefficients,
                    include_scalar=False,
                )[1]
                potential += (
                    refined_lower_potential_traces(
                        trial, table, J, closed_knots=knots, longitude_degree=longitude_degree
                    )[1]
                    @ added
                )
                K = g[..., 0] + np.cross(x / INNER, g[..., 1] + potential)
                E = boundary_electric(field, x, K[..., None], sheet_current=K[..., None])[1][
                    ..., 0
                ]
                covariant = np.einsum("pc,pac->pa", E, J[:, :2]).reshape(len(v), 5, 2)
                area = np.einsum("pc,pc->p", x[::5] / INNER, np.cross(J[::5, 0], J[::5, 1]))
                density, curl = surface_curl_on_ring(covariant, area, step)
                power = abs(np.fft.fft(density) / len(v)) ** 2
                row = dict(
                    region=region,
                    angle=angle,
                    leg=leg,
                    step=step,
                    curl_relative_to_electric_over_radius=float(
                        INNER * np.linalg.norm(curl) / np.linalg.norm(E[::5])
                    ),
                    density_power_by_absolute_mode=[
                        float(power[abs(modes) == m].sum()) for m in range(len(v) // 2 + 1)
                    ],
                    density_power_above_regional_longitude=float(
                        power[abs(modes) > longitude_degree].sum() / power.sum()
                    ),
                )
                rows.append(row)
                fields.append((E[::5], K[::5], curl))
                print(
                    {k: v for k, v in row.items() if k != "density_power_by_absolute_mode"},
                    flush=True,
                )
    work_checks = []
    if args.work_orders:
        lc = int(trial["upper_interface_start"])
        coefficients = np.r_[state[:lc], added]
        indices = np.r_[np.arange(lc), len(state) + np.arange(len(added))]
        with np.load(state_path) as data:
            work = data["D"][np.ix_(indices, indices)]
            saved_potential_work = work @ np.r_[state[:lc], added]
            saved_current_work = data["D"][indices] @ np.r_[state, added] - saved_potential_work
        metric = (work + work.T) / 2
        scale = np.sqrt(np.diag(metric))
        metric /= scale[:, None] * scale[None]
        eigenvalues = [
            float(eigh(metric, eigvals_only=True, subset_by_index=(i, i))[0])
            for i in (0, len(metric) - 1)
        ]
        potential = scale * np.r_[state[:lc], added]
        denominator = float(potential @ metric @ potential)
        for order in args.work_orders:
            # Keep the two physical load contributions separate. An
            # update by a difference of source work can otherwise hide
            # quadrature error inherited from the original assembly.
            moments = np.zeros((len(coefficients), 3))
            for region in ("closed", "cap"):
                rule = chart_quadrature(
                    geometry,
                    "inner",
                    order=order,
                    longitudes=args.longitudes,
                    coordinate="endpoint_mu",
                    radial_intervals=int(trial["lower_interface_intervals"]),
                    radial_breakpoints=knots if region == "closed" else (),
                )
                selected = rule["region"] == int(region == "cap")
                rule = {k: v[selected] for k, v in rule.items()}
                for start in range(0, len(rule["points"]), 256):
                    table = {k: v[start : start + 256] for k, v in rule.items()}
                    x = table["points"]
                    _, jac = tube_jacobian(geometry[region], table["labels"])
                    J = jac[np.arange(len(x)), :, table["leg"]]
                    g = interpolate_lower_potential_gradient(
                        values, scalar, table, J, mu_derivatives=slopes
                    )
                    _, gradient = lower_potential_traces(
                        trial, geometry, table, trial["projection"], include_scalar=False
                    )
                    gradient = np.concatenate(
                        (
                            gradient,
                            refined_lower_potential_traces(
                                trial,
                                table,
                                J,
                                closed_knots=knots,
                                longitude_degree=longitude_degree,
                            )[1],
                        ),
                        axis=-1,
                    )
                    tests = np.cross(x / INNER, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
                    Kp = tests @ coefficients
                    Kc = g[..., 0] + np.cross(x / INNER, g[..., 1])
                    K = np.stack((Kp, Kc, Kp + Kc), axis=-1)
                    E = boundary_electric(field, x, K, sheet_current=K)[1]
                    moments += np.einsum(
                        "pck,pcj,p->kj", tests, E, table["weights"], optimize=True
                    )
            # Sum physical loads before integration for the residual;
            # avoid cancelling separately integrated large moments.
            residual = moments[:, 2] / scale
            relative = np.sqrt(residual @ np.linalg.solve(metric, residual) / denominator)
            load_errors = moments[:, :2] - np.stack(
                (saved_potential_work, saved_current_work), axis=-1
            )
            load_errors /= scale[:, None]
            load_norms = np.sqrt(
                np.sum(load_errors * np.linalg.solve(metric, load_errors), axis=0) / denominator
            )
            check = dict(
                order=order,
                longitudes=args.longitudes,
                dual_residual_relative_to_potential_work_norm=float(relative),
                potential_work_action_error=float(load_norms[0]),
                current_work_action_error=float(load_norms[1]),
                scaled_symmetric_work_eigenvalue_range=eigenvalues,
                scaled_symmetric_work_condition=eigenvalues[1] / eigenvalues[0],
            )
            # Test amplification by the retained lower equation,
            # not by fitting pointwise curl. FACs are held fixed.
            # This diagnostic does not replace the coupled state.
            correction = -np.linalg.solve(work / scale[:, None] / scale[None], residual) / scale
            correction_coefficients = lower_potential_coefficients(
                trial, trial["projection"], correction[:lc]
            )
            corrections = []
            step = 2e-4
            offsets = np.vstack(
                (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
            )
            for baseline in report["checks"]:
                if not baseline.get("lower", False):
                    continue
                region, leg = baseline["region"], baseline["leg"]
                labels = np.array([baseline["angle"], baseline["longitude"], 1.0]) + offsets
                x, jac = tube_jacobian(geometry[region], labels)
                x, J = x[:, leg], jac[:, :, leg]
                table = dict(
                    points=x,
                    labels=labels,
                    region=np.full(len(x), region == "cap"),
                    leg=np.full(len(x), leg),
                )
                gradient = lower_potential_traces(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    coefficients=correction_coefficients,
                    include_scalar=False,
                )[1]
                gradient += (
                    refined_lower_potential_traces(
                        trial, table, J, closed_knots=knots, longitude_degree=longitude_degree
                    )[1]
                    @ correction[lc:]
                )
                K = np.cross(x / INNER, gradient)
                delta = boundary_electric(field, x, K[..., None], sheet_current=K[..., None])[1][
                    ..., 0
                ]
                derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], delta[1:].reshape(2, 4, 3)) / (
                    12 * step
                )
                curl = (J[0, 1] @ derivative[0] - J[0, 0] @ derivative[1]) / (
                    x[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                corrections.append(
                    dict(
                        region=region,
                        angle=baseline["angle"],
                        longitude=baseline["longitude"],
                        leg=leg,
                        original_curl_relative=baseline["curl_relative_to_electric_over_radius"],
                        conditional_curl_relative=float(
                            INNER
                            * abs(baseline["curl"] + curl)
                            / np.linalg.norm(baseline["electric"] + delta[0])
                        ),
                        relative_electric_change=float(
                            np.linalg.norm(delta[0]) / np.linalg.norm(baseline["electric"])
                        ),
                    )
                )
            check["fixed_fac_work_correction"] = corrections
            work_checks.append(check)
            print("Independent potential work", check, flush=True)
    paths += [
        args.steady,
        state_path,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    if args.compare_to is not None:
        previous = json.loads(args.compare_to.read_text())
        previous_arrays = args.compare_to.with_suffix(".npz")
        if hashlib.sha256(previous_arrays.read_bytes()).hexdigest() != previous["sha256"]:
            parser.error("Changed comparison observables.")
        for path in (history_path, geometry_path, scalar_path):
            if previous["provenance"].get(str(path)) != report["provenance"][str(path)]:
                parser.error(
                    "Nested potential comparisons require the same current sources and geometry."
                )
        keys = ("region", "angle", "leg", "step")
        if [[r[k] for k in keys] for r in rows] != [
            [r[k] for k in keys] for r in previous["rows"]
        ]:
            parser.error("Comparison rings differ.")
        with np.load(previous_arrays) as data:
            if not np.array_equal(v, data["longitude"]):
                parser.error("Comparison longitudes differ.")
            for i, row in enumerate(rows):
                for j, name in enumerate(("electric", "sheet_current")):
                    row[f"relative_{name}_change"] = float(
                        np.linalg.norm(fields[i][j] - data[name][i]) / np.linalg.norm(fields[i][j])
                    )
        paths += [args.compare_to, previous_arrays]
    # Keep the actual observables as well as residual norms. Nested
    # trial comparisons must check fields, not just a smaller residual.
    destination = args.output.with_suffix(".npz")
    np.savez_compressed(
        destination,
        longitude=v,
        electric=np.array([item[0] for item in fields]),
        sheet_current=np.array([item[1] for item in fields]),
        curl=np.array([item[2] for item in fields]),
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                lower_longitude_degree=longitude_degree,
                steady_sha256=report["sha256"],
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                rows=rows,
                work_checks=work_checks,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
