"""Steady recovery with forcing prescribed from physical fields.

Choose a static magnetic source state and one scalar Phi constant along
each field line. At BOTH boundaries prescribe e = -grad_S(Phi) - L k,
where k is the known K or g and L is the load. Integrate k_test.e
to obtain the forcing; never manufacture it by multiplying D by a state.

Two distinct checks result: recovery of a represented magnetic state,
and annihilation of the mapped scalar by the complete test-current work.
A geographic degree-one lower streamfunction provides a separate target
outside the regional trial. Its best dissipative approximation
separates approximation error from failure of the weak solve.

All arrays use the existing audit units. This is a driven diagnostic,
not a replacement for the original upper-only forcing or a dynamic test.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from lower_work_fields import digest
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import igrf_snapshot, read_steady
from steady_work import lower_loads, small_trial, upper_loads
from steady_work_checks import embed_state, fixed_path_checks


def mapped_electric(geometry, table, voltage=1.0):
    """Tangential -grad Phi for V (u-a)^2/u^4 (cos v + .3 sin 2v).

    u is the common apex-radius label, not physical radius. The scalar
    matches at the separator and on conjugate legs. It decays as polar
    distance**4 and has no singular electric drive at upper grazing.
    This construction checks the interpolated field-line geometry; it
    does not assert that tracing error relative to IGRF is exactly zero.
    """
    angle, v = table["labels"][:, :2].T
    cap = table["region"] == 1
    u = np.where(cap, OUTER / np.cos(angle) ** 2, INNER + (OUTER - INNER) * np.sin(angle) ** 2)
    du = np.where(
        cap,
        2 * OUTER * np.sin(angle) / np.cos(angle) ** 3,
        2 * (OUTER - INNER) * np.sin(angle) * np.cos(angle),
    )
    shape = (u - INNER) ** 2 / u**4
    derivative = 2 * (u - INNER) * (2 * INNER - u) / u**5
    angular, angular_v = np.cos(v) + 0.3 * np.sin(2 * v), -np.sin(v) + 0.6 * np.cos(2 * v)
    covector = np.column_stack((derivative * du * angular, shape * angular_v))
    J = np.empty((len(angle), 2, 3))
    for region, name in enumerate(("closed", "cap")):
        select = table["region"] == region
        if np.any(select):
            jac = tube_jacobian(geometry[name], table["labels"][select])[1]
            J[select] = jac[np.arange(len(jac)), :2, table["leg"][select]]
    dual = np.linalg.solve(J @ J.swapaxes(1, 2), covector[..., None])[..., 0]
    # E_audit = E_SI/(B* L), whereas grad here differentiates x/L.
    # Thus the scalar potential has scale B* L**2, not B* L.
    return -voltage / (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2) * np.einsum("pac,pa->pc", J, dual)


def known_state(geometry, h):
    """Prescribe a nested state with sheets and logarithmic FACs."""
    coarse = small_trial(geometry, 1)
    lower = int(coarse["trial_upper_interface_start"])
    first = lower + coarse["trial_upper_potential_coordinates"].shape[-1]
    x = coarse["steady"]
    x[:lower] = 1e-4 * np.sin(np.arange(lower) + 0.7) / (1 + np.arange(lower))
    x[lower:first] = 1e-4 * np.cos(np.arange(first - lower) + 0.2) / (1 + np.arange(first - lower))
    raw = np.zeros(350)
    # Closed, both cap and both separating-sheet source amplitudes.
    raw[[1, 26, 101, 126, 201, 226, 301, 326]] = 1e-4 * np.array(
        [1, 0.3, 0.7, -0.2, -0.8, 0.4, 0.2, -0.3]
    )
    count = coarse["coordinates"].shape[1]
    x[first : first + count] = coarse["coordinates"].T @ raw
    x[first + count :] = 1e-5 * np.array([0.1, 1, 0.2, -0.3, 0.4])
    return embed_state(coarse, h)


def physical_forcing(geometry, samples, target, *, voltage):
    """Pointwise loads -> prescribed drives -> test-current integrals.

    D is accumulated separately, for a same-quadrature control. No D is
    an input. The geographic target is specified in Cartesian space and
    is not synthesized or fitted using trial coefficients.
    """
    size = len(target)
    D, f, gradient = np.zeros((size, size)), np.zeros((size, 2)), np.zeros(size)
    norm, pairing = np.zeros(2), np.zeros((size, 2))
    field = igrf_snapshot()
    for lower, table, modes in samples:
        points, weights = table["points"], table["weights"]
        normal = points / np.linalg.norm(points, axis=1)[:, None]
        exact = np.zeros((*points.shape, 2))
        exact[..., 0] = modes @ target
        if lower:
            # chi = 1e-4 n_z; K = n cross grad_S chi. Upper g is zero.
            exact[..., 1] = 1e-4 / INNER * np.cross(normal, [0.0, 0.0, 1.0])
        load, E, _ = boundary_electric(
            field, points, modes, sheet_current=modes if lower else None
        )
        expected_load, expected_E, _ = boundary_electric(
            field, points, exact, sheet_current=exact if lower else None
        )
        E_star = mapped_electric(geometry, table, voltage)
        # Separate zero-Phi and nonzero-Phi controls. Both are physical
        # pointwise drives; the matrix never constructs either forcing.
        f += np.einsum("pci,pcj,p->ij", load, -expected_E, weights, optimize=True)
        gradient += np.einsum("pci,pc,p->i", load, E_star, weights, optimize=True)
        D += np.einsum("pci,pcj,p->ij", load, E, weights, optimize=True)
        norm += np.einsum("pci,pci,p->i", expected_load, expected_E, weights, optimize=True)
        pairing += 0.5 * (
            np.einsum("pci,pcj,p->ij", load, expected_E, weights, optimize=True)
            + np.einsum("pci,pcj,p->ij", E, expected_load, weights, optimize=True)
        )
    return dict(
        D=D,
        forcing_zero_phi=f,
        mapped_scalar_work=gradient,
        target_norm=norm,
        target_pairing=pairing,
    )


def recovery(D, data, exact):
    """Compare recovery with the best dissipative load-field fit."""
    f, q = data["forcing_zero_phi"], data["mapped_scalar_work"]
    scale = 1 / np.sqrt(np.diag(D))
    normalized = scale[:, None] * D * scale[None]
    states = scale[:, None] * np.linalg.solve(
        normalized, -scale[:, None] * np.column_stack((f, f + q[:, None]))
    )
    S = 0.5 * (data["D"] + data["D"].T)
    best = scale[:, None] * np.linalg.solve(
        scale[:, None] * S * scale[None], scale[:, None] * data["target_pairing"]
    )
    error = (
        data["target_norm"][[0, 1, 0, 1]]
        - 2 * np.sum(states * data["target_pairing"][:, [0, 1, 0, 1]], axis=0)
        + np.sum(states * (S @ states), axis=0)
    )
    best_error = data["target_norm"] - np.sum(best * data["target_pairing"], axis=0)
    difference = states[:, [0, 2]] - exact[:, None]
    represented = np.sum(difference * (S @ difference), axis=0) / data["target_norm"][0]
    # Squared field errors can have tiny negative roundoff near exact
    # recovery. Save signed values; do not conceal them by clipping.
    report = dict(
        represented_relative_error=np.sqrt(represented).tolist(),
        field_relative_error_squared=(error / data["target_norm"][[0, 1, 0, 1]]).tolist(),
        best_relative_error_squared=(best_error / data["target_norm"]).tolist(),
        coordinate_relative_error=(
            np.linalg.norm(difference, axis=0) / np.linalg.norm(exact)
        ).tolist(),
        mapped_work_dual_norm=float(np.linalg.norm(q * scale)),
    )
    return report, states, best


def green_samples(h, geometry, directory):
    """Read physical Green fields, not an archived work matrix."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower_count = int(trial["upper_interface_start"])
    first = lower_count + trial["upper_potential_coordinates"].shape[-1]
    base = h["coordinates"].shape[1]
    for lower, boundary in ((True, "lower"), (False, "upper")):
        paths = sorted(directory.glob(boundary + "-*.npz"))
        if not paths:
            raise ValueError(f"No {boundary} source checkpoints in {directory}.")
        for path in paths:
            with np.load(path) as saved:
                table = {
                    key: saved[key] for key in ("points", "labels", "weights", "region", "leg")
                }
                modes = np.zeros((len(table["points"]), 3, len(h["steady"])))
                if lower:
                    modes[..., first : first + base] = saved["current_gradients"] + np.cross(
                        table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
                    )
                    modes[..., first + base :] = saved["log_current"]
                else:
                    modes[..., first : first + base] = saved["current_field"]
            modes[..., :lower_count] = (
                potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
                if lower
                else 0
            )
            if not lower:
                modes[..., lower_count:first] = potential_boundary_modes(
                    trial, geometry, table, trial["projection"], lower=False
                )
            yield lower, table, modes


def main():
    """Save exact fields, forcing, recovered states and provenance."""
    executed_source = Path(__file__).read_text()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--lower-rule", type=int, nargs=4, metavar=("K", "M", "NV", "Q"))
    parser.add_argument("--upper-rule", type=int, nargs=3, metavar=("Q", "NV", "SOURCE"))
    parser.add_argument("--green-parts", type=Path)
    parser.add_argument(
        "--operator-steady",
        type=Path,
        help="Restrict a finer complete work operator to this exact nested trial.",
    )
    parser.add_argument(
        "--observe",
        type=Path,
        nargs="+",
        help="Check represented-state errors from saved manufactured solves on this trial.",
    )
    parser.add_argument("--perimeter-order", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--voltage", type=float, default=1000.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a new output path; preserve previous evidence.")
    if (
        args.observe is None
        and args.green_parts is None
        and (args.lower_rule is None or args.upper_rule is None)
    ):
        parser.error("Supply Green source checkpoints or both integration rules.")
    h, geometry, parent = read_steady(args.steady)
    if args.observe:
        states, cases, paths = (
            [],
            [],
            [
                args.steady,
                args.steady.with_suffix(".json"),
                Path(parent["geometry"]),
                Path(__file__),
            ],
        )
        for path in args.observe:
            report = json.loads(path.with_suffix(".json").read_text())
            if digest(path) != report["sha256"]:
                parser.error("Manufactured result changed since it was saved.")
            source = Path(report["options"]["steady"])
            coarse, _, coarse_report = read_steady(source)
            if (
                digest(source) != report["provenance"][str(source)]
                or coarse_report["provenance"][coarse_report["geometry"]]
                != parent["provenance"][parent["geometry"]]
            ):
                parser.error("Manufactured source trial or geometry changed.")
            with np.load(path) as result:
                for column in (0, 2):
                    coarse["steady"] = (
                        result["saved_operator_states"][:, column] - result["exact_state"]
                    )
                    states.append(embed_state(coarse, h))
                    cases.append(dict(result=str(path), column=column))
            paths.extend((path, path.with_suffix(".json"), source, source.with_suffix(".json")))
        rows, arrays = fixed_path_checks(
            h,
            geometry,
            perimeter_order=args.perimeter_order,
            source_order=args.source_order,
            states=np.column_stack(states),
            drive_scale=0,
        )
        # Total manufactured E is E_star + L(k_recovered-k_exact).
        # E_star is an exact mapped gradient; its loop/ribbon is zero.
        np.savez_compressed(
            args.output, **arrays, states=np.column_stack(states), executed_source=executed_source
        )
        report = dict(
            cases=cases,
            checks=rows,
            sha256=digest(args.output),
            provenance={str(p): digest(p) for p in paths},
            perimeter_order=args.perimeter_order,
            source_order=args.source_order,
        )
        args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        for case in range(len(cases)):
            print(
                case,
                {
                    kind: max(
                        abs(row.get("defect_V", row.get("ribbon_defect_V")))
                        for row in rows
                        if row["case"] == case and row["kind"] == kind
                    )
                    for kind in ("lower_loop", "closed_ribbon", "cap_ribbon")
                },
                flush=True,
            )
        return
    if args.green_parts:
        manifest = json.loads((args.green_parts / "inputs.json").read_text())
        source = manifest["options"]["steady"]
        if manifest["provenance"][source] != digest(args.steady):
            parser.error("Green checkpoints belong to a different trial/state input.")
    target = known_state(geometry, h)

    def samples():
        for lower, generator in (
            (True, lower_loads(h, geometry, args.lower_rule)),
            (False, upper_loads(h, geometry, args.upper_rule)),
        ):
            for table, modes in generator:
                yield lower, table, modes
            print("Manufactured forcing integrated:", "lower" if lower else "upper", flush=True)

    data = physical_forcing(
        geometry,
        green_samples(h, geometry, args.green_parts) if args.green_parts else samples(),
        target,
        voltage=args.voltage,
    )
    with np.load(args.steady) as saved:
        archived_D = saved["D"]
    reports, arrays = {}, dict(data, exact_state=target, executed_source=executed_source)
    for name, D in (("same_fields", data["D"]), ("saved_operator", archived_D)):
        reports[name], arrays[name + "_states"], arrays[name + "_best"] = recovery(D, data, target)
    paths = [
        Path(__file__),
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
    ]
    if args.operator_steady:
        finer, _, finer_report = read_steady(args.operator_steady)
        if (
            finer_report["provenance"][finer_report["geometry"]]
            != parent["provenance"][parent["geometry"]]
        ):
            parser.error("The refined operator uses different geometry.")
        embedding = embed_state(dict(h, steady=np.eye(len(h["steady"]))), finer)
        with np.load(args.operator_steady) as saved:
            lower_D = embedding.T @ saved["lower_D"] @ embedding
            upper_D = embedding.T @ saved["upper_D"] @ embedding
        # Hold the physical trial and independently computed forcing
        # fixed. Split the two boundary controls to locate numerical
        # error, not to accept a partially refined production solve.
        for name, D in (
            ("refined_operator", lower_D + upper_D),
            ("refined_lower", lower_D + h["upper_D"]),
            ("refined_upper", h["lower_D"] + upper_D),
        ):
            reports[name], arrays[name + "_states"], arrays[name + "_best"] = recovery(
                D, data, target
            )
            arrays[name + "_D"] = D
        paths.extend((args.operator_steady, args.operator_steady.with_suffix(".json")))
    if args.green_parts:
        paths.extend(sorted(args.green_parts.glob("*.npz")))
        paths.append(args.green_parts / "inputs.json")
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    logarithms = first + h["current_amplitudes"].shape[1]
    families = dict(
        lower_potential=slice(0, lower),
        upper_potential=slice(lower, first),
        regular_FAC=slice(first, logarithms),
        logarithmic_FAC=slice(logarithms, None),
    )
    for name, result in reports.items():
        difference = arrays[name + "_states"][:, [0, 2]] - target[:, None]
        result["source_coordinate_relative_errors"] = {
            family: (
                np.linalg.norm(difference[section], axis=0) / np.linalg.norm(target[section])
            ).tolist()
            for family, section in families.items()
        }
    np.savez_compressed(args.output, **arrays)
    report = dict(
        results=reports,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        columns=[
            "represented_zero_phi",
            "geographic_zero_phi",
            "represented_mapped_phi",
            "geographic_mapped_phi",
        ],
        sha256=digest(args.output),
        provenance={str(p): digest(p) for p in paths},
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
