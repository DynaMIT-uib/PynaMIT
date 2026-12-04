"""Fixed-scale physical tests of complete steady work solves.

Direct Green fields evaluate lower circulation and mapped endpoint
voltages independently of the surface-Poisson work assembler. These
are necessary steady Faraday conditions: magnetic flux rates are zero.
Keep apex bounds, longitude widths and probe knots fixed for ALL
trials. Source/perimeter refinement changes only numerical integration.
No fitted electric potential or omitted displacement term is involved.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from lower_work_fields import digest
from patch_grid import patch_grid
from potential_space_check import coarser_longitude_trial, coarser_trial
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady
from steady_ribbon_checks import ribbon_balance, upper_endpoint_samples


def embed_state(coarse, fine):
    """Embed the nested small-study trials, without fitting fields.

    General FAC and conditioned-potential refinements supply their
    own exact coordinate transfers. Array padding is not their map.
    Identical physical coordinates need no embedding calculation.
    """
    keys = coarse.keys() - {"steady"}
    if keys == fine.keys() - {"steady"} and all(
        np.array_equal(coarse[key], fine[key]) for key in keys
    ):
        return coarse["steady"].copy()
    c, f = (
        {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
        for h in (coarse, fine)
    )
    lc, lf = (int(t["upper_interface_start"]) for t in (c, f))
    uc, uf = (t["upper_potential_coordinates"].shape[-1] for t in (c, f))
    nc, nf = (h["coordinates"].shape[1] for h in (coarse, fine))
    for h, trial in ((coarse, c), (fine, f)):
        upper = trial["upper_potential_coordinates"]
        if (
            not np.array_equal(h["current_amplitudes"], h["coordinates"])
            or not np.array_equal(upper, np.eye(upper.shape[0]))
            or "lower_closed_knots" in trial
            or "lower_cap_knots" in trial
        ):
            raise ValueError(
                "Use the exact transfer saved by the FAC/potential refinement; "
                "this embedding supports only the nested small-study trials."
            )
    middle, radial = (f, np.eye(lf))
    if int(c["lower_interface_intervals"]) != int(f["lower_interface_intervals"]):
        middle, radial = coarser_trial(f, int(c["lower_interface_intervals"]))
    longitude = np.eye(int(middle["upper_interface_start"]))
    if int(c["lower_interface_longitude_degree"]) != int(f["lower_interface_longitude_degree"]):
        _, longitude = coarser_longitude_trial(middle, int(c["lower_interface_longitude_degree"]))
    x = coarse["steady"]
    y = np.zeros((len(fine["steady"]), *x.shape[1:]))
    y[:lf] = radial @ (longitude @ x[:lc])
    basis = SHBasis(
        int(f["upper_potential_degree"]), int(f["upper_potential_degree"]), legendre_method="scipy"
    )
    native = np.flatnonzero(np.asarray(basis.n) <= int(c["upper_potential_degree"]))
    rc, rf = (int(t["upper_interface_radial_degree"]) for t in (c, f))
    wc, wf = (2 * int(t["upper_interface_longitude_degree"]) + 1 for t in (c, f))
    families = np.r_[np.arange(rc), rf, rf + 1]
    upper = np.r_[
        native, basis.coefficient_count + (families[:, None] * wf + np.arange(wc)).ravel()
    ]
    y[lf + upper] = x[lc : lc + uc]
    current = coarse["coordinates"] @ x[lc + uc : lc + uc + nc]
    y[lf + uf : lf + uf + nf] = fine["coordinates"].T @ current
    np.testing.assert_allclose(
        fine["coordinates"] @ y[lf + uf : lf + uf + nf],
        current,
        rtol=2e-13,
        atol=2e-13 * np.linalg.norm(current),
    )
    logs = x[lc + uc + nc :]
    y[lf + uf + nf : lf + uf + nf + len(logs)] = logs
    return y


def fixed_path_checks(h, geometry, *, perimeter_order, source_order, states=None, drive_scale=1):
    """Resolve the same finite paths, not sub-resolution point curls."""
    field = igrf_snapshot()
    states = h["steady"][:, None] if states is None else states
    rows, arrays = [], {}
    # Hold physical paths fixed, but split integration at every knot
    # of the carrier trial (the finest space in a batched comparison).
    intervals = int(h["trial_lower_interface_intervals"])
    native = np.arange(1, intervals) / intervals
    knots = (
        np.union1d(native, h.get("trial_lower_closed_knots", [])),
        np.union1d(native, h.get("trial_lower_cap_knots", ())),
    )
    for region, bounds in (("closed", [1.425, 1.4875]), ("cap", [1.5125, 1.575])):
        for v in (0.7, 4.6):
            pair = []
            for leg in (0, 1):
                table, tangent, incidence, _ = patch_grid(
                    geometry,
                    leg,
                    bounds,
                    [v - np.pi / 48, v + np.pi / 48],
                    knots,
                    order=perimeter_order,
                )
                _, E, _ = boundary_values(
                    h,
                    geometry,
                    field,
                    table,
                    lower=True,
                    source_order=source_order,
                    cap_m=int(h["cap_longitude_degree"]),
                    direct_lower=True,
                    amplitudes=states,
                    drive_scale=drive_scale,
                )
                data = dict(table, tangent=tangent, electric=E)
                pair.append(data)
                key = f"{region}-v{v}-leg{leg}"
                for name, values in data.items():
                    arrays[key + "_" + name] = values
                for case in range(states.shape[1]):
                    rows.append(
                        dict(
                            case=case,
                            kind="lower_loop",
                            region=region,
                            longitude=v,
                            leg=leg,
                            defect_V=float(
                                np.einsum("pc,pc,p->", E[..., case], tangent, incidence[:, 0])
                                * MAGNETIC_SCALE_T
                                * REFERENCE_RADIUS_M**2
                            ),
                        )
                    )
            # All four edges, not only the one with the best trend.
            a, longitude = pair[0]["labels"][:, :2].T
            masks = (
                longitude == longitude.min(),
                longitude == longitude.max(),
                a == a.min(),
                a == a.max(),
            )
            np.testing.assert_array_equal(sum(mask.astype(int) for mask in masks), 1)
            for edge, mask in enumerate(masks):
                ends = [{k: val[mask] for k, val in side.items()} for side in pair]
                if region == "closed":
                    for case in range(states.shape[1]):
                        sides = [dict(side, electric=side["electric"][..., case]) for side in ends]
                        rows.append(
                            dict(
                                case=case,
                                kind="closed_ribbon",
                                longitude=v,
                                edge=edge,
                                **ribbon_balance(*sides),
                            )
                        )
                else:
                    for leg, lower in enumerate(ends):
                        upper = upper_endpoint_samples(
                            h,
                            geometry,
                            field,
                            lower,
                            source_order=source_order,
                            amplitudes=states,
                            drive_scale=drive_scale,
                        )
                        key = f"cap-v{v}-leg{leg}-edge{edge}-upper"
                        for name, values in upper.items():
                            arrays[key + "_" + name] = values
                        for case in range(states.shape[1]):
                            sides = [
                                dict(side, electric=side["electric"][..., case])
                                for side in (lower, upper)
                            ]
                            rows.append(
                                dict(
                                    case=case,
                                    kind="cap_ribbon",
                                    longitude=v,
                                    edge=edge,
                                    leg=leg,
                                    **ribbon_balance(*sides),
                                )
                            )
            print("Checked", region, "longitude", v, flush=True)
    return rows, arrays


def main():
    """Preserve independent fields and signed loop/ribbon residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steady",
        type=Path,
        nargs="+",
        required=True,
        help="Nested small-trial solves, finest space last; batch the same Green integrals.",
    )
    parser.add_argument("--perimeter-order", type=int, default=12)
    parser.add_argument("--source-order", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    if min(args.perimeter_order, args.source_order) < 2:
        parser.error("Use positive integration orders >=2.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady[-1])
    states, hashes = [], []
    for path in args.steady:
        coarse, _, report = read_steady(path)
        if report["provenance"][report["geometry"]] != parent["provenance"][parent["geometry"]]:
            parser.error("All states must use identical geometry.")
        states.append(embed_state(coarse, h))
        hashes.append(report["sha256"])
    states = np.column_stack(states)
    rows, arrays = fixed_path_checks(
        h,
        geometry,
        perimeter_order=args.perimeter_order,
        source_order=args.source_order,
        states=states,
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays, states=states)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=hashes,
        cases=[str(p) for p in args.steady],
        options=dict(
            steady=[str(p) for p in args.steady],
            perimeter_order=args.perimeter_order,
            source_order=args.source_order,
            output=str(args.output),
        ),
        paths=dict(
            closed_apex=[1.425, 1.4875],
            cap_apex=[1.5125, 1.575],
            longitudes=[0.7, 4.6],
            longitude_width=np.pi / 24,
        ),
        rows=rows,
        arrays_sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        provenance={
            str(p): digest(p)
            for p in (
                *args.steady,
                *(p.with_suffix(".json") for p in args.steady),
                Path(parent["geometry"]),
                Path(__file__),
                Path(boundary_values.__code__.co_filename),
                Path(patch_grid.__code__.co_filename),
                Path(upper_endpoint_samples.__code__.co_filename),
            )
        },
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for kind in ("lower_loop", "closed_ribbon", "cap_ribbon"):
        print(
            kind,
            "max |defect|, V",
            max(
                abs(r.get("defect_V", r.get("ribbon_defect_V"))) for r in rows if r["kind"] == kind
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
