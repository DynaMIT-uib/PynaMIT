"""Check steady Faraday moments from physical boundary electric fields.

Integrate (n cross grad chi).E with smooth closed-leg tests
chi=q^2(1-q)^2 P_l(2q-1) F_m(v). The endpoint value and gradient
vanish. Compute E from the actual Hall/Pedersen law, not a fitted
electric scalar or the work matrix. These are normalized weak moments,
not actual loop voltages; the tests are not orthogonal.

Integrate native potentials and current-source fields separately by
linearity, splitting each representation's polynomial pieces. Vary
the current Poisson inverse without changing the state or the tests.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import chart_gradients, lower_source_rings, sheet_current_potentials
from closed_hodge_check import UNIT, fourier, splines
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_work_fields import digest
from potential_band_refinement import band_gradients
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, igrf_snapshot, read_steady


def physical_moments(
    h, geometry, first_order, last_order, radial_degree, rules, *, native_gauss=8, current_gauss=4
):
    """Keep E unprojected and refine its current-source inverse."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    states = h["steady"][:, None]
    free = lower_potential_coefficients(trial, trial["projection"], states[:lower])
    nv = max(rule[2] for rule in rules)
    count = 4 * (last_order - first_order + 1) * (radial_degree + 1)
    native, norm = np.zeros(count), np.zeros(count)
    field = igrf_snapshot()

    def tests(table):
        n = table["points"] / INNER
        return np.cross(
            n[..., None], band_gradients(table, first_order, last_order, radial_degree), axis=1
        )

    # lower_source_rings also splits all native and inserted knots.
    for leg in (0, 1):
        for _, _, _, _, W, table in lower_source_rings(
            trial, geometry, ("closed", leg), 2, nv, native_gauss
        ):
            Ktest = tests(table)
            G = lower_potential_traces(
                trial,
                geometry,
                table,
                trial["projection"],
                coefficients=free,
                include_scalar=False,
            )[1]
            K = np.cross(table["points"][..., None] / INNER, G, axis=1)
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
            native += np.einsum("pci,pc,p->i", Ktest, E, W)
            norm += np.einsum("pci,pci,p->i", Ktest, Ktest, W)
    for rule in rules:
        C = sheet_current_potentials(
            h, geometry, states, *rule, qtest=np.zeros(len(states) - first)
        )[0]
        basis = splines(rule[0])
        v = 2 * np.pi * np.arange(rule[2]) / rule[2]
        V, Vv = fourier(v, rule[1])
        current = np.zeros_like(native)
        for leg in (0, 1):
            chart = ("closed", leg)
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, rule[0], rule[2], current_gauss
            ):
                G = chart_gradients(C, chart, basis, q, dual, V, Vv)
                K = G[:, :, 1:2] + np.cross(
                    table["points"][..., None] / INNER, G[:, :, 2:], axis=1
                )
                E = boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
                current += np.einsum("pci,pc,p->i", tests(table), E, W)
        yield dict(
            rule=list(rule),
            native=native,
            current=current,
            norm=norm,
            normalized_mV=1000 * UNIT * (native + current) / np.sqrt(norm),
        )


def main():
    """Save physical tests, numerical controls and exact provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs=2, required=True)
    parser.add_argument("--radial-degree", type=int, default=1)
    parser.add_argument("--rules", nargs="+", required=True, help="K:M:NV:Q source inverse rules.")
    parser.add_argument(
        "--work-gauss",
        nargs=2,
        type=int,
        default=[8, 4],
        metavar=("NATIVE", "CURRENT"),
        help="Independent physical-work quadrature; does not change the current inverse.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    rules = [list(map(int, item.split(":"))) for item in args.rules]
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    if not 1 <= args.orders[0] <= args.orders[1] or args.radial_degree < 0:
        parser.error("Use positive longitude orders and a nonnegative radial degree.")
    if min(args.work_gauss) < 2:
        parser.error("Use at least two Gauss points per physical-work panel.")
    if any(len(r) != 4 or min(r) < 2 or r[1] < args.orders[1] or r[2] <= 2 * r[1] for r in rules):
        parser.error("Resolve the declared test orders with four positive rule values.")
    h, geometry, parent = read_steady(args.steady)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(sheet_current_potentials.__code__.co_filename),
        Path(band_gradients.__code__.co_filename),
        Path(lower_potential_traces.__code__.co_filename),
        Path(boundary_electric.__code__.co_filename),
        Path(__file__).with_name("closed_hodge_check.py"),
    ]
    provenance = {str(p): digest(p) for p in paths}
    started, rows, arrays = perf_counter(), [], {}
    for index, result in enumerate(
        physical_moments(
            h,
            geometry,
            *args.orders,
            args.radial_degree,
            rules,
            native_gauss=args.work_gauss[0],
            current_gauss=args.work_gauss[1],
        )
    ):
        rows.append(dict(rule=result["rule"], normalized_mV=result["normalized_mV"].tolist()))
        arrays.update(
            {f"{name}_{index}": value for name, value in result.items() if name != "rule"}
        )
        print(
            "Physical Faraday moments",
            result["rule"],
            "max mV",
            np.max(abs(result["normalized_mV"])),
            flush=True,
        )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed physical input: {path}")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        orders=args.orders,
        radial_degree=args.radial_degree,
        rows=rows,
        column_order="leg, radial degree, longitude order, cosine/sine",
        native_rule=[2, max(r[2] for r in rules), args.work_gauss[0]],
        current_work_gauss=args.work_gauss[1],
        steady_sha256=parent["sha256"],
        provenance=provenance,
        arrays_sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
