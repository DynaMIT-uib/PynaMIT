"""Test omitted cap meridional scales without adding a physical state.

For a compact scalar test chi, steady Faraday requires
integral (n cross grad chi).E dS = 0. Evaluate the measured CF and DF
electric fields separately. CF is an independent zero-work control.
The old cap splines are retained tests; finer splines probe omitted
meridional freedom. Only the axisymmetric test family is used here.
It does not require the IGRF geometry or electric field to be symmetric.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings
from closed_hodge_check import fourier, splines
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_work_fields import digest
from scipy.interpolate import BSpline
from steady_check import INNER, boundary_electric, igrf_snapshot, read_steady
from steady_closure_check import read_work_hodge


def cap_test_derivatives(angle, intervals, degree):
    """Compact cap bubbles differentiated with respect to q=1-cos(a)."""
    knots = np.r_[np.zeros(degree + 1), np.arange(1, intervals) / intervals, np.ones(degree + 1)]
    basis = BSpline(knots, np.eye(intervals + degree), degree)
    # First four omissions give the physical x^2 onset at the footprint.
    # Last two omissions keep these diagnostic tests away from the pole.
    return basis(np.sin(angle), nu=1)[4:-2] * np.cos(angle) / np.sin(angle)


def cap_test_work(trial, geometry, coefficients, rule, meshes, order, *, load=None):
    """Pair test gradients with the measured electric fields."""
    k, m, nv, _ = rule
    basis = splines(k)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    degree = int(trial["lower_interface_order"])
    counts = [mesh + degree - 6 for mesh in meshes]
    offsets = np.cumsum([0, *counts])
    integration_trial = dict(
        trial,
        lower_interface_intervals=int(
            np.lcm.reduce([int(trial["lower_interface_intervals"]), *meshes])
        ),
    )
    work = np.zeros((2, offsets[-1], 2))
    norm = np.zeros((2, offsets[-1]))
    electric_norm = np.zeros((2, 2))
    for leg in (0, 1):
        chart = ("cap", leg)
        for a, _, q, dual, W, table in lower_source_rings(
            integration_trial, geometry, chart, k, nv, order
        ):
            gradient = chart_gradients(coefficients, chart, basis, q, dual, V, Vv)
            n = table["points"] / INNER
            E = np.stack((gradient[..., 0], np.cross(n, gradient[..., 1])), axis=-1)
            if load is not None:
                E[..., 1] = load(chart, q, dual, table)
            K = np.cross(n, dual[:, 0])
            pairing = np.einsum("pc,pcf,p->f", K, E, W)
            scale = np.einsum("pc,pc,p->", K, K, W)
            derivative = np.concatenate([cap_test_derivatives(a, mesh, degree) for mesh in meshes])
            work[leg] += derivative[:, None] * pairing
            norm[leg] += derivative**2 * scale
            electric_norm[leg] += np.einsum("pcf,pcf,p->f", E, E, W)
        print("Completed cap test leg", leg, "quadrature", order, flush=True)
    return work, norm, electric_norm, offsets


def main():
    """Compare retained and omitted tests on an unchanged state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--meshes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--orders", type=int, nargs="+", default=[6, 8])
    parser.add_argument(
        "--source-inverse",
        type=Path,
        help="Also test the direct load from a saved source inverse, without electric Hodge projection.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a new output.")
    h, geometry, report = read_steady(args.steady)
    hodge, path = read_work_hodge(args.steady.with_suffix(".json"), h["steady"], report["sha256"])
    *rule, coeff = hodge
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    dependencies = [
        args.steady,
        args.steady.with_suffix(".json"),
        path,
        Path(report["geometry"]),
        Path(__file__),
        Path(chart_gradients.__code__.co_filename),
        Path(splines.__code__.co_filename),
        Path(lower_potential_traces.__code__.co_filename),
        Path(boundary_electric.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in dependencies}
    load = None
    if args.source_inverse is not None:
        source_report = json.loads(args.source_inverse.read_text())
        if source_report["state_sha256"] != report["sha256"]:
            raise ValueError("The source inverse must describe this exact state.")
        check = next(row for row in source_report["checks"] if row["name"] == "inverse-leg0")
        source_path = Path(check["arrays"])
        if digest(source_path) != check["sha256"]:
            raise ValueError("Changed source-inverse arrays.")
        with np.load(source_path) as saved:
            C = saved["source_coefficients"]
        # Use the source mesh for integration, splitting every source
        # and physical-potential knot. The CF control stays independent.
        source_k, source_m, source_nv, _ = check["rule"]
        if source_k != rule[0] or source_nv != rule[2]:
            raise ValueError("Use matching source and electric sampling meshes for this control.")
        source_basis = splines(source_k)
        V, Vv = fourier(2 * np.pi * np.arange(source_nv) / source_nv, source_m)
        free = lower_potential_coefficients(
            trial, trial["projection"], h["steady"][: int(trial["upper_interface_start"]), None]
        )
        field = igrf_snapshot()

        def load(chart, q, dual, table):
            """Apply the load before any electric Hodge projection."""
            grad = chart_gradients(C, chart, source_basis, q, dual, V, Vv)
            n = table["points"] / INNER
            K = grad[..., 1] + np.cross(n, grad[..., 2])
            _, gradient = lower_potential_traces(
                trial,
                geometry,
                table,
                trial["projection"],
                coefficients=free,
                include_scalar=False,
            )
            K += np.cross(n, gradient[..., 0])
            return boundary_electric(
                field, table["points"], K[..., None], sheet_current=K[..., None]
            )[1][..., 0]

        provenance.update(
            {
                str(args.source_inverse): digest(args.source_inverse),
                str(source_path): check["sha256"],
            }
        )
    arrays, rows = {}, []
    started = perf_counter()
    for order in args.orders:
        work, norm, electric_norm, offsets = cap_test_work(
            trial, geometry, coeff, rule, args.meshes, order, load=load
        )
        arrays.update(
            {
                f"q{order}_{name}": value
                for name, value in dict(
                    work=work, norm=norm, electric_norm=electric_norm, offsets=offsets
                ).items()
            }
        )
        for j, mesh in enumerate(args.meshes):
            selected = slice(offsets[j], offsets[j + 1])
            # Use a common reference norm, not the tiny DF norm. For
            # measured Hodge fields this is the CF/DF root-sum-square;
            # for a physical load it is that load's actual field norm.
            total = electric_norm.sum(axis=1) if load is None else electric_norm[:, 1]
            scale = np.sqrt(norm[:, selected] * total[:, None])
            relative = work[:, selected] / scale[..., None]
            rows.append(
                dict(
                    order=order,
                    mesh=mesh,
                    maximum_normalized_work=np.max(abs(relative), axis=1).tolist(),
                    worst_test_indices=np.argmax(abs(relative), axis=1).tolist(),
                )
            )
        print(rows[-2:], flush=True)
    for name, expected in provenance.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed numerical input: {name}")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                field_columns=["gradient_control", "DF" if load is None else "physical_load"],
                full_model_accepted=False,
                changes_state=False,
                normalization="test L2 times CF/DF root-sum-square L2"
                if load is None
                else "test L2 times physical electric-field L2",
                native_mesh=int(trial["lower_interface_intervals"]),
                hodge_rule=rule,
                checks=rows,
                provenance=provenance,
                elapsed_seconds=perf_counter() - started,
                sha256=digest(args.output.with_suffix(".npz")),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
