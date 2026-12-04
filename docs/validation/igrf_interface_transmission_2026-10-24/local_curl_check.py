"""Local weak Faraday tests, not spatial bins of a nonlocal Hodge field.

Use two C1 polynomial bubbles in every original closed-region cell,
with Fourier modes through the physical potential cutoff. Each scalar
and its derivative vanish at its cell ends. Thus integral grad(eta).
grad(psi) = -integral eta*curl_S(E), without interface terms.
Normalize all combinations by their integrated gradient Gram matrix.
This tests bulk curl only; separating interfaces need crossing loops.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings, sheet_electric_fields
from closed_hodge_check import UNIT, fourier, splines
from lower_work_fields import digest
from scipy.linalg import cho_factor, cho_solve
from steady_check import read_steady


def cell_test_gradients(q, dual, V, Vv, intervals):
    """Gradients of two compact C1 polynomials times Fourier modes.

    On local coordinate t in [0,1], use beta=t**2*(1-t)**2 and
    beta*(2*t-1). Both value and slope vanish at cell boundaries.
    Physical dual vectors implement the actual chart chain rule.
    """
    t = q * intervals - int(q * intervals)
    beta = t**2 * (1 - t) ** 2
    derivative = 2 * t * (1 - t) * (1 - 2 * t)
    b = np.array([beta, beta * (2 * t - 1)])
    db = np.array([derivative, derivative * (2 * t - 1) + 2 * beta]) * intervals
    return (
        dual[:, 0, :, None, None] * db[None, None, :, None] * V[:, None, None, :]
        + dual[:, 1, :, None, None] * b[None, None, :, None] * Vv[:, None, None, :]
    ).reshape(len(dual), 3, -1)


def local_curl_moments(samples, intervals, cutoff, nv):
    """Pair compact tests with E cross n, or the Hodge gradient of psi.

    Each sample supplies chart, q, physical dual vectors, area weights
    and the vector paired with grad(eta). The two expressions have the
    same integral: the rotated scalar-gradient field has zero weak
    curl. Direct electric samples avoid a second Poisson reconstruction.
    """
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, cutoff)
    size = 2 * (2 * cutoff + 1)
    gram = np.zeros((2, intervals, size, size))
    moments = np.zeros((2, intervals, size))
    for chart, q, dual, W, field in samples:
        if chart[0] != "closed":
            continue
        leg, cell = chart[1], int(q * intervals)
        gradient = cell_test_gradients(q, dual, V, Vv, intervals)
        weighted = (gradient * W[:, None, None]).reshape(-1, size)
        gram[leg, cell] += gradient.reshape(-1, size).T @ weighted
        moments[leg, cell] += np.einsum("pci,pc,p->i", gradient, field, W)
    return gram, moments


def main():
    """Compare local weak curl at independent observer resolutions."""
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--reports", type=Path, nargs="+")
    inputs.add_argument("--steady", type=Path, nargs="+")
    parser.add_argument("--rule", type=int, nargs=4, metavar=("K", "M", "NV", "Q"))
    parser.add_argument(
        "--test-intervals",
        type=int,
        help="Localize a saved Hodge field on this many cells; default: original physical cells. This is a different test family, not a stronger norm of the old one.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if bool(args.steady) != bool(args.rule):
        parser.error("Use --rule with direct --steady fields, not saved Hodge --reports.")
    if args.test_intervals is not None and (args.steady or args.test_intervals < 1):
        parser.error(
            "A different test mesh currently requires saved --reports and a positive count."
        )
    records, arrays, dependencies = [], {}, [Path(__file__)]
    for case, path in enumerate(args.steady or args.reports):
        if args.steady:
            state_path = path
            k, m, nv, order = args.rule
        else:
            report = json.loads(path.read_text())
            if digest(path.with_suffix(".npz")) != report["arrays_sha256"]:
                raise ValueError("Changed electric Hodge arrays.")
            state_path = Path(report["options"]["steady"])
            if "rule" in report:
                k, m, nv, order = report["rule"]
                C = np.load(path.with_suffix(".npz"))["potentials"]
            else:
                record = report["records"][-1]
                k, m = record["rule"]
                if "longitude_count" in record:
                    nv, order = record["longitude_count"], record["quadrature_order"]
                else:
                    nv, order = report["options"]["inverse_rule"][2:]
                C = np.load(path.with_suffix(".npz"))[f"k{k}-m{m}_hodge"]
            dependencies += [path, path.with_suffix(".npz")]
        h, geometry, parent = read_steady(state_path)
        if args.reports and parent["sha256"] != report["steady_sha256"]:
            raise ValueError("The Hodge field must describe the identical state.")
        trial = {
            key.removeprefix("trial_"): value
            for key, value in h.items()
            if key.startswith("trial_")
        }
        intervals = args.test_intervals or int(trial["lower_interface_intervals"])
        cutoff = int(trial["lower_interface_longitude_degree"])
        if min(k, order) < 2 or m < cutoff or nv <= 2 * m:
            parser.error("Resolve the physical Fourier space in the independent inverse.")
        if args.steady:
            first = (
                int(h["trial_upper_interface_start"])
                + h["trial_upper_potential_coordinates"].shape[-1]
            )
            electric, _ = sheet_electric_fields(
                h,
                geometry,
                h["steady"][:, None],
                k,
                m,
                nv,
                order,
                qtest=np.zeros(len(h["steady"]) - first),
            )
            samples = (
                (chart, q, dual, W, np.cross(parts.sum(axis=2)[..., 0], n))
                for chart, q, dual, n, W, _, parts in electric
            )
        else:
            V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
            basis = splines(k)
            # Only split observation quadrature at every compact-test
            # endpoint. The saved physical field and inverse are fixed.
            integration_trial = dict(
                trial,
                lower_closed_knots=np.union1d(
                    trial.get("lower_closed_knots", []), np.arange(1, intervals) / intervals
                ),
            )
            samples = (
                (chart, q, dual, W, chart_gradients(C, chart, basis, q, dual, V, Vv)[..., 1])
                for chart in (("closed", 0), ("closed", 1))
                for _, _, q, dual, W, _ in lower_source_rings(
                    integration_trial, geometry, chart, k, nv, order
                )
            )
        gram, moments = local_curl_moments(samples, intervals, cutoff, nv)
        cells = []
        for leg in (0, 1):
            for cell in range(intervals):
                factor = cho_factor(gram[leg, cell], lower=True)
                dual_square = float(moments[leg, cell] @ cho_solve(factor, moments[leg, cell]))
                cells.append(
                    dict(
                        leg=leg,
                        q_bounds=[cell / intervals, (cell + 1) / intervals],
                        dual_square=dual_square,
                    )
                )
            arrays[f"case{case}_leg{leg}_moments"] = moments[leg]
            arrays[f"case{case}_leg{leg}_gram"] = gram[leg]
        total = sum(c["dual_square"] for c in cells)
        outside = sum(c["dual_square"] for c in cells if c["q_bounds"][1] <= 0.9375)
        record = dict(
            report=str(path),
            field_source="electric_load" if args.steady else "electric_hodge",
            steady_sha256=parent["sha256"],
            rule=[k, m, nv, order],
            test_fourier_cutoff=cutoff,
            test_intervals=intervals,
            cells=cells,
            total_dual_square=total,
            dual_norm_V=float(np.sqrt(total) * UNIT),
            refined_band_start=0.9375,
            outside_refined_band_fraction=outside / total if total else None,
        )
        records.append(record)
        print(json.dumps(record), flush=True)
        dependencies += [state_path, state_path.with_suffix(".json"), Path(parent["geometry"])]
    dependencies += [
        Path(chart_gradients.__code__.co_filename),
        Path(splines.__code__.co_filename),
    ]
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        records=records,
        provenance={str(p): digest(p) for p in dependencies},
        arrays_sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
