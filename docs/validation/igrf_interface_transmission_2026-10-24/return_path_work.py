"""Keep the failing ribbon's FAC sides; change only the sheet return.

Write E_t = grad p + n x grad s on the complete lower sphere. A
unit curl-free return with the same source and sink has electrical
work p(end)-p(start), by integration by parts. Its magnetic work
on the sphere vanishes in the coexact tangential vector-potential
gauge. The two field-aligned legs are not changed or reprojected.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from circuit_sheet_work import sheet_electric_fields
from closed_hodge_check import endpoints, splines, surface_poisson
from magnetic_fields import read_arrays
from scipy.special import roots_legendre
from steady_check import INNER, OUTER, read_steady


def return_work(C, g, intervals, m, lo, hi, v, order):
    """CF endpoint work and DF work along each footprint arc."""

    def at(u):
        return endpoints(C, g, u, np.array([v]), intervals, m)

    # endpoints reports Phi=-p, while the oriented work is +Delta p.
    cf = (at(lo)["voltage"] - at(hi)["voltage"])[:, 0]
    q = np.unique(splines(intervals).t)
    knots = INNER * OUTER / (OUTER - (OUTER - INNER) * q**2)
    edges = np.r_[lo, knots[(knots > lo) & (knots < hi)], hi]
    z, w = roots_legendre(order)
    df = np.zeros_like(cf)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        for u, du in zip((a + b + (b - a) * z) / 2, (b - a) * w / 2, strict=True):
            df += du * at(u)["df"][:, 0, 0]
    return cf, df


def main():
    """Distribute the lower return, not the FAC endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--arcs", type=Path, required=True, help="Direct split-loop report.")
    parser.add_argument("--rule", type=int, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report.")
    source = {}
    history, hr = read_arrays(args.history, source)
    ref = Path(hr["options"]["reference"])
    h, g, parent = read_steady(ref)
    arc = json.loads(args.arcs.read_text())
    if hr["reference_sha256"] != parent["sha256"] or hr["sha256"] != arc["history_sha256"]:
        parser.error("Both returns must use the identical magnetic history.")
    times = sorted({r["time_s"] for r in arc["rows"]})
    states = history["state"][[history["times"].tolist().index(t) for t in times]].T
    samples, _ = sheet_electric_fields(h, g, states, *args.rule)
    C = surface_poisson(
        ((ch, q, d, n, W, E.sum(axis=2)) for ch, q, d, n, W, _, E in samples),
        *args.rule[:3],
        source="electric",
    )
    rows = []
    for lo, hi, v in sorted({(*r["apex_bounds"], r["longitude"]) for r in arc["rows"]}):
        cf, df = return_work(C, g, *args.rule[:2], lo, hi, v, max(12, args.rule[-1]))
        for i, t in enumerate(times):
            (row,) = [
                r
                for r in arc["rows"]
                if r["apex_bounds"] == [lo, hi] and r["longitude"] == v and r["time_s"] == t
            ]
            direct = np.array([row["start_V"], row["end_V"]])
            rows.append(
                dict(
                    time_s=t,
                    apex_bounds=[lo, hi],
                    longitude=v,
                    arc_V=direct.tolist(),
                    gradient_return_V=cf[:, i].tolist(),
                    rotated_gradient_arc_V=df[:, i].tolist(),
                    hodge_minus_direct_V=(cf[:, i] + df[:, i] - direct).tolist(),
                )
            )
    source[str(ref)] = parent["sha256"]
    for p in (
        args.arcs,
        Path(__file__),
        Path(sheet_electric_fields.__code__.co_filename),
        Path(surface_poisson.__code__.co_filename),
    ):
        source[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                rule=args.rule,
                rows=rows,
                provenance=source,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(rows, flush=True)


if __name__ == "__main__":
    main()
