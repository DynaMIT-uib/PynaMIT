"""Observe fixed IGRF scalar traces with a fractional sphere operator.

The supplied steady trace is never refitted or re-solved. Exact knot
insertion refines only the auxiliary Laplacian space. Compare raw work
as well as energy with independent harmonic/singular-kernel controls.
This diagnostic is not a coupled trajectory or full magnetic mass.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import CHARTS, dual_vectors, meridian
from experiments.igrf.surface_scalar import splines
from magnetic_fields import read_arrays
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from surface_form import SurfaceForm
from surface_resolvent import energy_work, prolong, sphere_operators
from upper_chart_hodge import CHARTS as UPPER_CHARTS


def sphere_form(geometry, *, upper, intervals, m, degree, order, longitudes):
    """Physical metric and knot-split sphere quadrature."""
    charts, radius = (UPPER_CHARTS, OUTER) if upper else (CHARTS, INNER)
    edges = np.unique(splines(intervals, degree).t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    weights = (np.diff(edges)[:, None] * w).ravel() / 2
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    rows = []
    for patch, (region, leg) in enumerate(charts):
        if upper:
            angle, dqda = q * np.pi / 2, np.full_like(q, 2 / np.pi)
        else:
            angle = (
                2 * np.arcsin(np.sqrt(q / 2))
                if region == "cap"
                else np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
            )
            dqda = meridian(angle, region)[1]
        for start in range(0, len(q), 16):
            take = slice(start, start + 16)
            aa, vv = np.broadcast_arrays(angle[take, None], v)
            labels = np.column_stack((aa.ravel(), vv.ravel(), np.full(aa.size, not upper)))
            x, J = tube_jacobian(geometry[region], labels)
            tangent = J[:, :2, leg].reshape(*aa.shape, 2, 3)
            tangent[:, :, 0] /= dqda[take, None, None]
            dual, area = dual_vectors(tangent)
            rows.append(
                (
                    np.full(len(aa), patch),
                    q[take],
                    dual,
                    x[:, leg].reshape(*aa.shape, 3) / radius,
                    area * weights[take, None] * (2 * np.pi / longitudes),
                )
            )
    return SurfaceForm(
        *(np.concatenate(parts) for parts in zip(*rows, strict=True)),
        charts=charts,
        intervals=intervals,
        m=m,
        degree=degree,
    )


def main():
    """Evaluate the same scalar trace without a new physical solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), required=True)
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--longitudes", type=int, default=288)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--resolvent-order", type=int, default=256)
    parser.add_argument("--rtol", type=float, default=1e-11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a new output.")
    before, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    path = Path(report["geometry"])
    provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if provenance[str(path)] != report["provenance"][str(path)]:
        raise ValueError("The geometry has changed since the steady solve.")
    for source in (
        Path(__file__),
        Path(energy_work.__code__.co_filename),
        Path(SurfaceForm.__init__.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
        Path(dual_vectors.__code__.co_filename),
        Path(splines.__code__.co_filename),
    ):
        provenance[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    name, upper = args.boundary, args.boundary == "upper"
    radius = OUTER if upper else INNER
    k, m, _, _, p = report["options"][name + "_source"]
    ks, ms, ps = report["options"][name + "_scalar"]
    if (k, p) != (ks, ps) or ms > m:
        raise ValueError(
            "The exact trace sum requires matching knots/degree and resolved longitude."
        )
    values = saved[name + "_source"][..., 1:].copy()
    scalar = saved[name + "_scalar"]
    sign = -1 if upper else 1
    values[:, : ms + 1] += sign * scalar[:, : ms + 1]
    values[:, m + 1 : m + 1 + ms] += sign * scalar[:, ms + 1 :]
    form = sphere_form(
        load_tube_geometry(path),
        upper=upper,
        intervals=args.intervals,
        m=m,
        degree=p,
        order=args.order,
        longitudes=args.longitudes,
    )
    values = prolong(values, (splines(k, p),) * len(form.charts), form.bases)
    K, M, inverse, free, storage = sphere_operators(form, radius)
    coefficients = values.reshape(-1, 1)[free]
    prepared = perf_counter() - before
    print("prepared", dict(unknowns=len(free), seconds=prepared, **storage), flush=True)
    work, solves = energy_work(
        K,
        M,
        inverse,
        coefficients,
        radius,
        upper=upper,
        order=args.resolvent_order,
        rtol=args.rtol,
    )
    gram = coefficients.T @ work
    mass_norm = np.sum(coefficients * (M @ coefficients), axis=0)
    gradient_norm = np.sum(coefficients * (K @ coefficients), axis=0)
    # Positive scalar-symbol bounds on the omitted integration tails.
    low = radius / (3 * np.pi) * np.exp(-72) if upper else radius / (2 * np.pi) * np.exp(-24)
    high = (4 if upper else 2) * radius / np.pi * np.exp(-36)
    tail = low * mass_norm + high * gradient_norm
    for source, expected in provenance.items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed validation source or input: " + source)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        coefficients=coefficients,
        work=work,
        free=free,
        shape=form.shape,
    )
    result = dict(
        scope=__doc__,
        options={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        state_sha256=report["sha256"],
        provenance=provenance,
        gram=gram.tolist(),
        omitted_resolvent_tail_bound=tail.tolist(),
        storage=storage,
        relative_sphere_area_error=float(form.weights.sum() / (4 * np.pi * radius**2) - 1),
        preparation_seconds=prepared,
        elapsed_seconds=perf_counter() - before,
        solves=solves,
        adopted=False,
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "completed",
        dict(gram=gram.tolist(), tail=tail.tolist(), seconds=result["elapsed_seconds"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
