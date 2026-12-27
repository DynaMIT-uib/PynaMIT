"""Numerical cut, convergence and magnetic coupling controls."""

import argparse
import json
from time import perf_counter

import numpy as np

from experiments.gap_native.global_fields import RE, RI, background, interior_coefficients
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.global_pulse import CASES, ROOT
from experiments.gap_native.lower_density import tie_snapshot

PERIODS = (10, 30, 60, 120, 600)
CUTS = (1.05, 1.10, 1.25, 1.50, 2.0, 2.50, 2.98)


def without_mutual(model, *, raw=False):
    """Diagnostic. Preserve each self term and delete only the mutual.

    Optionally also suppress the line divergence correction.
    Neither intervention describes the proposed physical model.
    """
    H = model["H"].copy()
    m = model["space"]["low"].shape[1]
    H[m:, m:] -= H[m:, :m] @ np.linalg.solve(H[:m, :m], H[:m, m:])
    H[m:, :m] = 0
    H[:m, m:] = 0
    legs = model["legs"]
    if raw:
        legs = [dict(leg, B=np.zeros_like(leg["B"])) for leg in legs]
    return dict(model, H=H, legs=legs)


def sweep(model):
    """Compare complex vectors before forming spatial norms."""
    out = {}
    vectors = {}
    space = model["space"]
    for T in PERIODS:
        s = (1 + 2j * np.pi) / T
        start = perf_counter()
        solution = solve(model, s)
        elapsed = perf_counter() - start
        result = diagnose(model, solution, s)
        if model["cut"] is not None:
            data = exchange(model, solution, s)
            result["trace_error"] = np.max([v["error"] for v in data], axis=0).tolist()
        K = result.pop("sheet")
        z = solution["z"]
        # The stream plus the regular potential measures the absolute
        # magnetic continuation below RI in the magnetic energy norm.
        interior = np.sqrt(space["inner"]) * interior_coefficients(space, z)
        sheet = np.concatenate(
            [
                Kj * np.sqrt(leg["w"] * leg["foot"]["area"])[:, None] * RI
                for Kj, leg in zip(K, model["legs"], strict=True)
            ]
        )
        vectors[T] = dict(sheet=sheet, interior=interior, apex=solution["apex"])
        out[T] = dict(result, seconds=elapsed)
    return out, vectors


def compare(a, b):
    """Compute relative errors in the shared coordinate spaces."""
    return {
        T: {
            k: np.linalg.norm(x - b[T][k]) / np.linalg.norm(b[T][k])
            for k, x in row.items()
            if x.shape == b[T][k].shape
        }
        for T, row in a.items()
    }


def study(chart, snapshot, settings, recut):
    """Test the cold response with optional cuts and controls."""
    tic = perf_counter()
    model = assemble(chart, **settings, snapshot=snapshot)
    setup = perf_counter() - tic
    result, ref = sweep(model)
    out = dict(
        settings=settings,
        setup_s=setup,
        unknowns=len(model["H"]),
        flux_drift=max(x["drift"] for x in model["legs"]),
        reference=result,
    )
    print(settings, setup, [round(x["joule"] / 1e6, 4) for x in result.values()], flush=True)
    if recut:
        for name, raw in [("independent", False), ("raw", True)]:
            v, vec = sweep(without_mutual(model, raw=raw))
            out[name] = dict(values=v, difference=compare(vec, ref))
        for r in CUTS:
            split = assemble(chart, **settings, snapshot=snapshot, cut=r * RE)
            v, vec = sweep(split)
            out[str(r)] = dict(
                values=v,
                difference=compare(vec, ref),
                pairs=int(np.sum(split["legs"][0]["apex"] > r * RE)),
            )
            del split
        for name, extra in [
            ("pressure", dict(pressure_pa=5e-10)),
            ("short_top", dict(scale_m=70e3)),
            ("long_top", dict(scale_m=280e3)),
            ("omit", dict(omit_below=1.5 * RE)),
        ]:
            v, vec = sweep(assemble(chart, **settings, **extra, snapshot=snapshot))
            out[name] = dict(values=v, difference=compare(vec, ref))
    return out


def refine_projection(chart, snapshot, orders=(3, 4, 5, 6)):
    """Measure magnetic energy missed by a finite scalar test space.

    Keep the physical current fixed while enriching the correction.
    Its decrease in magnetic energy equals the squared field
    difference, with the same volume quadrature for both solves.
    Also compare physical currents after both models respond.
    """
    settings = dict(rows=16, cells=32, order=6, snapshot=snapshot)
    model = assemble(chart, degree=orders[-1], radial=orders[-1] + 1, **settings)
    k, m = model["space"]["low"].shape
    full = model["H"][:m, :m]
    basis = model["space"]["basis"]
    _, reference = sweep(model)
    out = {}
    for n in orders[:-1]:
        coarse = assemble(chart, degree=n, radial=n + 1, **settings)
        a = coarse["space"]["basis"]
        ix = [basis.cosine_index_pairs.index(p) for p in a.cosine_index_pairs]
        ix += [
            len(basis.cosine_index_pairs) + basis.sine_index_pairs.index(p)
            for p in a.sine_index_pairs
        ]
        row = {}
        for T in PERIODS:
            s = (1 + 2j * np.pi) / T
            x = solve(coarse, s)
            check = diagnose(coarse, x, s)
            chi = np.zeros(k, complex)
            chi[ix] = x["z"][-len(ix) :]
            grad = model["H"][:m, m:] @ chi
            source = np.vdot(chi, model["H"][m:, m:] @ chi).real
            for leg, u in zip(model["legs"], x["current"], strict=True):
                grad += np.einsum("rij,ri->j", leg["B"], u * leg["w"][:, None])
                source += np.vdot(u, leg["w"][:, None] * (leg["L"] @ u[..., None])[..., 0]).real
            rich = source - np.vdot(grad, np.linalg.solve(full, grad)).real
            reduction = 1 - rich / check["magnetic"]
            if reduction < -1e-9:
                raise ArithmeticError("Nested magnetic projection increased energy.")
            sheet = np.concatenate(
                [
                    v * np.sqrt(leg["w"] * leg["foot"]["area"])[:, None] * RI
                    for v, leg in zip(check["sheet"], coarse["legs"], strict=True)
                ]
            )
            ref = reference[T]["sheet"]
            row[T] = dict(
                energy=reduction,
                field=np.sqrt(max(reduction, 0.0)),
                sheet=np.linalg.norm(sheet - ref) / np.linalg.norm(ref),
            )
        out[n] = row
    return dict(reference_degree=orders[-1], comparisons=out)


if __name__ == "__main__":
    settings = dict(CASES)
    settings.update(
        radial8=dict(degree=4, radial=8, rows=16, order=6, cells=32),
        cells64=dict(degree=4, radial=5, rows=16, order=6, cells=64),
        order10=dict(degree=4, radial=5, rows=16, order=10, cells=32),
        rows28=dict(degree=4, radial=5, rows=28, order=6, cells=32),
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", choices=settings, nargs="+")
    parser.add_argument("--columns", type=int, default=24)
    parser.add_argument("--recut", action="store_true")
    parser.add_argument("--enrich", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    chart = background(columns=args.columns)
    snapshot = tie_snapshot()
    if args.enrich:
        report = refine_projection(chart, snapshot)
        (ROOT / f"enrich-{args.columns}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    for key in args.cases:
        result = study(chart, snapshot, settings[key], args.recut)
        (ROOT / f"study-{key}-{args.columns}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
