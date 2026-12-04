"""Isolate the failed IGRF sheet-curve integral."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import cubature, quad_vec
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field, sheet_curve
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_sheet_geometry


def main():
    """Inspect errors at the exact failing source longitude."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-sheet", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite the diagnostic.")
    data = dict(np.load("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz"))
    geometry = {}
    for region in ("closed", "cap"):
        g = dict(
            region=region,
            **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
        g["boundaries"] = {
            r: dict(
                radius=r, region=region, orders=g["orders"], coefficients=data[f"{region}_{name}"]
            )
            for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
        }
        geometry[region] = g
    table = chart_quadrature(geometry, "upper", order=24, longitudes=64, coordinate="dipole_mu")
    longitude = 20 * 2 * np.pi / 64
    rows = np.flatnonzero(table["labels"][:, 1] == longitude)
    points = table["points"][rows]
    sheet = tube_sheet_geometry(geometry["cap"])
    phase = np.exp(1j * sheet["orders"] * 1.963494738886955)
    c = np.einsum("rlvc,v->rlc", sheet["coefficients"], phase).real
    ct = np.einsum("rlvc,v->rlc", sheet["derivatives"], phase).real

    def along(t):
        X, Xt = sheet_curve(c, ct, np.atleast_1d(t))
        delta = points[None, None] - X[:, :, None]
        return np.cross(Xt[:, :, None], delta) / np.linalg.norm(delta, axis=-1)[..., None] ** 3

    reports = []
    started = perf_counter()
    result = cubature(
        lambda t: along(t[:, 0]), [0], [np.sqrt(OUTER - INNER)], atol=2e-10, rtol=2e-8
    )
    ratio = result.error / (2e-10 + 2e-8 * abs(result.estimate))
    worst = np.unravel_index(np.argmax(ratio), ratio.shape)
    report = dict(
        method="componentwise",
        seconds=perf_counter() - started,
        status=result.status,
        subdivisions=result.subdivisions,
        worst_index=list(map(int, worst)),
        worst_ratio=float(ratio[worst]),
        worst_value=float(result.estimate[worst]),
        worst_error=float(result.error[worst]),
        max_error=float(result.error.max()),
        max_value=float(abs(result.estimate).max()),
    )
    reports.append(report)
    print(report, flush=True)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        points=points,
        labels=table["labels"][rows],
        coefficients=c,
        derivatives=ct,
        estimate=result.estimate,
        error=result.error,
    )
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    started = perf_counter()
    value, error, info = quad_vec(
        lambda t: along(t)[0],
        0,
        np.sqrt(OUTER - INNER),
        epsabs=2e-10,
        epsrel=2e-8,
        norm="max",
        full_output=True,
    )
    reports.append(
        dict(
            method="max_norm",
            seconds=perf_counter() - started,
            status=info.message,
            evaluations=info.neval,
            error=float(error),
            max_difference=float(abs(value - result.estimate).max()),
        )
    )
    print(reports[-1], flush=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    started = perf_counter()
    pilot = cubature(
        lambda t: along(t[:, 0]),
        [0],
        [np.sqrt(OUTER - INNER)],
        atol=2e-10,
        rtol=2e-8,
        max_subdivisions=64,
    )
    scale = np.maximum(abs(pilot.estimate), 0.01)
    scaled = cubature(
        lambda t: along(t[:, 0]) / scale,
        [0],
        [np.sqrt(OUTER - INNER)],
        atol=2e-10 / scale,
        rtol=2e-8,
    )
    scaled.estimate *= scale
    scaled.error *= scale
    reference = 1.3586375792934992991718080252402635924464678719961261391819
    reports.append(
        dict(
            method="scaled_componentwise",
            seconds=perf_counter() - started,
            status=scaled.status,
            subdivisions=scaled.subdivisions,
            worst_component_value=float(scaled.estimate[0, 0, 2]),
            reference_component=reference,
            actual_component_error=float(abs(scaled.estimate[0, 0, 2] - reference)),
            component_tolerance=2e-10 + 2e-8 * reference,
            maximum_error_ratio=float(
                np.max(scaled.error / (2e-10 + 2e-8 * abs(scaled.estimate)))
            ),
        )
    )
    print(reports[-1], flush=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    if args.full_sheet:
        fields, errors = [], []
        for factor in (1.0, 0.25):
            started = perf_counter()
            magnetic, error = continuous_sheet_field(
                sheet,
                points,
                longitude_degree=12,
                rtol=factor * 2e-8,
                atol=factor * 2e-10,
                probe_longitudes=[longitude],
            )
            fields.append(magnetic)
            errors.append(error["total_error_estimate"])
            np.savez_compressed(
                args.output.with_name(args.output.stem + f".sheet-{factor}.npz"), magnetic=magnetic
            )
            reports.append(
                dict(
                    method="full_sheet",
                    tolerance_factor=factor,
                    seconds=perf_counter() - started,
                    errors=error,
                )
            )
            print(reports[-1], flush=True)
            args.output.write_text(json.dumps(reports, indent=2) + "\n")
        difference = float(np.max(abs(fields[1] - fields[0])))
        reports.append(
            dict(
                method="tolerance_refinement",
                maximum_field_change=difference,
                combined_error_estimate=sum(errors),
            )
        )
        args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
