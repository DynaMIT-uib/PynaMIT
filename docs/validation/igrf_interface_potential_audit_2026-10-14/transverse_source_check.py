"""Separate transverse scalar interpolation from longitude aliasing.

On a meridian and its antipode, integrate the same physical CF and
transmission sources. Their sum/difference separates the even and odd
polar factors without a longitude approximation at these two meridians.
Compare scalar-Hermite first and second angle derivatives with fresh
Green-gradient integrals. The second derivative differentiates the
independent first derivative, not a time history or a fitted FAC.
No steady amplitude, boundary law or physical source space changes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import refined_current_coordinates
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor
from scripts.tools.check_igrf_tube_field import lower_current_potential, tube_jacobian


def main():
    """Check curvature without two-dimensional source interpolation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[24, 48])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite transverse evidence.")
    report = json.loads(args.sources.read_text())
    history_path = Path(report["options"]["history"])
    refinement_path = Path(report["options"]["refinement"]).with_suffix(".npz")
    history_report = json.loads(history_path.with_suffix(".json").read_text())
    steady_path = Path(history_report["options"]["steady"])
    options = json.loads(steady_path.read_text())["options"]
    geometry_path = Path(options["geometry"])
    inputs = [history_path, refinement_path, steady_path, geometry_path]
    for path in inputs:
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed transverse-check input: {path}")
    with np.load(history_path) as saved:
        Q, lifting, cap = (saved[k] for k in ("coordinates", "lifting", "cap_coordinates"))
    with np.load(refinement_path) as saved:
        state = saved["state"]
    embedding, degree, m = refined_current_coordinates(
        Q,
        options["closed_degree"],
        options["closed_longitude_degree"],
        cap,
        options["cap_longitude_degree"],
    )
    first = len(state) - embedding.shape[1]
    cf = (embedding @ state[first:])[:, None]
    transmission = np.r_[
        np.zeros(len(Q) - len(lifting)), lifting @ state[first : first + len(Q.T)]
    ][:, None]
    geometry = {}
    with np.load(geometry_path) as saved:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: saved[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=g["orders"],
                    coefficients=saved[f"{region}_inner"],
                )
            }
            geometry[region] = g
    inputs += [args.sources, Path(__file__), *Path("scripts/tools").glob("check_igrf_*.py")]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    field = igrf_snapshot()
    rows = []
    for region, angle, longitude in (("closed", 1.3, 2.4), ("cap", 0.15, 1.7)):
        step = 2e-4
        probes = angle + step * np.array([0, -2, -1, 1, 2])
        reference = None
        for order in [0, *args.orders]:
            mu = (roots_legendre(order)[0] + 1) / 2 if order else None
            a = (
                probes
                if not order
                else (
                    np.arcsin(mu)
                    if region == "cap"
                    else np.arcsin(mu * np.sqrt(INNER / (OUTER - (OUTER - INNER) * mu**2)))
                )
            )
            # These are physical meridians; only the interpolation
            # labels below use a longitude origin shifted to the probe.
            av, vv = np.meshgrid(
                a, [longitude, longitude + np.pi] if order else [longitude], indexing="ij"
            )
            labels = np.column_stack((av.ravel(), vv.ravel(), np.ones(av.size)))
            points, jac = tube_jacobian(geometry[region], labels)
            samples = dict(
                points=points.reshape(-1, 3),
                labels=np.repeat(labels, 2, axis=0),
                region=np.full(2 * len(labels), int(region == "cap")),
                leg=np.tile([0, 1], len(labels)),
            )
            values, gradients = [], []
            for amplitudes, p, k, weight in (
                (cf, degree, m, None),
                (transmission, 3, 12, lambda x, xv: footprint_transmission_factor(field, x, xv)),
            ):
                value, grad = lower_current_potential(
                    geometry,
                    samples,
                    amplitudes,
                    order=report["options"]["source_order"],
                    radial_degree=p,
                    longitude_degree=k,
                    source_weight=weight,
                )
                values.append(value)
                gradients.append(grad)
            values, gradients = np.concatenate(values, axis=-1), np.concatenate(gradients, axis=-1)
            derivative = np.einsum(
                "plc,plcf->plf", jac[:, 0], gradients.reshape(len(labels), 2, 3, 2)
            )
            if not order:
                reference = derivative
                continue
            dmu = np.cos(samples["labels"][:, 0])
            if region == "closed":
                dmu *= (
                    INNER
                    * np.sqrt(OUTER)
                    / (INNER + (OUTER - INNER) * np.sin(samples["labels"][:, 0]) ** 2) ** 1.5
                )
            slopes = derivative.reshape(-1, 2) / dmu[:, None]
            samples["labels"][:, 1] -= longitude
            checkpoint = args.output.with_suffix(f".{region}{order}.npz")
            if checkpoint.exists():
                parser.error("Refusing to overwrite transverse samples.")
            np.savez_compressed(
                checkpoint,
                **samples,
                potential=values,
                mu_derivative=slopes,
                reference_angle=probes,
                reference_derivative=reference,
                physical_longitude=longitude,
            )
            provenance[str(checkpoint)] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            for leg in (0, 1):
                target = np.column_stack((probes, np.zeros(5), np.ones(5)))
                _, derivatives = evaluate_lower_source_interpolant(
                    values,
                    samples,
                    target,
                    np.full(5, int(region == "cap")),
                    np.full(5, leg),
                    derivatives=True,
                    mu_derivatives=slopes,
                )
                ref = reference[:, leg]
                curvature = np.array([1, -8, 8, -1]) @ derivatives[1:, 0] / (12 * step)
                true_curvature = np.array([1, -8, 8, -1]) @ ref[1:] / (12 * step)
                row = dict(
                    region=region,
                    leg=leg,
                    order=order,
                    angle=angle,
                    longitude=longitude,
                    fields=["current", "transmission"],
                    relative_first_derivative_error=(
                        (derivatives[0, 0] - ref[0]) / ref[0]
                    ).tolist(),
                    relative_second_derivative_error=(
                        (curvature - true_curvature) / true_curvature
                    ).tolist(),
                    reference_second_derivative=true_curvature.tolist(),
                )
                rows.append(row)
                print("Transverse source", row, flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                checks=rows,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
