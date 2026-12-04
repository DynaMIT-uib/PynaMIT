"""Resolve the singular source integral of the actual lower potential.

Probe the positive scalar-difference energy density with source-centred
Duffy panels, split at every regional spline knot. Unlike a product
rule, no coincident pair is omitted. This is a quadrature diagnostic,
not a replacement energy matrix, trajectory or full-model acceptance.
An optional outer quadrature integrates the density over the whole
lower sphere. This measures free-space energy, not yet the reflected
finite-gap energy or a complete potential/current matrix. The selected
direction is the unresolved one from trace_potential_tail.py; neither
it nor any physical mode is removed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_field import endpoint_rule
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    scalar_jump_energy_density,
    scalar_jump_normal_field,
    spherical_sheet_normal_field,
)
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian
from trace_potential_tail import weakest_lower_direction


def harmonic_energy_tail_bound(coefficients, degrees, scalar_gram, gradient_gram, *, radius):
    """Bound omitted Green energy from independent H1 norms.

    Coefficients use Schmidt harmonics through L, excluding the gauge.
    scalar_gram is the mean-free physical surface L2 Gram; gradient_gram
    integrates physical tangential gradients. Both must describe the
    SAME complete fields, not their harmonic truncation.

    The Green multiplier is l(l+1)/(a*(2*l+1)). Parseval therefore gives
    F_tail <= a*G_tail/(2*L+3) and F_tail <= sqrt(S_tail*G_tail)/2.
    The omitted cross pairing is bounded by sqrt(F_tail_i*F_tail_j).
    Return the partial Gram, diagonal upper bounds, and unresolved L2/H1
    Grams. These are analytical bounds only to the accuracy of the input
    moments: quadrature convergence must be assessed independently.
    Never clip negative Parseval remainders into apparent agreement.
    """
    ell = np.asarray(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    partial = coefficients.T @ (
        (radius * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * coefficients
    )
    scalar_tail = scalar_gram - coefficients.T @ ((radius**2 * norm)[:, None] * coefficients)
    gradient_tail = gradient_gram - coefficients.T @ (
        (norm * ell * (ell + 1))[:, None] * coefficients
    )
    scalar, gradient = np.diag(scalar_tail), np.diag(gradient_tail)
    if np.any(scalar < 0) or np.any(gradient < 0):
        raise ValueError("Negative Parseval remainder: refine or correct the supplied moments.")
    upper = np.minimum(radius * gradient / (2 * np.max(ell) + 3), np.sqrt(scalar * gradient) / 2)
    return partial, upper, scalar_tail, gradient_tail


def source_potential_integrals(
    geometry,
    trial,
    projection,
    amplitudes,
    probes,
    *,
    order,
    energy_density=False,
    normal_form="scalar",
    longitude_order=None,
    scalar_lifting=None,
    radial_breakpoints=(),
):
    """Yield (chi, Br, optional energy density) at each observation.

    Normal B can use the scalar or gradient Green identity. Pairing
    -chi_i with Br_j after source integration gives the complete Gram
    matrix without a dense Gram product on every source panel. The
    optional positive density provides a separate quadrature check.

    The probe supplies a region, angle, longitude and leg. On each
    source panel the Duffy vertex is the nearest allowed chart point;
    the coincident panel therefore has its vertex exactly at the probe.
    Geometric grading follows the existing current-source quadrature.
    The potential itself is evaluated directly, not interpolated.

    Source panels depend on the chart labels, not the observation leg.
    Reuse their exact geometry, values and weights on the other leg.
    Endpoint-vertex panels also serve other angles at that longitude.
    Keep only those panels and the current angle's interior panels;
    no result outlives its field or quadrature inputs. Group probes by
    longitude, region and angle for useful reuse.

    Split the neighbouring chart near its footprint as well: its
    kernel is nearly singular even though no source coincides with
    the observation. Scalar and gradient identities agree in exact
    arithmetic. The gradient identity avoids subtracting nearly equal
    scalar values when a large gauge and a very small separation occur.

    scalar_lifting(table, include_gradient=...) supplies the tied scalar
    and its physical surface gradient, added to the free potential
    at BOTH observations and sources. Its columns must match amplitudes.
    Supply its interpolation joins in radial_breakpoints, in the same
    [0, 1] coordinate as the regional spline knots. The positive density
    contains every free/lifting cross term without harmonic splitting.
    """
    if normal_form not in ("scalar", "gradient"):
        raise ValueError("Choose the scalar or gradient normal-field identity.")
    coefficients = lower_potential_coefficients(trial, projection, amplitudes)
    breakpoints = np.asarray(radial_breakpoints, dtype=float)
    if (
        breakpoints.ndim != 1
        or not np.all(np.isfinite(breakpoints))
        or np.any((breakpoints < 0) | (breakpoints > 1))
    ):
        raise ValueError("Radial breakpoints must be a finite one-dimensional array in [0, 1].")
    knots = np.union1d(np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1), breakpoints)

    def evaluate(table, *, include_gradient):
        values, gradients = lower_potential_traces(
            trial,
            geometry,
            table,
            projection,
            coefficients=coefficients,
            include_gradient=include_gradient,
        )
        if scalar_lifting is not None:
            lifting, lifting_gradient = scalar_lifting(table, include_gradient=include_gradient)
            values += lifting
            if include_gradient:
                gradients += lifting_gradient
        return values, gradients

    mu = knots * np.sqrt(1 - INNER / OUTER)
    base_edges = dict(
        closed=np.arcsin(np.sqrt(INNER / (OUTER - INNER)) * mu / np.sqrt(1 - mu**2)),
        cap=np.arcsin(knots),
    )
    reusable = set()
    for source_region, edges in base_edges.items():
        edges[0], edges[-1] = 0, np.pi / 2
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            reusable.update((source_region, left, right, vertex) for vertex in (left, right))
    panels, previous_longitude, previous_section = {}, None, None
    for region, angle, longitude, leg in probes:
        if longitude != previous_longitude:
            panels.clear()
            previous_longitude = longitude
        elif (region, angle) != previous_section:
            # Original endpoint panels recur across angles. Graded
            # neighbour panels only recur on the opposite leg; do not
            # accumulate a growing cache of obsolete subdivisions.
            panels = {key: value for key, value in panels.items() if key in reusable}
        previous_section = region, angle
        labels = np.array([[angle, longitude, 1.0]])
        x, J = tube_jacobian(geometry[region], labels)
        observation_points = x[0]
        point = x[0, leg]
        table = dict(
            points=point[None],
            labels=labels,
            region=np.array([region == "cap"]),
            leg=np.array([leg]),
            surface_jacobian=J[:, :2, leg],
        )
        value, gradient = evaluate(table, include_gradient=True)
        value, gradient = value[0], gradient[0]
        normal = np.zeros(amplitudes.shape[1])
        density = np.zeros((amplitudes.shape[1], amplitudes.shape[1])) if energy_density else None
        for source_region in ("closed", "cap"):
            edges = base_edges[source_region]
            if source_region != region:
                # The neighbouring chart has no coincident source, but
                # its kernel becomes nearly singular at the footprint.
                # Split its normal-distance coordinate geometrically
                # from the actual observation/footprint separation.
                # This resolves the same integral; no source is shifted.
                footprint_angle = 0 if source_region == "cap" else np.pi / 2
                footprint = tube_jacobian(
                    geometry[source_region], np.array([[footprint_angle, longitude, 1.0]])
                )[0][0]
                # One rule resolves both legs and can be reused exactly.
                separation = (
                    np.min(np.linalg.norm(observation_points - footprint, axis=-1)) / INNER
                )
                span = (
                    2 * np.sin(edges[1] / 2) ** 2
                    if source_region == "cap"
                    else 2 * np.sin((np.pi / 2 - edges[-2]) / 2) ** 2
                )
                distances = []
                while 0 < separation < span:
                    distances.append(separation)
                    separation *= 2
                extra = (
                    2 * np.arcsin(np.sqrt(np.asarray(distances) / 2))
                    if source_region == "cap"
                    else np.pi / 2 - 2 * np.arcsin(np.sqrt(np.asarray(distances) / 2))
                )
                edges = np.unique(np.r_[edges, extra])
            split = (
                angle if source_region == region else (0 if source_region == "cap" else np.pi / 2)
            )
            for left, right in zip(edges[:-1], edges[1:], strict=True):
                vertex = np.clip(split, left, right)
                key = (source_region, left, right, vertex)
                if key in panels:
                    parts = panels[key]
                else:
                    parts = []
                    q, weights = endpoint_rule(
                        vertex,
                        longitude,
                        order=order,
                        normal_coordinate="cos" if source_region == "cap" else "sin",
                        angle_bounds=(left, right),
                        longitude_order=longitude_order,
                    )
                    labels = np.column_stack((q, np.ones(len(q))))
                    for start in range(0, len(q), 256):
                        part = slice(start, start + 256)
                        x, J = tube_jacobian(geometry[source_region], labels[part])
                        measure = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
                        for source_leg in (0, 1):
                            table = dict(
                                points=x[:, source_leg],
                                labels=labels[part],
                                region=np.full(len(x), source_region == "cap"),
                                leg=np.full(len(x), source_leg),
                                surface_jacobian=J[:, :2, source_leg],
                            )
                            values, gradients = evaluate(
                                table, include_gradient=normal_form == "gradient"
                            )
                            parts.append(
                                (
                                    table["points"],
                                    values,
                                    gradients,
                                    weights[part] * measure[:, source_leg],
                                )
                            )
                    panels[key] = parts
                for positions, values, gradients, weights in parts:
                    if normal_form == "scalar":
                        normal += scalar_jump_normal_field(
                            point, value, gradient, positions, values, weights
                        )
                    else:
                        normal += spherical_sheet_normal_field(
                            point, positions, gradients, gradient, weights
                        )
                    if energy_density:
                        density += scalar_jump_energy_density(
                            point, value, positions, values, weights
                        )
        yield value, normal, density


def observation_energy(samples):
    """Integrate saved source actions on one physical observation rule.

    Positive pair-difference density and -chi*Br give the same energy
    in the continuum. Their discrepancy is an independent quadrature
    check. Remove the scalar gauge BEFORE the pairing to avoid large
    cancelling totals; retain and report the magnetic flux defect.
    """
    weights = samples["weights"]
    scalar, normal = samples["scalar"], samples["normal"]
    area = float(weights.sum())
    # Center first so a large arbitrary gauge does not enter the sum.
    centered = scalar - scalar[0]
    mean_offset = float(weights @ centered / area)
    centered -= mean_offset
    mean_scalar = float(scalar[0] + mean_offset)
    flux = float(weights @ normal)
    energy = np.zeros((2, 2))
    np.add.at(energy, (samples["region"], samples["leg"]), weights * samples["density"])
    return dict(
        free_space_gram=float(energy.sum()),
        by_region_and_leg=energy.tolist(),
        normal_pairing_gram=float(-weights @ (centered * normal)),
        normal_pairing_gauge_correction=mean_scalar * flux,
        normal_field_flux=flux,
        mean_scalar=mean_scalar,
        observation_area=area,
    )


def main():
    """Check source quadrature on the unresolved saved potential."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--source-orders", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--normal-form", choices=("scalar", "gradient"), default="scalar")
    parser.add_argument(
        "--source-longitude-order",
        type=int,
        help="Independent longitude order on nonsingular source rectangles; defaults to source order.",
    )
    parser.add_argument(
        "--probe",
        nargs=4,
        action="append",
        metavar=("REGION", "ANGLE", "LONGITUDE", "LEG"),
        help="Optional source-convergence probes; angles are chart radians, not geographic latitude.",
    )
    parser.add_argument(
        "--observation-grid",
        type=int,
        nargs=2,
        metavar=("ORDER", "LONGITUDES"),
        help="Integrate the source-conforming density over the entire lower sphere; order is per spline interval.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.observation_grid is not None and min(args.observation_grid) < 1:
        parser.error("Observation integration needs a positive grid size.")
    if args.output.exists():
        parser.error("Refusing to overwrite a potential-energy check.")
    probes = [(r, a, 2.4, leg) for r, a in (("closed", 1.3), ("cap", 0.15)) for leg in (0, 1)]
    if args.probe:
        probes = []
        for region, angle, longitude, leg in args.probe:
            try:
                angle, longitude, leg = float(angle), float(longitude), int(leg)
            except ValueError:
                parser.error("A probe needs a region, two angles in radians and an integer leg.")
            if (
                region not in ("closed", "cap")
                or not 0 < angle < np.pi / 2
                or leg not in (0, 1)
                or not np.isfinite(longitude)
            ):
                parser.error("Use closed/cap, an interior angle, finite longitude, and leg 0/1.")
            probes.append((region, angle, longitude, leg))
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    steady_path = Path(report["options"]["steady"])
    geometry_path = Path(json.loads(steady_path.read_text())["options"]["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    paths = [args.history, steady_path, geometry_path]
    paths += sorted(Path(__file__).parent.glob("*.py"))
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    # The diagnostic needs traces, not the saved work/energy matrices.
    with np.load(args.history) as saved:
        trial = {k.removeprefix("trial_"): saved[k] for k in saved if k.startswith("trial_")}
        degree = int(saved["energy_degree"])
        h = {
            k: saved[k]
            for k in ("lower_jump", "trial_upper_interface_start", "trial_lower_potential_degree")
        }
    projection = trial["projection"]
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
    weak, eigenvalue = weakest_lower_direction(h, ell)
    del h
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        weak_scaled_eigenvalue=eigenvalue,
        direction_sha256=hashlib.sha256(weak.tobytes()).hexdigest(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        rows=[],
        observation_integrals=[],
    )
    for order in args.source_orders:
        integrals = source_potential_integrals(
            geometry,
            trial,
            projection,
            weak[:, None],
            probes,
            order=order,
            energy_density=True,
            normal_form=args.normal_form,
            longitude_order=args.source_longitude_order,
        )
        for (region, angle, longitude, leg), (value, normal, density) in zip(
            probes, integrals, strict=True
        ):
            row = dict(
                region=region,
                angle=angle,
                longitude=longitude,
                leg=leg,
                order=order,
                scalar=float(value[0]),
                density=float(density[0, 0]),
                normal_field=float(normal[0]),
            )
            result["rows"].append(row)
            print(row, flush=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.observation_grid is not None:
            samples_path = args.output.with_suffix(f".observations{order}.npz")
            if samples_path.exists():
                parser.error(f"Refusing to overwrite observation samples: {samples_path}")
            target_order, target_longitudes = args.observation_grid
            targets = chart_quadrature(
                geometry,
                "inner",
                order=target_order,
                longitudes=target_longitudes,
                coordinate="endpoint_mu",
                radial_intervals=int(trial["lower_interface_intervals"]),
            )
            ordering = np.lexsort(
                (
                    targets["leg"],
                    targets["labels"][:, 0],
                    targets["region"],
                    targets["labels"][:, 1],
                )
            )
            targets = {k: v[ordering] for k, v in targets.items()}
            observation_probes = [
                ("cap" if r else "closed", q[0], q[1], leg)
                for q, r, leg in zip(
                    targets["labels"], targets["region"], targets["leg"], strict=True
                )
            ]
            integrals = source_potential_integrals(
                geometry,
                trial,
                projection,
                weak[:, None],
                observation_probes,
                order=order,
                energy_density=True,
                normal_form=args.normal_form,
                longitude_order=args.source_longitude_order,
            )
            samples = np.empty((len(targets["points"]), 3))
            row = dict(
                source_order=order,
                observation_order=target_order,
                observation_longitudes=target_longitudes,
                observations=len(targets["points"]),
                completed_observations=0,
                complete=False,
            )
            result["observation_integrals"].append(row)
            for i, ((value, normal, density), sample) in enumerate(
                zip(integrals, samples, strict=True)
            ):
                sample[:] = value[0], normal[0], density[0, 0]
                row["completed_observations"] = i + 1
                if (i + 1) % 32 == 0:
                    print(
                        "Observation energy", order, i + 1, "/", len(targets["points"]), flush=True
                    )
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
            # Preserve the integrands for localization and independent
            # recombination, not just a total that requires a rerun.
            samples = dict(
                **targets, scalar=samples[:, 0], normal=samples[:, 1], density=samples[:, 2]
            )
            np.savez_compressed(samples_path, **samples)
            row.update(
                complete=True,
                samples=str(samples_path),
                samples_sha256=hashlib.sha256(samples_path.read_bytes()).hexdigest(),
                **observation_energy(samples),
            )
            print(row, flush=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
