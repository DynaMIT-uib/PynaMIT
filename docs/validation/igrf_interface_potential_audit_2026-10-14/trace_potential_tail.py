"""Bound omitted lower free-potential energy without a higher SH cutoff.

For chi=psi_gap(a)-psi_ball(a), with zero upper scalar trace, the
gap-plus-ball energy is integral chi T chi. T has positive eigenvalues
l(l+1)/(a(2l+1)) * [1+l/(l+1)*(a/R)^(2l+1)]. Parseval bounds its tail
using the scalar variance and surface-gradient norm above the cutoff.
These are bounds on ONE component, not the complete field including
FAC/potential cross terms. No trajectory, trial space or load changes.
Quadrature convergence and low-harmonic projection errors are reported
separately; finite quadrature estimates are not certified exact bounds.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe import SHBasis
from scipy.linalg import eigh
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import scalar_jump_energy, sheet_potential_energy
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays


def potential_tail_bounds(scalar_squared_norm, gradient_squared_norm, degree, inner, outer):
    """Bounds for the l>degree energy of a zero-upper-trace potential.

    Norms use physical surface area; the scalar has no constant gauge.
    They must exclude retained harmonics. The lower bound drops a
    positive reflected-field term. The upper bound takes the smaller
    of the cutoff/gradient bound and the Cauchy--Schwarz bound
    sqrt(scalar_norm*gradient_norm)/2, with the reflected-field factor.
    The latter follows from l*(l+1)/(2*l+1) <= sqrt(l*(l+1))/2.
    No fitted spectral decay or replacement model energy enters.
    Negative norm estimates mean unresolved quadrature, not zero energy.
    """
    if np.any(np.asarray(scalar_squared_norm) < 0) or np.any(
        np.asarray(gradient_squared_norm) < 0
    ):
        raise ValueError("Negative tail norm estimate; refine the norm/projection quadrature.")
    ell = degree + 1
    lower = ell * (ell + 1) / (inner * (2 * ell + 1)) * scalar_squared_norm
    reflection = 1 + (inner / outer) ** (2 * ell + 1)
    gradient_bound = inner / (2 * ell + 1) * gradient_squared_norm
    combined_bound = np.sqrt(scalar_squared_norm * gradient_squared_norm) / 2
    return lower, reflection * np.minimum(gradient_bound, combined_bound)


def weakest_lower_direction(history, degrees):
    """Cancel native modes exactly, then inspect the regional energy.

    This constructs a diagnostic direction, never a new model mode.
    Diagonal scaling precedes the smallest-eigenvector calculation.
    No direction is dropped and no inverse of a tiny eigenvalue is used.
    """
    native = degrees <= int(history["trial_lower_potential_degree"])
    count = int(history["trial_upper_interface_start"])
    size = int(native.sum())
    regional = history["lower_jump"][:, size:count]
    ell = degrees[~native]
    metric = (
        INNER
        * 4
        * np.pi
        * ell
        * (ell + 1)
        / (2 * ell + 1) ** 2
        * (1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1))
    )
    H = regional[~native].T @ (metric[:, None] * regional[~native])
    scale = np.sqrt(np.diag(H))
    eigenvalue, vectors = eigh(H / scale[:, None] / scale[None, :], subset_by_index=(0, 0))
    amplitude = np.zeros(count)
    amplitude[size:] = vectors[:, 0] / scale
    # Native columns are diagonal apart from their documented ordering.
    ordering = np.r_[
        np.flatnonzero((degrees <= 12) & native), np.flatnonzero((degrees > 12) & native)
    ]
    amplitude[:size] = (
        -(regional @ amplitude[size:])[ordering] / history["lower_jump"][ordering, np.arange(size)]
    )
    return amplitude, float(eigenvalue[0])


def weakest_regional_direction(history, degrees, *, without_logarithms=False):
    """Inspect the raw regional space without adding native harmonics.

    Express this subspace in the saved coordinates, undoing their
    overlap subtraction. This is a diagnostic restriction, NOT a mode
    removal or a replacement trajectory. Comparing it with the full
    space separates regional regularity from native/regional overlap.
    """
    count = int(history["trial_upper_interface_start"])
    native = degrees <= int(history["trial_lower_potential_degree"])
    size = int(native.sum())
    coordinates = history["trial_lower_interface_coordinates"]
    raw = np.linalg.solve(coordinates, np.eye(len(coordinates)))
    embedding = np.zeros((count, len(raw)))
    embedding[size:] = raw
    ordering = np.r_[
        np.flatnonzero((degrees <= 12) & native), np.flatnonzero((degrees > 12) & native)
    ]
    native_degrees = degrees[native]
    raw_order = np.r_[np.flatnonzero(native_degrees <= 12), np.flatnonzero(native_degrees > 12)]
    factor = history["lower_jump"][ordering, np.arange(size)]
    embedding[:size] = history["trial_projection"][raw_order] / factor[:, None]
    if without_logarithms:
        width = 2 * int(history["trial_lower_interface_longitude_degree"]) + 1
        radial = (
            int(history["trial_lower_interface_intervals"])
            + int(history["trial_lower_interface_order"])
            - 4
        )
        first = 4 * radial * width + 2 * width
        first -= int(bool(history.get("trial_lower_interface_hermite_traces", False)))
        end = first + 4 * width * int(history["trial_lower_interface_logarithmic"])
        embedding = np.delete(embedding, np.arange(first, end), axis=1)
    coefficients = history["lower_jump"][:, :count] @ embedding
    metric = (
        INNER
        * 4
        * np.pi
        * degrees
        * (degrees + 1)
        / (2 * degrees + 1) ** 2
        * (1 + degrees / (degrees + 1) * (INNER / OUTER) ** (2 * degrees + 1))
    )
    H = coefficients.T @ (metric[:, None] * coefficients)
    scale = np.sqrt(np.diag(H))
    value, vectors = eigh(H / scale[:, None] / scale[None, :], subset_by_index=(0, 0))
    return embedding @ (vectors[:, 0] / scale), float(value[0])


def main():
    """Measure potential tails on a hash-checked saved trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument(
        "--trial-direction-only",
        action="store_true",
        help="Refine just the unresolved trial direction, omitting trajectory amplitudes.",
    )
    parser.add_argument(
        "--surface-energy",
        choices=("gradient", "scalar", "taylor"),
        help="Independently integrate the unresolved potential energy by its surface Green form; does not alter H or re-solve.",
    )
    parser.add_argument(
        "--shape-families",
        action="store_true",
        help="Split the weak direction into its original regional shape families; retain norm cross terms.",
    )
    parser.add_argument(
        "--regional-only",
        action="store_true",
        help="Inspect the raw regional subspace without independent native harmonics; diagnostic only.",
    )
    parser.add_argument(
        "--without-logarithms",
        action="store_true",
        help="Restrict the regional diagnostic to its polynomial shapes; NEVER changes a trajectory.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite potential-tail evidence.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    paths = [args.history, steady_path, geometry_path]
    paths += sorted(Path(__file__).parent.glob("*.py"))
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    # Trial-direction checks need no work, energy or state arrays.
    keys = {"energy_degree", "lower_jump", "times"}
    if not args.trial_direction_only:
        keys.update(("state", "rate", "H"))
    with np.load(args.history) as saved:
        h = {k: saved[k] for k in saved.files if k.startswith("trial_") or k in keys}
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    degree = int(h["energy_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    count = int(trial["upper_interface_start"])
    if args.regional_only and (not args.trial_direction_only or args.shape_families):
        parser.error("Use --regional-only with --trial-direction-only, without --shape-families.")
    if args.without_logarithms and not args.regional_only:
        parser.error("--without-logarithms is only a regional subspace diagnostic.")
    weak, eigenvalue = (
        weakest_regional_direction(h, ell, without_logarithms=args.without_logarithms)
        if args.regional_only
        else weakest_lower_direction(h, ell)
    )
    if args.trial_direction_only:
        amplitudes, names = (
            weak[:, None],
            [
                "weakest_raw_regional_direction"
                if args.regional_only
                else "weakest_lower_schur_direction"
            ],
        )
    else:
        amplitudes = np.column_stack((h["state"][:, :count].T, h["rate"][1:, :count].T, weak))
        names = [f"state_{t:g}" for t in h["times"]] + [f"rate_{t:g}" for t in h["times"][1:]]
        names += ["weakest_lower_schur_direction"]
    if args.shape_families:
        if not args.trial_direction_only:
            parser.error("Use --trial-direction-only with the shape-family control.")
        width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
        radial = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
        sizes = [
            4 * radial * width,
            2 * width - int(bool(trial.get("lower_interface_hermite_traces", False))),
            4 * width * int(trial["lower_interface_logarithmic"]),
            4 * width * int(trial["lower_interface_shared_footprints"]),
        ]
        mapping = trial["lower_interface_coordinates"]
        native = int(trial["lower_potential_degree"]) * (int(trial["lower_potential_degree"]) + 2)
        raw = mapping @ weak[native:]
        if sum(sizes) != len(raw):
            raise ValueError("Shape-family layout differs from the saved scalar trial.")
        raw_parts = np.zeros((len(raw), 4))
        start = 0
        for i, size in enumerate(sizes):
            raw_parts[start : start + size, i] = raw[start : start + size]
            start += size
        parts = np.zeros((count, 4))
        parts[native:] = np.linalg.solve(mapping, raw_parts)
        amplitudes = np.column_stack((weak, parts))
        names += ["regional_bubbles", "shared_equator", "logarithmic", "shared_footprints"]
    coefficients = h["lower_jump"][:, :count] @ amplitudes
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    multiplier = ell * (ell + 1) / (INNER * (2 * ell + 1))
    multiplier *= 1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1)
    retained_energy = np.sum((norm * multiplier)[:, None] * coefficients**2, axis=0)
    # Compare this component error with the full retained field norm,
    # but do not call it the total error: other omitted components
    # can reinforce or cancel it through their cross terms.
    if args.trial_direction_only:
        total_energy = np.array([])
    else:
        total_amplitudes = np.vstack((h["state"], h["rate"][1:]))
        total_energy = np.einsum("ti,ij,tj->t", total_amplitudes, h["H"], total_amplitudes)
    rows, norm_gram_records = [], []
    for order in args.orders:
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
        )
        # Retain contracted fields, not point-by-state basis arrays.
        scalar = np.empty((len(rule["points"]), len(names)))
        gradient_density = np.empty_like(scalar)
        tail_gradient = (
            np.empty((len(scalar), 3, len(names)))
            if args.surface_energy in ("gradient", "taylor") or args.shape_families
            else None
        )
        gradient_norm = np.zeros(len(names))
        moments = np.zeros_like(coefficients)
        harmonic_mean = np.zeros(len(ell))
        scalar_coefficients = lower_potential_coefficients(
            trial, h["trial_projection"], amplitudes
        )
        for start in range(0, len(scalar), 256):
            part = slice(start, start + 256)
            table = {k: v[part] for k, v in rule.items()}
            value, gradient = lower_potential_traces(
                trial, geometry, table, h["trial_projection"], coefficients=scalar_coefficients
            )
            _, _, Y, G = spherical_arrays(table["points"], basis)
            residual = value - Y @ coefficients
            gradient -= G @ coefficients / INNER
            if tail_gradient is not None:
                tail_gradient[part] = gradient
            scalar[part] = residual
            gradient_density[part] = np.sum(gradient**2, axis=1)
            w = table["weights"]
            moments += Y.T @ (w[:, None] * residual)
            harmonic_mean += w @ Y
            gradient_norm += np.einsum("pct,pct,p->t", gradient, gradient, w, optimize=True)
        weights = rule["weights"]
        mean = weights @ scalar / weights.sum()
        scalar -= mean
        low = (moments - harmonic_mean[:, None] * mean) / norm[:, None]
        scalar_norm = weights @ (scalar**2)
        low_scalar = np.sum(norm[:, None] * low**2, axis=0)
        low_gradient = np.sum((norm * ell * (ell + 1) / INNER**2)[:, None] * low**2, axis=0)
        low_energy = np.sum((norm * multiplier)[:, None] * low**2, axis=0)
        lower, upper = potential_tail_bounds(
            scalar_norm - low_scalar, gradient_norm - low_gradient, degree, INNER, OUTER
        )
        norm_grams = None
        if args.shape_families:
            norm_grams = dict(
                scalar=(
                    scalar.T @ (weights[:, None] * scalar) - low.T @ (norm[:, None] * low)
                ).tolist(),
                gradient=(
                    np.einsum(
                        "pci,pcj,p->ij", tail_gradient, tail_gradient, weights, optimize=True
                    )
                    - low.T @ ((norm * ell * (ell + 1) / INNER**2)[:, None] * low)
                ).tolist(),
            )
            norm_gram_records.append(dict(order=order, names=names, **norm_grams))
        direct = None
        if args.surface_energy is not None:
            print("Integrating surface Green energy", order, len(scalar), flush=True)
            form = (
                sheet_potential_energy(rule["points"], weights, tail_gradient)
                if args.surface_energy == "gradient"
                else scalar_jump_energy(rule["points"], weights, scalar, gradient=tail_gradient)
            )
            direct = np.diag(form).copy()
            # Remove the independently measured low-harmonic error.
            # Above degree L, the reflected-field energy is positive
            # and bounded by (a/R)^(2L+3) times the free-space energy.
            free_multiplier = ell * (ell + 1) / (INNER * (2 * ell + 1))
            direct -= np.sum((norm * free_multiplier)[:, None] * low**2, axis=0)
        for i, name in enumerate(names):
            row = dict(
                quantity=name,
                order=order,
                retained_energy=float(retained_energy[i]),
                tail_energy_lower_estimate=float(lower[i]),
                tail_energy_upper_estimate=float(upper[i]),
                tail_to_retained_lower=float(lower[i] / retained_energy[i]),
                tail_to_retained_upper=float(upper[i] / retained_energy[i]),
                retained_projection_error_energy_ratio=float(low_energy[i] / retained_energy[i]),
                removed_residual_constant=float(mean[i]),
                residual_scalar_rms=float(np.sqrt(scalar_norm[i] / weights.sum())),
            )
            # Localize the measured residual norms, not magnetic energy
            # (which is nonlocal). Low-mode leakage is reported above;
            # it is not silently subtracted from individual regions.
            localization = []
            angle = rule["labels"][:, 0]
            for region in (0, 1):
                coordinate = np.sin(angle)
                if region == 0:
                    coordinate *= np.sqrt(OUTER / (INNER + (OUTER - INNER) * coordinate**2))
                for leg in (0, 1):
                    for interval in range(4):
                        selected = (
                            (rule["region"] == region)
                            & (rule["leg"] == leg)
                            & (coordinate >= interval / 4)
                            & (coordinate < (interval + 1) / 4)
                        )
                        localization.append(
                            dict(
                                region="cap" if region else "closed",
                                leg=leg,
                                coordinate_interval=[interval / 4, (interval + 1) / 4],
                                scalar_variance_fraction=float(
                                    weights[selected] @ scalar[selected, i] ** 2 / scalar_norm[i]
                                ),
                                gradient_norm_fraction=float(
                                    weights[selected]
                                    @ gradient_density[selected, i]
                                    / gradient_norm[i]
                                ),
                            )
                        )
            row["residual_norm_localization"] = localization
            if i < len(total_energy):
                row.update(
                    total_retained_squared_field_norm=float(total_energy[i]),
                    component_error_to_total_norm_lower=float(np.sqrt(lower[i] / total_energy[i])),
                    component_error_to_total_norm_upper=float(np.sqrt(upper[i] / total_energy[i])),
                )
            if direct is not None:
                row.update(
                    surface_tail_energy_estimate=float(direct[i]),
                    surface_tail_to_retained=float(direct[i] / retained_energy[i]),
                    surface_reflection_relative_bound=float((INNER / OUTER) ** (2 * degree + 3)),
                    surface_estimate_within_norm_bounds=bool(lower[i] <= direct[i] <= upper[i]),
                )
            rows.append(row)
            print({k: v for k, v in row.items() if k != "residual_norm_localization"}, flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                direction_sha256=hashlib.sha256(weak.tobytes()).hexdigest(),
                degree=degree,
                times=h["times"].tolist() if "times" in h else [],
                weak_scaled_eigenvalue=eigenvalue,
                rows=rows,
                residual_norm_grams=norm_gram_records,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
