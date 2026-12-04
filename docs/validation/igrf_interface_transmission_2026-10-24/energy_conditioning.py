"""Separate FAC coordinate conditioning from magnetic-energy accuracy.

High-order cap polynomials share a pole envelope. Independent raw
coefficient columns can therefore describe nearly cancelling fields.
Orthogonalize their known source functions, not a fitted magnetic
field or a truncated energy spectrum. Every physical mode remains.

On closed tubes use the polynomial alpha; on caps use t*alpha with
t=sqrt(1-R/u), removing its known grazing factor only in this numerical
coordinate norm. Include both sheet amplitudes. The physical alpha,
sheets, magnetic fields, boundary laws and integrals are unchanged.
This norm is NOT energy, dissipation, or a penalty in the model.
Logarithmic FAC coordinates remain separate and unchanged.

Compare energy refinements AFTER this invertible change. Report raw
reciprocity as well as symmetric quadratic-form changes; neither a
small entrywise error nor a positive spectrum establishes acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigh, eigvalsh, qr, solve_triangular
from scipy.special import eval_legendre, roots_legendre


def current_source_factor(coordinates, degree, longitude_degree):
    """Return R with source norm ||R*x||; y=R*x retains every FAC.

    Integrate each Fourier order analytically in longitude. Gauss
    integrates P_p(2t-1) P_q(2t-1) (1-t^2)^m exactly on a cap;
    P+M+1 nodes cover the maximum degree 2(P+M). Form QR from values
    directly, avoiding the squared condition number of a normal matrix.
    No pivot tolerance, rank truncation or selected energy mode enters.
    """
    width = 2 * longitude_degree + 1
    size = (degree + 1) * width
    if coordinates.shape[0] != 3 * size + 2 * width:
        raise ValueError("Current map must contain closed, two cap and two sheet families.")
    z, weights = roots_legendre(degree + longitude_degree + 1)
    t = (z + 1) / 2
    polynomials = eval_legendre(np.arange(degree + 1)[:, None], z).T
    samples = []
    for region in range(3):
        for k, m in enumerate(np.r_[0, np.repeat(np.arange(1, longitude_degree + 1), 2)]):
            measure = weights / 2 * (2 * np.pi if m == 0 else np.pi)
            if region:
                measure = measure * (1 - t**2) ** m
            rows = region * size + np.arange(degree + 1) * width + k
            samples.append((np.sqrt(measure)[:, None] * polynomials) @ coordinates[rows])
    sheet_norm = np.tile(np.r_[2 * np.pi, np.full(width - 1, np.pi)], 2)
    samples.append(np.sqrt(sheet_norm)[:, None] * coordinates[3 * size :])
    return qr(np.vstack(samples), mode="r")[0][: coordinates.shape[1]]


def change_current_coordinates(form, factor, start):
    """Congruence T.T @ form @ T, with T_current=inv(R).

    Transform both test and state axes, including every potential,
    logarithmic-current and Hall cross term. Solve with R rather than
    forming its inverse. The input form is retained unmodified.
    """
    current = slice(start, start + len(factor))
    result = form.copy()
    result[:, current] = solve_triangular(factor.T, result[:, current].T, lower=True).T
    result[current] = solve_triangular(factor.T, result[current], lower=True)
    return result


def energy_direction_metrics(form, differences):
    """Inspect every mixed direction, with no discarded eigenvalues.

    The symmetric part is the quadratic energy. The raw antisymmetric
    remainder is reported independently, never silently repaired.
    A Frobenius norm of its energy-scaled matrix bounds all bilinear
    quotients of these COMPUTED matrices, not the integration error.
    Refinement differences are observations, not rigorous error bounds.
    """
    if np.any(np.diag(form) <= 0):
        raise ArithmeticError("Cannot normalize nonpositive self energy.")
    scale = np.sqrt(np.diag(form))
    scaled = form / scale[:, None] / scale
    metric = (scaled + scaled.T) / 2
    spectrum = eigvalsh(metric)
    threshold = len(form) * np.finfo(form.dtype).eps * spectrum[-1]
    factor = cholesky(metric, lower=True)
    skew = (scaled - scaled.T) / 2
    skew = solve_triangular(factor, solve_triangular(factor, skew, lower=True).T, lower=True).T
    rows, directions = [], []
    for difference in differences:
        delta = difference / scale[:, None] / scale
        # Keep just the two extremal diagnostic fields, but retain EVERY
        # coordinate in each solve. No physical mode is discarded.
        extrema = [
            eigh((delta + delta.T) / 2, metric, subset_by_index=(i, i)) for i in (0, len(form) - 1)
        ]
        quotient = [float(value[0]) for value, vector in extrema]
        directions.append(np.column_stack([vector[:, 0] / scale for value, vector in extrema]))
        rows.append(dict(symmetric_energy_quotient_range=quotient))
    metrics = dict(
        scaled_symmetric_eigenvalue_range=[float(spectrum[0]), float(spectrum[-1])],
        roundoff_rank_threshold=float(threshold),
        unresolved_coordinates=int(np.count_nonzero(spectrum <= threshold)),
        raw_relative_reciprocity=float(np.linalg.norm(form - form.T) / np.linalg.norm(form)),
        energy_scaled_skew_frobenius_bound=float(np.linalg.norm(skew)),
        refinement_differences=rows,
    )
    return metrics, directions


def trajectory_energy_balance(H, D, f, state, rate, drive):
    """Distinguish magnetic energy balance from the raw weak ODE.

    H*xdot + D*x + f*a = 0 uses the supplied, unmodified form.
    The derivative of U=x.T*H*x/2 instead uses (H+H.T)/2.
    Report their difference explicitly: antisymmetric quadrature
    error cancels from U, but not from x.T*H*xdot. A small weak
    residual alone is therefore not an energy-accuracy certificate.
    D retains the physical Hall part; it is never symmetrized here.
    """
    magnetic_rate, magnetic_state = rate @ H.T, state @ H.T
    boundary, incoming = state @ D.T, np.asarray(drive)[:, None] * f
    paired_rate = np.einsum("ti,ti->t", state, magnetic_rate)
    change = (paired_rate + np.einsum("ti,ti->t", rate, magnetic_state)) / 2
    energy = np.einsum("ti,ti->t", state, magnetic_state) / 2
    loss = np.einsum("ti,ti->t", state, boundary)
    work = np.einsum("ti,ti->t", state, incoming)
    residual = magnetic_rate + boundary + incoming
    defect = change + loss + work
    power_scale = abs(change) + abs(loss) + abs(work)
    weak_scale = sum(np.linalg.norm(a, axis=1) for a in (magnetic_rate, boundary, incoming))
    return dict(
        energy=energy,
        energy_rate=change,
        boundary_loss=loss,
        drive_work=work,
        defect=defect,
        relative_defect=np.divide(
            abs(defect), power_scale, out=np.zeros_like(defect), where=power_scale != 0
        ),
        raw_weak_residual_norm=np.linalg.norm(residual, axis=1),
        relative_weak_residual=np.divide(
            np.linalg.norm(residual, axis=1),
            weak_scale,
            out=np.zeros_like(defect),
            where=weak_scale != 0,
        ),
        raw_weak_power=np.einsum("ti,ti->t", state, residual),
        antisymmetric_rate_contribution=paired_rate - change,
    )


def main():
    """Save the coordinate factor and its uncertainty report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; preserve earlier validation evidence.")
    provenance, reports = {}, {}
    for path in (args.reference, args.energy, *args.comparison):
        reports[path] = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reports[path]["sha256"]:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    parent = reports[args.reference]
    for path in (args.energy, *args.comparison):
        if (
            reports[path]["reference_sha256"] != parent["sha256"]
            or reports[path]["geometry_sha256"] != parent["provenance"][parent["geometry"]]
        ):
            parser.error("Energy comparisons must retain the identical trial and geometry.")
    with np.load(args.reference) as trial:
        start = (
            int(trial["trial_upper_interface_start"])
            + trial["trial_upper_potential_coordinates"].shape[-1]
        )
        factor = current_source_factor(
            trial["current_amplitudes"],
            int(trial["current_degree"]),
            int(trial["current_longitude_degree"]),
        )
    with np.load(args.energy) as saved:
        raw = saved["H"]
    conditioned = change_current_coordinates(raw, factor, start)
    differences = []
    for path in args.comparison:
        with np.load(path) as saved:
            differences.append(change_current_coordinates(raw - saved["H"], factor, start))
    print("Current coordinates transformed; checking all energy directions", flush=True)
    metrics, directions = energy_direction_metrics(conditioned, differences)
    # Export probes in the original physical coordinates. They can be
    # contracted BEFORE independent source integration, avoiding loss
    # through subtraction of large, already-rounded matrix entries.
    fields = {}
    for index, vectors in enumerate(directions):
        vectors[start : start + len(factor)] = solve_triangular(
            factor, vectors[start : start + len(factor)]
        )
        fields[f"comparison_{index}_directions"] = vectors
    np.savez_compressed(args.output, current_source_factor=factor, current_start=start, **fields)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        reference_sha256=parent["sha256"],
        energy=str(args.energy),
        comparisons=[str(p) for p in args.comparison],
        metrics=metrics,
        accuracy_note="All modes retained. Congruence of an already rounded form cannot restore lost digits; direct contracted integration remains an independent check. Near-dependent metrics also limit quotient accuracy.",
        sha256=digest,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
