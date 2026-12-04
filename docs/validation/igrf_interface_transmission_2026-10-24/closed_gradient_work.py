"""Check reconstructed current work against known mapped gradients.

Choose Phi common to conjugate feet, zero with zero derivative at the
closed-region endpoints, and zero on caps. Current continuity requires
sum_legs integral K.(-grad Phi) = 0. Separately, each leg's CF work
equals -integral Phi*j_r, and each DF contribution has zero work.

Evaluate the actual reconstructed currents, not the evolution matrix.
This isolates sheet Poisson inversion, free/tied potential traces and
their quadrature. It does not impose or verify Faraday on the solved E.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, sheet_current_potentials
from closed_hodge_check import fourier, splines
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial.legendre import legder, legval
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import read_steady


def closed_voltage(q, v, modes):
    """Dimensionless Phi and its (q,v) derivatives, common to both feet.

    q is the closed footpoint meridian, not radius. q^2(1-q^2)^2
    makes extension by zero C1 at both chart endpoints. No clipping or
    regularization enters. Legendre/Fourier modes probe several scales.
    """
    envelope = q**2 * (1 - q**2) ** 2
    derivative = 2 * q * (1 - q**2) * (1 - 3 * q**2)
    values, gradients = [], []
    for degree, order in modes:
        coefficients = np.eye(degree + 1)[degree]
        radial = legval(2 * q**2 - 1, coefficients)
        radial_q = 4 * q * legval(2 * q**2 - 1, legder(coefficients))
        phase = order * (v - 0.7)
        angular, angular_v = np.cos(phase), -order * np.sin(phase)
        values.append(envelope * radial * angular)
        gradients.append(
            np.stack(
                (
                    (derivative * radial + envelope * radial_q) * angular,
                    envelope * radial * angular_v,
                ),
                axis=-1,
            )
        )
    return np.stack(values, axis=-1), np.stack(gradients, axis=-1)


def gradient_work(h, geometry, rule, modes):
    """Resolve CF/DF work, including the source-mean contribution."""
    intervals, m, nv, order = rule
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    C, charge, rows, tables = sheet_current_potentials(
        h, geometry, h["steady"][:, None], *rule, qtest=np.zeros(len(h["steady"]) - first)
    )
    trial = {
        key.removeprefix("trial_"): value for key, value in h.items() if key.startswith("trial_")
    }
    free = lower_potential_coefficients(
        trial, trial["projection"], h["steady"][: int(trial["upper_interface_start"])]
    )
    v = 2 * np.pi * np.arange(nv) / nv
    V, Vv = fourier(v, m)
    basis = splines(intervals)
    work = np.zeros((2, 3, len(modes)))
    absolute = np.zeros_like(work)
    source = np.zeros((2, len(modes)))
    mean_work = np.zeros_like(source)
    mean = charge[1] / sum(W.sum() for *_, W, _ in rows)
    for (chart, q, dual, normal, weights, Q), table in zip(rows, tables, strict=True):
        if chart[0] != "closed":
            continue
        phi, covector = closed_voltage(q, v, modes)
        E = -np.einsum("pac,pak->pck", dual, covector)
        gradients = chart_gradients(C, chart, basis, q, dual, V, Vv)
        _, native = lower_potential_traces(
            trial, geometry, table, trial["projection"], coefficients=free, include_scalar=False
        )
        currents = np.stack(
            (gradients[..., 1], np.cross(normal, gradients[..., 2]), np.cross(normal, native)),
            axis=-1,
        )
        pairing = np.einsum("pcf,pck->pfk", currents, E)
        leg = chart[1]
        work[leg] += np.einsum("p,pfk->fk", weights, pairing)
        absolute[leg] += np.einsum("p,pfk->fk", weights, abs(pairing))
        source[leg] -= Q[:, 1] @ phi
        mean_work[leg] += mean * (weights @ phi)
    # Phi=1 here corresponds to one volt. J audit uses mu0=1 and x/L.
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    return dict(
        rule=list(rule),
        modes=[list(mode) for mode in modes],
        families=["CF", "tied_DF", "free_DF"],
        work_W=(unit * work).tolist(),
        absolute_pairing_W=(unit * absolute).tolist(),
        source_work_W=(unit * source).tolist(),
        source_mean_work_W=(unit * mean_work).tolist(),
        inversion_defect_W=(unit * (work[:, 0] - source - mean_work)).tolist(),
        mapped_work_W=(unit * work.sum(axis=(0, 1))).tolist(),
        total_radial_current_A=float(unit * charge[1]),
    )


def main():
    """Record mapped-gradient work on one unchanged magnetic state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--rules", nargs="+", required=True, help="intervals:Fourier:longitudes:Gauss"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report; preserve previous evidence.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if any(len(rule) != 4 or min(rule) < 2 or rule[2] <= 2 * rule[1] for rule in rules):
        parser.error("Supply four positive integration controls with nv > 2m.")
    h, geometry, parent = read_steady(args.steady)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (sheet_current_potentials, chart_gradients, splines, lower_potential_traces)
    ]
    provenance = {str(path): digest(path) for path in paths}
    modes = [(p, m) for p in (0, 8, 16) for m in (0, 12, 28)]
    started, rows = perf_counter(), []
    for rule in rules:
        row = gradient_work(h, geometry, rule, modes)
        rows.append(row)
        print(json.dumps(row), flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed gradient-work input: {path}")
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=parent["sha256"],
        rows=rows,
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
