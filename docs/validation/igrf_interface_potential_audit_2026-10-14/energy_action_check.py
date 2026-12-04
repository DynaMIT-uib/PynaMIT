"""Test the unresolved energy direction against the actual ODE rates.

A large energy error for one trial vector need not be active in a
trajectory. Reuse its independently integrated normal field, by Green
reciprocity, to measure the lower-free-potential mass action on the
saved states and rates. This changes neither the trajectory nor H.

Only the free-lower-potential pairing is replaced in this diagnostic.
Current-tied lifting, upper potentials and all FAC terms retain the
saved assembly: this isolates one error source, not a complete energy
certificate. Source and observation quadrature errors remain visible
by comparing the supplied independent observation reports.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from trace_potential_tail import weakest_lower_direction


def scalar_normal_pairing(values, normal, weights):
    """Green pairing -integral chi*Br, with scalar gauges removed.

    values has axes (point, field); normal is one independent magnetic
    normal trace. Center the scalars before summation, not the magnetic
    trace. The latter's flux error remains a separately measured error.
    """
    centered = values - values[:1]
    centered -= (weights @ centered / weights.sum())[None]
    return -(weights * normal) @ centered


def main():
    """Compare the same saved rates on independent observation rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--observations", type=Path, nargs="+", required=True)
    parser.add_argument("--projection-orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--projection-longitudes", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an energy-action check.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    steady = Path(report["options"]["steady"])
    geometry_path = Path(json.loads(steady.read_text())["options"]["geometry"])
    for path in (steady, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    with np.load(args.history) as saved:
        h = {
            key: saved[key]
            for key in saved.files
            if key.startswith("trial_")
            or key in ("energy_degree", "lower_jump", "state", "rate", "times", "H", "D", "f")
        }
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    ell = np.asarray(basis.n)
    weak, _ = weakest_lower_direction(h, ell)
    direction_digest = hashlib.sha256(weak.tobytes()).hexdigest()
    count, nt = len(weak), len(h["times"])
    amplitudes = np.column_stack((h["state"][:, :count].T, h["rate"][:, :count].T))
    coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    moments = h["lower_jump"][:, :count]
    weak_moments, field_moments = moments @ weak, moments @ amplitudes
    metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    retained = (metric * weak_moments) @ field_moments
    assembled_action = (weak @ h["H"][:count]) @ h["rate"].T
    boundary_action = (weak @ h["D"][:count]) @ h["state"].T + weak @ h["f"][:count]
    del h["H"], h["D"]
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    # Exact splitting for ANY known harmonic polynomial p:
    # H(w,s) = -integral (s-p)*Br(w) - integral w*Br(p).
    # Only the small remainder needs the expensive singular action.
    # The smooth second integral uses an independent fine rule.
    # Do not assume that saved moments are the exact projection of s.
    weak_coefficients = lower_potential_coefficients(trial, trial["projection"], weak[:, None])
    smooth = []
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    for order in args.projection_orders:
        rule = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=args.projection_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
        )
        moment, harmonic_mean = np.zeros(len(ell)), np.zeros(len(ell))
        scalar_integral, origin = 0.0, None
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            value = lower_potential_traces(
                trial,
                geometry,
                table,
                trial["projection"],
                coefficients=weak_coefficients,
                include_gradient=False,
            )[0][:, 0]
            if origin is None:
                origin = value[0]
            value -= origin
            Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
            moment += Y.T @ (table["weights"] * value)
            harmonic_mean += table["weights"] @ Y
            scalar_integral += table["weights"] @ value
        moment -= harmonic_mean * scalar_integral / rule["weights"].sum()
        smooth.append(
            dict(
                order=order,
                longitudes=args.projection_longitudes,
                pairing=((metric * moment / norm) @ field_moments).tolist(),
            )
        )
        print("Integrated smooth harmonic pairing", smooth[-1], flush=True)
    paths = [args.history, args.history.with_suffix(".json"), steady, geometry_path]
    rows = []
    for path in args.observations:
        observations = json.loads(path.read_text())
        if (
            observations["history_sha256"] != digest
            or observations["direction_sha256"] != direction_digest
        ):
            parser.error(f"Observation fields belong to a different history or direction: {path}")
        paths.append(path)
        for integral in observations["observation_integrals"]:
            if not integral["complete"]:
                parser.error(f"Incomplete observation rule: {path}")
            sample_path = Path(integral["samples"])
            if hashlib.sha256(sample_path.read_bytes()).hexdigest() != integral["samples_sha256"]:
                parser.error(f"Changed observation fields: {sample_path}")
            paths.append(sample_path)
            with np.load(sample_path) as saved:
                samples = dict(saved)
            values = np.empty((len(samples["points"]), amplitudes.shape[1]))
            remainder = np.empty_like(values)
            for start in range(0, len(values), 256):
                table = {
                    key: samples[key][start : start + 256]
                    for key in ("points", "labels", "region", "leg")
                }
                values[start : start + 256] = lower_potential_traces(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    coefficients=coefficients,
                    include_gradient=False,
                )[0]
                Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
                remainder[start : start + 256] = values[start : start + 256] - Y @ field_moments
            pairing = scalar_normal_pairing(values, samples["normal"], samples["weights"])
            tail_pairing = scalar_normal_pairing(remainder, samples["normal"], samples["weights"])
            correction = pairing[nt:] - retained[nt:]
            row = dict(
                observations=str(path),
                source_order=integral["source_order"],
                observation_order=integral["observation_order"],
                observation_longitudes=integral["observation_longitudes"],
                integrated_free_state_pairing=pairing[:nt].tolist(),
                integrated_free_rate_pairing=pairing[nt:].tolist(),
                free_rate_action_change=correction.tolist(),
                original_equation_residual=(assembled_action + boundary_action).tolist(),
                equation_residual_with_only_this_pairing_replaced=(
                    assembled_action + boundary_action + correction
                ).tolist(),
                normal_flux=float(samples["weights"] @ samples["normal"]),
                harmonic_subtracted_checks=[
                    dict(
                        projection_order=s["order"],
                        projection_longitudes=s["longitudes"],
                        integrated_free_rate_pairing=(
                            tail_pairing[nt:] + np.asarray(s["pairing"])[nt:]
                        ).tolist(),
                        free_rate_action_change=(
                            tail_pairing[nt:] + np.asarray(s["pairing"])[nt:] - retained[nt:]
                        ).tolist(),
                    )
                    for s in smooth
                ],
            )
            rows.append(row)
            print(row, flush=True)
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path(__file__).with_name("trace_potential_tail.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                direction_sha256=direction_digest,
                times=h["times"].tolist(),
                retained_free_state_pairing=retained[:nt].tolist(),
                retained_free_rate_pairing=retained[nt:].tolist(),
                assembled_full_mass_action=assembled_action.tolist(),
                assembled_boundary_action=boundary_action.tolist(),
                smooth_pairings=smooth,
                results=rows,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
