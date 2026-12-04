"""Integrate complete magnetic-energy bands without adding state modes.

Each band uses the unchanged transported FACs, separating sheets,
transmission potentials and free boundary traces. Include all cross
terms and the lower ball. Independent harmonic bands are orthogonal;
their energy matrices add exactly. Narrow bands bound working memory.
This is integration refinement, not smoothing or a diagonal penalty.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import regional_traces
from experiments.igrf.spectral_energy import magnetic_energy, refined_current_coordinates
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import (
    potential_source_moments,
    prepare_energy_currents,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Prepare one complete band for an unchanged physical trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degrees", nargs=2, type=int, required=True)
    parser.add_argument("--radial-order", type=int, default=32)
    parser.add_argument("--source-order", type=int, default=80)
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--projection-order", type=int, default=48)
    parser.add_argument("--upper-projection-order", type=int, default=80)
    parser.add_argument("--energy-order", type=int, default=64)
    parser.add_argument("--green-order", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_path = args.output.with_suffix(".sources.npz")
    matrix_path = args.output.with_suffix(".npz")
    if any(p.exists() for p in (args.output, source_path, matrix_path)):
        parser.error("Refusing to overwrite an energy-band calculation.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    steady_path = Path(report["options"]["steady"])
    options = json.loads(steady_path.read_text())["options"]
    geometry_path = Path(options["geometry"])
    paths = [
        args.history,
        steady_path,
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for p in (steady_path, geometry_path):
        if provenance[str(p)] != report["provenance"][str(p)]:
            parser.error(f"Changed trial input: {p}")
    h = dict(np.load(args.history))
    if str(h.get("lower_lifting_interpolation", "")).startswith("conforming-"):
        parser.error(
            "This band driver projects the original analytic lifting, not the saved conforming "
            "scalar. It cannot extend this trajectory's energy consistently."
        )
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if not int(h["energy_degree"]) < args.degrees[0] <= args.degrees[1]:
        parser.error("Choose a disjoint band above the saved integration cutoff.")
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    S, p, m = refined_current_coordinates(
        h["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        h["cap_coordinates"],
        options["cap_longitude_degree"],
    )
    basis = SHBasis(
        args.degrees[1], args.degrees[1], min_degree=args.degrees[0], legendre_method="scipy"
    )
    currents = prepare_energy_currents(
        geometry,
        basis,
        S,
        radial_order=args.radial_order,
        radial_degree=p,
        longitude_degree=m,
        order=args.source_order,
        longitudes=args.longitudes,
    )
    np.savez_compressed(
        source_path,
        coefficients=currents["coefficients"],
        coordinates=S,
        degree=args.degrees[1],
        min_degree=args.degrees[0],
    )
    print("Saved current band", source_path, flush=True)
    lower_moments, upper_moments = potential_source_moments(
        igrf_snapshot(),
        geometry,
        basis,
        radial_degree=3,
        longitude_degree=12,
        order=args.source_order,
        longitudes=args.longitudes,
    )
    ell = np.asarray(basis.n)
    lc = int(trial["upper_interface_start"])
    uc = len(trial["upper_potential_coordinates"])
    first = lc + uc
    native = SHBasis(
        int(trial["lower_potential_degree"]), int(trial["lower_potential_degree"])
    ).coefficient_count
    chi, U = np.zeros((len(ell), len(h["H"]))), np.zeros((len(ell), len(h["H"])))
    for lower in (True, False):
        rule = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=args.projection_order if lower else args.upper_projection_order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]) if lower else None,
        )
        projected = None
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            G = spherical_arrays(table["points"], basis)[3] / (INNER if lower else OUTER)
            if lower:
                _, gradient = regional_traces(
                    table,
                    geometry,
                    int(trial["lower_interface_order"]),
                    logarithmic=bool(trial["lower_interface_logarithmic"]),
                    shared_footprints=bool(trial["lower_interface_shared_footprints"]),
                    radial_intervals=int(trial["lower_interface_intervals"]),
                    longitude_degree=int(trial["lower_interface_longitude_degree"]),
                    hermite_traces=bool(trial.get("lower_interface_hermite_traces", False)),
                )
            else:
                _, J = tube_jacobian(geometry["cap"], table["labels"])
                _, gradient = enriched_potential_traces(
                    table["points"],
                    table["labels"],
                    table["leg"],
                    J[np.arange(len(J)), :, table["leg"]],
                    SHBasis(16, 16, legendre_method="scipy"),
                    interface_order=int(trial["upper_interface_radial_degree"]),
                    longitude_degree=12,
                )
            term = np.einsum("pci,pcj,p->ij", G, gradient, table["weights"], optimize=True)
            projected = term if projected is None else projected + term
        projected /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
        # Native harmonics and their overlap subtraction have exactly
        # zero coefficients in this higher band. Apply the regional
        # coordinate map AFTER integration, not at every source node.
        if lower:
            chi[:, native:lc] = projected @ trial["lower_interface_coordinates"]
        else:
            U[:, lc:first] = projected @ trial["upper_potential_coordinates"]
        print("Projected band", "lower" if lower else "upper", flush=True)
    factor = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    Q = h["coordinates"]
    chi[:, first : first + Q.shape[1]] = factor[:, None] * (lower_moments @ h["lifting"])
    U[:, first : first + Q.shape[1]] = (
        2 * factor[:, None] * (upper_moments @ (Q[-50:-25] - Q[-25:]))
    )
    traces = magnetic_field_coefficients(
        currents, [INNER, OUTER], quadrature_order=args.green_order
    )
    U[:, first:] -= OUTER * traces[1, 1]
    norm = 4 * np.pi / (2 * ell + 1)
    J = traces[0, 0].T @ ((INNER**3 * norm / ell)[:, None] * traces[0, 0])
    z, w = roots_legendre(args.energy_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for i, (r, weight) in enumerate(
        zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True)
    ):
        b = magnetic_field_coefficients(currents, [r], quadrature_order=args.green_order)[0]
        metric = (
            weight * r**2 * norm * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
        )
        J += np.einsum("cki,ckj,ck->ij", b, b, metric, optimize=True)
        print("Energy band sphere", i + 1, "/", args.energy_order, flush=True)
    H = magnetic_energy(ell, chi, U, traces[:, 0], J)
    np.savez_compressed(
        matrix_path,
        H=H,
        lower_jump=chi,
        upper_trace=U,
        current_energy=J,
        current_normal=traces[:, 0],
        degree=args.degrees[1],
        min_degree=args.degrees[0],
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                sha256=hashlib.sha256(matrix_path.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved complete band", args.output, flush=True)


if __name__ == "__main__":
    main()
