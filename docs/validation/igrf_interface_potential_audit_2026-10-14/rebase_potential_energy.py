"""Reassemble energy after changing only the lower scalar trial.

Keep the hash-verified current reconstruction, upper traces, lower
lifting and current self-energy. Reintegrate the new lower gradients
and rebuild ALL their energy cross terms by Green's identity. This
avoids repeating unchanged volume integrals. No boundary equation,
current coordinate, energy floor or solver cutoff is introduced.

This is a finite-cutoff assembly control. Evolution is explicit opt-in
and still needs independent boundary, current and energy validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import regional_traces
from experiments.igrf.spectral_energy import magnetic_energy
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import chart_quadrature, energy_check, spherical_arrays


def main():
    """Change the lower potential, retaining the same physical FACs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--order", type=int, default=32)
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--evolve", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite an energy assembly.")
    prior = json.loads(args.history.with_suffix(".json").read_text())
    steady = json.loads(args.steady.read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != prior["sha256"]:
        parser.error("Changed reference history.")
    if (
        hashlib.sha256(args.steady.with_suffix(".npz").read_bytes()).hexdigest()
        != steady["sha256"]
    ):
        parser.error("Changed steady trial.")
    previous_steady_path = Path(prior["options"]["steady"])
    if (
        hashlib.sha256(previous_steady_path.read_bytes()).hexdigest()
        != prior["provenance"][str(previous_steady_path)]
    ):
        parser.error("Changed original steady trial.")
    previous_steady = json.loads(previous_steady_path.read_text())
    for key in ("closed_degree", "closed_longitude_degree", "cap_degree", "cap_longitude_degree"):
        if previous_steady["options"][key] != steady["options"][key]:
            parser.error(f"Changed physical current space: {key}")
    geometry_path = Path(steady["options"]["geometry"])
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if any(digest != r["provenance"][str(geometry_path)] for r in (prior, steady)):
        parser.error("Potential and current trials use different geometry.")
    old, new = (dict(np.load(p)) for p in (args.history, args.steady.with_suffix(".npz")))
    for key in ("coordinates", "lifting", "cap_coordinates"):
        np.testing.assert_array_equal(old[key], new[key], err_msg=f"Changed current trial: {key}")
    for key in (
        k for k in old if k.startswith("trial_upper_") and k != "trial_upper_interface_start"
    ):
        np.testing.assert_array_equal(old[key], new[key], err_msg=f"Changed upper trial: {key}")
    old_lc, lc = (int(d["trial_upper_interface_start"]) for d in (old, new))
    np.testing.assert_array_equal(old["D"][old_lc:, old_lc:], new["D"][lc:, lc:])
    np.testing.assert_array_equal(old["f"][old_lc:], new["f"][lc:])
    h = {k.removeprefix("trial_"): v for k, v in new.items() if k.startswith("trial_")}
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    basis = SHBasis(int(old["energy_degree"]), int(old["energy_degree"]), legendre_method="scipy")
    ell = np.asarray(basis.n)
    native = np.flatnonzero(ell <= int(h["lower_potential_degree"]))
    ordered = np.r_[native[ell[native] <= 12], native[ell[native] > 12]]
    chi = np.zeros((len(ell), len(new["D"])))
    U = np.zeros_like(chi)
    chi[:, lc:], U[:, lc:] = old["lower_jump"][:, old_lc:], old["upper_trace"][:, old_lc:]
    chi[ordered, np.arange(len(native))] = (
        -INNER * (2 * ell[ordered] + 1) / (ell[ordered] * (ell[ordered] + 1))
    )
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    moments = np.zeros((len(ell), lc - len(native)))
    print("Projecting lower scalar gradients", len(rule["points"]), "points", flush=True)
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        _, raw = regional_traces(
            table,
            geometry,
            int(h["lower_interface_order"]),
            logarithmic=bool(h["lower_interface_logarithmic"]),
            shared_footprints=bool(h["lower_interface_shared_footprints"]),
            radial_intervals=int(h["lower_interface_intervals"]),
            longitude_degree=int(h["lower_interface_longitude_degree"]),
            hermite_traces=bool(h.get("lower_interface_hermite_traces", False)),
        )
        G = spherical_arrays(table["points"], basis)[3] / INNER
        # Subtract overlap on the SAME rule before normalizing tiny
        # physical differences. Analytic orthogonality on an inexact
        # rule otherwise amplifies quadrature leakage by the raw-basis
        # condition number. No retained coefficient is set to zero.
        raw -= G[..., native] @ h["projection"]
        moments += np.einsum("pci,pcj,p->ij", G, raw, table["weights"], optimize=True)
    moments /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
    chi[:, len(native) : lc] = moments @ h["lower_interface_coordinates"]
    H = magnetic_energy(ell, chi, U, old["current_normal"], old["current_energy"])
    resolution = energy_resolution(H)
    print("Reassembled complete energy", resolution, flush=True)
    saved = dict(
        new,
        H=H,
        lower_jump=chi,
        upper_trace=U,
        current_normal=old["current_normal"],
        current_energy=old["current_energy"],
        energy_degree=old["energy_degree"],
    )
    checks = None
    if args.evolve:
        if not resolution["numerically_resolved"]:
            raise ArithmeticError("Energy does not distinguish every retained coordinate.")
        rhs = np.linalg.solve(H, -np.column_stack((new["D"], new["f"])))
        state, rate = trajectory(dict(H=H, A=rhs[:, :-1], forcing=rhs[:, -1]), old["times"])
        saved.update(state=state, rate=rate, times=old["times"])
        checks = energy_check(saved, state, rate, old["times"])
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        args.steady,
        args.steady.with_suffix(".npz"),
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    result = dict(
        prior,
        scope=__doc__,
        full_model_accepted=False,
        energy_resolution=resolution,
        algebraic_energy=checks,
        dynamic_validation=False,
        evolved=args.evolve,
        previous_history=str(args.history),
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        provenance=dict(
            prior["provenance"],
            **{str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        ),
        potential_assembly_options={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
    )
    result["options"] = dict(
        prior["options"],
        steady=str(args.steady),
        lower_traces=None,
        projection_order=args.order,
        projection_longitudes=args.longitudes,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved potential-energy control", args.output, flush=True)


if __name__ == "__main__":
    main()
