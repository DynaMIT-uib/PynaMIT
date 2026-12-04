"""Use one lower free-potential space with exact solid-harmonic energy.

Replace the overlapping native/regional FREE scalar coordinates by
one SH space. The actual FACs, both separating sheets, their required
singular transmission liftings and the upper load are unchanged.
This is a changed Galerkin trial, not truncation of physical source
currents or a filter on an existing solution. Assess convergence.

Assemble the largest requested degree once, then re-solve its nested
subspaces. Boundary currents and energy use exactly the same lower
functions. All current/potential cross terms and the lower ball remain.
The unchanged current field still has its declared energy cutoff;
this script does not assert that its remaining tail is resolved.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from experiments.igrf.spectral_energy import magnetic_energy
from kompe import SHBasis
from scipy.linalg import solve
from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature, energy_check


def main():
    """Re-solve native potentials with identical physical FACs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[40, 48])
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--longitudes", type=int, default=160)
    parser.add_argument("--evolve", action="store_true")
    parser.add_argument(
        "--output", type=Path, required=True, help="Output stem; degree is appended."
    )
    args = parser.parse_args()
    degrees = sorted(set(args.degrees))
    outputs = [args.output.with_name(f"{args.output.stem}-l{degree}.json") for degree in degrees]
    targets = outputs + (
        [p.with_name(p.stem + "-dynamic.json") for p in outputs] if args.evolve else []
    )
    if any(p.exists() or p.with_suffix(".npz").exists() for p in targets):
        parser.error("Refusing to overwrite a trial.")
    prior = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != prior["sha256"]:
        parser.error("Changed reference history.")
    steady_path = Path(prior["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != prior["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady inputs.")
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("trace_energy.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        p = Path(options[key])
        if hashlib.sha256(p.read_bytes()).hexdigest() != steady["provenance"][str(p)]:
            parser.error(f"Changed source data: {p}")
        paths.append(p)
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    provenance = {
        **steady["provenance"],
        **prior["provenance"],
        **{str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    old = dict(np.load(args.history))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    if not 1 <= degrees[0] <= degrees[-1] <= int(old["energy_degree"]):
        parser.error("Native trial must fit inside the available current-energy band.")
    old_lc = int(h["upper_interface_start"])
    degree = degrees[-1]
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    lc, uc = len(ell), len(h["upper_potential_coordinates"])
    h.update(
        lower_potential_degree=np.array(degree),
        upper_interface_start=np.array(lc),
        lower_interface_coordinates=np.empty((0, 0)),
        projection=np.empty((lc, 0)),
    )
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    size = lc + len(old["D"]) - old_lc
    D, f = np.zeros((size, size)), np.zeros(size)
    D[lc:, lc:], f[lc:] = old["D"][old_lc:, old_lc:], old["f"][old_lc:]
    first, base_count = lc + uc, old["coordinates"].shape[1]
    source, closed, cap = [
        dict(np.load(options[k]))
        for k in ("lower", "closed_current_sources", "cap_current_sources")
    ]
    current = np.concatenate(
        (
            source["sheet_current"] @ old["coordinates"],
            closed["closed_current"],
            cap["inner_cap_current"],
        ),
        axis=-1,
    )
    lifting = source["footprint_potential"][:, 4:7] @ old["lifting"]
    field = igrf_snapshot()
    print("Assembling native lower work", degree, len(rule["points"]), "points", flush=True)
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        Kp = potential_boundary_modes(h, geometry, table, h["projection"], lower=True)
        Kc = evaluate_lower_source_interpolant(
            current, source, table["labels"], table["region"], table["leg"]
        )
        gradient = evaluate_lower_source_interpolant(
            lifting, source, table["labels"], table["region"], table["leg"]
        )
        Kc[..., :base_count] += np.cross(
            table["points"] / INNER, gradient.transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        _, Ep, _ = boundary_electric(field, table["points"], Kp, sheet_current=Kp)
        _, Ec, _ = boundary_electric(field, table["points"], Kc, sheet_current=Kc)
        w = table["weights"]
        D[:lc, :lc] += np.einsum("pci,pcj,p->ij", Kp, Ep, w, optimize=True)
        D[:lc, first:] += np.einsum("pci,pcj,p->ij", Kp, Ec, w, optimize=True)
        D[first:, :lc] += np.einsum("pci,pcj,p->ij", Kc, Ep, w, optimize=True)
    energy_basis = SHBasis(
        int(old["energy_degree"]), int(old["energy_degree"]), legendre_method="scipy"
    )
    energy_ell = np.asarray(energy_basis.n)
    chi, U = np.zeros((len(energy_ell), size)), np.zeros((len(energy_ell), size))
    chi[:, lc:], U[:, lc:] = old["lower_jump"][:, old_lc:], old["upper_trace"][:, old_lc:]
    rows = np.flatnonzero(energy_ell <= degree)
    rows = np.r_[rows[energy_ell[rows] <= 12], rows[energy_ell[rows] > 12]]
    chi[rows, np.arange(lc)] = (
        -INNER * (2 * energy_ell[rows] + 1) / (energy_ell[rows] * (energy_ell[rows] + 1))
    )
    H = magnetic_energy(energy_ell, chi, U, old["current_normal"], old["current_energy"])
    for degree, output in zip(degrees, outputs, strict=True):
        selected = np.r_[np.flatnonzero(ell[ordering] <= degree), np.arange(lc, size)]
        nc = degree * (degree + 2)
        d, f0, energy = D[np.ix_(selected, selected)], f[selected], H[np.ix_(selected, selected)]
        scale = np.sqrt(np.diag(d))
        scaled = d / scale[:, None] / scale[None, :]
        minimum = float(np.linalg.eigvalsh((scaled + scaled.T) / 2)[0])
        if minimum <= 0:
            raise ArithmeticError(f"Boundary work is not passive: {minimum}")
        state = solve(scaled, -f0 / scale) / scale
        resolution = energy_resolution(energy)
        trial = dict(
            h,
            lower_potential_degree=np.array(degree),
            upper_interface_start=np.array(nc),
            projection=np.empty((nc, 0)),
        )
        saved = dict(
            D=d,
            f=f0,
            H=energy,
            state=state,
            lower_jump=chi[:, selected],
            upper_trace=U[:, selected],
            energy_degree=old["energy_degree"],
            current_normal=old["current_normal"],
            current_energy=old["current_energy"],
            coordinates=old["coordinates"],
            lifting=old["lifting"],
            cap_coordinates=old["cap_coordinates"],
            **{"trial_" + k: v for k, v in trial.items()},
        )
        np.savez_compressed(output.with_suffix(".npz"), **saved)
        report = dict(
            scope=__doc__,
            full_model_accepted=False,
            dynamic_validation=False,
            options=dict(options, lower_order=args.order, lower_longitudes=args.longitudes),
            history_sha256=prior["sha256"],
            energy_assembly_resolution=resolution,
            minimum_scaled_work_eigenvalue=minimum,
            relative_algebraic_residual=float(np.linalg.norm(d @ state + f0) / np.linalg.norm(f0)),
            sha256=hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest(),
            provenance=provenance,
        )
        output.write_text(json.dumps(report, indent=2) + "\n")
        print("Saved native steady/energy", degree, len(d), resolution, flush=True)
        if args.evolve:
            if not resolution["numerically_resolved"]:
                raise ArithmeticError("Energy does not distinguish every retained coordinate.")
            rhs = np.linalg.solve(energy, -np.column_stack((d, f0)))
            states, rates = trajectory(
                dict(H=energy, A=rhs[:, :-1], forcing=rhs[:, -1]), old["times"]
            )
            saved.update(state=states, rate=rates, times=old["times"])
            dynamic = output.with_name(output.stem + "-dynamic.json")
            np.savez_compressed(dynamic.with_suffix(".npz"), **saved)
            record = dict(
                prior,
                scope=__doc__,
                full_model_accepted=False,
                energy_resolution=resolution,
                algebraic_energy=energy_check(saved, states, rates, old["times"]),
                options=dict(prior["options"], steady=str(output)),
                sha256=hashlib.sha256(dynamic.with_suffix(".npz").read_bytes()).hexdigest(),
                provenance=dict(
                    provenance, **{str(output): hashlib.sha256(output.read_bytes()).hexdigest()}
                ),
            )
            dynamic.write_text(json.dumps(record, indent=2) + "\n")
            print("Saved native trajectory", dynamic, flush=True)


if __name__ == "__main__":
    main()
