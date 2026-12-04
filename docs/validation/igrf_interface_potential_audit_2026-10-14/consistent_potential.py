"""Control the free-potential boundary/continuation mismatch.

Define every free lower scalar by its SAVED harmonic coefficients,
both at the boundary and in the gap. This changes its trial functions,
not its coordinates or the physical FACs. Keep transported currents,
separating sheets, tied singular liftings and the upper boundary intact.
The unchanged finite-cutoff energy includes every current cross term.
It does not establish convergence of the remaining current/lifting tail.

Only blocks involving the lower free potential are reassembled. Smooth
potential/potential work uses global GL; current cross work uses the
interface-split chart. Keep both Hall cross blocks unsymmetrized.
Independent checks, including quadrature refinement, decide acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes
from kompe import SHBasis
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    spherical_arrays,
)


def main():
    """Re-solve without changing the physical current representation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, default=24)
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--potential-order", type=int, default=96)
    parser.add_argument("--evolve", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.with_suffix(".json")
    dynamic = output.with_name(output.stem + "-dynamic.json")
    if any(p.exists() or p.with_suffix(".npz").exists() for p in (output, dynamic)):
        parser.error("Refusing to overwrite a trial.")
    prior = json.loads(args.history.with_suffix(".json").read_text())
    steady_path = Path(prior["options"]["steady"])
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != prior["sha256"]:
        parser.error("Changed reference history.")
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
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        p = Path(options[key])
        if hashlib.sha256(p.read_bytes()).hexdigest() != steady["provenance"][str(p)]:
            parser.error(f"Changed source: {p}")
        paths.append(p)
    paths += [
        Path(__file__).with_name("steady_geometry.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    provenance = {
        **steady["provenance"],
        **prior["provenance"],
        **{str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    old = dict(np.load(args.history))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    lc = int(h["upper_interface_start"])
    first = lc + len(h["upper_potential_coordinates"])
    coefficients = old["lower_jump"][:, :lc]
    degree = int(old["energy_degree"])
    h.update(
        lower_potential_harmonic_degree=np.array(degree), lower_potential_harmonics=coefficients
    )
    D, f, H = old["D"].copy(), old["f"], old["H"]
    D[:lc], D[:, :lc] = 0, 0
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    field = igrf_snapshot()
    z, w = roots_legendre(args.potential_order)
    z, phi = np.broadcast_arrays(
        z[:, None], np.arange(args.longitudes) * 2 * np.pi / args.longitudes
    )
    normal = np.stack(
        (np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z), axis=-1
    )
    points = INNER * normal.reshape(-1, 3)
    weights = np.broadcast_to(w[:, None] * INNER**2 * 2 * np.pi / args.longitudes, z.shape).ravel()
    print("Assembling smooth free-potential work", len(points), flush=True)
    for start in range(0, len(points), 256):
        table = dict(points=points[start : start + 256])
        K = potential_boundary_modes(h, geometry, table, h["projection"], lower=True)
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        D[:lc, :lc] += np.einsum(
            "pci,pcj,p->ij", K, E, weights[start : start + 256], optimize=True
        )
        if start % 4096 == 0:
            print("Potential work", start, "/", len(points), flush=True)
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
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
    base_count = old["coordinates"].shape[1]
    basis = SHBasis(degree, degree, legendre_method="scipy")
    forward = np.zeros((len(basis.n), current.shape[-1]))
    backward = np.zeros(forward.T.shape)
    print("Assembling physical-current cross work", len(rule["points"]), flush=True)
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        normal = table["points"] / INNER
        G = spherical_arrays(table["points"], basis)[3] / INNER
        Ksh = np.cross(normal, G.transpose(2, 0, 1)).transpose(1, 2, 0)
        Kc = evaluate_lower_source_interpolant(
            current, source, table["labels"], table["region"], table["leg"]
        )
        gradient = evaluate_lower_source_interpolant(
            lifting, source, table["labels"], table["region"], table["leg"]
        )
        Kc[..., :base_count] += np.cross(normal, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
        _, Esh, _ = boundary_electric(field, table["points"], Ksh, sheet_current=Ksh)
        _, Ec, _ = boundary_electric(field, table["points"], Kc, sheet_current=Kc)
        forward += np.einsum("pci,pcj,p->ij", Ksh, Ec, table["weights"], optimize=True)
        backward += np.einsum("pci,pcj,p->ij", Kc, Esh, table["weights"], optimize=True)
        if start % 8192 == 0:
            print("Current cross work", start, "/", len(rule["points"]), flush=True)
    D[:lc, first:], D[first:, :lc] = coefficients.T @ forward, backward @ coefficients
    np.testing.assert_array_equal(D[lc:, lc:], old["D"][lc:, lc:])
    scale = np.sqrt(np.diag(D))
    scaled = D / scale[:, None] / scale[None, :]
    minimum = float(np.linalg.eigvalsh((scaled + scaled.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Work is not passive: {minimum}")
    state = solve(scaled, -f / scale) / scale
    resolution = energy_resolution(H)
    saved = {
        k: old[k]
        for k in (
            "f",
            "H",
            "lower_jump",
            "upper_trace",
            "energy_degree",
            "current_normal",
            "current_energy",
            "coordinates",
            "lifting",
            "cap_coordinates",
        )
    }
    saved.update(D=D, state=state, **{"trial_" + k: v for k, v in h.items()})
    np.savez_compressed(output.with_suffix(".npz"), **saved)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_validation=False,
        options=dict(
            options,
            output=str(output),
            lower_order=args.order,
            lower_longitudes=args.longitudes,
            potential_order=args.potential_order,
        ),
        history_sha256=prior["sha256"],
        energy_assembly_resolution=resolution,
        minimum_scaled_work_eigenvalue=minimum,
        relative_algebraic_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        sha256=hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest(),
        provenance=provenance,
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved consistent-potential steady", output, resolution, flush=True)
    if args.evolve:
        if not resolution["numerically_resolved"]:
            raise ArithmeticError("Energy cannot distinguish every retained coordinate.")
        rhs = solve(H, -np.column_stack((D, f)), assume_a="pos")
        states, rates = trajectory(dict(H=H, A=rhs[:, :-1], forcing=rhs[:, -1]), old["times"])
        saved.update(state=states, rate=rates, times=old["times"])
        np.savez_compressed(dynamic.with_suffix(".npz"), **saved)
        record = dict(
            prior,
            scope=__doc__,
            full_model_accepted=False,
            energy_resolution=resolution,
            algebraic_energy=energy_check(saved, states, rates, old["times"]),
            options=dict(prior["options"], steady=str(output), output=str(dynamic)),
            sha256=hashlib.sha256(dynamic.with_suffix(".npz").read_bytes()).hexdigest(),
            provenance=dict(
                provenance, **{str(output): hashlib.sha256(output.read_bytes()).hexdigest()}
            ),
        )
        dynamic.write_text(json.dumps(record, indent=2) + "\n")
        print("Saved consistent-potential trajectory", dynamic, flush=True)


if __name__ == "__main__":
    main()
