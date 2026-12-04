"""Couple interface-aligned upper potentials to the existing IGRF gap.

Replace, rather than duplicate, the free upper SH potentials. Retain
the lower decaying potentials, all physical currents and both liftings.
Regular harmonic continuation adds no lower sheet current. Its energy
and every cross term are assembled through Green's identity, using
the same harmonic quadrature as the existing current-field energy.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import qr, solve_triangular
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    potential_energy_pairings,
    potential_harmonics,
)
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature, energy_check
from scripts.tools.check_igrf_spectral_energy import energy_modes
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Prepare a harmonic continuation or save coupled trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmonics", type=Path)
    parser.add_argument("--upper-work", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--projection-degree", type=int, default=64)
    parser.add_argument("--projection-order", type=int, default=64)
    parser.add_argument("--projection-longitudes", type=int, default=160)
    parser.add_argument("--radial-degrees", type=int, nargs="+", default=[6, 8, 10])
    parser.add_argument("--energy-degrees", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path("docs/validation/igrf_work_resolution_audit_2026-10-14")
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    reference_path = root / "dynamic-fine-l48.npz"
    source_path = root / "energy-fine-l48.sources.npz"
    maps_path = root / "matched-mu16-lower12.maps.npz"
    driver_path = Path("docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py")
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
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    paths = [
        Path(__file__),
        geometry_path,
        reference_path,
        source_path,
        maps_path,
        driver_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    paths += [p for p in (args.harmonics, args.upper_work) if p is not None]
    report = dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        full_model_accepted=False,
        histories=[],
    )
    if args.harmonics is None:
        table = chart_quadrature(
            geometry,
            "upper",
            order=args.projection_order,
            longitudes=args.projection_longitudes,
            coordinate="dipole_mu",
        )
        _, jac = tube_jacobian(geometry["cap"], table["labels"])
        jac = jac[np.arange(len(jac)), :, table["leg"]]
        maximum = max(args.radial_degrees)
        _, gradient = enriched_potential_traces(
            table["points"],
            table["labels"],
            table["leg"],
            jac,
            SHBasis(16, 16, legendre_method="scipy"),
            interface_order=maximum,
            longitude_degree=12,
        )
        basis = SHBasis(args.projection_degree, args.projection_degree, legendre_method="scipy")
        C = potential_harmonics(table["points"], table["weights"], gradient, basis)
        # Apply one quadrature to the whole physical trace. Replacing
        # only its native-SH columns by an exact identity breaks the
        # cancellations between overlapping shapes when QR changes
        # coordinates. The boundary traces themselves remain exact SH.
        harmonics = dict(
            coefficients=C,
            degree=np.array(args.projection_degree),
            order=np.array(args.projection_order),
            longitudes=np.array(args.projection_longitudes),
            radial_degree=np.array(maximum),
            longitude_degree=np.array(12),
            potential_space=np.array("enriched"),
            projection_method=np.array("gradient"),
        )
        np.savez_compressed(args.output.with_suffix(".harmonics.npz"), **harmonics)
        print("Prepared full harmonic continuation", C.shape, flush=True)
    else:
        harmonics = dict(np.load(args.harmonics))
        if str(harmonics.get("projection_method", "")) != "gradient":
            parser.error(
                "Reprepare upper harmonics with the gauge-independent gradient projection."
            )
        C = harmonics["coefficients"]
        if str(harmonics.get("potential_space", "")) != "enriched":
            parser.error("The harmonic continuation belongs to another potential space.")
    if args.prepare_only:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    reference = dict(np.load(reference_path))
    sources = dict(np.load(source_path))
    maps = dict(np.load(maps_path))
    np.testing.assert_allclose(sources["coordinates"], reference["coordinates"], atol=1e-15)
    load_arrays = runpy.run_path(str(driver_path))["load_arrays"]
    field = igrf_snapshot()
    lower_basis, old_upper_basis = (
        SHBasis(degree, degree, legendre_method="scipy") for degree in (12, 16)
    )
    lower_count = lower_basis.coefficient_count
    old_smooth = lower_count + old_upper_basis.coefficient_count
    source_count = len(reference["H"]) - old_smooth
    potential_basis = SHBasis(
        int(harmonics["degree"]), int(harmonics["degree"]), legendre_method="scipy"
    )
    energy_basis = SHBasis(48, 48, legendre_method="scipy")
    old_loads, tables = {}, {}
    for domain in ("inner", "upper"):
        table = {
            k.removeprefix(domain + "_"): v for k, v in maps.items() if k.startswith(domain + "_")
        }
        if domain == "upper" and args.upper_work is not None:
            table = dict(np.load(args.upper_work))
        tables[domain] = table
        old_loads[domain] = load_arrays(
            field,
            table,
            reference["coordinates"],
            lower_basis,
            old_upper_basis,
            lower=domain == "inner",
        )
    upper = tables["upper"]
    _, jac = tube_jacobian(geometry["cap"], upper["labels"])
    jac = jac[np.arange(len(jac)), :, upper["leg"]]
    current_energy = {}
    for ell in args.energy_degrees:
        keep = np.asarray(energy_basis.n) <= ell
        current = dict(
            basis=SHBasis(ell, ell, legendre_method="scipy"),
            source="independent-segments",
            current_field="free",
            coefficients=sources["coefficients"][:, :, keep],
            current_coordinates=sources["coordinates"],
        )
        normal = energy_modes(
            current,
            12,
            OUTER,
            sources["lower_moments"][keep],
            sources["upper_moments"][keep],
            upper_degree=16,
        )[0]
        saved = dict(np.load(root / f"dynamic-fine-l{ell}.npz"))
        current_energy[ell] = (current["basis"], normal, saved["H"])
    for p in args.radial_degrees:
        width = 25
        first = old_upper_basis.coefficient_count
        maximum = int(harmonics["radial_degree"])
        if p > maximum:
            parser.error("The continuation does not cover this interface order.")
        indices = np.r_[
            np.arange(first + p * width), first + maximum * width + np.arange(2 * width)
        ]
        _, gradient = enriched_potential_traces(
            upper["points"],
            upper["labels"],
            upper["leg"],
            jac,
            old_upper_basis,
            interface_order=p,
            longitude_degree=12,
        )
        # An invertible change of coordinates, with no rank cutoff.
        # QR avoids squaring the conditioning of overlapping smooth
        # and interface shapes. Keep the physics and every mode.
        _, R = qr(
            (gradient * np.sqrt(upper["weights"])[:, None, None]).reshape(-1, len(indices)),
            mode="economic",
        )
        potential_coordinates = solve_triangular(R, np.eye(len(R)))
        gradient = gradient @ potential_coordinates
        coefficients = C[:, indices] @ potential_coordinates
        regional_count = len(indices)
        size = lower_count + regional_count + source_count
        regional = slice(lower_count, lower_count + regional_count)
        # Pure decaying lower potentials: q_upper=(a/R)^(l+2) q_lower.
        # This removes all old free regular upper harmonics, not modes
        # chosen by a numerical tolerance or singular-value cutoff.
        V = np.zeros((len(reference["H"]), size))
        V[:lower_count, :lower_count] = np.eye(lower_count)
        V[lower_count : 2 * lower_count, :lower_count] = np.diag(
            (INNER / OUTER) ** (np.asarray(lower_basis.n) + 2)
        )
        V[old_smooth:, regional.stop :] = np.eye(source_count)
        remaining = reference["evolution_coordinates"][old_smooth:, old_smooth:]
        T = np.zeros((size, regional.stop + remaining.shape[1]))
        T[: regional.stop, : regional.stop] = np.eye(regional.stop)
        T[regional.stop :, regional.stop :] = remaining
        D, f = np.zeros((size, size)), np.zeros(size)
        for domain in ("inner", "upper"):
            g0, E0, drive = old_loads[domain]
            g, E = g0 @ V, E0 @ V
            if domain == "upper":
                gp, Ep, _ = boundary_electric(field, upper["points"], gradient)
                g[..., regional], E[..., regional] = gp, Ep
            weights = tables[domain]["weights"]
            D += np.einsum("pci,pcj,p->ij", g, E, weights, optimize=True)
            f += np.einsum("pci,pc,p->i", g, drive, weights, optimize=True)
        metrics, histories = [], []
        for ell, (basis, normal, H0) in current_energy.items():
            c = coefficients[np.asarray(potential_basis.n) <= ell]
            Hp, cross = potential_energy_pairings(c, basis, normal)
            H = V.T @ H0 @ V
            H[regional, :] += cross @ V
            H[:, regional] += (cross @ V).T
            H[regional, regional] = Hp
            reduced = T.T @ H @ T
            minimum = float(np.linalg.eigvalsh(reduced)[0])
            print("Coupled", p, ell, "minimum physical-energy eigenvalue", minimum, flush=True)
            if minimum <= 0:
                raise ArithmeticError(
                    "Energy is not positive; refine its integration, without a shift."
                )
            evolution = np.linalg.solve(reduced, -np.column_stack((T.T @ D @ T, T.T @ f)))
            state, rate = trajectory(
                dict(H=reduced, A=evolution[:, :-1], forcing=evolution[:, -1]), reference["times"]
            )
            state, rate = state @ T.T, rate @ T.T
            history = dict(
                H=H,
                D=D,
                f=f,
                state=state,
                rate=rate,
                times=reference["times"],
                coordinates=reference["coordinates"],
                evolution_coordinates=T,
                reference_embedding=V,
                upper_interface_coefficients=coefficients,
                upper_interface_degree=harmonics["degree"],
                upper_interface_radial_degree=np.array(p),
                upper_interface_longitude_degree=np.array(12),
                upper_interface_start=np.array(lower_count),
                upper_potential_space=np.array("enriched"),
                upper_potential_coordinates=potential_coordinates,
                energy_degree=np.array(ell),
                longitude_degree=np.array(12),
                radial_degree=np.array(3),
            )
            destination = args.output.with_name(args.output.stem + f"-p{p}-l{ell}.npz")
            np.savez_compressed(destination, **history)
            check = dict(
                history=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                radial_degree=p,
                energy_degree=ell,
                minimum_energy_eigenvalue=minimum,
                discrete_energy=energy_check(history, state, rate, history["times"]),
            )
            report["histories"].append(check)
            metrics.append(H)
            histories.append(history)
        for history, check in zip(histories, report["histories"][-len(histories) :], strict=True):
            check["finest_energy_on_same_trajectory"] = energy_check(
                dict(history, H=metrics[-1]), history["state"], history["rate"], history["times"]
            )
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
