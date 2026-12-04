"""Upper-sphere Faraday and current balances on one saved IGRF history.

Evaluate the affine impedance law directly, with its actual evolving
magnetic trace and prescribed drive. Independently reconstruct db_r/dt
from the ODE rates and integrate alpha*B_r for current continuity.
These patches remain inside each cap leg; they do not certify the
grazing interface or the magnetic flux through a field-line ribbon.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from kompe.constants import MU0
from patch_grid import patch_area, patch_grid, potential_knots
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from sources import boundary_values, radial_current
from steady_check import OUTER, igrf_snapshot, read_steady
from steady_ribbon_checks import upper_geometry


def mapped_area(lower, upper, area):
    """Preserve oriented label-area weights between endpoints."""
    a = np.cross(lower["surface_jacobian"][:, 0], lower["surface_jacobian"][:, 1])
    b = np.cross(upper["surface_jacobian"][:, 0], upper["surface_jacobian"][:, 1])
    return b * (np.einsum("pc,pc->p", area, a) / np.einsum("pc,pc->p", a, a))[:, None]


def upper_balances(points, tangent, electric, current, magnetic_flux_rate, current_flux):
    """Faraday: circulation + flux rate; Ampere: outflow - FAC flux."""
    normal = points / np.linalg.norm(points, axis=1)[:, None]
    ds = np.linalg.norm(tangent, axis=1)
    horizontal = electric - normal[..., None] * np.einsum("pc,pct->pt", normal, electric)[:, None]
    circulation = np.einsum("pc,pct->t", tangent, electric)
    outflow = np.einsum("pc,pct->t", np.cross(tangent, normal), current)
    electric_scale = np.maximum(
        np.sqrt(ds.sum() * np.einsum("pct,pct,p->t", horizontal, horizontal, ds)),
        abs(magnetic_flux_rate),
    )
    current_scale = np.sqrt(ds.sum() * np.einsum("pct,pct,p->t", current, current, ds))
    voltage_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    current_unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    result = {}
    for name, defect, scale, unit in (
        ("faraday", circulation + magnetic_flux_rate, electric_scale, voltage_unit),
        ("current", outflow - current_flux, current_scale, current_unit),
    ):
        result[name + "_defect_SI"] = (defect * unit).tolist()
        result["normalized_" + name + "_defect"] = [
            float(d / s) if s else None for d, s in zip(defect, scale, strict=True)
        ]
    result.update(
        circulation_V=(circulation * voltage_unit).tolist(),
        magnetic_flux_rate_V=(magnetic_flux_rate * voltage_unit).tolist(),
        oriented_current_outflow_A=(outflow * current_unit).tolist(),
        oriented_FAC_flux_A=(current_flux * current_unit).tolist(),
    )
    return result


def main():
    """Evaluate endpoint loads separately from interior flux rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--longitudes", type=float, nargs="+", default=[0.7, 4.6])
    parser.add_argument(
        "--longitude-width",
        type=float,
        default=np.pi / 24,
        help="Fixed patch width in apex longitude (radians), independent of trial resolution.",
    )
    parser.add_argument("--offsets", type=float, nargs=2, default=[0.025, 0.075])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.longitude_width < 2 * np.pi:
        parser.error("Use a finite longitude width between zero and 2*pi.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh output.")
    if not 0 < args.offsets[0] < args.offsets[1] or min(args.orders) < 2:
        parser.error("Use interior cap bounds and quadrature orders >= 2.")
    started = perf_counter()
    report = json.loads(args.history.with_suffix(".json").read_text())
    reference, energy = (Path(report["options"][k]) for k in ("reference", "energy"))
    h, geometry, parent = read_steady(reference)
    provenance = {}
    for path, digest in (
        (args.history, report["sha256"]),
        (energy, report["provenance"][str(energy)]),
    ):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = actual
    if parent["sha256"] != report["reference_sha256"]:
        parser.error("History and boundary fields must use the identical physical trial.")
    with np.load(args.history) as data:
        states, rates, times = data["state"], data["rate"], data["times"]
    with np.load(energy) as data:
        degree = int(data["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        nc = data["current_normal"].shape[-1]
        normal_rate = (
            potential_modes(
                np.asarray(basis.n),
                OUTER,
                data["lower_jump"] @ rates.T,
                data["upper_trace"] @ rates.T,
            )[0]
            + data["current_normal"][1] @ rates[:, -nc:].T
        )
    field, drive = igrf_snapshot(), drive_amplitude(times)
    knots = potential_knots(h)
    edges = OUTER + np.asarray(args.offsets)
    rows, fields = [], {}
    for q in args.orders:
        for longitude in args.longitudes:
            bounds = (longitude - args.longitude_width / 2, longitude + args.longitude_width / 2)
            for leg in (0, 1):
                lower, dl, incidence, _ = patch_grid(geometry, leg, edges, bounds, knots, order=q)
                dl = dl * incidence[:, 0, None]
                upper = upper_geometry(geometry, lower)
                J = lower["surface_jacobian"]
                weights = np.linalg.solve(
                    np.einsum("pac,pbc->pab", J, J), np.einsum("pac,pc->pa", J, dl)[..., None]
                )[..., 0]
                tangent = np.einsum("pac,pa->pc", upper["surface_jacobian"], weights)
                g, E, _ = boundary_values(
                    h,
                    geometry,
                    field,
                    upper,
                    lower=False,
                    source_order=args.source_order,
                    cap_m=int(h["cap_longitude_degree"]),
                    amplitudes=states.T,
                    drive_scale=drive,
                )
                inside, area = patch_area(geometry, leg, edges, bounds, knots, order=q + 4)
                top = upper_geometry(geometry, inside)
                area = mapped_area(inside, top, area)
                dS = np.einsum("pc,pc->p", area, top["points"] / OUTER)
                Y = spherical_arrays(top["points"], basis, include_gradient=False)[2]
                flux_rate = (dS @ Y) @ normal_rate
                flux = np.array(
                    [dS @ radial_current(dict(h, steady=x), field, top) for x in states]
                )
                values = upper_balances(upper["points"], tangent, E, g, flux_rate, flux)
                rows.append(
                    dict(
                        longitude=longitude,
                        longitude_bounds=list(bounds),
                        leg=leg,
                        order=q,
                        **values,
                    )
                )
                prefix = f"q{q}-v{longitude:g}-leg{leg}"
                for key, value in dict(**upper, tangent=tangent, electric=E, current=g).items():
                    fields[prefix + "-" + key] = value
                print(
                    "Checked upper patch", prefix, round(perf_counter() - started, 1), flush=True
                )
    np.savez_compressed(args.output.with_suffix(".npz"), **fields, times=times)
    for path in (
        reference,
        reference.with_suffix(".json"),
        args.history.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("steady_ribbon_checks.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path(__file__).with_name("patch_grid.py"),
        args.output.with_suffix(".npz"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                dynamic_solve=True,
                history_sha256=report["sha256"],
                times=times.tolist(),
                rows=rows,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                elapsed_seconds=perf_counter() - started,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
