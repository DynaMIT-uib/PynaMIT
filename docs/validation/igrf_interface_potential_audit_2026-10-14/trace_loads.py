"""Negative control: loads from the retained magnetic field.

The previous audit used exact analytic loads with truncated magnetic
energy. Here one magnetic trial defines energy, boundary jumps and
evaluation. No state coordinates or physical load laws are changed.
Finite harmonic currents still approximate alpha B0: source alignment,
interfaces and Faraday require independent checks, not just passivity.
The completed degree-64 control fails independent Faraday and current
checks despite closing its energy budget. Do not promote this control
to the physical model or replace transported FACs by these currents.
See README.rst for the result and the missing volume-work identity.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import boundary_trace_coefficients
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    spherical_arrays,
)


def boundary_rule(geometry, *, lower, order, longitudes):
    """Physical sphere quadrature, resolving the upper load's cusp.

    Lower constitutive coefficients are smooth, so use global GL.
    Upper |B0.n| has a known grazing curve: split along that chart.
    These rules change integration, not the represented magnetic field.
    """
    if not lower:
        return chart_quadrature(
            geometry, "upper", order=order, longitudes=longitudes, coordinate="endpoint_mu"
        )
    z, w = roots_legendre(order)
    z, phi = np.broadcast_arrays(z[:, None], np.arange(longitudes) * 2 * np.pi / longitudes)
    normal = np.stack(
        (np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z), axis=-1
    )
    return dict(
        points=INNER * normal.reshape(-1, 3),
        weights=np.broadcast_to(w[:, None] * INNER**2 * 2 * np.pi / longitudes, z.shape).ravel(),
    )


def boundary_load(basis, coefficients, points):
    """Synthesize CF/DF loads; preserve state or time columns."""
    _, normal, _, gradient = spherical_arrays(points, basis)
    return (
        gradient @ coefficients[0]
        + np.cross(normal, gradient.transpose(2, 0, 1)).transpose(1, 2, 0) @ coefficients[1]
    )


def main():
    """Reassemble boundary work and evolve the retained field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, default=80)
    parser.add_argument("--longitudes", type=int, default=160)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.with_suffix(suffix).exists() for suffix in (".json", ".npz", ".assembly.npz")
    ):
        parser.error("Refusing to overwrite a completed trajectory.")
    parent = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != parent["sha256"]:
        parser.error("Parent trajectory differs from its recorded hash.")
    h = dict(np.load(args.history))
    steady_path, source_path = (Path(parent["options"][k]) for k in ("steady", "sources"))
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        source_path,
        geometry_path,
    ]
    for path in paths[2:]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != parent["provenance"][str(path)]:
            parser.error(f"Changed parent input: {path}")
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    with np.load(source_path) as source:
        full = SHBasis(int(source["degree"]), int(source["degree"]), legendre_method="scipy")
        current = dict(
            basis=basis,
            source="independent-segments",
            current_field="free",
            coefficients=source["coefficients"][
                :, :, np.asarray(full.n) <= int(h["energy_degree"])
            ],
        )
    magnetic = magnetic_field_coefficients(current, [INNER, OUTER], quadrature_order=72)
    coefficients = boundary_trace_coefficients(
        np.asarray(basis.n), h["lower_jump"], h["upper_trace"], magnetic
    )
    del current, magnetic
    D, f = np.zeros_like(h["D"]), np.zeros_like(h["f"])
    field = igrf_snapshot()
    for index, lower in enumerate((True, False)):
        rule = boundary_rule(geometry, lower=lower, order=args.order, longitudes=args.longitudes)
        for start in range(0, len(rule["points"]), 256):
            points, weights = (
                rule["points"][start : start + 256],
                rule["weights"][start : start + 256],
            )
            load = boundary_load(basis, coefficients[index], points)
            K, E, drive = boundary_electric(
                field, points, load, sheet_current=load if lower else None
            )
            D += K.reshape(-1, len(D)).T @ (E * weights[:, None, None]).reshape(-1, len(D))
            f += np.einsum("pck,pc,p->k", K, drive, weights, optimize=True)
            if start % 4096 == 0:
                print(
                    "Assembled",
                    "lower" if lower else "upper",
                    start,
                    "/",
                    len(rule["points"]),
                    flush=True,
                )
    h.update(
        D=D,
        f=f,
        boundary_representation=np.array("reconstructed"),
        boundary_trace_coefficients=coefficients,
    )
    # Save the expensive physical assembly before the dense exponential.
    assembly_path = args.output.with_suffix(".assembly.npz")
    np.savez_compressed(
        assembly_path, H=h["H"], D=D, f=f, boundary_trace_coefficients=coefficients
    )
    print("Boundary assembly complete; evolving", len(D), "coordinates", flush=True)
    rhs = np.linalg.solve(h["H"], -np.column_stack((D, f)))
    h["state"], h["rate"] = trajectory(
        dict(H=h["H"], A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **h)
    paths += [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = dict(parent["provenance"])
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                options=dict(
                    parent["options"],
                    parent_history=str(args.history),
                    work_order=args.order,
                    work_longitudes=args.longitudes,
                ),
                energy_resolution=parent["energy_resolution"],
                algebraic_energy=energy_check(h, h["state"], h["rate"], h["times"]),
                provenance=provenance,
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved reconstructed-boundary trajectory", args.output, flush=True)


if __name__ == "__main__":
    main()
