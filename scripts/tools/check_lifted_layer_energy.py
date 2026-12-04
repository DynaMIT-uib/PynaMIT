"""Integrate the direct current field on the fixed native history.

This is the SAME zero-normal current reconstruction used by the ribbon
audit, not the finite-harmonic radial table used by check_lifted_work.
Both real Fourier phases, both total histories and every volume/sheet
cross term remain. Positive volume quadrature and exact Fourier products
integrate B.B/(2*mu0) and B.B_dot/mu0 independently of the ODE metric.
Potential/current orthogonality requires a solenoidal, zero-normal
current field; its numerical qualification remains separate.
No model acceptance is inferred from a single quadrature rule.
Each completed rule saves its full current-energy matrix beside the
report, so other histories can use it without repeating the geometry.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_boundary_lifting import lifted_history_samples, upper_history_extension
from scripts.tools.check_gap_reconstruction import (
    current_field_energy,
    prepare_current_layer_field,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Integrate the physical current energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("--upper-extension", type=Path, required=True)
    parser.add_argument("--angular-orders", type=int, nargs="+", default=[24, 32, 40])
    parser.add_argument("--radial-orders", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--panels", type=int, default=2)
    parser.add_argument("--flux-order", type=int, default=48)
    parser.add_argument("--surface-order", type=int, default=160)
    parser.add_argument("--image-order", type=int, default=64)
    parser.add_argument("--image-degree", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if (
        min(args.panels, args.flux_order, args.surface_order, args.image_order, args.image_degree)
        < 1
    ):
        parser.error("Use positive quadrature settings.")
    for orders in (args.angular_orders, args.radial_orders):
        if min(orders) < 1 or np.any(np.diff(orders) <= 0):
            parser.error("Use positive increasing quadrature orders.")
    history, extension = args.history, args.upper_extension
    data, samples, _, _, sources = lifted_history_samples(history, 5120, both_rate_limits=True)
    x, xd, extra = upper_history_extension(extension, history, samples, degree=192)
    np.testing.assert_array_equal(extra["extra_degree"], [-1, -1])
    native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    count = 2 * len(samples)
    coordinates = np.concatenate([v[U : U + J, :, :2].reshape(J, count) for v in (x, xd)], axis=1)
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    field = prepare_current_layer_field(
        currents,
        grazing_orders=currents.orders,
        current_indices=data["current_indices"],
        flux_order=args.flux_order,
        surface_order=args.surface_order,
        image_order=args.image_order,
        image_degree=args.image_degree,
        cache_size=4096,
    )
    started, last_update, sampled = perf_counter(), 0.0, 0
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response"],
        axes=["sample", "total_state"],
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sources=[],
        checks=[],
    )
    sources += [
        extension,
        Path(__file__),
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_grazing_current.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
    ]
    for path in dict.fromkeys(sources):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))

    matrices = dict(current_indices=data["current_indices"])

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def measured_field(grid, radius):
        nonlocal last_update, sampled
        result = field(grid, radius)
        sampled += grid.size
        elapsed = perf_counter() - started
        if elapsed - last_update >= 60:
            last_update = elapsed
            report["progress"] = dict(sampled_points=sampled, elapsed_seconds=elapsed)
            save()
            print(report["progress"], flush=True)
        return result

    edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.panels + 1))) / 2
    rules = [(q, args.radial_orders[-1]) for q in args.angular_orders]
    rules += [(args.angular_orders[-1], q) for q in args.radial_orders[:-1]]
    save()
    for angular, radial in rules:
        report["active_rule"] = dict(angular_order=angular, radial_order=radial)
        metric = np.asarray(
            current_field_energy(
                measured_field, currents, edges, angular_order=angular, radial_order=radial
            )
        )
        matrices[f"A{angular}_R{radial}/energy_matrix"] = metric
        gram = coordinates.T @ metric @ coordinates
        report["checks"].append(
            dict(
                angular_order=angular,
                radial_order=radial,
                panels=args.panels,
                energy_J=(np.diag(gram)[:count] / 2).reshape(-1, 2).tolist(),
                rate_W=np.diag(gram[:count, count:]).reshape(-1, 2).tolist(),
                elapsed_seconds=perf_counter() - started,
            )
        )
        np.savez_compressed(
            args.output.with_suffix(".npz"), **matrices, metadata_json=json.dumps(report)
        )
        save()
        print("Completed rule", angular, radial, perf_counter() - started, flush=True)
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    np.savez_compressed(
        args.output.with_suffix(".npz"), **matrices, metadata_json=json.dumps(report)
    )
    save()


if __name__ == "__main__":
    main()
