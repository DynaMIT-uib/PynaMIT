"""Qualify the magnetic boundary Green coefficients on frozen P256.

Reintegrate the original force-free current independently of the saved
boundary table. Vary angular source and radial Green quadrature
separately, with three actual levels per control. The closed polynomial
projection sets a minimum Gaussian order. Record actual node counts,
not ineffective lower requested values.
Keep both boundaries, phases, total states and rates. These are changed
evaluators of the SAME history, not re-solves or new evolving harmonics.
This CPU audit does not qualify the volume and interface limits.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import as_linear_map
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    dipole_current_log_coefficients,
    potential_trace_operators,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Contract the fixed histories before large harmonic expansions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    root = Path("docs/validation")
    history = root / "mage_panel_green_P256_history_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    table = Path("simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz")
    with np.load(geometry) as saved:
        native = json.loads(str(saved["metadata_json"]))["source_metadata"]["native"]
        U, indices = saved["Pu"].shape[1], saved["current_indices"]
    with np.load(history) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        state, rate = (
            saved[f"D192/base_{name}"][U : U + len(indices)] for name in ("state", "rate")
        )
    assert metadata["completed"]
    samples, count = metadata["samples"], state.shape[1] * 2
    X = np.concatenate([v.reshape(len(indices), count) for v in (state, rate)], axis=1)
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis = SHBasis(3072, 6)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.stack([np.flatnonzero(signed == phase) for phase in (6, -6)], axis=1)
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    regular = indices < currents.coefficient_count
    coordinates = np.zeros((currents.coefficient_count, 2 * count))
    coordinates[indices[regular]] = X[regular]
    coordinate_map = as_linear_map(coordinates)
    with np.load(table) as saved:
        for key, expected in (
            ("degree", 5120),
            ("max_order", 6),
            ("current_degree", 32),
            ("green_order", 192),
            ("source_order", 256),
        ):
            assert int(saved[key]) == expected
        assert str(saved["current_coordinates"]) == currents.coordinate_convention
        np.testing.assert_array_equal(saved["current_indices"], indices[regular])
        table_basis = SHBasis(5120, 6)
        baseline = saved["tangential"][:, table_basis.n <= 3072] @ X[regular]
    source_orders = [1572, 2084, 2596]
    assert source_orders[0] == (basis.max_degree + 6 + 2 * currents.degree + 3) // 2
    # 2596 is the effective angular order of the original degree-5120
    # table. Holding it fixed reproduces its low-degree Green problem.
    assert source_orders[-1] == (table_basis.max_degree + 6 + 2 * currents.degree + 3) // 2
    rules = [(order, 192) for order in source_orders]
    rules += [(source_orders[-1], order) for order in (64, 128)]
    arrays = dict(degrees=np.arange(6, 3073))
    arrays["baseline/boundary_potential"] = baseline[:, rows]
    arrays["baseline/normal_rate"] = np.asarray(normal(baseline[..., count:]))[0, rows].reshape(
        (len(rows), 2, len(samples), 2)
    )
    started, last, sampled = perf_counter(), 0.0, 0
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response"],
        phases=[6, -6],
        boundary_potential_axes=["inner/outer", "degree", "phase", "state_then_rate_columns"],
        normal_rate_axes=["degree", "phase", "sample", "state"],
        source_orders=source_orders,
        green_orders=[64, 128, 192],
        checks=[],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                history,
                geometry,
                table,
                Path(__file__),
                Path("scripts/tools/check_current_boundary.py"),
                Path("scripts/tools/check_gap_reconstruction.py"),
                Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
                Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
            )
        ],
    )

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    for source_order, green_order in rules:
        report["active_rule"] = dict(source_order=source_order, green_order=green_order)
        save()

        def source(radii, source_order=source_order):
            nonlocal sampled, last
            values = (
                currents.projection_operator(
                    basis, radii, component="divergence_free", quadrature_order=source_order
                )
                @ coordinate_map
            ).to_array()
            sampled += len(radii)
            elapsed = perf_counter() - started
            if elapsed - last >= 30:
                report["progress"] = dict(sampled_radii=sampled, elapsed_seconds=elapsed)
                save()
                print(report["progress"], flush=True)
                last = elapsed
            return values

        p = np.asarray(
            boundary_poloidal_coefficients(
                basis,
                source,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=green_order,
                logarithmic_coefficients=lambda radii: dipole_current_log_coefficients(
                    currents, basis, radii, coefficients=coordinates
                ),
            )
        )
        key = f"S{source_order}_G{green_order}"
        arrays[key + "/boundary_potential"] = p[:, rows]
        arrays[key + "/normal_rate"] = np.asarray(normal(p[..., count:]))[0, rows].reshape(
            (len(rows), 2, len(samples), 2)
        )
        report["checks"].append(
            dict(
                source_order=source_order,
                green_order=green_order,
                elapsed_seconds=perf_counter() - started,
            )
        )
        np.savez_compressed(
            args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
        )
        save()
        print("Completed boundary-source rule", source_order, green_order, flush=True)
    # The analytic paired and terminating sheets have no volume-current
    # columns. Their separate radial quadrature must also be checked.
    report["sheet_orders"] = [64, 128, 256]
    sheet_columns = indices[~regular] - currents.coefficient_count
    for order in report["sheet_orders"]:
        p = (
            np.asarray(
                current_boundary_potential(
                    currents,
                    basis,
                    np.zeros((2, basis.coefficient_count, 0)),
                    quadrature_order=order,
                    grazing_orders=currents.orders,
                )
            )[..., sheet_columns]
            @ X[~regular]
        )
        arrays[f"sheet{order}/boundary_potential"] = p[:, rows]
        arrays[f"sheet{order}/normal_rate"] = np.asarray(normal(p[..., count:]))[0, rows].reshape(
            (len(rows), 2, len(samples), 2)
        )
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    save()


if __name__ == "__main__":
    main()
