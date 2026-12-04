"""Refine potential reconstruction without repeating current fields.

For unchanged state, geometry, seed E and ribbon/derivative rules,
E_q-E_ref = ribbon(Bdot_q-Bdot_ref, zero seed). Differentiate this
change with the same stencil and add it to the saved physical sides.
Newton tolerance changes only the direct regional potential. Harmonic
cutoff changes only the upper trace and the two current-potential
lifts above the fixed degree-1024 lower image. Replay their removed
coefficients directly. This is linear diagnostic reuse, not a
correction to the magnetic state or equations.

Retain the original physical scales and both total solutions. A pass
qualifies only the selected control, not interfaces, native coverage
or full-model acceptance. This driver uses the lifted native m=6
candidate's closed/cap degrees 128/64, not arbitrary checkpoints.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from scripts.tools.check_boundary_lifting import (
    lifted_history_samples,
    prepare_lifted_potential_field,
    upper_history_extension,
)
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_impedance import dipole_faraday_residuals
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    prepare_regional_potential_field,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Evaluate differences of the same source, not fitted residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--upper-extension", type=Path, required=True)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--tolerances", type=float, nargs=3)
    controls.add_argument("--normal-degrees", type=int, nargs=3)
    parser.add_argument(
        "--budget",
        type=Path,
        default=Path("docs/validation/mage_unified_volume_flux_budget_2026-10-08.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    reference = json.loads(args.reference.read_text())
    budget = json.loads(args.budget.read_text())["volume_acceptance"]
    if not reference["completed"] or reference["volume_equations"] != "faraday":
        raise ValueError("Use a completed full volume reference.")
    if len(reference["volume"]) != 1 or reference["states"] != ["reference", "response"]:
        raise ValueError("Use one derivative rule and both total solutions.")
    row, evaluation = reference["volume"][0], reference["volume_reconstruction"]
    harmonic = args.normal_degrees is not None
    if harmonic:
        control = "potential_degree"
        levels = np.asarray(args.normal_degrees)
        if not (
            levels[0] >= evaluation["lower_image_degree"]
            and np.all(np.diff(levels) > 0)
            and levels[-1] == evaluation["potential_degree"]
        ):
            raise ValueError(
                "Increase three harmonic degrees to the reference, above its lower image."
            )
        if reference["state_upper_degree"] != 192 or not reference["quadratic_cusp"]:
            raise ValueError(
                "The harmonic replay requires the quadratic-enriched degree-192 history."
            )
    else:
        control = "newton_relative_tolerance"
        levels = np.asarray(args.tolerances or [1e-6, 1e-7, 1e-8])
        if not (
            np.all((levels > 0) & (levels < 1))
            and np.all(np.diff(levels) < 0)
            and levels[-1] == reference["newton_relative_tolerance"]
        ):
            raise ValueError("Decrease three tolerances to the reference's unchanged tolerance.")
    # Changes in source files, histories or input data cannot be
    # attributed to one quadrature control. Keep exact provenance.
    for source in reference["sources"]:
        with Path(source["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
                raise ValueError(f"Reference source changed: {source['path']}")
    data, samples, _, rate, sources = lifted_history_samples(
        args.history, reference["lift_degree"], both_rate_limits=True
    )
    _, rate, extension = upper_history_extension(
        args.upper_extension, args.history, samples, degree=reference["state_upper_degree"]
    )
    sources.append(args.upper_extension)
    recorded = {source["path"] for source in reference["sources"]}
    if any(str(path.resolve()) not in recorded for path in sources):
        raise ValueError("Use the exact histories and geometry of the reference.")
    if samples != reference["samples"] or samples != budget["samples"]:
        raise ValueError("Keep every original sample and both input-knot rate limits.")
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    batch = (len(samples), 2)
    if harmonic:
        basis = SHBasis(int(levels[-1]), 6)
        currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
        U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
        flat_rate = rate[..., :2].reshape(len(rate), -1)
        labels = regional_state_orders(
            currents, 128, 64, SHBasis(192, 6), currents.orders, equatorial=True, signed=True
        )
        nv = SHBasis(192, 6).coefficient_count + 2 * len(currents.orders)
        vids = data["selected"][-V:] - (len(labels) - nv)
        projection, _, _ = equatorial_potential_traces(
            basis, 192, outer_radius=R, energy_degree=basis.max_degree, columns=vids
        )
        upper = projection @ flat_rate[-V:]
        cusp, _ = equatorial_quadratic_traces(basis, 192, 6)
        upper += cusp @ extension["extra_rate"].reshape(2, -1)
        table_path = Path(
            "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
        )
        if str(table_path.resolve()) not in recorded:
            raise ValueError("The reference must use the same current-boundary table.")
        with np.load(table_path) as table:
            if int(table["degree"]) != basis.max_degree:
                raise ValueError("Use the reference's complete harmonic table.")
            count = len(table["current_indices"])
            np.testing.assert_array_equal(
                table["current_indices"], data["current_indices"][:count]
            )
            p = current_boundary_potential(
                currents,
                basis,
                table["tangential"],
                quadrature_order=int(table["source_order"]),
                grazing_orders=currents.orders,
            )
        columns = np.r_[
            np.arange(count), count + data["current_indices"][count:] - currents.coefficient_count
        ]
        current = p[..., columns] @ flat_rate[U : U + J]
        del p, projection

        def zero_free(points, radii):
            return np.zeros((3, points.size, flat_rate.shape[1])), np.zeros(
                (points.size, 3, flat_rate.shape[1])
            )

        # A lower cutoff removes these upper and lift coefficients.
        # The free sheet and its lower-degree image are unchanged.
        potentials = [
            prepare_lifted_potential_field(
                zero_free,
                basis,
                np.zeros_like(upper),
                np.where(basis.n[:, None] > degree, -upper, 0),
                np.where(basis.n[None, :, None] > degree, -current, 0),
                inner_radius=a,
                outer_radius=R,
            )
            for degree in levels[:-1]
        ]
    else:
        _, _, _, jumps, _ = regional_potential_traces(
            SHBasis(6, 6),
            128,
            cap_degree=64,
            inner_radius=a,
            outer_radius=R,
            energy_degree=6,
            quadrature_order=8,
            cap_coordinates=settings["cap_coordinates"],
            closed_coordinates=settings["closed_coordinates"],
        )
        regional = np.zeros((jumps.shape[-1],) + batch)
        regional[data["inner_indices"]] = rate[: data["Pu"].shape[1], :, :2]
        potentials = [
            prepare_regional_potential_field(
                regional,
                128,
                6,
                cap_degree=64,
                inner_radius=a,
                outer_radius=R,
                cap_coordinates=settings["cap_coordinates"],
                closed_coordinates=settings["closed_coordinates"],
                relative_tolerance=tolerance,
            )
            for tolerance in levels
        ]
    for key in ("theta_deg", "phi_deg", "radii_m"):
        if row[key] != budget[key]:
            raise ValueError("Keep the original physical probes and frozen budgets.")
    grid = SphericalGrid(theta=row["theta_deg"], phi=row["phi_deg"])
    fields = (
        "magnetic_rate_T_per_s",
        "curl_E_T_per_s",
        "curl_B_rate_T_per_s_m",
        "div_B_rate_T_per_s_m",
        "parallel_electric_V_m",
    )
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        control=control,
        levels=levels.tolist(),
        states=["reference", "response", "correction"],
        samples=samples,
        differences_from_reference=[],
        equations={},
        sources=reference["sources"].copy(),
    )
    for path in (args.reference, args.budget, Path(__file__)):
        with path.open("rb") as stream:
            report["sources"].append(
                dict(
                    path=str(path.resolve()),
                    sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    for potential in potentials if harmonic else potentials[:-1]:
        progress = dict(sampled_magnetic_points=0, elapsed_seconds=perf_counter() - started)
        report["progress"] = progress

        def change(points, radii, *, potential=potential, progress=progress):
            # Match the reference's batches as well as its quadrature
            # settings: adaptive integration shares work within a batch.
            radii = np.broadcast_to(radii, (points.size,))
            values = []
            for first in range(0, points.size, 24):
                part = slice(first, first + 24)
                g = SphericalGrid(theta=points.theta[part], phi=points.phi[part])
                coarse, _ = potential(g, radii[part])
                if not harmonic:
                    fine, _ = potentials[-1](g, radii[part])
                    coarse = coarse - fine
                values.append(coarse.reshape((3, g.size) + batch))
                progress["sampled_magnetic_points"] += g.size
                elapsed = perf_counter() - started
                if elapsed - progress["elapsed_seconds"] >= 60:
                    progress["elapsed_seconds"] = elapsed
                    args.output.write_text(json.dumps(report, indent=2) + "\n")
                    print("Potential replay", progress, flush=True)
            return np.concatenate(values, axis=1)

        delta = dipole_faraday_residuals(
            change,
            lambda g: np.zeros((3, g.size) + batch),
            grid,
            row["radii_m"],
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            quadrature_order=evaluation["ribbon_order_per_interval"],
            derivative_step=row["derivative_step"],
            theta_breaks=np.linspace(0, 180, evaluation["theta_intervals"] + 1)[1:-1],
        )
        report["differences_from_reference"].append({key: delta[key].tolist() for key in fields})
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            "Completed potential difference",
            len(report["differences_from_reference"]),
            perf_counter() - started,
            flush=True,
        )
    report["differences_from_reference"].append(
        {key: np.zeros_like(row[key]).tolist() for key in fields}
    )
    equations = dict(
        faraday=("magnetic_rate_T_per_s", "curl_E_T_per_s"),
        ampere=("curl_B_rate_T_per_s_m", "ampere_source_T_per_s_m"),
        divergence=("div_B_rate_T_per_s_m",),
        ideality=("parallel_electric_V_m",),
    )
    for name, keys in equations.items():
        sides, differences = [], []
        for key in keys:
            sign = -1 if key == "ampere_source_T_per_s_m" else 1
            base = sign * np.asarray(row[key])
            delta = np.stack(
                [
                    np.zeros_like(base) if key == "ampere_source_T_per_s_m" else difference[key]
                    for difference in report["differences_from_reference"]
                ]
            )
            base = np.concatenate((base, base[..., 1:] - base[..., :1]), axis=-1)
            delta = np.concatenate((delta, delta[..., 1:] - delta[..., :1]), axis=-1)
            if name in ("divergence", "ideality"):
                base, delta = base[None], delta[:, None]
            sides.append(base)
            differences.append(delta)
        scale = np.asarray(budget["equations"][name]["frozen_scale"])[:, None, :]
        residual = np.linalg.norm(np.sum(sides, axis=0), axis=0) / scale
        increments = np.linalg.norm(np.diff(np.stack(differences, axis=1), axis=0), axis=2)
        uncertainty = increments.max(axis=0).sum(axis=0) / scale
        passed = (residual + uncertainty <= 0.001) & (uncertainty <= 0.0001)
        report["equations"][name] = dict(
            frozen_scale=scale[:, 0].tolist(),
            final_residual_fraction=residual.tolist(),
            physical_side_increment_fraction=(increments / scale).tolist(),
            estimated_uncertainty_fraction=uncertainty.tolist(),
            passed=passed.tolist(),
            all_measurements_pass=bool(passed.all()),
            maximum_uncertainty_fraction=float(uncertainty.max()),
            maximum_residual_plus_uncertainty_fraction=float((residual + uncertainty).max()),
        )
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Completed", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
