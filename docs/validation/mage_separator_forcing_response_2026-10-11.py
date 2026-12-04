"""Isolate the instantaneous forcing response at the northern separator.

At a held-input knot x is continuous and H delta(x_dot)=delta(f).
With fixed loads and no wind, delta(E_I)=0. Thus the independent
endpoint check is L_B delta(x_dot)=delta(d), including BOTH magnetic
potential lifts in L_B. There is no time difference, evolution solve,
state reset, fitted residual, or acceptance decision in this study.

Solve nested current spaces in the original physical energy metric.
Separately perturb only the recorded current-energy radial assembly;
keep the complete current space and unchanged physical forcing. Reuse
the converged current ribbon array and integrate the potential response
for each actual rate. All calculations here are CPU diagnostics.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular
from scripts.tools.check_boundary_lifting import prepare_lifted_potential_field
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_impedance import _ribbon_field_values
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_mage_subspaces import coordinate_degrees
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    prepare_regional_potential_field,
    regional_potential_traces,
)
from scripts.tools.check_separator_limits import dipole_electric_components

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_ribbon_quadrature,
    ribbon_electric_field_operators,
)


def main():
    """Keep knot jumps, state cutoffs and assembly controls separate."""
    root = Path("docs/validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ribbon-order", type=int, default=40)
    parser.add_argument("--energy-increments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    started = perf_counter()
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    system = root / "mage_lifted_quadratic_system_2026-10-09.npz"
    radial = root / "mage_radial_energy_P512_2026-10-08.npz"
    operator = root / "mage_separator_upper_refinement_2026-10-11.npz"
    endpoint_path = root / "mage_separator_limits_potential_Q40_2026-10-11.json"
    table_path = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    with np.load(geometry) as saved:
        data = dict(saved)
    with np.load(system) as saved:
        K, F = saved["D192/energy_factor"], saved["D192/energy_forcing"]
        parent_rate = np.concatenate((saved["D192/base_rate"], saved["D192/extra_rate"]))
    with np.load(operator) as saved:
        baseline = json.loads(str(saved["metadata_json"]))
        integral = saved["current_ribbon_array"]
        np.testing.assert_array_equal(saved["current_indices"], data["current_indices"])
    endpoint = json.loads(endpoint_path.read_text())
    samples = baseline["samples"]
    assert baseline["completed"] and endpoint["completed"] and endpoint["samples"] == samples
    right = np.array([i for i, s in enumerate(samples) if i and s["rate_side"] == "right"])
    left = right - 1
    assert all(samples[i]["rate_side"] == "left" for i in left)
    for i, j in zip(left, right, strict=True):
        assert samples[i]["time_seconds"] == samples[j]["time_seconds"]
    intervals = np.array([s["input_interval_index"] for s in samples])
    dF = F[:, intervals[right]] - F[:, intervals[left]]
    reference = solve_triangular(K.T, dF, lower=False)
    # Compare in the physical energy norm. Individual coordinates can
    # cancel at a knot; their relative errors are not an invariant test.
    parent_jump = parent_rate[:, right, 0] - parent_rate[:, left, 0]
    replay_fraction = np.linalg.norm(K.T @ parent_jump - dF, axis=0) / np.linalg.norm(dF, axis=0)
    assert replay_fraction.max() < 1e-10
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    native, settings = meta["native"], meta["settings"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
    jids, uids = data["current_indices"], data["inner_indices"]
    degrees = coordinate_degrees(currents, 128, 64, SHBasis(192, 6), currents.orders)
    degrees = np.r_[degrees["current"][data["selected"]], 0, 0]
    rates, cases = [], []
    for degree in (8, 12, 16, 20, 24, 28, 32):
        active = np.flatnonzero(degrees <= degree)
        # K.T[:,active]=Q R represents the exact restricted energy
        # without squaring its condition number in a Gram assembly.
        Q, factor = qr(K.T[:, active], mode="economic")
        rate = np.zeros_like(reference)
        rate[active] = solve_triangular(factor, Q.T @ dF)
        rates.append(rate)
        cases.append(dict(kind="current_space", degree=degree, state_count=len(active)))
    full_space_fraction = np.linalg.norm(K.T @ (rates[-1] - reference), axis=0) / np.linalg.norm(
        dF, axis=0
    )
    assert full_space_fraction.max() < 1e-10
    with np.load(radial) as saved:
        increments = {
            "radial_order_4": saved["Q4/H"] - saved["Q12/H"],
            "radial_order_8": saved["Q8/H"] - saved["Q12/H"],
        }
        for panels in (128, 256):
            delta = -saved["Q12/P512/increment"]
            # Stored increments are consecutive, not both relative
            # to P128: P256-P128 and P512-P256, respectively.
            if panels == 128:
                delta = delta - saved["Q12/P256/increment"]
            block = np.zeros_like(increments["radial_order_4"])
            block[U : U + J, U : U + J] = delta
            increments[f"radial_panels_{panels}"] = block
    if args.energy_increments is not None:
        with np.load(args.energy_increments) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            assert metadata["completed"]
            assert (metadata["reference_interpolation_degree"], metadata["reference_panels"]) == (
                3,
                512,
            )
            np.testing.assert_array_equal(saved["current_indices"], jids)
            for case in metadata["cases"]:
                block = np.zeros((len(K) - 2, len(K) - 2))
                block[U : U + J, U : U + J] = saved[case["key"]]
                increments[case["key"]] = block
    for name, delta in increments.items():
        dH = np.zeros_like(K)
        dH[:-2, :-2] = delta
        dG = solve_triangular(K, dH, lower=True)
        dG = solve_triangular(K, dG.T, lower=True).T
        assert np.max(abs(dG - dG.T)) < 1e-10
        metric = np.eye(len(K)) + dG
        energy_rate = cho_solve(cho_factor(metric, lower=True), dF)
        rates.append(solve_triangular(K.T, energy_rate, lower=False))
        cases.append(
            dict(
                kind="current_energy_assembly",
                control=name,
                maximum_energy_metric_eigenvalue_change=float(np.max(abs(np.linalg.eigvalsh(dG)))),
            )
        )
    rates.append(parent_jump)
    cases.append(dict(kind="saved_rate_jump_replay"))
    rates = np.stack(rates, axis=1)
    shape = rates.shape[1:]
    flat = rates.reshape(len(K), -1)
    basis = SHBasis(5120, 6)
    with np.load(table_path) as saved:
        table_basis = SHBasis(int(saved["degree"]), 6)
        volume = saved["tangential"][:, table_basis.n <= 5120]
        count = volume.shape[-1]
        np.testing.assert_array_equal(saved["current_indices"], jids[:count])
        p = current_boundary_potential(
            currents,
            basis,
            volume,
            quadrature_order=int(saved["source_order"]),
            grazing_orders=currents.orders,
        )
        columns = np.r_[np.arange(count), count + jids[count:] - currents.coefficient_count]
        current_trace = p[..., columns] @ flat[U : U + J]
    del volume, p
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, 6), currents.orders, equatorial=True, signed=True
    )
    nv = SHBasis(192, 6).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(labels) - nv)
    projection, _, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    upper = projection @ flat[U + J : -2]
    cusp, _ = equatorial_quadratic_traces(basis, 192, 6)
    upper += cusp @ flat[-2:]
    del projection, cusp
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
    regional = np.zeros((jumps.shape[-1], flat.shape[-1]))
    regional[uids] = flat[:U]
    free = prepare_regional_potential_field(
        regional,
        128,
        6,
        inner_radius=a,
        outer_radius=R,
        cap_degree=64,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
        relative_tolerance=1e-9,
    )
    lower = np.zeros_like(upper)
    lower[basis.n <= 1024] = data["Pu"] @ flat[:U]
    potential = prepare_lifted_potential_field(
        free, basis, lower, upper, current_trace, inner_radius=a, outer_radius=R
    )
    start, end = np.asarray(baseline["theta_deg"])
    phi = np.asarray(baseline["phi_deg"])
    flux = np.asarray(endpoint["ribbon_flux_labels"])[[4, 5]]
    ribbon = dipole_ribbon_quadrature(
        M / a * flux,
        phi,
        start,
        end,
        dipole_moment=M,
        quadrature_order=args.ribbon_order,
        theta_breaks=np.linspace(0, 180, 9)[1:-1],
    )
    _, induction = ribbon_electric_field_operators(ribbon)
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        cases=cases,
        axes=["component", "point", "case", "knot"],
        components=baseline["components"],
        potential_ribbon_order=args.ribbon_order,
        parent_jump_replay_energy_norm_fraction=replay_fraction.tolist(),
        full_space_solve_energy_norm_fraction=full_space_fraction.tolist(),
        right_sample_indices=right.tolist(),
        theta_deg=baseline["theta_deg"],
        phi_deg=baseline["phi_deg"],
        frozen_scale_V_m=baseline["frozen_scale_V_m"],
        samples=[samples[i] for i in right],
        sources=[],
    )

    def field(grid, radius):
        value, error = potential(grid, radius)
        report["progress"] = dict(
            sampled_points=grid.size,
            elapsed_seconds=perf_counter() - started,
            maximum_lower_field_error_estimate_T_s=float(np.max(np.sum(error, axis=1))),
        )
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["progress"], flush=True)
        return value

    output.write_text(json.dumps(report, indent=2) + "\n")
    potential_E = np.asarray(induction(_ribbon_field_values(field, ribbon))).reshape(
        (3, 2) + shape
    )
    current_E = np.einsum("cpj,jdk->cpdk", integral, rates[U : U + J])
    required = np.asarray(endpoint["electric_endpoints"]["required_V_m"])[..., 0][:, [4, 5]]
    required_jump = required[:, :, right] - required[:, :, left]
    residual = dipole_electric_components(current_E + potential_E - required_jump[:, :, None], end)
    old = np.asarray(baseline["residual_V_m"])[:, :, 0, :, 0]
    expected = old[:, :, right] - old[:, :, left]
    report["maximum_baseline_jump_replay_difference_V_m"] = float(
        np.max(abs(residual[:, :, 6] - expected))
    )
    scale = np.asarray(baseline["frozen_scale_V_m"])[:2, :, 1, None, None]
    # This replay includes the independently adaptive lower-field
    # integral. Record its disagreement as evaluation uncertainty,
    # not as a physical change or a fitted subtraction.
    replay = residual[:2, :, 6] - expected[:2]
    report["baseline_jump_replay_error_V_m"] = replay.tolist()
    report["maximum_baseline_replay_fraction_by_component"] = (
        (abs(replay) / scale[:, :, 0]).max(axis=(1, 2)).tolist()
    )
    assert max(report["maximum_baseline_replay_fraction_by_component"]) < 0.0001
    report["residual_V_m"] = residual.tolist()
    report["maximum_residual_fraction_by_component_case"] = (
        (abs(residual[:2]) / scale).max(axis=(1, 3)).tolist()
    )
    report["maximum_change_from_parent_fraction_by_component_case"] = (
        (abs(residual[:2] - residual[:2, :, 6:7]) / scale).max(axis=(1, 3)).tolist()
    )
    report["normalization"] = (
        "Original response-total frozen scale; jump diagnostics are not full-history acceptance."
    )
    for p in [
        geometry,
        system,
        radial,
        operator,
        endpoint_path,
        table_path,
        Path(__file__),
        *map(
            Path,
            (
                "scripts/tools/check_boundary_lifting.py",
                "scripts/tools/check_regional_traces.py",
                "scripts/tools/check_current_boundary.py",
                "scripts/tools/check_gap_impedance.py",
            ),
        ),
    ]:
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    if args.energy_increments is not None:
        report["sources"].append(
            dict(
                path=str(args.energy_increments.resolve()),
                sha256=hashlib.sha256(args.energy_increments.read_bytes()).hexdigest(),
            )
        )
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    np.savez_compressed(
        output.with_suffix(".npz"),
        rates=rates,
        current_induction=current_E,
        potential_induction=potential_E,
        required_jump=required_jump,
        metadata_json=json.dumps(report),
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["maximum_residual_fraction_by_component_case"], flush=True)
    print(report["maximum_change_from_parent_fraction_by_component_case"], flush=True)


if __name__ == "__main__":
    main()
