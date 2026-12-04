"""Measure saved restart differences in the original physical windows.

Linearity lets the same field reconstruction act directly on the
persisted coefficient differences. This avoids subtracting nearly equal
fields, but does not replace them by an energy norm. Keep both loads,
their correction, all subsequent samples and the original frozen scales.
Refine measurement quadrature, lower projection and magnetic cutoff.
This closes physical-observer replay only, not spatial model validation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_observables import latitude_moments
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_normal_trace import footprint_test_grid, sheet_electric_field
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Measure five persisted restarts without another ODE solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    system = root / "mage_panel_green_P256_system_2026-10-11.npz"
    checkpoint = root / "mage_panel_green_P256_restart_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    pilot_path = root / "mage_observables_prepared_2026-10-07.json"
    table_path = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    restart = json.loads(checkpoint.with_suffix(".json").read_text())
    assert restart["completed"] and restart["all_listed_checks_pass"]
    with np.load(system) as saved:
        meta = json.loads(str(saved["metadata_json"]))
        state = np.concatenate((saved["D192/base_state"], saved["D192/extra_state"]))
        times = saved["times"]
    assert restart["samples"] == meta["samples"]
    assert any(
        Path(s["path"]).resolve() == system.resolve()
        and s["sha256"] == hashlib.sha256(system.read_bytes()).hexdigest()
        for s in restart["sources"]
    )
    sample_times = np.array([s["time_seconds"] for s in meta["samples"]])
    valid, differences = [], []
    with np.load(checkpoint) as saved:
        for row in restart["checks"]:
            index = row["history_index"]
            active = sample_times >= times[index]
            delta = np.zeros_like(state)
            position = np.searchsorted(times[index:], sample_times[active])
            delta[:, active] = saved[f"restart{index}/state"][:, position] - state[:, active]
            differences.append(delta)
            valid.append(active)
    values = np.stack(differences, axis=1)
    shape = values.shape[1:]
    values = values.reshape(len(values), -1)
    with np.load(geometry) as saved:
        data = dict(saved)
    source_meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = source_meta["settings"], source_meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
    m = 6
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(m, m),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=m,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    etaP, etaH = conductance_to_resistance(
        *np.asarray([source_meta["sheet_conductance_S"][n] for n in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, values.shape[1] // 2) for v in (etaP, etaH))

    def sheet(points):
        fields = []
        for phi in (0, 15):
            grid = SphericalGrid(theta=points.theta, phi=phi)
            th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
            field = (
                np.concatenate(
                    (
                        currents.toroidal_field_operator(grid, a, quadrature_order=256).to_array(),
                        _junction_toroidal_field(
                            currents.orders, th, ph, np.ones(grid.size), R / a
                        ),
                        grazing_toroidal_field(currents.orders, th, ph, np.ones(grid.size), R / a),
                    ),
                    axis=-1,
                )[..., data["current_indices"]]
                @ values[U : U + J]
            )
            jump = field[1:] - gradient(grid)[..., data["inner_indices"]] @ values[:U]
            K = np.stack((-jump[1], jump[0])) / MU0
            E = sheet_electric_field(grid, K, M, etaP, etaH)
            E[..., 1::2] /= (1 + settings["conductance_contrast"][0] * np.cos(th))[:, None]
            fields.append(np.concatenate((K, E)))
        return np.stack(fields, axis=2) * np.pi / 4

    basis = SHBasis(5120, m)
    phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.stack([np.flatnonzero(phases == p) for p in (m, -m)], 1)
    n = np.arange(m, 5121)
    legendre_rows = np.asarray(basis.index_pairs)[:, 1] == m
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), currents.orders, equatorial=True, signed=True
    )
    selected_labels = labels[data["selected"]]
    lower_columns = [np.flatnonzero(selected_labels[:U] == p) for p in (m, -m)]
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(labels) - nv)
    with np.load(table_path) as saved:
        count = len(saved["current_indices"])
        np.testing.assert_array_equal(saved["current_indices"], data["current_indices"][:count])
        potential = current_boundary_potential(
            currents,
            basis,
            saved["tangential"],
            quadrature_order=int(saved["source_order"]),
            grazing_orders=currents.orders,
        )
        columns = np.r_[
            np.arange(count), count + data["current_indices"][count:] - currents.coefficient_count
        ]
        normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
        fixed = np.asarray(normal(potential[..., columns] @ values[U : U + J]))[0][rows]
    del potential
    upper, _, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    cusp, _ = equatorial_quadratic_traces(basis, 192, m)
    fixed -= (n * (a / R) ** (n - 1))[:, None, None] * (
        upper[rows] @ values[U + J : U + J + V] + cusp[rows] @ values[-2:]
    )
    del upper, cusp
    projections = []
    normal_factor = n / (2 * n + 1) * (n + 1 + n * (a / R) ** (2 * n + 1))
    for order in (4096, 6144, 8192):
        grid = dipole_boundary_grid(currents, order, 1, closed_coordinate="sine")
        coefficients = np.zeros_like(fixed)
        for first in range(0, grid.size, 128):
            part = slice(first, first + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            theta = np.deg2rad(points.theta)
            profiles = (
                gradient(points)[1][:, data["inner_indices"][lower_columns[1]]]
                * np.sin(theta)[:, None]
                / m
            )
            fields = np.stack([profiles @ values[ids] for ids in lower_columns], 1)
            L = np.asarray(basis.legendre(theta))[:, legendre_rows]
            weights = np.asarray(grid.area_weights[part]) / (2 * np.pi)
            coefficients += np.einsum("pn,pch,p->nch", L, fields, weights, optimize=True)
        projections.append(coefficients * ((2 * n + 1) / 4 * normal_factor)[:, None, None] + fixed)
        print("Restart Br projection", order, perf_counter() - started, flush=True)

    pilot = json.loads(pilot_path.read_text())
    arrays = {
        "valid_samples": np.asarray(valid),
        "coefficient_difference": values.reshape((len(values),) + shape),
    }
    checks = []
    for width in (2.0, 5.0):
        original = [r for r in pilot["checks"] if r["half_width_degrees"] == width][-1]
        centres = original["centres_deg"]
        phase_ids = [original["phases"].index(p) for p in (m, -m)]
        with np.load(pilot_path.with_suffix(".npz")) as saved:
            scale = saved[f"{width}/phase_scale"][:, :, phase_ids]

        def measure(evaluate, order, width=width, centres=centres):
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=0,
                quadrature_order=order,
                band_half_width_degrees=width,
                extra_colatitudes=centres[2:],
            )
            field, _ = latitude_moments(grid, centres, width, 0, evaluate)
            field = field[:, :, 0].reshape((field.shape[0], len(centres), 2) + shape)
            return np.concatenate((field, field[..., 1:] - field[..., :1]), axis=-1)

        sheet_values = np.stack([measure(sheet, q) for q in (32, 48, 64)])
        magnetic = []
        rules = (
            [(q, 5120, 128) for q in (0, 1, 2)]
            + [(2, d, 128) for d in (2048, 4096)]
            + [(2, 5120, q) for q in (64, 96)]
        )
        for projection, degree, order in rules:
            keep = n <= degree

            def radial(points, keep=keep, projection=projection):
                L = np.asarray(basis.legendre(np.deg2rad(points.theta)))[:, legendre_rows][:, keep]
                return (
                    np.einsum("pn,nch->pch", L, projections[projection][keep], optimize=True)
                    * np.pi
                    / 4
                )[None]

            magnetic.append(measure(radial, order))
        br_error = sum(
            abs(np.diff(np.stack([magnetic[i] for i in ids]), axis=0)).max(axis=0)
            for ids in ([0, 1, 2], [3, 4, 2], [5, 6, 2])
        )
        uncertainty = np.concatenate((abs(np.diff(sheet_values, axis=0)).max(axis=0), br_error))
        difference = np.concatenate((sheet_values[-1], magnetic[2]))
        denominator = scale[..., None, None, :]
        fraction = (abs(difference) + uncertainty) / denominator
        precise = uncertainty <= 0.0001 * denominator
        passed = (fraction <= 0.001) & precise
        mask = np.broadcast_to(np.asarray(valid)[None, None, None, :, :, None], passed.shape)
        arrays.update(
            {
                f"{width}/difference": difference,
                f"{width}/uncertainty": uncertainty,
                f"{width}/frozen_scale": scale,
                f"{width}/passed": passed,
            }
        )
        row = dict(
            half_width_degrees=width,
            measurement_count=int(mask.sum()),
            passed_count=int(passed[mask].sum()),
            all_measurements_pass=bool(passed[mask].all()),
            maximum_difference_plus_uncertainty_fraction=float(fraction[mask].max()),
            maximum_observer_uncertainty_fraction=float((uncertainty / denominator)[mask].max()),
        )
        checks.append(row)
        print(row, flush=True)
    sources = [
        system,
        checkpoint,
        checkpoint.with_suffix(".json"),
        geometry,
        table_path,
        pilot_path,
        pilot_path.with_suffix(".npz"),
        Path(__file__),
    ]
    sources += [
        Path("scripts/tools") / (name + ".py")
        for name in (
            "check_regional_traces",
            "check_current_boundary",
            "check_gap_reconstruction",
            "check_normal_trace",
            "check_mage_observables",
            "check_grazing_current",
        )
    ]
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        checks=checks,
        samples=meta["samples"],
        restart_indices=[r["history_index"] for r in restart["checks"]],
        fields=pilot["fields"],
        states=["reference", "response", "correction"],
        axes=["field", "latitude_band", "phase", "restart", "sample", "state"],
        replay_limit_fraction=0.001,
        uncertainty_limit_fraction=0.0001,
        all_listed_checks_pass=all(r["all_measurements_pass"] for r in checks),
        elapsed_seconds=perf_counter() - started,
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sources
        ],
    )
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
