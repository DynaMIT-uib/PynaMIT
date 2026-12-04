"""Diagnose the fixed pilot's polar Br failure under upper refinement.

Reconstruct the three failed latitude bands as linear functionals of
the physical magnetic state. Separate the lower potential, mapped
current, upper potential and upper cusp contributions. Independently
integrate the saved harmonic field using SciPy's associated Legendre
functions and an explicit normalized C2 latitude window.

Re-solve only the initial equilibria in additional nested upper spaces.
High-precision residual refinement tests arithmetic sensitivity without
changing equations, coordinates, forcing, or any acceptance threshold.
These equilibrium diagnostics do not qualify a new dynamic history.
"""

import argparse
import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.linalg import lu_factor, lu_solve, qr, solve_triangular
from scipy.special import gammaln, lpmv, roots_legendre
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_mage_subspaces import coordinate_degrees
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid


def accurate_residual(matrix, state, forcing):
    """Accumulate -forcing-A*x with 50-digit decimal arithmetic.

    This CPU diagnostic does not assume longdouble exceeds float64,
    which is false on this host. Convert binary floats exactly before
    evaluating the cancellation in a higher-precision dot product.
    """
    with localcontext() as context:
        context.prec = 50
        extended = [Decimal.from_float(float(x)) for x in state]
        return np.asarray(
            [
                -float(
                    sum(
                        (
                            Decimal.from_float(float(a)) * x
                            for a, x in zip(row, extended, strict=True)
                        ),
                        Decimal.from_float(float(rhs)),
                    )
                )
                for row, rhs in zip(matrix, forcing, strict=True)
            ]
        )


def main():
    """Attribute field changes and test the initial linear solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    system = root / "mage_panel_green_P256_system_2026-10-11.npz"
    history_path = root / "mage_panel_green_P256_upper_subspaces_2026-10-11.npz"
    observer_path = root / "mage_panel_green_P256_upper_Br_2026-10-11.npz"
    table = Path("simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz")
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    native, settings = meta["native"], meta["settings"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    with np.load(history_path) as saved:
        history = json.loads(str(saved["metadata_json"]))
        values = np.stack(
            [saved["_".join(map(str, level)) + "/state"] for level in history["levels"]], 1
        )
    with np.load(observer_path) as saved:
        observer = json.loads(str(saved["metadata_json"]))
        normal = saved["normal_coefficients"][-1].reshape(5115, 2, 3, 30, 2)
        observed = saved["2.0/2_5120_128"]
        scale = saved["2.0/frozen_scale"]
    centres = observer["checks"][0]["centres_deg"]
    bands = [centres.index(theta) for theta in (2.0, 4.0, 178.0)]
    n, m = np.arange(6, 5121), 6
    basis = SHBasis(5120, m)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    rows = np.stack([np.flatnonzero(signed == phase) for phase in (m, -m)], 1)
    normalization = np.exp(0.5 * (np.log(2.0) + gammaln(n - m + 1) - gammaln(n + m + 1)))
    nodes, weights = roots_legendre(128)
    kernels = []
    for band in bands:
        theta = np.deg2rad(centres[band] + 2 * nodes)
        area = weights * np.sin(theta) * (1 - nodes**2) ** 3
        area /= area.sum()
        P = lpmv(m, n[None], np.cos(theta[:, None])) * normalization
        kernels.append((np.pi / 4) * (area @ P))
        print("Independent polar kernel", centres[band], perf_counter() - started, flush=True)
    kernels = np.asarray(kernels)
    independent = np.einsum("bn,nclts->bclts", kernels, normal, optimize=True)
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        centres_deg=[centres[b] for b in bands],
        half_width_degrees=2.0,
        phases=[m, -m],
        levels=history["levels"],
        samples=history["samples"],
        states=["reference", "response"],
        independent_observer_maximum_difference_T=float(
            abs(independent - observed[bands, ..., :2]).max()
        ),
    )
    U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(32, m, inner_radius=a, outer_radius=R, dipole_moment=M)
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, m), currents.orders, equatorial=True, signed=True
    )
    selected_labels = labels[data["selected"]]
    lower_ids = [np.flatnonzero(selected_labels[:U] == phase) for phase in (m, -m)]
    nv = SHBasis(192, m).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(labels) - nv)
    factor = n / (2 * n + 1) * (n + 1 + n * (a / R) ** (2 * n + 1))
    upper_factor = -n * (a / R) ** (n - 1)
    field_rows = np.zeros((len(bands), 2, len(values)))

    # q_I = q_uu*(u_tilde+p_I*j) + q_uv*(v_tilde+p_M*j).
    # Keep the same current Green table, but form the observation row
    # before applying any history or taking a difference of histories.
    with np.load(table) as saved:
        volume = saved["tangential"]
        p = np.asarray(
            current_boundary_potential(
                currents,
                basis,
                volume,
                quadrature_order=int(saved["source_order"]),
                grazing_orders=currents.orders,
            )
        )
        count = volume.shape[-1]
        columns = np.r_[
            np.arange(count), count + data["current_indices"][count:] - currents.coefficient_count
        ]
        for phase in range(2):
            coefficients = factor[:, None] * p[0, rows[:, phase]][:, columns]
            coefficients += upper_factor[:, None] * p[1, rows[:, phase]][:, columns]
            field_rows[:, phase, U : U + J] = kernels @ coefficients
    del p, volume
    upper, _, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    cusp, _ = equatorial_quadratic_traces(basis, 192, m)
    for phase in range(2):
        field_rows[:, phase, U + J : U + J + V] = (kernels * upper_factor) @ upper[rows[:, phase]]
        field_rows[:, phase, -2:] = (kernels * upper_factor) @ cusp[rows[:, phase]]
    del upper, cusp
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
    grid = dipole_boundary_grid(currents, 8192, 1, closed_coordinate="sine")
    legendre_rows = np.asarray(basis.index_pairs)[:, 1] == m
    for first in range(0, grid.size, 128):
        part = slice(first, first + 128)
        points = SphericalGrid(theta=grid.theta[part], phi=0)
        theta = np.deg2rad(points.theta)
        profiles = (
            gradient(points)[1][:, data["inner_indices"][lower_ids[1]]]
            * np.sin(theta)[:, None]
            / m
        )
        L = np.asarray(basis.legendre(theta))[:, legendre_rows]
        tests = L @ (kernels * (factor * (2 * n + 1) / 4)).T
        tests *= (np.asarray(grid.area_weights[part]) / (2 * np.pi))[:, None]
        integral = tests.T @ profiles
        for phase in range(2):
            field_rows[:, phase, lower_ids[phase]] += integral
    reconstructed = np.einsum("bci,ilts->bclts", field_rows, values, optimize=True)
    report["linear_observer_maximum_difference_T"] = float(abs(reconstructed - independent).max())
    parts = {
        "lower_potential": slice(0, U),
        "current": slice(U, U + J),
        "upper_potential": slice(U + J, U + J + V),
        "upper_quadratic_cusp": slice(-2, None),
    }
    report["initial_increment_by_part_T"] = {
        name: np.einsum(
            "bci,ils->bcls",
            field_rows[..., ids],
            np.diff(values[ids, :, 0], axis=1),
            optimize=True,
        ).tolist()
        for name, ids in parts.items()
    }
    report["initial_values_T"] = reconstructed[..., 0, :].tolist()
    report["frozen_scale_T"] = scale[bands].tolist()
    print("Magnetic contributions separated", perf_counter() - started, flush=True)

    with np.load(system) as saved:
        K, A, F = (saved["D192/energy_" + key] for key in ("factor", "generators", "forcing"))
    degrees = coordinate_degrees(currents, 128, 64, SHBasis(192, m), currents.orders)
    upper_degree = np.r_[degrees["upper"][data["selected"]], 0, 0]
    equilibrium_rows, states, refined_states = [], [], []
    for degree in (128, 144, 160, 176, 184, 192):
        active = np.flatnonzero(upper_degree <= degree)
        Q, triangular = qr(K.T[:, active], mode="economic")
        drive = Q.T @ F[:, 0]
        physical, refined = [], []
        solve_changes, residuals = [], []
        for load in range(2):
            generator = Q.T @ A[load] @ Q
            lu = lu_factor(generator)
            z = lu_solve(lu, -drive)
            original = z.copy()
            # Refine the SAME floating-point matrix problem. This
            # tests solve roundoff, not boundary assembly accuracy.
            for _ in range(3):
                residual = accurate_residual(generator, z, drive)
                z += lu_solve(lu, residual)
            x, xr = np.zeros(len(K)), np.zeros(len(K))
            x[active] = solve_triangular(triangular, original, lower=False)
            xr[active] = solve_triangular(triangular, z, lower=False)
            physical.append(x)
            refined.append(xr)
            solve_changes.append((field_rows @ (xr - x)).tolist())
            residuals.append(
                float(
                    np.linalg.norm(accurate_residual(generator, z, drive)) / np.linalg.norm(drive)
                )
            )
        states.append(np.stack(physical, -1))
        refined_states.append(np.stack(refined, -1))
        equilibrium_rows.append(
            dict(
                upper_degree=degree,
                coordinate_count=len(active),
                observed_T=(field_rows @ states[-1]).tolist(),
                refined_observed_T=(field_rows @ refined_states[-1]).tolist(),
                roundoff_change_T=solve_changes,
                refined_relative_residual=residuals,
            )
        )
        print(
            "Initial equilibrium",
            degree,
            "roundoff change T",
            np.max(np.abs(solve_changes)),
            perf_counter() - started,
            flush=True,
        )
    report["equilibrium_checks"] = equilibrium_rows
    report["elapsed_seconds"] = perf_counter() - started
    paths = [
        geometry,
        system,
        history_path,
        observer_path,
        table,
        Path(__file__),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_current_boundary.py"),
        Path("scripts/tools/check_mage_subspaces.py"),
    ]
    report["sources"] = [
        dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in paths
    ]
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        field_rows=field_rows,
        kernels=kernels,
        equilibrium=np.stack(states, 1),
        refined_equilibrium=np.stack(refined_states, 1),
        metadata_json=json.dumps(report),
    )


if __name__ == "__main__":
    main()
