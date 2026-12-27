"""Test the common-current equations on nested, bounded systems.

All states in a sequence use one magnetic expansion and one load.
Only the current space changes. Torques or propagation in an
exterior medium play no part in the calculation. Use the r24
shells from rim_igrf.zsh for the 2020 IGRF case.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve, eigvalsh

from experiments.gap_native import common_trace as T
from experiments.gap_native import operators as O
from experiments.gap_native import rim_dipole as R
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import current_free_basis, gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution


def assembly(root, geometry, n, m, p, c):
    """Prepare the unreduced H, F, load, wind and field samples.

    The IGRF assembly uses independently traced cap and line
    measures. Subselect each region in physical item order before
    imposing one common zero-flux condition. The magnetic radial
    quadrature stays fixed through all the truncations.
    """
    items = gap_current_items(m, c, p)
    nf = len(items)
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    if geometry == "dipole":
        basis = SHBasis(n, m)
        field = R.FIELD
        order, size = m, 44
        grid = gap_upper_boundary(field, items, RI, RM, cap_count=64, longitude_count=4 * m + 2)
        density = np.sum(grid["field"] ** 2, axis=0) / (MU0 * 1e12)
        load = gap_alfven_load(grid, density, load_degree=size, sheet_basis=basis)
        potential = cho_solve(cho_factor(load["K"]), load["J"])
        moments = load["sheet_moments"]
        ion, closed, wind = R.ground(items, basis, 56, 40, 4 * m + 2)
        Y = basis.scalar_evaluation_array(grid["grid"], persist=False)
        flux = load["cap_values"] @ (grid["area"][:, None] * Y)
        K = load["K"]
        top = {
            k: grid[k]
            for k in ("tau", "longitude", "area", "jr", "branch", "sheet_current", "sheet_weight")
        }
        sources = tor = None
    elif geometry == "igrf":
        base = root / "r24"
        order, size = 8, 44
        field, _ = fields(fixed_igrf=True)
        basis = SHBasis(n, n)
        available = gap_current_items(4, 16, 28)
        active = np.array([available.index(item) for item in items])
        full = SHBasis(24, 24)
        keep = np.flatnonzero(full.n <= n)
        if not (np.array_equal(full.n[keep], basis.n) and np.array_equal(full.m[keep], basis.m)):
            raise ArithmeticError("Inconsistent harmonic order.")
        index = np.r_[active, len(available) + keep]
        with np.load(base / "ground-24.npz") as data:
            ion = data["ion"][np.ix_(index, index)]
            closed = data["closed"][np.ix_(index, index)]
            wind = data["wind"][index]
        with np.load(base / "load-44-8-64-64.npz") as data:
            moments = data["moment"][np.ix_(active, keep)]
            potential = data["phi"][:, active]
            flux = data["flux"][:, keep]
            K = data["K"]
        with np.load(base / "top-64-64.npz") as grid:
            top = {k: grid[k] for k in ("tau", "longitude", "area", "branch", "sheet_weight")}
            top["jr"] = grid["jr"][active]
            top["sheet_current"] = grid["sheet_current"][active]
        sources = np.empty((len(rule["radius"]), nf, len(keep)))
        for j in range(len(sources)):
            sources[j] = np.load(base / f"source-{j}.npy", mmap_mode="r")[np.ix_(active, keep)]
        tor = np.load(base / "toroidal.npy")[np.ix_(active, active)]
    else:
        raise ValueError(geometry)
    magnetic = G.gap_inductance(
        field,
        items,
        RI,
        RM,
        basis,
        equivalent_degree=n,
        cap_count=48,
        closed_count=40,
        longitude_count=4 * n + 2 if geometry == "igrf" else 4 * m + 2,
        radial_rule=rule,
        sources=sources,
        toroidal=tor,
        flux_weighted_sheets=geometry == "igrf",
        upper_moments=moments,
    )
    net = top["jr"] @ top["area"] + top["sheet_current"] @ top["sheet_weight"]
    J = K @ potential
    load = J.T @ potential
    x = top["tau"] * top["branch"]
    imposed = np.column_stack(
        [1000 * O.compatible_pattern(x, top["longitude"], k) for k in (1, 2)]
    )
    step = -(top["jr"] @ (top["area"][:, None] * imposed))
    drive = np.pad(step, ((0, len(basis.n)), (0, 0)))
    jumps = np.zeros((len(basis.n), 2))
    for j in (1, 2):
        cosine = np.flatnonzero((basis.n == j) & (basis.m == j))[0]
        jumps[cosine, j - 1] = 1e-8
    return dict(
        magnetic=magnetic,
        items=items,
        basis=basis,
        net=net,
        ion=ion,
        closed=closed,
        load=load,
        K=K,
        J=J,
        wind=wind,
        phi=potential,
        flux=flux,
        moments=moments,
        boundary=top,
        order=order,
        size=size,
        switch=drive,
        incident=jumps,
    )


def circuits(system, m, p, c):
    """Restrict current profiles and divide each by its energy norm."""
    available = system["items"]
    indices = [available.index(item) for item in gap_current_items(m, c, p)]
    free = current_free_basis(system["net"][indices])
    count = len(system["basis"].n)
    nf = len(available)
    Q = np.zeros((nf + count, free.shape[1] + count))
    Q[indices, :-count] = free
    Q[nf:, -count:] = np.eye(count)
    H = system["magnetic"]["H"]
    Q /= np.sqrt(np.sum(Q * (H @ Q), axis=0))
    return Q


def norm(X):
    """Return the Euclidean norm per physical column."""
    return np.linalg.norm(X, axis=0)


def power(y, matrix):
    """Return the real quadratic form for each phasor column."""
    return np.sum(y.conj() * (matrix @ y), axis=0).real


def responses(system, Q):
    """Compute two winds, two magnetic jumps and two switches.

    A jump state is a current increment. A switch state is the
    instantaneous change in current rate. Neither gets a wind
    source, a dissipative impulse or a prescribed stream current.
    """
    magnetic = system["magnetic"]
    nf = len(system["items"])
    H = Q.T @ magnetic["H"] @ Q
    F = Q.T @ magnetic["F"]
    ion = Q.T @ system["ion"] @ Q
    cap = Q[:nf]
    load = cap.T @ system["load"] @ cap
    D = ion + load
    wind = Q.T @ system["wind"]
    incident = system["incident"]
    rate = np.column_stack((-F @ incident, Q.T @ system["switch"]))
    factor = cho_factor(H)
    X = cho_solve(factor, rate)
    y = Q @ X
    n = system["basis"].n
    impulses = np.pad(incident, ((0, 0), (0, 2)))
    low = magnetic["P_inner"].T @ y
    frozen = (n * (n + 1) / RI)[:, None] * low + ((RI / RM) ** (n - 1))[:, None] * impulses
    outer = magnetic["P_outer"].T @ y + (RM / (n * (n + 1)))[:, None] * impulses
    # Removing the closing-sheet integral restores the old V5
    # target. Its projection on every represented FAC is exact.
    term = RM**2 * cap.T @ system["moments"] @ outer
    report = dict(
        min_H=float(eigvalsh(H, subset_by_index=(0, 0))[0]),
        energy=(0.5 * power(X, H)).tolist(),
        represented=(norm(H @ X - rate) / norm(rate)).tolist(),
        old_target_defect=np.sqrt(
            np.sum(term * cho_solve(factor, term), axis=0) / power(X, H)
        ).tolist(),
        frozen_T=norm(frozen).tolist(),
    )
    steady = np.linalg.solve(D, wind)
    sol = []
    balance = []
    residual = []
    for omega in R.OMEGA:
        matrix = D + 1j * omega * H
        state = np.linalg.solve(matrix, wind)
        residual.append(float(norm(matrix @ state - wind) / norm(wind)))
        delivered = np.vdot(state, wind).real
        balance.append(float(abs(delivered - np.vdot(state, D @ state).real) / delivered))
        sol.append(state)
    sol = np.column_stack(sol)
    wind_power = np.column_stack(
        (
            power(sol, Q.T @ system["closed"] @ Q),
            power(sol, ion),
            power(sol, load),
            np.real(wind.conj() @ sol),
        )
    )
    report.update(
        wind_residual=residual,
        wind_balance=balance,
        wind_MW=(0.5e-6 * wind_power).tolist(),
        wind_energy_J=(0.25 * power(sol, H)).tolist(),
        correction_J=(0.25 * power(sol - steady[:, None], H)).tolist(),
    )
    # The surface Faraday source is the total magnetic rate.
    rate = np.column_stack((Q @ sol * (1j * R.OMEGA), y))
    P = magnetic["P_outer"].T @ rate
    P[:, 2:] = outer
    br = (n * (n + 1) / RM)[:, None] * P
    stream = -cho_solve(cho_factor(system["K"]), system["flux"] @ br) / T.IMPEDANCE**2
    out = dict(
        rate=rate,
        upper=P,
        lower=magnetic["P_inner"].T @ rate,
        wind=Q @ sol,
        static=Q @ steady,
        phi=system["phi"] @ (cap @ sol),
        psi=stream,
        source=np.stack([rate[:nf].T @ block for block in magnetic["sources"]]),
        rotation=magnetic["P_upper_sheet"].T @ rate[:nf],
        incident=np.pad(impulses, ((0, 0), (2, 0))),
    )
    return report, out


def sequence(root, geometry):
    """Increase current resolution at fixed magnetic degree and load."""
    out = root / geometry
    out.mkdir(exist_ok=True)
    if geometry == "igrf_order":
        system = assembly(root, "igrf", 16, 4, 12, 8)
        levels = [(m, 12, 8) for m in (2, 3, 4)]
    else:
        system = assembly(root, geometry, 16, 2, 20, 12)
        levels = [(2, p, c) for p, c in ((4, 4), (8, 6), (12, 8), (16, 10), (20, 12))]
    runs = []
    for m, cap, closed in levels:
        label = m if geometry == "igrf_order" else cap
        Q = circuits(system, m, cap, closed)
        report, state = responses(system, Q)
        print(
            geometry,
            label,
            np.round(report["energy"], 3),
            np.round(report["old_target_defect"], 4),
            max(report["represented"]),
            max(report["frozen_T"]),
        )
        runs.append(dict(order=m, cap=cap, closed=closed, label=label, **report))
        np.savez(out / f"responses-{label}", **state)
    magnetic = system["magnetic"]
    np.savez(
        out / "volume",
        Q=Q,
        H=magnetic["H"],
        toroidal=magnetic["toroidal"],
        source=magnetic["sources"],
        moment=system["moments"],
        n=system["basis"].n,
        F=magnetic["F"],
        external=system["incident"],
    )
    energy = np.array([r["energy"] for r in runs])
    increments = np.diff(energy, axis=0)
    if np.any(increments < -1e-10 * energy[-1]):
        raise ArithmeticError("Nested projection lost energy.")
    result = dict(
        cases="10 nT sectoral jumps m=1 and m=2, 1 kV compatible switches m=1 and m=2",
        energy="half the H norm squared, J for jumps and J/s^2 for switches",
        old_target_defect="dual H norm of omitted upper voltage / H norm of response",
        wind_MW="east and west, closed, global, load and supplied",
        relative_increments=(increments / energy[-1]).tolist(),
        runs=runs,
    )
    (out / "nested.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def ramp(H, F, D, e, voltage):
    """Shift the same magnetic and electric pulse between snapshots.

    The scalar voltage impulse and incident field increment drive
    the two channels together. The surface stream supplies the
    curl of the incident electric field. A 0.2 s ramp sits between
    samples at 0 and 4 s. Both coarse magnetic histories are equal.
    """
    histories = {
        "resolved": ([0, 1.9, 1.9, 2.1, 2.1, 4], [0, 0, 0, 1, 1, 1], [0, 0, 5, 5, 0, 0]),
        "averaged": ([0, 4], [0, 1], [0.25, 0.25]),
        "sampled": ([0, 4], [0, 1], [0, 0]),
    }
    states = {}
    for name, (t, magnetic, electric) in histories.items():
        result = gap_linkage_evolution(
            H,
            F,
            D,
            t,
            np.outer(e, magnetic),
            np.outer(voltage, electric),
            [4.0],
            initial_amplitudes=np.zeros(len(H)),
        )
        states[name] = result["amplitudes"][:, 0]
    ref = states.pop("resolved")
    return {name: float(np.sqrt(power(x - ref, H) / power(ref, H))) for name, x in states.items()}


def reference_moments(top, order, size, current):
    """Integrate the prescribed radial current and both line measures.

    The two line densities couple only to the common rim value.
    Perform the longitude integrals before the profile projection.
    Use the same area gauge, including for a small net imbalance.
    """
    from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles

    columns = len(top["sheet_weight"]) // 2
    area = top["area"]
    j = (top["jr"].T @ current) * area[:, None]
    line = (top["sheet_current"].T @ current) * top["sheet_weight"][:, None]
    rim = sum(np.split(line, 2))
    total = rim.sum(axis=0) + j.sum(axis=0)
    j -= (area / area.sum())[:, None] * total
    tau, branch = top["tau"][::columns], top["branch"][::columns]
    longitude = top["longitude"][:columns]
    values = []
    for m in range(order + 1):
        profiles, _ = _load_profiles(m, size, tau, branch)
        profiles *= (1 - tau**2) ** (m / 2)
        for trig in (np.cos, np.sin) if m else (np.cos,):
            phase = trig(m * longitude)
            projection = profiles @ np.einsum("j,ijk->ik", phase, j.reshape(len(tau), columns, -1))
            if m:
                projection[0] += phase @ rim
            values.append(projection)
    return np.vstack(values)


def trajectory(root, geometry):
    """Check the exponential evolution on a small projected system."""
    system = assembly(root, geometry, 6, 2, 4, 4)
    Q = circuits(system, 2, 4, 4)
    report = time_checks(system, Q, Q.T @ system["ion"] @ Q, Q.T @ system["wind"])
    output = json.dumps(report, indent=2, allow_nan=False)
    (root / geometry / "time.json").write_text(output + "\n")
    print(output)


def time_checks(system, Q, ion, wind):
    """Test a circuit basis with its effective lower work and wind."""
    magnetic = system["magnetic"]
    H = Q.T @ magnetic["H"] @ Q
    F = Q.T @ magnetic["F"]
    cap = Q[: len(system["items"])]
    load = cap.T @ system["load"] @ cap
    D = ion + load
    static = np.linalg.solve(D, wind)
    report = dict()
    for name, omega in zip(("east", "west"), R.OMEGA, strict=True):
        sol = np.linalg.solve(D + 1j * omega * H, wind)
        correction = sol - static
        errors = []
        for step in (8, 4, 2, 1):
            times = np.arange(0, 161, step, dtype=float)
            phase = np.exp(1j * omega * times)
            force = np.real(np.outer(wind, phase))
            result = gap_linkage_evolution(
                H,
                F,
                D,
                times,
                np.zeros((F.shape[1], len(times))),
                force,
                times,
                initial_amplitudes=sol.real,
            )
            delta = result["amplitudes"] - np.real(np.outer(sol, phase))
            error = np.sqrt(
                power(delta, H).mean() / power(np.real(np.outer(correction, phase)), H).mean()
            )
            errors.append(float(error))
        # Integrate delivered work and losses through each segment.
        # Sample the actual linearly interpolated drive, including
        # the short transients at slope changes.
        t = np.arange(0.0, 17.0, 4)
        force = np.real(np.outer(wind, np.exp(1j * omega * t)))
        budget = []
        for points in (8, 16):
            x, w = np.polynomial.legendre.leggauss(points)
            offsets = 2 * (x + 1)
            times = np.r_[np.ravel(t[:-1, None] + np.r_[0, offsets]), t[-1]]
            result = gap_linkage_evolution(
                H,
                F,
                D,
                t,
                np.zeros((F.shape[1], len(t))),
                force,
                times,
                initial_amplitudes=sol.real,
            )
            energy = result["energy"][:: points + 1]
            y = result["amplitudes"][:, :-1].reshape(len(H), len(t) - 1, points + 1)[:, :, 1:]
            values = force[:, :-1, None] + np.diff(force)[:, :, None] * (offsets / 4)
            work = np.sum(y * values, axis=0) @ (2 * w)
            loss = power(y.reshape(len(H), -1), D).reshape(-1, points) @ (2 * w)
            budget.append(
                float(np.max(abs(np.diff(energy) + loss - work) / np.maximum(loss, abs(work))))
            )
        report[name] = dict(
            sampling=errors, ratio=(np.array(errors[:-1]) / errors[1:]).tolist(), budget=budget
        )
    # Recalibrate the generator from simultaneous sheet data.
    # For a scalar speed factor s, A -> A/s and phi -> s phi.
    # The magnetic current, H and F stay fixed.
    speeds = {}
    J = system["J"] @ cap
    measured_J = reference_moments(system["boundary"], system["order"], system["size"], cap)
    report["reference_moments"] = float(np.linalg.norm(measured_J - J) / np.linalg.norm(J))
    report["minimum_load_eigenvalue_over_peak_diagonal"] = float(
        eigvalsh(load)[0] / np.max(load.diagonal())
    )
    A = system["K"]
    magnetic_input = system["incident"][:, 0]
    voltage = Q.T @ system["switch"][:, 0]
    for speed in (0.5, 1.0, 2.0):
        errors = []
        for omega in (0.0, *R.OMEGA):
            rhs = wind + voltage - 1j * omega * (F @ magnetic_input)
            ref = np.linalg.solve(D + 1j * omega * H, rhs)
            current = measured_J @ ref
            measured = system["phi"] @ (cap @ ref)
            adapted = cho_solve(cho_factor(A / speed), current)
            calibrated = rhs - J.T @ (measured - adapted)
            load_new = J.T @ cho_solve(cho_factor(A / speed), J)
            state = np.linalg.solve(ion + load_new + 1j * omega * H, calibrated)
            errors.append(float(np.sqrt(power(state - ref, H) / power(ref, H))))
        speeds[str(int(speed * 1000))] = errors
    report["calibration"] = speeds
    # A pure magnetic jump preserves linkage with no voltage
    # impulse. Start from the stationary real wind state.
    e = magnetic_input
    initial = static.real
    state = gap_linkage_evolution(
        H,
        F,
        D,
        [0, 0],
        np.column_stack((e * 0, e)),
        np.zeros((len(H), 2)),
        [0],
        initial_amplitudes=initial,
    )
    after = state["amplitudes"][:, 0]
    change = state["energy"][0] - 0.5 * power(initial, H)
    work = -0.5 * (after + initial) @ F @ e
    report["jump_work"] = float(abs((change - work) / work))
    report["jump_linkage"] = float(norm(H @ (after - initial) + F @ e) / norm(F @ e))
    report["ramp"] = ramp(H, F, D, e, voltage * (RM**2 * 1e-8 / 2000))
    return report


def archive(root, destination):
    """Collect independent checks, retaining every refinement level."""
    record = dict(
        wind="180 s east and west, in that order",
        response="winds, then m=1,2 magnetic jumps and m=1,2 voltage switches",
        reference_speed_km_s=1000,
        magnetic_and_lower_degree=16,
        load_degree=44,
        load_order=dict(dipole=2, igrf=8),
        trajectory="degree 6, order 2, cap and closed 4, steps 8,4,2,1 s",
        calibration="steady, east and west, indexed by speed in km/s",
        budget="relative work defect, 8 and 16 Gauss points per interval",
        footprint="north quarter-turn arc rms, paired and fixed lower degree",
    )
    for name in ("dipole", "igrf", "igrf_order"):
        groups = ["nested", "ribbons"]
        if name != "igrf_order":
            groups += ["energy", "time"]
        record[name] = {
            key: json.loads((root / name / f"{key}.json").read_text()) for key in groups
        }
    for degree in (112, 128):
        record[f"footprint_{degree}"] = json.loads((root / f"footprint-{degree}.json").read_text())
    destination.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    stage, folder, geometry = sys.argv[1:]
    if stage == "sequence":
        sequence(Path(folder), geometry)
    elif stage == "time":
        trajectory(Path(folder), geometry)
    elif stage == "archive":
        archive(Path(folder), Path(geometry))
    else:
        raise ValueError(stage)
