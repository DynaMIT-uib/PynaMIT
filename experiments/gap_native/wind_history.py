"""Audit one switch-on history for each travelling wind.

Use the matrix exponential from zero magnetic perturbation.
Save the physical complex states and their time derivatives
before reconstructing either sheet. Remove the known temporal
phase only when applying the unit-wind voltage integrals. The
rate is the physical derivative with the same phase removed.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve, expm, solve, solve_triangular

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as T
from experiments.gap_native import lower_igrf as I
from experiments.gap_native import order_energy as E
from experiments.gap_native import rim_igrf as U
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production_magnetic import toroidal_pairing
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

TIMES = (0, 4, 20, 60, 180)


def started(A, forcing, omega, times):
    """Give complex states and physical rates on an integer grid."""
    dt = times[1] - times[0]
    if times[0] != 0 or dt <= 0 or any(t % dt for t in times):
        raise ValueError("Sample the exponential on a uniform base grid starting at zero.")
    step = expm(-A * dt)
    response = np.column_stack([solve(A + 1j * w * np.eye(len(A)), forcing) for w in omega])
    transient = response
    states, rates = [], []
    for time in range(0, max(times) + 1, dt):
        if time in times:
            phase = np.exp(1j * omega * time)
            state = response * phase - transient
            states.append(state)
            rates.append(response * (1j * omega * phase) + A @ transient)
        transient = step @ transient
    return np.column_stack(states), np.column_stack(rates)


def save(root, case):
    """Evolve both wind signs from the same unperturbed state."""
    with np.load(case / "energy.npz") as data:
        A, B, factor = data["A"], data["B"], data["factor"]
    forcing = B[:, 0] + 1j * B[:, 1]
    state, rate = started(A, forcing, OMEGA, TIMES)
    x = solve_triangular(factor.T, state)
    dx = solve_triangular(factor.T, rate)
    phase = np.exp(1j * np.outer(TIMES, OMEGA)).ravel()
    np.savez(root / "trajectory", time=np.repeat(TIMES, 2), phase=phase, x=x, dx=dx)


def currents(root, case, base):
    """Recover local currents and work from the saved magnetic state."""
    with np.load(root / "trajectory.npz") as data:
        phase = data["phase"]
        x, dx = data["x"] / phase, data["dx"] / phase
    with np.load(case / "reduced.npz") as data:
        D, force = data["D"], data["f"]
        lift = data["X"] @ x + data["offset"][:, None]
    Q, H, load, inner, outer = F.magnetic(base)
    nf = len(F.ITEMS)
    n = nf - 1
    field, rate = Q @ x, Q @ dx
    voltage = H @ dx
    scale = np.sqrt(D.diagonal())
    equation = C.norm((D @ x + voltage - force[:, None]) / scale[:, None]) / np.linalg.norm(
        force / scale
    )
    z = np.vstack((x[:n], lift))
    order, degree = 16, 52
    h = n + 2 * (2 * order + 1) - 1
    width = 1 + 3 * degree
    stream = np.zeros((width * (2 * order + 1) - 1, len(x.T)), complex)
    edge, _ = F.local_columns(width, width, order)
    stream[edge] = z[n:h]
    projection = np.zeros_like(x[n:])
    heat = []
    supplied = np.zeros(len(x.T))
    index = width * np.arange(2 * order + 1)[:, None]
    for region in ("south", "belt", "north"):
        with np.load(case / f"{region}.npz") as data:
            slopes = data["X"] @ z + data["offset"][:, None]
        ids = F.profiles(region, degree)[2:]
        stream[(index + ids).ravel() - 1] = slopes
        with np.load(case.parent / f"{region}.npz") as data:
            size = len(F.profiles(region, int(data["degree"])))
            edges, local = F.local_columns(size, len(ids) + 2, order)
            y = np.zeros((len(data["wind"]), len(x.T)), complex)
            y[np.r_[:n, n + edges, n + local]] = np.vstack((z[:h], slopes))
            projection += data["P"] @ y
            supplied += (data["wind"].conj() @ y).real
            work = data["D"]
            heat.append(C.power(y.real, work) + C.power(y.imag, work))
            del work
    # Real plus imaginary phases test the two wind quadratures.
    loss = C.power(x[:n], load)
    storage = np.sum(x.conj() * voltage, axis=0).real
    imbalance = abs(supplied - sum(heat) - loss - storage) / 2
    # Both work and energy vanish at t=0. Report absolute watts
    # there and use local relative errors at positive times.
    balance = 2 * imbalance[2:] / supplied[2:]
    projected = C.norm(projection - x[n:]) / C.norm(x[n:]).max()
    trace = C.norm(z[h:] - voltage[n:]) / C.norm(voltage[n:]).max()
    np.savez(
        root / "current",
        field=field,
        rate=rate,
        stream=stream,
        lower=inner.T @ dx,
        upper=outer.T @ dx,
    )
    report = dict(
        time_s=TIMES,
        columns=["east", "west"],
        equation=equation.tolist(),
        projection=projected.tolist(),
        voltage=trace.tolist(),
        positive_time_balance=balance.tolist(),
        imbalance_W=imbalance.tolist(),
        energy_MJ=(0.25e-6 * C.power(x, H)).tolist(),
        cap_MW=(0.5e-6 * (heat[0] + heat[2])).tolist(),
        closed_MW=(0.5e-6 * heat[1]).tolist(),
        load_MW=(0.5e-6 * loss).tolist(),
        supplied_MW=(0.5e-6 * supplied).tolist(),
        storage_MW=(0.5e-6 * storage).tolist(),
    )
    print(report)
    (root / "current.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def observe(root, base):
    """Prepare the upper stream and the independent volume sources."""
    folder = root / "history" / "igrf"
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(root / "current.npz") as data:
        field, rate, lower, upper, stream = [
            data[k] for k in ("field", "rate", "lower", "upper", "stream")
        ]
    nf = len(F.ITEMS)
    keep, _, K, potential, flux, _, _, _, _, delta = I.magnetic_terms(
        base, 16, np.arange(nf), base / "load-12-48.npz"
    )
    n = SHBasis(16, 16).n
    br = (n * (n + 1) / RM)[:, None] * upper
    psi = -cho_solve(cho_factor(K), flux @ br) / T.IMPEDANCE**2
    phi = potential @ field[:nf]
    np.savez(
        folder / "solved",
        lower=lower,
        upper=upper,
        stream=stream,
        psi=psi,
        phi=phi,
        incident=np.zeros_like(upper),
        wind=field,
    )
    report = dict(n=16, m=12, p=12, c=8, degree=52, order=16, loads=[12, 48])
    (folder / "solution.json").write_text(json.dumps(report) + "\n")
    # For energy, synthesize the real and imaginary parts at
    # each time. Keep the upper and lower sheet mutual terms.
    sources = np.empty((80, len(rate.T), len(n)), complex)
    for i, block in enumerate(sources):
        block[:] = field[:nf].T @ np.load(base / f"source-{i}.npy", mmap_mode="r")[:, keep]
    np.savez(
        folder / "magnetic",
        rate=field,
        rotation=delta.T @ field,
        source=sources,
        settings=[16, 12, 8, 12, 24, 20],
    )
    for i, block in enumerate(sources):
        block[:] = rate[:nf].T @ np.load(base / f"source-{i}.npy", mmap_mode="r")[:, keep]
    np.savez(
        root / "history" / "rates",
        rate=rate,
        rotation=delta.T @ rate,
        keep=keep,
        nf=nf,
        source=sources,
    )


def energy_columns(root):
    """Combine wind states and response increments on fresh shells."""
    source = root / "igrf"
    names = json.loads((source / "cases.json").read_text())
    folder = root / "history" / "combined"
    folder.mkdir(exist_ok=True)

    def group(n, m):
        index = 4 * names.index(f"n{n}u18m{m}")
        return slice(index, index + 4)

    with np.load(source / "magnetic.npz") as data:
        fields = {}
        for name in ("rate", "source", "rotation"):
            values = data[name]
            axis = 1
            values = np.moveaxis(values, axis, -1)
            levels = [values[..., group(16, m)] for m in (12, 14, 16, 18)]
            degrees = [values[..., group(n, 18)] for n in (16, 20, 24)]
            increments = [levels[j] - levels[j - 1] for j in range(1, len(levels))]
            fields[name] = np.moveaxis(np.concatenate(degrees + increments, axis=-1), -1, axis)
        settings = data["settings"]
    n, m, c, p, _, _ = map(int, settings)
    nf = len(gap_current_items(m, c, p))
    keep = np.flatnonzero(SHBasis(n, n).n <= 16)
    with np.load(root / "history" / "igrf" / "magnetic.npz") as data:
        samples = data["rate"].shape[1]
        for key, body in fields.items():
            shape = list(body.shape)
            shape[1] = samples
            extra = np.zeros(shape, complex)
            if key == "rate":
                extra[: len(F.ITEMS)] = data[key][: len(F.ITEMS)]
                extra[nf + keep] = data[key][len(F.ITEMS) :]
            elif key == "rotation":
                extra[keep] = data[key]
            else:
                extra[:, :, keep] = data[key]
            fields[key] = np.concatenate((extra, body), axis=1)
    np.savez(folder / "magnetic", **fields, settings=settings)


def longitude_work(root, columns):
    """Repeat toroidal work on fixed states and matched shells."""
    folder = root / "history" / "combined"
    rule = G.gap_radial_rule(RI, RM, 10, nodes_per_piece=10)
    name = f"work-{columns}"
    ids = [i for i in range(len(rule["radius"])) if not (folder / f"{name}-{i}.npy").exists()]
    ids = ids[:3]
    with np.load(folder / "magnetic.npz") as data:
        _, m, c, p, _, _ = map(int, data["settings"])
        items = gap_current_items(m, c, p)
        x = data["rate"][: len(items), 2 * len(TIMES) :]
    if x.imag.any():
        raise ValueError("Expected real jumps and rate changes.")
    field, base = fields(fixed_igrf=True)
    # Match the 44 cap and 32 closed rows of the original work.
    caps = G.gap_cap_footprints(base, items[:1], RI, RM, 44, columns)
    profile = U.sheet_factor(field, columns)
    radii = rule["radius"][ids]
    shells = A.quadratures(field, items[:1], RI, RM, radii, 44, 32, columns)
    for j, r, shell in zip(ids, radii, shells, strict=True):
        ref = G.gap_shell_quadrature(base, items[:1], RI, RM, r, caps, 32)
        B.traced_sources(field, items, shell, r, columns, x.real, profile)
        work = MU0 * rule["weight"][j] * toroidal_pairing(*shell, ref, r)
        np.save(folder / f"{name}-{j}", work)
        print(columns, j, B.peak_mib())
        if B.peak_mib() > 430:
            break


def response_work(root):
    """Sum orthogonal increments without subtracting large energies."""
    levels = []
    for degree in (16, 20, 24):
        values = json.loads((root / f"n{degree}u18.json").read_text())["levels"]
        energy = {x["m"]: np.array(x["jump_J"] + x["rate_J_s2"]) for x in values}
        levels.append(energy[18])
        if degree == 16:
            changes = {x["m"]: energy[x["m"]] * x["fraction"] for x in values[1:]}
            pairs = [changes[m - 1] + changes[m] for m in (14, 16, 18)]
    return 2 * np.concatenate(levels + pairs)


def energy(root, base, rules):
    """Integrate both magnetic components on each saved state."""
    folder = root / "history" / "combined"
    with np.load(folder / "magnetic.npz") as data:
        state = dict(data)
    expected = 4e6 * np.array(json.loads((root / "current.json").read_text())["energy_MJ"])
    count = len(expected)
    tor = C.power(state["rate"][: len(F.ITEMS), :count], np.load(base / "toroidal.npy"))
    work = response_work(root)
    settings = state["settings"]
    nf = len(gap_current_items(*map(int, settings[1:4])))
    upper_tor = C.power(state["rate"][:nf, count:], np.load(root / "r24" / "toroidal.npy"))
    report = []
    for rows, cols, points in rules:
        groups = E.poloidal(state, points)
        measured = sum(
            np.load(folder / f"energy-{rows}-{cols}-{points}-{i}.npy") for i in range(2 * points)
        )
        response = (measured[count:] + groups[count:].sum(axis=(1, 2))) / work - 1
        check = (measured[count:] - upper_tor) / work
        measured, groups = measured[:count], groups[:count]
        use = expected > 0
        relative = (measured + groups.sum(axis=(1, 2)) - expected)[use] / expected[use]
        report.append(
            dict(
                rule=[rows, cols, points],
                positive_time_relative=relative.tolist(),
                response_relative=response.reshape(-1, 4).tolist(),
                response_toroidal=check.reshape(-1, 4).tolist(),
                toroidal_relative=((measured - tor)[use] / expected[use]).tolist(),
                poloidal_MJ=(0.25e-6 * groups).tolist(),
                toroidal_MJ=(0.25e-6 * measured).tolist(),
                initial_J=float(np.max(abs(measured + groups.sum(axis=(1, 2)))[~use])),
            )
        )
        print(rows, cols, points, relative)
    (root / "history" / "energy.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    stage, directory, archive, *args = sys.argv[1:]
    root = Path(directory)
    base = Path(archive)
    if stage in ("save", "currents", "observe"):
        case = base / "g80" / "c52b52k16"
        base = base / "batch" / "r24"
    if stage == "save":
        save(root, case)
    elif stage == "currents":
        currents(root, case, base)
    elif stage == "observe":
        observe(root, base)
    elif stage == "columns":
        energy_columns(root)
    elif stage == "tor":
        E.toroidal(root / "history" / "combined", *map(int, args))
    elif stage == "work":
        longitude_work(root, int(args[0]))
    elif stage == "energy":
        energy(root, base, np.array(args, int).reshape(-1, 3).tolist())
    else:
        raise ValueError(stage)
