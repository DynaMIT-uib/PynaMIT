"""Vary longitude order in the IGRF wind experiment.

The label currents, lower stream and passive load are independent
Galerkin spaces. Assemble each at its largest order and restrict
before solving. A single eliminated m=0 item enforces zero net flux
at all cutoffs. Keep magnetic work at degree 16 throughout.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as T
from experiments.gap_native import lower_igrf as I
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import rim_igrf as U
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

N = 16
CAP, CLOSED = 12, 8
FAC, LOWER, LOAD = 10, 12, 12
SLOPE, DEGREE = 20, 48


def load_indices(order, degree, maximum=LOAD, *, max_degree=DEGREE):
    """Select the shared value and the two branch polynomials."""
    if not 0 <= order <= maximum or not 2 <= degree <= max_degree:
        raise ValueError("Assemble the requested upper modes first.")
    # The constant is absent for m=0.
    index = np.arange(2 * degree - 1)
    index[degree:] += max_degree - degree
    return (index + (2 * max_degree - 1) * np.arange(2 * order + 1)[:, None]).ravel()[1:] - 1


def load(base, order, degree):
    """Restrict the potential tests before computing the load."""
    with np.load(base / "surface.npz") as data:
        tests = data["J"]
        maximum = ((len(tests) + 1) // (2 * DEGREE - 1) - 1) // 2
        ids = load_indices(order, degree, maximum)
        K = data["K"][np.ix_(ids, ids)]
        J = tests[ids]
        del tests
        net = data["net"]
        magnetic = data["magnetic"][ids]
        flux = data["flux"][ids]
    phi = cho_solve(cho_factor(K), J)
    moment = phi.T @ magnetic
    np.savez(base / f"load-{order}-{degree}", K=K, phi=phi, moment=moment, net=net, flux=flux)


def balance_pivot(net):
    """Choose one zonal source shared by all nested current spaces."""
    return np.argmax(abs(net[: len(gap_current_items(0, CLOSED, CAP))]))


def balanced(net):
    """Eliminate the common zonal source of net current."""
    pivot = balance_pivot(net)
    keep = np.delete(np.arange(len(net)), pivot)
    free = np.zeros((len(net), len(keep)))
    free[keep, np.arange(len(keep))] = 1
    free[pivot] = -net[keep] / net[pivot]
    return free


def footprints(base, maximum=FAC):
    """Store the particular sheets before forming dense work arrays."""
    field, reference = fields(fixed_igrf=True)
    rows, columns = 44, 48
    items = gap_current_items(maximum, CLOSED, CAP)
    with np.load(base / "surface.npz") as data:
        free = balanced(data["net"])
    caps = G.gap_cap_footprints(reference, items[:1], RI, RM, rows, columns)
    labels = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, caps, rows)
    parts, lines = next(A.quadratures(field, items[:1], RI, RM, [RI], rows, rows, columns))
    B.traced_sources(
        field, items, (parts, lines), RI, columns, free, U.sheet_factor(field, columns)
    )
    charts = I.chart(parts, lines, labels, SLOPE)
    save_footprints(base, charts, parts, labels)


def save_footprints(base, charts, parts, labels):
    """Store particular currents and geometry for stream refinement."""
    for i, (current, _, piola, phi, error) in enumerate(charts):
        part = parts[i]
        grid = part["grid"]
        np.savez(
            base / f"sheet-{i}",
            theta=grid.theta,
            phi=grid.phi,
            field=part["field"],
            solid_angle=part["solid_angle"],
            x=labels[0][i]["rule"]["x"],
            longitude=phi,
            current=current,
            piola=piola,
            error=error,
        )


def sections(base, first, stop, *, cap_degree=None, rim_slope=1):
    """Read one footprint region at a time."""
    for i in range(first, stop):
        with np.load(base / f"sheet-{i}.npz") as data:
            grid = SphericalGrid(theta=data["theta"], phi=data["phi"])
            part = dict(grid=grid, solid_angle=data["solid_angle"], field=data["field"])
            x = data["x"]
            modes = I.stream_modes(
                x, np.full(x.size, i in (1, 2)), SLOPE, cap_degree=cap_degree, rim_slope=rim_slope
            )
            yield part, (data["current"], modes, data["piola"], data["longitude"], data["error"])


def work(base, first=0, stop=4, order=LOWER, *, cap_degree=None, rim_slope=1):
    """Assemble the ionospheric work independently of the load."""
    with np.load(base / "surface.npz") as data:
        free = balanced(data["net"])
    regions = sections(base, first, stop, cap_degree=cap_degree, rim_slope=rim_slope)
    Q, D, belt, force, errors = I.sheet_integrals(
        SHBasis(N, N), free, regions, SLOPE, order, first=first, cap_degree=cap_degree
    )
    # The FAC rows represent the same coordinates on every
    # part. Only the lower projection and work are additive.
    if first:
        Q[: len(free)] = 0
    for name, array in (("Q", Q), ("D", D), ("belt", belt), ("wind", force), ("chart", errors)):
        if first:
            previous = np.load(base / f"{name}-{first}.npy", mmap_mode="r")
            if name == "chart":
                array = np.maximum(array, previous)
            else:
                array += previous
            del previous
        np.save(base / (name if stop == 4 else f"{name}-{stop}"), array)


def restrict(base, m, order, load_order, degree):
    """Select the currents and apply the magnetic projection."""
    saved = np.load(base / "Q.npy", mmap_mode="r")
    count = len(saved) - N * (N + 2)
    nf = len(gap_current_items(m, CLOSED, CAP))
    nstream = (1 + 3 * SLOPE) * (1 + 2 * order) - 1
    if not (
        0 < m <= load_order and nf <= count and order > 0 and count - 1 + nstream <= saved.shape[1]
    ):
        raise ValueError("Resolve the requested orders in all three current spaces.")
    cols = np.r_[0 : nf - 1, count - 1 : count - 1 + nstream]
    rows = np.r_[0:nf, count : count + N * (N + 2)]
    Q = saved[np.ix_(rows, cols)]
    keep, net, K, phi, flux, upper, H, inner, outer, delta = I.magnetic_terms(
        base, N, np.arange(nf), base / f"load-{load_order}-{degree}.npz"
    )
    free = Q[:nf, : nf - 1]
    if np.linalg.norm(net @ free) > 1e-12 * np.linalg.norm(net):
        raise ArithmeticError("Unbalanced field-aligned currents.")
    return dict(
        cols=cols,
        Q=Q,
        H=H,
        phi=phi,
        K=K,
        flux=flux,
        upper=upper,
        keep=keep,
        inner=inner,
        outer=outer,
        delta=delta[:nf],
        nf=nf,
    )


def wind_solution(base, folder, m, order, load_order, degree):
    """Solve the two projected wind equations and measure sheet work."""
    system = restrict(base, m, order, load_order, degree)
    Q, H, nf = (system[k] for k in ("Q", "H", "nf"))
    cols = system["cols"]
    # The trace reconstruction reads these large arrays separately.
    del system["K"], system["phi"], system["flux"]
    D = np.load(base / "D.npy", mmap_mode="r")[np.ix_(cols, cols)]
    force = np.load(base / "wind.npy")[cols]
    free = Q[:nf, : nf - 1]
    passive = free.T @ system["upper"] @ free
    D[: nf - 1, : nf - 1] += passive
    inductance = Q.T @ H @ Q
    scale = np.sqrt(D.diagonal())
    # Reversing the wind changes the sign of omega. Both work
    # matrices are real, so one factorization serves both signs.
    matrix = np.empty(D.shape, dtype=complex, order="F")
    matrix.real = D
    np.multiply(inductance, R.OMEGA[0], out=matrix.imag)
    matrix /= scale
    matrix /= scale[:, None]
    rhs = np.column_stack((force, force.conj())) / scale[:, None]
    y = lu_solve(lu_factor(matrix, overwrite_a=True), rhs) / scale[:, None]
    del matrix
    y[:, 1] = y[:, 1].conj()
    error = (D @ y - force[:, None] + 1j * R.OMEGA * (inductance @ y)) / scale[:, None]
    errors = (C.norm(error) / np.linalg.norm(force / scale)).tolist()
    closed = np.load(base / "belt.npy", mmap_mode="r")[np.ix_(cols, cols)]
    total = 0.5e-6 * C.power(y, D)
    supplied = 0.5e-6 * (y.conj().T @ force).real
    loss = 0.5e-6 * C.power(y[: nf - 1], passive)
    report = dict(
        aligned=m,
        lower=order,
        load=load_order,
        degree=degree,
        closed_MW=(0.5e-6 * C.power(y, closed)).tolist(),
        sheet_MW=(total - loss).tolist(),
        load_MW=loss.tolist(),
        balance=(abs(total / supplied - 1)).tolist(),
        residual=errors,
        energy_MJ=(0.25e-6 * C.power(y, inductance)).tolist(),
    )
    if max(errors + report["balance"]) > 1e-9:
        raise ArithmeticError("Wind balance or projected equation failed.")
    folder.mkdir(parents=True)
    np.savez(folder / "currents", field=Q @ y, stream=y[nf - 1 :])
    print(report)
    (folder / "wind.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def traces(base, folder):
    """Evaluate the full upper response and both radial limits."""
    report = json.loads((folder / "wind.json").read_text())
    # Only the projected magnetic current enters the upper trace.
    # The lower stream may use an independent order or local basis.
    nf = len(gap_current_items(report["aligned"], CLOSED, CAP))
    load = base / f"load-{report['load']}-{report['degree']}.npz"
    _, _, K, potential, flux, _, _, inner, outer, delta = I.magnetic_terms(
        base, N, np.arange(nf), load
    )
    with np.load(folder / "currents.npz") as data:
        field = data["field"]
    rate = field * (1j * R.OMEGA)
    upper = outer.T @ rate
    lower = inner.T @ rate
    n = SHBasis(N, N).n
    br = (n * (n + 1) / RM)[:, None] * upper
    phi = potential @ field[:nf]
    jr = flux @ br
    psi = -cho_solve(cho_factor(K), jr) / T.IMPEDANCE**2
    report["load_residual"] = np.linalg.norm(K @ psi * T.IMPEDANCE**2 + jr) / np.linalg.norm(jr)
    np.savez(
        folder / "traces",
        lower=lower,
        upper=upper,
        phi=phi,
        psi=psi,
        rotation=delta[:nf].T @ rate[:nf],
    )
    del K, potential, flux
    with np.load(base / "signed-64-64.npz") as data:
        top = dict(data)
    for key in ("jr", "sheet_current"):
        top[key] = top[key][:nf]
    values = U.radial_limits(
        top, field[:nf].T, np.vstack((phi.T, psi.T)), report["degree"], report["load"], 64, 64
    )
    terms = values["terms"]
    total = terms.sum(axis=1)
    jump = total[:, 1] - total[:, 0]
    report.update(
        jump_mVm=U.rms(jump).tolist(),
        sides_mVm=U.rms(total).tolist(),
        terms_mVm=U.rms(terms).tolist(),
        disagreement_mVm=U.rms(values["other"] - terms[:, :, None]).max(axis=(1, 2, 3)).tolist(),
        flux_residual=(U.rms(values["jump"]) / U.rms(values["flux"]).max(axis=1)).tolist(),
    )
    np.save(folder / "radial", terms)
    print(report["jump_mVm"], report["disagreement_mVm"])
    (folder / "fields.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def pack(root, names, *, driven=False):
    """Embed wind cases in the common bases only for observation."""
    base = root / "r24"
    folder = root / "igrf"
    folder.mkdir()
    reports = [json.loads((root / name / "fields.json").read_text()) for name in names]
    maximum = max(run["aligned"] for run in reports)
    order = max(run["lower"] for run in reports)
    nf = len(gap_current_items(maximum, CLOSED, CAP))
    degrees = [max(run.get("cap_slopes", SLOPE), run.get("belt_slopes", SLOPE)) for run in reports]
    degree = max(degrees)
    splines = {run.get("cap_splines", 0) for run in reports}
    if len(splines) != 1:
        raise ValueError("Observe one cap spline space at a time.")
    size = 2 * len(names)
    field = np.zeros((nf + N * (N + 2), size), complex)
    stream = np.zeros(((2 * order + 1) * (1 + 3 * degree) - 1, size), complex)
    phi = np.zeros((len(load_indices(LOAD, DEGREE)), size), complex)
    psi = np.zeros_like(phi)
    lower = np.zeros_like(field[nf:])
    upper, rotation = np.zeros_like(lower), np.zeros_like(lower)
    for j, (name, run) in enumerate(zip(names, reports, strict=True)):
        path = root / name
        sl = slice(2 * j, 2 * j + 2)
        count = len(gap_current_items(run["aligned"], CLOSED, CAP))
        ids = load_indices(run["load"], run["degree"])
        with np.load(path / "currents.npz") as current, np.load(path / "traces.npz") as data:
            field[:count, sl] = current["field"][:count]
            field[nf:, sl] = current["field"][count:]
            stream[I.active(degree, degrees[j], run["lower"]), sl] = current["stream"]
            phi[ids, sl], psi[ids, sl] = data["phi"], data["psi"]
            lower[:, sl], upper[:, sl] = data["lower"], data["upper"]
            rotation[:, sl] = data["rotation"]
    rate = field * (1j * np.tile(R.OMEGA, len(names)))
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    keep = np.flatnonzero(SHBasis(24, 24).n <= N)
    sources = np.empty((len(rule["radius"]), size, len(keep)), complex)
    for i, block in enumerate(sources):
        block[:] = rate[:nf].T @ np.load(base / f"source-{i}.npy", mmap_mode="r")[:, keep]
    incident = np.zeros_like(upper)
    extra = {}
    if driven:
        path = root / "driven" / "igrf"
        with np.load(path / "magnetic.npz") as d:
            rate = np.column_stack((rate, d["rate"][:, 2:]))
            incident = np.column_stack((incident, d["incident"][:, 2:]))
            rotation = np.column_stack((rotation, d["rotation"][:, 2:]))
            sources = np.concatenate((sources, d["source"][:, 2:]), axis=1)
        with np.load(path / "solved.npz") as d:
            lower = np.column_stack((lower, d["lower"][:, 2:]))
            upper = np.column_stack((upper, d["upper"][:, 2:]))
            phi = np.column_stack((phi, d["phi"][:, 2:]))
            psi = np.column_stack((psi, d["psi"][:, 2:]))
        extra = dict(
            wind_columns=np.arange(size + 4) < size,
            switch_columns=np.array([[size + 2, size + 3]]),
        )
    np.savez(
        folder / "magnetic",
        rate=rate,
        source=sources,
        rotation=rotation,
        incident=incident,
        settings=[N, maximum, CLOSED, CAP, 24, 20],
    )
    np.savez(
        folder / "solved",
        lower=lower,
        upper=upper,
        phi=phi,
        psi=psi,
        incident=incident,
        wind=field,
        stream=stream,
        **extra,
    )
    result = dict(
        n=N,
        m=maximum,
        p=CAP,
        c=CLOSED,
        degree=degree,
        order=order,
        loads=[LOAD, DEGREE],
        names=names,
        runs=reports,
    )
    if any(splines):
        result["cap_splines"] = splines.pop()
    (folder / "solution.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    base = root / "r24"
    if stage == "upper":
        maximum = int(args[0]) if args else FAC
        load_order = int(args[1]) if len(args) > 1 else LOAD
        U.upper(base, 24, maximum, CAP, CLOSED, 64, 64, load_order, DEGREE, 1, nested=True)
    elif stage == "load":
        load(base, *map(int, args))
    elif stage == "footprints":
        footprints(base, *map(int, args))
    elif stage == "work":
        work(base, *map(int, args))
    elif stage == "wind":
        wind_solution(base, root / args[0], *map(int, args[1:]))
    elif stage == "traces":
        traces(base, root / args[0])
    elif stage in ("pack", "driven"):
        pack(root, args, driven=stage == "driven")
    else:
        raise ValueError(stage)
