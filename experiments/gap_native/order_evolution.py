"""Test algebraic elimination of currents with zero magnetic projection.

Use field-aligned amplitudes and total lower magnetic harmonics as
linkage coordinates. The part of a continuous sheet stream invisible
to these harmonics satisfies instantaneous resistive equations. Hall
coupling makes this a nonsymmetric elimination. The wind drives both
sets of equations.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import (
    block_diag,
    cho_factor,
    cho_solve,
    eigvalsh,
    lu_factor,
    lu_solve,
    solve,
    solve_triangular,
    svd,
    svdvals,
)

from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as T
from experiments.gap_native import lower_igrf as I
from experiments.gap_native import operators as O
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_dipole as R
from experiments.gap_native.igrf_pairing import RI, RM
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import current_free_basis, gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution


def eliminate(projection, sheet_work, wind):
    """Return the sheet lift, wind offset and reduced lower equations.

    projection maps [free FAC, sheet] to total lower rotational
    coefficients. The sheet columns come last. Supply their count
    through the stream block of projection. Work has units W per
    pair of amplitudes. The wind is work per amplitude.
    """
    fac, stream = projection
    n, p = fac.shape
    scale = 1 / np.sqrt(sheet_work.diagonal()[p:])
    U, singular, V = svd(stream * scale, full_matrices=True)
    if len(singular) != n or singular[-1] <= singular[0] * max(stream.shape) * np.finfo(float).eps:
        raise ValueError("The sheet does not span the retained lower magnetic harmonics.")
    inverse = (scale[:, None] * V[:n].T / singular) @ U.T
    X = np.zeros((len(sheet_work), p + n))
    X[:p, :p] = np.eye(p)
    X[p:, :p] = -inverse @ fac
    X[p:, p:] = inverse
    Z = scale[:, None] * V[n:].T
    # Write y = X x + Z a, with zeros above Z. Projecting on
    # Z removes every linkage term, including the external field.
    offset = np.zeros_like(wind)
    if Z.shape[1]:
        rows = Z.T @ sheet_work[p:]
        factor = lu_factor(rows[:, p:] @ Z)
        X[p:] -= Z @ lu_solve(factor, rows @ X)
        offset[p:] = Z @ lu_solve(factor, Z.T @ wind[p:])
    D = X.T @ sheet_work @ X
    drive = X.T @ (wind - sheet_work @ offset)
    return X, offset, D, drive, singular


def small_system(root, geometry):
    """Use the same magnetic and upper spaces as the time benchmark."""
    n, m, c, p = 6, 2, 4, 4
    if geometry == "dipole":
        system = C.assembly(root, geometry, n, m, p, c)
        items = system["items"]
        cols, rows = 16, 40
        caps = G.gap_cap_footprints(R.FIELD, items, RI, RM, rows, cols)
        parts, lines = G.gap_shell_quadrature(R.FIELD, items, RI, RM, RI, caps, rows)
        free = current_free_basis(system["net"])
        B.compact(parts, lines, free, 1.0)
        sections = zip(parts, I.chart(parts, lines, (parts, lines), 10), strict=True)
        sheet = I.sheet_integrals(system["basis"], free, sections, 10, 2)
        return system, sheet
    if geometry != "igrf":
        raise ValueError(geometry)
    base = root / "r24"
    basis = SHBasis(n, n)
    items = gap_current_items(m, c, p)
    full = gap_current_items(S.FAC, S.CLOSED, S.CAP)
    ids = np.array([full.index(item) for item in items])
    _, net, K, phi, _, load, H, inner, outer, _ = I.magnetic_terms(
        base, n, ids, base / "load-8-44.npz"
    )
    with np.load(base / "signed-64-64.npz") as raw:
        top = {key: raw[key] for key in ("tau", "longitude", "area", "branch", "sheet_weight")}
        top.update(jr=raw["jr"][ids], sheet_current=raw["sheet_current"][ids])
    x = top["tau"] * top["branch"]
    g = np.column_stack([1000 * O.compatible_pattern(x, top["longitude"], j) for j in (1, 2)])
    drive = np.pad(-top["jr"] @ (top["area"][:, None] * g), ((0, len(basis.n)), (0, 0)))
    jumps = np.zeros((len(basis.n), 2))
    for j in (1, 2):
        jumps[np.flatnonzero((basis.n == j) & (basis.m == j))[0], j - 1] = 1e-8
    F = (4 * np.pi * RM**2 / MU0) * outer
    system = dict(
        items=items,
        net=net,
        basis=basis,
        load=load,
        K=K,
        phi=phi,
        J=K @ phi,
        order=8,
        size=44,
        boundary=top,
        switch=drive,
        incident=jumps,
        magnetic=dict(H=H, F=F, P_inner=inner, P_outer=outer),
    )
    return system, I.lower_work(system, 40, 48, 10, 6)


def trajectory(root, geometry):
    """Test full equations, linkage and power after lifting."""
    system, (Q, ion, belt, wind, _) = small_system(root, geometry)
    nf = len(system["items"])
    p = nf - 1
    B0 = block_diag(Q[:nf, :p], np.eye(len(system["basis"].n)))
    projection = Q[nf:, :p], Q[nf:, p:]
    lift, offset, work, source, singular = eliminate(projection, ion, wind)
    # Normalize only the reduced magnetic coordinates.
    magnetic = system["magnetic"]
    norms = np.sqrt(C.power(B0, magnetic["H"]))
    B0 /= norms
    lift /= norms
    work /= np.outer(norms, norms)
    source /= norms
    H = B0.T @ magnetic["H"] @ B0
    F = B0.T @ magnetic["F"]
    V = B0.T @ system["switch"]
    raw = Q.T @ magnetic["H"] @ Q
    D = ion + Q[:nf].T @ system["load"] @ Q[:nf]
    reduced = work + B0[:nf].T @ system["load"] @ B0[:nf]
    report = C.time_checks(system, B0, work, source)
    report.update(
        full=len(ion),
        linkage=len(H),
        singular_ratio=singular[-1] / singular[0],
        projection=np.linalg.norm(Q @ lift - B0) / np.linalg.norm(B0),
        coercivity=float(eigvalsh((work + work.T) / 2)[0]),
        reconstruction=[],
        budget=[],
        switches=[],
        impulses=[],
    )
    for omega in (0, *R.OMEGA):
        scale = np.sqrt(D.diagonal())
        target = solve((D + 1j * omega * raw) / np.outer(scale, scale), wind / scale) / scale
        x = solve(reduced + 1j * omega * H, source)
        y = lift @ x + offset
        report["reconstruction"].append(
            float(np.sqrt(C.power(y - target, ion) / C.power(target, ion)))
        )
        report["budget"].append(float(abs(np.vdot(y, wind).real / C.power(y, D) - 1)))
    # A jump of e or a voltage impulse has no direct component
    # along the null currents. Test both longitude orders with
    # a nonzero initial wind. A voltage step changes the rate.
    e = system["incident"]
    increments = np.column_stack((-F @ e, V))
    X = cho_solve(cho_factor(H), increments)
    delivered = np.column_stack((-magnetic["F"] @ e, system["switch"]))
    report["impulses"] = (
        C.norm(raw @ (lift @ X) - Q.T @ delivered) / C.norm(Q.T @ delivered)
    ).tolist()
    n = system["basis"].n
    change = (n * (n + 1) / RI)[:, None] * (magnetic["P_inner"].T @ B0 @ X[:, :2]) + (RI / RM) ** (
        n - 1
    )[:, None] * e
    report["frozen_T"] = C.norm(change).tolist()
    t = np.array([0.0, 1.0, 1.0, 2.0])
    zero = np.zeros((len(n), len(t)))
    for i in range(2):
        initial = solve(reduced, source.real)
        force = source.real[:, None] + np.outer(V[:, i], [0, 0, 1, 1])
        result = gap_linkage_evolution(
            H, F, reduced, t, zero, force, [1.0, 2.0], initial_amplitudes=initial
        )
        state = result["amplitudes"][:, 0]
        rhs = force[:, 2] - reduced @ state
        report["switches"].append(
            dict(
                state=float(np.linalg.norm(state - initial) / np.linalg.norm(initial)),
                rate=float(np.linalg.norm(rhs - V[:, i]) / np.linalg.norm(V[:, i])),
            )
        )
    # Integrate actual input work and both actual sheet losses
    # following the harmonic wind, including its algebraic part.
    phase = np.exp(1j * R.OMEGA[0] * np.arange(0, 17, 4))
    initial = solve(reduced + 1j * R.OMEGA[0] * H, source).real
    for points in (8, 16):
        a, w = np.polynomial.legendre.leggauss(points)
        t = np.arange(0.0, 17.0, 4.0)
        times = np.r_[np.ravel(t[:-1, None] + np.r_[0, 2 * (a + 1)]), t[-1]]
        result = gap_linkage_evolution(
            H,
            F,
            reduced,
            t,
            np.zeros((len(n), len(t))),
            np.outer(source, phase).real,
            times,
            initial_amplitudes=initial,
        )
        factor = np.interp(times, t, phase)
        y = lift @ result["amplitudes"] + np.outer(offset, factor).real
        supply = (y * np.outer(wind, factor).real).sum(axis=0)
        loss = C.power(y, D)
        sample = (supply - loss)[:-1].reshape(4, -1)[:, 1:]
        energy = result["energy"][:: points + 1]
        error = np.diff(energy) - sample @ (2 * w)
        report.setdefault("physical_budget", []).append(float(max(abs(error)) / (4 * max(loss))))
    print(geometry, report)
    (root / f"time-{geometry}.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


def coverage(root):
    """Measure the rank of the stream map in the sheet work norm."""
    base = root / "r24"
    nf = len(gap_current_items(S.FAC, S.CLOSED, S.CAP))
    count = nf - 1
    Q = np.load(base / "Q.npy", mmap_mode="r")[nf:, count:]
    D = np.load(base / "D.npy", mmap_mode="r")[count:, count:]
    results = {}
    norm = SHBasis(S.N, S.N).n
    weight = np.sqrt(4 * np.pi * RI**2 * norm * (norm + 1) / (2 * norm + 1))
    for order in (8, 10, 12):
        stop = (2 * order + 1) * (3 * S.SLOPE + 1) - 1
        W = D[:stop, :stop]
        # Use only the dissipative (symmetric) part for this norm.
        factor = np.linalg.cholesky((W + W.T) / 2)
        P = weight[:, None] * Q[:, :stop]
        values = svdvals(solve_triangular(factor, P.T, lower=True).T)
        results[order] = dict(
            minimum=values[-1],
            maximum=values[0],
            ratio=values[-1] / values[0],
            amplification=values[0] / values[-1],
        )
    print(results)
    (root / "coverage.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


def full_winds(root):
    """Recover the largest harmonic state through the reduced load."""
    base = root / "r24"
    nf = len(gap_current_items(S.FAC, S.CLOSED, S.CAP))
    p = nf - 1
    Q = np.load(base / "Q.npy")
    ion = np.load(base / "D.npy", mmap_mode="r")
    wind = np.load(base / "wind.npy")
    Y, offset, work, source, singular = eliminate((Q[nf:, :p], Q[nf:, p:]), ion, wind)
    B0 = block_diag(Q[:nf, :p], np.eye(len(Q) - nf))
    # Measure field errors in magnetic, and current errors in
    # dissipative, norms. They have different units and conditioning.
    system = S.restrict(base, S.FAC, S.LOWER, S.LOAD, S.DEGREE)
    H = B0.T @ system["H"] @ B0
    work[:p, :p] += Q[:nf, :p].T @ system["upper"] @ Q[:nf, :p]
    F = (4 * np.pi * RM**2 / MU0) * (B0.T @ system["outer"])
    del system
    with np.load(root / "d48" / "currents.npz") as data:
        keep = np.flatnonzero(np.count_nonzero(Q[:nf, :p], axis=1) == 1)
        if not np.array_equal(Q[keep, :p], np.eye(p)):
            raise ArithmeticError("Unexpected current coordinates.")
        y = np.vstack((data["field"][keep], data["stream"]))
    sol = []
    scale = np.sqrt(work.diagonal())
    for omega in R.OMEGA:
        sol.append(solve((work + 1j * omega * H) / np.outer(scale, scale), source / scale) / scale)
    x = np.column_stack(sol)
    physical = Y @ x + offset[:, None]
    error = np.sqrt(C.power(y - physical, ion) / C.power(y, ion))
    z = np.vstack((y[:p], Q[nf:] @ y))
    magnetic = np.sqrt(C.power(z - x, H) / C.power(z, H))
    # Decay quotients of the symmetric loss. These bound the
    # instantaneous energy decay, not the Hall eigenfrequencies.
    weight = np.sqrt(H.diagonal())
    norm = np.outer(weight, weight)
    decay = eigvalsh(0.5 * (work + work.T) / norm, H / norm)
    n, m = SHBasis(S.N, S.N).n, SHBasis(S.N, S.N).m
    take = [np.flatnonzero((n == j) & (m == j))[0] for j in (1, 2)]
    delta = (
        solve(H / norm, (-1e-8 * F[:, take]) / weight[:, None], assume_a="pos") / weight[:, None]
    )
    report = dict(
        full=len(Q.T),
        linkage=len(H),
        singular_ratio=singular[-1] / singular[0],
        wind_work_error=error.tolist(),
        wind_magnetic_error=magnetic.tolist(),
        symmetric_rates_per_s=[decay[0], decay[-1]],
        jump_J=(C.power(delta, H) / 2).tolist(),
        jump_loss_W=C.power(delta, work).tolist(),
        jump_relative_projection=(
            C.norm(Q @ (Y @ delta) - B0 @ delta) / C.norm(B0 @ delta)
        ).tolist(),
    )
    print(report)
    (root / "full.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def wind_correction(root, orders):
    """Compare the wind responses relative to induction alone.

    Embed each magnetic field in the largest space. Subtract
    its own instantaneous steady solution before differencing.
    This includes the steady change from adding current modes.
    """
    base = root / "r24"
    system = S.restrict(base, max(orders), S.LOWER, S.LOAD, S.DEGREE)
    nf = system["nf"]
    H = system["H"]
    Q = system["Q"]
    free = Q[:nf, : nf - 1]
    D = np.load(base / "D.npy")
    D[: nf - 1, : nf - 1] += free.T @ system["upper"] @ free
    force = np.load(base / "wind.npy")
    del system
    scale = np.sqrt(D.diagonal())
    D /= scale
    D /= scale[:, None]
    source = np.column_stack((force.real, force.imag)) / scale[:, None]
    previous = None
    levels = []
    for order in orders:
        count = len(gap_current_items(order, S.CLOSED, S.CAP))
        cols = np.r_[: count - 1, nf - 1 : len(D)]
        state = solve(D[np.ix_(cols, cols)], source[cols]) / scale[cols, None]
        steady = Q[:, cols] @ (state[:, 0] + 1j * state[:, 1])
        with np.load(root / f"m{order}" / "currents.npz") as data:
            field = data["field"]
        periodic = np.zeros((len(H), 2), complex)
        periodic[:count] = field[:count]
        periodic[nf:] = field[count:]
        change = periodic - steady[:, None]
        norm2 = C.power(change, H)
        level = dict(
            order=order, fraction_of_periodic=np.sqrt(norm2 / C.power(periodic, H)).tolist()
        )
        if previous is not None:
            level["relative_step"] = np.sqrt(C.power(change - previous, H) / norm2).tolist()
        levels.append(level)
        previous = change
    print(levels)
    (root / "correction.json").write_text(json.dumps(levels, allow_nan=False, indent=2) + "\n")


def impulses(root, name="d48"):
    """Evaluate the two jumps and switches on the resolved space.

    The source acts on magnetic coordinates alone. Surjectivity
    of the lower projection lets us solve directly there. Save
    only the wind columns of the finite local ionospheric current.
    """
    base = root / "r24"
    folder = root / "driven" / "igrf"
    folder.mkdir(parents=True)
    run = json.loads((root / name / "fields.json").read_text())
    maximum = run["aligned"]
    system = S.restrict(base, maximum, S.LOWER, S.LOAD, S.DEGREE)
    nf = system["nf"]
    n = SHBasis(S.N, S.N).n
    m = SHBasis(S.N, S.N).m
    cap = system.pop("Q")[:nf, : nf - 1].copy()
    Q = block_diag(cap, np.eye(len(n)))
    with np.load(base / "signed-64-64.npz") as data:
        x = data["tau"] * data["branch"]
        g = np.column_stack([1000 * O.compatible_pattern(x, data["longitude"], j) for j in (1, 2)])
        step = -(data["jr"] @ (data["area"][:, None] * g))
    incident = np.zeros((len(n), 6))
    for j in (1, 2):
        incident[np.flatnonzero((n == j) & (m == j))[0], j + 1] = 1e-8
    H = Q.T @ system["H"] @ Q
    F = (4 * np.pi * RM**2 / MU0) * (Q.T @ system["outer"])
    rhs = -F @ incident[:, 2:]
    rhs[: nf - 1, 2:] += cap.T @ step
    scaling = np.sqrt(H.diagonal())
    scaled = H / np.outer(scaling, scaling)
    factor = cho_factor(scaled)
    response = cho_solve(factor, rhs / scaling[:, None]) / scaling[:, None]
    field = Q @ response
    with np.load(root / name / "currents.npz") as wind:
        current, stream = wind["field"], wind["stream"]
    rate = np.column_stack((current * (1j * R.OMEGA), field))
    lower = system["inner"].T @ rate
    upper = system["outer"].T @ rate + (RM / (n * (n + 1)))[:, None] * incident
    br = (n * (n + 1) / RM)[:, None] * upper
    psi = -cho_solve(cho_factor(system["K"]), system["flux"] @ br) / T.IMPEDANCE**2
    phi = np.pad(system["phi"] @ current[:nf], ((0, 0), (0, 4)))
    sources = np.empty((80, len(rate.T), len(n)), complex)
    for i, block in enumerate(sources):
        block[:] = (
            rate[:nf].T @ np.load(base / f"source-{i}.npy", mmap_mode="r")[:, system["keep"]]
        )
    rotation = system["delta"].T @ rate[:nf]
    np.savez(
        folder / "magnetic",
        rate=rate,
        rotation=rotation,
        source=sources,
        settings=[S.N, maximum, S.CLOSED, S.CAP, 24, 20],
        incident=incident,
    )
    np.savez(
        folder / "solved",
        lower=lower,
        upper=upper,
        wind=current,
        stream=stream,
        incident=incident,
        psi=psi,
        phi=phi,
    )
    # Removing the closing-sheet term recovers the old electric
    # target. Measure its residual in the dual magnetic norm.
    ell = n * (n + 1)
    moments = system["delta"] * (4 * np.pi * ell / (MU0 * RM))
    missing = RM**2 * (cap.T @ moments) @ upper[:, 2:]
    missing = np.pad(missing, ((0, len(n)), (0, 0)))
    wrong = cho_solve(factor, missing / scaling[:, None]) / scaling[:, None]
    residual = H @ response - rhs
    frozen = (ell / RI)[:, None] * lower[:, 2:] + ((RI / RM) ** (n - 1))[:, None] * incident[:, 2:]
    report = dict(
        n=S.N,
        m=maximum,
        c=S.CLOSED,
        p=S.CAP,
        degree=max(run.get("cap_slopes", S.SLOPE), run.get("belt_slopes", S.SLOPE)),
        order=run["lower"],
        loads=[S.LOAD, S.DEGREE],
        energy_J=(C.power(response, H) / 2).tolist(),
        linkage=(C.norm(residual / scaling[:, None]) / C.norm(rhs / scaling[:, None])).tolist(),
        frozen_T=C.norm(frozen).tolist(),
        old_target_defect=np.sqrt(C.power(wrong, H) / C.power(response, H)).tolist(),
    )
    # Hold both sheets fixed. The net-current pivot is independent
    # of order, so truncating the FAC columns gives nested spaces.
    # Magnetic orthogonality implies a Pythagorean identity for
    # each increment. It makes no statement about B at one point.
    previous = None
    levels = []
    for order in range(S.FAC, maximum + 1):
        if order == maximum:
            state = response
        else:
            count = len(gap_current_items(order, S.CLOSED, S.CAP)) - 1
            keep = np.r_[:count, nf - 1 : len(H)]
            smaller = cho_factor(scaled[np.ix_(keep, keep)])
            state = np.zeros_like(response)
            s = scaling[keep, None]
            state[keep] = cho_solve(smaller, rhs[keep] / s) / s
        energy = C.power(state, H) / 2
        level = dict(order=order, jump_J=energy[:2].tolist(), switch_J_per_s2=energy[2:].tolist())
        if previous is not None:
            step = C.power(state - previous, H) / 2
            defect = energy - C.power(previous, H) / 2 - step
            level.update(
                fraction=(step / energy).tolist(), orthogonality=(defect / energy).tolist()
            )
        levels.append(level)
        previous = state
    if len(levels) > 1:
        report["levels"] = levels
    print(report)
    (folder / "solution.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "time":
        trajectory(root, *args)
    elif stage == "coverage":
        coverage(root)
    elif stage == "full":
        full_winds(root)
    elif stage == "correction":
        wind_correction(root, list(map(int, args)))
    elif stage == "impulses":
        impulses(root, *args)
    else:
        raise ValueError(stage)
