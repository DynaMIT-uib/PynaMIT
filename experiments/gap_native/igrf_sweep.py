"""Check a synthetic wave with the Dong density profile."""

import argparse
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.global_fields import background, regular_field
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.weak_fold import match_fold
from experiments.gap_native.weak_results import compare
from experiments.gap_native.weak_study import COARSE, calculate

ROOT = Path(__file__).resolve().parents[2] / "output/gap-convergence-2026-12-27"


def run(case):
    """Keep the driver, plasma and frequencies fixed."""
    options = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        degree=10,
        rows=42,
        radial=6,
        vacuum_degree=48,
        fast_modes=(7, 4),
        trace_modes=(48, 8),
    )
    degrees = (6, 10, 12, 16, 20, 24, 28, 30, 32)
    if case == "full":
        options.update(degree=32)
    else:
        options.update(surface_modes=(32, 3))
    if case in ("core", "longitude", "order"):
        options.update(degree=16)
        degrees = degrees[3:]
    if case == "large":
        options.update(surface_modes=(44, 3), rows=54, vacuum_degree=64)
        degrees += (36, 40, 44)
    if case == "order":
        options.update(max_order=3)
    chart = match_fold(background("igrf", 48 if case == "longitude" else 24))
    data = calculate(chart, tie_snapshot(), options, degrees=degrees)
    ROOT.mkdir(exist_ok=True, parents=True)
    for n, x in data.items():
        np.savez_compressed(ROOT / f"{case}-{n}.npz", **x)
        print(
            n,
            x["unknowns"][0],
            round(x["build"], 2),
            np.round(x["elimination"], 2),
            x["work"].max(),
            flush=True,
        )


def order_sweep():
    """Separate the effect of azimuthal order on the sheet and volume.

    At n=16 all volume degrees retain their full radial space.
    Keep the cap enrichment, line medium and forcing fixed.
    """
    from experiments.gap_native.angular_maps import map_values, probes
    from experiments.gap_native.global_induction import assemble, condense, diagnose, recover
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.surface_modes import current_trace
    from experiments.gap_native.weak_study import closed_moments

    options = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        degree=16,
        max_order=6,
        rows=42,
        radial=6,
        vacuum_degree=48,
        fast_modes=(7, 4),
        trace_modes=(8, 8),
    )
    model = assemble(
        match_fold(background("igrf", 24)),
        **options,
        speed=0,
        snapshot=tie_snapshot(),
        sample_apex=probes(),
        incoming=smooth_wave,
    )
    space = model["space"]
    phase = np.tile(np.asarray(space["basis"].m), space["radial"] + 1)
    # Spline harmonics use 1 + 2*m phases. The m=0 gauge removes one.
    splines, rem = divmod(len(model["f"]) + 1, 2 * options["max_order"] + 1)
    assert rem == 0
    width = space["low"].shape[1]
    latitude, longitude = np.meshgrid(np.arange(-40, 41, 10), np.arange(0, 360, 15), indexing="ij")
    ground = SphericalGrid(theta=90.0 - latitude.ravel(), phi=longitude.ravel())
    pairs = (
        [(i, i) for i in range(2, 7)]
        + [(i, 6) for i in range(2, 6)]
        + [(6, i) for i in range(2, 6)]
    )
    data = {pair: [] for pair in pairs}
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        system = condense(model, s, return_time=delays(model))
        for (volume, sheet), values in data.items():
            keep = np.ones(len(model["H"]), bool)
            keep[: len(phase)] = phase <= volume
            keep[width + (2 * sheet + 1) * splines - 1 :] = False
            state = recover(*system, keep=keep)
            v = diagnose(model, state, s)
            fac = map_values(model, state, s, longitude_bins=24)
            weak = closed_moments(model, state, s, v["sheet"])
            c = current_trace(model, state)
            B = 1e9 * regular_field(space["trace_basis"], c, ground)
            values.append(dict(**fac, **weak, B=B, work=v["error"], unknowns=keep.sum()))
        del system
        print(period, "s done", flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    for (volume, sheet), values in data.items():
        record = {k: np.stack([x[k] for x in values]) for k in values[0]}
        np.savez_compressed(ROOT / f"orders-{volume}-{sheet}.npz", **record)
    with np.load(ROOT / "orders-6-6.npz") as b:
        for volume, sheet in pairs:
            with np.load(ROOT / f"orders-{volume}-{sheet}.npz") as a:
                d = compare(a, b)
                print(
                    volume,
                    sheet,
                    a["unknowns"][0],
                    a["work"].max(),
                    *[np.round(d[k]["relative"] * 100, 2) for k in ("closed", "cap", "weak", "B")],
                )


def projected_solution(matrix, rhs, trial):
    """Use the same projection on the trial and test functions."""
    form = trial.T @ (matrix @ trial)
    scale = np.sqrt(abs(form.diagonal()))
    x = np.linalg.solve(form / np.outer(scale, scale), (trial.T @ rhs) / scale)
    return trial @ (x / scale)


def angular_trials(model, options, *, complete):
    """Compare nested angular spaces and the even stream control."""
    from scipy.sparse import block_diag, eye, hstack

    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.surface_modes import radial_columns
    from experiments.gap_native.weak_stream import stream_coordinates

    space = model["space"]
    spline = space["sheet_spline"]
    rim = np.sqrt(1 - RI / space["rm"])
    phase = np.tile(np.asarray(space["basis"].m), space["radial"] + 1)
    m = space["low"].shape[1]
    magnetic = eye(m, format="csr")
    sheet = eye(len(model["f"]), format="csr")
    orders = (16, 14, 12, 10, 8, 6, 5) if complete else range(10, 4, -1)
    for order in orders:
        keep = np.ones(m, dtype=bool)
        keep[: len(phase)] = phase <= order
        low = magnetic[:, keep]
        R, E = stream_coordinates(spline, rim, order)
        stream = sheet[:, : R.shape[0]]
        yield "full", order, block_diag((low, stream), format="csr")
        if not complete or order in (16, 10, 6):
            yield "drop", order, block_diag((low, stream @ R), format="csr")
        if complete and order == 16:
            yield "transfer0", order, block_diag((low, hstack((R, E))), format="csr")
    if complete:
        # Keep all sheet orders fixed for these two volume controls.
        for core, count in ((14, 0), (12, 0), (8, 0), (8, 3), (12, 3), (8, 1)):
            volume = radial_columns(space, core, count)
            name = f"green{count}" if count else "shell0"
            yield name, core, block_diag((volume, sheet), format="csr")


def full_order(complete=True):
    """Use all orders through n=16 or the 24-longitude control."""
    from experiments.gap_native.angular_maps import map_values, probes
    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.global_induction import (
        angular_state,
        angular_system,
        assemble,
        condense,
        diagnose,
    )
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.surface_modes import closed_trace_correction, current_trace
    from experiments.gap_native.weak_stream import stream_coordinates
    from experiments.gap_native.weak_study import closed_moments

    name, cols, order = ("sphere", 48, 16) if complete else ("geo", 24, 10)
    folder = ROOT / "igrf-angular"
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        degree=16,
        max_order=order,
        rows=42,
        radial=6,
        vacuum_degree=48,
        fast_modes=(7, 4),
        trace_modes=(8, 8),
    )
    model = assemble(
        match_fold(background("igrf", cols)),
        **options,
        speed=0,
        snapshot=tie_snapshot(),
        sample_apex=probes(),
        incoming=smooth_wave,
    )
    delay = delays(model)
    space = model["space"]
    spline = space["sheet_spline"]
    _, even = stream_coordinates(spline, np.sqrt(1 - RI / space["rm"]), order)
    correction = closed_trace_correction(model, even)
    lat, lon = np.meshgrid(np.arange(-40, 41, 10), np.arange(0, 360, 15), indexing="ij")
    ground = SphericalGrid(theta=90.0 - lat.ravel(), phi=lon.ravel())
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        if complete:
            A, h = angular_system(model, s, delay)
        else:
            A, h, currents, apex, terminal = condense(model, s, return_time=delay)
        for case, n, trial in angular_trials(model, options, complete=complete):
            z = projected_solution(A, h, trial)
            if complete:
                state = angular_state(model, s, delay, z)
            else:
                y = np.r_[-z, 1.0]
                state = dict(
                    z=z,
                    current=[x @ y for x in currents],
                    apex=apex @ y,
                    return_voltage=[v @ y for v in terminal],
                )
            v = diagnose(model, state, s)
            fac = map_values(model, state, s, longitude_bins=24)
            weak = closed_moments(model, state, s, v["sheet"])
            c = current_trace(model, state)
            B = 1e9 * regular_field(space["trace_basis"], c, ground)
            fixed = current_trace(model, state, correction=correction)
            corrected_B = 1e9 * regular_field(space["trace_basis"], fixed, ground)
            np.savez_compressed(
                folder / f"{name}-{case}-{cols}-16-{n}-{period}.npz",
                **fac,
                **{k: w[:, :: cols // 24] for k, w in weak.items()},
                B=B,
                corrected_B=corrected_B,
                c=c,
                z=z,
                unknowns=trial.shape[1],
                work=v["error"],
                joule=v["joule"],
                magnetic=v["magnetic"],
                kinetic=v["kinetic"],
            )
            print(period, case, n, trial.shape[1], v["error"], flush=True)
        if not complete:
            del currents, apex, terminal


def equatorial_study(case):
    """Compare fold regularity, angular order, degree and quadrature.

    All three grids use the same physical input and the same map cells.
    Restrict the full system to n=10, m=8 for the two independent grids.
    Additional short probes have exactly zero work weight.
    """
    from scipy.sparse import eye

    from experiments.gap_native.angular_maps import map_values, probes
    from experiments.gap_native.continuity_return import RM
    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.global_induction import (
        angular_state,
        angular_system,
        assemble,
        diagnose,
    )
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.weak_fold import fold_currents

    cols, rows, cells, degree, order = {
        "equator": (48, 42, 48, 16, 16),
        "equator-coarse": (24, 42, 48, 10, 8),
        "equator-fine": (48, 60, 72, 10, 8),
    }[case]
    options = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        degree=degree,
        max_order=order,
        rows=rows,
        cells=cells,
        radial=6,
        vacuum_degree=48,
        fast_modes=(7, 4),
        trace_modes=(8, 8),
        regular_current=True,
    )
    q = np.arange(1, 13) * 0.00025
    apex = RI / (1 - q**2 * (1 - RI / RM))
    model = assemble(
        background("igrf", cols),
        **options,
        speed=0,
        snapshot=tie_snapshot(),
        sample_apex=np.r_[probes(), apex],
        incoming=smooth_wave,
    )
    delay = delays(model)
    space = model["space"]
    width = space["low"].shape[1]
    count = len(space["sheet_spline"].c)
    phase = np.tile(np.asarray(space["basis"].m), 1 + space["radial"])
    degrees = np.tile(np.asarray(space["basis"].n), 1 + space["radial"])
    folder = ROOT / "igrf-equator"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = [(8, 10)]
    if case == "equator":
        pairs = [(16, 16), (14, 16), (16, 14), (16, 15), (12, 16), (16, 12), *pairs]
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        A, h = angular_system(model, s, delay)
        for m, n in pairs:
            # Keep all cap columns and drop just the chosen volume
            # harmonics and complete Fourier phases of the sheet.
            keep = np.ones(len(h), dtype=bool)
            keep[: len(phase)] = (phase <= m) & (degrees <= n)
            keep[width + (2 * m + 1) * count - 1 :] = False
            z = projected_solution(A, h, eye(len(h), format="csr")[:, keep])
            state = angular_state(model, s, delay, z)
            d = diagnose(model, state, s)
            values = map_values(model, state, s, sample_rim=False)
            residual, j = fold_currents(model, state, s, d["sheet"], q)
            _, near = fold_currents(model, state, s, d["sheet"], q[:6])
            north, south = (x[:, :2] for x in state["current"][:2])
            jump = np.linalg.norm(north + south) / np.linalg.norm(north)
            path = folder / f"{case}-{m}-{n}-{period}.npz"
            np.savez(
                path,
                **values,
                residual=residual,
                j=j,
                near=near,
                work=d["error"],
                jump=jump,
                unknowns=keep.sum(),
                z=z,
            )
            print(path.name, keep.sum(), d["error"], jump, flush=True)


def equatorial_summary():
    """Compare one-sided limits and finite-area maps separately."""
    folder = ROOT / "igrf-equator"

    def rms(x):
        return np.sqrt(np.mean(abs(x) ** 2))

    for period in (60, 10, 5):

        def read(case, m, n, period=period):
            with np.load(folder / f"{case}-{m}-{n}-{period}.npz") as result:
                return dict(result)

        full = read("equator", 16, 16)
        print(
            period,
            "s, residual A, limit pA/m², change on halving q (%)",
            rms(full["residual"]),
            1e12 * rms(full["j"]),
            100 * rms(full["near"] - full["j"]) / rms(full["j"]),
        )
        common = read("equator", 8, 10)
        for name, a, b in [
            ("order", read("equator", 14, 16), full),
            ("degree", read("equator", 16, 14), full),
            ("longitude", read("equator-coarse", 8, 10), common),
            ("quadrature", common, read("equator-fine", 8, 10)),
        ]:
            absolute = []
            for ix in (slice(8, 29), np.r_[0:7, 30:37]):
                area = b["area"][ix]
                scale = np.sqrt(np.average(abs(b["fac"][ix]) ** 2, weights=area))
                change = np.sqrt(np.average(abs(a["fac"][ix] - b["fac"][ix]) ** 2, weights=area))
                absolute.extend((1000 * scale, 100 * change / scale))
            print(name, "closed pA/m², change %, driven pA/m², change %", *np.round(absolute, 5))


def gradient_check(chart, space, spline, order, chi, *, rows, cells):
    """Test the gradient of the compact even stream inside the plasma.

    Reassign the even part f of χ to ψ and add the current generating
    its gradient to the two legs. Test the field obtained from the
    sheet jump against an independent chain rule in (log L, φ).
    The kinetic energy is unchanged because the increment is constant
    along each leg. The interior trace χ + ψ_I is unchanged as well.
    """
    from scipy.sparse import hstack
    from scipy.sparse.linalg import spsolve

    from experiments.gap_native.global_fields import RI, geometry
    from experiments.gap_native.weak_stream import shapes, sheet_stream, stream_coordinates

    rim = np.sqrt(1 - RI / space["rm"])
    R, E = stream_coordinates(spline, rim, order)
    coordinates = spsolve(hstack((R, E), format="csc"), chi)
    moved = E @ coordinates[R.shape[1] :]
    defect = norm = 0.0
    currents = []
    for side in (1, -1):
        leg = geometry(
            chart,
            space["rm"],
            rows,
            cells,
            False,
            side,
            arc_top=space["arc_top"],
            magnetic_labels=True,
        )
        jump = sheet_stream(chart, leg, spline, order) @ moved
        current = np.linalg.solve(leg["sheet"]["jump"], jump[..., None])[..., 0]
        currents.append(current)
        # y² = 1 - RI/L at the foot. Use this same y throughout the leg.
        y = side * np.sqrt(1 - RI / leg["apex"])
        phi = np.radians(leg["label_phi"])
        _, dy, dp = (shapes(spline, y, phi, order) @ moved).T
        df = np.stack((dy * (1 - y**2) / (2 * y), dp), axis=1)
        gradient = (leg["dual"][..., :2] @ df[:, None, :, None])[..., 0]
        field = (leg["H"] @ current[:, None, :, None])[..., 0]
        weight = (leg["weight"][:, None] * leg["area"] * leg["length"])[..., None]
        defect += np.sum(weight * abs(field - gradient) ** 2)
        norm += np.sum(weight * abs(gradient) ** 2)
    mismatch = np.linalg.norm(currents[0] + currents[1])
    scale = np.linalg.norm(currents[0])
    return np.sqrt(defect / norm) if norm else 0.0, mismatch / scale if scale else 0.0


def verify_gradients():
    """Verify the transfer on the three full IGRF solutions."""
    from experiments.gap_native.continuity_return import RM, SEP
    from experiments.gap_native.matched_study import TOP
    from experiments.gap_native.weak_stream import sheet_splines

    chart = match_fold(background("igrf", 48))
    space = dict(rm=RM, arc_top=TOP)
    spline = sheet_splines(space, SEP, COARSE)
    width = (2 * 16 + 1) * len(spline.c) - 1
    for period in (60, 10, 5):
        with np.load(ROOT / "igrf-angular" / f"sphere-full-48-16-16-{period}.npz") as solution:
            chi = solution["z"][-width:]
        print(period, *gradient_check(chart, space, spline, 16, chi, rows=42, cells=48))


def full_summary():
    """Compare physical observables on the same 37 by 24 cells."""
    folder = ROOT / "igrf-angular"
    for name, cols, top in (("sphere", 48, 16), ("geo", 24, 10)):

        def read(prefix):
            fields = ["fac", "area", "weak", "K", "B", "rim", "work", "unknowns"]
            if "-full-" in prefix:
                fields.append("corrected_B")
            values = []
            for period in (60, 10, 5):
                with np.load(folder / f"{prefix}-{period}.npz") as result:
                    values.append({k: result[k] for k in fields})
            return {k: np.stack([d[k] for d in values]) for k in values[0]}

        b = read(f"{name}-full-{cols}-16-{top}")
        print("Relative RMS % for closed FAC, driven FAC, raw B, weak moments")
        for path in sorted(folder.glob(f"{name}-*-{cols}-16-*-60.npz")):
            prefix = path.stem.removesuffix("-60")
            a = read(prefix)
            d = compare(a, b)
            print(
                prefix,
                a["unknowns"][0],
                a["work"].max(),
                *[np.round(d[key]["relative"] * 100, 4) for key in ("closed", "cap", "B", "weak")],
                "pA/m²",
                np.round(d["closed"]["absolute"] * 1000, 4),
            )

            if "corrected_B" in a:
                x = a["corrected_B"].reshape(3, -1)
                y = b["corrected_B"].reshape(3, -1)
                print(
                    "    corrected B %",
                    np.round(100 * np.linalg.norm(x - y, axis=1) / np.linalg.norm(y, axis=1), 5),
                )


def summary():
    """Separate solve, station and broad current errors."""
    basis = SHBasis(48, 8)
    n, m = np.asarray(basis.n), np.asarray(basis.m)
    latitude, longitude = np.meshgrid(np.arange(-40, 41, 10), np.arange(0, 360, 15), indexing="ij")
    ground = SphericalGrid(theta=90.0 - latitude.ravel(), phi=longitude.ravel())

    def field(data, mask):
        return np.stack(
            [1e9 * regular_field(basis, c * mask, ground) for c in data["direct_coefficients"]]
        )

    def percent(x, y):
        return np.round(
            100 * np.linalg.norm(x - y, axis=(1, 2)) / np.linalg.norm(y, axis=(1, 2)), 3
        )

    for first, second in [
        ("full-10", "full-32"),
        ("full-30", "full-32"),
        ("green-32", "full-32"),
        ("core-32", "full-32"),
        ("green-32", "large-32"),
        ("large-32", "large-44"),
        ("large-40", "large-44"),
        ("core-32", "longitude-32"),
        ("core-32", "order-32"),
    ]:
        with np.load(ROOT / f"{first}.npz") as a, np.load(ROOT / f"{second}.npz") as b:
            d = compare(a, b)
            print(first, second, "percent at 60, 10 and 5 s")
            for k in ("closed", "cap", "weak", "B"):
                print(k, np.round(100 * d[k]["relative"], 3))
            print("reciprocal B", percent(a["direct_B"], b["direct_B"]))
            # Complete multiplets give a rotation-invariant band.
            print("reciprocal B through n=8", percent(field(a, n <= 8), field(b, n <= 8)))
    with np.load(ROOT / "large-44.npz") as a:
        print("Output bandwidth only, percent at fixed solution")
        print("44 vs 48", percent(field(a, n <= 44), a["direct_B"]))
        print("m=6 vs 8", percent(field(a, m <= 6), a["direct_B"]))
    with np.load(ROOT / "full-32.npz") as a:
        print("RMS at 216 stations, nT", np.sqrt(np.mean(abs(a["direct_B"]) ** 2, axis=(1, 2))))
        print("Galerkin vs reciprocal trace", percent(a["B"], a["direct_B"]))


MAGNETIC = ROOT.parent / "gap-green-2026-12-28"


def cap_sources(leg, mean, x, sheet):
    """Magnetic sources of one cap, including both ends and its side.

    Use uncondensed geometry, cell means, solved ray coefficients
    (ray, test, case), and ONLY the free stream RI Kχ at the foot.
    The curl of the zero-extended particular field already includes
    the line part at RI and the upper jump. Cancel the artificial
    side current by taking the one-sided I^q limit at the rim.
    """
    from experiments.gap_native.global_fields import RI, _axes

    def frame(grid):
        t, p = np.radians(grid["theta"]), np.radians(grid["phi"])
        e = np.stack((np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)), axis=-1)
        return _axes(e)[2].swapaxes(-1, -2)

    q, w = leg["q"], leg["weight"]
    cols = np.count_nonzero(q == q[0])
    rows = np.flatnonzero(w[::cols] == 0)[:3]
    if len(rows) != 3:
        raise ValueError("Assemble with the near-rim probes.")
    # Extrapolate the line integral from the three closest probes.
    d = q[::cols][rows]
    weights = np.linalg.solve(np.vander(d, increasing=True).T, [1.0, 0.0, 0.0])
    rim = np.zeros_like(q)
    rim.reshape(-1, cols)[rows] = weights[:, None] * 2 * np.pi / cols
    axes = frame(leg)
    foot = frame(leg["sheet"])
    H = axes @ leg["H"]
    tangent = np.cross(H[..., 0], H[..., 1])
    tangent *= np.sign((tangent[:, 0] * foot[..., 0]).sum(axis=-1))[:, None, None]
    ds = leg["length"] / RI
    dl = tangent * (ds / np.linalg.norm(tangent, axis=-1))[..., None]
    current = mean @ x[:, None]
    weighted = w[:, None] * leg["area"] * ds
    dipole = (H @ current) * weighted[..., None, None]
    side = dl[..., None] * current[:, :, 0, None, :] * rim[:, None, None, None]
    xyz = axes[..., 0] * (leg["radius"] / RI)[..., None]
    size = x.shape[-1]
    yield xyz.reshape(-1, 3), dipole.reshape(-1, 3, size), side.reshape(-1, 3, size)
    area = w * leg["sheet"]["area"]
    yield foot[..., 0], None, (foot[:, :, 1:] @ sheet) * area[:, None, None]


def cap_radial_test(volume, top):
    """Fraction of the degree-32 volume projection in p0 and p0,p1.

    Each source supplies Cartesian midpoints, RI h dV, and the two
    log-radius endpoints. Distribute the integrated weak loads by
    actual overlap with each shell. The cap alone is a diagnostic,
    with no sheet stream or closed-line feedback in this test.
    """
    from scipy.sparse import csr_matrix

    from experiments.gap_native.global_fields import _axes
    from experiments.gap_native.surface_modes import radial_projection, solid_profiles
    from pynamit.simulation.electrodynamics.gap_volume import _basis_values

    n = 32
    basis = SHBasis(n, 16)
    take = np.asarray(basis.n) == n
    edges = np.linspace(0, np.log(top), 129)
    loads = np.zeros((128, 2, take.sum(), volume[0][1].shape[-1]), dtype=complex)
    for points, h, limits in volume:
        for start in range(0, len(points), 1000):
            sl = slice(start, start + 1000)
            lo, hi = limits[sl].T
            overlap = np.minimum(hi[:, None], edges[1:]) - np.maximum(lo[:, None], edges[:-1])
            deposit = csr_matrix((np.maximum(0, overlap) / (hi - lo)[:, None]).T)
            r = np.linalg.norm(points[sl], axis=1)
            theta, phi, axes = _axes(points[sl] / r[:, None])
            y, dy = _basis_values(basis, SphericalGrid(theta=theta, phi=phi))
            # ∇(Y u/√r) = r^(-3/2) [rhat Y(u'-u/2) + u ∇ΩY].
            H = (axes @ h[sl]) * r[:, None, None] ** -1.5
            a = y[:, take, None] * H[:, 0, None]
            f = (
                dy[0][:, take, None] * H[:, 1, None]
                + dy[1][:, take, None] * H[:, 2, None]
                - 0.5 * a
            )
            pair = np.stack((a, f), axis=1)
            loads += (deposit @ pair.reshape(len(r), -1)).reshape(loads.shape)
    result = {}
    alpha = n + 0.5
    gram = np.array([2 * n + 1, (n + 1) ** 2 * (1 - top ** (-2 * n - 3)) / (2 * n + 3)])
    for cells in (32, 64, 128):
        r = np.geomspace(1.0, top, cells + 1)
        a, f = loads.reshape(cells, -1, *loads.shape[1:]).sum(axis=1).swapaxes(0, 1) * (
            cells / np.log(top)
        )
        jumps = np.diff(np.pad(-a, ((1, 1), (0, 0), (0, 0))), axis=0)
        u, integral = radial_projection(n, r, jumps, f)
        total = (
            np.sum(jumps.conj() * u, axis=(0, 1)) + np.sum(f.conj() * integral, axis=(0, 1))
        ).real
        # Apply exactly the same load to the two analytic columns.
        p = solid_profiles(np.array([n]), r, 2)[0] * np.sqrt(r[:, None])
        powers = np.array([alpha, alpha + 1])
        area = -np.diff(r[:, None] ** (-powers), axis=0) / powers
        area[:, 1] = (n + 1) * (area[:, 0] - area[:, 1])
        amp = np.einsum("ijk,il->ljk", jumps, p) + np.einsum("ijk,il->ljk", f, area)
        work = (abs(amp) ** 2).sum(axis=1) / gram[:, None]
        result[f"fraction{cells}"] = work.cumsum(axis=0) / total
    return result


def cap_measurement(targets, sources):
    """Independent Cartesian cap field in pT at the RI equator."""
    from kompe.constants import MU0

    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.surface_modes import separated_field, shifted_green, solid_field

    # The targets are unit vectors. Fix c for all pairs in both caps.
    c = max(
        np.max((2 * y / (1 + (y * y).sum(axis=-1))[:, None]) @ targets.T) for y, _, _ in sources
    )
    scale = MU0 * 1e12 / RI
    result = dict(c=c, targets=targets)
    for n in (0, 12, 16):
        series = shifted_green(float(c), n) if n else None
        result[f"field{n}"] = scale * sum(
            separated_field(targets, *load, series) for load in sources
        )
    result["solid16"] = scale * sum(solid_field(targets, *load, 16) for load in sources)
    return result


def magnetic_trials(model, full):
    """Restrict magnetic trial and test spaces together."""
    from kompe.constants import MU0
    from scipy.sparse import csr_matrix, eye

    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.weak_study import degree_mask

    space = model["space"]
    width = space["low"].shape[1]
    ns = len(space["sheet_spline"].c)
    count = space["surface_count"]
    start = space["surface_start"]
    core = space["core"]
    m = np.asarray(space["basis"].m)
    phases = np.r_[
        np.tile(m[core], space["radial"] + 1), np.zeros(space["radial"]), np.tile(m[~core], count)
    ]
    high = np.count_nonzero(~core)
    identity = eye(len(model["H"]), format="csr")
    cases = (
        [(16, 16, 0), (16, 14, 0), (14, 16, 0), (14, 32, 1)]
        + [(16, n, 1) for n in (20, 24, 28, 32)]
        if full
        else [(8, 10, 0)] + [(8, n, j) for n in (28, 32, 36) for j in (1, 2)]
    )
    for order, degree, moments in cases:
        keep = degree_mask(space, degree, len(model["f"]))
        keep[: len(phases)] &= phases <= order
        keep[start + high * moments : start + high * count] = False
        keep[width + (2 * order + 1) * ns - 1 :] = False
        yield f"{order}-{degree}-{moments}", identity[:, keep]
    if full:
        # Prescribe the omitted solid harmonics from χ alone.
        # Their exact all-space Dirichlet norm is 4π per Schmidt mode.
        ix = np.arange(start, start + high)
        trial = identity[:, np.r_[0:start, start + high : len(model["H"])]]
        U = -model["H"][ix, width:] / (4 * np.pi * MU0 * RI)
        col = np.arange(trial.shape[1] - U.shape[1], trial.shape[1])
        yield (
            "sheet",
            trial
            + csr_matrix(
                (U.ravel(), (np.repeat(ix, len(col)), np.tile(col, high))), shape=trial.shape
            ),
        )


def magnetic_study(case):
    """Compare magnetic work and a separated field."""
    from experiments.gap_native.angular_maps import map_values, probes
    from experiments.gap_native.continuity_return import RM
    from experiments.gap_native.global_fields import geometry, medium
    from experiments.gap_native.global_induction import (
        angular_state,
        angular_system,
        assemble,
        current_trial,
        diagnose,
    )
    from experiments.gap_native.matched_study import delays, smooth_wave
    from pynamit.simulation.electrodynamics.gap_tubes import _direction

    full = case == "magnetic"
    cols, rows, cells = {
        "magnetic": (48, 42, 48),
        "magnetic-ref": (48, 42, 48),
        "magnetic-coarse": (32, 42, 48),
        "magnetic-fine": (48, 60, 72),
    }[case]
    options = dict(
        grid_options("cap6"),
        sheet_panels=COARSE,
        degree=16 if full else 10,
        max_order=16 if full else 8,
        rows=rows,
        cells=cells,
        radial=6,
        vacuum_degree=48,
        fast_modes=(7, 4),
        regular_current=True,
        surface_modes=(32, 1) if full else (36, 2),
        surface_kernel="free_space",
    )
    chart = background("igrf", cols)
    snapshot = tie_snapshot()
    model = assemble(
        chart, **options, speed=0, snapshot=snapshot, sample_apex=probes(), incoming=smooth_wave
    )
    delay = delays(model)
    MAGNETIC.mkdir(parents=True, exist_ok=True)
    states = []
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        A, h = angular_system(model, s, delay)
        for name, trial in magnetic_trials(model, full):
            z = projected_solution(A, h, trial)
            state = angular_state(model, s, delay, z)
            d = diagnose(model, state, s)
            values = map_values(model, state, s, sample_rim=False)
            north, south = (x[:, :2] for x in state["current"][:2])
            jump = np.linalg.norm(north + south) / np.linalg.norm(north)
            np.savez(
                MAGNETIC / f"{case}-{name}-{period}.npz",
                **values,
                z=z,
                work=d["error"],
                jump=jump,
                magnetic=d["magnetic"],
                joule=d["joule"],
                unknowns=trial.shape[1],
            )
            print(period, name, trial.shape[1], d["error"], jump, flush=True)
            if full and name in ("16-16-0", "16-14-0", "14-16-0", "16-32-1"):
                states.append((period, name, state))
    if not full:
        return
    # Recreate only the raw cap geometry after solving. The usual
    # condensed model need not store all Cartesian source arrays.
    chart = match_fold(chart, regular_current=True)
    zero = np.zeros((1, cols))
    targets = _direction(chart, 1, zero + 1, zero)[0][0]
    chi = np.column_stack([v["z"][-len(model["f"]) :] for _, _, v in states])
    sources = []
    volume = []
    baseline = [i for i, (_, label, _) in enumerate(states) if label == "16-16-0"]
    for k, side in enumerate((1, -1), 2):
        leg = geometry(
            chart,
            RM,
            rows,
            cells,
            True,
            side,
            sample_apex=probes(),
            arc_top=options["arc_top"],
            flux_modes=options["flux_modes"],
            separatrix=options["separatrix"],
        )
        line = medium(leg, snapshot=snapshot, plasmapause=options["plasmapause"])
        mean, _ = current_trial(line, options["order"], travel_time=True)
        np.testing.assert_array_equal(leg["q"], model["legs"][k]["q"])
        x = np.stack([v["current"][k] for _, _, v in states], axis=-1)
        sheet = model["legs"][k]["foot"]["stream"] @ chi
        sources.extend(cap_sources(leg, mean, x, sheet))
        xyz, h, _ = sources[-2]
        z = np.log(leg["apex"][:, None] / chart["ri"] * np.cos(leg["knots"]) ** 2)
        z[:, 0] = 0.0
        bounds = np.stack((z[:, :-1], z[:, 1:]), axis=-1).reshape(-1, 2)
        keep = np.repeat(leg["weight"] > 0, cells)
        volume.append((xyz[keep], h[..., baseline][keep], bounds[keep]))
    labels = [f"{name}-{p}" for p, name, _ in states]
    fractions = cap_radial_test(volume, options["arc_top"] / chart["ri"])
    np.savez(
        MAGNETIC / "caps.npz", labels=labels, **cap_measurement(targets, sources), **fractions
    )


def magnetic_summary():
    """Separate field evaluation errors from coupled FAC changes."""
    with np.load(MAGNETIC / "caps.npz") as data:
        labels = data["labels"].tolist()
        fields = data["field0"]
        print("Upper bound on u", float(data["c"]))
        for cells in (32, 64, 128):
            print(
                cells, "shells, one and two columns, volume work %", 100 * data[f"fraction{cells}"]
            )
        for period in (60, 10, 5):
            i = labels.index(f"16-16-0-{period}")
            field = fields[..., i]
            scale = np.linalg.norm(field)
            print(period, "s, component RMS pT", scale / np.sqrt(field.size))
            for key in ("solid16", "field12", "field16"):
                print(key, "difference %", 100 * np.linalg.norm(data[key][..., i] - field) / scale)
            for name in ("16-14-0", "14-16-0", "16-32-1"):
                j = labels.index(f"{name}-{period}")
                print(
                    name, "source change %", 100 * np.linalg.norm(fields[..., j] - field) / scale
                )

    for period in (60, 10, 5):

        def read(key, period=period):
            with np.load(MAGNETIC / f"magnetic-{key}-{period}.npz") as f:
                return dict(f)

        b = read("16-32-1")
        ref = read("ref-8-36-2")
        fine = read("fine-8-36-2")
        print(
            period,
            "s, solutions with",
            int(b["unknowns"]),
            "and",
            int(ref["unknowns"]),
            "unknowns",
        )
        for name, a, target in [
            ("start", read("16-16-0"), b),
            ("degree", read("16-28-1"), b),
            ("order", read("14-32-1"), b),
            ("sheet", read("sheet"), b),
            ("radial", read("ref-8-36-1"), ref),
            ("longitude", read("coarse-8-36-2"), ref),
            ("quadrature", ref, fine),
            ("fine degree", read("fine-8-32-2"), fine),
            ("fine radial", read("fine-8-36-1"), fine),
        ]:
            report = []
            for ix in (slice(8, 29), np.r_[0:7, 30:37]):
                area = target["area"][ix]
                y = target["fac"][ix]
                rms = np.sqrt(np.average(abs(y) ** 2, weights=area))
                delta = np.sqrt(np.average(abs(a["fac"][ix] - y) ** 2, weights=area))
                report.extend((1000 * rms, 1000 * delta, 100 * delta / rms))
            print(name, "closed then cap RMS, difference (pA/m²), %", *np.round(report, 5))


def reduced_pulse(chart, snapshot, profiles):
    """Invert a 60 s series-voltage pulse on the compact grid.

    Return signed components before taking norms. For a 24-column
    chart the outer seven map rows per hemisphere lie above 56
    degrees in absolute apex latitude.
    """
    from experiments.gap_native.boris_pulse import pulse_spectrum
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.reduced import assemble_reduced, response

    model = assemble_reduced(chart, profiles=profiles, snapshot=snapshot, incoming=smooth_wave)
    delay = delays(model)
    window = 272.0
    s = (13 + 2j * np.pi * np.arange(41)) / window
    t = np.arange(-10.0, 120.01, 0.25)
    amplitude = pulse_spectrum(s, 60.0)
    amplitude[[0, -1]] *= 0.5
    kernel = (2 / window) * np.exp(t[:, None] * s) * amplitude
    transfer = [response(model, point, delay) for point in s]
    cap = np.r_[0:7, 30:37]
    area = transfer[0]["area"][cap]
    output = dict(time=t, work=max(row["work"] for row in transfer))
    for key in ("ground", "sheet", "fac"):
        values = np.stack([row[key] for row in transfer])
        if key == "fac":
            values = values[:, cap] * np.sqrt(area / area.sum())
        output[key] = (kernel @ values.reshape(len(s), -1)).real
    return output


def shell_study(
    cells,
    *,
    graded=False,
    quadrature=None,
    currents=False,
    adaptive=None,
    grid=(24, 30, 36, 16, 6, 8),
):
    """Sweep coupled radial Green solutions for a synthetic wave.

    Supply the number of radial shells, or zero for the polynomial
    control. A Gauss count selects direct radial integration.
    adaptive=(degree, stride, tolerance) selects residual-driven
    enrichment from a nested basis on that same fine quadrature.
    Grid entries are longitude count, nominal row count,
    cells per leg, degree, maximum order and polarization order.
    """
    from time import perf_counter

    from scipy.sparse import eye

    from experiments.gap_native.angular_maps import map_values, probes
    from experiments.gap_native.continuity_maps import edge_apices
    from experiments.gap_native.current_green import CurrentGreen, solve_currents
    from experiments.gap_native.global_induction import (
        angular_state,
        angular_system,
        assemble,
        diagnose,
    )
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.reduced import discretization
    from experiments.gap_native.weak_study import degree_mask

    cols, rows, steps, degree, order, profiles = grid
    if adaptive is not None:
        initial_degree, stride, tolerance = adaptive
        if (
            currents
            or not cells
            or quadrature is None
            or not 1 <= initial_degree <= degree
            or stride < 1
            or cells % stride
            or not 0 < tolerance < 1
        ):
            raise ValueError("Use a nested basis with direct quadrature and 0 < tolerance < 1.")
    if currents and not cells:
        raise ValueError("Use a positive shell count for current-space work.")
    out = ROOT.parent / "gap-radial-2026-12-28"
    out.mkdir(exist_ok=True, parents=True)
    if cells < 0 or (graded and not cells):
        raise ValueError(
            "Use a positive count for graded shells, zero for the polynomial control."
        )
    prefix = "-".join(map(str, (*grid, cells)))
    shells = cells or None
    if graded:
        prefix = "graded-" + prefix
        shells = np.linspace(0, 1, cells + 1) ** 2
    if quadrature is not None:
        prefix = f"q{quadrature}-" + prefix
    if currents:
        prefix = "current-" + prefix
    if adaptive is not None:
        prefix = f"adaptive-{initial_degree}-{stride}-{tolerance}-" + prefix
    options = discretization(degree, order, rows, steps, shells, quadrature)
    chart = background("igrf", cols)
    snapshot = tie_snapshot() if profiles else None
    start = perf_counter()
    model = assemble(
        chart,
        **options,
        order=profiles,
        speed=0,
        snapshot=snapshot,
        sample_apex=edge_apices(37) if currents or adaptive is not None else probes(),
        incoming=smooth_wave,
    )
    print("assembled", prefix, len(model["H"]), perf_counter() - start, flush=True)
    delay = delays(model)
    if adaptive is not None:
        from experiments.gap_native.adaptive_magnetic import adaptive_states

        for period in (60, 10, 5):
            s = (1 + 2j * np.pi) / period
            start = perf_counter()
            history = []
            for state_data in adaptive_states(
                model, s, delay, initial_degree, stride=stride, steps=160, rtol=tolerance
            ):
                step, z, residual, directions = state_data
                history.append((step, directions.shape[1], residual, perf_counter() - start))
            if residual > tolerance:
                raise ArithmeticError(f"Unresolved magnetic correction at T={period} s.")
            state = angular_state(model, s, delay, z)
            elapsed = perf_counter() - start
            d = diagnose(model, state, s)
            fields = map_values(model, state, s, sample_rim=False)
            path = out / f"{prefix}-{period}.npz"
            np.savez(
                path,
                z=z,
                directions=directions,
                history=history,
                elapsed=elapsed,
                work=d["error"],
                div=d["div"],
                **fields,
            )
            print(path.name, step, directions.shape[1], residual, elapsed, flush=True)
        return
    if currents:
        green = CurrentGreen(model)
        for period in (60, 10, 5):
            s = (1 + 2j * np.pi) / period
            start = perf_counter()
            state = solve_currents(green, s, delay)
            elapsed = perf_counter() - start
            d = diagnose(model, state, s)
            fields = map_values(model, state, s, sample_rim=False)
            a, b = (x[:, :2] for x in state["current"][:2])
            path = out / f"{prefix}-{degree}-{order}-{period}.npz"
            np.savez(
                path,
                z=state["z"],
                steps=state["iterations"],
                elapsed=elapsed,
                defect=state["current_residual"],
                work=d["error"],
                div=d["div"],
                jump=np.linalg.norm(a + b) / np.linalg.norm(a),
                magnetic=d["magnetic"],
                joule=d["joule"],
                **fields,
            )
            print(path.name, state["iterations"], d["error"], elapsed, flush=True)
        return
    space = model["space"]
    width = space["low"].shape[1]
    phases = np.tile(space["basis"].m, 2 * cells + 1 if cells else 7)
    ns = len(space["sheet_spline"].c)
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        start = perf_counter()
        A, h = angular_system(model, s, delay, columns=256)
        print("condensed", period, perf_counter() - start, flush=True)
        for n, m in (
            (degree, order),
            (degree - 2, order),
            (degree - 4, order),
            (degree, order - 2),
        ):
            if n < 1 or m < 0:
                continue
            keep = degree_mask(space, n, len(model["f"]))
            keep[: len(phases)] &= phases <= m
            keep[width + (2 * m + 1) * ns - 1 :] = False
            z = projected_solution(A, h, eye(len(h), format="csr")[:, keep])
            state = angular_state(model, s, delay, z)
            d = diagnose(model, state, s)
            values = map_values(model, state, s, sample_rim=False)
            a, b = (x[:, :2] for x in state["current"][:2])
            jump = np.linalg.norm(a + b) / np.linalg.norm(a)
            path = out / f"{prefix}-{n}-{m}-{period}.npz"
            np.savez(
                path,
                z=z,
                work=d["error"],
                jump=jump,
                div=d["div"],
                magnetic=d["magnetic"],
                joule=d["joule"],
                unknowns=keep.sum(),
                **values,
            )
            print(path.name, keep.sum(), d["error"], jump, flush=True)


def adaptive_summary():
    """Separate solve error from spatial refinement."""
    folder = ROOT.parent / "gap-radial-2026-12-28"

    def read(prefix, degree, count, period, keep=None):
        stem = f"{prefix}q3-24-30-36-{degree}-6-8-{count}"
        if not prefix.startswith("adaptive-"):
            stem += f"-{keep or degree}-6"
        with np.load(folder / f"{stem}-{period}.npz") as data:
            return {k: data[k] for k in ("fac", "area")}

    def compare_maps(period, label, a, b):
        np.testing.assert_allclose(a["area"], b["area"])
        w = b["area"][16:21]
        y = b["fac"][16:21]
        diff = a["fac"][16:21] - y

        def rms(x):
            return 1000 * np.sqrt(np.average(abs(x) ** 2, weights=w))

        def incident(x):
            modes = np.fft.fft(w * x, axis=1)[:, [1, -1]]
            return np.linalg.norm(modes / np.sqrt(w.sum(axis=1, keepdims=True)))

        print(
            period,
            label,
            rms(y),
            rms(diff),
            100 * rms(diff) / rms(y),
            100 * incident(diff) / incident(y),
        )

    print("T, comparison, central RMS and change (pA/m²), change (%), order-one change (%)")
    for period in (60, 10, 5):
        low = read("current-", 16, 8, period)
        mid = read("", 20, 8, period, 18)
        high = read("", 20, 8, period)
        for degree, ref in ((16, low), (20, high)):
            selected = read("adaptive-12-2-0.001-", degree, 8, period)
            compare_maps(period, f"reduced vs full n={degree}", selected, ref)
        compare_maps(period, "16 to 18", low, mid)
        compare_maps(period, "18 to 20", mid, high)
        compare_maps(period, "16 to 20", low, high)
        compare_maps(period, "4 to 8 at n=20", read("", 20, 4, period), high)
        deep = read("adaptive-12-4-0.0001-", 16, 16, period)
        compare_maps(period, "8 to 16 at n=16", low, deep)


def shell_summary(*, direct=False):
    """Compare area-weighted maps at fixed forcing and exterior."""
    from experiments.gap_native.global_fields import RI
    from experiments.gap_native.matched_study import TOP

    folder = ROOT.parent / "gap-radial-2026-12-28"
    for k in (4, 6, 16, 32):
        x = 16.5 * np.log(TOP / RI) / k
        print("degree 16, shells, squared mean fraction", k, 2 * np.tanh(x / 2) / x)
    for period in (60, 10, 5):

        def read(k, n=16, m=6, *, grid="24-30-36-16-6-8", period=period, nodes=3):
            if direct and nodes:
                grid = f"q{nodes}-" + grid
            with np.load(folder / f"{grid}-{k}-{n}-{m}-{period}.npz") as values:
                return dict(values)

        def report(name, a, b, period=period):
            metrics = []
            for ix in (
                slice(8, 29),
                np.r_[0:7, 30:37],
                np.r_[8:16, 21:29],
                slice(16, 21),
                slice(18, 19),
            ):
                area = b["area"][ix]
                ref = b["fac"][ix]
                scale = np.sqrt(np.average(abs(ref) ** 2, weights=area))
                change = np.sqrt(np.average(abs(a["fac"][ix] - ref) ** 2, weights=area))
                metrics.extend((1000 * scale, 1000 * change, 100 * change / scale))
            if direct:
                # Include the incident azimuthal order in the central
                # five rows. Use both signs for a complex response.
                w = b["area"][16:21]

                def amplitude(y):
                    return np.fft.fft(w * y["fac"][16:21], axis=1)[:, [1, -1]] / np.sqrt(
                        w.sum(axis=1, keepdims=True)
                    )

                wave = amplitude(b)
                metrics.append(100 * np.linalg.norm(amplitude(a) - wave) / np.linalg.norm(wave))
            print(period, name, *np.round(metrics, 5))

        print(
            "RMS, change in pA/m² and percent for closed, driven, outer closed, central five, central row"
        )
        if direct:
            print("Final column gives the central five rows at order one, percent change")
        for k in (2, 3, 4, 6) if direct else (0, 4, 6):
            full = read(k)
            print(
                "shells, size, work, stationarity, apex",
                k,
                full["unknowns"],
                full["work"],
                full["div"],
                full["jump"],
            )
            report(f"degree K={k}", read(k, 14), full)
            report(f"order K={k}", read(k, m=4), full)
        report("radial", read(4), read(6))
        if direct:
            report("two to four", read(2), read(4))
            report("three to six", read(3), read(6))
            # Can the radial correction be computed at lower degree?
            # Compare the predicted map to the joint refinement.
            coarse = read(4)
            prediction = coarse["fac"] + (read(6, 14)["fac"] - read(4, 14)["fac"])
            report("mixed increment", {"fac": prediction}, read(6))

            higher = "24-30-36-20-6-8"
            report("recovered degree 16", read(4, 16, grid=higher), read(4))
            report("degree 16 to 18", read(4, 16, grid=higher), read(4, 18, grid=higher))
            report("degree 18 to 20", read(4, 18, grid=higher), read(4, 20, grid=higher))
            report("Gauss count", read(4, 12), read(4, 12, grid="24-30-36-12-6-8", nodes=5))
        else:
            report("polynomial to six", read(0), read(6))
        report("quadrature", read(4, 12), read(4, 12, grid="24-42-48-12-6-8"))
        report("longitude", read(4, 12), read(4, 12, grid="48-30-36-12-6-8"))
        if direct:
            continue
        graded = "graded-24-30-36-16-6-8"
        report("graded shells", read(4, grid=graded), read(6, grid=graded))
        report("graded degree", read(6, 14, grid=graded), read(6, grid=graded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=[
            "green",
            "full",
            "core",
            "large",
            "longitude",
            "order",
            "orders",
            "summary",
            "sphere",
            "geo",
            "full-summary",
            "gradients",
            "equator",
            "equator-coarse",
            "equator-fine",
            "equator-summary",
            "magnetic",
            "magnetic-coarse",
            "magnetic-ref",
            "magnetic-fine",
            "magnetic-summary",
            "shells",
            "currents",
            "adaptive",
            "adaptive-summary",
            "shell-summary",
            "direct-summary",
        ],
    )
    parser.add_argument("--coarse-degree", type=int, default=12)
    parser.add_argument("--stride", type=int, default=2, help="Fine shells per parent.")
    parser.add_argument(
        "--rtol", type=float, default=1e-3, help="Relative magnetic residual norm."
    )
    parser.add_argument("--shells", type=int, default=4)
    parser.add_argument(
        "--quadrature", type=int, help="Gauss points per ray and shell intersection."
    )
    parser.add_argument(
        "--graded", action="store_true", help="Use quadratic spacing in log radius."
    )
    parser.add_argument("--grid", nargs=6, type=int, default=(24, 30, 36, 16, 6, 8))
    args = parser.parse_args()
    case = args.case
    if case in ("shells", "currents", "adaptive"):
        shell_study(
            args.shells,
            currents=case == "currents",
            adaptive=(args.coarse_degree, args.stride, args.rtol) if case == "adaptive" else None,
            graded=args.graded,
            grid=args.grid,
            quadrature=args.quadrature,
        )
    elif case == "adaptive-summary":
        adaptive_summary()
    elif case in ("shell-summary", "direct-summary"):
        shell_summary(direct=case == "direct-summary")
    elif case in ("sphere", "geo"):
        full_order(complete=case == "sphere")
    elif case == "magnetic-summary":
        magnetic_summary()
    elif case.startswith("magnetic"):
        magnetic_study(case)
    elif case == "equator-summary":
        equatorial_summary()
    elif case.startswith("equator"):
        equatorial_study(case)
    elif case == "gradients":
        verify_gradients()
    elif case == "full-summary":
        full_summary()
    elif case == "orders":
        order_sweep()
    elif case == "summary":
        summary()
    else:
        run(case)
