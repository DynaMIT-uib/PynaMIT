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
        ],
    )
    case = parser.parse_args().case
    if case in ("sphere", "geo"):
        full_order(complete=case == "sphere")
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
