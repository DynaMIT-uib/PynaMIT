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
        choices=["green", "full", "core", "large", "longitude", "order", "orders", "summary"],
    )
    case = parser.parse_args().case
    if case == "orders":
        order_sweep()
    elif case == "summary":
        summary()
    else:
        run(case)
