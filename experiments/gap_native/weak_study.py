"""Test leakage of the driven cap solution onto undriven rays."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SphericalGrid

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import TIMES, grid_options, northern_wave
from experiments.gap_native.continuity_return import RM
from experiments.gap_native.global_fields import RI, background, interior_field
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.weak_fold import match_fold

ROOT = Path(__file__).resolve().parents[2] / "output/gap-weak-2026-12-27"
COARSE = (6, 2, 3, 3)
FINE = (10, 3, 5, 5)


def closed_moments(model, state, s, sheets):
    """Average undriven currents at each apex longitude.

    With x = signed sin(latitude)/sin(rim), each window w=(1+x)^a
    (1-x)^b vanishes with its derivative at both outer edges.
    Integrate j_r by parts. The internal edge at x=0 cancels.
    Differentiate the remaining azimuthal flux periodically.
    """
    a = np.arange(2, 7)[:, None]
    b = 8 - a
    area = normal = current = azimuth = sheet = 0.0
    for leg, x, K in zip(model["legs"][:2], state["current"][:2], sheets[:2], strict=True):
        f = leg["foot"]
        q = leg["q"]
        cols = np.count_nonzero(q == q[0])
        z = leg["side"] * q
        w = (1 + z) ** a * (1 - z) ** b * leg["w"] * (cols / (2 * np.pi))
        dw = leg["side"] * w * (a / (1 + z) - b / (1 - z))
        F, G = (leg["end"] @ x[..., None])[..., 0].T
        br = abs(f["field"][:, 0]) / np.linalg.norm(f["field"], axis=1)
        A = RI**2 * f["area"]
        Er = np.sum(f["radial"] * K, axis=1) + f["wind_radial"]
        radial = s * f["polar"] * Er * A
        current += (dw * F - w * radial).reshape(len(a), -1, cols).sum(axis=1)
        azimuth += (w * G).reshape(len(a), -1, cols).sum(axis=1)
        area += (w * A).reshape(len(a), -1, cols).sum(axis=1)
        normal += (w * A * br).reshape(len(a), -1, cols).sum(axis=1)
        sheet += ((w * A)[..., None] * K).reshape(len(a), -1, cols, 2).sum(axis=1)
    m = np.fft.fftfreq(cols, 1 / cols)
    if cols % 2 == 0:
        m[cols // 2] = 0.0
    net = current - np.fft.ifft(1j * m * np.fft.fft(azimuth))
    return dict(weak=1e9 * net / normal, K=1e6 * sheet / area[..., None])


def degree_mask(space, n, stream_size):
    """Retain monopoles and flux profiles at every degree."""
    degree = np.asarray(space["basis"].n)
    m = space["low"].shape[1]
    angular = np.tile(degree <= n, space["radial"] + 1)
    if "shell_edges" in space:
        angular = np.tile(degree <= n, 2 * len(space["shell_edges"]) - 1)
    if "surface_count" in space:
        core = space["core"]
        angular = np.r_[
            np.tile(degree[core] <= n, space["radial"] + 1),
            np.ones(space["radial"], bool),
            np.tile(degree[~core] <= n, space["surface_count"]),
        ]
    stream = np.ones(stream_size, bool)
    if "stream_projection" not in space:
        stream[: len(degree)] = degree <= n
    return np.r_[angular, np.ones(m - len(angular), bool), stream]


def calculate(chart, snapshot, options, *, degrees, north=False, cols=24):
    """Reuse the same local responses over nested magnetic spaces."""
    start = perf_counter()
    model = assemble(
        chart,
        **options,
        speed=0,
        snapshot=snapshot,
        sample_apex=probes(),
        incoming=northern_wave if north else smooth_wave,
    )
    delay = delays(model)
    build = perf_counter() - start
    latitude, longitude = np.meshgrid(np.arange(-40, 41, 10), np.arange(0, 360, 15), indexing="ij")
    ground = SphericalGrid(theta=90.0 - latitude.ravel(), phi=longitude.ravel())
    data = {n: [] for n in degrees}
    for period in TIMES:
        s = (1 + 2j * np.pi) / period
        start = perf_counter()
        system = condense(model, s, return_time=delay)
        elimination = perf_counter() - start
        for n in degrees:
            keep = degree_mask(model["space"], n, len(model["f"]))
            start = perf_counter()
            state = recover(*system, keep=keep)
            elapsed = perf_counter() - start
            v = diagnose(model, state, s)
            result = map_values(model, state, s, longitude_bins=cols)
            weak = closed_moments(model, state, s, v["sheet"])
            step = len(chart["phi"]) // cols
            B = 1e9 * interior_field(model["space"], state["z"], ground)
            if "trace_basis" in model["space"]:
                from experiments.gap_native.global_fields import regular_field
                from experiments.gap_native.surface_modes import current_trace

                c = current_trace(model, state)
                result["direct_B"] = 1e9 * regular_field(model["space"]["trace_basis"], c, ground)
                result["direct_coefficients"] = c
            data[n].append(
                dict(
                    **result,
                    weak=weak["weak"][:, ::step],
                    K=weak["K"][:, ::step],
                    B=B,
                    heat=v["joule"],
                    power=v["open"],
                    work=v["error"],
                    div=v["div"],
                    elapsed=elapsed,
                    elimination=elimination,
                    unknowns=keep.sum(),
                )
            )
        del system
    for n, items in data.items():
        data[n] = dict(build=build, **{k: np.stack([x[k] for x in items]) for k in items[0]})
    return data


def run(name):
    """One IGRF study, fixed inputs across all spatial resolutions."""
    config, panels, columns, changes = {
        "old": ("budget", None, 24, {}),
        "budget": ("budget", COARSE, 24, {}),
        "small": ("cap6", COARSE, 24, {}),
        "tail": ("tail", COARSE, 24, {}),
        "rich": ("degree12", FINE, 24, dict(rows=48, vacuum_degree=48)),
        "geo": ("small", COARSE, 24, dict(degree=10, rows=36, order=10, flux_modes=(3, 2))),
        "label": (
            "small",
            COARSE,
            24,
            dict(degree=10, rows=36, order=10, flux_modes=(3, 2), magnetic_labels=True),
        ),
        "sheet": ("refined", FINE, 24, dict(rows=48)),
        "vacuum": ("refined", FINE, 24, dict(rows=48, vacuum_degree=64)),
        "rows": ("refined", FINE, 24, dict(rows=72, vacuum_degree=48)),
        "line": ("line", FINE, 24, dict(rows=48, vacuum_degree=48)),
        "azimuth": ("refined", FINE, 48, dict(rows=48, vacuum_degree=48)),
        "previous": ("degree12", None, 24, dict(rows=48, vacuum_degree=48)),
    }[name.removeprefix("north-")]
    options = dict(grid_options(config), sheet_panels=panels, **changes)
    degree = options["degree"]
    degrees = tuple(range(4, degree + 1, 2)) if degree >= 10 else (degree,)
    chart = match_fold(background("igrf", columns))
    result = calculate(
        chart, tie_snapshot(), options, degrees=degrees, north=name.startswith("north-")
    )
    for n, x in result.items():
        path = ROOT / (name + (str(n) if len(degrees) > 1 else "") + ".npz")
        np.savez_compressed(path, **x)
        print(
            path.stem,
            x["unknowns"][0],
            round(x["build"], 2),
            np.round(x["elapsed"] + x["elimination"], 2),
            x["work"].max(),
            x["div"].max(),
            flush=True,
        )


def fold_control():
    """Compare raw and derivative-matched currents at the RI fold."""
    chart = background("igrf", 24)
    q = np.array([1e-5, 1e-4, 1e-3, 1e-2])

    apex = RI / (1 - (1 - RI / RM) * q**2)
    s = (1 + 2j * np.pi) / 10
    results = []
    snapshot = tie_snapshot()
    for c in (chart, match_fold(chart)):
        model = assemble(
            c,
            **grid_options("lean"),
            speed=0,
            snapshot=snapshot,
            incoming=smooth_wave,
            sample_apex=np.r_[apex, probes()],
        )
        x = recover(*condense(model, s, return_time=delays(model)))
        d = diagnose(model, x, s)
        leg = model["legs"][0]
        index = np.argmin(abs(leg["apex"][::24, None] / apex - 1), axis=0)
        south = d["sheet"][0].reshape(-1, 24, 2)[index, :, 0]
        fac = map_values(model, x, s)["fac"]
        results.append((np.sqrt(np.mean(abs(south) ** 2, axis=1)) * 1e6, fac, d["error"]))
    K, fac, error = zip(*results, strict=True)
    np.savez_compressed(ROOT / "fold.npz", q=q, K=K, fac=fac, work=error)
    print(K, np.linalg.norm(fac[0] - fac[1]) / np.linalg.norm(fac[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in parser.parse_args().cases:
        if name == "fold":
            fold_control()
        else:
            run(name)
