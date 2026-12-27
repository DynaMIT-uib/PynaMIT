"""Compute a 10 s voltage pulse with the delayed return."""

import argparse
from time import perf_counter

import numpy as np

from experiments.gap_native.angular_maps import map_values
from experiments.gap_native.angular_study import GRIDS, ROOT, grid_options
from experiments.gap_native.boris_pulse import pulse_spectrum
from experiments.gap_native.continuity_maps import edge_apices
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.matched_study import delays, smooth_wave


def history(s, response, time, duration):
    """Apply a sin⁶ pulse to a fixed spatial transfer in nA/m².

    Use the positive frequencies of a vertical Laplace contour.
    Always check the bandwidth by comparing two truncations.
    """
    s = np.asarray(s)
    time = np.asarray(time)
    if s.ndim != 1 or len(s) < 2 or time.ndim != 1 or len(response) != len(s):
        raise ValueError("Supply a frequency vector, matching maps and a time vector.")
    step = s[1].imag
    if not (
        step > 0
        and s[0].real > 0
        and np.allclose(s, s[0].real + 1j * step * np.arange(len(s)))
        and np.isfinite(time).all()
        and 0 < duration < 2 * np.pi / step
        and np.all(abs(time) < 2 * np.pi / step)
    ):
        raise ValueError("Use a uniform positive contour and times inside its period.")
    w = pulse_spectrum(s, duration)
    w[[0, -1]] *= 0.5
    inv = (step / np.pi) * np.exp(time[:, None] * s) * w
    return np.tensordot(inv, response, axes=1).real


def pulse(chart, snapshot, name, save_transfer):
    """Evaluate a fixed contour once, then compare two truncations."""
    start = perf_counter()
    model = assemble(
        chart,
        **grid_options(name),
        speed=0,
        incoming=smooth_wave,
        snapshot=snapshot,
        sample_apex=edge_apices(37),
    )
    time = delays(model)
    build = perf_counter() - start
    s = (11 + 2j * np.pi * np.arange(49)) / 40
    maps = []
    errors = []
    for i, z in enumerate(s):
        x = solve(model, z, return_time=time)
        errors.append(diagnose(model, x, z)["error"])
        values = map_values(model, x, z, sample_rim=False)
        maps.append(values["fac"])
        if i % 10 == 0:
            print(name, i, perf_counter() - start, flush=True)
    t = np.arange(-2.0, 20.01, 0.25)
    out = dict(
        time=t, build=build, work=max(errors), seconds=perf_counter() - start, area=values["area"]
    )
    if save_transfer:
        out.update(s=s, transfer=np.asarray(maps))
    for n in (32, 48):
        out[f"fac{n}"] = history(s[: n + 1], np.asarray(maps[: n + 1]), t, 10.0)
    np.savez_compressed(ROOT / f"pulse-{name}.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=GRIDS)
    parser.add_argument("--save-transfer", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    chart = background("igrf", 24)
    snap = tie_snapshot()
    for name in args.cases:
        pulse(chart, snap, name, args.save_transfer)
