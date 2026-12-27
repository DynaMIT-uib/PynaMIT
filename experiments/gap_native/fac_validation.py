"""Independent time inversion and exponential field-line controls."""

import json
from time import perf_counter

import numpy as np

from experiments.gap_native.boris_pulse import pulse_spectrum
from experiments.gap_native.fac_map import current_integrals, field_aligned_current, footprint_grid
from experiments.gap_native.fac_pulse import history, relative
from experiments.gap_native.fac_study import ROOT, setup
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.global_transfer import _exact
from experiments.gap_native.lower_density import tie_snapshot


def direct(chart, snapshot):
    """Check both reductions against 161 unsampled frequency solves."""
    model = setup(chart, snapshot, "compact")
    grid = footprint_grid(model)
    time = np.arange(-3.0, 30.01, 0.125)
    window = 80.0
    freq = (14 + 2j * np.pi * np.arange(161)) / window
    start = perf_counter()
    values = np.stack([field_aligned_current(model, grid, solve(model, s), s) for s in freq])
    out = dict(count=len(freq), seconds=perf_counter() - start)
    for duration in (10, 5):
        # Independent inversion. Also test the original 1.4 Hz cutoff
        # against 2 Hz on the same full system.
        maps = {}
        for n in (113, len(freq)):
            w = pulse_spectrum(freq[:n], duration)
            w[[0, -1]] *= 0.5
            inverse = np.exp(time[:, None] * freq[:n]) * (2 / window * w)
            maps[n] = np.tensordot(inverse, values[:n], axes=1).real
        ref = maps[len(freq)]
        checks = {"cutoff": maps[113]}
        for name in ("compact", "compact-fast"):
            with np.load(ROOT / f"response-{name}.npz") as src:
                checks[name] = history(dict(src), time, duration)["fac"]
        out[duration] = dict(peak_nA_m2=np.max(abs(ref)) * 1e9)
        for name, x in checks.items():
            out[duration][name] = dict(
                error=relative(x, ref, grid["normal_area"]),
                peak_error=np.max(abs(x - ref)) / np.max(abs(ref)),
            )
    return out


def longitudinal(chart, snapshot, wind):
    """Compare longitudinal bases at fixed angular resolution."""
    drive = {} if wind else dict(speed=0.0, incoming=cap_signal)
    base = dict(rows=9, degree=3, max_order=2, radial=4, cap_modes=1, vacuum_degree=16, **drive)
    options = dict(base, cells=128, order=6)
    reference = assemble(chart, snapshot=snapshot, **options)
    grid = footprint_grid(reference, latitude_bins=19, longitude_bins=8)
    targets = {}
    for period in [5, 10]:
        s = (1 + 2j * np.pi) / period
        K = _exact(chart, reference, s, options, snapshot)[0]
        sheets = [
            k / RI / np.sqrt(g["w"] * g["foot"]["area"])[:, None]
            for k, g in zip(np.split(K, 4), reference["legs"], strict=True)
        ]
        radial, polar = current_integrals(grid, sheets)
        targets[period] = (K, (radial - s * polar) / grid["normal_area"])
    out = []
    for cells, order in [(32, 6), (64, 6), (48, 8), (64, 10), (96, 12)]:
        for travel in [False, True]:
            model = assemble(
                chart, snapshot=snapshot, cells=cells, order=order, travel_time=travel, **base
            )
            row = dict(cells=cells, order=order, travel_time=travel)
            for T, (K, fac) in targets.items():
                s = (1 + 2j * np.pi) / T
                x = solve(model, s)
                k = np.vstack(
                    [
                        RI * j * np.sqrt(g["w"] * g["foot"]["area"])[:, None]
                        for j, g in zip(diagnose(model, x, s)["sheet"], model["legs"], strict=True)
                    ]
                )
                result = field_aligned_current(model, grid, x, s)
                row[T] = dict(
                    sheet=np.linalg.norm(k - K) / np.linalg.norm(K),
                    fac=relative(result, fac, grid["normal_area"]),
                )
            out.append(row)
    return out


if __name__ == "__main__":
    snapshot = tie_snapshot()
    chart = background(columns=8)
    for key in ("wave", "wind"):
        result = longitudinal(chart, snapshot, key == "wind")
        (ROOT / f"lines-{key}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(key, result[-1], flush=True)
    result = direct(background(columns=24), snapshot)
    (ROOT / "direct.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
