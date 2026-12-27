"""Fast outward FAC histories from the passive whole-line reduction."""

import argparse
import json
from time import perf_counter

import numpy as np

from experiments.gap_native.boris_pulse import pulse_spectrum
from experiments.gap_native.fac_map import current_integrals, footprint_grid
from experiments.gap_native.fac_study import CASES, ROOT, setup
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_pulse import reduce_drive, response
from experiments.gap_native.lower_density import tie_snapshot

SAMPLES = (16 + 2j * np.pi * np.r_[np.arange(0, 82, 2), 84, 88, 96, 112]) / 96
SPARSE = (16 + 2j * np.pi * np.r_[np.arange(0, 42, 2), np.arange(44, 81, 4), 96, 112]) / 96


def reduce_maps(model, grid, samples=SAMPLES):
    """Project edge currents and polarization before time inversion.

    The direct wind contribution multiplies the envelope derivative.
    All other outputs are linear in the reduced currents or their
    derivatives. No ray solve is needed for a new temporal envelope.
    """
    rom = reduce_drive(model, samples)
    chi = rom.pop("Z")[-len(model["f"]) :]
    sheets = [
        (leg["X"] @ u + leg["foot"]["stream"] @ chi) / RI
        for leg, u in zip(model["legs"], rom.pop("current"), strict=True)
    ]
    radial, polar = current_integrals(grid, sheets, drive=0.0)
    _, wind = current_integrals(grid, [np.zeros_like(K[:, :, 0]) for K in sheets])
    return dict(rom, radial=radial, polar=polar, wind_radial=wind, area=grid["normal_area"])


def history(rom, time, duration=10.0, *, window=96.0, step=0.25, exponent=16.0):
    """Drive with sin^6 from rest and recover FAC in A/m²."""
    time = np.asarray(time)
    if (
        time.ndim != 1
        or not np.all(np.isfinite(time))
        or not 0 < duration < window
        or not 0 < step < window / 2
        or not 0 < exponent
        or np.any(abs(time) >= window)
    ):
        raise ValueError("Use positive pulse and contour scales with times inside one window.")
    n = round(window / step)
    s = exponent / window + 2j * np.pi * np.fft.rfftfreq(n, window / n)
    weights = pulse_spectrum(s, duration)
    weights[0] *= 0.5
    if n % 2 == 0:
        weights[-1] *= 0.5
    inverse = 2 / window * np.exp(time[:, None] * s) * weights
    amplitudes = np.stack([response(rom, z) for z in s])
    a = (inverse @ amplitudes).real
    da = (inverse @ (s[:, None] * amplitudes)).real
    displacement = (inverse @ (amplitudes / s[:, None])).real
    phase = np.pi * np.clip(time / duration, 0.0, 1.0)
    drive = np.sin(phase) ** 6
    derivative = (6 * np.pi / duration) * np.sin(phase) ** 5 * np.cos(phase)
    radial = np.tensordot(a, rom["radial"], axes=1)
    perp = np.tensordot(da, rom["polar"], axes=1) + derivative[:, None, None] * rom["wind_radial"]
    fac = (radial - perp) / rom["area"]
    joule = np.sum((a @ rom["R"]) * a, axis=1)
    supplied = (a @ rom["f"]) * drive
    loss = np.sum((a @ rom["top"]) * a, axis=1)
    rate = np.sum((a @ rom["H"]) * da + (displacement @ rom["A"]) * a, axis=1)
    return dict(
        fac=fac,
        radial=radial,
        perp=perp,
        joule=joule,
        supplied=supplied,
        terminal=loss,
        storage_rate=rate,
    )


def relative(x, y, area):
    """Area and time weighted vector discrepancy on a common grid."""
    return np.linalg.norm((x - y) * np.sqrt(area)) / np.linalg.norm(y * np.sqrt(area))


def experiment(model, samples=SAMPLES):
    """Test 5 s and 10 s pulses on two inversion contours."""
    grid = footprint_grid(model)
    t = perf_counter()
    rom = reduce_maps(model, grid, samples)
    result = dict(training=perf_counter() - t, modes=len(rom["f"]))
    time = np.arange(-3.0, 30.01, 0.125)
    data = dict(
        time=time, area=rom["area"], latitude=grid["latitude"], longitude=grid["longitude"]
    )
    for duration in (10, 5):
        t = perf_counter()
        h = history(rom, time, duration)
        seconds = perf_counter() - t
        alt = history(rom, time, duration, window=128.0, step=0.125, exponent=19.0)
        fac = h["fac"]
        residual = h["supplied"] - h["terminal"] - h["joule"] - h["storage_rate"]
        result[duration] = dict(
            seconds=seconds,
            contour=relative(fac, alt["fac"], rom["area"]),
            work=np.max(abs(residual)) / np.max(abs(h["supplied"])),
            pre=np.max(abs(fac[time < 0])) / np.max(abs(fac)),
            peak=np.max(abs(fac)),
            peak_s=time[np.unravel_index(abs(fac).argmax(), fac.shape)[0]],
            joule_MJ=np.trapezoid(h["joule"], time) / 1e6,
        )
        data.update({f"{k}{duration}": v for k, v in h.items() if k not in ("radial", "perp")})
    return result, data, rom


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument(
        "--sparse", action="store_true", help="Use the original 33 training solves."
    )
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    snap = tie_snapshot()
    charts = {}
    for name in args.cases:
        cols = CASES[name][3]
        if cols not in charts:
            charts[cols] = background(columns=cols)
        model = setup(charts[cols], snap, name)
        print("solving", name, flush=True)
        result, data, rom = experiment(model, SPARSE if args.sparse else SAMPLES)
        if not args.sparse:
            name += "-fast"
        print(name, result, flush=True)
        (ROOT / f"pulse-{name}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        np.savez_compressed(ROOT / f"pulse-{name}.npz", **data)
        if not args.sparse or name in ("compact", "line", "mesh"):
            np.savez_compressed(ROOT / f"response-{name}.npz", **rom)
        del model
