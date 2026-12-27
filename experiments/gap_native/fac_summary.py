"""Compare area-weighted maps at fixed physical exposure and scale."""

import json

import numpy as np

from experiments.gap_native.fac_map import exposure
from experiments.gap_native.fac_pulse import relative
from experiments.gap_native.fac_study import ROOT
from experiments.gap_native.global_fields import RE, RI

RIM = np.degrees(np.arccos(np.sqrt(RI / (2.98 * RE))))


def compare(x, y, area):
    """Use outward FAC in both hemispheres and a common measure."""
    latitude = np.linspace(-90, 90, area.shape[0] + 1)
    lo, hi = latitude[:-1], latitude[1:]
    polar = np.maximum(abs(lo), abs(hi)) > RIM
    rim = polar & (abs((lo + hi) / 2) < RIM + 90 / len(lo))
    return dict(
        all=relative(x, y, area),
        polar=relative(x[..., polar, :], y[..., polar, :], area[polar]),
        outside_rim=relative(x[..., ~rim, :], y[..., ~rim, :], area[~rim]),
        worst=np.max(abs(x - y)) / np.max(abs(y)),
    )


def steady(data, n, period):
    """Extract complex amplitudes for one positive Laplace shift."""
    key = f"{n}_{period}"
    area = data[f"area{n}"]
    return (data["radial" + key] - data["perp" + key]) / area, area


def summarize():
    """Separate changes of mesh, basis, observable and duration."""
    maps = {f.stem[4:]: dict(np.load(f)) for f in sorted(ROOT.glob("map-*.npz"))}
    results = {}
    for name, data in maps.items():
        ref = "wind-fine" if name.startswith("wind") else "fine"
        for T in (60, 10, 5):
            x, size = steady(data, 37, T)
            y, area = steady(maps[ref], 37, T)
            results.setdefault(name, {})[T] = dict(
                **compare(x, y, area),
                polarization=relative(data[f"radial37_{T}"] / size, x, size),
                peak_nA_m2=np.max(abs(x)) * 1e9,
            )
    controls = {}
    for case, ref in [
        ("compact", "recut"),
        ("compact", "grid"),
        ("compact", "depth"),
        ("medium", "caps"),
        ("medium", "polar"),
        ("large", "radial"),
        ("large", "latitude"),
        ("large", "angular"),
    ]:
        values = {}
        for T in (60, 10, 5):
            values[T] = compare(steady(maps[case], 37, T)[0], *steady(maps[ref], 37, T))
        controls[case + "-" + ref] = values

    widths = {}
    for n in (13, 37, 73):
        k = int((90 + RIM) * n / 180)
        for T in (60, 10, 5):
            y, area = steady(maps["fine"], n, T)
            current = (y * area)[[k, n - 1 - k]] * area.shape[1] / (2 * np.pi)
            widths.setdefault(n, {})[T] = dict(
                rms_A_per_rad=np.sqrt(np.mean(abs(current) ** 2)),
                peak_nA_m2=np.max(abs(y)) * 1e9,
                **compare(steady(maps["compact"], n, T)[0], y, area),
            )
    pulses = {}
    base = dict(np.load(ROOT / "pulse-large.npz"))
    for path in sorted(ROOT.glob("pulse-*.npz")):
        data = dict(np.load(path))
        for field in ("time", "latitude", "longitude"):
            np.testing.assert_array_equal(data[field], base[field])
        result = {}
        t = base["time"]
        for T in (10, 5):
            x, y = (v[f"fac{T}"] for v in (data, base))
            vals = {}
            for end in (T, 2 * T, 30):
                use = (t >= 0) & (t <= end)
                vals[end] = compare(x[use], y[use], base["area"])
            a, _, times = exposure(x, data["area"], t)
            b, measure, _ = exposure(y, base["area"], t)
            for end in (T, 30):
                use = (times >= 0) & (times <= end)
                vals[f"exposure{end}"] = compare(a[use], b[use], measure)
            power = f"joule{T}"
            vals["heat"] = np.trapezoid(data[power], t) / np.trapezoid(base[power], t) - 1
            result[T] = vals
        pulses[path.stem[6:]] = result
    refinement = {}
    compact = dict(np.load(ROOT / "pulse-compact.npz"))
    for name in ("line", "mesh"):
        control = dict(np.load(ROOT / f"pulse-{name}.npz"))
        for T in (10, 5):
            refinement.setdefault(name, {})[T] = compare(
                compact[f"fac{T}"], control[f"fac{T}"], control["area"]
            )
    compact = dict(np.load(ROOT / "pulse-compact-fast.npz"))
    refined = dict(np.load(ROOT / "pulse-refined-fast.npz"))
    for T in (10, 5):
        x, y = compact[f"fac{T}"], refined[f"fac{T}"]
        a, _, end = exposure(x, compact["area"], compact["time"])
        b, area, _ = exposure(y, refined["area"], refined["time"])
        use = (compact["time"] >= 0) & (compact["time"] <= T)
        early = (end >= 0) & (end <= T)
        refinement.setdefault("fast", {})[T] = dict(
            early=compare(x[use], y[use], refined["area"]),
            exposure=compare(a[early], b[early], area),
            full=compare(x, y, refined["area"]),
        )
    return dict(
        maps=results, controls=controls, widths=widths, pulses=pulses, refinement=refinement
    )


if __name__ == "__main__":
    (ROOT / "checks.json").write_text(json.dumps(summarize(), indent=2, allow_nan=False) + "\n")
