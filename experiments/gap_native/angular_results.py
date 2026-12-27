"""Compare maps on the same physical bins and the same direct probes."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-angular-2026-12-27"
LAT = (np.arange(37) - 18) * 180 / 37
# Rows wholly poleward of the 54.19 degree join. The closest
# selected cell edge is 55.95 degrees in apex-label latitude.
CAP = abs(LAT) > 56
STRIP = (abs(LAT) > 50) & ~CAP


def norm(field, area):
    """Return a separate RMS over the two spatial axes at each time."""
    return np.sqrt(np.sum(area * abs(field) ** 2, axis=(-2, -1)) / np.sum(area, axis=(-2, -1)))


def comparison(data, ref):
    """Use the reference normal area and the full complex difference."""
    out = {}
    for name, take in [("globe", slice(None)), ("cap", CAP), ("strip", STRIP)]:
        area = ref["area"][:, take]
        x, y = data["fac"][:, take], ref["fac"][:, take]
        rms = norm(y, area)
        error = norm(x - y, area)
        out[name] = dict(
            reference=rms.tolist(),
            absolute=error.tolist(),
            relative=(error / rms).tolist(),
            peak_absolute=np.max(abs(x - y), axis=(1, 2)).tolist(),
        )

    def rim_rms(j):
        return np.sqrt(np.mean(abs(j) ** 2, axis=(1, 2, 3)))

    a, b = data["rim"][:, :, :, -1], ref["rim"][:, :, :, -1]
    out["rim"] = dict(
        reference=rim_rms(b).tolist(),
        absolute=rim_rms(a - b).tolist(),
        relative=(rim_rms(a - b) / rim_rms(b)).tolist(),
    )
    out["heating"] = abs(data["heat"] / ref["heat"] - 1).tolist()
    return out


def summary():
    """Compare against a fixed reference and independent refinements."""
    cases = {}
    pulses = {}
    for path in sorted(ROOT.glob("*.npz")):
        with np.load(path) as d:
            if path.stem.startswith("pulse-"):
                pulses[path.stem[6:]] = dict(d)
            else:
                cases[path.stem] = dict(d)
    records = {}
    for key, d in cases.items():
        base = "north-refined" if key.startswith("north-") else "refined"

        def rms(a):
            return np.sqrt(np.mean(abs(a) ** 2, axis=(-3, -1)))

        jump = rms(d["rim"][:, :, 0] - d["rim"][:, :, 1])
        records[key] = dict(
            unknowns=int(d["unknowns"]),
            build=float(d["build"]),
            solve=d["elapsed"].tolist(),
            work=float(max(d["work"])),
            div=float(max(d["div"])),
            power=float(min(d["power"])),
            flux=rms(d["flux"]).tolist(),
            jump=jump.tolist(),
            **comparison(d, cases[base]),
        )
    extra = {}
    for a, b in [
        ("degree12", "richer"),
        ("budget", "degree12"),
        ("tail", "degree12"),
        ("angular", "two"),
        ("three", "two"),
        ("vacuum", "two"),
        ("quadrature", "two"),
        ("base8", "base"),
        ("rows", "two"),
        ("line", "degree12"),
    ]:
        extra[a + " vs " + b] = comparison(cases[a], cases[b])
    pulse = {}
    for key, d in pulses.items():
        ref = pulses["tail"]
        take = d["time"] >= 0
        row = dict(seconds=float(d["seconds"]), build=float(d["build"]), work=float(d["work"]))
        y = ref["fac48"][take]
        x = d["fac48"][take]
        for name, index in [("globe", slice(None)), ("cap", CAP)]:
            area = ref["area"][index]

            def total(f, index=index, area=area):
                return float(np.linalg.norm(norm(f[:, index], area)))

            row[name] = dict(
                relative=total(x - y) / total(y),
                truncation=total(x - d["fac32"][take]) / total(x),
                peak=float(np.max(abs(x[:, index]))),
                negative=float(np.max(abs(d["fac48"][~take][:, index]))),
            )
        pulse[key] = row
    return dict(period=[60, 10, 5], cases=records, additional=extra, pulse=pulse)


if __name__ == "__main__":
    (ROOT / "Results.json").write_text(json.dumps(summary(), indent=2, allow_nan=False) + "\n")
