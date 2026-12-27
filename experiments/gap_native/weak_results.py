"""Compare complex responses, using the field-normal area for FAC."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "output/gap-weak-2026-12-27"


def rms(x, w=1.0):
    """Compute RMS over the last axis."""
    return np.sqrt(np.sum(w * abs(x) ** 2, axis=-1) / np.sum(np.broadcast_to(w, x.shape), axis=-1))


def change(a, b, w=1.0):
    """Return RMS of the difference relative to RMS of the reference."""
    return rms(a - b, w) / rms(b, w)


def compare(a, b):
    """Compare matched cells without binning by geographic latitude."""
    lat = np.abs((np.arange(37) - 18) * 180 / 37)
    out = {}
    for name, mask in [
        ("closed", lat < 50),
        ("cap", lat > 56),
        ("equator", lat == 0),
        ("global", lat >= 0),
    ]:
        w = b["area"][:, mask].reshape(3, -1)
        x, y = [d["fac"][:, mask].reshape(3, -1) for d in (a, b)]
        out[name] = dict(relative=change(x, y, w), absolute=rms(x - y, w), reference=rms(y, w))
    for k in ("weak", "K", "B", "rim"):
        x, y = [(d[k][:, :, :, -1] if k == "rim" else d[k]).reshape(3, -1) for d in (a, b)]
        out[k] = dict(relative=change(x, y), absolute=rms(x - y), reference=rms(y))
    return out


def summary():
    """Collect reference errors and refinement checks."""
    data = {}
    for path in sorted(ROOT.glob("*.npz")):
        with np.load(path) as d:
            data[path.stem] = dict(d)
    axis = {}
    for name in ("old", "compact", "half", "fine", "vacuum"):
        a = data["axis-" + name]
        w = a["normal"]
        result = dict(
            unknowns=int(a["unknowns"]),
            build=float(a["build"]),
            static=float(a["static_error"]),
            dc=rms(a["dc"], a["area"]),
            slope=change(a["slope"], a["analytic"], a["area"]),
            first=rms(a["first"], w),
            second=change(a["second"], a["fac"], w),
            odd=change(a["second"], a["second"][::-1], w) / 2,
        )
        if "response" in a:
            z = (1 + 2j * np.pi) / a["periods"]
            response = a["response"]
            result.update(
                periods=a["periods"],
                elapsed=float(a["elapsed"]),
                leading=change(a["fac"] * z[:, None] ** 2, response, w),
                against_fine=change(response, data["axis-fine"]["response"], w),
            )
        axis[name] = result
    degrees = {}
    a, b = [data["degrees-" + k] for k in ("basic", "resolved")]
    degrees["n"] = b["degrees"]
    for k in ("weak", "fac", "east", "rim"):
        area = data["axis-fine"]["normal"] if k == "fac" else 1.0
        degrees[k] = dict(
            to32=change(b[k], b[k][:, [-1]], area), other=change(a[k][:, -1], b[k][:, -1], area)
        )
    h = data["hall"]
    closed = h["fac"][:, 8:29]
    g = h["ground"]
    hall = dict(
        max_closed=np.max(abs(closed[0])),
        max_driven=np.max(abs(h["fac"][0])),
        doubling_fac=rms(closed[2]) / rms(closed[1]),
        doubling_field=rms(g[2]) / rms(g[1]),
        reversal_fac=change(closed[-1], closed[-2]),
        reversal_field=change(g[-1], -g[-2]),
    )
    f = data["fold"]
    fold = dict(south=f["K"], relative=change(f["fac"][0].ravel(), f["fac"][1].ravel()))
    runs = {k: v for k, v in data.items() if "elimination" in v}
    comparisons = {}
    for left, right in [
        ("rich10", "rich12"),
        ("rich8", "rich12"),
        ("rows", "rich8"),
        ("sheet", "rich8"),
        ("rich8", "vacuum"),
        ("label8", "label10"),
        ("geo8", "geo10"),
        ("geo10", "label10"),
        ("old", "budget"),
        ("small", "rich12"),
        ("tail", "rich12"),
        ("budget", "rich12"),
    ]:
        comparisons[left + " vs " + right] = compare(runs[left], runs[right])
    timing = {
        k: dict(
            build=float(a["build"]),
            solve=a["elapsed"],
            condense=a["elimination"],
            size=int(a["unknowns"][0]),
        )
        for k, a in runs.items()
    }
    checks = dict(
        work=max(float(np.max(v["work"])) for v in data.values() if "work" in v),
        div=max(
            float(np.max(v["div"]))
            for k, v in runs.items()
            if not k.startswith(("rich", "geo", "label")) or k in ("rich12", "geo10", "label10")
        ),
        min_return=min(float(np.min(v["power"])) for v in runs.values()),
    )
    return dict(
        axis=axis,
        hall=hall,
        degrees=degrees,
        igrf=comparisons,
        timing=timing,
        checks=checks,
        fold=fold,
    )


if __name__ == "__main__":
    (ROOT / "Results.json").write_text(
        json.dumps(summary(), indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
