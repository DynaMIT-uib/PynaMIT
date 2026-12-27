"""Resolve longitude errors and path dependence of the wind loops.

Integrate the shortest arc once. Sums of adjacent arcs recover
the original widths including the sign of each complex term.
The lower and upper surfaces share a flux label. They need not
share a geographic latitude, longitude, grid or tangent.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.gap_native import lower_igrf as I
from experiments.gap_native import lower_reference as L

FAMILIES = ("closed", "south", "north")
WIDTHS = (90, 45, 22.5)


def adjacent(value, width):
    """Sum adjacent arcs at the native spacing of the starts."""
    count = value.shape[-1]
    if count % 16 or width not in WIDTHS:
        raise ValueError("Use complete sixteenths of a turn.")
    return sum(np.roll(value, -j * (count // 16), axis=-1) for j in range(int(width / 22.5)))


def spectrum(value):
    """Return rms amplitudes of the two signs of each harmonic."""
    count = value.shape[-1]
    wave = abs(np.fft.fftfreq(count, 1 / count)).round().astype(int)
    power = abs(np.fft.fft(value, axis=-1) / count) ** 2
    return np.sqrt(power @ (wave[:, None] == np.arange(count // 2 + 1)))


def leg_integral(folder, level, rows, columns, nodes):
    """Sum poloidal and toroidal voltages for one set of legs."""
    total = 0.0
    for i in range(nodes):
        with np.load(folder / f"paths-{level}-{rows}-{columns}-{nodes}-{i}.npz") as data:
            total = total + data["line"]
    return total


def leg_voltages(folder, rows, columns, nodes):
    """Recover the three closed and six upper leg integrals."""
    legs = [leg_integral(folder, level, rows, columns, nodes) for level in range(3)]
    grazing = legs[2][:, :, :1] - legs[2][:, :, 3:4]
    return np.concatenate((*legs[:2], grazing, legs[2]), axis=2)


def loops(folder, surface, rule, width, starts):
    """Return toroidal, poloidal, electric and path change in volts."""
    legs = leg_voltages(folder, *rule)
    count = legs.shape[-1]
    if count % starts or starts % 16:
        raise ValueError("Use starts resolved by the lines.")
    shift = int(count * width / 360)
    tor, pol = (legs - np.roll(legs, -shift, axis=-1))[..., :: count // starts]
    with np.load(folder / f"sixteenths-{surface[0]}-{surface[1]}.npz") as data:
        count = data["top"].shape[-1]
        if count % starts:
            raise ValueError("Use starts resolved by the surface.")
        low, detour, top = [
            adjacent(data[k], width)[..., :: count // starts] for k in ("bottom", "detour", "top")
        ]
    pol += low[1]
    pol[:, 3:] += top[2]
    electric = low[0].copy()
    electric[:, 3:] += top[0] + top[1]
    return np.stack((tor, pol, electric, (detour - low).sum(axis=0)))


def measures(fine, other):
    """Use the original magnetic voltage scale in every family."""
    result = {}
    for j, family in enumerate(FAMILIES):
        cut = slice(3 * j, 3 * j + 3)
        tor, pol, electric, path = fine[:, :, cut]
        residual = tor + pol + electric
        scale = L.rms(np.maximum(abs(tor), abs(pol)))
        result[family] = dict(
            scale_V=scale.tolist(),
            rms=(L.rms(residual) / scale).tolist(),
            worst=(abs(residual).max(axis=(1, 2)) / scale).tolist(),
            observer=(L.rms(residual - other[:3, :, cut].sum(axis=0)) / scale).tolist(),
            path=(L.rms(path) / scale).tolist(),
            detour=(L.rms(residual + path) / scale).tolist(),
            detour_worst=(abs(residual + path).max(axis=(1, 2)) / scale).tolist(),
            detour_observer=(
                L.rms(residual + path - other[:, :, cut].sum(axis=0)) / scale
            ).tolist(),
            arc_V=np.sqrt(np.mean(abs(residual) ** 2, axis=-1)).tolist(),
        )
    return result


def compare(root):
    """Compare matched starts at three widths with finer observers."""
    folder = root / "igrf"
    data = json.loads((folder / "solution.json").read_text())
    a, b = (72, 64), (84, 96)
    first, last = (44, 32, 28), (52, 48, 36)
    data.update(
        surfaces=[a, b],
        lines=[first, last],
        common_starts=16,
        spectrum_starts=32,
        order="east then west, south then north for grazing",
    )
    with np.load(folder / "sixteenths-84-96.npz") as arcs:
        for j, run in enumerate(data["runs"]):
            sl = slice(2 * j, 2 * j + 2)
            run["ideal_Vm"] = arcs["ideal"][sl].tolist()
            run["load_change"] = (arcs["work"][sl] * 0.5e-6 / run["load_MW"] - 1).tolist()
            trace = adjacent(arcs["seam"][:, 1, sl], 90)
            run["lower_gap_V"] = np.sqrt(np.mean(abs(trace) ** 2, axis=-1)).tolist()
    for width in WIDTHS:
        coarse = loops(folder, a, first, width, 32)
        fine = loops(folder, b, last, width, 16)
        for i, run in enumerate(data["runs"]):
            sl = slice(2 * i, 2 * i + 2)
            same = coarse[:, sl, ..., ::2]
            result = measures(fine[:, sl], same)
            # Eight starts in the original test, sixteen for the
            # shortest arcs and 32 in the spectral diagnostic.
            if width == 90:
                run["original"] = measures(fine[:, sl, ..., ::2], same[..., ::2])
            voltages = coarse[:3, sl].sum(axis=0)[:, 3::3]
            result["grazing_V"] = spectrum(voltages).tolist()
            result["grazing_path_V"] = spectrum(coarse[3, sl][:, 3::3]).tolist()
            run[str(width)] = result
            print(
                width, data["names"][i], *(round(max(result[k]["rms"]) * 100, 5) for k in FAMILIES)
            )
    (root / "voltages.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def external(root):
    """Compare the two jumps and two generator switches."""
    folder = root / "igrf"
    record = (
        root / "driven" / "igrf" / "solution.json"
        if (root / "driven").exists()
        else folder / "solution.json"
    )
    result = json.loads(record.read_text())
    result["cases"] = ["wind east", "wind west", "jump 1", "jump 2", "switch 1", "switch 2"]
    for width in WIDTHS:
        coarse = loops(folder, (72, 64), (44, 32, 28), width, 16)
        fine = loops(folder, (84, 96), (52, 48, 36), width, 16)
        fine, coarse = fine[:, -6:], coarse[:, -6:]
        result[str(width)] = measures(fine, coarse)
        if width == 90:
            result["original"] = measures(fine[..., ::2], coarse[..., ::2])
        for family, entry in result[str(width)].items():
            print(width, family, np.round(100 * np.array(entry["rms"]), 5))
    (root / "response.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    folder = root / "igrf"
    if stage == "arcs":
        I.observe(folder, *map(int, args), steps=0.5, starts=32, joined=True)
    elif stage == "legs":
        L.legs(folder, *map(int, args), starts=int(args[1]))
    elif stage == "external":
        external(root)
    elif stage == "compare":
        compare(root)
    else:
        raise ValueError(stage)
