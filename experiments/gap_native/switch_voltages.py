"""Check external jumps and voltage steps on independent IGRF paths.

The four columns are the degree one and two magnetic jumps followed
by the order one and two voltage steps. On the initial response the
ionospheric electric and total radial magnetic flux increments both
vanish. Keep any computed lower magnetic term as a check.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis

from experiments.gap_native import common_ribbons as B
from experiments.gap_native import order_voltages as V
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.wind_history import TIMES
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def frozen(original, refined):
    """Change only the upper field-line integrals of the same state."""
    with np.load(original / "magnetic.npz") as a, np.load(refined / "magnetic.npz") as b:
        if a.files != b.files or any(not np.array_equal(a[k], b[k]) for k in a.files):
            raise ValueError("The magnetic solutions differ.")
    surface = (84, 96)
    rules = [(60, 64, 44), (72, 80, 52), (84, 96, 64)]
    paths = [
        V.leg_integral(folder, 2, *rule)[:, -4:]
        for rule, folder in zip(rules, (original, original, refined), strict=True)
    ]
    result = dict(surface=surface, rules=rules, starts=16)
    for width in V.WIDTHS:
        # Use exactly the same surface voltage for all three rules.
        base = V.loops(original, surface, rules[0], width, 16)[:, -4:]
        legs = []
        for value in paths:
            count = value.shape[-1]
            shift = int(count * width / 360)
            difference = value - np.roll(value, -shift, axis=-1)
            legs.append(difference[..., :: count // 16])
        before, after = base.copy(), base.copy()
        before[:2, :, 3:] += legs[1] - legs[0]
        after[:2, :, 3:] += legs[2] - legs[0]
        for label, stride in [(str(width), 1)] + ([("original", 2)] if width == 90 else []):
            metrics = V.measures(after[..., ::stride], before[..., ::stride])
            previous = V.measures(before[..., ::stride], base[..., ::stride])
            result[label] = {}
            for family in ("south", "north"):
                row = metrics[family]
                result[label][family] = dict(
                    scale_V=row["scale_V"],
                    rms=row["rms"],
                    worst=row["worst"],
                    observer=row["observer"],
                    previous=previous[family]["observer"],
                )
                print(label, family, "change (%)", np.round(100 * np.array(row["observer"]), 6))
    return result


def arcs(folder, rows, columns):
    """Integrate the generator, inductive field and magnetic arc."""
    with np.load(folder / "solved.npz") as data:
        psi, upper = data["psi"], data["upper"]
    cases = upper.shape[1]
    top, ideal, _ = B.upper(
        *fields(fixed_igrf=True),
        SHBasis(24, 24),
        dict(
            items=gap_current_items(18, 8, 12),
            upper=upper,
            psi=psi,
            phi=np.zeros_like(psi),
            wind=np.empty((0, 0)),
            switch_columns=np.arange(cases).reshape(-1, 4)[:, 2:],
        ),
        rows,
        columns,
        order=18,
        degree=48,
        steps=0.5,
        starts=32,
        joined=True,
    )
    # Total lower flux is checked independently in switch_response.
    # Its contribution and the lower electric impulse are zero.
    np.savez(folder / f"sixteenths-{rows}-{columns}", top=top, ideal=ideal)


def closed_spectrum(legs, width):
    """Resolve both signs of each harmonic before taking the rms."""
    count = legs.shape[-1]
    shift = int(count * width / 360)
    residual = legs.sum(axis=0)
    loop = residual - np.roll(residual, -shift, axis=-1)
    amplitude = V.spectrum(loop)
    return dict(
        dominant=amplitude.argmax(axis=-1).tolist(),
        peak_V=amplitude.max(axis=-1).tolist(),
        rms_V=np.linalg.norm(amplitude, axis=-1).tolist(),
    )


def line_family(folder, level, rows, columns, nodes, batch):
    """Use separate quadratures for the closed and upper legs."""
    with np.load(folder / "magnetic.npz") as data:
        state = dict(data)
    n, m, c, p, maximum, radial = map(int, state.pop("settings"))
    state.update(
        basis=SHBasis(n, n),
        rule=G.gap_radial_rule(RI, RM, maximum, nodes_per_piece=radial),
        items=gap_current_items(m, c, p),
    )
    B.line_voltage(
        folder.parent, folder.name, level, rows, columns, nodes, batch, state=state, starts=columns
    )


def residuals(folder, surface, rules, width):
    """Join separately traced legs on the same sixteen meridians."""
    legs = []
    spectra = []
    for level, rule in enumerate((rules[0], rules[0], rules[1])):
        lines = V.leg_integral(folder, level, *rule)
        if level == 2:
            lines = np.concatenate((lines[:, :, :1] - lines[:, :, 3:4], lines), axis=2)
        spectra.append(closed_spectrum(lines[:, :, :1], width))
        count = lines.shape[-1]
        shift = int(count * width / 360)
        legs.append((lines - np.roll(lines, -shift, axis=-1))[..., :: count // 16])
    tor, pol = np.concatenate(legs, axis=2)
    electric = np.zeros_like(tor)
    tag = f"sixteenths-{surface[0]}-{surface[1]}.npz"
    detour = np.zeros_like(tor)
    with np.load(folder / tag) as drive, np.load(folder.parent / "history" / "igrf" / tag) as wind:
        top = V.adjacent(np.concatenate((drive["top"], wind["top"]), axis=1), width)[..., ::2]
        low, alternate = [V.adjacent(wind[name], width)[..., ::2] for name in ("bottom", "detour")]
    sample = slice(-low.shape[1], None)
    electric[sample] += low[0]
    pol[sample] += low[1]
    detour[sample] = (alternate - low).sum(axis=0)
    electric[:, 3:] += top[0] + top[1]
    pol[:, 3:] += top[2]
    spectra = {key: np.column_stack([entry[key] for entry in spectra]) for key in spectra[0]}
    return np.stack((tor, pol, electric, detour)), spectra


def voltages(folder, first, last):
    """Measure three widths and the original eight-start test."""
    names = json.loads((folder / "cases.json").read_text())
    small, large = (72, 64), (84, 96)
    report = dict(
        first=first,
        last=last,
        surfaces=[small, large],
        starts=16,
        spectral_starts=[last[0][1], last[0][1], last[1][1]],
        runs={name: {} for name in names},
        history={},
    )
    for width in V.WIDTHS:
        a, _ = residuals(folder, small, first, width)
        b, spectra = residuals(folder, large, last, width)
        take = slice(4 * len(names), None)
        history = V.measures(b[:, take], a[:, take])
        report["history"][str(width)] = {
            key: {k: v for k, v in row.items() if k != "arc_V"} for key, row in history.items()
        }
        if b[:, take].shape[1] != 2 * len(TIMES):
            raise ValueError("Missing history samples.")
        for j, name in enumerate(names):
            take = slice(4 * j, 4 * j + 4)
            for label, stride in [(str(width), 1)] + ([("original", 2)] if width == 90 else []):
                check = V.measures(b[:, take, ..., ::stride], a[:, take, ..., ::stride])
                case = {
                    family: {k: check[family][k] for k in ("scale_V", "rms", "worst", "observer")}
                    for family in V.FAMILIES
                }
                if stride == 1:
                    case["spectrum"] = {key: v[take].tolist() for key, v in spectra.items()}
                report["runs"][name][label] = case
                print(label, name, np.round(100 * np.array(case["closed"]["rms"]), 5))
    return report


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "frozen":
        data = frozen(Path(args[0]) / "igrf", root / "igrf")
        (root / "comparison.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    elif stage == "arcs":
        arcs(root / "igrf", *map(int, args))
    elif stage == "legs":
        line_family(root / "igrf", *map(int, args))
    elif stage == "report":
        rules = np.array(args, int).reshape(2, 2, 3)
        data = voltages(root / "igrf", *rules.tolist())
        (root / "voltages.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        raise ValueError(stage)
