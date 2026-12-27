"""Change magnetic resolution at fixed current and voltage spaces.

Keep the same 2020 IGRF, common upper sheet, two line currents,
and both terms of the Hall work. Eliminate every lower current
with no associated linkage at the selected magnetic degree.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis

from experiments.gap_native import radial_response as R
from experiments.gap_native import rim_identity as V
from experiments.gap_native.radial_report import changes as band_changes
from experiments.gap_native.regional_response import CASES
from experiments.gap_native.separatrix_refinement import eliminate
from experiments.gap_native.static_rim import ITEMS


def unlinked(D, f, indices):
    """Eliminate unused magnetic coordinates at zero voltage.

    A lower current coefficient can be nonzero even when its
    magnetic harmonic is absent. In that case Faraday gives
    an algebraic equation. Solve it with the same Hall work.
    """
    lost = np.setdiff1d(np.arange(len(f)), indices)
    if not len(lost):
        return D[np.ix_(indices, indices)], f[indices], None
    order = np.r_[indices, lost]
    reduced, wind, X, offset = eliminate(D[np.ix_(order, order)], f[order], len(indices))
    return reduced, wind, dict(linked=indices, missing=lost, X=X, offset=offset)


def lower(folder, base, n):
    """Condense the degree-16 current equations in harmonic order."""
    if n not in (6, 12, 16):
        raise ValueError("Use one of the available cumulative shell degrees.")
    basis = SHBasis(16, 16)
    keep = np.flatnonzero(basis.n <= n)
    nm = len(ITEMS) - 1
    indices = np.r_[:nm, nm + keep]
    with np.load(base / "lower" / "reduced.npz") as data:
        D, f, _ = unlinked(data["D"], data["f"], indices)
    (folder / "lower").mkdir()
    np.savez(folder / "lower" / "reduced", D=D, f=f)


def changes(first, last):
    """Compare phasors at identical longitudes on each leg."""
    report = {}
    with np.load(first) as a, np.load(last) as b:
        for key, unit in (("direct", 1e9), ("voltage", 1e9), ("line", 1.0)):
            delta = a[key] - b[key]
            report[key] = (unit * rms(delta)).tolist()
            report[key + "_fraction"] = (rms(delta) / rms(b[key])).tolist()
    return report


def rms(values):
    """Keep case and take rms over both legs and longitude."""
    return np.sqrt(np.mean(abs(values) ** 2, axis=(0, 1)))


def archive(root, path):
    """Compare magnetic truncation to the integration controls."""
    cases = {}
    grids = ("r48b32", "r64b32", "r80b32")
    principal = ("n6", "n12", *grids)
    for name in (*principal, "a64", "b96"):
        levels = (28,) if name in ("a64", "b96") else (20, 26, 28)
        cases[name] = {}
        for p in levels:
            raw = json.loads((root / name / f"cases-48-integrated-{p}.json").read_text())
            if tuple(raw) != tuple(CASES):
                raise ValueError("Mismatched ordering of wind histories.")
            cases[name][p] = raw
    pairs = [
        ("n6", "n12"),
        ("n12", "r64b32"),
        ("r48b32", "r64b32"),
        ("r64b32", "r80b32"),
        ("a64", "r64b32"),
        ("r64b32", "b96"),
    ]
    differences = {}
    for start, stop in pairs:
        data = {}
        for p in sorted(cases[start].keys() & cases[stop].keys()):
            suffix = f"cases-48-integrated-{p}.npz"
            data[p] = changes(root / start / suffix, root / stop / suffix)
        differences[f"{start}_to_{stop}"] = data
    split = {}
    for name in principal:
        folder = root / name
        split[name] = json.loads((folder / "sources.json").read_text())
        differences[name + "_cap"] = changes(
            folder / "cases-48-integrated-26.npz", folder / "cases-48-integrated-28.npz"
        )
    controls = [
        json.loads((root / name / "wind-48-integrated-28.json").read_text()) for name in grids
    ]
    report = dict(
        histories=CASES,
        runs=cases,
        changes=differences,
        sources=split,
        projected=[band_changes(a, b) for a, b in zip(controls[:-1], controls[1:], strict=True)],
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, dest, *args = sys.argv[1:]
    folder = Path(dest)
    if stage == "lower":
        lower(folder, Path(args[0]), int(args[1]))
    elif stage == "maps":
        V.surface_maps(Path(args[0]), folder, 6, 28, magnetic_degree=int(args[1]))
    elif stage == "traces":
        V.traces(folder, folder, 6, 28, magnetic_degree=int(args[0]))
    elif stage == "cases":
        n, p = map(int, args)
        R.wind_cases(folder, folder, None, folder, 48, "integrated", p, magnetic_degree=n)
    elif stage == "repeat":
        updated = Path(args[0])
        for p in (20, 26, 28):
            case = f"cases-48-integrated-{p}.npz"
            diff = changes(folder / case, updated / case)
            print(p, {k: max(v) for k, v in diff.items()})
    elif stage == "report":
        archive(folder, Path(args[0]))
    else:
        raise ValueError(stage)
