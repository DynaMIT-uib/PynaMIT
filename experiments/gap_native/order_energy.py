"""Integrate magnetic energy of the wind, jump and switch fields.

Test response columns directly. The fields of the upper and lower
sheets and their cross terms are kept separate in the poloidal sum.
For toroidal energy recover both angular components inside the gap.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_volume as V
from experiments.gap_native import order_study as S
from experiments.gap_native import rim_igrf as I
from experiments.gap_native import row_work
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def poloidal(state, points):
    """Integrate radial and horizontal fields and vacuum energy."""
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    sample = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=points)
    above, below = G._radial_rows(rule, sample["radius"])
    degree = int(state["settings"][0])
    n = SHBasis(degree, degree).n
    lower = state["rate"][-len(n) :].T
    source = state["source"]
    # rotation is the upper sheet part of P on the upper sphere.
    upper = state["rotation"].T * ((2 * n + 1) / (MU0 * RM))
    groups = np.zeros((len(lower), 3, 3))
    for k in np.unique(n):
        take = n == k
        kernel, w, L, U, _ = V.radial_fields(rule, sample, above, below, k)
        components = np.stack(
            (
                np.einsum("rs,sbj->rbj", kernel, source[:, :, take]),
                L[:, None, None] * lower[:, take],
                U[:, None, None] * upper[:, take],
            )
        )
        groups += np.einsum(
            "irbj,krbj->bik", components.conj() * w[None, :, None, None], components, optimize=True
        ).real
    return groups


def toroidal(folder, rows, columns, points, batch):
    """Accumulate field energy at radii different from assembly."""
    rule = G.gap_radial_rule(RI, RM, 10, nodes_per_piece=points)
    name = f"energy-{rows}-{columns}-{points}"
    ids = [i for i in range(len(rule["radius"])) if not (folder / f"{name}-{i}.npy").exists()][
        :batch
    ]
    if not ids:
        return
    field, base = fields(fixed_igrf=True)
    with np.load(folder / "magnetic.npz") as state:
        _, m, c, p, _, _ = map(int, state["settings"])
        items = gap_current_items(m, c, p)
        currents = state["rate"][: len(items)]
    coefficients = np.column_stack((currents.real, currents.imag))
    caps = G.gap_cap_footprints(base, items[:1], RI, RM, rows, columns)
    band = rows * 3 // 4
    shell = A.quadratures(field, items[:1], RI, RM, rule["radius"][ids], rows, band, columns)
    for j, (parts, lines) in zip(ids, shell, strict=True):
        radius = rule["radius"][j]
        ref = G.gap_shell_quadrature(base, items[:1], RI, RM, radius, caps, band)
        B.traced_sources(
            field,
            items,
            (parts, lines),
            radius,
            columns,
            coefficients,
            I.sheet_factor(field, columns),
        )
        v, q = G._shell_points(parts, lines, radius)
        u, _ = G._shell_points(*ref, radius)
        potential = row_work.correction(v, u, q, columns)
        sheets = G.gap_closure_sheet_by_subtraction(
            parts, lines, *ref, radius, "inner", correction=potential
        )
        integral = 0.0
        for K, part in zip(sheets, parts, strict=True):
            # B_T = -mu0 rhat cross K, with the two quadratures
            # of each phasor stored in different columns.
            components = MU0 * np.stack((K[1], -K[0]))
            real, imag = np.split(components, 2, axis=1)
            square = (real**2 + imag**2).sum(axis=0).reshape(len(currents.T), -1)
            integral += square @ part["solid_angle"].ravel()
        np.save(folder / f"{name}-{j}", integral * radius**2 * rule["weight"][j] / MU0)
        print(j, B.peak_mib())
        if B.peak_mib() > 420:
            break


def compare(root, rules):
    """Measure errors relative to the magnetic work of each state."""
    folder = root / "driven" / "igrf"
    base = root / "r24"
    with np.load(folder / "magnetic.npz") as data:
        state = dict(data)
    system = S.restrict(base, S.FAC, S.LOWER, S.LOAD, S.DEGREE)
    rate = state["rate"]
    work = C.power(rate, system["H"])
    tor = C.power(rate[: system["nf"]], np.load(base / "toroidal.npy"))
    report = dict(
        cases=["east", "west", "jump 1", "jump 2", "switch 1", "switch 2"],
        components=["gap", "lower", "upper"],
        tor_fraction=(tor / work).tolist(),
        levels=[],
    )
    for rows, columns, points in rules:
        tag = f"energy-{rows}-{columns}-{points}"
        integrated = sum(np.load(folder / f"{tag}-{i}.npy") for i in range(2 * points))
        groups = poloidal(state, points)
        pol = groups.sum(axis=(1, 2))
        level = dict(
            rule=[rows, columns, points],
            total=((integrated + pol) / work - 1).tolist(),
            toroidal=((integrated - tor) / work).tolist(),
            poloidal=((pol + tor) / work - 1).tolist(),
            terms=(groups / work[:, None, None]).tolist(),
        )
        print(tag, level["total"], level["poloidal"])
        report["levels"].append(level)
    (root / "energy.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "tor":
        toroidal(root / "driven" / "igrf", *map(int, args))
    elif stage == "compare":
        compare(root, np.array(args, int).reshape(-1, 3).tolist())
    else:
        raise ValueError(stage)
