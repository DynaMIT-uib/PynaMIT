"""Separate shell longitude, magnetic degree and time at switch-on.

Use the order-12 IGRF wind with the same lower and upper sheets.
Reducing the magnetic degree drops a flux linkage, leaving the
corresponding lower current to follow the algebraic sheet law.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import cap_resolution, changing_winds, local_voltage, lower_igrf
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.magnetic_resolution import unlinked


def check_shell(base, study):
    """Compare both contractions and recompute the worst pair."""
    from kompe.constants import MU0
    from scipy.linalg import eigvalsh

    from experiments.gap_native import apex_shells, production_magnetic, rim_igrf
    from experiments.gap_native.igrf_pairing import RI, RM, fields
    from pynamit.simulation.electrodynamics import gap_inductance as G

    rows, columns = 80, 32
    name = f"tor-{rows}-{columns}.npz"
    with np.load(study / "dense" / name) as a, np.load(study / "factored" / name) as b:
        if int(a["done"]) != 1 or int(b["done"]) != 1:
            raise ValueError("Compare one full shell.")
        reference, trial = a["work"], b["work"]
    scale = np.sqrt(reference.diagonal())
    difference = trial - reference
    error = abs(difference) / scale[:, None] / scale
    i, j = np.unravel_index(error.argmax(), error.shape)
    pair = [S.ITEMS[i], S.ITEMS[j]]
    result = dict(
        currents=len(scale),
        maximum_scaled_difference=float(error[i, j]),
        pair=pair,
        entries_above_5e_12=int((error > 5e-12).sum()),
    )
    print(result)
    del error
    # Bound the change of energy for every balanced current, using
    # the complete inductance, including the two boundary sheets.
    with np.load(base / "interior.npz") as data:
        free = data["free"]
    with np.load(study / "l32" / "system.npz") as data:
        H = data["H"]
    n = free.shape[1]
    change = np.zeros_like(H)
    change[:n, :n] = free.T @ difference @ free
    norm = np.sqrt(H.diagonal())
    for array in (H, change):
        array /= norm
        array /= norm[:, None]
    spectrum = eigvalsh(change, H)
    result["relative_energy_extremes"] = spectrum[[0, -1]].tolist()
    del H, change, free, difference
    # This evaluation propagates the actual source in latitude
    # instead of forming the Green matrix on a row basis.
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=16)
    r = rule["radius"][0]
    result["depth_m"] = float(RM - r)
    field, dipole = fields(fixed_igrf=True)
    all_items = S.profiles(True)
    items = [all_items[i], all_items[j]]
    caps = apex_shells.reference_caps(dipole, items[:1], RI, RM, rows, columns, 1)
    labels = G.gap_shell_quadrature(dipole, items[:1], RI, RM, r, caps, 32)
    parts, lines = next(apex_shells.quadratures(field, items, RI, RM, [r], rows, 32, columns))
    for line in lines:
        line["current"] *= rim_igrf.sheet_factor(field, columns)
    direct = production_magnetic.toroidal_pairing(parts, lines, labels, r)
    entry = MU0 * rule["weight"][0] * direct[0, 1]
    for key, matrix in (("dense", reference), ("factored", trial)):
        result[key + "_vs_direct"] = float((matrix[i, j] - entry) / scale[i] / scale[j])
    print(result)
    if not np.max(abs(spectrum)) < 5e-12:
        raise ArithmeticError("The two contractions changed the physical energy.")
    return result


def extend_poloidal(base, toroidal, target, degree):
    """Project through higher degree on the original 144 shells.

    Check every shared harmonic before retaining the extra ones.
    Use the original panels and the same toroidal work throughout.
    """
    from kompe import SHBasis

    from experiments.gap_native import common_flux

    with np.load(target / "chart" / "chart.npz") as chart:
        if int(chart["magnetic_degree"]) != degree or int(chart["order"]) != S.ALIGNED:
            raise ValueError("Use the same harmonic basis as the volume chart.")
    low = SHBasis(degree, degree).n <= 16
    differences = []
    shells = common_flux.sources(target / "chart", 48, 224, 0, cap_profile=S.jacobi_profile)
    for i, source in enumerate(shells):
        old = np.load(base / f"source-{i}.npy")
        differences.append(np.linalg.norm(source[:, low] - old) / np.linalg.norm(old))
        np.save(target / f"source-{i}", source[:, ~low])
    print("Largest change of resolved shell moments", max(differences))
    if not max(differences) < 1e-11:
        raise ArithmeticError("The shared poloidal sources changed.")
    H = np.load(base / "magnetic-16.npy")
    H += np.load(toroidal / "tor.npy") - np.load(base / "tor.npy")
    np.save(target / "magnetic-16", H)
    del H
    with np.load(base / "traces.npz") as old:
        inner = np.zeros((len(S.ITEMS), len(low)))
        outer = np.zeros_like(inner)
        inner[:, low] = old["inner"]
        outer[:, low] = old["outer"]
    np.savez(target / "traces-16", inner=inner, outer=outer)
    return {"max_relative_change": float(max(differences)), "shells": len(differences)}


def interior(base, toroidal, target, degree):
    """Combine resolved magnetic work with the same lower Ohm law."""
    count = len(S.ITEMS)
    keep, H, inner, outer = lower_igrf.open_magnetic_terms(base, degree, np.arange(count))
    H[:count, :count] += np.load(toroidal / "tor.npy") - np.load(base / "tor.npy")
    target.mkdir(exist_ok=True)
    with np.load(base / "interior.npz") as old:
        linked = np.r_[: count - 1, count - 1 + keep]
        D, f, lift = unlinked(old["D"], old["f"], linked)
        if lift is None:
            raise ValueError("Select a degree below the full degree 16.")
        np.savez(target / "lift", keep=keep, **lift)
        np.savez(
            target / "interior",
            H=H,
            inner=inner,
            outer=outer,
            free=old["free"],
            net=old["net"],
            D=D,
            f=f,
        )


def initial_rates(H, D, f):
    """Evaluate y' and y'' at 0+ for a constant wind from rest."""
    factor = cho_factor(H)
    phases = cho_solve(factor, np.column_stack((f.real, f.imag)))
    acceleration = -cho_solve(factor, D @ phases)
    return phases[:, 0] + 1j * phases[:, 1], acceleration[:, 0] + 1j * acceleration[:, 1]


def initial(system, cap=S.CAP, *, maximum=S.CAP, closed_count=8, order=S.ALIGNED):
    """Differentiate the two voltage diagnostics independently."""
    ids, scale, H, D, f = changing_winds.restrict(
        system, order, cap, maximum=maximum, closed_count=closed_count
    )
    dy, ddy = initial_rates(H, D, f)
    del H, D
    dx = np.zeros_like(system["f"])
    ddx = np.zeros_like(dx)
    dx[ids], ddx[ids] = scale * dy, scale * ddy
    line = system["line"] @ dx
    (F, U), (G, V) = system["boundary"]
    direct = system["ordinary_direct"] @ dx
    voltage = system["ordinary_N"] @ dx
    through = (line[1] - line[0]) / 2
    expected = system["through_N"] @ dx
    traces = dict(
        direct_pA_m2_s=1e12 * direct,
        voltage_pA_m2_s=1e12 * voltage,
        error_pA_m2_s=1e12 * (direct - voltage),
        sum_A_s=line.sum(axis=0),
        sum_error_A_s=line.sum(axis=0) - F @ dx - G @ ddx,
        through_A_s=through,
        through_error_A_s=through - expected,
        initial_sum_A=G @ dx,
        initial_along_V=V @ dx,
        along_V_s=U @ dx + V @ ddx,
    )
    return {k: float(np.sqrt(np.mean(abs(v) ** 2))) for k, v in traces.items()}


if __name__ == "__main__":
    stage, original, directory, *args = sys.argv[1:]
    base, study = Path(original), Path(directory)
    if stage == "check":
        path, report = study / "first-shell.json", check_shell(base, study)
    elif stage == "extend":
        number, source = args
        target = study / f"n{number}"
        path = target / "shells.json"
        report = extend_poloidal(base, study / source, target, int(number))
    elif stage == "integrate":
        from experiments.gap_native import rim_igrf
        from experiments.gap_native.igrf_pairing import RI, RM
        from pynamit.simulation.electrodynamics import gap_inductance as G

        (number,) = args
        target = study / f"n{number}"
        rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
        rim_igrf.integrate_sources(
            target, int(number), len(S.ITEMS), rule, first=17, source_min=17
        )
    elif stage == "interior":
        number, source = args
        interior(base, study / source, study / f"n{number}", int(number))
    elif stage == "couple":
        (number,) = args
        target = study / f"n{number}"
        local_voltage.couple(
            target / "interior.npz",
            base / "check",
            base / "surface.npz",
            target / "system",
            items=S.ITEMS,
            magnetic_degree=int(number),
        )
    elif stage == "wind":
        (tag,) = args
        target = study / tag
        path = target / "endpoint.json"
        with np.load(target / "lift.npz") as reconstruction:
            report = cap_resolution.wind(base, target, reconstruction=reconstruction)
    elif stage == "initial":
        (tag,) = args
        target = study / tag
        path = target / "initial.json"
        with np.load(target / "system.npz") as system:
            report = initial(system)
        print(tag, report)
    else:
        raise ValueError(stage)
    if stage in ("check", "initial", "wind", "extend"):
        path.write_text(json.dumps(report, allow_nan=False) + "\n")
