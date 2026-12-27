"""Integrate magnetic work for the IGRF longitude study.

Use the same cap polynomials, both line currents and common
magnetic flux as on the two boundary spheres. Hold the radial
and longitude quadratures fixed while changing the current space.
"""

import sys
from pathlib import Path

import numpy as np
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_flux as flux
from experiments.gap_native import current_convergence as C
from experiments.gap_native import rim_igrf as U
from experiments.gap_native import row_work
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G


def label_modes(labels, lines):
    """Yield the Green matrix and longitude tests for each order."""
    longitude = labels[0]["rule"]["longitude"]
    columns = len(longitude)
    weights = np.concatenate([p["rule"]["weights"] for p in labels] + [np.ones(2)])
    rows = len(weights)
    split = np.cumsum([len(p["rule"]["x"]) for p in labels])[:-1]
    unit = np.eye(rows)
    profiles = np.split(unit[:, :-2], split, axis=1)
    jumps = list(unit[:, -2:].T)
    for m in range((columns - 1) // 2 + 1):
        kernel = G._mode_work(labels, lines, profiles, jumps, m)
        for trig in (np.cos, np.sin) if m else (np.cos,):
            yield kernel, trig(m * longitude), weights


def label_work(labels, lines, q, radius):
    """Pair the pulled currents one Fourier mode at a time.

    q is current per sample divided by r². Remove the angular
    quadrature weights before applying the latitude Green function.
    The two lines carry their own quadrature per radian.
    """
    columns = len(labels[0]["rule"]["longitude"])
    currents = q.reshape(len(q), -1, columns)
    result = np.zeros((len(q), len(q)))
    for kernel, phase, weights in label_modes(labels, lines):
        amplitudes = (currents @ phase) / (2 * np.pi * weights)
        product = amplitudes @ kernel
        for first in range(0, len(q), 256):
            take = slice(first, first + 256)
            result[take] += product[take] @ amplitudes.T
    return 0.5 * radius**4 * (result + result.T)


def pairing(field, items, traced, reference, radius, columns, profile):
    """Pair the signed measures without storing all vector currents."""
    parts, sheets = traced
    labels, lines = reference
    x, _ = G._shell_points(parts, sheets, radius)
    u, _ = G._shell_points(labels, lines, radius)
    q = np.zeros((len(items), len(x)))
    first = 0
    for region, part in zip(C.REGIONS, (*parts, *sheets), strict=True):
        ids, density = C.active_current(field, items, region, radius, part, columns)
        take = slice(first, first + density.shape[1])
        if region[1].startswith("sheet"):
            q[ids, take] = density * profile * part["line_weight"]
        else:
            density *= part["solid_angle"].ravel()
            q[ids, take] = density

        first = take.stop
    exact = label_work(labels, lines, q, radius)
    print("Label work", peak_mib())
    # Keep the potential below 96 MiB, retaining every source
    # for each target. Only the target sum is split.
    block = columns * max(1, (12 * 2**20) // (columns * len(q)))
    work = np.zeros_like(exact)
    for start in range(0, len(x), block):
        target = slice(start, start + block)
        potential = row_work.correction(x, u, q, columns, targets=(x[target], u[target]))
        for first in range(0, len(items), 128):
            take = slice(first, first + 128)
            work[take] += q[take, target] @ potential
        del potential
    del q
    exact += 0.5 * radius**4 * work
    exact += 0.5 * radius**4 * work.T
    return exact


def shells(folder, rows, columns, batch, *, integrate=pairing, items=S.ITEMS):
    """Accumulate complete shells, restarting between batches."""
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=16)
    items = S.profiles(True, items)
    file = folder / f"tor-{rows}-{columns}.npz"
    if file.exists():
        with np.load(file) as saved:
            start = int(saved["done"])
            work = saved["work"]
            if work.shape != (len(items), len(items)):
                raise ValueError("Incompatible current spaces in the shell integral.")
    else:
        start = 0
        work = np.zeros((len(items), len(items)))
    radii = rule["radius"][start : start + batch]
    if not len(radii):
        raise ValueError("The toroidal integration has already finished.")
    field, reference = fields(fixed_igrf=True)
    profile = U.sheet_factor(field, columns)
    stub = items[:1]
    caps = A.reference_caps(reference, stub, RI, RM, rows, columns, 1)
    traced = A.quadratures(field, stub, RI, RM, radii, rows, 32, columns)
    for i, (radius, parts) in enumerate(zip(radii, traced, strict=True), start):
        labels = G.gap_shell_quadrature(reference, stub, RI, RM, radius, caps, 32)
        work += (
            MU0
            * rule["weight"][i]
            * integrate(field, items, parts, labels, radius, columns, profile)
        )
        if not np.isfinite(work).all():
            raise ArithmeticError("Nonfinite shell work.")
        temp = file.with_suffix(".partial.npz")
        np.savez(temp, done=i + 1, work=work)
        temp.replace(file)
        print("Shell", i + 1, "rows", rows, "MiB", peak_mib())
        if peak_mib() > 510:
            break


def refine(folder, rows):
    """Refine toroidal work and compare all current combinations."""
    with np.load(folder / f"tor-{rows}-32.npz") as data:
        if int(data["done"]) != 48:
            raise ValueError("Finish the toroidal integral first.")
        change = data["work"] - np.load(folder / "tor.npy")
    replace_toroidal(folder, change, folder / f"r{rows}")


def replace_toroidal(folder, change, output):
    """Update the inductance in the charge-conserving current space."""
    from scipy.linalg import eigvalsh

    with np.load(folder / "interior.npz") as data:
        free = data["free"]
    with np.load(folder / "system.npz") as coarse:
        H = coarse["H"]
        delta = np.zeros_like(H)
        n = free.shape[1]
        delta[:n, :n] = free.T @ change @ free
        H += delta
        scale = np.sqrt(H.diagonal())
        spectrum = eigvalsh(delta / scale[:, None] / scale, H / scale[:, None] / scale)
        print("Relative energy change", spectrum[0], spectrum[-1])
        output.mkdir(exist_ok=True)
        np.savez(
            output / "system",
            H=H,
            energy_extremes=spectrum[[0, -1]],
            **{k: coarse[k] for k in coarse.files if k != "H"},
        )


if __name__ == "__main__":
    stage, dest, *args = sys.argv[1:]
    folder = Path(dest)
    if stage == "shells":
        shells(folder, *map(int, args))
    elif stage == "refine":
        refine(folder, int(args[0]))
    elif stage == "project":
        flux.project(folder, folder / "chart", 48, 224, 0, cap_profile=S.jacobi_profile)
    elif stage == "integrate":
        first, last = map(int, args)
        if first == 1:
            with np.load(folder / "tor-80-32.npz") as data:
                if int(data["done"]) != 48:
                    raise ValueError("Finish the toroidal integral first.")
                np.save(folder / "tor", data["work"])
        rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
        U.integrate_sources(
            folder, 16, len(S.ITEMS), rule, first, last, toroidal=folder / "tor.npy"
        )
    else:
        raise ValueError(stage)
