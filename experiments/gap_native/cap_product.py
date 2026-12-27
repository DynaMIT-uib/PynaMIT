"""Integrate the angular Green function's cusp by polynomial moments.

This is a verification rule for the two same-cap interactions.
Leave the full traced angular integral unchanged away from this
subtraction. Use the same current profiles and angular samples
at the source and target. No coefficient is fitted to a solution.
"""

import sys
from pathlib import Path

import numpy as np
from kompe.constants import MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.longitude_magnetic import replace_toroidal
from pynamit.simulation.electrodynamics import gap_inductance as G


def cap_density(z, longitude, flux, *, items=S.ITEMS):
    """Return current per dz dlambda for either cap, up to sign."""
    items = [item for item in S.profiles(True, items) if item[0] == "north"]
    rule = dict(tau=z, longitude=longitude)
    return G.fac_rule_matrix(items, rule, "north", None) * flux.ravel()[:, None]


def metric(grid, jacobian):
    """Divide solid angle per dz dlambda by squared row speed."""
    rows, columns = jacobian.shape
    k = np.fft.fftfreq(columns, 1 / columns)
    position = G._shell_vectors(grid).reshape(rows, columns, 3)
    derivative = np.fft.ifft(1j * k[None, :, None] * np.fft.fft(position, axis=1), axis=1).real
    return jacobian / np.einsum("ijk,ijk->ij", derivative, derivative)


def cap_integrals(field, radial, rows, columns):
    """Integrate the cusp strength of each flux tube over radius."""
    z, w = G._unit_gauss(rows)
    area = w[:, None] * (2 * np.pi / columns)
    crossings, measure = A.shell_rows(field, RM, 1, rows, columns, radial["radius"])
    flux = measure.reshape(rows, columns) / area
    total = np.zeros((2, rows, columns))
    for r, dr, grids in zip(radial["radius"], radial["weight"], crossings, strict=True):
        x = np.sqrt(1 - r / RM * (1 - z * z))
        label = z / ((1 - z * z) * x)
        for side, grid in enumerate(grids):
            br = np.asarray(field.evaluate(grid, r))[0].reshape(rows, columns)
            J = flux / (r**2 * abs(br))
            total[side] += dr * (metric(grid, J) - label[:, None])
    return total, flux


def cusp_weights(rows):
    """Integrate |s-z| times the source minus the ordinary Gauss sum.

    Apply the cumulative rule to (z-s) f(s) on each side of the
    target z. Exact for every polynomial f through degree rows-2.
    """
    z, w = G._unit_gauss(rows)
    distance = z[:, None] - z
    both = (G.cumulative_matrix(rows) - w) * distance
    return both - abs(distance) * w


def integrate(rows, columns, *, items=S.ITEMS):
    """Replace only the term linear in absolute row separation."""
    field, _ = fields(fixed_igrf=True)
    radial = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=16)
    moments, flux = cap_integrals(field, radial, rows, columns)
    z, w = G._unit_gauss(rows)
    density = cap_density(z, 360 * np.arange(columns) / columns, flux, items=items)
    integral = cusp_weights(rows) @ density.reshape(rows, -1)
    work = np.zeros((len(items), len(items)))
    for name, slope in zip(("south", "north"), moments, strict=True):
        # The longitudinal integral gives -slope |s-z| / 2.
        factor = -0.5 * MU0 * slope * w[:, None] * (2 * np.pi / columns)
        pair = density.T @ (factor.ravel()[:, None] * integral.reshape(density.shape))
        ids = [i for i, item in enumerate(items) if item[0] == name]
        work[np.ix_(ids, ids)] = (pair + pair.T) / 2
    return work


if __name__ == "__main__":
    root, folder, order, *args = sys.argv[1:]
    base = Path(root)
    dest = Path(folder)
    rows = int(order)
    if args:
        archive, count = args
        source, columns = Path(archive), int(count)
    else:
        source, columns = base, 32
    with np.load(source / f"tor-{rows}-{columns}.npz") as data:
        if data["done"] != 48:
            raise ArithmeticError("Incomplete radial grid.")
        toroidal = data["work"]
    toroidal += integrate(rows, columns)
    dest.mkdir(exist_ok=True)
    np.save(dest / "tor", toroidal)
    replace_toroidal(base, toroidal - np.load(base / "tor.npy"), dest)
