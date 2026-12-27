"""Integrate the two ordered halves of a same-cap magnetic pair.

The Green function integrated around a row changes slope when
the two row labels coincide. Integrate each side separately,
holding the source label z fixed. Reversing a pair also changes
which longitude is integrated by interpolation. The analytic
dipole Green function retains the original shell rules.
"""

import sys
from pathlib import Path

import numpy as np
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.special import roots_jacobi

from experiments.gap_native import apex_shells as A
from experiments.gap_native import row_work
from experiments.gap_native.cap_product import cap_density
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G


def triangle(outer, inner, *, poleward=True):
    """Map the target to either side of z, integrating v dv.

    On z<u<1 take u=1-(1-z)v². On 0<u<z take u=z(1-v²).
    In both cases concentrate nodes near the poleward endpoint.
    """
    z, w = G._unit_gauss(outer)
    nodes, weights = roots_jacobi(inner, 0, 1)
    v = (1 + nodes) / 2
    width = 1 - z if poleward else z
    end = np.ones_like(z) if poleward else z
    u = end[:, None] - width[:, None] * v**2
    return z, u, (w * width)[:, None] * (weights / 2)


def labels(r, z, longitude):
    """Give unit directions on the dipole sphere up to reflection."""
    c = np.sqrt(r / RM * (1 - z**2))[:, None]
    x = np.sqrt(1 - r / RM * (1 - z**2))[:, None]
    phi = np.deg2rad(longitude)
    return np.stack(
        (c * np.cos(phi), c * np.sin(phi), np.broadcast_to(x, (len(z), len(phi)))), axis=-1
    )


def integrate(field, radial, z, u, weights, columns):
    """Integrate the kernel in radius before pairing the currents."""
    longitude = np.arange(columns) * (360 / columns)
    coords = np.column_stack((z, u)).ravel()
    apex_radius = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    drop = apex_radius * coords**2 / (1 - coords**2)
    derivative = 2 * apex_radius * coords / (1 - coords**2) ** 2
    apex, flux = A.apex_surface(
        field, np.repeat(RM + drop, columns), np.tile(longitude, len(coords))
    )
    flux = (flux.reshape(len(coords), columns) * derivative[:, None]).reshape(len(z), -1, columns)
    # The smallest polar distance is the product of two nodes.
    # Allow longer descents with exactly the same field-line step.
    r = radial["radius"]
    crossings = A.descending_crossings(
        field, apex, r, first_drop=np.repeat(drop + (RM - r[0]), columns), max_steps=3200
    )
    kernel = np.zeros((2, len(z), u.shape[1] * columns, columns))
    unit = np.eye(columns)
    for radius, dr, grids in zip(r, radial["weight"], crossings, strict=True):
        reference = labels(radius, coords, longitude).reshape(len(z), -1, 3)
        for side, grid in enumerate(grids):
            points = G._shell_vectors(grid).reshape(len(z), -1, 3)
            for j, (x, b) in enumerate(zip(points, reference, strict=True)):
                kernel[side, j] += dr * row_work.correction(
                    x[:columns], b[:columns], unit, columns, targets=(x[columns:], b[columns:])
                )
    work = 0
    for j in range(len(z)):
        source = cap_density(z[j : j + 1], longitude, flux[j, 0])
        target = cap_density(u[j], longitude, flux[j, 1:])
        target *= np.repeat(weights[j], columns)[:, None]
        work = work + (source.T @ (kernel[:, j].transpose(0, 2, 1) @ target))
    return MU0 * (2 * np.pi / columns) ** 2 * (work + work.transpose(0, 2, 1))


def blocks(out, outer, inner, columns, start, stop, *, poleward):
    """Accumulate a consecutive interval of the outer Gauss rule."""
    z, u, w = triangle(outer, inner, poleward=poleward)
    radial = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=16)
    field, _ = fields(fixed_igrf=True)
    result = integrate(field, radial, z[start:stop], u[start:stop], w[start:stop], columns)
    # Each file includes the transpose for a one-sided control.
    prefix = "block" if poleward else "reverse"
    np.savez(out / f"{prefix}-{start}", work=result, stop=stop, rule=(outer, inner, columns))
    print(start, stop, peak_mib(), np.linalg.norm(result))


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode in ("blocks", "reverse"):
        blocks(Path(folder), *map(int, args), poleward=mode == "blocks")
    else:
        raise ValueError(mode)
