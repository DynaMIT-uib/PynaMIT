"""Predict ribbon flux from the two boundary-normal fields, at fixed gap current.

Given normal components on both spheres there is one harmonic magnetic field
in the gap, regular in the lower ball, with these traces (no monopole).
This is the only permitted change of field at fixed volume and separating
sheet currents. It is not the full field of those currents. A nonzero
Faraday defect d = dBr/dt + curl_S E would need a lift with normals -d.
Its ribbon flux is an independent prediction: it uses neither the gap
voltage nor the observed gap flux. Do not apply the lift during evolution.
"""

import numpy as np
from experiments.igrf.spectral_energy import potential_traces_from_normal
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import INNER, OUTER, tube_jacobian


def normal_flux_moments(degrees, trace_moments):
    """Oriented flux per lower/upper *radial* field coefficient, in model areas.

    The supplied full-perimeter moments act on (lower jump, upper total
    potential), not on the normal fields. The lift of either normal affects
    both potentials. The two source-free fields are not counted twice.
    Multiply by the square of the reference radius for physical area.
    """
    unit_normals = np.broadcast_to(np.eye(2)[:, None, :], (2, len(degrees), 2))
    potentials = np.stack(potential_traces_from_normal(degrees, unit_normals))
    return np.einsum("rpk,pks->rsk", trace_moments, potentials)


def analytic_ribbon_fluxes(geometry, paths, order):
    """Integrate uniform and dipole Cartesian fields through actual ribbons.

    Independent of traces, spherical harmonics and the perimeter integral.
    Both analytic fields point along geographic z on their positive axis.
    The oriented area is dx/df cross dx/dq: at f=1 the lower boundary
    runs in increasing transverse label on a cap and on closed leg 1.
    """
    z, w = roots_legendre(order)
    f = (1 + z) / 2
    north = np.array([0.0, 0.0, 1.0])
    result = []
    for region, leg, direction, _, ub, vb in paths:
        angle = np.arcsin(
            np.sqrt(
                (np.asarray(ub) - INNER) / (OUTER - INNER)
                if region == "closed"
                else 1 - OUTER / np.asarray(ub)
            )
        )
        lo, hi = angle if direction == "apex" else vb
        q = (lo + hi + (hi - lo) * z) / 2
        a, v, k = (
            (q, np.full_like(q, vb[0]), 0)
            if direction == "apex"
            else (np.full_like(q, angle[0]), q, 1)
        )
        labels = np.stack(
            np.broadcast_arrays(a[:, None], v[:, None], f[None, :]), axis=-1
        ).reshape(-1, 3)
        x, J = tube_jacobian(geometry[region], labels)
        weight = ((hi - lo) * w[:, None] * w[None, :] / 4).ravel()
        flux = np.zeros(2)
        for side, orientation in (((0, -1), (1, 1)) if region == "closed" else ((leg, 1),)):
            area = np.cross(J[:, 2, side], J[:, k, side]) * (orientation * weight[:, None])
            radius = np.linalg.norm(x[:, side], axis=-1)
            normal = x[:, side] / radius[:, None]
            dipole = (3 * normal[:, 2:] * normal - north) / radius[:, None] ** 3
            flux += [area[:, 2].sum(), np.sum(dipole * area)]
        result.append(flux)
    return np.asarray(result)
