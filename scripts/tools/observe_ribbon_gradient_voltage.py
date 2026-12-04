"""Physical boundary-gradient voltages on field-line ribbons.

If Br_dot=-curl_S(E), the surface vector potential of that normal
rate is minus the rotated-gradient part of E. The boundary contribution
to ribbon Faraday is then a gradient potential difference. Compute it
from the actual E on the entire sphere: (grad h, grad U)=(grad h,E).
This is an observation; it neither makes E electrostatic nor alters
the boundary condition, magnetic field, or currents.
"""

import numpy as np
from experiments.igrf.surface_scalar import fourier
from scripts.tools.observe_coupled_faraday import INNER, OUTER, surface_coordinates, upper_geometry
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    UPPER_CHARTS,
    boundary_fields,
    boundary_quadrature,
    meridian,
    upper_meridian,
)

# isort: split
# The coupled observer locates the chart and Poisson primitives.
from closed_hodge_check import dual_vectors
from surface_form import SurfaceForm, poisson_inverse


def surface_electric_samples(
    native, options, geometry, field, drives, *, upper, order, longitudes
):
    """Sample E and the surface geometry on both sides of each join.

    The first field is the unchanged-load reference. Subtract it before
    the solve to retain small induced voltages; the reference itself is
    also solved. Two manufactured fields test the gradient projection.
    """
    charts, coordinate, radius = (
        (UPPER_CHARTS, upper_meridian, OUTER) if upper else (CHARTS, meridian, INNER)
    )
    parts = [[] for _ in range(6)]
    axis = np.array([0.3, -0.4, 0.7])
    for tab, area in boundary_quadrature(
        options, geometry, upper=upper, order=order, longitudes=longitudes
    ):
        region = "cap" if tab["region"][0] else "closed"
        patch = charts.index((region, int(tab["leg"][0])))
        angles = tab["labels"][::longitudes, 0]
        q, dq = coordinate(angles, region)
        normal = tab["points"].reshape(-1, longitudes, 3) / radius
        dual = dual_vectors(tab["surface_jacobian"])[0].reshape(-1, longitudes, 2, 3)
        dual[:, :, 0] *= dq[:, None, None]
        E = boundary_fields(native, options, tab, upper=upper, field=field, drive_scale=drives)[1]
        E = E[..., : len(drives)].reshape(-1, longitudes, 3, len(drives))
        # E is local scratch; subtract the same computed reference.
        E[..., 1:] -= E[..., :1].copy()
        gradient = (axis - normal * (normal @ axis)[..., None]) / radius
        values = np.concatenate(
            (E, gradient[..., None], np.cross(normal, gradient)[..., None]), axis=-1
        )
        for dest, part in zip(
            parts,
            (np.full(len(q), patch), q, dual, normal, area.reshape(-1, longitudes), values),
            strict=True,
        ):
            dest.append(part)
    return tuple(np.concatenate(part) for part in parts), axis


def gradient_arc_voltages(samples, geometry, paths, *, upper, intervals, m, degree, rtol):
    """Return differences of U at the oriented boundary arc endpoints.

    U uses a single gauge per sphere and is continuous at chart joins.
    Its gradient is not constrained to equal E: only the surface
    gradient part contributes here. The final two fields are independent
    smooth gradient and rotational tests, in the same orientation.
    """
    *metric, electric = samples
    charts, coordinate, radius = (
        (UPPER_CHARTS, upper_meridian, OUTER) if upper else (CHARTS, meridian, INNER)
    )
    form = SurfaceForm(*metric, charts=charts, intervals=intervals, m=m, degree=degree)
    rhs = form.gradient_work(electric)
    solve, _ = poisson_inverse(form, rtol=rtol)
    potential = solve(rhs)
    # Check the full original work, not just the internal CG criterion.
    residuals = []
    for u, b in zip(potential.transpose(2, 0, 1), rhs.transpose(2, 0, 1), strict=True):
        r = (form.gradient_work(form.gradient(u))[..., 0] - b).ravel()
        r[form.fixed] = 0
        residuals.append(float(np.linalg.norm(r)))
    result = np.zeros((len(paths), electric.shape[-1]))
    normal_differences = np.zeros((len(paths), 3))
    for i, (region, leg, _, _, u, v) in enumerate(paths):
        if upper and region == "closed":
            continue
        for side, sign in ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),):
            tab = surface_coordinates(geometry, side, u, v)[0]
            if upper:
                tab = upper_geometry(geometry, tab)
                sign = -sign
            patch = charts.index((region, side))
            q = coordinate(tab["labels"][:, 0], region)[0]
            start = patch * (form.local_count - 1)
            block = potential[start : start + form.local_count]
            if patch < len(charts) // 2:
                block = block[::-1]
            values = form.bases[patch](q) @ block.reshape(form.local_count, -1)
            at_ends = np.einsum(
                "im,imf->if", fourier(tab["labels"][:, 1], m)[0], values.reshape(2, form.width, -1)
            )
            result[i] += sign * (at_ends[1] - at_ends[0])
            normal_differences[i] += sign * (tab["points"][1] - tab["points"][0]) / radius
    return result, normal_differences, residuals
