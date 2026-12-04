"""Isolate the geometry in the steady, boundary-loaded IGRF problem.

At steady state D x = -f: magnetic energy and volume quadrature do not
enter. Rebuild both boundary loads with one geometry, retain every free
potential and current, and test curl(E)=0 and endpoint mapping directly.
This is not a dynamic trajectory or a full-model acceptance check.

The preceding QR coordinates and lower SH subtraction are invertible
basis changes inside the retained potential space. Reusing them does
not reuse old geometric integrals. Current balance and the particular
transmission lifting are rebuilt from the supplied geometry.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from lower_enrichment import regional_traces
from scipy.linalg import solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    current_flux_density,
    endpoint_coordinates,
    endpoint_sheet_current,
)
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_sources,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    closed_refinement_traces,
    enriched_potential_traces,
    lower_interface_traces,
)
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    current_coordinates,
    lower_potential_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import (
    lower_sheet_current_array,
    tube_jacobian,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def lower_surface_jacobian(geometry, table):
    """Return the two physical tangents of each lower-sphere chart."""
    jacobian = np.empty((len(table["points"]), 2, 3))
    for region, name in enumerate(("closed", "cap")):
        selected = table["region"] == region
        if np.any(selected):
            jac = tube_jacobian(geometry[name], table["labels"][selected])[1]
            jacobian[selected] = jac[np.arange(len(jac)), :2, table["leg"][selected]]
    return jacobian


def closed_current_modes(geometry, table, degree, *, source_order, longitude_degree=12):
    """Evaluate extra closed FAC modes with exactly zero net current."""
    # Each closed tube has equal and opposite endpoint currents. These
    # modes need no new global constraint or singular cap lifting.
    split = np.column_stack(
        (np.where(table["region"] == 0, table["labels"][:, 0], np.pi / 2), table["labels"][:, 1])
    )
    rules, membership = np.unique(split, axis=0, return_inverse=True)
    width = 2 * longitude_degree + 1
    retained = np.zeros((degree + 1, width), dtype=bool)
    retained[:4, :25] = True
    result = np.empty((len(split), 3, int(np.sum(~retained))))
    for index, (angle, longitude) in enumerate(rules):
        rows = membership == index
        K = endpoint_sheet_current(
            geometry["closed"]["boundaries"][INNER],
            table["points"][rows],
            angle=angle,
            longitude=longitude,
            order=source_order,
            radial_degree=degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        result[rows] = K.sum(axis=2)[..., ~retained.ravel()]
    return result


def cap_current_coordinates(geometry, degree, longitude_degree):
    """Bounded extra cap FAC, with zero net current on each leg.

    Start from [P_p(2t-1)-(-1)^p]/t, p>=4, t=sin(angle).
    Subtract its mean flux using the existing constant-alpha mode
    (P1+P0)/t=2. This preserves the zero grazing residue and pole
    regularity. Together with the original globally balanced space,
    these columns span the entire enlarged balanced space: the mean
    subtraction only changes coordinates, not an additional constraint.
    """
    width = 2 * longitude_degree + 1
    T = np.zeros(((degree + 1) * width, (degree - 3) * width))
    for p in range(4, degree + 1):
        columns = (p - 4) * width + np.arange(width)
        T[p * width + np.arange(width), columns] = 1
        T[np.arange(width), columns] = -((-1) ** p)
    z, w = roots_legendre(64)
    angles, longitude = np.broadcast_arrays(
        (z[:, None] + 1) * np.pi / 4, np.arange(128) * 2 * np.pi / 128
    )
    density = current_flux_density(
        geometry["cap"]["boundaries"][INNER],
        angles,
        longitude,
        radial_degree=degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    balance = np.einsum("avk,a->k", density.reshape(64, 128, -1), w) * np.pi**2 / 256
    mean = (balance @ T) / (balance[0] + balance[width])
    T[0] -= mean
    T[width] -= mean
    return T, balance


def cap_current_modes(
    geometry, table, coordinates, *, source_order, longitude_degree, lower, amplitudes=None
):
    """Evaluate bounded FAC loads, optionally for a batch of fields.

    Amplitudes have axes (two-leg current coordinate, field). Contract
    their coordinate map before applying the fixed Green quadrature.
    """
    width = 2 * longitude_degree + 1
    degree = len(coordinates) // width - 1
    count = 2 * coordinates.shape[1] if amplitudes is None else amplitudes.shape[1]
    result = np.zeros((len(table["points"]), 3, count))
    if coordinates.shape[1] == 0:
        return result
    cap_coordinates = (
        None
        if amplitudes is None
        else coordinates @ amplitudes.reshape(2, coordinates.shape[1], -1)
    )
    split = np.column_stack(
        (np.where(table["region"] == 1, table["labels"][:, 0], 0), table["labels"][:, 1])
    )
    rules, membership = np.unique(split, axis=0, return_inverse=True)
    for index, (angle, longitude) in enumerate(rules):
        rows = membership == index
        K = endpoint_sheet_current(
            geometry["cap"]["boundaries"][INNER if lower else OUTER],
            table["points"][rows],
            angle=angle,
            longitude=longitude,
            order=source_order,
            radial_degree=degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        result[rows] = (
            (K @ coordinates).reshape(np.sum(rows), 3, -1)
            if amplitudes is None
            else np.einsum("pcli,lik->pck", K, cap_coordinates, optimize=True)
        )
    if not lower:
        # The upper load is g=-K; hence its tangential B is -n cross K.
        result = -np.cross(table["points"] / OUTER, result.transpose(2, 0, 1)).transpose(1, 2, 0)
    return result


def lower_potential_coordinate_matrix(h):
    """Map saved free potentials into raw SH and regional scalar values.

    This preserves the declared trial, without projecting its physical
    field. Contract scalar amplitudes before expensive evaluation, but
    form trial gradients before quadratic work: transforming a rounded
    raw Gram matrix loses small differences between overlapping modes.
    """
    if "lower_potential_harmonics" in h:
        raise ValueError("A harmonic-only trial does not use the raw regional coordinate map.")
    degree = int(h["lower_potential_degree"])
    ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    regional = h["lower_interface_coordinates"]
    transform = np.zeros((len(ell) + regional.shape[0], len(ell) + regional.shape[1]))
    transform[ordering, np.arange(len(ell))] = (
        -INNER * (2 * ell[ordering] + 1) / (ell[ordering] * (ell[ordering] + 1))
    )
    transform[: len(ell), len(ell) :] = -h["projection"] @ regional
    transform[len(ell) :, len(ell) :] = regional
    return transform


def refined_lower_potential_traces(trial, table, jacobian, *, closed_knots, longitude_degree):
    """Nested potential refinement, without new FAC or sheet sources.

    First insert closed-belt spline knots with all requested Fourier
    modes, then add the missing longitude modes of the original
    regional space. Scalar values and gradients share this ordering.
    Original potentials remain independent; no fitting or projection
    of their fields defines the added functions.
    """
    base_degree = int(trial["lower_interface_longitude_degree"])
    if longitude_degree < base_degree:
        raise ValueError("A nested refinement cannot remove existing longitude modes.")
    options = dict(
        radial_degree=int(trial["lower_interface_order"]),
        radial_intervals=int(trial["lower_interface_intervals"]),
        longitude_degree=longitude_degree,
    )
    value, gradient = closed_refinement_traces(
        table["labels"], table["region"], table["leg"], jacobian, knots=closed_knots, **options
    )
    if longitude_degree == base_degree:
        return value, gradient
    hermite = bool(trial.get("lower_interface_hermite_traces", False))
    shared = bool(trial["lower_interface_shared_footprints"])
    regional, derivative = lower_interface_traces(
        table["labels"],
        table["region"],
        table["leg"],
        jacobian,
        **options,
        logarithmic=bool(trial["lower_interface_logarithmic"]),
        shared_footprints=shared,
        hermite_traces=hermite,
    )
    width = 2 * longitude_degree + 1
    raw_indices = np.arange(regional.shape[1] + int(hermite and shared))
    if hermite and shared:
        # The gauge-free basis omits one m=0 equatorial value column.
        bubbles = options["radial_intervals"] + options["radial_degree"] - 4
        raw_indices = np.delete(raw_indices, 4 * bubbles * width)
    added = raw_indices % width > 2 * base_degree
    return (
        np.concatenate((value, regional[:, added]), axis=-1),
        np.concatenate((gradient, derivative[..., added]), axis=-1),
    )


def lower_potential_coefficients(h, projection, amplitudes):
    """Prepare harmonic and regional coefficients from amplitudes.

    Combine overlapping harmonics before synthesis. These coefficients
    depend on the state, not evaluation points, so prepare them once
    before repeated source or observation integration.
    """
    if "lower_potential_harmonics" in h:
        return h["lower_potential_harmonics"] @ amplitudes, None
    degree = int(h["lower_potential_degree"])
    ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    regional = h["lower_interface_coordinates"]
    coefficients = regional @ amplitudes[len(ell) :] if regional.shape[1] else None
    harmonics = (
        -(projection @ coefficients)
        if coefficients is not None
        else np.zeros_like(amplitudes[: len(ell)], dtype=np.result_type(amplitudes, float))
    )
    factor = -INNER * (2 * ell[ordering] + 1) / (ell[ordering] * (ell[ordering] + 1))
    harmonics[ordering] += np.einsum("i,i...->i...", factor, amplitudes[: len(ell)])
    return harmonics, coefficients


def lower_potential_traces(
    h,
    geometry,
    table,
    projection,
    *,
    coefficients=None,
    include_scalar=True,
    include_gradient=True,
):
    """Evaluate the scalar jump chi and gradient used by the lower load.

    Native harmonics and regional functions have independent amplitudes.
    Their overlap subtraction is a coordinate change, not a filter.
    Optional coefficients are the prepared harmonic/regional pair.
    Gradient-only loads can omit the scalar's dense coordinate product;
    scalar Green integrals can omit derivative bases and Jacobians.
    """
    if "lower_potential_harmonics" in h:
        # This trial defines the free scalar by these coefficients,
        # including at the boundary. Do not mix its continuation with
        # the unprojected regional gradients used by older trials.
        degree = int(h["lower_potential_harmonic_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        harmonics = h["lower_potential_harmonics"] if coefficients is None else coefficients[0]
        _, _, Y, G = spherical_arrays(table["points"], basis, include_gradient=include_gradient)
        return (Y @ harmonics if include_scalar else None), (
            np.einsum("pci,i...->pc...", G, harmonics, optimize=True) / INNER
            if include_gradient
            else None
        )
    degree = int(h["lower_potential_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    _, _, Y, G = spherical_arrays(table["points"], basis, include_gradient=include_gradient)
    if coefficients is not None:
        harmonics, regional_coefficients = coefficients
        value = Y @ harmonics if include_scalar else None
        gradient = (
            np.einsum("pci,i...->pc...", G, harmonics, optimize=True) / INNER
            if include_gradient
            else None
        )
        if regional_coefficients is None:
            return value, gradient
    else:
        ell = np.asarray(basis.n)
        ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
        factor = -(2 * ell + 1) / (ell * (ell + 1))
        smooth = (INNER * Y * factor)[..., ordering] if include_scalar else None
        smooth_gradient = (G * factor)[..., ordering] if include_gradient else None
        if h["lower_interface_coordinates"].shape[1] == 0:
            return smooth, smooth_gradient
    regional, regional_gradient = regional_traces(
        table,
        geometry,
        int(h["lower_interface_order"]),
        logarithmic=bool(h["lower_interface_logarithmic"]),
        shared_footprints=bool(h["lower_interface_shared_footprints"]),
        radial_intervals=int(h["lower_interface_intervals"]),
        longitude_degree=int(h.get("lower_interface_longitude_degree", 12)),
        hermite_traces=bool(h.get("lower_interface_hermite_traces", False)),
        include_gradient=include_gradient,
        closed_log_remainder=bool(h.get("lower_closed_log_remainder", False)),
    )
    if coefficients is None:
        gradient = None
        coordinates = h["lower_interface_coordinates"]
        if include_gradient:
            # One shared coordinate transform over all point/components,
            # not hundreds of tiny BLAS products with the same matrix.
            shape = regional_gradient.shape
            residual = regional_gradient.reshape(-1, shape[-1])
            residual = (
                residual - G.reshape(len(table["points"]) * 3, G.shape[-1]) @ projection / INNER
            )
            regional_gradient = (residual @ coordinates).reshape(*shape[:2], -1)
            gradient = np.concatenate((smooth_gradient, regional_gradient), axis=-1)
    else:
        if include_gradient:
            gradient += np.einsum(
                "pci,i...->pc...", regional_gradient, regional_coefficients, optimize=True
            )
    if include_scalar:
        if coefficients is None:
            value = np.concatenate((smooth, (regional - Y @ projection) @ coordinates), axis=-1)
        else:
            value += regional @ regional_coefficients
    elif coefficients is None:
        value = None
    return value, gradient


def potential_boundary_modes(h, geometry, table, projection, *, lower, amplitudes=None):
    """Free potential loads: lower sheet K or upper tangential B.

    Evaluate the analytic gradients before any source interpolation.
    The same shapes enter assembly and independent work integration.
    If supplied, contract amplitudes before the dense coordinate map.
    """
    if lower:
        coefficients = (
            None if amplitudes is None else lower_potential_coefficients(h, projection, amplitudes)
        )
        _, free = lower_potential_traces(
            h, geometry, table, projection, coefficients=coefficients, include_scalar=False
        )
        n = table["points"] / INNER
        free = np.cross(n, free.transpose(2, 0, 1)).transpose(1, 2, 0)
    else:
        _, jac = tube_jacobian(geometry["cap"], table["labels"])
        _, free = enriched_potential_traces(
            table["points"],
            table["labels"],
            table["leg"],
            jac[np.arange(len(jac)), :, table["leg"]],
            SHBasis(16, 16, legendre_method="scipy"),
            interface_order=int(h["upper_interface_radial_degree"]),
            longitude_degree=12,
        )
        coordinates = h["upper_potential_coordinates"]
        free = free @ (coordinates if amplitudes is None else coordinates @ amplitudes)
    return free


def boundary_modes(
    h,
    geometry,
    table,
    projection,
    Q,
    lifting,
    *,
    lower,
    closed_degree=3,
    closed_longitude_degree=12,
):
    """Physical boundary loads: free potentials followed by FAC."""
    free = potential_boundary_modes(h, geometry, table, projection, lower=lower)
    if lower:
        n = table["points"] / INNER
        particular = table["sheet_current"] @ Q + np.cross(
            n, (table["footprint_potential"][:, 4:7] @ lifting).transpose(2, 0, 1)
        ).transpose(1, 2, 0)
    else:
        particular = table["source_field"] @ Q
    result = np.concatenate((free, particular), axis=-1)
    extra_count = (closed_degree + 1) * (2 * closed_longitude_degree + 1) - 100
    if extra_count:
        extra = table["closed_current"] if lower else np.zeros((*result.shape[:2], extra_count))
        result = np.concatenate((result, extra), axis=-1)
    if "cap_current" in table:
        result = np.concatenate((result, table["cap_current"]), axis=-1)
    if lower and "paired_lower_coordinates" in h:
        # The same scalar Green shapes supply grad(chi) for FAC and
        # n cross grad(chi) for independent potential amplitudes.
        # Remove only their overlap with existing free potentials.
        paired = np.cross(n, table["cap_current"].transpose(2, 0, 1)).transpose(1, 2, 0)
        paired -= free @ h["paired_lower_projection"]
        result = np.concatenate((result, paired @ h["paired_lower_coordinates"]), axis=-1)
    return result


def potential_work_moments(h, geometry, table, projection, electric, *, lower):
    """Integrate all free-potential tests against an electric field.

    Apply dense coordinate maps to the integrated moments, not at
    every quadrature point. These are the exact duals of the potential
    boundary loads: K=n cross grad(chi) and g=-n cross grad(U).
    A small total power does not imply these individual tests vanish.
    Electric fields have axes (point, component[, field]); batch before
    applying the dense map rather than repeating it at points.
    """
    n = table["points"] / (INNER if lower else OUTER)
    normal = n if electric.ndim == 2 else n[..., None]
    rotated = np.cross(electric, normal, axis=1) * (1 if lower else -1)
    weighted = table["weights"].reshape((-1,) + (1,) * (electric.ndim - 1)) * rotated
    if lower:
        if "lower_potential_harmonics" in h:
            degree = int(h["lower_potential_harmonic_degree"])
            basis = SHBasis(degree, degree, legendre_method="scipy")
            G = spherical_arrays(table["points"], basis)[3]
            return (
                h["lower_potential_harmonics"].T
                @ np.einsum("pci,pc...->i...", G, weighted)
                / INNER
            )
        degree = int(h["lower_potential_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        _, _, _, G = spherical_arrays(table["points"], basis)
        smooth = np.einsum("pci,pc...->i...", G, weighted)
        ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
        factor = -(2 * ell + 1) / (ell * (ell + 1))
        native = (factor.reshape((-1,) + (1,) * (smooth.ndim - 1)) * smooth)[ordering]
        if h["lower_interface_coordinates"].shape[1] == 0:
            return native
        _, gradient = regional_traces(
            table,
            geometry,
            int(h["lower_interface_order"]),
            logarithmic=bool(h["lower_interface_logarithmic"]),
            shared_footprints=bool(h["lower_interface_shared_footprints"]),
            radial_intervals=int(h["lower_interface_intervals"]),
            longitude_degree=int(h.get("lower_interface_longitude_degree", 12)),
            hermite_traces=bool(h.get("lower_interface_hermite_traces", False)),
            closed_log_remainder=bool(h.get("lower_closed_log_remainder", False)),
        )
        regional = np.einsum("pci,pc...->i...", gradient, weighted) - projection.T @ smooth / INNER
        return np.r_[native, h["lower_interface_coordinates"].T @ regional]
    _, jac = tube_jacobian(geometry["cap"], table["labels"])
    _, gradient = enriched_potential_traces(
        table["points"],
        table["labels"],
        table["leg"],
        jac[np.arange(len(jac)), :, table["leg"]],
        SHBasis(16, 16, legendre_method="scipy"),
        interface_order=int(h["upper_interface_radial_degree"]),
        longitude_degree=12,
    )
    return h["upper_potential_coordinates"].T @ np.einsum("pci,pc...->i...", gradient, weighted)


def steady_checks(
    h,
    geometry,
    projection,
    Q,
    lifting,
    state,
    *,
    source_order,
    step,
    closed_degree=3,
    closed_longitude_degree=12,
    cap_coordinates=None,
    cap_longitude_degree=2,
    cap_legs=(0,),
    lines=(("closed", 0.8, 1.3), ("cap", 0.4, 0.7)),
    extra_lower_gradient=None,
):
    """Check off-grid electric equations and current continuity.

    An additional scalar-potential gradient may be evaluated directly
    from a refined trial. It contributes n cross grad(chi) to K, not
    an independent fitted electric field or an added FAC source.
    """
    field = igrf_snapshot()
    lower_count, upper_count = (
        int(h["upper_interface_start"]),
        len(h["upper_potential_coordinates"]),
    )
    extra_count = (closed_degree + 1) * (2 * closed_longitude_degree + 1) - 100
    cap_count = 0 if cap_coordinates is None else 2 * cap_coordinates.shape[1]
    current = lower_count + upper_count + np.arange(Q.shape[1] + extra_count + cap_count)
    amplitudes = state[current]
    raw_current = Q @ amplitudes[: Q.shape[1]]
    active = {
        True: np.r_[np.arange(lower_count), current],
        False: np.r_[lower_count + np.arange(upper_count), current],
    }
    if "paired_lower_coordinates" in h:
        count = len(h["paired_lower_coordinates"])
        active[True] = np.r_[active[True], np.arange(len(state) - count, len(state))]
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    checks = []
    endpoints = [
        (region, angle, longitude, leg)
        for region, angle, longitude in lines
        for leg in ((0,) if region == "closed" else cap_legs)
    ]
    for region, angle, longitude, endpoint_leg in endpoints:
        ends = []
        for leg, lower in (
            ((0, True), (1, True))
            if region == "closed"
            else ((endpoint_leg, False), (endpoint_leg, True))
        ):
            labels = np.array([angle, longitude, float(lower)]) + offsets
            points, jac = tube_jacobian(geometry[region], labels)
            points, jac = points[:, leg], jac[:, :, leg]
            table = dict(
                points=points,
                labels=labels,
                region=np.full(len(points), int(region == "cap")),
                leg=np.full(len(points), leg),
            )
            if lower:
                table["sheet_current"] = lower_sheet_current_array(
                    geometry, table, order=source_order, radial_degree=3, longitude_degree=12
                )
                table["footprint_potential"], _ = lower_potential_array(
                    field,
                    geometry,
                    table,
                    order=source_order,
                    radial_degree=3,
                    longitude_degree=12,
                    inner_trace=True,
                    transmission_lifting=True,
                    grazing_lifting=True,
                )
                if extra_count:
                    table["closed_current"] = closed_current_modes(
                        geometry,
                        table,
                        closed_degree,
                        source_order=source_order,
                        longitude_degree=closed_longitude_degree,
                    )
            else:
                table["curl_free_current"] = upper_curl_free_current_array(
                    geometry, table, order=source_order, radial_degree=3, longitude_degree=12
                )
                table["upper_potential"], _ = grazing_potential_array(
                    tube_sheet_geometry(geometry["cap"]),
                    points,
                    longitude_degree=12,
                    probe_longitudes=np.unique(labels[:, 1]),
                )
                table["source_field"] = upper_boundary_source_field(table)
            if cap_coordinates is not None:
                table["cap_current"] = cap_current_modes(
                    geometry,
                    table,
                    cap_coordinates,
                    source_order=source_order,
                    longitude_degree=cap_longitude_degree,
                    lower=lower,
                )
            modes = boundary_modes(
                h,
                geometry,
                table,
                projection,
                Q,
                lifting,
                lower=lower,
                closed_degree=closed_degree,
                closed_longitude_degree=closed_longitude_degree,
            )
            load = (modes @ state[active[lower]])[..., None]
            if lower and extra_lower_gradient is not None:
                load[..., 0] += np.cross(points / INNER, extra_lower_gradient(table))
            current_load, electric, drive = boundary_electric(
                field, points, load, sheet_current=load if lower else None
            )
            electric = electric[..., 0] + drive
            derivatives = np.einsum("s,asc->ac", [1, -8, 8, -1], electric[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            n = points[0] / np.linalg.norm(points[0])
            curl = (jac[0, 1] @ derivatives[0] - jac[0, 0] @ derivatives[1]) / (
                n @ np.cross(jac[0, 0], jac[0, 1])
            )
            B = field(points[:1])[0][0]
            b = B / np.linalg.norm(B)
            # Independently differentiate K (lower) or g (upper), then
            # compare with j_r=alpha B_r from the transported FAC state.
            # Off-interface probes contain volume FAC, not delta sheets.
            u = np.array([endpoint_coordinates(region, angle)[0]])
            v = np.array([longitude])
            profile = source_profile(region, u, v, 3, 12, cap_profile="grazing")[0]
            start = 0 if region == "closed" else 100 * (leg + 1)
            alpha = profile @ raw_current[start : start + 100]
            if region == "closed" and extra_count:
                profile = source_profile(
                    region, u, v, closed_degree, closed_longitude_degree, cap_profile="grazing"
                )[0]
                retained = np.zeros((closed_degree + 1, 2 * closed_longitude_degree + 1), bool)
                retained[:4, :25] = True
                alpha += (
                    profile[~retained.ravel()] @ amplitudes[Q.shape[1] : Q.shape[1] + extra_count]
                )
            if region == "cap" and cap_count:
                degree = len(cap_coordinates) // (2 * cap_longitude_degree + 1) - 1
                profile = source_profile(
                    region, u, v, degree, cap_longitude_degree, cap_profile="grazing"
                )[0]
                per_leg = cap_count // 2
                start = Q.shape[1] + extra_count + leg * per_leg
                alpha += (profile @ cap_coordinates) @ amplitudes[start : start + per_leg]
            jr = alpha * (B @ n)
            normals = points / np.linalg.norm(points, axis=-1)[:, None]
            rotated = np.cross(normals, current_load[..., 0])
            derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            divergence = (jac[0, 1] @ derivative[0] - jac[0, 0] @ derivative[1]) / (
                n @ np.cross(jac[0, 0], jac[0, 1])
            )
            continuity = divergence + (jr if lower else -jr)
            current_scale = np.linalg.norm(current_load[0]) / np.linalg.norm(points[0])
            scale = np.linalg.norm(electric[0]) / np.linalg.norm(points[0])
            checks.append(
                dict(
                    region=region,
                    angle=angle,
                    longitude=longitude,
                    leg=leg,
                    lower=lower,
                    source_order=source_order,
                    step=step,
                    curl=float(curl),
                    electric=electric[0].tolist(),
                    curl_relative_to_electric_over_radius=float(abs(curl) / scale),
                    ideality_relative=float(abs(b @ electric[0]) / np.linalg.norm(electric[0])),
                    radial_current=float(jr),
                    current_continuity_defect=float(continuity),
                    current_continuity_relative_to_current_over_radius=float(
                        abs(continuity) / current_scale
                    ),
                )
            )
            ends.append((electric[0], jac[0], b))
        E0, J0, _ = ends[0]
        E1, J1, b1 = ends[1]
        defect = np.linalg.solve(np.vstack((J1[:2], b1)), np.r_[J1[:2] @ E1 - J0[:2] @ E0, 0])
        checks.append(
            dict(
                region=region,
                angle=angle,
                longitude=longitude,
                source_order=source_order,
                endpoint_vector_defect=defect.tolist(),
                leg=endpoint_leg,
                endpoint_relative_defect=float(
                    np.linalg.norm(defect) / max(np.linalg.norm(E1), np.linalg.norm(E1 - defect))
                ),
            )
        )
        print("Direct steady check", region, checks[-1], flush=True)
    return checks


def main():
    """Reassemble, solve and independently check the steady trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "harmonics", "geometry", "lower", "upper", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lower-order", type=int, default=16)
    parser.add_argument("--lower-longitudes", type=int, default=128)
    parser.add_argument("--upper-order", type=int, default=48)
    parser.add_argument("--upper-longitudes", type=int, default=128)
    parser.add_argument(
        "--lower-intervals", type=int, help="Refine only the lower local potential space."
    )
    parser.add_argument(
        "--lower-longitude-degree",
        type=int,
        help="Lower potential Fourier order; currents are unchanged.",
    )
    parser.add_argument("--probe-orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--step", type=float, default=2e-4)
    parser.add_argument("--reproduce-reference", action="store_true")
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    h = dict(np.load(args.reference))
    h.setdefault("lower_interface_longitude_degree", np.array(12))
    if int(h["radial_degree"]) != 3 or int(h["longitude_degree"]) != 12:
        parser.error("This controlled comparison retains the p3/m12 current trial.")
    geometry = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    geometry_hash = hashlib.sha256(args.geometry.read_bytes()).hexdigest()
    for path in (args.lower, args.upper):
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["provenance"].get(str(args.geometry)) != geometry_hash:
            parser.error(f"Source {path} was not prepared with this geometry.")
        if metadata["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            parser.error(f"Source {path} does not match its recorded hash.")
    Q, balance = current_coordinates(geometry, radial_degree=3, longitude_degree=12)
    lifting = Q[-250:].copy()
    lifting[:200] = cap_residue_lifting(lifting[:200].reshape(2, 4, 25, -1)).reshape(200, -1)
    with np.load(args.harmonics) as data:
        basis = SHBasis(int(data["degree"]), int(data["degree"]), legendre_method="scipy")
        projection = data["coefficients"][np.asarray(basis.n) <= int(h["lower_potential_degree"])]
    np.testing.assert_array_equal(
        projection @ h["lower_interface_coordinates"], h["lower_interface_projection"]
    )
    lower_space = None
    if args.lower_intervals is not None or args.lower_longitude_degree is not None:
        if args.reproduce_reference:
            parser.error("A changed potential space cannot reproduce the reference matrix.")
        if args.lower_intervals is not None:
            h["lower_interface_intervals"] = np.array(args.lower_intervals)
        if args.lower_longitude_degree is not None:
            h["lower_interface_longitude_degree"] = np.array(args.lower_longitude_degree)
        intervals, longitude_degree = (
            int(h["lower_interface_intervals"]),
            int(h["lower_interface_longitude_degree"]),
        )
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.lower_order,
            longitudes=args.lower_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=intervals,
        )
        degree = int(h["lower_potential_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        gradients, projection = None, None
        # Subtract only retained harmonic gradients, then QR-normalize
        # the full regional remainder. This is an invertible change of
        # potential coordinates, not a truncation or residual fit.
        for first in range(0, len(rule["points"]), 256):
            table = {k: v[first : first + 256] for k, v in rule.items()}
            _, G = regional_traces(
                table,
                geometry,
                int(h["lower_interface_order"]),
                logarithmic=bool(h["lower_interface_logarithmic"]),
                shared_footprints=bool(h["lower_interface_shared_footprints"]),
                radial_intervals=intervals,
                longitude_degree=longitude_degree,
            )
            if gradients is None:
                gradients = np.empty((len(rule["points"]), 3, G.shape[-1]))
                projection = np.zeros((basis.coefficient_count, G.shape[-1]))
            gradients[first : first + 256] = G
            Gsh = spherical_arrays(table["points"], basis)[3] / INNER
            projection += np.einsum("pci,pcj,p->ij", Gsh, G, table["weights"], optimize=True)
        projection /= (ell * (ell + 1) * 4 * np.pi / (2 * ell + 1))[:, None]
        for first in range(0, len(rule["points"]), 256):
            gradients[first : first + 256] -= (
                spherical_arrays(rule["points"][first : first + 256], basis)[3]
                @ projection
                / INNER
            )
        gradients *= np.sqrt(rule["weights"])[:, None, None]
        R = np.linalg.qr(gradients.reshape(-1, gradients.shape[-1]), mode="r")
        condition = float(np.linalg.cond(R))
        if condition * np.finfo(float).eps >= 1:
            raise ArithmeticError(
                f"Lower potential gradients are numerically unresolved: {condition}"
            )
        h["lower_interface_coordinates"] = solve_triangular(R, np.eye(len(R)))
        h["lower_interface_projection"] = projection @ h["lower_interface_coordinates"]
        h["upper_interface_start"] = np.array(basis.coefficient_count + len(R))
        lower_space = dict(
            intervals=intervals,
            longitude_degree=longitude_degree,
            native_degree=degree,
            regional_size=len(R),
            gradient_coordinate_condition=condition,
        )
        print("Prepared local lower space", lower_space, flush=True)
        del gradients, rule, R
    lower_count, upper_count = (
        int(h["upper_interface_start"]),
        len(h["upper_potential_coordinates"]),
    )
    free_count = lower_count + upper_count
    size = free_count + Q.shape[1]
    current = free_count + np.arange(Q.shape[1])
    D, f = np.zeros((size, size)), np.zeros(size)
    field = igrf_snapshot()
    for lower, source_path in ((True, args.lower), (False, args.upper)):
        source = dict(np.load(source_path))
        work = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=args.lower_order if lower else args.upper_order,
            longitudes=args.lower_longitudes if lower else args.upper_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(h["lower_interface_intervals"]) if lower else None,
        )
        if lower:
            for key in ("sheet_current", "footprint_potential"):
                work[key] = interpolate_lower_sources(source[key], source, work)
            active = np.r_[np.arange(lower_count), current]
        else:
            q, nv = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
            mu = np.sin(
                work["labels"][
                    : args.upper_order * args.upper_longitudes : args.upper_longitudes, 0
                ]
            )
            work["source_field"] = interpolate_upper_sources(
                upper_boundary_source_field(source).reshape(2, q, nv, 3, -1),
                mu,
                args.upper_longitudes,
            ).reshape(len(work["points"]), 3, -1)
            active = np.r_[lower_count + np.arange(upper_count), current]
        block, drive_work = np.zeros((len(active), len(active))), np.zeros(len(active))
        for first in range(0, len(work["points"]), 256):
            table = {k: v[first : first + 256] for k, v in work.items()}
            modes = boundary_modes(h, geometry, table, projection, Q, lifting, lower=lower)
            load, electric, drive = boundary_electric(
                field, table["points"], modes, sheet_current=modes if lower else None
            )
            block += np.einsum("pci,pcj,p->ij", load, electric, table["weights"], optimize=True)
            drive_work += np.einsum("pci,pc,p->i", load, drive, table["weights"], optimize=True)
        D[np.ix_(active, active)] += block
        f[active] += drive_work
        print("Assembled", "lower" if lower else "upper", len(work["points"]), flush=True)
        del source, work
    reproduction = None
    if args.reproduce_reference:
        T = h["evolution_coordinates"]
        np.testing.assert_allclose(Q, h["coordinates"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            lifting, T[free_count : -len(current), -len(current) :], atol=1e-14, rtol=0
        )
        old_D, old_f = T.T @ h["D"] @ T, T.T @ h["f"]
        reproduction = dict(
            work_max_error=float(np.max(abs(D - old_D))),
            forcing_max_error=float(np.max(abs(f - old_f))),
            work_relative_frobenius_error=float(np.linalg.norm(D - old_D) / np.linalg.norm(old_D)),
            forcing_relative_error=float(np.linalg.norm(f - old_f) / np.linalg.norm(old_f)),
        )
        # The saved assembly predates atan2-based polar coordinates.
        # Its overlapping upper columns amplify small rounding changes.
        # Check both the form and the actual steady load below, rather
        # than demanding identical small cancelling matrix entries.
        assert reproduction["work_relative_frobenius_error"] < 1e-10
        assert reproduction["forcing_relative_error"] < 1e-10
    minimum = float(np.linalg.eigvalsh((D + D.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Steady work is not passive: {minimum}")
    state = np.linalg.solve(D, -f)
    if reproduction is not None:
        old_state = np.linalg.solve(old_D, -old_f)
        difference = state - old_state
        reproduction["state_relative_work_norm"] = float(
            np.sqrt((difference @ old_D @ difference) / (old_state @ old_D @ old_state))
        )
        assert reproduction["state_relative_work_norm"] < 1e-7
        print("Reproduced reference", reproduction, flush=True)
    # Save the actual trial as well as its coefficients. A refined
    # steady solution must not be evaluated with its parent's basis.
    trial = {
        "trial_" + k: h[k]
        for k in (
            "lower_potential_degree",
            "lower_interface_order",
            "lower_interface_logarithmic",
            "lower_interface_shared_footprints",
            "lower_interface_intervals",
            "lower_interface_longitude_degree",
            "lower_interface_coordinates",
            "upper_interface_start",
            "upper_interface_radial_degree",
            "upper_potential_coordinates",
        )
    }
    np.savez_compressed(
        destination,
        D=D,
        f=f,
        state=state,
        coordinates=Q,
        lifting=lifting,
        trial_projection=projection,
        **trial,
    )
    checks = []
    for order in args.probe_orders:
        checks.extend(
            steady_checks(
                h, geometry, projection, Q, lifting, state, source_order=order, step=args.step
            )
        )
    paths = [
        Path(__file__),
        Path(__file__).with_name("lower_enrichment.py"),
        args.reference,
        args.harmonics,
        args.geometry,
        args.lower,
        args.upper,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_validation=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        reproduction=reproduction,
        lower_space=lower_space,
        minimum_symmetric_work_eigenvalue=minimum,
        relative_algebraic_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        relative_net_current_defect=float(np.linalg.norm(balance @ Q) / np.linalg.norm(balance)),
        checks=checks,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
