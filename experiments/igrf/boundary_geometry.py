"""Boundary traces and coordinate maps for the experimental IGRF gap.

Scalar values, surface gradients and current coordinates use the same
field-line geometry. These functions do not own an evolution or a CLI.
"""

import numpy as np
from kompe import SHBasis
from kompe.math import as_linear_map
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_sheet_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    closed_log_remainder_traces,
    enriched_potential_traces,
    lower_interface_traces,
    regional_refinement_traces,
)
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian

from experiments.igrf.surface_scalar import upper_spline_traces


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
    value, gradient = regional_refinement_traces(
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
        closed_knots=h.get("lower_closed_knots", ()),
        closed_spline_coefficients=h.get("lower_closed_spline_coefficients"),
        cap_knots=h.get("lower_cap_knots", ()),
        cap_spline_coefficients=h.get("lower_cap_spline_coefficients"),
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


def upper_potential_parameters(h):
    """Read the saved SH and interface degrees at the trial boundary.

    Historical trials had one fixed SH16/interface-m12 definition.
    New trials record both degrees explicitly. Never infer either
    degree from a coordinate-array size or accept partial metadata.
    """
    if "upper_spline_intervals" in h:
        raise ValueError("A joined spline potential has no spherical-harmonic trial degree.")
    names = ("upper_potential_degree", "upper_interface_longitude_degree")
    if not any(k in h for k in names):
        degree, longitude = 16, 12
    else:
        degree, longitude = (int(h[k]) for k in names)
    return degree, int(h["upper_interface_radial_degree"]), longitude


def upper_potential_traces(h, geometry, table):
    """Raw upper scalar values and physical gradients on one basis.

    Coordinate maps are applied by the consumer: before synthesis for
    field batches, or after integration for dual work moments.
    """
    _, jac = tube_jacobian(geometry["cap"], table["labels"])
    if "upper_spline_intervals" in h:
        return upper_spline_traces(
            table,
            jac[np.arange(len(jac)), :2, table["leg"]],
            int(h["upper_spline_intervals"]),
            int(h["upper_spline_degree"]),
            int(h["upper_interface_longitude_degree"]),
        )
    degree, radial, longitude = upper_potential_parameters(h)
    return enriched_potential_traces(
        table["points"],
        table["labels"],
        table["leg"],
        jac[np.arange(len(jac)), :, table["leg"]],
        SHBasis(degree, degree, legendre_method="scipy"),
        interface_order=radial,
        longitude_degree=longitude,
    )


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
        _, free = upper_potential_traces(h, geometry, table)
        coordinates = as_linear_map(h["upper_potential_coordinates"])
        if amplitudes is None:
            free = (coordinates.adjoint() @ free.reshape(-1, coordinates.shape[0]).T).T.reshape(
                *free.shape[:2], coordinates.shape[1]
            )
        else:
            free = free @ (coordinates @ amplitudes)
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
            closed_knots=h.get("lower_closed_knots", ()),
            closed_spline_coefficients=h.get("lower_closed_spline_coefficients"),
            cap_knots=h.get("lower_cap_knots", ()),
            cap_spline_coefficients=h.get("lower_cap_spline_coefficients"),
        )
        regional = np.einsum("pci,pc...->i...", gradient, weighted) - projection.T @ smooth / INNER
        return np.r_[native, h["lower_interface_coordinates"].T @ regional]
    _, gradient = upper_potential_traces(h, geometry, table)
    return as_linear_map(h["upper_potential_coordinates"]).adjoint() @ np.einsum(
        "pci,pc...->i...", gradient, weighted
    )


def regional_traces(
    table,
    geometries,
    order,
    *,
    logarithmic=False,
    shared_footprints=False,
    radial_intervals=None,
    longitude_degree=12,
    hermite_traces=False,
    include_gradient=True,
    closed_log_remainder=False,
    closed_knots=(),
    closed_spline_coefficients=None,
    cap_knots=(),
    cap_spline_coefficients=None,
):
    """Scalar jump and surface gradient on the actual lower sphere.

    Reuse the table's surface Jacobian when the quadrature already
    evaluated it for area weights. Its axes are (point,angle/longitude,
    Cartesian); it is the same chart, not a separate geometric fit.
    """
    jac = table.get("surface_jacobian") if include_gradient else None
    if include_gradient and jac is None:
        jac = np.empty((len(table["points"]), 2, 3))
        for region in ("closed", "cap"):
            select = table["region"] == int(region == "cap")
            _, J = tube_jacobian(geometries[region], table["labels"][select])
            jac[select] = J[np.arange(len(J)), :2, table["leg"][select]]
    value, gradient = lower_interface_traces(
        table["labels"],
        table["region"],
        table["leg"],
        jac,
        radial_degree=order,
        longitude_degree=longitude_degree,
        logarithmic=logarithmic,
        shared_footprints=shared_footprints,
        radial_intervals=radial_intervals,
        hermite_traces=hermite_traces,
        include_gradient=include_gradient,
    )
    if closed_log_remainder:
        extra, extra_gradient = closed_log_remainder_traces(
            table["labels"], table["region"], table["leg"], jac, longitude_degree=longitude_degree
        )
        value = np.concatenate((value, extra), axis=-1)
        if include_gradient:
            gradient = np.concatenate((gradient, extra_gradient), axis=-1)
    for region, knots, coefficients in (
        ("closed", closed_knots, closed_spline_coefficients),
        ("cap", cap_knots, cap_spline_coefficients),
    ):
        if not len(knots):
            continue
        extra, extra_gradient = regional_refinement_traces(
            table["labels"],
            table["region"],
            table["leg"],
            jac,
            knots=knots,
            radial_degree=order,
            radial_intervals=radial_intervals,
            longitude_degree=longitude_degree,
            include_gradient=include_gradient,
            spline_coefficients=coefficients,
            region=region,
        )
        value = np.concatenate((value, extra), axis=-1)
        if include_gradient:
            gradient = np.concatenate((gradient, extra_gradient), axis=-1)
    return value, gradient
