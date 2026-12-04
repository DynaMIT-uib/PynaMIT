"""Separate boundary-work quadrature from trial-space error.

Refine the physical surface integral of K_test dot R K, including every
current/potential cross term. Alternatively refine the upper impedance
work, including its prescribed drive. Hold the magnetic energy, the
other boundary load and trial spaces fixed. No volume magnetic integral
is needed for the direct lower current law. A steady-state curl spectrum
distinguishes retained weak equations from omitted spatial modes.
It does not establish full dynamic or volume-electric consistency.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from numpy.polynomial.legendre import legder, legfromroots, legval
from scipy.interpolate import BarycentricInterpolator
from scipy.signal import resample
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_curve_quadrature import curve_current_array
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_sheet_field import continuous_sheet_field
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    differential_checks,
    energy_check,
    lower_potential_array,
    potential_field_array,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import lower_sheet_current_array, tube_sheet_geometry


def interpolate_upper_sources(values, mu, longitudes):
    """Evaluate prepared source traces on another tensor-product rule.

    ``values`` has axes (cap, Gauss--Legendre mu, periodic longitude,
    ...). Interpolate each cap separately; never cross its grazing
    jump. This is the LEGACY polar-Fourier representation, retained to
    reproduce saved trials. Its even/odd split is justified for a
    physical polar azimuth, not arbitrary traced apex longitude.
    Interpolate the odd part divided by rho=sqrt(1-mu^2), then restore
    rho at the target. In IGRF charts this is a trial approximation,
    not a regularity theorem. The current rebuilt upper work instead
    integrates its Green sources directly at the work nodes.

    Source longitude grids must be even. Real Fourier resampling keeps
    the Nyquist cosine. Remaining axes (components, source columns)
    travel together. This is a pseudospectral source approximation,
    not direct Green integration. Refine its input rule and compare
    independent source probes before trusting its accuracy.

    Potential gradients, geometry and the load must be evaluated at
    the new nodes, not passed through this source interpolant.
    """
    order, count = values.shape[1:3]
    if count % 2:
        raise ValueError("Polar source interpolation requires an even longitude grid.")
    nodes, gauss_weights = roots_legendre(order)
    barycentric = (-1.0) ** np.arange(order) * np.sqrt((1 - nodes**2) * gauss_weights)
    weights = BarycentricInterpolator(nodes, np.eye(order), wi=barycentric)(2 * np.asarray(mu) - 1)
    source_rho = np.sqrt(1 - ((nodes + 1) / 2) ** 2)
    target_rho = np.sqrt(1 - np.asarray(mu) ** 2)
    axes = (1, -1) + (1,) * (values.ndim - 2)
    turned = np.roll(values, count // 2, axis=2)
    parts = [(values + turned) / 2, (values - turned) / (2 * source_rho.reshape(axes))]
    if longitudes >= count:
        parts = [resample(part, longitudes, axis=2) for part in parts]
    else:
        # Evaluate the same Fourier polynomial on a smaller grid.
        # resample would instead discard its higher frequencies.
        modes = np.fft.fftfreq(count, 1 / count)
        phase = np.exp(2j * np.pi * np.arange(longitudes)[:, None] * modes / longitudes)
        parts = [
            np.einsum(
                "vm,lam...->lav...", phase, np.fft.fft(part, axis=2) / count, optimize=True
            ).real
            for part in parts
        ]
    even, odd = [np.einsum("qa,lav...->lqv...", weights, part, optimize=True) for part in parts]
    return even + target_rho.reshape(axes) * odd


def lower_loads(samples, basis, coordinates):
    """K = n cross (b_plus - b_minus), with direct CF current columns.

    Only the smooth free potential uses its magnetic jump. Continuous
    current sources and transmission lifting already supply their exact
    Green surface loads, independently of magnetic-trace projection.
    Column order matches assemble_source_system, before state embedding.
    """
    points = samples["points"]
    _, n, Y, gradient = spherical_arrays(points, basis)
    lower = np.concatenate(
        (
            n[..., None] * Y[:, None] + gradient / np.asarray(basis.n),
            np.zeros((len(points), 3, basis.coefficient_count)),
        ),
        axis=-1,
    )
    jump = np.concatenate(
        (potential_field_array(points, basis) - lower, samples["footprint_potential"][:, 4:7]),
        axis=-1,
    )
    return np.concatenate(
        (
            np.cross(n, jump.transpose(2, 0, 1)).transpose(1, 2, 0),
            samples["sheet_current"] @ coordinates,
        ),
        axis=-1,
    )


def lower_source_work(field, points, weights, potential, current):
    """Integrate the entire lower boundary work, K_test dot R K.

    The complete lower load is Kp*p + Kc*c. All four blocks use
    the SAME rule, including both nonsymmetric Hall cross directions.
    Return (potential-potential, potential-current, current-potential,
    current-current). These are complete lower blocks, not changes
    relative to an inherited quadrature. Upper work belongs to a
    separate boundary; this routine neither includes nor subtracts it.
    Arrays retain (point, Cartesian, coordinate) axes; weights are
    physical surface areas. The caller may sum disjoint work batches.
    """
    loads = np.concatenate((potential, current), axis=-1)
    _, electric, _ = boundary_electric(field, points, loads, sheet_current=loads)
    Ep, Ec = np.split(electric, [potential.shape[-1]], axis=-1)
    pp = np.einsum("pci,pcj,p->ij", potential, Ep, weights, optimize=True)
    pc = np.einsum("pci,pcj,p->ij", potential, Ec, weights, optimize=True)
    cp = np.einsum("pci,pcj,p->ij", current, Ep, weights, optimize=True)
    cc = np.einsum("pci,pcj,p->ij", current, Ec, weights, optimize=True)
    return pp, pc, cp, cc


def interpolate_lower_sources(values, source, target):
    """Reintegrate prepared lower traces without crossing a footprint.

    Source nodes use the dipole_mu rule. Target nodes form another
    complete tensor-product chart rule. Closed legs are polynomial
    in lower dipole latitude; caps retain the polar Fourier factors.
    This changes the work quadrature, not the source resolution.
    Analytic free potentials and the resistance must be evaluated on
    the target rule separately. Check off-grid source errors as well.
    Component interpolation does not preserve a gradient's zero curl.
    A new scalar-source assembly should instead differentiate its
    scalar interpolant with interpolate_lower_potential_gradient.
    """
    count = len(np.unique(source["labels"][:, 1]))
    longitudes = len(np.unique(target["labels"][:, 1]))
    result = np.empty((len(target["points"]), *values.shape[1:]))
    for region in (0, 1):
        for leg in (0, 1):
            src = (source["region"] == region) & (source["leg"] == leg)
            dst = (target["region"] == region) & (target["leg"] == leg)
            table = values[src].reshape(np.count_nonzero(src) // count, count, *values.shape[1:])
            angle = target["labels"][dst, 0][::longitudes]
            if region:
                interpolated = interpolate_upper_sources(table[None], np.sin(angle), longitudes)[0]
            else:
                mu = np.sin(angle) * np.sqrt(
                    OUTER / (INNER + (OUTER - INNER) * np.sin(angle) ** 2)
                )
                nodes, gauss_weights = roots_legendre(len(table))
                barycentric = (-1.0) ** np.arange(len(table)) * np.sqrt(
                    (1 - nodes**2) * gauss_weights
                )
                weights = BarycentricInterpolator(nodes, np.eye(len(table)), wi=barycentric)(
                    2 * mu - 1
                )
                if longitudes < count:
                    raise ValueError(
                        "Lower work refinement must retain all source longitude modes."
                    )
                interpolated = np.einsum(
                    "qa,av...->qv...", weights, resample(table, longitudes, axis=1), optimize=True
                )
            result[dst] = interpolated.reshape((-1, *values.shape[1:]))
    return result


def source_hermite_breaks(count):
    """Node indices joining degree-at-most-eleven Hermite pieces."""
    pieces = (count - 2) // 5 + 1
    return np.rint(np.linspace(0, count - 1, pieces + 1)).astype(int)


def source_hermite_weights(nodes, targets, *, derivative=0):
    """Local Hermite cardinal weights and their z derivatives.

    At most six nodes give degree eleven, sharing the supplied
    value and slope at every piece boundary. Unlike one degree-47
    polynomial on 24 nodes, a polar endpoint error cannot contaminate
    derivatives at the distant footprint. Slopes are with respect to
    the normalized coordinate (z+1)/2, not necessarily dipole mu.
    No source sample, mode or interface is smoothed.
    """
    nodes, targets = np.asarray(nodes), np.atleast_1d(targets)
    edges = source_hermite_breaks(len(nodes))
    pieces = np.searchsorted(nodes[edges[1:-1]], targets, side="right")
    value, slope = np.zeros((2, len(targets), len(nodes)))
    for piece in np.unique(pieces):
        rows = np.flatnonzero(pieces == piece)
        columns = np.arange(edges[piece], edges[piece + 1] + 1)
        size = len(columns)
        local = nodes[columns]
        differences = local[:, None] - local
        np.fill_diagonal(differences, 1)
        polynomial = BarycentricInterpolator(
            local, np.eye(size), wi=1 / np.prod(differences, axis=1)
        )
        w = polynomial(targets[rows])
        delta = targets[rows, None] - local
        node_slope = np.diag(polynomial.derivative(local))
        if derivative == 0:
            v = (1 - 2 * delta * node_slope) * w**2
            s = delta * w**2 / 2
        else:
            dw = polynomial.derivative(targets[rows])
            if derivative == 1:
                v = -2 * node_slope * w**2 + 2 * (1 - 2 * delta * node_slope) * w * dw
                s = (w**2 + 2 * delta * w * dw) / 2
            elif derivative == 2:
                ddw = polynomial.derivative(targets[rows], der=2)
                v = 2 * (dw**2 + w * ddw) * (1 - 2 * delta * node_slope)
                v -= 8 * node_slope * w * dw
                s = 2 * w * dw + delta * (dw**2 + w * ddw)
            else:
                raise ValueError("Source Hermite weights support derivatives zero through two.")
        value[np.ix_(rows, columns)] = v
        slope[np.ix_(rows, columns)] = s
    return value, slope


def lower_potential_endpoints(
    values, source, *, mu_derivatives=None, cap_coordinate="mu", footprint_side=None
):
    """Join scalar values at the equator, footprints and cap poles.

    Separate chart extrapolations approximate the same physical value.
    Their arithmetic mean is the least-squares common trace; at a pole
    all longitudes describe one point. Only these duplicated endpoint
    values are reconciled. Interior source samples are unchanged.
    This enforces continuity, not the accuracy of the source data.
    For a source smooth only on the cap side, footprint_side="cap"
    takes that regular one-sided limit instead of averaging it with
    the less regular closed-side extrapolation.

    Return (region, leg, endpoint, longitude, ...) values on the source
    longitude grid. Use them with evaluate_lower_source_interpolant
    and differentiate that SAME interpolant for its potential gradient.
    """
    if footprint_side not in (None, "cap"):
        raise ValueError("Choose the averaged footprint trace or the regular cap side.")
    phi = np.unique(source["labels"][:, 1])
    labels = np.column_stack(
        (np.repeat([0.0, np.pi / 2], len(phi)), np.tile(phi, 2), np.ones(2 * len(phi)))
    )
    endpoints = np.empty((2, 2, 2, len(phi), *values.shape[1:]))
    for region in (0, 1):
        for leg in (0, 1):
            endpoints[region, leg] = evaluate_lower_source_interpolant(
                values,
                source,
                labels,
                np.full(len(labels), region),
                np.full(len(labels), leg),
                mu_derivatives=mu_derivatives,
                cap_coordinate=cap_coordinate,
            ).reshape(2, len(phi), *values.shape[1:])
    endpoints[0, :, 0] = endpoints[0, :, 0].mean(axis=0)
    footprint = (
        (endpoints[0, :, 1] + endpoints[1, :, 0]) / 2
        if footprint_side is None
        else endpoints[1, :, 0].copy()
    )
    endpoints[0, :, 1] = endpoints[1, :, 0] = footprint
    endpoints[1, :, 1] = endpoints[1, :, 1].mean(axis=1, keepdims=True)
    return endpoints


def _source_fourier_coefficients(values, *, axis):
    """Real cosine/sine coefficients, retaining the Nyquist cosine.

    Keep every source mode, but do real contractions for real fields.
    Columns are cos(0..n//2), then sin(1..(n-1)//2).
    """
    count = values.shape[axis]
    coefficients = np.fft.rfft(values, axis=axis) / count
    scale = np.full(count // 2 + 1, 2.0)
    scale[0] = 1.0
    if count % 2 == 0:
        scale[-1] = 1.0
    shape = [1] * values.ndim
    shape[axis] = len(scale)
    return np.concatenate(
        (
            coefficients.real * scale.reshape(shape),
            -2 * coefficients.imag.take(np.arange(1, (count + 1) // 2), axis=axis),
        ),
        axis=axis,
    )


def evaluate_lower_source_interpolant(
    values,
    source,
    labels,
    regions,
    legs,
    *,
    derivatives=False,
    mu_derivatives=None,
    endpoint_values=None,
    footprint_derivatives=None,
    quadrature_weights=None,
    cap_coordinate="mu",
):
    """Evaluate the same prepared source polynomial at arbitrary probes.

    Unlike work-rule interpolation, probe points need not form a tensor
    grid. Retain every Fourier mode, including the even-grid Nyquist
    cosine. With cap_coordinate="angle", use the traced chart angle,
    not a Fourier-order polar factor: apex longitude need not be
    magnetic polar azimuth. The older "mu" representation retains its
    odd-mode polar factor for reading earlier preparations unchanged.
    This evaluates the source approximation, not a fresh Green field.
    With derivatives=True also return its exact chart derivatives,
    with axes (point, angle/longitude, ...). Differentiating a scalar
    interpolant preserves its gradient identity; interpolating its
    Cartesian gradient independently generally does not.
    Optional mu_derivatives supply the independently evaluated first
    derivative in the normalized source coordinate. Local Hermite
    polynomials retain both values and derivatives on the SAME
    grid, without fitted coefficients, smoothing or extra source modes.
    Values and slopes must approximate the same source to controlled
    accuracy: Hermite interpolation can amplify inconsistent samples.
    endpoint_values supplies common physical scalar traces.
    Gauss-node-vanishing endpoint polynomials preserve all input
    samples while enforcing those values. On the cap, also impose
    d(chi)/d(mu)=0 at grazing: physical normal distance is O(mu^2).
    This excludes an artificial sqrt(distance) term. At the pole the
    scalar value is single-valued; its angle derivative is not assigned
    a Fourier parity. Source slopes remain supplied in mu=sin(angle).
    With Hermite data, cubic endpoint extensions end at the nearest
    source node with zero value and slope. Interior values and slopes
    are unchanged. Unlike a global high-degree endpoint correction,
    these C1 extensions do not contaminate derivatives in other cells.
    Their intervals are fixed by the source grid, not a smoothing scale.
    footprint_derivatives optionally fixes the one-sided physical flux:
    d(psi)/d(mu) on the closed side and d²(psi)/d(mu)² on the cap side.
    The latter chart has physical distance O(mu²) at the footprint.
    Supply source jump traces, not fitted evolution residuals.

    With quadrature_weights, return the weighted surface integral
    instead of all point values. Contract the quadrature with each
    Fourier ring and radial polynomial BEFORE expanding source columns.
    This is the adjoint of exactly the same interpolation, with no
    discarded modes. This integral path supports scalar values only;
    pointwise evaluation also supplies their derivatives.
    """
    if quadrature_weights is not None and derivatives:
        raise ValueError("Weighted interpolation supports values, not derivatives.")
    if cap_coordinate not in ("mu", "angle"):
        raise ValueError("Choose the saved cap coordinate: mu or angle.")
    count = len(np.unique(source["labels"][:, 1]))
    result = (
        np.empty((len(labels), *values.shape[1:]))
        if quadrature_weights is None
        else np.zeros(values.shape[1:])
    )
    if derivatives:
        derivative = np.empty((len(labels), 2, *values.shape[1:]))
    for region in (0, 1):
        for leg in (0, 1):
            src = (source["region"] == region) & (source["leg"] == leg)
            dst = (regions == region) & (legs == leg)
            if not np.any(dst):
                continue
            table = values[src].reshape(np.count_nonzero(src) // count, count, *values.shape[1:])
            # Surface rules repeat each angle at many longitudes. Its
            # transverse polynomial is the same on the whole ring:
            # contract it once, not once for every longitude/source.
            angle, ring = np.unique(labels[dst, 0], return_inverse=True)
            longitude = labels[dst, 1]
            mu = np.sin(angle)
            dmu = np.cos(angle)
            if not region:
                radius = INNER + (OUTER - INNER) * mu**2
                mu *= np.sqrt(OUTER / radius)
                dmu *= INNER * np.sqrt(OUTER) / radius**1.5
            nodes, gauss_weights = roots_legendre(len(table))
            barycentric = (-1.0) ** np.arange(len(table)) * np.sqrt((1 - nodes**2) * gauss_weights)
            if region and cap_coordinate == "angle":
                # Geometry is smooth in angle at the cap pole. In
                # mu=sin(angle), even Fourier modes can also contain
                # sqrt(1-mu): apex longitude is not polar azimuth.
                # Keep every value and physical slope, changing only
                # the interpolation coordinate to eta=2*angle/pi.
                source_angle = np.arcsin((nodes + 1) / 2)
                nodes = 4 * source_angle / np.pi - 1
                differences = nodes[:, None] - nodes
                np.fill_diagonal(differences, 1)
                barycentric = 1 / np.prod(differences, axis=1)
                mu, dmu = 2 * angle / np.pi, np.full_like(angle, 2 / np.pi)
            if mu_derivatives is None:
                interpolator = BarycentricInterpolator(nodes, np.eye(len(table)), wi=barycentric)
                weights = interpolator(2 * mu - 1)
            else:
                value_weights, slope_weights = source_hermite_weights(nodes, 2 * mu - 1)
                if derivatives:
                    value_derivatives, slope_derivatives = source_hermite_weights(
                        nodes, 2 * mu - 1, derivative=1
                    )
            modes = np.r_[np.arange(count // 2 + 1), np.arange(1, (count + 1) // 2)]
            phase = np.cos(longitude[:, None] * modes)
            phase[:, count // 2 + 1 :] = np.sin(longitude[:, None] * modes[count // 2 + 1 :])
            moment = None
            if quadrature_weights is not None:
                if region and cap_coordinate == "mu":
                    phase[:, modes % 2 != 0] *= np.cos(angle[ring])[:, None]
                moment = np.zeros((len(angle), count))
                np.add.at(moment, ring, quadrature_weights[dst, None] * phase)

            def contract(radial_weights, coefficients, moment=moment):
                if moment is None:
                    return np.einsum(
                        "qa,am...->qm...", radial_weights, coefficients, optimize=True
                    )
                return np.einsum("am,am...->...", radial_weights.T @ moment, coefficients)

            coefficients = _source_fourier_coefficients(table, axis=1)
            if mu_derivatives is not None:
                derivative_coefficients = _source_fourier_coefficients(
                    mu_derivatives[src].reshape(table.shape), axis=1
                )
            if region:
                odd = modes % 2 != 0
                if cap_coordinate == "angle":
                    if mu_derivatives is not None:
                        derivative_coefficients *= (np.pi / 2 * np.cos(source_angle)).reshape(
                            (-1,) + (1,) * values.ndim
                        )
                else:
                    source_mu = (nodes + 1) / 2
                    shape = (-1,) + (1,) * values.ndim
                    if mu_derivatives is not None:
                        derivative_coefficients[:, odd] += (
                            source_mu / (1 - source_mu**2)
                        ).reshape(shape) * coefficients[:, odd]
                        derivative_coefficients[:, odd] /= np.sqrt(1 - source_mu**2).reshape(shape)
                    coefficients[:, odd] /= np.sqrt(1 - source_mu**2).reshape(shape)
            if mu_derivatives is not None:
                # A constant radial polynomial has exactly zero radial
                # derivative. Remove it before differentiating rather
                # than cancelling large weighted values near grazing.
                origin = coefficients[0].copy()
                coefficients -= origin
            radial = contract(weights if mu_derivatives is None else value_weights, coefficients)
            if mu_derivatives is not None:
                radial += contract(slope_weights, derivative_coefficients)
                radial += contract(np.ones((len(angle), 1)), origin[None])
            if derivatives:
                radial_a = np.einsum(
                    "qa,am...->qm...",
                    2
                    * dmu[:, None]
                    * (
                        interpolator.derivative(2 * mu - 1)
                        if mu_derivatives is None
                        else value_derivatives
                    ),
                    coefficients,
                    optimize=True,
                )
                if mu_derivatives is not None:
                    radial_a += np.einsum(
                        "qa,am...->qm...",
                        2 * dmu[:, None] * slope_derivatives,
                        derivative_coefficients,
                        optimize=True,
                    )
            if endpoint_values is not None:
                # Hermite sources need only local endpoint extensions;
                # do not construct an unused global nodal polynomial.
                if mu_derivatives is None:
                    n = len(table)
                    z = 2 * mu - 1
                    P = (
                        legfromroots(nodes)
                        if region and cap_coordinate == "angle"
                        else np.r_[np.zeros(n), 1.0]
                    )
                    p, dp = legval(z, P), legval(z, legder(P))
                    p0, p1 = legval(np.array([-1.0, 1.0]), P)
                    left, right = (1 - mu) * p / p0, mu * p / p1
                    dl, dr = (-p + 2 * (1 - mu) * dp) / p0, (p + 2 * mu * dp) / p1
                    end_weights = interpolator([-1.0, 1.0])
                    end_derivative = interpolator.derivative(-1.0)
                    old_ends = np.einsum("ea,am...->em...", end_weights, coefficients)
                else:
                    width = (nodes[0] + 1) / 2
                    right_width = (1 - nodes[-1]) / 2
                    t = np.minimum(mu / width, 1)
                    u = np.minimum((1 - mu) / right_width, 1)
                    left, right = (1 - t) ** 2 * (1 + 2 * t), (1 - u) ** 2 * (1 + 2 * u)
                    dl, dr = -6 * t * (1 - t) / width, 6 * u * (1 - u) / right_width
                    end_values, end_slopes = source_hermite_weights(nodes, [-1.0, 1.0])
                    old_ends = np.einsum("ea,am...->em...", end_values, coefficients)
                    old_ends += np.einsum("ea,am...->em...", end_slopes, derivative_coefficients)
                    old_ends += origin
                    slope_values, slope_slopes = (
                        v[0] for v in source_hermite_weights(nodes, [-1.0], derivative=1)
                    )
                target = _source_fourier_coefficients(endpoint_values[region, leg], axis=1)
                if region and cap_coordinate == "mu":
                    target[1, odd] = old_ends[1, odd]
                delta = target - old_ends
                shape = (-1,) + (1,) * (values.ndim)
                radial += contract(left[:, None], delta[:1]) + contract(right[:, None], delta[1:])
                if derivatives:
                    radial_a += dmu.reshape(shape) * (
                        dl.reshape(shape) * delta[0] + dr.reshape(shape) * delta[1]
                    )
                if region:
                    slope = np.einsum(
                        "a,am...->m...",
                        2 * (end_derivative if mu_derivatives is None else slope_values),
                        coefficients,
                    )
                    if mu_derivatives is not None:
                        slope += np.einsum(
                            "a,am...->m...", 2 * slope_slopes, derivative_coefficients
                        )
                    if mu_derivatives is None:
                        slope += (-1 + 2 * legval(-1.0, legder(P)) / p0) * delta[0] + (
                            p0 / p1
                        ) * delta[1]
                        slope_shape, slope_derivative = mu * left, left + mu * dl
                    else:
                        slope_shape, slope_derivative = mu * (1 - t) ** 2, (1 - t) * (1 - 3 * t)
                    radial -= contract(slope_shape[:, None], slope[None])
                    if derivatives:
                        radial_a -= (dmu * slope_derivative).reshape(shape) * slope
                if footprint_derivatives is not None:
                    if mu_derivatives is None:
                        raise ValueError("Footprint flux traces require Hermite source slopes.")
                    desired = _source_fourier_coefficients(
                        footprint_derivatives[region, leg], axis=0
                    )
                    if region:
                        # Second derivative of the Hermite polynomial
                        # and its endpoint value/slope extension.
                        ddvalue, ddslope = (
                            v[0] for v in source_hermite_weights(nodes, [-1.0], derivative=2)
                        )
                        old = 4 * np.einsum("a,am...->m...", ddvalue, coefficients)
                        old += 4 * np.einsum("a,am...->m...", ddslope, derivative_coefficients)
                        old += -6 * delta[0] / width**2 + 4 * slope / width
                        # Stored footprint curvature is d²psi/dmu²;
                        # at grazing dmu/deta=pi/2 and psi_mu=0.
                        if cap_coordinate == "angle":
                            desired *= (np.pi / 2) ** 2
                        else:
                            desired[odd] += target[0, odd]
                        cardinal = mu**2 * (1 - t) ** 2 / 2
                        cardinal_derivative = mu * (1 - t) * (1 - 2 * t)
                    else:
                        dvalue, dslope = (
                            v[0] for v in source_hermite_weights(nodes, [1.0], derivative=1)
                        )
                        old = 2 * np.einsum("a,am...->m...", dvalue, coefficients)
                        old += 2 * np.einsum("a,am...->m...", dslope, derivative_coefficients)
                        cardinal = (mu - 1) * (1 - u) ** 2
                        cardinal_derivative = (1 - u) * (1 - 3 * u)
                    correction = desired - old
                    radial += contract(cardinal[:, None], correction[None])
                    if derivatives:
                        radial_a += (dmu * cardinal_derivative).reshape(shape) * correction
            if quadrature_weights is not None:
                result += radial
                continue
            if region and cap_coordinate == "mu":
                if derivatives:
                    radial_a[:, odd] *= np.cos(angle).reshape((-1,) + (1,) * values.ndim)
                    radial_a[:, odd] -= radial[:, odd] * np.sin(angle).reshape(
                        (-1,) + (1,) * values.ndim
                    )
                radial[:, odd] *= np.cos(angle).reshape((-1,) + (1,) * values.ndim)
            # The radial contractions may leave the point axis strided.
            # Pack once, not again in each small Fourier contraction.
            radial = np.ascontiguousarray(radial.reshape(len(angle), count, -1))
            if derivatives:
                radial_a = np.ascontiguousarray(radial_a.reshape(len(angle), count, -1))
                phase_v = -modes * np.sin(longitude[:, None] * modes)
                phase_v[:, count // 2 + 1 :] = modes[count // 2 + 1 :] * np.cos(
                    longitude[:, None] * modes[count // 2 + 1 :]
                )
            indices = np.flatnonzero(dst)
            for i in range(len(angle)):
                selected = ring == i
                shape = (np.count_nonzero(selected), *values.shape[1:])
                result[indices[selected]] = (phase[selected] @ radial[i]).reshape(shape)
                if derivatives:
                    derivative[indices[selected], 0] = (phase[selected] @ radial_a[i]).reshape(
                        shape
                    )
                    derivative[indices[selected], 1] = (phase_v[selected] @ radial[i]).reshape(
                        shape
                    )
    return (result, derivative) if derivatives else result


def interpolate_lower_current(values, source, target, *, current_columns):
    """Reproduce the prepared component-source sheet-current load.

    Columns contain CF currents followed by transmission gradients;
    the latter add to the leading current coordinates. Interpolate
    both fields before rotating the gradients with the TARGET normal.
    Rotation and interpolation do not commute on a curved surface.
    This contract matters when subtracting an old load's work during
    a source update. New scalar-source loads instead differentiate
    their potentials with interpolate_lower_potential_gradient.
    """
    fields = evaluate_lower_source_interpolant(
        values, source, target["labels"], target["region"], target["leg"]
    )
    current, gradient = np.split(fields, [current_columns], axis=-1)
    current[..., : gradient.shape[-1]] += np.cross(
        target["points"] / INNER, gradient.transpose(2, 0, 1)
    ).transpose(1, 2, 0)
    return current


def interpolate_lower_potential_gradient(
    values,
    source,
    target,
    jacobian,
    *,
    batch_size=256,
    mu_derivatives=None,
    endpoint_values=None,
    footprint_derivatives=None,
    cap_coordinate="mu",
):
    """Differentiate one scalar source interpolant on the lower sphere.

    The potential jump, not three unrelated gradient components, is
    the independent quantity. Its gradient has zero surface curl in
    each chart, so n cross gradient adds no interior FAC. Shared scalar
    traces must also agree for a distributional interface identity;
    supply endpoint_values for the conforming interpolation rule.
    Without them, retain the original independent chart interpolants.
    Values may retain source axes. The Jacobian has axes
    (point, chart coordinate, Cartesian) and comes
    from the same geometry as target points. Batching bounds temporary
    Fourier arrays; it does not change the interpolation polynomial.
    This preserves an identity, not the accuracy of the source samples.
    """
    gradient = np.empty((len(target["points"]), 3, *values.shape[1:]))
    for start in range(0, len(gradient), batch_size):
        part = slice(start, start + batch_size)
        _, derivative = evaluate_lower_source_interpolant(
            values,
            source,
            target["labels"][part],
            target["region"][part],
            target["leg"][part],
            derivatives=True,
            mu_derivatives=mu_derivatives,
            endpoint_values=endpoint_values,
            footprint_derivatives=footprint_derivatives,
            cap_coordinate=cap_coordinate,
        )
        tangent = jacobian[part, :2]
        metric = tangent @ tangent.transpose(0, 2, 1)
        dual = np.linalg.solve(metric, derivative.reshape(len(tangent), 2, -1))
        gradient[part] = np.einsum("pac,pak->pck", tangent, dual).reshape(
            len(tangent), 3, *values.shape[1:]
        )
    return gradient


def upper_boundary_source_field(table):
    """Tangential B of upper CF currents and the full transmission cusp.

    div_S(K_cf)=-j_r, so B_t=-n cross K_cf gives div_S(-n cross B)=j_r.
    The total upper scalar potential is a separate coordinate. Its
    prescribed cusp supplies the entire transverse jump: a pure CF
    load supplies none, unlike the Biot--Savart particular field,
    which supplies half. The given potential table is the old half
    lifting; the factor two is an exact change of representation.
    """
    n = table["points"] / OUTER
    B = -np.cross(n, table["curl_free_current"].transpose(2, 0, 1)).transpose(1, 2, 0)
    lift = table["upper_potential"][:, :3]
    lift = lift - n[..., None] * np.einsum("pc,pck->pk", n, lift)[:, None]
    width = lift.shape[-1]
    B[..., -2 * width : -width] += 2 * lift
    B[..., -width:] -= 2 * lift
    return B


def surface_curl_coefficients(points, weights, electric, basis):
    """Weak curl coefficients, without differentiation or fitting.

    Integral Y curl_S E = -integral (n cross grad_S Y) dot E.
    The Schmidt harmonic norm is 4 pi r^2/(2l+1). Inputs must lie on
    one sphere; trailing electric-field axes are preserved. The identity
    also includes distributional curl, so it
    does not silently discard a jump at a separating footprint.
    """
    r, n, _, gradient = spherical_arrays(points, basis)
    test = np.cross(n, (gradient / r[:, None, None]).transpose(2, 0, 1)).transpose(1, 2, 0)
    moments = -np.einsum("pck,pc...,p->k...", test, electric, weights, optimize=True)
    norm = 4 * np.pi * r[0] ** 2 / (2 * np.asarray(basis.n) + 1)
    return moments / norm.reshape((-1,) + (1,) * (moments.ndim - 1))


def boundary_work(field, samples, basis, coordinates, *, domain):
    """Integrate the load, retaining every cross term and drive."""
    if domain == "inner":
        K = lower_loads(samples, basis, coordinates)
        load, E, drive = boundary_electric(field, samples["points"], K, sheet_current=K)
    else:
        B = np.concatenate(
            (
                potential_field_array(samples["points"], basis),
                samples["footprint_potential"][:, :3],
                samples["magnetic"] @ coordinates,
            ),
            axis=-1,
        )
        load, E, drive = boundary_electric(field, samples["points"], B)
    D = np.einsum("pci,pcj,p->ij", load, E, samples["weights"], optimize=True)
    f = np.einsum("pci,pc,p->i", load, drive, samples["weights"], optimize=True)
    return D, f, E, drive


def main():
    """Re-solve and save a controlled boundary-work experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True, help="Saved NPZ trajectory")
    parser.add_argument("--options", type=Path, required=True, help="Original solve JSON")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True, help="Independent NPZ probe maps")
    parser.add_argument(
        "--probe-options", type=Path, required=True, help="Probe JSON with order/step"
    )
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--source-order", type=int, default=16)
    parser.add_argument("--domain", choices=("inner", "upper"), default="inner")
    parser.add_argument("--segments", type=int, default=128, help="Upper FAC curve quadrature")
    parser.add_argument("--load-maps", type=Path, help="Reuse this experiment's saved load NPZ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(args.output.with_suffix(s).exists() for s in (".json", ".npz", ".loads.npz")):
        parser.error("Refusing to overwrite an earlier experiment.")
    started = perf_counter()
    options = json.loads(args.options.read_text())["options"]
    probe_options = json.loads(args.probe_options.read_text())
    if not options["grazing_lifting"] or options["lower_current"] != "direct":
        parser.error("This experiment requires the grazing-lifted direct-current assembly.")
    paths = [
        args.history,
        args.options,
        args.geometry,
        args.probes,
        args.probe_options,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.load_maps is not None:
        paths.append(args.load_maps)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    saved = dict(np.load(args.history))
    probes = dict(np.load(args.probes))
    geometries = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            g = {key: data[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
            g["region"] = region
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometries[region] = g
    field = igrf_snapshot()
    with backend_context("numpy"):
        basis = SHBasis(
            options["normal_degree"], options["normal_degree"], legendre_method="scipy"
        )
        prefix = f"work_{args.domain}_"
        if prefix + "points" not in saved:
            prefix = f"samples_{args.domain}_"
        old = {
            key.removeprefix(prefix): value
            for key, value in saved.items()
            if key.startswith(prefix)
        }
        D_old, f_old, _, _ = boundary_work(
            field, old, basis, saved["coordinates"], domain=args.domain
        )
        # Earlier lower-only checkpoints stored the refined work matrix
        # separately from their unmodified magnetic sample maps.
        if args.domain == "inner" and "lower_D_new" in saved:
            D_old = saved["lower_D_new"]
        new = chart_quadrature(
            geometries, args.domain, order=args.order, longitudes=args.longitudes
        )
        print(f"{args.domain} loads at {len(new['points'])} observations", flush=True)
        source_options = dict(
            order=args.source_order,
            radial_degree=options["radial_degree"],
            longitude_degree=options["longitude_degree"],
        )
        if args.load_maps is not None:
            loaded = dict(np.load(args.load_maps))
            if any(not np.array_equal(loaded[k], v) for k, v in new.items()):
                raise ValueError("Saved loads use a different observation quadrature.")
            new = loaded
        else:
            if args.domain == "inner":
                new["sheet_current"] = lower_sheet_current_array(geometries, new, **source_options)
            else:
                volume = curve_current_array(
                    geometries, new, segments=args.segments, **source_options
                )
                # Save the expensive volume integral before sheet work.
                np.savez_compressed(args.output.with_suffix(".volume.npz"), **new, magnetic=volume)
                sheets = []
                sheet_geometry = tube_sheet_geometry(geometries["cap"])
                for start in range(0, len(volume), 24):
                    part = slice(start, start + 24)
                    sheet, _ = continuous_sheet_field(
                        sheet_geometry,
                        new["points"][part],
                        longitude_degree=options["longitude_degree"],
                        rtol=2e-6,
                        atol=2e-8,
                        probe_longitudes=new["labels"][part, 1],
                    )
                    sheets.append(sheet)
                    print(f"Sheet fields {min(start + 24, len(volume))}/{len(volume)}", flush=True)
                new["magnetic"] = np.concatenate((volume, np.concatenate(sheets)), axis=-1)
            print(f"Current loads complete at {perf_counter() - started:.1f}s", flush=True)
            new["footprint_potential"], _ = lower_potential_array(
                field,
                geometries,
                new,
                **source_options,
                inner_trace=args.domain == "inner",
                transmission_lifting=True,
                grazing_lifting=True,
                progress=True,
            )
        np.savez_compressed(args.output.with_suffix(".loads.npz"), **new)
        D_new, f_new, E, drive = boundary_work(
            field, new, basis, saved["coordinates"], domain=args.domain
        )
        # Stored magnetic/energy samples keep their original quadrature.
        # Only replace the selected boundary's work and forcing.
        saved["D"] = saved["D"] - D_old + D_new
        saved["f"] = saved["f"] - f_old + f_new
        saved.update({f"work_{args.domain}_{k}": v for k, v in new.items()})
        T = saved["evolution_coordinates"]
        H, D, f = T.T @ saved["H"] @ T, T.T @ saved["D"] @ T, T.T @ saved["f"]
        evolution = np.linalg.solve(H, -np.column_stack((D, f)))
        state, rate = trajectory(
            dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), saved["times"]
        )
        state, rate = state @ T.T, rate @ T.T
        difference = state - saved["state"]
        relative = np.sqrt(
            np.einsum("ti,ij,tj->t", difference, saved["H"], difference)
            / np.einsum("ti,ij,tj->t", saved["state"], saved["H"], saved["state"])
        )
        reference_energy = energy_check(saved, saved["state"], saved["rate"], saved["times"])
        saved.update(
            state=state, rate=rate, reduced_A=evolution[:, :-1], reduced_forcing=evolution[:, -1]
        )
        checks, _ = differential_checks(
            field,
            geometries,
            saved,
            normal_degree=options["normal_degree"],
            trace_degree=options["trace_degree"],
            radial_degree=options["radial_degree"],
            longitude_degree=options["longitude_degree"],
            order=probe_options["source_order"],
            step=probe_options["difference_step"],
            probe_fields=probes,
            lower_current_method="direct",
            footprint_potentials=True,
            transmission_lifting=True,
            grazing_lifting=True,
        )
        test_basis = SHBasis(
            2 * options["normal_degree"], 2 * options["normal_degree"], legendre_method="scipy"
        )
        curl = surface_curl_coefficients(
            new["points"], new["weights"], E @ state[0] + drive, test_basis
        )
        n = np.asarray(test_basis.n)
        spectrum = [
            float(np.sqrt(np.sum(curl[n == degree] ** 2 / (2 * degree + 1))))
            for degree in range(1, n.max() + 1)
        ]
    name = "lower" if args.domain == "inner" else "upper"
    saved.update({f"{name}_D_old": D_old, f"{name}_D_new": D_new})
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    report = dict(
        full_model_accepted=False,
        scope=f"Only the {args.domain} work integral and drive are refined, not the energy, other boundary or state space.",
        control={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        trajectory_change_energy_norm=relative.tolist(),
        refined_work_on_reference_trajectory=reference_energy,
        energy=energy_check(saved, state, rate, saved["times"]),
        checks=checks,
        **{
            f"steady_{name}_curl_rms_by_degree": spectrum,
            f"steady_{name}_curl_coefficients": curl.tolist(),
        },
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                trajectory_change=relative.tolist(),
                spectrum=spectrum,
                faraday=[
                    max(abs(np.array(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
