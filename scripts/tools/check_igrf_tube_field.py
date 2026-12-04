"""Continuous singular FAC volumes on actual field-line charts.

This CPU reconstruction audit uses j=alpha*B0 and magnetic flux
conservation, j*dV = direction*|F|*alpha*du*dv*dX. Thus a volume is
an integral of continuous field-line curves, not a collection of wires.
The cap substitution u=R*sec(angle)^2 integrates the declared grazing
alpha exactly as a source measure, without bounding or smoothing it.

Geometry, source profiles and quadrature have independent roles. Both
endpoint maps are extracted from the SAME curves; their mathematical
radial continuations impose no exterior electrical conditions. Closed
legs share alpha and join at their actual apex inside the gap. Cap legs
remain independent. Global zero-net-current balance is never implicit.
"""

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.integrate import cubature, quad_vec
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import (
    curl_free_sheet_kernel,
    current_flux_density,
    endpoint_coordinates,
    endpoint_current_field,
    endpoint_curve,
    endpoint_panels,
    endpoint_rule,
    endpoint_sheet_current,
    endpoint_sources,
    lower_current_rule,
    sheet_potential_kernel,
)
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position, apex_sphere_samples
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_sheet_field import sheet_curve


def load_tube_geometry(path):
    """Read the complete traced geometry, including its endpoint maps.

    Source flux uses the endpoint maps while curves and Jacobians use
    the volume coefficients. Load both together: no separately traced
    boundary, inferred dipole geometry or omitted flux data.
    """
    geometry = {}
    with np.load(path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{
                    key: data[f"{region}_{key}"]
                    for key in ("coefficients", "derivatives", "orders")
                },
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for radius, name in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    return geometry


def tube_radius(region, angle, fraction):
    """Radius and its derivative along an apex/upper-to-inner leg.

    sqrt(u-r) is affine in fraction. This resolves turning points and
    has a regular polar limit. The radius is analytic, not interpolated;
    actual spatial directions are traced in arclength, never radially.
    """
    if region == "closed":
        quadratic, linear = (OUTER - INNER) * np.sin(angle) ** 2, 0
        radius = INNER + quadratic * (1 - fraction) * (1 + fraction)
    elif region == "cap":
        g = np.sqrt(OUTER) * np.sin(angle)
        h = np.sqrt(OUTER - INNER * np.cos(angle) ** 2)
        quadratic = ((OUTER - INNER) * np.cos(angle) / (g + h)) ** 2
        # Equal to (R-a)-quadratic, without cancelling the small
        # upper-end derivative near grazing. Likewise the closed
        # quadratic must not be recovered from rounded radii.
        linear = 2 * (OUTER - INNER) * g / (g + h)
        radius = INNER + (1 - fraction) * (OUTER - INNER + quadratic * fraction)
    else:
        raise ValueError("Choose closed or cap tube geometry.")
    return radius, -linear - 2 * quadratic * fraction


def tube_radial_jacobian(region, angle, fraction):
    """Radius derivatives in (angle, apex longitude, fraction)."""
    if region == "closed":
        ra = (OUTER - INNER) * np.sin(2 * angle) * (1 - fraction**2)
    else:
        s, c = np.sin(angle), np.cos(angle)
        g, h = np.sqrt(OUTER) * s, np.sqrt(OUTER - INNER * c**2)
        q = (OUTER - INNER) * c / (g + h)
        qa = (OUTER - INNER) * (
            -s / (g + h) - c * (np.sqrt(OUTER) * c + INNER * s * c / h) / (g + h) ** 2
        )
        ra = 2 * q * qa * fraction * (1 - fraction)
    return np.stack((ra, np.zeros_like(ra), tube_radius(region, angle, fraction)[1]), axis=-1)


def prepare_tube_geometry(field, region, *, degree, along_degree, longitudes):
    """Trace and interpolate continuous unit directions on both legs.

    Closed-angle nodes include both endpoints. Cap Radau nodes include
    the separator but not the infinite apex at the polar endpoint.
    The common separator uses identical curves in the two regions.
    Endpoint data and volume derivatives come from the same interpolant.
    Hermite interpolation also preserves the separator's exact chain
    rule. At fixed fraction f, X_angle = sqrt(R/(R-a))*(1-f)*X_f
    on the cap, and zero on the closed side. In particular both lower
    footprints are quadratic in angle; an unconstrained polynomial fit
    can otherwise fold the chart arbitrarily close to the footprint.
    At the cap pole all longitudes meet: nonconstant Fourier components
    of position vanish there. The flux density need not be constant.
    No time history, source amplitudes or solver options are retained.
    """
    z = (
        -np.cos(np.arange(degree + 1) * np.pi / degree)
        if region == "closed"
        else -np.cos(2 * np.arange(degree + 1) * np.pi / (2 * degree + 1))
    )
    angles = (z + 1) * np.pi / 4
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    t = -np.cos(np.arange(along_degree + 1) * np.pi / along_degree)
    fractions = (t + 1) / 2
    positions = np.empty((len(z), len(t), longitudes, 2, 3))
    flux = np.empty((len(z), longitudes))
    for i, angle in enumerate(angles):
        u, _ = endpoint_coordinates(region, angle)
        apex = apex_position(field, np.full_like(v, u), v)
        step = 2e-5
        Xv = (apex_position(field, u, v + step) - apex_position(field, u, v - step)) / (2 * step)
        flux[i] = abs(np.sum(field(apex)[0] * np.cross(apex / u, Xv), axis=-1)) * u**2
        radii, _ = tube_radius(region, angle, fractions)
        if u == INNER:
            positions[i] = np.broadcast_to(apex[:, None], (len(t), longitudes, 2, 3))
        else:
            at_apex = radii[0] == u
            values, _, _ = apex_sphere_samples(
                field, np.full_like(v, u), v, radii[int(at_apex) :], rtol=2e-12
            )
            positions[i, int(at_apex) :] = values.transpose(1, 2, 0, 3)
            if at_apex:
                positions[i, 0] = apex[:, None]
        positions[i] /= radii[:, None, None, None]
    # Fit in fraction, then tube angle, then periodic longitude.
    c = np.linalg.solve(
        cheb.chebvander(t, along_degree), positions.transpose(1, 0, 2, 3, 4).reshape(len(t), -1)
    )
    c = c.reshape(len(t), len(z), longitudes, 2, 3).transpose(1, 0, 2, 3, 4)
    # At the separator the apex-radius derivative u_angle vanishes.
    # The remaining angle derivative follows solely from r(angle,f):
    # r_angle/r_f = sqrt(R/(R-a))*(1-f) on the cap, zero when closed.
    # Fit these derivatives together with the traced values, rather than
    # repairing a Jacobian independently of the interpolated positions.
    location = 1.0 if region == "closed" else -1.0
    derivative = np.zeros_like(c[0])
    if region == "cap":
        separator_derivative = cheb.chebder(c[0], axis=0)
        # t*T_0=T_1; t*T_k=(T_{k-1}+T_{k+1})/2 for k>0.
        times_t = np.zeros_like(c[0])
        times_t[1] = separator_derivative[0]
        times_t[2:] += separator_derivative[1:] / 2
        times_t[:-2] += separator_derivative[1:] / 2
        derivative = np.sqrt(OUTER / (OUTER - INNER)) * (
            np.pad(separator_derivative, ((0, 1), (0, 0), (0, 0), (0, 0))) - times_t
        )
    interpolation = np.vstack(
        (
            cheb.chebvander(z, degree + 1),
            4 / np.pi * cheb.chebval(location, cheb.chebder(np.eye(degree + 2))),
        )
    )
    c = np.linalg.solve(
        interpolation, np.concatenate((c, derivative[None])).reshape(degree + 2, -1)
    ).reshape(degree + 2, len(t), longitudes, 2, 3)
    c = np.fft.fft(c, axis=2) / longitudes
    # The apex flux depends on u and longitude, so its angle derivative
    # also vanishes at the separator in both charts.
    flux = (
        np.fft.fft(np.linalg.solve(interpolation, np.vstack((flux, np.zeros(longitudes)))), axis=1)
        / longitudes
    )
    orders = np.fft.fftfreq(longitudes, d=1 / longitudes)
    if region == "cap":
        # Collapse the polar ring without changing traced nodes or the
        # separator derivative. Retain the interpolated mean direction.
        # Do not impose a Fourier-order rule on derivatives: geographic
        # apex longitude is not necessarily magnetic polar azimuth.
        pole_rule = np.vstack(
            (
                cheb.chebvander(z, degree + 2),
                4 / np.pi * cheb.chebval(-1.0, cheb.chebder(np.eye(degree + 3))),
                np.ones(degree + 3),
            )
        )
        bubble = np.linalg.solve(pole_rule, np.r_[np.zeros(degree + 2), 1])
        polar_variation = cheb.chebval(1.0, c)
        polar_variation[:, orders == 0] = 0
        c = np.pad(c, ((0, 1), (0, 0), (0, 0), (0, 0), (0, 0)))
        c -= bubble[:, None, None, None, None] * polar_variation[None]
        flux = np.pad(flux, ((0, 1), (0, 0)))
    boundaries = {}
    ends = [(INNER, 1.0), (OUTER, -1.0)] if region == "cap" else [(INNER, 1.0)]
    for radius, location in ends:
        end = np.einsum("t,atvlc->avlc", cheb.chebvander(location, along_degree).ravel(), c)
        boundaries[radius] = dict(
            radius=radius,
            region=region,
            orders=orders,
            coefficients=np.concatenate(
                (end.reshape(len(c), longitudes, 6), flux[..., None]), axis=-1
            ),
        )
    return dict(
        region=region,
        coefficients=c,
        derivatives=2 * cheb.chebder(c, axis=1),
        orders=orders,
        boundaries=boundaries,
    )


def tube_direction_modes(geometry, angle, fraction):
    """Restrict direction and derivative series before longitude.

    Return Fourier coefficients with axes (unique angle/fraction pair,
    longitude mode, leg, Cartesian), followed by the index restoring
    the input point order. Pointwise and periodic-ring evaluation share
    these exact polynomial contractions; no geometry is refitted.
    """
    c, ct = geometry["coefficients"], geometry["derivatives"]
    pairs, inverse = np.unique(np.column_stack((angle, fraction)), axis=0, return_inverse=True)
    angles, angle_index = np.unique(pairs[:, 0], return_inverse=True)
    angular = cheb.chebvander(4 * angles / np.pi - 1, len(c) - 1)
    along = cheb.chebvander(2 * pairs[:, 1] - 1, c.shape[1] - 1)
    # Tensor source cells reuse exact (angle,fraction) pairs across
    # longitude, and each angle across many fractions. Restrict that
    # polynomial once per angle, then evaluate the along-line series.
    # Batches bound temporaries without adding an interpolation/cache.
    modes = np.empty((len(pairs), *c.shape[2:]), dtype=np.result_type(c, ct, angular))
    tangent_modes = np.empty_like(modes)
    for first in range(0, len(angles), 16):
        last = min(first + 16, len(angles))
        restricted = np.tensordot(angular[first:last], c, axes=(1, 0))
        restricted_t = np.tensordot(angular[first:last], ct, axes=(1, 0))
        lo, hi = np.searchsorted(angle_index, [first, last])
        for start in range(lo, hi, 256):
            part = slice(start, min(start + 256, hi))
            indices = angle_index[part] - first
            modes[part] = np.einsum("pt,ptvlc->pvlc", along[part], restricted[indices])
            tangent_modes[part] = np.einsum(
                "pt,ptvlc->pvlc", along[part, : ct.shape[1]], restricted_t[indices]
            )
    return modes, tangent_modes, inverse


def tube_curve(geometry, labels):
    """Return X and X_fraction at (angle,apex longitude,fraction) nodes.

    Output arrays have axes (point,leg,Cartesian). Derivatives include
    normalization of the interpolated unit directions. Consequently the
    current curve, its magnetic line element and both endpoint positions
    describe one geometry, not separately fitted magnetic components.
    """
    angle, longitude, fraction = np.asarray(labels).T
    modes, tangent_modes, inverse = tube_direction_modes(geometry, angle, fraction)
    # Repeating all Fourier modes at every point can allocate GBs.
    # Batch only the expansion, retaining the unique contractions.
    n = np.empty((len(angle), 2, 3))
    nt = np.empty_like(n)
    for start in range(0, len(angle), 2048):
        part = slice(start, start + 2048)
        phase = np.exp(1j * longitude[part, None] * geometry["orders"])
        n[part] = np.einsum("pv,pvlc->plc", phase, modes[inverse[part]]).real
        nt[part] = np.einsum("pv,pvlc->plc", phase, tangent_modes[inverse[part]]).real
    return physical_curve(geometry["region"], angle, fraction, n, nt)


def tube_curve_grid(geometry, angle, longitude, fraction):
    """Evaluate the geometry by tensor-product contractions.

    Three one-dimensional coordinate arrays give axes
    (angle,longitude,fraction,leg,Cartesian). Duffy pyramids use one
    fixed coordinate and two variable coordinates at each radial node.
    This evaluates exactly the same interpolant as ``tube_curve``.
    """
    c, ct = geometry["coefficients"], geometry["derivatives"]
    angular = cheb.chebvander(4 * np.asarray(angle) / np.pi - 1, len(c) - 1)
    along = cheb.chebvander(2 * np.asarray(fraction) - 1, c.shape[1] - 1)
    phase = np.exp(1j * np.asarray(longitude)[:, None] * geometry["orders"])
    n = np.einsum("pa,qt,sv,atvlc->psqlc", angular, along, phase, c, optimize=True).real
    nt = np.einsum(
        "pa,qt,sv,atvlc->psqlc", angular, along[:, : ct.shape[1]], phase, ct, optimize=True
    ).real
    return physical_curve(
        geometry["region"],
        np.asarray(angle)[:, None, None],
        np.asarray(fraction)[None, None],
        n,
        nt,
    )


def tube_jacobian(geometry, labels):
    """Position and full coordinate Jacobian of the same traced chart.

    The Jacobian axes are (point,coordinate,leg,Cartesian), with
    coordinates (angle,apex longitude,fraction). It supplies geometric
    area/volume measures and converts independently differentiated
    fields to Cartesian derivatives. No flux-based measure is assumed.
    """
    angle, longitude, fraction = np.asarray(labels).T
    c = geometry["coefficients"]
    # Shell and boundary quadratures reuse each (angle,fraction) pair
    # at many longitudes. Contract the two polynomial coordinates once
    # per EXACT pair, then evaluate its Fourier series. This is the
    # same tensor polynomial, with no interpolation or rounding of keys.
    pairs, inverse = np.unique(np.column_stack((angle, fraction)), axis=0, return_inverse=True)
    angular = cheb.chebvander(4 * pairs[:, 0] / np.pi - 1, len(c) - 1)
    along = cheb.chebvander(2 * pairs[:, 1] - 1, c.shape[1] - 1)
    ct = geometry["derivatives"]
    shared_fraction = len(pairs) > 0 and np.all(pairs[:, 1] == pairs[0, 1])
    if shared_fraction:
        # Restrict to the shell BEFORE constructing angle/longitude
        # derivatives. Polynomial restriction and those derivatives
        # commute. Keep the independently differentiated fraction trace
        # too, so every component of the full Jacobian is unchanged.
        c = np.tensordot(along[0], c, axes=(0, 1))[:, None]
        ct = np.tensordot(along[0, : ct.shape[1]], ct, axes=(0, 1))[:, None]
        along = np.ones((len(pairs), 1))
    coefficients = [
        c,
        4 / np.pi * cheb.chebder(c, axis=0),
        c * (1j * geometry["orders"])[None, None, :, None, None],
        ct,
    ]
    modes = []
    for d in coefficients:
        weights = angular[:, : d.shape[0], None] * along[:, None, : d.shape[1]]
        fourier = weights.reshape(len(pairs), d.shape[0] * d.shape[1]) @ d.reshape(
            d.shape[0] * d.shape[1], -1
        )
        modes.append(fourier.reshape(len(pairs), *d.shape[2:]))
    # The unique polynomial contractions are small. Repeating their
    # Fourier coefficients at every quadrature point is not: one
    # high-resolution shell otherwise creates multi-GB temporaries.
    # Batch only this exact expansion, as in tube_curve; coordinates,
    # derivatives, quadrature nodes and source measures do not change.
    values = np.empty((4, len(angle), *c.shape[-2:]))
    for start in range(0, len(angle), 2048):
        part = slice(start, start + 2048)
        phase = np.exp(1j * longitude[part, None] * geometry["orders"])
        for i, fourier in enumerate(modes):
            values[i, part] = np.einsum(
                "pv,pvlc->plc", phase, fourier[inverse[part]], optimize=True
            ).real
    norm = np.linalg.norm(values[0], axis=-1)[..., None]
    n = values[0] / norm
    dn = np.stack([(d - n * np.sum(n * d, axis=-1)[..., None]) / norm for d in values[1:]], axis=1)
    r, _ = tube_radius(geometry["region"], angle, fraction)
    dr = tube_radial_jacobian(geometry["region"], angle, fraction)
    return r[:, None, None] * n, r[:, None, None, None] * dn + dr[:, :, None, None] * n[:, None]


def lower_surface_offset(geometry, label, offsets, leg):
    """Accurate X(label + offsets) - X(label) on one lower chart/leg.

    Avoid subtracting rounded endpoints near a Green singularity.
    Difference the SAME Chebyshev/Fourier polynomial algebraically, then
    rationalize its normalization. This is neither a tangent-plane
    approximation nor a displacement of the source. Labels/offsets have
    (angle, longitude) axes; fraction is exactly one at both endpoints.
    """
    angle, longitude = label
    da, dv = np.asarray(offsets).T
    c = geometry["coefficients"].sum(axis=1)[:, :, leg]
    x, dx = 4 * angle / np.pi - 1, 4 * da / np.pi
    T = cheb.chebvander(x + dx, len(c) - 1)
    # D_k=(T_k(x+dx)-T_k(x))/dx, including its finite dx=0 limit.
    D = np.zeros_like(T)
    if len(c) > 1:
        D[:, 1] = 1
    for k in range(1, len(c) - 1):
        D[:, k + 1] = 2 * x * D[:, k] + 2 * T[:, k] - D[:, k - 1]
    phase = np.exp(1j * longitude * geometry["orders"])
    base = np.einsum("a,avc,v->c", cheb.chebvander(x, len(c) - 1)[0], c, phase).real
    angular_delta = np.einsum("pa,avc,v->pc", D * dx[:, None], c, phase).real
    longitude_delta = np.expm1(1j * dv[:, None] * geometry["orders"]) * phase
    delta = angular_delta + np.einsum("pa,avc,pv->pc", T, c, longitude_delta).real
    base_norm = np.linalg.norm(base)
    norm = np.linalg.norm(base + delta, axis=-1)
    norm_delta = np.sum(delta * (2 * base + delta), axis=-1) / (norm + base_norm)
    return INNER * (delta - norm_delta[:, None] * (base / base_norm)) / norm[:, None]


def tube_sheet_geometry(geometry):
    """Extract the separator geometry and flux from the tube chart.

    The sheet parameter is t=sqrt(R-r), whereas the tube parameter is
    fraction=t/sqrt(R-a). There is no second field-line fit or trace.
    """
    location = 1.0 if geometry["region"] == "closed" else -1.0
    angular = cheb.chebvander(location, len(geometry["coefficients"]) - 1).ravel()
    c = np.einsum("a,atvlc->tlvc", angular, geometry["coefficients"])
    flux = angular @ geometry["boundaries"][INNER]["coefficients"][..., 6] / OUTER**2
    return dict(
        coefficients=c,
        derivatives=2 / np.sqrt(OUTER - INNER) * cheb.chebder(c, axis=0),
        orders=geometry["orders"],
        flux=flux,
    )


def lower_current_potential(
    geometries,
    samples,
    amplitudes,
    *,
    order,
    radial_degree,
    longitude_degree,
    source_weight=None,
    closed_profile="polynomial",
):
    """Scalar CF-current potential for complete physical source fields.

    For globally balanced amplitudes, K_cf=grad_S(psi) and
    -Delta_S psi=j_r, including separating sheets.
    Amplitudes have axes (raw current coordinate, field), in the same
    closed/cap-leg/sheet-leg order as lower_sheet_current_array.
    Contract a small batch before integration; for full operators,
    contract the Green kernel with raw profiles first. The einsum
    optimal contraction order avoids a dense source-by-state array.
    All source modes and amplitude combinations remain.
    No scalar fitting, harmonic cutoff or current balancing is done.
    Return psi (point, field) and its independently integrated Cartesian
    gradient (point, component, field). Both use the same source rule;
    the logarithmic product weights apply only to psi. These values
    and slopes can define one compatible scalar interpolant.
    closed_profile selects the polynomial or logarithmic closed FAC
    family, with identical coordinates on its two legs. A logarithmic
    source's nonanalytic boundary curvature must not be interpolated
    as a smooth polynomial; evaluate its Green field directly unless
    that singular scalar part is explicitly represented.
    An optional physical source_weight(x,x_v) instead constructs the
    transmission potential chi. Its rotated gradient is divergence-free,
    not a replacement for the CF current or an extra FAC. Weight the
    source in the Green integral, never the resulting gradient.
    Probe labels must be interior to their charts. Exact separating
    curves require a specified one-sided current trace, not a point
    value from this off-interface integral.
    """
    if np.any((samples["labels"][:, 0] <= 0) | (samples["labels"][:, 0] >= np.pi / 2)):
        raise ValueError("Current-potential probes must be off chart interfaces and poles.")
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    result = np.zeros((len(samples["points"]), 4, amplitudes.shape[1]))
    for region_index, region in enumerate(("closed", "cap")):
        angle = np.where(
            samples["region"] == region_index,
            samples["labels"][:, 0],
            0 if region == "cap" else np.pi / 2,
        )
        splits, membership = np.unique(
            np.column_stack((angle, samples["labels"][:, 1])), axis=0, return_inverse=True
        )
        coefficients = (
            np.broadcast_to(amplitudes[:size], (2, size, amplitudes.shape[1]))
            if region == "closed"
            else amplitudes[size : 3 * size].reshape(2, size, -1)
        )
        if not np.any(coefficients):
            continue
        # The common storage layout may be padded for a richer family
        # on another region. Omit only identically zero outer rows,
        # never small coefficients: each region's physical trial stays
        # unchanged while its source profile arrays remain compact.
        coefficients = coefficients.reshape(2, radial_degree + 1, 2 * longitude_degree + 1, -1)
        active_p, active_m = np.nonzero(np.any(coefficients != 0, axis=(0, 3)))
        source_p, source_m = int(active_p.max()), int((active_m.max() + 1) // 2)
        coefficients = coefficients[:, : source_p + 1, : 2 * source_m + 1].reshape(
            2, (source_p + 1) * (2 * source_m + 1), -1
        )
        for index, (angle, longitude) in enumerate(splits):
            rows = np.flatnonzero(membership == index)
            coincident = samples["region"][rows] == region_index
            edges = np.array([0.0, np.pi / 2])
            if np.all(coincident):
                # The short triangle toward the footprint is already
                # resolved. Grade the long triangle away from it at
                # the linear-to-quadratic geometric crossover scale.
                offset = angle if region == "cap" else np.pi / 2 - angle
                edges = endpoint_panels(
                    (0, np.pi / 2),
                    cap=region == "cap",
                    separation=2 * np.sin(offset / 2) ** 2,
                    vertex=angle,
                )
            else:
                footprint = endpoint_curve(
                    geometries[region]["boundaries"][INNER],
                    np.array([angle]),
                    np.array([longitude]),
                )[0][0]
                other = rows[~coincident]
                distance = (
                    np.min(
                        np.linalg.norm(
                            samples["points"][other] - footprint[samples["leg"][other]], axis=-1
                        )
                    )
                    / INNER
                )
                edges = endpoint_panels((0, np.pi / 2), cap=region == "cap", separation=distance)
            offsets, weights, log_weights = lower_current_rule(
                angle,
                longitude,
                order=order,
                region=region,
                angle_breakpoints=edges[1:-1],
                source_logarithm=region == "closed" and closed_profile == "logarithmic",
            )
            q = offsets + [angle, longitude]
            positions, flux = endpoint_sources(
                geometries[region]["boundaries"][INNER],
                q[:, 0],
                q[:, 1],
                radial_degree=source_p,
                longitude_degree=source_m,
                cap_profile="grazing",
                closed_profile=closed_profile,
            )
            if source_weight is not None:
                positions, tangents = endpoint_curve(
                    geometries[region]["boundaries"][INNER], q[:, 0], q[:, 1]
                )
                flux *= source_weight(positions.reshape(-1, 3), tangents.reshape(-1, 3)).reshape(
                    -1, 2, 1
                )
            source_normal = positions / np.linalg.norm(positions, axis=-1)[..., None]
            # Opposite-region probes share a graded source rule.
            # Keep that rule, but do not form its dense kernel against
            # hundreds of observation points simultaneously.
            for start in range(0, len(rows), 16):
                selected = rows[start : start + 16]
                points = samples["points"][selected]
                normal = points / np.linalg.norm(points, axis=-1)[:, None]
                difference = source_normal[None] - normal[:, None, None]
                for b, row in enumerate(selected):
                    if samples["region"][row] != region_index:
                        continue
                    leg = samples["leg"][row]
                    near = (
                        np.linalg.norm(difference[b, :, leg], axis=-1)
                        < np.finfo(float).eps ** 0.25
                    )
                    if np.any(near):
                        # Difference the SAME chart before rounding its
                        # absolute Cartesian positions. Duffy nodes can
                        # be closer than one Cartesian ulp. This changes
                        # arithmetic only, not points or Green kernels.
                        difference[b, near, leg] = (
                            lower_surface_offset(
                                geometries[region], (angle, longitude), offsets[near], leg
                            )
                            / INNER
                        )
                chord2 = np.sum(difference**2, axis=-1)
                if np.any(chord2 == 0):
                    raise FloatingPointError("Unresolved coincident lower-current Green nodes.")
                tangent = (
                    difference
                    - normal[:, None, None]
                    * np.sum(normal[:, None, None] * difference, axis=-1)[..., None]
                )
                # psi and grad_S(psi) use the same displacement.
                kernel = np.concatenate(
                    (
                        (-np.log(chord2 / 2) / (4 * np.pi))[..., None],
                        tangent / (2 * np.pi * INNER * chord2[..., None]),
                    ),
                    axis=-1,
                )
                result[selected] += np.einsum(
                    "bplc,plj,ljk,p->bck",
                    kernel.reshape(len(selected), -1, 2, 4),
                    flux,
                    coefficients,
                    weights,
                    # Optimal contraction integrates raw moments
                    # first for operators, amplitudes first for a
                    # small state batch, avoiding a source-state cube.
                    optimize="optimal",
                )
            local = rows[coincident]
            if len(local):
                correction = np.einsum(
                    "plj,ljk,p->lk", flux, coefficients, log_weights, optimize="optimal"
                ) / (2 * np.pi)
                result[local, 0] += correction[samples["leg"][local]]
    geometry = tube_sheet_geometry(geometries["cap"])
    sheets = amplitudes[3 * size :].reshape(2, 2 * longitude_degree + 1, -1)
    if not np.any(sheets):
        return result[:, 0], result[:, 1:]
    # A full state embedding can have hundreds of columns but only a
    # few independent sheet Fourier profiles. Integrate those profiles
    # before applying the embedding. For a small state/rate batch,
    # contract first instead. Only the operation order changes.
    raw_sheets = amplitudes.shape[1] > 2 * (2 * longitude_degree + 1)

    # Anchor each observation's sheet displacement at its longitude.
    # Subtracting independently rounded positions at every quadrature
    # node makes a near-footprint kernel noisy. Difference the SAME
    # Fourier curve with expm1, and rationalize its normalization.
    # The fixed offset retains the supplied observation point exactly;
    # there is no tangent approximation, shifted point or softened core.
    longitudes, observation = np.unique(samples["labels"][:, 1], return_inverse=True)
    footprint = geometry["coefficients"].sum(axis=0)
    phases = np.exp(1j * longitudes[:, None] * geometry["orders"])
    anchors = np.einsum("pv,lvc->plc", phases, footprint).real
    anchor_norm = np.linalg.norm(anchors, axis=-1)
    anchor_normal = anchors / anchor_norm[..., None]
    probe_normal = samples["points"] / np.linalg.norm(samples["points"], axis=-1)[:, None]
    fixed_offset = anchor_normal[observation] - probe_normal[:, None]
    profile_orders = np.arange(longitude_degree + 1)
    profile_phases = np.exp(1j * longitudes[:, None] * profile_orders)

    def integrand(offset_longitude):
        # Each periodic integral uses v=probe_v+offset_longitude.
        # All near-footprint peaks are now at zero, not at a rounded
        # absolute longitude or its 2*pi copy. The separate source
        # phases preserve every observation's unchanged physical field.
        phase = phases * np.exp(1j * offset_longitude * geometry["orders"])
        phase_delta = phases * np.expm1(1j * offset_longitude * geometry["orders"])
        delta = np.einsum("pv,lvc->plc", phase_delta, footprint).real
        norm = np.linalg.norm(anchors + delta, axis=-1)
        norm_delta = np.sum(delta * (2 * anchors + delta), axis=-1) / (norm + anchor_norm)
        offset = (delta - anchor_normal * norm_delta[..., None]) / norm[..., None]
        difference = fixed_offset + offset[observation]
        chord2 = np.sum(difference**2, axis=-1)
        tangent = (
            difference
            - probe_normal[:, None]
            * np.sum(probe_normal[:, None] * difference, axis=-1)[..., None]
        )
        kernel = np.concatenate(
            (
                -np.log(chord2 / 2)[..., None] / (4 * np.pi),
                tangent / (2 * np.pi * INNER * chord2[..., None]),
            ),
            axis=-1,
        )
        profile_phase = profile_phases * np.exp(1j * offset_longitude * profile_orders)
        profile = np.column_stack(
            (
                np.ones(len(longitudes)),
                np.stack((profile_phase[:, 1:].real, profile_phase[:, 1:].imag), axis=-1).reshape(
                    len(longitudes), -1
                ),
            )
        )
        flux = (phase @ geometry["flux"]).real
        weight = np.ones((len(longitudes), 2))
        if source_weight is not None:
            derivative = np.einsum(
                "pv,lvc->plc", phase * (1j * geometry["orders"]), footprint
            ).real
            normal = (anchors + delta) / norm[..., None]
            tangent = (
                INNER
                * (derivative - normal * np.sum(normal * derivative, axis=-1)[..., None])
                / norm[..., None]
            )
            weight = source_weight(
                (INNER * normal).reshape(-1, 3), tangent.reshape(-1, 3)
            ).reshape(-1, 2)
        density = (flux[:, None] * [1, -1] * weight)[..., None] * profile[:, None]
        density = density[observation]
        if raw_sheets:
            return np.einsum("plc,plj->pclj", kernel, density).reshape(len(kernel), 4, -1)
        return np.einsum("plc,plj,ljk->pck", kernel, density, sheets, optimize=True)

    sheet, _, info = quad_vec(
        integrand, -np.pi, np.pi, epsrel=2e-8, epsabs=0, points=[0], norm="max", full_output=True
    )
    if not info.success:
        raise RuntimeError(f"Lower current-potential quadrature failed: {info.message}")
    result += sheet @ amplitudes[3 * size :] if raw_sheets else sheet
    return result[:, 0], result[:, 1:]


def lower_sheet_current_array(
    geometries, samples, *, order, radial_degree, longitude_degree, closed_profile="polynomial"
):
    """Direct curl-free lower load of the particular current fields.

    Below a, the mathematical radial returns produce a toroidal field
    proportional to 1/r. Removing that field leaves the regular
    potential continuation, with unchanged normal B. Its magnetic jump
    is precisely the surface current from the inverse Laplacian above.
    Consequently this load needs no projection of the magnetic trace.
    Net-current balance is imposed separately on physical combinations.
    """
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    columns = np.empty((len(samples["points"]), 3, 3 * size))
    for region_index, region in enumerate(("closed", "cap")):
        angle = np.where(
            samples["region"] == region_index,
            samples["labels"][:, 0],
            0 if region == "cap" else np.pi / 2,
        )
        rules, membership = np.unique(
            np.column_stack((angle, samples["labels"][:, 1])), axis=0, return_inverse=True
        )
        for index, (angle, longitude) in enumerate(rules):
            rows = np.flatnonzero(membership == index)
            K = endpoint_sheet_current(
                geometries[region]["boundaries"][INNER],
                samples["points"][rows],
                angle=angle,
                longitude=longitude,
                order=order,
                radial_degree=radial_degree,
                longitude_degree=longitude_degree,
                cap_profile="grazing",
                closed_profile=closed_profile,
            )
            if region == "closed":
                columns[rows, :, :size] = K.sum(axis=2)
            else:
                columns[rows, :, size:] = K.reshape(len(rows), 3, -1)
    geometry = tube_sheet_geometry(geometries["cap"])

    def sheet_integrand(v):
        phase = np.exp(1j * geometry["orders"] * v)
        c = np.einsum("tlvc,v->tlc", geometry["coefficients"], phase).real
        ct = np.einsum("tlvc,v->tlc", geometry["derivatives"], phase).real
        x, _ = sheet_curve(c, ct, np.sqrt(OUTER - INNER))
        kernel = curl_free_sheet_kernel(samples["points"], x)
        profile = source_profile(
            "sheet", np.array([OUTER]), np.array([v]), radial_degree, longitude_degree
        )[0]
        flux = (geometry["flux"] @ phase).real
        return np.einsum("plc,l,k->pclk", kernel, [flux, -flux], profile).reshape(
            len(samples["points"]), 3, -1
        )

    sheet, _, info = quad_vec(
        sheet_integrand,
        0,
        2 * np.pi,
        epsrel=2e-8,
        epsabs=2e-10,
        points=np.unique(samples["labels"][:, 1] % (2 * np.pi)),
        norm="max",
        full_output=True,
    )
    if not info.success:
        raise RuntimeError(f"Lower sheet-current quadrature failed: {info.message}")
    return np.concatenate((columns, sheet), axis=-1)


def upper_curl_free_current_array(geometries, samples, *, order, radial_degree, longitude_degree):
    """Upper CF current K with div_S K=-j_r, in the raw FAC coordinates.

    The boundary load g=-n cross b has the opposite divergence, hence
    its CF part is -K. Closed FAC contributes zero at the upper sphere.
    The two terminating half sheets contribute their difference on the
    common grazing curve. This is a surface Green inverse, not an
    added radial conductor or an approximation to the volume field.
    """
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    result = np.zeros((len(samples["points"]), 3, 3 * size + 2 * (2 * longitude_degree + 1)))
    pairs, membership = np.unique(samples["labels"][:, :2], axis=0, return_inverse=True)
    for index, (angle, longitude) in enumerate(pairs):
        rows = np.flatnonzero(membership == index)
        result[rows, :, size : 3 * size] = endpoint_sheet_current(
            geometries["cap"]["boundaries"][OUTER],
            samples["points"][rows],
            angle=angle,
            longitude=longitude,
            order=order,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        ).reshape(len(rows), 3, -1)
    geometry = tube_sheet_geometry(geometries["cap"])
    longitudes, membership = np.unique(samples["labels"][:, 1], return_inverse=True)
    for index, longitude in enumerate(longitudes):
        rows = np.flatnonzero(membership == index)

        def integrand(v, rows=rows):
            phase = np.exp(1j * geometry["orders"] * v)
            c = np.einsum("tlvc,v->tlc", geometry["coefficients"], phase).real
            ct = np.einsum("tlvc,v->tlc", geometry["derivatives"], phase).real
            x, _ = sheet_curve(c, ct, 0.0)
            kernel = curl_free_sheet_kernel(samples["points"][rows], x[:1], radius=OUTER)[:, 0]
            profile = source_profile(
                "sheet", np.array([OUTER]), np.array([v]), 0, longitude_degree
            )[0]
            flux = (geometry["flux"] @ phase).real
            return kernel[..., None] * (flux * profile)

        value, _, info = quad_vec(
            integrand,
            0,
            2 * np.pi,
            points=[longitude % (2 * np.pi)],
            epsrel=2e-8,
            epsabs=2e-10,
            norm="max",
            full_output=True,
        )
        if not info.success:
            raise RuntimeError(f"Upper CF-current quadrature failed: {info.message}")
        width = 2 * longitude_degree + 1
        result[rows, :, -2 * width : -width] = value
        result[rows, :, -width:] = -value
    return result


def cap_potential_array(
    geometries,
    samples,
    *,
    order,
    radial_degree,
    longitude_degree,
    source_weight,
    inner_trace=False,
    progress=False,
):
    """Potential lifting of the continuous grazing FAC endpoint density.

    Columns follow the two cap alphas, not the separating sheets.
    The 1/sqrt(u-R) source is integrated in its regular tube measure,
    with the same surface Green kernel as the footprint potential.
    A source_weight(x,x_v) fixes the leading current-cusp ratio from
    the lower resistance law. Away from the cusp this is a choice of
    potential basis, not an additional electrical boundary condition.

    Return B and scalar potential (its jump at a); the explicit inner
    trace also includes the weighted CF current in entries 4:7. Rotate
    that current by n cross to obtain the divergence-free load. No FAC
    is added. The caller must match the leading grazing residue to FAC;
    bounded radial combinations need not be tied to its amplitudes.
    On the inner trace, integrate the logarithmic scalar kernel with
    product weights on its coincident source leg. This changes neither
    the magnetic field nor the independently integrated load gradient.
    """
    geometry = geometries["cap"]
    # Both observation legs use the same source rule. All closed-region
    # observations at one longitude also share the cap-endpoint split.
    # Evaluate that source geometry and resistance weight once, then
    # contract its Green kernel against every matching observation.
    splits = np.column_stack(
        (np.where(samples["region"], samples["labels"][:, 0], 0), samples["labels"][:, 1])
    )
    rules, membership = np.unique(splits, axis=0, return_inverse=True)
    components = 7 if inner_trace else 4
    columns = np.empty(
        (len(samples["points"]), components, 2 * (radial_degree + 1) * (2 * longitude_degree + 1))
    )
    completed = 0
    for index, (angle, longitude) in enumerate(rules):
        observations = np.flatnonzero(membership == index)
        rule = endpoint_rule(
            angle, longitude, order=order, normal_coordinate="cos", logarithmic=inner_trace
        )
        q, w = rule[:2]
        endpoint = geometry["boundaries"][INNER]
        x, xv = endpoint_curve(endpoint, q[:, 0], q[:, 1])
        weight = source_weight(x.reshape(-1, 3), xv.reshape(-1, 3)).reshape(-1, 2)
        flux = current_flux_density(
            geometry["boundaries"][INNER],
            q[:, 0],
            q[:, 1],
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        for start in range(0, len(observations), 32):
            rows = observations[start : start + 32]
            points = samples["points"][rows]
            kernel = sheet_potential_kernel(points, x.reshape(-1, 3), inner_trace=inner_trace)
            if inner_trace:
                kernel = np.concatenate(
                    (kernel, curl_free_sheet_kernel(points, x.reshape(-1, 3))), axis=-1
                )
            kernel = kernel.reshape(len(rows), len(q), 2, components)
            value = np.einsum(
                "bplc,pk,pl,p,l->bclk", kernel, flux, weight, w, [1, -1], optimize=True
            )
            if inner_trace:
                local = np.flatnonzero(samples["region"][rows] == 1)
                if len(local):
                    if not 0 < angle < np.pi / 2:
                        raise ValueError(
                            "The inner potential trace requires off-interface probes."
                        )
                    correction = np.einsum(
                        "pk,pl,p,l->lk", flux, weight, rule[2], [1, -1], optimize=True
                    ) / (2 * np.pi)
                    legs = samples["leg"][rows[local]]
                    value[local, 3, legs] += correction[legs]
            columns[rows] = value.reshape(len(rows), components, -1)
        completed += len(observations)
        if progress and (completed == len(columns) or completed % 64 == 0):
            print(f"grazing potential {completed}/{len(columns)}", flush=True)
    return columns


def physical_curve(region, angle, fraction, n, nt):
    """Normalize directions and differentiate radius times direction."""
    norm = np.linalg.norm(n, axis=-1)[..., None]
    n = n / norm
    nt = (nt - n * np.sum(n * nt, axis=-1)[..., None]) / norm
    r, rt = tube_radius(region, angle, fraction)
    return r[..., None, None] * n, rt[..., None, None] * n + r[..., None, None] * nt


def tube_volume_rule(labels, *, order):
    """Three-dimensional Duffy rule on the complete source chart.

    Split the box at the observation labels, then partition each corner
    box into three pyramids. Local coordinates (s,s*t,s*w), permuted,
    have Jacobian s^2, resolving the integrable 1/distance^2 kernel.
    Labels outside a source region use its closest coordinate boundary;
    no source interval is discarded. Longitude wraps around the probe.
    """
    angle, longitude, fraction = labels
    if not (0 <= angle <= np.pi / 2 and 0 <= fraction <= 1):
        raise ValueError("The Duffy split must be in the source chart.")
    z, w = roots_legendre(order)
    q = (z + 1) / 2
    s, t, v = np.meshgrid(q, q, q, indexing="ij")
    base_weight = s**2 * w[:, None, None] * w[None, :, None] * w[None, None, :] / 8
    points, weights = [], []
    for da in (-angle, np.pi / 2 - angle):
        for dv in (-np.pi, np.pi):
            for dt in (-fraction, 1 - fraction):
                if da == 0 or dt == 0:
                    continue
                for a, p, f in ((s, s * t, s * v), (s * t, s, s * v), (s * t, s * v, s)):
                    points.append(
                        np.column_stack(
                            (
                                (angle + da * a).ravel(),
                                (longitude + dv * p).ravel(),
                                (fraction + dt * f).ravel(),
                            )
                        )
                    )
                    weights.append((abs(da * dv * dt) * base_weight).ravel())
    return np.concatenate(points), np.concatenate(weights)


def tube_current_field(
    geometry,
    point,
    labels,
    *,
    order,
    radial_degree,
    longitude_degree,
    cap_profile,
    closed_profile="polynomial",
):
    """Full volume plus endpoint Green field of one current region.

    Use this region's exact observation labels for a source point.
    Otherwise a split on its nearest boundary resolves close approaches.
    Return (Cartesian,source): closed legs share amplitudes; cap legs
    are independent, ordered (leg,radial order,Fourier mode).
    Physical current balance is a separate constraint on their sum.
    """
    points, weights = tube_volume_rule(labels, order=order)
    source_size = (radial_degree + 1) * (2 * longitude_degree + 1)
    value = np.zeros((3, 2, source_size))
    flux_geometry = geometry["boundaries"][INNER]
    pyramids = points.reshape(-1, order, order, order, 3)
    weights = weights.reshape(-1, order, order, order)
    for index, (pyramid, weight) in enumerate(zip(pyramids, weights, strict=True)):
        for q, w in zip(pyramid, weight, strict=True):
            # At fixed s one coordinate is constant. The other two form
            # a tensor product: contract each geometry axis only once.
            if index % 3 == 0:
                angle, longitude, fraction = q[:1, 0, 0], q[:, 0, 1], q[0, :, 2]
            elif index % 3 == 1:
                angle, longitude, fraction = q[:, 0, 0], q[:1, 0, 1], q[0, :, 2]
            else:
                angle, longitude, fraction = q[:, 0, 0], q[0, :, 1], q[:1, 0, 2]
            X, Xt = tube_curve_grid(geometry, angle, longitude, fraction)
            X, Xt = X.reshape(-1, 2, 3), Xt.reshape(-1, 2, 3)
            flux = current_flux_density(
                flux_geometry,
                q[..., 0].ravel(),
                q[..., 1].ravel(),
                radial_degree=radial_degree,
                longitude_degree=longitude_degree,
                cap_profile=cap_profile,
                closed_profile=closed_profile,
            )
            displacement = np.asarray(point) - X
            kernel = (
                np.cross(Xt, displacement) / np.linalg.norm(displacement, axis=-1)[..., None] ** 3
            )
            value += np.einsum("plc,pk,p,l->clk", kernel, flux, w.ravel(), [-1, 1]) / (4 * np.pi)
    for boundary in geometry["boundaries"].values():
        value += endpoint_current_field(
            boundary,
            point,
            angle=labels[0],
            longitude=labels[1],
            order=order,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile=cap_profile,
            closed_profile=closed_profile,
        )
    return value.sum(axis=1) if geometry["region"] == "closed" else value.reshape(3, -1)


def adaptive_tube_current_field(
    geometry,
    point,
    labels,
    *,
    radial_degree,
    longitude_degree,
    cap_profile,
    rtol,
    atol,
    endpoint_order=48,
    closed_profile="polynomial",
):
    """Refine the same volume integral locally near grazing boundaries.

    A fixed global Duffy order can miss the narrow near-singular ridge
    at an upper tangency. Adaptive integration subdivides the source
    coordinates, not the current profile or the magnetic solution.
    Endpoint quadrature is independently controlled by endpoint_order.
    Return the full field and volume quadrature diagnostics; the latter
    are estimates, not bounds on geometry or endpoint errors.
    """
    origin = np.asarray(labels)
    angle, longitude, fraction = origin
    source_size = (radial_degree + 1) * (2 * longitude_degree + 1)
    value, error = np.zeros((3, 2, source_size)), np.zeros((3, 2, source_size))
    subdivisions = 0
    for da in (-angle, np.pi / 2 - angle):
        for dv in (-np.pi, np.pi):
            for dt in (-fraction, 1 - fraction):
                if da == 0 or dt == 0:
                    continue
                delta = np.array([da, dv, dt])
                for kind in range(3):

                    def integrand(q, kind=kind, delta=delta):
                        # Tensor product in two coordinates at fixed s.
                        s, t, w = q.T
                        offsets = (
                            (s, s * t, s * w)
                            if kind == 0
                            else ((s * t, s, s * w) if kind == 1 else (s * t, s * w, s))
                        )
                        source = origin + np.column_stack(offsets) * delta
                        X, Xt = np.empty((len(q), 2, 3)), np.empty((len(q), 2, 3))
                        for radius in np.unique(s):
                            selected = s == radius
                            coordinates = [
                                np.unique(x, return_inverse=True) for x in source[selected].T
                            ]
                            positions, tangents = tube_curve_grid(
                                geometry, *(x[0] for x in coordinates)
                            )
                            index = tuple(x[1] for x in coordinates)
                            X[selected], Xt[selected] = positions[index], tangents[index]
                        flux = current_flux_density(
                            geometry["boundaries"][INNER],
                            source[:, 0],
                            source[:, 1],
                            radial_degree=radial_degree,
                            longitude_degree=longitude_degree,
                            cap_profile=cap_profile,
                            closed_profile=closed_profile,
                        )
                        displacement = np.asarray(point) - X
                        kernel = (
                            np.cross(Xt, displacement)
                            / np.linalg.norm(displacement, axis=-1)[..., None] ** 3
                        )
                        return np.einsum(
                            "plc,pk,p,l->pclk",
                            kernel,
                            flux,
                            s**2 * abs(np.prod(delta)) / (4 * np.pi),
                            [-1, 1],
                        )

                    result = cubature(
                        integrand, [0, 0, 0], [1, 1, 1], rule="gk15", rtol=rtol, atol=atol / 24
                    )
                    if result.status != "converged":
                        raise RuntimeError("Adaptive volume-current quadrature did not converge.")
                    value += result.estimate
                    error += result.error
                    subdivisions += result.subdivisions
    for boundary in geometry["boundaries"].values():
        value += endpoint_current_field(
            boundary,
            point,
            angle=angle,
            longitude=longitude,
            order=endpoint_order,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile=cap_profile,
            closed_profile=closed_profile,
        )
    value = value.sum(axis=1) if geometry["region"] == "closed" else value.reshape(3, -1)
    return value, dict(max_volume_error_estimate=float(error.max()), subdivisions=subdivisions)


def curve_current_field(
    geometry,
    point,
    labels,
    *,
    order,
    segments,
    radial_degree,
    longitude_degree,
    cap_profile,
    longitude_order=None,
    closed_profile="polynomial",
):
    """Integrate along current curves before integrating across them.

    Biot--Savart is analytic on each straight segment joining successive
    points of the traced curve. This resolves the narrow along-curve
    kernel near an upper tangency without a three-dimensional adaptive
    subdivision. ``segments`` controls this polygonal quadrature, not
    the physical current representation: sources remain continuous in
    both transverse coordinates. Check segment refinement separately
    from transverse ``order`` and from the traced geometry's accuracy.

    Cosine-spaced curve nodes include both endpoints and the observation
    fraction. The transverse Duffy rule follows the quadratic distance
    between neighbouring flux surfaces (cos(angle) on caps, sin(angle)
    on closed tubes). The full source volume and both endpoint returns
    are retained. No kernel shift, current cap or self-excision is used.
    Return (...,Cartesian,source), preserving observation axes. A batch
    shares the supplied source split and its reusable curve geometry.
    longitude_order independently resolves Fourier oscillation in far
    transverse panels; near Duffy triangles retain order in both axes.
    """
    if segments < 1:
        raise ValueError("Curve quadrature needs at least one segment per interval.")
    q, weights = endpoint_rule(
        labels[0],
        labels[1],
        order=order,
        normal_coordinate="cos" if geometry["region"] == "cap" else "sin",
        longitude_order=longitude_order,
        source_logarithm=geometry["region"] == "closed" and closed_profile == "logarithmic",
    )
    unit = (1 - np.cos(np.arange(segments + 1) * np.pi / segments)) / 2
    bounds = np.unique([0, labels[2], 1])
    fractions = np.unique(
        np.concatenate(
            [lo + (hi - lo) * unit for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)]
        )
    )
    c = geometry["coefficients"]
    along = cheb.chebvander(2 * fractions - 1, c.shape[1] - 1)
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    shape = np.shape(point)[:-1]
    points = np.asarray(point).reshape(-1, 3)
    value = np.zeros((len(points), 3, 2, size))
    for start in range(0, len(q), 128):
        angle, longitude = q[start : start + 128].T
        # Duffy panels repeat one transverse coordinate. Contract it
        # once, rather than repeating the full spectral tensor at every
        # curve node; the resulting geometry is unchanged.
        angles, ai = np.unique(angle, return_inverse=True)
        longitudes, vi = np.unique(longitude, return_inverse=True)
        angular = cheb.chebvander(4 * angles / np.pi - 1, len(c) - 1)
        phase = np.exp(1j * longitudes[:, None] * geometry["orders"])
        if len(angles) <= len(longitudes):
            ac = np.einsum("pa,atvlc->ptvlc", angular, c, optimize=True)
            nc = np.einsum("ptvlc,pv->ptlc", ac[ai], phase[vi], optimize=True).real
        else:
            vc = np.einsum("pv,atvlc->patlc", phase, c, optimize=True)
            nc = np.einsum("patlc,pa->ptlc", vc[vi], angular[ai], optimize=True).real
        n = np.einsum("qt,ptlc->pqlc", along, nc, optimize=True)
        n /= np.linalg.norm(n, axis=-1)[..., None]
        r = tube_radius(geometry["region"], angle[:, None], fractions[None])[0]
        x = r[..., None, None] * n
        flux = current_flux_density(
            geometry["boundaries"][INNER],
            angle,
            longitude,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile=cap_profile,
            closed_profile=closed_profile,
        )
        for begin in range(0, len(points), 4):
            rows = slice(begin, begin + 4)
            observations = points[rows, None, None, None]
            a, b = observations - x[None, :, :-1], observations - x[None, :, 1:]
            an, bn = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
            cross, dot = np.cross(a, b), np.sum(a * b, axis=-1)
            denominator = an * bn + dot
            # Rationalize the SAME segment formula for opposite
            # endpoint vectors; no numerical length is added.
            opposite = dot < 0
            denominator[opposite] = np.sum(cross**2, axis=-1)[opposite] / (an * bn - dot)[opposite]
            kernel = np.sum(cross * ((an + bn) / (an * bn * denominator))[..., None], axis=2)
            value[rows] += np.einsum(
                "bplc,pk,p,l->bclk",
                kernel,
                flux,
                weights[start : start + 128],
                [-1, 1],
                optimize=True,
            ) / (4 * np.pi)
    for boundary in geometry["boundaries"].values():
        value += endpoint_current_field(
            boundary,
            points,
            angle=labels[0],
            longitude=labels[1],
            order=order,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile=cap_profile,
            closed_profile=closed_profile,
        )
    result = (
        value.sum(axis=2) if geometry["region"] == "closed" else value.reshape(len(points), 3, -1)
    )
    return result.reshape(*shape, 3, result.shape[-1])


def main():
    """Compare fixed and adaptive reconstruction on the actual IGRF."""
    import argparse
    import hashlib
    import json
    from pathlib import Path
    from time import perf_counter

    from kompe.math import backend_context
    from scripts.tools.check_igrf_mapping import igrf_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    report = dict(
        scope="Static volume-current reconstruction, not a loaded IGRF trajectory", probes=[]
    )
    with backend_context("numpy"):
        field = igrf_snapshot()
        geometries = {
            region: prepare_tube_geometry(field, region, degree=28, along_degree=16, longitudes=56)
            for region in ("closed", "cap")
        }
        for labels in ([0.35, 0.41, 0.6], [0.03, 2.13, 0]):
            point = tube_curve(geometries["cap"], np.array([labels]))[0][0, 0]
            radius = tube_radius("cap", labels[0], labels[2])[0]
            other = [np.pi / 2, labels[1], np.sqrt((OUTER - radius) / (OUTER - INNER))]
            reference = field(point)[1][..., 0]
            probe = dict(
                labels=labels,
                point=point.tolist(),
                constant_alpha_reference=reference.tolist(),
                fixed=[],
                adaptive=[],
            )
            for order in (12, 24, 48):
                start = perf_counter()
                constant = sum(
                    tube_current_field(
                        g,
                        point,
                        labels if region == "cap" else other,
                        order=order,
                        radial_degree=0,
                        longitude_degree=0,
                        cap_profile="bounded",
                    ).sum(axis=-1)
                    for region, g in geometries.items()
                )
                grazing = tube_current_field(
                    geometries["cap"],
                    point,
                    labels,
                    order=order,
                    radial_degree=1,
                    longitude_degree=1,
                    cap_profile="grazing",
                )
                result = dict(
                    order=order,
                    constant_alpha_error=float(
                        np.linalg.norm(constant - reference) / np.linalg.norm(reference)
                    ),
                    grazing_columns=grazing.tolist(),
                    seconds=perf_counter() - start,
                )
                probe["fixed"].append(result)
                print(
                    "fixed",
                    labels,
                    order,
                    result["constant_alpha_error"],
                    result["seconds"],
                    flush=True,
                )
            # The demanding near-tangency control retains independent
            # half-cap currents, including nonuniform radial profiles.
            if labels[2] == 0:
                for tolerance in (1e-2, 1e-3):
                    start = perf_counter()
                    grazing, info = adaptive_tube_current_field(
                        geometries["cap"],
                        point,
                        labels,
                        radial_degree=1,
                        longitude_degree=0,
                        cap_profile="grazing",
                        rtol=tolerance,
                        atol=tolerance * 1e-2,
                        endpoint_order=64,
                    )
                    result = dict(
                        tolerance=tolerance,
                        grazing_columns=grazing.tolist(),
                        seconds=perf_counter() - start,
                        **info,
                    )
                    probe["adaptive"].append(result)
                    print("adaptive", labels, tolerance, result, flush=True)
            report["probes"].append(probe)
    report["source_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (
            Path(__file__),
            Path("scripts/tools/check_igrf_boundary_field.py"),
            Path("scripts/tools/check_igrf_currents.py"),
            Path("scripts/tools/check_igrf_loaded.py"),
        )
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
