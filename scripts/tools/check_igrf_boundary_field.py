"""Source-conforming endpoint fields for the experimental gap inverse.

This is a CPU quadrature/reference module, not an exterior conductor.
The actual IGRF intersections supply the radial flux through a sphere.
Radial continuations outside the gap define a particular magnetic Green
inverse; they impose no electric field, conductivity or load condition.
Their field INSIDE the gap belongs in the full magnetic energy.

Tube coordinates resolve the declared source singularities. A Duffy
change of variables resolves the integrable observation/source kernel.
Neither step smooths currents, changes their support, nor shifts points.
"""

import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position, apex_sphere_samples
from scripts.tools.check_igrf_loaded import source_profile


def radial_current_kernel(points, positions, radius):
    """Field per unit outward radial endpoint flux, including 1/(4*pi).

    The lower continuation spans [0,a], the upper [R,infinity).
    Observation points are in the physical gap. Positions are actual
    points on the indicated sphere, not projections of the other end
    of a field line. Output has axes (point,source_point,Cartesian),
    or (source_point,Cartesian) for one observation vector.
    A coincident endpoint requires an integrable quadrature, not a
    point-source value. Lengths and fields use the audit units, mu0=1.
    """
    scalar = np.ndim(points) == 1
    points, positions = np.atleast_2d(points), np.asarray(positions)
    r = np.linalg.norm(points, axis=-1)[:, None]
    directions = positions / radius
    projection = points @ directions.T
    distance = np.linalg.norm(points[:, None] - positions[None], axis=-1)
    if radius == INNER:
        scale = (
            radius * (r + distance) / (r * distance * (r * distance + r**2 - radius * projection))
        )
    elif radius == OUTER:
        scale = 1 / (distance * (distance + radius - projection))
    else:
        raise ValueError("A radial continuation belongs to the inner or outer sphere.")
    result = np.cross(directions[None], points[:, None]) * (scale / (4 * np.pi))[..., None]
    return result[0] if scalar else result


def endpoint_coordinates(region, angle):
    """Apex radius and du/dangle on each region; angle in [0,pi/2].

    Closed: u=a+(R-a)*sin(angle)^2. Cap: u=R/cos(angle)^2.
    Geometry is smooth at both grazing and polar endpoints. The pole
    has u=infinity, so preparation uses interior interpolation nodes.
    No polar cutoff is introduced.
    """
    if region == "closed":
        return (INNER + (OUTER - INNER) * np.sin(angle) ** 2, (OUTER - INNER) * np.sin(2 * angle))
    if region == "cap":
        return OUTER / np.cos(angle) ** 2, 2 * OUTER * np.sin(angle) / np.cos(angle) ** 3
    raise ValueError("Endpoint volume sources must be closed or cap currents.")


def prepare_endpoint_geometry(field, radius, region, *, degree, longitudes):
    """Prepare both actual IGRF endpoint maps and conserved tube flux.

    Interpolate unit directions in angle and periodic apex longitude.
    Interpolate |F|*u^2 rather than a vanishing polar flux. The known
    sphere radius is exact; normalized directions and their resolution
    are checked against independent tracing. State amplitudes, current
    profiles and evolution controls are not stored in this geometry.
    """
    if radius not in (INNER, OUTER) or (radius == OUTER and region != "cap"):
        raise ValueError("Closed lines intersect only the lower bounding sphere.")
    z = np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    angles = (z + 1) * np.pi / 4
    longitude = np.arange(longitudes) * 2 * np.pi / longitudes
    angle, v = np.broadcast_arrays(angles[:, None], longitude)
    u, _ = endpoint_coordinates(region, angle)
    positions, _, _ = apex_sphere_samples(field, u, v, radius)
    # F=B.(X_u cross X_v); at Br=0, the radial part of X_u is
    # sufficient. This independently differentiates the apex curve.
    step = 2e-5
    apex = apex_position(field, u, v)
    Xv = (apex_position(field, u, v + step) - apex_position(field, u, v - step)) / (2 * step)
    flux = abs(np.sum(field(apex)[0] * np.cross(apex / u[..., None], Xv), axis=-1)) * u**2
    directions = (positions / radius).reshape(2, len(z), longitudes, 3).transpose(1, 2, 0, 3)
    values = np.concatenate((directions.reshape(len(z), longitudes, 6), flux[..., None]), axis=-1)
    coefficients = np.linalg.solve(cheb.chebvander(z, degree), values.reshape(len(z), -1))
    coefficients = coefficients.reshape(len(z), longitudes, 7)
    return dict(
        radius=radius,
        region=region,
        coefficients=np.fft.fft(coefficients, axis=1) / longitudes,
        orders=np.fft.fftfreq(longitudes, d=1 / longitudes),
    )


def _endpoint_series(coefficients, orders, angle, longitude):
    """Evaluate the same chart series once per distinct source angle.

    Duffy panels repeat transverse nodes at many longitudes. Contract
    the Chebyshev series before expanding those repeats; no rounding,
    interpolation or change of Fourier modes is involved.
    """
    angles, inverse = np.unique(angle, return_inverse=True)
    polynomial = cheb.chebvander(4 * angles / np.pi - 1, len(coefficients) - 1)
    fourier = (polynomial @ coefficients.reshape(len(coefficients), -1)).reshape(
        len(angles), *coefficients.shape[1:]
    )
    # Expanding every repeated angle across all Fourier modes at once
    # can allocate gigabytes on endpoint-graded source rules. Bound
    # that temporary, without changing any node or contraction.
    result = np.empty((len(angle), coefficients.shape[-1]))
    for start in range(0, len(angle), 2048):
        selected = slice(start, start + 2048)
        phase = np.exp(1j * longitude[selected, None] * orders)
        result[selected] = np.einsum(
            "pvc,pv->pc", fourier[inverse[selected]], phase, optimize=True
        ).real
    return result


def endpoint_sources(
    geometry,
    angle,
    longitude,
    *,
    radial_degree,
    longitude_degree,
    cap_profile,
    closed_profile="polynomial",
):
    """Return endpoint positions and signed flux density dI/(dangle dv).

    Axes are (point,leg,Cartesian) and (point,leg,source_per_leg).
    Signs refer to outward RADIAL current, not the outward normal of
    the shell at its lower boundary. Closed legs share amplitudes;
    cap legs remain independent until the current-balance step.
    The grazing 1/sin(angle) cancels analytically against du/dangle.
    """
    angle, longitude = np.broadcast_arrays(angle, longitude)
    angle, longitude = angle.ravel(), longitude.ravel()
    values = _endpoint_series(geometry["coefficients"], geometry["orders"], angle, longitude)
    directions = values[:, :6].reshape(-1, 2, 3)
    directions /= np.linalg.norm(directions, axis=-1)[..., None]
    flux = current_flux_density(
        geometry,
        angle,
        longitude,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile=cap_profile,
        closed_profile=closed_profile,
    )
    # For this fixed IGRF chart, leg directions are (-B0,+B0) from
    # apex to sphere. Thus their outward radial current signs are (+,-).
    return geometry["radius"] * directions, flux[:, None] * np.array([1, -1])[None, :, None]


def endpoint_curve(geometry, angle, longitude):
    """Positions and longitude tangents of one spherical endpoint map.

    Both arrays have axes (point, leg, Cartesian). Differentiate the
    normalized direction, not its unnormalized polynomial approximation.
    These tangents orient transmission weights on the footprint.
    """
    coefficients, orders = geometry["coefficients"][..., :6], geometry["orders"]
    direction, derivative = [
        _endpoint_series(c, orders, angle, longitude).reshape(-1, 2, 3)
        for c in (coefficients, coefficients * (1j * orders)[None, :, None])
    ]
    norm = np.linalg.norm(direction, axis=-1)[..., None]
    normal = direction / norm
    tangent = (derivative - normal * np.sum(normal * derivative, axis=-1)[..., None]) / norm
    return geometry["radius"] * normal, geometry["radius"] * tangent


def current_flux_density(
    geometry,
    angle,
    longitude,
    *,
    radial_degree,
    longitude_degree,
    cap_profile,
    closed_profile="polynomial",
):
    """Conserved |F|*alpha*du/dangle, shared by volume and endpoints.

    Flux geometry contains |F|*u^2 in its last coefficient channel.
    The grazing alpha singularity cancels analytically with du/dangle;
    the returned positive-orientation density is not a current cap.
    Closed logarithmic profiles use log((R-u)/(R-a))=2*log(cos(angle))
    without subtracting nearly equal apex radii. Their flux density
    tends to zero at the separator despite the unbounded alpha.
    """
    angle, longitude = np.broadcast_arrays(angle, longitude)
    angle, longitude = angle.ravel(), longitude.ravel()
    flux = _endpoint_series(
        geometry["coefficients"][..., 6:], geometry["orders"], angle, longitude
    )[:, 0]
    u, du = endpoint_coordinates(geometry["region"], angle)
    if geometry["region"] == "cap" and cap_profile == "grazing":
        # Evaluate the bounded numerator directly, never infinity*zero.
        profile = source_profile("cap", u, longitude, 0, longitude_degree, cap_profile="bounded")
        fourier = profile[:, : 2 * longitude_degree + 1]
        profile = (
            legvander(2 * np.sin(angle) - 1, radial_degree)[..., None] * fourier[:, None]
        ).reshape(len(angle), -1)
        measure = 2 * np.cos(angle) / OUTER
    else:
        profile = source_profile(
            geometry["region"],
            u,
            longitude,
            radial_degree,
            longitude_degree,
            cap_profile=cap_profile,
            closed_profile=("polynomial" if closed_profile == "logarithmic" else closed_profile),
        )
        if geometry["region"] == "closed" and closed_profile == "logarithmic":
            profile *= (2 * np.log(np.cos(angle)))[:, None]
        measure = du / u**2
    return flux[:, None] * measure[:, None] * profile


def endpoint_panels(angle_bounds, *, cap, separation, vertex=None):
    """Resolve the near-footprint scale of a Green kernel.

    separation is the observation/footprint distance divided by the
    sphere radius. Physical transverse distance is quadratic in angle
    at a footprint. Geometric panels in that distance resolve the
    off-chart peak without raising every panel's quadrature order.
    Nothing in the kernel, source, or observation position is changed.
    With an interior vertex, also resolve the transition from linear
    to quadratic physical distance along its outward Duffy triangle.
    """
    left, right = angle_bounds
    vertex = (0.0 if cap else np.pi / 2) if vertex is None else vertex
    origin = 2 * np.sin((vertex if cap else np.pi / 2 - vertex) / 2) ** 2
    span = (1 - np.cos(right) if cap else 1 - np.sin(left)) - origin
    distances = []
    while 0 < separation < span:
        distances.append(separation)
        separation *= 2
    extra = 2 * np.arcsin(np.sqrt((origin + np.asarray(distances)) / 2))
    extra = extra if cap else np.pi / 2 - extra
    return np.unique(np.r_[left, extra[(extra > left) & (extra < right)], right])


def endpoint_rule(
    angle,
    longitude,
    *,
    order,
    normal_coordinate="angle",
    angle_bounds=(0.0, np.pi / 2),
    logarithmic=False,
    longitude_order=None,
    longitude_extent=np.pi,
    angle_breakpoints=(),
    relative=False,
    source_logarithm=False,
):
    """Integrate the source rectangle with its kernel vertex at a probe.

    Split at the probe's tube labels, then map each rectangle to two
    Duffy triangles. Their longitude scale follows physical distance
    across the source curves: cos(angle) for lower cap endpoints,
    sin(angle) for lower closed endpoints, angle for upper endpoints.
    The first two resolve quadratic footprint approaches without a
    growing quadrature order. This changes coordinates, not sources.
    Longitude wraps around the probe, so
    the periodic copy of the singularity is not left at an unsplit edge.
    For a probe outside a region use that region's nearest endpoint.
    Longitude panels are graded to the transverse span: a thin source
    strip is not integrated as a single highly stretched triangle.
    Far rectangles may use a separate longitude_order to resolve
    oscillatory source profiles without increasing transverse order.
    The singular Duffy triangles retain order in both coordinates.
    angle_bounds restricts a source panel, for example at spline knots.
    longitude_extent restricts the symmetric longitude interval around
    the probe, for a local near-singular quadrature patch. The default
    integrates the complete period. This changes the integration
    domain, never the Green kernel or the physical sources.
    The split must lie in that panel; no physical source is clipped.
    With logarithmic=True also return a correction to the ordinary
    weights for -log(s) on each vertex Duffy triangle. Legendre moments
    integrate it exactly when its smooth coefficient, including the
    Duffy Jacobian, has degree <= order-1. Far panels are unchanged.
    Apply it only to the coincident observation/source leg of a Green
    kernel.
    angle_breakpoints grade the Duffy radial parameter toward a nearby
    off-chart observation. Distant longitude rectangles stay intact;
    subdividing those rectangles as well would duplicate smooth work.
    relative=True returns offsets from (angle, longitude), retaining
    displacements smaller than one ulp of either absolute coordinate.
    Weights and integration domains are identical in both forms.
    source_logarithm grades the source angle quadratically toward its
    larger-angle endpoint, resolving a closed FAC logarithm at pi/2.
    The same change of variable applies to both Duffy triangles and
    far rectangles, without extra nodes or an endpoint cutoff. On the
    side leaving the observation, s -> s^2 also doubles the coincident
    Green-log coefficient. Interior probes retain their correct
    logarithmic product weights; this is not an interface-trace rule.
    """
    left, right = angle_bounds
    if not 0 <= left <= angle <= right <= np.pi / 2 or left == right:
        raise ValueError("The split angle must lie in a nonempty source panel in [0, pi/2].")
    if normal_coordinate not in ("angle", "sin", "cos"):
        raise ValueError("Choose angle, sin or cos as the normal coordinate.")
    if not 0 < longitude_extent <= np.pi:
        raise ValueError("The longitude half-extent must lie in (0, pi].")
    z, w = roots_legendre(order)
    base_s, base_t = np.meshgrid((z + 1) / 2, (z + 1) / 2, indexing="ij")
    base_weight = w[:, None] * w[None] / 4
    if longitude_order is None:
        far_s, far_t, far_weight = base_s, base_t, base_weight
    else:
        zv, wv = roots_legendre(longitude_order)
        far_s, far_t = np.meshgrid((z + 1) / 2, (zv + 1) / 2, indexing="ij")
        far_weight = w[:, None] * wv[None] / 4
    if logarithmic:
        degree = np.arange(order)
        moments = np.ones(order)
        moments[1:] = (-1.0) ** degree[1:] / (degree[1:] * (degree[1:] + 1))
        log_weights = w / 2 * (legvander(z, order - 1) @ ((2 * degree + 1) * moments))
        base_log_correction = (log_weights + np.log((z + 1) / 2) * w / 2)[:, None] * w[None] / 2
    points, weights, corrections = [], [], []
    for da in (left - angle, right - angle):
        if da == 0:
            continue
        s, t, weight = base_s, base_t, base_weight
        if logarithmic:
            log_correction = base_log_correction
        if len(angle_breakpoints):
            cuts = (np.asarray(angle_breakpoints) - angle) / da
            cuts = cuts[(cuts > 0) & (cuts < 1)]
            if source_logarithm:
                # Breakpoints are physical angles, not the graded
                # radial parameter. Invert the same quadratic map.
                cuts = np.sqrt(cuts) if da < 0 else cuts / (1 + np.sqrt(1 - cuts))
            cuts = np.unique(np.r_[0, cuts, 1])
            width_s = np.diff(cuts)
            nodes_s = (cuts[:-1, None] + width_s[:, None] * (z + 1) / 2).ravel()
            weights_s = (width_s[:, None] * w / 2).ravel()
            s, t = np.meshgrid(nodes_s, (z + 1) / 2, indexing="ij")
            weight = weights_s[:, None] * w[None] / 2
            if logarithmic:
                log_correction = np.zeros_like(weight)
                log_correction[:order] = width_s[0] * base_log_correction
        if source_logarithm:
            # Grade toward the separator on each side of the probe.
            # Evaluate both triangular coordinates and far rectangles
            # with exactly the same map and its Jacobian.
            if da < 0:
                q_s, d_s = s**2, 2 * s
                q_st, d_st = (s * t) ** 2, 2 * s * t
                q_far, d_far = far_s**2, 2 * far_s
                if logarithmic:
                    log_correction = 2 * log_correction
            else:
                q_s, d_s = s * (2 - s), 2 * (1 - s)
                q_st, d_st = s * t * (2 - s * t), 2 * (1 - s * t)
                q_far, d_far = far_s * (2 - far_s), 2 * (1 - far_s)
        else:
            q_s, d_s = s, np.ones_like(s)
            q_st, d_st = s * t, np.ones_like(s)
            q_far, d_far = far_s, np.ones_like(far_s)
        if normal_coordinate == "angle":
            span = da
            distance, derivative = q_s, d_s
        elif normal_coordinate == "cos":
            span = -2 * np.sin(angle + da / 2) * np.sin(da / 2)
            distance = -2 * np.sin(angle + da * q_s / 2) * np.sin(da * q_s / 2) / span
            derivative = -da * np.sin(angle + da * q_s) * d_s / span
        else:
            span = 2 * np.cos(angle + da / 2) * np.sin(da / 2)
            distance = 2 * np.cos(angle + da * q_s / 2) * np.sin(da * q_s / 2) / span
            derivative = da * np.cos(angle + da * q_s) * d_s / span
        width = min(abs(span), longitude_extent)
        for dv in (-width, width):
            for qa, qv, jacobian in (
                (q_s, distance * t, distance * d_s),
                (q_st, distance, s * d_st * derivative),
            ):
                points.append(np.column_stack(((da * qa).ravel(), (dv * qv).ravel())))
                weights.append((abs(da * dv) * jacobian * weight).ravel())
                if logarithmic:
                    corrections.append((abs(da * dv) * jacobian * log_correction).ravel())
        edge = width
        while edge < longitude_extent:
            end = min(2 * edge, longitude_extent)
            for sign in (-1, 1):
                points.append(
                    np.column_stack(
                        ((da * q_far).ravel(), (sign * (edge + (end - edge) * far_t)).ravel())
                    )
                )
                weights.append((abs(da) * (end - edge) * far_weight * d_far).ravel())
                if logarithmic:
                    corrections.append(np.zeros(far_weight.size))
            edge = end
    labels = np.concatenate(points)
    if not relative:
        labels += [angle, longitude]
    result = labels, np.concatenate(weights)
    return (*result, np.concatenate(corrections)) if logarithmic else result


def lower_current_rule(
    angle, longitude, *, order, region, angle_breakpoints=(), source_logarithm=False
):
    """Integrate a complete lower-current source chart around a probe.

    Return relative source labels, ordinary weights and coincident
    scalar Green-log corrections. The same ordinary rule applies to
    the scalar potential and its surface gradient.

    On a cap, rho=cos(angle) resolves the polar radius: longitude
    distances shrink with rho. Split the SOURCE domain at successive
    doublings of the probe radius and scale longitude on each panel.
    Subdividing only a long triangle's Duffy parameter does not remove
    its polar angular boundary layer. Restore the complete longitude
    period and its Jacobian after constructing each panel's rule.
    Neither the physical source nor the Green kernel is modified.

    Closed charts retain their footprint-adapted rule. A split at the
    footprint also serves observations in the other chart; an exact
    polar observation has no unique longitude and is not supported.
    """
    if region not in ("closed", "cap"):
        raise ValueError("Choose a closed or cap lower-current source chart.")
    if not 0 <= angle <= np.pi / 2 or (region == "cap" and angle == np.pi / 2):
        raise ValueError("The source split must lie in its chart, away from the cap pole.")
    edges = [0.0, np.pi / 2]
    if region == "cap":
        radius = 2 * np.cos(angle)
        while radius < 1:
            edges.append(np.arccos(radius))
            radius *= 2
        edges.sort()
    points, weights, corrections = [], [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        vertex = np.clip(angle, left, right)
        scale = np.cos(vertex) if region == "cap" else 1.0
        coincident = vertex == angle
        panel = endpoint_rule(
            vertex,
            longitude,
            order=order,
            normal_coordinate="cos" if region == "cap" else "sin",
            angle_bounds=(left, right),
            longitude_extent=np.pi * scale,
            angle_breakpoints=angle_breakpoints,
            logarithmic=coincident,
            relative=True,
            source_logarithm=source_logarithm,
        )
        offsets, w = panel[:2]
        offsets[:, 0] += vertex - angle
        offsets[:, 1] /= scale
        points.append(offsets)
        weights.append(w / scale)
        # Off-panel Green kernels are regular, even though their
        # quadrature uses the nearest panel endpoint as its vertex.
        corrections.append(panel[2] / scale if coincident else np.zeros_like(w))
    return np.concatenate(points), np.concatenate(weights), np.concatenate(corrections)


def upper_current_rule(angle, longitude, *, order, longitude_order=None):
    """Integrate complete upper caps without stretched triangles.

    The polar metric is da**2 + cos(a)**2 dv**2. Grade source panels
    by polar radius and distance across the grazing seam, and scale
    longitude to physical distance before the Duffy transformation.
    Every panel restores its full longitude period and Jacobian;
    sources and Green kernels are unchanged. Exact polar probes
    have no unique chart longitude.
    """
    if not 0 <= angle < np.pi / 2:
        raise ValueError("Use nonpolar upper-cap observation labels.")
    edges = [0.0, np.pi / 2]
    distance = 2 * angle
    while 0 < distance < np.pi / 2:
        edges.append(distance)
        distance *= 2
    radius = 2 * np.cos(angle)
    while radius < 1:
        edges.append(np.arccos(radius))
        radius *= 2
    edges = np.unique(edges)
    labels, weights = [], []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        vertex = np.clip(angle, left, right)
        scale = np.cos(vertex)
        q, w = endpoint_rule(
            vertex,
            longitude,
            order=order,
            longitude_order=longitude_order,
            angle_bounds=(left, right),
            normal_coordinate="angle",
            longitude_extent=np.pi * scale,
            relative=True,
        )
        q[:, 0] += vertex
        q[:, 1] = longitude + q[:, 1] / scale
        labels.append(q)
        weights.append(w / scale)
    return np.concatenate(labels), np.concatenate(weights)


def endpoint_current_field(
    geometry,
    point,
    *,
    angle,
    longitude,
    order,
    radial_degree,
    longitude_degree,
    cap_profile,
    closed_profile="polynomial",
):
    """Evaluate both endpoint-current contributions at one gap point.

    The split labels must identify the observation when it lies on the
    source sphere; supplying another split does not resolve its kernel.
    Trailing axes are (Cartesian,leg,source_per_leg).
    Preserve observation axes; do not silently balance legs.
    Geometry and quadrature resolutions are independent controls.
    """
    labels, weights = endpoint_rule(
        angle,
        longitude,
        order=order,
        normal_coordinate=("cos" if geometry["region"] == "cap" else "sin")
        if geometry["radius"] == INNER
        else "angle",
        source_logarithm=geometry["region"] == "closed" and closed_profile == "logarithmic",
    )
    positions, flux = endpoint_sources(
        geometry,
        labels[:, 0],
        labels[:, 1],
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile=cap_profile,
        closed_profile=closed_profile,
    )
    shape = np.shape(point)[:-1]
    points = np.asarray(point).reshape(-1, 3)
    result = np.empty((len(points), 3, 2, flux.shape[-1]))
    for start in range(0, len(points), 32):
        rows = slice(start, start + 32)
        kernel = radial_current_kernel(points[rows], positions.reshape(-1, 3), geometry["radius"])
        result[rows] = np.einsum(
            "bplc,plk,p->bclk",
            kernel.reshape(len(points[rows]), -1, 2, 3),
            flux,
            weights,
            optimize=True,
        )
    return result.reshape(*shape, 3, 2, flux.shape[-1])


def curl_free_sheet_potential(points, positions):
    """Scalar Green potential per outward FAC flux: K=grad_S(psi).

    psi=-log(1-n.m)/(4*pi), up to a constant gauge. Its gradient
    is curl_free_sheet_kernel, and -Delta_S psi is the source flux
    minus its spherical mean. Balanced currents cancel that mean.
    Use source-conforming quadrature at coincidence, not softening.
    """
    points, positions = np.atleast_2d(points), np.atleast_2d(positions)
    n = points / np.linalg.norm(points, axis=-1)[:, None]
    m = positions / np.linalg.norm(positions, axis=-1)[:, None]
    chord2 = np.sum((n[:, None] - m[None]) ** 2, axis=-1)
    return -np.log(chord2 / 2) / (4 * np.pi)


def curl_free_sheet_kernel(points, positions, *, radius=INNER, degree=None):
    """Spherical K per outward FAC flux, with div_S(K)=-j_r.

    The zero-mean inverse of the unit-sphere Laplacian has kernel
    log(1-n.n')/(4*pi). Thus K=-a*grad_Omega(Delta_Omega^-1 j_r).
    Use squared chord length for 2*(1-n.n'), without cancellation.
    The integral singularity needs a Duffy rule, not a shifted point.
    This is a surface Green function, not radial conducting field lines.
    Optional degree returns its finite SH partial sum for independent
    truncation checks; None evaluates the complete Green kernel.
    """
    points, positions = np.atleast_2d(points), np.atleast_2d(positions)
    n = points / np.linalg.norm(points, axis=-1)[:, None]
    m = positions / np.linalg.norm(positions, axis=-1)[:, None]
    difference = m[None] - n[:, None]
    tangent = difference - n[:, None] * np.sum(n[:, None] * difference, axis=-1)[..., None]
    if degree is not None:
        from numpy.polynomial.legendre import legder, legval

        ell = np.arange(1, degree + 1)
        derivative = legder(np.r_[0, (2 * ell + 1) / (ell * (ell + 1))])
        cosine = np.sum(n[:, None] * m[None], axis=-1)
        return tangent * (legval(cosine, derivative) / (4 * np.pi * radius))[..., None]
    return tangent / (2 * np.pi * radius * np.sum(difference**2, axis=-1)[..., None])


def endpoint_sheet_current(
    geometry,
    point,
    *,
    angle,
    longitude,
    order,
    radial_degree,
    longitude_degree,
    cap_profile,
    closed_profile="polynomial",
):
    """CF surface currents; trailing axes are (Cartesian,leg,mode).

    A closed tube's two legs share amplitudes and must be summed by
    the caller. Cap legs retain independent amplitudes. This is the
    same surface inverse used by the full lower-load assembly.
    Multiple observations may share the same source quadrature split;
    its geometry and flux are evaluated once for the whole batch.
    """
    if geometry["radius"] == OUTER:
        q, weights = upper_current_rule(angle, longitude, order=order)
    else:
        q, weights = endpoint_rule(
            angle,
            longitude,
            order=order,
            normal_coordinate="cos" if geometry["region"] == "cap" else "sin",
            source_logarithm=geometry["region"] == "closed" and closed_profile == "logarithmic",
        )
    positions, flux = endpoint_sources(
        geometry,
        q[:, 0],
        q[:, 1],
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile=cap_profile,
        closed_profile=closed_profile,
    )
    shape = np.shape(point)[:-1]
    points = np.asarray(point).reshape(-1, 3)
    result = np.empty((len(points), 3, 2, flux.shape[-1]))
    for start in range(0, len(points), 32):
        rows = slice(start, start + 32)
        kernel = curl_free_sheet_kernel(
            points[rows], positions.reshape(-1, 3), radius=geometry["radius"]
        ).reshape(len(points[rows]), -1, 2, 3)
        result[rows] = np.einsum("bplc,plk,p->bclk", kernel, flux, weights, optimize=True)
    return result.reshape(*shape, 3, 2, flux.shape[-1])


def sheet_potential_kernel(points, positions, *, inner_trace=False):
    """Potential magnetic field of n cross K_cf, per outward FAC flux.

    Rotate the curl-free surface-current Green function by n cross.
    Its magnetic field is potential above and below a, with continuous
    normal B and scalar-potential jump chi=-log(1-n.n')/(4*pi).
    This is the divergence-free SECS field with the opposite amplitude
    convention and mu0=1. At r=a return the GAP-side trace explicitly.

    Return (Bx,By,Bz,psi) at r>=a; with inner_trace=True the scalar
    entry is chi instead of psi. Scalar constants are gauge only.
    The series is summed analytically, not harmonically truncated::

        psi = sum_{l>=1} t**(l+1)*P_l(c)/(4*pi*(l+1)), t=a/r.

    Convolve this kernel with endpoint flux profiles to obtain
    potential modes carrying their physical footprint cusps. They
    have independent amplitudes unless an explicit physical interface
    equation supplies a transmission lifting into the FAC coordinates.
    """
    points, positions = np.atleast_2d(points), np.atleast_2d(positions)
    r = np.linalg.norm(points, axis=-1)[:, None]
    n, m = points / r, positions / np.linalg.norm(positions, axis=-1)[:, None]
    difference = m[None] - n[:, None]
    chord2 = np.sum(difference**2, axis=-1)
    c = 1 - chord2 / 2
    tangent = difference - n[:, None] * np.sum(n[:, None] * difference, axis=-1)[..., None]
    t = np.ones_like(r) if inner_trace else INNER / r
    root = np.sqrt((1 - t) ** 2 + t * chord2)
    radial = -(t**2) * (2 * c - t) / (r * root * (1 + root))
    tangential = t**2 / (r * root * (root + (1 - t) + t * chord2 / 2))
    B = (radial[..., None] * n[:, None] + tangential[..., None] * tangent) / (4 * np.pi)
    scalar = (-np.log(chord2 / 2) if inner_trace else np.log1p(2 * t / (1 - t + root)) - t) / (
        4 * np.pi
    )
    return np.concatenate((B, scalar[..., None]), axis=-1)


def main():
    """Refine IGRF endpoints separately from magnetic integrals."""
    import argparse
    import hashlib
    import json
    from pathlib import Path
    from time import perf_counter

    from kompe.math import backend_context
    from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
    from scripts.tools.check_igrf_volume_field import ray_volume_rule

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    start = perf_counter()
    report = dict(full_model_accepted=False, geometry=[], quadrature=[])
    with backend_context("numpy"):
        field = igrf_snapshot()
        probes = [
            (INNER, "closed", 0.55, 0.41, 0),
            (INNER, "cap", 0.45, 1.17, 1),
            (OUTER, "cap", 0.03, 2.13, 0),
            (OUTER, "cap", 0.6, 4.5, 1),
        ]
        positions = []
        for radius, region, angle, longitude, leg in probes:
            u, _ = endpoint_coordinates(region, angle)
            x, _, _ = apex_sphere_samples(field, [u], [longitude], radius)
            positions.append(x[leg, 0])
        positions = np.array(positions)
        report["probes"] = probes
        report["positions"] = positions.tolist()
        report["constant_alpha_exact_magnetic"] = field(positions)[1][..., 0].tolist()
        reference = field(positions)[1][..., 0]
        # The independently known current is B0. Evaluate its volume
        # Biot--Savart contribution, not a fitted magnetic derivative.
        volume = []
        for order in (24, 32):
            B = []
            for point in positions:
                y, w = ray_volume_rule(point, order=order, longitudes=2 * order)
                value = np.zeros(3)
                for first in range(0, len(y), 2048):
                    value += np.cross(
                        w[first : first + 2048], field(y[first : first + 2048])[0]
                    ).sum(axis=0)
                B.append(value)
            volume.append(np.array(B))
        report["constant_alpha_volume_fields"] = [b.tolist() for b in volume]
        report["volume_control_relative"] = (
            np.linalg.norm(volume[1] - volume[0], axis=1) / np.linalg.norm(reference, axis=1)
        ).tolist()
        for degree, count in ((12, 24), (20, 40), (28, 56)):
            geometries = [
                prepare_endpoint_geometry(field, r, region, degree=degree, longitudes=count)
                for r, region in ((INNER, "closed"), (INNER, "cap"), (OUTER, "cap"))
            ]
            position_errors, flux_errors = [], []
            for geometry in geometries:
                angles = np.array([0.013, 0.137, 0.511, 0.942, 1.5])
                v = np.array([0.11, 1.3, 2.7, 4.3, 5.1])
                u, du = endpoint_coordinates(geometry["region"], angles)
                x, B, area = apex_sphere_samples(field, u, v, geometry["radius"])
                alpha = source_profile(geometry["region"], u, v, 1, 1, cap_profile="grazing")
                expected_flux = ((x * B).sum(-1) * geometry["radius"] * area * du).T[
                    ..., None
                ] * alpha[:, None]
                computed, flux = endpoint_sources(
                    geometry, angles, v, radial_degree=1, longitude_degree=1, cap_profile="grazing"
                )
                position_errors.append(float(np.max(abs(computed - x.transpose(1, 0, 2)))))
                flux_errors.append(
                    float(np.linalg.norm(flux - expected_flux) / np.linalg.norm(expected_flux))
                )
            # Freeze geometry while refining only quadrature. Store
            # independent cap columns, not only their balanced sum.
            for order in (32,) if degree != 28 else (8, 16, 32, 48):
                bounded, grazing = [], []
                for point, (_, region, angle, longitude, _) in zip(positions, probes, strict=True):
                    fields, cap_fields = [], []
                    for geometry in geometries:
                        split = (
                            angle
                            if region == geometry["region"]
                            else (0 if region == "closed" else np.pi / 2)
                        )
                        fields.append(
                            endpoint_current_field(
                                geometry,
                                point,
                                angle=split,
                                longitude=longitude,
                                order=order,
                                radial_degree=0,
                                longitude_degree=0,
                                cap_profile="bounded",
                            ).sum(axis=1)[:, 0]
                        )
                        if geometry["region"] == "cap":
                            cap_fields.append(
                                endpoint_current_field(
                                    geometry,
                                    point,
                                    angle=split,
                                    longitude=longitude,
                                    order=order,
                                    radial_degree=1,
                                    longitude_degree=1,
                                    cap_profile="grazing",
                                )
                            )
                    bounded.append(np.sum(fields, axis=0))
                    grazing.append(cap_fields)
                bounded = np.array(bounded)
                entry = dict(
                    degree=degree,
                    longitudes=count,
                    order=order,
                    constant_alpha_endpoint_fields=bounded.tolist(),
                    constant_alpha_total_error_relative=(
                        np.linalg.norm(volume[-1] + bounded - reference, axis=1)
                        / np.linalg.norm(reference, axis=1)
                    ).tolist(),
                    grazing_cap_endpoint_fields=np.array(grazing).tolist(),
                )
                report["quadrature"].append(entry)
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in entry.items()
                            if k in ("degree", "order", "constant_alpha_total_error_relative")
                        }
                    ),
                    flush=True,
                )
            report["geometry"].append(
                dict(
                    degree=degree,
                    longitudes=count,
                    position_error_max=position_errors,
                    signed_flux_error_relative=flux_errors,
                )
            )
            print(json.dumps(report["geometry"][-1]), flush=True)
        basis, coefficients = igrf_coefficients()
        report["igrf_coefficients"] = np.asarray(coefficients).tolist()
        report["igrf_degrees"] = np.asarray(basis.n).tolist()
    report["elapsed_seconds"] = perf_counter() - start
    report["source_sha256"] = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in (
            "scripts/tools/check_igrf_boundary_field.py",
            "scripts/tools/check_igrf_volume_field.py",
            "scripts/tools/check_igrf_currents.py",
            "scripts/tools/check_igrf_loaded.py",
            "scripts/tools/check_igrf_mapping.py",
        )
    }
    report["remaining"] = (
        "Singular volume FAC reconstruction, complete IGRF energy, re-solved loaded trajectory and its boundary/interface/current/energy acceptance. Endpoint quadrature alone does not establish these."
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
