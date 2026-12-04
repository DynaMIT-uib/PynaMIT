"""Smooth current circuits on closed IGRF field lines.

Use apex radius u and periodic apex longitude v. A meridional return
with transport I(u,v) carries K dS = ±I X_u du dv at the ionosphere.
Its volume FAC transports ±∂I/∂u per du dv along the two legs. Both
come from the same scalar, not from an inversion or a ribbon voltage.
These validation fields have no upper return or separating-sheet
current. A periodic longitude return supplies the complementary
apex-integrated FAC pattern without changing the separating sheet.
"""

from functools import lru_cache, partial

import numpy as np
from numpy.polynomial.legendre import legder, legvander
from scipy.fft import dct
from scipy.interpolate import BSpline
from scipy.special import betainc, roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import _density


def apex_patch_profiles(apex, edges):
    """Evaluate unit FAC lobes and returns on adjacent closed tubes.

    Each column of the second array transports one unit of current from
    cell i into cell i+1. Its apex derivative is lobe[i] - lobe[i+1].
    Evaluate the falling part as a right-hand tail, not 1 minus a CDF.
    """
    u = np.asarray(apex)[..., None]
    width = np.diff(edges)
    t = (u - edges[:-1]) / width
    s = (edges[1:] - u) / width
    lobe = 2 * _density(t - s) / width
    left = np.where((t >= 0) & (s > 0), betainc(4, 4, np.clip(t, 0, 1)), 0)
    right = np.where((t >= 0) & (s > 0), betainc(4, 4, np.clip(s, 0, 1)), 0)
    return lobe, left[..., :-1] + right[..., 1:]


def apex_patch_longitudes(longitude, count):
    """Unit-integral flux per radian at equispaced apex meridians."""
    width = 2 * np.pi / count
    offset = np.asarray(longitude)[..., None] - width * np.arange(count)
    return _density(((offset + np.pi) % (2 * np.pi) - np.pi) / width) / width


def apex_patch_transport(apex, longitude, edges, count):
    """I and ∂I/∂u in apex-pair, then longitude order."""
    u, v = np.broadcast_arrays(apex, longitude)
    lobe, transport = apex_patch_profiles(u, edges)
    angular = apex_patch_longitudes(v, count)[..., None, :]
    return tuple(
        (factor[..., None] * angular).reshape(*u.shape, -1)
        for factor in (transport, lobe[..., :-1] - lobe[..., 1:])
    )


def apex_column_transport(apex, longitude, edges, count, cell):
    """Close adjacent longitude columns at one shared apex cell.

    There are count-1 independent FAC differences on the ring. The
    compact sheet return follows the positive arc to the next lobe.
    A different tree can change a divergence-free sheet circulation
    but does not change the charge-balanced volume current space.
    """
    u, v = np.broadcast_arrays(apex, longitude)
    U = apex_patch_profiles(u, edges)[0][..., cell : cell + 1]
    G = apex_patch_longitudes(v, count)
    dv = 2 * np.pi / count
    t = np.mod(v[..., None] - dv * (np.arange(count - 1) - 1), 2 * np.pi) / dv
    # The first CDF rises on [0,2], the second on [1,3].
    left = betainc(4, 4, np.clip(t / 2, 0, 1))
    right = betainc(4, 4, np.clip((t - 1) / 2, 0, 1))
    transport = np.where(t <= 2, left - right, betainc(4, 4, np.clip((3 - t) / 2, 0, 1)))
    return U * transport, U * (G[..., :-1] - G[..., 1:])


def meridional_transport(apex, longitude, degree, order):
    """Transport I and its apex derivative; final axis is (p, phase).

    Use t²(1−t)² P_p(2t−1) times 1, cos(v), sin(v), ... . Both the
    current and its first derivative vanish at the two ends of the
    closed region. The factor 16 gives the first envelope unit peak.
    """
    u, v = np.broadcast_arrays(apex, longitude)
    t = (u - INNER) / (OUTER - INNER)
    envelope = 16 * (t * (1 - t)) ** 2
    slope = 32 * t * (1 - t) * (1 - 2 * t)
    P = legvander(2 * t - 1, degree)
    derivative = legder(np.eye(degree + 1), axis=0)
    dP = P[..., : len(derivative)] @ derivative
    value = envelope[..., None] * P
    du = (slope[..., None] * P + 2 * envelope[..., None] * dP) / (OUTER - INNER)
    return _meridional_phases(value, du, v, order)


def _meridional_phases(value, du, v, order):
    """Give every apex transport its mean, cosine and sine phases."""
    phase = np.ones((*v.shape, 2 * order + 1))
    mv = v[..., None] * np.arange(1, order + 1)
    phase[..., 1::2], phase[..., 2::2] = np.cos(mv), np.sin(mv)
    shape = (*v.shape, value.shape[-1] * (2 * order + 1))
    return tuple((a[..., :, None] * phase[..., None, :]).reshape(shape) for a in (value, du))


def _longitude_density(apex):
    t = (apex - INNER) / (OUTER - INNER)
    return 30 * (t * (1 - t)) ** 2 / (OUTER - INNER)


def apex_cell_edges(cells, *, subdivisions=1):
    """Apex radii from a count or knots, optionally subdivided."""
    if isinstance(cells, (int, np.integer)):
        cells = np.linspace(INNER, OUTER, cells + 1)
    edges = np.asarray(cells, dtype=float)
    if subdivisions == 1:
        return edges
    if subdivisions < 1:
        raise ValueError("Use at least one subdivision per apex cell.")
    interior = np.linspace(edges[:-1], edges[1:], subdivisions, endpoint=False)
    return np.r_[interior.T.ravel(), edges[-1]]


@lru_cache(maxsize=12)
def _apex_cubics(edges):
    """Unit-integral interior densities and their two end primitives."""
    u = np.asarray(edges)
    if len(u) < 5 or u[0] != INNER or u[-1] != OUTER or not np.all(np.diff(u) > 0):
        raise ValueError("Use at least four increasing apex cells from the inner to outer radius.")
    knots = np.pad(u, 3, mode="edge")
    norm = 4 / (knots[4:] - knots[:-4])
    coeff = norm[:, None] * np.eye(len(norm))[:, 3:-3]
    density = BSpline(knots, coeff, 3)
    # The right primitive is the integral from u to OUTER. Reflect
    # knots *and* coefficients; nonuniform cubics need not be even.
    reverse = BSpline(OUTER - knots[::-1], coeff[::-1], 3)
    return density, density.antiderivative(), reverse.antiderivative()


def apex_prolongation(coarse, fine):
    """Exact knot insertion for both the FAC and its return sheet."""
    old, new = (apex_cell_edges(c) for c in (coarse, fine))
    if not np.all(np.isin(old, new)):
        raise ValueError("The fine apex grid must contain the coarse knots.")
    spline = _apex_cubics(tuple(old))[0]
    target = _apex_cubics(tuple(new))[0]
    for u in np.setdiff1d(new, old):
        spline = spline.insert_knot(u)
    # Each density integrates to one, so these weights also preserve
    # the subtraction of w and the primitive's endpoint conditions.
    return spline.c[3:-3] / target.c[3:-3].diagonal()[:, None]


def spline_meridional_transport(apex, longitude, radial_cells, order):
    """Evaluate the closed transport I^u and its FAC per du dv.

    Each unit-integral interior cubic U_i supplies the redistribution
    U_i - w at every Fourier phase, including the longitude mean. Its
    primitive is the sheet transport and vanishes at both apex limits.
    The separate longitude_transport supplies w for nonzero orders.
    """
    if order < 0:
        raise ValueError("Use a nonnegative longitude order.")
    density, left, right = _apex_cubics(tuple(apex_cell_edges(radial_cells)))
    u, v = np.broadcast_arrays(apex, longitude)
    t = (u - INNER) / (OUTER - INNER)
    # U_i and w both integrate to one. Integrate from the nearer
    # boundary so their small difference is not computed as 1 - 1.
    upper = u > (INNER + OUTER) / 2
    sign = np.where(upper, -1, 1)[..., None]
    distance = np.where(upper, (OUTER - u) / (OUTER - INNER), t)
    integrated_w = distance**3 * (10 - 15 * distance + 6 * distance**2)
    primitive = np.where(upper[..., None], right(OUTER - u), left(u))
    value = sign * (primitive - integrated_w[..., None])
    du = density(u) - _longitude_density(u)[..., None]
    return _meridional_phases(value, du, v, order)


def longitude_transport(apex, longitude, order):
    """Longitude return and its FAC measure per unit apex and longitude.

    A meridional return vanishing at both apex limits has zero
    apex-integrated FAC at each longitude. Supply its periodic
    complement with *one* normalized radial density w per phase:
    I = w(u) G(v), dI/dv = w(u) g(v), integral w du = 1.
    Columns are g = cos(v), sin(v), ..., with G the periodic primitive.
    No constant mode: it cannot be a derivative of a periodic return.
    """
    if order < 1:
        raise ValueError("A periodic return needs at least one nonzero longitude order.")
    u, v = np.broadcast_arrays(apex, longitude)
    w = _longitude_density(u)
    m = np.arange(1, order + 1)
    c, s = np.cos(v[..., None] * m), np.sin(v[..., None] * m)
    shape = (*u.shape, 2 * order)
    arc = np.stack((s / m, -c / m), axis=-1).reshape(shape)
    fac = np.stack((c, s), axis=-1).reshape(shape)
    return w[..., None] * arc, w[..., None] * fac


def local_return_factors(apex, longitude, radial_cells, longitude_cells):
    """Cubic return functions on a fixed quadrant of closed field lines.

    Return U(u), V(v), dV/dv. Columns are cardinal cubic splines whose
    entire supports fit between the two apex limits or within 0..pi/2
    in periodic apex longitude. A tensor product carries I^v = U V
    and FAC per du dv = U V'. These are additional test currents, not
    a physical boundary at the edges of the quadrant. Dyadic refinement
    contains the preceding trial space exactly.
    """
    if radial_cells < 4 or longitude_cells < 16 or longitude_cells % 4:
        raise ValueError("Use at least four apex cells and four complete longitude quadrants.")
    u = (np.asarray(apex) - INNER) * radial_cells / (OUTER - INNER)
    dv = 2 * np.pi / longitude_cells
    v = np.mod(longitude, 2 * np.pi) / dv
    spline = BSpline.basis_element(np.arange(-2, 3))

    def values(coordinate, cells, derivative=0):
        t = coordinate[..., None] - np.arange(2, cells - 1)
        inside = abs(t) < 2
        result = np.zeros_like(t, dtype=float)
        result[inside] = spline(t[inside], nu=derivative)
        return result

    return (
        values(u, radial_cells),
        values(v, longitude_cells // 4),
        values(v, longitude_cells // 4, 1) / dv,
    )


def local_longitude_transport(apex, longitude, radial_cells, longitude_cells):
    """Sheet return and its conserved FAC measure on the fixed patch."""
    u, v = np.broadcast_arrays(apex, longitude)
    U, V, dV = local_return_factors(u, v, radial_cells, longitude_cells)
    return tuple(
        (U[..., :, None] * factor[..., None, :]).reshape(*u.shape, -1) for factor in (V, dV)
    )


def _return_tangent(angle, jacobian, direction):
    # The quadrature is in apex angle, not in apex radius u.
    if direction == "apex":
        return jacobian[:, 0]
    if direction == "longitude":
        du_da = (OUTER - INNER) * np.sin(2 * angle)
        return du_da[:, None] * jacobian[:, 1]
    raise ValueError("A closed return runs along apex or longitude.")


def closed_return_current(table, transport, *, direction):
    """Cartesian sheet current K from the oriented lower return."""
    at = table["region"] == 0
    angle, v = table["labels"][at, :2].T
    u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
    value, _ = transport(u, v)
    current = np.zeros((len(table["points"]), 3, value.shape[-1]))
    jac = table["surface_jacobian"][at]
    area = np.linalg.norm(np.cross(jac[:, 0], jac[:, 1]), axis=1)
    sign = 2 * table["leg"][at] - 1
    tangent = _return_tangent(angle, jac, direction)
    current[at] = tangent[..., None] * ((sign / area)[:, None] * value)[:, None, :]
    return current


def meridional_return_current(table, degree, order):
    """Cartesian surface current K on either lower footprint.

    X_angle and X_v are physical tangents. In I X_u du the Jacobian
    from u to angle cancels; no inverse grazing-field factor appears.
    """
    transport = partial(meridional_transport, degree=degree, order=order)
    return closed_return_current(table, transport, direction="apex")


def meridional_return_curl_load(form, degree, order):
    """Pair the lower return K with n × grad(test) on the sphere.

    This is the Poisson right-hand side for the return's streamfunction.
    On each oriented chart K = ±I X_q/J. Hence K·(n × grad f) is
    ∓orientation I grad(v)·grad(f). The nonorthogonal metric matters:
    in general both the q and v derivatives of the test contribute.
    """
    m = (form.width - 1) // 2
    if order > m:
        raise ValueError("The surface trial must include the current's longitude orders.")
    modes = np.arange(1, order + 1)
    phase = form.V[:, np.r_[0, np.column_stack((modes, m + modes)).ravel()]]
    loads = np.zeros((*form.shape, degree + 1, phase.shape[1]))
    for leg in (0, 1):
        take = np.flatnonzero(form.patch == form.charts.index(("closed", leg)))
        q = form.q[take]
        apex = INNER * OUTER / (OUTER - (OUTER - INNER) * q**2)
        profiles, _ = meridional_transport(apex, 0, degree, 0)
        dq, dv = np.moveaxis(form.dual[take], 2, 0)
        orientation = np.sign(np.sum(form.normal[take] * np.cross(dq, dv), axis=-1))
        weight = (1 - 2 * leg) * orientation * form.weights[take]
        for dual, spline, fourier in ((dq, form.Bq, form.V), (dv, form.B, form.Vv)):
            metric = np.sum(dv * dual, axis=-1)
            # Sum longitude before expanding the current patterns.
            rings = np.einsum("qv,vm,vj->qmj", weight * metric, fourier, phase, optimize=True)
            for p, profile in enumerate(profiles.T):
                work = spline[take].T @ (profile[:, None, None] * rings).reshape(len(q), -1)
                loads[:, :, p] += work.reshape(*form.shape, -1)
    return loads.reshape(*form.shape, -1)


def meridional_patch_current(apex_bounds, longitude_bounds, leg, degree, order):
    """Outward radial FAC per pattern through an ionospheric patch.

    Integrating I_u over the apex interval gives the difference of its
    endpoint transports. Longitude is periodic, in radians. The current
    is identically zero outside the closed region, including on the
    separator. Chart orientation is applied by the contour observer.
    """
    u = np.clip(apex_bounds, INNER, OUTER)
    centre = np.mean(longitude_bounds)
    width = longitude_bounds[1] - longitude_bounds[0]
    transport, _ = meridional_transport(u, centre, degree, order)
    m = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    # Exact longitude average of each Fourier mode about the midpoint.
    integral = width * np.sinc(m * width / (2 * np.pi))
    jump = (transport[1] - transport[0]).reshape(degree + 1, len(m))
    return (1 - 2 * leg) * (jump * integral).ravel()


def longitude_patch_current(apex_bounds, longitude_bounds, leg, order):
    """Outward FAC through a patch from the periodic closed returns.

    The source measure is w(u) G'(v) du dv. Integrate in the
    field-line labels, including only the closed part of the patch.
    The primitive of 30 t²(1-t)² is 10 t³ - 15 t⁴ + 6 t⁵.
    """
    u = np.clip(apex_bounds, INNER, OUTER)
    t = (u - INNER) / (OUTER - INNER)
    amount = np.diff(t**3 * (10 - 15 * t + 6 * t**2))[0]
    m = np.arange(1, order + 1)
    phase = np.asarray(longitude_bounds)[:, None] * m
    primitive = np.stack((np.sin(phase) / m, -np.cos(phase) / m), axis=-1)
    return (1 - 2 * leg) * amount * (primitive[1] - primitive[0]).ravel()


def local_return_patch_current(apex_bounds, longitude_bounds, leg, radial_cells, longitude_cells):
    """Exact enclosed FAC of the compact returns on a label patch."""
    du = (OUTER - INNER) / radial_cells
    centres = np.arange(2, radial_cells - 1)
    u = (np.asarray(apex_bounds)[:, None] - INNER) / du - centres
    primitive = BSpline.basis_element(np.arange(-2, 3)).antiderivative()
    amount = du * np.diff(primitive(np.clip(u, -2, 2)), axis=0)[0]
    _, V, _ = local_return_factors(0, np.asarray(longitude_bounds), radial_cells, longitude_cells)
    return (1 - 2 * leg) * np.outer(amount, V[1] - V[0]).ravel()


def meridional_shell_load(form, radius, degree, order, *, quadrature_order):
    """Pair jr dS with the shell Poisson test functions on both legs.

    In apex coordinates the source measure is ±I_u du dv. Use the
    shell form's actual closed-chart spline coordinate q and project
    the Fourier factors exactly. No magnetic kernel, fitted field or
    inverse grazing Jacobian enters this current-source calculation.
    """

    def density(apex):
        return meridional_transport(apex, 0, degree, 0)[1]

    return _closed_shell_load(form, radius, density, order, True, quadrature_order)


def spline_meridional_shell_load(form, radius, radial_cells, order, *, quadrature_order):
    """Load the two shell legs with the same FAC as the lower return."""

    def density(u):
        return spline_meridional_transport(u, 0, radial_cells, 0)[1]

    knots = apex_cell_edges(radial_cells)
    return _closed_shell_load(form, radius, density, order, True, quadrature_order, knots)


def longitude_shell_load(form, radius, order, *, quadrature_order):
    """Pair the periodic FAC phases with a scalar on both shell legs.

    A longitude derivative has no mean mode. Each sine/cosine has the
    same normalized apex density as the FAC used by the lower returns.
    """
    if order < 1:
        raise ValueError("A periodic return needs at least one nonzero longitude order.")
    return _closed_shell_load(
        form, radius, lambda u: _longitude_density(u)[:, None], order, False, quadrature_order
    )


def _closed_shell_load(form, radius, density, order, mean_mode, quadrature_order, apex_edges=()):
    nodes, width = form.shape
    m = (width - 1) // 2
    if order > m:
        raise ValueError("The shell trial must include the current's longitude orders.")
    modes = np.arange(1, order + 1)
    phases = np.column_stack((modes, m + modes)).ravel()
    if mean_mode:
        phases = np.r_[0, phases]
    angular = np.zeros((width, len(phases)))
    angular[phases, np.arange(len(phases))] = np.where(phases == 0, 2 * np.pi, np.pi)
    radial = _meridian_source_integrals(form, radius, density, quadrature_order, apex_edges)
    return (radial[:, None, :, None] * angular[None, :, None, :]).reshape(nodes, width, -1)


def local_longitude_shell_load(form, radius, radial_cells, longitude_cells, *, quadrature_order):
    """Pair the local FAC with every joined-shell test function.

    Integration by parts gives the Fourier moments of V'. The Fourier
    transform of a cardinal cubic is a fourth power of sinc. Neither
    harmonic projection nor clipping changes the actual source.
    """

    def density(u):
        return local_return_factors(u, 0, radial_cells, longitude_cells)[0]

    h = 2 * np.pi / longitude_cells
    m = np.arange(1, (form.shape[1] - 1) // 2 + 1)[:, None]
    centres = h * np.arange(2, longitude_cells // 4 - 1)
    weight = m * h * np.sinc(m * h / (2 * np.pi)) ** 4
    angular = np.vstack(
        (np.zeros(len(centres)), weight * np.sin(m * centres), -weight * np.cos(m * centres))
    )
    edges = np.linspace(INNER, OUTER, radial_cells + 1)
    radial = _meridian_source_integrals(form, radius, density, quadrature_order, edges)
    return (radial[:, None, :, None] * angular[None, :, None, :]).reshape(*form.shape, -1)


def _meridian_source_integrals(form, radius, density, quadrature_order, apex_edges=()):
    """Integrate the source on both legs through the turning lines."""
    edges = np.asarray(apex_edges)
    edges = edges[(edges > radius) & (edges < OUTER)]
    split = np.sqrt(OUTER * (edges - radius) / (edges * (OUTER - radius)))
    x, w = roots_legendre(quadrature_order)
    for leg, sign in enumerate((1, -1)):
        k = form.charts.index(("closed", leg))
        spline = form.bases[k]
        knots = np.unique(np.r_[spline.t, split])
        dq = np.diff(knots)
        q = ((knots[1:] + knots[:-1])[:, None] + dq[:, None] * x).ravel() / 2
        denominator = OUTER - (OUTER - radius) * q**2
        u = radius * OUTER / denominator
        du = 2 * radius * OUTER * (OUTER - radius) * q / denominator**2
        weights = du * (dq[:, None] * w).ravel() / 2
        source = spline(q).T @ (weights[:, None] * density(u))
        if leg == 0:
            load = np.zeros((form.shape[0], source.shape[1]))
        i = np.arange(form.local_count)
        indices = k * (len(i) - 1) + (i[::-1] if k < len(form.charts) // 2 else i)
        load[indices] += sign * source
    return load


def meridional_shell_flux(
    geometry, radius, magnetic, degree, order, *, meridian_order, longitudes
):
    """Magnetic ribbon flux per radial interval for the same circuits.

    Integrate b·(X_r × X_u) I du dv with opposite leg signs. For
    u = r + (R-r) sin²(beta), X = X(angle, v, fraction), the oriented
    area becomes −(X_fraction × X_angle) d(beta) / (2(u-a)).
    Since I has a double zero at u=a this is regular. Magnetic fields
    are supplied in Cartesian components with shape (point,3,field).
    No test magnetic field, current derivative or self energy enters.
    """
    z, w = roots_legendre(meridian_order)
    beta = (z + 1) * np.pi / 4
    longitude = 2 * np.pi * np.arange(longitudes) / longitudes
    b, v = (a.ravel() for a in np.broadcast_arrays(beta[:, None], longitude[None, :]))
    weight = np.repeat(w * np.pi / 4 * (2 * np.pi / longitudes), longitudes)
    d = np.sqrt(OUTER - radius)
    u = radius + (d * np.sin(b)) ** 2
    angle = np.arctan2(np.sqrt(u - INNER), d * np.cos(b))
    fraction = d * np.sin(b) / np.sqrt(u - INNER)
    x, jac = tube_jacobian(geometry["closed"], np.column_stack((angle, v, fraction)))
    transport, _ = meridional_transport(u, v, degree, order)
    weighted = transport * (weight / (2 * (u - INNER)))[:, None]
    flux = []
    for leg in (0, 1):
        area = np.cross(jac[:, 2, leg], jac[:, 0, leg])
        normal_flux = np.einsum("pc,pcf->pf", area, magnetic(x[:, leg]))
        flux.append(weighted.T @ normal_flux)
    return flux[1] - flux[0]


def meridional_current_sources(
    geometry, basis, degree, order, *, radial_order, meridian_order, longitudes
):
    """Magnetic sources of the apex-directed return polynomials."""
    return closed_current_sources(
        geometry,
        basis,
        partial(meridional_transport, degree=degree, order=order),
        direction="apex",
        radial_order=radial_order,
        meridian_order=meridian_order,
        longitudes=longitudes,
    )


def closed_current_sources(
    geometry, basis, transport, *, direction, radial_order, meridian_order, longitudes
):
    """Magnetic scalar traces and radial/DF shell-current coefficients.

    On a shell r use u = r + (R-r) sin²(beta). The Jacobian cancels
    the turning-line singularity analytically. Transport gives the
    lower return and its directional derivative (volume FAC). Integrate
    that FAC along the actual IGRF legs. The upper load current
    and upper magnetic scalar trace of this particular field vanish;
    its upper radial magnetic field need not.
    """
    mu, w = roots_legendre(meridian_order)
    beta = (mu + 1) * np.pi / 4
    v = np.arange(longitudes) * (2 * np.pi / longitudes)
    weight = np.repeat(w * np.pi / 4 * (2 * np.pi / longitudes), longitudes)
    b, v = (a.ravel() for a in np.broadcast_arrays(beta[:, None], v[None, :]))
    trace = closed_return_trace(geometry, basis, transport, direction, b, v, weight)
    z = (
        np.sqrt(OUTER - INNER)
        * (1 + np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order))
        / 2
    )
    samples = np.empty((radial_order, *trace.shape))
    for k, d in enumerate(z):
        samples[k] = closed_shell_source_moments(geometry, basis, transport, d, b, v, weight)
    coefficients = dct(samples, type=2, axis=0, overwrite_x=True) / radial_order
    coefficients[0] /= 2
    return trace, coefficients


def closed_return_trace(geometry, basis, transport, direction, beta, longitude, weight):
    """Magnetic scalar jumps from the actual lower sheet current."""
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    apex = INNER + (OUTER - INNER) * np.sin(beta) ** 2
    value, _ = transport(apex, longitude)
    labels = np.column_stack((beta, longitude, np.ones_like(beta)))
    x, jac = tube_jacobian(geometry["closed"], labels)
    trace = np.zeros((2, len(ell), value.shape[-1]))
    for leg, sign in enumerate((-1, 1)):
        tangent = _return_tangent(beta, jac[:, :2, leg], direction)
        current = (sign * weight)[:, None, None] * tangent[..., None] * value[:, None, :]
        df = source_pairings(x[:, leg], basis, current, vector=True, method="ducc")[1]
        trace[0] += df / (INNER * ell * (ell + 1) * norm)[:, None]
    return trace


def closed_shell_source_moments(
    geometry, basis, transport, d, beta, longitude, weight, *, components=("radial", "df")
):
    """Pair the transported FAC with shell harmonics at r = R − d².

    Return jr and d times the DF coefficient of the tangential current.
    The latter generates the poloidal magnetic field; only the native
    shell Poisson solve needs jr. Weight integrates d(beta) dv.
    """
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    r = OUTER - d**2
    sb, cb = np.sin(beta), np.cos(beta)
    apex = r + (d * sb) ** 2
    angle = np.arctan2(np.sqrt(apex - INNER), d * cb)
    fraction = d * sb / np.sqrt(apex - INNER)
    x, jac = tube_jacobian(geometry["closed"], np.column_stack((angle, longitude, fraction)))
    _, density = transport(apex, longitude)
    du = 2 * d**2 * sb * cb * weight
    # (du/dbeta) / (dr/dfraction) at fixed apex, also at a turn.
    along = -d * cb * weight / np.sqrt(apex - INNER)
    shape = (len(ell), density.shape[-1])
    jr = np.zeros(shape) if "radial" in components else None
    jdf = np.zeros(shape) if "df" in components else None
    for leg, sign in enumerate((1, -1)):
        if jr is not None:
            jr += source_pairings(x[:, leg], basis, (sign * du)[:, None] * density, method="ducc")
        if jdf is not None:
            tangent = (sign * along)[:, None] * jac[:, 2, leg]
            # Each harmonic transform is independent. Reuse the same
            # traced leg without forming a Cartesian cube for hundreds
            # of currents at once.
            for j in range(0, density.shape[1], 32):
                fields = slice(j, j + 32)
                line = tangent[..., None] * density[:, None, fields]
                jdf[:, fields] += source_pairings(
                    x[:, leg], basis, line, vector=True, method="ducc"
                )[1]
    if jr is not None:
        jr /= (r**2 * norm)[:, None]
    if jdf is not None:
        jdf *= (d / (r**2 * ell * (ell + 1) * norm))[:, None]
    return jr, jdf
