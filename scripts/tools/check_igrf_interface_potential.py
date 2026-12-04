"""Interface-aligned scalar potentials and their magnetic continuation.

The scalar trace is continuous with a shared first transverse derivative
at the grazing curve. Current/lifting fields supply the required jump;
these independent potentials add no such jump or volume FAC. An upper
trace's regular whole-ball continuation adds no lower sheet current.
A lower scalar jump instead supplies K=n cross grad(chi), a
divergence-free lower sheet current, and its magnetic continuation.
Harmonic cutoffs below are integration/evaluation controls, not extra
physical degrees of freedom. This module is a CPU validation tool.
"""

import numpy as np
from kompe.math import LinearMap
from numpy.polynomial.legendre import legder, legval, legvander
from scipy.interpolate import BSpline
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays


def lower_boundary_potential_field(points, basis):
    """Lower free potential with zero scalar trace at the upper sphere.

    The coordinate is the decaying field's inner radial harmonic, as
    in the existing lower modes. A regular whole-ball potential cancels
    its upper scalar trace. It adds no lower sheet current. The complete
    gap field, not a displaced boundary value, is returned.
    """
    r, n, Y, G = spherical_arrays(points, basis)
    ell = np.asarray(basis.n)
    decaying = (INNER / r[:, None]) ** (ell + 2)
    regular = (INNER / OUTER) ** (ell + 2) * (r[:, None] / OUTER) ** (ell - 1)
    return (
        n[..., None] * ((decaying + ell / (ell + 1) * regular) * Y)[:, None]
        + G * ((regular - decaying) / (ell + 1))[:, None]
    )


def spherical_sheet_normal_field(point, positions, gradient, observation_gradient, weights):
    """Integrate the normal field of K=n cross grad(chi), with mu0=1.

    Positions and the observation lie on the same sphere; weights are
    physical areas. Gradients have axes (source,Cartesian,...), with
    the matching (Cartesian,...) observation gradient. The normal field
    is continuous across the sheet. This evaluates its decaying/regular
    free-space field, not any correction imposed at another boundary.

    Subtract the exactly integrable l=1 potential a*g0.dot(n). Its
    gradient equals g0 at the observation, where its normal field is
    zero. For a locally C2 potential this reduces the kernel to O(1/d),
    suitable for source-conforming Duffy quadrature. No displaced point,
    smoothing radius or spherical-harmonic truncation is introduced.
    Other interfaces still need their own quadrature subdivision.
    """
    radius = np.linalg.norm(point)
    difference = (point - positions) / radius
    chord2 = np.sum(difference**2, axis=-1)
    # n.dot[(m cross G) cross (a*n-a*m)] = -a*n.dot(G).
    # Use tangency at the source to avoid cancellation of normal parts.
    # n.dot(G-G_ref) = (n-m).dot(G-(n.dot(m))*g0).
    remainder = (
        gradient
        - observation_gradient
        + chord2.reshape((-1,) + (1,) * np.ndim(observation_gradient)) * observation_gradient / 2
    )
    return -np.einsum(
        "pc,pc...,p->...", difference, remainder, weights / chord2**1.5, optimize=True
    ) / (4 * np.pi * radius**2)


def sheet_potential_energy(points, weights, gradient, *, batch_size=256):
    """Free-space magnetic energy of scalar jumps on one sphere.

    With mu0=1, K=n cross grad_S(chi), and V the Laplace single layer,
    integral_all_space Bi dot Bj = integral_surface Ki dot V(Kj).
    This includes the regular lower ball and the decaying exterior,
    NOT a finite upper sphere. Its reflected potential must be added
    separately. Gradient axes are (point, Cartesian, potential).

    Evaluate V by subtracting its density at the observation:
    V f(x) = a f(x) + integral (f(y)-f(x))/(4*pi*|x-y|) dS_y.
    The known identity V(1)=a supplies the diagonal, not a displaced
    source, softening length, energy penalty or harmonic cutoff.
    The remainder's diagonal value is zero in this product rule.
    Quadrature convergence is still required, especially for fine
    regional shapes. Symmetric weights preserve reciprocity; positivity
    of an underresolved quadrature is NOT assumed or repaired.
    """
    radius = np.linalg.norm(points[0])
    current = np.cross(points[:, :, None] / radius, gradient, axis=1)
    weighted = weights[:, None, None] * current
    energy = np.zeros((gradient.shape[-1], gradient.shape[-1]))
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        distance = np.linalg.norm(points[start:stop, None] - points[None], axis=-1)
        distance[np.arange(stop - start), np.arange(start, stop)] = np.inf
        kernel = 1 / (4 * np.pi * distance)
        potential = (kernel @ weighted.reshape(len(points), -1)).reshape(stop - start, 3, -1)
        potential += (radius - kernel @ weights)[:, None, None] * current[start:stop]
        energy += weighted[start:stop].reshape(-1, energy.shape[0]).T @ potential.reshape(
            -1, energy.shape[0]
        )
    return energy


def scalar_jump_energy_density(point, value, positions, values, weights):
    """Source integral of the scalar-jump energy at one observation.

    Integrate this matrix over observation area to obtain the free-space
    magnetic Gram form, including all cross terms. This is a nonlocal
    surface integral density, not local magnetic energy at the point.
    Source weights are physical areas on the same sphere. Scalar axes
    are (point, field).
    A source-conforming rule must resolve the integrable 1/d singularity
    at the observation; no diagonal omission or regularization is made.
    For positive weights the form is positive, but still needs a
    quadrature convergence check. A constant scalar gauge cancels.
    """
    radius = np.linalg.norm(point)
    chord = np.linalg.norm(positions - point, axis=-1) / radius
    kernel = weights * (1 / chord**3 + 1 / (4 * chord)) / (8 * np.pi * radius**3)
    difference = (values - value) * np.sqrt(kernel)[:, None]
    return difference.T @ difference


def scalar_jump_normal_field(point, value, gradient, positions, values, weights):
    """Evaluate normal B using only scalar source values.

    For K=n cross grad(chi), mu0=1, the continuous normal trace has
    harmonic multiplier -l*(l+1)/(a*(2*l+1)). The scalar Green form is
      Br = 1/(4*pi*a^3) PV integral (chi(y)-chi(x))
                              * (d^-3 + d^-1/4) dS_y,
    where d=|x-y|/a. Subtract g(x).(y-x) before integration. It is an
    l=1 potential whose value and normal field vanish at x, so its
    subtraction changes no physical field. The remaining O(1/d)
    kernel needs source-conforming quadrature, not diagonal omission.

    Values retain (point,field) axes; the tangential gradient at the
    observation has (Cartesian,field) axes.
    Values may instead be a LinearMap with the same shape. Its adjoint
    integrates source columns without expanding all point values.
    A tuple of column blocks can combine both representations. Keep
    dense Taylor subtraction for strongly cancelling potential bases,
    while integrating wide source interpolants by their adjoint.
    This is the free-space sheet field, without an upper reflection.
    Its Gram form is -integral chi_i*Br_j dS. Applying the normal
    operator to all columns before that final product avoids a dense
    field-by-field Gram product at every source quadrature point.
    """
    radius = np.linalg.norm(point)
    offset = positions - point
    chord = np.linalg.norm(offset, axis=-1) / radius
    if np.any(chord == 0):
        raise FloatingPointError(
            "Coincident source in the scalar normal-field quadrature; "
            "use resolved source offsets, not a softened kernel."
        )
    kernel = weights * (1 / chord**3 + 1 / (4 * chord)) / (4 * np.pi * radius**3)
    blocks = values if isinstance(values, tuple) else (values,)
    normal, start = [], 0
    for block in blocks:
        end = start + block.shape[1]
        if isinstance(block, LinearMap):
            normal.append(
                block.rmatvec(kernel)
                - kernel.sum() * value[start:end]
                - (kernel @ offset) @ gradient[:, start:end]
            )
        else:
            remainder = block - value[start:end] - offset @ gradient[:, start:end]
            normal.append(kernel @ remainder)
        start = end
    return np.concatenate(normal)


def scalar_jump_field(point, positions, values, weights, *, reference_point, value, gradient):
    """Free-space B of a scalar jump, away from its spherical sheet.

    With b=grad(psi), psi(x)=integral chi(y)*dG(x,y)/dn_y dS_y.
    Differentiate this double layer analytically. Values have axes
    (source,field); the returned field has axes (Cartesian,field).
    This includes no upper reflection or particular-current field.

    Subtract value + gradient.(y-reference_point), then restore its
    exactly known l=1 field. The constant has zero magnetic field.
    Unlike a cutoff expansion, this evaluates the complete scalar.
    A near-boundary rule must resolve the source patch under x; the
    subtraction does not regularize or displace the sheet.
    """
    radius = np.linalg.norm(reference_point)
    r = np.linalg.norm(point)
    delta = point - positions
    distance = np.linalg.norm(delta, axis=1)
    normal = positions / radius
    kernel = (
        normal / distance[:, None] ** 3
        - 3 * delta * (np.einsum("pc,pc->p", normal, delta) / distance**5)[:, None]
    )
    remainder = values - value - (positions - reference_point) @ gradient
    field = (kernel * (weights / (4 * np.pi))[:, None]).T @ remainder
    if r > radius:
        n = point / r
        field += (radius / r) ** 3 / 3 * (gradient - 3 * n[:, None] * (n @ gradient))
    elif r < radius:
        field -= 2 * gradient / 3
    else:
        raise ValueError("Use the normal-trace integral on the sheet itself.")
    return field


def scalar_jump_energy(points, weights, values, *, gradient=None, batch_size=32):
    """Positive scalar-difference form of the same free-space energy.

    On the unit sphere, d=|n-m| and delta=chi(n)-chi(m):
      H = a/(8*pi) integral integral delta_i delta_j (d^-3+d^-1/4).
    Its spherical-harmonic multiplier is a*l*(l+1)/(2*l+1).
    Weights here are physical surface areas. A constant gauge cancels
    before integration, and the integrand is only weakly singular for
    differentiable chi. No magnetic evaluation cutoff is involved.

    Without gradient subtraction the coincident pair is omitted and
    positivity follows from the bilinear form. This low-order product
    rule still needs refinement in BOTH surface directions.

    If gradients are supplied, subtract the squared tangent Taylor
    difference at each observation and integrate it analytically. Its
    exact contribution is a/5 * integral grad(chi_i).grad(chi_j) dS.
    Symmetry cancels the odd local term, leaving an O(d) remainder.
    This is singular quadrature, not added model energy. As with the
    gradient form, underresolved subtraction need not stay positive.

    Assemble the graph-Laplacian action before the field Gram product.
    This is the same pair-difference rule, but costs O(points²*fields)
    instead of O(points²*fields²). Remove the scalar gauge before these
    products; do not subtract two large gauge-dependent Gram matrices.
    """
    radius = np.linalg.norm(points[0])
    values = values - values[:1]
    values -= (weights @ values / weights.sum())[None]
    energy = np.zeros((values.shape[-1], values.shape[-1]))
    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        offset = points[None] - points[start:stop, None]
        chord = np.linalg.norm(offset, axis=-1) / radius
        chord[np.arange(stop - start), np.arange(start, stop)] = np.inf
        kernel = (1 / chord**3 + 1 / (4 * chord)) / (8 * np.pi * radius**3)
        kernel *= weights[start:stop, None] * weights[None]
        action = kernel.sum(axis=1)[:, None] * values[start:stop] - kernel @ values
        # Sum both orientations, rather than repairing symmetry after
        # assembly. They are the two terms in the pair-difference form.
        pairing = values[start:stop].T @ action
        energy += pairing + pairing.T
        if gradient is not None:
            moment = np.einsum("pq,pqc,pqd->pcd", kernel, offset, offset, optimize=True)
            energy -= np.einsum(
                "pci,pcd,pdj->ij",
                gradient[start:stop],
                moment,
                gradient[start:stop],
                optimize=True,
            )
    if gradient is not None:
        energy += (
            radius / 5 * np.einsum("pci,pcj,p->ij", gradient, gradient, weights, optimize=True)
        )
    return energy


def lower_interface_traces(
    labels,
    regions,
    legs,
    jacobian,
    *,
    radial_degree,
    longitude_degree,
    logarithmic=False,
    shared_footprints=False,
    radial_intervals=None,
    hermite_traces=False,
    include_gradient=True,
):
    """C1 lower scalar-potential jumps aligned with the two footprints.

    Each regional contribution vanishes with its first derivative at
    the footprint. Closed-leg bubbles vanish to second order at the
    magnetic equator; shared value/slope modes complete the closed belt.
    Thus these independent potential modes
    change neither the imposed sheet/cap transmission residue nor FAC.
    On the cap, sin(angle)^2 is proportional to physical distance x
    from the footprint. Powers sin(angle)^(4+k) include x^(5/2) as well
    as x^2, without introducing a transition width.

    Return the jump and its physical surface gradient (or None when
    include_gradient=False, as in scalar Green integrals). Multiplying
    the latter by n cross gives the lower divergence-free sheet current.
    The optional x^2 log|x| terms resolve the local solution of the
    boundary Faraday equation forced by a time-varying sheet's log|x|
    normal magnetic field. Their value and first derivative vanish
    at the interface; no width or singularity displacement is used.

    shared_footprints adds the missing common value and apex-radius
    derivative at each footprint. Cubic Hermite profiles join closed
    and cap regions in u (the field-line apex radius), not their
    different square-root chart angles. Their polar factors have
    matching derivatives. They vanish at the closed equator, leaving
    its independent shared traces unchanged.

    The cap's cos(angle)^m factor is a chosen trial envelope, not a
    regularity identity for apex longitude. Physical spherical
    harmonics are retained separately. Do not use this envelope to
    interpolate arbitrary Green sources in the traced chart.

    radial_intervals replaces the global radial polynomials by local
    B-splines of radial_degree. Uniform subdivisions in the same chart
    coordinate give nested spaces when the interval count is doubled.
    Omit the first/last two closed splines to retain the double zeros;
    omit the first four cap splines to retain the physical x^2 onset.
    No current, transmission condition or smoothing width is changed.

    hermite_traces uses polynomial value/slope extensions in the SAME
    local coordinate as the bubbles. They form an exact partition of
    unity. When shared_footprints is enabled, the common constant is
    removed analytically by omitting its equatorial value column. The
    older mixed-coordinate extensions remain explicit for reproducing
    archived trials; no numerical rank threshold selects the gauge.
    """
    angle, longitude = labels[:, :2].T
    sine, cosine = np.sin(angle), np.cos(angle)
    radius = INNER + (OUTER - INNER) * sine**2
    mu = sine * np.sqrt(OUTER / radius)
    dmu = INNER * np.sqrt(OUTER) * cosine / radius**1.5
    cap = regions.astype(bool)
    coordinate = np.where(cap, sine, mu)
    derivative = np.where(cap, cosine, dmu)
    if radial_intervals is None:
        envelope = np.where(cap, coordinate**4, coordinate**2 * (1 - coordinate) ** 2)
        envelope_d = np.where(
            cap, 4 * coordinate**3, 2 * coordinate * (1 - coordinate) * (1 - 2 * coordinate)
        )
        polynomial = legvander(2 * coordinate - 1, radial_degree)
        polynomial_d = 2 * legval(2 * coordinate - 1, legder(np.eye(radial_degree + 1))).T
        radial = envelope[:, None] * polynomial
        radial_d = derivative[:, None] * (
            envelope_d[:, None] * polynomial + envelope[:, None] * polynomial_d
        )
    else:
        if radial_degree < 4 or radial_intervals < 1:
            raise ValueError("Local lower traces require degree >= 4 and at least one interval.")
        knots = np.r_[
            np.zeros(radial_degree + 1),
            np.arange(1, radial_intervals) / radial_intervals,
            np.ones(radial_degree + 1),
        ]
        spline = BSpline(knots, np.eye(radial_intervals + radial_degree), radial_degree)
        values, slopes = spline(coordinate), spline(coordinate, nu=1)
        radial = np.where(cap[:, None], values[:, 4:], values[:, 2:-2])
        radial_d = derivative[:, None] * np.where(cap[:, None], slopes[:, 4:], slopes[:, 2:-2])
    orders = np.r_[0, np.repeat(np.arange(1, longitude_degree + 1), 2)]
    F = np.column_stack(
        [np.ones(len(angle))]
        + [f(m * longitude) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    Fv = np.column_stack(
        [np.zeros(len(angle))]
        + [
            h
            for m in range(1, longitude_degree + 1)
            for h in (-m * np.sin(m * longitude), m * np.cos(m * longitude))
        ]
    )
    polar = np.where(cap[:, None], cosine[:, None], 1.0) ** orders
    Fa = np.zeros_like(F)
    positive = orders > 0
    Fa[:, positive] = (
        -1.0
        * cap[:, None]
        * sine[:, None]
        * orders[positive]
        * cosine[:, None] ** (orders[positive] - 1)
        * F[:, positive]
    )
    F, Fv = F * polar, Fv * polar
    values, da, dv = [], [], []
    for region in (0, 1):
        for leg in (0, 1):
            active = ((regions == region) & (legs == leg))[:, None, None]
            values.append((radial[:, :, None] * F[:, None] * active).reshape(len(angle), -1))
            if include_gradient:
                da.append(
                    (
                        (radial_d[:, :, None] * F[:, None] + radial[:, :, None] * Fa[:, None])
                        * active
                    ).reshape(len(angle), -1)
                )
                dv.append((radial[:, :, None] * Fv[:, None] * active).reshape(len(angle), -1))
    closed = (~cap)[:, None]
    sign = 1 - 2 * legs
    if hermite_traces:
        equator = (
            (1 - 3 * mu**2 + 2 * mu**3, -6 * mu * (1 - mu) * dmu),
            (sign * mu * (1 - mu) ** 2, sign * (1 - mu) * (1 - 3 * mu) * dmu),
        )
    else:
        envelope = (1 - mu**2) ** 2
        envelope_d = -4 * mu * (1 - mu**2) * dmu
        equator = (
            (envelope, envelope_d),
            (sign * mu * envelope, sign * (dmu * envelope + mu * envelope_d)),
        )
    for trace, trace_d in equator:
        values.append(closed * trace[:, None] * F)
        if include_gradient:
            da.append(closed * trace_d[:, None] * F)
            dv.append(closed * trace[:, None] * Fv)
    if logarithmic:
        # Rationalize 1-mu near the closed footprint. This evaluates
        # the same coordinate accurately, without moving the curve.
        distance = INNER * cosine**2 / (radius * (1 + mu))
        lc = np.log(sine, out=np.zeros_like(sine), where=sine > 0)
        ll = np.log(distance, out=np.zeros_like(distance), where=distance > 0)
        trace = np.where(cap, sine**4 * lc, mu**2 * distance**2 * ll)
        trace_d = np.where(
            cap,
            cosine * sine**3 * (4 * lc + 1),
            dmu * (2 * mu * distance**2 * ll - mu**2 * distance * (2 * ll + 1)),
        )
        for region in (0, 1):
            for leg in (0, 1):
                active = ((regions == region) & (legs == leg))[:, None]
                values.append(active * trace[:, None] * F)
                if include_gradient:
                    da.append(active * (trace_d[:, None] * F + trace[:, None] * Fa))
                    dv.append(active * trace[:, None] * Fv)
    if shared_footprints:
        x = sine[:, None] ** 2
        dx = (2 * sine * cosine)[:, None]
        # u=a+(R-a)x on the closed side and u=R/(1-x) on
        # the cap. A unit slope below means dchi/du=1/(R-a).
        value = np.where(
            cap[:, None],
            (1 - x) ** 2 * (1 + 2 * x) + orders / 2 * x * (1 - x) ** 2,
            x**2 * (3 - 2 * x),
        )
        value_d = np.where(
            cap[:, None], -6 * x * (1 - x) + orders / 2 * (1 - x) * (1 - 3 * x), 6 * x * (1 - x)
        )
        slope = np.where(cap[:, None], OUTER / (OUTER - INNER) * x * (1 - x) ** 2, x**2 * (x - 1))
        slope_d = np.where(
            cap[:, None], OUTER / (OUTER - INNER) * (1 - x) * (1 - 3 * x), 3 * x**2 - 2 * x
        )
        if hermite_traces:
            # Closed: dmu/du=a/[2*R*(R-a)] at the footprint.
            # Cap: u=R/(1-t^2), so t^2 supplies its physical slope.
            # The cap value includes the cos(angle)^m polar derivative.
            value = np.where(
                cap[:, None],
                1 + orders / 2 * x - (1 + orders / 2) * x * x,
                (mu**2 * (3 - 2 * mu))[:, None],
            )
            value_a = np.where(
                cap[:, None],
                dx * (orders / 2 - (2 + orders) * x),
                (6 * mu * (1 - mu) * dmu)[:, None],
            )
            slope = np.where(
                cap[:, None],
                OUTER / (OUTER - INNER) * x * (1 - x),
                (2 * OUTER / INNER * mu**2 * (mu - 1))[:, None],
            )
            slope_a = np.where(
                cap[:, None],
                OUTER / (OUTER - INNER) * dx * (1 - 2 * x),
                (2 * OUTER / INNER * mu * (3 * mu - 2) * dmu)[:, None],
            )
        else:
            value_a, slope_a = dx * value_d, dx * slope_d
        for leg in (0, 1):
            active = (legs == leg)[:, None]
            for profile, derivative in ((value, value_a), (slope, slope_a)):
                values.append(active * profile * F)
                if include_gradient:
                    da.append(active * (derivative * F + profile * Fa))
                    dv.append(active * profile * Fv)
    value = np.concatenate(values, axis=1)
    if hermite_traces and shared_footprints:
        # grad(constant)=0 exactly. The equatorial m=0 value column is
        # redundant with the footprint values and cap t^4 bubbles.
        gauge = 4 * radial.shape[1] * len(orders)
        value = np.delete(value, gauge, axis=1)
    if not include_gradient:
        return value, None
    da, dv = (np.concatenate(parts, axis=1) for parts in (da, dv))
    if hermite_traces and shared_footprints:
        da, dv = (np.delete(part, gauge, axis=1) for part in (da, dv))
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    aa, av, vv = (np.einsum("pc,pc->p", u, v) for u, v in ((ja, ja), (ja, jv), (jv, jv)))
    determinant = aa * vv - av**2
    gradient = (
        ja[..., None] * ((vv[:, None] * da - av[:, None] * dv) / determinant[:, None])[:, None]
        + jv[..., None] * ((aa[:, None] * dv - av[:, None] * da) / determinant[:, None])[:, None]
    )
    return value, gradient


def closed_log_remainder_traces(labels, regions, legs, jacobian, *, longitude_degree):
    """Evaluate closed x^3 log(x) terms without changing C2 traces.

    x=1-mu is proportional to physical footprint distance. A varying
    logarithmic FAC or transmission coefficient requires this next
    term after x^2 log(x). Its value, slope and curvature vanish at
    the footprint; its value and slope vanish at the closed equator.
    The two legs have independent potentials, not independent FACs.
    Use jacobian=None when only scalar values are required.
    """
    a, v = labels[:, :2].T
    s, c = np.sin(a), np.cos(a)
    radius = INNER + (OUTER - INNER) * s**2
    mu = s * np.sqrt(OUTER / radius)
    x = INNER * c**2 / (radius * (1 + mu))
    dmu = INNER * np.sqrt(OUTER) * c / radius**1.5
    logarithm = np.log(x)
    radial = mu**2 * x**3 * logarithm
    derivative = (2 * mu * x**3 * logarithm - mu**2 * x**2 * (3 * logarithm + 1)) * dmu
    phase = np.column_stack(
        [np.ones(len(a))]
        + [f(m * v) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    phase_v = np.column_stack(
        [np.zeros(len(a))]
        + [
            g
            for m in range(1, longitude_degree + 1)
            for g in (-m * np.sin(m * v), m * np.cos(m * v))
        ]
    )
    active = [((regions == 0) & (legs == leg))[:, None] for leg in (0, 1)]
    value = INNER * np.concatenate([radial[:, None] * phase * mask for mask in active], axis=1)
    if jacobian is None:
        return value, None
    da = INNER * np.concatenate([derivative[:, None] * phase * mask for mask in active], axis=1)
    dv = INNER * np.concatenate([radial[:, None] * phase_v * mask for mask in active], axis=1)
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    cross = np.cross(ja, jv)
    area2 = np.einsum("pc,pc->p", cross, cross)
    gradient = (
        np.cross(jv, cross)[..., None] * da[:, None] + np.cross(cross, ja)[..., None] * dv[:, None]
    ) / area2[:, None, None]
    return value, gradient


def closed_refinement_splines(knots, degree, intervals):
    """Read sequential spline coordinates from earlier checkpoints.

    Keep their exact definitions. New refinements instead store explicit
    coefficients on a common mesh, with a well-conditioned complement.
    """
    edges, result = np.linspace(0, 1, intervals + 1), []
    for knot in knots:
        if not 0 < knot < 1 or knot in edges:
            raise ValueError("Insert distinct knots inside existing radial elements.")
        edges = np.sort(np.r_[edges, knot])
        t = np.r_[np.zeros(degree), edges, np.ones(degree)]
        coefficients = np.zeros(len(t) - degree - 1)
        indices = np.arange(2, len(coefficients) - 2)
        indices = indices[(t[indices] <= knot) & (t[indices + degree + 1] >= knot)]
        widths = t[indices + degree + 1] - t[indices]
        coefficients[indices[np.argmin(widths)]] = 1
        result.append(BSpline(t, coefficients, degree))
    return result


def regional_refinement_traces(
    labels,
    regions,
    legs,
    jacobian,
    *,
    knots,
    radial_degree,
    radial_intervals,
    longitude_degree,
    include_gradient=True,
    spline_coefficients=None,
    region="closed",
):
    """Refine regional potentials by nested B-spline knot insertion.

    Add one independent radial spline at each new knot, on each
    leg, with the existing Fourier modes. The old space is retained by
    the caller. These splines vanish with their first derivative at the
    footprint (and closed equator), so neither FAC nor transmission is
    changed. Knots describe a mesh, not a smoothing or transition width.
    Explicit spline coefficients define the added space on the common
    refined mesh. Earlier checkpoints use sequential knot coordinates.
    """
    if region not in ("closed", "cap"):
        raise ValueError("Choose the closed belt or cap.")
    if radial_degree < 4 or radial_intervals < 1:
        raise ValueError("Local lower traces require degree >= 4 and at least one interval.")
    if len(knots) == 0:
        return np.empty((len(labels), 0)), np.empty((len(labels), 3, 0))
    a, v = labels[:, :2].T
    s, c = np.sin(a), np.cos(a)
    cap = region == "cap"
    r = INNER + (OUTER - INNER) * s**2
    mu = s if cap else s * np.sqrt(OUTER / r)
    dmu = c if cap else INNER * np.sqrt(OUTER) * c / r**1.5
    if spline_coefficients is None:
        if cap:
            raise ValueError("Cap refinements require explicit spline coordinates.")
        splines = closed_refinement_splines(knots, radial_degree, radial_intervals)
        radial = np.column_stack([spline(mu) for spline in splines])
        derivative = np.column_stack([spline(mu, nu=1) * dmu for spline in splines])
    else:
        edges = np.sort(np.r_[np.linspace(0, 1, radial_intervals + 1), knots])
        t = np.r_[np.zeros(radial_degree), edges, np.ones(radial_degree)]
        spline = BSpline(t, spline_coefficients, radial_degree)
        radial, derivative = spline(mu), spline(mu, nu=1) * dmu[:, None]
    fourier = np.column_stack(
        [np.ones(len(v))]
        + [f(m * v) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    dv = np.column_stack(
        [np.zeros(len(v))]
        + [
            g
            for m in range(1, longitude_degree + 1)
            for g in (-m * np.sin(m * v), m * np.cos(m * v))
        ]
    )
    da_fourier = np.zeros_like(fourier)
    if cap:
        orders = np.r_[0, np.repeat(np.arange(1, longitude_degree + 1), 2)]
        positive = orders > 0
        da_fourier[:, positive] = (
            -s[:, None]
            * orders[positive]
            * c[:, None] ** (orders[positive] - 1)
            * fourier[:, positive]
        )
        fourier = fourier * c[:, None] ** orders
        dv = dv * c[:, None] ** orders
    value, da, dl = [
        np.concatenate(
            [
                (
                    profile[:, :, None]
                    * angular[:, None]
                    * ((regions == int(cap)) & (legs == leg))[:, None, None]
                ).reshape(len(v), -1)
                for leg in (0, 1)
            ],
            axis=1,
        )
        for profile, angular in ((radial, fourier), (derivative, fourier), (radial, dv))
    ]
    if cap:
        da += np.concatenate(
            [
                (
                    radial[:, :, None]
                    * da_fourier[:, None]
                    * ((regions == 1) & (legs == leg))[:, None, None]
                ).reshape(len(v), -1)
                for leg in (0, 1)
            ],
            axis=1,
        )
    if not include_gradient:
        return value, None
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    aa, av, vv = (np.einsum("pc,pc->p", x, y) for x, y in ((ja, ja), (ja, jv), (jv, jv)))
    determinant = aa * vv - av**2
    gradient = (
        ja[..., None] * ((vv[:, None] * da - av[:, None] * dl) / determinant[:, None])[:, None]
        + jv[..., None] * ((aa[:, None] * dl - av[:, None] * da) / determinant[:, None])[:, None]
    )
    return value, gradient


def interface_potential_traces(labels, legs, jacobian, *, radial_degree, longitude_degree):
    """Return scalar traces and physical surface gradients.

    mu=sin(angle) is positive on both caps. Common Fourier traces and
    signed-mu terms share value and first transverse derivative across
    the curve. Independent mu^2 P_k(2mu-1) terms on either side have
    zero value and derivative there. Polar factors cos(angle)^m suppress
    longitude dependence at the poles. Apex longitude is not generally
    a physical polar azimuth, so this space must not be assumed to
    contain geographic spherical harmonics. The constant gauge is
    omitted. The two traced chart tangents must be opposite at grazing;
    their finite geometry-interpolation error is tested separately.
    """
    angle, longitude = labels[:, :2].T
    mu = np.sin(angle)
    m = longitude_degree
    angular = np.column_stack(
        [np.ones(len(angle))]
        + [f(k * longitude) for k in range(1, m + 1) for f in (np.cos, np.sin)]
    )
    angular_v = np.column_stack(
        [np.zeros(len(angle))]
        + [
            h
            for k in range(1, m + 1)
            for h in (-k * np.sin(k * longitude), k * np.cos(k * longitude))
        ]
    )
    orders = np.r_[0, np.repeat(np.arange(1, m + 1), 2)]
    polar = np.cos(angle[:, None]) ** orders
    F, Fv = angular * polar, angular_v * polar
    Fa = -mu[:, None] * orders * polar / np.cos(angle[:, None]) * angular
    sign = (1 - 2 * legs)[:, None]
    value = [F[:, 1:], sign * mu[:, None] * F]
    da = [Fa[:, 1:], sign * (np.cos(angle[:, None]) * F + mu[:, None] * Fa)]
    dv = [Fv[:, 1:], sign * mu[:, None] * Fv]
    polynomial = legvander(2 * mu - 1, radial_degree - 2)
    derivative = 2 * legval(2 * mu - 1, legder(np.eye(radial_degree - 1))).T
    radial = mu[:, None] ** 2 * polynomial
    radial_a = np.cos(angle[:, None]) * (
        2 * mu[:, None] * polynomial + mu[:, None] ** 2 * derivative
    )
    for leg in (0, 1):
        active = (legs == leg)[:, None, None]
        value.append((radial[:, :, None] * F[:, None] * active).reshape(len(angle), -1))
        da.append(
            (
                (radial_a[:, :, None] * F[:, None] + radial[:, :, None] * Fa[:, None]) * active
            ).reshape(len(angle), -1)
        )
        dv.append((radial[:, :, None] * Fv[:, None] * active).reshape(len(angle), -1))
    value, da, dv = (np.concatenate(parts, axis=1) for parts in (value, da, dv))
    ja, jv = jacobian[:, 0], jacobian[:, 1]
    aa, av, vv = (np.einsum("pc,pc->p", u, v) for u, v in ((ja, ja), (ja, jv), (jv, jv)))
    determinant = aa * vv - av**2
    gradient = (
        ja[..., None] * ((vv[:, None] * da - av[:, None] * dv) / determinant[:, None])[:, None]
        + jv[..., None] * ((aa[:, None] * dv - av[:, None] * da) / determinant[:, None])[:, None]
    )
    return value, gradient


def enriched_potential_traces(
    points, labels, legs, jacobian, basis, *, interface_order, longitude_degree
):
    """Retain smooth harmonics and add C1 grazing-curve shapes.

    The first columns are exactly the supplied physical SH basis. The
    additional scalar traces are signed-mu powers of mu^2 F_m, followed
    by independent mu^2 log(mu) F_m on each cap. F_m includes the same
    polar factors as the regional space. These additions have zero
    value and gradient at grazing, so they do not change the prescribed
    transmission jump. Logarithmic second derivatives are allowed;
    neither a sheet width nor a singularity displacement is introduced.

    This is an experimental representation, not a converged model.
    The native harmonic subspace must not be replaced by an approximate
    chart expansion. All columns have one common regular harmonic
    continuation and participate in every energy cross term.
    """
    value, gradient = interface_potential_traces(
        labels, legs, jacobian, radial_degree=2, longitude_degree=longitude_degree
    )
    width, first = 2 * longitude_degree + 1, 4 * longitude_degree + 1
    u = value[:, first : first + width] + value[:, first + width :]
    gu = gradient[..., first : first + width] + gradient[..., first + width :]
    sign, mu = 1 - 2 * legs, np.sin(labels[:, 0])
    gmu = gradient[..., width - 1] * sign[:, None]
    radius, _, Y, G = spherical_arrays(points, basis)
    values, gradients = [Y], [G / radius[:, None, None]]
    for k in range(interface_order):
        power = sign ** (k + 1) * mu**k
        values.append(power[:, None] * u)
        derivative = power[:, None, None] * gu
        if k:
            derivative += (
                (k * sign ** (k + 1) * mu ** (k - 1))[:, None, None] * gmu[..., None] * u[:, None]
            )
        gradients.append(derivative)
    log = np.log(mu, out=np.zeros_like(mu), where=mu > 0)
    ratio = np.divide(u, mu[:, None], out=np.zeros_like(u), where=mu[:, None] > 0)
    logarithmic = gu * log[:, None, None] + gmu[..., None] * ratio[:, None]
    for leg in (0, 1):
        active = legs == leg
        values.append(u * (log * active)[:, None])
        gradients.append(logarithmic * active[:, None, None])
    return np.concatenate(values, axis=-1), np.concatenate(gradients, axis=-1)


def potential_harmonics(points, weights, gradient, basis, *, batch_size=256):
    """Project a C1 potential through its physical surface gradient.

    On a closed sphere, integration by parts gives
    c_lm = integral(grad_S Y_lm . grad_S psi) / (l(l+1)||Y_lm||^2).
    Weights are physical areas; gradient has axes (point,Cartesian,...).
    The unit-sphere harmonic norm cancels the radius factors. Batch
    only quadrature points to bound temporary harmonic arrays.

    This is independent of the arbitrary constant gauge even on an
    inexact rule. Merely omitting Y00 from a scalar quadrature does NOT
    have that property. Discontinuous traces require interface terms
    and must not use this C1 projection.
    """
    moments = np.zeros((basis.coefficient_count, *gradient.shape[2:]))
    for start in range(0, len(points), batch_size):
        part = slice(start, start + batch_size)
        radius, _, _, G = spherical_arrays(points[part], basis)
        G /= radius[:, None, None]
        moments += np.einsum("pck,pc...,p->k...", G, gradient[part], weights[part], optimize=True)
    ell = np.asarray(basis.n)
    norm = ell * (ell + 1) * 4 * np.pi / (2 * ell + 1)
    return moments / norm.reshape((-1,) + (1,) * (moments.ndim - 1))


def harmonic_potential_field(points, basis, coefficients):
    """Gradient of psi=sum c_lm (r/R)^l Y_lm in the whole ball.

    The same expansion supplies Br, horizontal B and lower-ball
    continuation. It is not an independently fitted normal trace.
    Surface tangential B can instead be evaluated from the exact
    regional scalar trace; convergence against this expansion must
    then be checked, particularly near grazing.
    """
    r, n, Y, gradient = spherical_arrays(points, basis)
    degree = np.asarray(basis.n)
    power = (r[:, None] / OUTER) ** degree / r[:, None]
    return n[..., None] * ((power * Y * degree) @ coefficients)[:, None] + np.einsum(
        "pck,pk,km->pcm", gradient, power, coefficients, optimize=True
    )


def potential_energy_pairings(coefficients, basis, normal_moments):
    """Green identity for the gap PLUS regular lower ball.

    H_pp = R sum_lm l ||Y_lm||^2 c_lm c_lm^T.
    H_pj = R^2 sum_lm ||Y_lm||^2 c_lm (B_r,j)_lm.

    normal_moments must describe the same magnetic fields as the
    accompanying energy metric. All current/potential cross terms
    remain. No diagonal shift or truncated solve is used.
    """
    degree = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * degree + 1)
    self_energy = coefficients.T @ ((OUTER * degree * norm)[:, None] * coefficients)
    cross_energy = coefficients.T @ ((OUTER**2 * norm)[:, None] * normal_moments)
    return self_energy, cross_energy
