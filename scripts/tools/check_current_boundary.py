"""Prepared boundary fields and singularities for the dipole audit.

These are evaluation aids, not new states or Simulation options.
Reuse the fixed-boundary Green integrals across spatial batches.
Subtract these potentials' SH coefficients from a truncated current
field and add their actual gradients. This retains the resolved
coefficients and evaluates known leading tails directly. It does NOT
validate the residual tail, volume field or magnetic energy.
"""

import numpy as np
from kompe.math import as_linear_map, get_array_module, pointwise_component_map, take_linear_map
from scipy.special import gammaln, lqmn
from scripts.tools.check_gap_reconstruction import _footprint_coefficients
from scripts.tools.check_grazing_current import (
    grazing_poloidal_coefficients,
    grazing_toroidal_field,
)

from pynamit.simulation.electrodynamics.dipole_junction import (
    _junction_neumann_coefficients,
    _junction_toroidal_field,
)


def current_boundary_potential(
    currents, basis, volume_tangential, *, quadrature_order, grazing_orders=()
):
    """CF magnetic boundary potentials, in tesla, at a then R.

    The zero-normal current field is T + grad_Omega(p) on each sphere.
    Return p with shape (2,Nsh,Nvolume+Npaired+Ngrazing), including
    the paired/terminating sheets' radial Green integrals. The supplied
    volume_tangential contains the chosen volume currents' p, in the
    supplied column order (which may be a selected Fourier sector).
    Coefficients do not include any unresolved analytic singular tail.
    They describe magnetic geometry, not independent state variables.
    """
    xp = get_array_module(volume_tangential)
    a, R = currents.inner_radius, currents.outer_radius
    radii = xp.asarray([a, R])
    orders = currents.orders
    grazing_orders = np.asarray(grazing_orders, dtype=int)
    volume_tangential = xp.asarray(volume_tangential)
    if basis.min_degree != 1 or basis.max_order < currents.max_order:
        raise ValueError("Resolve the current Fourier phases in a mean-free field basis.")
    if volume_tangential.ndim != 3 or volume_tangential.shape[:2] != (2, basis.coefficient_count):
        raise ValueError("Supply volume-current CF coefficients at a then R.")
    selected, value, _, angular, phase = _junction_neumann_coefficients(
        basis, orders, radii / a, R / a, quadrature_order
    )
    paired = xp.zeros((2, basis.coefficient_count, orders.size))
    if selected.size:
        synthesis = take_linear_map((basis.coefficient_count,), selected).adjoint()
        coefficients = (angular - value / (radii / a)[:, None])[..., None] * phase
        paired = xp.moveaxis(synthesis(xp.moveaxis(coefficients, 1, 0)), 0, 1)
    blocks = [volume_tangential, paired]
    if grazing_orders.size:
        _, grazing = grazing_poloidal_coefficients(
            basis,
            grazing_orders,
            radii,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=quadrature_order,
        )
        blocks.append(grazing)
    return xp.concatenate(blocks, axis=-1)


def prepare_current_boundary_field(
    currents,
    basis,
    volume_tangential,
    *,
    quadrature_order,
    grazing_orders=(),
    singularities=False,
    current_map=None,
):
    """Prepare the same zero-normal current field on the two spheres.

    volume_tangential contains the volume currents' CF coefficients,
    with shape (2,Nsh,Ncurrent), at a then R. Integrate the paired and
    terminating sheets' radial Green functions ONCE, not for each batch
    of boundary points. Each subsequent evaluation is the analytic
    toroidal field plus grad_Omega of the common CF coefficients.

    Optional analytic singular tails preserve every retained harmonic.
    They refine evaluation, not the evolved state, load or energy.
    Return field(grid, radius), a LinearMap with spherical (r,theta,phi)
    output and the volume/paired/grazing input order. radius must be a
    or R; this preparation is not a volume-field interpolation.

    current_map optionally expands another domain into those current
    coordinates. Compose and cache its harmonic coefficients once.
    For fixed history columns this avoids repeating the same large
    projection at every spatial batch; the returned map then acts on
    their column weights. No history is retained by a geometry object.
    """
    xp = get_array_module(volume_tangential)
    a, R = currents.inner_radius, currents.outer_radius
    k, orders = currents.coefficient_count, currents.orders
    grazing_orders = np.asarray(grazing_orders, dtype=int)
    volume_tangential = xp.asarray(volume_tangential)
    if volume_tangential.shape != (2, basis.coefficient_count, k):
        raise ValueError("Supply every volume-current CF column at a then R.")
    tangential = current_boundary_potential(
        currents,
        basis,
        volume_tangential,
        quadrature_order=quadrature_order,
        grazing_orders=grazing_orders,
    )
    if singularities:
        inner, inner_gradient = inner_current_singularities(
            currents, basis, grazing_orders=grazing_orders
        )
        outer = xp.zeros_like(inner)
        if grazing_orders.size:
            coefficients, outer_gradient = outer_grazing_singularity(
                basis, grazing_orders, inner_radius=a, outer_radius=R
            )
            outer = xp.concatenate((outer[:, : k + orders.size], coefficients), axis=-1)
        tangential = tangential - xp.stack((inner, outer))
    tangential = tuple(as_linear_map(values) for values in tangential)
    if current_map is not None:
        current_map = as_linear_map(current_map)
        if current_map.output_shape != (k + orders.size + grazing_orders.size,):
            raise ValueError("The expansion must output the declared current coordinates.")
        tangential = tuple(part @ current_map for part in tangential)
        for part in tangential:
            part.to_array()  # Materialize once; LinearMap reuses it.

    def field(grid, radius):
        if radius not in (a, R):
            raise ValueError("A prepared boundary field requires the inner or outer radius.")
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        rho = xp.full((grid.size,), radius / a)
        fields = [
            currents.toroidal_field_operator(
                grid, radius, quadrature_order=quadrature_order
            ).to_array(),
            _junction_toroidal_field(orders, theta, phi, rho, R / a),
        ]
        if grazing_orders.size:
            sheet_theta = xp.arccos(xp.sqrt(1 - radius / R))
            if bool(
                xp.any(
                    (theta <= 0)
                    | (theta >= xp.pi)
                    | (theta == sheet_theta)
                    | (theta == xp.pi - sheet_theta)
                )
            ):
                raise ValueError("Evaluate terminating sheets off the axes and their interfaces.")
            fields.append(grazing_toroidal_field(grazing_orders, theta, phi, rho, R / a))
        B = xp.concatenate(fields, axis=-1)
        gradient = (
            basis.surface_gradient_operator(grid, persist=False)
            @ tangential[0 if radius == a else 1]
        )
        if singularities:
            if radius == a:
                correction = inner_gradient(grid)
            elif grazing_orders.size:
                correction = xp.concatenate(
                    (xp.zeros((2, grid.size, k + orders.size)), outer_gradient(grid)), axis=-1
                )
            else:
                correction = xp.zeros_like(B[1:])
            B = B + xp.concatenate((xp.zeros_like(B[:1]), correction))
        # Keep synthesis composed: for a few histories, contract their
        # coefficients before applying the large harmonic gradient.
        horizontal = pointwise_component_map(
            xp.broadcast_to(xp.asarray([[0, 0], [1, 0], [0, 1]])[..., None], (3, 2, grid.size))
        )
        B = as_linear_map(B, input_shape=(B.shape[-1],))
        if current_map is not None:
            B = B @ current_map
        return B + horizontal @ gradient

    return field


def _polar_coefficients(degrees, m, moments):
    """Project sin(theta)^m f(mu) from ordinary Legendre moments of f.

    (1-mu²)^m d^m P_n/dmu^m is a short sum of ordinary Legendre
    polynomials. Integrate that sum against f, then apply Schmidt
    normalization. Longitude has no Condon--Shortley sign.
    """
    n = np.asarray(degrees)
    shifts = {0: np.ones(n.size)}
    for j in range(m):
        derivative = {}
        for shift, weight in shifts.items():
            ell = n + shift
            lower = weight * ell * (ell + 1 + 2 * j) / (2 * ell + 1)
            upper = weight * (ell + 1) * (2 * j - ell) / (2 * ell + 1)
            derivative[shift - 1] = derivative.get(shift - 1, 0) + lower
            derivative[shift + 1] = derivative.get(shift + 1, 0) + upper
        shifts = derivative
    integral = sum(weight * moments[n + shift] for shift, weight in shifts.items())
    scale = np.exp(0.5 * (np.log(2 if m else 1) + gammaln(n - m + 1) - gammaln(n + m + 1)))
    return integral * scale * (2 * n + 1) / (4 if m else 2)


def _log_footprint_coefficients(degrees, m, center, power=2):
    """SH coefficients of sin(theta)^m (mu-c)^power log|mu-c|.

    Integration by parts gives the moments of log|mu-c| from real
    Legendre Q on (-1,1). The three-term recurrence multiplies by
    (mu-c)^power exactly, without sampling or shifting the logarithm.
    """
    c = center
    k = np.arange(max(degrees) + m + power + 2)
    Q = lqmn(0, k[-1] + 1, c)[0][0]
    moments = np.empty(k.size)
    moments[0] = (1 - c) * np.log(1 - c) + (1 + c) * np.log(1 + c) - 2
    moments[1:] = 2 * (Q[2:] - Q[:-2]) / (2 * k[1:] + 1)
    for _ in range(power):
        n = np.arange(moments.size - 1)
        moments = (
            (n + 1) / (2 * n + 1) * moments[n + 1]
            + n / (2 * n + 1) * moments[np.maximum(n - 1, 0)]
            - c * moments[n]
        )
    return _polar_coefficients(degrees, m, moments)


def _power_footprint_coefficients(degrees, m, center, side, power=2.5):
    """SH coefficients of sin(theta)^m [side*(mu-c)]_+^power.

    The Legendre moments are scaled Jacobi polynomials with parameters
    (alpha,-alpha), alpha=power+1. Recur the moments themselves: this
    computes the whole sequence in O(N), without large polynomial
    values or a separate O(n) evaluation at each degree n.
    """
    alpha = power + 1
    c = side * center
    moments = np.empty(max(degrees) + m + 1)
    moments[0] = (1 - c) ** alpha / alpha
    moments[1] = moments[0] * (alpha + c) / (alpha + 1)
    for n in range(2, moments.size):
        moments[n] = ((2 * n - 1) * c * moments[n - 1] - (n - alpha - 1) * moments[n - 2]) / (
            n + alpha
        )
    if side < 0:
        moments[1::2] *= -1
    return _polar_coefficients(degrees, m, moments)


def _sheet_cubic_potential(center, m, *, grazing):
    """Cubic boundary potential per sheet coordinate beta in tesla.

    The increasing-theta B_phi jump is beta/sin(theta_h).

    Use x=theta-theta_h, z=log(r/a), q=cot(theta_h), k=1/(2*q).
    The separator is x=k*z+h*z², h=k/(4*cos(theta_h)²).
    The Poisson operator through this order is Delta + d_z + q*d_x.
    Its source slope in x is -2*q for a paired sheet, m*q for a
    terminating sheet; their log-radius slopes are 0 and -1-m/2.

    Fourier transformation in x and the Neumann condition at z=0
    give C/xi^4 for the cubic boundary potential (positive xi).
    Since FT(|x|³)=12/xi^4 and FT(x³ log|x|)=-6*pi*i/xi^4,
    C fixes both real profiles. The complex number below is only a
    setup-time Fourier symbol, not a complex magnetic coordinate.
    Return coefficients of sin(theta)^m |mu-c|³ and
    sin(theta)^m (mu-c)³ log|mu-c|. The conversion also subtracts
    the cubic terms already contributed by the leading profiles'
    polar factor. No field samples or fitted amplitudes enter here.
    """
    s = np.sqrt(1 - center * center)
    q, k = center / s, s / (2 * center)
    h, w = k / (4 * center * center), 1 + 1j * k
    slope = m * q if grazing else -2 * q
    C = (slope - q) * (1 - 1 / w) - 2 * h / w**3 + 1j / (4 * w**2) + 1j / (2 * w)
    A = -(m + 1) * center * k * k / (4 * (1 + k * k) * s**6) + C.real / (12 * s**5)
    B = -(m + 1) * center * k / (2 * np.pi * (1 + k * k) * s**6)
    B += C.imag / (6 * np.pi * s**5)
    return A / s**m, B / s**m


def inner_current_singularities(currents, basis, *, grazing_orders=()):
    """Return singular-potential coefficients and their exact gradient.

    Coordinates match continuous_current_energy: volume currents, paired
    sheet phases, then independent grazing phases, in tesla. Return
    (Nsh,Ncurrent) coefficients and gradient(grid) with shape
    (theta/phi,point,Ncurrent). Their difference is a refinable tail
    correction at r=a ONLY; do not apply it in the volume.

    At a footprint let x=theta-theta_h, y=(r-a)/a, k=tan(theta_h)/2.
    The separator has x=k*y to leading order. For the bounded primitive
    b*=F*grad(phi), write S=div_Omega(b*). The Neumann half-plane
    problem gives the boundary CF potential p=psi-chi/a:

        p_xx = (k²*S - k*Hilbert(S))/(1+k²).

    A sheet gives S proportional to H(x), hence x² H(x) and x² log|x|.
    The cap alpha=P/u gives S proportional to (-sign(k)*x)_+^(1/2),
    hence cap- and closed-side x_+^(5/2) terms. Amplitudes come from
    the actual sheet jumps and cap polynomial endpoints, not a fit.
    The next sheet terms include curvature of the separator and the
    spherical Poisson operator. A jump in the regular part of alpha
    contributes cubic profiles too. Higher terms remain in the SH
    remainder; this is not an exact boundary Green evaluator.
    Smooth polar factors retain the same leading terms and regular axes.

    Setup uses analytic SciPy moments on the CPU. The gradient and
    arrays use the configured backend. The value of d² log|d| and its
    first derivative at d=0 is zero; no displaced interface is used.
    """
    if not basis.schmidt_quasi_normalized or basis.min_degree != 1:
        raise NotImplementedError("The boundary audit uses mean-free Schmidt harmonics.")
    if basis.max_order < currents.max_order:
        raise ValueError("The field basis must resolve every current Fourier phase.")
    orders = currents.orders
    grazing_orders = np.asarray(grazing_orders, dtype=int)
    if (
        np.any(~np.isin(grazing_orders, orders))
        or np.unique(grazing_orders).size != grazing_orders.size
    ):
        raise ValueError("Grazing phases must be distinct and resolved by the current basis.")
    xp = get_array_module()
    a, R = currents.inner_radius, currents.outer_radius
    c, s = np.sqrt(1 - a / R), np.sqrt(a / R)
    count = currents.coefficient_count + orders.size + grazing_orders.size
    # Increasing-theta B_phi jump is jump/s at each footprint.
    jump = np.zeros((2, orders.size, count))
    first = currents.coefficient_count
    jump[0, :, first : first + orders.size] = np.eye(orders.size)
    jump[1, :, first : first + orders.size] = -np.eye(orders.size)
    jump[:, :, first + orders.size :] = -1.0 * (orders[:, None] == grazing_orders[None])
    endpoint = np.zeros((2, orders.size) + currents.raw_shape)
    values = np.asarray(currents._polynomials(xp.asarray(-1.0), cap=True))[abs(orders)]
    for hemisphere in range(2):
        for phase in range(orders.size):
            endpoint[hemisphere, phase, hemisphere + 1, phase] = values[phase]
    cap = np.zeros_like(jump)
    cap[..., :first] = np.asarray(
        currents.embedding.adjoint()(xp.asarray(endpoint.reshape(2 * orders.size, -1).T))
    ).T.reshape(2, orders.size, first)

    # alpha_cap = f^(m/2)*(P(0)/u + P'(0) + O(u)). The finite
    # endpoint mismatch P'(0)-P_closed(fc) is a separate source ramp.
    # d/du P_j^(m,0)(2u-1) at zero is -j*(j+m+1)*P_j^(m,0)(-1).
    regular_endpoint = np.zeros_like(endpoint)
    degree = np.arange(currents.degree + 1)
    closed = np.asarray(currents._polynomials(xp.asarray(-1.0)))
    for hemisphere in range(2):
        for i, phase in enumerate(orders):
            regular_endpoint[hemisphere, i, 0, i] = -closed
            regular_endpoint[hemisphere, i, hemisphere + 1, i] = (
                -degree * (degree + abs(phase) + 1) * values[i]
            )
    regular = np.zeros_like(jump)
    regular[..., :first] = np.asarray(
        currents.embedding.adjoint()(xp.asarray(regular_endpoint.reshape(2 * orders.size, -1).T))
    ).T.reshape(2, orders.size, first)
    cubic_abs, cubic_log = np.zeros_like(jump), np.zeros_like(jump)
    for hemisphere, center in enumerate((c, -c)):
        k, q = s / (2 * center), center / s
        ramp = -2 * abs(q) * (1 - 1 / (1 + 1j * k))
        for i, phase in enumerate(orders):
            m = abs(phase)
            # The two sheet families have different source slopes.
            for selection, grazing in (
                (slice(first, first + orders.size), False),
                (slice(first + orders.size, None), True),
            ):
                A, B = _sheet_cubic_potential(center, m, grazing=grazing)
                cubic_abs[hemisphere, i, selection] = A * jump[hemisphere, i, selection]
                cubic_log[hemisphere, i, selection] = B * jump[hemisphere, i, selection]
            cubic_abs[hemisphere, i] += ramp.real / (12 * s**3) * regular[hemisphere, i]
            cubic_log[hemisphere, i] += ramp.imag / (6 * np.pi * s**3) * regular[hemisphere, i]
    jump, cap, cubic_abs, cubic_log = map(xp.asarray, (jump, cap, cubic_abs, cubic_log))

    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    sheet_coefficients = np.zeros((basis.coefficient_count, 2, orders.size))
    cap_coefficients = np.zeros_like(sheet_coefficients)
    abs_coefficients, log_coefficients = (
        np.zeros_like(sheet_coefficients),
        np.zeros_like(sheet_coefficients),
    )
    for hemisphere, center in enumerate((c, -c)):
        k, side = s / (2 * center), np.sign(center)
        for phase_index, phase in enumerate(orders):
            if phase == 0:
                continue
            m = abs(phase)
            selected = np.flatnonzero(signed == -phase)
            n = basis.n[selected]
            sheet = -k * k / 4 * _footprint_coefficients(n, m, center, 2)
            sheet -= k / (2 * np.pi) * _log_footprint_coefficients(n, m, center)
            sheet_coefficients[selected, hemisphere, phase_index] = (
                -phase * sheet / (s ** (4 + m) * (1 + k * k))
            )
            volume = k * k * _power_footprint_coefficients(n, m, center, side)
            volume += abs(k) * _power_footprint_coefficients(n, m, center, -side)
            cap_coefficients[selected, hemisphere, phase_index] = (
                phase * volume * 8 / (15 * np.sqrt(abs(k)) * s**2.5 * (1 + k * k))
            )
            abs_coefficients[selected, hemisphere, phase_index] = -phase * (
                _power_footprint_coefficients(n, m, center, 1, 3)
                + _power_footprint_coefficients(n, m, center, -1, 3)
            )
            log_coefficients[selected, hemisphere, phase_index] = (
                -phase * _log_footprint_coefficients(n, m, center, 3)
            )
    coefficients = xp.einsum("nhi,hik->nk", xp.asarray(sheet_coefficients), jump)
    coefficients += xp.einsum("nhi,hik->nk", xp.asarray(cap_coefficients), cap)
    coefficients += xp.einsum("nhi,hik->nk", xp.asarray(abs_coefficients), cubic_abs)
    coefficients += xp.einsum("nhi,hik->nk", xp.asarray(log_coefficients), cubic_log)

    def gradient(grid):
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        mu, sine = xp.cos(theta), xp.sin(theta)
        result = xp.zeros((2, grid.size, count))
        for hemisphere, center in enumerate((c, -c)):
            k, side = s / (2 * center), np.sign(center)
            d = mu - center
            logarithm = xp.log(xp.where(d == 0, 1, xp.abs(d)))
            sheet = -k * k / 4 * d * xp.abs(d) - k / (2 * xp.pi) * d * d * logarithm
            sheet_d = -k * k / 2 * xp.abs(d) - k / (2 * xp.pi) * d * (2 * logarithm + 1)
            cap_d, closed_d = xp.maximum(side * d, 0), xp.maximum(-side * d, 0)
            volume = k * k * cap_d**2.5 + abs(k) * closed_d**2.5
            volume_d = side * 2.5 * (k * k * cap_d**1.5 - abs(k) * closed_d**1.5)
            for i, phase in enumerate(orders):
                if phase == 0:
                    continue
                m = abs(phase)
                h = xp.sin(m * phi) if phase < 0 else xp.cos(m * phi)
                dh = m * xp.cos(m * phi) if phase < 0 else -m * xp.sin(m * phi)
                for f, df, scale, amplitudes in (
                    (sheet, sheet_d, 1 / (s ** (4 + m) * (1 + k * k)), jump),
                    (volume, volume_d, -8 / (15 * np.sqrt(abs(k)) * s**2.5 * (1 + k * k)), cap),
                    (xp.abs(d) ** 3, 3 * d * xp.abs(d), 1, cubic_abs),
                    (d**3 * logarithm, d**2 * (3 * logarithm + 1), 1, cubic_log),
                ):
                    gt = (m * mu * sine ** (m - 1) * f - sine ** (m + 1) * df) * dh
                    gp = -(sine ** (m - 1)) * f * m * m * h
                    result += scale * xp.stack((gt, gp))[..., None] * amplitudes[hemisphere, i]
        return result

    return coefficients, gradient


def outer_grazing_singularity(basis, orders, *, inner_radius, outer_radius):
    """Leading CF boundary potential of independent terminating sheets.

    At r=R their primitive is (a/R)*beta*sign(mu)*sin(theta)^(m+1)
    in B_phi. Angular Helmholtz decomposition therefore contains
    (a/(2R))*beta*h'_m(phi)*sin(theta)^m*mu*abs(mu). The Neumann
    correction is one order smoother at this parabolic contact.
    Return its coefficients and exact gradient, not a sheet width.
    Higher-order volume and sheet tails still require refinement.
    """
    if not basis.schmidt_quasi_normalized or basis.min_degree != 1:
        raise NotImplementedError("The boundary audit uses mean-free Schmidt harmonics.")
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 1 or not orders.size or np.any(abs(orders) > basis.max_order):
        raise ValueError("Resolve the supplied Fourier phases in the field basis.")
    if not 0 < inner_radius < outer_radius < np.inf:
        raise ValueError("Use positive, finite, increasing gap radii.")
    xp = get_array_module()
    scale = inner_radius / (2 * outer_radius)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    coefficients = np.zeros((basis.coefficient_count, orders.size))
    for i, phase in enumerate(orders):
        if phase:
            selected = np.flatnonzero(signed == -phase)
            coefficients[selected, i] = (
                -phase * scale * _footprint_coefficients(basis.n[selected], abs(phase), 0.0, 2)
            )

    def gradient(grid):
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        mu, sine = xp.cos(theta), xp.sin(theta)
        f, df = mu * xp.abs(mu), 2 * xp.abs(mu)
        fields = []
        for phase in orders:
            if not phase:
                fields.append(xp.zeros((2, grid.size)))
                continue
            m = abs(phase)
            h = xp.sin(m * phi) if phase < 0 else xp.cos(m * phi)
            dh = m * xp.cos(m * phi) if phase < 0 else -m * xp.sin(m * phi)
            gt = (m * mu * sine ** (m - 1) * f - sine ** (m + 1) * df) * dh
            gp = -(sine ** (m - 1)) * f * m * m * h
            fields.append(scale * xp.stack((gt, gp)))
        return xp.stack(fields, axis=-1)

    return xp.asarray(coefficients), gradient


def main():
    """Refine native current traces at actual boundary-work nodes.

    Freeze every saved state and both rate limits. This checks the
    boundary evaluation, not the trajectory, energy or volume field.
    Use one explicitly supplied Green table for both radii, truncating
    only its harmonic remainder while retaining the analytic tails.
    """
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from kompe import SHBasis, SphericalGrid
    from scripts.tools.check_mage_footprints import history_samples

    from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
    from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--work-orders", type=int, nargs=2, default=[128, 256])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        key = str(meta["settings"]["inner_degree"]) + "/"
        samples, states, rates = history_samples(saved, key)
        nu, nv = saved[key + "Pu"].shape[1], saved[key + "Pv"].shape[1]
    n = meta["native"]
    a, R, M = (n[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m = meta["longitude_order"]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    g = meta["settings"]["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    with np.load(args.table) as table:
        for name, expected in dict(
            inner_radius=a,
            outer_radius=R,
            dipole_moment=M,
            max_order=m,
            current_degree=currents.degree,
            current_coordinates=currents.coordinate_convention,
        ).items():
            if not np.array_equal(table[name], expected):
                raise ValueError(f"The Green table must preserve {name}.")
        basis = SHBasis(int(table["degree"]), m)
        volume = table["tangential"]
        source_order = int(table["source_order"])
    if (
        len(args.degrees) < 2
        or min(args.degrees) < max(1, m)
        or max(args.degrees) > basis.max_degree
        or np.any(np.diff(args.degrees) <= 0)
        or min(args.work_orders) < 2
    ):
        parser.error("Use increasing resolved degrees within the table, and work orders >=2.")
    points = []
    for order in args.work_orders:
        grid = dipole_boundary_grid(
            currents,
            order,
            1,
            closed_coordinate="sine"
            if meta["settings"].get("closed_coordinates") == "sine-graded"
            else "cosine",
        )
        selected = np.array(
            [
                0,
                order - 1,
                order,
                2 * order - 1,
                2 * order,
                3 * order - 1,
                3 * order,
                4 * order - 1,
            ]
        )
        points.append(
            SphericalGrid(
                theta=np.r_[[23, 61, 119, 157], grid.theta[selected]],
                phi=np.r_[[17, 73, 153, 291], np.full(selected.size, 37)],
            )
        )
    checksums = {}
    for name, path in (("checkpoint", args.checkpoint), ("table", args.table)):
        with path.open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        meaning=main.__doc__,
        checkpoint=str(args.checkpoint.resolve()),
        table=str(args.table.resolve()),
        checksums=checksums,
        samples=samples,
        source_order=source_order,
        work_orders=args.work_orders,
        states=["reference", "response"],
        components=["r", "theta", "phi"],
        axes=["component", "point", "sample", "total_state"],
        boundaries=[
            dict(radius_m=r, theta_deg=p.theta.tolist(), phi_deg=p.phi.tolist())
            for r, p in zip((a, R), points, strict=True)
        ],
        checks=[],
        completed=False,
    )
    for degree in args.degrees:
        field = prepare_current_boundary_field(
            currents,
            SHBasis(degree, m),
            volume[:, basis.n <= degree],
            quadrature_order=source_order,
            grazing_orders=grazing,
            singularities=True,
        )
        fields = []
        for radius, grid in zip((a, R), points, strict=True):
            operator = field(grid, radius)
            fields.append(
                dict(
                    field_T=operator(states[nu:-nv]).tolist(),
                    rate_T_s=operator(rates[nu:-nv]).tolist(),
                )
            )
        report["checks"].append(dict(degree=degree, boundaries=fields))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Boundary trace degree", degree, flush=True)
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    from kompe.math import backend_context

    with backend_context("numpy"):
        main()
