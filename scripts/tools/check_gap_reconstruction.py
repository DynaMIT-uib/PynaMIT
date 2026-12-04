"""Alternative magnetic reconstruction, not a Simulation option.

Two independent numerical boundaries are under investigation:

* Integrate the varying current against the radial Green function,
  instead of defining a different, constant current in each shell.
* Parameterize the potential field by magnetic-potential traces. Their
  gradients give the boundary currents directly; a harmonic continuation
  is an evaluation of those traces, not their physical definition.

Neither construction changes the sheet law, upper impedance or physical
degrees of freedom. They do not validate singular connected currents or
a native MAGE evolution by themselves. They do not justify removing
volume_induction from the existing DipoleGap assembly.
"""

import argparse
import operator
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.cache import BoundedCache
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    backend_context,
    get_array_module,
    get_backend,
    pointwise_component_map,
    take_linear_map,
)
from scipy.special import eval_jacobi, eval_legendre, gammaln, hyp2f1, lqmn, roots_legendre
from scripts.tools.check_grazing_current import (
    grazing_poloidal_coefficients,
    grazing_toroidal_field,
    grazing_volume_current_coordinates,
)

from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_junction import (
    _junction_neumann_coefficients,
    _junction_toroidal_field,
    dipole_current_layer_field_operator,
    junction_double_layer_field_operator,
)


def potential_trace_operators(basis, *, inner_radius, outer_radius):
    """Map magnetic-potential traces to normal B and magnetic energy.

    Write b=-grad(V), with V in T m. Set u=[V]_I/a and v=V_M/R,
    both in tesla. [V]_I=V_above-V_below; V_below is regular at the
    origin and its normal B is continuous through the ionospheric sheet.
    Inputs are (2,Nsh) SH coefficients of (u,v). Outputs of the first
    map are (q_I,q_M), both positive radially OUTWARD from Earth.
    The second map is H, so U=x.H.x/2 includes the gap and lower field.

    The potential part of the boundary currents follows locally:

        K_I = -rhat cross grad_Omega(u) / mu0
        g_M = +rhat cross grad_Omega(v) / mu0.

    These are magnetic potentials, NOT electric voltage or additional
    exterior states. For a finite SH space this is exactly an invertible
    change of normal-field coordinates; it cannot improve resolution.
    Its advantage arises only if non-SH traces retain their actual
    boundary gradients and their harmonic continuation is independently
    converged. Truncating those gradients again defeats that purpose.
    """
    a, R = inner_radius, outer_radius
    if not (0 < a < R < np.inf) or not basis.omits_constant_mode():
        raise ValueError("Use increasing positive radii and mean-free harmonics.")
    xp = get_array_module()
    n = xp.asarray(basis.n)
    rho = a / R
    q_uu = n / (2 * n + 1) * (n + 1 + n * rho ** (2 * n + 1))
    q_uv, q_vu, q_vv = -n * rho ** (n - 1), n * rho ** (n + 2), -n
    normal = xp.stack((xp.stack((q_uu, q_uv)), xp.stack((q_vu, q_vv))))
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    # Green's identity: integral b²/mu0 =
    # integral_Omega (a³*u*q_I - R³*v*q_M)/mu0.
    cross = a**3 * q_uv
    energy = xp.stack((xp.stack((a**3 * q_uu, cross)), xp.stack((cross, -(R**3) * q_vv)))) * (
        norms / MU0
    )
    return pointwise_component_map(normal), pointwise_component_map(energy)


def spherical_vector_derivatives(field, grid, radii, *, derivative_step):
    """Independently measure curl and divergence of a sampled vector.

    field(grid, radii) returns spherical (r,theta,phi) values with
    shape (3,Npoints,...), retaining any trailing field/history axes.
    Radii are metres; derivative_step is an
    angular step in radians and a fractional radial step. Fourth-order
    centered differences use the physical field, not its source or
    the equations used to assemble the Green reconstruction. All
    displaced probes must remain in the gap and away from current
    sheets and axes. The caller selects those physical probe locations
    and refines the derivative step independently of field resolution.

    Return (curl, divergence) in the field's units per metre. This is
    a diagnostic CPU boundary, including conversion of sampled values,
    not an operator used in the evolution or magnetic reconstruction.
    """
    r = np.broadcast_to(np.asarray(radii, dtype=float), (grid.size,))
    h = float(derivative_step)
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    if not (0 < h < 0.5) or np.any((theta <= 2 * h) | (theta >= np.pi - 2 * h) | (r <= 0)):
        raise ValueError("Use positive radii, a positive step and off-axis centered probes.")
    offsets = h * np.array([-2, -1, 1, 2])[:, None]
    radial = np.broadcast_to(r, (12, grid.size)).copy()
    colatitude = np.broadcast_to(theta, radial.shape).copy()
    longitude = np.broadcast_to(phi, radial.shape).copy()
    radial[:4] *= 1 + offsets
    colatitude[4:8] += offsets
    longitude[8:] += offsets
    points = SphericalGrid(theta=np.rad2deg(colatitude.ravel()), phi=np.rad2deg(longitude.ravel()))
    values = np.asarray(field(points, radial.ravel()))
    trailing = (1,) * (values.ndim - 2)
    B = values.reshape((3, 12, grid.size) + values.shape[2:])
    radial = radial.reshape(radial.shape + trailing)
    colatitude = colatitude.reshape(colatitude.shape + trailing)
    r = r.reshape(r.shape + trailing)
    coefficients = np.array([1, -8, 8, -1]) / (12 * h)
    dr_B = np.einsum("i,cip...->cp...", coefficients, radial[:4] * B[:, :4]) / r
    dtheta_B = np.einsum("i,cip...->cp...", coefficients, B[:, 4:8])
    dphi_B = np.einsum("i,cip...->cp...", coefficients, B[:, 8:])
    dtheta_sin_B = np.einsum("i,cip...->cp...", coefficients, np.sin(colatitude[4:8]) * B[:, 4:8])
    sine = np.sin(theta).reshape(theta.shape + trailing)
    curl = np.stack(
        (
            (dtheta_sin_B[2] - dphi_B[1]) / (r * sine),
            (dphi_B[0] / sine - dr_B[2]) / r,
            (dr_B[1] - dtheta_B[0]) / r,
        )
    )
    divergence = np.einsum("i,ip...->p...", coefficients, radial[:4] ** 2 * B[0, :4]) / r**3 + (
        dtheta_sin_B[1] + dphi_B[2]
    ) / (r * sine)
    return curl, divergence


def dipole_magnetic_residuals(field, grid, radii, *, derivative_step):
    """Differentiate B to check div(B)=0 and j cross B0=0.

    field(grid, radii) returns spherical (r,theta,phi) tesla values.
    B0 is an axial dipole; only its direction enters this check. Curl
    and divergence are in T/m. Ampere's law divides curl(B) by mu0 to
    obtain current density. See spherical_vector_derivatives for the
    independent stencil, probe restrictions and CPU boundary.
    """
    curl, divergence = spherical_vector_derivatives(
        field, grid, radii, derivative_step=derivative_step
    )
    theta = np.deg2rad(grid.theta)
    sine = np.sin(theta)
    direction = np.stack((2 * np.cos(theta), sine, np.zeros_like(sine)))
    direction /= np.linalg.norm(direction, axis=0)
    perpendicular = np.cross(curl.T, direction.T).T
    curl_norm = np.linalg.norm(curl)
    return {
        "derivative_step": float(derivative_step),
        "curl_T_per_m": curl,
        "divergence_T_per_m": divergence,
        "perpendicular_curl_T_per_m": perpendicular,
        "perpendicular_curl_relative": float(np.linalg.norm(perpendicular) / curl_norm)
        if curl_norm
        else None,
        "divergence_relative_to_curl": float(np.linalg.norm(divergence) / curl_norm)
        if curl_norm
        else None,
    }


def _footprint_coefficients(degrees, m, center, kind, *, schmidt=True):
    """Integrate a footprint profile times sin(theta)^m analytically.

    For alpha>0, its right-sided Legendre moment is
      int_c^1 (x-c)^(alpha-1) P_n(x) dx
        = Gamma(alpha)*n!/(n+alpha)! * (1-c)^alpha
          * P_n^(alpha,-alpha)(c).
    This follows by integrating the terminating hypergeometric series
    (DLMF 18.5.7). Reflection supplies the southern cap. Polynomial
    pieces complete |x-c| and (x-c)|x-c|, including their low modes.

    For m>0, expand (1-x²)^m d^m(P_n)/dx^m in ordinary Legendre
    functions using S_(m+1)=(1-x²)*S_m'+2*m*x*S_m. This retains the
    geomagnetic convention without the Condon--Shortley phase.
    SciPy special functions form an explicit CPU setup boundary.
    """
    n = np.asarray(degrees)
    k = np.arange(int(np.max(n)) + m + 1)

    def right(alpha, c):
        return (
            np.exp(gammaln(alpha) + gammaln(k + 1) - gammaln(k + alpha + 1))
            * (1 - c) ** alpha
            * eval_jacobi(k, alpha, -alpha, c)
        )

    if kind == 0:
        moments = 2 * right(2, center) + 2 * center * (k == 0) - 2 / 3 * (k == 1)
    elif kind == 1:
        moments = right(2.5, center) if center > 0 else (-1.0) ** k * right(2.5, -center)
    else:
        moments = (
            2 * right(3, center)
            - (2 / 3 + 2 * center**2) * (k == 0)
            + 4 * center / 3 * (k == 1)
            - 4 / 15 * (k == 2)
        )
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
    coefficients = integral * scale * (2 * n + 1) / (4 if m else 2)
    if not schmidt:
        # Convert Schmidt-normalized coefficients to Kompe's Langel
        # convention. No field or Fourier phase changes.
        S = np.exp(
            gammaln(2 * n + 1)
            - n * np.log(2)
            - gammaln(n + 1)
            + 0.5 * (np.log(2 if m else 1) - gammaln(n - m + 1) - gammaln(n + m + 1))
        )
        coefficients *= S
    return coefficients


def footprint_potential_traces(basis, degree, *, inner_radius, outer_radius):
    """Return continuation coefficients and actual potential gradients.

    The inner magnetic-potential jump u=[V]_I/a retains low SH and
    independent traces at each footprint mu_h=+/-sqrt(1-a/R):

        sin(theta)^abs(m) * phase(m*phi) *
        {|mu-mu_h|, (cap-side distance)_+^1.5,
         (mu-mu_h)*|mu-mu_h|}.

    Their gradients permit a jump, square-root cusp and slope jump in
    sheet current. All amplitudes remain independent dynamic variables;
    no conductance or FAC history specifies them. Values of a gradient
    exactly on its jump are not one-sided physical current traces.

    Remove low harmonics from each profile and normalize its retained
    H^1/2 seminorm. This changes coordinates, not the functions.
    The first returned array is their finite SH continuation. The
    callback returns the ACTUAL grad_Omega(u) array (2,Npoints,Nstate),
    including its untruncated tail. Do not replace it with the gradient
    of the continuation coefficients. Conversely, that exact boundary
    gradient does not make a truncated interior continuation exact.

    This is a diagnostic basis, not a complete singularity expansion or
    a validated gap discretization. Analytic Jacobi moments avoid an
    angular quadrature and permit a separate energy-tail calculation;
    that tail can matter even when one history barely changes.
    """
    degree = operator.index(degree)
    a, R = inner_radius, outer_radius
    if (
        not (0 < a < R < np.inf)
        or not basis.omits_constant_mode()
        or not max(basis.min_degree, basis.max_order) <= degree < basis.max_degree - 5
    ):
        raise ValueError("Use gap radii, low SH and at least six continuation tail degrees.")
    xp = get_array_module()
    n = xp.asarray(basis.n)
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    phases = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    low = np.flatnonzero(basis.n <= degree)
    parameters, columns = [], []
    c = np.sqrt(1 - a / R)
    for center in (c, -c):
        for kind in range(3):
            for phase in np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]:
                selected = np.flatnonzero(phases == phase)
                coefficients = xp.asarray(
                    _footprint_coefficients(
                        basis.n[selected],
                        abs(phase),
                        center,
                        kind,
                        schmidt=basis.schmidt_quasi_normalized,
                    )
                )
                full = take_linear_map((n.size,), selected).adjoint()(coefficients)
                removed = xp.where(n <= degree, full, 0)
                tail = full - removed
                scale = xp.sqrt(xp.sum(norms * n * tail**2))
                columns.append(tail / scale)
                parameters.append((center, kind, phase, removed, scale))
    continuation = xp.concatenate(
        (take_linear_map((n.size,), low).adjoint().to_matrix(), xp.stack(columns, axis=1)), axis=1
    )

    def gradient(grid):
        """Evaluate the declared trace gradients, not truncated SH."""
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        s, mu = xp.sin(theta), xp.cos(theta)
        G = basis.surface_gradient_array(grid, persist=False)
        tails = []
        for center, kind, phase, removed, scale in parameters:
            distance, m = mu - center, abs(phase)
            factor = xp.sin(m * phi) if phase < 0 else xp.cos(m * phi)
            derivative = m * xp.cos(m * phi) if phase < 0 else -m * xp.sin(m * phi)
            if kind == 0:
                f, df = xp.abs(distance), xp.sign(distance)
            elif kind == 1:
                cap = xp.maximum(np.sign(center) * distance, 0)
                f, df = cap**1.5, 1.5 * np.sign(center) * xp.sqrt(cap)
            else:
                f, df = distance * xp.abs(distance), 2 * xp.abs(distance)
            gt = ((m * mu * s ** (m - 1) * f if m else 0) - s ** (m + 1) * df) * factor
            gp = s ** (m - 1) * f * derivative if m else xp.zeros_like(s)
            tails.append((xp.stack((gt, gp)) - xp.einsum("cpn,n->cp", G, removed)) / scale)
        return xp.concatenate((G[..., low], xp.stack(tails, axis=-1)), axis=-1)

    return continuation, gradient


def footprint_potential_energy_tail(basis, degree, energy_degree, *, inner_radius, outer_radius):
    """Integrate the omitted normal-field energy without adding states.

    Return the inner-potential metric increment beyond basis.max_degree,
    through energy_degree, in footprint_potential_traces coordinates.
    Only the footprint/footprint block is nonzero: low harmonics
    are orthogonal to the tail. Outer-potential states must use retained
    SH; then their cross energy with these omitted modes is zero too.

    This is the positive magnetic energy of the SAME physical traces,
    not damping, regularization or a fitted metric. Exact coefficients
    permit large energy degrees without constructing a large SH basis,
    surface grid or additional evolving amplitudes. Refine energy_degree
    separately; one stable history does not bound the full metric error.
    """
    degree, energy_degree = operator.index(degree), operator.index(energy_degree)
    a, R = inner_radius, outer_radius
    if (
        not (0 < a < R < np.inf)
        or not basis.omits_constant_mode()
        or not max(basis.min_degree, basis.max_order) <= degree < basis.max_degree - 5
        or energy_degree <= basis.max_degree
    ):
        raise ValueError("Use gap radii, a footprint space and a larger energy degree.")
    xp = get_array_module()
    c = np.sqrt(1 - a / R)
    profiles = [(center, kind) for center in (c, -c) for kind in range(3)]
    phases = np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
    low_count = int(np.sum(basis.n <= degree))
    count = low_count + 6 * phases.size
    retained = np.arange(degree + 1, basis.max_degree + 1)
    high = np.arange(basis.max_degree + 1, energy_degree + 1)
    weights = xp.asarray(
        a**3
        / MU0
        * 4
        * np.pi
        / (2 * high + 1)
        * high
        / (2 * high + 1)
        * (high + 1 + high * (a / R) ** (2 * high + 1))
    )
    metric = xp.zeros((count, count))
    for m in range(basis.max_order + 1):
        values = []
        for center, kind in profiles:
            coefficients = _footprint_coefficients(retained, m, center, kind)
            scale = np.sqrt(np.sum(4 * np.pi / (2 * retained + 1) * retained * coefficients**2))
            values.append(_footprint_coefficients(high, m, center, kind) / scale)
        values = xp.asarray(np.column_stack(values))
        block = values.T @ (weights[:, None] * values)
        for phase in np.flatnonzero(abs(phases) == m):
            indices = low_count + np.arange(6) * phases.size + phase
            embedding = take_linear_map((count,), indices).adjoint().to_matrix()
            metric = metric + embedding @ block @ embedding.T
    return metric


def footprint_gradient_jumps(basis, degree, *, inner_radius, outer_radius):
    """Exact increasing-theta jumps of the inner potential gradient.

    Return (north/south, signed Fourier phase, trace coordinate) for
    [grad_Omega(u)_theta] in footprint_potential_traces coordinates.
    Phases are cosine 0..M followed by sine 1..M, as in that function.
    Only |mu-mu_h| has a derivative jump: it is +2*sin(theta_h)^(m+1)
    times its physical amplitude. The square-root and slope cusps
    have continuous first derivatives, and grad_phi(u) is continuous.

    This evaluates the actual one-sided limits, not nearby points or
    a truncated harmonic gradient. The Schmidt expression for the
    normalization is physical and applies to either SH convention.
    It is an interface diagnostic, not an imposed matching condition.
    """
    degree = operator.index(degree)
    a, R = inner_radius, outer_radius
    if (
        not 0 < a < R < np.inf
        or not basis.omits_constant_mode()
        or not (max(basis.min_degree, basis.max_order) <= degree < basis.max_degree - 5)
    ):
        raise ValueError("Use gap radii and a resolved mean-free footprint trace space.")
    xp = get_array_module()
    retained = np.arange(degree + 1, basis.max_degree + 1)
    phases = np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
    low_count = int(np.sum(basis.n <= degree))
    count = low_count + 6 * phases.size
    magnitudes = []
    for center in (np.sqrt(1 - a / R), -np.sqrt(1 - a / R)):
        row = []
        for m in abs(phases):
            coefficients = _footprint_coefficients(retained, m, center, 0)
            scale = np.sqrt(np.sum(4 * np.pi / (2 * retained + 1) * retained * coefficients**2))
            row.append(2 * (a / R) ** ((m + 1) / 2) / scale)
        magnitudes.append(row)
    indices = low_count + 3 * phases.size * np.arange(2)[:, None] + np.arange(phases.size)
    return xp.asarray(magnitudes)[..., None] * xp.asarray(np.arange(count) == indices[..., None])


def _logarithmic_moments(order, lower, upper):
    """Integrate shifted Legendre polynomials times log(c) on a panel.

    Return int_0^1 P_n(2t-1)*log(lower+(upper-lower)*t) dt.
    Endpoint moments are (-1)^(n+1)/(n(n+1)), n>0. Away from zero,
    integration by parts gives a difference of Legendre Q functions.
    Near a constant c use the equivalent hypergeometric expression
    from Rodrigues' formula: Q's recurrence then underflows, whereas
    the hypergeometric argument is <=1/2. These are the same moments,
    not a switch in the physical source or an endpoint cutoff.
    """
    n = np.arange(1, order)
    ratio = lower / upper
    if lower == 0:
        mean = np.log(upper) - 1
        tail = (-1.0) ** (n + 1) / (n * (n + 1))
    else:
        mean = np.log(upper) - 1 - ratio / (1 - ratio) * np.log(ratio)
        if ratio < 0.5:
            Q = lqmn(0, order, (1 + ratio) / (1 - ratio))[0][0]
            tail = (-1.0) ** n * (Q[n + 1] - Q[n - 1]) / (2 * n + 1)
        else:
            beta = 1 - ratio
            tail = (
                (-1.0) ** (n + 1)
                * np.exp(gammaln(n) + gammaln(n + 1) - gammaln(2 * n + 2))
                * beta**n
                * hyp2f1(n, n + 1, 2 * n + 2, beta)
            )
    return np.r_[mean, tail]


def dipole_current_log_coefficients(currents, basis, radii, *, coefficients=None):
    """Return the known cap contribution multiplying log(sqrt(1-r/R)).

    In the latitude current projection, the cap-endpoint numerator
    integrates as sqrt(r/R)*asinh(sqrt(r/(R-r))). Its logarithmic
    term is -sqrt(r/R)*log(c), c=sqrt((R-r)/R). Subtracting this
    KNOWN term before radial quadrature leaves a bounded numerator;
    log-weighted quadrature restores it. The source is not changed.
    Output is (Nr,Nsh,Ncurrent) in A/m², including Fourier phases
    and the same one-constraint current embedding as the full source.
    With coefficients shaped (Ncurrent,...), return (Nr,Nsh,...),
    contracting the cap endpoints before radial/SH expansion.
    """
    xp = get_array_module()
    r = xp.asarray(radii).reshape(-1)
    a, R = currents.inner_radius, currents.outer_radius
    c = xp.sqrt((R - r) / R)
    cosine = {pair: i for i, pair in enumerate(basis.cosine_index_pairs)}
    latitude = [cosine[(n, m)] for n, m in zip(basis.n, basis.m, strict=True)]
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    factor = xp.asarray((signed[:, None] == -currents.orders) * (np.pi * signed[:, None]))
    norms_N = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    endpoint = (a / R) ** (xp.asarray(abs(currents.orders))[:, None] / 2) * currents._polynomials(
        xp.asarray(-1.0), cap=True
    )[xp.asarray(abs(currents.orders))]
    coefficients = (
        xp.eye(currents.coefficient_count) if coefficients is None else xp.asarray(coefficients)
    )
    if coefficients.shape[:1] != (currents.coefficient_count,):
        raise ValueError("Coefficients must have leading axis Ncurrent.")
    batch = coefficients.shape[1:]
    raw = currents.embedding(coefficients).reshape(currents.raw_shape + (-1,))
    cap = xp.einsum("pk,spkb->spb", endpoint, raw[1:])
    cap = xp.einsum("np,spb->snb", factor, cap)
    result = xp.zeros((r.size, basis.coefficient_count, raw.shape[-1]))
    for region, sign in enumerate((1, -1)):
        grid = SphericalGrid(theta=xp.rad2deg(xp.arccos(sign * c)), phi=0)
        Y = basis.scalar_evaluation_array(grid, persist=False)[:, latitude]
        result = result - (
            xp.sqrt(r / R)[:, None, None]
            * Y[:, :, None]
            * cap[region][None]
            * (a**2 / (MU0 * r**3))[:, None, None]
            / norms_N[None, :, None]
        )
    return result.reshape((r.size, basis.coefficient_count) + batch)


def continuous_poloidal_coefficients(
    basis,
    current_coefficients,
    radii,
    *,
    inner_radius,
    outer_radius,
    quadrature_order,
    logarithmic_coefficients=None,
):
    """Integrate varying j_df into zero-normal poloidal B coefficients.

    current_coefficients(r) returns (Nr,Nsh,Ncurrent), in A/m², where
    j_h,df = j_df * rhat cross grad_Omega(Y). Return B_r and B_cf,
    each (Nr,Nsh,Ncurrent), in tesla. No new radial states are needed.

    Before adding harmonic images, the two Green branches are

        regular(r)   = -mu0/(2l+1) int_r^R (s/r)^(1-l) j_df(s) ds
        irregular(r) = -mu0/(2l+1) int_a^r (s/r)^(l+2) j_df(s) ds.

    Images set B_r=0 at both spheres. B_r=l(l+1)(regular+irregular)
    and B_cf=(l+1)*regular-l*irregular. This is the same continuous
    Green solution as the cell method, but quadrature samples the
    original current, not a midpoint approximation to another source.

    CPU geometry/Gaussian nodes are explicit setup. Contractions use xp.
    Split at each evaluation radius; use c=sqrt((R-r)/R) on BOTH sides.
    This resolves the cap projection's endpoint logarithm uniformly as
    the observation point approaches R, without sampling the singular
    endpoint or moving it. Quadrature error, angular truncation and
    interface convergence remain separate checks. Differentiation must
    converge to the continuous solution; finite quadrature is not an
    exact locally force-free field representation. If the source has
    a known logarithmic term, logarithmic_coefficients(r) supplies its
    amplitude multiplying log(c), with the same shape as the source.
    Subtract it at the samples and restore its integral with exact
    logarithmic Legendre moments. The callback still supplies the FULL
    original current; subtraction is numerical integration, not physics.
    Accumulate the same quadrature in bounded source-radius batches;
    do not retain a quadrature-by-harmonic-by-current temporary.
    """
    a, R = inner_radius, outer_radius
    radii = np.atleast_1d(np.asarray(radii, dtype=float))
    order = operator.index(quadrature_order)
    if (
        not (0 < a < R < np.inf)
        or not basis.omits_constant_mode()
        or radii.ndim != 1
        or not radii.size
        or np.any(~np.isfinite(radii) | (radii < a) | (radii > R))
        or order < 1
    ):
        raise ValueError("Use mean-free harmonics, gap radii and a positive quadrature order.")
    nodes, weights = roots_legendre(order)
    t, w = (nodes + 1) / 2, weights / 2
    legendre = eval_legendre(np.arange(order)[:, None], nodes[None])
    all_radii, inverse = np.unique(np.r_[a, R, radii], return_inverse=True)
    branches = []
    for r in all_radii:
        source_nodes, source_weights, log_weights = [], [], []
        for lo, hi in ((a, r), (r, R)):
            if hi == lo:
                source_nodes.append(np.empty(0))
                source_weights.append(np.empty(0))
                log_weights.append(np.empty(0))
            else:
                c_lo, c_hi = np.sqrt((R - hi) / R), np.sqrt((R - lo) / R)
                c = c_lo + (c_hi - c_lo) * t
                source_nodes.append(R - R * c**2)
                jacobian = 2 * R * c * (c_hi - c_lo)
                source_weights.append(jacobian * w)
                if logarithmic_coefficients is not None:
                    moments = _logarithmic_moments(order, c_lo, c_hi)
                    log_weights.append(
                        jacobian * w * (((2 * np.arange(order) + 1) * moments) @ legendre)
                    )
        samples = np.concatenate(source_nodes)
        weights = np.concatenate(source_weights)
        if logarithmic_coefficients is not None:
            log_weights = np.concatenate(log_weights)
        field = None
        for first in range(0, samples.size, 8):
            part = slice(first, first + 8)
            radii_sampled = samples[part]
            values = current_coefficients(radii_sampled)
            xp = get_array_module(values)
            values = xp.asarray(values)
            if values.ndim != 3 or values.shape[:2] != (
                radii_sampled.size,
                basis.coefficient_count,
            ):
                raise ValueError("current_coefficients must return (Nr,Nsh,Ncurrent).")
            if logarithmic_coefficients is not None:
                amplitude = xp.asarray(logarithmic_coefficients(radii_sampled))
                if amplitude.shape != values.shape:
                    raise ValueError("Logarithmic coefficients must have the source's shape.")
                log_c = xp.asarray(np.log(np.sqrt((R - radii_sampled) / R)))
                values = (
                    xp.asarray(weights[part])[:, None, None]
                    * (values - log_c[:, None, None] * amplitude)
                    + xp.asarray(log_weights[part])[:, None, None] * amplitude
                )
            else:
                values = xp.asarray(weights[part])[:, None, None] * values
            n = xp.asarray(basis.n)
            upper = xp.asarray(first + np.arange(radii_sampled.size) >= source_nodes[0].size)
            ratio = xp.asarray(radii_sampled[:, None] / r)
            # Each branch only uses its decaying kernel. Setting the
            # inactive argument to one avoids forming a growing power
            # that would overflow before multiplication by zero.
            regular = xp.where(upper[:, None], ratio, 1) ** (1 - n) * upper[:, None]
            irregular = xp.where(~upper[:, None], ratio, 1) ** (n + 2) * ~upper[:, None]
            contribution = (
                -MU0
                / (2 * n[:, None] + 1)
                * xp.einsum("srn,rnk->snk", xp.stack((regular, irregular)), values)
            )
            field = contribution if field is None else field + contribution
        branches.append(field)
    n = xp.asarray(basis.n)[:, None]
    inner = branches[inverse[0]].sum(axis=0)
    outer = branches[inverse[1]].sum(axis=0)
    A, B = (a / R) ** (n - 1), (a / R) ** (n + 2)
    inner_image = (A * outer - inner) / (1 - A * B)
    outer_image = (B * inner - outer) / (1 - A * B)
    # Apply the harmonic images one radius at a time, reusing the
    # retained table storage rather than several volume-sized copies.
    for i, r in enumerate(all_radii):
        regular = branches[i][0] + (r / R) ** (n - 1) * outer_image
        irregular = branches[i][1] + (a / r) ** (n + 2) * inner_image
        branches[i] = xp.stack(
            (n * (n + 1) * (regular + irregular), (n + 1) * regular - n * irregular)
        )
    return tuple(xp.stack([branches[i][part] for i in inverse[2:]]) for part in (0, 1))


def poloidal_green_table(
    basis, current_coefficients, radii, *, quadrature_order, logarithmic_coefficients=None
):
    """Accumulate the two radial Green integrals on a table's panels.

    radii are strictly increasing nodes from the inner to the outer
    sphere. Sample the ORIGINAL j_df once per Gaussian point per panel,
    not once per whole-gap integral per output radius. The inward and
    outward branches propagate with bounded powers of radius ratios.
    Apply the same zero-normal harmonic images as the independent
    continuous_poloidal_coefficients evaluator. No field interpolation,
    fitted current, extra magnetic state or regularization enters.

    quadrature_order is PER PANEL, unlike the direct evaluator's
    whole-branch order. Use the same c=sqrt(1-r/R) coordinate and
    analytic logarithmic moments. The optional logarithmic callback
    returns the known log(c) amplitude, not a modified source.
    Both callbacks return (Nr,Nsh,Ncurrent) in A/m²; harmonic subsets
    are allowed. Return two (Nr,Nsh,Ncurrent) arrays, B_r and B_cf.
    CPU quadrature setup and backend-neutral contractions are explicit.
    """
    nodes = np.asarray(radii, dtype=float)
    order = operator.index(quadrature_order)
    if (
        nodes.ndim != 1
        or nodes.size < 2
        or np.any(~np.isfinite(nodes))
        or nodes[0] <= 0
        or np.any(np.diff(nodes) <= 0)
        or not basis.omits_constant_mode()
        or order < 1
    ):
        raise ValueError(
            "Use increasing positive boundary-inclusive radii and mean-free harmonics."
        )
    a, R = nodes[[0, -1]]
    z, w = roots_legendre(order)
    t, w = (z + 1) / 2, w / 2
    legendre = eval_legendre(np.arange(order)[:, None], z[None])
    regular, irregular = [], []
    for lo, hi in zip(nodes[:-1], nodes[1:], strict=True):
        c_lo, c_hi = np.sqrt((R - hi) / R), np.sqrt((R - lo) / R)
        c = c_lo + (c_hi - c_lo) * t
        r = R * (1 - c**2)
        jacobian = 2 * R * c * (c_hi - c_lo)
        values = current_coefficients(r)
        xp = get_array_module(values)
        values = xp.asarray(values)
        if values.ndim != 3 or values.shape[:2] != (order, basis.coefficient_count):
            raise ValueError("current_coefficients must return (Nr,Nsh,Ncurrent).")
        if logarithmic_coefficients is not None:
            amplitude = xp.asarray(logarithmic_coefficients(r))
            if amplitude.shape != values.shape:
                raise ValueError("Logarithmic amplitudes must have the source shape.")
            moments = _logarithmic_moments(order, c_lo, c_hi)
            log_weights = jacobian * w * (((2 * np.arange(order) + 1) * moments) @ legendre)
            values = (
                xp.asarray(jacobian * w)[:, None, None]
                * (values - xp.asarray(np.log(c))[:, None, None] * amplitude)
                + xp.asarray(log_weights)[:, None, None] * amplitude
            )
        else:
            values = xp.asarray(jacobian * w)[:, None, None] * values
        n = xp.asarray(basis.n)
        kernels = xp.stack(
            ((xp.asarray(r[:, None] / lo)) ** (1 - n), (xp.asarray(r[:, None] / hi)) ** (n + 2))
        )
        cell = -MU0 / (2 * n[:, None] + 1) * xp.einsum("srn,rnk->snk", kernels, values)
        regular.append(cell[0])
        irregular.append(cell[1])
    n = xp.asarray(basis.n)[:, None]
    regular.append(xp.zeros_like(regular[0]))
    irregular.insert(0, xp.zeros_like(irregular[0]))
    for i, ratio in enumerate(nodes[:-1] / nodes[1:]):
        irregular[i + 1] = irregular[i + 1] + ratio ** (n + 2) * irregular[i]
    for i in range(len(nodes) - 2, -1, -1):
        regular[i] = regular[i] + (nodes[i] / nodes[i + 1]) ** (n - 1) * regular[i + 1]
    inner, outer = regular[0], irregular[-1]
    A, B = (a / R) ** (n - 1), (a / R) ** (n + 2)
    inner_image = (A * outer - inner) / (1 - A * B)
    outer_image = (B * inner - outer) / (1 - A * B)
    for i, r in enumerate(nodes):
        positive = regular[i] + (r / R) ** (n - 1) * outer_image
        negative = irregular[i] + (a / r) ** (n + 2) * inner_image
        regular[i] = n * (n + 1) * (positive + negative)
        irregular[i] = (n + 1) * positive - n * negative
    return xp.stack(regular), xp.stack(irregular)


def poloidal_field_interpolator(basis, radii, radial, tangential, *, degree=3):
    """Tabulate one solenoidal field, not its components independently.

    The Green integrals can be expensive at every ribbon/energy point.
    Interpolate the radial flux S=r²*B_r/[l(l+1)] with Hermite
    polynomials, using its known derivative S'=r*B_cf. Evaluate B_r
    and B_cf from that SAME flux polynomial. Consequently magnetic
    divergence remains zero, including distributionally across panels;
    both field components and their boundary values are continuous.

    This is an explicitly approximate evaluation of the continuous
    Green field. Refining the table and comparing off-node values with
    direct integration is essential; interpolation does not preserve
    its exact curl or validate the force-free model. Nodes carry no
    dynamical amplitudes. No smoothing, extrapolation or extra boundary
    condition is applied. Coefficient arrays use (Nr,Nsh,...) and may
    retain any trailing field/batch axes. Geometry is CPU setup and
    interpolation arithmetic stays on the configured array backend.
    degree=3 uses the interval's two endpoints. degree=5 uses those
    endpoints and the neighbour nearest the cell centre. Fix it on each
    interval, so both S and S' remain continuous. This changes only
    interpolation accuracy, not the source or the evolving coordinates.
    """
    nodes = np.asarray(radii, dtype=float)
    xp = get_array_module(radial, tangential)
    radial, tangential = xp.asarray(radial), xp.asarray(tangential)
    if (
        nodes.ndim != 1
        or nodes.size < 2
        or np.any(~np.isfinite(nodes))
        or nodes[0] <= 0
        or np.any(np.diff(nodes) <= 0)
        or radial.shape != tangential.shape
        or radial.shape[:2] != (nodes.size, basis.coefficient_count)
        or not basis.omits_constant_mode()
        or degree not in (3, 5)
        or (degree == 5 and nodes.size < 3)
    ):
        raise ValueError(
            "Use increasing radii, matching mean-free (Nr,Nsh,...) arrays, "
            "and Hermite degree 3 or 5 (at least three nodes for degree 5)."
        )
    trailing = (1,) * (radial.ndim - 2)
    n = xp.asarray(basis.n).reshape((1, -1) + trailing)
    r = xp.asarray(nodes).reshape((-1, 1) + trailing)
    flux, derivative = r**2 * radial / (n * (n + 1)), r * tangential
    if degree == 5:
        cells = np.arange(nodes.size - 1)
        centres = (nodes[:-1] + nodes[1:]) / 2
        left_distance = centres - nodes[np.maximum(cells - 1, 0)]
        right_distance = nodes[np.minimum(cells + 2, nodes.size - 1)] - centres
        starts = np.clip(cells - (left_distance <= right_distance), 0, nodes.size - 3)

    def evaluate(radii):
        points = np.atleast_1d(np.asarray(radii, dtype=float))
        if points.ndim != 1 or np.any(
            ~np.isfinite(points) | (points < nodes[0]) | (points > nodes[-1])
        ):
            raise ValueError("Evaluation radii must lie within the tabulated interval.")
        index = np.minimum(np.searchsorted(nodes, points, side="right") - 1, nodes.size - 2)
        if degree == 5:
            # A fixed three-node stencil per interval: no switching
            # inside a cell, which would break flux continuity.
            ids = starts[index, None] + np.arange(3)
            h = (nodes[index + 1] - nodes[index])[:, None]
            local = (nodes[ids] - nodes[index, None]) / h
            delta = (points[:, None] - nodes[ids]) / h
            others = np.array([[1, 2], [0, 2], [0, 1]])
            gaps = local[:, :, None] - local[:, others]
            denominator = gaps.prod(axis=-1)
            L = delta[:, others].prod(axis=-1) / denominator
            L_prime = delta[:, others].sum(axis=-1) / denominator
            slope = (1 / gaps).sum(axis=-1)
            H = (1 - 2 * delta * slope) * L**2
            K = h * delta * L**2
            dH = (-2 * slope * L**2 + 2 * (1 - 2 * delta * slope) * L * L_prime) / h
            dK = L**2 + 2 * delta * L * L_prime
            values, slopes = flux[ids], derivative[ids]
            S = xp.einsum("pi,pi...->p...", xp.asarray(H), values)
            S += xp.einsum("pi,pi...->p...", xp.asarray(K), slopes)
            D = xp.einsum("pi,pi...->p...", xp.asarray(dH), values)
            D += xp.einsum("pi,pi...->p...", xp.asarray(dK), slopes)
            r = xp.asarray(points).reshape((-1, 1) + trailing)
            return n * (n + 1) * S / r**2, D / r
        h = xp.asarray(nodes[index + 1] - nodes[index]).reshape((-1, 1) + trailing)
        t = xp.asarray((points - nodes[index]) / np.diff(nodes)[index]).reshape((-1, 1) + trailing)
        S0, S1, D0, D1 = flux[index], flux[index + 1], derivative[index], derivative[index + 1]
        # One Hermite flux and its analytic derivative, in physical r.
        S = (1 - t) ** 2 * ((1 + 2 * t) * S0 + h * t * D0) + t**2 * (
            (3 - 2 * t) * S1 + h * (t - 1) * D1
        )
        D = 6 * t * (1 - t) * (S1 - S0) / h + (1 - t) * (1 - 3 * t) * D0 + t * (3 * t - 2) * D1
        r = xp.asarray(points).reshape((-1, 1) + trailing)
        return n * (n + 1) * S / r**2, D / r

    return evaluate


def boundary_poloidal_coefficients(
    basis,
    current_coefficients,
    *,
    inner_radius,
    outer_radius,
    quadrature_order,
    logarithmic_coefficients=None,
):
    """Stream the continuous Green field at a and R, with zero normal B.

    Return B_cf with shape (2,Nsh,Ncurrent), inner sphere first.
    Both endpoint Green integrals use the SAME radial samples; consume
    each source once rather than retaining Nr*Nsh*Ncurrent values.
    These are the endpoint formulas of continuous_poloidal_coefficients,
    not a different reconstruction or a volume interpolation table.
    Source callbacks and logarithmic integration have the same units
    and contract as that function. The boundary field and its derivative
    still require angular and radial convergence checks.
    """
    a, R = inner_radius, outer_radius
    if not 0 < a < R < np.inf or not basis.omits_constant_mode():
        raise ValueError("Use mean-free harmonics and positive increasing radii.")
    nodes, weights = roots_legendre(operator.index(quadrature_order))
    t, weights = (nodes + 1) / 2, weights / 2
    cmax = np.sqrt((R - a) / R)
    c = cmax * t
    radii, jacobian = R - R * c**2, 2 * R * c * cmax
    if logarithmic_coefficients is not None:
        degrees = np.arange(nodes.size)
        moments = _logarithmic_moments(nodes.size, 0, cmax)
        log_weights = (
            jacobian
            * weights
            * (((2 * degrees + 1) * moments) @ eval_legendre(degrees[:, None], nodes[None]))
        )
    result = None
    for i, radius in enumerate(radii):
        source = current_coefficients(np.array([radius]))
        xp = get_array_module(source)
        source = xp.asarray(source)
        if source.ndim != 3 or source.shape[:2] != (1, basis.coefficient_count):
            raise ValueError("current_coefficients must return (Nr,Nsh,Ncurrent).")
        source = source[0]
        if logarithmic_coefficients is None:
            weighted = jacobian[i] * weights[i] * source
        else:
            amplitude = xp.asarray(logarithmic_coefficients(np.array([radius])))[0]
            if amplitude.shape != source.shape:
                raise ValueError("Logarithmic coefficients must match the source.")
            weighted = (
                jacobian[i] * weights[i] * (source - np.log(c[i]) * amplitude)
                + log_weights[i] * amplitude
            )
        n = xp.asarray(basis.n)[:, None]
        A, B = (a / R) ** (n - 1), (a / R) ** (n + 2)
        lower, upper = (radius / a) ** (1 - n), (radius / R) ** (n + 2)
        # Harmonic images impose Br=0 at both spheres. Their endpoint
        # tangential kernels simplify before numerical integration.
        contribution = (
            -MU0 * xp.stack((lower - A * upper, B * lower - upper)) / (1 - A * B) * weighted
        )
        result = contribution if result is None else result + contribution
    return result


def prepare_current_layer_field(
    currents,
    *,
    grazing_orders=(),
    current_indices=None,
    flux_order=32,
    surface_order=160,
    image_order=64,
    image_degree=192,
    reflections=12,
    cache_size=256,
):
    """Direct Neumann current field for volume ribbons and energy.

    Return field(grid,radii), a LinearMap from volume, paired-sheet,
    then grazing coordinates (tesla) to spherical (r,theta,phi) B.
    current_indices selects an ordered subset of that input space;
    only its required currents and Fourier phase partners are built.
    Omitting it retains the complete current space.
    The same direct flux layers and nearest Kelvin images are used
    throughout the shell. This volume quadrature is NOT a stable
    singular boundary-trace formula: near sheet/sphere junctions its
    derivatives suffer severe cancellation. For boundary work use
    prepare_current_boundary_field's trace of the same Neumann field,
    and qualify volume/trace agreement independently. Direct boundary
    evaluation remains available for diagnosing that error, not as a
    release-qualified substitute for the trace formula.

    Axisymmetric fields remain analytic. In nonaxisymmetric grazing
    modes, include BOTH their volume current and terminating sheets.
    Fourier rotation reuses each distinct (theta,r) calculation across
    longitude, without interpolation or a longitude truncation. Retain
    up to cache_size evaluation points across calls: states, rates and
    changed conductances share the magnetic setup. Keys use exact
    coordinates and backend; geometry, current space and quadrature
    belong to the evaluator, not a global cache. Prepare a new evaluator
    when they change. cache_size=0 disables reuse for a cold check.
    Cached arrays stay on their numerical backend. CPU geometry setup is
    explicit; array arithmetic is backend-native.
    This is experimental reconstruction, not production acceptance.
    """
    orders = np.asarray(currents.orders)
    grazing = np.asarray(grazing_orders, dtype=int)
    if grazing.ndim != 1 or len(np.unique(grazing)) != len(grazing):
        raise ValueError("Use distinct signed grazing Fourier orders.")
    if any(order not in orders for order in grazing):
        raise ValueError("The current space must resolve every grazing Fourier order.")
    embedding = np.asarray(currents.embedding.to_matrix())
    raw_phase = np.broadcast_to(orders[None, :, None], currents.raw_shape).ravel()
    volume_phase = raw_phase[np.argmax(abs(embedding), axis=0)]
    if np.any(embedding * (raw_phase[:, None] != volume_phase)):
        raise ValueError("Fourier reuse requires unmixed current phases.")
    signed = np.r_[volume_phase, orders, grazing]
    mate = np.arange(signed.size)
    for offset, phases in (
        (0, volume_phase),
        (len(volume_phase), orders),
        (len(volume_phase) + len(orders), grazing),
    ):
        for m in np.unique(abs(phases)):
            if m == 0:
                continue
            cos, sin = np.flatnonzero(phases == m), np.flatnonzero(phases == -m)
            if cos.size != sin.size:
                raise ValueError("Supply both real Fourier phases for each grazing order.")
            mate[offset + cos], mate[offset + sin] = offset + sin, offset + cos
    selected = np.arange(signed.size) if current_indices is None else np.asarray(current_indices)
    if selected.ndim != 1 or not selected.size:
        raise ValueError("Select a nonempty vector of current coordinate indices.")
    # Use the ordinary selection contract (including repeated indices).
    selected = np.asarray(take_linear_map((signed.size,), selected)(np.arange(signed.size)))
    required = np.union1d(selected, mate[selected])
    k, nj = len(volume_phase), len(orders)
    volume_indices = required[required < k]
    paired_orders = orders[required[(required >= k) & (required < k + nj)] - k]
    grazing = grazing[required[required >= k + nj] - k - nj]
    nonzero = np.flatnonzero(grazing)
    extra = (
        grazing_volume_current_coordinates(currents, grazing[nonzero]) if nonzero.size else None
    )
    # Grazing modes include a volume current as well as two half-sheets.
    # These may be needed even without a requested volume column.
    volume_needed = volume_indices
    if extra is not None:
        volume_needed = np.union1d(
            volume_needed, np.flatnonzero(np.any(np.asarray(extra), axis=1))
        )
        extra = extra[volume_needed]
    volume_columns = np.searchsorted(volume_needed, volume_indices)
    selected_columns = np.searchsorted(required, selected)
    mate_columns = np.searchsorted(required, mate[selected])
    signed = signed[selected]
    cache_size = operator.index(cache_size)
    cache = BoundedCache(cache_size) if cache_size else None
    settings = dict(
        flux_order=flux_order,
        surface_order=surface_order,
        image_order=image_order,
        image_degree=image_degree,
        reflections=reflections,
    )
    sheet_settings = {name: value for name, value in settings.items() if name != "flux_order"}
    a, R = currents.inner_radius, currents.outer_radius

    def field(grid, radii):
        xp, backend = get_array_module(), get_backend()
        radius = np.broadcast_to(np.asarray(radii), (grid.size,))
        meridians, inverse = np.unique(
            np.column_stack((grid.theta, radius)), axis=0, return_inverse=True
        )
        keys = [(backend, theta, r) for theta, r in meridians]
        pieces = [None if cache is None else cache.get(key) for key in keys]
        missing = np.array([i for i, value in enumerate(pieces) if value is None], dtype=int)
        for first in range(0, missing.size, 24):
            indices = missing[first : first + 24]
            theta, r = meridians[indices].T
            points = SphericalGrid(theta=theta, phi=0)
            volume = (
                dipole_current_layer_field_operator(
                    currents, points, r, current_indices=volume_needed, **settings
                ).to_array()
                if volume_needed.size
                else xp.zeros((3, points.size, 0))
            )
            t = xp.deg2rad(xp.asarray(theta))
            p = xp.zeros_like(t)
            rho = xp.asarray(r / a)
            parts = [volume[..., volume_columns]]
            if 0 in paired_orders:
                parts.append(_junction_toroidal_field(np.array([0]), t, p, rho, R / a))
            if np.any(paired_orders):
                parts.append(
                    junction_double_layer_field_operator(
                        paired_orders[paired_orders != 0],
                        points,
                        r,
                        inner_radius=a,
                        outer_radius=R,
                        split_at_points=True,
                        **sheet_settings,
                    ).to_array()
                )
            if grazing.size:
                columns = []
                if nonzero.size:
                    value = volume @ extra
                    for hemisphere in (1, -1):
                        value = (
                            value
                            - hemisphere
                            * junction_double_layer_field_operator(
                                grazing[nonzero],
                                points,
                                r,
                                inner_radius=a,
                                outer_radius=R,
                                hemisphere=hemisphere,
                                split_at_points=True,
                                **sheet_settings,
                            ).to_array()
                        )
                for j, order in enumerate(grazing):
                    columns.append(
                        grazing_toroidal_field(np.array([0]), t, p, rho, R / a)
                        if order == 0
                        else value[
                            ..., np.searchsorted(nonzero, j) : np.searchsorted(nonzero, j) + 1
                        ]
                    )
                parts.append(xp.concatenate(columns, axis=-1))
            values = xp.concatenate(parts, axis=-1)
            for column, index in enumerate(indices):
                value = values[:, column]
                if cache is not None:
                    # A view would retain the entire setup batch.
                    value = value.copy()
                    cache.store(keys[index], value)
                pieces[index] = value
        zero = xp.stack(pieces, axis=1)[:, inverse]
        phase = xp.deg2rad(xp.asarray(grid.phi))[:, None] * xp.asarray(abs(signed))
        values = zero[..., selected_columns] * xp.cos(phase)
        values = values + zero[..., mate_columns] * xp.asarray(-np.sign(signed)) * xp.sin(phase)
        return as_linear_map(values, input_shape=(signed.size,))

    return field


def current_field_energy(
    field, currents, radial_edges, *, angular_order, radial_order, coefficients=None
):
    """Integrate B.T B/mu0 using the same field as the load and ribbons.

    Positive dipole quadrature splits the cap and closed regions. No
    component, volume/sheet cross term, tail or mode is discarded.
    Optional (Ncurrent,Nfields) coordinates contract before the Gram;
    omitted coordinates assemble the full current-energy matrix.
    This form needs independent quadrature refinement, especially near
    singular traces. Positivity alone is not convergence evidence.
    """
    edges = np.asarray(radial_edges)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.isfinite(edges).all()
        or edges[0] != currents.inner_radius
        or edges[-1] != currents.outer_radius
        or np.any(np.diff(edges) <= 0)
        or min(angular_order, radial_order) < 1
    ):
        raise ValueError("Use positive quadrature orders and increasing panels spanning the gap.")
    metric = None
    for radius, dr, grid in _dipole_energy_quadrature(
        edges, currents.max_order, angular_order, radial_order
    ):
        # Keep each latitude's longitude samples together for exact
        # Fourier reuse in the field evaluator.
        batch = 24 * (2 * currents.max_order + 1)
        for first in range(0, grid.size, batch):
            part = slice(first, first + batch)
            points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
            B = field(points, radius)
            values = B.to_array() if coefficients is None else B(coefficients)
            if values.ndim != 3:
                raise ValueError("Use (Ncurrent,Nfields) coordinates for an energy Gram.")
            xp = get_array_module(values)
            weight = radius**2 * dr / MU0 * xp.asarray(grid.area_weights[part])
            weighted = (xp.sqrt(weight)[None, :, None] * values).reshape(-1, values.shape[-1])
            contribution = weighted.T @ weighted
            metric = contribution if metric is None else metric + contribution
    return metric


def longitude_components(values, signed):
    """Cosine/sine vector amplitudes from one meridian and paired modes.

    Longitude derivatives exchange scalar cosine and sine phases.
    Retain that exchange for every physical vector component; a
    coordinate labelled cosine need not produce a cosine component.
    values has shape (component,point,coordinate).
    """
    xp = get_array_module(values)
    groups, cosine, sine = [], [], []
    for m in range(int(abs(signed).max()) + 1):
        ids = np.flatnonzero(abs(signed) == m)
        groups.append(ids)
        cosine.append(values[..., ids])
        if m == 0:
            sine.append(xp.zeros_like(cosine[-1]))
            continue
        positive, negative = np.flatnonzero(signed[ids] > 0), np.flatnonzero(signed[ids] < 0)
        if positive.size != negative.size:
            raise ValueError("Both real phases must share the same coordinate order.")
        mate = np.empty(ids.size, dtype=int)
        mate[positive], mate[negative] = negative, positive
        sine.append(cosine[-1][..., mate] * xp.asarray(np.where(signed[ids] > 0, -1, 1)))
    return groups, cosine, sine


def continuous_current_energy(
    currents,
    basis,
    poloidal_coefficients,
    radial_edges,
    *,
    source_order,
    angular_order,
    radial_order,
    grazing_orders=(),
    coefficients=None,
):
    """Integrate a common magnetic Gram of currents and the junction.

    Coordinates are volume-current coefficients followed by one paired
    sheet amplitude per signed Fourier order, then explicitly supplied
    independent grazing modes, all in tesla. Toroidal fields
    use the direct latitude Green function; poloidal volume fields use
    the supplied (B_r,B_cf) evaluator. The junction uses its canonical
    solenoidal reconstruction at the SAME SH degree. Each sector is a
    single positive Gram, including its volume/sheet cross terms.
    Optional coefficients (Ncurrent,Nfields), or a LinearMap, select
    fields before quadrature and return their small Gram. It measures
    the same form without a full matrix for a frozen-state audit.
    Longitude products are integrated analytically at one meridian;
    both real phases and every vector component are retained.

    radial_edges split positive energy quadrature; they do not define
    a piecewise constant source or add dynamical degrees of freedom.
    Refine energy quadrature separately from source integration and
    field tabulation. A positive Gram is not an accuracy certificate.
    This experimental counterpart to junction_coupled_energy_matrix
    intentionally does not alter the production DipoleGap assembly.
    """
    xp = get_array_module()
    a, R = currents.inner_radius, currents.outer_radius
    edges = np.asarray(radial_edges)
    if (
        edges.ndim != 1
        or edges.size < 2
        or edges[0] != a
        or edges[-1] != R
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Energy panels must span the gap with increasing radii.")
    N = xp.asarray(basis.n * (basis.n + 1))
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / N
    grazing_orders = np.asarray(grazing_orders, dtype=int)
    count = currents.coefficient_count + currents.orders.size + grazing_orders.size
    raw_phase = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    embedding = np.asarray(currents.embedding.to_matrix())
    volume_phase = raw_phase[np.argmax(abs(embedding), axis=0)]
    if np.any(embedding * (raw_phase[:, None] != volume_phase)):
        raise ValueError("Analytic longitude integration requires unmixed real phases.")
    signed = np.r_[volume_phase, currents.orders, grazing_orders]
    if coefficients is not None:
        coefficients = as_linear_map(coefficients)
        if coefficients.output_shape != (count,) or len(coefficients.input_shape) != 1:
            raise ValueError("Use (Ncurrent,Nfields) current coordinates.")
        count = coefficients.input_shape[0]
    metric = xp.zeros((count, count))
    for radius, dr, grid in _dipole_energy_quadrature(edges, 0, angular_order, radial_order):
        for start in range(0, grid.size, 512):
            part = slice(start, start + 512)
            points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
            volume = currents.toroidal_field_operator(
                points, radius, quadrature_order=source_order
            ).to_array()[1:]
            theta, phi = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
            sheet = _junction_toroidal_field(
                currents.orders, theta, phi, xp.full(points.size, radius / a), R / a
            )[1:]
            weight = radius**2 * dr / MU0 * xp.asarray(grid.area_weights[part])
            field = xp.concatenate((volume, sheet), axis=-1)
            if grazing_orders.size:
                grazing = grazing_toroidal_field(
                    grazing_orders, theta, phi, xp.full(points.size, radius / a), R / a
                )[1:]
                field = xp.concatenate((field, grazing), axis=-1)
            groups, cosine, sine = longitude_components(field, signed)
            for m, ids in enumerate(groups):
                C, S = cosine[m], sine[m]
                if coefficients is not None:
                    selected = take_linear_map(coefficients.output_shape, ids) @ coefficients
                    C, S = (
                        xp.moveaxis(selected.adjoint()(xp.moveaxis(value, -1, 0)), 0, -1)
                        for value in (C, S)
                    )
                columns = C.shape[-1]
                w = xp.sqrt(weight * (1 if m == 0 else 0.5))[None, :, None]
                C, S = (w * C).reshape(-1, columns), (w * S).reshape(-1, columns)
                block = C.T @ C + S.T @ S
                if coefficients is not None:
                    metric = metric + block
                elif hasattr(metric, "at"):
                    metric = metric.at[np.ix_(ids, ids)].add(block)
                else:
                    metric[np.ix_(ids, ids)] += block

        radial, tangential = poloidal_coefficients(np.asarray([radius]))
        selected, value, derivative, angular, phase = _junction_neumann_coefficients(
            basis, currents.orders, xp.asarray([radius / a]), R / a, source_order
        )
        synthesis = take_linear_map((basis.coefficient_count,), selected).adjoint()
        radial = xp.concatenate((radial[0], synthesis(-derivative[0, :, None] * phase)), axis=1)
        tangential = xp.concatenate(
            (tangential[0], synthesis((angular[0] - a / radius * value[0])[:, None] * phase)),
            axis=1,
        )
        if grazing_orders.size:
            extra_radial, extra_tangential = grazing_poloidal_coefficients(
                basis,
                grazing_orders,
                xp.asarray([radius]),
                inner_radius=a,
                outer_radius=R,
                quadrature_order=source_order,
            )
            radial = xp.concatenate((radial, extra_radial[0]), axis=1)
            tangential = xp.concatenate((tangential, extra_tangential[0]), axis=1)
        if coefficients is not None:
            radial, tangential = (
                coefficients.adjoint()(value.T).T for value in (radial, tangential)
            )
        weight = radius**2 * dr / MU0 * norms
        weighted = xp.concatenate(
            (xp.sqrt(weight)[:, None] * radial, xp.sqrt(weight * N)[:, None] * tangential)
        )
        metric = metric + weighted.T @ weighted
    return metric


def main(argv=None):
    """Build a Green table for explicitly supplied dipole geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inner-radius", type=float, required=True)
    parser.add_argument("--outer-radius", type=float, required=True)
    parser.add_argument("--dipole-moment", type=float, required=True)
    parser.add_argument("--degree", type=int, default=384)
    parser.add_argument("--max-order", type=int, default=1)
    parser.add_argument("--current-degree", type=int, default=24)
    parser.add_argument(
        "--fourier-order",
        type=int,
        help="Prepare only this invariant |m| current sector, retaining both real phases; not a full-space table.",
    )
    parser.add_argument("--panels", type=int, default=128)
    parser.add_argument("--green-order", type=int, default=64)
    parser.add_argument("--source-order", type=int, default=400)
    parser.add_argument(
        "--boundary-only",
        action="store_true",
        help="Stream a and R only; this file is not a volume field table.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.panels < 1:
        parser.error("Use a positive number of radial panels.")
    if args.fourier_order is not None and not 0 <= args.fourier_order <= args.max_order:
        parser.error("Resolve the selected nonnegative Fourier order.")
    with backend_context("numpy"):
        basis = SHBasis(args.degree, args.max_order)
        currents = DipoleCurrentBasis(
            args.current_degree,
            args.max_order,
            inner_radius=args.inner_radius,
            outer_radius=args.outer_radius,
            dipole_moment=args.dipole_moment,
        )
        coordinates = None
        selection = {}
        if args.fourier_order is not None:
            phases = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
            embedding = currents.embedding.to_matrix()
            signed = phases[np.argmax(abs(embedding), axis=0)]
            indices = np.flatnonzero(abs(signed) == args.fourier_order)
            coordinates = take_linear_map((currents.coefficient_count,), indices).adjoint()
            selection["current_indices"] = indices

        def source(radii):
            projection = currents.projection_operator(
                basis, radii, component="divergence_free", quadrature_order=args.source_order
            )
            # Compose before materialization: unrelated sectors need no
            # Green integrals or large temporary arrays.
            return (projection if coordinates is None else projection @ coordinates).to_array()

        a, R = args.inner_radius, args.outer_radius
        nodes = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, args.panels + 1))) / 2
        options = dict(
            inner_radius=a,
            outer_radius=R,
            quadrature_order=args.green_order,
            logarithmic_coefficients=lambda radii: dipole_current_log_coefficients(
                currents,
                basis,
                radii,
                coefficients=None if coordinates is None else coordinates.to_matrix(),
            ),
        )
        if args.boundary_only:
            nodes = np.array([a, R])
            tangential = boundary_poloidal_coefficients(basis, source, **options)
            radial = np.zeros_like(tangential)
        else:
            radial, tangential = continuous_poloidal_coefficients(basis, source, nodes, **options)
        settings = {
            key: value
            for key, value in vars(args).items()
            if key != "output" and value is not None
        }
        np.savez(
            args.output,
            radii=nodes,
            radial=radial,
            tangential=tangential,
            current_coordinates=currents.coordinate_convention,
            green_quadrature="apex-log-moments",
            **selection,
            **settings,
        )
        print(f"Saved continuous Green table: {args.output}", flush=True)


if __name__ == "__main__":
    main()
