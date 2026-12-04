"""Topology-aligned magnetic-potential traces, not a Simulation API.

The inner potential is continuous across both dipole footprints. Its
derivatives may have the physical jumps and square-root cusps. Caps use
the same grazing coordinate as the currents; the closed band uses
cos(theta). Harmonic continuation and energy are independently resolved
evaluations, not definitions of the boundary functions. No smoothing,
resistivity-dependent basis or exterior state is introduced.
The upper sphere can retain independent cubic equatorial traces as
well as low harmonics; these remain magnetic-potential coordinates.
"""

import operator

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context, get_array_module
from scipy.integrate import quad_vec
from scipy.sparse import block_diag, csr_matrix, eye
from scipy.special import (
    digamma,
    ellipe,
    ellipkm1,
    eval_jacobi,
    gammaln,
    gammasgn,
    hyp2f1,
    legendre_p_all,
    roots_legendre,
    spherical_jn,
)
from scripts.tools.check_current_boundary import _polar_coefficients
from scripts.tools.check_gap_reconstruction import _footprint_coefficients


def _jacobi_values(x, degree, alpha, beta):
    """Evaluate Jacobi degrees with backend-native arrays."""
    xp = get_array_module(x)
    values = [xp.ones_like(x)]
    if degree:
        values.append(((alpha - beta) + (alpha + beta + 2) * x) / 2)
    for k in range(1, degree):
        s = 2 * k + alpha + beta
        numerator = (s + 1) * ((s * (s + 2) * x + alpha**2 - beta**2) * values[-1])
        numerator -= 2 * (k + alpha) * (k + beta) * (s + 2) * values[-2]
        values.append(numerator / (2 * (k + 1) * (k + alpha + beta + 1) * s))
    return xp.stack(values, axis=-1)


def _cap_profiles(v, degree, order, coordinates):
    """Cap polynomials f(v) and f'(v)/v, finite at the footprint.

    Both coordinates span v² times every polynomial through degree.
    For nonzero m, the physical trace also contains sin(theta)^m.
    Its squared latitude norm has weight v^5*(1-v)^m times the
    smooth positive factor (1+v)^m/mu. Normalized P_k^(m,5)
    therefore avoid almost dependent polar modes at high degree.
    This is an invertible basis change, not filtering or extra modes.
    Keep the original integrated profiles for m=0 and old checkpoints.
    """
    xp = get_array_module(v)
    v = xp.asarray(v)
    k = xp.arange(degree + 1)
    if coordinates == "integrated" or order == 0:
        norm = xp.sqrt(2 * k + 2)
        f = 2 * norm * v[..., None] ** 2 * _jacobi_values(2 * v - 1, degree, -1, 2) / (k + 2)
        derivative_over_v = 2 * norm * _jacobi_values(2 * v - 1, degree, 0, 1)
    elif coordinates == "polar-weighted":
        # Integer m makes the Jacobi norm a short product, avoiding
        # host special functions inside backend-native evaluations.
        j = xp.arange(1, order + 1)
        norm = xp.sqrt(
            (2 * k + order + 6) * xp.prod((k[:, None] + j + 5) / (k[:, None] + j), axis=1)
        )
        P = _jacobi_values(2 * v - 1, degree, order, 5)
        dP = (
            xp.concatenate(
                (
                    xp.zeros_like(P[..., :1]),
                    (k[1:] + order + 6) * _jacobi_values(2 * v - 1, degree - 1, order + 1, 6),
                ),
                axis=-1,
            )
            if degree
            else xp.zeros_like(P)
        )
        f = norm * v[..., None] ** 2 * P
        derivative_over_v = norm * (2 * P + v[..., None] * dP)
    else:
        raise ValueError("Cap coordinates must be 'integrated' or 'polar-weighted'.")
    return f, derivative_over_v


def equatorial_quadratic_traces(basis, degree, order):
    """Upper quadratic cusp in canonical cosine/sine potential phases.

    Return SH coefficients and the exact angular gradient of
    sin(theta)^order*mu*abs(mu)*(cos(order*phi),sin(order*phi)),
    with harmonics through degree removed to avoid duplication.
    These are two independent magnetic-potential coordinates. Their
    signs are NOT the rotated current-coordinate signs in the grazing
    current's CF potential; longitude pairing needs canonical phases.
    """
    degree, order = operator.index(degree), operator.index(order)
    if not (
        basis.min_degree == 1
        and basis.schmidt_quasi_normalized
        and 1 <= order <= basis.max_order
        and order <= degree < basis.max_degree
    ):
        raise ValueError("Use mean-free Schmidt SH and resolved positive order/trace degree.")
    xp = get_array_module()
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    coefficients = np.zeros((basis.coefficient_count, 2))
    for column, phase in enumerate((order, -order)):
        selected = np.flatnonzero(signed == phase)
        coefficients[selected, column] = _footprint_coefficients(basis.n[selected], order, 0.0, 2)
    low = basis.n <= degree
    removed = xp.asarray(coefficients[low].copy())
    coefficients[low] = 0
    low_basis = SHBasis(degree, basis.max_order)

    def gradient(grid):
        """Differentiate the cusp and its removed low harmonics."""
        theta, phi = xp.deg2rad(grid.theta), xp.deg2rad(grid.phi)
        sine, mu = xp.sin(theta), xp.cos(theta)
        f, df = mu * xp.abs(mu), 2 * xp.abs(mu)
        h = xp.stack((xp.cos(order * phi), xp.sin(order * phi)), axis=-1)
        dh = order * xp.stack((-xp.sin(order * phi), xp.cos(order * phi)), axis=-1)
        gt = (order * mu * sine ** (order - 1) * f - sine ** (order + 1) * df)[:, None] * h
        gp = (sine ** (order - 1) * f)[:, None] * dh
        return xp.stack((gt, gp)) - low_basis.surface_gradient_array(grid, persist=False) @ removed

    return xp.asarray(coefficients), gradient


def equatorial_potential_traces(basis, degree, *, outer_radius, energy_degree, columns=None):
    """Upper potential: low SH plus independent cubic equatorial tails.

    Add sin(theta)^abs(m) times |mu|^3 and mu^3 log|mu|, for each
    real Fourier phase, where mu=cos(theta). These C2 traces have
    finite magnetic energy and permit the derivatives generated by a
    grazing boundary. Their amplitudes are independent magnetic states,
    not fitted to a current or to an equation residual. No interface
    width or physical parameter enters the profiles.

    Remove the retained low SH from each profile to avoid duplication.
    Scale the tails by (degree+1)^3; this is a fixed coordinate scaling,
    independent of continuation/energy resolution. Return continuation
    coefficients, the actual angular gradient, and the energy beyond
    basis.max_degree. The outer potential v=V(R)/R has energy weights
    R^3*l*||Y_lm||^2/mu0, unlike the inner potential jump.

    Refine energy_degree separately. This is an experimental trace
    enrichment, not a complete singularity expansion or acceptance test.
    Analytic moments use SciPy on the CPU; gradients use the backend.
    Optional columns select coordinates in this same ordering without
    allocating continuation columns for unused longitude sectors.
    """
    degree, energy_degree = operator.index(degree), operator.index(energy_degree)
    if not (
        basis.min_degree == 1
        and basis.schmidt_quasi_normalized
        and max(1, basis.max_order) <= degree < basis.max_degree
        and energy_degree >= basis.max_degree
        and 0 < outer_radius < np.inf
    ):
        raise ValueError(
            "Use mean-free Schmidt SH, increasing trace degrees and a positive radius."
        )
    xp = get_array_module()
    phases = np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    low = np.flatnonzero(basis.n <= degree)
    scale = float(degree + 1) ** 3
    # int_0^1 x^p P_n(x) dx = sqrt(pi)*Gamma(p+1) /
    # [2^(p+1)*Gamma((p-n+2)/2)*Gamma((p+n+3)/2)].
    # Its p derivative at p=3 gives x^3 log(x), including the
    # zeros of reciprocal Gamma; no differenced special function.
    n = np.arange(energy_degree + basis.max_order + 1)
    x, y = (5 - n) / 2, (n + 6) / 2
    moments = np.zeros((2, n.size))
    even = n % 2 == 0
    factor = 0.5 * np.log(np.pi) + gammaln(4) - 4 * np.log(2)
    moments[0, even] = 2 * gammasgn(x[even]) * np.exp(factor - gammaln(x[even]) - gammaln(y[even]))
    small_odd = (n % 2 == 1) & (n <= 3)
    moments[1, small_odd] = (
        2
        * np.exp(factor - gammaln(x[small_odd]) - gammaln(y[small_odd]))
        * (digamma(4) - np.log(2) - (digamma(x[small_odd]) + digamma(y[small_odd])) / 2)
    )
    large_odd = (n % 2 == 1) & (n >= 5)
    k = (n[large_odd] - 5) // 2
    moments[1, large_odd] = (-1.0) ** k * np.exp(factor + gammaln(k + 1) - gammaln(y[large_odd]))
    count = 2 * phases.size
    coefficients = np.zeros((basis.coefficient_count, count))
    tail = np.zeros((low.size + count, low.size + count))
    removed = np.zeros_like(coefficients)
    for i, phase in enumerate(phases):
        m = abs(phase)
        degrees = np.arange(max(1, m), energy_degree + 1)
        values = np.column_stack([_polar_coefficients(degrees, m, row) for row in moments])
        selected = np.flatnonzero(signed == phase)
        j = 2 * i + np.arange(2)
        coefficients[np.ix_(selected, j)] = values[basis.n[selected] - degrees[0]]
        high = degrees > basis.max_degree
        weight = outer_radius**3 / MU0 * 4 * np.pi * degrees[high] / (2 * degrees[high] + 1)
        tail[np.ix_(low.size + j, low.size + j)] = (
            scale**2 * values[high].T @ (weight[:, None] * values[high])
        )
    removed[low] = coefficients[low]
    coefficients[low] = 0
    columns = np.arange(low.size + count) if columns is None else np.asarray(columns)
    if (
        columns.ndim != 1
        or columns.dtype.kind not in "iu"
        or np.any((columns < 0) | (columns >= low.size + count))
        or np.unique(columns).size != columns.size
    ):
        raise ValueError("Select distinct equatorial coordinates in the full ordering.")
    P = np.zeros((basis.coefficient_count, columns.size))
    harmonic = columns < low.size
    P[low[columns[harmonic]], np.flatnonzero(harmonic)] = 1
    P[:, ~harmonic] = scale * coefficients[:, columns[~harmonic] - low.size]
    removed = xp.asarray(removed[low])
    low_basis = SHBasis(degree, basis.max_order)

    def gradient(grid):
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        sine, mu = xp.sin(theta), xp.cos(theta)
        logarithm = xp.log(xp.where(mu == 0, 1, xp.abs(mu)))
        f = xp.stack((xp.abs(mu) ** 3, mu**3 * logarithm), axis=-1)
        df = xp.stack((3 * mu * xp.abs(mu), mu**2 * (3 * logarithm + 1)), axis=-1)
        fields = []
        for phase in phases:
            m = abs(phase)
            h = xp.sin(m * phi) if phase < 0 else xp.cos(m * phi)
            dh = m * xp.cos(m * phi) if phase < 0 else -m * xp.sin(m * phi)
            polar_d = m * mu * sine ** (m - 1) if m else xp.zeros_like(mu)
            gt = (polar_d[:, None] * f - sine[:, None] ** (m + 1) * df) * h[:, None]
            gp = sine[:, None] ** (m - 1) * f * dh[:, None] if m else xp.zeros_like(gt)
            fields.append(xp.stack((gt, gp)))
        low_gradient = low_basis.surface_gradient_array(grid, persist=False)
        removed_gradient = xp.einsum("cpn,nk->cpk", low_gradient, removed)
        return xp.concatenate(
            (low_gradient, scale * (xp.concatenate(fields, axis=-1) - removed_gradient)), axis=-1
        )[..., columns]

    return xp.asarray(P), gradient, xp.asarray(tail[np.ix_(columns, columns)])


def regional_potential_traces(
    basis,
    degree,
    *,
    inner_radius,
    outer_radius,
    energy_degree,
    quadrature_order,
    cap_degree=None,
    closed_embedding=None,
    cap_coordinates="integrated",
    closed_coordinates="integrated",
):
    """Return continuation, gradient, energy tail and exact trace jumps.

    For mu=cos(theta), c=sqrt(1-a/R), the closed band uses x=mu/c.
    Each cap uses v=sqrt((mu²-c²)/(1-c²)). Multiply all profiles by
    sin(theta)^abs(m) and the real Fourier phase. Besides 1 and mu,
    use integrated polynomials vanishing at their region boundaries:

      closed: sqrt(2k+3)*(1-x²)*P_k^(1,1)(x)/(2*(k+1)),
      cap:    2*sqrt(2k+2)*v²*P_k^(-1,2)(2v-1)/(k+2).

    The closed derivative is -sqrt(2k+3)*P_(k+1)(x)/c. The cap
    derivative is 2*mu*sqrt(2k+2)*P_k^(0,1)(2v-1)/(1-c²).
    Thus no derivative divides by v at the footprint. k=0..degree
    in the closed band, and 0..cap_degree in each cap (default: degree).
    These independent resolutions matter: a polynomial in cap v can
    concentrate much more narrowly in physical angle than one in mu.
    Refining the closed band need not introduce unresolved cap modes.
    Global profiles provide independent interface values. The m=0
    constant is omitted; the remaining means are only gauge offsets.
    cap_coordinates='polar-weighted' uses normalized v² P_k^(|m|,5)
    for nonzero m. It spans the identical cap space with better polar
    conditioning. The coordinate choice must accompany saved states.
    closed_coordinates='sine-graded' instead uses mu=c*sin(pi*x/2)
    and normalized (1-x²)² P_k^(2,2)/(2*(k+1)). Its finite endpoint
    slope and square-root derivative correction resolve both sides of
    a narrow footprint layer. This changes the finite trial space,
    not the physical boundary law; saved states require this choice.

    Columns are grouped by signed phase (cos0..M, sin1..M), then
    globals, closed, north and south profiles. Return:
      P:         (Nsh,Ntrace), coefficients in the supplied SH basis;
      gradient:  callable returning (theta/phi,point,Ntrace);
      tail:      magnetic energy beyond basis.max_degree;
      jumps:     (north/south,phase,Ntrace) increasing-theta jumps;
      cap_start: (north/south,phase) indices of the k=0 cap columns.

    Coordinates have units tesla and do not depend on continuation or
    energy cutoff. The tail includes the same trace modes and their
    cross terms, not added damping or evolving amplitudes. Refine both
    energy_degree and quadrature_order: positivity is not accuracy.
    SciPy special functions are an explicit CPU setup boundary; the
    physical gradient evaluator and returned arrays use the backend.
    Setting energy_degree equal to the continuation degree returns
    a zero tail; callers must then evaluate the remaining energy
    independently, for example with regional_sheet_energy.
    An optional closed_embedding maps compact closed coordinates into
    the degree+1 polynomials. Contract before continuation, gradients
    and energy assembly, so increasing the profile cutoff need not
    increase the number of independently evolved coordinates.
    """
    degree, energy_degree, quadrature_order = map(
        operator.index, (degree, energy_degree, quadrature_order)
    )
    cap_degree = degree if cap_degree is None else operator.index(cap_degree)
    a, R = inner_radius, outer_radius
    if not (
        0 < a < R < np.inf
        and basis.omits_constant_mode()
        and basis.min_degree == 1
        and degree >= 0
        and cap_degree >= 0
        and energy_degree >= basis.max_degree
        and quadrature_order > 0
    ):
        raise ValueError("Use gap radii, mean-free SH and positive independent quadratures.")
    if not basis.schmidt_quasi_normalized:
        raise NotImplementedError("This experimental continuation uses Schmidt harmonics.")
    if cap_coordinates not in ("integrated", "polar-weighted"):
        raise ValueError("Cap coordinates must be 'integrated' or 'polar-weighted'.")
    if closed_coordinates not in ("integrated", "sine-graded"):
        raise ValueError("Closed coordinates must be 'integrated' or 'sine-graded'.")
    xp = get_array_module()
    c, s2 = np.sqrt(1 - a / R), a / R
    phases = np.r_[np.arange(basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
    width, cap_width = degree + 1, cap_degree + 1
    if closed_embedding is not None:
        closed_embedding = xp.asarray(closed_embedding)
        if closed_embedding.ndim != 2 or closed_embedding.shape[0] != width:
            raise ValueError("closed_embedding must have degree+1 rows.")
        width = closed_embedding.shape[1]
    columns, cap_start, first = [], np.empty((2, phases.size), dtype=int), 0
    for phase_index, phase in enumerate(phases):
        global_count = 1 if phase == 0 else 2
        count = global_count + width + 2 * cap_width
        columns.append(np.arange(first, first + count))
        cap_start[:, phase_index] = first + global_count + width + cap_width * np.array([0, 1])
        first += count
    count = first

    def latitude(mu, order):
        """Regional profiles and their analytic mu derivatives."""
        array = get_array_module(mu)
        mu = array.asarray(mu)
        inside = abs(mu) < c
        x = array.where(inside, mu / c, 0)
        v = array.sqrt(array.where(inside, 0, (mu * mu - c * c) / s2))
        k = array.arange(degree + 1)
        closed = (
            array.sqrt(2 * k + 3)
            * (1 - x * x)[:, None]
            * _jacobi_values(x, degree, 1, 1)
            / (2 * (k + 1))
        )
        closed_d = -array.sqrt(2 * k + 3) * _jacobi_values(x, degree + 1, 0, 0)[:, 1:] / c
        if closed_coordinates == "sine-graded":
            x = 2 / array.pi * array.arcsin(x)
            norm = array.sqrt((2 * k + 5) * (k + 3) / (8 * (k + 2)))
            closed = (
                norm * (1 - x * x)[:, None] ** 2 * _jacobi_values(x, degree, 2, 2) / (2 * (k + 1))
            )
            # (1-x²)/cos(pi*x/2), including its endpoint limit.
            ratio = 2 / array.pi * (1 + abs(x)) / array.sinc((1 - abs(x)) / 2)
            closed_d = (
                -norm
                * ratio[:, None]
                * _jacobi_values(x, degree + 1, 1, 1)[:, 1:]
                / (c * array.pi / 2)
            )
        if closed_embedding is not None:
            E = array.asarray(closed_embedding)
            closed, closed_d = closed @ E, closed_d @ E
        cap, cap_d = _cap_profiles(v, cap_degree, order, cap_coordinates)
        cap_d = mu[:, None] / s2 * cap_d
        values = [array.ones_like(mu)[:, None], mu[:, None]]
        derivatives = [array.zeros_like(mu)[:, None], array.ones_like(mu)[:, None]]
        for selected, f, df in (
            (inside, closed, closed_d),
            (mu > c, cap, cap_d),
            (mu < -c, cap, cap_d),
        ):
            values.append(array.where(selected[:, None], f, 0))
            derivatives.append(array.where(selected[:, None], df, 0))
        return array.concatenate(values, axis=1), array.concatenate(derivatives, axis=1)

    # Integrate latitude in its native regional coordinates. Longitude
    # is analytic. Stream latitude blocks rather than keep L*Q*M values.
    z, w = roots_legendre(quadrature_order)
    v, dv = (z + 1) / 2, w / 2
    cap_mu = np.sqrt(c * c + s2 * v * v)
    mu = np.r_[c * z, cap_mu, -cap_mu]
    weights = np.r_[c * w, s2 * v / cap_mu * dv, s2 * v / cap_mu * dv]
    if closed_coordinates == "sine-graded":
        mu[: z.size] = c * np.sin(np.pi * z / 2)
        weights[: z.size] = c * np.pi / 2 * np.cos(np.pi * z / 2) * w
    n = np.arange(energy_degree + 1)
    coefficients = [
        np.zeros((energy_degree + 1, 2 + width + 2 * cap_width))
        for _ in range(basis.max_order + 1)
    ]
    # Kompe's recurrence stays normalized at high degree. No separate
    # Legendre implementation belongs in this magnetic-boundary audit.
    quadrature_basis = SHBasis(energy_degree, basis.max_order, mean_free=False)
    orders = np.asarray(quadrature_basis.index_pairs)[:, 1]
    with backend_context("numpy"):
        for start in range(0, mu.size, 256):
            part = slice(start, start + 256)
            legendre = quadrature_basis.legendre(np.arccos(mu[part]))
            for m in range(basis.max_order + 1):
                values, _ = latitude(mu[part], m)
                physical = values * (1 - mu[part] ** 2)[:, None] ** (m / 2)
                coefficients[m][m:] += legendre[:, orders == m].T @ (
                    weights[part, None] * physical
                )
    for m in range(basis.max_order + 1):
        coefficients[m] *= ((2 * n + 1) / (4 if m else 2))[:, None]
    P = np.zeros((basis.coefficient_count, count))
    tail = np.zeros((count, count))
    jumps = np.zeros((2, phases.size, count))
    high = n > basis.max_degree
    weights_H = a**3 / MU0 * 4 * np.pi / (2 * n[high] + 1)
    weights_H *= (
        n[high] / (2 * n[high] + 1) * (n[high] + 1 + n[high] * (a / R) ** (2 * n[high] + 1))
    )
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    k = np.arange(degree + 1)
    for phase_index, phase in enumerate(phases):
        selected, cols = np.flatnonzero(signed == phase), columns[phase_index]
        offset = 1 if phase == 0 else 0
        values = coefficients[abs(phase)][:, offset:]
        P[np.ix_(selected, cols)] = values[basis.n[selected]]
        tail[np.ix_(cols, cols)] = values[high].T @ (weights_H[:, None] * values[high])
        g = 2 - offset
        closed_jump = np.sqrt(2 * k + 3) * s2 ** ((abs(phase) + 1) / 2) / c
        if closed_coordinates == "sine-graded":
            norm = np.sqrt((2 * k + 5) * (k + 3) / (8 * (k + 2)))
            closed_jump = norm * 8 * (k + 2) / (c * np.pi**2) * s2 ** ((abs(phase) + 1) / 2)
        closed_jumps = np.stack((closed_jump, closed_jump * (-1.0) ** k))
        if closed_embedding is not None:
            closed_jumps = closed_jumps @ np.asarray(closed_embedding)
        jumps[:, phase_index, cols[g : g + width]] = closed_jumps
        cap_jump = (
            c
            * s2 ** ((abs(phase) - 1) / 2)
            * np.asarray(_cap_profiles(np.array(0.0), cap_degree, abs(phase), cap_coordinates)[1])
        )
        for hemisphere in range(2):
            j = g + width + hemisphere * cap_width
            jumps[hemisphere, phase_index, cols[j : j + cap_width]] = cap_jump

    def gradient(grid):
        """Evaluate boundary gradients without an SH projection."""
        theta, phi = xp.deg2rad(xp.asarray(grid.theta)), xp.deg2rad(xp.asarray(grid.phi))
        sine, cosine = xp.sin(theta), xp.cos(theta)
        blocks = []
        for phase in phases:
            m, offset = abs(phase), 1 if phase == 0 else 0
            f, df = latitude(cosine, m)
            factor = xp.sin(m * phi) if phase < 0 else xp.cos(m * phi)
            dphi = m * xp.cos(m * phi) if phase < 0 else -m * xp.sin(m * phi)
            polar = m * cosine * sine ** (m - 1) if m else xp.zeros_like(sine)
            gt = (polar[:, None] * f - sine[:, None] ** (m + 1) * df) * factor[:, None]
            gp = sine[:, None] ** (m - 1) * f * dphi[:, None] if m else xp.zeros_like(gt)
            blocks.append(xp.stack((gt[:, offset:], gp[:, offset:])))
        return xp.concatenate(blocks, axis=-1)

    return xp.asarray(P), gradient, xp.asarray(tail), xp.asarray(jumps), cap_start


def closed_endpoint_embedding(degree, retained_degree, *, profile_pairs=5):
    """Embed a compact trial space in the closed integrated polynomials.

    Keep degrees 0..retained_degree unchanged and add both endpoint
    versions of (1-x)^p, subtracting their endpoint-interpolating line.
    The fixed profile sequence is p=1 logarithmic, 3/2, p=2 logarithmic,
    5/2, p=3 logarithmic. profile_pairs=2 uses just the first two.
    Logarithmic means the p derivative, including the endpoint line.
    These profiles have square-integrable first derivatives. Their
    amplitudes are independent trial coordinates, never fitted to a
    solved trajectory, load, residual or time interval.

    U_k'=-sqrt(2k+3)*P_(k+1), so derivative orthogonality gives
    a_k=p*sqrt(2k+3)*M_(k+1)/2, where
    M_n=int_-1^1 (1-x)^(p-1) P_n(x) dx. Recur M_n and its p
    derivative directly, retaining zeros at integer p exactly.
    Remove low coordinates already present, normalize the columns,
    then QR changes coordinates without dropping any singular value.

    Return the embedding and the normalized tail's QR R factor.
    Setup is on CPU; returned matrices use the configured backend.
    This is a finite-polynomial subspace, not exact evaluation of the
    singular profiles: refine degree independently. Congruence of
    H, W and F and a new solve are required; projecting a saved
    trajectory is not this experiment. This is not a Simulation API.
    """
    degree, retained_degree = operator.index(degree), operator.index(retained_degree)
    if (
        not 0 <= retained_degree < degree
        or profile_pairs not in (2, 5)
        or degree - retained_degree < 2 * profile_pairs
    ):
        raise ValueError("Resolve two or five profile pairs beyond the retained polynomials.")
    profiles = ((1.0, True), (1.5, False), (2.0, True), (2.5, False), (3.0, True))
    columns = []
    for power, logarithmic in profiles[:profile_pairs]:
        moment = 2**power / power
        derivative = moment * (np.log(2) - 1 / power)
        coefficients = []
        for n in range(1, degree + 2):
            ratio = (n - power) / (n + power)
            derivative = ratio * derivative - 2 * n / (n + power) ** 2 * moment
            moment *= ratio
            value = moment + power * derivative if logarithmic else power * moment
            coefficients.append(np.sqrt(2 * n + 1) / 2 * value)
        values = np.asarray(coefficients)
        columns.extend((values, values * (-1.0) ** np.arange(degree + 1)))
    tail = np.column_stack(columns)[retained_degree + 1 :]
    tail /= np.linalg.norm(tail, axis=0)
    Q, R = np.linalg.qr(tail, mode="reduced")
    embedding = np.zeros((degree + 1, retained_degree + 1 + Q.shape[1]))
    embedding[: retained_degree + 1, : retained_degree + 1] = np.eye(retained_degree + 1)
    embedding[retained_degree + 1 :, retained_degree + 1 :] = Q
    xp = get_array_module()
    return xp.asarray(embedding), xp.asarray(R)


def regional_closed_embedding(closed_embedding, cap_degree, max_order):
    """CPU sparse injection, retaining every global and cap coordinate.

    This only changes coordinates in the regional potential space.
    The sparse identity blocks avoid a large dense transformation;
    the polynomial tail is the sole nontrivial block in each phase.
    """
    E = csr_matrix(np.asarray(closed_embedding))
    phases = np.r_[np.arange(max_order + 1), -np.arange(1, max_order + 1)]
    return block_diag(
        [
            block_diag((eye(1 if phase == 0 else 2), E, eye(2 * (cap_degree + 1))))
            for phase in phases
        ],
        format="csr",
    )


def _logarithmic_product_weights(nodes, weights):
    """Integrate two interpolating polynomials against log|x-y|.

    On [-1,1]² the Legendre moments vanish for odd n+m. Otherwise
      I_nm = 8 / (((n-m)²-1)*(n+m)*(n+m+2)), n+m>0,
      I_00 = 4*log(2)-6.
    Integrating the Legendre equation by parts derives these moments.
    This is a symmetric product integral, not a displaced diagonal,
    sampled infinity, matrix symmetrization or regularization.
    """
    n = np.arange(nodes.size)
    total, difference = n[:, None] + n, n[:, None] - n
    moments = np.zeros(total.shape)
    selected = (total > 0) & (total % 2 == 0)
    moments[selected] = 8 / (
        (difference[selected] ** 2 - 1) * total[selected] * (total[selected] + 2)
    )
    moments[0, 0] = 4 * np.log(2) - 6
    analysis = (n[:, None] + 0.5) * np.polynomial.legendre.legvander(nodes, n[-1]).T * weights
    return analysis.T @ moments @ analysis


def _toroidal_legendre(order, distance):
    """Real Q_(order-1/2)(1+distance), for strictly positive distance.

    Elliptic integrals resolve the logarithmic singularity without
    rounding 1+distance to one. The equivalent hypergeometric form
    avoids cancellation in the forward recurrence far from contact.
    This is CPU special-function evaluation, not a physical cutoff.
    """
    result = np.empty_like(distance)
    eta = 2 * np.arcsinh(np.sqrt(distance / 2))
    # Forward recurrence is accurate only before the growing solution
    # amplifies roundoff. Control m*eta, not a fixed distance threshold.
    near = max(order, 1) * eta < 2
    d = distance[near]
    value = np.sqrt(2 / (2 + d)) * ellipkm1(d / (2 + d))
    if order:
        previous = value
        value = (1 + d) * value - np.sqrt(2 * (2 + d)) * ellipe(2 / (2 + d))
        for k in range(1, order):
            previous, value = (value, (2 * k * (1 + d) * value - (k - 0.5) * previous) / (k + 0.5))
    result[near] = value
    e = eta[~near]
    result[~near] = np.exp(
        0.5 * np.log(np.pi) + gammaln(order + 0.5) - gammaln(order + 1) - (order + 0.5) * e
    ) * hyp2f1(0.5, order + 0.5, order + 1, np.exp(-2 * e))
    return result


def _spherical_newton_kernel(max_order, rho, target, mu):
    """Longitude-integrated Newton kernel and analytic derivatives.

    rho=r/a and target=cos(theta). Return K, dK/drho, dK/dtheta
    for Fourier orders 0..max_order. The target is off the source
    sphere. Form chi-1 from separations, not subtraction from chi.
    Q'_(m-1/2)=(m+1/2)*(Q_(m+1/2)-chi*Q_(m-1/2))/(chi²-1).
    """
    st, ss = np.sqrt(1 - target * target), np.sqrt(1 - mu * mu)
    difference = mu - target
    d = (rho - 1) ** 2 / (2 * rho * st * ss)
    d += difference**2 / (st * ss * (1 - target * mu + st * ss))
    Q = np.stack([_toroidal_legendre(m, d) for m in range(max_order + 2)])
    derivative = (
        (np.arange(max_order + 1) + 0.5)[:, None] * (Q[1:] - (1 + d) * Q[:-1]) / (d * (2 + d))
    )
    Q = Q[:-1]
    prefactor = 1 / (2 * np.pi * np.sqrt(rho * st * ss))
    radial = (rho - 1) * (rho + 1) / (2 * rho**2 * st * ss)
    # sin(theta-theta_source), retaining a small angular separation.
    angular = difference * (st + target * (mu + target) / (st + ss)) / (st * ss)
    angular -= d * target / st
    return np.stack(
        (
            prefactor * Q,
            prefactor * (derivative * radial - Q / (2 * rho)),
            prefactor * (derivative * angular - Q * target / (2 * st)),
        )
    )


def _surface_curl_energy(
    gradient,
    phase_columns,
    *,
    inner_radius,
    outer_radius,
    quadrature_order,
    block_size=256,
    closed_coordinates="integrated",
):
    """Unit-sphere Gram of curl_S(u) with the Newton single layer.

    phase_columns[m] selects cosine-m profiles from gradient(grid),
    with spherical theta/phi components and no physical radius factor.
    Return one Gram per m. The scalar Newton layer has SH eigenvalue
    1/(2l+1); angular momentum preserves l, so this energy's eigenvalue
    is l*(l+1)/(2l+1). This independently evaluates the SAME magnetic
    energy as the infinite SH sum, without a harmonic energy cutoff.

    For u=f(mu)*exp(i*m*phi), surface-curl Cartesian helicities are
    proportional to s*f' +/- m*mu*f/s, and its vertical component to
    m*f. Integrate longitude analytically using Q_(m+/-1-1/2).
    Real nonzero phases carry half the complex energy. Latitude uses
    the regional trace coordinates, not a uniform latitude grid.

    The diagonal logarithm is integrated as a bilinear polynomial
    product. Only its bounded remainder is sampled. The exact diagonal
    limit includes the coordinate Jacobian; no singular point is moved.
    All quadrature and special functions here are an explicit CPU
    diagnostic boundary. Transfer evaluated gradients once per phase;
    return CPU Grams. Contract kernel rows in blocks rather than
    retaining a dense node-by-node kernel for every Fourier order.
    Blocking changes only summation order, not quadrature or physics.
    Refine quadrature:
    finite product integration is not automatically positive or exact.
    """
    order, block_size = operator.index(quadrature_order), operator.index(block_size)
    a, R = inner_radius, outer_radius
    if not (0 < a < R < np.inf and min(order, block_size) > 0):
        raise ValueError("Use finite gap radii and positive quadrature order and block size.")
    x, w = roots_legendre(order)
    c, s2 = np.sqrt(1 - a / R), a / R
    v = (x + 1) / 2
    cap = np.sqrt(c * c + s2 * v * v)
    mu = np.r_[c * x, cap, -cap]
    jacobian = np.r_[np.full_like(x, c), s2 * v / (2 * cap), s2 * v / (2 * cap)]
    if closed_coordinates == "sine-graded":
        mu[:order] = c * np.sin(np.pi * x / 2)
        jacobian[:order] = c * np.pi / 2 * np.cos(np.pi * x / 2)
    elif closed_coordinates != "integrated":
        raise ValueError("Closed coordinates must be 'integrated' or 'sine-graded'.")
    sine = np.sqrt(1 - mu * mu)
    log_weights = _logarithmic_product_weights(x, w)
    weights = np.tile(w, 3)
    theta = np.rad2deg(np.arccos(mu))
    # Copy the needed component so the other component's large backing
    # array is released before kernel contraction.
    meridional = np.asarray(gradient(SphericalGrid(theta=theta, phi=0)))[0].copy()
    metrics = []
    for m, columns in enumerate(phase_columns):
        if len(columns) == 0:
            # An exact Fourier-sector selection has no fields in
            # these orders. Do not integrate empty energy products.
            metrics.append(np.empty((0, 0)))
            continue
        gt = meridional[:, columns]
        gp = (
            np.asarray(gradient(SphericalGrid(theta=theta, phi=90 / m)))[1][:, columns]
            if m
            else np.zeros_like(gt)
        )
        scale = jacobian[:, None] / np.sqrt(sine[:, None])
        plus, minus = (-gt - mu[:, None] * gp) * scale, (-gt + mu[:, None] * gp) * scale
        vertical = -sine[:, None] * gp * scale
        components = (
            [(m + 1, plus, 0.5), (m - 1, minus, 0.5), (m, vertical, 1)] if m else [(1, plus, 1)]
        )
        H = np.zeros((gt.shape[1], gt.shape[1]), dtype=np.result_type(gt, gp))
        for region in range(3):
            source = slice(region * order, (region + 1) * order)
            for first in range(0, order, block_size):
                last = min(first + block_size, order)
                rows = slice(region * order + first, region * order + last)
                diagonal = np.arange(last - first), np.arange(first, last)
                # Stable chi-1 retains the separation of nearby nodes.
                distance = (mu[rows, None] - mu) ** 2 / (
                    sine[rows, None] * sine * (1 - mu[rows, None] * mu + sine[rows, None] * sine)
                )
                off_diagonal = np.ones(distance.shape, dtype=bool)
                off_diagonal[:, source][diagonal] = False
                dx = abs(x[first:last, None] - x)
                log_dx = np.zeros_like(dx)
                np.log(dx, out=log_dx, where=dx != 0)
                for k, field, factor in components:
                    kernel = np.zeros_like(distance)
                    kernel[off_diagonal] = _toroidal_legendre(k, distance[off_diagonal])
                    local = kernel[:, source]
                    local += log_dx
                    # Analytic diagonal limit; no displaced point.
                    local[diagonal] = (
                        np.log(2 * sine[rows] ** 2 / jacobian[rows])
                        - np.euler_gamma
                        - digamma(k + 0.5)
                    )
                    kernel *= weights[rows, None] * weights
                    local -= log_weights[first:last]
                    H += factor * (field[rows].conj().T @ (kernel @ field))
        metrics.append(H * (0.5 if m else 1))
    return metrics


def regional_sheet_energy(
    gradient,
    degree,
    max_order,
    *,
    inner_radius,
    outer_radius,
    quadrature_order,
    cap_degree=None,
    coefficients=None,
    closed_count=None,
    closed_coordinates="integrated",
):
    """Magnetic energy Gram of a regional potential jump in free space.

    Coordinates and physical gradients are those of
    regional_potential_traces. U=x.H.x/2 includes regular-below and
    decaying-above fields. In the finite gap, keep the outer-image and
    cross-boundary terms from potential_trace_operators; replace only
    its free-space inner-trace contribution with this integral.
    No new states, magnetic sheet width or damping are introduced.

    With coefficients shaped (Ntrace,Nfields), return their small
    energy Gram instead of the full coordinate metric. Contract the
    physical gradients before the expensive kernel products. This is
    the same integral, not a projected field or an accuracy shortcut.
    It permits independent quadrature checks on actual startup fields
    without constructing another full metric. Inputs transfer to this
    CPU quadrature once; the returned array uses the selected backend.
    For compact closed coordinates, closed_count is the number of
    columns in the embedding used by regional_potential_traces.
    """
    degree, max_order = operator.index(degree), operator.index(max_order)
    cap_degree = degree if cap_degree is None else operator.index(cap_degree)
    if min(degree, max_order, cap_degree) < 0:
        raise ValueError("Regional polynomial degrees and Fourier order must be nonnegative.")
    xp = get_array_module()
    width = (degree + 1 if closed_count is None else closed_count) + 2 * (cap_degree + 1)
    phases = np.r_[np.arange(max_order + 1), -np.arange(1, max_order + 1)]
    columns, start = [], 0
    for phase in phases:
        count = width + (1 if phase == 0 else 2)
        columns.append(np.arange(start, start + count))
        start += count
    if coefficients is not None:
        coefficients = np.asarray(coefficients)
        if coefficients.ndim != 2 or coefficients.shape[0] != start:
            raise ValueError("Use coefficients shaped (Ntrace,Nfields).")
        count = coefficients.shape[1]
        physical_gradient = gradient

        def gradient(grid):
            # Both real phases have the same latitude profiles. Put
            # their coefficients on the cosine profiles for the kernel
            # integral, then restore longitude orthogonality below.
            fields = []
            for first in range(0, grid.size, 128):
                part = slice(first, first + 128)
                points = SphericalGrid(theta=grid.theta[part], phi=grid.phi[part])
                G = np.asarray(physical_gradient(points))
                fields.append(
                    np.concatenate(
                        [
                            G[..., columns[abs(phase)]] @ coefficients[indices]
                            for phase, indices in zip(phases, columns, strict=True)
                        ],
                        axis=-1,
                    )
                )
            return np.concatenate(fields, axis=1)

        kernel_columns = [np.arange(count)]
        for m in range(1, max_order + 1):
            kernel_columns.append(
                np.r_[
                    np.arange(m * count, (m + 1) * count),
                    np.arange((max_order + m) * count, (max_order + m + 1) * count),
                ]
            )
    else:
        kernel_columns = columns[: max_order + 1]
    metrics = _surface_curl_energy(
        gradient,
        kernel_columns,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        quadrature_order=quadrature_order,
        closed_coordinates=closed_coordinates,
    )
    # The real sine and cosine latitude functions are identical. Their
    # cross terms vanish under the exact longitude integral.
    if coefficients is None:
        result = np.zeros((start, start))
        for phase, indices in zip(phases, columns, strict=True):
            result[np.ix_(indices, indices)] = np.asarray(metrics[abs(phase)])
    else:
        result = metrics[0]
        for metric in metrics[1:]:
            result = result + metric[:count, :count] + metric[count:, count:]
    return xp.asarray(result * inner_radius**3 / MU0)


def _regional_newton_source(
    coefficients,
    degree,
    max_order,
    radius_ratio,
    cap_degree,
    closed_embedding,
    *,
    vector,
    cap_coordinates="integrated",
    closed_coordinates="integrated",
):
    """Prepare the Laplacian or rotation density of the same trace.

    Each returned source includes the regional coordinate Jacobian.
    Contract the polynomial profiles with all field/history columns
    before the Newton integration. This CPU setup is shared by the
    surface trace and off-surface layer-potential diagnostics.
    """
    s2, c = radius_ratio, np.sqrt(1 - radius_ratio)
    phases = np.r_[np.arange(max_order + 1), -np.arange(1, max_order + 1)]
    width = 2 + degree + 1 + 2 * (cap_degree + 1)
    values = np.asarray(coefficients)
    batch = values.shape[1:]
    if closed_embedding is not None:
        injection = regional_closed_embedding(closed_embedding, cap_degree, max_order)
        values = (injection @ values.reshape(values.shape[0], -1)).reshape(
            (injection.shape[0],) + batch
        )
    if (
        values.ndim < 1
        or values.shape[0] != phases.size * width - 1
        or not np.isfinite(values).all()
    ):
        raise ValueError("Supply finite coefficients in the regional potential ordering.")
    values = np.concatenate((np.zeros((1, *batch)), values)).reshape(phases.size, width, -1)
    # Omit identically absent Fourier channels, not small amplitudes.
    # A sector history need not integrate every unused longitude order.
    active = np.any(values != 0, axis=(1, 2))
    if np.any(active):
        values, phases = values[active], phases[active]
    if cap_coordinates not in ("integrated", "polar-weighted"):
        raise ValueError("Cap coordinates must be 'integrated' or 'polar-weighted'.")
    if closed_coordinates not in ("integrated", "sine-graded"):
        raise ValueError("Closed coordinates must be 'integrated' or 'sine-graded'.")
    orders = abs(phases)
    closed_k, cap_k = np.arange(degree + 1), np.arange(cap_degree + 1)
    closed_norm, cap_norm = np.sqrt(2 * closed_k + 3), np.sqrt(2 * cap_k + 2)

    def source(x, region):
        """Jacobian-weighted Laplacian or Cartesian rotation source."""
        if region == 0:
            mu, jacobian = c * x, c
            k, norm = closed_k, closed_norm
            P, dP = legendre_p_all(degree + 1, x, diff_n=1)[:, 1:]
            f = norm * (1 - x * x) * dP / ((k + 1) * (k + 2))
            df = -norm * P * jacobian / c
            f *= jacobian
            if not vector:
                ddf = -norm * dP * jacobian / (c * c)
            if closed_coordinates == "sine-graded":
                mu, jacobian = c * np.sin(np.pi * x / 2), c * np.pi / 2 * np.cos(np.pi * x / 2)
                norm = np.sqrt((2 * k + 5) * (k + 3) / (8 * (k + 2)))
                P, dP = eval_jacobi(k + 1, 1, 1, x), (k + 4) / 2 * eval_jacobi(k, 2, 2, x)
                f = norm * (1 - x * x) ** 2 * eval_jacobi(k, 2, 2, x) / (2 * (k + 1)) * jacobian
                df = -norm * (1 - x * x) * P
                if not vector:
                    w, t = 1 - abs(x), np.pi / 2 * (1 - abs(x))
                    S = np.sinc(w / 2)
                    ratio = 2 / np.pi * (2 - w) / S
                    derivative = (
                        2
                        / np.pi
                        * np.sign(x)
                        * (1 / S - (2 - w) * np.pi / 2 * spherical_jn(1, t) / S**2)
                    )
                    ddf = -norm / (c * np.pi / 2) * (derivative * P + ratio * dP)
            offset = 2
        else:
            mu = (1 if region == 1 else -1) * np.sqrt(c * c + s2 * x * x)
            jacobian = s2 * x / abs(mu)
            k, norm = cap_k, cap_norm
            # The alpha=-1 Jacobi polynomial, including k=0.
            polynomial = np.ones_like(k, dtype=float)
            polynomial[1:] = (
                (k[1:] + 2) / k[1:] * (x - 1) * eval_jacobi(k[1:] - 1, 1, 2, 2 * x - 1)
            )
            f = 2 * norm * x * x * polynomial / (k + 2) * jacobian
            df = 2 * mu / s2 * norm * eval_jacobi(k, 0, 1, 2 * x - 1) * jacobian
            if not vector:
                ddf = df / mu
                ddf[1:] += (
                    2
                    * abs(mu)
                    / s2
                    * norm[1:]
                    * (k[1:] + 2)
                    * eval_jacobi(k[1:] - 1, 1, 2, 2 * x - 1)
                )
            offset = 2 + degree + 1 + (region - 1) * (cap_degree + 1)
        count = f.size
        f, df = (np.broadcast_to(p, (phases.size, count)).copy() for p in (f, df))
        if not vector:
            ddf = np.broadcast_to(ddf, f.shape).copy()
        if region and cap_coordinates == "polar-weighted":
            nonzero = orders != 0
            m, k = orders[nonzero, None], cap_k[None]
            norm = np.exp(
                (
                    np.log(2 * k + m + 6)
                    + gammaln(k + 1)
                    + gammaln(k + m + 6)
                    - gammaln(k + m + 1)
                    - gammaln(k + 6)
                )
                / 2
            )
            P = eval_jacobi(k, m, 5, 2 * x - 1)
            dP, ddP = np.zeros_like(P), np.zeros_like(P)
            dP[:, 1:] = (k[:, 1:] + m + 6) * eval_jacobi(k[:, 1:] - 1, m + 1, 6, 2 * x - 1)
            D = 2 * P + x * dP
            f[nonzero] = norm * x * x * P * jacobian
            df[nonzero] = norm * mu / s2 * D * jacobian
            if not vector:
                ddP[:, 2:] = (
                    (k[:, 2:] + m + 6)
                    * (k[:, 2:] + m + 7)
                    * eval_jacobi(k[:, 2:] - 2, m + 2, 7, 2 * x - 1)
                )
                ddf[nonzero] = norm * (x / abs(mu) * D + abs(mu) / s2 * (3 * dP + x * ddP))
        local = values[:, offset : offset + count]
        f = jacobian * (values[:, 0] + mu * values[:, 1]) + np.einsum("mk,mkb->mb", f, local)
        df = jacobian * values[:, 1] + np.einsum("mk,mkb->mb", df, local)
        m = orders[:, None]
        if vector:
            sine = np.sqrt(1 - mu * mu)
            plus = -(sine ** (m + 1)) * df
            minus = sine ** (m - 1) * (2 * m * mu * f - sine**2 * df)
            vertical = m * sine**m * f
            return mu, jacobian, np.concatenate((plus, minus, vertical))
        ddf = np.einsum("mk,mkb->mb", ddf, local)
        laplacian = (1 - mu * mu) ** (m / 2) * (
            -(1 - mu * mu) * ddf + 2 * (m + 1) * mu * df + m * (m + 1) * f
        )
        return mu, jacobian, laplacian

    return source, values, phases


def regional_newton_trace(
    coefficients,
    grid,
    degree,
    max_order,
    *,
    inner_radius,
    outer_radius,
    cap_degree=None,
    relative_tolerance=1e-8,
    quantity="normal",
    closed_embedding=None,
    cap_coordinates="integrated",
    closed_coordinates="integrated",
):
    """Evaluate S(-Delta_Omega u) without harmonic truncation.

    u is the regional potential jump from regional_potential_traces;
    coefficients have shape (Ntrace,*batch), in T or T/s. The spherical
    Newton single layer S has eigenvalues 1/(2*l+1). Return its sampled
    action (point,*batch) and adaptive integration error estimates
    (point,3), one for each region. These estimates concern quadrature,
    not state accuracy, and are not rigorous error bounds.

    This is the free-space part of inner Br. For a finite gap, add the
    smooth image n²/(2*n+1)*(a/R)^(2*n+1)*u_n and the upper contribution
    -n*(a/R)^(n-1)*v_n from potential_trace_operators. Those rapidly
    decaying terms can be evaluated harmonically and refined separately.

    Integrate the distributional Laplacian, including BOTH footprint
    line sources. The cap Jacobian cancels its integrable 1/v term.
    Subtract the kernel's known logarithm before adaptive integration
    and integrate that logarithm exactly. No singular point is shifted,
    field is fitted, or residual is subtracted from the physics.
    Evaluate off the poles and footprints, where one-sided limits are
    needed. SciPy quadrature and special functions are a CPU diagnostic
    boundary; input coefficients transfer once, and outputs are NumPy.

    With quantity='vector_potential', return the two tangential
    components of a=-rhat cross grad_Omega(S u), in the same units
    as u. Its angular curl is S(-Delta_Omega u); the physical vector
    potential is inner_radius*a. Thus magnetic flux can be checked
    by edge circulation without differentiating or truncating Br.
    Rotation generators commute with the spherical Newton kernel:
    a=-S(rhat cross grad_Omega u), acting on Cartesian components.
    This source has no footprint delta because u is continuous.
    Error estimates then concern the three Fourier-channel integrals
    before projection onto the local tangential components.
    """
    degree, max_order = operator.index(degree), operator.index(max_order)
    cap_degree = degree if cap_degree is None else operator.index(cap_degree)
    a, R = inner_radius, outer_radius
    if not (0 < a < R < np.inf and min(degree, cap_degree, max_order) >= 0):
        raise ValueError("Use finite gap radii and nonnegative polynomial/Fourier degrees.")
    if not np.isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
        raise ValueError("Use a relative integration tolerance between zero and one.")
    if quantity not in ("normal", "vector_potential"):
        raise ValueError("quantity must be 'normal' or 'vector_potential'.")
    vector = quantity == "vector_potential"
    s2, c = a / R, np.sqrt(1 - a / R)
    theta, phi = np.deg2rad(np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
    footprint = np.arccos(c)
    if np.any(
        (theta <= 0) | (theta >= np.pi) | (theta == footprint) | (theta == np.pi - footprint)
    ):
        raise ValueError("Evaluate the Newton trace off the poles and footprints.")
    batch = np.shape(coefficients)[1:]
    source, values, phases = _regional_newton_source(
        coefficients,
        degree,
        max_order,
        s2,
        cap_degree,
        closed_embedding,
        vector=vector,
        cap_coordinates=cap_coordinates,
        closed_coordinates=closed_coordinates,
    )
    orders = abs(phases)
    kernel_orders = np.r_[orders + 1, abs(orders - 1), orders] if vector else orders
    unique_orders, kernel_indices = np.unique(kernel_orders, return_inverse=True)

    # -Delta u includes -[sin²(theta)*du/dmu] at each footprint.
    # Compute its jumps analytically rather than sample near the sheet.
    lines = []
    if not vector:
        k = np.arange(degree + 1)
        for side, sign in enumerate((1, -1)):
            closed = -np.sqrt(2 * k + 3) * sign ** (k + 1) / c
            if closed_coordinates == "sine-graded":
                norm = np.sqrt((2 * k + 5) * (k + 3) / (8 * (k + 2)))
                closed = -norm * 8 * (k + 2) / (c * np.pi**2) * sign ** (k + 1)
            cap = (
                sign
                * c
                / s2
                * np.stack(
                    [
                        np.asarray(_cap_profiles(np.array(0.0), cap_degree, m, cap_coordinates)[1])
                        for m in orders
                    ]
                )
            )
            closed_d = np.einsum("k,mkb->mb", closed, values[:, 2 : degree + 3])
            start = degree + 3 + side * (cap_degree + 1)
            cap_d = np.einsum("mk,mkb->mb", cap, values[:, start : start + cap_degree + 1])
            lines.append(sign * s2 ** (1 + orders[:, None] / 2) * (closed_d - cap_d))

    def kernel(target, mu, difference):
        st, ss = np.sqrt(1 - target * target), np.sqrt(1 - mu * mu)
        distance = difference * difference / (st * ss * (1 - target * mu + st * ss))
        values = np.asarray(
            [_toroidal_legendre(m, np.atleast_1d(distance))[0] for m in unique_orders]
        )
        return values[kernel_indices] / (2 * np.pi * np.sqrt(st * ss))

    def integrate_region(target, region):
        """Integrate the bulk source with its logarithm removed."""
        start = 2 if region == 0 else degree + 3 + (region - 1) * (cap_degree + 1)
        count = degree + 1 if region == 0 else cap_degree + 1
        if not np.any(values[:, :2]) and not np.any(values[:, start : start + count]):
            # The regional source is exactly zero. A relative-only
            # quadrature criterion has no nonzero scale to resolve.
            return np.zeros((kernel_orders.size, values.shape[-1])), 0.0
        lo, hi = (-1.0, 1.0) if region == 0 else (0.0, 1.0)
        contains = abs(target) < c if region == 0 else (target > c if region == 1 else target < -c)
        cut = (
            (target / c if region == 0 else np.sqrt((target * target - c * c) / s2))
            if contains
            else None
        )
        if contains and region == 0 and closed_coordinates == "sine-graded":
            cut = 2 / np.pi * np.arcsin(target / c)
        if contains:
            _, jac0, source0 = source(cut, region)
            sine0 = np.sqrt(1 - target * target)
            log_coefficient = -source0 / (2 * np.pi * sine0)

        def integrand(x):
            mu, _, density = source(x, region)
            if contains and x == cut:
                limit = (
                    np.log(2 * sine0 * sine0 / jac0)
                    - np.euler_gamma
                    - digamma(kernel_orders + 0.5)
                )
                return limit[:, None] * source0 / (2 * np.pi * sine0)
            if contains:
                difference = (
                    c * (x - cut)
                    if region == 0
                    else np.sign(target) * s2 * (x - cut) * (x + cut) / (abs(mu) + abs(target))
                )
                if region == 0 and closed_coordinates == "sine-graded":
                    difference = (
                        2 * c * np.cos(np.pi * (x + cut) / 4) * np.sin(np.pi * (x - cut) / 4)
                    )
            else:
                difference = mu - target
            value = kernel(target, mu, difference)[:, None] * density
            return value - log_coefficient * np.log(abs(x - cut)) if contains else value

        value, error, info = quad_vec(
            integrand,
            lo,
            hi,
            points=[cut] if contains else None,
            epsabs=0.0,
            epsrel=relative_tolerance,
            full_output=True,
        )
        if not info.success:
            raise RuntimeError(
                f"Newton quadrature failed at mu={target}, region {region}: {info.message}"
            )
        if contains:
            value += log_coefficient * (
                (hi - cut) * np.log(hi - cut) + (cut - lo) * np.log(cut - lo) - (hi - lo)
            )
        return value, error

    # Longitude is analytic. Reuse each latitude's source integral
    # along constant-theta edges instead of re-integrating by phase.
    targets, inverse = np.unique(np.cos(theta), return_inverse=True)
    integrals = []
    errors = np.empty((targets.size, 3))
    for point, target in enumerate(targets):
        integral = np.zeros((kernel_orders.size, values.shape[-1]))
        for region in range(3):
            value, errors[point, region] = integrate_region(target, region)
            integral += value
        if not vector:
            for center, line in zip((c, -c), lines, strict=True):
                integral += kernel(target, center, target - center)[:, None] * line
        integrals.append(integral)
    integral = np.stack(integrals)[inverse]
    angle = phi[:, None] * orders
    h = np.where(phases < 0, np.sin(angle), np.cos(angle))
    if vector:
        plus, minus, vertical = np.moveaxis(integral.reshape(grid.size, 3, phases.size, -1), 1, 0)
        target = np.cos(theta)[:, None, None]
        dh = np.where(phases < 0, np.cos(angle), -np.sin(angle))
        result = np.stack(
            (
                np.einsum(
                    "pm,pmb->pb",
                    dh,
                    -target * (plus - minus) / 2 + np.sin(theta)[:, None, None] * vertical,
                ),
                -np.einsum("pm,pmb->pb", h, (plus + minus) / 2),
            )
        )
        shape = (2, grid.size)
    else:
        result = np.einsum("pm,pmb->pb", h, integral)
        shape = (grid.size,)
    return result.reshape(shape + batch), errors[inverse]


def prepare_regional_potential_field(
    coefficients,
    degree,
    max_order,
    *,
    inner_radius,
    outer_radius,
    cap_degree=None,
    closed_embedding=None,
    cap_coordinates="integrated",
    closed_coordinates="integrated",
    relative_tolerance=1e-8,
):
    """Prepare the direct free magnetic field of a potential jump u.

    Return field(grid,radii) -> (B,error). B has (3,point,*batch)
    with spherical r/theta/phi components and the coefficient units.
    Real coefficients have shape (Ntrace,*batch).
    error has (point,region,*batch): estimated component-norm errors,
    not rigorous bounds. This SciPy diagnostic transfers coefficients
    to CPU once; it is not a backend-neutral production field operator.

    The equivalent sheet is K=-rhat cross grad_Omega(u)/mu0.
    Its vector potential is A=-a*S_rho(rhat cross grad_Omega u),
    with Newton kernel 1/(4*pi*|rho*rhat-rhat_source|). Take its
    curl analytically, including radial and angular kernel derivatives.
    Longitude is integrated exactly; latitude uses the actual regional
    profiles. No harmonic cutoff or fitted magnetic correction enters.

    The field is regular below and decays above the sheet. At r=a
    return the ABOVE trace: Br=S(-Delta u),
    Bt=(-grad u+grad(Su))/2. Use this jump identity, not a small
    height offset. Poles and footprint trace points need separate
    limits. Finite-gap image and upper-potential fields must be added
    by the caller; they are not part of this free-space sheet field.
    """
    degree, max_order = operator.index(degree), operator.index(max_order)
    cap_degree = degree if cap_degree is None else operator.index(cap_degree)
    a, R = inner_radius, outer_radius
    if not (0 < a < R < np.inf and min(degree, cap_degree, max_order) >= 0):
        raise ValueError("Use finite gap radii and nonnegative trace degrees.")
    if not np.isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
        raise ValueError("Use a relative quadrature tolerance between zero and one.")
    coefficients = np.asarray(coefficients)
    if coefficients.ndim < 1 or np.iscomplexobj(coefficients):
        raise ValueError("Supply real regional coefficients with a leading trace axis.")
    batch = coefficients.shape[1:]
    flat = coefficients.reshape(coefficients.shape[0], -1)
    scales = np.max(abs(flat), axis=0)
    # Normalize each nonzero field, so a large time column cannot
    # hide a small one. Exact zero startup columns require no integral.
    active = np.flatnonzero(scales)
    normalized = flat[:, active] / scales[active]
    s2, c = a / R, np.sqrt(1 - a / R)
    source, values, phases = _regional_newton_source(
        normalized,
        degree,
        max_order,
        s2,
        cap_degree,
        closed_embedding,
        vector=True,
        cap_coordinates=cap_coordinates,
        closed_coordinates=closed_coordinates,
    )
    orders = abs(phases)
    kernel_orders = np.r_[orders + 1, abs(orders - 1), orders]
    with backend_context("numpy"):
        _, gradient, _, _, _ = regional_potential_traces(
            SHBasis(max(1, max_order), max_order),
            degree,
            inner_radius=a,
            outer_radius=R,
            cap_degree=cap_degree,
            closed_embedding=closed_embedding,
            cap_coordinates=cap_coordinates,
            closed_coordinates=closed_coordinates,
            energy_degree=max(1, max_order),
            quadrature_order=8,
        )

    def field(grid, radii):
        """Integrate latitude in batches, sharing source work."""
        theta, phi = np.deg2rad(np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
        rho = np.broadcast_to(np.asarray(radii) / a, theta.shape)
        if np.any((theta <= 0) | (theta >= np.pi) | (rho <= 0) | ~np.isfinite(rho)):
            raise ValueError("Evaluate at positive radii and off the polar axes.")
        output = np.zeros((3, grid.size, flat.shape[1]))
        output_errors = np.zeros((grid.size, 3, flat.shape[1]))
        if not active.size:
            return output.reshape((3, grid.size) + batch), output_errors.reshape(
                (grid.size, 3) + batch
            )
        B = np.empty((3, grid.size, active.size))
        errors = np.zeros((grid.size, 3, active.size))
        surface = rho == 1
        if np.any(surface):
            points = SphericalGrid(theta=grid.theta[surface], phi=grid.phi[surface])
            options = dict(
                inner_radius=a,
                outer_radius=R,
                cap_degree=cap_degree,
                closed_embedding=closed_embedding,
                cap_coordinates=cap_coordinates,
                closed_coordinates=closed_coordinates,
                relative_tolerance=relative_tolerance,
            )
            br, er = regional_newton_trace(normalized, points, degree, max_order, **options)
            A, ea = regional_newton_trace(
                normalized, points, degree, max_order, quantity="vector_potential", **options
            )
            B[0, surface] = br
            B[1:, surface] = (np.stack((-A[1], A[0])) - gradient(points) @ normalized) / 2
            errors[surface] = (er + ea / 2)[..., None]
        selected = np.flatnonzero(~surface)
        pairs, inverse = np.unique(
            np.stack((rho[selected], np.cos(theta[selected])), axis=-1),
            axis=0,
            return_inverse=True,
        )
        integrals = np.empty((3, len(pairs), 3 * phases.size, active.size))
        estimates = np.empty((len(pairs), 3))
        for first in range(0, len(pairs), 16):
            part = slice(first, first + 16)
            radius, target = pairs[part].T
            total = np.zeros((3, len(radius), kernel_orders.size, active.size))
            for region in range(3):
                start = 2 if region == 0 else degree + 3 + (region - 1) * (cap_degree + 1)
                count = degree + 1 if region == 0 else cap_degree + 1
                if not np.any(values[:, :2]) and not np.any(values[:, start : start + count]):
                    estimates[part, region] = 0
                    continue
                contains = (
                    abs(target) < c
                    if region == 0
                    else (target > c if region == 1 else target < -c)
                )
                cuts = (
                    target[contains] / c
                    if region == 0
                    else np.sqrt((target[contains] ** 2 - c * c) / s2)
                )
                if region == 0 and closed_coordinates == "sine-graded":
                    cuts = 2 / np.pi * np.arcsin(cuts)
                lo, hi = (-1.0, 1.0) if region == 0 else (0.0, 1.0)

                def integrand(x, region=region, radius=radius, target=target):
                    mu, _, density = source(x, region)
                    kernel = _spherical_newton_kernel(max_order + 1, radius, target, mu)
                    return np.swapaxes(kernel[:, kernel_orders], 1, 2)[..., None] * density

                value, error, info = quad_vec(
                    integrand,
                    lo,
                    hi,
                    points=np.unique(cuts),
                    epsabs=0.0,
                    epsrel=relative_tolerance,
                    full_output=True,
                )
                if not info.success:
                    raise RuntimeError(
                        f"Layer-potential quadrature failed in region {region}: {info.message}"
                    )
                total += value
                estimates[part, region] = error
            integrals[:, part] = total
        if selected.size:
            data = integrals[:, inverse].reshape(3, selected.size, 3, phases.size, -1)
            plus, minus, vertical = (data[:, :, j] for j in range(3))
            mu, sine, r = (
                v[:, None, None]
                for v in (np.cos(theta[selected]), np.sin(theta[selected]), rho[selected])
            )
            S = (plus + minus) / 2
            T = -mu * (plus - minus) / 2 + sine * vertical
            angle = phi[selected, None] * orders
            h = np.where(phases < 0, np.sin(angle), np.cos(angle))
            dh = np.where(phases < 0, np.cos(angle), -np.sin(angle))
            B[0, selected] = np.einsum(
                "pm,pmb->pb", h, (-mu * S[0] - sine * S[2] + orders[:, None] * T[0]) / (r * sine)
            )
            B[1, selected] = np.einsum("pm,pmb->pb", h, S[0] / r + S[1])
            B[2, selected] = np.einsum("pm,pmb->pb", dh, T[0] / r + T[1])
            # Include Fourier synthesis and geometric prefactors in
            # the estimate. Adaptive estimates are not strict bounds.
            factor = (
                np.sqrt(phases.size)
                * (2 + max_order)
                * (1 + 1 / rho[selected])
                / np.sin(theta[selected])
            )
            errors[selected] = (estimates[inverse] * factor[:, None])[..., None]
        output[..., active] = B * scales[active]
        output_errors[..., active] = errors * scales[active]
        return output.reshape((3, grid.size) + batch), output_errors.reshape(
            (grid.size, 3) + batch
        )

    return field
