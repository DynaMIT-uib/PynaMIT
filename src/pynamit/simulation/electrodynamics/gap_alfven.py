"""Upper boundary of the gap circuits: the Alfven load and its forcing.

On the coupling sphere R_M the circuits close through a passive Alfven
load (handoff, Sections 2-3; minimal specification, Section 4). With the
load potential phi on R_M and the radial current j (outward), the load
is the variational inverse of the inclination-weighted form

    a_A(phi, psi) = int Sigma_A [|c| grad phi . grad psi
                    + (a . grad phi)(a . grad psi) / |c|] dS.

Here c = bhat . n, a = bhat - c n and Sigma_A = 1/(mu0 v_A).
The ideal lift and conductance come from ``alfven_surface_form``.
On load functions g_k, K_kl = a_A(g_k, g_l) and J_ki = <g_k, j_i>.
The work and reference forcing are

    D_A = J^T K^-1 J,    s_i = -<j_i, g_M>,

where ``g_M = Phi_ref - R_A j_ref`` enters as the potential part
``-<j_i, Phi_ref>`` and the load part ``J^T K^-1 J_ref``, J_ref the
load moments of the reference current (handoff, Section 3).

Use polynomials or splines in the crossing cosine tau times
``(1 - tau^2)^(m/2)`` and cos or sin(m phi). The branches share
their value at grazing, tau = 0. Finite load energy requires zero
slope there. Remove the global constant with a single mean-free
condition, compatible with zero net current through R_M.

Carry the footprint Gauss rule in tau to R_M. The separatrix
sheets arrive on the grazing curve as line currents. To use the
same load for magnetic closure, pair the Alfvén sheet with
rotated harmonic gradients in this same quadrature.
"""

import numpy as np
from kompe import SphericalGrid
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.special import eval_jacobi

from pynamit.simulation.electrodynamics.alfven import alfven_surface_form
from pynamit.simulation.electrodynamics.gap_inductance import (
    _label_gradient,
    _rotated_harmonic_blocks,
    _shell_vectors,
    gap_cap_footprints,
    gap_shell_quadrature,
    sheet_measures,
)


def _crossing_gradient_map(part, x):
    """Map unit label-sphere gradients to the traced unit sphere.

    x = signed tau = sin(lambda). Differentiate the Cartesian
    crossing position along label south and east. Project onto
    model south and east and solve J.T grad = grad_label. At the
    grazing curve the first coordinate tangent runs along B, so
    the zero tau-slope constraint removes the singular energy.
    """
    grid = part["grid"]
    shape = part["solid_angle"].shape
    rule = {**part["rule"], "x": x, "dx": np.ones_like(x)}
    unit = _shell_vectors(grid).T.reshape((3,) + shape)
    north, longitude = _label_gradient(unit, rule)
    east = longitude / np.sqrt(1.0 - x**2)[None, :, None]
    t, p = np.deg2rad(np.asarray(grid.theta)), np.deg2rad(np.asarray(grid.phi))
    theta_hat = np.stack((np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)))
    phi_hat = np.stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    directions = np.stack((-north, east)).reshape(2, 3, -1)
    axes = np.stack((theta_hat, phi_hat))
    transpose = np.einsum("icp,jcp->pij", directions, axes)
    return np.moveaxis(np.linalg.inv(transpose), 0, -1)


def gap_grazing_gradient(top, columns, width=0.18, degree=10):
    """Differentiate the signed upper chart across grazing.

    On the upper sphere x = branch * tau is a smooth signed
    latitude coordinate at a simple fold. Unlike the field, the
    Cartesian map has a common derivative. Fit only positions.
    Preserve the longitude derivative and use the original map
    away from this collar. Return J^(-T), where J maps label
    south and east to physical south and east.
    """
    if columns <= 0 or len(top["tau"]) % columns or degree < 1 or not 0 < width < 1:
        raise ValueError("Specify a resolved signed-latitude interval and longitude grid.")
    x = (top["branch"] * top["tau"])[::columns]
    window = abs(x) < width
    near = abs(x) < width / 2
    if window.sum() <= degree or not (x[near] < 0).any() or not (x[near] > 0).any():
        raise ValueError("Resolve the signed chart on both sides of the fold.")
    grid = top["grid"]
    position = _shell_vectors(grid)
    phi = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    south = np.cross(east, position)
    z = x / width
    fit = np.polynomial.legendre.legvander(z[window], degree)
    derivative = np.polynomial.legendre.legder(np.eye(degree + 1))
    slopes = np.polynomial.legendre.legvander(z[near], degree - 1) @ derivative
    weights = np.linalg.lstsq(fit.T, slopes.T, rcond=None)[0].T
    scale = -np.sqrt(1 - x[near] ** 2) / width
    tangent = (
        (scale[:, None] * weights @ position.T.reshape(3, -1, columns)[:, window]).reshape(3, -1).T
    )

    use = np.repeat(near, columns)
    gradient = top["gradient_map"].copy()
    J = np.linalg.inv(gradient[:, :, use].transpose(2, 1, 0))
    J[:, 0, 0] = np.sum(tangent * south[use], axis=1)
    J[:, 1, 0] = np.sum(tangent * east[use], axis=1)
    if np.any(np.linalg.det(J) <= 0):
        raise ArithmeticError("The upper chart lost orientation.")
    gradient[:, :, use] = np.linalg.inv(J).transpose(2, 1, 0)
    return gradient


def gap_upper_boundary(
    main_field,
    items,
    inner_radius,
    outer_radius,
    *,
    cap_count=64,
    longitude_count=None,
    flux_weighted_sheets=False,
):
    """Return the footprint quadrature of the coupling sphere R_M.

    A dictionary with the cap crossings of both branches, south then
    north: ``grid`` (model coordinates), physical ``area`` (m^2), main
    ``field`` (3, nodes), the radial current ``jr`` (items, nodes) in
    A/m^2, the cap variable ``tau``, the ``branch`` (-1 south, +1
    north), the magnetic ``longitude`` (radians) and the ``azimuth`` of
    magnetic north (cos, sin). The gradient map converts angular
    gradients from label to model south and east. Sheets on the grazing
    curve: ``sheet_grid``, ``sheet_current`` (items, points) in A per
    radian, ``sheet_longitude`` and ``sheet_weight`` (radians).
    """
    max_order = max(item[2] for item in items)
    traced = getattr(main_field, "traced", False)
    if longitude_count is None:
        longitude_count = 16 * (max_order + 1) if traced else 4 * max_order + 2
    caps = gap_cap_footprints(
        main_field,
        items,
        inner_radius,
        outer_radius,
        cap_count,
        longitude_count,
        flux_weighted_sheets=flux_weighted_sheets,
    )
    parts, sheets = gap_shell_quadrature(
        main_field, items, inner_radius, outer_radius, outer_radius, caps, 2
    )
    return upper_boundary_from_shell(main_field, items, outer_radius, caps["rule"], parts, sheets)


def upper_boundary_from_shell(main_field, items, outer_radius, rule, parts, sheets):
    """Evaluate the metric and currents from traced cap crossings."""
    max_order = max(item[2] for item in items)
    traced = getattr(main_field, "traced", False)
    branches = ((parts[0], -1, rule["tau"][::-1]), (parts[-1], 1, rule["tau"]))
    longitude = np.deg2rad(rule["longitude"])
    shape = (rule["tau"].size, longitude.size)
    theta, phi, maps = [], [], []
    result = {key: [] for key in ("area", "field", "jr", "tau", "branch", "longitude", "azimuth")}
    for part, sign, tau in branches:
        theta.append(part["grid"].theta)
        phi.append(part["grid"].phi)
        result["area"].append(outer_radius**2 * part["solid_angle"].ravel())
        result["field"].append(part["field"].reshape(3, -1))
        result["jr"].append(part["jr"].reshape(len(items), -1))
        result["tau"].append(np.broadcast_to(tau[:, None], shape).ravel())
        result["branch"].append(np.full(tau.size * longitude.size, float(sign)))
        result["longitude"].append(np.broadcast_to(longitude[None, :], shape).ravel())
        result["azimuth"].append(part["rule"]["azimuth"].reshape(2, -1))
        if traced:
            maps.append(_crossing_gradient_map(part, sign * tau))
        else:
            cos, sin = result["azimuth"][-1]
            maps.append(np.array([[cos, sin], [-sin, cos]]))
    upper = {key: np.concatenate(value, axis=-1) for key, value in result.items()}
    upper["gradient_map"] = np.concatenate(maps, axis=-1)
    upper["grid"] = SphericalGrid(theta=np.concatenate(theta), phi=np.concatenate(phi))
    upper.update(sheet_measures(sheets))
    # Line current delivered into the upper sheet at each grazing
    # point. A current on the last closed line passes the apex.
    passing = np.array([item[0] == "sheet_closed" for item in items], dtype=bool)
    upper["edge_current"] = np.where(passing[:, None], 0.0, upper["sheet_current"])
    upper["radius"] = float(outer_radius)
    upper["item_count"] = len(items)
    upper["max_order"] = max_order
    return upper


def load_spline(degree, *, piece_degree=12):
    """Return degree + 1 clamped voltage functions in tau.

    Use uniform knots to limit coupling of polar and grazing
    errors. The default degree twelve resolves the magnetic work
    and the third voltage derivative in the IGRF wind tests.
    Smaller spaces span one polynomial interval.
    """
    if piece_degree < 1 or degree < 1:
        raise ValueError("Specify positive voltage and spline degrees.")
    p = min(piece_degree, degree)
    knots = np.r_[np.zeros(p), np.linspace(0, 1, degree + 2 - p), np.ones(p)]
    return BSpline(knots, np.eye(degree + 1), p, extrapolate=False)


def _load_profiles(order, degree, tau, branch, *, spline=None):
    """Evaluate the paired voltage profiles and their tau derivatives.

    A shared value and zero slopes at the rim leave N-1 free
    coefficients per leg. Omit the common constant for m=0.
    For the global trial the derivative of tau^2 P_k^(2,m)(1-2 tau) is
    (k+2) tau P_k^(1,m+1)(1-2 tau). Its Jacobi weight absorbs the
    leading rim and polar factors in the meridional gradient energy.
    """
    if spline is None:
        k = np.arange(degree - 1)[:, None]
        x = 1 - 2 * tau
        value = tau**2 * eval_jacobi(k, 2, order, x)
        slope = (k + 2) * tau * eval_jacobi(k, 1, order + 1, x)
        rim, drim = np.ones_like(tau), np.zeros_like(tau)
    else:
        # Equal first two coefficients impose zero derivative
        # at tau=0. Share their value, keeping all other
        # coefficients independent on the two legs.
        f = spline(tau).T
        df = spline(tau, 1).T
        value, slope = f[2:], df[2:]
        rim, drim = f[0] + f[1], df[0] + df[1]
    values = np.vstack((value * (branch > 0), value * (branch < 0)))
    slopes = np.vstack((slope * (branch > 0), slope * (branch < 0)))
    if order:
        values = np.vstack((rim, values))
        slopes = np.vstack((drim, slopes))
    return values, slopes


def load_functions(upper, rows, max_order, load_degree, *, spline=None, profile_ids=None):
    """Evaluate voltages and physical gradients in the load basis."""
    tau, branch = upper["tau"][rows], upper["branch"][rows]
    s = np.sqrt(1 - tau**2)  # cosine of label latitude
    cap_values, sheet_values, gradients = [], [], []
    # For splines the latitude profiles before the polar
    # factor are shared by all longitude orders.
    if profile_ids is not None and (spline is None or not len(profile_ids) or profile_ids[0] != 0):
        raise ValueError("A spline strip must include the common rim value first.")
    if spline is not None:
        values, slopes = _load_profiles(1, load_degree, tau, branch, spline=spline)
        if profile_ids is not None:
            values, slopes = values[profile_ids], slopes[profile_ids]
    for order in range(max_order + 1):
        if spline is None:
            f, df = _load_profiles(order, load_degree, tau, branch)
        else:
            start = int(order == 0)
            f, df = values[start:], slopes[start:]
        # Label gradient of s^m f(tau) T(m phi) on the unit sphere.
        # d/dtheta = -branch s d/dtau. Cancel 1/s at the poles.
        profile = s**order * f
        reduced = s ** max(order - 1, 0) * f
        south = -branch * (s ** (order + 1) * df - order * tau * reduced)
        angle = order * upper["longitude"][rows]
        phases = [(np.cos, -order * np.sin(angle))]
        if order:
            phases.append((np.sin, order * np.cos(angle)))
        for phase, dphase in phases:
            trig = phase(angle)
            cap_values.append(profile * trig)
            gradients.append(np.stack((south * trig, reduced * dphase)))
            rim = np.zeros((len(f), upper["sheet_longitude"].size))
            if order:
                rim[0] = phase(order * upper["sheet_longitude"])
            sheet_values.append(rim)

    cap_values = np.concatenate(cap_values)
    sheet_values = np.concatenate(sheet_values)
    G = np.zeros((3, tau.size, len(cap_values)))
    G[1:] = (
        np.einsum(
            "abp,bkp->apk", upper["gradient_map"][:, :, rows], np.concatenate(gradients, axis=1)
        )
        / upper["radius"]
    )
    return cap_values, sheet_values, G


def _load_integrals(
    upper,
    rows,
    mass_density,
    max_order,
    load_degree,
    boris_speed,
    rotated=None,
    *,
    spline=None,
    profile_ids=None,
):
    """Pair gradients with the load and optional magnetic tests.

    On a strip one may select the supported spline profiles,
    including the shared rim value as the first entry.
    """
    cap_values, sheet_values, G = load_functions(
        upper, rows, max_order, load_degree, spline=spline, profile_ids=profile_ids
    )
    normal = np.zeros_like(upper["field"][:, rows])
    normal[0] = 1.0
    lift, weight = alfven_surface_form(
        upper["field"][:, rows], mass_density, normal, upper["area"][rows], boris_speed=boris_speed
    )
    perpendicular = np.einsum("abp,bpk->apk", lift, G)
    weighted = perpendicular * weight[None, :, None]
    work = weighted.reshape(-1, len(cap_values)).T
    stiffness = work @ perpendicular.reshape(-1, len(cap_values))
    moments = None
    if rotated is not None:
        # Both the sheet -S grad(phi) and the harmonics
        # -rhat x grad_Omega Y carry a minus sign.
        tests = np.einsum("abp,bpk->apk", lift[:, 1:], rotated)
        moments = work @ tests.reshape(-1, tests.shape[-1]) / upper["radius"] ** 2
    return cap_values, sheet_values, stiffness, moments


def _rim_slopes(upper, sheet_basis, order):
    """Project W dot U at tangency on the load longitude modes.

    W = -n cross grad_Omega Y. U is the tangent of the unit
    sphere in signed south coordinate x = -branch * tau. Average
    the two sides and interpolate the even part in tau squared.
    This differentiates only the chart, never the solution.
    """
    longitude = upper["sheet_longitude"]
    columns = len(longitude) // 2
    rows = np.argsort(upper["tau"][::columns], kind="stable")[:4]
    take = rows[:, None] * columns + np.arange(columns)
    z = upper["tau"][take[:, 0]]
    inverse = upper["gradient_map"][:, :, take].transpose(2, 3, 1, 0)
    south = np.linalg.inv(inverse)[..., 0] / np.sqrt(1 - z**2)[:, None, None]
    tangent = south[:2].mean(axis=0)
    if len(z) == 4:
        tangent += (tangent - south[2:].mean(axis=0)) * z[0] ** 2 / (z[2] ** 2 - z[0] ** 2)

    rim = upper["sheet_grid"]
    grid = SphericalGrid(theta=rim.theta[:columns], phi=rim.phi[:columns])
    slope = np.empty((columns, sheet_basis.n.size))
    for points, rotated in _rotated_harmonic_blocks(sheet_basis, grid):
        slope[points] = -np.einsum("pa,apk->pk", tangent[points], rotated)
    phase = longitude[:columns, None] * np.arange(1, order + 1)
    modes = np.column_stack((np.ones(columns), np.cos(phase), np.sin(phase)))
    return np.linalg.lstsq(modes, slope, rcond=None)[0]


def _rim_gradients(upper, rows, order):
    """Return g and grad_Omega g with unit slope per rim mode.

    Use g = x (1-x^2)^(m/2) T_m(lambda). Its gradient along
    the grazing line is zero, its derivative along U is T_m.
    """
    z = upper["tau"][rows, None]
    x = -upper["branch"][rows, None] * z
    m = np.arange(1, order + 1)
    angle = upper["longitude"][rows, None] * m
    cosine, sine = np.cos(angle), np.sin(angle)
    mode = np.column_stack((np.ones(len(z)), cosine, sine))
    phase = np.column_stack((np.zeros(len(z)), -m * sine, m * cosine))
    powers = np.r_[0, m, m]
    s = np.sqrt(1 - z**2)
    factor = s ** (powers - 1)
    value = x * s * factor * mode
    south = (1 - (powers + 1) * z**2) * factor * mode
    east = x * factor * phase
    gradient = np.einsum(
        "abp,bpj->apj", upper["gradient_map"][:, :, rows], np.stack((south, east))
    )
    return value, gradient


def gap_alfven_load(
    upper,
    mass_density,
    *,
    load_degree=24,
    max_order=None,
    boris_speed=None,
    equivalent_count=0,
    sheet_basis=None,
    local_profiles=False,
    retain_values=True,
):
    """Return the Alfven load ``D_A = J^T K^-1 J`` and its parts.

    ``mass_density`` in kg/m^3 at the cap crossings of ``upper``
    (``gap_upper_boundary``), or a scalar; ``boris_speed`` as in
    ``alfven_surface_admittance_operator``. Load functions have
    azimuthal orders up to ``max_order`` (default: the items') and
    polynomial degree ``load_degree`` on each branch. With
    ``local_profiles`` use the same number of coefficients in
    clamped splines, retaining the common rim value.

    Returns a dictionary: ``K`` (load stiffness, S), ``J`` (load moments
    of every circuit, A; equivalent currents carry none), ``D``
    (circuits x circuits, ohm), and the load-function values at the cap
    crossings (``cap_values``) and on the grazing curve
    (``sheet_values``), (functions, points). Set ``retain_values``
    to False to integrate J in blocks and omit the sampled tests
    when no subsequent projection of reference currents is needed.

    With a magnetic ``sheet_basis``, also return ``sheet_moments``
    for each FAC against -rhat x grad_Omega Y, integrated over
    solid angle. These moments close the magnetic circuit with
    the same K_M = -S grad(phi) that delivers the load power.
    Lower equivalent currents have no upper contribution.

    For piecewise splines, integrate the part of the magnetic
    test W = -n cross grad_Omega Y along the grazing field via
    div K_M = j_r. A gradient with this component need not
    have finite load energy. Its direct integral can converge
    poorly with interior knots. In a single polynomial interval
    retain the direct projection of the sampled sheet.
    """
    max_order = upper["max_order"] if max_order is None else int(max_order)
    tau = upper["tau"]
    density = np.broadcast_to(mass_density, tau.shape)
    # Keep the lift of the tangential gradients local to a block.
    # The mean and the flux moments use both branches together.
    if load_degree < 1 or max_order < 0:
        raise ValueError("Load degree must be positive and azimuthal order nonnegative.")
    spline = load_spline(load_degree) if local_profiles else None
    # Two branch profiles per phase and one rim mode for m > 0.
    count = 2 * (load_degree - 1) * (2 * max_order + 1) + 2 * max_order
    if not count:
        raise ValueError("The constrained load space needs a nonconstant function.")
    if retain_values:
        cap_values = np.empty((count, tau.size))
    else:
        J = np.zeros((count, upper["jr"].shape[0]))
        integral = np.zeros(count)
    K = np.zeros((count, count))
    block = max(1, 2**18 // count)
    split_gradient = sheet_basis is not None and spline is not None and spline.k < load_degree
    if split_gradient:
        slopes = _rim_slopes(upper, sheet_basis, max_order)
        charge = np.zeros((upper["jr"].shape[0], len(slopes)))
        average = np.zeros(len(slopes))
    if sheet_basis is None:
        blocks = ((slice(i, i + block), None) for i in range(0, tau.size, block))
    else:
        moments = np.zeros((count, sheet_basis.n.size))
        blocks = _rotated_harmonic_blocks(sheet_basis, upper["grid"], max_points=block)
    for rows, rotated in blocks:
        if split_gradient:
            # The integrator takes -W, so add grad_Omega g.
            g, gradient = _rim_gradients(upper, rows, max_order)
            rotated += gradient @ slopes
            measure = upper["area"][rows, None] * g
            charge += upper["jr"][:, rows] @ measure
            average += measure.sum(axis=0)
        values, sheet_values, stiffness, local = _load_integrals(
            upper, rows, density[rows], max_order, load_degree, boris_speed, rotated, spline=spline
        )
        if retain_values:
            cap_values[:, rows] = values
        else:
            weighted = values * upper["area"][rows]
            integral += weighted.sum(axis=1)
            J += weighted @ upper["jr"][:, rows].T
        K += stiffness
        if sheet_basis is not None:
            moments += local
    # One constant gauge on both branches, including the glued rim.
    # A traced area element may depend on label longitude.
    K = 0.5 * (K + K.T)
    load = {"K": K}
    if retain_values:
        mean = cap_values @ (upper["area"] / upper["area"].sum())
        cap_values -= mean[:, None]
        sheet_values -= mean[:, None]
        load.update(cap_values=cap_values, sheet_values=sheet_values)
        J = gap_load_moments(load, upper, upper["jr"].T, upper["sheet_current"].T)
    else:
        mean = integral / upper["area"].sum()
        J -= mean[:, None] * (upper["jr"] @ upper["area"])
        J += _upper_integral(
            sheet_values - mean[:, None], upper["sheet_current"].T, upper["sheet_weight"]
        )
    # Positive stiffness after removing the single gauge is
    # essential to a passive inverse. Fail on an unresolved load.
    phi = cho_solve(cho_factor(K), J)
    D = J.T @ phi
    if sheet_basis is not None:
        load["sheet_moments"] = phi.T @ moments
    if split_gradient:
        # g vanishes on the rim. Its area mean still multiplies
        # the total current through the caps and the two lines.
        net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
        charge -= np.outer(net, average / upper["area"].sum())
        load["sheet_moments"] -= (charge @ slopes) / upper["radius"]
    D = 0.5 * (D + D.T)
    if equivalent_count:
        J = np.pad(J, ((0, 0), (0, equivalent_count)))
        D = np.pad(D, (0, equivalent_count))
    return dict(load, J=J, D=D)


def _upper_integral(tests, samples, weights):
    """Integrate against samples with a leading point axis."""
    weights = weights.reshape((-1,) + (1,) * (np.ndim(samples) - 1))
    return np.tensordot(tests, samples * weights, axes=1)


def gap_load_moments(load, upper, cap_current, sheet_current):
    """Return the load moments ``int g_k jr dS`` of a current on R_M.

    ``cap_current`` (A/m^2) at the cap crossings of ``upper`` and
    ``sheet_current`` (A per radian) on the grazing curve, with trailing
    axes allowed (for example time samples).
    """
    return _upper_integral(load["cap_values"], cap_current, upper["area"]) + _upper_integral(
        load["sheet_values"], sheet_current, upper["sheet_weight"]
    )


def gap_upper_potential_forcing(upper, cap_potential, sheet_potential, *, equivalent_count=0):
    """Return ``s_i = -<j_i, Phi>_M`` in watt per unit amplitude.

    ``cap_potential`` (V) at the cap crossings of ``upper`` and
    ``sheet_potential`` on the grazing curve; trailing axes allowed.
    The line currents enter as delivered into the upper sheet
    (``edge_current``; all of ``sheet_current`` when a rule lacks it),
    so the outside does no work on a current that passes the apex on
    the last closed line.
    """
    edge = upper.get("edge_current", upper["sheet_current"])
    work = _upper_integral(upper["jr"], cap_potential, upper["area"]) + _upper_integral(
        edge, sheet_potential, upper["sheet_weight"]
    )
    if equivalent_count:
        padding = np.zeros((equivalent_count,) + work.shape[1:])
        work = np.concatenate((work, padding))
    return -work


def gap_reference_load_forcing(load, moments):
    """Return the load part ``J^T K^-1 J_ref`` of the upper forcing.

    ``moments`` are the load moments of the reference current
    (``gap_load_moments``); trailing axes allowed.
    """
    return load["J"].T @ cho_solve(cho_factor(load["K"]), np.asarray(moments))


def _hemispheric_basis(
    tau, branch, longitude, max_order, load_degree, *, gradients=True, elements=None
):
    """Evaluate the voltage functions of the hemispheric load.

    Every function lives on one cap (branch) only,

        g = c**m P_k^(0,m)(2s - 1) T_m(lon),    s = 1 - tau**2 = c**2,

    with k = 0 .. load_degree - 1, omitting k = 0 for m = 0: that
    constant is the cap's gauge. ``s`` is the flux coordinate of the
    cap (``FluxCapProfile``), so the functions are smooth on each cap
    and need no condition at its edge s = 1. With d/dtheta = -branch c
    d/dtau on the label sphere, the label gradient of c**m Q(s) T is

        (branch tau c**(m-1) (2 s Q' + m Q) T,  c**(m-1) Q T'),

    regular at the pole and at the cap edge. Returns the values
    (functions, points), the label gradients (2, functions, points) or
    None, and the ``owner`` branch of every function.
    With local elements, replace the radial profiles by continuous
    quadratics on the swept band and Jacobi modes beyond it.
    """
    c = np.sqrt(np.clip(1.0 - tau**2, 0.0, 1.0))
    s = c**2
    x = 2.0 * s - 1.0
    values, slopes, owner = [], [], []
    fitted = elements is not None and elements.contour
    label = tau
    if fitted:
        # At fixed u the fitted coordinate changes along longitude.
        # dV/du = V_v/u_v and V_phi|u = V_phi|v - V_v u_phi/u_v.
        ncol = len(elements.contour)
        column = np.rint(longitude * (ncol / (2 * np.pi))).astype(int) % ncol
        v = elements.reference_u(tau**2, column)
        label = np.sqrt(v)
        if gradients:
            _, stretch, tilt = elements.physical_u(v, column)
            # Use the continuous limits at the rim and pole.
            du = 2 * np.sqrt(v * (1 - v)) * stretch
            north = np.divide(2 * tau * c, du, out=1 / np.sqrt(stretch), where=du > 0)
            east = np.divide(np.sqrt(1 - v), c, out=np.ones_like(v), where=c > 0)
            drift = np.divide(tilt, du * c, out=np.zeros_like(v), where=du > 0)
    for order in range(int(max_order) + 1):
        if elements is None:
            k = np.arange(0 if order else 1, int(load_degree))[:, None]
            Q = eval_jacobi(k, 0, order, x)
            profile = c**order * Q
            if gradients:
                # Jacobi derivative with the factor d(2s-1)/ds.
                dQ = np.where(
                    k > 0,
                    (k + order + 1) * eval_jacobi(np.maximum(k - 1, 0), 1, order + 1, x),
                    0.0,
                )
                if order:
                    meridional = tau * c ** (order - 1) * (2.0 * s * dQ + order * Q)
                    zonal = c ** (order - 1) * Q
                else:
                    meridional = 2.0 * tau * c * dQ
                    zonal = np.zeros_like(Q)
        else:
            profile, meridional, zonal = elements.voltage(label, order, load_degree)
        angle = order * longitude
        phases = [(np.cos(angle), -order * np.sin(angle))]
        if order:
            phases.append((np.sin(angle), order * np.cos(angle)))
        for trig, dtrig in phases:
            for side in (1.0, -1.0):
                on = branch == side
                values.append(profile * trig * on)
                if gradients:
                    if fitted:
                        along = meridional * trig * on
                        slopes.append(
                            np.stack(
                                (side * along * north, zonal * dtrig * on * east + along * drift)
                            )
                        )
                    else:
                        slopes.append(
                            np.stack((side * meridional * trig * on, zonal * dtrig * on))
                        )
                owner += [side] * len(profile)
    slopes = np.concatenate(slopes, axis=1) if gradients else None
    return np.concatenate(values), slopes, np.asarray(owner)


def hemispheric_load_functions(upper, rows, max_order, load_degree):
    """Return values, physical gradients and owners at cap crossings.

    ``values`` (functions, points) of ``_hemispheric_basis`` at the
    crossings ``rows`` of ``upper``, their gradients ``G`` (3, points,
    functions) in model components on R_M, and the ``owner`` branch
    (+1 north, -1 south) of every function.
    """
    values, slopes, owner = _hemispheric_basis(
        upper["tau"][rows],
        upper["branch"][rows],
        upper["longitude"][rows],
        max_order,
        load_degree,
        elements=upper.get("elements"),
    )
    G = np.zeros((3, values.shape[1], len(values)))
    G[1:] = np.einsum("abp,bkp->apk", upper["gradient_map"][:, :, rows], slopes) / upper["radius"]
    return values, G, owner


def gap_hemispheric_load(
    upper,
    mass_density,
    *,
    load_degree=24,
    max_order=None,
    boris_speed=None,
    sheet_basis=None,
    retain_values=True,
    tube_form=None,
):
    """Return the Alfvén load with one independent sheet per cap.

    For a transported shear termination, supply tube_form instead
    of mass_density. It pairs south/east label derivatives with
    the integrated conductance (S) of each cell. The current and
    edge measures stay on the physical boundary. The magnetic
    moments then come from the paths, never a local closing sheet.

    Physics. Above R_M the open lines carry outgoing shear Alfvén
    waves. On every open line the wave relates the current it carries
    away to the potential across the field, with the Alfvén
    conductance Sigma_A = 1/(mu0 v_A). In weak form, over one cap,

        a_A(phi, w) = int Sigma_A grad_perp(phi) . grad_perp(w) dA_perp
                    = <w, j>_M + int w I dlon   (every w on the cap),

    with j the radial current density at the crossings and I (A per
    radian) the line current on the last open lines, which reaches R_M
    at the edge of the cap (``upper["edge_current"]``; a current on the
    last closed line passes the apex and enters neither load). Inside,
    -div_perp(Sigma_A grad_perp(phi)) = j; at the edge,
    Sigma_A d_n(phi) = I, so the edge current enters the sheet there.
    Nothing crosses the edge into the other cap. The two caps are
    separate sheets, because their open lines leave into different
    lobes; the old common sheet joined them where the last closed line
    touches R_M. The conjugate voltage is w = w_ref + phi, where
    w_ref is the open-circuit voltage. In a matched shear model it
    is twice the incoming voltage. The continued magnetic return
    adds an inductive correction to recover the scalar potential.

    On a centred dipole, in the flux coordinates (s, lon) of a cap,

        a_A = Sigma_A int [ s sqrt(4 - 3 s) d_s(phi) d_s(w)
              + d_lon(phi) d_lon(w) / (s sqrt(4 - 3 s)) ] ds dlon,

    regular at the cap edge s = 1, where the lines graze R_M. The
    quadrature here uses the same perpendicular form on R_M
    (``alfven_surface_form``) and so also applies to traced fields.

    Each cap's constant is its gauge, so every circuit must carry zero
    net current into each cap (``gap_circuit_basis`` with
    ``hemispheric=True``).

    Returns ``K`` (S), ``J`` (A), ``D = J^T K^-1 J`` (ohm), the
    ``owner`` cap of every voltage function, their values at the
    crossings and on the edges (``cap_values``, ``sheet_values``) and,
    with a magnetic ``sheet_basis``, the ``sheet_moments`` of the
    closing current -S grad(phi) on R_M, exactly as ``gap_alfven_load``.
    """
    max_order = upper["max_order"] if max_order is None else int(max_order)
    tau = upper["tau"]
    if tube_form is None:
        if mass_density is None:
            raise ValueError("Supply mass_density for a local shear load.")
        density = np.broadcast_to(mass_density, tau.shape)
    elif mass_density is not None or boris_speed is not None or sheet_basis is not None:
        raise ValueError("Supply only the transported load or the local load.")
    elif np.shape(tube_form) != (tau.size, 2, 2):
        raise ValueError("Use one transverse form per crossing.")
    else:
        tube_form = np.asarray(tube_form)
        # A positive global stiffness matrix can conceal an active cell.
        if (
            not np.isrealobj(tube_form)
            or not np.isfinite(tube_form).all()
            or not np.allclose(tube_form, tube_form.swapaxes(1, 2), rtol=1e-12, atol=0)
            or not np.all(np.linalg.eigvalsh(tube_form) > 0)
        ):
            raise ValueError("Each transverse form must be symmetric positive definite.")
    if load_degree < 2 or max_order < 0:
        raise ValueError("The hemispheric load needs load_degree >= 2.")
    if np.any(np.isnan(upper["sheet_branch"])):
        raise ValueError("The hemispheric load needs the leg of every line-current point.")
    count = 2 * (load_degree - 1) + 4 * load_degree * max_order
    K = np.zeros((count, count))
    J = np.zeros((count, upper["jr"].shape[0]))
    cap_values = np.empty((count, tau.size)) if retain_values else None
    block = max(1, 2**18 // count)
    if sheet_basis is None:
        blocks = ((slice(i, i + block), None) for i in range(0, tau.size, block))
    else:
        moments = np.zeros((count, sheet_basis.n.size))
        blocks = _rotated_harmonic_blocks(sheet_basis, upper["grid"], max_points=block)
    for rows, rotated in blocks:
        if tube_form is None:
            values, G, owner = hemispheric_load_functions(upper, rows, max_order, load_degree)
            normal = np.zeros_like(upper["field"][:, rows])
            normal[0] = 1.0
            lift, weight = alfven_surface_form(
                upper["field"][:, rows],
                density[rows],
                normal,
                upper["area"][rows],
                boris_speed=boris_speed,
            )
            perpendicular = np.einsum("abp,bpk->apk", lift, G)
            work = (perpendicular * weight[None, :, None]).reshape(-1, count).T
            K += work @ perpendicular.reshape(-1, count)
        else:
            values, slopes, owner = _hemispheric_basis(
                tau[rows], upper["branch"][rows], upper["longitude"][rows], max_order, load_degree
            )
            G = slopes.transpose(2, 0, 1)
            K += G.reshape(-1, count).T @ (tube_form[rows] @ G).reshape(-1, count)
        J += (values * upper["area"][rows]) @ upper["jr"][:, rows].T
        if retain_values:
            cap_values[:, rows] = values
        if rotated is not None:
            # As in gap_alfven_load: the sheet -S grad(phi) and the
            # harmonics -rhat x grad_Omega Y both carry a minus sign.
            tests = np.einsum("abp,bpk->apk", lift[:, 1:], rotated)
            moments += work @ tests.reshape(-1, tests.shape[-1]) / upper["radius"] ** 2
    # The edge of each cap is s = 1 (tau = 0) on its own branch.
    edge, _, owner = _hemispheric_basis(
        np.zeros(upper["sheet_longitude"].size),
        upper["sheet_branch"],
        upper["sheet_longitude"],
        max_order,
        load_degree,
        gradients=False,
        elements=upper.get("elements"),
    )
    J += _upper_integral(edge, upper["edge_current"].T, upper["sheet_weight"])
    K = 0.5 * (K + K.T)
    phi = cho_solve(cho_factor(K), J)
    D = J.T @ phi
    load = {"K": K, "J": J, "D": 0.5 * (D + D.T), "owner": owner}
    if sheet_basis is not None:
        load["sheet_moments"] = phi.T @ moments
    if retain_values:
        load["cap_values"] = cap_values
        load["sheet_values"] = edge
    return load


def complete_lobe_rim(upper, load, items, load_order):
    """Close the extra longitude modes of the voltage on the rim.

    A load of order L may resolve more phases than the volume
    currents. A pair of opposite edge currents, compensated by the
    passing current, has no field in the gap and no rotational
    return moment. The missing phases therefore cost only a load
    solve. Return their neutral test measures and update the edge
    delivery and the conjugate work matrices in place. The total
    currents on the two legs in the gap stay unchanged.
    """
    # Use the same A per radian profiles as the volume rim modes.
    edge = upper["edge_current"]
    weight = upper["sheet_weight"]
    north = edge[items.index(("sheet_north", 0, 0, "cos"))]
    south = edge[items.index(("sheet_south", 0, 0, "cos"))]
    order = np.arange(upper["max_order"] + 1, load_order + 1)
    angle = order[:, None] * upper["sheet_longitude"]
    phase = np.vstack((np.cos(angle), np.sin(angle)))
    phase -= np.average(phase, axis=1, weights=north * weight)[:, None]
    pair = phase * (north - south)
    # For currents x and extra pairs c, minimize the load loss
    # (J x + B c)^T K^-1 (J x + B c), i.e. equal rim voltages.
    B = load["sheet_values"] @ (pair * weight).T
    factor = cho_factor(load["K"])
    X = cho_solve(factor, B)
    c = -np.linalg.solve(B.T @ X, X.T @ load["J"])
    upper["edge_current"] = edge + c.T @ pair
    load["J"] = load["J"] + B @ c
    D = load["J"].T @ cho_solve(factor, load["J"])
    load["D"] = 0.5 * (D + D.T)
    return pair * weight
