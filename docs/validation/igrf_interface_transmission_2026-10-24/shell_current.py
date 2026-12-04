"""Toroidal magnetic energy from a joined scalar Poisson problem.

On each physical sphere, -Delta_S psi = j_r and
b_T = -n cross grad_S psi (the benchmark uses mu0=1). Thus
integral |b_T|^2 dS = integral psi dI = F* L^-1 F.
The source includes the actual volume FAC and line-sheet measures.
The scalar is continuous across each separating curve; its normal
derivative jump follows from the line source in the weak equation.
No current is smoothed or truncated to global spherical harmonics.

Only the numerical Poisson trial is approximated. Geometry, source,
trial and quadrature convergence remain separate checks. This reuses
the existing CPU surface factor/source adjoint, not an exterior load
or a new physical state. The returned source object is also useful for
independent field, charge and mixed-work checks.
"""

import numpy as np
from boundary_current import BoundaryCurrent
from circuit_sheet_work import angle_source_rule
from closed_hodge_check import CHARTS, dual_vectors, meridian
from closed_local_sources import labels_fourier
from experiments.igrf.surface_scalar import splines
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from kompe.math import LinearMap
from numpy.polynomial.legendre import legvander
from scipy.interpolate import BSpline
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import (
    tube_jacobian,
    tube_radial_jacobian,
    tube_radius,
    tube_sheet_geometry,
)
from surface_form import SurfaceForm, poisson_inverse


def cap_angle(coordinate, radius):
    """Invert the shell's normalized dipole-colatitude coordinate.

    With sin(theta)=sqrt(r/R)*cos(a), q=1-theta/theta_separator.
    Use a sine-product identity near q=0, not subtraction of two
    nearly equal squared sines. The physical traced chart is unchanged.
    """
    s = np.sqrt(radius / OUTER)
    beta = np.arctan2(s, np.sqrt((OUTER - radius) / OUTER))
    delta = beta * np.asarray(coordinate)
    return np.arctan2(np.sqrt(np.sin(delta) * np.sin(2 * beta - delta)), np.sin(beta - delta))


def cap_coordinate(angle, radius):
    """Return q and dq/da, regular as the shell approaches r=R.

    q is linear in reference dipole colatitude, including at the pole.
    In contrast, 1-cos(a) develops an artificial square-root layer near
    the separator as r approaches R, even for smooth magnetic fields.
    Rationalize the angle difference; no endpoint shift is needed.
    """
    s, c = np.sqrt(radius / OUTER), np.sqrt((OUTER - radius) / OUTER)
    beta = np.arctan2(s, c)
    sa, ca = np.sin(angle), np.cos(angle)
    z = np.sqrt(c**2 + s**2 * sa**2)
    delta = np.arctan2(s * sa**2 / (z + c * ca), c * z + s**2 * ca)
    return delta / beta, s * sa / (beta * z)


def shell_scalar_bases(intervals, degree, radius):
    """Build the closed and cap splines on a sphere of fixed radius.

    A cap interval is placed in the same angle a as its source,
    but the scalar field is a spline in colatitude q. Near grazing
    q~a² below R: map the knots, leaving the closed chart unchanged.
    """
    closed = splines(intervals, degree)
    knots = cap_coordinate(np.pi / 2 * closed.t, radius)[0]
    knots[closed.t == 0], knots[closed.t == 1] = 0, 1
    return closed, BSpline(knots, closed.c, degree)


def shell_current_source(geometry, coordinates, radius, rule, *, degree=7):
    """Prepare conserved volume and sheet loads on one physical sphere.

    ``rule=(intervals, m, longitudes, order)`` controls only the joined
    Poisson trial and its integration. ``coordinates`` is the same
    physical current map used by the independent harmonic observer.
    Its tied boundary-potential lifting is irrelevant to this purely
    toroidal volume energy. It remains present in the total model.
    """
    if not INNER < radius < OUTER:
        raise ValueError("Use a strictly interior sphere.")
    intervals, m, nv, order = rule
    P, M = coordinates["degree"], coordinates["m"]
    raw, logs = coordinates["regular"], coordinates["logarithmic"]
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    v, dv = np.arange(nv) * (2 * np.pi / nv), 2 * np.pi / nv
    V, Vlog = labels_fourier(v, M), labels_fourier(v, (logs.shape[0] - 1) // 2)
    basis, cap_basis_scalar = shell_scalar_bases(intervals, degree, radius)
    edges = np.unique(basis.t)
    rows, volume, lines = [], [], []
    # The cap source angle and numerator profiles are independent of
    # radius and hemisphere. Angle coordinates have only two distinct
    # profiles (m=0 and m>0), not one large copy per Fourier phase.
    cap_basis = coordinates["cap_basis"]
    cap_edges = cap_angle(np.unique(cap_basis_scalar.t), radius)
    cap_angles = angle_source_rule(cap_edges, order, logarithmic=False)[0]
    powers = cap_basis.powers[np.r_[0, np.repeat(np.arange(1, cap_basis.order + 1), 2)]]
    _, first = np.unique(powers, return_index=True)
    cap_values = cap_basis.values(cap_angles, phases=first)
    cap_groups = []
    indices = np.arange(size).reshape(P + 1, width)
    for i, power in enumerate(np.unique(powers)):
        phases = np.flatnonzero(powers == power)
        values = cap_values[:, :, i : i + 1]
        cap_groups.append((values, V[:, phases], indices[: values.shape[1], phases].ravel()))
    del cap_values
    for patch, chart in enumerate(CHARTS):
        region, leg = chart
        cap = region == "cap"
        angles = (
            cap_edges
            if cap
            else np.arcsin(edges * np.sqrt(radius / (OUTER - (OUTER - radius) * edges**2)))
        )
        theta, wt, wt_log = angle_source_rule(angles, order, logarithmic=not cap)
        q, dq = cap_coordinate(theta, radius) if cap else meridian(theta, region, radius)
        if cap:
            a, da = theta, np.ones_like(theta)
            linear = -tube_radius(region, a, 0)[1]
            quadratic = OUTER - INNER - linear
            f = (
                2
                * (OUTER - radius)
                / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
            )
            dr = tube_radial_jacobian(region, a, f)
            df = -dr[:, 0] / dr[:, 2]
        else:
            distance = np.sqrt(radius - INNER + (OUTER - radius) * np.sin(theta) ** 2)
            a = np.arctan2(distance, np.sqrt(OUTER - radius) * np.cos(theta))
            f = np.sqrt(OUTER - radius) * np.sin(theta) / distance
            da = f
            df = np.sqrt(OUTER - radius) * (radius - INNER) * np.cos(theta) / distance**3
        aa, vv = np.broadcast_arrays(a[:, None], v)
        labels = np.column_stack(
            (aa.ravel(), vv.ravel(), np.broadcast_to(f[:, None], aa.shape).ravel())
        )
        x, J = tube_jacobian(geometry[region], labels)
        J = J[:, :, leg].reshape(*aa.shape, 3, 3)
        tangents = np.stack(
            (
                (J[..., 0, :] * da[:, None, None] + J[..., 2, :] * df[:, None, None])
                / dq[:, None, None],
                J[..., 1, :],
            ),
            axis=-2,
        )
        dual, area = dual_vectors(tangents)
        n = x[:, leg].reshape(*aa.shape, 3) / radius
        weights = area * (wt * dq)[:, None] * dv
        start = len(rows)
        rows.extend((patch, q[i], dual[i], n[i], weights[i]) for i in range(len(q)))
        flux = current_flux_density(
            geometry[region]["boundaries"][INNER],
            aa,
            vv,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )[:, 0].reshape(aa.shape)
        measure = (1 - 2 * leg) * flux * (wt * da)[:, None] * dv
        offset = (1 + leg) * size if cap else 0
        rings = slice(start, len(rows))
        if cap:
            volume.extend(
                (0, rings, profiles, phases, measure, raw[offset + selected])
                for profiles, phases, selected in cap_groups
            )
        else:
            profiles = legvander(2 * np.sin(a) ** 2 - 1, P)[..., None]
            volume.append((0, rings, profiles, V, measure, raw[:size]))
        if not cap:
            # cos(a)^2=(R-r)/(R-a_inner)*cos(theta)^2. Integrate the
            # endpoint logarithm by its exact product weights, while
            # retaining the smooth geometrical factor da/dtheta.
            log_measure = (
                (1 - 2 * leg)
                * flux
                * ((wt_log + wt * np.log((OUTER - radius) / (OUTER - INNER))) * da)[:, None]
                * dv
            )
            volume.append((0, rings, np.ones((len(a), 1, 1)), Vlog, log_measure, logs))
            continue
        sheet = tube_sheet_geometry(geometry["cap"])
        F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        profile = ((1 - 2 * leg) * dv * F)[:, None] * V
        lines.append(
            (0, chart, 0.0, profile, raw[3 * size + leg * width : 3 * size + (leg + 1) * width])
        )
    form = SurfaceForm(
        *(np.array([row[i] for row in rows]) for i in range(5)),
        charts=CHARTS,
        intervals=intervals,
        m=m,
        degree=degree,
        bases=[cap_basis_scalar if chart[0] == "cap" else basis for chart in CHARTS],
    )
    return BoundaryCurrent(form, volume, lines, raw.shape[1], -1)


def shell_toroidal_form(
    geometry, coordinates, radius, rule, *, degree=7, poisson_rtol=1e-12, metric_path=None
):
    """Apply F* L^-1 F using the same joined surface Poisson equation.

    Return both the energy action and its physical source, so field
    integrals, net current and source work can be checked independently.
    Reuse the low-memory iterative inverse of this same Poisson form.
    Its tolerance is explicit. Fine cap knots make the assembled band
    factor less accurate in floating point; the quadrature action avoids
    that assembled-matrix cancellation. Direct factors remain available
    on SurfaceForm for separate comparisons, not an automatic fallback.
    ``metric_path`` optionally stores the unchanged Poisson metric in
    a new read-only file, with lifetime managed by the caller.
    """
    source = shell_current_source(geometry, coordinates, radius, rule, degree=degree)
    form = source.form
    solve, _ = poisson_inverse(form, rtol=poisson_rtol, metric_path=metric_path)
    loads, shape = source.source_load, form.shape

    def action(amplitudes):
        rhs = loads(np.asarray(amplitudes).reshape(loads.shape[1], -1))
        # Only radial (CF) sources enter toroidal magnetic energy.
        # Do not solve the identically zero DF right-hand sides.
        potential = solve(rhs[..., 0, :])
        dual = np.zeros((*shape, 2, potential.shape[-1]), dtype=potential.dtype)
        dual[..., 0, :] = potential
        return loads.adjoint()(dual)

    energy = LinearMap(
        (source.count, source.count),
        np.dtype(float),
        lambda x: action(x)[:, 0],
        lambda x: action(x)[:, 0],
        action,
        action,
    )
    return energy, source


def toroidal_gap_form(geometry, coordinates, rule, *, radial_order, poisson_rtol, degree=7):
    """Prepare integral F(r)* L(r)^-1 F(r) dr for repeated current work.

    Use positive Gaussian weights in t=sqrt(R-r), as in the independent
    radial controls. Each shell integrates |b_T|^2 over physical area;
    only dr remains here. There is no toroidal field in the lower ball.
    Keep every current family and mixed term in the given coordinates.

    Cache numerical operators, not their preparation geometry. The
    caller must budget their combined storage and control angular,
    radial and iterative errors. No density, boundary condition or
    extra dynamic state enters this magnetic-energy integration.
    """
    radii, weights = gap_shell_quadrature(radial_order)
    forms = []
    for radius, weight in zip(radii, weights, strict=True):
        energy, source = shell_toroidal_form(
            geometry, coordinates, radius, rule, degree=degree, poisson_rtol=poisson_rtol
        )
        forms.append(weight * energy)
        del source
    return sum(forms[1:], forms[0])
