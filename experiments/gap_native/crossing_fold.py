"""Bound the magnetic energy of a short, locally closed current sheet.

Run with python -m experiments.gap_native.crossing_fold. A sheet
carries I(phi) A per radian of apex longitude from south to north
on arcs of fixed transit time. Return it along the radial projection
of each arc on the cut sphere. This particular closure isolates a
contractible loop. A distant return need not obey the same bound.

Inside the volume between the sheets use H = -I(phi) grad(phi)
with phi extended radially. Use zero outside. Its distributional
curl is precisely the pair of sheets, including for nonconstant I.
The solenoidal projection preserves that curl and can only lower
the full-space magnetic energy. Thus mu0 int |H|² dV bounds twice
the magnetic energy from above. Equality holds for a zonal dipole
current. No plasma or prescribed conductance enters this bound.
"""

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from experiments.gap_native.apex_shells import _grid
from experiments.gap_native.crossing_geometry import RC, RI, SPEED, tie_boundary
from experiments.gap_native.fixed_igrf import FixedIGRF
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import (
    TracedMainField,
    _runge_kutta,
    _unit_field,
    apex_surface,
    descend_from_apex,
)
from pynamit.geomagnetism.open_flux import _descend
from pynamit.simulation.electrodynamics.gap_inductance import _rotated_harmonic_blocks, _unit_gauss
from pynamit.simulation.electrodynamics.gap_tubes import _periodic


def fold_metric(field, longitude):
    """Curvature kappa = -R d²r/ds² and transverse width in m/rad.

    At grazing, s measures arclength along the main field. The
    tangential drift of the fold along B drops out of the width.
    """
    x, flux = apex_surface(field, RC, longitude)
    b = _unit_field(field, x)
    step = RC * 1e-5
    y = np.vstack((x + step * b, x - step * b))
    radial = y / np.linalg.norm(y, axis=1, keepdims=True)
    plus, minus = np.split(np.sum(_unit_field(field, y) * radial, axis=1), 2)
    curvature = -RC * (plus - minus) / (2 * step)
    width = np.linalg.norm(np.cross(b, _periodic(x, 1)), axis=1)
    grid = _grid(x)
    B = field.field_components(RC, grid.theta, grid.phi)
    np.testing.assert_allclose(width * np.linalg.norm(B, axis=0), flux, rtol=1e-8)
    if np.any(curvature <= 0):
        raise ValueError("A quadratic radial maximum is required at the fold.")
    return curvature, width


def flux_error(field, longitude, tau, pair):
    """Compare each crossing flux with that through the apex surface.

    Vary u in tau(u, phi) = u tau_tie(phi) about u=1. Differentiate
    the actual positions. The drift along u when differentiating
    in longitude cancels in the determinant. South is positive.
    """
    step = 0.01
    offset = np.array([-2, -1, 1, 2])[:, None]
    t = (tau * (1 + step * offset)).ravel()
    drop = RC * t**2 / (1 - t**2)
    apex, _ = apex_surface(field, RC + drop, np.tile(longitude, 4))
    side = np.repeat([-1.0, 1.0], len(t))
    x = descend_from_apex(field, np.tile(apex, (2, 1)), side, np.tile(drop, 2))
    du = np.einsum("i,sipc->spc", [1, -8, 8, -1], x.reshape(2, 4, -1, 3)) / (12 * step)
    dphi = _periodic(pair.swapaxes(0, 1), 1).swapaxes(0, 1)
    grid = _grid(pair.reshape(-1, 3))
    Br = field.field_components(RC, grid.theta, grid.phi)[0].reshape(2, -1)
    measured = Br * np.linalg.norm(np.cross(du, dphi), axis=2)
    _, density = apex_surface(field, RC / (1 - tau**2), longitude)
    expected = density * (2 * RC * tau**2 / (1 - tau**2) ** 2)
    return np.max(abs(measured / expected - np.array([[1], [-1]])))


def arc_nodes(field, longitude, tau, nodes):
    """Give q = X/r, r in m, dq/ds and ds in m from south to north.

    Both legs use the tangent along B. The southern quadrature
    starts from the apex and reverses its limits of integration.
    """
    apex, _ = apex_surface(field, RC / (1 - tau**2), longitude)
    starts = np.tile(apex, (2, 1))
    side = np.repeat([-1.0, 1.0], len(tau))
    ends, remaining = _descend(field, starts, np.full_like(side, RC), side, return_length=True)
    # Follow the same integration steps as the traced crossings.
    # Completed legs have zero weight in the last partial blocks.
    while np.any(remaining > 0):
        step = np.minimum(remaining, field.step * np.linalg.norm(starts, axis=1))
        for u, weight in zip(*_unit_gauss(nodes), strict=True):
            x = _runge_kutta(field, starts, side, step * u)
            r = np.linalg.norm(x, axis=1)
            b = _unit_field(field, x)
            q = x / r[:, None]
            tangent = (b - q * np.sum(b * q, axis=1, keepdims=True)) / r[:, None]
            yield q, r, tangent, weight * step
        starts = _runge_kutta(field, starts, side, step)
        remaining -= step
    np.testing.assert_allclose(starts, ends, rtol=0, atol=1e-6)


def loop_bound(field, longitude, tau, nodes):
    """Return the bound per I² dphi in H and oriented area in m².

    Write X = r q(u,phi), |q|=1. The volume element times
    |grad(phi)|² is |q_u|² dr du dphi / |q_u cross q_phi|.
    The oriented area of a loop from south to north, back on the
    cut, measures its linkage with any uniform magnetic field.
    """
    bound = np.zeros(2 * len(tau))
    area = np.zeros((2 * len(tau), 3))
    for q, r, tangent, ds in arc_nodes(field, longitude, tau, nodes):
        dphi = _periodic(q.reshape(2, -1, 3).swapaxes(0, 1), 1).swapaxes(0, 1).reshape(-1, 3)
        jac = np.sum(q * np.cross(dphi, tangent), axis=1)
        if np.any(jac <= 0):
            raise ArithmeticError("The projected arc chart changed orientation.")
        h = r - RC
        bound += ds * h * np.sum(tangent**2, axis=1) / jac
        area += (0.5 * ds * h * (r + RC))[:, None] * np.cross(q, tangent)
    return MU0 * bound.reshape(2, -1).sum(axis=0), area.reshape(2, -1, 3).sum(axis=0)


def stokes_linkage(field):
    """Compare harmonic path work with direct ribbon flux in Wb.

    Use all 195 nonconstant harmonics of IGRF 2020. The decaying
    field is the actual magnetic field. For the regular probe,
    Kelvin-transform its scalar potential. On the cut this changes
    B_r by -l/(l+1) for each harmonic. Off the cut its tangential
    field is (R/r)^3 times the original at the inverted radius.
    The probes are prescribed fields for this identity only.
    """
    # Independently project B_r on the cut. Use Schmidt norms.
    basis = SHBasis(13, 13)
    degree = np.asarray(basis.n)
    z, w = np.polynomial.legendre.leggauss(14)
    grid = SphericalGrid(
        theta=np.repeat(np.degrees(np.arccos(z)), 28),
        phi=np.tile(360 * np.arange(28) / 28, len(z)),
    )
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    radial = field.field_components(RC, grid.theta, grid.phi)[0]
    br = (2 * degree + 1) * (Y.T @ (radial * np.repeat(w, 28))) / (2 * 28)
    np.testing.assert_allclose(Y @ br, radial, rtol=0, atol=1e-17)
    regular = -degree / (degree + 1) * br
    scale = RC**2 / (degree * (degree + 1))
    longitude = 360 * np.arange(96) / 96
    for interval in (5, 0.32, 0.08, 0.02):
        tau, _, _ = tie_boundary(field, longitude, interval)
        direct = np.zeros((2, 2 * len(longitude)))
        harmonic = np.zeros_like(direct)
        for q, r, tangent, ds in arc_nodes(field, longitude, tau, 8):
            points = _grid(q)
            angle = np.radians(points.phi)
            east = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
            south = np.cross(east, q)
            dt = np.sum(south * tangent, axis=1)
            dp = np.sum(east * tangent, axis=1)
            h = r - RC
            # dS = (q cross dq/ds) rho d rho ds on the radial
            # ribbon. The end segments shrink to points.
            for u, weight in zip(*_unit_gauss(4), strict=True):
                rho = RC + u * h
                _, bt, bp = field.field_components(
                    np.stack((rho, RC**2 / rho)), points.theta, points.phi
                )
                flux = (dt * bp - dp * bt) * (weight * rho * h * ds)
                flux[1] *= (RC / rho) ** 3
                direct += flux

            # Stokes plus the analytic radial integral of each
            # harmonic. The sign follows W = -q cross grad Y.
            for i, W in _rotated_harmonic_blocks(basis, points):
                moment = -(dt[i, None] * W[0] + dp[i, None] * W[1])
                moment *= ds[i, None] * scale
                log_r = np.log1p(h[i, None] / RC)
                harmonic[0, i] += (moment * np.expm1(-degree * log_r)) @ br
                harmonic[1, i] += (moment * np.expm1((degree + 1) * log_r)) @ regular
        peak = np.max(abs(direct), axis=1)
        error = np.max(abs(harmonic - direct), axis=1) / peak
        print("IGRF and Kelvin, T [s], peak leg [Wb], Stokes error", interval, peak, error)
        assert np.max(error) < 1e-6
        # At the field line itself the normal IGRF component
        # vanishes. This adds one factor of height to the generic
        # cubic law. The regular probe agrees tangentially on R.
        if interval == 0.08:
            previous = peak
        if interval == 0.02:
            np.testing.assert_allclose(previous / peak, 4**5, rtol=1e-3)


def measure(field, count, nodes):
    """Check order-one sheet energy and a uniform horizontal probe."""
    longitude = np.arange(count) * (360 / count)
    phase = np.sin(np.radians(longitude))
    kappa, width = fold_metric(field, longitude)
    print("kappa", kappa.min(), kappa.max(), "width/R", width.min() / RC, width.max() / RC)
    print("T [s], tau relative error, paired flux error, L bound [H], L/L0, area m=1 [m²]")
    results = []
    for interval in (0.32, 0.16, 0.08, 0.04, 0.02):
        tau, pair, _ = tie_boundary(field, longitude, interval)
        error = flux_error(field, longitude, tau, pair)
        bound, area = loop_bound(field, longitude, tau, nodes)
        # r(s) - R = h - kappa s²/(2R) to leading order. Integrate
        # the parabola from -ell to ell with ell = v T/2.
        ell = SPEED * interval / 2
        leading = MU0 * 2 * kappa * ell**3 / (3 * RC * width)
        tau_error = np.max(abs(tau / (np.sqrt(kappa / 2) * ell / RC) - 1))
        inductance = 2 * np.pi * np.mean(phase**2 * bound)
        ratio = inductance / (2 * np.pi * np.mean(phase**2 * leading))
        moment = 2 * np.pi * np.mean(phase * (area @ field.frame[0]))
        if field.kind == "dipole":
            exact = 2 * MU0 * RC * (tau / (1 - tau**2) - np.arctanh(tau))
            np.testing.assert_allclose(bound, exact, rtol=1e-7, atol=0)
            # Independent polar integral of r² - RC² from the
            # equator to the crossing. Integrate sin²(phi) to pi.
            u, w = _unit_gauss(8)
            angle = np.arcsin(tau[0])
            rise = (tau[0] ** 2 - np.sin(angle * u) ** 2) / (1 - tau[0] ** 2)
            exact_area = np.pi * RC**2 * angle * (w @ (rise * (2 + rise)))
            np.testing.assert_allclose(moment, exact_area, rtol=1e-7, atol=0)
        print(interval, tau_error, error, inductance, ratio, moment)
        assert error < 1e-6
        assert np.max(abs(bound / leading - 1)) < 5e-3
        results.append((inductance, moment))
    return np.array(results)


def main():
    """Compare the analytic dipole and traced 2020 internal field."""
    dipole = TracedMainField(MainField(kind="dipole", epoch=2020), RI)
    measure(dipole, 16, 6)
    igrf = TracedMainField(FixedIGRF((RI - EARTH_RADIUS_M) / 1e3), RI)
    stokes_linkage(igrf)
    coarse = measure(igrf, 96, 4)
    fine = measure(igrf, 192, 8)
    print("Relative change under refinement", np.max(abs(coarse / fine - 1), axis=0))
    np.testing.assert_allclose(coarse, fine, rtol=1e-7, atol=0)
    np.testing.assert_allclose(fine[-2] / fine[-1], 8, rtol=1e-4)


if __name__ == "__main__":
    main()
