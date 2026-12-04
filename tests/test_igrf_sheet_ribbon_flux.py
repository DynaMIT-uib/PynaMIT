"""Independent signed Stokes checks for the gap's magnetic ribbons."""

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools import observe_coupled_electric as electric
from scripts.tools import observe_sheet_poloidal_ribbons as observer
from scripts.tools.observe_ribbon_potential_flux import potential_flux_moments

from tests.test_igrf_field_line_geometry import exact_dipole_map


def conical_ribbons():
    """Return oriented conical loops and their angular area factors."""
    z, w = roots_legendre(24)
    theta, left, right = 0.8, 0.3, 1.1
    sin = np.sin(theta)

    def arc(r, phi, dr, dv):
        n = np.stack(
            np.broadcast_arrays(sin * np.cos(phi), sin * np.sin(phi), np.cos(theta)), axis=-1
        )
        az = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
        return r[:, None] * n, r, dr[:, None] * n + (r * dv * sin)[:, None] * az

    for lo, hi in [(observer.INNER, observer.OUTER), (observer.INNER, 1.37), (1.06, 1.37)]:
        rs = (lo + hi + (hi - lo) * z) / 2
        vs = (left + right + (right - left) * z) / 2
        dr = (hi - lo) * w / 2
        dv = (right - left) * w / 2
        zero = np.zeros_like(z)
        edges = [
            arc(rs, np.full_like(z, left), dr, zero),
            arc(np.full_like(z, hi), vs, zero, dv),
            arc(rs, np.full_like(z, right), -dr, zero),
            arc(np.full_like(z, lo), vs, zero, -dv),
        ]
        yield (
            tuple(np.concatenate(v) for v in zip(*edges, strict=True)),
            lo,
            hi,
            (right - left) * sin**2,
        )


def test_poloidal_perimeter_matches_analytic_current_in_cone():
    """Constant degree-one j_DF gives an explicit conical flux."""
    a, R = observer.INNER, observer.OUTER
    basis = SHBasis(1, 1, legendre_method="scipy")
    coeff = np.zeros((2, basis.coefficient_count, 1))
    # sqrt(R-r)*j_DF is linear in the regular radial coordinate.
    coeff[:, np.asarray(basis.m) == 0, 0] = np.sqrt(R - a) / 2
    image = (R**4 - a**4) / (12 * R**3)

    def primitive(r):
        return -(2 * R / 3 + image) * r**2 / 2 + r**3 / 4 + a**4 / (12 * r)

    loops, expected = [], []
    for perimeter, lo, hi, area in conical_ribbons():
        loops.append(perimeter)
        expected.append(area * (primitive(hi) - primitive(lo)))
    actual = observer.finite_ribbon_flux(loops, basis, coeff, 32)[:, 0]
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=5e-12)


def test_potential_ribbon_flux_matches_dipole_and_uniform_field():
    """Integrate B through the cone independently of its perimeter."""
    a, R = observer.INNER, observer.OUTER
    basis = SHBasis(3, 3, legendre_method="scipy")
    y10 = (np.asarray(basis.n) == 1) & (np.asarray(basis.m) == 0)
    for perimeter, lo, hi, area in conical_ribbons():
        full, own = potential_flux_moments(basis, *perimeter)
        lower, upper = full[:, y10].ravel()
        # Scalar potentials (a/r)^2 cos(theta) and (r/R) cos(theta).
        # Br is continuous across the lower sphere in both cases.
        np.testing.assert_allclose(
            [3 * lower + (a / R) ** 2 * upper, upper],
            area * np.array([a**2 * (1 / lo - 1 / hi), (hi**2 - lo**2) / (2 * R)]),
            atol=2e-13,
        )
        np.testing.assert_allclose(
            own[:, y10].ravel(),
            area * np.array([a / 3 * (lo == a), R / 2 * (hi == R)]),
            atol=2e-13,
        )


def test_transverse_aperture_orientation_on_tilted_dipole(monkeypatch):
    """Compare surface flux with integral of x cross dx / 2."""
    geometry = {s: dict(region=s) for s in ("closed", "cap")}
    monkeypatch.setattr(electric, "tube_jacobian", exact_dipole_map)

    def constant_field(geo, region, u, v, m, rule):
        a = np.arcsin(
            np.sqrt(
                1 - observer.OUTER / u
                if region == "cap"
                else (u - observer.INNER) / (observer.OUTER - observer.INNER)
            )
        )
        out = np.zeros((2, 2, 2, 2, 3))
        for leg in (0, 1):
            rb, *_ = electric.leg_ribbon(geo, region, leg, a, v, 1, 0, order=rule[0])
            out[leg, 0, :, 0] = -rb["area_weights"][:, :, 0].sum(-1)
        return out, None

    monkeypatch.setattr(observer, "sheet_ribbon_map", constant_field)
    z, w = roots_legendre(40)
    z, w = (1 + z) / 2, w / 2
    paths = []
    exact = []
    for reg, ub in [("cap", [1.54, 1.61]), ("closed", [1.38, 1.45])]:
        for along in ("apex", "longitude"):
            u0, u1 = ub if along == "apex" else [np.mean(ub)] * 2
            v0, v1 = (0.7, 0.7) if along == "apex" else (0.6, 0.8)
            a0, a1 = np.arcsin(
                np.sqrt(
                    1 - observer.OUTER / np.array([u0, u1])
                    if reg == "cap"
                    else (np.array([u0, u1]) - observer.INNER) / (observer.OUTER - observer.INNER)
                )
            )
            for seen in (0, 1) if reg == "cap" else (None,):
                paths.append([reg, seen, along, 0.7, [u0, u1], [v0, v1]])
                value = np.zeros(3)
                for leg, sign in [(seen, 1)] if reg == "cap" else [(0, -1), (1, 1)]:
                    for ff, orientation in ((0, -1), (1, 1)):
                        labels = np.column_stack(
                            (a0 + (a1 - a0) * z, v0 + (v1 - v0) * z, np.full_like(z, ff))
                        )
                        x, J = exact_dipole_map(geometry[reg], labels)
                        dl = w[:, None] * ((a1 - a0) * J[:, 0, leg] + (v1 - v0) * J[:, 1, leg])
                        value += sign * orientation * np.cross(x[:, leg], dl).sum(0) / 2
                    for aa, vv, orientation in ((a0, v0, 1), (a1, v1, -1)):
                        labels = np.column_stack((np.full_like(z, aa), np.full_like(z, vv), z))
                        x, J = exact_dipole_map(geometry[reg], labels)
                        value += (
                            sign
                            * orientation
                            * np.cross(x[:, leg], w[:, None] * J[:, 2, leg]).sum(0)
                            / 2
                        )
                exact.append(value)
    result = observer.native_ribbon_flux(geometry, paths, 1, [20, 32, 12, 24])
    np.testing.assert_allclose(result[:, 0, 0], exact, rtol=2e-11, atol=5e-13)
