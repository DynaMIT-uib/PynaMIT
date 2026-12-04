"""Admissibility and independent Green checks for closed log FAC.

These CPU reference calculations enlarge the experimental source space,
not the ionospheric law. A closed tube has one alpha on both legs. The
logarithm is at its separating surface; it is neither a softened sheet
nor a separately prescribed endpoint current.
"""

import numpy as np
import pytest
import sympy as sp
from scripts.tools.check_igrf_boundary_field import (
    current_flux_density,
    endpoint_coordinates,
    endpoint_sheet_current,
    endpoint_sources,
    prepare_endpoint_geometry,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import (
    curve_current_field,
    prepare_tube_geometry,
    tube_jacobian,
)

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def closed_dipole_endpoints():
    """Trace the two endpoints of each analytic dipole tube."""
    return prepare_endpoint_geometry(dipole, INNER, "closed", degree=20, longitudes=8)


def test_closed_log_profile_preserves_polynomials_and_has_one_endpoint_coefficient():
    """Higher radial factors add freedom, but no new log residue."""
    u = INNER + (OUTER - INNER) * np.array([0.0, 0.13, 0.61, 0.97])
    longitude = np.array([0.2, 0.7, 1.3, 2.1])
    polynomial = source_profile("closed", u, longitude, 3, 2)
    np.testing.assert_array_equal(
        polynomial, source_profile("closed", u, longitude, 3, 2, closed_profile="polynomial")
    )
    logarithmic = source_profile("closed", u, longitude, 3, 2, closed_profile="logarithmic")
    np.testing.assert_allclose(
        logarithmic, polynomial * np.log((OUTER - u) / (OUTER - INNER))[:, None]
    )
    np.testing.assert_array_equal(logarithmic[0], 0)
    # P_p(1)=1: p=0 supplies the minimal independent log coefficient.
    x = sp.symbols("x", positive=True)
    for degree in range(4):
        profile = sp.legendre(degree, 1 - 2 * x)
        assert sp.limit(profile, x, 0) == 1
        assert sp.limit((profile - 1) * sp.log(x), x, 0) == 0


def test_closed_log_is_smooth_at_the_equator_and_uses_the_same_footprint_distance():
    """An apex-radius profile has no |latitude| cusp at the equator."""
    mu = sp.symbols("mu", real=True)
    a, R = sp.symbols("a R", positive=True)
    u = a * R / (R - (R - a) * mu**2)
    profile = sp.log((R - u) / (R - a))
    assert sp.simplify((1 - mu**2) - a / u * (R - u) / (R - a)) == 0
    assert sp.simplify(profile.subs(mu, -mu) - profile) == 0
    assert sp.simplify(profile.subs(mu, 0)) == 0
    assert sp.simplify(sp.diff(profile, mu).subs(mu, 0)) == 0
    # The two logarithmic profiles differ by the smooth log(a/u).
    assert sp.simplify(sp.diff(profile - sp.log(1 - mu**2) + sp.log(a / u), mu)) == 0


def test_closed_log_flux_is_shared_balanced_and_integrable(closed_dipole_endpoints):
    """The endpoints carry equal fluxes with opposite signs."""
    angles = np.array([0.1, 0.7, 1.2, np.pi / 2 - 1e-6])
    longitude = np.array([0.2, 0.7, 1.3, 2.1])
    options = dict(radial_degree=0, longitude_degree=2, cap_profile="grazing")
    _, flux = endpoint_sources(
        closed_dipole_endpoints, angles, longitude, **options, closed_profile="logarithmic"
    )
    np.testing.assert_array_equal(flux.sum(axis=1), 0)
    polynomial = current_flux_density(closed_dipole_endpoints, angles, longitude, **options)
    np.testing.assert_allclose(flux[:, 0], polynomial * (2 * np.log(np.cos(angles)))[:, None])
    # Analytic dipole tube flux is |F|=1/u^2. Its endpoint log is
    # integrable, and its angle-coordinate density tends to zero.
    u, du = endpoint_coordinates("closed", angles)
    expected = du / u**2 * 2 * np.log(np.cos(angles))
    np.testing.assert_allclose(flux[:, 0, 0], expected, rtol=2e-8, atol=2e-13)
    x = sp.symbols("x", positive=True)
    assert sp.integrate(sp.log(x) ** 2, (x, 0, 1)) == 2
    assert sp.limit(x * sp.log(x), x, 0) == 0


def test_closed_log_green_current_matches_independent_dipole_solution(closed_dipole_endpoints):
    """Solve div_S K=-alpha*B_r directly, without a Green kernel.

    Let q=sin(theta)^2, k=a/R. Integrating the axisymmetric continuity
    equation from the pole gives K_theta=-F(q)/(a^2*sqrt(q)), where
    F=(q-k)log((q-k)/(1-k))-q log(q)+k log(k) in the closed belt.
    It is continuous and zero at the separating footprint. Its
    derivative, but not K itself, has the required logarithm.
    """
    k = INNER / OUTER
    errors = []
    for order in (20, 40):
        error = []
        for angle in (0.45, 1.0, 1.5):
            u, _ = endpoint_coordinates("closed", angle)
            q = INNER / u
            z = np.sqrt(1 - q)
            points = INNER * np.array([[np.sqrt(q), 0, z], [np.sqrt(q), 0, -z]])
            current = endpoint_sheet_current(
                closed_dipole_endpoints,
                points,
                angle=angle,
                longitude=0,
                order=order,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
                closed_profile="logarithmic",
            ).sum(axis=2)[..., 0]
            F = (q - k) * np.log((q - k) / (1 - k)) - q * np.log(q) + k * np.log(k)
            etheta = np.array([[z, 0, -np.sqrt(q)], [-z, 0, -np.sqrt(q)]])
            expected = -F / (INNER**2 * np.sqrt(q)) * etheta
            error.append(np.linalg.norm(current - expected))
        errors.append(max(error))
    assert errors[1] < errors[0] / 3
    assert errors[1] < 3e-6


def test_closed_log_matches_free_stream_and_normal_rate_without_a_new_sheet():
    """The local Faraday balance uses the same FAC at both endpoints.

    x is physical conormal distance, t=n cross grad(x), and
    K=grad(psi)+n cross grad(chi). R_ab maps K_b to E_a. Smooth
    geometry contributes lower asymptotic orders, so the leading
    log balance is beta_dot+2*R_tt*chi_log-R_tm*B_r*alpha_log=0.
    beta is the TOTAL normal magnetic field; it is not an extra state.
    """
    x = sp.symbols("x", positive=True)
    alpha, Br, chi, beta, Rtm, Rtt = sp.symbols("alpha Br chi beta R_tm R_tt", real=True)
    psi = -Br * alpha * x**2 * sp.log(x) / 2
    stream = chi * x**2 * sp.log(x)
    Km, Kt = sp.diff(psi, x), sp.diff(stream, x)
    jr = Br * alpha * sp.log(x)
    # The non-log constants are handled by the regular source family.
    assert sp.simplify(sp.diff(Km, x) + jr) == -3 * Br * alpha / 2
    residual = beta * sp.log(x) + sp.diff(Rtm * Km + Rtt * Kt, x)
    coefficient = beta + 2 * Rtt * chi - Rtm * Br * alpha
    assert (
        sp.simplify(residual - coefficient * sp.log(x)) == 3 * Rtt * chi - 3 * Rtm * Br * alpha / 2
    )
    assert sp.limit(Km, x, 0) == sp.limit(Kt, x, 0) == 0
    # Rescaling the footprint coordinate changes chi_log by c^2,
    # whereas the alpha_log amplitude itself is unchanged.
    c = sp.symbols("c", positive=True)
    assert sp.expand_log(sp.log(c * x), force=True) == sp.log(c) + sp.log(x)
    assert sp.limit(chi * (c * x) ** 2 * sp.log(c * x) / (x**2 * sp.log(x)), x, 0) == chi * c**2


def test_closed_log_volume_field_matches_independent_dipole_ampere_solution():
    """The volume and both endpoint returns must use the same source.

    For dipole flux p=1/u, b=F(p)*grad(phi) obeys curl(b)=F'(p)*B0.
    Integrating F'=alpha from p=1/R gives the exact axisymmetric
    field, with zero field outside the closed-current region.
    """
    geometry = prepare_tube_geometry(dipole, "closed", degree=20, along_degree=16, longitudes=4)
    label = np.array([0.8, 0.7, 0.4])
    point = tube_jacobian(geometry, label[None])[0][0, 0]
    p = 1 / endpoint_coordinates("closed", label[0])[0]
    k = 1 / OUTER
    F = (p - k) * np.log((p - k) / (1 / INNER - k)) - p * np.log(INNER * p) + k * np.log(INNER * k)
    expected = F / np.hypot(*point[:2]) * np.array([-np.sin(label[1]), np.cos(label[1]), 0])
    errors = []
    for order, segments in ((10, 32), (16, 64), (24, 128)):
        actual = curve_current_field(
            geometry,
            point,
            label,
            order=order,
            segments=segments,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
            closed_profile="logarithmic",
        )[:, 0]
        errors.append(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    assert errors[1] < errors[0] / 4
    assert errors[2] < errors[1] / 4
    assert errors[-1] < 3e-6


def test_log_current_has_finite_magnetic_field_but_can_need_subleading_log_squared_trace():
    """A logarithmic source can have nonanalytic magnetic traces.

    A planar field-aligned source j_z=log(x) gives b_y=x log(x)-x,
    with bounded field and no jump at x=0. For an oblique volume source
    ending at a boundary, a second angular harmonic of its log(r)
    forcing resonates with the 2-D Poisson operator. Its particular
    vector potential has r^2*log(r)^2, hence a bounded r*log(r)^2
    magnetic trace. This is subleading to existing sheet log fields;
    it is not a new prescribed sheet or finite-jump lifting.
    """
    x = sp.symbols("x", positive=True)
    b = x * sp.log(x) - x
    assert sp.diff(b, x) == sp.log(x)
    assert sp.limit(b, x, 0) == 0
    assert sp.integrate(b**2, (x, 0, 1)) == sp.Rational(17, 27)
    r, angle = sp.symbols("r angle", positive=True)
    potential = r**2 * sp.log(r) ** 2 * sp.cos(2 * angle) / 8
    laplacian = (
        sp.diff(potential, r, 2) + sp.diff(potential, r) / r + sp.diff(potential, angle, 2) / r**2
    )
    assert sp.simplify(laplacian - (sp.log(r) + sp.Rational(1, 4)) * sp.cos(2 * angle)) == 0
    assert sp.limit(sp.diff(potential, r), r, 0) == 0
