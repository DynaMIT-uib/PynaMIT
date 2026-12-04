"""Exact local cusp dynamics, not curved-gap convergence validation."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    pointwise_component_map,
    prepare_linear_evolution,
)
from scipy.integrate import quad
from scipy.special import zeta
from scripts.tools.check_normal_trace import (
    footprint_test_grid,
    footprint_weak_faraday,
    spherical_weak_faraday,
)

from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


def test_hall_step_is_continuous_but_has_no_initial_energy_space_derivative():
    """The exactly solved local Hall step has a genuine initial layer.

    Normalize time by L/D and magnetic amplitude by the Hall drive.
    The odd Fourier modes obey q_n' + n*q_n = 1, q_n(0)=0.
    Their potential magnetic energy metric, apart from a fixed units
    factor, is 1/n. Thus ||q'||_H²=sum_odd exp(-2*n*t)/n
    =atanh(exp(-2*t)) at positive time, but diverges at t=0.
    Meanwhile q_n=(1-exp(-n*t))/n gives continuous magnetic fields in
    that norm. This does not say that the scalar energy derivative
    diverges: U(t)=O(t²*log(1/t)) has U'(0)=0.
    This is an exact planar example, not acceptance of the native gap.
    """
    xp = get_array_module()
    n = 2 * xp.arange(8192, dtype=float) + 1
    times = np.array([0.001, 0.01, 0.1])
    A = diagonal_linear_map(-n)
    advance = prepare_linear_evolution(A, xp.ones(n.size), method="exponential")
    q = xp.concatenate(list(advance(xp.zeros(n.size), times)), axis=-1)
    expected = -xp.expm1(-n[:, None] * xp.asarray(times)) / n[:, None]
    np.testing.assert_allclose(q, expected, rtol=4e-13, atol=1e-18)
    rate = A(q) + 1
    rate_norm_squared = xp.sum(rate**2 / n[:, None], axis=0)
    np.testing.assert_allclose(rate_norm_squared, np.arctanh(np.exp(-2 * times)), rtol=5e-13)

    # Every new initial-rate octave retains nonzero energy norm.
    initial_octaves = np.array([float(xp.sum(1 / n[N : 2 * N])) for N in (512, 1024, 2048)])
    np.testing.assert_allclose(initial_octaves, np.log(2) / 2, rtol=2e-6)

    # Bound the INFINITE magnetic-state sum, not just its truncation:
    # q_n <= min(t,1/n). Split at ceil(1/t), then bound the harmonic
    # sum and n^-3 tail by integrals, even including the unused evens.
    bound = times**2 * (1.5 + np.log(np.ceil(1 / times)))
    norm_squared = np.asarray(xp.sum(q**2 / n[:, None], axis=0))
    assert np.all(norm_squared <= bound)
    assert np.all(np.diff(norm_squared) > 0)


@pytest.mark.parametrize("radial_polarity", [-1, 1])
def test_potential_cusp_modes_retain_history_faraday_and_magnetic_energy(radial_polarity):
    """The two half-spaces give qdot+D|Dx|q=D|Dx|Q*t/T.

    Coordinates are (x,y,z), with z directed out of the sheet. Each
    mode exp(ikx) has decaying potential continuations above and below,
    K_y=2*Hilbert(q)/mu0 and energy metric L/(mu0*abs(k)), per unit y
    length. Hilbert's multiplier is -i*sign(k). The independent fixed
    K_x supplies Hall forcing; it is not an added magnetic state here.

    Q_n has the n^-3/2 spectrum of a square-root cusp. Equal cosine
    and sine phases give its singular term on the x<0 side; Hilbert(Q)
    has the complementary x>0 singular term. The finite-mode identity
    checks the compiler; the separate tail test checks weak limits.
    """
    xp = get_array_module()
    degree, points = 12, 2 * 12 + 1
    length_scale, ramp_time = 1e6, 2.0  # metres, seconds
    etaP, etaH, hr = 0.1, 0.06, radial_polarity * 0.8
    n = xp.arange(1, degree + 1, dtype=float)
    wave_number = xp.concatenate((n, n)) / length_scale
    phase = 2 * xp.pi * xp.arange(points) / points
    cosine, sine = xp.cos(phase[:, None] * n), xp.sin(phase[:, None] * n)
    scalar = xp.concatenate((cosine, sine), axis=1)
    hilbert = xp.concatenate((sine, -cosine), axis=1)
    gradient = xp.concatenate((-sine, cosine), axis=1) * wave_number
    current_array = xp.stack((xp.zeros_like(hilbert), 2 * hilbert / MU0))
    K = as_linear_map(current_array, input_shape=(2 * degree,), output_shape=(2, points))
    period = 2 * xp.pi * length_scale
    H = diagonal_linear_map(period / (MU0 * wave_number))
    R = pointwise_component_map(
        xp.broadcast_to(
            xp.asarray([[etaP * hr**2, etaH * hr], [-etaH * hr, etaP]])[:, :, None], (2, 2, points)
        )
    )
    area = xp.full(points, period / points)
    A, electric_rate, boundary_rate = magnetic_energy_evolution_operators(H, K, R, area)
    assert boundary_rate is None
    decay = 2 * etaP * wave_number / MU0
    np.testing.assert_allclose(A.to_matrix(), -xp.diag(decay), rtol=2e-13, atol=1e-14)

    Q = 1e-9 * xp.tile(n**-1.5, 2) / xp.sqrt(2)
    for time in (0.0, 0.3, 1.2):
        exponential = xp.exp(-decay * time)
        # Exact Duhamel solution, with q(0)=0; no equilibrium slaving.
        q = Q / ramp_time * (time + xp.expm1(-decay * time) / decay)
        qdot = Q / ramp_time * (1 - exponential)
        fixed_Kx = (2 * etaP / (MU0 * etaH * hr)) * (hilbert @ Q) * time / ramp_time
        forcing = R(xp.stack((fixed_Kx, xp.zeros(points))))
        actual_rate = A(q) + electric_rate(forcing)
        np.testing.assert_allclose(actual_rate, qdot, rtol=3e-13, atol=2e-24)

        # Direct radial Faraday is independent of the work equation.
        electric_phi_coefficients = (2 * etaP / MU0) * (
            xp.concatenate((-q[degree:], q[:degree]))
            - xp.concatenate((-Q[degree:], Q[:degree])) * time / ramp_time
        )
        np.testing.assert_allclose(
            scalar @ qdot + gradient @ electric_phi_coefficients, 0, atol=2e-23
        )
        electric = R(K(q)) + forcing
        magnetic_power = q @ H(qdot)
        sheet_power = -xp.sum(area * xp.sum(K(q) * electric, axis=0))
        np.testing.assert_allclose(magnetic_power, sheet_power, rtol=4e-13, atol=2e-18)

        # q=Q*t/T+r is valid only with the complete derivative forcing.
        remainder = q - Q * time / ramp_time
        remainder_rate = qdot - Q / ramp_time
        np.testing.assert_allclose(
            remainder_rate + decay * remainder, -Q / ramp_time, rtol=3e-13, atol=2e-24
        )
    assert float(xp.linalg.norm(Q / ramp_time)) > 0  # residual of algebraic slaving


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
def test_cusp_truncation_has_weak_faraday_limit_without_l2_curl_limit():
    """Full-source residual tails converge in H^-1, not in L2.

    For Q_n=n^-3/2 and fixed positive ramp amplitude, the omitted
    source D|Dx|Q has squared coefficients proportional to 1/n.
    These are actual unrepresented source modes, not a filtered RHS.
    Its homogeneous H^-1 tail is zeta(3,N+1); the normal-field L2
    tail has the same bound. Magnetic energy weights by 1/n and
    therefore has the stronger zeta(4,N+1) bound. Constants and the
    common ramp amplitude cancel from these dimensionless comparisons.
    """
    degrees = np.asarray([16, 32, 64, 128], dtype=float)
    weak_tail = np.sqrt(zeta(3, degrees + 1))
    energy_tail_bound = np.sqrt(zeta(4, degrees + 1))
    assert np.all(weak_tail[1:] / weak_tail[:-1] < 0.52)
    assert np.all(energy_tail_bound[1:] / energy_tail_bound[:-1] < 0.37)

    # No L2 limit: each new octave keeps finite residual mass.
    octaves = np.asarray([np.sum(1 / np.arange(int(N) + 1, 2 * int(N) + 1)) for N in degrees])
    assert np.all(octaves > 0.67)
    np.testing.assert_allclose(octaves[-1], np.log(2), rtol=0.004)


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
def test_canceling_jump_can_converge_in_field_but_not_pointwise_curl():
    """An unresolved cancellation can oscillate even away from the jump.

    h=sign(sin(x)) has partial sums h_N=(4/pi)*sum sin((2j+1)x)/(2j+1).
    Think of h as a current field's exact trace and -h_N as the normal
    response: E_N=h-h_N tends to zero. Away from the interfaces its
    derivative is -(2/pi)*sin(2*N*x)/sin(x), which need not converge
    pointwise. No lack of existence follows from that derivative norm.
    Parseval gives ||E_N||_rms²=(8/pi²)*sum_tail 1/(2j+1)².
    This is also the squared mean-free H^-1 norm of dE_N/dx.
    """
    x = np.pi / 4
    counts = np.asarray([17, 65, 257, 1025])  # 4*k+1 retains the same derivative phase.
    errors = []
    for count in counts:
        n = 2 * np.arange(count) + 1
        errors.append(abs(1 - 4 / np.pi * np.sum(np.sin(n * x) / n)))
        derivative = -4 / np.pi * np.sum(np.cos(n * x))
        np.testing.assert_allclose(derivative, -2 * np.sqrt(2) / np.pi, rtol=3e-11)
    assert np.all(np.asarray(errors[1:]) < 0.27 * np.asarray(errors[:-1]))
    weak_error = np.sqrt(2 / np.pi**2 * zeta(2, counts + 0.5))
    assert np.all(weak_error[1:] < 0.52 * weak_error[:-1])


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
@pytest.mark.parametrize("coordinate", ["cosine", "sqrt-distance"])
@pytest.mark.parametrize("extra", [(), (5, 54, 58, 90, 175)])
def test_footprint_quadrature_preserves_solid_angle_moments(coordinate, extra):
    """Both integration coordinates have the exact physical measure."""
    grid = footprint_test_grid(
        inner_radius=6.5e6,
        outer_radius=1e7,
        longitude_order=2,
        quadrature_order=16,
        coordinate=coordinate,
        extra_colatitudes=extra,
    )
    mu = np.cos(np.deg2rad(grid.theta))
    assert np.all(grid.area_weights > 0)
    for degree in range(10):
        expected = 4 * np.pi / (degree + 1) if degree % 2 == 0 else 0
        np.testing.assert_allclose(grid.area_weights @ mu**degree, expected, atol=8e-15)


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
@pytest.mark.parametrize("power", [0.5, 1.5])
@pytest.mark.parametrize("half_width", [2.0, 5.0])
def test_footprint_quadrature_resolves_cusps_on_both_sides(power, half_width):
    """Integrate |mu-c|^p over fixed bands by its antiderivative."""
    a, R = 6.5e6, 1e7
    center, band = np.arcsin(np.sqrt(a / R)), np.deg2rad(half_width)
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=2,
        quadrature_order=24,
        band_half_width_degrees=half_width,
    )
    theta = np.deg2rad(grid.theta)
    mu = np.cos(theta)
    for location in (center, np.pi - center):
        c = np.cos(location)
        inside = abs(theta - location) < band
        distances = abs(np.cos(location + np.array([-band, band])) - c)
        expected = 2 * np.pi * np.sum(distances ** (power + 1)) / (power + 1)
        np.testing.assert_allclose(
            grid.area_weights[inside] @ abs(mu[inside] - c) ** power, expected, rtol=2e-13
        )


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
@pytest.mark.parametrize("extra", [(), (24, 54, 58, 62, 90, 118, 122, 156)])
def test_footprint_weak_faraday_preserves_signed_rate_and_curl_parts(extra):
    """A smooth nonzero Faraday pair cancels; the wrong sign fails.

    E_phi=E0*sin(theta)^2*(cos(phi)+2*sin(phi)) gives
    curl_S(E)=3*E0/a*sin(theta)*cos(theta)*(cos(phi)+2*sin(phi)).
    Both hemispheres and both Fourier phases therefore contribute.
    No induction matrix or numerical derivative supplies this rate.
    """
    a, R, E0 = 6.5e6, 1e7, 0.02
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=2,
        quadrature_order=24,
        extra_colatitudes=extra,
    )
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    phase = np.cos(phi) + 2 * np.sin(phi)
    electric = np.stack((np.zeros(grid.size), E0 * np.sin(theta) ** 2 * phase))
    normal_rate = -3 * E0 / a * np.sin(theta) * np.cos(theta) * phase
    history = np.asarray([1.0, -0.4])
    labels, residual, normal, curl = footprint_weak_faraday(
        grid,
        normal_rate[:, None] * history,
        electric[:, :, None] * history,
        inner_radius=a,
        outer_radius=R,
        max_order=2,
        extra_colatitudes=extra,
    )
    np.testing.assert_allclose(residual, 0, atol=3e-22)
    np.testing.assert_allclose(normal, -curl, rtol=1e-12, atol=3e-22)
    assert normal.shape == curl.shape == (5 * (2 + len(extra)), 2)
    north, south = labels.index("north_cos1"), labels.index("south_cos1")
    assert normal[north, 0] < -1e-9 < 0 < 1e-9 < normal[south, 0]
    np.testing.assert_allclose(curl[labels.index("north_sin1")], 2 * curl[north], rtol=1e-13)
    _, wrong, _, _ = footprint_weak_faraday(
        grid,
        -normal_rate,
        electric,
        inner_radius=a,
        outer_radius=R,
        max_order=2,
        extra_colatitudes=extra,
    )
    np.testing.assert_allclose(wrong, 2 * curl[:, 0], rtol=1e-12, atol=3e-22)
    assert np.max(np.abs(wrong)) > 1e-8


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
@pytest.mark.parametrize("half_width", [2.0, 5.0])
def test_footprint_faraday_detects_interface_curl_invisible_to_point_probes(half_width):
    """A tangential E jump has a delta curl despite zero bulk curl.

    E_phi=E0*(1+cos(phi)+2*sin(phi))/sin(theta) inside the closed
    band, and zero on the caps. Its radial curl vanishes everywhere
    off the two footprints. Distributionally it has opposite line
    sources there. With Br_dot=0 this is NOT a Faraday solution.
    Weak tests must retain both signed sources, not discard them as
    undefined point values. The interface and background are fixed.
    """
    a, R, E0 = 6.5e6, 1e7, 0.02
    center = np.arcsin(np.sqrt(a / R))
    grid = footprint_test_grid(
        inner_radius=a,
        outer_radius=R,
        longitude_order=2,
        quadrature_order=48,
        band_half_width_degrees=half_width,
    )
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    closed = (theta > center) & (theta < np.pi - center)
    Ephi = E0 * (1 + np.cos(phi) + 2 * np.sin(phi)) * closed / np.sin(theta)
    labels, residual, normal, curl = footprint_weak_faraday(
        grid,
        np.zeros(grid.size),
        np.stack((np.zeros(grid.size), Ephi)),
        inner_radius=a,
        outer_radius=R,
        max_order=1,
        band_half_width_degrees=half_width,
    )
    band = np.deg2rad(half_width)
    # Independent angular integral of the C2 test's latitude norm.
    latitude_norm = (
        band
        * np.sin(center)
        * quad(lambda x: (1 - x * x) ** 3 * np.cos(band * x), -1, 1, epsabs=1e-14)[0]
    )
    for hemisphere, sign in (("north", 1), ("south", -1)):
        for phase, factor in (("cos0", 1), ("cos1", np.pi / 4), ("sin1", np.pi / 2)):
            i = labels.index(f"{hemisphere}_{phase}")
            expected = sign * E0 * factor / (a * latitude_norm)
            np.testing.assert_allclose(curl[i], expected, rtol=2e-12)
    np.testing.assert_array_equal(normal, 0)
    np.testing.assert_array_equal(residual, curl)


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
def test_spherical_weak_faraday_detects_a_mode_beyond_the_state_space():
    """Independent degree-2 Faraday is invisible to degree-1 tests.

    E=E0*rotgrad(Y), where the unnormalized analytical harmonic is
    Y=sin(theta)*cos(theta)*(cos(phi)+2*sin(phi)). Thus curl_S(E)
    =-6*E0*Y/a. Integral(Y²)=4*pi/3, so its angular H^-1 RMS is
    sqrt(2)*abs(E0/a), independent of the SH library's normalization.
    Add a correctly paired degree-1 field with nonzero Br_dot; only
    the missing degree-2 rate should survive in the residual.
    """
    a, E0, E1 = 6.5e6, 0.02, -0.01
    grid = footprint_test_grid(
        inner_radius=a, outer_radius=1e7, longitude_order=3, quadrature_order=24
    )
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    s, c = np.sin(theta), np.cos(theta)
    phase = np.cos(phi) + 2 * np.sin(phi)
    harmonic = s * c * phase
    electric = E0 * np.stack((c * (np.sin(phi) - 2 * np.cos(phi)), (c**2 - s**2) * phase))
    electric[1] -= E1 * s
    partial_rate = 2 * E1 / a * c
    expected_residual = -6 * E0 / a * harmonic
    history = np.asarray([1.0, -0.4])
    resolved_norms = []
    for degree in (1, 2, 4):
        result = spherical_weak_faraday(
            grid,
            partial_rate[:, None] * history,
            electric[:, :, None] * history,
            inner_radius=a,
            degree=degree,
            max_order=1,
        )
        actual = result["residual_H_minus_1_angular_rms_T_per_s"]
        if degree == 1:
            np.testing.assert_allclose(actual, 0, atol=2e-22)
            continue
        resolved_norms.append(actual)
        np.testing.assert_allclose(actual, np.sqrt(2) * abs(E0 / a) * abs(history), rtol=2e-13)
        reconstructed = (
            SHBasis(degree, 1).scalar_evaluation_array(grid)
            @ result["residual_coefficients_T_per_s"]
        )
        np.testing.assert_allclose(
            reconstructed, expected_residual[:, None] * history, rtol=3e-12, atol=2e-22
        )
        np.testing.assert_allclose(result["mean_normal_rate_T_per_s"], 0, atol=2e-23)
        indices = (result["coefficient_degrees"] == 2) & (result["coefficient_orders"] != 0)
        assert np.all(result["residual_coefficients_T_per_s"][indices, 0] < 0)
    np.testing.assert_allclose(resolved_norms[0], resolved_norms[1], rtol=2e-13)

    complete = spherical_weak_faraday(
        grid, partial_rate - expected_residual, electric, inner_radius=a, degree=4, max_order=1
    )
    np.testing.assert_allclose(complete["residual_H_minus_1_angular_rms_T_per_s"], 0, atol=3e-22)
    assert complete["normal_rate_H_minus_1_angular_rms_T_per_s"] > 1e-9
    np.testing.assert_allclose(
        complete["normal_rate_coefficients_T_per_s"],
        -complete["electric_curl_coefficients_T_per_s"],
        rtol=3e-13,
        atol=3e-22,
    )
    doubled_radius = spherical_weak_faraday(
        grid, np.zeros_like(partial_rate), electric, inner_radius=2 * a, degree=4, max_order=1
    )
    np.testing.assert_allclose(
        doubled_radius["residual_H_minus_1_angular_rms_T_per_s"],
        complete["electric_curl_H_minus_1_angular_rms_T_per_s"] / 2,
        rtol=2e-13,
    )


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
def test_spherical_weak_faraday_reports_the_excluded_monopole():
    """Report a mean rate outside the mean-free test space."""
    grid = footprint_test_grid(
        inner_radius=6.5e6, outer_radius=1e7, longitude_order=2, quadrature_order=16
    )
    rate = np.full(grid.size, 3e-9)
    result = spherical_weak_faraday(
        grid, rate, np.zeros((2, grid.size)), inner_radius=6.5e6, degree=3, max_order=2
    )
    np.testing.assert_allclose(result["mean_normal_rate_T_per_s"], 3e-9, rtol=1e-14)
    np.testing.assert_allclose(result["residual_H_minus_1_angular_rms_T_per_s"], 0, atol=2e-23)
