"""Independent checks for alternative gap reconstruction."""

import numpy as np
import pytest
from kompe import (
    SHBasis,
    SolidHarmonicOperators,
    SphericalGrid,
    SphericalTransform,
    gauss_legendre_grid,
)
from kompe.constants import MU0
from kompe.math import get_array_module, take_linear_map
from scipy.special import roots_legendre
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
    smooth_current_operator,
)
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    continuous_current_energy,
    continuous_poloidal_coefficients,
    dipole_current_log_coefficients,
    dipole_magnetic_residuals,
    footprint_gradient_jumps,
    footprint_potential_energy_tail,
    footprint_potential_traces,
    poloidal_field_interpolator,
    poloidal_green_table,
    potential_trace_operators,
)
from scripts.tools.check_gap_reconstruction import main as prepare_green_table
from scripts.tools.check_grazing_current import grazing_current_field_operator
from scripts.tools.check_radial_interpolation import interpolation_audit

from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_junction import junction_current_field_operator
from pynamit.simulation.electrodynamics.gap_field import gap_boundary_field_operator


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("data_source", ["fallback"])
@pytest.mark.parametrize("boundary_only", [False, True])
def test_selected_green_table_retains_the_full_problem_columns(tmp_path, boundary_only):
    """Selecting a Fourier pair retains the full source fit."""
    full, selected = tmp_path / "full.npz", tmp_path / "selected.npz"
    options = [
        "--inner-radius",
        "1",
        "--outer-radius",
        "2",
        "--dipole-moment",
        "-1",
        "--degree",
        "4",
        "--max-order",
        "1",
        "--current-degree",
        "2",
        "--panels",
        "2",
        "--green-order",
        "8",
        "--source-order",
        "16",
    ]
    if boundary_only:
        options.append("--boundary-only")
    prepare_green_table([*options, "--output", str(full)])
    prepare_green_table([*options, "--fourier-order", "1", "--output", str(selected)])
    with np.load(full) as all_fields, np.load(selected) as pair:
        indices = pair["current_indices"]
        assert indices.size == 2 * 3 * 3  # two phases, three regions, degrees 0..2
        assert "current_indices" not in all_fields
        for name in ("radial", "tangential"):
            np.testing.assert_allclose(
                pair[name], all_fields[name][..., indices], rtol=3e-13, atol=1e-14
            )
        np.testing.assert_array_equal(pair["radii"], all_fields["radii"])


def test_independent_volume_derivatives_recover_dipole_current_and_expose_defects():
    """Differentiate torsional and independently curl-free fields."""
    xp = get_array_module()
    grid = SphericalGrid(theta=[21, 47, 83, 112, 153], phi=[7, 61, 172, 230, 298])
    radii = np.array([1.3, 1.7, 2.1, 1.6, 1.4])

    def field(points, r, *, defect=False):
        t, p, r = (
            xp.deg2rad(xp.asarray(points.theta)),
            xp.deg2rad(xp.asarray(points.phi)),
            xp.asarray(r),
        )
        # A constant Cartesian x field has zero curl and divergence,
        # while B_phi=sin(theta)/r² has curl exactly along the dipole.
        result = xp.stack((xp.sin(t) * xp.cos(p), xp.cos(t) * xp.cos(p), -xp.sin(p)))
        result += xp.stack((xp.zeros_like(t), xp.zeros_like(t), xp.sin(t) / r**2))
        if defect:
            result += xp.stack((r, xp.zeros_like(t), xp.sin(t) / r))
        return result

    theta = np.deg2rad(grid.theta)
    expected = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta))) / radii**3
    errors = []
    for step in (0.005, 0.0025):
        actual = dipole_magnetic_residuals(field, grid, radii, derivative_step=step)
        errors.append(np.linalg.norm(actual["curl_T_per_m"] - expected))
    assert errors[-1] < 0.08 * errors[0]
    np.testing.assert_allclose(actual["curl_T_per_m"], expected, atol=2e-9)
    np.testing.assert_allclose(actual["divergence_T_per_m"], 0, atol=1e-10)
    assert actual["perpendicular_curl_relative"] < 2e-9
    wrong = dipole_magnetic_residuals(
        lambda points, r: field(points, r, defect=True), grid, radii, derivative_step=0.0025
    )
    np.testing.assert_allclose(wrong["divergence_T_per_m"], 3, atol=1e-10)
    assert wrong["perpendicular_curl_relative"] > 0.1


def test_potential_traces_have_the_declared_currents_and_normal_field():
    """One harmonic continuation supplies both interfaces."""
    xp = get_array_module()
    a, R = 2.0, 3.0
    basis, grid = SHBasis(8, 3), gauss_legendre_grid(12)
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    x = xp.asarray(np.random.default_rng(14).normal(size=(2, basis.coefficient_count, 3)))
    qi, qm = normal(x)
    solid = SolidHarmonicOperators(basis)
    gradient = basis.surface_gradient_operator(grid)
    below = gradient(qi / xp.asarray(basis.n)[:, None])
    for radius, radial, tangential in ((a, qi, below - gradient(x[0])), (R, qm, -gradient(x[1]))):
        B = gap_boundary_field_operator(solid, grid, radius, inner_radius=a, outer_radius=R)(
            normal(x)
        )
        np.testing.assert_allclose(
            B[0], basis.scalar_evaluation_operator(grid)(radial), atol=5e-14
        )
        np.testing.assert_allclose(B[1:], tangential, atol=5e-14)


@pytest.mark.parametrize("surface", [0, 1])
def test_potential_test_rows_are_weak_normal_faraday(surface):
    """Magnetic work tests enforce more than the scalar energy balance.

    Arbitrary potential rates and electric fields need not satisfy
    Faraday. Their work-equation residual must equal its independent
    weak normal residual, with the sheet radius and sign retained.
    """
    xp = get_array_module()
    a, R = 1.7, 2.9
    radius, orientation = (a, R)[surface], (1, -1)[surface]
    basis, grid = SHBasis(7, 3), gauss_legendre_grid(12)
    rng = np.random.default_rng(726)
    rate = xp.asarray(rng.normal(size=(2, basis.coefficient_count, 2)))
    voltage, stream = xp.asarray(rng.normal(size=(2, basis.coefficient_count, 2)))
    normal, H = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    Y = basis.scalar_evaluation_operator(grid).to_matrix()
    gradient = basis.surface_gradient_array(grid)
    grad_voltage = xp.einsum("cpn,nb->cpb", gradient, voltage)
    grad_stream = xp.einsum("cpn,nb->cpb", gradient, stream)
    E = grad_voltage + xp.stack((-grad_stream[1], grad_stream[0]))
    n = xp.asarray(basis.n)
    curl_E = -Y @ (n[:, None] * (n[:, None] + 1) * stream) / radius
    # K_I=-rhat cross grad(u)/mu0; g_M=+rhat cross grad(v)/mu0.
    current_test = orientation * xp.stack((gradient[1], -gradient[0])) / MU0
    weights = xp.asarray(grid.area_weights)
    boundary_work = radius**2 * xp.einsum("cpn,cpb,p->nb", current_test, E, weights)
    work_residual = H(rate)[surface] + boundary_work
    normal_residual = Y @ normal(rate)[surface] + curl_E
    weak_residual = (
        orientation * radius**3 / MU0 * xp.einsum("pn,pb,p->nb", Y, normal_residual, weights)
    )
    np.testing.assert_allclose(work_residual, weak_residual, rtol=5e-13, atol=1e-7)
    # No zero residual was manufactured by differentiating B to get E.
    assert float(xp.linalg.norm(weak_residual)) > 1e6
    wrong_sign = (
        orientation
        * radius**3
        / MU0
        * xp.einsum("pn,pb,p->nb", Y, Y @ normal(rate)[surface] - curl_E, weights)
    )
    assert float(xp.linalg.norm(wrong_sign - work_residual)) > float(xp.linalg.norm(work_residual))


@pytest.mark.parametrize("normalized", [True, False])
def test_footprint_jumps_match_actual_one_sided_gradients(normalized):
    """Maxwell transmission checks must not sample an averaged trace."""
    xp = get_array_module()
    a, R = 1.0, 2.0
    basis = SHBasis(24, 2, schmidt_quasi_normalized=normalized)
    continuation, gradient = footprint_potential_traces(basis, 4, inner_radius=a, outer_radius=R)
    x = xp.asarray(np.random.default_rng(18).normal(size=continuation.shape[1]))
    jumps = footprint_gradient_jumps(basis, 4, inner_radius=a, outer_radius=R) @ x
    phases = np.r_[np.arange(3), -np.arange(1, 3)]
    longitude = np.array([17, 129, 243])
    phase = np.deg2rad(longitude[:, None]) * abs(phases)
    phase = xp.asarray(np.where(phases < 0, np.sin(phase), np.cos(phase)))
    expected = xp.stack((jumps @ phase.T, xp.zeros((2, 3))))
    centers = np.repeat([45.0, 135.0], 3)
    errors = []
    for epsilon in (1e-5, 1e-7):
        grid = SphericalGrid(
            theta=np.r_[centers - epsilon, centers + epsilon], phi=np.tile(longitude, 4)
        )
        values = xp.einsum("cpn,n->cp", gradient(grid), x)
        measured = (values[:, 6:] - values[:, :6]).reshape(2, 2, 3)
        errors.append(float(xp.linalg.norm(measured - expected)))
    # The other profiles include a square-root gradient cusp: the
    # one-sided error is O(sqrt(epsilon)), not O(epsilon).
    assert errors[1] < 0.12 * errors[0]
    assert errors[1] < 5e-4 * float(xp.linalg.norm(expected))


def test_potential_trace_energy_matches_independent_volume_integral():
    """Integrate gap and lower fields, including their cross energy."""
    xp = get_array_module()
    a, R = 1.3, 2.4
    basis, grid = SHBasis(5, 2, schmidt_quasi_normalized=False), gauss_legendre_grid(8)
    normal, H = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    x = xp.asarray(np.random.default_rng(20).normal(size=(2, basis.coefficient_count, 2)))
    q = normal(x)
    nodes, weights = roots_legendre(40)
    gram = xp.zeros((2, 2))
    solid = SolidHarmonicOperators(basis)
    Y, gradient = basis.scalar_evaluation_operator(grid), basis.surface_gradient_operator(grid)
    for lo, hi in ((0, a), (a, R)):
        for r, dr in zip(lo + (hi - lo) * (nodes + 1) / 2, (hi - lo) * weights / 2, strict=True):
            if hi == a:
                coefficient = q[0] * (r / a) ** (xp.asarray(basis.n)[:, None] - 1)
                B = xp.concatenate(
                    (Y(coefficient)[None], gradient(coefficient / xp.asarray(basis.n)[:, None]))
                )
            else:
                B = gap_boundary_field_operator(solid, grid, r, inner_radius=a, outer_radius=R)(q)
            gram = gram + r * r * dr / MU0 * xp.einsum(
                "cpi,cpj,p->ij", B, B, xp.asarray(grid.area_weights)
            )
    np.testing.assert_allclose(
        x.reshape(-1, 2).T @ H(x).reshape(-1, 2), gram, rtol=3e-13, atol=2e-6
    )


def test_continuous_radial_green_recovers_manufactured_solenoidal_field():
    """S=(r-a)(R-r) makes both normal traces zero; curl supplies j_df.

    B_r=l(l+1)S/r² and B_cf=S'/r. This independent radial flux
    function tests the Green signs, images and source units for every
    retained degree, not a comparison with the old cell implementation.
    """
    xp = get_array_module()
    a, R = 6.5e6, 12e6
    basis = SHBasis(12, 3)
    n = xp.asarray(basis.n)[None, :, None]
    amplitudes = xp.asarray(np.random.default_rng(4).normal(size=(1, basis.coefficient_count, 2)))
    batches = []

    def source(radii):
        batches.append(len(radii))
        r = xp.asarray(radii)[:, None, None]
        S = (r - a) * (R - r)
        return (-2 - n * (n + 1) * S / r**2) / (MU0 * r) * amplitudes

    radii = np.array([a, 0.6 * a + 0.4 * R, 0.1 * a + 0.9 * R, R, a])
    radial, tangential = continuous_poloidal_coefficients(
        basis, source, radii, inner_radius=a, outer_radius=R, quadrature_order=40
    )
    assert max(batches) <= 8
    assert sum(batches) == 2 * 40 + 2 * 80
    r = xp.asarray(radii)[:, None, None]
    np.testing.assert_allclose(
        radial, n * (n + 1) * (r - a) * (R - r) / r**2 * amplitudes, rtol=2e-12, atol=3e-13
    )
    np.testing.assert_allclose(
        tangential, (a + R - 2 * r) / r * amplitudes, rtol=2e-12, atol=3e-13
    )
    boundary = boundary_poloidal_coefficients(
        basis, source, inner_radius=a, outer_radius=R, quadrature_order=40
    )
    np.testing.assert_allclose(boundary, tangential[xp.asarray([0, -2])], rtol=2e-12, atol=3e-13)


def test_nested_green_refinement_reuses_parent_nodes_exactly():
    """Added radii must reproduce a complete fine table."""
    xp = get_array_module()
    basis = SHBasis(4, 1)
    N = xp.asarray(basis.n * (basis.n + 1))[None, :, None]

    def source(radii):
        r = xp.asarray(radii)[:, None, None]
        return (-2 - N * (r - 1) * (2 - r) / r**2) / (MU0 * r)

    nodes = 1 + (1 - np.cos(np.pi * np.linspace(0, 1, 9))) / 2
    options = dict(inner_radius=1, outer_radius=2, quadrature_order=24)
    coarse = continuous_poloidal_coefficients(basis, source, nodes[::2], **options)
    missing = continuous_poloidal_coefficients(basis, source, nodes[1::2], **options)
    full = continuous_poloidal_coefficients(basis, source, nodes, **options)
    for old, added, expected in zip(coarse, missing, full, strict=True):
        combined = np.empty(expected.shape)
        combined[::2], combined[1::2] = old, added
        np.testing.assert_array_equal(combined, expected)


def test_high_degree_boundary_green_requires_its_own_quadrature_refinement():
    """A higher harmonic cutoff cannot repair a coarse Green integral.

    The exact flux S=(r-a)(R-r) fixes B_cf independently of degree.
    Increasing the field cutoff with a fixed coarse radial rule can
    therefore be distinguished from a genuine reconstruction defect.
    One high-degree mode suffices; no large field matrix is needed.
    """
    xp = get_array_module()
    a, R = 6.5e6, 9567149.797516344
    basis = SHBasis(6144, 0, min_degree=6144)
    N = 6144 * 6145

    def source(radii):
        r = xp.asarray(radii)[:, None, None]
        return (-2 - N * (r - a) * (R - r) / r**2) / (MU0 * r)

    exact = np.array([(R - a) / a, (a - R) / R])
    errors = []
    for order in (64, 128, 256):
        field = boundary_poloidal_coefficients(
            basis, source, inner_radius=a, outer_radius=R, quadrature_order=order
        )
        errors.append(np.max(abs(np.asarray(field)[:, 0, 0] / exact - 1)))
    assert errors[0] > 0.01
    assert errors[1] < 0.02 * errors[0]
    assert errors[2] < 2e-9


def test_nonaxisymmetric_dipole_current_reconstructs_its_exact_three_component_field():
    """An independent m=2 force-free solution, through both boundaries.

    b=A/(2r³)*(s² sin(2phi),-sc sin(2phi),-sc² cos(2phi)),
    curl(b)=A*s²*cos(2phi)/r⁴*(2c,s,0). Thus alpha is proportional
    to the dipole flux. It is smooth across the cap/closed interface:
    there is no sheet and no singular source to fit away. The cosine
    and sine phases are reconstructed together with arbitrary signs.
    """
    xp = get_array_module()
    a, R, M = 1.0, 1.8, -3.0
    currents = DipoleCurrentBasis(1, 2, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis = SHBasis(8, 2)
    raw = np.zeros(currents.raw_shape + (2,))
    for column, order in enumerate((2, -2)):
        index = int(np.flatnonzero(currents.orders == order)[0])
        raw[0, index, 0, column] = 1
        # The polar factor already supplies f. Expand u so P(u)/u=1:
        # P_0^(2,0)=1 and P_1^(2,0)(2u-1)=4u-1.
        raw[1:, index, :, column] = [1 / (4 * np.sqrt(3)), 1 / (4 * np.sqrt(5))]
    amplitudes = xp.asarray([0.7, -0.4])
    coordinates = currents.embedding.adjoint()(xp.asarray(raw.reshape(-1, 2))) * amplitudes / a**3

    def exact(points, radii):
        t, p = xp.deg2rad(xp.asarray(points.theta)), xp.deg2rad(xp.asarray(points.phi))
        s, c = xp.sin(t), xp.cos(t)
        # sin(2phi-pi/2) and cos(2phi-pi/2) produce the sine source.
        sine = xp.stack((xp.sin(2 * p), -xp.cos(2 * p)), axis=-1)
        cosine = xp.stack((xp.cos(2 * p), xp.sin(2 * p)), axis=-1)
        B = xp.stack(
            (s[:, None] ** 2 * sine, -(s * c)[:, None] * sine, -(s * c * c)[:, None] * cosine)
        )
        return B * amplitudes / (2 * xp.asarray(radii)[..., None] ** 3)

    grid = gauss_legendre_grid(12)
    analysis = SphericalTransform(basis, grid, area_weighted=True).analyze_scalar
    normals = xp.stack([analysis(exact(grid, radius)[0]) for radius in (a, R)])
    points = SphericalGrid(
        theta=[21, 44, 72, 90, 113, 149, 161], phi=[7, 61, 122, 181, 231, 281, 329]
    )
    radii = np.array([a, 1.2, 1.5, 1.4, 1.7, R, a])

    def source(radius):
        return currents.projection_operator(
            basis, radius, component="divergence_free", quadrature_order=48
        )(coordinates)

    br, bt = continuous_poloidal_coefficients(
        basis, source, radii, inner_radius=a, outer_radius=R, quadrature_order=48
    )
    values = gap_boundary_field_operator(
        SolidHarmonicOperators(basis), points, radii, inner_radius=a, outer_radius=R
    )(normals)
    values += currents.toroidal_field_operator(points, radii, quadrature_order=48)(coordinates)
    values += xp.concatenate(
        (
            xp.einsum("pn,pnb->pb", basis.scalar_evaluation_array(points), br)[None],
            xp.einsum("cpn,pnb->cpb", basis.surface_gradient_array(points), bt),
        )
    )
    np.testing.assert_allclose(values, exact(points, radii), rtol=3e-10, atol=3e-12)
    t, p = np.deg2rad(points.theta), np.deg2rad(points.phi)
    expected_source = np.stack((2 * np.cos(t), np.sin(t), np.zeros_like(t)))[..., None]
    expected_source = expected_source * (np.sin(t) ** 2 / radii**4)[None, :, None]
    expected_source = (
        expected_source * np.stack((np.cos(2 * p), np.sin(2 * p)), axis=-1) * amplitudes
    )
    np.testing.assert_allclose(
        MU0 * currents.current_operator(points, radii)(coordinates),
        expected_source,
        rtol=3e-12,
        atol=3e-13,
    )


def test_streamed_green_does_not_evaluate_an_inactive_growing_kernel():
    """A dipole source must not overflow in unused high modes."""
    xp = get_array_module()
    basis = SHBasis(2048, 0)
    a, R = 1.0, 2.0
    dipole = xp.asarray(basis.n == 1)[None, :, None]

    def source(radii):
        r = xp.asarray(radii)[:, None, None]
        S = (r - a) * (R - r)
        return (-2 - 2 * S / r**2) / (MU0 * r) * dipole

    radii = np.array([a, 1.4, R])
    with np.errstate(over="raise", invalid="raise"):
        radial, tangential = continuous_poloidal_coefficients(
            basis, source, radii, inner_radius=a, outer_radius=R, quadrature_order=40
        )
    r = xp.asarray(radii)[:, None, None]
    np.testing.assert_allclose(radial, 2 * (r - a) * (R - r) / r**2 * dipole, atol=2e-13)
    np.testing.assert_allclose(tangential, (a + R - 2 * r) / r * dipole, atol=2e-13)


def test_continuous_green_resolves_log_source_near_upper_boundary():
    """Both Green branches must resolve the grazing logarithm.

    Independently choose S=d²*x*(1-x)²*log(1-x), x=(r-a)/d.
    S and S' vanish at BOTH ends; S'' has the endpoint logarithm.
    Merely transforming the branch ending exactly at R is insufficient
    for the other branch as its observation point approaches R.
    """
    xp = get_array_module()
    a, R = 1.0, 2.0
    basis = SHBasis(24, 1)
    N = xp.asarray(basis.n * (basis.n + 1))[None, :, None]

    def source(radii):
        r = xp.asarray(radii)[:, None, None]
        x, y = (r - a) / (R - a), (R - r) / (R - a)
        S = (R - a) ** 2 * x * y**2 * xp.log(y)
        second = (6 * x - 4) * xp.log(y) + 5 * x - 2
        return (second - N * S / r**2) / (MU0 * r)

    def logarithm(radii):
        r = xp.asarray(radii)[:, None, None]
        x, y = (r - a) / (R - a), (R - r) / (R - a)
        # log(y)=2*log(c)+log(R/d), c=sqrt((R-r)/R).
        return 2 * (6 * x - 4 - N * (R - a) ** 2 * x * y**2 / r**2) / (MU0 * r)

    radii = np.r_[a, a + 0.1 * (R - a), R - (R - a) * 10.0 ** -np.arange(1, 8), R]
    radial, tangential = continuous_poloidal_coefficients(
        basis,
        source,
        radii,
        inner_radius=a,
        outer_radius=R,
        quadrature_order=64,
        logarithmic_coefficients=logarithm,
    )
    r = xp.asarray(radii)[:, None, None]
    x, y = (r - a) / (R - a), (R - r) / (R - a)
    # Explicit continuous endpoint limits, not shifted coordinates.
    log_y = xp.log(xp.where(y == 0, 1, y))
    S = (R - a) ** 2 * x * y**2 * log_y
    D = (R - a) * ((y**2 - 2 * x * y) * log_y - x * y)
    np.testing.assert_allclose(radial, N * S / r**2, rtol=0, atol=5e-10)
    np.testing.assert_allclose(
        tangential, xp.broadcast_to(D / r, tangential.shape), rtol=0, atol=5e-10
    )


def test_cap_log_coefficients_recover_the_grazing_current_limit():
    """Subtract the independently predicted logarithm of the cap source.

    With decreasing c, the regular remainder approaches a finite
    limit. Include both Fourier phases and higher angular orders.
    """
    xp = get_array_module()
    a, R = 1.0, 1.5
    currents = DipoleCurrentBasis(2, 2, inner_radius=a, outer_radius=R, dipole_moment=-1.0)
    basis = SHBasis(12, 2)
    c = np.asarray([0.01, 0.001, 0.0001])
    radii = R * (1 - c**2)
    source = currents.projection_operator(
        basis, radii, component="divergence_free", quadrature_order=256
    ).to_array()
    logarithm = dipole_current_log_coefficients(currents, basis, radii)
    coefficients = xp.asarray(
        np.random.default_rng(512).normal(size=(currents.coefficient_count, 2, 3))
    )
    contracted = dipole_current_log_coefficients(currents, basis, radii, coefficients=coefficients)
    np.testing.assert_allclose(
        contracted, xp.einsum("rnk,kij->rnij", logarithm, coefficients), rtol=2e-13, atol=1e-8
    )
    np.testing.assert_allclose(
        dipole_current_log_coefficients(
            currents, basis, radii, coefficients=coefficients[:, 0, 0]
        ),
        contracted[..., 0, 0],
        rtol=2e-13,
        atol=1e-8,
    )
    regular = source - logarithm * xp.asarray(np.log(c))[:, None, None]
    raw_change = float(xp.linalg.norm(source[2] - source[1]))
    change = [float(xp.linalg.norm(value)) for value in xp.diff(regular, axis=0)]
    assert change[1] / change[0] < 0.15
    assert change[1] / raw_change < 0.01


def test_continuous_current_matches_independent_force_free_solution():
    """Compare two different constructions of smooth dipole-current B.

    The reference solves a scalar Poisson problem for the divergence
    of F*grad(phi), including a resonant logarithmic radial term. The
    candidate instead integrates j_df against the magnetic Green
    function and obtains toroidal B directly from radial Ampere.
    These are not two discretizations of the same radial cells.
    """
    xp = get_array_module()
    a, R = 6.5e6, 9.567149797516344e6
    basis = SHBasis(6, 2)
    modes = [(1, 0), (-1, 2), (2, 1), (-2, 1), (0, 1)]
    angular_grid = gauss_legendre_grid(12)
    current = smooth_current_operator(modes, angular_grid, a, inner_radius=a).to_array()
    Y = basis.scalar_evaluation_array(angular_grid)
    rotgrad = basis.rhat_cross_gradient_array(angular_grid)
    weights = xp.asarray(angular_grid.area_weights)
    N = xp.asarray(basis.n * (basis.n + 1))
    norms = xp.einsum("pn,p,pn->n", Y, weights, Y)
    radial_current = (Y.T @ (weights[:, None] * current[0])) / norms[:, None]
    df_current = xp.einsum("cpn,p,cpk->nk", rotgrad, weights, current[1:]) / (norms * N)[:, None]
    p = xp.asarray([abs(m) / 2 + k for m, k in modes])

    def source(radii):
        return df_current[None] * (a / xp.asarray(radii)[:, None, None]) ** (p + 3)

    radii = np.asarray([a, 0.5 * (a + R), R, a, 0.1 * a + 0.9 * R])
    points = SphericalGrid(theta=[18, 54, 83, 121, 153], phi=[7, 45, 131, 208, 279])
    radial, tangential = continuous_poloidal_coefficients(
        basis, source, radii, inner_radius=a, outer_radius=R, quadrature_order=24
    )
    jr = radial_current[None] * (a / xp.asarray(radii)[:, None, None]) ** (p + 3)
    toroidal = -MU0 * xp.asarray(radii)[:, None, None] * jr / N[None, :, None]
    B = xp.concatenate(
        (
            xp.einsum("pn,pnk->pk", basis.scalar_evaluation_array(points), radial)[None],
            xp.einsum("cpn,pnk->cpk", basis.surface_gradient_array(points), tangential)
            + xp.einsum("cpn,pnk->cpk", basis.rhat_cross_gradient_array(points), toroidal),
        )
    )
    expected = current_potential_field_operator(
        basis,
        modes,
        current_potential_source(basis, modes),
        points,
        radii,
        inner_radius=a,
        outer_radius=R,
    ).to_array()
    np.testing.assert_allclose(B, expected, rtol=3e-11, atol=3e-13)


@pytest.mark.parametrize("degree", [3, 5])
def test_poloidal_table_preserves_one_flux_and_its_derivative(degree):
    """Exact polynomial fluxes retain units and trailing batch axes."""
    xp = get_array_module()
    a, R = 2.0, 3.7
    basis = SHBasis(8, 2)
    n = xp.asarray(basis.n)[None, :, None, None]
    amplitude = xp.asarray(np.random.default_rng(40).normal(size=(1, n.size, 2, 3)))

    def exact(radii):
        r = xp.asarray(radii)[:, None, None, None]
        P = 1 + r if degree == 3 else 1 + r + r**2 + r**3
        dP = 1 if degree == 3 else 1 + 2 * r + 3 * r**2
        S = (r - a) * (R - r) * P
        D = (a + R - 2 * r) * P + (r - a) * (R - r) * dP
        return n * (n + 1) * S / r**2 * amplitude, D / r * amplitude

    nodes = np.array([a, 2.1, 2.8, R])
    field = poloidal_field_interpolator(basis, nodes, *exact(nodes), degree=degree)
    probes = np.r_[R, 2.06, 3.43, a, 2.55, 2.8]
    for actual, expected in zip(field(probes), exact(probes), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)
    with pytest.raises(ValueError, match="tabulated interval"):
        field([R + 0.01])


@pytest.mark.parametrize("degree", [3, 5])
def test_poloidal_table_can_retain_only_the_active_harmonic_rows(degree):
    """Fourier-sector storage preserves the physical radial factors."""
    from kompe.basis import BasisSubset

    xp = get_array_module()
    basis = SHBasis(8, 3)
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    indices = np.flatnonzero(signed == -3)
    subset = BasisSubset(basis, indices)
    nodes = np.array([1.0, 1.2, 1.6, 2.0])
    r = xp.asarray(nodes)[:, None, None, None]
    n = xp.asarray(basis.n)[None, :, None, None]
    amplitude = xp.asarray(np.random.default_rng(284).normal(size=(1, n.size, 2, 3)))
    S, D = (r - 1) * (2 - r) * (1 + r), -3 * r**2 + 4 * r + 1
    radial, tangential = n * (n + 1) * S / r**2 * amplitude, D / r * amplitude
    full = poloidal_field_interpolator(basis, nodes, radial, tangential, degree=degree)
    selected = poloidal_field_interpolator(
        subset, nodes, radial[:, indices], tangential[:, indices], degree=degree
    )
    probes = np.array([1.07, 1.4, 1.85])
    for actual, expected in zip(selected(probes), full(probes), strict=True):
        np.testing.assert_allclose(actual, expected[:, indices], rtol=3e-14, atol=3e-14)


@pytest.mark.parametrize("logarithmic", [False, True])
def test_panel_green_table_recovers_manufactured_flux_and_direct_integrals(logarithmic):
    """Check signs and both images with a boundary-zero flux."""
    from kompe.basis import BasisSubset
    from scripts.tools.check_radial_interpolation import logarithmic_flux

    xp = get_array_module()
    parent = SHBasis(8, 2)
    basis = BasisSubset(parent, [0, 4, 11, 19])
    n = xp.asarray(basis.n)[None, :, None]
    N = n * (n + 1)
    amplitude = xp.asarray([[1.0, -0.3, 2.0]])[None]
    nodes = 1 + (1 - np.cos(np.linspace(0, np.pi, 33))) / 2
    sampled = 0

    def flux(r):
        r = xp.asarray(r)[:, None, None]
        if logarithmic:
            return logarithmic_flux(r, inner_radius=1, outer_radius=2, smooth_amplitude=0.4)
        return (r - 1) * (2 - r), 3 - 2 * r

    def source(r):
        nonlocal sampled
        sampled += len(r)
        r = xp.asarray(r)[:, None, None]
        second = (6 * (r - 1) - 4) * xp.log(2 - r) + 5 * (r - 1) - 2.8 if logarithmic else -2
        return (second - N * flux(r.reshape(-1))[0] / r**2) / (MU0 * r) * amplitude

    def log_source(r):
        r = xp.asarray(r)[:, None, None]
        x, y = r - 1, 2 - r
        return 2 * (6 * x - 4 - N * x * y**2 / r**2) / (MU0 * r) * amplitude

    options = dict(logarithmic_coefficients=log_source if logarithmic else None)
    actual = poloidal_green_table(basis, source, nodes, quadrature_order=12, **options)
    assert sampled == 32 * 12
    r = xp.asarray(nodes)[:, None, None]
    S, D = flux(nodes)
    expected = N * S / r**2 * amplitude, xp.broadcast_to(D / r * amplitude, actual[1].shape)
    for value, exact in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value, exact, rtol=2e-10, atol=2e-11)
    direct = continuous_poloidal_coefficients(
        basis, source, nodes[::8], inner_radius=1, outer_radius=2, quadrature_order=64, **options
    )
    for value, old in zip(actual, direct, strict=True):
        np.testing.assert_allclose(value[::8], old, rtol=2e-10, atol=2e-11)


def test_panel_green_table_resolves_a_high_degree_endpoint_logarithm():
    """Degree 512 must resolve the same physical flux, not a cutoff."""
    from scripts.tools.check_radial_interpolation import logarithmic_flux

    xp = get_array_module()
    basis = SHBasis(512, 0, min_degree=512)
    N = 512 * 513
    nodes = 1 + (1 - np.cos(np.linspace(0, np.pi, 65))) / 2

    def flux(r):
        return logarithmic_flux(
            xp.asarray(r), inner_radius=1, outer_radius=2, smooth_amplitude=0.4
        )

    def source(r):
        r = xp.asarray(r)
        second = (6 * (r - 1) - 4) * xp.log(2 - r) + 5 * (r - 1) - 2.8
        return ((second - N * flux(r)[0] / r**2) / (MU0 * r))[:, None, None]

    def logarithm(r):
        r = xp.asarray(r)
        return (2 * (6 * (r - 1) - 4 - N * (r - 1) * (2 - r) ** 2 / r**2) / (MU0 * r))[
            :, None, None
        ]

    actual = poloidal_green_table(
        basis, source, nodes, quadrature_order=12, logarithmic_coefficients=logarithm
    )
    r = xp.asarray(nodes)
    S, D = flux(r)
    for value, exact in zip(actual, (N * S / r**2, D / r), strict=True):
        np.testing.assert_allclose(value[:, 0, 0], exact, rtol=3e-10, atol=3e-11)


@pytest.mark.parametrize("degree", [3, 5])
def test_poloidal_table_converges_without_changing_magnetic_divergence(degree):
    """A nonpolynomial independent flux checks values and derivatives.

    Pointwise interpolate B_r/B_cf separately and this identity fails.
    The convergence check is not just a test at the interpolation nodes.
    """
    xp = get_array_module()
    a, R = 1.0, 2.0
    basis = SHBasis(3, 1)
    N = xp.asarray(basis.n * (basis.n + 1))[None]

    def exact(radii):
        r = xp.asarray(radii)[:, None]
        S = (r - a) * (R - r) * xp.exp(2 * r)
        D = (a + R - 2 * r + 2 * (r - a) * (R - r)) * xp.exp(2 * r)
        return N * S / r**2, xp.broadcast_to(D / r, (r.size, N.size))

    points = np.linspace(a + 0.013, R - 0.017, 23)
    errors = []
    for count in (8, 16, 32):
        nodes = np.linspace(a, R, count + 1)
        field = poloidal_field_interpolator(basis, nodes, *exact(nodes), degree=degree)
        values = field(points)
        errors.append(
            [float(xp.linalg.norm(u - v)) for u, v in zip(values, exact(points), strict=True)]
        )
        h = 1e-6
        derivative = (
            (points + h)[:, None] ** 2 * field(points + h)[0]
            - (points - h)[:, None] ** 2 * field(points - h)[0]
        ) / (2 * h)
        np.testing.assert_allclose(
            derivative, N * points[:, None] * values[1], rtol=2e-8, atol=1e-7
        )
    ratios = np.asarray(errors[:-1]) / np.asarray(errors[1:])
    assert np.all(ratios > [10, 5])


@pytest.mark.parametrize("degree", [3, 5])
def test_solenoidal_radial_table_still_requires_energy_convergence(degree):
    """Exact divergence does not certify energy in an oscillatory flux.

    With one harmonic and N=l(l+1), the poloidal energy divided by
    its constant angular factor is integral(S'^2+N*S^2/r^2) dr.
    Check that integral against an independent sinusoidal flux, not
    against more quadrature of the same coarse interpolant.
    """
    xp = get_array_module()
    basis = SHBasis(1, 0)
    N, frequency = 2, 16 * np.pi

    def exact(radii):
        r = xp.asarray(radii)[:, None]
        return N * xp.sin(frequency * (r - 1)) / r**2, frequency * xp.cos(frequency * (r - 1)) / r

    z, w = roots_legendre(512)
    r = (z + 3) / 2
    expected = frequency**2 / 2 + N * np.sum(w / 2 * np.sin(frequency * (r - 1)) ** 2 / r**2)
    z, w = roots_legendre(12)
    errors = []
    for panels in (16, 32, 64, 128):
        nodes = np.linspace(1, 2, panels + 1)
        field = poloidal_field_interpolator(basis, nodes, *exact(nodes), degree=degree)
        r = (nodes[:-1, None] + (z + 1) / (2 * panels)).ravel()
        br, bt = (np.asarray(v)[:, 0] for v in field(r))
        measured = np.sum(np.tile(w / (2 * panels), panels) * r**2 * (br**2 + N * bt**2)) / N
        assert measured > 0
        errors.append(abs(measured / expected - 1))
    if degree == 3:
        assert errors[0] > 0.1  # Positive and solenoidal, but inaccurate.
    assert np.all(np.asarray(errors[:-1]) / errors[1:] > 8)
    assert errors[-1] < (2e-4 if degree == 3 else 2e-6)


def test_logarithmic_flux_survives_green_interpolation_and_energy():
    """Separate exact-node interpolation error from Green quadrature.

    The analytic flux has an upper-endpoint logarithm, with both zero
    and nonzero endpoint slopes. Energy is checked against adaptive
    analytic integration AND work of the original source current.
    Increasing interpolation order need not improve a singular trace.
    """
    report = interpolation_audit(panels=(16, 32, 64), harmonic_degree=2, green_order=48)
    assert not report["full_model_accepted"]
    for case in report["cases"]:
        energy = case["reference_energy"]
        assert energy > 0
        np.testing.assert_allclose(case["reference_source_work"], energy, rtol=2e-11)
        assert max(case["reference_quadrature_errors"]) / energy < 1e-9
        assert case["maximum_green_node_error_T"] < 1e-10
        for degree in (3, 5):
            exact = [
                r
                for r in case["rows"]
                if r["table"] == "exact_samples" and r["interpolation_degree"] == degree
            ]
            green = [
                r
                for r in case["rows"]
                if r["table"] == "green_samples" and r["interpolation_degree"] == degree
            ]
            errors = [abs(r["energy"][-1]["signed_energy_error"]) / energy for r in green]
            assert errors[-1] < errors[0] / 100
            assert green[-1]["maximum_field_error_fraction"][1] < 0.003
            for expected, actual in zip(exact, green, strict=True):
                np.testing.assert_allclose(
                    actual["signed_field_error_T"],
                    expected["signed_field_error_T"],
                    atol=1e-9,
                    rtol=0,
                )
                values = actual["energy"]
                for row in values:
                    assert row["magnetic_energy"] > 0
                    assert row["original_source_work"] > 0
                    np.testing.assert_allclose(
                        row["signed_identity_defect"],
                        row["magnetic_energy"] - row["original_source_work"],
                        atol=0,
                        rtol=0,
                    )
                # Energy quadrature of the fixed interpolant is not
                # radial-table convergence. Keep those errors separate.
                assert (
                    abs(values[-1]["magnetic_energy"] - values[-2]["magnetic_energy"]) / energy
                    < 1e-10
                )


def test_high_degree_logarithmic_green_refines_without_changing_interpolation():
    """Refine Green integration independently of radial interpolation.

    The degree-512 source exposes quadrature error that extra radial
    table panels cannot cure. The exact-sample path is the control.
    """
    coarse, fine = [
        interpolation_audit(panels=(8, 16, 32), harmonic_degree=512, green_order=order)
        for order in (64, 128)
    ]
    for before, after in zip(coarse["cases"], fine["cases"], strict=True):
        assert before["maximum_green_node_error_T"] > 1e-3
        assert after["maximum_green_node_error_T"] < 1e-3 * before["maximum_green_node_error_T"]
        for old, new in zip(before["rows"], after["rows"], strict=True):
            if old["table"] == "exact_samples":
                np.testing.assert_array_equal(
                    old["signed_field_error_T"], new["signed_field_error_T"]
                )
                assert old["energy"] == new["energy"]


def test_source_energy_detects_inconsistent_tangential_field():
    """Use the given current in the identity, not a fitted curl."""
    xp = get_array_module()
    basis = SHBasis(3, 0, min_degree=3)
    N = 12
    z, w = roots_legendre(64)
    r, weight = xp.asarray((z + 3) / 2), xp.asarray(w / 2)
    S, D = (r - 1) * (2 - r), 3 - 2 * r
    current = (-2 - N * S / r**2) / (MU0 * r)
    nodes = xp.asarray([1, 1.3, 1.7, 2])
    field = poloidal_field_interpolator(
        basis,
        np.asarray(nodes),
        (N * (nodes - 1) * (2 - nodes) / nodes**2)[:, None],
        ((3 - 2 * nodes) / nodes)[:, None],
    )
    br, bt = (value[:, 0] for value in field(np.asarray(r)))
    energy = xp.sum(weight * r**2 * (br**2 + N * bt**2)) / N
    source_work = -MU0 * xp.sum(weight * r * current * (r**2 * br / N))
    np.testing.assert_allclose(source_work, energy, rtol=2e-14)
    np.testing.assert_allclose(energy, xp.sum(weight * (D**2 + N * S**2 / r**2)), rtol=2e-14)
    # Alter only B_cf. Reconstructing a new source from that same wrong
    # field would lose the independence of the check.
    wrong_energy = xp.sum(weight * r**2 * (br**2 + N * (1.01 * bt) ** 2)) / N
    assert float(abs(wrong_energy - source_work) / energy) > 0.005


def test_continuous_energy_includes_current_sheet_cross_terms():
    """Independent full-vector integration checks the shared Gram.

    Arbitrary zero-normal poloidal fluxes make mixed terms nonzero.
    Include both types of separating sheet. Independently verify that
    every zero-normal solenoidal current field is energy-orthogonal to
    a potential field: int grad(V).b=0 by the divergence theorem.
    This tests magnetic energy of the declared field, not force-free
    consistency of those arbitrary manufactured currents. Changing
    only the poloidal field must retain its cross terms with the
    unchanged fields when updating, rather than rebuilding, the Gram.
    """
    xp = get_array_module()
    a, R = 1.0, 1.5
    currents = DipoleCurrentBasis(1, 1, inner_radius=a, outer_radius=R, dipole_moment=1.0)
    basis = SHBasis(6, 1)
    N = xp.asarray(basis.n * (basis.n + 1))[None, :, None]
    amplitude = xp.asarray(
        np.random.default_rng(17).normal(size=(1, N.size, currents.coefficient_count))
    )

    def poloidal(radii):
        r = xp.asarray(radii)[:, None, None]
        S, D = (r - a) * (R - r), a + R - 2 * r
        return N * S / r**2 * amplitude, D / r * amplitude

    edges = np.linspace(a, R, 4)
    H = continuous_current_energy(
        currents,
        basis,
        poloidal,
        edges,
        source_order=32,
        angular_order=48,
        radial_order=16,
        grazing_orders=[0, 1, -1],
    )
    count = currents.coefficient_count + currents.orders.size + 3
    coefficients = xp.asarray(np.random.default_rng(11).normal(size=(count, 3)))
    contracted = continuous_current_energy(
        currents,
        basis,
        poloidal,
        edges,
        source_order=32,
        angular_order=48,
        radial_order=16,
        grazing_orders=[0, 1, -1],
        coefficients=coefficients,
    )
    np.testing.assert_allclose(contracted, coefficients.T @ H @ coefficients, rtol=3e-14)
    refined = continuous_current_energy(
        currents,
        basis,
        lambda radii: tuple(1.1 * value for value in poloidal(radii)),
        edges,
        source_order=32,
        angular_order=48,
        radial_order=16,
        grazing_orders=[0, 1, -1],
        coefficients=coefficients,
    )
    selected = np.array([0, 3, count - 1])
    subspace = continuous_current_energy(
        currents,
        basis,
        poloidal,
        edges,
        source_order=32,
        angular_order=48,
        radial_order=16,
        grazing_orders=[0, 1, -1],
        coefficients=take_linear_map((count,), selected).adjoint(),
    )
    np.testing.assert_allclose(subspace, H[np.ix_(selected, selected)], rtol=3e-14)
    expected = xp.zeros((3, 3))
    increment = xp.zeros((3, 3))
    isolated_increment = xp.zeros((3, 3))
    cross = xp.zeros((3, 3))
    potential_norm = xp.zeros(3)
    potentials = xp.asarray(np.random.default_rng(12).normal(size=(2, basis.coefficient_count, 3)))
    normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    solid = SolidHarmonicOperators(basis)
    for r, dr, grid in _dipole_energy_quadrature(edges, 1, 64, 16):
        br, bt = poloidal(np.asarray([r]))
        B = currents.toroidal_field_operator(grid, r, quadrature_order=32)(
            coefficients[: currents.coefficient_count]
        )
        poloidal_B = xp.concatenate(
            (
                (
                    basis.scalar_evaluation_array(grid)
                    @ br[0]
                    @ coefficients[: currents.coefficient_count]
                )[None],
                xp.einsum(
                    "cpn,nk,kb->cpb",
                    basis.surface_gradient_array(grid),
                    bt[0],
                    coefficients[: currents.coefficient_count],
                ),
            )
        )
        B = B + poloidal_B
        B = B + junction_current_field_operator(
            basis, currents.orders, grid, r, inner_radius=a, outer_radius=R, quadrature_order=32
        )(coefficients[currents.coefficient_count : -3])
        B = B + grazing_current_field_operator(
            basis,
            np.array([0, 1, -1]),
            grid,
            r,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=32,
        )(coefficients[-3:])
        P = gap_boundary_field_operator(solid, grid, r, inner_radius=a, outer_radius=R)(
            normal(potentials)
        )
        weights = r * r * dr / MU0 * xp.asarray(grid.area_weights)
        delta = 0.1 * poloidal_B
        mixed = xp.einsum("cpi,cpj,p->ij", delta, B, weights)
        increment += mixed + mixed.T + xp.einsum("cpi,cpj,p->ij", delta, delta, weights)
        isolated_increment += 0.21 * xp.einsum("cpi,cpj,p->ij", poloidal_B, poloidal_B, weights)
        cross += xp.einsum("cpi,cpj,p->ij", B, P, weights)
        potential_norm += xp.einsum("cpi,cpi,p->i", P, P, weights)
        expected = expected + r * r * dr / MU0 * xp.einsum(
            "cpi,cpj,p->ij", B, B, xp.asarray(grid.area_weights)
        )
    np.testing.assert_allclose(coefficients.T @ H @ coefficients, expected, rtol=2e-9, atol=1e-7)
    np.testing.assert_allclose(refined - contracted, increment, rtol=2e-9, atol=1e-7)
    # Updating only the changed field's self-energy loses the sheet
    # cross terms; the manufactured fields make that error observable.
    assert float(xp.linalg.norm(increment - isolated_increment)) > 1e-4 * float(
        xp.linalg.norm(increment)
    )
    normalized_cross = cross / xp.sqrt(xp.diag(expected)[:, None] * potential_norm[None])
    np.testing.assert_allclose(normalized_cross, 0, atol=2e-9)
    assert float(xp.linalg.norm(H[: currents.coefficient_count, currents.coefficient_count :])) > 0


@pytest.mark.parametrize("schmidt", [True, False])
def test_footprint_potential_gradients_match_weak_derivatives(schmidt):
    """Compare analytic gradients with weak differentiation.

    Use Gaussian panels, independently of the analytic Jacobi moments.
    Both Fourier phases and all three profile
    derivatives must give l(l+1)*int(Y*u). The physical gradient must
    also differ from its truncated harmonic expansion at finite degree.
    """
    xp = get_array_module()
    basis = SHBasis(24, 2, schmidt_quasi_normalized=schmidt)
    a, R = 1.0, 1.5
    coefficients, gradient = footprint_potential_traces(basis, 6, inner_radius=a, outer_radius=R)
    nodes, weights = roots_legendre(256)
    c = np.sqrt(1 - a / R)
    edges = [-1, -c, 0, c, 1]
    mu = np.concatenate(
        [(lo + hi + (hi - lo) * nodes) / 2 for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    )
    weight = np.concatenate(
        [(hi - lo) * weights / 2 for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    )
    phi = np.arange(5) * 72.0
    grid = SphericalGrid(theta=np.repeat(np.rad2deg(np.arccos(mu)), 5), phi=np.tile(phi, mu.size))
    area = xp.asarray(np.repeat(weight, 5) * 2 * np.pi / 5)
    G = basis.surface_gradient_array(grid)
    actual = gradient(grid)
    derivative = xp.einsum("cpn,p,cpk->nk", G, area, actual)
    n = xp.asarray(basis.n)
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
    expected = (norms * n * (n + 1))[:, None] * coefficients
    np.testing.assert_allclose(derivative, expected, rtol=2e-5, atol=2e-5)
    projected = xp.einsum("cpn,nk->cpk", G, coefficients)
    assert float(xp.linalg.norm(actual - projected) / xp.linalg.norm(actual)) > 0.05


def test_energy_tail_refines_the_same_potential_space_without_new_states():
    """Changing continuation degree must not change the physical metric.

    Compare two continuations of the same low SH plus footprint traces,
    integrating both energies through degree 192. Their column scales
    differ, so first identify the exact coordinate transformation.
    Boundary gradients and complete energy must transform together.
    """
    xp = get_array_module()
    a, R, degree = 1.0, 1.5, 6
    bases = [SHBasis(N, 1) for N in (24, 48)]
    traces, gradients, metrics = [], [], []
    probes = SphericalGrid(theta=[11, 43, 72, 110, 139, 163], phi=[7, 93, 165, 201, 266, 357])
    for basis in bases:
        P, gradient = footprint_potential_traces(basis, degree, inner_radius=a, outer_radius=R)
        _, H = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
        normal = xp.stack((P, xp.zeros_like(P)))
        resolved = normal.reshape(-1, P.shape[1]).T @ H(normal).reshape(-1, P.shape[1])
        tail = footprint_potential_energy_tail(basis, degree, 192, inner_radius=a, outer_radius=R)
        assert np.linalg.eigvalsh(np.asarray(tail))[0] > -1e-12 * float(xp.linalg.norm(tail))
        traces.append(P)
        gradients.append(gradient(probes))
        metrics.append(resolved + tail)
    matching = np.flatnonzero(bases[1].n <= bases[0].max_degree)
    row = np.argmax(abs(np.asarray(traces[0])), axis=0)
    col = np.arange(traces[0].shape[1])
    scale = traces[0][row, col] / traces[1][matching[row], col]
    np.testing.assert_allclose(traces[0], traces[1][matching] * scale, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(gradients[0], gradients[1] * scale, rtol=3e-12, atol=3e-12)
    np.testing.assert_allclose(
        metrics[0], scale[:, None] * metrics[1] * scale[None], rtol=3e-12, atol=3e-7
    )
