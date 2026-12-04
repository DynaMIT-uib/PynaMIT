"""Independent residual-work identities for ideal ribbon transport."""

import numpy as np
import pytest
from kompe import SHBasis, gauss_legendre_grid
from kompe.constants import MU0
from kompe.math import pointwise_component_map, take_linear_map
from scipy.linalg import cholesky, eigvalsh, expm, solve, solve_triangular, svdvals
from scipy.special import eval_jacobi, eval_legendre, roots_legendre
from scripts.tools.check_current_potential import (
    current_potential_field_operator,
    current_potential_source,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def _global_current_coordinates(currents, modes):
    """Independent moments of beta=f^(abs(m)/2+k) across all regions.

    Each (m,k) gives a smooth globally connected current. The cap
    numerator u*f^k removes the basis's explicit 1/u singularity.
    """
    z, weights = roots_legendre(20)
    u, fc = (1 + z) / 2, currents.inner_radius / currents.outer_radius
    raw = np.zeros(currents.raw_shape + (len(modes),))
    for column, (m, power) in enumerate(modes):
        phase = list(currents.orders).index(m)
        for k in range(currents.degree + 1):
            raw[0, phase, k, column] = np.sum(
                weights
                / 2
                * ((1 + fc + (1 - fc) * z) / 2) ** power
                * np.sqrt(2 * k + 1)
                * eval_legendre(k, z)
            )
            raw[1:, phase, k, column] = np.sum(
                weights
                / 2
                * (1 - u) ** abs(m)
                * u
                * (fc * (1 - u**2)) ** power
                * np.sqrt(2 * k + abs(m) + 1)
                * eval_jacobi(k, abs(m), 0, z)
            )
    return currents.embedding.adjoint()(raw.reshape(-1, len(modes)))


def _test_field(radius, theta, *, inner_radius, outer_radius):
    """Solenoidal poloidal v and its purely horizontal-DF current.

    Its flux function is S(r)*sin(theta)^2 with S=(r-a)*(R-r),
    in T m² when the implicit amplitude is one tesla. S vanishes
    at both spheres. Taking alpha_v=0, curl(v)/mu0=rotgrad_Omega(D).
    Return spherical field components (T), D and the phi current
    defect (A/m²). No production magnetic reconstruction is used.
    """
    S = (radius - inner_radius) * (outer_radius - radius)
    derivative = inner_radius + outer_radius - 2 * radius
    sine, cosine = np.sin(theta), np.cos(theta)
    radial = 2 * S * cosine / radius**2
    tangential = -derivative * sine / radius
    D = (-2 / radius - 2 * S / radius**3) * cosine / MU0
    defect_phi = (2 / radius + 2 * S / radius**3) * sine / MU0
    return np.stack(np.broadcast_arrays(radial, tangential)), D, defect_phi


def _analytic_work(inner_radius, outer_radius, moment, rate):
    """Exact radial antiderivatives after angular integration."""
    a, R = inner_radius, outer_radius
    radii = np.asarray([a, R])
    # Integral S/r^4 dr = 1/r-(a+R)/(2*r^2)+a*R/(3*r^3).
    integral_S = np.diff(1 / radii - (a + R) / (2 * radii**2) + a * R / (3 * radii**3))[0]
    factor = 16 * np.pi * rate * a * moment / (15 * MU0)
    I_v = -factor * (2 * (1 / a - 1 / R) + 2 * integral_S)
    J_v = -4 * factor * integral_S
    boundary = factor * (-(R - a) / a**2 + (a - R) / R**2)
    return I_v, J_v, boundary


@pytest.mark.parametrize("polarity", [-1, 1])
def test_nonzero_faraday_residual_requires_both_volume_work_terms(polarity):
    """Static b and ideal E have nonzero F, I, J, and boundary work.

    For dipole flux psi=M*sin(theta)^2/r, choose psi0=M/a and
    E=rate*psi²/(2*psi0)*grad(phi). E.B0=0 and its covariant
    phi component is constant along each line: mixed ribbon Faraday
    is exact for bdot=0. Nevertheless curl(E)=lambda*B0 with
    lambda=rate*psi/psi0, so the remaining Faraday residual is nonzero.

    The test field is zero-normal at both spheres. Thus H*bdot and
    C*bdot vanish, but 0=-boundary_actual+I+J must retain BOTH
    I=integral(r*D*F_r dV) and J=integral(v.F/mu0 dV).
    """
    a, R, moment, rate = 1.0, 2.0, polarity * 1.3, 0.3
    nodes, weights = roots_legendre(40)
    radius = ((R + a) / 2 + (R - a) * nodes / 2)[:, None]
    theta = np.arccos(nodes)[None, :]
    volume = 2 * np.pi * radius**2 * (R - a) / 2 * weights[:, None] * weights[None, :]
    sine, cosine = np.sin(theta), np.cos(theta)
    v, D, defect_phi = _test_field(radius, theta, inner_radius=a, outer_radius=R)
    E_phi = rate * a * moment * sine**3 / (2 * radius**3)
    background = np.stack(
        np.broadcast_arrays(2 * moment * cosine / radius**3, moment * sine / radius**3)
    )
    residual = (rate * a * sine**2 / radius) * background
    I_v = np.sum(volume * radius * D * residual[0])
    J_v = np.sum(volume * np.sum(v * residual, axis=0)) / MU0
    defect_work = np.sum(volume * E_phi * defect_phi)

    boundary = 0.0
    for r, orientation in ((a, 1), (R, -1)):
        endpoint_v, _, _ = _test_field(r, theta, inner_radius=a, outer_radius=R)
        endpoint_E = rate * a * moment * sine**3 / (2 * r**3)
        boundary += (
            orientation * 2 * np.pi * r**2 * np.sum(weights * endpoint_E * endpoint_v[1]) / MU0
        )
    exact = _analytic_work(a, R, moment, rate)
    np.testing.assert_allclose([I_v, J_v, boundary], exact, rtol=3e-13)
    np.testing.assert_allclose(defect_work, -I_v, rtol=3e-13)
    np.testing.assert_allclose((-boundary + I_v + J_v) / boundary, 0, atol=3e-13)
    # Neither a +I-only patch nor dropping all volume residual work
    # satisfies this manufactured identity.
    assert abs(J_v / boundary) > 0.05
    assert abs(I_v / boundary) > 0.5


@pytest.mark.parametrize("polarity", [-1, 1])
def test_cap_and_closed_residual_pullbacks_keep_oriented_radial_integrals(polarity):
    """Flux-tube I/J equal volume work, including closed-line apices.

    f=a*sin(theta)^2/r is the line label. At an inner seed,
    F_r*dS = +/- rate*M*f/a * df*dphi; this analytical flux measure
    has no division by Br. W=integral(r*D dr) and
    Z=integral(v.dx)/mu0 follow the seed-to-end orientation. Southern
    cap theta decreases, while closed-line radius increases and then
    decreases. Odd line quadrature includes the apex itself.
    """
    a, R, moment, rate = 1.0, 2.0, polarity * 1.3, 0.3
    separator = a / R
    exact_I, exact_J, _ = _analytic_work(a, R, moment, rate)
    for order in (33, 65):
        nodes, weights = roots_legendre(order)
        parameter = np.pi / 4 * (nodes + 1)
        dparameter = np.pi / 4 * weights
        I_v, J_v = 0.0, 0.0
        for region, seed_sign in (("cap", 1), ("cap", -1), ("closed", 1)):
            if region == "cap":
                flux = separator * np.sin(parameter) ** 2
                dflux = 2 * separator * np.sin(parameter) * np.cos(parameter) * dparameter
                start = np.arcsin(np.sqrt(flux))
                end = parameter
                if seed_sign < 0:
                    start, end = np.pi - start, np.pi - end
            else:
                flux = 1 - (1 - separator) * np.cos(parameter) ** 2
                dflux = 2 * (1 - separator) * np.sin(parameter) * np.cos(parameter) * dparameter
                start = np.arccos(np.sqrt(1 - separator) * np.cos(parameter))
                end = np.pi - start
            half_interval = (end - start)[:, None] / 2
            theta = (end + start)[:, None] / 2 + half_interval * nodes
            dtheta = half_interval * weights
            radius = a * np.sin(theta) ** 2 / flux[:, None]
            dr_dtheta = 2 * a * np.sin(theta) * np.cos(theta) / flux[:, None]
            v, D, _ = _test_field(radius, theta, inner_radius=a, outer_radius=R)
            W = np.sum(radius * D * dr_dtheta * dtheta, axis=1)
            Z = np.sum((v[0] * dr_dtheta + v[1] * radius) * dtheta, axis=1) / MU0
            if region == "closed":
                np.testing.assert_allclose(theta[:, order // 2], np.pi / 2, atol=1e-15)
                assert np.isfinite(W).all() and np.isfinite(Z).all()
            signed_residual_flux = seed_sign * 2 * np.pi * rate * moment / a * flux * dflux
            I_v += np.sum(signed_residual_flux * W)
            J_v += np.sum(signed_residual_flux * Z)
        np.testing.assert_allclose([I_v, J_v], [exact_I, exact_J], rtol=4e-13)


def test_corrected_current_test_differs_only_by_normal_faraday_trace():
    """An approximate magnetic test has an exact force-free companion.

    If curl(v)/mu0=alpha*B0+rotgrad(D), then
    u=v/mu0+r*D*rhat has curl(u)=alpha*B0. For the exact solenoidal,
    zero-normal field w with that current, u=w/mu0+grad(chi).
    The implemented work residual minus the exact w residual is
    integral_boundary chi*(Bdot+curl(E)).n dS, with opposite radial
    orientations at the two spheres. This is not an extra model term.

    Use alpha proportional to f^(5/2)*cos(phi), whose exact w is
    independently known. Freeze currents, radial cells and quadratures;
    vary ONLY the normal space. A smooth ideal sheet drive has curl
    degrees 1,3,5. The degree-one model satisfies its matrix equation
    but fails the physical w test. Retaining those normal degrees
    removes the discrepancy without modifying the current fields.
    """
    a, R, M = 1.0, 2.0, 1.0
    currents = DipoleCurrentBasis(5, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis = SHBasis(5, 1)
    grid = dipole_boundary_grid(currents, 96, 3)
    edges = np.array([a, 1.5, R])
    modes = [(1, 2)]
    source = current_potential_source(basis, modes)

    def exact_field(points, radius):
        return current_potential_field_operator(
            basis, modes, source, points, radius, inner_radius=a, outer_radius=R
        )(np.ones(1))

    coefficients = _global_current_coordinates(currents, modes)[:, 0]
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    impedance = alfven_impedance_operator(
        B0, np.sum(B0**2, axis=0) / MU0, np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape)
    )
    resistance = pointwise_component_map(np.broadcast_to(np.eye(2)[:, :, None], (2, 2, grid.size)))
    # E has only a phi component: E.B0=0, including the dipole equator.
    electric = np.stack((np.zeros(grid.size), np.sin(theta) ** 4 * np.cos(theta) * np.sin(phi)))
    curl = (5 * np.sin(theta) ** 3 * np.cos(theta) ** 2 - np.sin(theta) ** 5) * np.sin(phi) / a
    exact_inner = exact_field(grid, a)
    exact_K = np.stack((-exact_inner[2], exact_inner[1])) / MU0
    boundary = a**2 * np.einsum("cp,cp,p", exact_K, electric, grid.area_weights)
    Y = basis.scalar_evaluation_array(grid)
    gradient = basis.surface_gradient_array(grid)
    norms = np.einsum("pn,p,pn->n", Y, grid.area_weights, Y)
    errors = []
    for degree in (1, 5):
        selected = np.flatnonzero(basis.n <= degree)
        embedding = take_linear_map((basis.coefficient_count,), selected).adjoint()
        gap = DipoleGap(
            currents,
            basis,
            grid,
            edges,
            current_quadrature_order=96,
            radial_quadrature_order=32,
            outer_normal="dynamic",
            inner_normal_embedding=embedding,
            outer_normal_embedding=embedding,
        )
        operators = gap.impedance_evolution_operators(resistance, impedance)
        rate = operators["electric"](electric)
        test = gap.volume_current_coordinates.adjoint()(coefficients)
        mass = gap.energy_metric + gap.volume_induction
        implemented = np.dot(test, mass(rate)) + a**2 * np.einsum(
            "cp,cp,p", gap.sheet_current(test), electric, grid.area_weights
        )
        # The exact test is orthogonal to every potential normal field.
        current_rate = gap.volume_current_coordinates.adjoint()(
            gap.volume_current_coordinates(rate)
        )
        volume = 0.0
        for r, dr, points in _dipole_energy_quadrature(edges, 1, 96, 32):
            volume += (
                r**2
                * dr
                / MU0
                * np.einsum(
                    "cp,cp,p",
                    exact_field(points, r),
                    gap.field_operator(points, r)(current_rate),
                    points.area_weights,
                )
            )
        physical = volume + boundary
        trace = 0.0
        C_row = gap.volume_induction.adjoint()(test)
        for r, orientation, Br, coordinates, electric_curl in (
            (a, -1, gap.inner_Br_operator, gap.inner_normal_coordinates, curl),
            (R, 1, gap.outer_Br_operator, gap.outer_normal_coordinates, 0),
        ):
            difference = gap.field_operator(grid, r)(test) - exact_field(grid, r)
            chi = r / MU0 * np.einsum("cpn,cp,p->n", gradient, difference[1:], grid.area_weights)
            chi /= basis.n * (basis.n + 1) * norms
            np.testing.assert_allclose(
                difference[1:] / MU0, gradient @ chi / r, rtol=2e-10, atol=1e-8
            )
            # C's normal columns are precisely the oriented chi moments.
            np.testing.assert_allclose(
                coordinates(C_row),
                orientation * r**2 * norms[selected] * chi[selected],
                rtol=2e-10,
                atol=1e-7,
            )
            residual = Y @ Br(rate) + electric_curl
            trace += orientation * r**2 * np.dot(grid.area_weights * (Y @ chi), residual)
        scale = abs(volume) + abs(boundary)
        assert abs(implemented) / scale < 1e-11
        assert abs(implemented - physical - trace) / scale < 2e-11
        errors.append(abs(physical) / scale)
    assert errors[0] > 0.05
    assert errors[1] < 1e-10


def test_radial_refinement_converges_to_exact_current_galerkin_evolution():
    """Compare full operators, not just one chosen trajectory or state.

    Hold a smooth physical subspace fixed: both normal SH traces and
    six exact global currents with m=+/-1. The independent Poisson
    solution has zero normal field and exactly force-free current.
    Its magnetic energy and boundary loads define a passive Galerkin
    model with C=0. Compare H, C, A and exp(10*A) in its physical
    energy norm while refining only DipoleGap's radial cells.
    This deliberately excludes the cap/closed junction singularity.
    """
    a, R, M, speed = 6.5e6, 9.567149797516344e6, -8e15, 1e6
    currents = DipoleCurrentBasis(5, 1, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis, magnetic_basis = SHBasis(16, 1), SHBasis(6, 1)
    modes = [(m, k) for m in (1, -1) for k in range(3)]
    source = current_potential_source(magnetic_basis, modes)
    embedding = _global_current_coordinates(currents, modes)

    def exact_field(points, radius):
        return current_potential_field_operator(
            magnetic_basis, modes, source, points, radius, inner_radius=a, outer_radius=R
        ).to_array()

    grid = dipole_boundary_grid(currents, 64, 5)
    theta = np.deg2rad(grid.theta)
    B0 = M / R**3 * np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    direction = B0 / np.linalg.norm(B0, axis=0)
    resistance = perpendicular_resistance_tensor(0.1, 0.06, direction)[1:, 1:]
    impedance = alfven_impedance_operator(
        B0,
        np.sum(B0**2, axis=0) / (MU0 * speed**2),
        np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape),
    )
    inner, outer = exact_field(grid, a), exact_field(grid, R)
    exact_K = np.stack((-inner[2], inner[1])) / MU0
    exact_G = np.stack((np.zeros_like(outer[0]), outer[2], -outer[1])) / MU0
    integration = gauss_legendre_grid(12)
    nodes, weights = roots_legendre(48)
    current_energy = np.zeros((len(modes), len(modes)))
    for r, dr in zip((a + R + (R - a) * nodes) / 2, (R - a) * weights / 2, strict=True):
        B = exact_field(integration, r)
        current_energy += (
            r**2 * dr / MU0 * np.einsum("cpi,cpj,p->ij", B, B, integration.area_weights)
        )

    def boundary_load(K, G):
        return a**2 * np.einsum("cpi,cdp,dpj,p->ij", K, resistance, K, grid.area_weights) + (
            R**2 * np.einsum("cpi,cpj,p->ij", G, impedance(G), grid.area_weights)
        )

    errors = []
    for cells in (8, 16, 32):
        gap = DipoleGap(
            currents,
            basis,
            grid,
            np.linspace(a, R, cells + 1),
            current_field_basis=magnetic_basis,
            current_quadrature_order=64,
            radial_quadrature_order=16,
            outer_normal="dynamic",
        )
        P = np.concatenate(
            (
                gap.inner_normal_coordinates.adjoint().to_matrix(),
                gap.volume_current_coordinates.adjoint()(embedding),
                gap.outer_normal_coordinates.adjoint().to_matrix(),
            ),
            axis=1,
        )
        H, C = P.T @ gap.energy_metric(P), P.T @ gap.volume_induction(P)
        K, G = gap.sheet_current(P), gap.outer_magnetic_load(P)
        selected = slice(basis.coefficient_count, basis.coefficient_count + len(modes))
        # A solenoidal zero-normal field is orthogonal to every
        # potential normal field. Its cross energy vanishes exactly.
        exact_H = H.copy()
        exact_H[selected, :] = exact_H[:, selected] = 0
        exact_H[selected, selected] = current_energy
        exact_sheet, exact_upper = K.copy(), G.copy()
        exact_sheet[..., selected], exact_upper[..., selected] = exact_K, exact_G
        X = solve_triangular(cholesky(exact_H, lower=True), np.eye(H.shape[0]), lower=True).T
        exact_A = -X.T @ boundary_load(exact_sheet, exact_upper) @ X
        assert eigvalsh(exact_A + exact_A.T)[-1] < 0
        A = solve(X.T @ (H + C) @ X, -X.T @ boundary_load(K, G) @ X)
        errors.append(
            [
                svdvals(X.T @ (H - exact_H) @ X)[0],
                svdvals(X.T @ C @ X)[0],
                svdvals(A - exact_A)[0] / svdvals(exact_A)[0],
                svdvals(expm(10 * A) - expm(10 * exact_A))[0],
            ]
        )
    errors = np.asarray(errors)
    assert np.all(errors[:-1] / errors[1:] > 3.5)
    assert np.max(errors[-1]) < 1e-3
