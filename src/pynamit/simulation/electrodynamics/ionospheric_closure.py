"""Ionospheric constitutive closure between motion, current, and E.

Pointwise fields carry component axes first, then grid or time axes.
Horizontal vectors have shape ``(2, ...)`` and tensors ``(2, 2, ...)``.
"""

from __future__ import annotations

import numpy as np
from kompe.math import (
    LeastSquaresProblem,
    LeastSquaresSolver,
    LinearMap,
    get_array_module,
    get_default_least_squares_solver,
    identity_linear_map,
    pointwise_component_map,
)

CONDUCTANCE_REFERENCE_S = 1.0


def _validate_reference_conductance(reference_conductance):
    """Return one finite, strictly positive conductance reference."""
    reference_conductance = float(reference_conductance)
    if not np.isfinite(reference_conductance) or reference_conductance <= 0.0:
        raise ValueError("reference_conductance must be finite and strictly positive.")
    return reference_conductance


def _invert_pedersen_hall_pair(pedersen, hall):
    """Invert a Pedersen/Hall tensor pair pointwise."""
    xp = get_array_module(pedersen, hall)
    pedersen, hall = xp.broadcast_arrays(
        xp.asarray(pedersen, dtype=float), xp.asarray(hall, dtype=float)
    )
    scale = xp.maximum(xp.abs(pedersen), xp.abs(hall))
    # Scale before squaring to avoid underflow and overflow.
    # A zero tensor has no inverse and naturally produces NaN.
    scaled_pedersen = pedersen / scale
    scaled_hall = hall / scale
    denominator = scaled_pedersen**2 + scaled_hall**2
    return (scaled_pedersen / denominator) / scale, (scaled_hall / denominator) / scale


def conductance_to_resistance(SigmaP, SigmaH):
    """Convert Pedersen/Hall conductance to resistance values."""
    return _invert_pedersen_hall_pair(SigmaP, SigmaH)


def resistance_to_conductance(etaP, etaH):
    """Convert Pedersen/Hall resistance to physical conductance."""
    return _invert_pedersen_hall_pair(etaP, etaH)


def conductance_to_log_coordinates(
    SigmaP, SigmaH, *, reference_conductance=CONDUCTANCE_REFERENCE_S
):
    """Return dimensionless log-magnitude and log Hall/Pedersen ratio.

    Both conductance components must be strictly positive. The fixed
    reference only makes the magnitude logarithm dimensionless; with
    the default one-siemens reference it does not alter numeric input
    values before taking the logarithm.
    """
    xp = get_array_module(SigmaP, SigmaH)
    SigmaP, SigmaH = xp.broadcast_arrays(
        xp.asarray(SigmaP, dtype=float), xp.asarray(SigmaH, dtype=float)
    )
    reference_conductance = _validate_reference_conductance(reference_conductance)
    if bool(xp.any(~xp.isfinite(SigmaP) | (SigmaP <= 0.0))):
        raise ValueError("Pedersen conductance must be finite and strictly positive.")
    if bool(xp.any(~xp.isfinite(SigmaH) | (SigmaH <= 0.0))):
        raise ValueError("Hall conductance must be finite and strictly positive.")

    log_pedersen, log_hall = xp.log(SigmaP), xp.log(SigmaH)
    log_magnitude = 0.5 * xp.logaddexp(2.0 * log_pedersen, 2.0 * log_hall)
    return log_magnitude - xp.log(reference_conductance), log_hall - log_pedersen


def resistance_to_log_conductance_coordinates(
    etaP, etaH, *, reference_conductance=CONDUCTANCE_REFERENCE_S
):
    """Map positive resistance directly to log-conductance coordinates.

    Pedersen/Hall conductance and resistance have reciprocal magnitudes
    and the same Hall/Pedersen ratio. This direct mapping avoids
    constructing the intermediate conductance components.
    """
    xp = get_array_module(etaP, etaH)
    etaP, etaH = xp.broadcast_arrays(xp.asarray(etaP, dtype=float), xp.asarray(etaH, dtype=float))
    reference_conductance = _validate_reference_conductance(reference_conductance)
    if bool(xp.any(~xp.isfinite(etaP) | (etaP <= 0.0))):
        raise ValueError("Pedersen resistance must be finite and strictly positive.")
    if bool(xp.any(~xp.isfinite(etaH) | (etaH <= 0.0))):
        raise ValueError("Hall resistance must be finite and strictly positive.")

    log_pedersen, log_hall = xp.log(etaP), xp.log(etaH)
    log_magnitude = 0.5 * xp.logaddexp(2.0 * log_pedersen, 2.0 * log_hall)
    return -log_magnitude - xp.log(reference_conductance), log_hall - log_pedersen


def conductance_from_log_coordinates(
    log_magnitude, log_ratio, *, reference_conductance=CONDUCTANCE_REFERENCE_S
):
    """Reconstruct positive conductance from log coordinates."""
    reference_conductance = _validate_reference_conductance(reference_conductance)
    xp = get_array_module(log_magnitude, log_ratio)
    log_magnitude = xp.asarray(log_magnitude)
    log_ratio = xp.asarray(log_ratio)
    log_pedersen = (
        xp.log(reference_conductance) + log_magnitude - 0.5 * xp.logaddexp(0.0, 2.0 * log_ratio)
    )
    SigmaP = xp.exp(log_pedersen)
    SigmaH = xp.exp(log_pedersen + log_ratio)
    return SigmaP, SigmaH


def resistance_from_log_conductance_coordinates(
    log_magnitude, log_ratio, *, reference_conductance=CONDUCTANCE_REFERENCE_S
):
    """Reconstruct positive resistance from log conductance.

    Conductance and resistance have reciprocal magnitudes and the same
    Hall/Pedersen ratio. Working directly in log coordinates avoids a
    second pointwise inversion and remains stable for large ratios.
    """
    reference_conductance = _validate_reference_conductance(reference_conductance)
    xp = get_array_module(log_magnitude, log_ratio)
    log_magnitude = xp.asarray(log_magnitude)
    log_ratio = xp.asarray(log_ratio)
    log_pedersen = (
        -xp.log(reference_conductance) - log_magnitude - 0.5 * xp.logaddexp(0.0, 2.0 * log_ratio)
    )
    etaP = xp.exp(log_pedersen)
    etaH = xp.exp(log_pedersen + log_ratio)
    return etaP, etaH


def pedersen_geometry_tensor(btheta, bphi, br):
    """Return the horizontal Pedersen geometry tensor."""
    xp = get_array_module(btheta, bphi, br)
    btheta = xp.asarray(btheta)
    bphi = xp.asarray(bphi)
    br = xp.asarray(br)
    return xp.stack(
        [
            xp.stack([bphi**2 + br**2, -btheta * bphi], axis=0),
            xp.stack([-btheta * bphi, btheta**2 + br**2], axis=0),
        ],
        axis=0,
    )


def hall_geometry_tensor(br):
    """Return the antisymmetric horizontal Hall geometry tensor."""
    xp = get_array_module(br)
    br = xp.asarray(br)
    zeros = xp.zeros_like(br)
    return xp.stack([xp.stack([zeros, br], axis=0), xp.stack([-br, zeros], axis=0)], axis=0)


def wind_motional_E_tensor(Br):
    """Map neutral wind to ``-u x B`` using radial field ``Br``."""
    xp = get_array_module(Br)
    Br = xp.asarray(Br)
    zeros = xp.zeros_like(Br)
    return xp.stack([xp.stack([zeros, -Br], axis=0), xp.stack([Br, zeros], axis=0)], axis=0)


def resistance_tensor_on_grid(etaP, etaH, pedersen_geometry, hall_geometry):
    """Return the horizontal resistance tensor on the model grid."""
    xp = get_array_module(etaP, etaH, pedersen_geometry, hall_geometry)
    etaP = xp.asarray(etaP)
    etaH = xp.asarray(etaH)
    pedersen_geometry = xp.asarray(pedersen_geometry)
    hall_geometry = xp.asarray(hall_geometry)
    return etaP * pedersen_geometry + etaH * hall_geometry


def perpendicular_resistance_tensor(etaP, etaH, magnetic_unit_vector):
    """Return R mapping J to etaP (I - b b.T) J + etaH (J cross b).

    R maps three-dimensional current to perpendicular electric field.
    Components are (r, theta, phi); the last two columns act on a sheet
    current. No component is recovered by dividing by the radial field.
    """
    xp = get_array_module(etaP, etaH, magnetic_unit_vector)
    b = xp.asarray(magnetic_unit_vector)
    br, bt, bp = b
    zeros = xp.zeros_like(br)
    cross_b = xp.stack(
        (xp.stack((zeros, bp, -bt)), xp.stack((-bp, zeros, br)), xp.stack((bt, -br, zeros)))
    )
    # Sum the other squared components on the diagonal. Subtracting
    # b_i**2 from one loses a small, physical diagonal entry when
    # the field is nearly aligned with a coordinate direction.
    perpendicular = xp.stack(
        (
            xp.stack((bt**2 + bp**2, -br * bt, -br * bp)),
            xp.stack((-br * bt, br**2 + bp**2, -bt * bp)),
            xp.stack((-br * bp, -bt * bp, br**2 + bt**2)),
        )
    )
    return xp.asarray(etaP) * perpendicular + xp.asarray(etaH) * cross_b


def wind_to_vector_E_tensor(magnetic_field):
    """Map horizontal wind to full -u x B, in (r, theta, phi)."""
    xp = get_array_module(magnetic_field)
    Br, Bt, Bp = xp.asarray(magnetic_field)
    zeros = xp.zeros_like(Br)
    return xp.stack((xp.stack((-Bp, Bt)), xp.stack((zeros, -Br)), xp.stack((Br, zeros))))


def electric_field_on_grid(sheet_current, resistance_tensor, *, wind=None, wind_to_E=None):
    """Evaluate ``E = R J - u x B`` with theta/phi components first."""
    if (wind is None) != (wind_to_E is None):
        raise ValueError("wind and wind_to_E must be provided together.")
    xp = get_array_module(sheet_current, resistance_tensor, wind, wind_to_E)
    electric_field = xp.einsum(
        "ij...,j...->i...", xp.asarray(resistance_tensor), xp.asarray(sheet_current), optimize=True
    )
    if wind is not None:
        electric_field += xp.einsum(
            "ij...,j...->i...", xp.asarray(wind_to_E), xp.asarray(wind), optimize=True
        )
    return electric_field


def _cross_spherical(a_r, a_theta, a_phi, b_r, b_theta, b_phi):
    """Return a cross product in the local spherical basis."""
    return (
        a_theta * b_phi - a_phi * b_theta,
        a_phi * b_r - a_r * b_phi,
        a_r * b_theta - a_theta * b_r,
    )


def _current_from_weighted_winds(
    *, SigmaP, SigmaH, u_p_theta, u_p_phi, u_h_theta, u_h_phi, magnetic_field, magnetic_unit_vector
):
    """Return the height-integrated 3D wind-current source.

    ``u_p`` and ``u_h`` are the separate conductivity-weighted column
    means. With the thin-sheet approximation that the main field is
    constant through the dynamo region, multiplying them by ``SigmaP``
    and ``SigmaH`` reconstructs the wind moments. The Hall source is
    ``SigmaH * b x (u_h x B)``, following the conductivity convention
    in Laundal et al. (2025), Eq. (A1). The reversed cross product
    printed in Eq. (A4) is inconsistent with that convention.
    """
    xp = get_array_module(
        SigmaP,
        SigmaH,
        u_p_theta,
        u_p_phi,
        u_h_theta,
        u_h_phi,
        magnetic_field,
        magnetic_unit_vector,
    )
    SigmaP = xp.asarray(SigmaP, dtype=float)
    SigmaH = xp.asarray(SigmaH, dtype=float)
    u_p_theta = xp.asarray(u_p_theta, dtype=float)
    u_p_phi = xp.asarray(u_p_phi, dtype=float)
    u_h_theta = xp.asarray(u_h_theta, dtype=float)
    u_h_phi = xp.asarray(u_h_phi, dtype=float)

    b_r, b_theta, b_phi = (
        xp.asarray(component, dtype=float) for component in magnetic_unit_vector
    )
    B_r, B_theta, B_phi = (xp.asarray(component, dtype=float) for component in magnetic_field)

    zero = xp.zeros_like(u_p_theta)
    u_p_cross_B = _cross_spherical(zero, u_p_theta, u_p_phi, B_r, B_theta, B_phi)
    u_h_cross_B = _cross_spherical(zero, u_h_theta, u_h_phi, B_r, B_theta, B_phi)
    hall_current = _cross_spherical(b_r, b_theta, b_phi, *u_h_cross_B)
    return (
        SigmaP * u_p_cross_B[0] + SigmaH * hall_current[0],
        SigmaP * u_p_cross_B[1] + SigmaH * hall_current[1],
        SigmaP * u_p_cross_B[2] + SigmaH * hall_current[2],
    )


def electric_field_from_weighted_winds(
    *,
    SigmaP,
    SigmaH,
    u_p_theta,
    u_p_phi,
    u_h_theta,
    u_h_phi,
    magnetic_field,
    magnetic_unit_vector,
    etaP,
    etaH,
):
    """Return equivalent E from height-integrated neutral-wind current.

    ``u_p`` and ``u_h`` are winds averaged separately with Pedersen and
    Hall conductivity. Together with their conductances, they represent
    the two height integrals of the neutral-wind current in Appendix A
    of Laundal et al. (2025). The resulting three-dimensional source is
    inverted in the plane perpendicular to the main field. Retain all
    three components for field-line matching before field projection.

    This is algebraically equivalent to applying the thin-sheet
    resistance tensor to PynaMIT's ``Q_eff`` away from the dip equator.
    That sign is opposite to the effective current in Appendix A.
    The direct calculation avoids forming ``Q_eff`` and never divides
    by the radial direction cosine. It remains finite at the dip
    equator for bounded moments. Components follow PynaMIT's
    (r, theta, phi) order and retain the broadcast sample shape.
    """
    q_r, q_theta, q_phi = _current_from_weighted_winds(
        SigmaP=SigmaP,
        SigmaH=SigmaH,
        u_p_theta=u_p_theta,
        u_p_phi=u_p_phi,
        u_h_theta=u_h_theta,
        u_h_phi=u_h_phi,
        magnetic_field=magnetic_field,
        magnetic_unit_vector=magnetic_unit_vector,
    )
    xp = get_array_module(q_r, q_theta, q_phi, etaP, etaH)
    etaP = xp.asarray(etaP, dtype=float)
    etaH = xp.asarray(etaH, dtype=float)
    b_r, b_theta, b_phi = (
        xp.asarray(component, dtype=float) for component in magnetic_unit_vector
    )

    q_dot_b = q_r * b_r + q_theta * b_theta + q_phi * b_phi
    q_perp_r = q_r - q_dot_b * b_r
    q_perp_theta = q_theta - q_dot_b * b_theta
    q_perp_phi = q_phi - q_dot_b * b_phi
    q_cross_b = _cross_spherical(q_r, q_theta, q_phi, b_r, b_theta, b_phi)
    return (
        -(etaP * q_perp_r + etaH * q_cross_b[0]),
        -(etaP * q_perp_theta + etaH * q_cross_b[1]),
        -(etaP * q_perp_phi + etaH * q_cross_b[2]),
    )


def joule_heating_from_current(sheet_current, etaP, pedersen_geometry):
    """Return sheet-model frictional heating in W/m².

    The dissipation is ``etaP * J.T @ P @ J``.

    This is exact for the effective single-wind sheet. With independent
    conductivity-weighted winds it is a sheet diagnostic, not the full
    height integral of ``sigmaP * |E + u(z) x B|²``. That integral also
    requires second moments of the wind, which are not stored.
    """
    xp = get_array_module(sheet_current, etaP, pedersen_geometry)
    sheet_current = xp.asarray(sheet_current)
    etaP = xp.asarray(etaP)
    pedersen_geometry = xp.asarray(pedersen_geometry)
    return etaP * xp.einsum(
        "i...,ij...,j...->...", sheet_current, pedersen_geometry, sheet_current, optimize=True
    )


def wind_to_E_coeffs_operator(
    helmholtz_analysis_operator: LinearMap, wind_to_E_grid, wind_synthesis_operator: LinearMap
) -> LinearMap:
    """Return the operator mapping neutral-wind coefficients to E."""
    return (
        helmholtz_analysis_operator
        @ pointwise_component_map(wind_to_E_grid)
        @ wind_synthesis_operator
    )


def tangential_current_to_E_coeffs_operator(
    helmholtz_analysis_operator: LinearMap,
    resistance_tensor,
    sheet_current_synthesis_operator: LinearMap,
) -> LinearMap:
    """Map sheet-current coefficients to E coefficients."""
    return (
        helmholtz_analysis_operator
        @ pointwise_component_map(resistance_tensor)
        @ sheet_current_synthesis_operator
    )


def Q_eff_on_grid_from_wind(wind_on_grid, wind_to_E_grid, resistance_tensor):
    """Return the effective sheet current equivalent to neutral wind."""
    xp = get_array_module(wind_on_grid, wind_to_E_grid, resistance_tensor)
    E_wind_on_grid = xp.einsum(
        "ab...,b...->a...", xp.asarray(wind_to_E_grid), xp.asarray(wind_on_grid), optimize=True
    )
    point_resistance = xp.moveaxis(xp.asarray(resistance_tensor), (0, 1), (-2, -1))
    point_E = xp.moveaxis(E_wind_on_grid, 0, -1)
    point_current = xp.linalg.solve(point_resistance, point_E[..., None])[..., 0]
    return xp.moveaxis(point_current, -1, 0)


def build_Q_eff_coefficient_solver(
    Q_eff_to_E_operator: LinearMap, *, solver=None, reg_lambda=None, gauge_constraints=None
):
    """Prepare the selected fit for wind-equivalent coefficients.

    The fitted objective is ``||R Q_eff - E_wind||²`` plus
    ``reg_lambda * ||Q_eff||²`` when regularization is requested.
    The penalty is absolute, not the scale-balanced smoothness penalty
    used for sampled-field projection. Optional ``gauge_constraints``
    impose exact zero-mean conditions on the unregularized potentials.
    No penalty rows are needed to fix the offset. A nonzero
    penalty determines that offset through the coefficient norm; the
    input field space normalizes the stored gauge after fitting.
    ``solver`` is a reusable ``LeastSquaresSolver``; when omitted, the
    Kompe default algorithm is used. Iterative choices stay matrix-free.
    The returned solver accepts trailing right-hand-side axes.
    """
    weight = 0.0 if reg_lambda is None else float(reg_lambda)
    if not np.isfinite(weight) or weight < 0.0:
        raise ValueError("reg_lambda must be finite and non-negative.")

    if solver is None:
        solver = LeastSquaresSolver(method=get_default_least_squares_solver())
    penalty = (
        None
        if weight == 0.0
        else weight**0.5 * identity_linear_map(Q_eff_to_E_operator.input_shape)
    )
    problem = LeastSquaresProblem(
        Q_eff_to_E_operator,
        regularization=penalty,
        constraints=gauge_constraints if penalty is None else None,
    )
    return solver.prepare(problem)


def solve_Q_eff_coefficients(
    Q_eff_to_E_operator: LinearMap,
    E_wind_coeffs,
    *,
    solver=None,
    reg_lambda=None,
    gauge_constraints=None,
):
    """Fit wind-equivalent coefficients through the structured map."""
    solve = build_Q_eff_coefficient_solver(
        Q_eff_to_E_operator,
        solver=solver,
        reg_lambda=reg_lambda,
        gauge_constraints=gauge_constraints,
    )
    return solve(E_wind_coeffs)


__all__ = [
    "CONDUCTANCE_REFERENCE_S",
    "Q_eff_on_grid_from_wind",
    "build_Q_eff_coefficient_solver",
    "conductance_from_log_coordinates",
    "conductance_to_log_coordinates",
    "conductance_to_resistance",
    "electric_field_from_weighted_winds",
    "electric_field_on_grid",
    "hall_geometry_tensor",
    "joule_heating_from_current",
    "pedersen_geometry_tensor",
    "perpendicular_resistance_tensor",
    "resistance_from_log_conductance_coordinates",
    "resistance_tensor_on_grid",
    "resistance_to_conductance",
    "resistance_to_log_conductance_coordinates",
    "solve_Q_eff_coefficients",
    "tangential_current_to_E_coeffs_operator",
    "wind_motional_E_tensor",
    "wind_to_E_coeffs_operator",
    "wind_to_vector_E_tensor",
]
