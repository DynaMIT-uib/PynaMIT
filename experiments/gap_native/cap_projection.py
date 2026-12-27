"""Measure the effect of suppressing a cap current at grazing.

The local comparison uses the cumulative signed current, including
the line. It is a scalar variational problem with weight z in the
cap coordinate. It changes no equation in the coupled calculation.
"""

import numpy as np
from scipy.special import eval_jacobi

from experiments.gap_native.magnetic_resolution import rms


def minimum_change(degree, z):
    """Minimize the integral of z v² with derivative v'(0)=-1.

    A cap numerator of degree p gives a primitive of degree p+1
    for a constant flux weight. Shifted Jacobi polynomials have
    squared norm 1/(2k+2) in z dz. Project onto the derivative
    functional in that norm.
    """
    k = np.arange(degree + 2, dtype=float)
    edge = k + 1
    first = -edge * k * (k + 2) / 2
    second = edge * (k - 1) * k * (k + 2) * (k + 3) / 6
    dual = first * (2 * k + 2)
    energy = 1 / (first @ dual)
    weights = -energy * dual
    sample = eval_jacobi(k, 1, 0, 1 - 2 * np.asarray(z)[..., None])
    return weights @ edge, weights @ second, energy, sample @ weights


def increments(scale, degrees, heights, line, direct, cumulative):
    """Test the new polynomial direction on each change of degree.

    With a fixed scalar weight z the change of projection onto
    consecutive polynomial spaces is orthogonal to the old one.
    Its primitive is a single Jacobi polynomial of degree p+1.
    """
    k = degrees[1:] + 1
    jump = np.diff(line, axis=2)
    change = np.diff(direct, axis=2)
    rate = -k * (k + 2) / (2 * np.sqrt(scale))
    residual = change - jump * rate[:, None]
    angle = (change.conj() * jump).mean(axis=(0, 1)).real / (rms(change) * rms(jump))
    z = np.sqrt(heights / (scale + heights))
    shape = eval_jacobi(k, 1, 0, 1 - 2 * z[:, None]) / (k + 1)
    errors = []
    for pattern, current in zip(shape, cumulative, strict=True):
        delta = np.diff(current, axis=2)
        errors.append((rms(delta - jump * pattern[:, None]) / rms(jump)).tolist())
    return dict(
        derivative_per_sqrt_m=rate.tolist(),
        ratio=(rms(change) / rms(jump)).tolist(),
        residual=(rms(residual) / rms(change)).tolist(),
        alignment=angle.tolist(),
        profile_error_over_shift=errors,
    )


def compare(scale, degrees, heights, leading, shift, density, total):
    """Compare the sign, phase and magnitude on each leg.

    The reference amplitude C in A/(rad sqrt(m)) comes from
    voltages along each leg. Multiplying C sqrt(R0) by v(z)
    cancels the predicted singular term in the primitive. Its
    second derivative gives the change in regular density.
    """
    z = np.sqrt(heights / (scale + heights))
    values = [minimum_change(p, z) for p in degrees]
    edge, second, energy, shapes = (np.array(v) for v in zip(*values, strict=True))
    line_scale = np.sqrt(scale) * edge
    density_scale = second / (2 * np.sqrt(scale))
    predicted_line = leading * line_scale[:, None]
    predicted_density = leading * density_scale[:, None]
    profile_errors = []
    for i, difference in enumerate(total):
        predicted = leading * (shapes[:, i] * np.sqrt(scale))[:, None]
        profile_errors.append((rms(predicted - difference) / rms(shift)).tolist())
    return dict(
        radius_m=float(scale),
        line_factor_sqrt_m=line_scale.tolist(),
        density_factor_per_sqrt_m=density_scale.tolist(),
        work=energy.tolist(),
        density_shift_A_per_m=rms(density).tolist(),
        predicted_product=(edge * second / 2).tolist(),
        measured_product=(rms(shift) * rms(density) / rms(leading) ** 2).tolist(),
        line_error=(rms(predicted_line - shift) / rms(shift)).tolist(),
        density_error=(rms(predicted_density - density) / rms(density)).tolist(),
        product_error=(
            rms(predicted_line * predicted_density - shift * density) / rms(shift * density)
        ).tolist(),
        total_error_over_shift=profile_errors,
    )
