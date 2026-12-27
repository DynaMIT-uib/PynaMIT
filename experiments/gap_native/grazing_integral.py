"""Integrate the leading logarithm in the poloidal magnetic source.

For a simple upper tangency let sigma = sqrt(1-r/R_M). Each moment
r² Q of horizontal current has a sheet term A/sigma and a cap term
B log(1/sigma). The existing outer panel sigma = b t² integrates
the sheet term with a polynomial Jacobian. Include the cap logarithm
in both radial Green passes, their mutual work and both traces.
"""

import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from numpy.polynomial import legendre

from experiments.gap_native import apex_shells as A
from experiments.gap_native import graded_currents as C
from experiments.gap_native import rim_igrf as I
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def radial_slope(field, apex):
    """Compute |B_r|/sigma at grazing from the radial curvature.

    At the apex, differentiate B_r along the great circle tangent
    to the field. Degree-13 IGRF has Fourier order at most 13 on
    that circle. Along arc length s, d²r/ds² = (dB_r/ds)/|B|.
    """
    tangent = A._unit_field(field.base, apex)
    angle = np.arange(27) * (2 * np.pi / 27)
    circle = np.cos(angle)[:, None, None] * apex / RM + np.sin(angle)[:, None, None] * tangent
    grid = A._grid(circle.reshape(-1, 3))
    main = np.asarray(field.evaluate(grid, RM)).reshape(3, len(angle), -1)
    modes = np.fft.fftfreq(len(angle), 1 / len(angle))
    derivative = (1j * modes @ np.fft.fft(main[0], axis=0)).real / len(angle)
    if np.any(derivative >= 0):
        raise ArithmeticError("Expected a simple maximum of radius along the field.")
    return np.sqrt(-2 * np.linalg.norm(main[:, 0], axis=0) * derivative)


def log_source(field, basis, items, columns):
    """Project the log coefficient of r² Q in amperes per item.

    The flux per dz d lambda starts as 2 R0 z Phi'. The factor
    z cancels the pole of the cap current. On either leg B_h/|B_r|
    supplies the same coefficient of the logarithm. No division
    by the crossing field at tangency is needed.
    """
    phi = np.arange(columns) * (2 * np.pi / columns)
    apex, flux = A.apex_surface(field, RM, np.rad2deg(phi))
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    slope = radial_slope(field, apex) * np.sqrt(scale / RM)
    grid = A._grid(apex)
    horizontal = np.asarray(field.evaluate(grid, RM))[1:]
    pole = C.limits(items, phi, 1)[0].sum(axis=0)
    current = (2 * scale * 2 * np.pi / columns) * flux[:, None] * pole
    moment = np.zeros((len(items), len(basis.n)))
    for rows, test in W.sheet_blocks(basis, grid, horizontal / slope):
        moment += current[rows].T @ test
    n = basis.n
    return moment / (4 * np.pi * n * (n + 1) / (2 * n + 1))


def log_moments(count):
    """Integrate the logarithm left out by Gauss interpolation.

    For h = t³ log(1/t), let v = h - I h on 0 < t < 1.
    Return integral(v) and integral(v times the primitive from
    zero of each Gauss cardinal polynomial) / Gauss weight.
    Differentiate the shifted Legendre moments of t^a at a = 3.
    """
    t, weights = G._unit_gauss(count)
    nodes = 2 * t - 1
    moments = np.empty(count + 1)
    power, moments[0] = 1 / 4, 1 / 16
    for k in range(1, count + 1):
        ratio = (4 - k) / (4 + k)
        moments[k] = ratio * moments[k - 1] - 2 * k * power / (4 + k) ** 2
        power *= ratio
    # Products of I h with primitives have degree at most 2n-1.
    values = legendre.legvander(nodes, count)
    error = moments - (weights * t**3 * np.log(1 / t)) @ values
    primitive = np.empty(count)
    primitive[0] = (error[0] + error[1]) / 2
    primitive[1:] = (error[2:] - error[:-2]) / 2
    return error[0], values[:, :-1] @ primitive


def log_correction(rule, degree, norms, logarithm, sources):
    """Add the exact work and traces of the missing log moments.

    Each source is Q in A/m². For rho = r/R_M the two factors
    L, U are r² Q |dr/dt| times rho^n, rho^(-n-1). Both lack
    the same function p v on the first panel. The ordered
    kernel integrates U(t) L(s) over t < s, plus its transpose.
    """
    count = rule["nodes_per_piece"]
    mass, above = log_moments(count)
    p = 8 * RM * rule["edges"][1] ** 2 * logarithm
    mixed = np.zeros_like(p)
    for i, (r, w, source) in enumerate(zip(rule["radius"], rule["weight"], sources, strict=True)):
        rho = r / RM
        low = rho**degree
        weight = mass * low
        if i < count:
            weight += above[i] * (rho ** (-degree - 1) - low)
        mixed += source * (w * r**2 * weight)
    # The two logarithms contribute mass² p p^T exactly once.
    mixed += 0.5 * mass**2 * p
    scale = MU0 / ((2 * degree + 1) * RM)
    work = (p * (scale * norms * degree * (degree + 1))) @ mixed.T
    outer = scale * mass * p
    return work + work.T, outer * (RI / RM) ** degree, outer


def cap_profiles(t, width, ratio, cap, points):
    """Integrate each cap polynomial against the grazing geometry.

    At fixed radius put x² = s² + (1-s²) z², s² = (R_M-r)/R0.
    Use z = s sinh(u)/sqrt(1-s²) to integrate dz/x. Normalize
    the shifted Legendre modes at the rim, leaving their actual
    amplitudes in the angular projection. Include |dr/dt|.
    """
    sigma = width * t**2
    s = sigma * np.sqrt(ratio)
    k = np.sqrt(1 - s**2)
    end = np.arcsinh(k / s)
    u, weight = G._unit_gauss(points)
    z = (s / k)[:, None] * np.sinh(end[:, None] * u)
    shape = legendre.legvander(1 - 2 * z, cap)
    integral = np.einsum("ijk,j->ik", shape, weight)
    return (4 * RM * width**2 * t**3 * end / k)[:, None] * integral


def profile_correction(rule, degree, norms, logarithm, sources, index, ratio, fine):
    """Integrate the cap shapes left out by the coarse radial rule.

    Interpolate the remainder on the original outer panel. On a
    finer scalar rule form both missing radial factors and pair
    them with the original sources and one another. All other
    panels contribute through their integral of the low factor.
    """
    count = rule["nodes_per_piece"]
    width = rule["edges"][1]
    cap = max(index)
    if fine <= count:
        raise ValueError("The scalar profile rule must refine the radial panel.")
    t, w = G._unit_gauss(fine)
    original, weights = G._unit_gauss(count)
    interp = G._interpolation_rows(count, 2 * t - 1)
    kernel = w[:, None] * (w - G.cumulative_matrix(fine) / 2)
    nodes = np.r_[original, t]
    rho = 1 - width**2 * nodes**4
    shape = cap_profiles(nodes, width, ratio, cap, 2 * fine)
    first = np.empty((count, *logarithm.shape))
    deeper = np.zeros_like(logarithm)
    for i, (r, dr, source) in enumerate(zip(rule["radius"], rule["weight"], sources, strict=True)):
        if i < count:
            first[i] = source * (r**2 * dr / weights[i])
        else:
            deeper += source * (dr * r**2 * (r / RM) ** degree)

    inner, outer = np.zeros_like(deeper), np.zeros_like(deeper)
    work = np.zeros((len(index), len(index)))
    scale = MU0 / ((2 * degree + 1) * RM)
    for n in np.unique(degree):
        modes = np.flatnonzero(degree == n)
        low, high = rho**n, rho ** (-n - 1)
        L, U = shape * low[:, None], shape * high[:, None]
        dL = L[count:] - interp @ L[:count]
        dU = U[count:] - interp @ U[:count]
        B = logarithm[:, modes]
        mass = w @ dU
        inner[:, modes] = (RI / RM) ** n * scale[modes] * B * mass[index, None]
        outer[:, modes] = scale[modes] * B * (w @ dL)[index, None]

        # Integrate U_old dL + dU L_old + dU dL over t < s.
        mixed = high[:count, None] * (interp.T @ kernel @ dL)
        mixed += low[:count, None] * (interp.T @ kernel.T @ dU)
        mutual = np.einsum("tih,tk->kih", first[:, :, modes], mixed, optimize=True)
        mutual += mass[:, None, None] * deeper[:, modes]
        mutual += (dU.T @ kernel @ dL)[index].T[:, :, None] * B
        projected = B * (scale[modes] * norms[modes] * n * (n + 1))
        for k, values in enumerate(mutual):
            ids = np.flatnonzero(index == k)
            work[:, ids] += values @ projected[ids].T
    return work + work.T, inner, outer


def integrate(base, output, shells, fine=0):
    """Correct an IGRF archive at fixed nodes and current space."""
    field, _ = fields(fixed_igrf=True)
    items = gap_current_items(6, 8, 28)
    basis = SHBasis(16, 16)
    n = basis.n
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=shells // 3)
    logarithm = log_source(field, basis, items, 56)
    sources = (np.load(base / f"source-{i}.npy") for i in range(shells))
    args = rule, n, 4 * np.pi / (2 * n + 1), logarithm, sources
    if fine:
        index = np.array([k if side in ("north", "south") else 0 for side, k, _, _ in items])
        ratio = RM / (RM + field.apex.RE * 1e3 - EARTH_RADIUS_M)
        work, inner, outer = profile_correction(*args, index, ratio, fine)
    else:
        work, inner, outer = log_correction(*args)
    output.mkdir(exist_ok=True)
    with np.load(base / "traces.npz") as data:
        np.savez(output / "traces", inner=data["inner"] + inner, outer=data["outer"] + outer)
    magnetic = np.load(base / "magnetic-16.npy")
    np.save(output / "magnetic-16", magnetic + work)
    print(shells, np.linalg.norm(work) / np.linalg.norm(magnetic), np.linalg.norm(outer))


def refine_outer(count, original=24):
    """Replace only the outer poloidal panel of the 72-shell run."""
    fine = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=count)
    base = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=original)
    rule = {k: np.r_[fine[k][:count], base[k][original:]] for k in ("radius", "weight")}
    above = np.zeros((len(rule["weight"]),) * 2)
    above[:count, :count] = fine["above"][:count, :count]
    above[count:, count:] = base["above"][original:, original:]
    above[count:, :count] = rule["weight"][:count]
    rule["above"] = above
    rule["below"] = rule["weight"] - above
    return rule


if __name__ == "__main__":
    base, output, *args = sys.argv[1:]
    if args[0] == "outer":
        count = int(args[1])
        size = len(gap_current_items(6, 8, 28))
        I.integrate_sources(
            Path(output), 16, size, refine_outer(count), toroidal=Path(base) / "toroidal.npy"
        )
    else:
        integrate(Path(base), Path(output), *map(int, args))
