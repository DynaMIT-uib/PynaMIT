"""Independent checks of the separator-crossing surface-flux rule."""

import numpy as np
from scipy.special import ellipe, ellipkm1, roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.crossing_sheet_flux import corner_pyramids, lower_strip_weights

from tests.test_igrf_source_solve import geometry as geometry


def test_corner_rule_integrates_unsoftened_coulomb_kernel():
    """Recover the singular integral and the complete box volume."""
    z, w = roots_legendre(12)
    rule = (z + 1) / 2, w / 2
    volume = potential = 0
    for (x, wx), (y, wy), (s, ws) in corner_pyramids((1, 1, 1), rule):
        measure = wx[:, None, None] * wy[None, :, None] * ws
        r = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + s**2)
        volume += measure.sum()
        potential += (measure / r).sum()
    # The dominant-coordinate integral gives 3/2 times the potential
    # of a unit square viewed from directly above a corner at height 1.
    exact = 1.5 * (2 * np.log((1 + np.sqrt(3)) / np.sqrt(2)) - np.pi / 6)
    np.testing.assert_allclose([volume, potential], [1, exact], rtol=5e-14)


def test_dipole_crossing_flux_respects_rotations_and_reflection(geometry):
    """An axisymmetric meridional sheet makes no crossing flux."""
    kwargs = dict(corner_order=7, smooth_rule=(12, 22, 96), degrees=[5, 11])
    edges = [1.45, 1.55]
    angle = 0.43
    a, fa = lower_strip_weights(geometry, 1, 0, 0, edges, 0.25, **kwargs)
    b, fb = lower_strip_weights(geometry, 1, 0, angle, edges, 0.25, **kwargs)
    for zero, rotated in [(a, b), (fa, fb)]:
        # At longitude zero an even current makes odd radial field,
        # whereas the sine current produces a nonzero surface flux.
        scale = np.linalg.norm(zero[..., 2])
        assert scale > 1e-8
        np.testing.assert_allclose(zero[..., :2], 0, atol=2e-7 * scale)
        # sin(v+angle) and cos(v+angle) on the rotated aperture.
        expect = np.stack(
            (
                np.zeros_like(zero[..., 2]),
                -np.sin(angle) * zero[..., 2],
                np.cos(angle) * zero[..., 2],
            ),
            axis=-1,
        )
        np.testing.assert_allclose(rotated, expect, atol=2e-5 * scale, rtol=0)


def _dipole_area_flux(edges, width, order):
    """Radial Biot–Savart field integrated over a northern dipole patch.

    The source on each separator leg is proportional to sin(longitude).
    Integrating its azimuth analytically leaves just source height and
    observing colatitude. It uses no contour, fitted line or image.
    """
    z, w = roots_legendre(order)
    z, w = (1 + z) / 2, w / 2
    f, wf = 1 - z**2, 2 * z * w  # cluster at the source footpoint
    s = OUTER - (OUTER - INNER) * f**2
    cos_foot = np.sqrt(1 - INNER / OUTER)
    low, high = np.arcsin(np.sqrt(INNER / np.asarray(edges)[::-1]))
    flux = []
    for hemisphere, current_sign in ((1, -1), (-1, 1)):
        theta = np.arccos(hemisphere * cos_foot * f)
        dtheta_df = -hemisphere * cos_foot / np.sin(theta)
        foot = np.arccos(hemisphere * cos_foot)
        if low < foot < high:
            angle = np.r_[foot - (foot - low) * z**2, foot + (high - foot) * z**2]
            weights = np.r_[2 * (foot - low) * z * w, 2 * (high - foot) * z * w]
        else:
            angle, weights = low + (high - low) * z, (high - low) * w

        # Source-to-target distance squared is A - B cos(delta).
        B = 2 * INNER * (s * np.sin(theta))[:, None] * np.sin(angle)
        near = (INNER - s[:, None]) ** 2 + 4 * INNER * s[:, None] * np.sin(
            (theta[:, None] - angle) / 2
        ) ** 2
        far = near + 2 * B
        complement = near / far
        # Integral of sin(delta)^2 / distance^3 over 2 pi.
        azimuth = (
            8
            / B**2
            * (
                (near + B) * ellipkm1(complement) / np.sqrt(far)
                - np.sqrt(far) * ellipe(1 - complement)
            )
        )
        integral = np.sum(
            (wf * s**2 * dtheta_df)[:, None] * (weights * np.sin(angle) ** 2) * azimuth
        )
        # Unit dipole flux per longitude is 1/R²; the patch is oriented
        # with increasing apex radius (decreasing northern colatitude).
        flux.append(
            current_sign * (INNER / OUTER) ** 2 * 2 * np.sin(width / 2) * integral / (4 * np.pi)
        )
    return np.array(flux)


def test_dipole_free_crossing_flux_matches_radial_biot_savart(geometry):
    """Recover a nonzero dipole flux from two independent integrals."""
    edges, width = [1.45, 1.55], 0.25
    reference = _dipole_area_flux(edges, width, 96)
    np.testing.assert_allclose(_dipole_area_flux(edges, width, 32), reference, rtol=1e-8)
    native, _ = lower_strip_weights(
        geometry, 1, 0, 0, edges, width, corner_order=14, smooth_rule=(28, 76, 768), degrees=[5]
    )
    # Raw free-field flux from each leg, not an error after adding an
    # upper-boundary image or summing two potentially cancelling terms.
    np.testing.assert_allclose(native[0, 0, :, 2], reference, rtol=2e-6, atol=0)
