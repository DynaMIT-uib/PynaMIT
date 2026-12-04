"""The two physical normal traces determine an interior ribbon flux."""

import numpy as np
import pytest
from kompe import SHBasis
from numpy.polynomial.legendre import Legendre
from scripts.tools.observe_ribbon_normal_lift import INNER, OUTER, normal_flux_moments
from scripts.tools.observe_ribbon_potential_flux import potential_flux_moments

from tests.test_igrf_sheet_ribbon_flux import conical_ribbons


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_two_normal_fields_determine_both_radial_powers_on_interior_cones(degree):
    """Check both radial powers against a conical surface integral."""
    basis = SHBasis(degree, degree, legendre_method="scipy")
    axisymmetric = (np.asarray(basis.n) == degree) & (np.asarray(basis.m) == 0)
    a, R = INNER, OUTER
    # Radial derivatives of the two independent potentials (r/R)^l and
    # (a/r)^(l+1), both times P_l(cos(theta)); both normals are radial.
    normals = np.array(
        [
            [degree * (a / R) ** degree / a, -(degree + 1) / a],
            [degree / R, -(degree + 1) * (a / R) ** (degree + 1) / R],
        ]
    )
    derivative = Legendre.basis(degree).deriv()(np.cos(0.8))
    for perimeter, lo, hi, area in conical_ribbons():
        full, _ = potential_flux_moments(basis, *perimeter)
        moment = normal_flux_moments(np.asarray(basis.n), full[None])[0, :, axisymmetric].ravel()
        # Integrate -B_theta r sin(theta) dr dphi through the cone.
        direct = (
            area
            * derivative
            * np.array(
                [
                    (hi ** (degree + 1) - lo ** (degree + 1)) / ((degree + 1) * R**degree),
                    a ** (degree + 1) * (lo**-degree - hi**-degree) / degree,
                ]
            )
        )
        np.testing.assert_allclose(moment @ normals, direct, atol=3e-13, rtol=2e-12)
