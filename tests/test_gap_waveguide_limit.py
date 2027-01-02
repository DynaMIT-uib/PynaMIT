"""Magnetic storage and Hall rotation in a uniform spherical sheet."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI, sheet
from experiments.gap_native.reciprocal_green import work_weights
from experiments.gap_native.sc_earth import PROFILES, SPHERE, reflection
from kompe import SHBasis
from kompe.constants import MU0


@pytest.mark.parametrize("hall", [-30.0, 0.0, 30.0])
def test_loaded_hall_modes(hall):
    """Project actual sheet work onto gradient and stream harmonics.

    Impose unit static gradient E. A source of admittance Y feeds the
    gradient current. In the current limit the prescribed divergence
    fixes K_g but the stream remains free. A magnetic field exactly
    normal to the sheet is a local tensor control, not an Earth model.
    """
    p = 10.0
    b = SHBasis(6, 3)
    n = np.asarray(b.n)
    x, w = np.polynomial.legendre.leggauss(16)
    area = np.repeat(w, 12) * (2 * np.pi / 12)
    foot = dict(
        theta=np.repeat(np.degrees(np.arccos(x)), 12),
        phi=np.tile(np.arange(12) * 30.0, len(w)),
        field=np.tile([3e-5, 0.0, 0.0], (len(area), 1)),
    )
    f = sheet(b, foot, pedersen=p, hall=hall, speed=0.0)
    t = f["stream"]
    g = np.stack((t[:, 1], -t[:, 0]), axis=1)
    # Schmidt angular norm. Divide out b^2 from the area with the
    # two 1/b factors from the physical gradient.
    norm2 = 4 * np.pi * n * (n + 1) / (2 * n + 1)
    K = np.concatenate((g, t), axis=2) / np.sqrt(np.tile(norm2, 2))
    R = np.einsum("p,pia,pij,pjb->ab", area, K, f["R"], K, optimize=True)
    k = len(n)
    s = 1.0e-7 + 2j * np.pi / 90
    earth = reflection(s, max(n), PROFILES["BC"])[0]
    for response in (np.zeros(max(n)), np.ones(max(n)), earth):
        Z = R.astype(complex)
        j = k + np.arange(k)
        Z[j, j] += s * work_weights(n, response) / norm2
        L = MU0 * RI * (1 - response[n - 1] * (SPHERE / RI) ** (2 * n + 1)) / (2 * n + 1)
        for Y in (0.0, 1.0, np.inf):
            # Solve for all harmonic responses at once.
            A = Z.copy()
            if np.isinf(Y):
                drive = 1.0
                sigma = p
            else:
                A[:k] *= Y
                A[:k, :k] += np.eye(k)
                drive = p + Y
                sigma = p + hall**2 / (p + Y)
            currents = np.linalg.solve(A, drive * np.eye(2 * k, k))
            expected = hall / (1 + s * L * sigma)
            np.testing.assert_allclose(currents[k:], np.diag(expected), atol=1e-11, rtol=1e-11)
            if Y == 0:
                np.testing.assert_allclose(currents[:k], p * np.eye(k), atol=1e-11)
            # Single-polarization identities independent of the source.
            Eg = R[:k] @ currents
            np.testing.assert_allclose(
                (1 + s * L * p)[:, None] * currents[k:], hall * Eg, atol=1e-11
            )
            np.testing.assert_allclose(
                (p + s * L * (p * p + hall * hall))[:, None] * currents[k:],
                hall * currents[:k],
                atol=2e-10,
            )
