"""Field-line mass diagnostic for the pre-compression interval."""

import numpy as np
from scipy.linalg import eigh_tridiagonal

# Alfvén speed in km/s at 1 nT and one proton per cubic centimeter.
SPEED = 1e-12 / np.sqrt(4e-7 * np.pi * 1.67262192369e-21)


def frequencies(line, exponent=1, n=10):
    """Return n toroidal frequencies in mHz at unit apex density.

    The four rows are increasing arclength and radius (Earth radii),
    field magnitude (nT) and transverse separation h of adjacent lines
    (arbitrary common scale). Both endpoints are tied. Use a scalar,
    decoupled polarization and mass density (max(r)/r)**exponent in
    proton masses per cubic centimeter. Divide the predicted frequency
    by a measured frequency of the *same* harmonic and square the ratio
    to obtain the required apex density.
    """
    a = np.asarray(line, dtype=float)
    if a.ndim != 2 or a.shape[0] != 4 or not np.isfinite(a).all():
        raise ValueError("expected four finite rows of line samples")
    s, r, b, h = a
    ds = np.diff(s) * 6371.2
    if (ds <= 0).any() or (a[1:] <= 0).any():
        raise ValueError("need increasing arclength and positive radius, field and width")
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= len(s) - 2:
        raise ValueError("need at least one interior node per mode")
    if not np.isfinite(exponent):
        raise ValueError("expected a finite density exponent")

    # Flux form of -(B h² y')' = (mu0 omega² rho h²/B) y.
    # Integrate reciprocal stiffness along each edge and lump the mass
    # at interior nodes. Symmetrize by the inverse square root of mass.
    stiff = b * h**2
    edge = 2 / (1 / stiff[1:] + 1 / stiff[:-1]) / ds
    weight = h**2 / b * (r.max() / r) ** exponent
    mass = weight[1:-1] * (ds[1:] + ds[:-1]) / 2
    diag = (edge[1:] + edge[:-1]) / mass
    off = -edge[1:-1] / np.sqrt(mass[1:] * mass[:-1])
    eigen = eigh_tridiagonal(diag, off, select="i", select_range=(0, n - 1), eigvals_only=True)
    return np.sqrt(eigen) * SPEED * 1e3 / (2 * np.pi)
