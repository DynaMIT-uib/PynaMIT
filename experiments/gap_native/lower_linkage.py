"""Compare dipole magnetic linkage in two descriptions of a shell.

All values are inductances in H for a 1 A amplitude. Use zero inertia
to isolate the coefficient of s in the series impedance. The native
ribbon and the raw line share a meridional return. The potential
models only prescribe signed normal currents and permit a different
tangential return.
"""

import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial import legendre
from scipy.special import beta

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.open_flux import _apex_rim, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_crossing_arcs import crossing_arcs
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_chart
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss

RI, RC, RM = 6500e3, 9750e3, 19500e3
ORDERS = (0, 1, 2, 4)


def shear_linkage(m, degree, *, rc=RC, rm=RM):
    """Compute the bare circulation, one gradient trial and two loads.

    Use q=(1-rc/L)/a² with a²=1-rc/rm, L the apex radius in m.
    The normal current measure is ±(2q−1)cos(mφ) dq dφ. Each
    radial primitive vanishes at both edges.
    """
    if not (0 < rc < rm and 0 <= m <= degree and degree >= 1):
        raise ValueError("Resolve the order and require 0 < rc < rm.")
    t, w = _unit_gauss(max(96, 2 * degree + 4))
    q, dq = t**2, 2 * t * w
    a2 = 1 - rc / rm
    x = np.sqrt(a2) * t
    azimuth = np.pi if m else 2 * np.pi
    h = q * q - q
    # Integrate mu0 M^{-1} dl on the arc, M=sqrt(det g) g^{-1}.
    Lq = 2 * MU0 * rc * a2 * x / (1 - x * x) ** 2
    Lphi = 2 * MU0 * rc * (x + x**3) / a2
    bare = azimuth * (dq @ (Lq * h**2))

    # Test the same curl against a single global scalar gradient.
    # psi = (r/rm)^m sin(theta)^m sin(m phi) inside rm. Continue
    # by (rm/r)^(m+1) outside. At fixed apex radius L, integrate
    # sin(latitude) from -x to x on the dipole line.
    L = rc / (1 - x * x)
    dL = rc * a2 / (1 - x * x) ** 2
    angular = 2 * x * ((1 - (x[:, None] * t) ** 2) ** (1.5 * m) @ w)
    moment = np.pi * m * (dq @ (dL * h * (L / rm) ** m * angular))
    norm = rm * (2 * m + 1) * np.pi * beta(0.5, m + 1)
    trial = bare - MU0 * moment**2 / norm

    # Weak Dirichlet-to-Neumann pole for voltage difference ΔV.
    # Remove the constant for m=0. At m>0 a common fold removes
    # the independent voltage difference there.
    P = legendre.legvander(2 * q - 1, degree)
    dP = 2 * P[:, :-1] @ legendre.legder(np.eye(degree + 1))
    B = azimuth * (dP.T @ ((dq / Lq)[:, None] * dP) + m**2 * P.T @ ((dq / Lphi)[:, None] * P))
    J = azimuth * (P.T @ (dq * (2 * q - 1)))
    separate = slice(0 if m else 1, None)
    free = J[separate] @ np.linalg.solve(B[separate, separate], J[separate])
    E = np.eye(degree + 1)[:, 1:]
    if m:
        E[0] = -((-1.0) ** np.arange(1, degree + 1))
    fold = (J @ E) @ np.linalg.solve(E.T @ B @ E, E.T @ J)
    return dict(meridional=bare, one_gradient=trial, potential_separate=free, potential_fold=fold)


def compare(degree):
    """Evaluate the native all-tied exterior ribbon at fixed cut."""
    field = MainField(B0=3e-5)
    longitude = np.arange(32) * 360 / 32
    rim = _apex_rim(field, RI, open_flux_per_longitude(field, RM, longitude))
    chart = crossing_chart(field, RI, RC, rim, 100.0, 1e6)
    items = gap_current_items(
        max(ORDERS),
        2,
        2,
        current_basis="flux",
        cap_profile="flux",
        radius_ratio=RI / RC,
        tau_o=chart["tau_o"],
        tau_tie=chart["tau_tie"],
    )
    arc = crossing_arcs(
        chart, items, SHBasis(degree, max(ORDERS)), max(ORDERS), rows=24, intervals=8, order=3
    )
    values = {}
    for i, (kind, profile, m, phase) in enumerate(items):
        if kind == "tied" and profile.index == 1 and phase == "cos" and m in ORDERS:
            values[m] = dict(native=arc["H"][i, i], **shear_linkage(m, degree))
    return values


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "output/gap-lower-inertia-2026-12-27"
    folder.mkdir(parents=True, exist_ok=True)
    data = {degree: compare(degree) for degree in (8, 16, 28)}
    (folder / "linkage.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
