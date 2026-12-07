"""Exact reference for the switch test: axisymmetric drive on a dipole.

For a dipole background and an axisymmetric (m = 0) step in MAGE's
current-channel potential, the instantaneous magnetic rate of the
inductive gap is known in closed form (docs/source/inductive_gap_model.rst,
"Electric (dual) solve", axisymmetric check).

* Every upper-connected flux shell is a coaxial line. Faraday's law on the
  meridional loop between two neighbouring upper-connected field lines
  (field-line legs carry no voltage, the ionospheric arc carries none at
  the switch instant) gives the rate of the current enclosed by the shell.
* Closed shells get no rate.
* The minimum-energy ideal electric field (the dual solve) gives the same
  rate, line by line.

With q = r / sin^2(theta) the field-line label and theta the colatitude of
the line's crossing of R_M (northern hemisphere), the rate is

    rho * db_phi/dt = e_M / (cos(theta_I) - cos(theta)),
    e_M = dPhi/dtheta * sin^3(theta) / (2 R_M cos(theta)),

where theta_I is the footpoint colatitude, and the rate energy is

    U = (pi / (2 mu0 R_M)) * int (dPhi/dtheta)^2 sin^3(theta)
        / (cos(theta) * (cos(theta_I) - cos(theta))) dtheta.

This module evaluates U by that one-dimensional integral and,
independently, by volume quadrature of the rate field on an (r, theta)
grid. It also shows the two delicate cases:

* a drive whose second derivative is nonzero at the grazing circle needs a
  field-aligned sheet current on the separatrix (finite rate energy);
* a drive whose first derivative is nonzero there (not equal at the two
  crossings of each short exterior loop) has logarithmically divergent rate
  energy.

Run from the repository root::

    python -m experiments.gap.axisymmetric_switch
"""

import json
from pathlib import Path

import numpy as np

MU0 = 4e-7 * np.pi
R_I = 6500e3
R_M = 9567.15e3
PHI0 = 1.0e3  # V, switch amplitude

# dPhi/dtheta for three drives (northern hemisphere, colatitude theta).
DRIVES = {
    # Gaussian cap centred at 30 deg colatitude: zero near the grazing circle.
    "cap": lambda t: PHI0 * np.exp(-(((t - np.radians(30)) / np.radians(8)) ** 2))
    * (-2.0 * (t - np.radians(30)) / np.radians(8) ** 2),
    # Phi = PHI0 cos^2(theta): compatible, nonzero second derivative at grazing.
    "cos2": lambda t: -2.0 * PHI0 * np.cos(t) * np.sin(t),
    # Phi = PHI0 cos(theta): incompatible (nonzero first derivative at grazing).
    "cos1": lambda t: -PHI0 * np.sin(t),
}


def shell_terms(theta, dphi):
    """e_M and the shell integral int ds / (rho |grad q|) for crossing colatitude theta."""
    e_m = dphi(theta) * np.sin(theta) ** 3 / (2.0 * R_M * np.cos(theta))
    cos_foot = np.sqrt(1.0 - (R_I / R_M) * np.sin(theta) ** 2)
    return e_m, cos_foot - np.cos(theta)


def energy_line_integral(dphi, cutoff=0.0, n=400001):
    """Rate energy (J/s^2) from the one-dimensional integral over crossing colatitude.

    The grid is graded geometrically towards the grazing circle (theta = pi/2),
    stopping ``cutoff`` radians short of it.
    """
    delta = np.geomspace(max(cutoff, 1e-12), np.pi / 2 - 1e-6, n)[::-1]
    theta = np.pi / 2 - delta  # increasing colatitude
    e_m, shell = shell_terms(theta, dphi)
    integrand = dphi(theta) ** 2 * np.sin(theta) ** 3 / (np.cos(theta) * shell)
    return np.pi / (2.0 * MU0 * R_M) * np.trapezoid(integrand, theta)


def energy_volume(dphi, n_r=1200, n_theta=4000, cutoff=0.0):
    """Rate energy from volume quadrature of the rate field on an (r, theta) grid."""
    r = np.linspace(R_I, R_M, n_r)
    theta = np.linspace(1e-4, np.pi / 2 - max(cutoff, 1e-9), n_theta)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    q = rr / np.sin(tt) ** 2
    upper = q > R_M
    theta_cross = np.arcsin(np.sqrt(np.clip(R_M / q, 0.0, 1.0)))
    e_m, shell = shell_terms(theta_cross, dphi)
    rho = rr * np.sin(tt)
    rate = np.where(upper, e_m / (rho * np.where(upper, shell, 1.0)), 0.0)
    density = rate**2 * 2.0 * np.pi * rr**2 * np.sin(tt) / (2.0 * MU0)
    return np.trapezoid(np.trapezoid(density, theta, axis=1), r)


def separatrix_sheet_rate(dphi, eps=1e-7):
    """Rate of total current in the northern separatrix sheet (A/s)."""
    e_m, shell = shell_terms(np.pi / 2 - eps, dphi)
    return 2.0 * np.pi * e_m / (MU0 * shell)


def main():
    out = {"phi0_V": PHI0, "drives": {}}
    for name, dphi in DRIVES.items():
        row = {}
        if name == "cos1":
            row["sheet_current_rate_A_per_s"] = None  # e_M diverges at grazing
            cutoffs = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
            row["line_energy_vs_cutoff"] = {
                f"{c:g}": float(energy_line_integral(dphi, cutoff=c)) for c in cutoffs
            }
            # Expected growth per decade of cutoff, from the integrand near grazing.
            row["predicted_growth_per_decade"] = float(
                np.pi * dphi(np.pi / 2) ** 2 * np.log(10.0)
                / (2.0 * MU0 * R_M * np.sqrt(1.0 - R_I / R_M))
            )
        else:
            row["sheet_current_rate_A_per_s"] = float(separatrix_sheet_rate(dphi))
            line = energy_line_integral(dphi)
            vol = energy_volume(dphi)
            row["line_energy_J_per_s2"] = float(line)
            row["volume_energy_J_per_s2"] = float(vol)
            row["relative_difference"] = float(abs(vol - line) / line)
        out["drives"][name] = row
    path = Path("experiments/gap/results/axisymmetric_switch_2026-12-04.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
