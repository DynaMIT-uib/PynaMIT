"""Common-current dipole operators for the Dong history.

All geometric quantities live in the frozen magnetic frame. Compare
the ideal gap and a resistive gap on the same underlying current
space. Only the latter requires finite volume-current work.
"""

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.ndimage import map_coordinates

from experiments.gap_native import operators as O
from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import gap_inductance, gap_radial_rule
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    electric_field_from_weighted_winds,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.prepared_forcing import IONOSPHERE_RADIUS_M as RI

# Fixed area-mean first-cell density for this run and its Boris limit.
DENSITY = 6.1103702e-18
BORIS_SPEED = 1e6


def magnetic_forms(radius, moment, degree, order, cap, closed, load_degree, rows, columns):
    """Assemble magnetic work, the common load and both trial spaces."""
    field = MainField(kind="dipole", epoch=2011.81, B0=abs(moment) / EARTH_RADIUS_M**3)
    basis = SHBasis(degree, order)
    items = gap_current_items(order, closed, cap)
    top = gap_upper_boundary(field, items, RI, radius, cap_count=rows, longitude_count=columns)
    load = gap_alfven_load(
        top, DENSITY, boris_speed=BORIS_SPEED, load_degree=load_degree, sheet_basis=basis
    )
    magnetic = gap_inductance(
        field,
        items,
        RI,
        radius,
        basis,
        equivalent_degree=degree,
        cap_count=rows,
        closed_count=rows,
        longitude_count=4 * order + 2,
        upper_moments=load["sheet_moments"],
        radial_rule=gap_radial_rule(RI, radius, degree, nodes_per_piece=10),
    )
    count = basis.n.size
    ideal, _, _ = O.circuit_basis(field, items, RI, radius, count)
    # Eliminate the homogeneous trace constraints first. The flux
    # and sheet coefficients have very different physical units.
    net = top["jr"] @ top["area"] + top["sheet_current"] @ top["sheet_weight"]
    finite, _, _ = O.circuit_basis(field, items, RI, radius, count, regular=True, net_current=net)
    for trial in (ideal, finite):
        error = np.linalg.norm(net @ trial[: len(items)]) / np.linalg.norm(net)
        if error > 1e-10:
            raise ArithmeticError("The trial currents do not close.")
    return items, basis, top, load, magnetic, ideal, finite


def parallel_work(currents, finite, moment, radius):
    """Integrate |gamma|² |delta Psi| dPhi per ohm metre.

    Compute gamma = jr / Br on each inner crossing. Cap legs end
    at R_M. Each closed half ends at its own dipole apex. Integrate
    only after enforcing the sheet and cap trace constraints.
    """
    x = np.abs(np.cos(np.deg2rad(currents["grid"].theta)))
    z = np.sqrt(np.maximum(0, 1 - radius / RI * (1 - x * x)))
    drop = abs(moment) * (x / RI**2 - z / radius**2)
    br = currents["field"][0]
    fac = currents["jr"]
    gamma = fac.T @ finite[: len(fac)]
    gamma /= br[:, None]
    weight = currents["area"] * np.abs(br) * drop
    return gamma.T @ (weight[:, None] * gamma)


def rim_maps(items, radius, moment):
    """Map raw FAC coefficients to jump and one-leg voltage rms.

    Use a Fourier coefficient per hemisphere. The radial current
    at the footprint is positive outward, whereas both voltage
    integrals are oriented along the background field. For the
    finite trial space evaluate the regular cap limit from P'_k.
    """
    phases = sorted({item[2:] for item in items})
    jump = np.zeros((2, len(phases), len(items)))
    voltage = np.zeros_like(jump)
    singular = np.zeros_like(jump)
    x = np.sqrt(1 - RI / radius)
    for i, (kind, k, m, parity) in enumerate(items):
        phase = phases.index((m, parity))
        rms = 1 / np.sqrt(2) if m else 1
        for leg, side in enumerate(("north", "south")):
            if kind == f"sheet_{side}":
                jump[leg, phase, i] = rms * MU0 * 1e9 / (RI * np.sqrt(RI / radius))
            if kind == side:
                residue = rms * (-1) ** k * np.sqrt(2 * k + 1)
                singular[leg, phase, i] = residue
                voltage[leg, phase, i] = -residue * k * (k + 1)
            if kind == "closed":
                voltage[leg, phase, i] = -rms
    voltage *= abs(moment) * x / RI**2
    return jump, voltage, singular


def geographic_sampling(grid, rotation, lat, lon):
    """Return cell indices and local rotation from GEO to fixed MAG."""
    theta, phi = np.deg2rad([grid.theta, grid.phi])
    s, c = np.sin(theta), np.cos(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    p = rotation @ np.stack([s * cp, s * sp, c])
    east = rotation @ np.stack([-sp, cp, np.zeros_like(sp)])
    az = np.arctan2(p[1], p[0])
    geo_east = np.stack([-np.sin(az), np.cos(az), np.zeros_like(az)])
    geo_south = np.cross(geo_east.T, p.T).T
    ca = np.sum(east * geo_east, axis=0)
    sa = np.sum(east * geo_south, axis=0)
    i = (np.rad2deg(np.arcsin(p[2])) - lat[0]) / (lat[1] - lat[0])
    j = (np.rad2deg(az) - lon[0]) / (lon[1] - lon[0])
    return (np.clip(i, 0, len(lat) - 1), j), ca, sa


def ionospheric_law(snapshot, sampling, B, *, full_wind=False):
    """Evaluate the tangential resistance and wind field in MAG."""
    indices, ca, sa = sampling
    fields = {
        k: map_coordinates(snapshot[k], indices, order=1, mode="grid-wrap", output=float)
        for k in ("SP", "SH", "u_p_theta", "u_p_phi", "u_h_theta", "u_h_phi")
    }
    for label in ("p", "h"):
        t, p = f"u_{label}_theta", f"u_{label}_phi"
        south, east = fields[t], fields[p]
        fields[t], fields[p] = ca * south - sa * east, sa * south + ca * east
    sp, sh = fields.pop("SP"), fields.pop("SH")
    ep, eh = conductance_to_resistance(sp, sh)
    b = B / np.linalg.norm(B, axis=0)
    wind = electric_field_from_weighted_winds(
        SigmaP=sp, SigmaH=sh, magnetic_field=B, magnetic_unit_vector=b, etaP=ep, etaH=eh, **fields
    )
    if full_wind:
        return sp, sh, np.asarray(wind)
    R = np.asarray(perpendicular_resistance_tensor(ep, eh, b))[1:, 1:]
    return R, np.asarray(wind)[1:], ep


def lower_work(snapshot, sampling, currents):
    """Return D_ion, the wind source and local Pedersen resistance."""
    R, wind, ep = ionospheric_law(snapshot, sampling, currents["field"])
    area = currents["area"]
    K = currents["current"]
    D = np.zeros((K.shape[1], K.shape[1]))
    source = np.zeros(K.shape[1])
    weighted = np.empty_like(K[0])
    for component in (0, 1):
        # Rows are test currents. Keep the Hall sign in the trial slot.
        np.einsum("bp,bip->ip", R[component] * area, K, out=weighted)
        D += K[component] @ weighted.T
        source -= K[component] @ (wind[component] * area)
    return D, source, ep


def regional_heating(currents, ep, state):
    """Return effective sheet losses in GW for a real snapshot."""
    kt, kp = state @ currents["current"]
    f = currents["field"]
    b = f / np.linalg.norm(f, axis=0)
    perpendicular = b[0] ** 2 * (kt**2 + kp**2) + (b[2] * kt - b[1] * kp) ** 2
    heat = ep * perpendicular * currents["area"] * 1e-9
    belt = currents["closed"]
    return np.array([heat[belt].sum(), heat[~belt].sum()])
