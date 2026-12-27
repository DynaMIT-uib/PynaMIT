"""Frozen mass profiles for testing Alfvén propagation down to RI.

Use dimensionless geocentric radius and apex radius L in Earth
radii. The artificial coupling sphere is absent. These controls
are for a collisionless shear reduction above an ionospheric sheet.
They cannot predict event-specific composition, collisions or loss.
"""

import numpy as np
from scipy.constants import atomic_mass

from experiments.gap_native.boris_density import AMU_CM3
from experiments.gap_native.boris_density import mass_density as image_density

RE_M = 6371.2e3
JOIN_RE = 1.32
# Reference mass of the open-line light ions at 6000 km altitude.
OPEN_REFERENCE_RE = 1 + 6000e3 / RE_M


def _oxygen(radius_re, case):
    """Evaluate the O+ Chapman layer, kg/m³.

    Adopt the earlier transmission_line day and night scenarios.
    The exponential topside scale height tends to 140 km.
    """
    if case == "day":
        peak, height = 1e12, 300e3
    elif case == "night":
        peak, height = 2e11, 350e3
    else:
        raise ValueError("Choose a 'day' or 'night' F layer.")
    z = ((radius_re - 1) * RE_M - height) / 70e3
    return 16 * atomic_mass * peak * np.exp(0.5 * (1 - z - np.exp(-z)))


def mass_density(L, radius_re, *, case="day", ion_mass_amu=1.0, short=False):
    """Return a filled closed-tube mass density in kg/m³.

    Join the Chapman oxygen and a light r^-3 background to the
    IMAGE mass at 1.32 RE. ion_mass_amu applies to the empirical
    profile, not the oxygen. With short=True, use the 1.6 RE
    reference profile for shorter tubes as an explicit control.
    """
    L, r = np.broadcast_arrays(np.asarray(L, float), np.asarray(radius_re, float))
    if not np.all((r >= 1.015) & (r <= L * (1 + 1e-12))):
        raise ValueError("Use 1.015 <= radius_re <= L.")
    label = np.maximum(L, 1.6) if short else L
    high = image_density(label, np.maximum(r, JOIN_RE), ion_mass_amu=ion_mass_amu)
    # Supply the remainder at the fixed join with a light species.
    background = high - _oxygen(JOIN_RE, case)
    if np.any((r < JOIN_RE) & (background <= 0)):
        raise ValueError("Oxygen exceeds the chosen total mass at 1.32 RE.")
    low = _oxygen(r, case) + background * (JOIN_RE / r) ** 3
    return np.where(r < JOIN_RE, low, high)


def open_density(radius_re, *, case="day", base_kg_m3=10 * AMU_CM3):
    """Return a separate open-line control in kg/m³ up to 3 RE.

    Keep the same oxygen scenarios. Use a light background falling
    as r^-3, with mass base_kg_m3 at 6000 km altitude. The default
    corresponds to 10 protons/cm³ to unit atomic mass precision.
    """
    r = np.asarray(radius_re, float)
    if not np.all((r >= 1.015) & (r <= 3.0)):
        raise ValueError("Use 1.015 <= radius_re <= 3 on open tubes.")
    mass = np.asarray(base_kg_m3, float)
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Supply positive light-ion mass in kg/m³.")
    return _oxygen(r, case) + mass * (OPEN_REFERENCE_RE / r) ** 3


def tie_snapshot(path=None, index=0, *, residual_amu=30.0):
    """Read one geographic TIE-GCM mass control from Dong.

    Return an interpolator of kg/m³ on geographic colatitude and
    longitude (degrees), geometric height (m). The residual charge
    after O+ is assigned residual_amu per electron. NO+ is the
    default molecular proxy. Use 16 for an oxygen-only sensitivity.
    """
    from pathlib import Path

    import h5py
    from scipy.interpolate import RegularGridInterpolator

    if path is None:
        path = (
            Path.home() / "Gamera_Dong/11OcA_sech_tie_2011-10-24T18-00-10_2011-10-24T19-00-00.nc"
        )
    if not np.isfinite(residual_amu) or residual_amu <= 0:
        raise ValueError("Specify a positive mass for the residual charge.")
    with h5py.File(path, "r") as f:
        for key, unit in (
            ("lat", b"degrees_north"),
            ("lon", b"degrees_east"),
            ("ZG", b"cm"),
            ("OP", b"cm-3"),
            ("NE", b"cm-3"),
        ):
            if f[key].attrs.get("units") != unit:
                raise ValueError(f"Expected {unit!r} for {key}.")
        if not 0 <= index < len(f["ZG"]):
            raise IndexError("Select a TIE-GCM output in the saved history.")
        interfaces = f["ilev"][:]
        if not np.allclose(f["lev"][:-1], (interfaces[:-1] + interfaces[1:]) / 2):
            raise ValueError("Require centered log-pressure levels.")
        z, ne = (np.asarray(f[k][index], float) for k in ("ZG", "NE"))
        op = np.asarray(f["OP"][index, :-1], float)
        theta = 90 - f["lat"][:].astype(float)[::-1]
        phi = f["lon"][:].astype(float)
    if not (
        np.all((z > 0) & (z < 1e8))
        and np.all(np.diff(z, axis=0) > 0)
        and np.all((ne > 0) & (ne < 1e15))
        and np.all((op >= 0) & (op < 1e15))
        and np.all(np.diff(theta) > 0)
        and np.all(np.diff(phi) > 0)
        and np.isclose(phi[-1] + phi[1] - phi[0], phi[0] + 360)
    ):
        raise ValueError("Use a complete, ordered TIE-GCM snapshot with no missing values.")

    # NE and ZG are on interfaces. OP is at centers with a final
    # padding plane. Staggering can yield slightly more O+ than ne.
    h = 0.005 * (z[1:] + z[:-1])
    electrons = 0.5 * (ne[1:] + ne[:-1])
    oxygen = np.minimum(op, electrons)
    rho = AMU_CM3 * (16 * oxygen + residual_amu * (electrons - oxygen))
    # Remap once to physical height, then sample all rays together.
    heights = np.arange(100e3, 500e3 + 1, 5e3)
    if np.any(h[0] > heights[0]) or np.any(h[-1] < heights[-1]):
        raise ValueError("All model columns must cover 100–500 km.")
    profiles = np.array(
        [
            np.interp(heights, altitude, mass)
            for altitude, mass in zip(
                h.reshape(len(h), -1).T, rho.reshape(len(h), -1).T, strict=True
            )
        ]
    )
    profiles = profiles.reshape(len(theta), len(phi), -1)[::-1]
    # A pole is one physical point. Use the adjacent ring mean.
    polar = profiles[[0, -1]].mean(axis=1, keepdims=True)
    pole = np.broadcast_to(polar, (2, len(phi), len(heights)))
    profiles = np.concatenate((pole[:1], profiles, pole[1:]))
    return RegularGridInterpolator(
        (np.r_[0.0, theta, 180.0], np.r_[phi, phi[0] + 360], heights),
        np.concatenate((profiles, profiles[:, :1]), axis=1),
    )


def tie_density(
    snapshot, theta, phi, radius_re, *, L=None, short=False, ion_mass_amu=1.0, scale_m=140e3
):
    """Extend TIE-GCM columns into a fixed upper model.

    Supply geographic colatitude theta and longitude phi in degrees
    at each node or one pair per ray, with radii shaped (ray, node)
    in Earth radii. Local coordinates preserve continuity at the
    apex of lines that close inside the TIE region. L=None selects the
    open control. For closed lines supply apex radii in Earth radii.
    Bridge above 500 km with an oxygen excess decaying over scale_m.
    """
    r = np.asarray(radius_re, float)
    theta, phi = (np.asarray(x, float) for x in (theta, phi))
    if theta.ndim == 1:
        theta = theta[:, None]
    if phi.ndim == 1:
        phi = phi[:, None]
    if (
        r.ndim != 2
        or theta.shape not in (r.shape, (len(r), 1))
        or phi.shape != theta.shape
        or not np.all((theta >= 0) & (theta <= 180) & np.isfinite(phi))
        or not np.isfinite(scale_m)
        or scale_m <= 0
    ):
        raise ValueError(
            "Use geographic positions per ray or node and a positive scale in metres."
        )
    h = (r - 1) * RE_M
    if not np.all(h >= 100e3 - 1e-6):
        raise ValueError("TIE-GCM controls start at 100 km.")
    start = snapshot.grid[1][0]
    phi = (phi - start) % 360 + start
    low = snapshot((theta, phi, np.clip(h, 100e3, 500e3)))
    w = np.exp(-np.maximum(h - 500e3, 0) / scale_m)
    if L is None:
        if np.any(r > 3):
            raise ValueError("Use radius_re <= 3 on open tubes.")
        background = 10 * AMU_CM3 * (OPEN_REFERENCE_RE / r) ** 3
    else:
        L = np.asarray(L, float).reshape(-1, 1)
        if len(L) not in (1, len(r)) or not np.all(r <= L * (1 + 1e-12)):
            raise ValueError("Supply one L >= radius_re per closed ray.")
        high = image_density(
            np.maximum(L, 1.6) if short else L, np.maximum(r, JOIN_RE), ion_mass_amu=ion_mass_amu
        )
        background = high * np.maximum(1, JOIN_RE / r) ** 3
        # Force a continuous match with IMAGE at the fixed join.
        remaining = np.maximum((JOIN_RE - r) * RE_M, 0)
        w *= np.minimum(
            1, np.expm1(-remaining / scale_m) / np.expm1(-((JOIN_RE - 1) * RE_M - 500e3) / scale_m)
        )
    return w * low + (1 - w) * background
