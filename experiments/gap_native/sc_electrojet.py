"""Sub-shell Cowling correction from a frozen TIE-GCM profile."""

from datetime import datetime

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from experiments.gap_native.global_fields import RE, RI
from experiments.gap_native.short_arcs import excess_conductance
from pynamit.workflows.mage.tiegcm import (
    TIEGCM_DYNAMO_REFERENCE_HEIGHT_M,
    TIEGCM_HALL_LOWER_SCALE_M,
    TIEGCM_PEDERSEN_LOWER_SCALE_M,
    _lower_dynamo_layer_count,
)


def short_fraction(apex_radii, radius=RI):
    """Estimate the layer fraction below the apex cutoff linearly."""
    r = np.asarray(apex_radii)
    if (
        r.ndim < 1
        or r.shape[-1] < 2
        or not np.isrealobj(r)
        or not np.isfinite(r).all()
        or np.any(r <= 0)
        or not np.isscalar(radius)
        or not np.isrealobj(radius)
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Supply positive finite apex radii at all layer interfaces.")
    r = r.astype(float, copy=False)
    lo = np.minimum(r[..., :-1], r[..., 1:])
    span = np.abs(np.diff(r, axis=-1))
    return np.clip(
        np.divide(radius - lo, span, out=(lo < radius).astype(float), where=span > 0), 0, 1
    )


def arc_correction(altitude, apex, p, h, fraction):
    """Correction to independent layer polarization, in S.

    A short field line has z=a−b x² to leading order. Integrate the
    piecewise-constant conductivities with dx proportional to
    dz/sqrt(a−z). The curvature cancels in the ratio. Use the apex
    of the midpoint of each active portion for the outer integral.
    The final P,H entry collects layers above the resolved stack.
    """
    dz = np.diff(altitude, axis=-1)
    if np.any(dz <= 0) or not np.all(np.isfinite(dz)):
        raise ValueError("Use increasing finite interface heights.")
    f = fraction[..., :-1]
    mid = np.minimum(apex[..., :-1], apex[..., 1:]) + 0.5 * f * np.abs(np.diff(apex, axis=-1))
    lengths = -np.diff(
        np.sqrt(np.maximum(mid[..., :, None] - RE - altitude[..., None, :], 0)), axis=-1
    )
    weights = lengths / dz[..., None, :]
    p, h = p[..., :-1], h[..., :-1]

    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)

    def integrate(x):
        return np.einsum("...ij,...j->...i", weights, x)

    return (f * h * (ratio(integrate(h), integrate(p)) - ratio(h, p))).sum(-1)


def zonal_response(path, index=149, *, average=True):
    """Additional S at geographic (colatitude, longitude) in degrees.

    Use the same geometric layers and 90 km continuation as the MAGE
    preparation. Interpolate P and H already integrated in each layer.
    Average polarization along a parabolic arc in a frozen column.
    Set average=False for the independent layer control.
    The background floor carries no additional resolved polarization.
    """
    import h5py
    from apexpy import Apex

    with h5py.File(path) as f:
        lat, lon = f["lat"][:], f["lon"][:]
        z, zg = (f[key][index].astype(float) * 0.01 for key in ("Z", "ZG"))
        p, h = (f[key][index, :-1].astype(float) for key in ("SIGMA_PED", "SIGMA_HAL"))
        count = _lower_dynamo_layer_count(f["ilev"][:])
    bottom = TIEGCM_DYNAMO_REFERENCE_HEIGHT_M
    low = np.linspace(bottom, zg[0], count + 1)
    dz = np.diff(low, axis=0)
    dz_upper = np.diff(zg, axis=0)
    if not (np.all(dz > 0) and np.all(dz_upper > 0)):
        raise ValueError("TIE-GCM layer heights must increase.")
    offset = (
        (np.arange(count)[:, None, None] + 0.5) / count * (z[0] - bottom)
        + bottom
        - 0.5 * (z[0] + z[1])
    )

    def layers(x, scale):
        return np.concatenate((x[0] * np.exp(offset / scale) * dz, x * dz_upper))

    # Only layers reaching below RI can contribute. Keep the long
    # column as one P,H pair to avoid storing upper profiles.
    below = int(np.count_nonzero(zg.min(axis=(1, 2)) < RI - RE))
    heights = np.concatenate((low[:-1], zg[: below + 1]))
    n = len(heights) - 1

    def partial(x, scale):
        v = layers(x, scale)
        return np.concatenate((v[:n], v[n:].sum(axis=0, keepdims=True)))

    data = np.stack(
        (
            heights,
            partial(p, TIEGCM_PEDERSEN_LOWER_SCALE_M),
            partial(h, TIEGCM_HALL_LOWER_SCALE_M),
        ),
        axis=-1,
    ).transpose(1, 2, 0, 3)
    interp = RegularGridInterpolator(
        (lat, np.r_[lon, lon[0] + 360]), np.concatenate((data, data[:, :1]), axis=1)
    )
    field = Apex(datetime(2011, 10, 24, 18, 30), refh=0)

    def evaluate(theta, phi):
        x = np.clip(90 - theta, lat[0], lat[-1])
        y = (phi - lon[0]) % 360 + lon[0]
        table = interp((x, y))
        altitude = table[..., 0]
        qd, _ = field.geo2qd(x[:, None], y[:, None], altitude * 1.0e-3)
        apex = (RE + altitude) / np.cos(np.radians(qd.astype(float))) ** 2
        fraction = np.zeros_like(altitude)
        fraction[:, :-1] = short_fraction(apex)
        p, h = table[..., 1], table[..., 2]
        d = excess_conductance(p, h, fraction)
        if average:
            d += arc_correction(altitude, apex, p, h, fraction)
        return d

    return evaluate
