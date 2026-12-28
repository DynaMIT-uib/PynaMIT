"""Sample archived TIE-GCM at PFISR gates on 24 October 2011.

Run with the MAGE and IPY17 experiment 20111024.004 directories.
See SC_ATTRIBUTION.md for products, scope and acknowledgements.
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import atomic_mass, e, electron_mass
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator, interp1d

START = np.datetime64("2011-10-24T18:00:00").astype("i8")
BASE = "20111024.004_"


def conductivity(ne, field, mass, fit, scale=1.0):
    """Return Pedersen and Hall in S/m using PFISR fit assumptions.

    Singly charged ions first, electron last. Collision frequencies
    and species fractions are model inputs to the radar fit.
    """
    masses = np.r_[atomic_mass * mass, electron_mass]
    ratio = fit[..., 2] * masses / (e * field[..., None])
    ratio[..., :-1] *= scale
    current = fit[..., 0] * (e * ne / field)[..., None] / (1 + ratio**2)
    pedersen = (current * ratio).sum(axis=-1)
    hall = current[..., -1] - current[..., :-1].sum(axis=-1)
    return np.stack([pedersen, hall], axis=-1)


def _average(t, values, window, delay):
    a, b = window - START - delay
    knots = np.r_[a, t[(a < t) & (t < b)], b]
    return trapezoid(interp1d(t, values, axis=0)(knots), knots, axis=0) / (b - a)


def _sample(tie, geo, keep, variables):
    """Interpolate at gate coordinates and geometric heights in m."""
    lat, lon, h = (geo[key][...][keep] for key in ("Latitude", "Longitude", "Altitude"))
    # Read just the time and space enclosing these Alaskan beams.
    time, y, x = slice(130, 241), slice(115, 135), slice(11, 45)
    clock = tie["mtime"][time]
    np.testing.assert_array_equal(clock[:, 0], 297)
    np.testing.assert_array_equal(clock[:, 1], 18)
    t = clock[:, 2:] @ [60, 1]
    np.testing.assert_array_equal(t, np.arange(1310, 2411, 10))

    def profiles(name, units):
        if tie[name].attrs["units"] != units:
            raise ValueError(f"Unexpected units for {name}")
        values = tie[name][time, :, y, x].transpose(2, 3, 0, 1)
        grid = (tie["lat"][y], tie["lon"][x])
        return RegularGridInterpolator(grid, values)((lat, lon)).transpose(1, 0, 2)

    z = profiles("ZG", b"cm") / 100
    result = []
    for name, units in variables:
        a = profiles(name, units)
        # Conductivities are layer centered. NE and ExB use interfaces.
        if units == b"S/m":
            v, height = a[..., :-1], (z[..., 1:] + z[..., :-1]) / 2
        else:
            v, height = a, z
        if np.any((h < height[..., 0]) | (h > height[..., -1])):
            raise ValueError("Gate outside model heights.")
        i = (height <= h[..., None]).sum(axis=-1).clip(1, height.shape[-1] - 1)
        k, j = np.indices(i.shape)
        lo, hi = height[k, j, i - 1], height[k, j, i]
        f = (h - lo) / (hi - lo)
        result.append((1 - f) * v[k, j, i - 1] + f * v[k, j, i])
    return t, np.stack(result, axis=-1)


def _columns(h, keep, sigma):
    # Integrate each beam in height, interpolating to common endpoints.
    def integrate(z, a):
        knots = np.r_[102e3, z[(z > 102e3) & (z < 145e3)], 145e3]
        return trapezoid(interp1d(z, a, axis=0)(knots), knots, axis=0)

    beams = np.nonzero(keep)[0]
    return np.stack([integrate(h[j, mask], sigma[beams == j]) for j, mask in enumerate(keep)])


def layers(tie, radar, delays):
    """Compare four beam profiles and partial column estimates."""
    geo, data = radar["Geomag"], radar["FittedParams"]
    h = geo["Altitude"][:]
    keep = (h >= 99e3) & (h <= 147e3)
    t, values = _sample(
        tie, geo, keep, [("NE", b"cm-3"), ("SIGMA_PED", b"S/m"), ("SIGMA_HAL", b"S/m")]
    )
    for i in (61, 62, 63):
        np.testing.assert_array_equal(data["FitInfo/fitcode"][i][keep], 1)
        ne, fit = data["Ne"][i][keep], data["Fits"][i][keep]
        np.testing.assert_allclose(fit[..., :-1, 0].sum(axis=-1), 1)
        field = geo["Babs"][:][keep]
        cols = []
        for scale in (1, 0.5, 2):
            sigma = conductivity(ne, field, data["IonMass"][:], fit, scale)
            cols.append(_columns(h, keep, sigma))
        for delay in delays:
            sample = _average(t, values, radar["Time/UnixTime"][i], delay)
            ratio = ne / (sample[:, 0] * 1e6)
            layer = (h[keep] >= 100e3) & (h[keep] <= 120e3)
            model = _columns(h, keep, sample[:, 1:])
            adjusted = _columns(h, keep, (sample[:, 1:] * ratio[:, None]))
            yield i, delay, ratio[layer], model, adjusted, np.stack(cols)


def drifts(tie, lp, vectors, delays):
    """Match the 66–66.5 degree bin with full model height coverage."""
    geo, data = lp["Geomag"], lp["FittedParams"]
    p, v = vectors["ProcessingParams"], vectors["VectorVels"]
    j = 2
    low, high = v["MagneticLatitude"][j]
    np.testing.assert_array_equal([low, high], [66, 66.5])
    h, lat = geo["Altitude"][:], geo["MagneticLatitude"][:]
    keep = (h >= p["MinAlt"][()]) & (h <= p["MaxAlt"][()]) & (lat >= low) & (lat < high)
    t, velocity = _sample(tie, geo, keep, [(a + "_ExB", b"cm/s") for a in ("UI", "VI", "WI")])

    def rows(names):
        return np.stack([geo[name][...][keep] for name in names], axis=-1)

    predicted = (velocity * rows(("ke", "kn", "kz"))).sum(axis=-1) * 0.01
    for i in (61, 62, 63):
        window = lp["Time/UnixTime"][i]
        np.testing.assert_array_equal(vectors["Time/UnixTime"][i], window)
        los = data["Fits"][i, ..., 0, 3][keep]
        err = data["Errors"][i, ..., 0, 3][keep]
        bias, frac, vmax, dmax = p["ErrorElim"][:]
        good = (
            (data["Ne"][i][keep] > p["MinimumElectronDensity"][()])
            & (err < dmax)
            & (err < frac * (abs(los) + bias))
            & (abs(los) < vmax)
        )
        k = rows(("kpn", "kpe", "kpar"))[good]
        w = 1 / err[good] ** 2
        cov = np.linalg.inv((k.T * w) @ k + np.diag(1 / p["Covar"][:]))
        inv = (cov @ k.T) * w
        obs, sd = inv @ los[good], np.sqrt(np.diag(cov))
        np.testing.assert_equal(good.sum(), v["Nmeas"][i, j])
        np.testing.assert_allclose(sd, v["errVest"][i, j], atol=1e-6, rtol=0)
        np.testing.assert_allclose(obs, v["Vest"][i, j], atol=1e-6, rtol=0)
        for delay in delays:
            yield i, delay, obs, sd, inv @ _average(t, predicted[:, good], window, delay)


if __name__ == "__main__":
    archive, root = map(Path, sys.argv[1:])
    delays = (45, 30, 50)
    with (
        h5py.File(next(archive.glob("11OcA_sech_tie*nc"))) as tie,
        h5py.File(root / (BASE + "ac_5min-cal.h5")) as ac,
        h5py.File(root / (BASE + "lp_5min-cal.h5")) as lp,
        h5py.File(root / (BASE + "lp_5min-cal-vvelsLat-300sec.h5")) as vectors,
    ):
        for i, lag, obs, sd, model in drifts(tie, lp, vectors, delays):
            print("NE drift, m/s", i, lag, obs[:2].round(1), sd[:2].round(1), model[:2].round(1))
        for i, lag, ratio, model, adjusted, cols in layers(tie, ac, delays):
            print(
                "Ne ratio, mean P/H (S), density replacement, fit and ion-rate controls",
                i,
                lag,
                np.median(ratio).round(3),
                model.mean(0).round(3),
                adjusted.mean(0).round(3),
                cols.mean(1).round(3).tolist(),
            )
