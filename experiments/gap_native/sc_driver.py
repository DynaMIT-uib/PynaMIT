"""Audit the pressure in the 2011-10-24 Dong solar wind file."""

import numpy as np
from scipy.constants import Boltzmann, electron_volt, mu_0, proton_mass


def jump_check(density, velocity, magnetic, thermal):
    """Return total pressure rise and its planar MHD ceiling in nPa.

    Give two scalar densities (protons per cm^3), two flow and field
    vectors (km/s and nT) and two scalar thermal pressures (nPa).
    Require a compression. The bound allows every front orientation.
    """
    n1, n2 = np.asarray(density, dtype=float)
    if not 0 < n1 < n2:
        raise ValueError("Require increasing positive density.")
    v = np.asarray(velocity, dtype=float)
    b = np.asarray(magnetic, dtype=float)
    if v.shape != (2, 3) or b.shape != (2, 3) or np.shape(thermal) != (2,):
        raise ValueError("Use paired states with three-component vectors.")
    rise = np.diff(thermal)[0] + 1e-9 * (b[1] @ b[1] - b[0] @ b[0]) / (2 * mu_0)
    dv = v[1] - v[0]
    ceiling = proton_mass * 1e21 * n1 * n2 / (n2 - n1) * (dv @ dv)
    return rise, ceiling


def wind_series(wind, moments):
    """Compare archived pressure with THEMIS B MOM scalar moments.

    Reproduce the identified one-minute input sampling on floored
    Unix seconds. The 480 s offset is internal to the wind file.
    """
    import h5py
    from cdflib import CDF

    with h5py.File(wind) as f:
        sec = f["T"][:] - 64800
        keep = (sec >= 0) & (sec <= 3600)
        sec = sec[keep]
        np.testing.assert_array_equal(sec, np.arange(0, 3601, 60))
        n = f["D"][:][keep]
        temp = f["Temp"][:][keep]
        v = np.column_stack([f["V" + a][:][keep] for a in "xyz"]) * 1e-3
        b = np.column_stack([f["B" + a][:][keep] for a in "xyz"])
        b[:, 0] = f["Bx0"][()] + f["ByC"][()] * b[:, 1] + f["BzC"][()] * b[:, 2]
    file = CDF(moments)
    epoch = np.datetime64("2011-10-24T18:00:00").astype("int64")

    def sample(species, key):
        prefix = "thb_" + species + "_"
        t = np.floor(file.varget(prefix + "time") - epoch)
        take = (t >= sec[0] - 490) & (t <= sec[-1] - 470)
        t = t[take]
        values = file.varget(prefix + key)[take]
        if (
            not t.size
            or t[0] > sec[0] - 480
            or t[-1] < sec[-1] - 480
            or not np.all(np.diff(t) > 0)
        ):
            raise ValueError("Check moment coverage and cadence.")
        return (
            np.interp(sec - 480, t, values)
            if values.ndim == 1
            else np.column_stack([np.interp(sec - 480, t, x) for x in values.T])
        )

    for species in ("peim", "peem"):
        if np.any(sample(species, "data_quality") != 0):
            raise ValueError("Flagged THEMIS moments.")
    ti = sample("peim", "t3_mag")
    te = sample("peem", "t3_mag")
    np.testing.assert_allclose(n, sample("peim", "density"), rtol=1e-12)
    trace_error = np.max(abs(temp - 11600 * ti.sum(axis=1)))
    pressure = dict(
        archive=n * temp * Boltzmann * 1e15,
        moments=(sample("peim", "ptot") + sample("peem", "ptot")) * electron_volt * 1e15,
        neutral=n * (ti.mean(axis=1) + te.mean(axis=1)) * electron_volt * 1e15,
    )
    return sec, n, v, b, pressure, trace_error


def audit(wind, moments):
    """Compare pressure jumps at the two knots bracketing the shock."""
    sec, n, v, b, pressure, trace_error = wind_series(wind, moments)
    pair = np.isin(sec, [1800, 1860])
    results = {}
    for name, p in pressure.items():
        rise, ceiling = jump_check(n[pair], v[pair], b[pair], p[pair])
        results[name] = dict(thermal_nPa=p[pair], total_rise_nPa=rise, ceiling_nPa=ceiling)
    return trace_error, results
