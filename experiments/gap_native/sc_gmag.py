"""Independent Alaska rapid records on 2011-10-24 from THEMIS GMAG L2.

Use the station table at
https://themis.igpp.ucla.edu/images/ASI/THEMIS_GMAG_Station_List_January_2015.pdf
and CDFs from https://spdf.gsfc.nasa.gov/pub/data/themis/thg/l2/mag/
under CODE/2011/thg_l2_mag_CODE_20111024_v01.cdf, lowercase CODE.
The CDF global description misplaces KAKO by ~1 degree longitude.
Stations without an elevation in the table use 0 m.

DED data are from the USGS Geomagnetism Program. KAKO and POKR are
from the University of Alaska, NASA contract NAS5-02099. KIAN and
INUV are THEMIS ground-based observatories. Read GMAG usage terms
before publishing. No geographic rotation of the local axes is needed.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

from experiments.gap_native import sc_amplitude as sc
from experiments.gap_native.sc_aurora import cap_spectra, pair_rows

EPOCH = np.datetime64("2011-10-24T18:00:00").astype("i8")
SITES = {
    "ded": (70.361, 211.210, 10.0),
    "kako": (70.135, 216.350, 0.0),
    "kian": (66.971, 199.562, 46.7),
    "inuv": (68.413, 226.230, 13.5),
    "pokr": (65.119, 212.567, 0.0),
}


def read_gmag(path, code):
    """Return UTC seconds after 18:00, and local HEZ values in nT."""
    import cdflib

    f = cdflib.CDF(path / f"thg_l2_mag_{code}_20111024_v01.cdf")
    var = f"thg_mag_{code}"
    t = f.varget(var + "_time") - EPOCH
    keep = (t >= 1500) & (t < 2100)
    t = t[keep]
    b = np.asarray(f.varget(var)[keep], dtype=float).T
    np.testing.assert_array_equal(f.varget(var + "_unit"), ["nT"] * 3)
    if (
        not len(t)
        or t[0] >= 1501
        or t[-1] < 2099
        or not np.all((np.diff(t) > 0) & (np.diff(t) <= 1.01))
    ):
        raise ValueError(f"Incomplete event at {code}")
    if not np.all(np.isfinite(b)) or np.max(np.abs(b)) > 100000:
        raise ValueError(f"Invalid data at {code}")
    return t, b


def magnitude(b):
    """Horizontal length independent of sensor azimuth."""
    return np.hypot(b[0], b[1])


def ground(run, coords, degree=48):
    """Add the BC layered Earth response to a predicted field."""
    regular, n = sc.ground_rows(coords, vertical=True, degree=degree)
    perfect, _ = sc.ground_rows(coords, sc.SPHERE, vertical=True, degree=degree)
    inward = (regular - perfect) / (sc.SPHERE / sc.RE) ** (2 * n + 1)
    t, image = sc.induced(run, sc.PROFILES["BC"], degree=degree)
    field = interp1d(run["times"], regular @ run["br"].T)(t) + inward @ image.T
    return t, field


def pulses(t, b, width=20):
    """Return times, speeds, spacing, ratio and angle in degrees."""
    v = sc.rates(t, b, sc.RAPID, width=width)[:2]
    speed = magnitude(v)
    peaks = find_peaks(speed, distance=15, prominence=0.4)[0]
    if len(peaks) < 2:
        return None
    i = peaks[0]
    j = peaks[np.argmax(speed[peaks])]
    if i == j:
        return None
    cosine = v[:, i] @ v[:, j] / (speed[i] * speed[j])
    return (
        sc.RAPID[i],
        sc.RAPID[j],
        speed[i],
        speed[j],
        sc.RAPID[j] - sc.RAPID[i],
        speed[j] / speed[i],
        np.rad2deg(np.arccos(np.clip(cosine, -1, 1))),
    )


def gain_floor(observed, other, pedersen, hall):
    """Bound fractional horizontal waveform error for constant gains.

    Each input is (components, times). Allow separate complex gains
    on the two sheet contributions. Keep the rest at unit gain with
    arbitrary azimuth and allow even a reversed sensor handedness.
    """

    def horizontal(v):
        return v[0] + 1j * v[1]

    design = np.column_stack([horizontal(pedersen), horizontal(hall)])

    def residual(z):
        return z - design @ np.linalg.lstsq(design, z, rcond=None)[0]

    y = horizontal(observed)
    r = residual(horizontal(other))

    def best(z):
        a = residual(z)
        return np.linalg.norm(a - np.exp(1j * np.angle(np.vdot(r, a))) * r)

    if not np.linalg.norm(y):
        raise ValueError("The reference signal must be nonzero.")
    return min(best(y), best(y.conj())) / np.linalg.norm(y)


def gain_scan(archive, measured, t, native, degree=160):
    """Fit DED and KAKO separately over the spacecraft clock range."""
    coords = np.array([SITES["ded"], SITES["kako"]]).T
    project, reg, image = pair_rows(coords, degree)
    caps = cap_spectra(archive, degree=degree)

    def trace(br):
        run = dict(times=sc.TIMES, br=br)
        knots, sec = sc.induced(run, sc.PROFILES["BC"], degree=degree)
        np.testing.assert_array_equal(t, knots)
        x = interp1d(sc.TIMES, reg @ br.T)(t) + image @ sec.T
        return project @ x.transpose(1, 0, 2)

    p, h = trace(caps["Pedersen"]), trace(caps["Hall"])
    fields = np.stack([native[:2] - p - h, p, h])
    obs = [sc.rates(clock, b, sc.RAPID) for clock, b in measured[:2]]
    for delay in range(30, 51):
        v = sc.rates(t + delay, fields, sc.RAPID)
        yield delay, *(gain_floor(y, *v[:, j]) for j, y in enumerate(obs))


def summarize(label, series):
    """Report four minute changes and two 20 s peaks."""
    curves = []
    for code, (t, b) in zip(SITES, series, strict=True):
        m = np.diff(sc.minute_means(t, b, 0), axis=-1)
        v = magnitude(sc.rates(t, b, sc.RAPID))
        pair = pulses(t, b)
        print(
            label,
            code,
            "minute nT",
            magnitude(m).round(2),
            "last down nT",
            round(m[2, -1], 2),
            "20 s RMS nT/s",
            round(np.mean(v**2) ** 0.5, 3),
            "peaks (s, s, nT/s, nT/s, s, ratio, degrees)",
            None if pair is None else np.round(pair, 3),
        )
        curves.append(v)
    print("DED/KAKO rate magnitude correlation", np.corrcoef(curves[:2])[0, 1])


def compare(path, archive, iaf, runs):
    """Separate observed samples from forward-model clock changes."""
    measured = [read_gmag(path, code) for code in SITES]
    t, b = measured[0]
    d = sc.definitive(iaf)
    xyz = d["xyz"][list(d["codes"]).index("DED")]
    official = magnitude(np.diff(xyz[:, np.isin(d["seconds"], sc.MINUTE)], axis=-1))
    for lag in (-1, 0, 1):
        diff = magnitude(np.diff(sc.minute_means(t, b, lag), axis=-1)) - official
        print("DED control (s), maximum minute error nT", lag, np.max(np.abs(diff)))
    summarize("observed", measured)
    coords = np.array(list(SITES.values())).T
    native = sc.native_ground(archive / "storm2.deltab.h5", coords, degree=180)
    keep = np.isin(native["times"], sc.TIMES)
    np.testing.assert_array_equal(native["times"][keep], sc.TIMES)
    models = {"MAGE": dict(times=sc.TIMES, br=native["br"][keep])}
    for file in runs:
        with np.load(file) as records:
            models[file.stem] = dict(records)
    for name, run in models.items():
        t, field = ground(run, coords, 180 if name == "MAGE" else 48)
        if name == "MAGE":
            print(
                "Delay, DED and KAKO error floors",
                np.array(list(gain_scan(archive, measured, t, field))),
            )
        for delay in (45, 30, 40, 50):
            summarize(f"{name} +{delay}", [(t + delay, b) for b in field])


if __name__ == "__main__":
    compare(
        Path(sys.argv[1]),
        Path.home() / "Gamera_Dong",
        Path.home() / "mag2011",
        list(map(Path, sys.argv[2:])),
    )
