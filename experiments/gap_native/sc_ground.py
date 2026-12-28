"""Signed horizontal SC comparison in nT/s, 24 October 2011."""

import numpy as np
import pandas as pd
from kompe import SHBasis, SphericalGrid
from scipy.interpolate import interp1d

from experiments.gap_native.global_fields import RE
from pynamit.simulation.electrodynamics.gap_volume import _basis_values


def _positions(coords):
    """Geodetic angles and cylindrical coordinates in metres."""
    lat, lon = np.radians(coords[:2])
    e2 = 1 - (1 - 1 / 298.257223563) ** 2
    a = 6378137 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    z = (a * (1 - e2) + coords[2]) * np.sin(lat)
    rho = (a + coords[2]) * np.cos(lat)
    return lat, lon, rho, z


def incident_horizontal(coords, mesh, db, *, vacuum=None):
    """Exterior contribution at stations from a closed surface.

    Use the full magnetic trace or, given a vacuum continuation,
    just the tangential jump. Both give the same field for an
    exact Neumann solution. This diagnostic must never be added
    to the coupled prediction. Return station, north/east, time
    in the input magnetic units.
    """
    lat, lon, rho, z = _positions(coords)
    xyz = np.stack((rho * np.cos(lon), rho * np.sin(lon), z), axis=1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=1)
    sheet = np.cross(mesh.normal, db if vacuum is None else db - vacuum)
    flux = np.einsum("tni,ni->tn", db, mesh.normal) if vacuum is None else None
    out = []
    for point, axes in zip(xyz, np.stack((north, east), axis=1), strict=True):
        r = RE * mesh.xyz - point
        kernel = r * (mesh.area / (4 * np.pi * np.linalg.norm(r, axis=1) ** 3))[:, None]
        field = np.cross(sheet, kernel).sum(axis=1)
        if flux is not None:
            field += flux @ kernel
        out.append(axes @ field.T)
    return np.stack(out)


def ground_rows(coords, conductor=None, *, vertical=False, degree=48):
    """Map GEO Br at RE to WGS84 north, east and optional down.

    conductor is an optional perfect image radius in m. This tests the
    observation operator with the same ionospheric currents.
    """
    lat, lon, rho, z = _positions(coords)
    radius = np.hypot(z, rho)
    geocentric = np.arctan2(z, rho)
    grid = SphericalGrid(theta=90 - np.degrees(geocentric), phi=np.degrees(lon))
    basis = SHBasis(degree, degree)
    y, gradient = _basis_values(basis, grid)
    n = np.asarray(basis.n)
    scale = (radius[:, None] / RE) ** (n - 1)
    image = 0.0
    if conductor is not None:
        if not 0 < conductor <= radius.min():
            raise ValueError("The image sphere must lie below the observatories.")
        image = (conductor / radius[:, None]) ** (2 * n + 1)
    br = scale * (1 - image) * y
    south, east = scale * (1 / n + image / (n + 1)) * gradient
    tilt = (lat - geocentric)[:, None]
    north = -np.cos(tilt) * south - np.sin(tilt) * br
    if vertical:
        down = np.sin(tilt) * south - np.cos(tilt) * br
        return np.stack((north, east, down), axis=1), n
    return np.stack((north, east), axis=1), n


def rates(times, field, centers, width=20):
    """Centered differences on a common one-second clock."""
    f = interp1d(times, field, bounds_error=True)
    return (f(centers + width / 2) - f(centers - width / 2)) / width


def rms(x):
    """Horizontal vector RMS over stations and times."""
    return np.sqrt(np.mean(np.sum(x**2, axis=1)))


def score(obs, pred, centers):
    """Compare signed vectors before averaging over sites and times."""
    network = np.sqrt(np.mean(np.sum(pred**2, axis=1), axis=0))
    denominator = np.linalg.norm(obs) * np.linalg.norm(pred)
    return dict(
        rmse=rms(pred - obs),
        rms=rms(pred),
        peak=network.max(),
        second=int(centers[network.argmax()]),
        alignment=float(np.vdot(obs, pred) / denominator) if denominator else None,
        skill=1 - (rms(pred - obs) / rms(obs)) ** 2,
    )


def contrast(obs, base, other):
    """Prediction spread and paired leave-one-out RMSE changes."""

    def omit(pred):
        loss = np.mean(np.sum((pred - obs) ** 2, axis=1), axis=1)
        return np.sqrt((loss.sum() - loss) / (len(loss) - 1))

    delta = omit(other) - omit(base)
    return dict(
        spread=rms(other - base),
        fraction=rms(other - base) / rms(base),
        rmse_change=rms(other - obs) - rms(base - obs),
        omit_range=[delta.min(), delta.max()],
        better_sites=int(
            np.sum(
                np.linalg.norm(other - obs, axis=(1, 2)) < np.linalg.norm(base - obs, axis=(1, 2))
            )
        ),
    )


def compare(observed, runs, *, conductor=None, degree=48, width=20):
    """Return network scores and signed rates."""
    centers = np.arange(1800, 1981)
    obs = rates(observed["seconds"], observed["xyz"][:, :2], centers, width)
    rows, n = ground_rows(observed["coords"], conductor)
    rows[..., n > degree] = 0
    fields = {key: rows @ run["br"].T for key, run in runs.items()}
    out = dict(observed=score(obs, obs, centers))
    traces = dict(seconds=centers, observed=obs)
    for delay in (0, 30, 40, 45, 50):
        pred = {
            key: rates(runs[key]["times"] + delay, field, centers, width)
            for key, field in fields.items()
        }
        if delay == 45:
            traces.update(pred)
        for duration in (180, 60):
            select = np.abs(centers - 1890) <= duration // 2
            measured = obs[..., select]
            out[f"{delay}/{duration}"] = {
                key: dict(
                    **score(measured, x[..., select], centers[select]),
                    **contrast(measured, pred["2"][..., select], x[..., select]),
                )
                for key, x in pred.items()
            }
    return out, traces


def _record(path, code, times):
    """Read this event's XYZ or HDZ records, including the D offset."""
    offset = 0.0
    with path.open() as stream:
        for line in stream:
            words = line.split()
            if words[:2] == ["#", "DECBAS"]:
                offset = float(words[2]) / 10
            if line.startswith("DATE"):
                break
        else:
            raise ValueError(f"No IAGA header for {code}")
        axes = "".join(w.removeprefix(code) for w in words[3:6])
        if axes not in ("XYZ", "HDZ"):
            raise ValueError(f"Unexpected axes {axes} for {code}")
        data = pd.read_csv(
            stream,
            sep=r"\s+",
            header=None,
            usecols=[0, 1, 3, 4, 5],
            na_values=[99999.0, 88888.0, 99999.9, 88888.8],
        )
    data.index = pd.to_datetime(data[0] + " " + data[1])
    x, y, z = data.reindex(times)[[3, 4, 5]].to_numpy(dtype=float).T
    if axes == "HDZ":
        # D is in arc minutes, DECBAS in tenths of an arc minute.
        angle = np.radians((y + offset) / 60)
        x, y = x * np.cos(angle), x * np.sin(angle)
    return np.stack((x, y, z))


def definitive(obs):
    """Complete IAF XYZ minute means, geographic NED in nT."""
    codes, coords, xyz = [], [], []
    for archive in sorted(obs.glob("???/???11oct.bin")):
        code = archive.parent.name.upper()
        # Day 24, with 5888 little-endian words per day.
        with archive.open("rb") as stream:
            stream.seek(23 * 5888 * 4)
            raw = stream.read(5888 * 4)
        words = np.frombuffer(raw, dtype="<i4")
        if (
            words.size != 5888
            or words[1] != 2011297
            or raw[:4].decode().strip() != code
            or raw[20:24].strip() not in (b"XYZ", b"XYZG")
            or raw[32:36] != b"IMAG"
        ):
            raise ValueError(f"Unexpected definitive record for {code}")
        minute = words[16 : 16 + 4320].reshape(3, 1440)[:, 1081:1140]
        if np.any(minute == 999999):
            continue
        codes.append(code)
        coords.append([90 - words[2] / 1000, words[3] / 1000, words[4]])
        xyz.append(minute * 0.1)
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("Expected unique definitive records.")
    return dict(
        codes=np.array(codes),
        seconds=60 * np.arange(1, 60),
        coords=np.array(coords).T,
        xyz=np.stack(xyz),
    )


def observations(obs, files):
    """Complete one-second records with definitive coordinates."""
    ref = definitive(obs)
    positions = dict(zip(ref["codes"], ref["coords"].T, strict=True))
    seconds = np.arange(40, 3601)
    times = pd.Timestamp("2011-10-24 18:00:00") + pd.to_timedelta(seconds, unit="s")
    codes, coords, xyz = [], [], []
    for path in sorted(files.glob("???20111024vsec.sec")):
        code = path.name[:3].upper()
        if not path.stat().st_size or code not in positions:
            continue
        ned = _record(path, code, times)
        if not np.isfinite(ned).all() or np.any(np.all(ned == 0, axis=1)):
            continue
        codes.append(code)
        coords.append(positions[code])
        xyz.append(ned)
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("Expected complete records with unique station codes")
    return dict(
        codes=np.array(codes), seconds=seconds, coords=np.array(coords).T, xyz=np.stack(xyz)
    )


def minute_means(times, field, delay=45):
    """Filter a field with time last to five minute means."""
    # INTERMAGNET Technical Reference Manual, table 2.1, 5 s samples.
    half = [
        0.00229315,
        0.00531440,
        0.01115655,
        0.02121585,
        0.03654680,
        0.05702885,
        0.08061140,
        0.10321785,
        0.11972085,
    ]
    weights = np.array([*half, 0.12578865, *half[::-1]])
    centers = np.arange(29, 34) * 60
    samples = centers[:, None] + np.arange(-45, 46, 5)
    values = interp1d(times + delay, field, axis=-1, bounds_error=True)(samples)
    return values @ (weights / weights.sum())


def minute_rates(observed, runs, delay=45):
    """Four changes between definitive means at 18:29 through 18:33."""
    centers = np.arange(29, 34) * 60
    rows, _ = ground_rows(observed["coords"])
    x = observed["xyz"][:, :2, np.isin(observed["seconds"], centers)]
    result = dict(observed=np.diff(x, axis=-1) / 60)
    for key, run in runs.items():
        means = minute_means(run["times"], run["br"].T, delay)
        result[key] = np.diff(rows @ means, axis=-1) / 60
    return result
