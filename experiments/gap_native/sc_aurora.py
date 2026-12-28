"""Diagnose auroral source resolution with the 24 October 2011 archive.

Use the angular spectrum of the archived external field to recover
an equivalent current change, then test a straight, local ribbon.
The ribbon never enters the ionospheric solve.
"""

from datetime import datetime

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from experiments.gap_native.global_fields import RE
from experiments.gap_native.sc_earth import PROFILES, SPHERE, induced
from experiments.gap_native.sc_ground import _basis_values, _positions, ground_rows, minute_means
from experiments.gap_native.sc_native import cap_fields, native_ground
from experiments.gap_native.sc_replay import TIMES
from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm

MIX_RADIUS = 6500.0  # km


def spectrum(archive, minute, cuts=(24, 48, 90, 120, 150, 180), earth="BC", delay=45):
    """Use identical archived currents for every ground cutoff.

    Return NED changes in nT, including direct CHIMP samples at
    native radius and potential predictions at station radii.
    The second output is applied Br alone, before Earth induction.
    """
    degree = max(cuts)
    coords = minute["coords"]
    native = native_ground(archive / "storm2.deltab.h5", coords, degree=degree)
    keep = np.isin(native["times"], TIMES)
    np.testing.assert_array_equal(native["times"][keep], TIMES)
    run = dict(times=TIMES, br=native["br"][keep])
    knots, image = induced(run, PROFILES[earth], degree=degree)
    applied = np.diff(minute_means(TIMES, run["br"].T, delay), axis=-1)
    secondary = np.diff(minute_means(knots, image.T, delay), axis=-1)
    select = np.isin(minute["seconds"], 60 * np.arange(29, 34))
    np.testing.assert_array_equal(minute["seconds"][select], 60 * np.arange(29, 34))
    fields = dict(
        observed=np.diff(minute["xyz"][..., select], axis=-1),
        direct=np.diff(minute_means(TIMES, native["xyz"][..., keep], delay), axis=-1),
    )
    regular, n = ground_rows(coords, vertical=True, degree=degree)
    perfect, _ = ground_rows(coords, SPHERE, vertical=True, degree=degree)
    inward = (regular - perfect) / (SPHERE / RE) ** (2 * n + 1)
    for limit in cuts:
        mask = (n <= limit)[:, None]
        fields[limit] = regular @ (mask * applied) + inward @ (mask * secondary)
    return fields, applied


def pair_frame(coords):
    """Return geocentric unit positions and local NED bases in GEO."""
    if coords.shape != (3, 2):
        raise ValueError("Supply a pair of station columns.")
    lat, lon, rho, z = _positions(coords)
    u = np.column_stack((rho * np.cos(lon), rho * np.sin(lon), z)) / 1000
    radius = np.linalg.norm(u, axis=1)
    up = u / radius[:, None]
    north = np.column_stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    east = np.column_stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)))
    return up, radius, np.stack((north, east, np.cross(north, east)), axis=1)


def transport(up, ned, changes):
    """Parallel transport horizontal changes to the pair midpoint."""
    mid = up.sum(axis=0)
    if np.linalg.norm(mid) < 1e-12:
        raise ValueError("An antipodal pair has no unique midpoint.")
    mid /= np.linalg.norm(mid)
    v = ned.transpose(0, 2, 1) @ changes
    v -= up[:, :, None] * np.einsum("si,sit->st", up, v)[:, None, :]
    v -= (up + mid)[:, :, None] * (mid @ v / (1 + up @ mid)[:, None])[:, None, :]
    return v


def contrast(v):
    """Divide RMS vector difference by RMS pair mean for two sites."""
    return np.linalg.norm(v[0] - v[1]) / np.linalg.norm((v[0] + v[1]) / 2)


def equivalent_stream(br, n, radius):
    """Return the equivalent sheet stream (kA) at radius (km).

    Use external Br in nT at RE and K = rhat cross grad(chi).
    This continues the field of all external currents to one shell.
    """
    return (
        -1e-9 * radius / MU0 * (1000 * radius / RE) ** (n - 1) * (2 * n + 1) / (n * (n + 1)) * br
    )


def section(coords, fields, applied, *, limit=120, axis=None, angle=0.0, radius=MIX_RADIUS):
    """Cut the 18:32 to 18:33 equivalent current across BRW and DED.

    Choose the normal from the model's pair-mean horizontal field.
    Use axis='observed' or rotate by angle in degrees for sensitivity.
    Pass exactly two station columns with BRW first.
    """
    up, radii, ned = pair_frame(coords)
    mid = up.sum(axis=0)
    mid /= np.linalg.norm(mid)
    degree = max(k for k in fields if isinstance(k, (int, np.integer)))
    if axis is None:
        axis = degree
    v = {k: transport(up, ned, b) for k, b in fields.items()}
    direction = v[axis][:, :, -1].mean(axis=0)
    if np.linalg.norm(direction) == 0:
        raise ValueError("A nonzero pair mean must define the section.")
    direction /= np.linalg.norm(direction)
    a = np.radians(angle)
    direction = direction * np.cos(a) + np.cross(mid, direction) * np.sin(a)

    # Along this geodesic, -d(chi)/dx flows in direction cross up.
    x = np.linspace(-3800, 3800, 305)
    ray = mid[:, None] * np.cos(x / radius) + direction[:, None] * np.sin(x / radius)
    grid = SphericalGrid(
        theta=np.degrees(np.arccos(ray[2])), phi=np.degrees(np.arctan2(ray[1], ray[0]))
    )
    if not 1 <= limit <= degree:
        raise ValueError("Choose an available degree for the equivalent current.")
    basis = SHBasis(limit, limit)
    keep = SHBasis(degree, degree).n <= limit
    chi = equivalent_stream(applied[keep, -1], basis.n, radius)
    stream = basis.scalar_evaluation_array(grid, persist=False) @ chi
    km = np.arange(-3750, 3751)
    current = -CubicSpline(x, stream)(km, 1)
    return dict(
        km=km,
        current=current,
        height=radius - radii.mean(),
        stations=radius * np.arcsin(up @ direction),
        projections={k: b[:, :, -1] @ direction for k, b in v.items()},
    )


def ribbon(km, current, height, stations, *, shift=140.0):
    """Test where a fixed amount of positive current could be placed.

    Use a perfect plane at ground level for the local image. Sum
    the two projected fields. Each element may move by shift km
    toward either site. Ignore all opposing current for this bound.
    """
    if len(stations) != 2 or np.any(np.diff(km) <= 0):
        raise ValueError("Supply two station offsets and an increasing transect.")
    if height <= 0 or shift < 0:
        raise ValueError("Use positive height and nonnegative displacement.")
    a = abs(stations[1] - stations[0]) / 2
    x = km - np.mean(stations)
    # Even two-site kernel, increasing up to its positive maximum.
    peak = np.sqrt(max(0, 2 * a * np.hypot(height, a) - height**2 - a**2))

    def kernel(u):
        return 400 * height * (1 / (height**2 + (u - a) ** 2) + 1 / (height**2 + (u + a) ** 2))

    positive = np.maximum(current, 0)
    best = np.clip(peak, abs(x) - shift, abs(x) + shift)
    total = trapezoid(positive, km)
    return dict(
        ka=total,
        original=trapezoid(current * kernel(x), km),
        shifted=trapezoid(positive * kernel(best), km),
        unlimited=total * kernel(peak),
        nT_per_kA=kernel(peak),
    )


def radial_moments(east, north, theta, weights, basis):
    """Compute applied Br at RE (nT) from sheet currents in A/m.

    Input ends in colatitude and uniform longitude from zero. Integrate
    K dot (r cross grad_angular Y) with weights for d(cos theta).
    """
    grid = SphericalGrid(theta=np.degrees(theta), phi=np.zeros_like(theta))
    south, azimuth = _basis_values(basis, grid)[1]
    ke, kn = [np.fft.rfft(x, axis=-1, norm="forward") for x in (east, north)]
    result = np.empty((*east.shape[:-2], len(basis.n)))
    cosine = np.arange(len(basis.n)) < np.size(basis.cosine_degree)
    for m in range(max(basis.m) + 1):
        c, s = (basis.m == m) & cosine, (basis.m == m) & ~cosine
        z = (ke[..., m] * weights) @ south[:, c]
        if m:
            z -= 1j * (kn[..., m] * weights) @ azimuth[:, s]
            result[..., s] = -z.imag
        result[..., c] = z.real
    return -1e9 * MU0 / 2 * (RE / (1000 * MIX_RADIUS)) ** (basis.n - 1) * result


def cap_spectra(archive, degree=90, *, split=False, reference=0):
    """Compute applied Br from ReMIX sheets with zero extension.

    Hold the conductances at one reference frame for "frozen".
    With split=True also project the conductance change acting on
    the reference E, and the product of both changes. Their sum
    with "frozen" recovers Hall plus Pedersen at every time.
    """
    if not 1 <= degree < 180:
        raise ValueError("Use degrees below the longitude Nyquist limit.")
    colat, pedersen, hall, et, ep = cap_fields(archive)

    def joined(x, sign):
        # Convert both caps to common east and north axes. Southern
        # longitude is reversed, and the second half runs pole to rim.
        south = np.take(x[:, 1], -np.arange(360), axis=-1)
        return np.concatenate((x[:, 0], sign * south), axis=1)

    theta = np.r_[colat, np.pi - colat]
    p, h = joined(pedersen, 1), joined(hall, 1)
    ee, en = joined(ep, -1), -joined(et, -1)
    d = -2 * np.cos(theta[:, None]) / np.sqrt(1 + 3 * np.cos(theta[:, None]) ** 2)
    edges = np.r_[0, (colat[1:] + colat[:-1]) / 2, colat[-1]]
    weights = np.tile(-np.diff(np.cos(edges)), 2)
    basis = SHBasis(degree, degree)

    def project(p, h, e, n):
        return radial_moments(p * e - h * n / d, p * n / d**2 + h * e / d, theta, weights, basis)

    p0, h0 = p[reference], h[reference]
    result = dict(
        Hall=project(0, h, ee, en), Pedersen=project(p, 0, ee, en), frozen=project(p0, h0, ee, en)
    )
    if split:
        e0, n0 = ee[reference], en[reference]
        result["conductance"] = project(p - p0, h - h0, e0, n0)
        result["mixed"] = project(p - p0, h - h0, ee - e0, en - n0)
    return result


def pair_rows(coords, degree):
    """NED projection and field matrices for fixed SM cap spectra."""
    up, km, ned = pair_frame(coords)
    rotation = kaiju_geopack_sm(datetime(2011, 10, 24, 18, 25)).geo_to_sm_matrix
    radial = up @ rotation.T
    east = np.cross([0, 0, 1], radial)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    axes = np.stack((radial, np.cross(east, radial), east), axis=1)
    project = ned @ rotation.T @ axes.transpose(0, 2, 1)
    grid = SphericalGrid(
        theta=np.degrees(np.arccos(radial[:, 2])),
        phi=np.degrees(np.arctan2(radial[:, 1], radial[:, 0])) % 360,
    )
    basis = SHBasis(degree, degree)
    y, (gs, ge) = _basis_values(basis, grid)
    n, radius = basis.n, km[:, None] * 1000 / RE
    reg = radius ** (n - 1) * np.stack([y, gs / n, ge / n])
    image = radius ** (-n - 2) * np.stack([y, -gs / (n + 1), -ge / (n + 1)])
    return project, reg, image


def pair_changes(coords, spectra, degree=90, delay=45, earth="BC"):
    """NED differences of the five minute means in nT at BRW and DED."""
    project, reg, image = pair_rows(coords, degree)
    out = {}
    for name, br in spectra.items():
        t, sec = induced(dict(times=TIMES, br=br), PROFILES[earth], degree=degree)
        x = reg @ np.diff(minute_means(TIMES, br.T, delay), axis=-1)
        x += image @ np.diff(minute_means(t, sec.T, delay), axis=-1)
        out[name] = project @ x.transpose(1, 0, 2)
    return out
