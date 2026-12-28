"""Read the native MAGE field and test the ReMIX conductances."""

import datetime as dt

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.ndimage import map_coordinates

from experiments.gap_native.sc_ground import RE, _positions
from pynamit.workflows.mage.gamera import _geographic_grid_in_sm, _h5_text


def native_ground(path, coords):
    """Read the Dong CHIMP perturbations in GEO nT, no Earth.

    Return seconds from 18 UTC, NED at the native sphere (site,3,time)
    and Br at RE (time, Schmidt 48/48 coefficient). Use Br for Earth
    induction. The native horizontal field need not be curl-free.
    Do not add this independent model to the reduced prediction.
    """
    import h5py

    lat, lon, rho, z = _positions(coords)
    geo = np.arctan2(z, rho)
    tilt = (lat - geo)[:, None]
    ix = 2 * np.degrees(lon) - 0.5
    iy = 2 * np.degrees(geo) + 179.5
    if np.any((iy < 0) | (iy > 359)):
        raise ValueError("Bilinear latitude interpolation needs nonpolar stations.")
    basis = SHBasis(48, 48)
    theta = np.arange(179.75, 0, -0.5)
    phi = np.arange(0.25, 360, 0.5)
    with h5py.File(path) as h:
        if h.attrs["CoordinatesID"] != b"GEO":
            raise ValueError("Expected the GEO grid of the Dong CHIMP calculation.")
        np.testing.assert_allclose(
            h["Phicc"][0], np.broadcast_to(np.radians(phi)[:, None], (720, 360))
        )
        np.testing.assert_allclose(h["Thetacc"][0], np.broadcast_to(np.radians(theta), (720, 360)))
        np.testing.assert_allclose(h["Radcc"][0], 1)
        radius = 1000 * h.attrs["Re"]
        groups = sorted((h[k] for k in h if k.startswith("Step#")), key=lambda g: g.attrs["time"])
        times = np.array([g.attrs["time"] for g in groups]) - 18 * 3600
        np.testing.assert_allclose(np.diff(times), 10)
        np.testing.assert_allclose(
            86400 * (np.array([g.attrs["MJD"] for g in groups]) - 55858.75),
            times,
            atol=0.01,
            rtol=0,
        )
        samples = np.empty((3, len(lat), len(times)))
        spectra = np.empty((len(times), 49, 360), complex)
        for j, step in enumerate(groups):
            for axis, key in enumerate(("dBr", "dBt", "dBp")):
                a = step[key][0].astype(float)
                samples[axis, :, j] = map_coordinates(a, (ix, iy), order=1, mode="grid-wrap")
                if axis == 0:
                    spectra[j] = np.fft.rfft(a, axis=0)[:49] / len(phi)
    radial, south, east = samples
    north = -np.cos(tilt) * south - np.sin(tilt) * radial
    down = np.sin(tilt) * south - np.cos(tilt) * radial

    # Use Fejer quadrature in cos(theta) and a longitude FFT correcting
    # the half-cell phase. Schmidt normalization is 4 pi / (2n + 1).
    k = np.arange(1, 180)[:, None]
    w = (2 / 360) * (1 - 2 * np.sum(np.cos(2 * k * np.radians(theta)) / (4 * k**2 - 1), axis=0))
    grid = SphericalGrid(theta=theta, phi=np.zeros_like(theta))
    y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    rows = w[:, None] * y * (basis.n + 0.5) * (RE / radius) ** (basis.n - 1)
    br = np.empty((len(times), len(basis.n)))
    # kompe orders cosine coefficients before sine coefficients.
    cosine = np.arange(len(basis.n)) < np.size(basis.cosine_degree)
    for m in range(49):
        c = (basis.m == m) & cosine
        values = spectra[:, m] @ rows[:, c] * np.exp(-1j * m * np.radians(phi[0]))
        br[:, c] = values.real
        if m:
            br[:, (basis.m == m) & ~cosine] = -values.imag
    return dict(times=times.round(), xyz=np.stack((north, east, down), axis=1), br=br)


def remix_caps(archive, fallback):
    """Use archived ReMIX coefficients on both caps at 18:25 UTC.

    For sensitivity only. The splice to geographic TIE is discontinuous.
    """
    from pynamit.workflows.mage.remix import _RemixRadialCurrentReader

    with _RemixRadialCurrentReader(archive / "msphere.mix.h5") as r:
        history, utc = r._history(1248)
        expected = dt.datetime(2011, 10, 24, 18, 25, tzinfo=utc.tzinfo)
        if abs((utc - expected).total_seconds()) > 0.5:
            raise ValueError("Unexpected ReMIX frame.")
        fields = {}
        for hemi, grid in r._interpolators.items():
            arrays = [history[f"{kind} conductance {hemi}"] for kind in ("Pedersen", "Hall")]
            if any(_h5_text(a.attrs.get("Units", "")) != "S" for a in arrays):
                raise ValueError("ReMIX conductances must be in S")
            fields[hemi] = (grid, [a[:] for a in arrays])

    def evaluate(theta, phi):
        lat, lon = _geographic_grid_in_sm(90.0 - np.asarray(theta), np.asarray(phi), utc)
        out = fallback(theta, phi)
        for grid, values in fields.values():
            cap = np.stack([grid.interpolate(a, lon, lat) for a in values], axis=-1).T
            out = np.where(np.isfinite(cap), cap, out)
        return out

    return evaluate


def cap_changes(archive):
    """Isolate the sheet current from changing conductance at saved E.

    Compare K = Sigma E with the same ReMIX field and frozen Sigma.
    Use fixed geographic locations and the local axes of each cap.
    Return area and time weighted ratios to the frozen current change.
    """
    from experiments.gap_native.sc_ground import minute_means, rates
    from pynamit.workflows.mage.remix import _RemixRadialCurrentReader

    times = np.arange(1500, 2101, 10)
    with _RemixRadialCurrentReader(archive / "msphere.mix.h5") as reader:
        theta = np.radians(90 - reader._unsigned_latitude[:, 0])
        frames = np.empty((3, len(times), 2, len(theta), 360))
        for k, t in enumerate(times):
            group, utc = reader._history(1248 + k)
            if (
                abs(
                    (utc - utc.replace(hour=18, minute=0, second=0, microsecond=0)).total_seconds()
                    - t
                )
                > 0.5
            ):
                raise ValueError("Unexpected ReMIX frame.")
            # Kaiju SM pole is fixed in GEO on this day. Rotate the
            # saved longitude grid to the first frame (south reversed).
            _, lon = _geographic_grid_in_sm(np.array([0.0]), np.array([0.0]), utc)
            if k == 0:
                origin = lon[0]
            for j, cap in enumerate(("NORTH", "SOUTH")):
                shift = (-1) ** j * (lon[0] - origin)
                i = int(np.floor(shift))
                for m, (field, unit) in enumerate(
                    (("Pedersen conductance", "S"), ("Hall conductance", "S"), ("Potential", "kV"))
                ):
                    a = group[field + " " + cap]
                    if _h5_text(a.attrs["Units"]) != unit:
                        raise ValueError("Unexpected ReMIX units.")
                    x = np.roll(a[:], -i, axis=-1)
                    frames[m, k, j] = x + (shift - i) * (np.roll(x, -1, axis=-1) - x)

    p, h, phi = frames
    pole = np.broadcast_to(phi[..., :1, :].mean(axis=-1, keepdims=True), phi[..., :1, :].shape)
    # Kilovolts, ionospheric radius 6500 km. Restore the polar value.
    et = (
        -np.gradient(np.concatenate((pole, phi), axis=-2), np.r_[0, theta], axis=-2, edge_order=2)[
            ..., 1:, :
        ]
        / 6500
    )
    ep = (np.roll(phi, 1, axis=-1) - np.roll(phi, -1, axis=-1)) / (
        6500 * np.sin(theta[:, None]) * np.radians(2)
    )
    c = np.cos(theta[:, None])
    dip = np.array([-1.0, 1.0])[:, None, None] * 2 * c / np.sqrt(1 + 3 * c * c)

    def current(P, H):
        return np.stack((P * et / dip**2 - H * ep / dip, P * ep + H * et / dip), axis=2)

    area = -np.diff(np.cos(np.r_[0, (theta[:-1] + theta[1:]) / 2, theta[-1]]))[:, None]
    frozen, full = current(p[0], h[0]), current(p, h)
    identity = np.eye(len(times))
    minute = np.diff(minute_means(times, identity), axis=1)
    rapid = rates(times + 45, identity, np.arange(1800, 1981))
    out = {}

    def norm(x, gram):
        # Collapse time before summing the two vector norms.
        return np.sqrt(np.sum(area * x * (gram @ x.reshape(len(x), -1)).reshape(x.shape)))

    for label, weights in (("minute", minute), ("20s", rapid)):
        gram = weights @ weights.T
        scale = norm(frozen, gram)
        out[label] = dict(change=norm(full - frozen, gram) / scale, ratio=norm(full, gram) / scale)
    return out
