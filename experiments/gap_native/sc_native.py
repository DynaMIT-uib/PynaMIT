"""Read the native MAGE field and test the ReMIX conductances."""

import datetime as dt

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.ndimage import map_coordinates

from experiments.gap_native.sc_ground import RE, _positions
from pynamit.workflows.mage.gamera import _geographic_grid_in_sm, _h5_text


def native_ground(path, coords, *, degree=48):
    """Read the Dong CHIMP perturbations in GEO nT, no Earth.

    Return seconds from 18 UTC, NED at the native sphere (site,3,time)
    and Br at RE (time, Schmidt coefficient). Use Br for Earth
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
    if not 1 <= degree <= 180:
        raise ValueError("Use degrees 1 through 180 for the half-degree CHIMP grid.")
    basis = SHBasis(degree, degree)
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
        spectra = np.empty((len(times), degree + 1, 360), complex)
        for j, step in enumerate(groups):
            for axis, key in enumerate(("dBr", "dBt", "dBp")):
                a = step[key][0].astype(float)
                samples[axis, :, j] = map_coordinates(a, (ix, iy), order=1, mode="grid-wrap")
                if axis == 0:
                    spectra[j] = np.fft.rfft(a, axis=0)[: degree + 1] / len(phi)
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
    for m in range(degree + 1):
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


def cap_fields(archive):
    """Read conductances and electric fields on the two ReMIX grids.

    Use the initial SM meridian fixed to Earth. Return unsigned
    colatitude in radians, P and H in S and equatorward and azimuthal
    E in V/m. The local azimuth in the southern cap points west.
    """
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
    return theta, p, h, et, ep


def cap_changes(archive):
    """Isolate the sheet current from changing conductance at saved E.

    Compare K = Sigma E with the same ReMIX field and frozen Sigma.
    Use fixed geographic locations and the local axes of each cap.
    Return area and time weighted ratios to the frozen current change.
    """
    from experiments.gap_native.sc_ground import minute_means, rates

    times = np.arange(1500, 2101, 10)
    theta, p, h, et, ep = cap_fields(archive)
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


def source_map(archive, index=1):
    """Map GAMERA shell values to |SM latitude| >= 60 degrees.

    Recover the two angles about the solar axis and the mean radius
    as in Kaiju mix_mhd_grid. Use the same folded grid on each cap.
    """
    from types import SimpleNamespace

    import h5py

    from pynamit.workflows.mage.gamera import _gamera_inner_boundary_geometry

    shells = []
    paths = sorted(archive.glob("msphere_0004_0004_0001_0000_????_0000.gam.h5"))
    if len(paths) != 4:
        raise ValueError("Expected four GAMERA tiles at the inner boundary.")
    for path in paths:
        with h5py.File(path) as f:
            mesh = SimpleNamespace(**{k: f[k][:, :, index : index + 2].T for k in "XYZ"})
            shells.append(_gamera_inner_boundary_geometry(mesh, 0, 1e5 * f.attrs["tScl"]))
    radius = np.mean([s.radius_m.mean() for s in shells]) / 6.5e6
    theta = np.concatenate([np.arccos(s.radial_unit_x).mean(axis=1) for s in shells])
    phi = np.mean(
        [np.arctan2(s.radial_unit_z, s.radial_unit_y)[:, :64] for s in shells], axis=(0, 1)
    )
    # Use the actual ReMIX solve nodes.
    t = np.arange(1, 55) * np.arccos(1 / np.sqrt(3)) / 54
    p = np.deg2rad(np.arange(360))
    t = t[t <= np.pi / 6]
    x = np.sqrt(radius) * np.sin(t[:, None]) * np.cos(p)
    y = np.sqrt(radius) * np.sin(t[:, None]) * np.sin(p)
    # Dipole map to the GAMERA shell, then bilinear interpolation.
    tc = np.arccos(x.ravel())
    pc = np.arctan2(np.sqrt(1 - x * x - y * y), y).ravel()
    j = np.searchsorted(theta, tc) - 1
    k = np.searchsorted(phi, pc) - 1
    if min(j.min(), k.min()) < 0 or j.max() + 1 >= len(theta) or k.max() + 1 >= len(phi):
        raise ValueError("ReMIX cap extends outside the interpolation grid.")
    a = (tc - theta[j]) / (theta[j + 1] - theta[j])
    b = (pc - phi[k]) / (phi[k + 1] - phi[k])
    indices = (j + len(theta) * k)[:, None] + np.array([0, 1, len(theta), len(theta) + 1])
    weights = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), axis=1)
    ids, cols = np.unique(indices.ravel(), return_inverse=True)
    matrix = np.zeros((len(j), len(ids)))
    matrix[np.arange(len(j))[:, None], cols.reshape(indices.shape)] = weights
    return matrix


def fac_residual(archive, index=1):
    """Project ReMIX FAC changes onto the mapped GAMERA space."""
    import h5py

    matrix = source_map(archive, index)
    with h5py.File(archive / "msphere.mix.h5") as f:
        data = np.stack(
            [
                [
                    f[f"Step#{i}"][f"Field-aligned current {h}"][: matrix.shape[0] // 360]
                    for i in range(1248, 1309)
                ]
                for h in ("NORTH", "SOUTH")
            ]
        )
    rhs = (data - data[:, :1]).reshape(-1, len(matrix)).T
    coeff, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    err = matrix @ coeff - rhs

    def norms(x):
        return np.linalg.norm(x.reshape(len(x), 2, -1), axis=(0, 2))

    return matrix.shape, rank, norms(err) / norms(rhs)
