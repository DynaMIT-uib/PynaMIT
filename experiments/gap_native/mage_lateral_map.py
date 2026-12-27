"""Test mapped dipole current moments against Dong volume data.

All geometry, plasma coefficients and masks are frozen at step
1099. The only time-varying input is the average ReMIX potential
on a dipole pair. This is a diagnostic of a constitutive relation
using contemporaneous voltages, with no free delay or gain.
"""

import json
from contextlib import ExitStack

import h5py
import numpy as np
from scipy.constants import mu_0
from scipy.ndimage import gaussian_filter1d

from experiments.gap_native.mage_lateral_budget import (
    BANDS,
    CA,
    DATA,
    RHO_UNIT,
    ROOT,
    TERMS,
    dot,
    geometry,
    sample,
    weights,
)
from experiments.gap_native.mage_return_paths import Volume

RI = 6500e3
GAMMA = 5 / 3
STEP = 10.0


def voltages():
    """Return common and differential dipole voltages in V."""
    with h5py.File(DATA / "msphere.mix.h5") as f:
        ends = []
        times = []
        for i in range(1099, 1459):
            g = f[f"Step#{i}"]
            n, s = g["Potential NORTH"], g["Potential SOUTH"]
            if n.attrs["Units"] != b"kV" or s.attrs["Units"] != b"kV":
                raise ValueError("Check ReMIX potential units.")
            ends.append([n[:], np.roll(s[:][:, ::-1], 1, axis=1)])
            times.append(g.attrs["time"])
        np.testing.assert_allclose(np.diff(times), STEP, atol=0.1)
    n, s = np.moveaxis(np.array(ends) * 1e3, 1, 0)
    return (n + s) / 2, (n - s) / 2


def angular_steps(nlat, nlon):
    """ReMIX dipole colatitude and longitude spacings, radians."""
    return np.arcsin(np.sqrt(1 / 1.5)) / nlat, 2 * np.pi / nlon


def gradients(voltage):
    """Knot gradients on equally spaced northern labels."""
    dt, dp = angular_steps(*voltage.shape[-2:])
    return np.stack(
        (
            np.gradient(voltage, dt, axis=-2),
            (np.roll(voltage, -1, -1) - np.roll(voltage, 1, -1)) / (2 * dp),
        ),
        axis=1,
    )


def project(shape, theta, phi, moments):
    """Collect bilinear weights on ReMIX knots for each moment.

    Angles have one sample axis. Return a matrix acting on
    flattened arrays of knot values in colatitude-major order.
    """
    nlat, nlon = shape
    dt, dp = angular_steps(nlat, nlon)
    x, y = theta / dt - 1, phi / dp
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    if (i < 0).any() or (i + 1 >= nlat).any():
        raise ValueError("A dipole footprint lies outside the saved rings.")
    out = np.zeros((len(moments), nlat * nlon))
    for a in (0, 1):
        for b in (0, 1):
            indices = (i + a) * nlon + (j + b) % nlon
            w = (1 - abs(x - i - a)) * (1 - abs(y - j - b))
            for k, value in enumerate(moments):
                out[k] += np.bincount(indices, w * value, minlength=nlat * nlon)
    return out


def polarization(grid, face, band, shape, state):
    """Map knot gradients of potential rates to currents in A.

    W is a compact analytic dipole potential. The volume weights
    are minus grad W times dV. ReMIX fields are lifted on the
    identical dipole map. Project perpendicular to the frozen B
    so the operator on actual fields is a positive quadratic form.
    """
    re, _, _, xyz, *_ = grid
    *_, rows, volume = weights(grid, face, band)
    points = xyz.reshape(-1, 3)[rows]
    x, y, _ = points.T
    h = x * x + y * y
    r2 = dot(points, points)
    L = r2**1.5 / (re * h)
    theta = np.arcsin(np.sqrt(RI / (L * re)))
    phi = np.arctan2(y, x)
    dphi = np.stack((-y, x, 0 * x), axis=-1) / h[:, None]
    dtheta = (
        -0.5
        * np.tan(theta[:, None])
        * (3 * points / r2[:, None] - 2 * np.stack((x, y, 0 * x), axis=-1) / h[:, None])
    )
    plasma = state.reshape(-1, 4)[rows].astype(float)
    B = plasma[:, :3] * 1e-9
    b2 = dot(B, B)
    inertia = plasma[:, 3] * RHO_UNIT / b2
    work = -volume.reshape(len(volume), -1, 3)
    matrices = []
    for grad in (dtheta, dphi):
        g = grad - B * (dot(B, grad) / b2)[:, None]
        v = dot(work, g)
        matrices.append(project(shape, theta, phi, np.vstack([v * inertia, v / (mu_0 * CA**2)])))
    return np.stack(matrices, axis=1).reshape(2, len(volume), -1)


def dipole_volume(cut, L, re, Be):
    """Volume per flux in m/T between radius cut and its mirror.

    cut and L are in Earth radii and Be is the equatorial dipole
    intensity in T at one Earth radius. u is sin(latitude).
    """
    u = np.sqrt(1 - cut / L)
    integral = u - u**3 + 3 * u**5 / 5 - u**7 / 7
    return 2 * re * L**4 / Be * integral


def tube_pressure(field, L, phi, quad):
    """Volume-weighted P (Pa) on ideal dipoles above 1.5 RE."""
    x, w = np.polynomial.legendre.leggauss(quad)
    u = np.sqrt(1 - 1.5 / L)[..., None] * x
    r = L[..., None] * (1 - u**2)
    h = r * np.sqrt(1 - u**2)
    xyz = np.stack((h * np.cos(phi[..., None]), h * np.sin(phi[..., None]), r * u), axis=-1)
    P = field.values(xyz.reshape(-1, 3), full=True)[:, 4].reshape(u.shape) * 1e-9
    if not np.all(np.isfinite(P) & (P > 0)):
        raise ValueError("Invalid frozen pressure on a dipole.")
    weights = w * (1 - u**2) ** 3
    return np.sum(weights * P, axis=-1) / weights.sum(axis=-1)


def pressure_rate(field, cut, band, shape, n=96, nphi=180, quad=40):
    """Map voltage gradients to pressure current rates (A/s).

    Transport S = P V_full^gamma with the common potential.
    Only the part of the tube outside the budget cut contributes
    to the weak current. Use u = sqrt(1-cut/L) for integration
    so dV_cut/du stays finite in grazing cells.
    """
    a, b = band
    u = np.linspace(np.sqrt(max(1 - cut / a, 0)), np.sqrt(1 - cut / b), n + 1)
    w = np.full(len(u), u[1] - u[0])
    w[[0, -1]] *= 0.5
    L = cut / (1 - u**2)
    phi = np.arange(nphi) * 2 * np.pi / nphi
    dp = phi[1] - phi[0]
    lines, az = np.meshgrid(L, phi, indexing="ij")
    Be = abs(field.moment) * 1e-9
    P = tube_pressure(field, lines, az, quad)
    full = dipole_volume(1.5, lines, field.re, Be)
    S = P * full**GAMMA
    ds = np.gradient(S, L, axis=0, edge_order=2)
    sp = (np.roll(S, -1, axis=1) - np.roll(S, 1, axis=1)) / (2 * dp)
    segment = dipole_volume(cut, L, field.re, Be)
    dv = 8 * u * L / cut * segment + 2 * field.re * L**4 / Be * (1 - u**2) ** 3
    theta = np.arcsin(np.sqrt(RI / (field.re * lines)))
    dtheta = -np.tan(theta) / (2 * lines)
    # In L,phi the positive flux density is F = Be RE^2/L^2.
    # L grows poleward, reversing the orientation of theta,phi.
    F = Be * field.re**2 / lines**2
    m = np.arange(1, 4)[:, None, None]
    f = np.concatenate((-m * np.sin(m * az), m * np.cos(m * az)))
    wp = f * np.sin(np.pi * (lines - a) / (b - a)) ** 2
    total = (dp * w * dv)[:, None] * wp / (full**GAMMA * F)
    return np.stack(
        [
            project(shape, theta.ravel(), az.ravel(), (total * d).reshape(6, -1))
            for d in (-sp * dtheta, ds)
        ],
        axis=1,
    ).reshape(6, -1)


def score(target, estimate):
    """Return normalized error, norm ratio and signed correlation."""
    y, x = target.ravel(), estimate.ravel()
    ny, nx = np.linalg.norm(y), np.linalg.norm(x)
    return [float(np.linalg.norm(x - y) / ny), float(nx / ny), float(x @ y / (nx * ny))]


def compare(data, outputs):
    """Compare first and second half separately and both combined.

    Removing the temporal mean per moment isolates the AC part.
    The raw and low-pass diagnostics both use centered differences.
    Truncate the symmetric filter beyond four standard deviations
    and discard its support at the edges of each test window.
    """
    polar = outputs["fluid"] + outputs["boris"]
    press = outputs["pressure_rate"]
    obs = {term: data[..., i] for i, term in enumerate(TERMS)}
    result = {}
    for label, t in (
        ("all", slice(None)),
        ("first", slice(None, 179)),
        ("second", slice(179, None)),
    ):
        group = {}
        for width in (0, 20, 50, 100):

            def ac(x, width=width):
                if width:
                    sigma = width / STEP
                    edge = int(4 * sigma)
                    x = gaussian_filter1d(x, sigma, axis=0)[edge:-edge]
                return x - x.mean(axis=0)

            def derivative(x):
                return ac((x[2:] - x[:-2]) / (2 * STEP))

            def moments(y, x):
                return [score(y[:, i], x[:, i]) for i in range(8)]

            rate = ac(press[t][1:-1])
            mass = ac(polar[t])
            dmass = derivative(polar[t])
            dcap = derivative(obs["cap"][t])
            dpress = derivative(obs["pressure"][t])
            inertia = ac(obs["local"][t] + obs["boris"][t])
            dpred = dmass + rate
            group[width] = dict(
                inertia=moments(inertia, mass),
                inertia_differential=moments(inertia, ac(outputs["differential"][t])),
                inertia_reverse=moments(inertia, -mass),
                inertia_fluid=moments(inertia, ac(outputs["fluid"][t])),
                inertia_boris=moments(inertia, ac(outputs["boris"][t])),
                inertia_cap=moments(ac(obs["cap"][t]), mass),
                inertia_stokes=moments(ac(obs["stokes"][t]), mass),
                inertia_to_cap_rate=moments(dcap, dmass),
                pressure_rate=moments(dpress, rate),
                pressure_rate_reverse=moments(dpress, -rate),
                pressure_rate_convergence=moments(rate, ac(outputs["coarse_rate"][t][1:-1])),
                pressure_to_cap_rate=moments(dcap, rate),
                combined_cap_rate=moments(dcap, dpred),
                combined_stokes_rate=moments(derivative(obs["stokes"][t]), dpred),
                reversed_cap_rate=moments(dcap, -dpred),
                target_cap_rms_A_s=np.sqrt(np.mean(dcap**2, axis=(0, 2))).tolist(),
                inertia_rms_A=np.sqrt(np.mean(inertia**2, axis=(0, 2))).tolist(),
                cap_rms_A=np.sqrt(np.mean(ac(obs["cap"][t]) ** 2, axis=(0, 2))).tolist(),
            )
        result[label] = group
    return result


def compute():
    """Compare with independent pressure and current measurements."""
    common, differential = voltages()
    data = np.load(ROOT / "budget.npy")
    assert data.shape == (358, 8, 6, len(TERMS))
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        grid = geometry(files)
        state, _ = sample(files, 1099, ("Bx", "By", "Bz", "D"))
        pol = np.stack(
            [
                polarization(grid, i, band, common.shape[1:], state)
                for i in (3, 8)
                for band in BANDS
            ]
        )

    def apply(voltage):
        dv = gradients((voltage[2:] - voltage[:-2]) / (2 * STEP))
        return (dv.reshape(len(dv), -1) @ pol.reshape(-1, dv[0].size).T).reshape(len(dv), 8, 2, 6)

    result = apply(common)
    field = Volume(DATA, 1099)
    cuts = np.median(np.linalg.norm(grid[2][[3, 8]], axis=-1), axis=1) / field.re
    d = gradients(common[1:-1]).reshape(len(data), -1)

    def rates(n, nphi, quad):
        pressure = np.stack(
            [
                pressure_rate(field, cut, band, common.shape[1:], n, nphi, quad)
                for cut in cuts
                for band in BANDS
            ]
        )
        return (d @ pressure.reshape(-1, d.shape[-1]).T).reshape(len(data), 8, 6)

    outputs = dict(
        pressure_rate=rates(96, 180, 40),
        coarse_rate=rates(48, 90, 20),
        fluid=result[:, :, 0],
        boris=result[:, :, 1],
        differential=apply(differential).sum(axis=2),
    )
    np.savez_compressed(ROOT / "map.npz", **outputs)
    metrics = dict(
        columns=["relative_error", "norm_ratio", "cosine"],
        cuts_RE=cuts.tolist(),
        bands=BANDS,
        diagnostics=compare(data, outputs),
    )
    (ROOT / "map.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    for t in (0, 100):
        q = metrics["diagnostics"]["all"][t]
        for name in ("inertia", "pressure_rate", "combined_cap_rate", "pressure_rate_convergence"):
            print(t, name, np.round(np.array(q[name])[:4], 4))


if __name__ == "__main__":
    compute()
