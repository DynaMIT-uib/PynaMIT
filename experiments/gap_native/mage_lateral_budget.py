"""Weak current balance in the 2011 Dong GAMERA volume.

Use SM Cartesian components in SI and the native x-axis grid.
The cap normal points away from Earth, into the exterior. A test
potential W is constant on analytic dipole lines. The signed pair
current satisfies integral W J_n dA = -integral J dot grad W dV.
Only the part perpendicular to the dipole contributes. For the
actual B the parallel leakage is evaluated separately.
"""

import json
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import mu_0
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix

from experiments.gap_native.mage_return import sections
from experiments.gap_native.mage_return_paths import Volume

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-exchange-2026-12-26"
DATA = Path.home() / "Gamera_Dong"
# Dong volt-019.out and GAMERA file attributes.
B_UNIT = 4.581030371715e-9
CA = 1.0e6
RHO_UNIT = 1.67e-21
BANDS = ((2.25, 4.5), (3.0, 6.0), (4.0, 7.5), (5.5, 9.25))
TERMS = ("cap", "stokes", "volume", "leak", "pressure", "advection", "local", "boris")


def dot(a, b):
    """Cartesian inner product along the trailing axis."""
    return np.einsum("...i,...i->...", a, b)


def dipole_modes(xyz, re, band, order=3):
    """Return W and its analytic gradient in reciprocal metres.

    A compact sin^2 envelope in dipole L multiplies the first
    longitudinal sine and cosine pairs. Outside this range return
    zero, including near the axis. No division by the radial field.
    """
    L, phi, gradients = labels(xyz, re)
    lower, upper = band
    u = np.clip((L - lower) / (upper - lower), 0, 1)
    amp = np.sin(np.pi * u) ** 2
    amp[(u == 0) | (u == 1)] = 0
    d = np.pi * np.sin(2 * np.pi * u) / (upper - lower)
    d[amp == 0] = 0
    gL, gphi = gradients[:, 0], gradients[:, 1]
    m = np.arange(1, order + 1)
    phase = phi[:, None] * m
    f = np.concatenate((np.cos(phase), np.sin(phase)), axis=1)
    fp = np.concatenate((-m * np.sin(phase), m * np.cos(phase)), axis=1)
    return amp[:, None] * f, (d[:, None] * f)[:, :, None] * gL[:, None] + (amp[:, None] * fp)[
        :, :, None
    ] * gphi[:, None]


def geometry(files):
    """Read the two innermost radial blocks of the Dong grid."""
    xy = np.empty((49, 97, 2))
    back = np.empty((48, 96, 128, 3), dtype=np.float32)
    for k, f in enumerate(files):
        i, j = divmod(k, 4)
        a, b = 24 * i, 24 * j
        if f"_{i:04}_{j:04}_0000.gam." not in f.filename or f.attrs["UnitsID"] != b"EARTH":
            raise ValueError("Expected the 2011 GAMERA grid.")
        g = f["Step#1099"]
        for field, unit in (
            ("Jx", b"CODE"),
            ("Bx", b"nT"),
            ("P", b"nPa"),
            ("D", b"#/cc"),
            ("Vx", b"km/s"),
        ):
            if g[field].attrs["Units"] != unit:
                raise ValueError(f"Unexpected {field} units.")
        xy[a : a + 25, b : b + 25] = np.stack([f[q][0].T for q in "XY"], axis=-1)
        for c in range(3):
            back[a : a + 24, b : b + 24, :, c] = f["B" + "xyz"[c] + "0"][:].T
    re = files[0].attrs["tScl"] * 1e5
    xy *= re
    center = (xy[:-1, :-1] + xy[:-1, 1:] + xy[1:, :-1] + xy[1:, 1:]) / 4
    dx, dy = np.gradient(center, axis=(0, 1))
    det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    if np.any(det <= 0) or np.linalg.norm(xy[-1], axis=-1).min() < 9.4 * re:
        raise ValueError("Volume must contain the complete test functions.")
    inv = np.linalg.inv(np.stack((dx, dy), axis=-2))
    nk = 128
    angle = (np.arange(nk) + 0.5) * (2 * np.pi / nk)
    c, s = np.cos(angle), np.sin(angle)
    x, t = center.transpose(2, 0, 1)
    xyz = np.stack(np.broadcast_arrays(x[..., None], t[..., None] * c, t[..., None] * s), axis=-1)
    dvol = det * t * (2 * np.pi / nk)
    return re, back, xy, xyz, inv, dvol, c, s


def sample(files, step, fields):
    """Native cells, file units, i-j-k-component order."""
    out = np.empty((48, 96, 128, len(fields)), dtype=np.float32)
    for k, f in enumerate(files):
        i, j = divmod(k, 4)
        g = f[f"Step#{step}"]
        if k == 0:
            time = g.attrs["time"]
        if time != g.attrs["time"]:
            raise ValueError("Tiles must have identical sample times.")
        for q, field in enumerate(fields):
            out[24 * i : 24 * i + 24, 24 * j : 24 * j + 24, :, q] = g[field][:].T
    return out, time


def gradient(a, inv, t, c, s):
    """Physical gradient on the curvilinear x-axis grid."""
    ai, aj = np.gradient(a, axis=(0, 1))
    gx = inv[..., 0, 0, None] * ai + inv[..., 0, 1, None] * aj
    gt = inv[..., 1, 0, None] * ai + inv[..., 1, 1, None] * aj
    ga = (np.roll(a, -1, axis=2) - np.roll(a, 1, axis=2)) * (len(c) / (4 * np.pi)) / t
    return np.stack((gx, gt * c - ga * s, gt * s + ga * c), axis=-1)


def currents(B, J, gradp, rho, adv, acceleration, ca):
    """Split current in A/m^2 using the transverse momentum balance.

    The magnetic mass multiplies the local velocity derivative.
    Its coefficient follows from the bulk CellBoris update.
    """
    b2 = dot(B, B)
    b = B / b2[..., None]
    along = b * dot(J, B)[..., None]
    pressure = np.cross(b, gradp)
    advection = np.cross(b, adv) * rho[..., None]
    w = np.cross(b, acceleration)
    local = w * rho[..., None]
    boris = w * (b2 / (mu_0 * ca**2))[..., None]
    return np.stack((J, along, pressure, advection, local, boris), axis=-1)


def weights(grid, face, band):
    """Positive radial face area vector and compact volume moments."""
    re, _, xy, xyz, _, dvol, c, s = grid
    left, right = xy[face, :-1], xy[face, 1:]
    x, t = ((left + right) / 2).T
    dx, dt = (right - left).T
    position = np.stack(np.broadcast_arrays(x[:, None], t[:, None] * c, t[:, None] * s), axis=-1)
    area = np.stack(np.broadcast_arrays(dt[:, None], -dx[:, None] * c, -dx[:, None] * s), axis=-1)
    area *= t[:, None, None] * (2 * np.pi / len(c))
    w, grad = dipole_modes(position.reshape(-1, 3), re, band)
    cap = (w[:, :, None] * area.reshape(-1, 1, 3)).transpose(1, 0, 2).reshape(w.shape[1], -1)
    stokes = (
        np.cross(grad, area.reshape(-1, 1, 3)).transpose(1, 0, 2).reshape(w.shape[1], -1) / mu_0
    )
    x, y, z = np.moveaxis(xyz, -1, 0)
    L = (x * x + y * y + z * z) ** 1.5 / ((x * x + y * y) * re)
    mask = (L > band[0]) & (L < band[1])
    mask[:face] = False
    rows = np.flatnonzero(mask)
    _, grad = dipole_modes(xyz[mask], re, band)
    v = -grad * np.broadcast_to(dvol[..., None], mask.shape)[mask, None, None]
    return (
        face,
        cap,
        stokes,
        rows,
        np.ascontiguousarray(v.transpose(1, 0, 2).reshape(w.shape[1], -1)),
    )


def evaluate(grid, tests, state, accel):
    """Compare cap fluxes and weighted lateral currents."""
    re, back, _, xyz, inv, _, c, s = grid
    B = state[..., 0:3] * 1e-9
    J = state[..., 3:6] * (B_UNIT / (mu_0 * re))
    rho = state[..., 6] * RHO_UNIT
    vel = state[..., 8:11] * 1e3
    t = np.hypot(xyz[..., 1], xyz[..., 2])
    gradp = gradient(state[..., 7] * 1e-9, inv, t, c, s)
    adv = np.stack([dot(vel, gradient(vel[..., d], inv, t, c, s)) for d in range(3)], axis=-1)
    split = currents(B, J, gradp, rho, adv, accel, CA).reshape(-1, 3, 6)
    moments = []
    for i, cap, stokes, rows, volume in tests:
        flux = cap @ J[i - 1 : i + 1].mean(axis=0).ravel()
        amp = stokes @ (
            (state[i - 1 : i + 1, ..., :3] - back[i - 1 : i + 1]).mean(axis=0).ravel() * 1e-9
        )
        integral = volume @ split[rows].reshape(-1, 6)
        moments.append(np.column_stack((flux, amp, integral)))
    return np.array(moments)


def extract(steps):
    """Sample central accelerations at selected frames."""
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        grid = geometry(files)
        tests = [weights(grid, face, band) for face in (3, 8) for band in BANDS]
        out = []
        fields = ("Bx", "By", "Bz", "Jx", "Jy", "Jz", "D", "P", "Vx", "Vy", "Vz")
        old, t0 = sample(files, steps[0] - 1, fields[-3:])
        state, t = sample(files, steps[0], fields)
        for step in steps:
            new, t1 = sample(files, step + 1, fields)
            if abs(t1 - t0 - 20) > 0.1 or abs(t - t0 - 10) > 0.1:
                raise ValueError("Check snapshot cadence.")
            out.append(evaluate(grid, tests, state, (new[..., 8:] - old) * (1e3 / (t1 - t0))))
            old, t0 = state[..., 8:], t
            state, t = new, t1
            if len(out) % 10 == 0:
                print("Processed", len(out), flush=True)
        return np.array(out)


def labels(xyz, re):
    """Dipole L, longitude, and their gradients in inverse metres."""
    x, y, _ = xyz.T
    r2 = dot(xyz, xyz)
    h2 = np.maximum(x * x + y * y, np.finfo(float).eps)
    L = r2**1.5 / (re * h2)
    zero = np.zeros(len(L))
    gL = L[:, None] * (3 * xyz / r2[:, None] - 2 * np.stack((x, y, zero), axis=1) / h2[:, None])
    gphi = np.stack((-y, x, zero), axis=1) / h2[:, None]
    return L, np.arctan2(y, x), np.stack((gL, gphi), axis=1)


def shell_pullback(xy, nk, L, phi, sign):
    """Bilinear weights from one native cap to dipole labels.

    The inner face is slightly aspherical. Iterate the intersection
    angle on that face. The azimuth about x is periodic.
    """
    axis = np.arctan2(xy[:, 1], xy[:, 0])
    angles = np.arange(len(xy))
    radii = np.linalg.norm(xy, axis=1)
    r = radii.mean()
    for _ in range(6):
        coslat = np.sqrt(np.minimum(r / L, 1))
        chi = np.arccos(np.cos(phi) * coslat)
        y = np.interp(chi, axis, angles)
        r = np.interp(chi, axis, radii)
    az = np.arctan2(sign * np.sqrt(1 - coslat**2), np.sin(phi) * coslat)
    k = az * nk / (2 * np.pi) - 0.5
    jj = np.minimum(y.astype(int), len(xy) - 2)
    kk = np.floor(k).astype(int)
    a = y - jj
    b = k - kk
    weights = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b), axis=1)
    ind = np.stack(
        (
            jj * nk + kk % nk,
            (jj + 1) * nk + kk % nk,
            jj * nk + (kk + 1) % nk,
            (jj + 1) * nk + (kk + 1) % nk,
        ),
        axis=1,
    )
    return csr_matrix(
        (weights.ravel(), ind.ravel(), np.arange(len(L) + 1) * 4), shape=(len(L), len(xy) * nk)
    )


def frozen_operators(grid, test, rho, Bf):
    """Velocity moments in a fixed 1099 plasma or a rigid dipole.

    Map u to the electric one-form B x u and apply the weak
    polarization projection. A derivative in time then gives the
    modal current. The shell-only control assumes mapped voltage
    on the whole closed path, equally averaging both ends.
    """
    re, back, xy, xyz, _, _, c, s = grid
    face, _, _, rows, volume = test
    mass = rho.ravel()[rows]
    x = xyz.reshape(-1, 3)[rows]
    L, phi, grad = labels(x, re)
    W = volume.reshape(len(volume), -1, 3)
    b = back.reshape(-1, 3)[rows] * 1e-9
    bf = Bf.reshape(-1, 3)[rows]

    def inertia(field):
        return mass / dot(field, field) + 1 / (mu_0 * CA**2)

    weight = W * inertia(b)[None, :, None]
    vol = np.cross(weight, b)
    measured = np.cross(W * inertia(bf)[None, :, None], bf)
    work = np.einsum("mij,ikj->imk", weight, grad)
    mid = (xy[face, :-1] + xy[face, 1:]) / 2
    pull = (
        shell_pullback(mid / re, len(c), L, phi, 1) + shell_pullback(mid / re, len(c), L, phi, -1)
    ) / 2
    G = (pull.T @ work.reshape(len(x), -1)).reshape(-1, len(W), 2)
    a, t = mid.T
    cap = np.stack(np.broadcast_arrays(a[:, None], t[:, None] * c, t[:, None] * s), axis=-1)
    g = labels(cap.reshape(-1, 3), re)[2]
    dual = g / dot(g, g)[..., None]
    B = back[face - 1 : face + 1].mean(axis=0).reshape(-1, 3) * 1e-9
    shell = np.einsum("imk,ikj->mij", G, np.cross(dual, B[:, None]))
    return (
        face,
        rows,
        np.vstack((measured, vol)).reshape(2 * len(W), -1),
        shell.reshape(len(W), -1),
    )


def frozen():
    """Repeat the time-dependent projection with frozen coefficients."""
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        grid = geometry(files)
        state, _ = sample(files, 1099, ("D", "Bx", "By", "Bz"))
        ops = [
            frozen_operators(
                grid, weights(grid, face, band), state[..., 0] * RHO_UNIT, state[..., 1:] * 1e-9
            )
            for face in (3, 8)
            for band in BANDS
        ]
        out = []
        times = []
        for step in range(1099, 1459):
            vel, t = sample(files, step, ("Vx", "Vy", "Vz"))
            vel *= 1e3
            times.append(t)
            row = []
            for i, indices, vol, shell in ops:
                s = shell @ vel[i - 1 : i + 1].mean(axis=0).ravel()
                q = vol @ vel.reshape(-1, 3)[indices].ravel()
                row.append(np.column_stack((*np.split(q, 2), s)))
            out.append(row)
        times = np.array(times)
        out = np.array(out)
        return (out[2:] - out[:-2]) / (times[2:] - times[:-2])[:, None, None, None]


def kernels(tau, Y, count, horizon=60):
    """Vectorized interval return of two independent power waves.

    Uniform 10 s bins, retaining lag zero. Compress using the
    polarization and magnetic moments of each path. Launch axis is
    last. Compare against interval_kernel on individual lines.
    """
    dt, layer = sections(tau, Y, count)
    y = np.column_stack((Y[:, 0], layer, Y[:, -1])).T
    left, right = y[:-1], y[1:]
    r = ((left - right) / (left + right))[..., None]
    h = (2 * np.sqrt(left * right) / (left + right))[..., None]
    positive = np.zeros((*r.shape[:2], 2))
    negative = np.zeros_like(positive)
    positive[0, :, 0] = 1
    negative[-1, :, 1] = 1
    tick = dt[:, 0] / 10
    out = np.zeros((horizon, len(tick), 2, 2))
    for j in range(int(np.ceil(horizon / tick.min()))):
        a = r * positive + h * negative
        b = h * positive - r * negative
        pulse = np.stack((a[0], b[-1]), axis=1)
        positive[1:] = b[:-1]
        negative[:-1] = a[1:]
        positive[0] = negative[-1] = 0
        lag = tick * j
        i = lag.astype(int)
        for k in (i, i + 1):
            p = np.flatnonzero(k < horizon)
            out[k[p], p] += pulse[p] * (1 - abs(lag - k)[p, None, None])
    return out


def incident(grid):
    """Electric and magnetic transverse data at the index 3 shell.

    Use the instantaneous shell velocity and split magnetic field.
    Project the linearized ideal field B0 x v on the basis dL,dphi.
    Project the transverse magnetic perturbation separately.
    """
    re, back, xy, _, _, _, c, s = grid
    mid = (xy[3, :-1] + xy[3, 1:]) / 2
    x, t = mid.T
    xyz = np.stack(np.broadcast_arrays(x[:, None], t[:, None] * c, t[:, None] * s), axis=-1)
    g = labels(xyz.reshape(-1, 3), re)[2]
    dual = g / dot(g, g)[..., None]
    field = back[2:4].mean(axis=0).reshape(-1, 3) * 1e-9
    magnetic = np.cross(dual, field[:, None])
    basis = magnetic / np.linalg.norm(field, axis=-1)[:, None, None]
    words = ("Vx", "Vy", "Vz", "Bx", "By", "Bz")
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:4]
        ]
        tile = np.empty((96, 128, 6))
        result = []
        for step in range(1099, 1459):
            for k, f in enumerate(files):
                group = f[f"Step#{step}"]
                for j, name in enumerate(words):
                    tile[k * 24 : k * 24 + 24, :, j] = group[name][:, :, 2:4].mean(axis=-1).T
            vals = tile.reshape(-1, 6)
            e = np.einsum("ijk,ik->ij", magnetic, vals[:, :3] * 1e3)
            m = np.einsum("ijk,ik->ij", basis, vals[:, 3:] * 1e-9 - field)
            result.append(np.column_stack((e, m)))
    return np.array(result)


def profile(v, grid, record, band, nL, nphi):
    """Frozen dipole profiles from one native cut to its conjugate."""
    re, _, xy, _, _, _, c, _ = grid
    lo, hi = band
    L, phi = np.meshgrid(
        lo + (np.arange(nL) + 0.5) * (hi - lo) / nL, (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    )
    L, phi = L.ravel(), phi.ravel()
    area = (hi - lo) / nL * 2 * np.pi / nphi
    mid = (xy[3, :-1] + xy[3, 1:]) / (2 * re)
    pull = [shell_pullback(mid, len(c), L, phi, sign) for sign in (1, -1)]
    rc = pull[0] @ np.repeat(np.linalg.norm(mid, axis=-1), len(c))
    lam = np.arccos(np.sqrt(rc / L))[:, None] * np.linspace(1, -1, 129)
    r = L[:, None] * np.cos(lam) ** 2
    x = r * np.cos(lam) * np.cos(phi[:, None])
    y = r * np.cos(lam) * np.sin(phi[:, None])
    z = r * np.sin(lam)
    xyz = np.stack((x, y, z), axis=-1)
    plasma = np.concatenate(
        [v.values(piece, full=True) for piece in np.array_split(xyz.reshape(-1, 3), 8)]
    ).reshape((*r.shape, 8))
    density = plasma[..., 3] * RHO_UNIT
    B = abs(v.moment) * 1e-9 * np.sqrt(1 + 3 * np.sin(lam) ** 2) / r**3
    slow = np.sqrt(mu_0 * density / B**2 + 1 / CA**2)
    # Label area dL dphi carries flux |M| R_E² / L².
    flux = abs(v.moment) * 1e-9 * re**2 / L**2
    ds = np.linalg.norm(np.diff(xyz, axis=1), axis=-1) * re
    tau = np.cumsum(ds * (slow[:, 1:] + slow[:, :-1]) / 2, axis=1)
    tau = np.column_stack((np.zeros(len(L)), tau))
    g = labels(xyz.reshape(-1, 3) * re, re)[2].reshape((*r.shape, 2, 3))
    Y = dot(g, g) * (slow * flux[:, None] / (mu_0 * B))[..., None]
    _, grad = dipole_modes(xyz[:, 0] * re, re, band)
    dW = np.einsum("imj,ikj->imk", grad, g[:, 0] / dot(g[:, 0], g[:, 0])[..., None])
    obs = np.stack(
        [
            (p @ record.transpose(1, 0, 2).reshape(p.shape[1], -1)).reshape(len(L), len(record), 4)
            for p in pull
        ],
        axis=2,
    ).transpose(1, 0, 2, 3)
    e, m = obs[..., :2], obs[..., 2:]
    diff = m * np.array([1, -1])[None, None, :, None] / slow[None, :, [0, -1], None]
    return dict(
        tau=tau,
        Y=Y,
        dW=area * dW,
        e=e,
        diff=diff,
        L=L,
        phi=phi,
        rc=rc,
        area=area,
        B_T=B,
        F=flux,
        rho_kg_m3=density,
        ds_m=ds,
        lambda_rad=lam,
        xyz_m=xyz * re,
        pressure_Pa=plasma[..., 4] * 1e-9,
        B_mhd_T=plasma[..., :3] * 1e-9,
    )


def respond(tau, Y, dW, e, diff, count, horizon):
    """Band current moments from each transverse polarization.

    Compare measured launch, incoming signal and returned waves.
    For a voltage gradient test dW, q = -dW.(I_N + I_S) in A.
    """
    ends = np.sqrt(Y[:, [0, -1]])
    launch = (e + diff) / 2 * ends
    ret = (e - diff) / 2 * ends
    K = kernels(tau, Y, count, horizon)
    gain = np.einsum("trij,ri->trj", K, ends)
    causal = fftconvolve(launch, gain, axes=0)[: len(e)].sum(axis=2)
    prompt = (launch * gain[0]).sum(axis=2)
    sent = -(launch * ends).sum(axis=2)
    measured = (ret * ends).sum(axis=2)
    delayed = []
    transit = tau[:, -1] / 10
    for lag in (transit, np.random.default_rng(425).permutation(transit), transit + 1):
        k = lag.astype(int)
        assert k.min() >= 1
        j = np.arange(len(e))[:, None] - k
        r = np.arange(len(k))
        opposite = (launch[..., ::-1] * ends).sum(axis=-1)
        a = np.where(j >= 0, opposite[j, r], 0)
        b = np.where(j >= 1, opposite[j - 1, r], 0)
        delayed.append(a * (1 - (lag - k)) + b * (lag - k))
    return np.stack([a @ dW for a in (sent, measured, causal, prompt, *delayed)], axis=-1)


def lines(nL, nphi, count, horizon=60, save_inputs=False):
    """Read the shell time series once and return current moments."""
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        grid = geometry(files)
        record = incident(grid)
    v = Volume(DATA, 1099)
    output = []
    inputs = []
    for band in BANDS[:2]:
        line = profile(v, grid, record, band, nL, nphi)
        tau, Y, dW, e, diff = (line[k] for k in ("tau", "Y", "dW", "e", "diff"))
        if save_inputs:
            inputs.append(line)
        parts = [
            respond(tau, Y[..., i], dW[..., i], e[..., i], diff[..., i], count, horizon)
            for i in range(2)
        ]
        output.append(np.stack(parts, axis=-1))
        print(band, np.percentile(tau[:, -1], [0, 50, 100]), flush=True)
    if save_inputs:
        data = {key: np.stack([row[key] for row in inputs]) for key in inputs[0]}
        tmp = ROOT / "budget-inputs-new.npz"
        np.savez_compressed(tmp, **data)
        tmp.replace(ROOT / "budget-inputs.npz")
    return np.stack(output, axis=1)


def force_scores(a):
    """Force-channel errors relative to total transverse exchange."""
    cap, stokes, volume, leak, p, adv, u, b, freeze, dipole, mapped = np.moveaxis(a, -1, 0)
    q = volume - leak
    model = p + adv + u + b
    norm = np.linalg.norm

    def relative(x):
        return float(norm(x) / norm(q))

    return dict(
        rms_A=float(norm(q) / np.sqrt(q.size)),
        cap_consistency=relative(cap - volume),
        stokes_consistency=relative(stokes - volume),
        parallel_leakage=relative(leak),
        pressure_size=relative(p),
        advection_size=relative(adv),
        material_size=relative(u),
        boris_size=relative(b),
        pressure_error=relative(q - p),
        fluid_error=relative(q - p - adv - u),
        full_error=relative(q - model),
        cosine=float(np.sum(q * model) / (norm(q) * norm(model))),
        polarization_error=relative(q - u - b),
        frozen_error=relative(q - freeze),
        dipole_error=relative(q - dipole),
        instant_map_error=relative(q - mapped),
    )


def forecast_scores(a, lines):
    """One-step change prediction, with persistence and timing controls.

    The archive begins at step 1099. Centered derivatives span
    1100 through 1457, and changes start at 1101. Use the last
    179 changes for evaluation, beginning at 1279. Only past
    launches enter the one-step prediction. No fitted gain.
    """
    cap, stokes, volume, leak = np.moveaxis(np.diff(a, axis=0), -1, 0)[:4]
    q = volume - leak
    sent, incoming, returned, prompt, delay, wrong, late = np.moveaxis(
        np.diff(lines[1:-1].sum(axis=-1), axis=0), -1, 0
    )
    pred = returned - prompt
    train = slice(60, 178)
    test = slice(178, None)
    norm = np.linalg.norm

    def error(x, y, ix=test):
        return float(norm((x - y)[ix]) / norm(y[ix]))

    def autoregression(delta):
        # The same six parameters serve all six real angular modes.
        lag = np.stack([np.roll(delta, j, axis=0) for j in range(1, 7)], axis=-1)
        coefficients = np.linalg.lstsq(
            lag[train].reshape(-1, 6), delta[train].ravel(), rcond=None
        )[0]
        return lag @ coefficients

    summary = dict(
        launch_and_measured=error(sent + incoming, q),
        same_bin_launch_and_return=error(sent + returned, q),
        volume_forecast=error(pred, volume),
        stokes_forecast=error(pred, stokes),
        cap_forecast=error(pred, cap),
    )
    for key, target in (("transverse", q), ("incoming", incoming)):
        score = dict(
            past=error(pred, target),
            delay=error(delay, target),
            shuffled=error(wrong, target),
            late=error(late, target),
            sign_reversed=error(-pred, target),
            blocks=[error(pred, target, slice(i, i + 30)) for i in range(178, len(target), 30)],
            by_order=[error(pred[:, [j, j + 3]], target[:, [j, j + 3]]) for j in range(3)],
        )
        for name, x in (
            ("no_return", 0),
            ("past", pred),
            ("delay", delay),
            ("shuffled", wrong),
            ("late", late),
        ):
            score["ar6_" + name] = error(x + autoregression(target - x), target)
        summary[key] = score
    return summary


def summarize():
    """Compute the same diagnostics for both faces and all bands."""
    raw = np.load(ROOT / "budget.npy")
    frozen_data = np.load(ROOT / "budget-frozen.npy")
    data = np.concatenate((raw, frozen_data), axis=-1)
    summary = dict(steps=[1100, 1457], bands=BANDS, faces=[3, 8], terms=TERMS, forces={}, waves={})
    for i in range(8):
        stats = {}
        for label, sl in (
            ("all", slice(None)),
            ("early", slice(0, 179)),
            ("late", slice(179, None)),
        ):
            a = data[sl, i]
            stats[label] = {"absolute": force_scores(a)}
            for lag in (1, 6, 12, 30, 60):
                stats[label][str(10 * lag) + "s"] = force_scores(a[lag:] - a[:-lag])
        summary["forces"][i] = stats
    for name in ("8", "32", "fine", "long"):
        y = np.load(ROOT / f"budget-lines-{name}.npy")
        summary["waves"][name] = [forecast_scores(data[:, j], y[:, j]) for j in range(2)]
    (ROOT / "budget.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    """Reproduce all diagnostics from the Dong archive."""
    ROOT.mkdir(parents=True, exist_ok=True)
    np.save(ROOT / "budget.npy", extract(range(1100, 1458)))
    np.save(ROOT / "budget-frozen.npy", frozen())
    for name, nL, nphi, layers, horizon in (
        ("8", 16, 48, 8, 60),
        ("32", 16, 48, 32, 60),
        ("fine", 32, 96, 32, 60),
        ("long", 16, 48, 32, 120),
    ):
        results = lines(nL, nphi, layers, horizon, save_inputs=name == "32")
        np.save(ROOT / f"budget-lines-{name}.npy", results)
    summarize()


if __name__ == "__main__":
    main()
