"""Test the separated shear and fast boundary on the Dong archive.

The two-component launch and incoming fields must use the jump
relative to the decaying continuation of the measured normal field.
Forecast changes from strictly earlier launches on a fixed mask.
All spatial operators and delays use the mesh and step 1099 only.
This is a CPU archive diagnostic. No fitted response or gains.
"""

import json
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.constants import c as lightspeed
from scipy.constants import mu_0
from scipy.linalg import eigh, solve
from scipy.signal import fftconvolve
from scipy.special import j1

from experiments.gap_native.mage_lateral_budget import (
    BANDS,
    CA,
    DATA,
    geometry,
    labels,
    shell_pullback,
)
from experiments.gap_native.mage_lateral_budget import ROOT as INPUT
from experiments.gap_native.mage_return_observed import transmission
from pynamit.simulation.electrodynamics.gap_volume import _basis_values

ROOT = Path(__file__).resolve().parents[2] / "output/gap-convergence-2026-12-27/mage"
STEP = 10.0


def shell():
    """Read the normal field in T on the complete native face 3."""
    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        re, back, xy, _, _, _, c, s = geometry(files)
        mid = (xy[3, :-1] + xy[3, 1:]) / 2
        x, t = mid.T
        dx, dt = np.diff(xy[3], axis=0).T
        xyz = np.stack(np.broadcast_arrays(x[:, None], t[:, None] * c, t[:, None] * s), axis=-1)
        normal = np.stack(
            np.broadcast_arrays(dt[:, None], -dx[:, None] * c, -dx[:, None] * s), axis=-1
        )
        area = np.linalg.norm(normal, axis=-1)
        normal /= area[..., None]
        area *= t[:, None] * 2 * np.pi / len(c)
        field = back[2:4].mean(axis=0).astype(float)
        values = np.empty_like(field)
        db, times = [], []
        for index in range(1099, 1459):
            time = files[0][f"Step#{index}"].attrs["time"]
            times.append(time)
            for block, f in enumerate(files[:4]):
                g = f[f"Step#{index}"]
                if g.attrs["time"] != time:
                    raise ValueError("GAMERA timestamps disagree.")
                for i, name in enumerate(("Bx", "By", "Bz")):
                    values[24 * block : 24 * block + 24, :, i] = g[name][:, :, 2:4].mean(axis=-1).T
            db.append((values - field).reshape(-1, 3) * 1e-9)
        np.testing.assert_allclose(np.diff(times), STEP, atol=0.04)
    xyz = xyz.reshape(-1, 3)
    g = labels(xyz, re)[2]
    normal = normal.reshape(-1, 3)
    db = np.stack(db)
    bn = np.einsum("ni,tni->tn", normal, db)
    jacobian = abs(np.sum(np.cross(g[:, 0], g[:, 1]) * normal, axis=1))
    return dict(
        xyz=xyz,
        normal=normal,
        area=area.ravel(),
        bn=bn,
        db=db,
        mid=mid / re,
        nk=len(c),
        basis=np.cross(normal[:, None], g) / mu_0,
        jac=jacobian,
    )


def vacuum_modes(xyz, degree):
    """Cartesian gradient-field columns on an aspherical cut.

    The trial field of each degree n has radial harmonic Y and
    tangent -grad_Ω Y/(n+1), both scaling as r^(-n-2).
    """
    r = np.linalg.norm(xyz, axis=1)
    er = xyz / r[:, None]
    phi = np.arctan2(er[:, 1], er[:, 0])
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros(len(phi))), axis=1)
    south = np.cross(east, er)
    basis = SHBasis(degree, degree)
    grid = SphericalGrid(theta=np.degrees(np.arccos(er[:, 2])), phi=np.degrees(phi))
    y, grad = _basis_values(basis, grid)
    n = np.asarray(basis.n)
    tang = south[..., None] * grad[0][:, None] + east[..., None] * grad[1][:, None]
    return (er[..., None] * y[:, None] - tang / (n + 1)) * (r.mean() / r[:, None, None]) ** (n + 2)


def vacuum_trace(mesh, degree):
    """Fit the decaying exterior to the normal field only.

    Return the two tangential tractions on the native grid,
    expressed as ∇a ⋅ ((B−B_vac) × n)/μ₀ in A/m².
    """
    db = mesh["db"]
    if not degree:
        return np.einsum("nik,tnk->nit", mesh["basis"], db), 1.0
    field = vacuum_modes(mesh["xyz"], degree)
    matrix = np.einsum("nij,ni->nj", field, mesh["normal"])
    dual = matrix.T * mesh["area"]
    coef = solve(dual @ matrix, dual @ mesh["bn"].T, assume_a="pos")
    residual = mesh["bn"].T - matrix @ coef
    w = np.sqrt(mesh["area"])[:, None]

    def norm(x):
        return np.linalg.norm(w * np.diff(x[:, 179:], axis=1))

    error = norm(residual) / norm(mesh["bn"].T)
    trace = np.einsum("nik,nkj->nij", mesh["basis"], field)
    total = np.einsum("nik,tnk->nit", mesh["basis"], db)
    return total - trace @ coef, error


def currents(mesh, band, trace):
    """Sample the upward two-component current in A per dL dφ."""
    L, phi = band["L"], band["phi"]
    samples = []
    for sign in (1, -1):
        pull = shell_pullback(mesh["mid"], mesh["nk"], L, phi, sign)
        p = (pull @ trace.reshape(len(trace), -1)).reshape(len(L), 2, -1)
        sample = p / (pull @ mesh["jac"])[:, None, None]
        samples.append(sample.transpose(2, 0, 1))
    return np.stack(samples, axis=2)


def channels(data, bounds, profiles, order):
    """Rotational traces supported on a fixed dipole L interval.

    The stream h vanishes with its slope at both edges. Its curl
    in label coordinates is J=(∂φ h,-∂L h). The stiffness norm
    uses Jᵀ Y⁻¹ J. The mass weight μ₀ A/v gives (v k)² for the
    generalized eigenvalues on a uniform transverse plane.
    """
    L, phi = data["L"], data["phi"]
    lo, hi = bounds
    z = np.pi * (L - lo) / (hi - lo)
    phases = np.arange(order + 1)[None, :] * phi[:, None]
    f = np.hstack((np.cos(phases), np.sin(phases[:, 1:])))
    fp = np.hstack(
        (-np.sin(phases) * np.arange(order + 1), np.cos(phases[:, 1:]) * np.arange(1, order + 1))
    )
    h, j = [], []
    for p in range(profiles):
        value = np.sin(z) ** 2 * np.cos(p * z)
        slope = (
            (np.sin(2 * z) * np.cos(p * z) - p * np.sin(z) ** 2 * np.sin(p * z))
            * np.pi
            / (hi - lo)
        )
        h.append(value[:, None] * f)
        j.append(np.stack((value[:, None] * fp, -slope[:, None] * f), axis=1))
    h = np.hstack(h)
    j = np.concatenate(j, axis=2)
    end = np.array([0, -1])
    B = data["B_T"][:, end]
    # Match the Boris inertia used for the archived wave reference.
    slow = np.sqrt(mu_0 * data["rho_kg_m3"][:, end] / B**2 + 1 / CA**2)
    area = data["F"][:, None] / B
    Y = data["Y"][:, end]
    basis, omega = [], []
    for i in range(2):
        u = (j / np.sqrt(Y[:, i, :, None])).reshape(len(L) * 2, -1)
        mass = h.T @ ((mu_0 * area[:, i] * slow[:, i])[:, None] * h)
        freq2, w = eigh(u.T @ u, mass)
        freq = np.sqrt(freq2)
        basis.append((u @ (w / freq)).reshape(len(L), 2, -1))
        omega.append(freq)
    # Equal label weights cancel in these projections.
    return np.stack(basis, axis=1), np.stack(omega)


def fast_kernel(omega, count):
    """Integrate J₁(ωt)/t against the triangular interpolation hats.

    The exact Laplace transform is (sqrt(s²+ω²)−s)/ω, the
    reflection (1−y)/(1+y) of the vacuum-subtracted fast jump.
    Lag zero multiplies the unknown present launch and is excluded
    from all past-only forecasts.
    """
    nodes, w = np.polynomial.legendre.leggauss(16)
    u = (nodes + 1) / 2
    t = (np.arange(count)[:, None] + u) * STEP
    values = j1(t[..., None, None] * omega) / t[..., None, None]
    out = np.einsum("tijk,i->tjk", values, w * (1 - u))
    out[1:] += np.einsum("tijk,i->tjk", values[:-1], w * u)
    return out * (STEP / 2)


def projection(basis, field):
    """Project voltage or current waves onto the fast modes."""
    return np.einsum("necp,...nec->...ep", basis, field)


def synthesis(basis, amplitude):
    """Synthesize the rotational part on both ends of each ray."""
    return np.einsum("necp,...ep->...nec", basis, amplitude)


def split_return(launch, flight, basis, omega):
    """Strictly causal delayed shear in parallel with fast radiation.

    D is the two-end swap and interpolated flight delay. For
    each time let b_s=D a_s, a_s=Q a−P b_s, with P=UUᵀ and
    Q=1−P. Then P(a_s+b_s)=0. The full return is Q b_s plus
    the fast reflection of P a. Every flight spans at least one tick.
    """
    tick = flight / STEP
    lag = tick.astype(int)
    if lag.min() < 1:
        raise ValueError("Flight shorter than the archive cadence.")
    frac = (tick - lag)[:, None, None]
    modes = projection(basis, launch)
    kernel = fast_kernel(omega, len(launch))
    kernel[0] = 0
    fast = fftconvolve(modes, kernel, axes=0)[: len(launch)]
    sent = launch - synthesis(basis, modes)
    reflected = np.zeros_like(launch)
    p = np.arange(len(flight))
    for t in range(len(launch)):
        a = t - lag
        b = np.where((a >= 0)[:, None, None], sent[a.clip(min=0), p, ::-1], 0) * (1 - frac)
        b += np.where((a >= 1)[:, None, None], sent[(a - 1).clip(min=0), p, ::-1], 0) * frac
        mixed = synthesis(basis, projection(basis, b))
        sent[t] -= mixed
        reflected[t] = b - mixed
    return reflected + synthesis(basis, fast)


def scores(target, prediction):
    """Relative increment error on the 179 held-out forecasts."""
    u = target[179:358]
    y = prediction[179:358]
    norm = np.linalg.norm(u)
    blocks = [
        np.linalg.norm(a - b) / np.linalg.norm(a)
        for a, b in zip(np.array_split(u, 6), np.array_split(y, 6), strict=True)
    ]
    return dict(
        error=np.linalg.norm(u - y) / norm,
        signal=np.linalg.norm(y) / norm,
        reversed=np.linalg.norm(u + y) / norm,
        blocks=blocks,
    )


def predicted_moments(wave, root, dW):
    """Receive the incident transverse current tested against dW."""
    return np.einsum("tnc,nmc->tm", (wave * root).sum(axis=2), dW, optimize=True)


def experiment(data, band, budget, current, profiles=2, order=3):
    """Increment forecast at step t using measurements through t−1."""
    basis, omega = channels(data, BANDS[band], profiles, order)
    root = np.sqrt(data["Y"][:, [0, -1]])
    electric = np.diff(data["e"], axis=0) * root
    magnetic = np.diff(current, axis=0) / root
    launch = (electric + magnetic) / 2
    incoming = (electric - magnetic) / 2
    flight = data["tau"][:, -1]
    split = split_return(launch, flight, basis, omega)
    late = np.concatenate((np.zeros_like(split[:1]), split[:-1]))
    # Comparison at fixed endpoint normalization. Remove the
    # numerical light-speed cap in the travel time only.
    slow = np.sqrt(mu_0 * data["rho_kg_m3"] / data["B_T"] ** 2 + 1 / lightspeed**2)
    faster = np.sum(data["ds_m"] * (slow[:, 1:] + slow[:, :-1]) / 2, axis=1)

    def delayed(tau):
        p = np.stack([transmission(launch[..., j], tau) for j in range(2)], axis=-1)
        # A sub-tick flight uses the unknown current sample.
        # Discard that part as we do for the fast response.
        p -= launch[:, :, ::-1] * np.maximum(1 - tau / STEP, 0)[:, None, None]
        return p

    # Changes [179:358] run from step 1279 to 1457. The volume
    # diagnostic starts one frame later than the input record.
    volume, leak = budget[:, band, :, 2], budget[:, band, :, 3]
    truth = np.diff(volume - leak, axis=0, prepend=(volume - leak)[:1])
    total = np.diff(volume, axis=0, prepend=volume[:1])
    observed = predicted_moments(incoming - launch, root, data["dW"])
    proxy = predicted_moments(-np.diff(data["diff"], axis=0) * root, root, data["dW"])
    fraction = np.linalg.norm(projection(basis, incoming[179:358])) / np.linalg.norm(
        incoming[179:358]
    )
    # A history-only control uses the last measured volume increment.
    # Fit one scalar across all six windows in the first half only.
    # This coefficient never enters the wave calculation.
    past = np.concatenate([np.zeros_like(truth[:1]), truth[:-1]])
    prior = past[1:179]
    gain = np.sum(truth[1:179] * prior) / np.sum(prior**2)
    result = {
        "previous_increment": scores(truth, past),
        "previous_gain": gain,
        "history_only": scores(truth, gain * past),
        "frequency_rad_s": omega,
        "projection_error": scores(truth, observed),
        "total_current_error": scores(total, observed),
        "transverse_proxy_error": scores(truth, proxy),
        "fast_fraction_squared": fraction**2,
        "median_time_s": [np.median(flight), np.median(faster)],
    }
    for key, prediction in {
        "delay": delayed(flight),
        "split": split,
        "late": late,
        "uncapped_timing": delayed(faster),
        "median_timing": delayed(np.full_like(flight, np.median(flight))),
    }.items():
        moment = predicted_moments(prediction, root, data["dW"])
        q = scores(truth, moment)
        q["orders"] = [
            scores(truth[:, [m, m + 3]], moment[:, [m, m + 3]])["error"] for m in range(3)
        ]
        result[key] = dict(
            all_waves=scores(incoming, prediction),
            fast=scores(projection(basis, incoming), projection(basis, prediction)),
            q=q,
        )
    return result


def main():
    """Use archived velocities, volume integrals and fresh shell B."""
    mesh = shell()
    budget = np.load(INPUT / "budget.npy")
    with np.load(INPUT / "budget-inputs.npz") as f:
        bands = [{name: f[name][i] for name in f.files} for i in range(2)]
    results = {}
    for degree in (0, 12, 24, 32):
        trace, error = vacuum_trace(mesh, degree)
        for i, data in enumerate(bands):
            current = currents(mesh, data, trace)
            for count in (1, 2, 3) if degree == 32 else (2,):
                row = experiment(data, i, budget, current, count)
                row["normal_field_residual"] = error
                key = f"band{i}_degree{degree}_profiles{count}"
                results[key] = row
                print(
                    key, row["projection_error"]["error"], row["split"]["q"]["error"], flush=True
                )
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "scores.json").write_text(
        json.dumps(results, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
