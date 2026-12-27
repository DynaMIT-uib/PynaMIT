"""Causal return across paired caps of the cold whole-line experiment.

The remote exterior supplies a shear propagation time only. When
a near arc is retained, start the delay at its actual end angle.
"""

import argparse
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss

from experiments.gap_native.boris_pulse import pulse_spectrum
from experiments.gap_native.continuity_maps import ROOT
from experiments.gap_native.global_fields import RE, RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import tie_snapshot

RM = 2.98 * RE
RX = 13.041 * RE
SPEED = 2.0e6
SEP = RX * (2 + (RM / RX) ** 3) / 3
OFFSET = np.array([0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001, 0.00005])


def null_time(apex, *, nodes=24, end_angle=None):
    """Travel time in seconds for a dipole plus uniform axial field.

    Match the normalized flux at RM to p = SEP / apex. Returning
    lines turn at the smaller positive root z1 of 2+z³−3pz=0,
    z = r/RX. With z2 the next root, set z1−z=(z2−z1)sinh²(y)
    to remove the endpoint singularity. Integrate both branches.
    For a retained arc, match the absolute end angle (radians) to
    the same flux surface and integrate only the remote remainder.
    """
    a = np.asarray(apex, dtype=float)
    if not np.all(np.isfinite(a) & (a >= (RM if end_angle is None else RI))):
        raise ValueError("Use exterior apex labels in metres at or above RM.")
    time = np.full(a.shape, np.inf)
    keep = a < SEP
    p = SEP / a[keep]
    angle = np.arccos(-(p**-1.5)) / 3
    z1 = 2 * np.sqrt(p) * np.cos(angle - 2 * np.pi / 3)
    z2 = 2 * np.sqrt(p) * np.cos(angle)
    if end_angle is None:
        extent = np.maximum(0, z1 - RM / RX)
    else:
        beta = np.asarray(end_angle)
        if beta.shape != a.shape or not np.all((beta >= 0) & (beta < np.pi / 2)):
            raise ValueError("Use an absolute end angle per ray, in radians below pi/2.")
        # At the same p, 3 p z / (2+z³) = cos² beta. Factor the
        # cubic to evaluate z1 - z without subtracting close roots.
        b = beta[keep]
        entry = p / np.cos(b) ** 2
        k = np.arccos(-(entry**-1.5)) / 3
        z = 2 * np.sqrt(entry) * np.cos(k - 2 * np.pi / 3)
        extent = np.sin(b) ** 2 * (2 + z**3) / ((z2 - z) * (z + z1 + z2))
    h = np.arcsinh(np.sqrt(extent / (z2 - z1)))
    x, w = leggauss(nodes)
    y = h[:, None] * ((1 + x) / 2)
    z = z1[:, None] - (z2 - z1)[:, None] * np.sinh(y) ** 2
    factor = np.sqrt((2 + z**3) / (z + (z1 + z2)[:, None]))
    time[keep] = 2 * RX / SPEED * h * (factor @ w)
    if end_angle is None:
        time[a == RM] = 0.0
    return time


def sample_radii(boundary):
    """Probe both sides at fixed absolute label latitude offsets."""
    center = np.arccos(np.sqrt(RI / boundary))
    angles = center + np.radians(np.array([[-1], [1]]) * OFFSET)
    return RI / np.cos(angles) ** 2


def traces(model, sheet, s, boundary):
    """Read poleward flux, residual and tangential effort on probes.

    The last axes are hemisphere, side of boundary, offset, longitude.
    Return F in A/rad, G in A/rad, radial polarization in A/rad²,
    normal area in m²/rad² and the eastward electric covector in V.
    """
    rm = model["space"]["rm"]
    samples = sample_radii(boundary)
    groups = []
    for radii in samples:
        values = []
        for i in (0, 1):
            leg = model["legs"][i + (2 if radii[0] > rm else 0)]
            cols = np.count_nonzero(leg["q"] == leg["q"][0])
            a = leg["apex"][::cols]
            rows = np.argmin(abs(a[None, :] - radii[:, None]), axis=1)
            if np.max(abs(a[rows] / radii - 1)) > 1e-12:
                raise ValueError("Assemble with these sample radii.")
            ix = rows[:, None] * cols + np.arange(cols)
            f = leg["foot"]
            K = sheet[i + (2 if radii[0] > rm else 0)][ix]
            J = f["jump"][ix]
            flux = RI * (np.linalg.inv(J) @ K[..., None])[..., 0]
            theta = np.arccos(np.sqrt(RI / radii))
            if radii[0] > rm:
                dq = 2 / np.pi * np.sin(theta) / np.sqrt(RI / rm - np.cos(theta) ** 2)
            else:
                dq = np.cos(theta) / np.sqrt(1 - RI / rm)
            area = f["area"][ix] * RI**2 * dq[:, None]
            B = f["field"][ix]
            normal = area * abs(B[..., 0]) / np.linalg.norm(B, axis=-1)
            Er = np.sum(f["radial"][ix] * K, axis=-1) + f["wind_radial"][ix]
            Et = (f["R"][ix] @ K[..., None])[..., 0] - f["emf"][ix] / RI
            effort = RI * f["area"][ix] * np.sum(Et * J[..., 1], axis=-1)
            values.append(
                np.stack(
                    (
                        flux[..., 0],
                        flux[..., 1] * dq[:, None],
                        s * f["polar"][ix] * Er * area,
                        normal,
                        effort,
                    )
                )
            )
        groups.append(np.stack(values, axis=1))
    return np.stack(groups, axis=2)


def differences(fields):
    """Strip intercept and one-sided FAC including polarization.

    Each pair of offsets brackets a midpoint on the same side.
    Longitude differentiation is periodic on the native grid.
    """
    F, G, perp, area, effort = fields
    m = np.fft.fftfreq(F.shape[-1], 1 / F.shape[-1])
    if len(m) % 2 == 0:
        m[len(m) // 2] = 0
    dg = np.fft.ifft(1j * m * np.fft.fft(G), axis=-1)
    dl = np.radians(OFFSET[::2] - OFFSET[1::2])[:, None]
    df = (F[..., ::2, :] - F[..., 1::2, :]) / dl
    df[..., 0, :, :] *= -1
    common = dg + perp
    j = (
        -(2 * df + common[..., ::2, :] + common[..., 1::2, :])
        / (area[..., ::2, :] + area[..., 1::2, :]).real
    )
    return dict(
        flux=F[..., 0, :, :] - F[..., 1, :, :],
        tangent=effort[..., 0, :, :] - effort[..., 1, :, :],
        fac=j * 1e9,
    )


def rms(x):
    """RMS across both hemispheres and longitude."""
    return np.sqrt(np.mean(abs(x) ** 2, axis=(-3, -1)))


def transient(model, time, times, *, boundary=SEP, window=512, count=97):
    """Wind ramps to steady in 60 s via the integral of sin⁶."""
    s = (16 + 2j * np.pi * np.arange(count)) / window
    data = []
    work, power = [], []
    for z in s:
        state = solve(model, z, return_time=time)
        result = diagnose(model, state, z)
        if np.ndim(boundary):
            data.append(np.stack([traces(model, result["sheet"], z, b) for b in boundary], axis=1))
        else:
            data.append(traces(model, result["sheet"], z, boundary))
        work.append(result["error"])
        power.append(result["open"])
    f = np.stack(data)
    drive = pulse_spectrum(s, 60) / (s * 60 * 5 / 16)
    drive[[0, -1]] *= 0.5
    inv = (2 / window) * np.exp(times[:, None] * s) * drive
    fields = np.tensordot(inv, f, axes=1).real
    fields[:, 3] = f[0, 3].real
    values = differences(np.moveaxis(fields, 1, 0))
    return dict(**values, work=max(work), min_power=min(power), time=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="+", choices=["abrupt", "null", "check", "fine", "joined", "split"]
    )
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    snap = tie_snapshot()
    for name in args.cases:
        fine = name == "fine"
        boundary = RM if name in ("joined", "split") else SEP
        chart = background(columns=24 if fine else 16)
        model = assemble(
            chart,
            snapshot=snap,
            degree=6 if fine else 4,
            max_order=3 if fine else 2,
            radial=4,
            cap_modes=0 if name == "joined" else 2,
            light_background=name == "joined",
            travel_time=True,
            rows=20 if fine else 12,
            cells=40 if fine else 32,
            order=8 if fine else 6,
            sample_apex=sample_radii(boundary).ravel(),
        )
        t = perf_counter()
        a = model["legs"][2]["apex"]
        time = np.where(a < SEP, 80.0, np.inf) if name == "abrupt" else null_time(a)
        print(name, "started", flush=True)
        times = np.array([-10.0, 60.0, 120.0, 180.0, 240.0, 300.0])
        alt = dict(window=640, count=161) if name == "check" else {}
        result = transient(model, time, times, boundary=boundary, **alt)
        np.savez_compressed(ROOT / f"return-{name}.npz", **result)
        print(name, perf_counter() - t, result["work"], rms(result["flux"])[-1], flush=True)
