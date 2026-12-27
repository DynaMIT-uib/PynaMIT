"""What the reduced light speed changes in the archived Dong audit.

Separate fixed-state force accounting from changes in the predicted
response. The archive supplies both the frozen initial density and
the test electric and magnetic histories. No global MHD evolution.
"""

import json
from pathlib import Path

import numpy as np
from scipy.constants import c, mu_0
from scipy.signal import fftconvolve

from experiments.gap_native.mage_lateral_budget import BANDS, CA, RHO_UNIT, ROOT, kernels

OUT = Path(__file__).resolve().parents[2] / "output/gap-boris-igrf-2026-12-26"
SPEEDS = (CA, c, 2 * CA, 4 * CA, 0.5 * CA, 0.75 * CA, 1.25 * CA, 1.5 * CA, 8 * CA)


def slowness(line, speed):
    """Return fixed-plasma inverse wave speed in s/m."""
    return np.sqrt(mu_0 * line["rho_kg_m3"] / line["B_T"] ** 2 + 1 / speed**2)


def rescale(line, speed):
    """Keep local E and delta B fixed while changing wave impedance.

    The signed magnetic voltage is proportional to speed, while the
    admittance is proportional to slowness. Thus their product, the
    terminal current, has to stay fixed for each observed sample.
    """
    slow = slowness(line, speed)
    dt = (slow[:, 1:] + slow[:, :-1]) * line["ds_m"] / 2
    tau = np.column_stack((np.zeros(len(dt)), np.cumsum(dt, axis=1)))
    ratio = slow / slowness(line, CA)
    Y = line["Y"] * ratio[..., None]
    magnetic = line["diff"] / ratio[None, :, [0, -1], None]
    return tau, Y, magnetic


def waves(line, speed, count=32, horizon=60, *, clock_only=False):
    """Project launched, incoming and forecast currents onto W.

    Work in both electric components, north and south, identically
    to the Dong weak-volume test. Keep all rays even when travel is
    faster than sampling. For forecasting set the lag-zero return to
    zero before convolution. This uses exclusively older launches.
    """
    tau, Y, magnetic = rescale(line, speed)
    if clock_only:
        Y, magnetic = line["Y"], line["diff"]
    ends = np.sqrt(Y[:, [0, -1]])
    launch = (line["e"] + magnetic) * ends / 2
    receive = (line["e"] - magnetic) * ends / 2
    instant = np.zeros_like(launch[:, :, 0])
    past = np.zeros_like(instant)
    # Restrict batched stepping to paths of comparable flight time.
    groups = np.floor(np.log2(tau[:, -1])).astype(int)
    for group in np.unique(groups):
        use = np.flatnonzero(groups == group)
        for j in range(2):
            R = kernels(tau[use], Y[use, :, j], count, horizon)
            response = np.einsum("trij,ri->trj", R, ends[use, :, j])
            forcing = launch[..., j][:, use]
            instant[..., j][:, use] = np.sum(forcing * response[0], axis=-1)
            response[0] = 0
            past[..., j][:, use] = fftconvolve(forcing, response, axes=0)[: len(launch)].sum(
                axis=-1
            )
    sent = -np.sum(launch * ends, axis=2)
    measured = np.sum(receive * ends, axis=2)
    return np.stack([sent, measured, past, instant], axis=-1)


def shell_moments(ray_current, dW, mask):
    """Sum current against fixed dipole voltage test gradients."""
    return np.einsum("trjk,rmj->tmk", ray_current[:, mask], dW[mask], optimize=True)


def shell_scores(prediction, archive):
    """Test forecasts on steps 1279 to 1457 of the recorded run."""
    z = np.diff(prediction[1:-1], axis=0)[178:]
    sent, incoming, past, prompt = np.moveaxis(z, -1, 0)
    q = np.diff(archive, axis=0)[178:]

    def score(y, target):
        return float(np.linalg.norm(y - target) / np.linalg.norm(target))

    return dict(
        past=score(past, q),
        measured_q=score(past, sent + incoming),
        incoming=score(past, incoming),
        same_bin=score(sent + past + prompt, q),
        instantaneous_size=float(np.linalg.norm(prompt) / np.linalg.norm(q)),
        past_size=float(np.linalg.norm(past) / np.linalg.norm(q)),
        reversed_sign=score(-past, q),
        observed_reconstruction=score(sent + incoming, q),
        blocks=[score(past[i : i + 30], q[i : i + 30]) for i in range(0, len(q), 30)],
        by_order=[score(past[:, [j, j + 3]], q[:, [j, j + 3]]) for j in range(3)],
    )


def scan(line, archive, band, *, count=32, horizon=60, speeds=SPEEDS, clock_only=False):
    """Hold all inputs, sampled rays and reference currents fixed."""
    T_min = rescale(line, c)[0][:, -1]
    active = T_min >= 10
    all_rays = np.ones(len(active), dtype=bool)
    summary = {}
    for speed in speeds:
        T = rescale(line, speed)[0][:, -1]
        x = waves(line, speed, count, horizon, clock_only=clock_only)
        result = shell_scores(shell_moments(x, line["dW"], all_rays), archive)
        strict = shell_moments(x, line["dW"], active)
        sent, incoming, past, _ = np.moveaxis(np.diff(strict[1:-1], axis=0)[178:], -1, 0)
        result.update(
            T_s=np.percentile(T, [0, 10, 50, 90, 100]).tolist(),
            sub_bin=int((T < 10).sum()),
            common_slow_count=int(active.sum()),
            common_slow_error=float(
                np.linalg.norm(past - sent - incoming) / np.linalg.norm(sent + incoming)
            ),
        )
        label = "c" if speed == c else str(int(speed / 1000))
        summary[label] = result
        print(
            band,
            count,
            horizon,
            clock_only,
            label,
            *(
                round(result[k], 4)
                for k in ("past", "measured_q", "incoming", "same_bin", "common_slow_error")
            ),
            flush=True,
        )
    return summary


def run_waves():
    """Repeat the launch test in each independent latitude group."""
    x = np.load(ROOT / "budget.npy")
    with np.load(ROOT / "budget-inputs.npz") as f:
        fields = {k: f[k] for k in ("tau", "Y", "B_T", "rho_kg_m3", "ds_m", "e", "diff", "dW")}
    results = []
    for i in range(2):
        data = {k: v[i] for k, v in fields.items()}
        tau, Y, magnetic = rescale(data, CA)
        np.testing.assert_allclose(tau, data["tau"], rtol=1e-13)
        np.testing.assert_array_equal(Y, data["Y"])
        np.testing.assert_array_equal(magnetic, data["diff"])
        q = x[:, i, :, 2] - x[:, i, :, 3]
        tests = dict(main=scan(data, q, i))
        for k, args in (
            ("clock_only", dict(clock_only=True)),
            ("coarse", dict(count=8)),
            ("long", dict(horizon=120)),
        ):
            tests[k] = scan(data, q, i, speeds=(CA, 2 * CA, c), **args)
        (OUT / f"budget-waves-{i}.json").write_text(
            json.dumps(tests, indent=2, allow_nan=False) + "\n"
        )
        results.append(tests)
    return results


def projected_inertia(weights, samples, times):
    """Projected plasma and magnetic inertia from three stencils.

    The centered differences are on a nearly uniform native time
    grid. Use each pair's measured duration for its secant and the
    uniform-grid coefficients to compare stencil sensitivities.
    """
    a = samples[3]
    B = a[:, :3] * 1e-9
    rho = a[:, 3] * RHO_UNIT
    plasma = rho / np.sum(B * B, axis=1)
    force = []
    for k in (1, 2, 3):
        dv = samples[3 + k][:, 4:] - samples[3 - k][:, 4:]
        acc = dv * (1e3 / (times[3 + k] - times[3 - k]))
        pol = np.cross(B, acc)
        u = weights @ (plasma[:, None] * pol).ravel()
        b = weights @ pol.ravel() / (mu_0 * CA**2)
        force.append(np.stack((u, b), axis=1))
    d1, d2, d3 = force
    return np.stack((d1, (4 * d1 - d2) / 3, 1.5 * d1 - 0.6 * d2 + 0.1 * d3), axis=0)


def derivative_check():
    """Vary differentiation on the first band of the archived run."""
    from contextlib import ExitStack

    import h5py

    from experiments.gap_native.mage_lateral_budget import DATA, geometry, weights

    with ExitStack() as stack:
        files = [
            stack.enter_context(h5py.File(p)) for p in sorted(DATA.glob("msphere_*.gam.h5"))[:8]
        ]
        grid = geometry(files)
        _, _, _, rows, volume = weights(grid, 3, BANDS[0])
        block = np.empty((24, 96, 128, 7), dtype=np.float32)
        if rows.max() >= 24 * 96 * 128:
            raise ValueError("First four tiles do not cover the test.")
        samples, times, out = [], [], []
        for step in range(1099, 1459):
            for k, f in enumerate(files[:4]):
                g = f[f"Step#{step}"]
                if g.attrs["time"] != files[0][f"Step#{step}"].attrs["time"]:
                    raise ValueError("Dong output times differ between tiles.")
                for j, name in enumerate(("Bx", "By", "Bz", "D", "Vx", "Vy", "Vz")):
                    block[:, 24 * k : 24 * (k + 1), :, j] = g[name][:].T
            samples.append(block.reshape(-1, 7)[rows].astype(float))
            times.append(g.attrs["time"])
            if len(samples) == 7:
                if np.max(abs(np.diff(times) - 10)) > 0.1:
                    raise ValueError("Requires regular 10 s samples.")
                out.append(projected_inertia(volume, samples, times))
                samples.pop(0)
                times.pop(0)
    return np.array(out)


def accounting(data):
    """Signed Boris contribution and residual norms on fixed states.

    Use one inner product across all selected modes and increments.
    Contributions to the signed projection sum to one, including
    the unresolved contribution. They need not be positive.
    """
    cap, stokes, total, leak, p, adv, u, b = np.moveaxis(data, -1, 0)
    q = total - leak
    norm = np.linalg.norm

    def scale(a, target=q):
        return float(np.sum(a * target) / np.sum(target * target))

    def size(a):
        return float(norm(a) / norm(q))

    missing = q - p - adv - u - b
    excess = b * (1 - (CA / c) ** 2)
    return dict(
        count=len(q),
        rms_A=float(norm(q) / np.sqrt(q.size)),
        boris=scale(b),
        boris_excess=scale(excess),
        local=scale(u),
        pressure=scale(p),
        advection=scale(adv),
        unresolved=scale(missing),
        boris_size=size(b),
        boris_cosine=float(np.sum(b * q) / (norm(b) * norm(q))),
        boris_relative_to_polarization=scale(b, b + u),
        after_subtraction=size(q - b),
        residual_logged=size(missing),
        residual_physical=size(missing + excess),
        cap_projection=scale(b, cap),
        stokes_projection=scale(b, stokes),
        total_projection=scale(b, total),
        leakage=size(leak),
        cap_discrepancy=size(cap - total),
        stokes_discrepancy=size(stokes - total),
    )


def stability(data, block=30):
    """Robustness across modes and correlated event segments.

    Group consecutive increments, retaining every mode in each
    resampled block. These ranges describe sensitivity within this
    event. They are not independent-event confidence intervals.
    """
    b = data[..., 7]
    q = data[..., 2] - data[..., 3]
    start = np.arange(0, len(q), block)
    xy = np.add.reduceat(np.sum(q * b, axis=1), start)
    xx = np.add.reduceat(np.sum(q * q, axis=1), start)
    rng = np.random.default_rng(6137)
    draws = rng.integers(len(xx), size=(12000, len(xx)))
    estimates = xy[draws].sum(axis=1) / xx[draws].sum(axis=1)
    jackknife = (xy.sum() - xy) / (xx.sum() - xx)
    bins = [slice(0, len(data) // 2), slice(len(data) // 2, None)]
    return dict(
        modes=[accounting(data[:, [j, j + 3]])["boris"] for j in range(3)],
        halves=[accounting(data[sl])["boris"] for sl in bins],
        block_projection=(xy / xx).tolist(),
        block_weight=(xx / xx.sum()).tolist(),
        max_weight=float(xx.max() / xx.sum()),
        largest_removed=float(jackknife[xx.argmax()]),
        leave_one_out=[float(jackknife.min()), float(jackknife.max())],
        resampled=np.percentile(estimates, [2.5, 50, 97.5]).tolist(),
    )


def spectral_projection(delta):
    """Separate temporal scales of the common ten-second changes.

    Use a Hann taper and both signs of frequency so Parseval's
    identity holds for the tapered real series. Short-period
    components are susceptible to temporal aliasing.
    """
    tapered = delta * np.hanning(len(delta))[:, None, None]
    z = np.fft.fft(tapered, axis=0, norm="ortho")
    frequencies = np.abs(np.fft.fftfreq(len(delta), 10))
    _, _, total, leak, p, adv, u, b = np.moveaxis(z, -1, 0)
    q = total - leak
    weight = np.linalg.norm(q) ** 2
    result = {}
    for lo, hi in ((20, 30), (30, 40), (40, 60), (60, 120), (120, 300), (300, np.inf)):
        select = (frequencies > 1 / hi) & (frequencies <= 1 / lo)
        if np.isinf(hi):
            select |= frequencies == 0
        target = q[select]
        power = np.linalg.norm(target) ** 2
        result[str(lo)] = dict(
            weight=float(power / weight),
            boris=float(np.vdot(target, b[select]).real / power),
            local=float(np.vdot(target, u[select]).real / power),
            pressure=float(np.vdot(target, p[select]).real / power),
            residual=float(np.linalg.norm((q - p - adv - u - b)[select]) / np.sqrt(power)),
        )
    return result


def force_summary(raw, stencils):
    """Compare lags, bands, cap positions and derivative rules."""
    result = {}
    for j in range(8):
        a = raw[:, j]
        band = dict(L=BANDS[j % 4], face=3 if j < 4 else 8, absolute=accounting(a))
        for lag in (1, 6, 12, 30, 60):
            band[str(10 * lag) + "s"] = accounting(a[lag:] - a[:-lag])
        band["stability"] = stability(np.diff(a, axis=0))
        result[f"group{j}"] = band
    a = raw[2:-2, 0].copy()
    check = np.linalg.norm(stencils[:, 0] - a[:, :, 6:]) / np.linalg.norm(a[:, :, 6:])
    if check > 1e-5:
        raise ValueError("The 3-point stencil does not reproduce the archived grouping.")
    result["relative_replay_difference"] = float(check)
    for j, points in enumerate((3, 5, 7)):
        a[:, :, 6:] = stencils[:, j]
        study = {}
        for lag in (1, 6, 12, 30, 60):
            delta = a[lag:] - a[:-lag]
            study[str(10 * lag) + "s"] = accounting(delta)
        study["spectra"] = spectral_projection(np.diff(a, axis=0))
        study["stability"] = stability(np.diff(a, axis=0))
        study["stability_10min"] = stability(np.diff(a, axis=0), 60)
        result[f"points{points}"] = study
    return result


def main():
    """Rebuild fixed-state and timing controls from the archive."""
    OUT.mkdir(exist_ok=True, parents=True)
    stencils = derivative_check()
    np.save(OUT / "budget-inertia.npy", stencils)
    force = force_summary(np.load(ROOT / "budget.npy"), stencils)
    (OUT / "budget-forces.json").write_text(json.dumps(force, indent=2, allow_nan=False) + "\n")
    run_waves()


if __name__ == "__main__":
    main()
