"""Pressure exchange on returning tubes in a northern SM chart.

CPU archive study. Compare each forward increment with the
prediction from the preceding fields. The initial topology and
reach specify the strata. Require valid samples at both times.
All comparisons are within the same group of tubes.
"""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-exchange-2026-12-26"
CASES = {"dong": ("Gamera_Dong", range(1099, 1459)), "control": ("mage-data", range(1, 13))}
RI = 6500e3
OMEGA = 2 * np.pi / 86400.0
GAMMA = 5 / 3
BANDS = ("2.05-4", "4-6", "6-8", "8-18")


def angular_velocity(voltage, flux, dtheta, dphi):
    """Return convection rates in rad/s on (longitude, colatitude).

    flux = |Br| RI² sin(theta) in Wb per radian squared. At the
    north end Br < 0. E = -grad Phi gives theta_dot = Phi_phi/F
    and phi_dot = -Phi_theta/F. Corotation is added separately.
    """
    dph = (np.roll(voltage, -1, 0) - np.roll(voltage, 1, 0)) / (2 * dphi)
    dth = np.gradient(voltage, dtheta, axis=1)
    return dph / flux, -dth / flux


def pressure_current(v, p):
    """Compute current per cell in A from volume (m/T) and Pa.

    Integrate V dp counterclockwise in theta, phi. Each edge
    contribution appears with opposite signs in adjacent cells.
    """
    south = 0.5 * (v[:, 1:] + v[:, :-1]) * np.diff(p, axis=1)
    east = 0.5 * (v + np.roll(v, -1, 0)) * (np.roll(p, -1, 0) - p)
    return south - np.roll(south, -1, 0) + np.diff(east, axis=1)


def cell_mean(value):
    """Average the four vertices of each northern chart cell."""
    a = (value[:, 1:] + value[:, :-1]) / 2
    return (a + np.roll(a, -1, 0)) / 2


def cell_mask(use):
    """Keep cells with four eligible corners."""
    pair = use[:, 1:] & use[:, :-1]
    return pair & np.roll(pair, -1, 0)


def mapped_current(data, theta, phi):
    """Sample signed parallel current on native ReMIX rings."""
    nr, nphi = data.shape
    row = theta * nr / np.arcsin(np.sqrt(1 / 1.5)) - 1
    col = phi * nphi / (2 * np.pi)
    if np.any((row < 0) | (row >= nr - 1)):
        raise ValueError("Sample outside saved ReMIX latitude rings.")
    return map_coordinates(data, [row, col], mode="grid-wrap", order=1)


def snapshot(c, m):
    """Pair ReMIX FACs on the saved northern MHD–RCM grid."""
    if c.attrs["time"] != m.attrs["time"]:
        raise ValueError("Unsynchronized archives.")
    # Dong declares these units. The control uses the same file
    # convention but has no dataset unit attributes.
    for name, unit in (("pot", b"V"), ("bVol", b"Re/nT"), ("Pmhd", b"nPa"), ("P", b"nPa")):
        if "Units" in c[name].attrs and c[name].attrs["Units"] != unit:
            raise ValueError(f"Unexpected MHD–RCM units for {name}.")
    for side in ("NORTH", "SOUTH"):
        meta = m[f"Field-aligned current {side}"].attrs
        if "Units" in meta and meta["Units"] != b"muA/m**2":
            raise ValueError("Require parallel currents in microamps per m².")

    def read(k):
        return c[k][:-1].astype(float)

    theta, phi = read("colat"), read("aloct")
    np.testing.assert_allclose(phi[:, 0], 2 * np.pi * np.arange(len(phi)) / len(phi), atol=5e-7)
    np.testing.assert_allclose(np.diff(theta[0]), np.diff(theta[0]).mean(), atol=2e-7)
    v, lat, lon = read("bVol"), read("latc"), read("lonc")
    r = np.sqrt(sum(read(k) ** 2 for k in ("xMin", "yMin", "zMin")))
    valid = (v > 0) & (lat < 0) & (read("IOpen") != 1) & (r >= 2.05) & (r < 18)
    tn, ts = theta[valid], np.radians(90 + lat[valid])
    fn = mapped_current(m["Field-aligned current NORTH"][:], tn, phi[valid])
    fs = mapped_current(m["Field-aligned current SOUTH"][:], ts, -np.radians(lon[valid]))
    # Outward current per Wb multiplied by the polar field, in A/m².
    q = np.zeros_like(v)
    q[valid] = 2e-6 * (
        -fn / np.sqrt(1 + 3 * np.cos(tn) ** 2) + fs / np.sqrt(1 + 3 * np.cos(ts) ** 2)
    )
    pm, pr = read("Pmhd"), read("P")
    np.testing.assert_allclose(read("S")[valid], pr[valid] * v[valid] ** GAMMA, rtol=2e-6)
    return dict(
        t=c.attrs["time"],
        theta=theta,
        phi=phi,
        v=np.where(valid, v, 1.0),
        valid=valid,
        active=read("toMHD") == 1,
        r=r,
        q=q,
        pot=read("pot"),
        mhd=np.where(valid, pm, 0.0),
        rcm=np.where(valid, pr, 0.0),
        birk=np.where(valid, -read("birk") * 1e-6, 0.0),
    )


def complete_stencil(good):
    """Require all four corners and their centered derivatives."""
    inside = good & np.roll(good, 1, 0) & np.roll(good, -1, 0)
    inside[:, 1:-1] &= good[:, 2:] & good[:, :-2]
    inside[:, [0, -1]] = False
    return cell_mask(inside)


def apertures(mask, area, ratio):
    """Integrate signed currents in 8 by 8 groups split by reach.

    Normalize each aperture by the square root of its polar-field
    scaled magnetic flux. Preserve partial groups and their fluxes.
    """
    keep = mask >= 0
    i, j = np.nonzero(keep)
    labels = (i // 8) * ((area.shape[1] + 7) // 8) + j // 8
    labels = labels * 4 + mask[keep]
    patch, ix = np.unique(labels, return_inverse=True)
    flux = np.bincount(ix, weights=(area * ratio)[keep])
    weight = area[keep] / np.sqrt(flux[ix])

    def integrate(values):
        return np.bincount(ix, weights=weight * values[keep])

    return patch % 4, integrate


def budget(previous, current, re, polar, past):
    """Squared norms and signed products of one forecast increment."""
    theta = previous["theta"]
    dtheta = np.diff(theta[0]).mean()
    dphi = 2 * np.pi / theta.shape[0]
    delta = current["t"] - previous["t"]
    flux = polar * RI**2 * np.sin(2 * theta) / 2
    th, ph = angular_velocity(previous["pot"], flux, dtheta, dphi)
    area = (RI**2 * dphi) * (np.cos(theta[:, :-1]) - np.cos(theta[:, 1:]))
    ratio = cell_mean(np.cos(theta))
    reach = cell_mean(previous["r"])
    group = np.digitize(reach, [4, 6, 8])
    good = previous["valid"] & current["valid"]
    use = complete_stencil(good)
    code = group[use]
    # Distinguish stencils with coherent reach from those mixing
    # adjacent tubes of very different length. Both times must
    # have active RCM labels throughout the strict stencil.
    active = good & previous["active"] & current["active"]
    local = np.zeros_like(use)
    for a, b in zip((2.05, 4, 6, 8), (4, 6, 8, 18), strict=True):
        eligible = active & (previous["r"] >= a) & (previous["r"] < b)
        eligible &= (current["r"] >= a) & (current["r"] < b)
        local |= complete_stencil(eligible)
    values = {}

    def total(z):
        return np.bincount(code, z[use], minlength=4)

    values["cells"] = total(np.ones_like(area))
    values["local"] = total(local)
    # Sum the actual current through each occupied 8 by 8 aperture.
    # Score the aperture mean current per flux with flux weights.
    mask = np.where(local, group, -1)
    bands, integrate = apertures(mask, area, ratio)

    def aperture_score(name, target, prediction):
        y, x = integrate(target), integrate(prediction)
        values[name] = np.stack(
            [
                np.bincount(bands, weights=z, minlength=4)
                for z in (y * y, x * y, x * x, (x - y) ** 2)
            ]
        )

    values["active"] = total(cell_mask(previous["active"] & current["active"]))
    drift = np.maximum(abs(th) / dtheta, abs(ph + OMEGA) / dphi) * delta
    values["cfl_gt1"] = total(~cell_mask(drift < 1))
    q = cell_mean(current["q"] - previous["q"]) * ratio
    dbirk = cell_mean(current["birk"] - previous["birk"])
    changes = {"fac": q}

    def score(name, target, prediction, weight):
        values[name] = np.stack(
            [
                total(weight * x)
                for x in (
                    target**2,
                    prediction * target,
                    prediction**2,
                    (prediction - target) ** 2,
                )
            ]
        )

    inv_w = area / ratio
    score("birk_to_fac", q, dbirk, inv_w)
    v, u = previous["v"], current["v"]
    if past is not None:
        # Separate the input derivative from changes in background.
        # The predictor uses only the current and preceding voltages.
        dt_ratio = delta / (previous["t"] - past["t"])
        dth, dph = angular_velocity(previous["pot"] - past["pot"], flux, dtheta, dphi)
        stable = complete_stencil(past["valid"] & good)
        values["voltage_cells"] = total(stable)
        dq = q - dt_ratio * cell_mean(previous["q"] - past["q"]) * ratio

    def density(volume, pressure):
        # bVol in RE/nT, P in nPa, area in m².
        return pressure_current(volume, pressure) * re / area

    for key in ("mhd", "rcm"):
        p, pn = previous[key], current[key]
        s, sn = p * v**GAMMA, pn * u**GAMMA
        st = np.gradient(s, dtheta, axis=1)
        sp = (np.roll(s, -1, 0) - np.roll(s, 1, 0)) / (2 * dphi)
        ds = -delta * (th * st + (ph + OMEGA) * sp)
        convection = -delta * (th * st + ph * sp)
        target = cell_mean(sn - s)
        weight = area * ratio
        if past is not None:
            sb = past[key] * past["v"] ** GAMMA
            ds_input = -delta * (dth * st + dph * sp)
            ds_change = target - dt_ratio * cell_mean(s - sb)
            response = density(v, ds_input / v**GAMMA)
            score(key + "_voltage_entropy", ds_change, cell_mean(ds_input), weight * stable)
            score(key + "_voltage_fac", dq, response, inv_w * stable)
            # Use the difference between complete model tendencies
            # as a control. Background gradients also change here.
            bt = np.gradient(sb, dtheta, axis=1)
            bp = (np.roll(sb, -1, 0) - np.roll(sb, 1, 0)) / (2 * dphi)
            before = -delta * ((th - dth) * bt + (ph + OMEGA - dph) * bp)
            score(key + "_tendency_entropy", ds_change, cell_mean(ds - before), weight * stable)
            change = density(v, ds / v**GAMMA) - density(past["v"], before / past["v"] ** GAMMA)
            score(key + "_tendency_fac", dq, change, inv_w * stable)
        score(key + "_entropy", target, cell_mean(ds), weight)
        score(key + "_entropy_no_rotation", target, cell_mean(convection), weight)
        score(key + "_entropy_rotation", target, cell_mean(ds - convection), weight)
        # Compare entropy-only and volume-only terms with their own
        # exact changes and the independently registered FAC change.
        q0 = density(v, p)
        fixed = density(v, (sn - s) / v**GAMMA)
        pred = density(v, ds / v**GAMMA)
        bare = density(v, convection / v**GAMMA)
        geometry = density(u, s / u**GAMMA) - q0
        conditional = geometry + density(u, ds / u**GAMMA)
        measured = density(u, pn) - q0
        changes[key] = pred
        changes[key + "_measured"] = measured
        score(key + "_fixed", fixed, pred, inv_w)
        score(key + "_pressure", measured, pred, inv_w)
        score(key + "_pressure_geometry", measured, geometry, inv_w)
        score(key + "_pressure_conditional", measured, conditional, inv_w)
        score(key + "_fac", q, pred, inv_w)
        score(key + "_fac_no_rotation", q, bare, inv_w)
        score(key + "_fac_geometry", q, geometry, inv_w)
        score(key + "_fac_conditional", q, conditional, inv_w)
        score(key + "_fac_measured", q, measured, inv_w)
        for label, expected, model, w in (
            ("entropy", target, cell_mean(ds), weight),
            ("fixed", fixed, pred, inv_w),
            ("pressure", measured, pred, inv_w),
            ("pressure_conditional", measured, conditional, inv_w),
            ("fac", q, pred, inv_w),
            ("fac_measured", q, measured, inv_w),
            ("fac_conditional", q, conditional, inv_w),
        ):
            score(key + "_local_" + label, expected, model, w * local)
        aperture_score(key + "_patch_fac", q, pred)
        aperture_score(key + "_patch_fac_measured", q, measured)
        aperture_score(key + "_patch_pressure", measured, pred)
        if key == "rcm":
            score("rcm_birk", dbirk, pred, inv_w)
            score("rcm_birk_measured", dbirk, measured, inv_w)
    return values, (mask, area, ratio, changes)


def frozen_lag(theta, phi, re):
    """Return an independent timing hypothesis in output steps.

    Use half a shear transit from step 1099. Map to the cut with
    a dipole and interpolate in latitude and periodic longitude.
    Unavailable long paths have NaN, so test timing only on the
    4–6 Earth-radius group where all shifts should be resolved.
    """
    path = ROOT.parent / "gap-mage-return-2026-12-26" / "return32.npz"
    with np.load(path) as f:
        use = (f["speed"] == "boris") & (f["step"] == 1099) & (f["lat_deg"] <= 66)
        lon, i = np.unique(f["lon_deg"][use], return_inverse=True)
        lat, j = np.unique(f["lat_deg"][use], return_inverse=True)
        grid = np.full((len(lon), len(lat)), np.nan)
        grid[i, j] = f["transit_s"][use] / 20
    if not np.isfinite(grid).all():
        raise ValueError("Require complete step-1099 flight times.")
    interpolate = RegularGridInterpolator(
        (np.r_[lon, lon[0] + 360], lat),
        np.vstack((grid, grid[:1])),
        bounds_error=False,
        fill_value=np.nan,
    )
    north_lat = np.degrees(np.arccos(np.minimum(1, np.sqrt(1.5 * re / RI) * np.sin(theta))))
    azimuth = (np.degrees(phi) - lon[0]) % 360 + lon[0]
    return cell_mean(interpolate((azimuth, north_lat)))


def aperture_history(records, lag_grid):
    """Analyze a five-minute block on fixed cells and apertures.

    Use disjoint sums of 10 s current increments at each cadence,
    or compare the central 18 changes to earlier and later pressure
    increments. Retain the same tube selection for all delays.
    """
    mask, area, ratio, fields = records[0]
    keep = mask >= 0
    for m, _, _, _ in records:
        keep &= mask == m
    bands, integrate = apertures(np.where(keep, mask, -1), area, ratio)
    selected = bands == 1
    lag_steps = (integrate(lag_grid * ratio) / integrate(ratio))[selected]
    if not np.all((lag_steps >= 0) & (lag_steps <= 6)):
        raise ValueError("Unresolved half-transit at a 4–6 RE patch.")
    timing = {
        "traced": lag_steps,
        "shuffled": np.random.default_rng(2007).permutation(lag_steps),
        "mean": np.full_like(lag_steps, np.mean(lag_steps)),
    }
    time_series = {k: np.stack([integrate(item[k]) for *_, item in records]) for k in fields}
    currents = time_series.pop("fac")
    values = {"cells": np.bincount(mask[keep], minlength=4)}

    def compare(name, y, x):
        values[name] = np.stack(
            [
                np.bincount(bands, weights=z.sum(axis=0), minlength=4)
                for z in (y * y, x * y, x * x, (x - y) ** 2)
            ]
        )

    for k, series in time_series.items():
        for length in (1, 3, 6, 10, 15, 30):
            edges = np.arange(0, len(records), length)
            compare(
                f"{k}_sum_{length * 10}",
                np.add.reduceat(currents, edges),
                np.add.reduceat(series, edges),
            )
        for lag in range(-6, 7):
            compare(f"{k}_lag_{lag * 10}", currents[6:24], series[6 - lag : 24 - lag])
        for label, shift in timing.items():
            tick = shift.astype(int)
            fraction = shift - tick
            row = np.arange(6, 24)[:, None] - tick
            col = np.flatnonzero(selected)
            prediction = series[row, col] * (1 - fraction) + series[row - 1, col] * fraction
            y = currents[6:24, selected]
            values[k + "_half_" + label] = np.array(
                [[z.sum()] for z in (y * y, prediction * y, prediction**2, (prediction - y) ** 2)]
            )
    return values


def summarize(rows):
    """Accumulate integrated errors over a contiguous interval."""
    result = {}
    for name in rows[-1]:
        a = np.sum([d[name] for d in rows if name in d], axis=0)
        if a.ndim == 1:
            result[name] = a.astype(int).tolist()
        else:
            y, xy, x, err = a
            result[name] = dict(
                relative=np.sqrt(err / y).tolist(),
                ratio=np.sqrt(x / y).tolist(),
                cosine=(xy / np.sqrt(x * y)).tolist(),
                reversed=np.sqrt((y + x + 2 * xy) / y).tolist(),
            )
    return result


def run(folder, steps):
    """One-step validation. Preserve chronological groups."""
    with h5py.File(sorted(folder.glob("*.gam.h5"))[0]) as f:
        re = f.attrs["tScl"] * 1e5
        polar = -2e-9 * f.attrs["MagM0"] * (re / RI) ** 3
    rows, records, windows = [], [], []
    with h5py.File(folder / "msphere.mix.h5") as mix, h5py.File(folder / "msphere.mhdrcm.h5") as c:
        past = previous = None
        for i in steps:
            label = f"Step#{i}"
            state = snapshot(c[label], mix[label])
            if previous is None and len(steps) == 360:
                lag_grid = frozen_lag(state["theta"], state["phi"], re)
            if previous is not None:
                cadence = 10.0 if len(steps) == 360 else 300.0
                if abs(state["t"] - previous["t"] - cadence) > 0.1:
                    raise ValueError("Unexpected output cadence.")
                metrics, record = budget(previous, state, re, polar, past)
                rows.append(metrics)
                if len(steps) == 360 and len(rows) >= 180:
                    records.append(record)
                    if len(records) == 30:
                        windows.append(aperture_history(records, lag_grid))
                        records.clear()
            past, previous = previous, state
            if len(rows) in (1, 30, 179, 359):
                print(i, len(rows), flush=True)
    if len(rows) == 359:
        return dict(
            history=summarize(windows),
            first=summarize(rows[:179]),
            held=summarize(rows[179:]),
            blocks=[summarize(rows[i : i + 30]) for i in range(179, 359, 30)],
        )
    return dict(all=summarize(rows))


def main():
    """Reproduce both archives."""
    ROOT.mkdir(exist_ok=True, parents=True)
    data = {"bands": BANDS}
    for case, (folder, steps) in CASES.items():
        data[case] = run(Path.home() / folder, steps)
    (ROOT / "transport.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
