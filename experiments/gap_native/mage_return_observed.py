"""Test delayed shear proxies on selected shells of the 2011 Dong run.

Use the first half for the stationary wave reference and pair mask.
Predict changes over the second half without adjusting the coupling
to observations. These are 10 s snapshots of a coupled MHD state.
Neither outgoing nor incoming characteristics were independently
controlled. The test cannot identify the causal response operator.

Run after experiments.gap_native.mage_return_paths. Only aggregate
scores are saved. The GAMERA velocity push affects the first cell.
"""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import mu_0
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve

from experiments.gap_native.mage_return import interval_kernel, profile, sections
from experiments.gap_native.mage_return_paths import ROOT
from pynamit.workflows.mage.gamera import GameraBoundaryReader
from pynamit.workflows.mage.plasma import read_gamera_run_metadata

SHELLS = (0, 2, 7)
STEP = 10.0
TRAIN = 180
BINS = 60


def samples(root):
    """Read 360 pairs of local electric and magnetic shear proxies.

    At both ends t = east × b0 has a poleward component. Project
    east perpendicular to b0 before computing E_t = -B0 v_east.
    Save dB_east after subtracting the native cell-averaged dipole.
    The circulation associated with pressure and other wave families
    can have the same polarization. We use one transverse component
    and do not interpret it as an isolated eigenmode.
    """
    info = read_gamera_run_metadata(root / "volt-019.out")
    assert info["boris_correction"] and info["ionosphere_velocity_push"]
    assert info["ionosphere_velocity_push_cells"] == 1
    with (
        GameraBoundaryReader(root, radial_indices=SHELLS) as g,
        h5py.File(root / "msphere.mhdrcm.h5") as coupling,
    ):
        steps = g.steps[1:]
        np.testing.assert_array_equal(steps, np.arange(1099, 1459))
        spacing = np.diff(g.time_seconds[1:])
        np.testing.assert_allclose(spacing, STEP, atol=0.04)
        r = np.linalg.norm(g.position_m, axis=0)
        radial = g.position_m / r
        x, y, z = radial
        phi = np.arctan2(y, x)
        apex = r / g.length_scale_m / (x * x + y * y)
        B0 = np.linalg.norm(g.B0, axis=0)
        b0 = g.B0 / B0
        br = np.sum(radial * b0, axis=0)
        east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        east -= b0 * np.sum(east * b0, axis=0)
        east /= np.linalg.norm(east, axis=0)
        np.testing.assert_allclose(z, -z[..., ::-1], atol=1e-12)
        np.testing.assert_allclose(x, x[..., ::-1], atol=1e-12)
        np.testing.assert_allclose(y, y[..., ::-1], atol=1e-12)
        np.testing.assert_allclose(B0, B0[..., ::-1], rtol=1e-6)
        use = (z > 0) & (apex >= 3) & (apex < 6)
        shell, j, k = np.nonzero(use)
        pair = shell[:, None], j[:, None], np.column_stack((k, -1 - k))
        assert np.all(br[pair] * [-1, 1] > 0)

        # Closest northern MHD-RCM label at the 6500 km shell.
        # Test its reported southern endpoint against its mirror.
        theta = np.arcsin(np.sqrt(6500e3 / g.length_scale_m / apex[use]))
        first = coupling["Step#1099"]
        col = first["colat"][0].astype(float)
        assert col.min() <= theta.min() <= theta.max() <= col.max()
        row = np.rint((theta - col[0]) / np.mean(np.diff(col))).astype(int)
        p = np.rint(phi[use] * 358 / (2 * np.pi)).astype(int) % 358
        lon_ref = first["aloct"][:358, 0][p].astype(float)
        th_ref = col[row]
        saved = dict(
            shell=np.array(SHELLS)[shell],
            longitude=phi[use],
            apex=apex[use],
            radius=r[use],
            projected_area=(g.solid_angle * r**2 * abs(br))[pair],
        )
        shape = (len(steps), len(shell))
        speed, electric, magnetic = np.empty((3, *shape, 2))
        valid = np.empty(shape, dtype=bool)
        for it, step in enumerate(steps):
            a = g.read(step)
            electric[it] = (-B0 * np.sum(a["velocity"] * east, axis=0))[pair]
            magnetic[it] = np.sum((a["B"] - g.B0) * east, axis=0)[pair]
            rho = a["number_density"] * info["mass_per_number_kg"]
            speed[it] = (B0 / np.sqrt(mu_0 * rho + (B0 / info["boris_speed_m_s"]) ** 2))[pair]
            q = coupling[f"Step#{step}"]
            assert abs(q.attrs["time"] - g.time_seconds[it + 1]) < 0.001

            def read(key, q=q):
                return q[key][:358][p, row].astype(float)

            south = np.radians(90 + read("latc"))
            lon = np.radians(read("lonc"))
            hav = np.sin((south - th_ref) / 2) ** 2
            hav += np.sin(th_ref) * np.sin(south) * np.sin((lon - lon_ref) / 2) ** 2
            valid[it] = (
                (read("IOpen") != 1)
                & (read("bVol") > 0)
                & (south < np.pi / 2)
                & (hav < np.sin(np.radians(0.25)) ** 2)
            )

    # A fixed power norm for the full record. In this polarization
    # out² - in² = A b_r E_t dB_east / mu0 at either end.
    v = np.median(speed[:TRAIN], axis=0)
    w = np.sqrt(saved["projected_area"] / (mu_0 * v))
    signed = magnetic * np.array([-1, 1])
    outgoing = (electric + v * signed) * w / 2
    incoming = (electric - v * signed) * w / 2
    poynting = saved["projected_area"] * electric * signed / mu_0
    residual = (outgoing**2 - incoming**2) - poynting
    assert abs(residual).max() < 1e-12 * abs(poynting).max()
    return dict(
        **saved,
        valid=valid,
        incoming=np.diff(incoming, axis=0),
        outgoing=np.diff(outgoing, axis=0),
        earth_radius=g.length_scale_m,
    )


def trimmed_rays(paths, radius, seed, phi):
    """Interpolate the initial 1.5 RE ray table to native shell cells.

    Trim the path at both crossings of each requested radius. The
    kernel is evaluated along normalized transit coordinates, using
    the same two bracketing radii for every point on a shell. The
    northern launch label is assigned using its dipole mapping.
    """
    use = (
        (paths["run"] == "dong")
        & (paths["step"] == 1099)
        & (paths["lat_deg"] >= 45)
        & (paths["lat_deg"] <= 60)
    )
    tau, Y = profile(paths, use, speed="boris")
    r = np.linalg.norm(paths["xyz_m"][use], axis=-1)
    lon, x = np.unique(paths["lon_deg"][use], return_inverse=True)
    lat, y = np.unique(paths["lat_deg"][use], return_inverse=True)
    radii = np.array([radius.min(), radius.max()])
    grid = np.full((2, len(lon), len(lat), tau.shape[-1], 2), np.nan)
    for n, rc in enumerate(radii):
        for index, (dist, time, admit) in enumerate(zip(r, tau, Y, strict=True)):
            interior = np.flatnonzero(dist > rc)
            i, j = interior[0], interior[-1]
            assert j - i + 1 == len(interior)
            left = np.interp(rc, dist[i - 1 : i + 1], time[i - 1 : i + 1])
            right = np.interp(rc, dist[j : j + 2][::-1], time[j : j + 2][::-1])
            t = np.linspace(left, right, tau.shape[-1])
            grid[n, x[index], y[index], :, 0] = t - left
            grid[n, x[index], y[index], :, 1] = np.interp(t, time, admit)
    assert np.isfinite(grid).all()
    interpolator = RegularGridInterpolator(
        (radii, np.r_[lon, lon[0] + 360], lat), np.concatenate((grid, grid[:, :1]), axis=1)
    )
    phase = (np.degrees(phi) - lon[0]) % 360 + lon[0]
    match = interpolator((radius, phase, seed))
    return match[..., 0], match[..., 1]


def return_signals(outgoing, tau, Y, *, count=8):
    """Separate same-bin, past and counterfactual predictions.

    Use the interval kernel as a discrete delay filter on snapshots.
    Linear interpolation between sampled times is an approximation.
    Swapping the two launch signals in only the transmission block
    makes a same-side control with the identical flight times.
    """
    flight = tau[:, -1]
    assert np.min(flight) >= STEP and np.max(flight) < (BINS - 1) * STEP
    _, layer = sections(tau, Y, count=count)
    k = np.stack(
        [
            interval_kernel(t, yy, end, STEP, BINS)
            for t, yy, end in zip(flight, layer, Y[:, [0, -1]], strict=True)
        ],
        axis=1,
    )
    np.testing.assert_allclose(k[0, :, 0, 1], 0, atol=1e-15)
    now = np.einsum("nij,tnj->tni", k[0], outgoing)
    k[0] = 0
    past, wrong = np.zeros_like(outgoing), np.zeros_like(outgoing)
    length = len(outgoing)
    for i in range(2):
        for j in range(2):
            signal = fftconvolve(outgoing[:, :, j], k[:, :, i, j], axes=(0,))[:length]
            past[:, :, i] += signal
            if i == j:
                wrong[:, :, i] += signal
            else:
                wrong[:, :, i] += fftconvolve(outgoing[:, :, i], k[:, :, i, j], axes=(0,))[:length]
    delayed = transmission(outgoing, flight)
    # An extra lag preserves the interpolation weights while
    # deliberately shifting the flight time by a full snapshot.
    late = np.concatenate((np.zeros_like(delayed[:1]), delayed[:-1]), axis=0)
    return dict(full=past + now, past=past, same_end=wrong, pure_delay=delayed, late=late, now=now)


def transmission(outgoing, flight):
    """Delay the opposite end by a specified flight time per pair."""
    tick = flight / STEP
    lag = tick.astype(int)
    fraction = (tick - lag)[:, None]
    a = np.pad(outgoing, ((BINS, 0), (0, 0), (0, 0)))
    row = BINS + np.arange(len(outgoing))[:, None] - lag
    col = np.arange(len(flight))
    return a[row, col, ::-1] * (1 - fraction) + a[row - 1, col, ::-1] * fraction


def compare(incoming, predictions):
    """Normalize errors by persistence over the same window."""

    def norm(x):
        return float(np.sqrt(np.sum(x * x)))

    d = norm(incoming)
    odd = np.diff(incoming, axis=-1)
    odd_norm = norm(odd)
    result = {"odd_fraction": 0.5 * (odd_norm / d) ** 2}
    for name, p in predictions.items():
        err = incoming - p
        result[name] = dict(
            relative=norm(err) / d,
            odd_relative=norm(np.diff(err, axis=-1)) / odd_norm,
            signal=norm(p) / d,
        )
    return result


def run():
    """Evaluate one-step predictions and same-bin residuals."""
    a = samples(Path.home() / "Gamera_Dong")
    with np.load(ROOT / "paths.npz") as f:
        paths = dict(f)
    results = {}
    for shell in SHELLS:
        all_cells = a["shell"] == shell
        ix = all_cells & np.all(a["valid"][:TRAIN], axis=0)
        L = a["apex"][ix]
        radius = a["radius"][ix]
        seed = np.degrees(np.arccos(np.sqrt(1.5 / L)))
        tau, Y = trimmed_rays(paths, radius, seed, a["longitude"][ix])
        outgoing = a["outgoing"][:, ix]
        predictions = return_signals(outgoing, tau, Y)
        fine = return_signals(outgoing, tau, Y, count=32)
        for name in ("past", "same_end", "full", "now"):
            predictions[f"{name}_32"] = fine[name]
        del fine
        incoming = a["incoming"][:, ix]
        predictions["extrapolate"] = np.concatenate(
            (np.zeros_like(incoming[:1]), incoming[:-1]), axis=0
        )
        rows = {}
        for label, select in (("3-6", L > 0), ("3-4", L < 4), ("4-6", L >= 4)):
            row = dict(
                pairs=int(np.sum(select)),
                flight_s=np.percentile(tau[select, -1], [10, 50, 90]).tolist(),
                paired_fraction=float(a["valid"][TRAIN:, ix][:, select].mean()),
            )
            # Preserve the launch record at each cell. Shuffle only
            # flight times within the subgroup, or assign its median.
            # Both controls use only precomputed step 1099 geometry.
            subset = {k: v[:, select] for k, v in predictions.items()}
            flight = tau[select, -1]
            subset["median_delay"] = transmission(
                outgoing[:, select], np.full_like(flight, np.median(flight))
            )
            subset["shuffled_delay"] = transmission(
                outgoing[:, select], np.random.default_rng(391).permutation(flight)
            )
            for name, r in (
                ("first", slice(BINS, TRAIN - 1)),
                ("held_out", slice(TRAIN - 1, None)),
            ):
                row[name] = compare(incoming[r, select], {k: v[r] for k, v in subset.items()})
            row["held_out_5min"] = []
            for start in range(TRAIN - 1, len(incoming), 30):
                r = slice(start, start + 30)
                error = compare(incoming[r, select], {k: v[r] for k, v in subset.items()})
                row["held_out_5min"].append({k: error[k]["relative"] for k in subset})
            rows[label] = row
        results[shell] = dict(
            total_pairs=int(all_cells.sum()),
            radius_RE=np.percentile(radius / a["earth_radius"], [10, 50, 90]).tolist(),
            bands=rows,
        )
        print(shell, rows["3-6"]["held_out"], flush=True)
    (ROOT / "observed.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
