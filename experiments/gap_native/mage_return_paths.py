"""Trace north-to-south paths through frozen GAMERA output volumes.

The native archive is in SM coordinates with the dipole axis along Z
and a mesh rotationally symmetric around X. Subtract the stored
background before interpolation and restore the analytic dipole.
Use Earth radii for tracing and SI for the returned profiles.
"""

import json
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c, mu_0
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[2] / "output/gap-mage-return-2026-12-26"
CASES = {"dong": ("Gamera_Dong", (1099, 1320, 1458)), "control": ("mage-data", (1, 12))}
RC = 1.5
LIMIT = 20.0
NODES = 257
MASS = 1.67e-27
LAT = np.r_[np.arange(2.5, 61, 2.5), 62, 64, 66, 68, 70]
LON = np.arange(15, 360, 30)
FIELDS = ("Bx", "By", "Bz", "D", "P", "Vx", "Vy", "Vz")


def norm(p):
    """Euclidean vector length on the final axis."""
    return np.linalg.norm(p, axis=-1)


class Volume:
    """A meridional triangulation and periodic azimuthal interpolant."""

    def __init__(self, folder, step):
        files = sorted(folder.glob("msphere_*.gam.h5"))
        blocks = int(np.sqrt(len(files)))
        if blocks not in (4, 8) or len(files) != blocks**2:
            raise ValueError("Expected the Dong or control grid.")
        n, nk = 24 * blocks, 32 * blocks
        grid = np.empty((n, n, 2))
        self.data = np.empty((n, n, nk, 8), dtype=np.float32)
        for k, path in enumerate(files):
            i, j = divmod(k, blocks)
            if f"_{i:04}_{j:04}_0000.gam." not in path.name:
                raise ValueError("Unexpected MPI layout.")
            a = slice(24 * i, 24 * (i + 1)), slice(24 * j, 24 * (j + 1))
            with h5py.File(path) as f:
                g = f[f"Step#{step}"]
                if k == 0:
                    self.moment = f.attrs["MagM0"]
                    self.re = f.attrs["tScl"] * 1e5
                    self.time = g.attrs["time"]
                if f.attrs["UnitsID"] != b"EARTH" or g.attrs["time"] != self.time:
                    raise ValueError("Inconsistent volume units or timestamp.")
                corners = np.stack([f[q][0].T for q in ("X", "Y")], axis=-1).astype(float)
                grid[a] = sum(corners[b : b + 24, c : c + 24] for b in (0, 1) for c in (0, 1)) / 4
                tile = self.data[a]
                for m, name in enumerate(FIELDS):
                    tile[..., m] = g[name][:].T
                    if m < 3:
                        tile[..., m] -= f[name + "0"][:].T
                # The control has no run log. Verify the density mass
                # independently via Cs² = (5/3) P / rho.
                cs = g["Cs"][:].T
                mass = (5 / 3) * 1e-21 * tile[..., 4] / (tile[..., 3] * cs**2)
                if not np.allclose(mass, MASS, rtol=3e-6, atol=0):
                    raise ValueError("Inconsistent density/pressure/sound speed.")
        # Across the unsampled inner half-cell hold the first cell
        # plasma state and perturbation fixed, retaining the dipole.
        ghost = grid[0] * (1.45 / norm(grid[0]))[:, None]
        # Boundary of the sampled mesh near either end of the SM X axis.
        self.first_ring = np.vstack((grid[::-1, -1], grid[:, 0]))
        self.tri = Delaunay(np.vstack((ghost, grid.reshape(-1, 2))))
        self.half = norm(grid[0]).max()
        self.data = self.data.reshape(-1, nk, 8)
        self.n = n

    def values(self, p, full=False, *, root_density=False):
        """Interpolate in the meridional mesh and periodic azimuth."""
        x = np.column_stack((p[:, 0], np.hypot(p[:, 1], p[:, 2])))
        idx = self.tri.find_simplex(x)
        matrix = self.tri.transform[idx]
        w = np.einsum("ijk,ik->ij", matrix[:, :2], x - matrix[:, 2])
        w = np.column_stack((w, 1 - w.sum(axis=1)))
        vertices = self.tri.simplices[idx]
        ii = np.where(vertices < self.n, vertices, vertices - self.n)
        nk = self.data.shape[1]
        azimuth = np.arctan2(p[:, 2], p[:, 1]) * nk / (2 * np.pi) - 0.5
        k = np.floor(azimuth).astype(int)
        a = (azimuth - k)[:, None]
        data = self.data if full else self.data[:, :, :3]
        if root_density:
            data = self.data[..., 3:4]
        lower = data[ii, k[:, None] % nk]
        upper = data[ii, (k[:, None] + 1) % nk]
        if root_density:
            lower, upper = np.sqrt(lower.astype(float)), np.sqrt(upper.astype(float))
        v = (1 - a) * np.einsum("ij,ijk->ik", w, lower)
        v += a * np.einsum("ij,ijk->ik", w, upper)
        v[idx < 0] = np.nan
        if root_density:
            return v[:, 0]
        r = norm(p)[:, None]
        v[:, :3] += self.moment / r**3 * (3 * p[:, 2, None] * p / r**2 - [0, 0, 1])
        return v


def trace(field, lat, lon, ds):
    """Trace against B to the first return to the inner sphere."""
    lat, lon = np.radians(lat), np.radians(lon)
    p = RC * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    status = np.full(len(p), "too_long", dtype="U14")
    live = np.arange(len(p))
    positions = [p.copy()]
    count = np.zeros(len(p), dtype=int)
    for k in range(5000):
        x = p[live]
        step = ds * np.minimum(norm(x), 8)
        b = field.values(x)
        good = np.isfinite(b).all(axis=1) & (norm(b) > 0)
        mid = x[good] - b[good] * (step[good] / (2 * norm(b[good])))[:, None]
        bm = np.full_like(b, np.nan)
        bm[good] = field.values(mid)
        good &= np.isfinite(bm).all(axis=1) & (norm(bm) > 0)
        delta = np.full_like(b, np.nan)
        delta[good] = -bm[good] * (step[good] / norm(bm[good]))[:, None]
        end = x + delta
        r = norm(end)
        done = r <= RC
        if np.any(done):
            dot = (x[done] * delta[done]).sum(axis=1)
            h = norm(x[done]) ** 2 - RC**2
            root = h / (-dot + np.sqrt(np.maximum(0, dot**2 - step[done] ** 2 * h)))
            end[done] = x[done] + root[:, None] * delta[done]
            status[live[done]] = np.where(end[done, 2] < 0, "returned", "same_side")
            count[live[done]] = k + 2
        status[live[~good]] = "unresolved"
        status[live[r > LIMIT]] = "beyond_limit"
        p[live] = end
        positions.append(p.copy())
        live = live[good & ~done & (r <= LIMIT)]
        if not len(live):
            break
    xyz = np.full((len(p), NODES, 3), np.nan)
    lengths = np.full(len(p), np.nan)
    paths = np.array(positions)
    for j in np.flatnonzero(status == "returned"):
        ray = paths[: count[j], j]
        s = np.r_[0, np.cumsum(norm(np.diff(ray, axis=0)))]
        lengths[j] = s[-1]
        for a in range(3):
            xyz[j, :, a] = np.interp(np.linspace(0, s[-1], NODES), s, ray[:, a])
    return xyz, lengths, status


def profiles(field, lat, lon, ds=0.006, angle=0.1):
    """Evaluate spacing at equal relative arclength.

    Centered differences follow the two neighboring rays.
    Project out the component along B, so any relabeling along
    the ray drops out in the small-separation limit. width_m is
    the resulting distance per radian of seed longitude.
    """
    x, length, status = trace(field, np.tile(lat, 3), np.r_[lon, lon - angle, lon + angle], ds)
    xyz, left, right = np.split(x, 3)
    status = status.reshape(3, -1)
    bad_pair = (status[0] == "returned") & (status[1:] != "returned").any(axis=0)
    status = status[0].copy()
    status[bad_pair] = "lost_neighbor"
    valid = status == "returned"
    vals = np.full((*xyz.shape[:2], 8), np.nan)
    vals[valid] = field.values(xyz[valid].reshape(-1, 3), True).reshape(-1, NODES, 8)
    mag = norm(vals[:, :, :3])
    along = -vals[:, :, :3] / mag[:, :, None]
    flow = 1e3 * vals[:, :, 5:]
    tangent = (right - left) * field.re / (2 * np.radians(angle))
    width = norm(np.cross(tangent, along))
    rho = vals[:, :, 3] * 1e6 * MASS
    values = dict(
        s_m=length[: len(lat), None] * np.linspace(0, field.re, NODES),
        xyz_m=xyz * field.re,
        B_T=mag * 1e-9,
        rho_kg_m3=rho,
        va_m_s=mag * 1e-9 / np.sqrt(mu_0 * rho),
        pressure_Pa=vals[:, :, 4] * 1e-9,
        u_parallel_m_s=(flow * along).sum(axis=-1),
        u_perp_m_s=norm(np.cross(flow, along)),
        br_T=(xyz * vals[:, :, :3]).sum(axis=-1) * 1e-9 / norm(xyz),
        width_m=width,
    )
    if np.any(values["br_T"][valid, 0] >= 0) or np.any(values["br_T"][valid, -1] <= 0):
        raise ValueError("Unexpected crossing orientation for a returning ray.")
    for v in values.values():
        v[~valid] = np.nan
        if not np.isfinite(v[valid]).all():
            raise ValueError("Path crosses unresolved cells.")
    return dict(valid=valid, status=status, lat_deg=lat, lon_deg=lon, **values)


def check_mapping(folder, step, field, rays):
    """Compare dipole continuations against the MHD–RCM grid.

    Require no +1 open flags at the four bracketing native points
    for the conjugate check. In these archives both -1 and 0 have
    southern conjugate coordinates, but only -1 has toMHD = 1.
    Densities here belong to the companion model and serve as checks.
    """
    lon = np.radians(rays["lon_deg"])
    ratio = np.sqrt(6.5e6 / (RC * field.re))
    theta = np.arcsin(np.cos(np.radians(rays["lat_deg"])) * ratio)
    with h5py.File(folder / "msphere.mhdrcm.h5") as f:
        g = f[f"Step#{step}"]
        if g.attrs["time"] != field.time:
            raise ValueError("MHD–RCM snapshot is not paired with GAMERA.")
        p = np.linspace(0, 2 * np.pi, 359)
        t = g["colat"][0].astype(float)
        np.testing.assert_allclose(g["aloct"][:-1, 0], p[:-1], atol=1e-6)
        flags = g["IOpen"][:]
        if not np.isin(flags, [-1, 0, 1]).all() or not np.array_equal(g["toMHD"][:], flags == -1):
            raise ValueError("Unexpected MHD–RCM topology codes.")
        flags[-1] = flags[0]
        i = np.searchsorted(p, lon)
        j = np.searchsorted(t, theta)
        if np.any((j == len(t)) | (j == 0)):
            raise ValueError("Seeds lie outside the MHD–RCM grid.")
        neighbors = np.stack([flags[i - a, j - b] for a in (0, 1) for b in (0, 1)])
        opened = (neighbors == 1).sum(axis=0)

        def sample(u):
            u[-1] = u[0]
            return RegularGridInterpolator((p, t), u)((lon, theta))

        latc = np.radians(g["latc"][:].astype(float))
        if np.any(latc[flags != 1] >= 0):
            raise ValueError("Missing southern MHD–RCM conjugate.")
        lonc = np.radians(g["lonc"][:].astype(float))
        conjugate = np.stack(
            [
                sample(np.cos(latc) * np.cos(lonc)),
                sample(np.cos(latc) * np.sin(lonc)),
                sample(np.sin(latc)),
            ],
            axis=-1,
        )
        np_ion = sample(g["Npsph"][:])
        n_mhd = sample(g["Nmhd"][:])
    end = rays["xyz_m"][:, -1, :] / (RC * field.re)
    end[:, :2] *= ratio
    end[:, 2] = -np.sqrt(1 - norm(end[:, :2]) ** 2)
    error = np.degrees(np.arccos(np.clip((end * conjugate).sum(axis=1) / norm(conjugate), -1, 1)))
    error[opened > 0] = np.nan
    rays.update(
        open_flags=opened, conjugate_error_deg=error, npsph_m3=np_ion * 1e6, nmhd_m3=n_mhd * 1e6
    )
    return (neighbors == -1).all(axis=0)


def sample(name, step):
    """Extract one archive time and retain every attempted ray."""
    path = Path.home() / CASES[name][0]
    field = Volume(path, step)
    ca = np.nan
    if name == "dong":
        from pynamit.workflows.mage.plasma import read_gamera_run_metadata

        ca = read_gamera_run_metadata(path / "volt-019.out")["boris_speed_m_s"]
    lat, lon = [x.ravel() for x in np.meshgrid(LAT, LON)]
    result = profiles(field, lat, lon)
    result.update(
        run=np.repeat(name, len(lat)),
        step=np.repeat(step, len(lat)),
        ca_m_s=np.repeat(ca, len(lat)),
        re_m=np.repeat(field.re, len(lat)),
        time_s=np.repeat(field.time, len(lat)),
    )
    coupled = check_mapping(path, step, field, result)
    more = profiles(field, lat, lon, ds=0.003, angle=0.05)
    interior = result["valid"] & more["valid"]
    s = result["s_m"][interior]
    v = result["va_m_s"][interior]
    t = np.trapezoid(1 / v, s, axis=1)
    refined = np.trapezoid(1 / more["va_m_s"][interior], more["s_m"][interior], axis=1)
    width = result["width_m"][interior]
    compare = more["width_m"][interior]
    paired = result["open_flags"][interior] == 0
    superluminal = v[paired] > c
    density = result["rho_kg_m3"][interior][paired] / (MASS * 1e6)
    # Profile interpolation and tracer convergence are separate.
    # Keeping alternate samples tests quadrature of the same path.
    decimated = np.trapezoid(1 / v[:, ::2], s[:, ::2], axis=1)

    # A sharp density front is sensitive to the interpolated quantity.
    # At fixed B, averaging sqrt(D) gives a lower slowness than taking
    # sqrt of the averaged D (Jensen). This sensitivity test leaves
    # unresolved profile error unconstrained.
    xyz = result["xyz_m"][interior] / field.re
    root = field.values(xyz.reshape(-1, 3), root_density=True).reshape(s.shape)
    slow = root * np.sqrt(mu_0 * MASS * 1e6) / result["B_T"][interior]
    if np.any(slow * v > 1 + 1e-10):
        raise ValueError("Nonconvex density interpolation.")
    shift = 1 - np.trapezoid(slow, s, axis=1) / t
    # Time inside the inner half-cell. Approximate the fractional
    # length under the first center by a linear crossing per segment.
    r = norm(xyz)
    r0 = np.minimum(r[:, 1:], r[:, :-1])
    dr = np.abs(np.diff(r, axis=1))
    fraction = np.clip((field.half - r0) / np.maximum(dr, 1e-12), 0, 1)
    dt = 0.5 * (1 / v[:, 1:] + 1 / v[:, :-1]) * np.diff(s, axis=1)
    half_cell = (fraction * dt).sum(axis=1) / t

    def errors(relative):
        return np.percentile(np.abs(relative[paired]), [50, 95, 100]).tolist()

    by_latitude = []
    for angle in np.unique(lat[interior][paired]):
        select = paired & (lat[interior] == angle)
        by_latitude.append(
            dict(
                lat_deg=float(angle),
                rays=int(select.sum()),
                T_s=float(np.median(t[select])),
                fraction_T_inner_half_cell=float(np.median(half_cell[select])),
                rel_T_sqrt_density=float(np.median(shift[select])),
            )
        )
    metrics = dict(
        name=name,
        step=step,
        valid=int(result["valid"].sum()),
        closed_flags_and_returned=int(paired.sum()),
        all_four_toMHD_and_returned=int(coupled[interior].sum()),
        median_p95_max_conjugate_deg=errors(result["conjugate_error_deg"][interior]),
        superluminal_rays=int(superluminal.any(axis=1).sum()),
        superluminal_nodes=int(superluminal.sum()),
        peak_classical_speed_over_c=float(v[paired].max() / c),
        minimum_paired_D_cm3=float(density.min()),
        max_first_center_re=float(field.half),
        median_p95_max_rel_T_sqrt_density=errors(shift),
        median_p95_max_fraction_T_inner_half_cell=errors(half_cell),
        median_by_latitude=by_latitude,
        median_p95_max_T_129_vs_257=errors(decimated / t - 1),
        median_p95_max_paired_rel_T=errors(t / refined - 1),
        median_p95_max_paired_rel_width=errors(norm(width - compare) / norm(compare)),
        changes=int(np.count_nonzero(result["valid"] != more["valid"])),
        median_p95_max_rel_T=np.percentile(abs(t / refined - 1), [50, 95, 100]).tolist(),
        median_p95_max_rel_width=np.percentile(
            norm(width - compare) / norm(compare), [50, 95, 100]
        ).tolist(),
        minimum_D_cm3=float(field.data[..., 3].min()),
        cells_at_or_below_1e_minus4=int(np.count_nonzero(field.data[..., 3] <= 1.00001e-4)),
        count_cells=int(field.data[..., 3].size),
    )
    # The instantaneous conjugate check does not establish that
    # the same tube returns after a time-dependent two-way exchange.
    print(metrics, flush=True)
    return result, metrics


def run():
    """Write frozen rays and resolution checks."""
    results = []
    checks = []
    for name, (_, steps) in CASES.items():
        for step in steps:
            rays, metrics = sample(name, step)
            results.append(rays)
            checks.append(metrics)
    joined = {name: np.concatenate([r[name] for r in results]) for name in results[0]}
    ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "paths.new.npz", **joined)
    (ROOT / "paths.new.npz").replace(ROOT / "paths.npz")
    (ROOT / "paths.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
