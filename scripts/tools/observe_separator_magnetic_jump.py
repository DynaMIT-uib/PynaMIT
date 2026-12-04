"""Observe magnetic transmission across the interior IGRF separator.

In benchmark units n cross [b] = K, n.[b] = 0 and K = sigma B0/|grad u|,
with n pointing from closed to upper-connected lines. Trace the target
geometry independently. A difference at finite physical separation
also includes the smooth field's variation.
Neither the expected jump nor any electric observation sets the field.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.observe_sheet_poloidal_endpoints import (
    INNER,
    OUTER,
    CurrentBasis,
    finite_sheet_source,
    load_tube_geometry,
    poloidal_field_coefficients,
    potential_modes,
    source_pairings,
    spherical_arrays,
)
from scripts.tools.prepare_sheet_ribbon_maps import poloidal_current_field

# isort: split
from experiments.igrf.toroidal_energy import sheet_current_curves
from scripts.tools.check_igrf_currents import apex_sphere_samples
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_radial_current import sheet_jump_components
from scripts.tools.check_igrf_tube_field import tube_curve_grid, tube_sheet_geometry


def separator_probes(field, radii, longitudes, distances, step):
    """Trace the central line and its neighbours to each exact sphere.

    Distances are one-sided spherical arc lengths in reference radii. At
    fixed r, X_u and X_v span the sphere. The full dual grad u
    annihilates X_v and B0, independently of the source interpolant.
    """
    v = np.asarray(longitudes)
    u = np.tile(OUTER + step * np.array([0, -1, 1, 0, 0]), len(v))
    lon = (v[:, None] + step * np.array([0, 0, 0, -1, 1])).ravel()
    x, B, _ = apex_sphere_samples(field, u, lon, radii, rtol=2e-12)
    # r, apex longitude, leg, stencil, Cartesian
    x, B = (arr.reshape(2, len(radii), len(v), 5, 3).transpose(1, 2, 0, 3, 4) for arr in (x, B))
    center, background = x[..., 0, :], B[..., 0, :]
    xu, xv = (x[..., 2, :] - x[..., 1, :]) / (2 * step), (x[..., 4, :] - x[..., 3, :]) / (2 * step)
    dual = np.cross(xv, background)
    grad = dual / np.sum(dual * xu, axis=-1, keepdims=True)
    normal = grad / np.linalg.norm(grad, axis=-1, keepdims=True)
    er = center / np.asarray(radii)[:, None, None, None]
    across = grad - er * np.sum(er * grad, axis=-1, keepdims=True)
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    angles = (np.asarray(distances)[None, :, None] / np.asarray(radii)[:, None, None]) * [-1, 1]
    c, s = (fn(angles)[:, None, None, :, :, None] for fn in (np.cos, np.sin))
    points = np.asarray(radii)[:, None, None, None, None, None] * (
        c * er[..., None, None, :] + s * across[..., None, None, :]
    )
    full, tor = sheet_jump_components(*(a.reshape(-1, 3) for a in (center, background, grad)))
    return dict(
        center=center,
        normal=normal,
        points=points,
        background=background,
        grad_u=grad,
        required_full=full.reshape(center.shape),
        required_toroidal=tor.reshape(center.shape),
    )


def native_sheet_field(chart, r, longitude, points, m, rule):
    """Free poloidal, upper image and toroidal fields per sheet mode.

    The toroidal Green kernel acts on outward j_r dS on the sphere.
    The poloidal kernel acts on directed J dV along each complete leg.
    Both integrate the line measure, not a broadened sheet.
    """
    q, nq = rule
    z, w = roots_legendre(nq)
    h = (1 + z) / 2
    v = longitude + np.pi * np.r_[-(h**2), h**2]
    weights = np.tile(np.pi * h * w, 2)
    sheet = tube_sheet_geometry(chart)
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profiles = source_profile("sheet", np.full_like(v, OUTER), v, 0, m) * (flux * weights)[:, None]
    z, w = roots_legendre(q)
    h = (1 + z) / 2
    fs = np.sqrt((OUTER - r) / (OUTER - INNER))
    f = fs + np.array([-fs, 1 - fs])[:, None] * h**2
    wf = np.array([fs, 1 - fs])[:, None] * h * w
    # The final node is the sphere intersection, used only by b_T.
    x, xf = tube_curve_grid(chart, [0.0], v, np.r_[f.ravel(), fs])
    on_sphere = x[0, :, -1] / r
    src, current = (a[0, :, :-1].reshape(len(v), 2, q, 2, 3) for a in (x, xf))
    inside = np.array([True, False])[None, None, :, None, None]
    result = np.empty((len(points), 3, 3, 2, 2 * m + 1))
    for start in range(0, len(points), 4):
        part = slice(start, start + 4)
        target = points[part]
        for k, b in enumerate(
            poloidal_current_field(
                target[:, None, None, None, None], src, current, upper_radius=OUTER, inside=inside
            )
        ):
            result[part, k] = np.einsum(
                "pvijlc,ij,vm,l->pclm", b, wf, profiles, [-1, 1], optimize=True
            )
        n = (target / r)[:, None, None]
        delta = on_sphere[None] - n
        tor = -np.cross(n, delta) / (2 * np.pi * r * np.sum(delta**2, axis=-1, keepdims=True))
        result[part, 2] = np.einsum("pvlc,vm,l->pclm", tor, profiles, [1, -1], optimize=True)
    return result


def finite_sheet_modes(geometry, basis, modes, radii, options):
    """Reproduce this observer's own poloidal AND toroidal sheet field.

    Its j_r is an unfactored Chebyshev interpolant in sqrt(R-r).
    Interpolate the sheet moments from those same nodes, rather than
    subtracting a newly projected, off-node j_r from an older field.
    """
    nr, nv = options["radial_order"], options["longitudes"]
    ell = np.asarray(basis.n)
    opt = dict(
        source="independent-segments",
        current_field="free",
        quadrature_order=options["green_order"],
    )
    co = finite_sheet_source(geometry, basis, modes, nr, nv)
    pol = poloidal_field_coefficients(ell, co, np.r_[radii, OUTER], **opt)
    del co
    upper = -OUTER * pol[-1, 1]
    pol = pol[:-1] + np.stack(
        [potential_modes(ell, r, np.zeros_like(upper), upper)[:2] for r in radii]
    )
    f = (1 + np.cos(np.pi * (np.arange(nr) + 0.5) / nr)) / 2
    target = 2 * np.sqrt((OUTER - np.asarray(radii)) / (OUTER - INNER)) - 1
    weights = dct(chebvander(target, nr - 1), type=3, axis=-1) / nr
    v = np.arange(nv) * 2 * np.pi / nv
    # Scalar norm and eigenvalue of radial Ampere's law.
    factor = (2 * np.pi / nv) * (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    tor = np.zeros_like(pol[:, 0])
    for i, r in enumerate(OUTER - (OUTER - INNER) * f**2):
        n, _, outward = sheet_current_curves(
            geometry["cap"], r, v, modes, longitude_degree=(modes.shape[1] - 1) // 2
        )
        moment = source_pairings(
            n.reshape(-1, 3), basis, outward.reshape(-1, modes.shape[-1]), method="ducc"
        )
        tor -= (weights[:, i] * radii)[:, None, None] * (factor / r**2)[:, None] * moment
    return np.concatenate((pol, tor[:, None]), axis=1)


def field_differences(points, basis, modes):
    """Synthesize both sides of every probe on its physical sphere."""
    result = []
    for x, b in zip(points, modes, strict=True):
        _, n, y, g = spherical_arrays(x.reshape(-1, 3), basis)
        pol = n[:, :, None] * (y @ b[0])[:, None] + np.einsum(
            "pck,kf->pcf", g, b[1], optimize=True
        )
        tor = np.einsum("pck,kf->pcf", np.cross(n[..., None], g, axis=1), b[2], optimize=True)
        side = np.stack((pol, tor), axis=1).reshape(*x.shape[:-1], 2, 3, -1)
        result.append(side[..., 1, :, :, :] - side[..., 0, :, :, :])
    return np.stack(result)


def main():
    """Prepare geometry or observe both sides on a saved history."""
    parser = argparse.ArgumentParser(description=__doc__)
    job = parser.add_subparsers(dest="job", required=True)
    p = job.add_parser(
        "prepare", help="Trace independent probes and integrate reusable native sheet maps"
    )
    p.add_argument("--radii", nargs="+", type=float, required=True)
    p.add_argument("--longitudes", nargs="+", type=float, required=True)
    p.add_argument("--offset-km", nargs="+", type=float, required=True)
    p.add_argument(
        "--rule",
        nargs=2,
        type=int,
        action="append",
        required=True,
        metavar=("RADIAL", "HALF_LONGITUDE"),
    )
    o = job.add_parser(
        "observe", help="Compare a complete field with the physical jump on its own trajectory"
    )
    o.add_argument("--maps", type=Path, required=True)
    o.add_argument("--magnetic", type=Path, required=True)
    for t in (p, o):
        t.add_argument("--trajectory", type=Path, required=True)
        t.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists() or a.output.suffix != ".json" or a.output.with_suffix(".npz").exists():
        parser.error("Use a fresh JSON output.")
    sources = {}

    def digest(path):
        with path.open("rb") as f:
            sources[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        return sources[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    tr = read(a.trajectory.with_suffix(".json"))
    gp = Path(tr["geometry"])
    gh = digest(gp)
    if gh != tr["provenance"][str(gp)]:
        raise ValueError("Changed field-line geometry.")
    geo = load_tube_geometry(gp)
    cb = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    m, length = cb["m"], tr["units"]["reference_radius_m"]
    result = dict(geometry_sha256=gh, fourier_order=m, reference_radius_m=length)
    if a.job == "prepare":
        radii, v, km = map(np.asarray, (a.radii, a.longitudes, a.offset_km))
        if (
            min(km) <= 0
            or not np.all((INNER < radii) & (radii < OUTER))
            or min(map(min, a.rule)) < 2
        ):
            parser.error("Use interior spheres, positive offsets and quadrature orders >=2.")
        field = igrf_snapshot()
        ref, data = (
            separator_probes(field, radii, v, km * 1000 / length, h) for h in (1e-4, 5e-5)
        )
        data["geometry_jump_step_change"] = data["required_full"] - ref["required_full"]
        fs = np.sqrt((OUTER - radii) / (OUTER - INNER))
        sheet_x, _ = tube_curve_grid(geo["cap"], [0], v, fs)
        data["source_center_minus_independent_m"] = length * (
            sheet_x[0].swapaxes(0, 1) - data["center"]
        )
        for qi, rule in enumerate(a.rule):
            rows = []
            for k, r in enumerate(radii):
                row = []
                for j, longitude in enumerate(v):
                    x = data["points"][k, j]
                    b = native_sheet_field(geo["cap"], r, longitude, x.reshape(-1, 3), m, rule)
                    b = b.reshape(*x.shape[:-1], *b.shape[1:])
                    row.append(b[:, :, 1] - b[:, :, 0])
                rows.append(row)
            data[f"native_{qi}"] = np.asarray(rows)
            print("Integrated native magnetic jump", rule, flush=True)
        result.update(
            radii=a.radii,
            longitudes=a.longitudes,
            one_sided_offsets_km=a.offset_km,
            rules=a.rule,
            map_axes="radius, longitude, leg, offset, free poloidal/image/toroidal, Cartesian, source leg, Fourier",
        )
    else:
        meta, mag = read(a.maps), read(a.magnetic)
        tid = digest(a.trajectory.with_suffix(".npz"))
        if not (
            tid == tr["sha256"] == mag["trajectory_sha256"]
            and m == meta["fourier_order"]
            and length == meta["reference_radius_m"]
            and gh == meta["geometry_sha256"]
            and digest(a.maps.with_suffix(".npz")) == meta["sha256"]
            and digest(a.magnetic.with_suffix(".npz")) == mag["sha256"]
        ):
            raise ValueError("Use the matching geometry, field, and trajectory.")
        with np.load(a.trajectory.with_suffix(".npz")) as f:
            times = f["times"]
            amplitude = np.column_stack((f["amplitudes"], f["amplitude_rates"]))
        modes = (cb["regular"][-2 * (2 * m + 1) :] @ amplitude).reshape(2, 2 * m + 1, -1)
        radii, v = np.asarray(meta["radii"]), np.asarray(meta["longitudes"])
        sigma = np.einsum(
            "vm,lmf->vlf", source_profile("sheet", np.full_like(v, OUTER), v, 0, m), modes
        )
        with np.load(a.maps.with_suffix(".npz")) as f:
            x, normal = f["points"], f["normal"]
            required = f["required_full"][..., None] * sigma[None, :, :, None, :]
            required_t = f["required_toroidal"][..., None] * sigma[None, :, :, None, :]
            native = np.stack(
                [
                    np.einsum("...lm,lmf->...f", f[f"native_{i}"], modes, optimize=True)
                    for i in range(len(meta["rules"]))
                ]
            )
        with np.load(a.magnetic.with_suffix(".npz")) as f:
            np.testing.assert_array_equal(f["radii"], radii)
            np.testing.assert_array_equal(f["times"], times)
            # Read the archived field at the central stencil node,
            # without loading or refitting the full volume.
            total = f["magnetic_stencils"][:, 2]
        opt = mag["options"]
        basis = SHBasis(opt["degree"], opt["degree"], legendre_method="scipy")
        finite = field_differences(x, basis, finite_sheet_modes(geo, basis, modes, radii, opt))
        before = field_differences(x, basis, total)
        factor = tr["units"]["magnetic_scale_T"] * 1e9
        native, finite, before, required, required_t = (
            y * factor for y in (native, finite, before, required, required_t)
        )
        after = (
            before
            - finite
            + np.stack((native[-1, ..., :2, :, :].sum(axis=-3), native[-1, ..., 2, :, :]), axis=-3)
        )
        data = dict(
            times=times,
            normal=normal,
            required=required,
            required_toroidal=required_t,
            native_all_rules=native,
            finite_sheet=finite,
            original=before,
            with_native_sheet=after,
        )
        result.update(
            trajectory_sha256=tid,
            magnetic_sha256=mag["sha256"],
            degree=opt["degree"],
            times_s=times.tolist(),
            radii=meta["radii"],
            longitudes=meta["longitudes"],
            one_sided_offsets_km=meta["one_sided_offsets_km"],
            columns="States in nT, then independent ODE rates in nT/s, in times_s order.",
            field_axes="radius, longitude, leg, offset, poloidal/toroidal, Cartesian, field",
            required_axes="radius, longitude, leg, Cartesian, field",
        )
    for fn in (
        apex_sphere_samples,
        sheet_jump_components,
        poloidal_current_field,
        finite_sheet_source,
        sheet_current_curves,
        spherical_arrays,
        source_pairings,
        tube_curve_grid,
    ):
        digest(Path(fn.__code__.co_filename))
    digest(Path(__file__))
    dest = a.output.with_suffix(".npz")
    np.savez_compressed(dest, **data)
    result.update(
        sha256=digest(dest), provenance=sources, full_model_accepted=False, scope=__doc__
    )
    a.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
