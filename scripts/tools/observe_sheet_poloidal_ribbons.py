"""Observe poloidal sheet flux through finite-width field-line ribbons.

The native observer integrates B through the traced ribbon surface.
Its independent finite-band comparator integrates the toroidal vector
potential around the oriented perimeter. Both include the free sheet
and its upper magnetic image, and neither uses an electric voltage.
Reuse the geometric native maps for states, rates and endpoint changes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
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
from scripts.tools.prepare_sheet_ribbon_maps import sheet_ribbon_map


def native_ribbon_flux(geometry, paths, m, rule):
    """Integrate sheet covectors across the actual transverse label.

    For a cap, the positive loop direction is increasing label along
    the lower arc. Its flux is the integral of the ionosphere-to-top
    inductive covector. For closed tubes the two physical legs enter
    with opposite signs: minus leg 0, plus leg 1.
    """
    z, w = roots_legendre(rule[0])
    out = np.zeros((len(paths), 2, 2, 2 * m + 1))
    families = {}
    for i, (reg, leg, direction, _, ub, vb) in enumerate(paths):
        families.setdefault((reg, direction, tuple(ub), tuple(vb)), []).append((i, leg))
    for (reg, direction, ub, vb), indices in families.items():
        cap = reg == "cap"
        if direction == "apex":
            u = np.asarray(ub)
            left, right = np.arcsin(
                np.sqrt(1 - OUTER / u if cap else (u - INNER) / (OUTER - INNER))
            )
            a = (left + right + (right - left) * z) / 2
            apex = OUTER / np.cos(a) ** 2 if cap else INNER + (OUTER - INNER) * np.sin(a) ** 2
            longitude, component = np.full_like(z, vb[0]), 0
        else:
            left, right = vb
            longitude = (left + right + (right - left) * z) / 2
            apex, component = np.full_like(z, ub[0]), 1
        for u, v, weight in zip(apex, longitude, (right - left) * w / 2, strict=True):
            cov, _ = sheet_ribbon_map(geometry, reg, u, v, m, rule[1:])
            for i, leg in indices:
                out[i] += weight * (
                    cov[leg, :, component] if cap else cov[1, :, component] - cov[0, :, component]
                )
    return out


def finite_ribbon_flux(perimeters, basis, coefficients, green_order):
    """Integrate A.dl with A=-r*n cross grad(B_r)/[l(l+1)] per mode.

    Reuse the radial Green solution across all paths sharing a radius.
    The arcs on the two spheres can use a single adjoint transform per
    arc; the interior field-line segments retain their own radii.
    """
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    opt = dict(source="independent-segments", current_field="free", quadrature_order=green_order)
    top = -OUTER * poloidal_field_coefficients(ell, coefficients, [OUTER], **opt)[0, 1]
    zero = np.zeros_like(top)
    x, r, dl = (np.concatenate(v) for v in zip(*perimeters, strict=True))
    owner = np.repeat(np.arange(len(perimeters)), [len(rr) for _, rr, _ in perimeters])
    result = np.zeros((len(perimeters), coefficients.shape[-1]))

    def normal_modes(rs):
        free = poloidal_field_coefficients(ell, coefficients, rs, **opt)[:, 0]
        return free + np.stack([potential_modes(ell, radius, zero, top)[0] for radius in rs])

    for radius, br in zip([INNER, OUTER], normal_modes([INNER, OUTER]), strict=True):
        for i in range(len(perimeters)):
            choose = (r == radius) & (owner == i)
            if np.any(choose):
                moment = source_pairings(
                    x[choose], basis, dl[choose, :, None], vector=True, method="ducc"
                )[1, :, 0]
                result[i] -= (moment * (radius / N)) @ br
    interior = (r != INNER) & (r != OUTER)
    rs, ix = np.unique(r[interior], return_inverse=True)
    x, dl, owner = x[interior], dl[interior], owner[interior]
    for start in range(0, len(rs), 4):
        radii = rs[start : start + 4]
        br = normal_modes(radii)
        take = (ix >= start) & (ix < start + len(radii))
        _, n, _, grad = spherical_arrays(x[take], basis)
        moment = np.einsum("pc,pck->pk", np.cross(dl[take], n), grad)
        local, path = ix[take] - start, owner[take]
        for j, radius in enumerate(radii):
            which = local == j
            signed = -(moment[which] * (radius / N)) @ br[j]
            np.add.at(result, path[which], signed)
    return result


def main():
    """Prepare reusable maps or apply them to a measured history."""
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(dest="job", required=True)
    prep = jobs.add_parser("prepare", help="Integrate native B over traced surfaces")
    prep.add_argument("--ribbons", type=Path, required=True, help="Physical path list")
    prep.add_argument("--trajectory", type=Path, required=True, help="Geometry and current space")
    prep.add_argument(
        "--rule",
        type=int,
        nargs=4,
        action="append",
        required=True,
        metavar=("ACROSS", "ALONG_PATH", "ALONG_SHEET", "LONGITUDE"),
    )
    obs = jobs.add_parser("observe", help="Replace matching finite sheet fluxes")
    obs.add_argument("--maps", type=Path, required=True)
    obs.add_argument("--instantaneous", type=Path, required=True)
    obs.add_argument("--intervals", type=Path, required=True)
    obs.add_argument("--faraday", type=Path, nargs=2, required=True, metavar=("COARSE", "FINE"))
    for task in (prep, obs):
        task.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.suffix != ".json"
        or args.output.exists()
        or (args.job == "prepare" and args.output.with_suffix(".npz").exists())
    ):
        parser.error("Use a fresh JSON output.")
    provenance = {}

    def digest(p):
        with p.open("rb") as f:
            provenance[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(p)]

    def read(p):
        digest(p)
        return json.loads(p.read_text())

    if args.job == "prepare":
        if min(map(min, args.rule)) < 2:
            parser.error("Use positive quadrature orders of at least two.")
        paths = read(args.ribbons)["paths"]
        tr = read(args.trajectory.with_suffix(".json"))
        gp = Path(tr["geometry"])
        if digest(gp) != tr["provenance"][str(gp)]:
            raise ValueError("Changed magnetic geometry.")
        geo = load_tube_geometry(gp)
        m = CurrentBasis(geo, **tr["current_basis"]).coordinates()["m"]
        arrays = {}
        for j, rule in enumerate(args.rule):
            arrays[f"rule_{j}"] = native_ribbon_flux(geo, paths, m, rule)
            print("Integrated finite-width sheet flux", rule, flush=True)
        p = args.output.with_suffix(".npz")
        np.savez_compressed(p, **arrays)
        result = dict(
            geometry=str(gp),
            geometry_sha256=provenance[str(gp)],
            paths=paths,
            rules=args.rule,
            fourier_order=m,
            sha256=digest(p),
            axes="path, free/image, sheet leg, Fourier mode",
        )
    else:
        meta, instant, integral = (
            read(p) for p in (args.maps, args.instantaneous, args.intervals)
        )
        records = [read(p) for p in args.faraday]
        trp = Path(records[0]["options"]["trajectory"])
        tr = read(trp.with_suffix(".json"))
        tid = digest(trp)
        gp = Path(tr["geometry"])
        runs = [r for r in instant["results"] if r["trajectory_sha256"] == tid]
        paths = meta["paths"]
        if not (
            len(runs) == 1
            and tid == tr["sha256"] == integral["trajectory_sha256"]
            and all(r["trajectory_sha256"] == tid for r in records)
            and paths == instant["paths"] == integral["paths"]
            and digest(gp) == tr["provenance"][str(gp)] == meta["geometry_sha256"]
            and digest(args.maps.with_suffix(".npz")) == meta["sha256"]
        ):
            raise ValueError("Flux comparisons require identical paths, geometry and trajectory.")
        geo = load_tube_geometry(gp)
        cb = CurrentBasis(geo, **tr["current_basis"]).coordinates()
        m = cb["m"]
        if meta["fourier_order"] != m:
            raise ValueError("Changed sheet Fourier space.")
        with np.load(trp) as f:
            times = f["times"]
            amplitude = np.column_stack((f["amplitude_rates"], np.diff(f["amplitudes"], axis=1)))
        np.testing.assert_array_equal(times, integral["times_s"])
        np.testing.assert_array_equal(times, runs[0]["times_s"])
        w = 2 * m + 1
        modes = (cb["regular"][-2 * w :] @ amplitude).reshape(2, w, -1)
        unit = tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
        with np.load(args.maps.with_suffix(".npz")) as a:
            direct = unit * np.stack(
                [
                    np.einsum("pgsw,swf->pgf", a[f"rule_{i}"], modes, optimize=True)
                    for i in range(len(meta["rules"]))
                ]
            )
        knots = observation_knots(tr["options"])
        bands = []
        for j, record in enumerate(records):
            mag = read(Path(record["options"]["magnetic"]))
            b = integral["bands"][j]
            if not (
                mag["trajectory_sha256"] == tid
                and mag["sha256"]
                == record["magnetic_sha256"]
                == b["magnetic_sha256"]
                == runs[0]["magnetic_sha256"][j]
            ):
                raise ValueError("Changed finite magnetic observer.")
            o = mag["options"]
            d = o["degree"]
            q = max(record["options"]["flux_orders"])
            if b["degree"] != d:
                raise ValueError("Changed degree order.")
            basis = SHBasis(d, d, legendre_method="scipy")
            co = finite_sheet_source(geo, basis, modes, o["radial_order"], o["longitudes"])
            perimeters = [
                ribbon_paths(geo, reg, leg, tuple(ub), tuple(vb), knots, order=q)[1:]
                for reg, leg, _, _, ub, vb in paths
            ]
            finite = unit * finite_ribbon_flux(perimeters, basis, co, o["green_order"])
            del co
            rates = [
                next(v["fully_matched_defect_V"] for v in pair if v["degree"] == d)
                for pair in runs[0]["rows_by_path"]
            ]
            before = np.column_stack((rates, b["raw_native_Wb"]))
            after = before[None] + direct.sum(2) - finite[None]
            bands.append(
                dict(
                    degree=d,
                    magnetic_sha256=mag["sha256"],
                    before=before.tolist(),
                    finite_sheet=finite.tolist(),
                    with_native_sheet=after.tolist(),
                    max_abs=np.max(abs(after), axis=1).tolist(),
                )
            )
            print("Compared poloidal sheet on all ribbons", d, flush=True)
        result = dict(
            trajectory_sha256=tid,
            geometry_sha256=meta["geometry_sha256"],
            times_s=times.tolist(),
            paths=paths,
            rules=meta["rules"],
            direct_free_image=direct.tolist(),
            bands=bands,
            columns="Instantaneous flux rates and voltages (V), then actual endpoint changes and integrated voltages (Wb). No derivative is obtained by time differencing.",
            direct_axes="native quadrature, path, free/image, time or interval",
            corrected_axes="native quadrature, path, time or interval",
        )
    for f in (
        finite_sheet_source,
        sheet_ribbon_map,
        ribbon_paths,
        poloidal_field_coefficients,
        potential_modes,
        source_pairings,
        spherical_arrays,
    ):
        digest(Path(f.__code__.co_filename))
    digest(Path(__file__))
    result.update(scope=__doc__, provenance=provenance, full_model_accepted=False)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
