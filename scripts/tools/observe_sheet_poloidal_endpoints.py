"""Replace only the poloidal sheet field in independent endpoint E.

Contract reusable, cutoff-free IGRF sheet maps with the actual saved
FAC rates. Subtract the sheet field of each magnetic observer, using
that observer's radial representation, longitude rule and harmonics.
The toroidal field, both boundary potentials, distributed currents and
physical boundary voltages are unchanged. No measured defect is fitted.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.fft import dct
from scripts.tools.prepare_sheet_ribbon_maps import INNER, OUTER, leg_ribbon, load_tube_geometry

# isort: split
from experiments.igrf.spectral_energy import potential_modes
from scripts.tools.check_igrf_current_reconstruction import poloidal_field_coefficients
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_curve, tube_sheet_geometry
from scripts.tools.observe_coupled_fields import CurrentBasis


def finite_sheet_source(geometry, basis, modes, radial_order, longitudes):
    """Chebyshev coefficients of sqrt(R-r)*j_DF from both sheets.

    J dV = +/- I(v) dx/df df dv. Along the separating line,
    r=R-(R-a)f^2, so sqrt(R-r)/|dr/df|=1/(2 sqrt(R-a)).
    The r^2 and Schmidt vector norm convert current moments to j_DF.
    """
    chart = geometry["cap"]
    sheet = tube_sheet_geometry(chart)
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    m = (modes.shape[1] - 1) // 2
    phase = source_profile("sheet", np.full_like(v, OUTER), v, 0, m)
    current = np.einsum("vm,lmf,v,l->vlf", phase, modes, flux, [-1, 1], optimize=True)
    current *= np.pi / (longitudes * np.sqrt(OUTER - INNER))
    ell = np.asarray(basis.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    samples = np.empty((radial_order, len(ell), modes.shape[-1]))
    for i, f in enumerate(
        (1 + np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order)) / 2
    ):
        r = OUTER - (OUTER - INNER) * f**2
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, f)))
        x, tangent = tube_curve(chart, labels)
        weight = (tangent[..., None] * current[:, :, None, :]).reshape(-1, 3, modes.shape[-1])
        samples[i] = source_pairings(x.reshape(-1, 3), basis, weight, vector=True, method="ducc")[
            1
        ]
        samples[i] /= (r * r * norm)[:, None]
    coefficients = dct(samples, type=2, axis=0, overwrite_x=True)
    coefficients /= radial_order
    coefficients[0] /= 2
    return coefficients


def finite_sheet_endpoints(
    geometry, probes, basis, coefficients, *, path_order, green_order, common
):
    """Observe the finite sheet and its upper image on each traced leg.

    Return the mapped Cartesian contribution, split at the common
    harmonic degree. Keep each field line's radial and tangent area.
    """
    ell = np.asarray(basis.n)
    rule = dict(source="independent-segments", current_field="free", quadrature_order=green_order)
    top = -OUTER * poloidal_field_coefficients(ell, coefficients, [OUTER], **rule)[0, 1]
    zero = np.zeros_like(top)
    result = np.zeros((len(probes), 2, 3, 2, coefficients.shape[-1]))
    for region, apex in dict.fromkeys((r, u) for r, u, _ in probes):
        ids = [i for i, (r, u, _) in enumerate(probes) if (r, u) == (region, apex)]
        v = np.array([probes[i][2] for i in ids])
        a = np.arcsin(
            np.sqrt(1 - OUTER / apex if region == "cap" else (apex - INNER) / (OUTER - INNER))
        )
        paths = [leg_ribbon(geometry, region, leg, a, v, 1, 0, order=path_order) for leg in (0, 1)]
        rs = paths[0][3].reshape(len(v), path_order)[0]
        for _, _, _, rad in paths:
            np.testing.assert_array_equal(
                rad.reshape(len(v), path_order), np.broadcast_to(rs, (len(v), path_order))
            )
        for start in range(0, path_order, 8):
            take = slice(start, start + 8)
            r = rs[take]
            B = poloidal_field_coefficients(ell, coefficients, r, **rule)
            B += np.stack([potential_modes(ell, radius, zero, top)[:2] for radius in r])
            for leg, (arc, _, x, _) in enumerate(paths):
                pts = x.reshape(len(v), path_order, 3)[:, take]
                _, n, Y, grad = spherical_arrays(pts.reshape(-1, 3), basis)
                n = n.reshape(*pts.shape)
                Y = Y.reshape(len(v), len(r), -1)
                grad = grad.reshape(len(v), len(r), 3, -1)
                area = arc["area_weights"][..., take]
                for j, select in enumerate((ell <= common, ell > common)):
                    if not np.any(select):
                        continue
                    br = np.einsum("pqk,qkf->pqf", Y[..., select], B[:, 0, select])
                    bt = np.einsum("pqck,qkf->pqcf", grad[..., select], B[:, 1, select])
                    cov = -np.einsum("acpq,pqcf->apf", area, n[..., None] * br[:, :, None] + bt)
                    result[ids, leg, :, j] += np.einsum(
                        "acp,apf->pcf", arc["endpoint_gradients"][1], cov
                    )
    return result


def endpoint_mismatch(legs, region):
    """Cap legs meet separate loads; closed legs meet at one apex."""
    return np.concatenate((legs[:, 0], legs[:, 1])) if region == "cap" else legs[:, 0] - legs[:, 1]


def main():
    """Compare true sheet fluxes with their own band-limited terms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument(
        "--history",
        nargs=3,
        type=Path,
        action="append",
        required=True,
        metavar=("MATCHED_ENDPOINTS", "COARSE_ELECTRIC", "FINE_ELECTRIC"),
    )
    parser.add_argument("--times", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("Use a fresh JSON output.")
    provenance = {}

    def digest(p):
        with p.open("rb") as f:
            provenance[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(p)]

    def read(p):
        digest(p)
        return json.loads(p.read_text())

    meta = read(args.maps)
    gp, src = Path(meta["geometry"]), args.maps.with_suffix(".npz")
    if digest(gp) != meta["geometry_sha256"] or digest(src) != meta["sha256"]:
        raise ValueError("Changed sheet maps or physical geometry.")
    geo = load_tube_geometry(gp)
    probes = [tuple(p) for p in meta["probes"]]
    with np.load(src) as z:
        maps = np.stack([z[f"rule_{i}"] for i in range(len(meta["rules"]))])
        dual = z["endpoint_duals"]
    modes, histories, originals, hashes = [], [], [], []
    rules = coord = unit = None
    for matched_path, coarse, fine in args.history:
        old = read(matched_path)
        ep = [read(p) for p in (coarse, fine)]
        mags = [read(Path(j["options"]["magnetic"])) for j in ep]
        st = Path(ep[0]["options"]["trajectory"])
        tr = read(st.with_suffix(".json"))
        tid = digest(st)
        sel = [old["times_s"].index(t) for t in args.times]
        if not (
            all(tid == j["trajectory_sha256"] for j in [old, *ep, *mags])
            and tid == tr["sha256"]
            and Path(tr["geometry"]) == gp
            and tr["provenance"][str(gp)] == meta["geometry_sha256"]
            and [j["sha256"] for j in mags]
            == old["magnetic_sha256"]
            == [j["magnetic_sha256"] for j in ep]
        ):
            raise ValueError("The endpoint sectors and trajectory must match.")
        rt = []
        for j, mr in zip(ep, mags, strict=True):
            q = max(j["options"]["orders"])
            for leg in (0, 1):
                actual = [
                    (r["region"], u, v)
                    for r in j["rows"]
                    if r["radius"] is None and r["leg"] == leg and r["order"] == q
                    for u, v in zip(r["apex"], r["longitude"], strict=True)
                ]
                if actual != probes:
                    raise ValueError("The finite and native fields must use identical probes.")
            o = mr["options"]
            rt.append((o["degree"], o["radial_order"], o["longitudes"], o["green_order"], q))
        units = tr["units"]["reference_radius_m"] * tr["units"]["magnetic_scale_T"]
        if rules is None:
            rules, unit, coord = rt, units, tr["current_basis"]
            if rules[0][0] >= rules[1][0]:
                raise ValueError("Specify the common magnetic band first.")
        elif rt != rules or unit != units or coord != tr["current_basis"]:
            raise ValueError(
                "Joint contraction requires matching physical spaces and observation rules."
            )
        cb = CurrentBasis(geo, **coord).coordinates()
        m = cb["m"]
        if m != meta["fourier_order"]:
            raise ValueError("Sheet Fourier spaces do not match.")
        with np.load(st) as z:
            np.testing.assert_array_equal(z["times"], old["times_s"])
            alpha_rate = z["amplitude_rates"][:, sel]
        w = 2 * m + 1
        modes.append((cb["regular"][-2 * w :] @ alpha_rate).reshape(2, w, len(sel)))
        histories.append(tid)
        hashes.append(old["magnetic_sha256"])
        originals.append(
            {
                reg: np.asarray(old["results"][reg]["full_signed_V_per_m"])[..., sel]
                for reg in ("cap", "closed")
            }
        )
    modes = np.concatenate(modes, axis=-1)
    # Same unfiltered sheet field for both bands, by construction.
    cov = np.einsum("kplgasw,swf->kplgaf", maps, modes, optimize=True)
    native = unit * np.einsum("plac,kplgaf->plcgkf", dual, cov, optimize=True)
    finite = []
    for d, rad, nv, green, q in rules:
        basis = SHBasis(d, d, legendre_method="scipy")
        df = finite_sheet_source(geo, basis, modes, rad, nv)
        vals = finite_sheet_endpoints(
            geo, probes, basis, df, path_order=q, green_order=green, common=rules[0][0]
        )
        finite.append(unit * vals)
        del df
        print("Observed finite poloidal sheet field", d, flush=True)
    reports = []
    for i, (tid, original) in enumerate(zip(histories, originals, strict=True)):
        take = slice(i * len(args.times), (i + 1) * len(args.times))
        groups = {}
        for reg in ("cap", "closed"):
            ids = [j for j, p in enumerate(probes) if p[0] == reg]

            full = original[reg]
            direct = endpoint_mismatch(native[ids, ..., take], reg)
            projected = np.stack([endpoint_mismatch(f[ids, ..., take], reg) for f in finite])
            # [native rule, magnetic band, probe, Cartesian, time]
            replacement = np.moveaxis(direct.sum(2), 2, 0)[:, None] - projected.sum(3)[None]
            corrected = full[None] + replacement
            peak = 1e6 * np.linalg.norm(corrected, axis=3).max(axis=2)
            groups[reg] = dict(
                before_V_per_m=full.tolist(),
                finite_sheet_by_band_V_per_m=projected.tolist(),
                native_sheet_free_image_V_per_m=direct.tolist(),
                with_native_sheet_V_per_m=corrected.tolist(),
                max_uV_per_m=peak.tolist(),
                native_quadrature_change_max_uV_per_m=(
                    1e6 * np.linalg.norm(np.diff(corrected[:, -1], axis=0), axis=2).max(axis=1)
                ).tolist(),
                remaining_band_change_max_uV_per_m=(
                    1e6 * np.linalg.norm(corrected[:, 1] - corrected[:, 0], axis=2).max(axis=1)
                ).tolist(),
            )
        reports.append(dict(trajectory_sha256=tid, magnetic_sha256=hashes[i], regions=groups))
    for f in (
        poloidal_field_coefficients,
        potential_modes,
        leg_ribbon,
        spherical_arrays,
        source_pairings,
        tube_curve,
        tube_sheet_geometry,
        source_profile,
    ):
        digest(Path(f.__code__.co_filename))
    digest(Path(__file__))
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                times_s=args.times,
                geometry_sha256=meta["geometry_sha256"],
                probes=probes,
                native_rules=meta["rules"],
                finite_rules=rules,
                finite_rule_columns=["degree", "radial", "longitudes", "green", "path"],
                finite_axes="observer, probe, Cartesian, harmonic group (through common degree / above), time",
                native_axes="probe, Cartesian, free/image, integration rule, time",
                total_axes="native integration rule, magnetic observer, probe, Cartesian, time",
                histories=reports,
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
