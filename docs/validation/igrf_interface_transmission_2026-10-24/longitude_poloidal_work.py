"""Poloidal magnetic work of new currents with all retained fields.

Decompose each field into the harmonic continuation of its two normal
traces and a zero-normal current field. Compute the latter's complete
self and mutual energies by integrating Br Br + l(l+1) Bcf Bcf. An
integration by parts gives an independent current/field check. The
lower ball and harmonic cross terms are restored from the two normals
when assembling the model. No current is eliminated by this split.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import (
    poloidal_current_boundary_kernels,
    poloidal_flux_spline,
    poloidal_green_array,
    potential_modes,
)
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER


def pair_current(new, kernel, other):
    """Apply radial work and sum harmonics and source modes."""
    weight = (kernel @ new.reshape(len(new), -1)).reshape(-1, new.shape[-1])
    return weight.T @ other.reshape(len(weight), -1)


def assemble(folder, scratch, dest, band, order, *, local_source=None, retained_sources=()):
    """Accumulate physical work degree by degree on the same fields."""
    parents = {}

    def meta(file):
        raw = file.read_bytes()
        parents[str(file)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def mapped(tag, directory=scratch):
        m = meta(directory / (tag + ".json"))
        parents.update(m["provenance"])
        with np.load(directory / (tag + "-traces.npz")) as z:
            a = {k: z[k] for k in z.files}
        return np.load(directory / (tag + ".npy"), mmap_mode="r"), a, m["geometry_sha256"]

    periodic, pt, gh = mapped("longitude" + str(band))
    parent_band = band
    new, nt = periodic, pt
    retained = []
    if local_source is not None:
        new, nt, local_geometry = mapped(local_source.stem, local_source.parent)
        assert gh == local_geometry
        band = int(np.max(nt["degrees"]))
        parent = pt["degrees"] <= band
        np.testing.assert_array_equal(nt["orders"], pt["orders"][parent])
        np.testing.assert_array_equal(nt["degrees"], pt["degrees"][parent])
        retained.append((periodic, pt["degrees"]))
    for retained_source in retained_sources:
        kept, kt, kept_geometry = mapped(retained_source.stem, retained_source.parent)
        assert kept_geometry == gh
        parent = kt["degrees"] <= band
        np.testing.assert_array_equal(kt["orders"][parent], nt["orders"])
        np.testing.assert_array_equal(kt["degrees"][parent], nt["degrees"])
        retained.append((kept, kt["degrees"]))
    native, bt, gb = mapped("native")
    mer, mt, gm = mapped("meridian")
    comp, ct, gc = mapped("compact128")
    assert gh == gb == gm == gc
    np.testing.assert_array_equal(mt["orders"], bt["orders"])
    np.testing.assert_array_equal(ct["orders"], bt["orders"])
    deg = nt["degrees"]
    snapshots = {}
    for lo, stem in [
        (1, "low13-tube-Green-volume-with-source-resolved-panels-R36"),
        (14, "curved-poloidal-volume-field-degrees14-to24-R36"),
    ]:
        f = folder / (stem + "-20261119.npz")
        m = meta(f.with_suffix(".json"))
        with f.open("rb") as fp:
            parents[str(f)] = hashlib.file_digest(fp, "sha256").hexdigest()
        assert parents[str(f)] == m["sha256"] and m["geometry_sha256"] == gh
        with np.load(f) as z:
            ll = z["degrees"]
            r0 = z["radii"]
            spline, _, _ = poloidal_flux_spline(ll, r0, z["full_current_field"])
            snapshots[lo] = (ll, r0, spline)
    if band > 128:
        high = folder / "measured-poloidal-current-band-097-192-20261119.parts"
        index = meta(
            folder
            / "complete-measured-poloidal-work-and-fixed-circuit-flux-through192-20261119.json"
        )

        def high_map(name):
            f = high / name
            with f.open("rb") as fp:
                parents[str(f)] = hashlib.file_digest(fp, "sha256").hexdigest()
            assert parents[str(f)] == index["prepared_sha256"][str(f)]
            return np.load(f, mmap_mode="r")

        raw = [high_map(f"original-shell-{k:03d}.npy") for k in range(128)]
        high_mer = high_map("meridional-df.npy")
        high_comp, hct, hh = mapped("compact192")
        assert hh == gh
        np.testing.assert_array_equal(hct["orders"][hct["degrees"] <= band], nt["orders"])
        high_degrees = hct["degrees"][hct["degrees"] >= 97]
    nnew = new.shape[-1]
    nold = 103 + sum(a.shape[-1] for a, _ in retained)
    normals = np.empty((2, len(deg), nnew))
    source_normal = np.empty_like(normals)
    cross = np.zeros((band, nnew, nold))
    source_cross = np.zeros_like(cross)
    self_work = np.zeros((band, nnew, nnew))
    source_self = np.zeros_like(self_work)
    observers = np.zeros((band, 10, nnew))
    for ll in range(1, band + 1):
        ix = np.flatnonzero(deg == ll)
        n = ll * (ll + 1)
        omega = 4 * np.pi / (2 * ll + 1)
        cn = np.asarray(new[:, ix, :])
        nr, nh, ns = cn.shape
        if ll <= 24:
            old_l, knots, spline = snapshots[1 if ll <= 13 else 14]
            x, w = roots_legendre(8)
            # The old flux is a Hermite polynomial between these radii.
            dd = np.sort(np.sqrt(OUTER - knots))
            t = ((dd[1:] + dd[:-1])[:, None] + np.diff(dd)[:, None] * x).ravel() / 2
            twice_dd = (np.diff(dd)[:, None] * w).ravel()
        else:
            x, w = roots_legendre(order)
            t = np.sqrt(OUTER - INNER) * (1 + x) / 2
            twice_dd = np.sqrt(OUTER - INNER) * w
        r = OUTER - t * t
        z = 2 * t / np.sqrt(OUTER - INNER) - 1
        # For the old represented field, use precisely its source packet
        # below 128 and the independently prepared upper band above it.
        if ll <= 128:
            io = np.flatnonzero(bt["degrees"] == ll)
            np.testing.assert_array_equal(nt["orders"][ix], bt["orders"][io])
            cold = np.zeros((len(comp), nh, 103))
            if ll > 24:
                cold[: len(native), :, :83] = native[:, io]
                cold[: len(mer), :, 88:] = mer[:, io]
            cc = comp[:, io]
            cold[:, :, 83:88] = cc[:, :, :5]
        else:
            io = np.flatnonzero(high_degrees == ll)
            cc = high_comp[:, hct["degrees"] == ll]
            cold = np.zeros((len(cc), nh, 103))
            cold[:128, :, :83] = dct(np.stack([a[io] for a in raw]), type=2, axis=0) / 128
            cold[0, :, :83] /= 2
            cold[:, :, 83:88] = cc[:, :, :5]
            cold[: len(high_mer), :, 88:] = high_mer[:, io]
        count = max(len(cold), len(cn), *(len(a) for a, _ in retained))
        green = poloidal_green_array(
            [ll],
            count,
            r,
            source="independent-segments",
            current_field="zero-normal",
            quadrature_order=order,
        )[:, :, 0]
        br, bcf = green[:, 0], green[:, 1]
        wf = omega * twice_dd * t * r**2
        wp = -omega * twice_dd * r**3
        V = chebvander(z, count - 1)
        cnew = cn.reshape(nr, -1)
        nr0 = len(cold)

        full = br[:, :nr0].T @ (wf[:, None] * br[:, :nr]) + n * bcf[:, :nr0].T @ (
            wf[:, None] * bcf[:, :nr]
        )
        self_kernel = br[:, :nr].T @ (wf[:, None] * br[:, :nr]) + n * bcf[:, :nr].T @ (
            wf[:, None] * bcf[:, :nr]
        )
        self_work[ll - 1] = pair_current(cn, self_kernel, cn)
        # Curl(new) is the measured FAC. The old field is the test.
        by_source = br[:, :nr0].T @ (wp[:, None] * V[:, :nr])
        source_self[ll - 1] = pair_current(cn, br[:, :nr].T @ (wp[:, None] * V[:, :nr]), cn)
        if ll <= 24:
            old_br = n * spline(r)[:, old_l == ll] / r[:, None, None] ** 2
            old_cf = spline(r, nu=1)[:, old_l == ll] / r[:, None, None]
            cross[ll - 1, :, :103] = pair_current(cn, wf[:, None] * br[:, :nr], old_br)
            cross[ll - 1, :, :103] += n * pair_current(cn, wf[:, None] * bcf[:, :nr], old_cf)
            source_cross[ll - 1, :, :103] = pair_current(cn, wp[:, None] * V[:, :nr], old_br)
        else:
            cross[ll - 1, :, :103] = pair_current(cn, full, cold)
            source_cross[ll - 1, :, :103] = pair_current(cn, by_source, cold)
        first = 103
        for field_source, field_degree in retained:
            cp = field_source[:, field_degree == ll]
            group = slice(first, first + cp.shape[-1])
            pbr, pcf = br[:, : len(cp)], bcf[:, : len(cp)]
            field = pbr.T @ (wf[:, None] * br[:, :nr]) + n * pcf.T @ (wf[:, None] * bcf[:, :nr])
            cross[ll - 1, :, group] = pair_current(cn, field, cp)
            source_cross[ll - 1, :, group] = pair_current(
                cn, pbr.T @ (wp[:, None] * V[:, :nr]), cp
            )
            first = group.stop
        # Direct physical compact-current flux through the new B0.
        # Its normal vanishes on the lower return in these coordinates.
        observers[ll - 1] = pair_current(cn, V[:, : len(cc)].T @ (wp[:, None] * br[:, :nr]), cc).T
        e = np.array([ll])
        free = (
            poloidal_green_array(
                e,
                nr,
                [INNER, OUTER],
                source="independent-segments",
                current_field="free",
                quadrature_order=order,
            )[:, :, 0]
            @ cnew
        )
        # free has (boundary, component, harmonic*source).
        free = free.reshape(2, 2, nh, ns)
        chi, U = nt["chi_U"][:, ix]
        kernels = poloidal_current_boundary_kernels(e, r)[:, :, 0]
        independent = (kernels @ (twice_dd[:, None] * V[:, :nr]) @ cnew).reshape(2, nh, ns)
        for side, rad in enumerate((INNER, OUTER)):
            normals[side, ix] = (
                free[side, 0]
                + potential_modes(np.full(nh, ll), rad, chi, U - OUTER * free[1, 1])[0]
            )
            source_normal[side, ix] = (
                independent[side] + potential_modes(np.full(nh, ll), rad, chi, U)[0]
            )
        if ll % 32 == 0:
            print(ll, flush=True)
    data = dict(
        degrees=deg,
        orders=nt["orders"],
        normal=normals,
        source_normal=source_normal,
        zero_normal_self=self_work,
        zero_normal_mutual=cross,
        source_self=source_self,
        source_mutual=source_cross,
        compact_poloidal_flux=observers,
    )
    with dest.with_suffix(".npz").open("xb") as fp:
        np.savez_compressed(fp, **data)
    with dest.with_suffix(".npz").open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    rows = []
    for lo, hi in [(1, 13), (14, 24), (25, 64), (65, 96), (97, 128), (129, 160), (161, 192)]:
        if lo <= band:
            hi = min(hi, band)
            ix = slice(lo - 1, hi)
            rows.append(
                dict(
                    degrees=[lo, hi],
                    self_field_vs_source_relative=rel(self_work[ix], source_self[ix]),
                    mixed_field_vs_source_relative=rel(cross[ix], source_cross[ix]),
                )
            )
    with dest.open("x") as fp:
        json.dump(
            dict(
                scope=__doc__,
                band=band,
                parent_source_degree=parent_band,
                local_source=str(local_source) if local_source is not None else None,
                retained_sources=[str(path) for path in retained_sources],
                radial_and_green_order=order,
                geometry_sha256=gh,
                sha256=digest,
                normal_field_vs_current_kernel_relative=rel(normals, source_normal),
                rows=rows,
                provenance=parents,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--band", choices=(128, 192), type=int, required=True)
    p.add_argument("--order", type=int, default=240)
    p.add_argument("--local-source", type=Path)
    p.add_argument(
        "--retained-source",
        type=Path,
        action="append",
        default=[],
        help="Additional previously retained current fields after the periodic returns.",
    )
    a = p.parse_args()
    assemble(
        a.case,
        a.scratch,
        a.destination,
        a.band,
        a.order,
        local_source=a.local_source,
        retained_sources=a.retained_source,
    )
