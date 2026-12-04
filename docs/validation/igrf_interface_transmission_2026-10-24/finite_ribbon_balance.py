"""Poloidal, toroidal and electric terms for physical closed ribbons.

The magnetic field is the sum of the field fixed by the *total* normal
traces and the zero-normal current field. Pair the latter's Br with
the actual poloidal vector-potential perimeter. Add the independent
native toroidal measurement only after matching paths and geometry.
Keep any native lower-sheet trace correction separate from the
degree-192 result; a measurement on one footprint is not transferable.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import (
    poloidal_flux_spline,
    poloidal_green_array,
    potential_modes,
)
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_trajectory_fields import (
    baseline_current_normals,
    free_boundary_scalars,
    observed_history,
    step_response_columns,
)
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dct
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, bundle_radii
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def radial_path_weights(w, degree, order):
    """Pair each curved path with the radial Green functions."""
    levels = np.arange(1, degree.max() + 1)
    dual = np.empty((len(w["radii"]), order, len(degree)))
    for i, (r, weight) in enumerate(zip(w["radii"], w["radial_flux"], strict=True)):
        green = poloidal_green_array(
            levels,
            order,
            r,
            source="independent-segments",
            current_field="zero-normal",
            quadrature_order=256,
        )[:, 0]
        for ell in levels:
            at = degree == ell
            dual[i][:, at] = green[:, ell - 1].T @ weight[:, at]
    return dual


def added_poloidal_perimeters(packet, source, output):
    """Measure the newly retained currents on the same finite paths."""
    provenance = {}
    w, wm = read_arrays(packet, provenance, keys=["radii", "radial_flux", "degrees", "orders"])
    raw = source.read_bytes()
    provenance[str(source)] = hashlib.sha256(raw).hexdigest()
    meta = json.loads(raw)
    assert meta["geometry_sha256"] == wm["geometry_sha256"]
    path = source.with_suffix(".npy")
    trace = source.with_name(source.stem + "-traces.npz")
    for f in (path, trace):
        with f.open("rb") as stream:
            provenance[str(f)] = hashlib.file_digest(stream, "sha256").hexdigest()
        assert provenance[str(f)] == meta["provenance"][str(f)]
    with np.load(trace) as z:
        np.testing.assert_array_equal(z["degrees"], w["degrees"])
        np.testing.assert_array_equal(z["orders"], w["orders"])
    a = np.load(path, mmap_mode="r")
    dual = radial_path_weights(w, w["degrees"], len(a))
    F = np.empty((len(dual), max(w["degrees"]), a.shape[-1]))
    for ell in range(1, F.shape[1] + 1):
        at = w["degrees"] == ell
        F[:, ell - 1] = np.einsum("bkh,khj->bj", dual[:, :, at], a[:, at], optimize=True)
    write_packet(
        output,
        dict(zero_normal_flux_by_degree=F),
        dict(
            scope=__doc__,
            geometry_sha256=wm["geometry_sha256"],
            field_weights=wm["sha256"],
            bundles=wm["bundles"],
            modes=meta["modes"],
            provenance=provenance,
        ),
        source=__file__,
    )


def radial_current_perimeters(folder, packet, source, output, *, radial_order, arc_order):
    """Integrate A_r dl_r directly from the spherical current field."""
    pr = {}
    _, wm = read_arrays(packet, pr, keys=[])
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    geo_file = Path(json.loads(cfg.read_bytes())["geometry"])
    raw = source.read_bytes()
    sm = json.loads(raw)
    data = source.with_suffix(".npy")
    traces = source.with_name(source.stem + "-traces.npz")
    for file in (cfg, geo_file, source, data, traces):
        with file.open("rb") as stream:
            pr[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(geo_file)] == wm["geometry_sha256"] == sm["geometry_sha256"]
    assert sm["component"] == "jr"
    for file in (data, traces):
        assert pr[str(file)] == sm["provenance"][str(file)]
    geo = load_tube_geometry(geo_file)
    jr = np.load(data, mmap_mode="r")
    basis = SHBasis(sm["degree"], sm["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    with np.load(traces) as z:
        np.testing.assert_array_equal(z["orders"], basis.m)
        np.testing.assert_array_equal(z["degrees"], ell)
    bundles = [ClosedRibbonBundle(**b) for b in wm["bundles"]]
    flux = np.zeros((len(bundles), max(ell), jr.shape[-1]))
    for i, b in enumerate(bundles):
        radii, dr = bundle_radii([b], radial_order)
        moment = np.zeros((len(radii), len(ell)))
        for k, r in enumerate(radii):
            for x, dl, _ in b.shell_crossings(geo, r, arc_order):
                er = x / np.linalg.norm(x, axis=1)[:, None]
                dlr = np.einsum("pi,pi->p", dl, er)
                moment[k] += source_pairings(x, basis, dlr[:, None], method="ducc")[:, 0]
        # Curl(A_r n) is toroidal. A_r = r² sum jr_lm Y_lm/[l(l+1)];
        # both lower-sphere arcs have dl_r = 0. Retain all traced legs.
        z = 2 * np.sqrt((OUTER - radii) / (OUTER - INNER)) - 1
        weights = chebvander(z, len(jr) - 1).T @ ((dr * radii**2)[:, None] * moment)
        weights /= ell * (ell + 1)
        for degree in range(1, max(ell) + 1):
            at = ell == degree
            flux[i, degree - 1] = np.einsum("rh,rhj->j", weights[:, at], jr[:, at], optimize=True)
        print("Independent radial-current flux:", i + 1, "/", len(bundles), flush=True)
    write_packet(
        output,
        dict(toroidal_flux_by_degree=flux),
        dict(
            scope="Full curved A_r perimeter from radial FAC harmonics, independent of shell Poisson.",
            geometry_sha256=wm["geometry_sha256"],
            bundles=wm["bundles"],
            modes=sm["modes"],
            quadrature=[radial_order, arc_order],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_perimeters(folder, packet, source_bank, output):
    """Integrate the curved radial profiles on the actual paths."""
    pr = {}

    def read(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == wm["geometry_sha256"]
        return a

    w, wm = read_arrays(packet, pr, keys=["radii", "radial_flux", "degrees", "orders"])
    ell, az = w["degrees"], w["orders"]
    index = folder / "local-8x32-poloidal-energy-and-ribbon-flux-L192-fine-20261119.json"
    blob = index.read_bytes()
    pr[str(index)] = hashlib.sha256(blob).hexdigest()
    meta = json.loads(blob)
    assert meta["geometry_sha256"] == wm["geometry_sha256"]
    high = folder / "measured-poloidal-current-band-097-192-20261119.parts"

    def mapped(path):
        with path.open("rb") as stream:
            key = pr[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        if str(path) in meta["provenance"]:
            assert key == meta["provenance"][str(path)]
        return np.load(path, mmap_mode="r")

    old = {
        k: mapped(source_bank / (k + ".npy"))
        for k in ("native", "meridian", "compact128", "compact192", "longitude192")
    }
    local = mapped(Path(meta["local_source"]).with_suffix(".npy"))
    raw = [mapped(high / f"original-shell-{i:03d}.npy") for i in range(128)]
    mer = mapped(high / "meridional-df.npy")
    with np.load(source_bank / "native-traces.npz") as trace:
        np.testing.assert_array_equal(trace["orders"], az[ell <= 128])
    with np.load(source_bank / "compact192-traces.npz") as trace:
        np.testing.assert_array_equal(trace["orders"], az)
    low = {}
    for lo, name in (
        (1, "low13-tube-Green-volume-with-source-resolved-panels-R36"),
        (14, "curved-poloidal-volume-field-degrees14-to24-R36"),
    ):
        z = read(name, ["radii", "degrees", "orders", "full_current_field"])
        select = (ell >= lo) & (ell <= z["degrees"].max())
        np.testing.assert_array_equal(z["orders"], az[select])
        low[lo] = (
            select,
            poloidal_flux_spline(z["degrees"], z["radii"], z["full_current_field"])[0],
        )
    order = len(old["compact192"])
    levels = np.arange(1, ell.max() + 1)
    nb = len(w["radii"])
    # Work of each path with each radial basis function, shared by all
    # current columns. Never form a point x harmonic x current array.
    dual = radial_path_weights(w, ell, order)
    flux = np.zeros((nb, ell.max(), 144))
    for i, (r, weight) in enumerate(zip(w["radii"], w["radial_flux"], strict=True)):
        for select, spline in low.values():
            ls = ell[select]
            # Integrate the curvature-resolved field at each degree.
            br = spline(r) * (ls * (ls + 1))[None, :, None] / r[:, None, None] ** 2
            for degree in np.unique(ls):
                flux[i, degree - 1, :103] = np.einsum(
                    "rh,rhc->c", weight[:, ell == degree], br[:, ls == degree], optimize=True
                )
    for degree in levels:
        at = ell == degree
        wg = dual[:, :, at]

        def pair(c, weights=wg):
            return np.einsum("bkh,khj->bj", weights[:, : len(c)], c, optimize=True)

        if 24 < degree <= 128:
            j = ell[ell <= 128] == degree
            flux[:, degree - 1, :83] = pair(old["native"][:, j])
            flux[:, degree - 1, 83:88] = pair(old["compact128"][:, j, :5])
            flux[:, degree - 1, 88:103] = pair(old["meridian"][:, j])
        elif degree > 128:
            j = ell[ell >= 97] == degree
            current = dct(np.stack([a[j] for a in raw]), type=2, axis=0) / len(raw)
            current[0] *= 0.5
            flux[:, degree - 1, :83] = pair(current)
            flux[:, degree - 1, 83:88] = pair(old["compact192"][:, at, :5])
            flux[:, degree - 1, 88:103] = pair(mer[:, j])
        flux[:, degree - 1, 103:119] = pair(old["longitude192"][:, at])
        flux[:, degree - 1, 119:] = pair(local[:, at])
    write_packet(
        output,
        dict(zero_normal_flux_by_degree=flux, degrees=levels),
        dict(
            scope=__doc__,
            field_weights=wm["sha256"],
            geometry_sha256=wm["geometry_sha256"],
            bundles=wm["bundles"],
            provenance=pr,
        ),
        source=__file__,
    )


def represented_lower_scalar(read, ell, az):
    """Lower scalar coefficients used in the finite magnetic field."""
    potential = read(
        "all-boundary-potentials-and-independent-perimeters-through192", ["chi_U", "orders"]
    )
    np.testing.assert_array_equal(potential["orders"], az)
    chi = potential["chi_U"][0].copy()
    for k, stem, count in (
        (0, "all-83-native-fields-on-one-rule-L128-k112", 83),
        (83, "closed-circuit-physical-trial-sources-L128-k144-q24", 5),
        (88, "meridional-closed-fac-sources-L128-k112-q136-v320", 15),
    ):
        cp = read(stem, ["chi_U", "degrees", "orders"])
        q = (cp["degrees"] > 24) & (cp["degrees"] <= 128)
        np.testing.assert_array_equal(az[(ell > 24) & (ell <= 128)], cp["orders"][q])
        chi[(ell > 24) & (ell <= 128), k : k + count] = cp["chi_U"][0, q, :count]
    return chi


def balance(folder, weights, poloidal, toroidal, output):
    """Measure four real histories; keep all contributions signed."""
    pr = {}
    w, wm = read_arrays(weights, pr)
    p, pm = read_arrays(poloidal, pr)
    tor, tm = read_arrays(toroidal, pr)
    assert pm["field_weights"] == wm["sha256"] and pm["bundles"] == wm["bundles"]

    def read(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == wm["geometry_sha256"]
        return a

    ell, az = w["degrees"], w["orders"]
    N = baseline_current_normals(read, ell, az)
    shapes = read("physical-normal-partner-potentials-25-128", ["orders", "free_potentials"])
    loc = read("local-8x32-poloidal-energy-and-ribbon-flux-L192-fine", ["orders", "source_normal"])
    np.testing.assert_array_equal(loc["orders"], az)
    # For these three existing controls a physically independent,
    # non-bandlimited lower-sheet measurement is also available.
    bare = read(
        "coupled-103-all-native-boundary-self-work-and-heldout-perimeters",
        ["native_bare_perimeters"],
    )
    chi = represented_lower_scalar(read, ell, az)
    control = wm["controls"]
    tail = bare["native_bare_perimeters"][0, control] - w["bare_lower_arc"][: len(control)] @ chi
    rows = []
    data = {}
    for row in tm["rows"]:
        assert row["bundles"] == wm["bundles"]
        tag = row["model"]
        parent = row["parent"]
        stem = (
            ("equilibrated-longitude-current-step-P192-" + tag)
            if parent
            else ("local-8x32-coupled-" + tag + "-fine")
        )
        s, tr = observed_history(folder, folder / (stem + "-20261119.npz"), pr)
        assert tr["sha256"] == row["trajectory"] and tr["geometry_sha256"] == wm["geometry_sha256"]
        x, v, _, dt = step_response_columns(s, tr)
        jt = s["current_ids"] if parent else np.r_[s["current_ids"], s["local_current_ids"]]
        j, jdot = x[jt], v[jt]
        phi = free_boundary_scalars(s, tr, ell, az, np.column_stack((x, v)), shapes)
        ph, pv = np.split(phi, 2, axis=-1)
        normals = N @ jdot[:119]
        if not parent:
            normals += loc["source_normal"] @ jdot[119:]
        for side, r in enumerate((INNER, OUTER)):
            normals[side] += potential_modes(ell, r, pv[0], -pv[1])[0]
        unit = 1e3 * tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
        E = unit * (w["electric_current"][:, : len(j)] @ j + w["electric_potential"] @ ph[0]) * dt
        H = unit * np.einsum("bsh,sht->bt", w["normal_flux"], normals) * dt
        P = unit * (p["zero_normal_flux_by_degree"][:, :, : len(j)].sum(1) @ jdot) * dt
        case = row["observer"] + "_" + tag + ("_parent" if parent else "_enriched")
        T = tor[case + "_bundle_toroidal_mV_then_mWb"]
        if T.shape != E.shape:
            raise ValueError("Different physical loops or times.")
        correction = unit * (tail @ jdot[:103]) * dt
        finite = E + H + P + T
        for label, a in (
            ("electric", E),
            ("normal", H),
            ("poloidal", P),
            ("toroidal", T),
            ("finite", finite),
            ("control_native_minus_finite", correction),
        ):
            data[case + "_" + label] = a
        rows.append(
            dict(
                trajectory=tr["sha256"],
                tag=tag,
                parent=parent,
                observer=row["observer"],
                half_second_finite_mV=finite[:, 2].tolist(),
                half_second_with_native_control_mV=(
                    finite[: len(control), 2] + correction[:, 2]
                ).tolist(),
            )
        )
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=wm["geometry_sha256"],
            bundles=wm["bundles"],
            controls=control,
            rows=rows,
            provenance=pr,
            limitation="The off-patch circuits use the degree-192 lower scalar. Their independent native bare correction is not in this packet.",
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    for k in ("folder", "weights", "source_bank", "output"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("compare")
    for k in ("folder", "weights", "poloidal", "toroidal", "output"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("additional")
    for k in ("weights", "source", "output"):
        p.add_argument(k, type=Path)
    p = sub.add_parser("radial-current")
    for k in ("folder", "weights", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--quadrature", type=int, nargs=2, required=True, metavar=("RADIAL", "ARC"))
    a = parser.parse_args()
    if a.action == "prepare":
        poloidal_perimeters(a.folder, a.weights, a.source_bank, a.output)
    elif a.action == "additional":
        added_poloidal_perimeters(a.weights, a.source, a.output)
    elif a.action == "radial-current":
        radial_current_perimeters(
            a.folder,
            a.weights,
            a.source,
            a.output,
            radial_order=a.quadrature[0],
            arc_order=a.quadrature[1],
        )
    else:
        balance(a.folder, a.weights, a.poloidal, a.toroidal, a.output)
