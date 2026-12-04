"""Magnetic work of adjacent, unit-current patches on traced IGRF tubes.

The apex cells and equally spaced meridians define the trial, without
using any observation endpoints. Each patch flows out and back on the
closed tubes and is undriven by the upper gradient step. Held-out
circuits are paired with the resulting field, never added to the solve.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_footprint_work import toroidal_test_load
from common_poloidal_field import radial_trial
from experiments.igrf.closed_tube_currents import (
    _meridian_source_integrals,
    apex_patch_longitudes,
    apex_patch_profiles,
    longitude_shell_load,
    meridional_shell_load,
    spline_meridional_shell_load,
)
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from periodic_current_work import periodic_apex_edges
from regular_cap_enrichment import parent_cap_sources
from regular_cap_magnetic_work import closed_shell_loads
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def patch_df_moments(geo, h, r, edges, count, q, qv, *, column_cell=None):
    """Geographic DF moments ∫ (r̂×∇ΩY)·dℓ/dr of the traced FAC pairs.

    Integrate unit lobes first, then take their oriented differences.
    The turning angle beta removes the 1/sqrt(u-r) singularity. In each
    longitude sector only two patches carry current, even at the seam.
    """
    beta, bw = closed_meridian_rule(r, q, turn_panels=2, apex_edges=edges)
    d = np.sqrt(OUTER - r)
    u = r + (d * np.sin(beta)) ** 2
    f = d * np.sin(beta) / np.sqrt(u - INNER)
    angle = np.arctan2(np.sqrt(u - INNER), d * np.cos(beta))
    # (du/dbeta)/(dr/df) on the first leg at fixed apex.
    along = -d * np.cos(beta) * bw / np.sqrt(u - INNER)
    z, w = roots_legendre(qv)
    dv = 2 * np.pi / count
    v = dv * (np.arange(count)[:, None] + (1 + z) / 2)
    gv = apex_patch_longitudes(v[0], count)[:, :2] * (dv * w / 2)[:, None]
    lobe = apex_patch_profiles(u, edges)[0]
    A = np.zeros((len(h.n), len(edges) - 1, count))
    for i in range(len(edges) - 1) if column_cell is None else (column_cell,):
        idx = np.flatnonzero((edges[i] < u) & (u < edges[i + 1]))
        if not len(idx):
            continue
        aa, vv, ff = np.broadcast_arrays(angle[idx, None, None], v[None], f[idx, None, None])
        x, jac = tube_jacobian(
            geo["closed"], np.column_stack((aa.ravel(), vv.ravel(), ff.ravel()))
        )
        # Pack the two legs into the same harmonic integral, with
        # opposite orientations. Both follow the traced field.
        x = x.reshape(len(idx), count, qv, 2, 3)
        tangent = jac[:, 2].reshape(x.shape)
        line = (
            (along[idx] * lobe[idx, i])[:, None, None, None, None, None]
            * tangent[..., None]
            * np.array([1, -1])[None, None, None, :, None, None]
            * gv[None, None, :, None, None, :]
        )
        for j in range(count):
            df = source_pairings(
                x[:, j].reshape(-1, 3), h, line[:, j].reshape(-1, 3, 2), vector=True, method="ducc"
            )[1]
            A[:, i, j] += df[:, 0]
            A[:, i, (j + 1) % count] += df[:, 1]
    if column_cell is not None:
        return A[:, column_cell, :-1] - A[:, column_cell, 1:]
    return (A[:, :-1] - A[:, 1:]).reshape(len(h.n), -1)


def poloidal(
    folder,
    parent,
    output,
    part,
    parts,
    count,
    probe,
    source_rule,
    column_cell=None,
    extend_part=None,
):
    """Load the same unit FACs onto the common radial magnetic field."""
    pr = {}
    geo, _, training, gh = physical_current_sources(folder, pr)
    p, m = read_arrays(parent, pr, keys=["radii", "dr", "degrees"])
    assert m["geometry_sha256"] == gh
    edges = periodic_apex_edges(True)
    np.testing.assert_array_equal(edges, m["apex_edges"])
    degree, panels, qr, _, _ = m["rule"]
    cuts = [s for tube in training[:5] for s in (tube.apex - tube.du, tube.apex + tube.du)]
    b, r, dr = radial_trial(panels, np.r_[cuts, edges[1:-1]], qr)
    np.testing.assert_array_equal(r, p["radii"])
    np.testing.assert_array_equal(dr, p["dr"])
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    np.testing.assert_array_equal(ell, p["degrees"])
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    ix = np.array_split(np.arange(len(r)), parts)[part] if probe is None else np.array([probe])
    V = b(r[ix])
    active = np.flatnonzero(np.any(V, axis=0))
    load = np.zeros(
        (len(active), len(ell), (len(edges) - 2) * count if column_cell is None else count - 1)
    )
    for j, i in enumerate(ix):
        df = patch_df_moments(geo, h, r[i], edges, count, *source_rule, column_cell=column_cell)
        df *= (-dr[i] / (r[i] * norm))[:, None]
        for k in np.flatnonzero(V[j, active]):
            load[k] += V[j, active[k]] * df
        if j % 4 == 0:
            print(f"Patch poloidal load: part {part}, shell {j + 1}/{len(ix)}", flush=True)
    if column_cell is not None:
        old, meta = read_arrays(
            extend_part, pr, keys=["active", "loads", "shells", "degrees", "radii"]
        )
        assert (
            meta["geometry_sha256"],
            meta["longitude_count"],
            meta["apex_edges"],
            meta["source_rule"],
        ) == (gh, count, edges.tolist(), source_rule)
        for key, expected in (("active", active), ("shells", ix), ("degrees", ell), ("radii", r)):
            np.testing.assert_array_equal(old[key], expected)
        load = np.concatenate((old["loads"], load), axis=-1)
    write_packet(
        output,
        dict(loads=load, active=active, shells=ix, radii=r, degrees=ell),
        dict(
            component="poloidal",
            column_cell=column_cell,
            geometry_sha256=gh,
            apex_edges=edges.tolist(),
            longitude_count=count,
            rule=m["rule"],
            source_rule=source_rule,
            provenance=pr,
        ),
        source=__file__,
    )


def parent_shell_loads(src, r, q, training, cap, edges, order):
    """Yield weak loads in the parent solve's current order."""
    form = src.form
    eye = np.eye(src.count)
    for k in range(0, src.count, 8):
        col = np.arange(k, min(k + 8, src.count))
        yield col + 90 * (col >= 83), src.source_load(eye[:, col])[..., 0, :]
    yield from separated_shell_loads(form, r, q, training, cap, edges, order, src.count)


def separated_shell_loads(form, r, q, training, cap, edges, order, native_count):
    """Load the closed returns and cap patches in saved source order."""
    k = 83
    for old in closed_shell_loads(form, r, q, training):
        stop = k + old.shape[-1]
        yield np.arange(k, stop), old
        k = stop
    assert k == 83 + 90
    k = native_count + 90
    modes, _, ctrl = trial_modes()
    for old in (
        cap.shell_load(form, r),
        meridional_shell_load(form, r, 5, 5, quadrature_order=q)[..., modes[len(ctrl) :]],
        longitude_shell_load(form, r, order, quadrature_order=q),
        spline_meridional_shell_load(form, r, edges, order, quadrature_order=q),
    ):
        stop = k + old.shape[-1]
        yield np.arange(k, stop), old
        k = stop


def combined_parent_load(src, r, q, training, cap, edges, order, rates):
    """Sum native volume and sheet loads for all current mixtures."""
    native = np.concatenate((rates[:83], rates[173 : src.count + 90]))
    # Limit the sampled volume fields, not the number of sources.
    # Geometry-dependent patches below are constructed only once.
    if rates.shape[1] <= 16:
        load = src.source_load(native)[..., 0, :]
    else:
        load = np.empty((*src.form.shape, rates.shape[1]), dtype=np.result_type(rates, float))
        for lo in range(0, rates.shape[1], 16):
            cols = slice(lo, lo + 16)
            load[..., cols] = src.source_load(native[:, cols])[..., 0, :]
    for k, F in separated_shell_loads(src.form, r, q, training, cap, edges, order, src.count):
        load += F @ rates[k]
    return load


def local_shell_loads(form, r, edges, angular, q, column_cell=None):
    """Join the radial fluxes of the two traced legs on one shell."""
    count = len(angular)
    radial = _meridian_source_integrals(
        form, r, lambda u: apex_patch_profiles(u, edges)[0], q, edges[1:-1]
    )
    pair = radial[:, :-1] - radial[:, 1:]
    active = np.flatnonzero(edges[2:] > r)
    ix = (active[:, None] * count + np.arange(count)).ravel()
    load = (pair[:, None, active, None] * angular.T[None, :, None, :]).reshape(*form.shape, -1)
    yield ix, load
    if column_cell is not None and r < edges[column_cell + 1]:
        # Same two-leg radial charge; only the direction of the
        # difference changes. Pair adjacent longitudes in this cell.
        start = (len(edges) - 2) * count
        yield (
            np.arange(start, start + count - 1),
            radial[:, column_cell, None, None] * (angular[:-1] - angular[1:]).T[None],
        )


def parent_and_cell_load(
    src, r, q, tubes, cap, edges, order, parent_rates, angular, cell, cell_rates
):
    """Sum original and local-cell currents before field pairing."""
    load = combined_parent_load(src, r, q, tubes, cap, edges, order, parent_rates)
    for ids, patch in local_shell_loads(src.form, r, edges, angular, q, cell):
        load += patch @ cell_rates[ids]
    return load


def toroidal(
    folder, parent, output, part, parts, count, probe=None, column_cell=None, extend_part=None
):
    """Pair each patch's Poisson field with all old and new currents."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    p, m = read_arrays(parent, pr, keys=["radii", "weights", "labels"])
    ck, cm = read_arrays(
        folder / "crossed-apex-circuit-native-toroidal-20261125.npz", pr, keys=["paths"]
    )
    assert gh == cm["geometry_sha256"] == m["geometry_sha256"]
    edges = periodic_apex_edges(True)
    np.testing.assert_array_equal(edges, m["apex_edges"])
    tests = np.array(cm["endpoints"]).reshape(-1, 4)
    rule, order = m["rule"], m["order"]
    q = rule[-1]
    width = 2 * np.pi / count
    angular = cell_fourier_moments(width * np.arange(count), width, rule[1], 0)[..., 0]
    test_angular = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in tests]
    )
    n_old, n_new = m["old_count"] + len(p["labels"]), (len(edges) - 2) * count
    size = n_new + (count - 1 if column_cell is not None else 0)
    cross = np.zeros((size, n_old))
    self_work = np.zeros((size, size))
    observed = np.zeros((len(ck["paths"]), size))
    indices = np.arange(part, len(p["radii"]), parts) if probe is None else [probe]
    if column_cell is not None:
        old, meta = read_arrays(extend_part, pr)
        assert (
            meta["geometry_sha256"],
            meta["longitude_count"],
            meta["apex_edges"],
            meta["rule"],
        ) == (gh, count, edges.tolist(), rule)
        np.testing.assert_array_equal(indices, old["shells"])
        np.testing.assert_array_equal(old["radii"], p["radii"])
        np.testing.assert_array_equal(old["paths"], ck["paths"])
        cross[:n_new] = old["mutual"]
        self_work[:n_new, :n_new] = old["self_work"]
        observed[:, :n_new] = old["test_cross"]
    for j, i in enumerate(indices):
        r, dr = p["radii"][i], p["weights"][i]
        if column_cell is not None and r >= edges[column_cell + 1]:
            continue
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        loads = local_shell_loads(form, r, edges, angular, q, column_cell)
        ix, load = next(loads)
        if column_cell is not None:
            inherited_ix, inherited_load = ix, load
            ix, load = next(loads)
        psi = form.solve(load).reshape(-1, len(ix))
        self_work[np.ix_(ix, ix)] += dr * (psi.T @ load.reshape(psi.shape))

        # Reciprocity: only solve for the new sources. Contract the
        # old weak source loads directly, including singular sheets.
        def pair_with(old_load, field=psi, weight=dr):
            return weight * (field.T @ old_load.reshape(len(field), -1))

        if column_cell is not None:
            block = pair_with(inherited_load)
            self_work[np.ix_(ix, inherited_ix)] += block
            self_work[np.ix_(inherited_ix, ix)] += block.T
        for col, old in parent_shell_loads(src, r, q, training, cap, edges, order):
            cross[np.ix_(ix, col)] += pair_with(old)
        assert col[-1] + 1 == n_old
        observed[:, ix] += pair_with(toroidal_test_load(form, r, tests, test_angular, q)).T
        if j % 4 == 0:
            print(f"Patch toroidal work: part {part}, shell {j + 1}/{len(indices)}", flush=True)
    write_packet(
        output,
        dict(
            mutual=cross,
            self_work=self_work,
            test_cross=observed,
            paths=ck["paths"],
            shells=indices,
            radii=p["radii"],
        ),
        dict(
            component="toroidal",
            column_cell=column_cell,
            geometry_sha256=gh,
            apex_edges=edges.tolist(),
            longitude_count=count,
            rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("component", choices=["toroidal", "poloidal"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("parent", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--probe", type=int)
    ap.add_argument("--column-cell", type=int)
    ap.add_argument("--extend-part", type=Path)
    ap.add_argument(
        "--source-rule", type=int, nargs=2, default=[20, 16], metavar=("TURN", "LONGITUDE")
    )
    args = ap.parse_args()
    if (args.column_cell is None) != (args.extend_part is None):
        ap.error("Supply both the longitude bridge cell and its parent work part.")
    par = (args.folder, args.parent, args.output, args.part, args.parts, args.count, args.probe)
    if args.component == "toroidal":
        toroidal(*par, args.column_cell, args.extend_part)
    else:
        poloidal(*par, args.source_rule, args.column_cell, args.extend_part)
