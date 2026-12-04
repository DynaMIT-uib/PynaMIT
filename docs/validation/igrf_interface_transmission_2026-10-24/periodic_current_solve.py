"""Assemble and solve the periodic replacement on unchanged IGRF loads.

Accumulate physical radial loads before inverting the poloidal Green
operator. Toroidal shell work, in contrast, is additive in radius.
Retain all signed old/new work and independently measured test fields.
"""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from closed_footprint_work import poloidal_test_loads, projection_work
from closed_source_energy_control import refined_magnetic_gram
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from experiments.igrf.closed_tube_currents import (
    apex_cell_edges,
    apex_prolongation,
    closed_return_current,
    longitude_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from grazing_current_solve import field_columns, poloidal_bands
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_current_work import control_endpoints, periodic_apex_edges, periodic_labels
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import patch_grid, surface_coordinates
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def reference_work(folder, pr, component):
    """Return the archived work of the original 1,993 currents."""

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    high, hm = packet(
        "closed-global-5x5-" + ("T" if component == "toroidal" else "P"),
        ["cross", "self_work", "controls"],
    )
    n, nc = len(high["cross"]), len(high["controls"])
    if component == "toroidal":
        t, tm = packet("cap-trace-T-refined", ["energy"])
        assert hm["geometry_sha256"] == tm["geometry_sha256"]
        base = t["energy"][:n, :n]
    else:
        base = np.zeros((n, n))
        for stem, prefix in poloidal_bands(72):
            a, m = packet(stem, [prefix + "energy"])
            assert hm["geometry_sha256"] == m["geometry_sha256"]
            gram = a[prefix + "energy"]
            size = len(gram) - 83 * len(m["inherited_orders"])
            raw = field_columns(size, m["inherited_orders"], 128)[:n]
            base += gram[np.ix_(raw, raw)]
    B = high["cross"][:, nc:]
    H = np.block([[base, B], [B.T, high["self_work"][nc:, nc:]]])
    if component == "poloidal":
        a, m = packet(
            "closed-exchange-refined-source-work",
            ["raw_columns", "nominal_mutual_delta", "delta_field_gram"],
        )
        assert hm["geometry_sha256"] == m["geometry_sha256"]
        at = a["raw_columns"] < len(H)
        H = refined_magnetic_gram(
            H,
            np.arange(len(H)),
            dict(
                raw_columns=a["raw_columns"][at],
                nominal_mutual_delta=a["nominal_mutual_delta"][:, at],
                delta_field_gram=a["delta_field_gram"][np.ix_(at, at)],
            ),
        )
    return H, hm["geometry_sha256"]


def assemble(folder, output, component, files, inherited=None):
    """Sum shell work; add poloidal loads before the radial inverse."""
    pr = {}
    H0, gh = reference_work(folder, pr, component)
    _, first = read_arrays(files[0], pr, keys=[])
    # Archived uniform-grid packets predate the explicit apex knots.
    apex = np.array(first.get("apex_edges", apex_cell_edges(8)))
    seen = []
    for i, path in enumerate(files):
        a, m = read_arrays(path, pr)
        assert m["geometry_sha256"] == gh and m["component"] == component
        for key in ("order", "rule", "shell_count"):
            assert m[key] == first[key]
        np.testing.assert_array_equal(apex, m.get("apex_edges", apex_cell_edges(8)))
        seen.extend(a["shells"])
        if i == 0:
            labels, rr = a["labels"], a["radii"]
            total = len(H0) + len(labels)
            if component == "toroidal":
                dr = a["weights"]
                H, W, K = (np.zeros_like(a[k]) for k in ("work", "test_cross", "test_self"))
            else:
                dr, V, D, ell = (a[k] for k in ("dr", "values", "derivative", "degrees"))
                loads = np.zeros((V.shape[1], len(ell), total))
        np.testing.assert_array_equal(a["labels"], labels)
        np.testing.assert_array_equal(a["radii"], rr)
        if component == "toroidal":
            assert m["old_count"] == len(H0) and m["radial_rule"] == first["radial_rule"]
            np.testing.assert_array_equal(a["weights"], dr)
            H += a["work"]
            W += a["test_cross"]
            K += a["test_self"]
        else:
            for name, x in (("values", V), ("derivative", D), ("dr", dr), ("degrees", ell)):
                np.testing.assert_array_equal(a[name], x)
            for k, row in zip(a["active"], a["loads"], strict=True):
                loads[k] += row
    np.testing.assert_array_equal(sorted(seen), np.arange(first["shell_count"]))
    del a
    old, om = read_arrays(
        folder / ("closed-footprint-native-" + component + "-20261125.npz"),
        pr,
        keys=["self_work", "cross", "changed", "refined_minus_nominal"],
    )
    assert om["geometry_sha256"] == gh
    source_rows = np.array([], dtype=int)
    if component == "poloidal":
        # Changing a physical source changes all its mutual work.
        # Replace its weak load BEFORE forming any squared fields.
        if inherited is not None:
            replacement, meta = read_arrays(inherited, pr)
            assert meta["geometry_sha256"] == gh
            source_rows = replacement["columns"]
            np.testing.assert_array_equal(ell, replacement["degrees"])
            np.testing.assert_array_equal(source_rows, np.arange(83))
            np.testing.assert_array_equal(V, replacement["field_values"])
            loads[:, :, source_rows] = replacement["loads"]
        _, panels, q, _, _ = first["rule"]
        geo, _, training, geo_hash = physical_current_sources(folder, pr)
        assert geo_hash == gh
        pairs = control_endpoints(geo, training, folder, pr)
        edges = [v for c in training[:5] for v in (c.apex - c.du, c.apex + c.du)]
        edges.extend(apex[1:-1])
        b, r, w = radial_trial(panels, edges, q)
        np.testing.assert_array_equal(rr, r)
        np.testing.assert_array_equal(dr, w)
        h = SHBasis(int(max(ell)), int(max(ell)), legendre_method="scipy")
        np.testing.assert_array_equal(ell, h.n)
        tests = poloidal_test_loads(geo, h, b, pairs, panels, edges, q)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / rr**2)[:, None] * V)
        full = np.zeros((total + len(pairs), total + len(pairs)))
        highest = int(max(ell))
        bands = [n for n in (48, 60, 72, 84) if n < highest] + [highest]
        snapshots = []
        for degree in np.unique(ell):
            at = ell == degree
            N = degree * (degree + 1)
            load = np.concatenate((loads[:, at], tests[:, at]), axis=-1)
            fields = solve_triangular(
                cholesky(K0 + N * K1, lower=True), load.reshape(len(V.T), -1), lower=True
            ).reshape(-1, len(full))
            full += (4 * np.pi * N / (2 * degree + 1)) * (fields.T @ fields)
            if degree in bands:
                snapshots.append(full.copy())
        H, W, K = full[:total, :total], full[total:, :total], full[total:, total:]
        result = dict(
            work=np.stack([s[:total, :total] for s in snapshots]),
            bands=np.array(bands),
            test_cross=np.stack([s[total:, :total] for s in snapshots]),
            test_self=np.stack([s[total:, total:] for s in snapshots]),
        )
    else:
        result = dict(work=H, test_cross=W, test_self=K)

    # Independently archived controls. A changed source or quadrature
    # need not reproduce old energies. Unchanged fields and identical
    # current columns must still agree, including all their mutuals.
    if component == "poloidal":
        same_rule = first["rule"] == [72, 14, 6, 48, 176] and np.array_equal(
            apex, apex_cell_edges(8)
        )
    else:
        same_rule = first["radial_rule"] is None and first["rule"] == [48, 48, 224, 10]
    if same_rule:
        keep = np.setdiff1d(np.arange(len(H0)), source_rows)
        at = np.ix_(keep, keep)
        np.testing.assert_allclose(H[at], H0[at], rtol=2e-7, atol=2e-12)
        prior = old["cross"][:, : len(H0)].copy()
        if component == "poloidal":
            changed = old["changed"] < len(H0)
            prior[:, old["changed"][changed]] += old["refined_minus_nominal"][:, changed]
        np.testing.assert_allclose(W[:, keep], prior[:, keep], rtol=2e-7, atol=2e-12)
        np.testing.assert_allclose(K, old["self_work"], rtol=2e-8, atol=2e-13)
    controls = np.r_[103:119, 157:173][: 2 * min(first["order"], 16)]
    copies = len(H0) + np.arange(len(controls))
    np.testing.assert_allclose(H[copies], H[controls], rtol=2e-7, atol=2e-12)
    np.testing.assert_allclose(W[:, copies], W[:, controls], rtol=2e-7, atol=2e-12)
    rel = np.linalg.norm(H[: len(H0), : len(H0)] - H0) / np.linalg.norm(H0)
    write_packet(
        output,
        dict(labels=labels, **result),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            component=component,
            order=first["order"],
            rule=first["rule"],
            apex_edges=apex.tolist(),
            radial_rule=first.get("radial_rule"),
            old_count=len(H0),
            shell_count=len(seen),
            parent_relative_work_difference=float(rel),
            updated_source_columns=source_rows.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def closed_trial(labels, cells, order, *, integrated_apex=8):
    """Map a nested apex/longitude trial onto the integrated currents.

    Exact cubic knot insertion applies to U_i-w and its primitive.
    The common trial already has w through longitude order 16; do
    not add those currents twice.
    """
    if np.isscalar(cells) and cells == order == 0:
        return np.empty((len(labels), 0))
    if not 0 <= 2 * order <= labels[:, 1].max():
        raise ValueError("Use a longitude order contained in the integrated currents.")
    profile, phase = labels.T
    transfer = np.flatnonzero((profile == 0) & (phase > 32) & (phase <= 2 * order))
    apex = apex_prolongation(cells, integrated_apex)
    phases = 2 * order + 1
    D = np.zeros((len(labels), len(transfer) + apex.shape[1] * phases))
    D[transfer, np.arange(len(transfer))] = 1
    D[(profile > 0) & (phase < phases), len(transfer) :] = np.kron(apex, np.eye(phases))
    return D


def switch_rate(H, W, E, old, D):
    """Solve H xdot = -e in the selected physical current coordinates.

    E is the actual signed upper work on the old currents. The added
    circuits return at the ionosphere and have zero upper electric
    work. W pairs separate physical test currents with the same field.
    """
    new = np.arange(len(H) - len(D), len(H))
    B = H[np.ix_(old, new)] @ D
    h = np.block([[H[np.ix_(old, old)], B], [B.T, D.T @ H[np.ix_(new, new)] @ D]])
    d = np.sqrt(h.diagonal())
    C = cholesky(h / np.outer(d, d), lower=True)
    e = np.vstack((E[old], np.zeros((D.shape[1], E.shape[1]))))
    v = cho_solve((C, True), -e / d[:, None]) / d[:, None]
    rate = np.zeros((len(H), E.shape[1]))
    rate[old] = v[: len(old)]
    rate[new] = D @ v[len(old) :]
    right = np.column_stack((W[:, old], W[:, new] @ D)).T
    pair = solve_triangular(C, right / d[:, None], lower=True)
    return (
        rate,
        np.sum(pair**2, axis=0),
        np.linalg.norm((h @ v + e) / d[:, None]) / np.linalg.norm(e / d[:, None]),
    )


def solve(folder, output, *, poloidal=None, toroidal=None):
    """Re-solve nested physical current trials at each field degree."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    pfile = poloidal or folder / "periodic-current-P-20261125.npz"
    tfile = toroidal or folder / "periodic-current-T-20261125.npz"
    p, pm = read_arrays(pfile, pr, keys=["work", "test_cross", "test_self", "bands", "labels"])
    t, tm = read_arrays(tfile, pr, keys=["work", "test_cross", "test_self", "labels"])
    base, bm = packet("common-field-switch-p3m5-fine", ["kept", "mass"])
    source, sm = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    assert all(m["geometry_sha256"] == pm["geometry_sha256"] for m in (tm, bm, sm))
    np.testing.assert_array_equal(p["labels"], t["labels"])
    apex = np.array(pm.get("apex_edges", apex_cell_edges(8)))
    np.testing.assert_array_equal(apex, tm.get("apex_edges", apex_cell_edges(8)))
    n = pm["old_count"]
    assert n == tm["old_count"] == len(t["work"]) - len(t["labels"])
    old = np.r_[base["kept"], np.arange(len(base["mass"]), n)]
    # Replace the 25 compact quadrant currents (the sector family
    # has not been assembled). Retain every other independent column.
    old = old[(old < 119) | (old >= 144)]
    E = np.vstack((source["work"], np.zeros((n - len(source["work"]), source["work"].shape[1]))))
    if np.array_equal(apex, periodic_apex_edges(True)):
        trials = [(0, 0)] + [(k, m) for k in (8, len(apex) - 1) for m in (48, 64)]
    else:
        trials = [(0, 0)] + [(k, m) for k in (4, 8) for m in (16, 32, 48)]
    additions = [
        closed_trial(p["labels"], apex if k == len(apex) - 1 else k, m, integrated_apex=apex)
        for k, m in trials
    ]
    rates, missing, residual, native = [], [], [], []
    for band, Hp, Wp, Kp in zip(
        p["bands"], p["work"], p["test_cross"], p["test_self"], strict=True
    ):
        H, W, K = Hp + t["work"], Wp + t["test_cross"], Kp + t["test_self"]
        r, f, a = [], [], []
        for spec, D in zip(trials, additions, strict=True):
            x, represented, err = switch_rate(H, W, E, old, D)
            r.append(x)
            f.append(1 - represented / K.diagonal())
            a.append(err)
            print(
                "Poloidal degree",
                band,
                "apex cells / longitude order",
                spec,
                "currents",
                len(old) + D.shape[1],
                flush=True,
            )
        rates.append(r)
        native.append(sm["voltage_unit"] * (W @ np.array(r)))
        missing.append(f)
        residual.append(a)
    write_packet(
        output,
        dict(
            rate=np.array(rates),
            native_V=np.array(native),
            missing_test_energy=np.array(missing),
            scaled_solve_residual=np.array(residual),
            bands=p["bands"],
            trials=np.array(trials),
            old_indices=old,
            labels=p["labels"],
        ),
        dict(
            scope=solve.__doc__,
            geometry_sha256=pm["geometry_sha256"],
            voltage_unit=sm["voltage_unit"],
            apex_edges=apex.tolist(),
            dimensions=[len(old) + x.shape[1] for x in additions],
            magnetic_work=dict(poloidal=str(pfile), toroidal=str(tfile)),
            provenance=pr,
        ),
        source=__file__,
    )


def verify(folder, output):
    """Audit roundoff and projection work on the finest current rate."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    s, m = packet("periodic-current-switch", ["rate", "old_indices", "labels"])
    p, pm = packet("periodic-current-P", ["work", "test_cross"])
    t, tm = packet("periodic-current-T", ["work", "test_cross"])
    e, em = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    archive, am = packet("closed-exchange-closed-check", ["observer_flux"])
    checked, cm = packet("periodic-current-independent-circuits", ["closed_V"])
    gh, unit = m["geometry_sha256"], m["voltage_unit"]
    assert all(other["geometry_sha256"] == gh for other in (pm, tm, em, gm, am, cm))
    L = cholesky(g["physical_drive_gram"], lower=True)
    n = pm["old_count"]
    old = archive["observer_flux"][0, :n]
    local = 0
    wide = 0
    for part in ("poloidal", "toroidal"):
        c, cm = packet("periodic-observer-" + part, ["flux"])
        b, bm = packet("closed-footprint-voltage-" + part, ["flux"])
        a, am = packet("periodic-observer-footprint-" + part, ["flux"])
        assert all(v["geometry_sha256"] == gh for v in (cm, bm, am))
        local = local + c["flux"][-1, -1, 0]
        wide = wide + np.column_stack((b["flux"][-1, :, :n], a["flux"][-1, -1]))
    F = np.vstack((np.r_[old, local], wide))
    D = closed_trial(s["labels"], 8, 48)
    added = np.flatnonzero(D.any(axis=1))
    np.testing.assert_array_equal(D[added], np.eye(len(added)))
    ix = np.r_[s["old_indices"], n + added]
    h = (p["work"][-1] + t["work"])[np.ix_(ix, ix)]
    W = (p["test_cross"][-1] + t["test_cross"])[:, ix]
    E = np.zeros((len(ix), len(L)))
    upper = ix < len(e["work"])
    E[upper] = e["work"][ix[upper]]
    rate = s["rate"][-1, -1, ix]
    np.testing.assert_allclose(
        unit * (F[:, ix] @ rate),
        np.take(checked["closed_V"][-1, -1, -1, -1], [0, 7, 8, 9], axis=0),
        atol=1e-8,
    )
    d = np.sqrt(h.diagonal())
    hscaled = h / np.outer(d, d)
    C = cholesky(hscaled, lower=True)
    rev = cholesky(hscaled[::-1, ::-1], lower=True)
    other = cho_solve((rev, True), (-E / d[:, None])[::-1])[::-1] / d[:, None]
    change = unit_drive_operator(unit * (F[:, ix] @ (other - rate)), L)
    _, power, fit, defect, steps = projection_work(h, C, d, W.T, rate, E, unit, L)
    weak = unit_drive_operator(unit * (W @ rate), L)
    write_packet(
        output,
        dict(
            reverse_solve_change_V=change,
            upper_projection_V=power,
            native_V=weak,
            projection_arithmetic_V=fit,
            rate_arithmetic_V=defect,
        ),
        dict(
            scope=verify.__doc__,
            geometry_sha256=gh,
            coordinate_count=len(ix),
            reversed_physical_operator_change_max_V=np.linalg.norm(change, axis=-1).tolist(),
            signed_reciprocity_difference_max_V=np.linalg.norm(weak - power, axis=-1).tolist(),
            projection_arithmetic_max_V=np.linalg.norm(fit, axis=-1).tolist(),
            rate_arithmetic_max_V=np.linalg.norm(defect, axis=-1).tolist(),
            steps=steps,
            provenance=pr,
        ),
        source=__file__,
    )


def nested_rate_work(folder, output, switch):
    """Test the energy projection of rates in nested current spaces.

    At the same switch and with the same magnetic form H, the fine
    minus coarse rate D satisfies R_coarse.T H D = 0 and
    D.T H D = -D.T E. These are rate norms, not trajectory energy.
    """
    pr = {}
    s, sm = read_arrays(switch, pr, keys=["rate", "trials", "bands"])
    p, pm = read_arrays(Path(sm["magnetic_work"]["poloidal"]), pr, keys=["work"])
    t, tm = read_arrays(Path(sm["magnetic_work"]["toroidal"]), pr, keys=["work"])
    e, em = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["work"]
    )
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (pm, tm, em, gm))
    L = cholesky(g["physical_drive_gram"], lower=True)
    R = unit_drive_operator(s["rate"][-1, 1:], L)
    E = unit_drive_operator(e["work"], L)
    trials = s["trials"][1:]
    # Compare the last two orders in both knot grids. A large change
    # in an individual coefficient is not a magnetic-field norm.
    cells, modes = (np.unique(c)[-2:] for c in trials.T)
    ix = [np.flatnonzero(np.all(trials == (k, m), axis=1)).item() for k in cells for m in modes]
    pairs = [(ix[i], ix[j]) for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3))]
    grams, cross, boundary = [], [], []
    for i, j in pairs:
        D = R[j] - R[i]
        fields = [H @ D for H in (p["work"][-1], t["work"])]
        grams.append([D.T @ h for h in fields])
        cross.append(R[i].T @ (fields[0] + fields[1]))
        boundary.append(-D[: len(E)].T @ E)
    grams, cross, boundary = map(np.asarray, (grams, cross, boundary))
    G = grams.sum(axis=1)
    size = np.linalg.norm(G, axis=(-2, -1))
    scale = [np.linalg.norm(-R[j, : len(E)].T @ E, ord=2) for _, j in pairs]
    write_packet(
        output,
        dict(
            poloidal_toroidal_change_gram=grams,
            coarse_cross_gram=cross,
            electric_change_gram=boundary,
        ),
        dict(
            scope=nested_rate_work.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            field_degree=int(s["bands"][-1]),
            coarse_fine_trials=[[trials[i].tolist(), trials[j].tolist()] for i, j in pairs],
            rate_change_over_fine_max_magnetic_norm=np.sqrt(
                np.linalg.norm(G, ord=2, axis=(-2, -1)) / scale
            ).tolist(),
            orthogonality_defect_over_change=(
                np.linalg.norm(cross, axis=(-2, -1)) / size
            ).tolist(),
            electric_work_defect_over_change=(
                np.linalg.norm(G - boundary, axis=(-2, -1)) / size
            ).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def return_current_integrals(geo, apex, patches, sources, meridians=()):
    """Integrate FAC over traced patches and K along their edges."""
    knots = apex[1:-1]
    q = np.sqrt(OUTER * (knots - INNER) / (knots * (OUTER - INNER)))
    z, w = roots_legendre(24)
    fac, sheet = [], []
    meridians = np.asarray(meridians)
    for u0, u1, v0, v1 in patches:
        edges = np.r_[u0, knots[(knots > u0) & (knots < u1)], u1]
        u = (edges[:-1, None] + np.diff(edges)[:, None] * (1 + z) / 2).ravel()
        du = (np.diff(edges)[:, None] * w / 2).ravel()
        vcuts = np.r_[v0, meridians[(meridians > v0) & (meridians < v1)], v1]
        incoming, outflow = 0, [0, 0]
        for a, b in zip(vcuts[:-1], vcuts[1:], strict=True):
            v = a + (b - a) * (1 + z) / 2
            uu, vv = (x.ravel() for x in np.broadcast_arrays(u[:, None], v))
            density = np.column_stack([source(uu, vv)[1] for source, _ in sources])
            incoming += (np.outer(du, w) * (b - a) / 2).ravel() @ density
            for leg in (0, 1):
                table, dl, sign, _ = patch_grid(
                    geo, leg, np.array([u0, u1]), [a, b], (q, np.array([])), order=24
                )
                mid, xu, xv = surface_coordinates(geo, leg, (u0 + u1) / 2, (a + b) / 2)
                orientation = np.sign(mid["points"][0] @ np.cross(xu[0], xv[0]))
                outward = orientation * np.cross(sign[:, :1] * dl, table["points"] / INNER)
                K = np.concatenate(
                    [closed_return_current(table, s, direction=d) for s, d in sources], axis=-1
                )
                outflow[leg] += np.einsum("pc,pcf->f", outward, K)
        fac.extend((incoming, -incoming))
        sheet.extend(outflow)
    return np.array(fac), np.array(sheet)


def current_balance(folder, output, switch):
    """Compare mapped FAC with sheet-edge outflow on both legs."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    s, sm = read_arrays(switch, pr, keys=["rate", "labels", "bands", "trials"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["geometry_sha256"] == gm["geometry_sha256"] == gh
    apex = np.array(sm.get("apex_edges", apex_cell_edges(8)))
    order = s["labels"][:, 1].max() // 2
    np.testing.assert_array_equal(s["labels"], periodic_labels(order, apex))
    rates = s["rate"][..., -len(s["labels"]) :, :].copy()
    # The first 32 longitude transfers already live in the common trial.
    rates[..., :32, :] += s["rate"][..., np.r_[103:119, 157:173], :]
    sources = [
        (partial(longitude_transport, order=order), "longitude"),
        (partial(spline_meridional_transport, radial_cells=apex, order=order), "apex"),
    ]
    patches = [(1.19, 1.31, -0.09, 0.12), (1.37, 1.44, 2.50, 2.78), (1.445, 1.489, 4.51, 4.69)]
    fac, sheet = return_current_integrals(geo, apex, patches, sources)
    radial = np.array(fac) @ rates
    outflow = np.array(sheet) @ rates
    L = cholesky(g["physical_drive_gram"], lower=True)
    error = np.linalg.norm(unit_drive_operator(radial + outflow, L), axis=-1)
    scale = np.linalg.norm(unit_drive_operator(radial, L), axis=-1)
    write_packet(
        output,
        dict(
            radial_fac_rate=radial,
            sheet_outflow_rate=outflow,
            relative_defect=error / scale,
            bands=s["bands"],
            trials=s["trials"],
        ),
        dict(
            scope=current_balance.__doc__,
            geometry_sha256=gh,
            patches_u0_u1_v0_v1=patches,
            legs=[0, 1],
            current_family="Periodic closed currents including the 32 shared transfers; not the total current.",
            finest_relative_defect=(error / scale)[-1, -1].tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "component",
        choices=("poloidal", "toroidal", "switch", "verify", "current-balance", "nested-work"),
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("parts", type=Path, nargs="*")
    p.add_argument(
        "--inherited-source", type=Path, help="Replacement physical poloidal source loads."
    )
    p.add_argument("--poloidal", type=Path, help="Assembled poloidal work for the switch.")
    p.add_argument("--toroidal", type=Path, help="Assembled toroidal work for the switch.")
    a = p.parse_args()
    if a.component in ("current-balance", "nested-work"):
        if len(a.parts) != 1:
            p.error("Supply the one switch-rate packet to test.")
        check = current_balance if a.component == "current-balance" else nested_rate_work
        check(a.folder, a.output, a.parts[0])
    elif a.component in ("switch", "verify"):
        if a.parts:
            p.error("The switch reads both completed magnetic work packets.")
        if a.component == "switch":
            solve(a.folder, a.output, poloidal=a.poloidal, toroidal=a.toroidal)
        else:
            verify(a.folder, a.output)
    elif a.parts:
        assemble(a.folder, a.output, a.component, a.parts, inherited=a.inherited_source)
    else:
        p.error("Supply the disjoint parts covering every physical shell.")
