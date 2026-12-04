"""Magnetic work of local closed IGRF currents in the parent trial."""

import argparse
import ctypes
from pathlib import Path

import numpy as np
from closed_switch_work import unit_drive_operator
from extend_longitude_potentials import write_packet
from periodic_radial_reconstruction import radial_test_field
from scipy.linalg import cho_solve, cholesky, eigvalsh, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def toroidal_work(parts, provenance):
    """Sum shell work once, checking coverage and current ordering."""
    work = {}
    seen = []
    for name in parts:
        a, meta = read_arrays(name, provenance)
        if not work:
            first = meta
            work = {k: np.zeros_like(a[k]) for k in ("self_work", "mutual", "test_cross")}
            radii, paths = a["radii"], a["paths"]
        for key in ("geometry_sha256", "longitude_count", "apex_edges", "rule"):
            assert meta[key] == first[key]
        assert meta.get("column_cell") == first.get("column_cell")
        np.testing.assert_array_equal(a["radii"], radii)
        np.testing.assert_array_equal(a["paths"], paths)
        seen.extend(a["shells"])
        for key in work:
            work[key] += a[key]
    all_shells = np.arange(len(radii))
    np.testing.assert_array_equal(sorted(seen), all_shells)
    work.update(radii=radii, paths=paths, shells=all_shells)
    return work, {
        "column_cell": first.get("column_cell"),
        **{k: first[k] for k in ("geometry_sha256", "longitude_count", "apex_edges", "rule")},
    }


def angular_convergence(folder, output):
    """Separate grid placement from angular resolution of the new FACs.

    Eliminate the existing currents once. Each projected Schur solve is
    a Galerkin solve of the unchanged magnetic problem. Fourier phases
    here index the 32 physical patch amplitudes, not geographic SH.
    """
    pr = {}

    def data(stem, keys):
        return read_arrays(folder / f"{stem}-20261125.npz", pr, keys=keys)

    s, sm = data("adjacent-apex-pair-switch", ["paths", "old_indices", "rate", "native_V"])
    gh = sm["geometry_sha256"]
    p, pm = data("crossed-apex-poloidal-work", ["work"])
    t, tm = data("crossed-apex-toroidal-work", ["work"])
    pp, ppmeta = data(
        "adjacent-apex-pair-refined-poloidal-work", ["mutual", "self_work", "test_cross"]
    )
    tt, ttmeta = data("adjacent-apex-pair-toroidal-work", ["mutual", "self_work", "test_cross"])
    pw, pwm = data("crossed-apex-circuit-native-poloidal", ["mutual", "paths"])
    tw, twm = data("crossed-apex-circuit-native-toroidal", ["mutual", "paths"])
    assert all(m["geometry_sha256"] == gh for m in (pm, tm, ppmeta, ttmeta, pwm, twm))
    np.testing.assert_array_equal(pw["paths"], s["paths"])
    np.testing.assert_array_equal(tw["paths"], s["paths"])
    idx = s["old_indices"]
    H = (p["work"][-1] + t["work"])[np.ix_(idx, idx)]
    del p, t
    scale = np.sqrt(H.diagonal())
    C = cholesky(H / np.outer(scale, scale), lower=True)
    B = (pp["mutual"][-1] + tt["mutual"])[:, idx]
    K = pp["self_work"][-1] + tt["self_work"]
    R = solve_triangular(C, B.T / scale[:, None], lower=True)
    inherited = solve_triangular(C.T, R, lower=False) / scale[:, None]
    S = (K + K.T) / 2 - R.T @ R
    rate0 = s["rate"][-1, 0, : len(idx)]
    grad = B @ rate0
    n = sm["longitude_count"]
    nu = len(K) // n
    fourier = np.fft.rfft(np.eye(n), axis=0, norm="ortho")
    sites = np.eye(len(K)).reshape(len(K), nu, n)
    Wold = (pw["mutual"] + tw["mutual"])[:, idx]
    Wnew = pp["test_cross"][-1] + tt["test_cross"]
    innovation = Wnew - Wold @ inherited
    names, rates = [], []

    def solve(name, V):
        A = V.T @ S @ V
        scale = np.sqrt(A.diagonal())
        factor = cholesky(A / np.outer(scale, scale), lower=True)
        z = cho_solve((factor, True), -(V.T @ grad) / scale[:, None]) / scale[:, None]
        names.append(name)
        rates.append(V @ z)

    for phase in (0, 1):
        solve(f"half-grid offset {phase}", sites[:, :, phase::2].reshape(len(K), -1))
    # Both phases at every non-Nyquist order: nested trial spaces are
    # invariant to a cyclic relabeling of the meridians.
    for m in (0, 2, 4, 6, 8, 10, 12, 14, 16):
        columns = [fourier[0].real]
        for mode in range(1, m + 1):
            if 2 * mode == n:
                columns.append(fourier[mode].real)
            else:
                columns.extend([np.sqrt(2) * fourier[mode].real, -np.sqrt(2) * fourier[mode].imag])
        phase = np.column_stack(columns)
        np.testing.assert_allclose(phase.T @ phase, np.eye(len(columns)), atol=3e-15)
        solve(f"all phases through {m}", np.kron(np.eye(nu), phase))
    rates = np.stack(rates)
    native = sm["voltage_unit"] * (Wold @ rate0 + innovation @ rates)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == gh
    L = cholesky(g["physical_drive_gram"], lower=True)

    def norm(a):
        return np.linalg.norm(unit_drive_operator(a, L), axis=-1)

    step = norm(native[-1] - s["native_V"][-1])
    write_packet(
        output,
        dict(
            new_rate=rates,
            parent_response_per_patch=inherited,
            paths=s["paths"],
            native_V=native,
            native_max_V=norm(native),
            native_endpoint_step_V=step,
            schur_work=S,
            innovation_test_work=innovation,
        ),
        dict(
            scope=angular_convergence.__doc__,
            geometry_sha256=gh,
            source_trials=names,
            paths=s["paths"].tolist(),
            native_max_V=norm(native).tolist(),
            maximum_native_endpoint_difference_V=float(step.max()),
            provenance=pr,
        ),
        source=__file__,
    )


def drive_energy(folder, output):
    """Test for growth of the impulsive drive's magnetic energy norm.

    At the switch H r = -e. Across exactly nested current spaces at
    fixed field resolution the increased squared rate norm is the
    energy of the added field, by Galerkin orthogonality. This is not
    a time-integrated Poynting or steady-state energy test.
    """
    pr = {}

    def data(stem, keys, day=25):
        return read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)

    s, sm = data(
        "adjacent-apex-pair-switch",
        ["rate", "old_indices", "selected", "paths", "native_V", "unresolved_gram", "test_gram"],
    )
    w, wm = data("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    a, am = data("adjacent-apex-angular-placement", ["schur_work"])
    obs, om = data("adjacent-apex-independent-switch", ["paths", "closed_V"])
    g, gm = data("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (wm, am, om, gm))
    idx = s["old_indices"]
    use = np.flatnonzero(idx < len(w["work"]))
    L = cholesky(g["physical_drive_gram"], lower=True)
    upper = unit_drive_operator(w["work"][idx[use]], L)
    r = unit_drive_operator(s["rate"][-1], L)
    total = -upper.T @ r[:, use]
    y = r[:, len(idx) :]
    added = y.swapaxes(-1, -2) @ (a["schur_work"] @ y)

    def squared_norm(G):
        return np.linalg.eigvalsh((G + G.swapaxes(-1, -2)) / 2)[..., -1]

    scale = squared_norm(total)
    difference = total - total[0]
    discrepancy = np.linalg.norm(added - difference, ord=2, axis=(-2, -1)) / scale
    # The physical drive maximizing each measured closed-circuit
    # change is different. Evaluate BOTH norms on that same drive.
    order = [list(obs["paths"]).index(i) for i in s["paths"]]
    dv = unit_drive_operator((obs["closed_V"][-1, -1, -1] - obs["closed_V"][-1, 0, -1])[order], L)
    worst = dv / np.linalg.norm(dv, axis=-1)[:, None]
    delta = np.sqrt(np.einsum("qd,df,qf->q", worst, added[-1], worst))
    whole = np.sqrt(np.einsum("qd,df,qf->q", worst, total[-1], worst))
    represented = np.diag(s["unresolved_gram"][0] - s["unresolved_gram"][-1])
    native_delta = unit_drive_operator(s["native_V"][-1] - s["native_V"][0], L)
    on_worst = np.sum(native_delta * worst, axis=-1)
    # The represented control already lies in the parent trial; its
    # energy gain is roundoff, not a meaningful angular denominator.
    held = s["paths"] != 0
    bound = sm["voltage_unit"] * np.sqrt(represented[held]) * delta[held]
    overlap = on_worst[held] / bound
    write_packet(
        output,
        dict(
            paths=s["paths"],
            held_paths=s["paths"][held],
            total_rate_gram=total,
            added_rate_gram=added,
            relative_gram_discrepancy=discrepancy,
            relative_drive_norm=np.sqrt(scale / scale[0]),
            relative_added_rate_norm=np.sqrt(squared_norm(added) / scale),
            relative_added_on_circuit_drive=delta / whole,
            native_change_on_circuit_drive_V=on_worst,
            cauchy_bound_V=bound,
            signed_overlap=overlap,
        ),
        dict(
            scope=drive_energy.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            added_currents=s["selected"].sum(axis=1).tolist(),
            relative_drive_norm=np.sqrt(scale / scale[0]).tolist(),
            relative_added_rate_norm=np.sqrt(squared_norm(added) / scale).tolist(),
            maximum_relative_gram_discrepancy=float(discrepancy.max()),
            provenance=pr,
        ),
        source=__file__,
    )


def column_energy(folder, output):
    """Measure which longitude transfers were already represented.

    Use the Schur complement in the *magnetic* norm, not the rank
    of the graph of FAC sources. Compare the induced rate increment
    independently by full field work and by applied electric work.
    """
    pr = {}

    def data(stem, keys, day=25):
        return read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)

    s, sm = data("complete-apex-switch", ["old_indices", "rate"])
    idx = s["old_indices"]
    gh = sm["geometry_sha256"]

    def work(stem, keys, day=25):
        a, m = data(stem, keys, day)
        assert m["geometry_sha256"] == gh
        return a

    p = work("crossed-apex-poloidal-work", ["work"])["work"][-1][np.ix_(idx, idx)]
    t = work("crossed-apex-toroidal-work", ["work"])["work"][np.ix_(idx, idx)]
    pp = work("complete-apex-poloidal-work", ["mutual", "self_work"])
    tt = work("complete-apex-toroidal-work", ["mutual", "self_work"])
    B = (pp["mutual"][-1] + tt["mutual"])[:, idx]
    K = pp["self_work"][-1] + tt["self_work"]
    H = np.block([[p + t, B.T], [B, (K + K.T) / 2]])
    scale = np.sqrt(H.diagonal())
    C = cholesky(H / np.outer(scale, scale), lower=True)
    n = sm["longitude_count"] - 1
    # Trailing block of Cholesky is already the factor of the
    # Schur complement; no subtraction of nearly equal work terms.
    factor = scale[-n:, None] * C[-n:, -n:]
    S = factor @ factor.T
    fractions = eigvalsh(S, H[-n:, -n:])
    applied = work("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])["work"]
    physical = work(
        "smooth-upper-gradient-current-coverage-k64-m80",
        ["physical_drive_gram", "seed_degree"],
        19,
    )
    L = cholesky(physical["physical_drive_gram"], lower=True)
    keep = np.flatnonzero(idx < len(applied))
    e = unit_drive_operator(applied[idx[keep]], L)
    rate = unit_drive_operator(s["rate"][-1, [1, -1]], L)
    difference = rate[1] - rate[0]
    field = C.T @ (scale[:, None] * difference)
    projected = factor.T @ rate[1, -n:]
    direct = field.T @ field
    schur = projected.T @ projected
    boundary = -e.T @ difference[keep]
    total = -(e.T @ rate[:, keep])

    def norm(A):
        return np.linalg.norm(A, ord=2)

    size = norm(total[-1])
    # Drives of different bandwidths must be normalized *within*
    # their own physical subspace, before taking a worst voltage.
    obs = work("complete-apex-independent-switch", ["closed_V", "paths"])
    maxima = []
    degrees = [2, 3, 5, 8]
    for lmax in degrees:
        inside = physical["seed_degree"] <= lmax
        metric = physical["physical_drive_gram"][np.ix_(inside, inside)]
        v = obs["closed_V"][-1, :, -1][..., inside]
        maxima.append(
            np.linalg.norm(unit_drive_operator(v, cholesky(metric, lower=True)), axis=-1)
        )
    write_packet(
        output,
        dict(
            schur_work=S,
            original_column_work=H[-n:, -n:],
            independent_energy_fractions=fractions,
            single_column_fractions=S.diagonal() / H.diagonal()[-n:],
            full_added_rate_gram=direct,
            schur_added_rate_gram=schur,
            boundary_added_rate_gram=boundary,
            total_rate_gram=total,
            paths=obs["paths"],
            seed_degrees=degrees,
            closed_max_V=maxima,
        ),
        dict(
            scope=column_energy.__doc__,
            geometry_sha256=gh,
            independent_energy_fraction_range=fractions[[0, -1]].tolist(),
            largest_added_over_total_rate_norm=np.sqrt(norm(direct) / size),
            total_rate_norm_ratio=np.sqrt(size / norm(total[0])),
            schur_vs_full_relative_to_increment=norm(schur - direct) / norm(direct),
            boundary_vs_full_relative_to_increment=norm(boundary - direct) / norm(direct),
            normalized_increment_discrepancy=norm(boundary - direct) / size,
            provenance=pr,
        ),
        source=__file__,
    )


def switch(folder, poloidal, toroidal, output, residual_library):
    """Re-solve the unmodified magnetic switch on nested FAC spaces.

    The applied electric increment is a surface gradient. Its work on
    a pair with no normal current at the upper sphere vanishes by
    surface integration by parts, not by setting its magnetic trace
    to zero. The old currents and sheets can still respond.
    Finite test circuits never contribute a row to the equations.
    """
    pr = {}
    patch, pm = read_arrays(poloidal, pr)
    gh, count = pm["geometry_sha256"], pm["longitude_count"]

    def archived(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    p, _ = archived("crossed-apex-poloidal-work", ["work", "bands"])
    t, _ = archived("crossed-apex-toroidal-work", ["work"])
    base, bm = archived(
        "crossed-apex-accurate-full-drive-rate", ["independent_columns", "refined_rate"]
    )
    _, sm = archived("crossed-apex-switch", [])
    e, _ = archived("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    g, _ = archived("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    gram_factor = cholesky(g["physical_drive_gram"], lower=True)
    wp, _ = archived("crossed-apex-circuit-native-poloidal", ["paths", "mutual", "self_work"])
    wt, _ = archived("crossed-apex-circuit-native-toroidal", ["paths", "mutual", "self_work"])
    for paths in [wp["paths"], wt["paths"]]:
        np.testing.assert_array_equal(patch["paths"], paths)
    np.testing.assert_array_equal(p["bands"], patch["bands"])
    old = base["independent_columns"]
    P0, T0 = p["work"][:, old][:, :, old], t["work"][np.ix_(old, old)]
    del p["work"], t["work"]
    trows, tm = toroidal_work(toroidal, pr)
    assert (tm["geometry_sha256"], tm["longitude_count"], tm["apex_edges"]) == (
        gh,
        count,
        pm["apex_edges"],
    )
    np.testing.assert_array_equal(trows["paths"], patch["paths"])
    nnew, nbase = len(trows["mutual"]), len(old)
    assert tm.get("column_cell") == pm.get("column_cell")
    nmerid = (len(pm["apex_edges"]) - 2) * count
    sites = np.arange(nmerid).reshape(-1, count)
    subsets = [sites[:0], sites[::2, ::2], sites[:, ::2], sites[::2, :], sites]
    if pm.get("column_cell") is not None:
        assert nnew == nmerid + count - 1
        subsets = [
            sites[:0],
            sites,
            np.r_[sites.ravel(), np.arange(nmerid, nnew, 2)],
            np.arange(nnew),
        ]
    selected = np.zeros((len(subsets), nnew), dtype=bool)
    for row, site in zip(selected, subsets, strict=True):
        row[site.ravel()] = True
    rhs = np.zeros((nbase + nnew, len(gram_factor)))
    upper = np.flatnonzero(old < len(e["work"]))
    rhs[upper] = e["work"][old[upper]]

    def full_form(parent, mutual, self_work):
        # Both orientations were computed. Only roundoff may be
        # removed when imposing the magnetic-energy symmetry.
        np.testing.assert_allclose(
            self_work, self_work.T, atol=2e-13 * self_work.diagonal().max(), rtol=2e-12
        )
        cross = mutual[:, old]
        return np.block([[parent, cross.T], [cross, (self_work + self_work.T) / 2]])

    T = full_form(T0, trows["mutual"], trows["self_work"])
    bands = patch["bands"]
    rate = np.zeros((len(bands), len(selected), *rhs.shape))
    gram_test = wp["self_work"] + wt["self_work"]
    W = np.column_stack(
        ((wp["mutual"] + wt["mutual"])[:, old], patch["test_cross"][-1] + trows["test_cross"])
    )
    projection, conditioning = [], []
    for k, degree in enumerate(bands):
        P = full_form(P0[k], patch["mutual"][k], patch["self_work"][k])
        H = P + T
        for j, mask in enumerate(selected):
            ix = np.r_[:nbase, nbase + np.flatnonzero(mask)]
            A = H[np.ix_(ix, ix)]
            s = np.sqrt(A.diagonal())
            C = cholesky(A / np.outer(s, s), lower=True)
            x = cho_solve((C, True), -rhs[ix] / s[:, None]) / s[:, None]
            rate[k, j, ix] = x
            conditioning.append(float(min(C.diagonal())))
            if degree == bands[-1]:
                work = W[:, ix] / s
                rem = gram_test - work @ cho_solve((C, True), work.T)
                projection.append(rem)
            print(
                "Field degree",
                degree,
                "added FAC pairs",
                mask.sum(),
                "minimum normalized Cholesky pivot",
                min(C.diagonal()),
                flush=True,
            )
    # Preserve the high-accuracy unextended reference in the same
    # independent coordinates, not a different baseline trajectory.
    rate[-1, 0, :nbase] = base["refined_rate"][0]
    if pm.get("column_cell") is not None:
        previous, _ = archived("adjacent-apex-pair-switch", ["rate", "old_indices"])
        np.testing.assert_array_equal(previous["old_indices"], old)
        rate[-1, 1, : nbase + nmerid] = previous["rate"][-1, -1]
    refinements = []
    order_change = []
    if residual_library is not None:
        ptr = ctypes.POINTER(ctypes.c_double)
        kernel = ctypes.CDLL(str(residual_library)).work_residual
        kernel.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr, ptr]
        kernel.restype = None
        P, T, rhs = map(np.ascontiguousarray, (P, T, rhs))
        initial = rate[-1, -1].copy()
        factors = []
        for reverse in (False, True):
            order = slice(None, None, -1 if reverse else 1)
            C = cholesky((H / np.outer(s, s))[order, order], lower=True)

            def solve(res, C=C, order=order, s=s):
                return cho_solve((C, True), (-res / s[:, None])[order])[order] / s[:, None]

            x = np.ascontiguousarray(solve(rhs) if reverse else initial.copy())
            steps = []
            for _ in range(7):
                residual = np.empty_like(x)
                kernel(
                    len(x), x.shape[1], *[v.ctypes.data_as(ptr) for v in (P, T, x, rhs, residual)]
                )
                dx = solve(residual)
                steps.append(sm["voltage_unit"] * (W @ dx))
                x += dx
            refinements.append(steps)
            factors.append(x)
        rate[-1, -1] = factors[0]
        order_change = factors[1] - factors[0]
    native = sm["voltage_unit"] * (W @ rate[-1])
    norm = np.linalg.norm(unit_drive_operator(native, gram_factor), axis=-1)
    write_packet(
        output,
        dict(
            bands=bands,
            rate=rate,
            old_indices=old,
            selected=selected,
            paths=patch["paths"],
            native_V=native,
            native_max_V=norm,
            unresolved_gram=projection,
            test_gram=gram_test,
            refinement_native_step_V=refinements,
            order_change_rate=order_change,
            minimum_factor_diagonal=np.reshape(conditioning, (len(bands), -1)),
        ),
        dict(
            scope=switch.__doc__,
            column_cell=pm.get("column_cell"),
            geometry_sha256=gh,
            voltage_unit=sm["voltage_unit"],
            source_rule=pm["source_rule"],
            longitude_count=count,
            apex_edges=pm["apex_edges"],
            field_bands=bands.tolist(),
            number_added=selected.sum(axis=1).tolist(),
            paths=patch["paths"].tolist(),
            native_max_V=norm.tolist(),
            residual_kernel=bm.get("residual_kernel") if residual_library is not None else None,
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_work(folder, old_parts, new_parts, output):
    """Solve radially before forming energy, retaining mutual work.

    Keep disjoint spherical-harmonic bands until the last sum. The
    individually refined 83 inherited FAC/sheet loads replace their
    older quadrature exactly as in the parent solve.
    """
    pr = {}
    p, m = read_arrays(old_parts[0], pr, keys=["degrees", "radii", "dr", "values", "derivative"])
    ell, r, dr, V, D = (p[k] for k in ("degrees", "radii", "dr", "values", "derivative"))
    new, nm = read_arrays(new_parts[0], pr, keys=[])
    gh = m["geometry_sha256"]
    assert nm["geometry_sha256"] == gh and nm["rule"] == m["rule"]
    count, edges = nm["longitude_count"], np.asarray(nm["apex_edges"])
    nmerid = (len(edges) - 2) * count
    column_cell = nm.get("column_cell")
    nnew = nmerid + (count - 1 if column_cell is not None else 0)
    loads = np.zeros((V.shape[1], len(ell), nnew))
    seen = []
    for name in new_parts:
        a, am = read_arrays(name, pr, keys=["active", "loads", "radii", "shells", "degrees"])
        assert am["geometry_sha256"] == gh and am["source_rule"] == nm["source_rule"]
        assert am["longitude_count"] == count and am["apex_edges"] == nm["apex_edges"]
        assert am.get("column_cell") == column_cell
        np.testing.assert_array_equal(a["radii"], r)
        np.testing.assert_array_equal(a["degrees"], ell)
        loads[a["active"]] += a["loads"]
        seen.extend(a["shells"])
    np.testing.assert_array_equal(sorted(seen), np.arange(len(r)))
    del a
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    field = radial_test_field(
        ell, D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V), loads
    )
    field *= norm[None, :, None]
    tests, tm = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz",
        pr,
        keys=["paths", "poloidal_test_field"],
    )
    old, om = read_arrays(
        folder / "crossed-apex-poloidal-work-20261125.npz", pr, keys=["bands", "test_cross"]
    )
    assert tm["geometry_sha256"] == gh == om["geometry_sha256"]
    nold = old["test_cross"].shape[-1]
    bands = old["bands"]
    assert max(ell) == bands[-1]
    groups = [(lo < ell) & (ell <= hi) for lo, hi in zip(np.r_[0, bands[:-1]], bands, strict=True)]
    mutual = np.zeros((len(groups), nnew, nold))
    self_work = np.zeros((len(groups), nnew, nnew))
    test_cross = np.zeros((len(groups), len(tests["paths"]), nnew))
    seen = []
    for name in old_parts:
        a, am = read_arrays(name, pr, keys=["active", "loads", "shells", "radii", "degrees"])
        assert am["geometry_sha256"] == gh and am["rule"] == m["rule"]
        np.testing.assert_array_equal(a["radii"], r)
        np.testing.assert_array_equal(a["degrees"], ell)
        seen.extend(a["shells"])
        for k, row in zip(a["active"], a["loads"], strict=True):
            for work, at in zip(mutual, groups, strict=True):
                work += field[k, at].T @ row[at]
        del a, row
        print("Paired physical parent loads:", name.name, flush=True)
    np.testing.assert_array_equal(sorted(seen), np.arange(len(r)))
    g, gm = read_arrays(
        folder / "crossed-apex-global-source-r160-L96-20261125.npz",
        pr,
        keys=["loads", "columns", "degrees", "field_values"],
    )
    assert gm["geometry_sha256"] == gh
    np.testing.assert_array_equal(g["degrees"], ell)
    np.testing.assert_array_equal(g["field_values"], V)
    np.testing.assert_array_equal(g["columns"], np.arange(83))
    mutual[:, :, :83] = 0
    for k in range(len(field)):
        for i, at in enumerate(groups):
            f = field[k, at]
            mutual[i, :, :83] += f.T @ g["loads"][k, at]
            self_work[i] += f.T @ loads[k, at]
            test_cross[i] += tests["poloidal_test_field"][k, at].T @ loads[k, at]
    work = dict(
        mutual=mutual.cumsum(axis=0),
        self_work=self_work.cumsum(axis=0),
        test_cross=test_cross.cumsum(axis=0),
    )
    if column_cell is not None:
        # Identical, already integrated fields. Check the independent
        # replay and retain the precise parent blocks in the re-solve.
        base, meta = read_arrays(
            folder / "adjacent-apex-pair-refined-poloidal-work-20261125.npz", pr
        )
        assert meta["geometry_sha256"] == gh and meta["source_rule"] == nm["source_rule"]
        for key, dest in (
            ("mutual", work["mutual"][:, :nmerid]),
            ("self_work", work["self_work"][:, :nmerid, :nmerid]),
            ("test_cross", work["test_cross"][:, :, :nmerid]),
        ):
            np.testing.assert_allclose(dest, base[key], rtol=5e-12, atol=2e-15)
            dest[:] = base[key]
    write_packet(
        output,
        dict(bands=bands, paths=tests["paths"], **work),
        dict(
            scope=poloidal_work.__doc__,
            column_cell=column_cell,
            geometry_sha256=gh,
            apex_edges=edges.tolist(),
            longitude_count=count,
            source_rule=nm["source_rule"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parent", type=Path, nargs="+")
    parser.add_argument("--patches", type=Path, nargs="+")
    parser.add_argument("--angular", action="store_true")
    parser.add_argument("--drive-energy", action="store_true")
    parser.add_argument("--column-energy", action="store_true")
    parser.add_argument("--switch-poloidal", type=Path)
    parser.add_argument("--collect-toroidal", action="store_true")
    parser.add_argument("--residual-library", type=Path)
    a = parser.parse_args()
    if a.column_energy:
        column_energy(a.folder, a.output)
    elif a.drive_energy:
        drive_energy(a.folder, a.output)
    elif a.angular:
        angular_convergence(a.folder, a.output)
    elif a.collect_toroidal:
        pr = {}
        work, meta = toroidal_work(a.patches, pr)
        write_packet(
            a.output, work, dict(meta, component="toroidal", provenance=pr), source=__file__
        )
    elif a.switch_poloidal is None:
        poloidal_work(a.folder, a.parent, a.patches, a.output)
    else:
        switch(a.folder, a.switch_poloidal, a.patches, a.output, a.residual_library)
