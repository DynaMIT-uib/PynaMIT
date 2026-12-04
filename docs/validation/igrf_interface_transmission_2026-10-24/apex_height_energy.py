"""Audit magnetic energy when two families of closed FACs nearly cancel.

The work of a current must equal the norm of its *summed field*. An
indefinite matrix has no magnetic interpretation, even if an algebraic
solve with it would be possible. Reconstruct exactly the same signed
current on the same rule; do not discard the offending direction.
"""

import argparse
import ctypes
from math import fsum
from pathlib import Path

import numpy as np
from apex_height_solve import magnetic_block, read_difference_work, replace_work_columns
from apex_height_work import current_work_rows, height_profiles, height_shell_load
from apex_patch_work import combined_parent_load, local_shell_loads
from closed_footprint_work import toroidal_test_load
from closed_switch_work import unit_drive_operator
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from scipy.linalg import cho_solve, cholesky, eigh, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def witnesses(folder, output):
    """Find currents with negative work in the first enlarged trial."""
    pr = {}
    old, sm = read_arrays(folder / "complete-apex-switch-20261125.npz", pr, keys=["old_indices"])
    gh = sm["geometry_sha256"]

    def load(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    idx = old["old_indices"]
    p0 = load("crossed-apex-poloidal-work", ["work", "bands"])
    t0 = load("crossed-apex-toroidal-work", ["work"])
    p1 = load("complete-apex-poloidal-work", ["mutual", "self_work"])
    t1 = load("complete-apex-toroidal-work", ["mutual", "self_work"])
    p = load("bisected-apex-poloidal-work", ["mutual", "self_work", "fine_profiles"])
    t = load("bisected-apex-toroidal-work", ["mutual", "self_work"])
    # The first failing trial adds complete real phases through m=16.
    cols = (129 * np.arange(len(p["fine_profiles"]))[:, None] + np.arange(33)).ravel()
    T = magnetic_block(t0["work"][np.ix_(idx, idx)], t1["mutual"][:, idx], t1["self_work"])
    V, B = t["mutual"][cols], t["self_work"][np.ix_(cols, cols)]
    bands = p0["bands"][[0, -1]]
    coordinates, eigenvalues, contributions = [], [], []
    for k in (0, -1):
        P = magnetic_block(
            p0["work"][k][np.ix_(idx, idx)], p1["mutual"][k][:, idx], p1["self_work"][k]
        )
        U, A = p["mutual"][k][cols], p["self_work"][k][np.ix_(cols, cols)]
        H, F, K = P + T, U + V, A + B
        s, b = np.sqrt(H.diagonal()), np.sqrt(K.diagonal())
        L = cholesky(H / np.outer(s, s), lower=True)
        D = solve_triangular(L, (F / s / b[:, None]).T, lower=True)
        schur = K / np.outer(b, b) - D.T @ D
        values, vectors = eigh((schur + schur.T) / 2)
        y = vectors[:, 0] / b
        x = -cho_solve((L, True), F.T @ y / s) / s
        extra = np.zeros(len(t["mutual"]))
        extra[cols] = y
        coordinates.append(np.r_[x, extra])
        eigenvalues.append(values)
        # The assembled terms themselves can lose precision in these
        # coordinates. The independent field reconstruction below is
        # the positive-energy test, not subtraction of these numbers.
        contributions.append(
            [[x @ G @ x, 2 * y @ M @ x, y @ N @ y] for G, M, N in ((P, U, A), (T, V, B))]
        )
    write_packet(
        output,
        dict(
            coordinates=np.array(coordinates).T,
            bands=bands,
            old_indices=idx,
            schur_eigenvalues=eigenvalues,
            assembled_terms=contributions,
        ),
        dict(
            scope=witnesses.__doc__,
            geometry_sha256=gh,
            coarse_edges=sm["apex_edges"],
            longitude_count=sm["longitude_count"],
            column_cell=sm["column_cell"],
            parent_currents=len(T),
            provenance=pr,
        ),
        source=__file__,
    )


def difference_coordinates(folder, output):
    """Express each broad native FAC relative to closed trial currents.

    This is an invertible change in the original parent, independent
    of boundary forcing or observer. The eigenvectors rotate all 15
    differences; no eigenvalue is used to truncate or damp a current.
    """
    pr = {}
    s, sm = read_arrays(folder / "complete-apex-switch-20261125.npz", pr, keys=["old_indices"])
    idx = s["old_indices"]
    gh = sm["geometry_sha256"]
    H = 0
    for part in ("poloidal", "toroidal"):
        base, bm = read_arrays(
            folder / f"crossed-apex-{part}-work-20261125.npz", pr, keys=["work"]
        )
        patch, pm = read_arrays(
            folder / f"complete-apex-{part}-work-20261125.npz", pr, keys=["mutual", "self_work"]
        )
        assert bm["geometry_sha256"] == pm["geometry_sha256"] == gh
        h, m, v = base["work"], patch["mutual"], patch["self_work"]
        if part == "poloidal":
            h, m, v = h[-1], m[-1], v[-1]
        H += magnetic_block(h[np.ix_(idx, idx)], m[:, idx], v)
    # Native columns 37:52 are three smooth closed α profiles at five
    # real phases. Analytic closed currents lie at 83:173, after the
    # upper-connected patch trial, and in the compact patch extension.
    top, tm = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["work"]
    )
    assert tm["geometry_sha256"] == gh
    bad = np.flatnonzero((idx >= 37) & (idx < 52))
    closed = np.r_[
        np.flatnonzero(((idx >= 83) & (idx < 173)) | (idx >= len(top["work"]))),
        np.arange(len(idx), len(H)),
    ]
    np.testing.assert_array_equal(idx[bad], np.arange(37, 52))
    np.testing.assert_array_equal(top["work"][37:52], 0)
    np.testing.assert_array_equal(top["work"][83:173], 0)
    scale = np.sqrt(H.diagonal())
    A = H / np.outer(scale, scale)
    C = cholesky(A[np.ix_(closed, closed)], lower=True)
    Z = cho_solve((C, True), A[np.ix_(closed, bad)])
    schur = A[np.ix_(bad, bad)] - A[np.ix_(bad, closed)] @ Z
    values, Q = eigh((schur + schur.T) / 2)
    R = np.zeros((len(H), len(bad)))
    R[bad] = Q / scale[bad, None]
    R[closed] = -(Z @ Q) / scale[closed, None]
    write_packet(
        output,
        dict(
            change=R,
            replaced=bad,
            projected_onto=closed,
            old_indices=idx,
            projection_spectrum=values,
        ),
        dict(
            scope=difference_coordinates.__doc__,
            geometry_sha256=gh,
            parent_currents=len(H),
            coarse_edges=sm["apex_edges"],
            longitude_count=sm["longitude_count"],
            column_cell=sm["column_cell"],
            provenance=pr,
        ),
        source=__file__,
    )


def load_columns(folder, pr, inherited, patches, heights, idx, n):
    """Yield radial loads in the original current coordinates."""
    g, m = read_arrays(
        folder / "crossed-apex-global-source-r160-L96-20261125.npz",
        pr,
        keys=["loads", "columns", "degrees"],
    )
    ell = g["degrees"]
    native = np.flatnonzero(idx < 83)
    np.testing.assert_array_equal(g["columns"], np.arange(83))
    yield np.arange(len(g["loads"])), native, g["loads"][..., idx[native]]
    del g
    for names, first in ((inherited, 0), (patches, len(idx)), (heights, n)):
        seen = []
        for j, name in enumerate(names):
            a, am = read_arrays(name, pr, keys=["loads", "active", "radii", "shells", "degrees"])
            assert am["geometry_sha256"] == m["geometry_sha256"]
            assert am["rule"][:3] == m["field_rule"]
            assert am.get("coarse_edges", am["apex_edges"]) == m["apex_edges"]
            np.testing.assert_array_equal(a["degrees"], ell)
            if names is patches and a["loads"].shape[-1] != n - len(idx):
                raise ValueError(
                    f"{name} has {a['loads'].shape[-1]} local currents; "
                    f"the solved parent needs {n - len(idx)}."
                )
            if j == 0:
                radii = a["radii"]
            np.testing.assert_array_equal(radii, a["radii"])
            seen.extend(a["shells"])
            if first:
                cols = first + np.arange(a["loads"].shape[-1])
                yield a["active"], cols, a["loads"]
            else:
                cols = np.flatnonzero(idx >= 83)
                yield a["active"], cols, a["loads"][..., idx[cols]]
            del a
        if names:
            np.testing.assert_array_equal(sorted(seen), np.arange(len(radii)))


def stable_poloidal(folder, coordinates, output, inherited, patches, heights):
    """Rebuild the difference columns from their summed radial loads."""
    pr = {}
    c, cm = read_arrays(coordinates, pr)
    R, idx = c["change"], c["old_indices"]
    p, pm = read_arrays(inherited[0], pr, keys=["radii", "dr", "degrees", "values", "derivative"])
    base, bm = read_arrays(
        folder / "bisected-apex-poloidal-work-20261125.npz",
        pr,
        keys=["bands", "fine_profiles", "paths"],
    )
    tst, tm = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz",
        pr,
        keys=["poloidal_test_field", "paths"],
    )
    assert (
        pm["geometry_sha256"]
        == bm["geometry_sha256"]
        == tm["geometry_sha256"]
        == cm["geometry_sha256"]
    )
    np.testing.assert_array_equal(tst["paths"], base["paths"])
    ell, r, dr, V, D = (p[k] for k in ("degrees", "radii", "dr", "values", "derivative"))
    bands = base["bands"]
    Y = np.zeros((V.shape[1], len(ell), R.shape[1]))
    for active, cols, loads in load_columns(folder, pr, inherited, patches, [], idx, len(R)):
        Y[active] += loads @ R[cols]
    F = np.zeros_like(Y)
    K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
    gram = np.zeros((len(bands), R.shape[1], R.shape[1]))
    obs = np.zeros((len(bands), len(base["paths"]), R.shape[1]))
    for degree in np.unique(ell):
        ix = ell == degree
        k = np.searchsorted(bands, degree)
        N = degree * (degree + 1)
        weight = 4 * np.pi * N / (2 * degree + 1)
        L = cholesky(K0 + N * K1, lower=True)
        y = Y[:, ix]
        b = solve_triangular(L, y.reshape(len(L), -1), lower=True)
        v = b.reshape(-1, R.shape[1])
        gram[k] += weight * (v.T @ v)
        F[:, ix] = weight * solve_triangular(L.T, b, lower=False).reshape(y.shape)
        obs[k] += tst["poloidal_test_field"][:, ix].reshape(-1, len(base["paths"])).T @ y.reshape(
            -1, R.shape[1]
        )
    n = len(R) + 129 * len(base["fine_profiles"])
    cross = np.zeros((len(bands), R.shape[1], n))
    for active, cols, loads in load_columns(folder, pr, inherited, patches, heights, idx, len(R)):
        for k, (lo, hi) in enumerate(zip(np.r_[0, bands[:-1]], bands, strict=True)):
            keep = (ell > lo) & (ell <= hi)
            for j, a in enumerate(active):
                cross[k][:, cols] += F[a, keep].T @ loads[j, keep]
    write_packet(
        output,
        dict(
            mutual=cross.cumsum(0),
            self_work=gram.cumsum(0),
            test_cross=obs.cumsum(0),
            bands=bands,
            paths=base["paths"],
            replaced=c["replaced"],
        ),
        dict(
            scope=stable_poloidal.__doc__,
            geometry_sha256=cm["geometry_sha256"],
            coordinates_sha256=cm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal(folder, witness, output, inherited, patches, heights):
    """Sum signed radial loads before squaring each poloidal field."""
    pr = {}
    s, sm = read_arrays(witness, pr)
    x, idx = s["coordinates"], s["old_indices"]
    raw = np.zeros((idx.max() + 1, x.shape[1]))
    raw[idx] = x[: len(idx)]
    p, pm = read_arrays(inherited[0], pr, keys=["radii", "dr", "degrees", "values", "derivative"])
    gh = sm["geometry_sha256"]
    assert gh == pm["geometry_sha256"]
    r, dr, ell, V, D = (p[k] for k in ("radii", "dr", "degrees", "values", "derivative"))
    F = np.zeros((V.shape[1], len(ell), x.shape[1], 2))
    g, gm = read_arrays(
        folder / "crossed-apex-global-source-r160-L96-20261125.npz",
        pr,
        keys=["loads", "columns", "field_values"],
    )
    assert gm["geometry_sha256"] == gh
    np.testing.assert_array_equal(g["columns"], np.arange(83))
    np.testing.assert_array_equal(V, g["field_values"])
    F[..., 0] = g["loads"] @ raw[:83]
    raw[:83] = 0
    n = sm["parent_currents"]
    for paths, rates, col in (
        (inherited, raw, 0),
        (patches, x[len(idx) : n], 0),
        (heights, x[n:], 1),
    ):
        seen = []
        for j, path in enumerate(paths):
            a, m = read_arrays(path, pr, keys=["active", "loads", "degrees", "shells", "radii"])
            assert m["geometry_sha256"] == gh and m["rule"] == pm["rule"]
            np.testing.assert_array_equal(ell, a["degrees"])
            if j == 0:
                rr = a["radii"]
            np.testing.assert_array_equal(rr, a["radii"])
            if col == 0:
                np.testing.assert_array_equal(rr, r)
            seen.extend(a["shells"])
            F[a["active"], :, :, col] += a["loads"] @ rates
        np.testing.assert_array_equal(sorted(seen), np.arange(len(rr)))
    K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
    terms = np.zeros((x.shape[1], 4))
    for degree in np.unique(ell):
        N = degree * (degree + 1)
        G = F[:, ell == degree]
        G = np.concatenate((G, G.sum(axis=-1, keepdims=True)), axis=-1)
        W = solve_triangular(cholesky(K0 + N * K1, lower=True), G.reshape(len(K0), -1), lower=True)
        a, b, total = W.reshape(-1, x.shape[1], 3).transpose(2, 0, 1)
        block = np.stack(
            ((a * a).sum(0), 2 * (a * b).sum(0), (b * b).sum(0), (total * total).sum(0)), axis=1
        )
        active = degree <= s["bands"]
        terms[active] += (4 * np.pi * N / (2 * degree + 1)) * block[active]
    write_packet(
        output,
        dict(bands=s["bands"], field_terms=terms),
        dict(
            scope=poloidal.__doc__, geometry_sha256=gh, witness_sha256=sm["sha256"], provenance=pr
        ),
        source=__file__,
    )


def toroidal(folder, witness, output, part, parts, stable=False):
    """Solve on the original spheres for the summed physical source."""
    pr = {}
    s, sm = read_arrays(witness, pr)
    t, tm = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii", "weights"]
    )
    x, idx = s["change"] if stable else s["coordinates"], s["old_indices"]
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == tm["geometry_sha256"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    rule, count = tm["rule"], sm["longitude_count"]
    coarse = np.asarray(sm["coarse_edges"])
    fine, added, _, density = height_profiles(coarse)
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[..., 0]
    raw = np.zeros((idx.max() + 1, x.shape[1]))
    raw[idx] = x[: len(idx)]
    n = sm["parent_currents"]
    shell = np.arange(part, len(t["radii"]), parts)
    terms = []
    if stable:
        tests, fm = read_arrays(
            folder / "crossed-apex-circuit-native-toroidal-20261125.npz", pr, keys=["paths"]
        )
        assert fm["geometry_sha256"] == gh
        ends = np.array(fm["endpoints"]).reshape(-1, 4)
        mu = np.stack(
            [
                cell_fourier_moments(np.array([v]), width, rule[1], 0)[0, :, 0]
                for _, v, _, width in ends
            ]
        )
        gram = np.zeros((x.shape[1], x.shape[1]))
        cross = np.zeros((x.shape[1], n + 129 * len(added)))
        obs = np.zeros((len(tests["paths"]), x.shape[1]))
    for j, i in enumerate(shell):
        r, dr = t["radii"][i], t["weights"][i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        old = combined_parent_load(src, r, rule[-1], training, cap, coarse, 64, raw)
        for k, A in local_shell_loads(form, r, coarse, angular, rule[-1], sm["column_cell"]):
            old += A @ x[len(idx) : n][k]
        if stable:
            sqrt_field = form.poisson_work_factor(old)
            gram += dr * (sqrt_field.T @ sqrt_field)
            psi = form.solve(old)
            cross += (
                dr
                * current_work_rows(
                    src,
                    psi,
                    r,
                    rule[-1],
                    training,
                    cap,
                    coarse,
                    fine,
                    density,
                    angular,
                    sm["column_cell"],
                    idx,
                ).T
            )
            test_load = toroidal_test_load(form, r, ends, mu, rule[-1])
            obs += dr * (
                test_load.reshape(-1, len(tests["paths"])).T @ psi.reshape(-1, x.shape[1])
            )
            if j % 12 == 0:
                print("Toroidal work of current differences:", j + 1, "of", len(shell), flush=True)
            continue
        new = height_shell_load(form, r, fine, density, 64, rule[-1], x[n:])
        a, b, total = np.split(
            form.poisson_work_factor(np.concatenate((old, new, old + new), axis=-1)), 3, axis=-1
        )
        terms.append(
            dr
            * np.stack(
                ((a * a).sum(0), 2 * (a * b).sum(0), (b * b).sum(0), (total * total).sum(0)),
                axis=1,
            )
        )
        if j % 24 == 0:
            print("Reconstructed signed toroidal field:", j + 1, "of", len(shell), flush=True)
    if stable:
        write_packet(
            output,
            dict(
                mutual=cross,
                self_work=gram,
                test_cross=obs,
                paths=tests["paths"],
                replaced=s["replaced"],
                shells=shell,
                radii=t["radii"],
            ),
            dict(
                scope=toroidal.__doc__,
                geometry_sha256=gh,
                coordinates_sha256=sm["sha256"],
                provenance=pr,
            ),
            source=__file__,
        )
        return
    write_packet(
        output,
        dict(bands=s["bands"], field_terms=terms, shells=shell, radii=t["radii"]),
        dict(
            scope=toroidal.__doc__, geometry_sha256=gh, witness_sha256=sm["sha256"], provenance=pr
        ),
        source=__file__,
    )


def compare_energies(
    folder, output, witness, coordinates, direct_p, direct_t, stable_p, stable_t, residual_library
):
    """Compare one physical current in both coordinates to its field."""
    pr = {}
    w, wm = read_arrays(witness, pr)
    c, p, t = read_difference_work(coordinates, stable_p, stable_t, pr)
    xp = w["coordinates"]
    changed, R = c["replaced"], c["change"]
    z = np.linalg.solve(R[changed], xp[changed])
    y = xp.copy()
    y[: len(R)] -= R @ z
    y[changed] = z
    idx = c["old_indices"]
    np.testing.assert_array_equal(idx, w["old_indices"])
    direct, dm = read_arrays(direct_p, pr)
    assert dm["witness_sha256"] == wm["sha256"]
    watts = np.zeros((len(w["bands"]), 2))
    watts[:, 0] = direct["field_terms"][:, -1]
    seen = []
    for j, name in enumerate(direct_t):
        a, m = read_arrays(name, pr)
        assert m["witness_sha256"] == wm["sha256"]
        if j == 0:
            rr = a["radii"]
        np.testing.assert_array_equal(rr, a["radii"])
        seen.extend(a["shells"])
        watts[:, 1] += a["field_terms"][:, :, -1].sum(0)
    np.testing.assert_array_equal(sorted(seen), np.arange(len(rr)))
    # Reuse the product-compensated dot kernel. A negative quadratic
    # form of these stored entries is not fixed by a different BLAS
    # summation order. The final contraction uses accurate summation.
    ptr = ctypes.POINTER(ctypes.c_double)
    kernel = ctypes.CDLL(str(residual_library)).work_residual
    kernel.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr, ptr]
    kernel.restype = None

    def energy(A, x):
        A, v = np.ascontiguousarray(A), np.ascontiguousarray(x)
        zero, out = np.zeros_like(v), np.empty_like(v)
        pointers = [u.ctypes.data_as(ptr) for u in (A, v, zero, out)]
        kernel(len(v), 1, pointers[0], None, *pointers[1:])
        return fsum(v * out)

    before, after = np.zeros_like(watts), np.zeros_like(watts)
    pair_sum = np.empty((2, *watts.shape))
    for b, tag, fix in ((0, "poloidal", p), (1, "toroidal", t)):
        base, bm = read_arrays(folder / f"crossed-apex-{tag}-work-20261125.npz", pr, keys=["work"])
        local, lm = read_arrays(
            folder / f"complete-apex-{tag}-work-20261125.npz", pr, keys=["mutual", "self_work"]
        )
        added, am = read_arrays(
            folder / f"bisected-apex-{tag}-work-20261125.npz", pr, keys=["mutual", "self_work"]
        )
        assert (
            bm["geometry_sha256"]
            == lm["geometry_sha256"]
            == am["geometry_sha256"]
            == wm["geometry_sha256"]
        )
        for j, degree in enumerate(w["bands"]):
            k = list(p["bands"]).index(degree)

            def band(a, k=k, tag=tag):
                return a[k] if tag == "poloidal" else a

            A = magnetic_block(
                band(base["work"])[np.ix_(idx, idx)],
                band(local["mutual"])[:, idx],
                band(local["self_work"]),
            )
            H = magnetic_block(A, band(added["mutual"]), band(added["self_work"]))
            before[j, b] = energy(H, xp[:, j])
            pair_sum[0, j, b] = abs(xp[:, j]) @ abs(H) @ abs(xp[:, j])
            replace_work_columns(H, changed, band(fix["mutual"]), band(fix["self_work"]))
            after[j, b] = energy(H, y[:, j])
            pair_sum[1, j, b] = abs(y[:, j]) @ abs(H) @ abs(y[:, j])
    write_packet(
        output,
        dict(
            bands=w["bands"],
            original_work=before,
            reassembled_work=after,
            directly_squared_field=watts,
            relative_error=(after - watts) / watts,
            absolute_pair_sum=pair_sum,
        ),
        dict(
            scope=compare_energies.__doc__,
            geometry_sha256=wm["geometry_sha256"],
            components=["poloidal", "toroidal"],
            original_work=before.tolist(),
            reassembled_work=after.tolist(),
            directly_squared_field=watts.tolist(),
            relative_error=((after - watts) / watts).tolist(),
            residual_kernel=Path(residual_library).with_suffix(".c").read_text(),
            provenance=pr,
        ),
        source=__file__,
    )


def circuit_cancellation(folder, output, solution, observation):
    """Measure which signed current fields cancel on each physical loop.

    The split depends on the chosen current coordinates. Their sum is
    the physical voltage and must reproduce both saved observations.
    """
    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["rate", "difference_rate", "old_indices", "paths", "native_V"]
    )
    o, om = read_arrays(
        observation, pr, keys=["paths", "cutoffs", "closed_V", "closed_V_per_current"]
    )
    assert sm["sha256"] in om["provenance"].values()
    gh = sm["geometry_sha256"]

    def packet(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    cfg = sm["difference_work"]
    c, dp, dt = read_difference_work(
        Path(cfg["coordinates"]), Path(cfg["poloidal"]), list(map(Path, cfg["toroidal"])), pr
    )
    R, at = c["change"], c["replaced"]
    n = len(R)
    indices = s["old_indices"]
    np.testing.assert_array_equal(indices, c["old_indices"])
    take = [s["paths"].tolist().index(i) for i in o["paths"]]
    native = 0
    for part, differences in (("poloidal", dp), ("toroidal", dt)):
        raw = packet("crossed-apex-circuit-native-" + part, ["mutual", "paths"])
        np.testing.assert_array_equal(s["paths"], raw["paths"])
        local = packet("complete-apex-" + part + "-work", ["test_cross"])["test_cross"]
        new = packet("bisected-apex-" + part + "-work", ["test_cross"])["test_cross"]
        tests = differences["test_cross"]
        if part == "poloidal":
            local, new, tests = local[-1], new[-1], tests[-1]
        W = np.column_stack((raw["mutual"][:, indices], local, new))
        W[:, at] = tests
        native += sm["voltage_unit"] * W[take]
    geographic = o["closed_V_per_current"].copy()
    geographic[:, :, at] = geographic[:, :, :n] @ R
    rate = s["rate"][-1, -1].copy()
    z = s["difference_rate"][-1, -1]
    rate[:n] -= R @ z
    rate[at] = z
    groups = (at, np.setdiff1d(np.arange(n), at), np.arange(n, len(rate)))
    field = np.stack([geographic[..., i] @ rate[i] for i in groups])
    work = np.stack([native[:, i] @ rate[i] for i in groups])
    np.testing.assert_allclose(field.sum(0), o["closed_V"][-1, -1], rtol=3e-7, atol=3e-7)
    np.testing.assert_allclose(work.sum(0), s["native_V"][-1, -1, take], rtol=3e-7, atol=3e-7)
    g = packet("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    y = unit_drive_operator(o["closed_V"][-1, -1, -1], L)
    worst = y / np.linalg.norm(y, axis=-1)[:, None]
    signed = np.einsum("gpd,pd->gp", unit_drive_operator(field[:, -1] - work, L), worst)
    write_packet(
        output,
        dict(
            paths=o["paths"],
            cutoffs=o["cutoffs"],
            native_V=work,
            geographic_V=field,
            signed_difference_on_worst_V=signed,
        ),
        dict(
            scope=circuit_cancellation.__doc__,
            geometry_sha256=gh,
            groups=["15 current differences", "remaining parent", "added height currents"],
            provenance=pr,
        ),
        source=__file__,
    )


def compact_switch_energy(folder, output, solution, reference, packets):
    """Compare physical upper work with old/new magnetic cross work.

    H0 X0 = H1 X1 = -E and H1 - H0 = W.T W imply
    -E.T (X0-X1) = (W X0).T (W X1). Keep the signed drive pairs,
    not only their diagonal. This is incremental rate work at the
    switch, not the magnetic energy of an evolved history.
    """
    from solved_circuit_work import difference_coordinates as physical_to_difference
    from solved_circuit_work import field_rate_steps

    pr = {}
    keys = [
        "rate",
        "difference_rate",
        "current_orders",
        "old_indices",
        "magnetic_and_upper_rate_gram",
        "native_V",
        "paths",
    ]
    old, om = read_arrays(reference, pr, keys=keys)
    new, nm = read_arrays(solution, pr, keys=[*keys, "rate_change"])
    assert nm["compact_field_enrichment"]["reference_sha256"] == om["sha256"]
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    assert nm["baseline_sha256"] == om["baseline_sha256"] == pm["sha256"]
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    upper, um = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["work"]
    )
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    assert all(m["geometry_sha256"] == pm["geometry_sha256"] for m in (om, nm, gm, um, cm))
    for a in (old, new, c):
        np.testing.assert_array_equal(a["old_indices"], parent["old_indices"])
    np.testing.assert_array_equal(old["current_orders"], new["current_orders"])
    np.testing.assert_array_equal(old["paths"], new["paths"])
    L = cholesky(g["physical_drive_gram"], lower=True)
    # The upper gradient works only on original upper-connected
    # currents. Apply it in raw physical coordinates, independently
    # of the shell and difference-coordinate work assembly.
    idx = parent["old_indices"]
    take = np.flatnonzero(idx < len(upper["work"]))
    applied = unit_drive_operator(upper["work"][idx[take]], L)
    rate = [unit_drive_operator(a["rate"], L) for a in (old, new)]
    # Use the directly solved current increment. Subtracting two large
    # total rates can erase this work even when both solve residuals
    # are small. Keep that subtraction as a numerical control.
    boundary = applied.T @ unit_drive_operator(new["rate_change"][:, take], L)
    subtracted = applied.T @ (rate[1][:, take] - rate[0][:, take])
    upper_work = np.stack([-applied.T @ x[:, take] for x in rate])
    stable = [
        physical_to_difference(
            x, unit_drive_operator(a["difference_rate"], L), c["change"], c["replaced"]
        )
        for x, a in zip(rate, (old, new), strict=True)
    ]
    seen = []
    grams = np.zeros((3, *boundary.shape))
    direct_flux = np.zeros((2, *new["native_V"].shape))
    for name in packets:
        a, m = read_arrays(
            name,
            pr,
            keys=[
                "shells",
                "radii",
                "replaced",
                "current_factor",
                "difference_factor",
                "paths",
                "circuit_factor",
            ],
        )
        assert m["solution_sha256"] == om["sha256"] and m["coordinates_sha256"] == cm["sha256"]
        assert m["sha256"] in nm["provenance"].values()
        if not seen:
            radii = a["radii"]
        np.testing.assert_array_equal(a["radii"], radii)
        np.testing.assert_array_equal(a["replaced"], c["replaced"])
        np.testing.assert_array_equal(a["paths"], new["paths"])
        seen.extend(a["shells"])
        W = a["current_factor"].reshape(-1, new["rate"].shape[1])
        W[:, a["replaced"]] = a["difference_factor"].reshape(len(W), -1)
        y0, y1 = (W @ x for x in stable)
        grams += [y0.swapaxes(-1, -2) @ y0, y0.swapaxes(-1, -2) @ y1, y1.swapaxes(-1, -2) @ y1]
        F = a["circuit_factor"].reshape(len(W), -1)
        direct_flux += nm["voltage_unit"] * np.stack((F.T @ y0, F.T @ y1))
    if not np.array_equal(sorted(seen), np.arange(len(radii))):
        raise ValueError("The incremental energy needs each native sphere once.")
    # The two remainders are respectively the rate adjustment's
    # squared norm in H0 and H1. Both must be positive semidefinite.
    adjustment = np.stack((boundary - grams[2], grams[0] - boundary))
    old_metric, new_metric = np.linalg.eigvalsh((adjustment + adjustment.swapaxes(-1, -2)) / 2)
    assembly = np.stack([a["magnetic_and_upper_rate_gram"] for a in (old, new)])
    # Cross the two fields with both sets of rates on identical inputs.
    # A small net switch voltage can conceal two large opposite steps.
    v0, v1 = (unit_drive_operator(a["native_V"], L) for a in (old, new))
    crossed = np.array([[v0, v1 - direct_flux[1]], [v0 + direct_flux[0], v1]])
    write_packet(
        output,
        dict(
            current_orders=new["current_orders"],
            paths=new["paths"],
            native_field_by_rate_unit_drive_V=crossed,
            field_rate_and_mixed_voltage_steps_V=field_rate_steps(crossed)[:, 0],
            upper_work=upper_work,
            poloidal_plus_toroidal_minus_upper=assembly[:, :, :2].sum(axis=2) - upper_work,
            upper_work_drop=boundary,
            upper_work_drop_by_subtraction=subtracted,
            added_field_grams=grams,
            cross_work_defect=boundary - grams[1],
            old_metric_adjustment_eigenvalues=old_metric,
            new_metric_adjustment_eigenvalues=new_metric,
        ),
        dict(
            scope=compact_switch_energy.__doc__,
            geometry_sha256=pm["geometry_sha256"],
            reference_sha256=om["sha256"],
            solution_sha256=nm["sha256"],
            added_field_grams=["old self", "old/new mutual", "new self"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "component",
        choices=[
            "witnesses",
            "poloidal",
            "toroidal",
            "coordinates",
            "stable-poloidal",
            "stable-toroidal",
            "compare",
            "circuit-cancellation",
            "compact-switch",
        ],
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--witness", type=Path)
    p.add_argument("--inherited", type=Path, nargs="+")
    p.add_argument("--patches", type=Path, nargs="+")
    p.add_argument("--heights", type=Path, nargs="+")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--coordinates", type=Path)
    p.add_argument("--direct-poloidal", type=Path)
    p.add_argument("--direct-toroidal", type=Path, nargs="+")
    p.add_argument("--stable-poloidal", type=Path)
    p.add_argument("--stable-toroidal", type=Path, nargs="+")
    p.add_argument("--residual-library", type=Path)
    p.add_argument("--solution", type=Path)
    p.add_argument("--observation", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--compact-work", type=Path, nargs="+")
    a = p.parse_args()
    if a.component == "compact-switch":
        if not (a.solution and a.reference and a.compact_work):
            p.error("compact-switch needs --solution, --reference and --compact-work.")
        compact_switch_energy(a.folder, a.output, a.solution, a.reference, a.compact_work)
    elif a.component == "circuit-cancellation":
        circuit_cancellation(a.folder, a.output, a.solution, a.observation)
    elif a.component == "witnesses":
        witnesses(a.folder, a.output)
    elif a.component == "coordinates":
        difference_coordinates(a.folder, a.output)
    elif a.component == "stable-poloidal":
        stable_poloidal(a.folder, a.witness, a.output, a.inherited, a.patches, a.heights)
    elif a.component == "poloidal":
        poloidal(a.folder, a.witness, a.output, a.inherited, a.patches, a.heights)
    elif a.component == "compare":
        compare_energies(
            a.folder,
            a.output,
            a.witness,
            a.coordinates,
            a.direct_poloidal,
            a.direct_toroidal,
            a.stable_poloidal,
            a.stable_toroidal,
            a.residual_library,
        )
    else:
        toroidal(a.folder, a.witness, a.output, a.part, a.parts, a.component == "stable-toroidal")
