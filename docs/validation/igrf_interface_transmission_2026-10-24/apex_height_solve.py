"""Re-solve the complete IGRF switch with nested apex-height currents.

Every added closed current has zero upper electric work. The new
equations nevertheless change the parent rates through the full
poloidal and toroidal magnetic mutual work. The observed ribbons do
not enter the equations.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from extend_longitude_potentials import write_packet
from scipy.linalg import cho_factor, cho_solve, cholesky, eigvalsh
from scripts.tools.observe_coupled_fields import read_arrays


def poloidal_blocks(folder, output, inherited, patches, heights):
    """Pair physical loads in one radial Dirichlet magnetic field."""
    pr = {}
    meta = {}
    base, bm = read_arrays(
        folder / "complete-apex-switch-20261125.npz",
        pr,
        keys=["old_indices", "bands", "paths", "selected"],
    )
    idx = base["old_indices"]
    nlocal = base["selected"].shape[1]
    parent = len(idx) + nlocal
    p, pm = read_arrays(inherited[0], pr, keys=["radii", "dr", "degrees", "values", "derivative"])
    gh = bm["geometry_sha256"]
    assert gh == pm["geometry_sha256"]
    ell, r, dr, V, D = (p[k] for k in ("degrees", "radii", "dr", "values", "derivative"))
    test, tm = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz",
        pr,
        keys=["poloidal_test_field", "paths"],
    )
    np.testing.assert_array_equal(test["paths"], base["paths"])
    assert tm["geometry_sha256"] == gh
    probe, hm = read_arrays(
        heights[0], pr, keys=["fine_profiles", "coarse_profiles", "radii", "dr"]
    )
    n = len(probe["fine_profiles"]) * (2 * hm["order"] + 1)
    bands = base["bands"]
    cross = np.zeros((len(bands), n, parent))
    energy = np.zeros((len(bands), n, n))
    observed = np.zeros((len(bands), len(base["paths"]), n))
    K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
    # Bound integration error of the field energy over *all* radial
    # coefficients. This is separate from integrating the FAC loads.
    basis, check_r, check_w = radial_trial(pm["rule"][1], [], 16)

    def metric(nodes, weights):
        values, slope = basis(nodes), basis(nodes, nu=1)
        return slope.T @ (weights[:, None] * slope), values.T @ (
            (weights / nodes**2)[:, None] * values
        )

    reference = metric(check_r, check_w)
    radial_metrics = [(K0, K1), metric(probe["radii"], probe["dr"])]
    metric_error = []
    for degree in np.unique(ell):
        N = degree * (degree + 1)
        exact = reference[0] + N * reference[1]
        metric_error.append(
            [max(abs(eigvalsh(k0 + N * k1 - exact, exact))) for k0, k1 in radial_metrics]
        )
    # Stream compressed source packets once. The scratch holds radial
    # loads, not a dense observation matrix, and vanishes on close.
    with TemporaryFile(dir=output.parent) as scratch:
        loads = np.memmap(
            scratch, dtype=float, mode="w+", shape=(V.shape[1], len(ell), parent + n)
        )
        for names, dst, selected, expected in (
            (inherited, slice(0, len(idx)), idx, r),
            (patches, slice(len(idx), parent), slice(None), r),
            (heights, slice(parent, None), slice(None), probe["radii"]),
        ):
            seen = []
            for name in names:
                a, m = read_arrays(
                    name, pr, keys=["active", "loads", "shells", "radii", "degrees"]
                )
                assert m["geometry_sha256"] == gh and m["rule"] == pm["rule"]
                np.testing.assert_array_equal(a["radii"], expected)
                np.testing.assert_array_equal(a["degrees"], ell)
                if names is heights:
                    for key in (
                        "order",
                        "apex_edges",
                        "coarse_edges",
                        "source_rule",
                        "fine_radii",
                    ):
                        assert m[key] == hm[key]
                elif names is patches:
                    assert (
                        m["column_cell"] == bm["column_cell"]
                        and m["longitude_count"] == bm["longitude_count"]
                    )
                seen.extend(a["shells"])
                for k, row in zip(a["active"], a["loads"], strict=True):
                    loads[k, :, dst] += row[:, selected]
                del row, a
            np.testing.assert_array_equal(sorted(seen), np.arange(len(expected)))
        # The parent solution uses the refined individual loads, not
        # their earlier shell quadrature. Replace them before pairing.
        g, gm = read_arrays(
            folder / "crossed-apex-global-source-r160-L96-20261125.npz",
            pr,
            keys=["loads", "columns", "degrees", "field_values"],
        )
        assert gm["geometry_sha256"] == gh
        np.testing.assert_array_equal(g["columns"], np.arange(83))
        np.testing.assert_array_equal(ell, g["degrees"])
        np.testing.assert_array_equal(V, g["field_values"])
        for col in np.flatnonzero(idx < 83):
            loads[:, :, col] = g["loads"][:, :, idx[col]]
        del g
        for degree in np.unique(ell):
            at = np.flatnonzero(ell == degree)
            band = np.searchsorted(bands, degree)
            N = degree * (degree + 1)
            F = loads[:, at, parent:].reshape(len(K0), -1)
            B = cho_solve(cho_factor(K0 + N * K1), F).reshape(-1, n)
            B *= 4 * np.pi * N / (2 * degree + 1)
            cross[band] += B.T @ loads[:, at, :parent].reshape(len(B), parent)
            energy[band] += B.T @ F.reshape(len(B), n)
            observed[band] += test["poloidal_test_field"][:, at].reshape(len(B), -1).T @ F.reshape(
                len(B), n
            )
            if degree in bands:
                print(
                    "Integrated nested poloidal work through geographic degree", degree, flush=True
                )
        del loads
    meta.update(
        {
            k: hm[k]
            for k in (
                "geometry_sha256",
                "order",
                "apex_edges",
                "coarse_edges",
                "source_rule",
                "fine_radii",
                "rule",
            )
        }
    )
    write_packet(
        output,
        dict(
            mutual=cross.cumsum(axis=0),
            self_work=energy.cumsum(axis=0),
            test_cross=observed.cumsum(axis=0),
            bands=bands,
            paths=base["paths"],
            old_indices=idx,
            fine_profiles=probe["fine_profiles"],
            coarse_profiles=probe["coarse_profiles"],
            radial_field_metric_relative_difference=metric_error,
        ),
        dict(component="poloidal", scope=poloidal_blocks.__doc__, provenance=pr, **meta),
        source=__file__,
    )


def toroidal_blocks(names, provenance):
    """Sum distinct shells belonging to one current space."""
    seen = []
    for i, name in enumerate(names):
        a, m = read_arrays(name, provenance)
        if i == 0:
            t, meta = a, m
        else:
            for k in ("order", "apex_edges", "coarse_edges", "geometry_sha256", "rule"):
                assert m[k] == meta[k]
            for k in (
                "paths",
                "parent_columns",
                "fine_profiles",
                "coarse_profiles",
                "radii",
                "weights",
            ):
                np.testing.assert_array_equal(a[k], t[k])
            for k in ("mutual", "self_work", "test_cross"):
                t[k] += a[k]
        seen.extend(a["shells"])
    np.testing.assert_array_equal(sorted(seen), np.arange(len(t["radii"])))
    t["shells"] = np.arange(len(seen))
    return t, meta


def magnetic_block(parent, mutual, energy):
    """Attach the signed mutuals to the two self-energy forms."""
    np.testing.assert_allclose(energy, energy.T, atol=2e-13 * energy.diagonal().max(), rtol=3e-12)
    return np.block([[parent, mutual.T], [mutual, (energy + energy.T) / 2]])


def read_difference_work(coordinates, poloidal, toroidal, pr):
    """Read one radial field and all distinct Poisson shells."""
    c, cm = read_arrays(coordinates, pr)
    p, pm = read_arrays(poloidal, pr)
    assert pm["coordinates_sha256"] == cm["sha256"]
    np.testing.assert_array_equal(p["replaced"], c["replaced"])
    seen = []
    for j, name in enumerate(toroidal):
        a, m = read_arrays(name, pr)
        assert (
            m["coordinates_sha256"] == cm["sha256"]
            and m["geometry_sha256"] == cm["geometry_sha256"]
        )
        np.testing.assert_array_equal(a["replaced"], c["replaced"])
        np.testing.assert_array_equal(a["paths"], p["paths"])
        seen.extend(a["shells"])
        if j == 0:
            t = a
        else:
            np.testing.assert_array_equal(a["radii"], t["radii"])
            for key in ("mutual", "self_work", "test_cross"):
                t[key] += a[key]
    np.testing.assert_array_equal(sorted(seen), np.arange(len(t["radii"])))
    return c, p, t


def replace_work_columns(matrix, at, mutual, self_work):
    """Install the measured work of the small physical differences."""
    matrix[at] = mutual
    matrix[:, at] = mutual.T
    matrix[np.ix_(at, at)] = self_work


def solve(folder, output, poloidal, toroidal, coordinates, difference_p, difference_t):
    """Cross current refinement with poloidal field refinement."""
    pr = {}
    p, pm = read_arrays(poloidal, pr)
    t, tm = toroidal_blocks(toroidal, pr)
    for k in ("order", "apex_edges", "coarse_edges", "geometry_sha256"):
        assert pm[k] == tm[k]
    for k in ("fine_profiles", "coarse_profiles", "paths"):
        np.testing.assert_array_equal(p[k], t[k])
    gh = pm["geometry_sha256"]
    c, dp, dt = read_difference_work(coordinates, difference_p, difference_t, pr)
    R, changed = c["change"], c["replaced"]
    np.testing.assert_array_equal(c["old_indices"], p["old_indices"])
    np.testing.assert_array_equal(dp["bands"], p["bands"])
    np.testing.assert_array_equal(dp["paths"], p["paths"])

    def archived(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    old, om = archived(
        "complete-apex-switch", ["bands", "rate", "selected", "old_indices", "paths"]
    )
    raw = old["old_indices"]
    np.testing.assert_array_equal(raw, p["old_indices"])
    p0, _ = archived("crossed-apex-poloidal-work", ["bands", "work"])
    t0, _ = archived("crossed-apex-toroidal-work", ["work"])
    pp, _ = archived("complete-apex-poloidal-work", ["mutual", "self_work", "test_cross"])
    tt, _ = archived("complete-apex-toroidal-work", ["mutual", "self_work", "test_cross"])
    ptest, _ = archived("crossed-apex-circuit-native-poloidal", ["mutual", "paths"])
    ttest, _ = archived("crossed-apex-circuit-native-toroidal", ["mutual", "paths"])
    for ids in (old["paths"], ptest["paths"], ttest["paths"]):
        np.testing.assert_array_equal(p["paths"], ids)
    for bands in (old["bands"], p0["bands"]):
        np.testing.assert_array_equal(p["bands"], bands)
    nraw = tt["mutual"].shape[1]
    np.testing.assert_array_equal(
        t["parent_columns"], np.r_[raw, nraw + np.arange(len(tt["mutual"]))]
    )
    parent = len(t["parent_columns"])
    T0 = magnetic_block(t0["work"][np.ix_(raw, raw)], tt["mutual"][:, raw], tt["self_work"])
    T = magnetic_block(T0, t["mutual"], t["self_work"])
    assert len(R) == parent
    replace_work_columns(T, changed, dt["mutual"], dt["self_work"])
    E, _ = archived("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    g, _ = archived("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    rhs = np.zeros((len(T), len(L)))
    at = np.flatnonzero(raw < len(E["work"]))
    rhs[at] = E["work"][raw[at]]
    rhs[changed] = R.T @ rhs[:parent]
    phase = np.arange(2 * pm["order"] + 1)
    angular = np.tile((phase + 1) // 2, len(p["fine_profiles"]))
    limits = np.array([-1, 16, 32, 64])
    limits = limits[limits <= pm["order"]]
    rates = np.zeros((len(p["bands"]), len(limits), *rhs.shape))
    difference_rates = np.zeros((*rates.shape[:2], len(changed), len(L)))
    native = np.zeros((*rates.shape[:2], len(p["paths"]), len(L)))
    observation_replay = np.empty(native.shape[:-1])
    minimum, residual, parent_step = [], [], []
    rate_work, upper_work, cross_work = [], [], []
    # A fixed observer deliberately holds the P field at the finest
    # degree while the solved rates change. Only in the last band is
    # this the work in the solved equations. Degree-matched validation
    # belongs in solved_circuit_work.py, not in the forcing or H.
    raw_observer = np.column_stack(
        (
            (ptest["mutual"] + ttest["mutual"])[:, raw],
            pp["test_cross"][-1] + tt["test_cross"],
            p["test_cross"][-1] + t["test_cross"],
        )
    )
    fixed_observer = raw_observer.copy()
    fixed_observer[:, changed] = dp["test_cross"][-1] + dt["test_cross"]
    for k, band in enumerate(p["bands"]):
        P0 = magnetic_block(
            p0["work"][k][np.ix_(raw, raw)], pp["mutual"][k][:, raw], pp["self_work"][k]
        )
        P = magnetic_block(P0, p["mutual"][k], p["self_work"][k])
        replace_work_columns(P, changed, dp["mutual"][k], dp["self_work"][k])
        H = P + T
        last_rate = None
        for j, m in enumerate(limits):
            cols = np.r_[:parent, parent + np.flatnonzero(angular <= m)]
            A = H[np.ix_(cols, cols)]
            scale = np.sqrt(A.diagonal())
            C = cholesky(A / np.outer(scale, scale), lower=True)
            x = cho_solve((C, True), -rhs[cols] / scale[:, None]) / scale[:, None]
            solved = np.zeros_like(rhs)
            solved[cols] = x
            difference_rates[k, j] = solved[changed]
            # Preserve the physical current rates for independent
            # tracers. Work identities use the stable coordinates.
            physical = solved.copy()
            physical[changed] = 0
            physical[:parent] += R @ solved[changed]
            rates[k, j] = physical
            native[k, j] = om["voltage_unit"] * (fixed_observer[:, cols] @ x)
            # The old per-current voltages and the directly observed
            # differences describe the same native field. Measure any
            # loss from cancellation separately from the Faraday test.
            replay = om["voltage_unit"] * (raw_observer @ physical)
            observation_replay[k, j] = np.linalg.norm(
                unit_drive_operator(native[k, j] - replay, L), axis=-1
            )
            minimum.append(C.diagonal().min())
            residual.append(
                np.linalg.norm((A @ x + rhs[cols]) / scale[:, None])
                / np.linalg.norm(rhs[cols] / scale[:, None])
            )
            if j == 0:
                change = (
                    native[k, j]
                    - om["voltage_unit"] * raw_observer[:, :parent] @ old["rate"][k, -1]
                )
                parent_step.append(np.linalg.norm(unit_drive_operator(change, L), axis=1))
            elif k == len(p["bands"]) - 1:
                # At one field resolution the nested rates obey
                # (old rate, change)_H=0 and ||change||²_H=-e(change).
                # These are rate norms, not time-integrated energies.
                lo = unit_drive_operator(last_rate, L)
                delta = unit_drive_operator(solved - last_rate, L)
                pd, td = P @ delta, T @ delta
                rate_work.append([delta.T @ pd, delta.T @ td])
                upper_work.append(-delta.T @ unit_drive_operator(rhs, L))
                cross_work.append(lo.T @ (pd + td))
            last_rate = solved
            print(
                f"Nested switch: P{band}, new orders through {m}, {len(cols)} currents", flush=True
            )
    write_packet(
        output,
        dict(
            rate=rates,
            difference_rate=difference_rates,
            bands=p["bands"],
            orders=limits,
            paths=p["paths"],
            native_V=native,
            native_coordinate_replay_step_V=observation_replay,
            native_max_V=np.linalg.norm(unit_drive_operator(native, L), axis=-1),
            minimum_factor_diagonal=np.array(minimum).reshape(rates.shape[:2]),
            solve_residual=np.array(residual).reshape(rates.shape[:2]),
            parent_replay_step_V=parent_step,
            magnetic_rate_change_gram=rate_work,
            upper_rate_change_gram=upper_work,
            parent_rate_cross_gram=cross_work,
            old_indices=raw,
            fine_profiles=p["fine_profiles"],
            coarse_profiles=p["coarse_profiles"],
        ),
        dict(
            scope=solve.__doc__,
            geometry_sha256=gh,
            apex_edges=pm["apex_edges"],
            coarse_edges=pm["coarse_edges"],
            parent_currents=parent,
            difference_work=dict(
                coordinates=str(coordinates),
                poloidal=str(difference_p),
                toroidal=list(map(str, difference_t)),
            ),
            longitude_count=om["longitude_count"],
            column_cell=om["column_cell"],
            voltage_unit=om["voltage_unit"],
            order=pm["order"],
            orders=limits.tolist(),
            native_observation_degree=int(p["bands"][-1]),
            native_observation_scope="Fixed poloidal degree for all rates; degree-matched only at the last band.",
            provenance=pr,
        ),
        source=__file__,
    )


def compare_shell_work(folder, solution, observations, parts, output):
    """Measure toroidal field and rate sensitivity on fixed drives.

    The integrated residual is evaluated on the *actual* solved rate.
    A solve with its original magnetic metric gives the first-order
    voltage sensitivity, not a re-solve with a new work matrix.
    Compare either radial integration or the angular field trial.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "paths"])
    obs, om = read_arrays(observations, pr, keys=["paths", "closed_V_per_current"])
    assert sm["sha256"] in om["provenance"].values()
    gh = sm["geometry_sha256"]
    assert om["geometry_sha256"] == gh
    for k, name in enumerate(parts):
        a, m = read_arrays(name, pr)
        assert m["geometry_sha256"] == gh and m["solution_sha256"] == sm["sha256"]
        if k == 0:
            fine, fm = a, m
            seen = []
        else:
            for key in ("rule", "coarse_edges", "apex_edges"):
                assert m[key] == fm[key]
            assert m.get("refinement") == fm.get("refinement")
            for key in ("radii", "weights", "paths", "drive", "drive_paths"):
                np.testing.assert_array_equal(a[key], fine[key])
            for key in ("action", "gram", "observed_V"):
                fine[key] += a[key]
        seen.extend(a["shells"])
    np.testing.assert_array_equal(sorted(seen), np.arange(len(fine["radii"])))
    np.testing.assert_array_equal(fine["paths"], s["paths"])
    x = s["rate"][-1, -1] @ fine["drive"]
    idx = s["old_indices"]
    n = len(x)

    def archived(stem, keys):
        a, m = read_arrays(folder / f"{stem}-20261125.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    t0 = archived("crossed-apex-toroidal-work", ["work"])["work"]
    pp = archived("complete-apex-poloidal-work", ["mutual", "self_work"])
    tt = archived("complete-apex-toroidal-work", ["mutual", "self_work", "test_cross"])
    raw = archived("crossed-apex-circuit-native-toroidal", ["mutual", "paths"])
    np.testing.assert_array_equal(raw["paths"], fine["paths"])
    T = magnetic_block(t0[np.ix_(idx, idx)], tt["mutual"][:, idx], tt["self_work"])
    p0 = archived("crossed-apex-poloidal-work", ["work"])["work"][-1]
    P = magnetic_block(p0[np.ix_(idx, idx)], pp["mutual"][-1][:, idx], pp["self_work"][-1])
    W = np.column_stack((raw["mutual"][:, idx], tt["test_cross"]))
    if n > len(T):
        p = archived("bisected-apex-poloidal-work", ["mutual", "self_work"])
        t = archived("bisected-apex-toroidal-work", ["mutual", "self_work", "test_cross", "paths"])
        np.testing.assert_array_equal(t["paths"], fine["paths"])
        P = magnetic_block(P, p["mutual"][-1], p["self_work"][-1])
        T = magnetic_block(T, t["mutual"], t["self_work"])
        W = np.column_stack((W, t["test_cross"]))
    assert len(T) == n
    geographical = obs["closed_V_per_current"][-1].copy()
    if "difference_work" in sm:
        files = sm["difference_work"]
        c, dp, dt = read_difference_work(
            Path(files["coordinates"]),
            Path(files["poloidal"]),
            list(map(Path, files["toroidal"])),
            pr,
        )
        R, changed = c["change"], c["replaced"]
        replace_work_columns(P, changed, dp["mutual"][-1], dp["self_work"][-1])
        replace_work_columns(T, changed, dt["mutual"], dt["self_work"])
        W[:, changed] = dt["test_cross"]
        geographical[:, changed] = geographical[:, : len(R)] @ R
        rates, _ = read_arrays(solution, pr, keys=["difference_rate"])
        z = rates["difference_rate"][-1, -1] @ fine["drive"]
        x[: len(R)] -= R @ z
        x[changed] = z
    native_action = T @ x
    residual = fine["action"][:n] - native_action
    native_gram = x.T @ native_action
    gram_change = fine["gram"] - native_gram
    fine_gram_defect = np.linalg.norm(fine["gram"] - x.T @ fine["action"][:n]) / np.linalg.norm(
        fine["gram"]
    )
    # If H changes by dT at fixed boundary forcing, H dx = -dT x.
    # The independent geographic observation stays fixed while the
    # toroidal magnetic work changes; do not differentiate it here.
    H = P + T
    scale = np.sqrt(H.diagonal())
    fac = cho_factor(H / np.outer(scale, scale))
    dx = cho_solve(fac, -residual / scale[:, None]) / scale[:, None]
    assert geographical.shape[1] == n
    delta_geom = geographical @ dx
    direct = fine["observed_V"] - sm["voltage_unit"] * (W @ x)
    sensitivity = np.sqrt(np.sum(-dx * residual, axis=0) / np.sum(x * (H @ x), axis=0))
    eig = eigvalsh((gram_change + gram_change.T) / 2, (native_gram + native_gram.T) / 2)
    write_packet(
        output,
        dict(
            drive=fine["drive"],
            drive_paths=fine["drive_paths"],
            paths=fine["paths"],
            geographic_paths=obs["paths"],
            radii=fine["radii"],
            weights=fine["weights"],
            fine_action=fine["action"],
            residual=residual,
            native_toroidal_gram=native_gram,
            fine_toroidal_gram=fine["gram"],
            relative_gram_eigenvalues=eig,
            fixed_rate_circuit_change_V=direct,
            first_order_rate_change=dx,
            relative_rate_change=sensitivity,
            geographic_V=geographical @ x,
            first_order_geographic_change_V=delta_geom,
        ),
        dict(
            scope=compare_shell_work.__doc__,
            refinement=fm.get("refinement", "radial quadrature"),
            toroidal_field_rule=fm["rule"],
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            radial_nodes=len(seen),
            fine_self_vs_action_relative=float(fine_gram_defect),
            fixed_rate_max_circuit_change_V=float(abs(direct).max()),
            first_order_max_geographic_change_V=float(abs(delta_geom).max()),
            relative_gram_eigenvalues=eig.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compact_field_factors(packets, reference, parent, coordinates, control, paths, pr):
    """Read the radial integral in the solved current coordinates.

    Each shell contributes current and circuit work on the same
    energy-orthonormal fields, already weighted by sqrt(dr).
    """
    seen, currents, circuits = [], [], []
    for name in packets:
        a, m = read_arrays(name, pr)
        assert (
            m["solution_sha256"] == reference["sha256"]
            and m["baseline_sha256"] == parent["sha256"]
        )
        assert m["geometry_sha256"] == parent["geometry_sha256"]
        assert m["coordinates_sha256"] == coordinates["sha256"]
        if not seen:
            old_rule, fine_rule = m["old_rule"], m["fine_rule"]
        assert m["old_rule"] == old_rule and m["fine_rule"] == fine_rule
        for key in ("radii", "weights"):
            np.testing.assert_array_equal(a[key], control[key])
        np.testing.assert_array_equal(a["paths"], paths)
        np.testing.assert_array_equal(a["replaced"], control["replaced"])
        seen.extend(a["shells"])
        W = a["current_factor"]
        W[..., a["replaced"]] = a["difference_factor"]
        currents.append(W.reshape(-1, W.shape[-1]))
        circuits.append(a["circuit_factor"].reshape(-1, len(paths)))
    if not np.array_equal(np.sort(seen), np.arange(len(control["radii"]))):
        raise ValueError("The compact field needs each native shell exactly once.")
    return np.vstack(currents), np.vstack(circuits), old_rule, fine_rule


def nested_poloidal_work(folder, provenance, parent, coordinates, idx, at, extension):
    """Join the native poloidal work of the nested physical currents.

    Use directly integrated differences for almost coincident sources.
    This is the actual solve operator, not an independent field check.
    """

    def work(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), provenance, keys=keys)
        assert m["geometry_sha256"] == parent["geometry_sha256"]
        return a

    P = work("crossed-apex-poloidal-work", ["work"])["work"][-1][np.ix_(idx, idx)]
    a = work("complete-apex-poloidal-work", ["mutual", "self_work"])
    P = magnetic_block(P, a["mutual"][-1][:, idx], a["self_work"][-1])
    a = work("bisected-apex-poloidal-work", ["mutual", "self_work"])
    P = magnetic_block(P, a["mutual"][-1], a["self_work"][-1])
    dp, dm = read_arrays(
        Path(parent["difference_work"]["poloidal"]), provenance, keys=["mutual", "self_work"]
    )
    assert dm["coordinates_sha256"] == coordinates["sha256"]
    replace_work_columns(P, at, dp["mutual"][-1], dp["self_work"][-1])
    return magnetic_block(P, extension["mutual"], extension["self_work"])


def angular_switch(
    folder,
    solution,
    poloidal,
    toroidal,
    observation,
    action_check,
    output,
    *,
    compact_field=None,
    factor_for=None,
):
    """Re-solve nested current spaces in a common finer magnetic field.

    All 81 boundary drives are unchanged. A new closed FAC has zero
    upper work. Circuit measurements are applied *after* the solve.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "rate", "difference_rate", "paths"])
    c, cm = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
    pn, pm = read_arrays(poloidal, pr)
    obs, om = read_arrays(observation, pr)
    control, am = read_arrays(action_check, pr)
    gh = sm["geometry_sha256"]
    for m in (pm, om, am):
        assert m["solution_sha256"] == sm["sha256"] and m["geometry_sha256"] == gh
    assert om["poloidal_sha256"] == pm["sha256"]
    assert (
        pm["coordinates_sha256"] == cm["sha256"]
        and pm["degree"] == sm["native_observation_degree"]
    )
    R, at, idx = c["change"], c["replaced"], s["old_indices"]
    np.testing.assert_array_equal(idx, c["old_indices"])
    np.testing.assert_array_equal(pn["signed_order"], obs["signed_order"])
    np.testing.assert_array_equal(pn["profile"], obs["profile"])

    def archived(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    # Retain the old poloidal field and its physically assembled small
    # current differences. Append the self and *signed* mutual work.
    P = nested_poloidal_work(folder, pr, sm, cm, idx, at, pn)
    nold = len(P) - len(pn["self_work"])
    # The toroidal field changed for *all* currents. No part of its
    # coarse matrix can be silently reused in the new work.
    seen = []
    for j, name in enumerate(toroidal):
        a, m = read_arrays(name, pr)
        assert m["solution_sha256"] == sm["sha256"] and m["coordinates_sha256"] == cm["sha256"]
        assert m["order"] == pm["order"] and m["old_count"] == nold and m["rule"] == am["rule"]
        np.testing.assert_array_equal(a["radii"], control["radii"])
        np.testing.assert_array_equal(a["weights"], control["weights"])
        np.testing.assert_array_equal(a["paths"], obs["paths"])
        seen.extend(a["shells"])
        if j == 0:
            T, Wt = a["work"], a["test_cross"]
        else:
            T += a["work"]
            Wt += a["test_cross"]
    np.testing.assert_array_equal(sorted(seen), np.arange(len(control["radii"])))
    np.testing.assert_array_equal(sorted(control["shells"]), np.arange(len(control["radii"])))
    np.testing.assert_array_equal(control["paths"], s["paths"])
    z = s["difference_rate"][-1, -1] @ control["drive"]
    x = s["rate"][-1, -1] @ control["drive"]
    x[: len(R)] -= R @ z
    x[at] = z
    action = T[:, :nold] @ x
    expected = np.vstack((control["action"], control["new_toroidal_work"]))
    scale = np.sqrt(T.diagonal()[:, None] * control["gram"].diagonal())
    independent_error = float(np.max(abs(action - expected) / scale))
    if not independent_error < 2e-7:
        raise ArithmeticError("The assembled toroidal field fails its independent work check.")
    observed_error = (
        sm["voltage_unit"] * (Wt[: len(s["paths"]), :nold] @ x) - control["observed_V"]
    )

    native, nm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "test_work"]
    )
    assert nm["solution_sha256"] == sm["sha256"]
    np.testing.assert_array_equal(native["paths"], obs["paths"])
    Wp = np.column_stack((native["test_work"][-1], obs["test_cross"]))
    orig = [list(native["paths"]).index(i) for i in pn["paths"]]
    Wp[orig, nold:] = pn["test_cross"]
    E = archived("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])["work"]
    rhs = np.zeros((len(T), len(E.T)))
    take = np.flatnonzero(idx < len(E))
    rhs[take] = E[idx[take]]
    rhs[at] = R.T @ rhs[: len(R)]
    g = archived("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    enrichment = None
    if compact_field:
        # Keep the already verified base magnetic work. Extend only its
        # toroidal field, pairing the added fields with EVERY source.
        from solved_circuit_work import difference_coordinates

        ref, rm = read_arrays(
            compact_field[0],
            pr,
            keys=[
                "old_indices",
                "paths",
                "rate",
                "difference_rate",
                "current_orders",
                "native_components_V",
            ],
        )
        assert rm["baseline_sha256"] == sm["sha256"] and rm["geometry_sha256"] == gh
        for name in (poloidal, observation, action_check):
            assert pr[str(name)] in rm["provenance"].values()
        np.testing.assert_array_equal(ref["old_indices"], idx)
        np.testing.assert_array_equal(ref["paths"], obs["paths"])
        # Check the old equations on all drives before changing them.
        # Radial work can be rebuilt in different disjoint batches;
        # temporary filenames and floating-point sum order are not
        # properties of the magnetic field.
        base_rates = difference_coordinates(ref["rate"], ref["difference_rate"], R, at)
        base_norm = np.sqrt(P.diagonal() + T.diagonal())
        replay, circuit_replay = [], []
        for j, (limit, x0) in enumerate(zip(ref["current_orders"], base_rates, strict=True)):
            ids = np.r_[:nold, nold + np.flatnonzero(abs(pn["signed_order"]) <= limit)]
            residual = (P @ x0 + T @ x0 + rhs)[ids] / base_norm[ids, None]
            replay.append(
                float(np.linalg.norm(residual) / np.linalg.norm(rhs[ids] / base_norm[ids, None]))
            )
            before = sm["voltage_unit"] * np.stack((Wp @ x0, Wt @ x0))
            dv = unit_drive_operator(before - ref["native_components_V"][j], L)
            circuit_replay.append(float(np.linalg.norm(dv, axis=-1).max()))
        if max(replay) > 2e-7:
            raise ArithmeticError(
                "The base work does not reproduce the reference current equations."
            )
        W, F, old_rule, fine_rule = compact_field_factors(
            compact_field[1:], rm, sm, cm, dict(**control, replaced=at), obs["paths"], pr
        )
        assert old_rule == am["rule"]
        T += W.T @ W
        Wt += F.T @ W
        enrichment = dict(
            reference_sha256=rm["sha256"],
            field_rule=fine_rule,
            compact_physical_ids=list(range(83, 88)),
            baseline_equation_replay_relative=replay,
            baseline_circuit_replay_V=circuit_replay,
        )
    H = P + T
    if factor_for is not None:
        from solved_circuit_work import difference_coordinates

        full, fm = read_arrays(
            factor_for,
            pr,
            keys=[
                "rate",
                "difference_rate",
                "old_indices",
                "diagnostic_drives",
                "native_components_V",
            ],
        )
        assert fm["baseline_sha256"] == sm["sha256"] and fm["geometry_sha256"] == gh
        np.testing.assert_array_equal(full["old_indices"], idx)
        if not compact_field or fm["compact_field_enrichment"]["reference_sha256"] != rm["sha256"]:
            raise ValueError("The factor must include the toroidal field of the saved switch.")
        x = difference_coordinates(full["rate"][-1], full["difference_rate"][-1], R, at)
        scale = np.sqrt(H.diagonal())
        residual = np.linalg.norm((H @ x + rhs) / scale[:, None]) / np.linalg.norm(
            rhs / scale[:, None]
        )
        volts = sm["voltage_unit"] * np.stack((Wp @ x, Wt @ x))
        replay = np.linalg.norm(
            unit_drive_operator(volts - full["native_components_V"][-1], L), axis=-1
        ).max()
        if residual > 2e-7 or replay > 1e-6:
            raise ArithmeticError(
                "The reconstructed current system does not replay the saved switch."
            )
        C = cholesky(H / np.outer(scale, scale), lower=True)
        write_packet(
            output,
            dict(
                factor=C,
                scale=scale,
                toroidal_work=T,
                upper_work=rhs,
                toroidal_perimeter=Wt,
                paths=obs["paths"],
                replaced=at,
            ),
            dict(
                scope="Verified current system for an iterative solve with independently reconstructed poloidal work.",
                solution_sha256=fm["sha256"],
                geometry_sha256=gh,
                coordinates_sha256=cm["sha256"],
                equation_replay_relative=float(residual),
                circuit_replay_V=float(replay),
                voltage_unit=sm["voltage_unit"],
                provenance=pr,
            ),
            source=__file__,
        )
        return
    first, last = pm["first_order"] - 1, pm["order"]
    limits = np.unique([first, (first + last) // 2, last])
    rates, differences, volts, perimeters, energies, errors, pivots = [], [], [], [], [], [], []
    fixed_drive_rates = []
    changes, difference_changes, direct_check = [], [], []
    for j, limit in enumerate(limits):
        ids = np.r_[:nold, nold + np.flatnonzero(abs(pn["signed_order"]) <= limit)]
        h = H[np.ix_(ids, ids)]
        scale = np.sqrt(h.diagonal())
        C = cholesky(h / np.outer(scale, scale), lower=True)
        x = np.zeros_like(rhs)
        x[ids] = cho_solve((C, True), -rhs[ids] / scale[:, None]) / scale[:, None]
        if compact_field:
            # H1 = H0 + W.T W. Solve for the small *physical change*
            # without subtracting two ill-conditioned full solves.
            # The previous solution satisfies the checked H0 equations;
            # the same H1 factor also independently solves the total.
            x0 = base_rates[j]
            delta = np.zeros_like(rhs)
            load = W[:, ids].T @ (W @ x0)
            delta[ids] = cho_solve((C, True), -load / scale[:, None]) / scale[:, None]
            direct_check.append(sm["voltage_unit"] * (Wp + Wt) @ ((x - x0) - delta))
            x = x0 + delta
            difference_changes.append(delta[at].copy())
            delta[at] = 0
            delta[: len(R)] += R @ difference_changes[-1]
            changes.append(delta)
        fixed_drive_rates.append(x @ control["drive"])
        errors.append(
            np.linalg.norm((h @ x[ids] + rhs[ids]) / scale[:, None])
            / np.linalg.norm(rhs[ids] / scale[:, None])
        )
        pivots.append(float(min(C.diagonal())))
        volts.append(sm["voltage_unit"] * np.stack((Wp @ x, Wt @ x)))
        perimeters.append(sm["voltage_unit"] * obs["perimeter_minus_weak"] @ x[nold:])
        xw = unit_drive_operator(x, L)
        energies.append([xw.T @ (P @ xw), xw.T @ (T @ xw), -xw.T @ unit_drive_operator(rhs, L)])
        differences.append(x[at].copy())
        x[at] = 0
        x[: len(R)] += R @ differences[-1]
        rates.append(x)
        print(
            f"Joined field order {last}, physical currents through {limit}: {len(ids)}", flush=True
        )
    voltage = np.asarray(volts).sum(axis=1)
    # Only the current trial changes between these three rates. Before
    # readjusting the old currents, eliminate just the new equations.
    # This is the H-orthogonal projection of the true rate correction
    # into the added space; its magnetic norm is a rigorous lower
    # bound within this discretization, independent of current units.
    coarse, full = fixed_drive_rates[0], fixed_drive_rates[-1]
    added_rows = H[nold:]
    missing = added_rows @ coarse  # no applied voltage on a closed FAC
    block = added_rows[:, nold:]
    scale = np.sqrt(block.diagonal())
    C = cho_factor(block / np.outer(scale, scale), lower=True)
    frozen = -cho_solve(C, missing / scale[:, None]) / scale[:, None]
    delta = full - coarse
    frozen_gram = -frozen.T @ missing
    correction_gram = delta.T @ (H @ delta)
    circuit = sm["voltage_unit"] * (Wp + Wt)
    incremental = (
        dict(
            rate_change=changes,
            difference_rate_change=difference_changes,
            direct_minus_incremental_voltage_V=direct_check,
        )
        if compact_field
        else {}
    )
    write_packet(
        output,
        dict(
            rate=rates,
            difference_rate=differences,
            current_orders=limits,
            **incremental,
            old_indices=idx,
            profile=pn["profile"],
            signed_order=pn["signed_order"],
            paths=obs["paths"],
            native_components_V=volts,
            native_V=voltage,
            native_max_V=np.linalg.norm(unit_drive_operator(voltage, L), axis=-1),
            added_perimeter_minus_weak_V=perimeters,
            weak_paths=pn["paths"],
            magnetic_and_upper_rate_gram=energies,
            solve_residual=errors,
            minimum_factor_diagonal=pivots,
            toroidal_observation_replay_V=observed_error,
            diagnostic_drives=control["drive"],
            missing_after_field_resolve_V=sm["voltage_unit"] * missing,
            frozen_current_correction_gram=frozen_gram,
            full_current_correction_gram=correction_gram,
            full_rate_gram=full.T @ (H @ full),
            frozen_circuit_change_V=circuit[:, nold:] @ frozen,
            full_circuit_change_V=circuit @ delta,
        ),
        dict(
            scope=angular_switch.__doc__,
            geometry_sha256=gh,
            baseline_sha256=sm["sha256"],
            old_count=nold,
            apex_edges=sm["apex_edges"],
            coarse_edges=sm["coarse_edges"],
            magnetic_degree=pm["degree"],
            toroidal_order=last,
            compact_field_enrichment=enrichment,
            voltage_unit=sm["voltage_unit"],
            rate_gram_terms=["poloidal", "toroidal", "negative upper work"],
            independent_toroidal_work_error=independent_error,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=["poloidal", "toroidal", "solve", "compare-shell", "angular-switch"]
    )
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--inherited", type=Path, nargs="+")
    ap.add_argument("--patches", type=Path, nargs="+")
    ap.add_argument("--heights", type=Path, nargs="+")
    ap.add_argument("--poloidal", type=Path)
    ap.add_argument("--toroidal", type=Path, nargs="+")
    ap.add_argument("--solution", type=Path)
    ap.add_argument("--observations", type=Path)
    ap.add_argument("--action-check", type=Path)
    ap.add_argument(
        "--factor-for",
        type=Path,
        help="Verify and save the finest current system for this existing switch.",
    )
    ap.add_argument(
        "--compact-field",
        type=Path,
        nargs="+",
        metavar="PACKET",
        help="Original matched switch followed by all compact-field work packets.",
    )
    ap.add_argument("--coordinates", type=Path)
    ap.add_argument("--difference-poloidal", type=Path)
    ap.add_argument("--difference-toroidal", type=Path, nargs="+")
    a = ap.parse_args()
    if a.action == "poloidal":
        poloidal_blocks(a.folder, a.output, a.inherited, a.patches, a.heights)
    elif a.action == "toroidal":
        pr = {}
        t, m = toroidal_blocks(a.heights, pr)
        write_packet(
            a.output,
            t,
            dict(
                **{
                    k: m[k]
                    for k in ("geometry_sha256", "order", "coarse_edges", "apex_edges", "rule")
                },
                component="toroidal",
                provenance=pr,
            ),
            source=__file__,
        )
    elif a.action == "compare-shell":
        compare_shell_work(a.folder, a.solution, a.observations, a.heights, a.output)
    elif a.action == "angular-switch":
        angular_switch(
            a.folder,
            a.solution,
            a.poloidal,
            a.toroidal,
            a.observations,
            a.action_check,
            a.output,
            compact_field=a.compact_field,
            factor_for=a.factor_for,
        )
    else:
        if not (a.coordinates and a.difference_poloidal and a.difference_toroidal):
            ap.error("The enlarged solve requires field work in current-difference coordinates.")
        solve(
            a.folder,
            a.output,
            a.poloidal,
            a.toroidal,
            a.coordinates,
            a.difference_poloidal,
            a.difference_toroidal,
        )
