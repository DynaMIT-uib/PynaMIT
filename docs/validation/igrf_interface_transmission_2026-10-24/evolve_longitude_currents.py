"""Evolve closed longitude FACs and both independent boundary fields.

Keep the parent magnetic and electric operators intact. Add the complete
physical current self and mutual energy, both boundary-normal traces and
both Hall directions. The additional harmonic partners evolve freely;
they are not chosen by a ribbon voltage or eliminated at each time.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evolve_harmonic_partners import forms
from experiments.igrf.boundary_work import harmonic_load_work_grid
from experiments.igrf.spectral_energy import potential_traces_from_normal
from kompe import SHBasis
from scipy.linalg import eigvalsh, solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step
from toroidal_switch_error_budget import closed_circuit_observation


def evolve(folder, rule, switch_report, out):
    """Re-equilibrate and evolve a prescribed upper-only step."""
    pr = {}

    def read(stem):
        return read_arrays(folder / (stem + "-20261119.npz"), pr)

    def select(stem, keys):
        path = folder / (stem + "-20261119.npz")
        return read_arrays(path, pr, keys=keys)

    base = "k48-m48-global80-local6"
    stem = (
        "dynamic-free-harmonic-partner-P128"
        if rule == base
        else "dynamic-free-harmonic-P128-toroidal-" + rule
    )
    old, om = read(stem)
    gh = om["geometry_sha256"]
    f0 = old["unit_drive"]
    h0 = old["mass"]
    n0 = len(f0)
    sw, sm = read_arrays(switch_report.with_suffix(".npz"), pr)
    assert sm["rule"] == rule and sm["geometry_sha256"] == gh
    p, pm = select(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["degrees", "orders", "normal", "source_normal"],
    )
    ell = p["degrees"]
    az = p["orders"]
    Y = SHBasis(128, 128, legendre_method="scipy")
    L = Y.n <= 24
    low = ell <= 24
    high = (ell > 24) & (ell <= 128)
    nlo = sum(low)
    j = np.r_[np.arange(88), 1336:1351]
    assert nlo == 624 and pm["geometry_sha256"] == gh
    Nnew = p["normal"]
    N = np.empty((2, len(ell), 103))
    for name, at, key in [
        ("direct-FAC-sheet-and-two-potential-normal-fields-L128", ell <= 128, "total_normal"),
        ("both-physical-boundary-normals-of-all-103-fields-through192", ell > 128, "total_normal"),
        (
            "low13-tube-Green-volume-with-source-resolved-panels-R36",
            ell <= 13,
            "physical_two_boundary_normal",
        ),
        (
            "curved-poloidal-volume-field-degrees14-to24-R36",
            (ell > 13) & (ell <= 24),
            "physical_two_boundary_normal",
        ),
    ]:
        a, m = select(name, ["degrees", "orders", key])
        take = (a["degrees"] >= min(ell[at])) & (a["degrees"] <= max(ell[at]))
        np.testing.assert_array_equal(az[at], a["orders"][take])
        assert m["geometry_sha256"] == gh
        N[:, at] = a[key][:, take]
    old_partner, _ = read("physical-normal-partner-potentials-25-128")
    e = ell[high]
    np.testing.assert_array_equal(az[high], old_partner["orders"])
    # Orthogonalize only the 16 new high-band normal patterns against
    # the existing harmonic partners, in physical magnetic energy.
    identity = np.broadcast_to(np.eye(2)[:, None, :], (2, len(e), 2))
    chi, U = potential_traces_from_normal(e, identity)
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
    metric = np.stack((weight[0, high, None] * chi, -weight[1, high, None] * U)).transpose(1, 0, 2)
    chol = np.linalg.cholesky(metric).transpose(0, 2, 1)
    orth0 = (chol @ old_partner["both_normals"].transpose(1, 0, 2)).reshape(2 * len(e), -1)
    vectors = (chol @ Nnew[:, high].transpose(1, 0, 2)).reshape(2 * len(e), 16)
    delta = vectors - orth0 @ (orth0.T @ vectors)
    orth, sv, _ = np.linalg.svd(delta, full_matrices=False)
    cutoff = np.linalg.norm(vectors, ord=2) * max(delta.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(sv > cutoff))
    orth = orth[:, :rank]
    normals = np.linalg.solve(chol, orth.reshape(len(e), 2, rank)).transpose(1, 0, 2)
    chi, upper = potential_traces_from_normal(e, normals)
    free = np.stack((chi, -upper))
    wf = (weight[:, high, None] * free).reshape(-1, rank)
    np.testing.assert_allclose(wf.T @ normals.reshape(-1, rank), np.eye(rank), atol=1e-11)
    np.testing.assert_allclose(
        wf.T @ old_partner["both_normals"].reshape(-1, orth0.shape[1]), 0, atol=3e-10
    )
    ns = n0 + 16 + rank
    lon = np.arange(n0, n0 + 16)
    hp = np.arange(n0 + 16, ns)
    oldhp = np.arange(1351, n0)
    H = np.zeros((ns, ns))
    H[:n0, :n0] = h0
    mass = sw["B192_remaining_mass"]
    coupling = sw["B192_normal_coupling"]
    H[np.ix_(lon, j)] = mass[103:, :103] + coupling @ N.reshape(-1, 103)
    H[np.ix_(lon, lon)] = mass[103:, 103:] + coupling @ Nnew.reshape(-1, 16)
    H[np.ix_(lon, np.arange(88, 1336))] = (weight[:, low, None] * Nnew[:, low]).reshape(-1, 16).T
    H[np.ix_(lon, oldhp)] = Nnew[:, high].reshape(-1, 16).T @ (
        weight[:, high, None] * old_partner["free_potentials"]
    ).reshape(-1, len(oldhp))
    H[:n0, lon] = H[lon, :n0].T
    H[np.ix_(hp, j)] = wf.T @ N[:, high].reshape(-1, 103)
    H[np.ix_(hp, lon)] = wf.T @ Nnew[:, high].reshape(-1, 16)
    H[np.ix_(hp, oldhp)] = wf.T @ old_partner["both_normals"].reshape(-1, len(oldhp))
    H[: n0 + 16, hp] = H[hp, : n0 + 16].T
    H[np.ix_(hp, hp)] = wf.T @ normals.reshape(-1, rank)
    # The original lower/upper work matrices were integrated separately.
    _, _, _, _, _, old_work, old_drive = forms(folder, 128, "partner", pr)
    selec = np.r_[np.arange(88), 88 + (np.arange(3)[:, None] * 7 + np.arange(5)).ravel()]
    work = {}
    drives = {}
    arcs = None
    for q, label in ((5, "coarse"), (9, "fine")):
        b, bm = read("longitude-closed-boundary-electric-work-" + label)
        assert bm["geometry_sha256"] == gh
        np.testing.assert_array_equal(b["orders"], Y.m)
        for side, name in enumerate(("lower", "upper")):
            a, am = read(f"free-harmonic-surface-work-moments-{name}-L128-q{q}")
            assert am["geometry_sha256"] == gh
            W = np.zeros_like(H)
            f = np.zeros(ns)
            W[:n0, :n0] = old_work[q, side]
            f[:n0] = old_drive[q, side]
            lowcols = 88 + side * nlo + np.arange(nlo)
            pot = free[side]
            op = old_partner["free_potentials"][side]
            W[np.ix_(hp, j)] = pot.T @ a["harmonic_test_current"][~L][:, selec]
            W[np.ix_(j, hp)] = a["current_test_harmonic_T"][~L][:, selec].T @ pot
            f[hp] = pot.T @ a["drive"][~L]
            if side == 0:
                W[np.ix_(lon, j)] = b["new_test_old"]
                W[np.ix_(j, lon)] = b["old_test_new"]
                W[np.ix_(lon, lon)] = b["new_test_new"]
                W[np.ix_(lon, lowcols)] = b["new_test_harmonic"][:, L]
                W[np.ix_(lowcols, lon)] = b["harmonic_test_new"][L]
                W[np.ix_(lon, oldhp)] = b["new_test_harmonic"][:, ~L] @ op
                W[np.ix_(oldhp, lon)] = op.T @ b["harmonic_test_new"][~L]
                W[np.ix_(lon, hp)] = b["new_test_harmonic"][:, ~L] @ pot
                W[np.ix_(hp, lon)] = pot.T @ b["harmonic_test_new"][~L]
            pts, T = harmonic_load_work_grid(128, a["tensor"], method="ducc")
            for s in np.array_split(np.arange(rank), max(1, (rank + 3) // 4)):
                coeff = np.zeros((len(Y.n), len(s)))
                coeff[~L] = pot[:, s]
                radius = (INNER, OUTER)[side]
                K = (
                    source_synthesis(
                        pts, Y, np.stack((0 * coeff, coeff)), vector=True, method="ducc"
                    )
                    / radius
                )
                right = source_pairings(pts, Y, T @ K, vector=True, method="ducc")[1] / radius
                left = (
                    right
                    if side == 1
                    else source_pairings(pts, Y, T.swapaxes(1, 2) @ K, vector=True, method="ducc")[
                        1
                    ]
                    / radius
                )
                W[np.ix_(lowcols, hp[s])] = right[L]
                W[np.ix_(hp[s], lowcols)] = left[L].T
                W[np.ix_(oldhp, hp[s])] = op.T @ right[~L]
                W[np.ix_(hp[s], oldhp)] = left[~L].T @ op
                W[np.ix_(hp, hp[s])] = pot.T @ right[~L]
            work[q, side] = W
            drives[q, side] = f
        if q == 9:
            arcs = b
    W = work[9, 0] + work[9, 1]
    f = drives[9, 0] + drives[9, 1]
    np.testing.assert_allclose(W[:n0, :n0], old["work"], atol=2e-14)
    np.testing.assert_allclose(f[:n0], f0, atol=1e-16)
    bank, mb = read("all-103-physical-toroidal-current-fields-" + rule)
    F0, E0, _, ids, unit = closed_circuit_observation(read, bank, mb, om)
    F = np.zeros((len(ids), ns))
    E = F.copy()
    F[:, :n0] = F0
    E[:, :n0] = E0
    solid, _ = select(
        "closed-circuit-field-energy-and-independent-flux-L192", ["scalar_weights", "orders"]
    )
    np.testing.assert_array_equal(solid["orders"], az)
    solidF = np.take(solid["scalar_weights"][1], ids, axis=-1).transpose(2, 0, 1)
    normalF = normal_flux_moments(ell, solidF)
    F[:, lon] = unit * (
        sw["B192_compact_zero_normal_flux"][:, 103:]
        + normalF.reshape(len(ids), -1) @ Nnew.reshape(-1, 16)
    )
    F[:, hp] = unit * np.einsum(
        "ibh,bhk->ik", solidF[:, :, high], free * np.array([1, -1])[:, None, None]
    )
    ev, evm = read("physical-voltages-on-retained-and-held-out-250km-currents")
    assert evm["circuit_indices"] == ids
    E[:, lon] = unit * arcs["compact_voltage"][ids]
    E[:, hp] = 1e3 * ev["q48_potential"][:, ~L] @ free[0]
    # At switch-on only, compare to independent surface-normal rates.
    ref, _ = select(
        "matched-128-160-192-all-potential-and-current-switch-on", ["analytic_normal_rate"]
    )
    allj = np.r_[j, lon]
    nall = np.concatenate((N[:, ell <= 128], Nnew[:, ell <= 128]), axis=-1)
    HH, C = split_normal_mass(ell[ell <= 128], H[np.ix_(allj, allj)], nall)
    rhs = -0.2 * f[allj] - C @ ref["analytic_normal_rate"][:, ell <= 128].reshape(-1)
    keep = np.setdiff1d(np.arange(len(allj)), [33, 34, 35])
    SS = HH[np.ix_(keep, keep)]
    sc = np.sqrt(SS.diagonal())
    vtest = np.zeros(len(allj))
    scaled = SS / np.outer(sc, sc)
    vtest[keep] = solve(scaled, rhs[keep] / sc, assume_a="gen") / sc
    symmetric_rate = solve(scaled, rhs[keep] / sc, assume_a="pos") / sc
    extra = ref["analytic_normal_rate"][:, ell <= 128] - nall @ vtest
    independent_switch = F[:, allj] @ vtest + unit * normalF[:, :, ell <= 128].reshape(
        len(ids), -1
    ) @ extra.reshape(-1)
    embedded = np.zeros(ns)
    embedded[allj] = vtest
    pc, pu = potential_traces_from_normal(ell[low], extra[:, L, None])
    embedded[88:1336] = np.stack((pc, -pu)).ravel()
    high_normals = (chol @ extra[:, ~L].T[..., None]).ravel()
    embedded[oldhp] = orth0.T @ high_normals
    embedded[hp] = orth.T @ high_normals
    potential_replay = F @ embedded - independent_switch
    save = dict(
        mass=H,
        work=W,
        unit_drive=f,
        times=old["times"],
        high_normal=normals,
        high_free=free,
        current_ids=allj,
        longitude_ids=lon,
        partner_ids=hp,
        compact_flux_mWb=F,
        compact_voltage_mV=E,
    )
    for (q, side), val in work.items():
        k = f"q{q}_{('lower', 'upper')[side]}_"
        save[k + "work"] = val
        save[k + "drive"] = drives[q, side]
    rows = []
    g = om["drive_scale"]
    t = old["times"]
    dt = np.diff(t)
    duration = np.r_[np.ones(len(t)), dt]
    for name, extra in [
        ("parent", []),
        ("partners", hp),
        ("currents", lon),
        ("both", np.r_[lon, hp]),
    ]:
        ix = np.r_[old["m15_retained"], np.asarray(extra, dtype=int)]
        S = H[np.ix_(ix, ix)]
        ws = W[np.ix_(ix, ix)]
        sc = np.sqrt(S.diagonal())
        diag = np.sqrt(ws.diagonal())
        mine = eigvalsh(S / np.outer(sc, sc), subset_by_index=[0, 0])[0]
        passive = eigvalsh((ws + ws.T) / (2 * np.outer(diag, diag)), subset_by_index=[0, 0])[0]
        if min(mine, passive) <= 0:
            raise ArithmeticError((name, mine, passive))
        x, v, avg, pre = equilibrated_load_step(S, ws, f[ix], t, drive_scale=g)
        vel = np.column_stack((v, np.diff(x, axis=1))) - pre[:, None] * duration
        changed = np.column_stack((x, avg * dt)) - x[:, :1] * duration
        observed = F[:, ix] @ vel + E[:, ix] @ changed
        step = F[:, ix] @ pre + E[:, ix] @ x[:, 0]
        row = dict(
            case=name,
            positive_scaled_mass=float(mine),
            positive_passive_work=float(passive),
            prestep_over_switch_magnetic_norm=float(
                np.sqrt((pre @ S @ pre) / (vel[:, 0] @ S @ vel[:, 0]))
            ),
            steady_eight_mV=step.tolist(),
            eight_signed_mV_then_mWb=observed.tolist(),
            withheld_rms_mV_then_mWb=np.sqrt(np.mean(observed[5:] ** 2, axis=0)).tolist(),
            retained_rms_mV_then_mWb=np.sqrt(np.mean(observed[:5] ** 2, axis=0)).tolist(),
        )
        if name == "parent":
            np.testing.assert_allclose(x, old["m15_state"][ix], atol=4e-12, rtol=1e-9)
        if name == "both":
            row["independent_normal_switch_eight_max_mV"] = float(
                max(abs(independent_switch - observed[:, 0]))
            )
            # Resolve the equation defect into its physical trial rows.
            # The ODE evolves the full measured mass (including its
            # quadrature asymmetry); do not replace it by one triangle.
            scaled = S / np.outer(sc, sc)
            direct = solve(scaled, -(g - 1) * f[ix] / sc, assume_a="gen") / sc
            z = solve(scaled.T, F[:, ix].T / sc[:, None], assume_a="gen") / sc[:, None]
            error = S @ embedded[ix] + (g - 1) * f[ix]
            groups = {
                "original current": j,
                "longitude current": lon,
                "lower harmonic": np.arange(88, 712),
                "upper harmonic": np.arange(712, 1336),
                "original high partner": oldhp,
                "added high partner": hp,
            }
            parts = {}
            for label, group in groups.items():
                at = np.isin(ix, group)
                parts[label] = z[at].T @ error[at]
            summed = sum(parts.values())
            row["normal_switch_equation_controls_mV"] = dict(
                analytic_surface_minus_ODE=(independent_switch - observed[:, 0]).tolist(),
                harmonic_embedding_minus_direct=potential_replay.tolist(),
                direct_mass_solve_minus_ODE=(F[:, ix] @ direct - observed[:, 0]).tolist(),
                embedded_equation_defect_by_trial={k: a.tolist() for k, a in parts.items()},
                physical_minus_adjoint=((F @ embedded - F[:, ix] @ direct) - summed).tolist(),
                one_triangle_normal_solve_rate_relative=float(
                    np.linalg.norm(symmetric_rate - vtest[keep]) / np.linalg.norm(vtest[keep])
                ),
            )
            row["meets_0p00006_mV_independent_switch_control"] = bool(
                np.allclose(independent_switch, observed[:, 0], atol=6e-5, rtol=5e-7)
            )
        for key, val in dict(retained=ix, state=x, rate=v, mean=avg, pre_rate=pre).items():
            save[name + "_" + key] = val
        rows.append(row)
    with out.with_suffix(".npz").open("xb") as fp:
        np.savez_compressed(fp, **save)
    with out.with_suffix(".npz").open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    with out.open("x") as fp:
        json.dump(
            dict(
                scope=__doc__,
                sha256=digest,
                geometry_sha256=gh,
                units=om["units"],
                original_history_sha256=om["sha256"],
                switch_source_sha256=sm["sha256"],
                rule=rule,
                drive_scale=g,
                times_s=t.tolist(),
                harmonic_partner_rank=rank,
                harmonic_rank_threshold=float(cutoff),
                minimum_singular_added=float(sv[rank - 1]),
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
    print([(r["case"], r["withheld_rms_mV_then_mWb"][:4]) for r in rows], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rule")
    p.add_argument("switch", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    evolve(a.folder, a.rule, a.switch, a.out)
