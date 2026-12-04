"""Re-equilibrate and evolve nested closed IGRF current spaces.

Keep the five original compact fields, all separating sheets, both
physical loads and all original potential coordinates. Refine a grid of
additional longitude returns defined without any circuit voltage. The
normal harmonic partners are independent unknowns, not a prescribed or
steady-eliminated magnetic field. All cases observe the same circuits.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from longitude_current_switch import checkpoint_sum
from longitude_trajectory_fields import baseline_current_normals
from scipy.linalg import block_diag, solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def dyadic_transfer(coarse, fine):
    """Express each coarse cardinal cubic in the finer grid."""
    if coarse > fine or coarse < 4:
        raise ValueError("A coarser grid must contain complete cubic supports.")
    basis = np.eye(coarse - 3)
    while coarse < fine:
        step = np.zeros((2 * coarse - 3, coarse - 3))
        for j in range(coarse - 3):
            step[2 * j : 2 * j + 5, j] = np.array([1, 4, 6, 4, 1]) / 8
        basis = step @ basis
        coarse *= 2
    if coarse != fine:
        raise ValueError("The current grids must be nested dyadically.")
    return basis


def restrict_form(matrix, parent, retained, added):
    """Restrict both arguments, retaining the full Hall orientation."""
    return np.block(
        [
            [matrix[np.ix_(retained, retained)], matrix[retained, parent:] @ added],
            [added.T @ matrix[parent:, retained], added.T @ matrix[parent:, parent:] @ added],
        ]
    )


def record_native_work(cache, output):
    """Save flux and Cartesian gradient work from the shell fields."""
    cfg, forms, checks, hashes = checkpoint_sum(cache)
    write_packet(
        output,
        forms,
        dict(
            scope="Physical shell Poisson flux and independent Cartesian gradient work.",
            geometry_sha256=cfg["geometry_sha256"],
            local_grid=cfg["local_grid"],
            rule=cfg["rule"],
            checks=checks,
            provenance=hashes,
            source_directory=str(cache),
        ),
        source=__file__,
    )


def comparison(folder, tag, source_rule, output, *, shells=None):
    """Compare genuine coupled solutions at fixed physical locations."""
    pr = {}
    s, meta = read_arrays(
        folder / f"equilibrated-longitude-current-step-P192-{tag}-20261119.npz", pr
    )
    gh = meta["geometry_sha256"]

    def read(stem, keys=None):
        v, report = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert report["geometry_sha256"] == gh
        return v

    pol = read("local-8x32-poloidal-energy-and-ribbon-flux-L192-" + source_rule)
    ext = read("local-8x32-free-normal-partners-L192-" + source_rule)
    ell, az = pol["degrees"], pol["orders"]
    low = ell <= 24
    mid = (ell > 24) & (ell <= 128)
    tail = ell > 128
    ids, retained = s["current_ids"], s["both_retained"]
    ns = len(s["unit_drive"])
    n = pol["normal"].shape[-1]
    assert n == 25 and len(ids) == 119
    nb = sum(low)
    nr = len(ext["H_self"])
    Q = ext["input_normal_coordinates"]
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
    orig = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    np.testing.assert_array_equal(az[mid], orig["orders"])
    np.testing.assert_array_equal(az[tail], s["tail_orders"])
    blocks = [
        (
            mid,
            np.r_[1351 : s["longitude_ids"][0], s["partner_ids"]],
            np.concatenate((orig["free_potentials"], s["high_free"]), axis=-1),
            ext["mid_free"],
        ),
        (tail, s["tail_ids"], s["tail_free"], ext["tail_free"]),
    ]
    # Old and new Hall pairings need both orders. A closed return has
    # only a lower surface current; its harmonic partner has both.
    work, drives = {}, {}
    compact = [0, 1, 2, 3, 4, 5, 6, 9]
    if len(s["compact_voltage_mV"]) != len(compact):
        raise ValueError("The eight physical validation circuits have changed.")
    unit = 1e3 * meta["units"]["magnetic_scale_T"] * meta["units"]["reference_radius_m"] ** 2
    for q in (5, 9):
        el = read(f"local-8x32-lower-electric-work-L192-q{q}")
        np.testing.assert_array_equal(el["orders"], az)
        for side, name in enumerate(("lower", "upper")):
            k = f"q{q}_{name}_"
            parent_test = np.zeros((ns, n))
            local_test = np.zeros((n, ns))
            nw = np.zeros((n, n))
            jp = np.zeros((n, nr))
            pj = np.zeros((nr, n))
            if not side:
                parent_test[ids], local_test[:, ids], nw = (
                    el["old_test_new"],
                    el["new_test_old"],
                    el["new_test_new"],
                )
                gt = el["harmonic_test_new"]
                tg = el["new_test_harmonic"]
                parent_test[88 : 88 + nb] = gt[low]
                local_test[:, 88 : 88 + nb] = tg[:, low]
                for at, ix, old, new in blocks:
                    parent_test[ix] += old[side].T @ gt[at]
                    local_test[:, ix] += tg[:, at] @ old[side]
                    jp += tg[:, at] @ new[side]
                    pj += new[side].T @ gt[at]
            work[q, side] = np.block(
                [
                    [s[k + "work"], parent_test, ext[k + "right"]],
                    [local_test, nw, jp],
                    [ext[k + "left"], pj, ext[k + "self"]],
                ]
            )
            drives[q, side] = np.r_[s[k + "drive"], np.zeros(n), ext[k + "drive"]]
    E = np.column_stack(
        (s["compact_voltage_mV"], unit * el["compact_voltage"][compact], ext["tail_voltage_mV"])
    )
    W = work[9, 0] + work[9, 1]
    f = drives[9, 0] + drives[9, 1]
    save = dict(
        degrees=ell,
        orders=az,
        local_normal=pol["source_normal"],
        compact_voltage_mV=E,
        times=s["times"],
        current_ids=ids,
        parent_retained=retained,
        input_normal_coordinates=Q,
        local_current_ids=ns + np.arange(n),
        local_partner_ids=ns + n + np.arange(nr),
    )
    checks = {}
    if shells is not None:
        cfg, tor, checks, hashes = checkpoint_sum(shells)
        assert cfg["geometry_sha256"] == gh and cfg["local_grid"] == [8, 32]
        assert tag == f"k{cfg['rule'][0]}-m{cfg['rule'][1]}"
        pr.update(hashes)
        Nold = baseline_current_normals(read, ell, az)
        N = pol["normal"]
        # Split off the unique solid field of the two normal traces.
        # Its cross energy is Green's boundary work. The remainder
        # contains the full toroidal and zero-normal poloidal fields.
        _, C = split_normal_mass(ell, np.zeros((n, n)), N)
        r = np.zeros((ns, n))
        r[ids] = (
            tor["mutual"] + pol["zero_normal_mutual"].sum(0) + C @ Nold.reshape(-1, len(ids))
        ).T
        self_work = tor["self_work"] + pol["zero_normal_self"].sum(0) + C @ N.reshape(-1, n)
        r[88 : 88 + 2 * nb] = (weight[:, low, None] * N[:, low]).reshape(-1, n)
        jp = np.zeros((n, nr))
        for at, ix, old, new in blocks:
            normal_work = (weight[:, at, None] * N[:, at]).reshape(-1, n)
            r[ix] = old.reshape(-1, len(ix)).T @ normal_work
            jp += normal_work.T @ new.reshape(-1, nr)
        H = np.block(
            [
                [s["mass"], r, ext["H_cross"]],
                [r.T, self_work, jp],
                [ext["H_cross"].T, jp.T, ext["H_self"]],
            ]
        )
        solid = read(
            "closed-circuit-field-energy-and-independent-flux-L192", ["scalar_weights", "orders"]
        )
        np.testing.assert_array_equal(solid["orders"], az)
        fv = normal_flux_moments(
            ell, np.take(solid["scalar_weights"][1], compact, axis=-1).transpose(2, 0, 1)
        )
        new_flux = tor["perimeter"][compact] + pol["compact_poloidal_flux"].sum(0)[compact]
        new_flux += fv.reshape(len(compact), -1) @ N.reshape(-1, n)
        F = np.column_stack((s["compact_flux_mWb"], unit * new_flux, ext["tail_flux_mWb"]))
        save.update(compact_flux_mWb=F, mass=H, work=W, unit_drive=f)
        for q in (5, 9):
            for side, name in enumerate(("lower", "upper")):
                k = f"q{q}_{name}_"
                save[k + "work"], save[k + "drive"] = work[q, side], drives[q, side]

    t = s["times"]
    dt = np.diff(t)
    duration = np.r_[np.ones(len(t)), dt]
    rows = []
    for nu, nv, partners in [
        (0, 0, False),
        (4, 16, True),
        (4, 32, True),
        (8, 16, True),
        (8, 32, False),
        (8, 32, True),
    ]:
        if nu:
            grid = np.kron(dyadic_transfer(nu, 8), dyadic_transfer(nv // 4, 8))
        else:
            grid = np.empty((n, 0))
        P = np.empty((nr, 0))
        if partners:
            u, sv, _ = np.linalg.svd(Q @ grid, full_matrices=False)
            P = u[:, sv > max(Q.shape) * np.finfo(float).eps * sv[0]]
            np.testing.assert_allclose(P @ (P.T @ Q @ grid), Q @ grid, rtol=2e-10, atol=1e-11)
        T = block_diag(grid, P)
        tag_case = f"u{nu}_v{nv}_" + ("paired" if partners else "original_potentials")
        wr = restrict_form(W, ns, retained, T)
        fr = np.r_[f[retained], T.T @ f[ns:]]
        er = np.column_stack((E[:, retained], E[:, ns:] @ T))
        if shells is None:
            scale = np.sqrt(wr.diagonal())
            x = solve(wr / np.outer(scale, scale), -fr / scale) / scale
            x = x[:, None]
        else:
            h = restrict_form(H, ns, retained, T)
            x, v, mean, pre = equilibrated_load_step(h, wr, fr, t, drive_scale=meta["drive_scale"])
        scaled = np.sqrt(wr.diagonal())
        residual = np.linalg.norm((wr @ x[:, 0] + fr) / scaled) / np.linalg.norm(fr / scaled)
        row = dict(
            case=tag_case,
            grid=[nu, nv],
            added_currents=grid.shape[1],
            added_potentials=P.shape[1],
            steady_eight_mV=(er @ x[:, 0]).tolist(),
            relative_steady_work=float(residual),
        )
        row["steady_withheld_RMS_mV"] = float(np.sqrt(np.mean((er[5:] @ x[:, 0]) ** 2)))
        save[tag_case + "_transform"] = T
        save[tag_case + "_state"] = x
        if shells is not None:
            flux = np.column_stack((F[:, retained], F[:, ns:] @ T))
            slope = np.column_stack((v, np.diff(x, axis=1))) - pre[:, None] * duration
            changes = np.column_stack((x, mean * dt)) - x[:, :1] * duration
            total = flux @ slope + er @ changes
            save.update(
                {tag_case + "_rate": v, tag_case + "_mean": mean, tag_case + "_pre_rate": pre}
            )
            row.update(
                withheld_RMS_mV_then_mWb=np.sqrt(np.mean(total[5:] ** 2, axis=0)).tolist(),
                retained_RMS_mV_then_mWb=np.sqrt(np.mean(total[:5] ** 2, axis=0)).tolist(),
                eight_mV_then_mWb=total.tolist(),
            )
            if not nu:
                other = meta["rows"][0]["withheld_rms_mV_then_mWb"]
                np.testing.assert_allclose(
                    row["withheld_RMS_mV_then_mWb"], other, rtol=1e-7, atol=4e-7
                )
        rows.append(row)
        print(
            tag_case,
            row.get("withheld_RMS_mV_then_mWb", row["steady_withheld_RMS_mV"]),
            flush=True,
        )
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            parent_history_sha256=meta["sha256"],
            parent_size=ns,
            grid=[8, 32],
            rule=meta["rule"],
            source_rule=source_rule,
            units=meta["units"],
            drive_scale=meta["drive_scale"],
            shell_checks=checks,
            times_s=t.tolist(),
            steady_only=shells is None,
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("field_rule", choices=("k48-m48", "k64-m80"))
    parser.add_argument("source_rule", choices=("coarse", "fine"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--shells", type=Path)
    a = parser.parse_args()
    comparison(a.case, a.field_rule, a.source_rule, a.output, shells=a.shells)
