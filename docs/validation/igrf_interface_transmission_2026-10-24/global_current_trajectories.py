"""Re-solve nested closed-line FACs under both physical boundary loads.

The meridional refinement adds 13 return currents to the original 144;
the longitude refinement retains all 157 and adds periodic returns.
Their free magnetic potentials are varied independently of the currents.
The separating sheets remain in every solve. The five finite observing
circuits never enter the equations.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from extend_longitude_potentials import write_packet
from global_current_refinement import extension_modes
from local_current_convergence import restrict_form
from longitude_current_switch import checkpoint_sum
from longitude_trajectory_fields import (
    baseline_current_normals,
    current_extensions,
    observed_history,
)
from scipy.linalg import block_diag, solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def compare(folder, tag, source, output, shell_cache=None, *, longitude_order=None):
    """Solve both boundary laws and measure circuit circulation."""
    pr = {}
    if longitude_order is None:
        prefix, parent = "global-meridional-3x3", "local-8x32"
        _, modes = extension_modes()
        cases = [
            ("apex", (modes[:, 0] == 3) & (abs(modes[:, 1]) != 3), True),
            ("longitude", (modes[:, 0] != 3) & (abs(modes[:, 1]) == 3), True),
        ]
    else:
        prefix, parent = f"periodic-FAC-m9-{longitude_order}", "global-meridional-3x3"
        k = np.arange(9, longitude_order + 1)
        modes = np.column_stack((k, -k)).ravel()
        cases = [
            (f"through_{last}", abs(modes) <= last, True)
            for last in (10, 12)
            if last < longitude_order
        ]
    parent_file = f"{parent}-coupled-{tag}-{source}-20261119.npz"
    s, tr = observed_history(folder, folder / parent_file, pr)
    gh = tr["geometry_sha256"]

    def read(stem, keys=None):
        data, meta = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert meta["geometry_sha256"] == gh
        return data

    pol = read(prefix + "-poloidal-work-" + source)
    ext = read(prefix + "-free-normal-partners-" + source)
    w = read(
        "five-closed-circuits-field-weights-r36-q40",
        ["normal_flux", "electric_current", "electric_potential", "orders"],
    )
    old_phi = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    ell, az = pol["degrees"], pol["orders"]
    low = ell <= 24
    mid = (ell > 24) & (ell <= 128)
    high = ell > 128
    nb = sum(low)
    np.testing.assert_array_equal(az[mid], old_phi["orders"])
    np.testing.assert_array_equal(az[high], s["tail_orders"])
    np.testing.assert_array_equal(az, w["orders"])
    groups = list(current_extensions(s))
    ids = np.concatenate((s["current_ids"], *(idx for idx, *_ in groups)))
    keep = s["both_retained"]
    ns = len(s["unit_drive"])
    N = pol["normal"]
    nr = ext["H_self"].shape[0]
    n = len(modes)
    assert len(ids) == (144 if longitude_order is None else 157) and N.shape[-1] == n and nr == n
    blocks = [
        (
            mid,
            np.r_[1351 : s["longitude_ids"][0], s["partner_ids"]],
            np.concatenate((old_phi["free_potentials"], s["high_free"]), axis=-1),
            ext["mid_free"],
        ),
        (high, s["tail_ids"], s["tail_free"], ext["tail_free"]),
    ]
    volts = np.zeros((5, ns + n + nr))
    if longitude_order is None:
        volts[:, ids] = w["electric_current"]
        volts[:, 88 : 88 + nb] = w["electric_potential"][:, low]
    else:
        volts[:, :ns] = s["voltage"]
    for at, ix, old, new in blocks:
        if longitude_order is None:
            volts[:, ix] += w["electric_potential"][:, at] @ old[0]
        volts[:, ns + n :] += w["electric_potential"][:, at] @ new[0]
    save = dict(
        modes=modes,
        times=s["times"],
        parent_retained=keep,
        added_current_ids=ns + np.arange(n),
        added_partner_ids=ns + n + np.arange(nr),
        old_current_ids=ids,
    )
    for q in (5, 9):
        el = read(f"{prefix}-lower-electric-work-q{q}")
        np.testing.assert_array_equal(el["orders"], az)
        for side, sphere in enumerate(("lower", "upper")):
            k = f"q{q}_{sphere}_"
            A = np.zeros((ns, n))
            B = A.T.copy()
            jj = np.zeros((n, n))
            jp = np.zeros((n, nr))
            pj = np.zeros((nr, n))
            if side == 0:
                A[ids], B[:, ids], jj = el["old_test_new"], el["new_test_old"], el["new_test_new"]
                hj, jh = el["harmonic_test_new"], el["new_test_harmonic"]
                A[88 : 88 + nb], B[:, 88 : 88 + nb] = hj[low], jh[:, low]
                for at, ix, old, new in blocks:
                    A[ix] += old[0].T @ hj[at]
                    B[:, ix] += jh[:, at] @ old[0]
                    jp += jh[:, at] @ new[0]
                    pj += new[0].T @ hj[at]
            save[k + "work"] = np.block(
                [
                    [s[k + "work"], A, ext[k + "right"]],
                    [B, jj, jp],
                    [ext[k + "left"], pj, ext[k + "self"]],
                ]
            )
            save[k + "drive"] = np.r_[s[k + "drive"], np.zeros(n), ext[k + "drive"]]
    volts[:, ns : ns + n] = el["compact_voltage"][-5:]
    W = save["q9_lower_work"] + save["q9_upper_work"]
    drive = save["q9_lower_drive"] + save["q9_upper_drive"]
    unit = 1e3 * tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    H = flux = None
    diagnostics = {}
    if shell_cache is not None:
        cfg, tor, diagnostics, hashes = checkpoint_sum(shell_cache)
        assert cfg["geometry_sha256"] == gh and tag == f"k{cfg['rule'][0]}-m{cfg['rule'][1]}"
        if longitude_order is None:
            assert cfg["global_meridional"]
        else:
            assert cfg["longitude_order"] == longitude_order
        pr.update(hashes)
        old_N = baseline_current_normals(read, ell, az)
        old_N = np.concatenate(
            (
                old_N,
                *(
                    read(f"{p}-{polname}-{source}", ["normal"])["normal"]
                    for _, p, polname, _ in groups
                ),
            ),
            axis=-1,
        )
        _, C = split_normal_mass(ell, np.zeros((n, n)), N)
        A = np.zeros((ns, n))
        A[ids] = (
            tor["mutual"] + pol["zero_normal_mutual"].sum(0) + C @ old_N.reshape(-1, len(ids))
        ).T
        jj = tor["self_work"] + pol["zero_normal_self"].sum(0) + C @ N.reshape(-1, n)
        weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
        wn = weight[:, :, None] * N
        A[88 : 88 + 2 * nb] = wn[:, low].reshape(-1, n)
        jp = np.zeros((n, nr))
        for at, ix, old, new in blocks:
            v = wn[:, at].reshape(-1, n)
            A[ix] += old.reshape(-1, len(ix)).T @ v
            jp += v.T @ new.reshape(-1, nr)
        H = np.block(
            [
                [s["mass"], A, ext["H_cross"]],
                [A.T, jj, jp],
                [ext["H_cross"].T, jp.T, ext["H_self"]],
            ]
        )
        # Independent physical flux, not current rows of H.
        new_p = read(prefix + "-finite-poloidal-flux-" + source, ["zero_normal_flux_by_degree"])
        flux = np.zeros_like(volts)
        if longitude_order is None:
            common = read(
                "five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640",
                ["native_correction"],
            )
            old_p = read(
                "five-closed-circuits-zero-normal-poloidal-r36-q40", ["zero_normal_flux_by_degree"]
            )
            old_t = read(
                "native-toroidal-twelve-thin-five-finite-on-saved-histories", ["k48-m48_flux"]
            )
            fixed = read("local-8x32-poloidal-energy-and-ribbon-flux-L192-fine", ["source_normal"])
            check_N = np.concatenate((old_N[:, :, :119], fixed["source_normal"]), axis=-1)
            flux[:, ids] = (
                old_p["zero_normal_flux_by_degree"].sum(1)
                + old_t["k48-m48_flux"][12:]
                + w["normal_flux"].reshape(5, -1) @ check_N.reshape(-1, len(ids))
            )
            flux[:, ids[:103]] += common["native_correction"]
        else:
            flux[:, :ns] = s["flux"]
        flux[:, ns : ns + n] = (
            tor["perimeter"][-5:]
            + new_p["zero_normal_flux_by_degree"].sum(1)
            + w["normal_flux"].reshape(5, -1) @ pol["source_normal"].reshape(-1, n)
        )
        one = np.ones((len(ell), 1))
        chi = np.zeros((2, 5, len(ell)))
        for ir, r in enumerate((INNER, OUTER)):
            for j, (lo, up) in enumerate(((one, 0 * one), (0 * one, -one))):
                chi[j] += w["normal_flux"][:, ir] * potential_modes(ell, r, lo, up)[0, :, 0]
        if longitude_order is None:
            flux[:, 88 : 88 + 2 * nb] = chi[:, :, low].transpose(1, 0, 2).reshape(5, -1)
        for at, ix, old, new in blocks:
            ff = chi[:, :, at].transpose(1, 0, 2).reshape(5, -1)
            if longitude_order is None:
                flux[:, ix] += ff @ old.reshape(-1, len(ix))
            flux[:, ns + n :] += ff @ new.reshape(-1, nr)
        save.update(mass=H, work=W, unit_drive=drive, flux=flux, voltage=volts)
    dt = np.diff(s["times"])
    rows = []
    for label, select, paired in [
        ("original", np.zeros(n, bool), False),
        *cases,
        ("all_currents", np.ones(n, bool), False),
        ("all_paired", np.ones(n, bool), True),
    ]:
        J = np.eye(n)[:, select]
        U = (
            np.linalg.qr(ext["input_normal_coordinates"][:, select], mode="reduced")[0]
            if paired
            else np.empty((nr, 0))
        )
        if paired:
            Q = ext["input_normal_coordinates"][:, select]
            np.testing.assert_allclose(U @ (U.T @ Q), Q, atol=1e-11)
        T = block_diag(J, U)
        work = restrict_form(W, ns, keep, T)
        d = np.r_[drive[keep], T.T @ drive[ns:]]
        E = np.column_stack((volts[:, keep], volts[:, ns:] @ T))
        if H is None:
            scale = np.sqrt(np.diag(work))
            x = (solve(work / np.outer(scale, scale), -d / scale) / scale)[:, None]
        else:
            mass = restrict_form(H, ns, keep, T)
            x, v, avg, pre = equilibrated_load_step(
                mass, work, d, s["times"], drive_scale=tr["drive_scale"]
            )
        save[label + "_state"], save[label + "_transform"] = x, T
        row = dict(
            case=label,
            added_currents=J.shape[1],
            added_potentials=U.shape[1],
            steady_voltages_mV=(unit * E @ x[:, 0]).tolist(),
        )
        if H is not None:
            F = np.column_stack((flux[:, keep], flux[:, ns:] @ T))
            X = np.column_stack((x[:, 0], x - x[:, :1], (avg - x[:, :1]) * dt))
            V = np.column_stack((pre, v - pre[:, None], np.diff(x) - pre[:, None] * dt))
            signed = unit * (E @ X + F @ V)
            save.update(
                {
                    label + "_rate": v,
                    label + "_mean": avg,
                    label + "_pre_rate": pre,
                    label + "_finite": signed,
                }
            )
            row["half_second_mV"] = signed[:, 2].tolist()
        rows.append(row)
        print(label, row.get("half_second_mV", row["steady_voltages_mV"]), flush=True)
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            parent=tr["sha256"],
            parent_file=parent_file,
            field_prefix=prefix,
            longitude_order=longitude_order,
            tag=tag,
            source=source,
            units=tr["units"],
            drive_scale=tr["drive_scale"],
            steady_only=H is None,
            rows=rows,
            shell_controls=diagnostics,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "tag", "source", "output"):
        p.add_argument(name, type=Path if name in ("folder", "output") else str)
    p.add_argument("--shells", type=Path)
    p.add_argument("--longitude-order", type=int)
    a = p.parse_args()
    compare(a.folder, a.tag, a.source, a.output, a.shells, longitude_order=a.longitude_order)
