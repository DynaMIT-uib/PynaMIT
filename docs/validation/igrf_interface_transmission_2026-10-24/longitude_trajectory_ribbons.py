"""Observe full Faraday ribbons on the saved closed-current histories.

Magnetic flux comes from the traced field-line legs and both endpoint
arcs. The electric voltage is measured on the boundary using the load
law, not obtained from the simulated derivative. Both quantities are
reported signed, before subtraction, and for the response to the step.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from longitude_trajectory_fields import current_extensions, observed_history
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def observe(folder, history, dest):
    """Test Faraday on fixed curved ribbons."""
    pr = {}
    s, tr = observed_history(folder, history, pr)
    gh = tr["geometry_sha256"]

    def read(n, keys=None, day=19):
        a, m = read_arrays(folder / (n + f"-202611{day}.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    old, om = read("twelve-physical-circuits-with-finite-and-native-sheet-observers")
    tail, tm = read(
        "complete-measured-poloidal-work-and-fixed-circuit-flux-through192",
        ["full_poloidal_flux", "explicit_sheet_flux"],
    )
    low, lm = read("free-boundaries-and-closed-currents-L024-q9", ["wide_flux"])
    mer, _ = read("meridional-coupled-history-B64-D24-q8", ["circuit_electric"])
    ev, _ = read("independent-harmonic-electric-ribbons-L128")
    scalar, hm = read(
        "coupled-solid-potential-ribbon-moments-L256",
        ["rule_96", "rule_192", "degrees", "orders"],
        18,
    )
    wide, _ = read(
        "closed-circuit-field-energy-and-independent-flux-L192",
        ["scalar_weights", "degrees", "orders"],
    )
    partner, _ = read(
        "physical-normal-partner-potentials-25-128", ["degrees", "orders", "free_potentials"]
    )
    pol, _ = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["source_normal", "degrees", "orders"],
    )
    oldswitch, _ = read(
        "full-mass-closed-longitude-switch-k48-m48", ["B192_compact_zero_normal_flux"]
    )
    paths = om["paths"]
    assert tm["paths"] == hm["paths"] == paths
    hold = lm["heldout_250km"]
    assert hold == [5, 6, 9]
    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    mix = s["current_ids"][:103]
    lon = s["longitude_ids"]
    hp = s["partner_ids"]
    nh = 1351
    free_old = np.arange(nh, lon[0])
    n = len(s["unit_drive"])
    t = s["times"]
    dt = np.diff(t)
    duration = np.r_[np.ones(len(t)), dt]
    gamma = tr["drive_scale"]
    wideF = wide["scalar_weights"][1][:, :, hold].transpose(2, 0, 1)
    normF = normal_flux_moments(pol["degrees"], wideF)
    assert np.array_equal(wide["orders"], pol["orders"])
    if "tail_ids" in s:
        traces, obs = read(
            "longitude-L192-harmonic-voltages-and-patch-currents",
            ["degrees", "orders", "q0_voltage", "q1_voltage"],
        )
        assert obs["paths"] == paths and obs["wide_indices"][-3:] == hold
    wide_new = unit * (
        oldswitch["B192_compact_zero_normal_flux"][[5, 6, 7], 103:]
        + normF.reshape(3, -1) @ pol["source_normal"].reshape(-1, 16)
    )
    cols = np.array([p[0] for p in paths])
    groups = {
        "twelve": np.arange(12),
        "closed": np.flatnonzero(cols == "closed"),
        "cap": np.flatnonzero(cols == "cap"),
        "wide": np.arange(12, 15),
    }
    rows = []
    save = {}
    for k, (q, qw, path) in enumerate(((48, 24, 96), (64, 40, 192))):
        new, nm = read(f"longitude-current-twelve-curved-ribbon-flux-q{q}")
        el, _ = read(
            "longitude-closed-boundary-electric-work-" + ("coarse" if k == 0 else "fine"),
            ["narrow_voltage", "compact_voltage"],
        )
        assert nm["paths"] == paths
        F = np.zeros((15, n))
        E = F.copy()
        drive = np.r_[old["drive"], np.zeros(3)]
        F[:12, :nh] = old["primary_F"]
        E[:12, :nh] = old["electric"]
        F[:12, mix] += (
            tail["full_poloidal_flux"][1:, k] - tail["explicit_sheet_flux"][1:, k]
        ).sum(0)
        E[12:, :nh] = mer["circuit_electric"][hold]
        F[12:, 88:1336] = low["wide_flux"][hold, 88:]
        for a, j in enumerate(hold):
            v, _ = read(
                f"heldout-250km-independent-field-{j}-q{qw}",
                ["base128_finite_scalar", "native_minus_finite_bare", "additional_source"],
            )
            F[12 + a, mix] = unit * (
                v["base128_finite_scalar"]
                + v["native_minus_finite_bare"]
                + v["additional_source"].sum(0)
            )
        bands = [
            (
                24,
                128,
                partner["orders"],
                ev,
                ev[f"q{k}_voltage"],
                ((free_old, partner["free_potentials"]), (hp, s["high_free"])),
            )
        ]
        if "tail_ids" in s:
            select = np.r_[0:12, 17:20]
            bands.append(
                (
                    128,
                    tr["free_degree"],
                    s["tail_orders"],
                    traces,
                    traces[f"q{k}_voltage"][select],
                    ((s["tail_ids"], s["tail_free"]),),
                )
            )
        for lo, hi, orders, ve, values, blocks in bands:
            modes = [(z["degrees"] > lo) & (z["degrees"] <= hi) for z in (scalar, wide, ve)]
            for z, sel in zip((scalar, wide, ve), modes, strict=True):
                np.testing.assert_array_equal(z["orders"][sel], orders)
            integrals = np.concatenate(
                (scalar[f"rule_{path}"][:, 0][:, :, modes[0]], wideF[:, :, modes[1]])
            )
            flux = unit * integrals * np.array([1, -1])[None, :, None]
            for ids, phi in blocks:
                F[:, ids] += np.einsum("ish,shj->ij", flux, phi, optimize=True)
                E[:, ids] += np.einsum("ish,shj->ij", values[:, :, modes[2]], phi, optimize=True)
        F[:12, lon] = unit * new["flux"].sum(axis=(0, 1))
        F[12:, lon] = wide_new
        E[:12, lon] = unit * el["narrow_voltage"]
        E[12:, lon] = unit * el["compact_voltage"][hold]
        band = new["bands"][:, 0] > 128
        high_band = [(lon, new["flux"][band].sum(axis=(0, 1)))]
        source = "coarse" if k == 0 else "fine"
        for ids, prefix, poloidal, electric in current_extensions(s):
            stem = (
                f"{prefix}-twelve-independent-ribbon-flux-q{q}"
                if prefix == "local-8x32"
                else f"{prefix}-twelve-ribbon-flux-q{q}-{source}"
            )
            field, fm = read(stem)
            assert fm["paths"] == paths
            np.testing.assert_array_equal(field["bands"], new["bands"])
            p, _ = read(
                f"{prefix}-{poloidal}-{source}",
                ["source_normal", "orders", "compact_poloidal_flux"],
            )
            np.testing.assert_array_equal(p["orders"], pol["orders"])
            tor, _ = read(f"{prefix}-native-shell-work-k48-m48", ["perimeter"])
            edge, _ = read(
                f"{prefix}-{electric}-q{5 if k == 0 else 9}", ["narrow_voltage", "compact_voltage"]
            )
            F[:12, ids] = unit * field["flux"].sum(axis=(0, 1))
            F[12:, ids] = unit * (
                tor["perimeter"][hold]
                + p["compact_poloidal_flux"].sum(0)[hold]
                + normF.reshape(len(hold), -1) @ p["source_normal"].reshape(-1, len(ids))
            )
            E[:12, ids] = unit * edge["narrow_voltage"]
            E[12:, ids] = unit * edge["compact_voltage"][hold]
            high_band.append((ids, field["flux"][band].sum(axis=(0, 1))))
        if "local_current_ids" in s:
            save[f"q{q}_flux_Wb"] = F
            save[f"q{q}_electric_V"] = E
            save[f"q{q}_drive_V"] = drive
        for setting in tr["rows"]:
            case = setting["case"]
            ix = s[case + "_retained"]
            x, v, pre, avg = (s[case + "_" + key] for key in ("state", "rate", "pre_rate", "mean"))
            batch = np.column_stack((pre, v, np.diff(x, axis=1)))
            mag = 1e3 * F[:, ix] @ batch
            volt = 1e3 * (
                E[:, ix] @ np.column_stack((x[:, :1], x, avg * dt))
                + drive[:, None] * np.r_[1, np.full(len(t), gamma), gamma * dt]
            )
            total = mag + volt
            ind = total[:, 1:] - total[:, :1] * duration
            full = np.zeros((n, batch.shape[1]))
            full[ix] = batch
            remove = 1e3 * unit * sum(f @ full[ids] for ids, f in high_band)

            def rms(a):
                return {
                    lab: np.sqrt(np.mean(a[ids] ** 2, axis=0)).tolist()
                    for lab, ids in groups.items()
                }

            rows.append(
                dict(
                    case=case,
                    rule=q,
                    total_RMS_mV_then_mWb=rms(total),
                    induced_RMS_mV_then_mWb=rms(ind),
                    new_only_band129_to192_rms_mV_then_mWb=np.sqrt(
                        np.mean(remove**2, axis=0)
                    ).tolist(),
                    signed_induced_switch_mV=ind[:, 0].tolist(),
                )
            )
            for nm, a in (
                ("magnetic", mag),
                ("electric", volt),
                ("total", total),
                ("induced", ind),
            ):
                save[f"{case}_q{q}_" + nm] = a
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **save)
    with dest.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with dest.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                trajectory_sha256=tr["sha256"],
                geometry_sha256=gh,
                contour_observer="Fixed physical observer on both trajectories. The three wide new-current toroidal fluxes use the same K48/M48/80/6 native shell bank; the separate matched-rule result also changes the field observer.",
                times_s=t.tolist(),
                rule=tr["rule"],
                paths=paths + [lm["wide_circuits"][i] for i in hold],
                columns="pre-step; 0+, 0.5, 5, 20 s in mV; following three interval integrals in mWb",
                rows=rows,
                executed_source=Path(__file__).read_text(),
                provenance=pr,
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


def native_toroidal_control(folder, history, measured, directories, output):
    """Re-measure toroidal flux on the same seventeen paths."""
    from extend_longitude_potentials import write_packet
    from longitude_trajectory_fields import step_response_columns
    from native_ribbon_flux_check import integrated_flux

    pr = {}
    s, tr = observed_history(folder, history, pr)
    gh = tr["geometry_sha256"]
    obs, om = read_arrays(measured, pr, keys=["both_q64_total", "both_q64_induced"])
    assert om["trajectory_sha256"] == tr["sha256"]

    def read(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    base, bm = read(
        "native-toroidal-twelve-thin-five-finite-on-saved-histories",
        ["k32-m32_flux", "k48-m48_flux"],
    )
    old, orig = read("full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80", ["flux"])
    assert om["paths"][:12] == orig["paths"] == bm["rows"][0]["paths"]
    thin = [old["flux"]]
    for stem in (
        "longitude-current-twelve-curved-ribbon-flux-q64",
        "local-8x32-twelve-independent-ribbon-flux-q64",
        "global-meridional-3x3-twelve-ribbon-flux-q64-fine",
        s["periodic_prefix"] + "-twelve-ribbon-flux-q64-fine",
    ):
        a, am = read(stem, ["flux"])
        assert am["paths"] == orig["paths"]
        thin.append(a["flux"][:, 1].sum(0))
    finite = [base["k48-m48_flux"][12:]]
    for prefix in ("global-meridional-3x3", s["periodic_prefix"]):
        a, _ = read(prefix + "-native-shell-work-" + tr["tag"], ["perimeter"])
        finite.append(a["perimeter"][-5:])
    original = np.vstack((np.column_stack(thin), np.column_stack(finite)))
    ids = np.r_[s["old_current_ids"], s["periodic_current_ids"]]
    _, V, _, duration = step_response_columns(s, tr)
    scale = 1e3 * tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    before = np.vstack(
        (
            np.column_stack((obs["both_q64_total"][:12, 0], obs["both_q64_induced"][:12])),
            s["all_paired_finite"],
        )
    )
    rows, save = [], dict(original=before)
    for cache in directories:
        cfg, extension, defect, net = integrated_flux(cache, pr)
        assert (
            cfg["geometry_sha256"] == gh
            and cfg["extension_order"] == 16
            and cfg["paths"] == orig["paths"]
            and cfg["bundles"] == bm["rows"][0]["bundles"]
        )
        k, m = cfg["rule"][:2]
        key = f"k{k}-m{m}"
        initial = base[key + "_flux"]
        # Same original phase currents, independently remeasured.
        np.testing.assert_allclose(extension[:, :2], initial[:, 103:105], rtol=2e-9, atol=2e-12)
        native = np.column_stack((initial, extension[:, 2:]))
        change = scale * ((native - original) @ V[ids]) * duration
        total = before + change
        save[key + "_mV_then_mWb"] = total
        rows.append(
            dict(
                rule=key,
                half_second_original_mV=before[:, 2].tolist(),
                half_second_native_mV=total[:, 2].tolist(),
                max_change=abs(change).max(axis=0).tolist(),
                control_phase_max_abs=float(abs(extension[:, :2] - initial[:, 103:105]).max()),
                gradient_defect=defect,
                net_test_current=net,
            )
        )
    write_packet(
        output,
        save,
        dict(
            scope=native_toroidal_control.__doc__,
            geometry_sha256=gh,
            trajectory_sha256=tr["sha256"],
            times_s=s["times"].tolist(),
            paths=orig["paths"],
            bundles=bm["rows"][0]["bundles"],
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("folder", "history", "destination"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--native",
        nargs="+",
        type=Path,
        help="Shell caches for the two independent toroidal measurements",
    )
    p.add_argument("--measured", type=Path, help="Original same-trajectory ribbon observations")
    a = p.parse_args()
    if a.native:
        native_toroidal_control(a.folder, a.history, a.measured, a.native, a.destination)
    else:
        observe(a.folder, a.history, a.destination)
