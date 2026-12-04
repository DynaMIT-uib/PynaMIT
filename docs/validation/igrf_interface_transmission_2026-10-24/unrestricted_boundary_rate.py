"""Test the unrestricted boundary Faraday rate at fixed physical states.

Each boundary scalar tests its own normal magnetic rate. Integrate the
actual electrical work against every harmonic to degree 192. First
restore the missing harmonic field with the volume currents fixed.
Then solve their coupled magnetic rate equations at this same state.
These are independent instantaneous vector-field comparisons, not a
new time integration or a replacement of the electrical boundary law.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_work import harmonic_load_work_grid
from experiments.igrf.spectral_energy import potential_modes, potential_traces_from_normal
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from longitude_trajectory_fields import (
    baseline_current_normals,
    current_extensions,
    free_boundary_scalars,
    observed_history,
    step_response_columns,
)
from scipy.linalg import solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def zero_normal_current_indices(native, ids, retained):
    """Omit potentials only in the fixed-normal current equation.

    A current-free field with zero normal trace on both complete
    spheres vanishes. Roundoff in a magnetic Schur complement must
    not turn it into a FAC. Test the source maps, not a mass tolerance.
    The appended closed returns are all physical current columns.
    """
    present = np.ones(len(ids), dtype=bool)
    n = native["regular"].shape[1]
    present[:n] = np.any(native["regular"] != 0, axis=0) | np.any(
        native["logarithmic"] != 0, axis=0
    )
    return np.flatnonzero(present & np.isin(ids, retained))


def extend_zero_normal_mass(mass, toroidal, poloidal):
    """Add all toroidal and poloidal self and mutual magnetic work."""
    cross = toroidal["mutual"] + poloidal["zero_normal_mutual"].sum(0)
    own = toroidal["self_work"] + poloidal["zero_normal_self"].sum(0)
    return np.block([[mass, cross.T], [cross, own]])


def compare(folder, trajectory, patch_result, output, *, ribbon_traces=None, rotation_work=None):
    """Separate boundary and volume rate errors without a ribbon fit."""
    provenance = {}
    s, tr = observed_history(folder, trajectory, provenance)
    patches, pm = read_arrays(
        patch_result,
        provenance,
        keys=["both_patch_total", "both_patch_steady", "both_patch_induced"],
    )
    assert pm["trajectory_sha256"] == tr["sha256"]
    gh = tr["geometry_sha256"]

    def read(name, keys):
        a, m = read_arrays(folder / (name + "-20261119.npz"), provenance, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    Y = SHBasis(192, 192, legendre_method="scipy")
    ell, az = np.asarray(Y.n), np.asarray(Y.m)
    N = baseline_current_normals(read, ell, az)
    ids = s["current_ids"]
    additions = list(current_extensions(s))
    fields = []
    for idx, prefix, stem, _ in additions:
        pol = read(
            f"{prefix}-{stem}-" + tr["source_rule"],
            [
                "orders",
                "normal",
                "zero_normal_mutual",
                "zero_normal_self",
                "compact_poloidal_flux",
            ],
        )
        np.testing.assert_array_equal(pol["orders"], az)
        N = np.concatenate((N, pol["normal"]), axis=-1)
        ids = np.r_[ids, idx]
        fields.append(pol)
    _, native, _, source_geometry = physical_current_sources(folder, provenance)
    assert source_geometry == gh
    keep = zero_normal_current_indices(native, ids, s["both_retained"])
    X, V, amplitude, duration = step_response_columns(s, tr)
    t = s["times"]
    partner = read("physical-normal-partner-potentials-25-128", ["free_potentials", "orders"])
    scalars = free_boundary_scalars(s, tr, ell, az, np.column_stack((X, V)), partner)
    phi, phi_rate = np.split(scalars, 2, axis=-1)
    normal = N @ V[ids]
    for side, r in enumerate((INNER, OUTER)):
        normal[side] += potential_modes(ell, r, phi_rate[0], -phi_rate[1])[0]
    weight = -np.array([INNER**2, OUTER**2])[:, None] * 4 * np.pi / (2 * ell + 1)
    rule = "k64-m80" if tr["rule"].startswith("k64") else "k48-m48"
    bank = read(
        "full-mass-closed-longitude-switch-" + rule,
        ["B192_remaining_mass", "B192_compact_zero_normal_flux", "B192_known_normal_rate"],
    )
    H0 = bank["B192_remaining_mass"]
    F0 = bank["B192_compact_zero_normal_flux"]
    toroidal = {}
    for (_, prefix, _, _), pol in zip(additions, fields, strict=True):
        tor = read(prefix + "-native-shell-work-" + rule, ["self_work", "mutual", "perimeter"])
        toroidal[prefix] = tor["perimeter"]
        H0 = extend_zero_normal_mass(H0, tor, pol)
        new_flux = tor["perimeter"][:10] + pol["compact_poloidal_flux"].sum(0)
        F0 = np.column_stack((F0, new_flux[[0, 1, 2, 3, 4, 5, 6, 9]]))
    h0, c = split_normal_mass(ell, s["mass"][np.ix_(ids, ids)], N)
    sc = np.sqrt(H0[keep, keep])
    hk = H0[np.ix_(keep, keep)] / np.outer(sc, sc)
    form_check = float(
        np.linalg.norm((h0 - H0)[np.ix_(keep, keep)] / np.outer(sc, sc)) / np.linalg.norm(hk)
    )
    solid = read(
        "closed-circuit-field-energy-and-independent-flux-L192", ["scalar_weights", "orders"]
    )
    np.testing.assert_array_equal(solid["orders"], az)
    Fnormal = normal_flux_moments(
        ell,
        np.take(solid["scalar_weights"][1], [0, 1, 2, 3, 4, 5, 6, 9], axis=-1).transpose(2, 0, 1),
    ).reshape(8, -1)
    unit = tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
    if "added_current_ids" in s:
        w = read("five-closed-circuits-field-weights-r36-q40", ["normal_flux", "orders"])
        np.testing.assert_array_equal(w["orders"], az)
        Fnormal = w["normal_flux"].reshape(5, -1)
        # Independent perimeter of the zero-normal field on each
        # finite path; the original bare lower scalar is native.
        p = read(
            "five-closed-circuits-zero-normal-poloidal-r36-q40", ["zero_normal_flux_by_degree"]
        )
        b = read("native-toroidal-twelve-thin-five-finite-on-saved-histories", ["k48-m48_flux"])
        F0 = p["zero_normal_flux_by_degree"].sum(1) + b["k48-m48_flux"][12:]
        corr = read(
            "five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640",
            ["native_correction"],
        )
        F0[:, :103] += corr["native_correction"]
        # The base flux includes the original 144 currents, including
        # the local returns. Append each further closed-line field once.
        for _, prefix, _, _ in additions:
            if prefix == "local-8x32":
                continue
            p = read(
                f"{prefix}-finite-poloidal-flux-" + tr["source_rule"],
                ["zero_normal_flux_by_degree"],
            )
            F0 = np.column_stack(
                (F0, p["zero_normal_flux_by_degree"].sum(1) + toroidal[prefix][-5:])
            )
        e_mV = 1e3 * unit * (s["voltage"] @ X)
        measured_flux = 1e3 * unit * (s["flux"] @ V)
        withheld = slice(3, 5)
    else:
        e_mV = s["compact_voltage_mV"] @ X
        measured_flux = s["compact_flux_mWb"] @ V
        withheld = slice(5, None)
    measured = (measured_flux + e_mV) * duration
    if rotation_work is not None:
        # At the upper-only step the sheet current is continuous.
        # Both normal rates follow from the *prescribed* electric
        # field, without either a trajectory or a measured ribbon.
        a, am = read_arrays(rotation_work, provenance)
        assert am["geometry_sha256"] == gh and len(F0) == 5
        low = ell <= 24
        np.testing.assert_array_equal(az[low], a["orders"])
        da = tr["drive_scale"] - 1
        load = np.zeros((len(s["unit_drive"]), 3))
        load[:83] = a["native_parts"].sum(0)
        top = 88 + sum(low)
        load[top : top + sum(low)] = a["harmonic"][1]
        assert (
            np.linalg.norm(load[:, 2] - s["unit_drive"]) / np.linalg.norm(s["unit_drive"]) < 1e-10
        )
        required = np.zeros((2, len(ell), 3))
        required[1, low] = -da * a["harmonic"][1] / weight[1, low, None]
        actual = s["both_retained"]
        h = s["mass"][np.ix_(actual, actual)]
        dk = np.sqrt(np.diag(h))
        v = np.zeros_like(load)
        v[actual] = solve(h / np.outer(dk, dk), -da * load[actual] / dk[:, None]) / dk[:, None]
        raw_normal = N @ v[ids]
        fields = free_boundary_scalars(s, tr, ell, az, v, partner)
        for side, r in enumerate((INNER, OUTER)):
            raw_normal[side] += potential_modes(ell, r, fields[0], -fields[1])[0]
        rhs = -da * load[ids] - c @ required.reshape(-1, 3)
        j = np.zeros_like(rhs)
        j[keep] = solve(hk, rhs[keep] / sc[:, None]) / sc[:, None]
        mult = 1e3 * unit
        direct = mult * s["flux"] @ v
        surface = direct + mult * Fnormal @ (required - raw_normal).reshape(-1, 3)
        full = mult * (F0 @ j + Fnormal @ required.reshape(-1, 3))
        # Compare the *unrestricted* z response to its independent time
        # history. The old fixed-normal control solved for two pure
        # potentials; it is not an acceptance reference.
        prior = read(
            f"{s['periodic_prefix']}-all-boundary-rates-{rule}-fine", ["measured_mV_then_mWb"]
        )
        np.testing.assert_allclose(direct[:, 2], prior["measured_mV_then_mWb"][:, 1], atol=5e-5)
        write_packet(
            output,
            dict(
                axes_xyz_load=load,
                required_normal=required,
                measured_normal=raw_normal,
                restored_current_rate=j,
                degrees=ell,
                orders=az,
                direct_mV=direct,
                normal_only_mV=surface,
                complete_switch_mV=full,
            ),
            dict(
                scope="Induced switch rates only. Both full boundary-normal rates fixed by physical curl of the upper rigid rotation; lower normal rate is zero. Independently re-solve all retained FAC and sheet rates; no circuit voltage enters.",
                geometry_sha256=gh,
                trajectory_sha256=tr["sha256"],
                axes=["x", "y", "z"],
                rule=rule,
                original_remote_mV=direct[-2:].tolist(),
                normal_only_remote_mV=surface[-2:].tolist(),
                restored_remote_mV=full[-2:].tolist(),
                independent_zero_normal_mass_relative=form_check,
                provenance=provenance,
            ),
            source=__file__,
        )
        return
    replay = 1e3 * unit * (F0 @ V[ids] + Fnormal @ normal.reshape(-1, len(duration)))
    replay_mV = float(np.max(abs((replay - measured_flux) * duration)))
    area = read(
        "closed-circuit-independent-boundary-area-moments-L192-q24",
        ["normal_flux", "signed_area", "orders"],
    )
    np.testing.assert_array_equal(area["orders"], az)
    side_ids = np.asarray([p["side"] == "upper" for p in pm["patches"]], int)
    patch = np.column_stack((patches["both_patch_steady"], patches["both_patch_induced"]))
    rows = []
    save = dict(degrees=ell, orders=az, times=t, measured_mV_then_mWb=measured)
    if ribbon_traces is not None:
        rb, rm = read_arrays(
            ribbon_traces,
            provenance,
            keys=[
                "q64_flux_Wb",
                "q64_electric_V",
                "q64_drive_V",
                "both_q64_total",
                "both_q64_induced",
            ],
        )
        assert rm["trajectory_sha256"] == tr["sha256"]
        m, mm = read_arrays(
            folder / "coupled-solid-potential-ribbon-moments-L256-20261118.npz",
            provenance,
            keys=["degrees", "orders", "rule_192"],
        )
        assert mm["geometry_sha256"] == gh and mm["paths"] == rm["paths"][:12]
        at = m["degrees"] <= 192
        np.testing.assert_array_equal(m["orders"][at], az)
        thin_lift = normal_flux_moments(ell, m["rule_192"][:, 0][:, :, at]).reshape(12, -1)
        thin_current = rb["q64_flux_Wb"][:12, ids] / unit - thin_lift @ N.reshape(-1, len(ids))
        thin_electric = rb["q64_electric_V"][:12] @ X + rb["q64_drive_V"][:12, None] * amplitude
        thin = 1e3 * (thin_electric + rb["q64_flux_Wb"][:12] @ V) * duration
        ref = np.column_stack((rb["both_q64_total"][:12, 0], rb["both_q64_induced"][:12]))
        np.testing.assert_allclose(thin, ref, rtol=1e-7, atol=3e-7)
        save["thin_measured_mV_then_mWb"] = thin
    for q in (5, 9):
        required = np.empty_like(normal)
        for side, name in enumerate(("lower", "upper")):
            a = read(
                f"longitude-L192-{name}-physical-work-q{q}",
                ["orders", "harmonic_test_current", "drive", "tensor"],
            )
            np.testing.assert_array_equal(a["orders"], az)
            pts, R = harmonic_load_work_grid(192, a["tensor"], method="ducc")
            K = (
                source_synthesis(
                    pts,
                    Y,
                    np.stack((np.zeros_like(phi[side]), phi[side])),
                    vector=True,
                    method="ducc",
                )
                / (INNER, OUTER)[side]
            )
            electric = (
                source_pairings(pts, Y, R @ K, vector=True, method="ducc")[1]
                / (INNER, OUTER)[side]
                + a["harmonic_test_current"] @ X[s["current_ids"]]
                + a["drive"][:, None] * amplitude
            )
            for idx, prefix, _, electric_stem in additions if side == 0 else []:
                j = read(f"{prefix}-{electric_stem}-q{q}", ["harmonic_test_new", "orders"])
                np.testing.assert_array_equal(j["orders"], az)
                electric += j["harmonic_test_new"] @ X[idx]
            required[side] = -electric / weight[side, :, None]
        missing = required - normal
        surface = measured + 1e3 * unit * (Fnormal @ missing.reshape(-1, len(duration))) * duration
        work = s[f"q{q}_lower_work"][ids] + s[f"q{q}_upper_work"][ids]
        drive = s[f"q{q}_lower_drive"][ids] + s[f"q{q}_upper_drive"][ids]
        rhs = -(work @ X + drive[:, None] * amplitude) - c @ required.reshape(-1, len(duration))
        current = np.zeros_like(rhs)
        current[keep] = solve(hk, rhs[keep] / sc[:, None], assume_a="gen") / sc[:, None]
        full = (
            1e3 * unit * (F0 @ current + Fnormal @ required.reshape(-1, len(duration))) + e_mV
        ) * duration
        corrected_patch = patch.copy()
        for side in (0, 1):
            idx = side_ids == side
            corrected_patch[idx] += unit * area["normal_flux"][idx] @ missing[side] * duration
        area_m2 = abs(area["signed_area"]) * tr["units"]["reference_radius_m"] ** 2
        stats = {}
        for side, name in enumerate(("lower", "upper")):
            at = side_ids == side
            stats[name] = {
                k: np.sqrt(np.mean((1e9 * field[at] / area_m2[at, None]) ** 2, axis=0)).tolist()
                for k, field in (("measured", patch), ("restored_normal", corrected_patch))
            }
        chi, U = potential_traces_from_normal(ell, missing)
        norm_energy = np.sum(weight[:, :, None] * np.stack((chi, -U)) * missing, axis=(0, 1))
        rms = {
            k: np.sqrt(np.mean(a[withheld] ** 2, axis=0)).tolist()
            for k, a in (
                ("measured", measured),
                ("restore_normal_only", surface),
                ("full_instantaneous_rate", full),
                ("additional_current_readjustment", full - surface),
            )
        }
        rows.append(
            dict(
                q=q,
                wide_withheld_RMS_mV_then_mWb=rms,
                physical_patch_RMS_nT_per_s_then_nT=stats,
                missing_normal_rate_energy_norm=np.sqrt(norm_energy).tolist(),
                switch_surface_checker_max_nondimensional=float(
                    abs(required[:, :, 1].ravel() - bank["B192_known_normal_rate"]).max()
                ),
            )
        )
        save[f"q{q}_required_normal"] = required
        save[f"q{q}_missing_normal"] = missing
        save[f"q{q}_full_current_rate"] = current
        save[f"q{q}_normal_only_circuits"] = surface
        save[f"q{q}_full_rate_circuits"] = full
        if ribbon_traces is not None:
            thin_normal = (
                thin + 1e3 * unit * (thin_lift @ missing.reshape(-1, len(duration))) * duration
            )
            thin_full = (
                1e3
                * (
                    thin_electric
                    + unit
                    * (thin_current @ current + thin_lift @ required.reshape(-1, len(duration)))
                )
                * duration
            )
            rows[-1]["thin_RMS_mV_then_mWb"] = {
                k: np.sqrt(np.mean(v**2, axis=0)).tolist()
                for k, v in (
                    ("measured", thin),
                    ("restore_normal_only", thin_normal),
                    ("full_instantaneous_rate", thin_full),
                )
            }
            save[f"q{q}_thin_normal_only"] = thin_normal
            save[f"q{q}_thin_full_rate"] = thin_full
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            trajectory_sha256=tr["sha256"],
            rule=tr["rule"],
            free_degree=tr.get("free_degree", 128),
            times_s=t.tolist(),
            columns="first absolute steady, then induced at 0+,0.5,5,20 s and following three interval means times duration",
            independent_zero_normal_mass_relative=form_check,
            maximum_field_coordinate_flux_replay_mV_or_mWb=replay_mV,
            rows=rows,
            provenance=provenance,
        ),
        source=__file__,
    )
    print(rule, tr.get("free_degree", 128), rows[-1]["wide_withheld_RMS_mV_then_mWb"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "trajectory", "patch_result", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ribbon-traces", type=Path)
    parser.add_argument(
        "--rotation-work", type=Path, help="At switch-on use the three exact upper rotation loads."
    )
    a = parser.parse_args()
    compare(
        a.folder,
        a.trajectory,
        a.patch_result,
        a.output,
        ribbon_traces=a.ribbon_traces,
        rotation_work=a.rotation_work,
    )
