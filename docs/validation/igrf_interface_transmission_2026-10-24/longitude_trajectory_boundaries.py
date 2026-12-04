"""Test interface traces, surface Faraday and volume Ampère.

Use the same re-equilibrated states, their exact ODE rates and interval
means on both boundaries. Lower K and E are line integrals; Br and FAC
are measured by area. The independent signed sheet is not folded into
the volume FAC. Smooth added returns vanish on the separator and free
solid harmonics carry no gap current or one-sided electric jump.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import MU0
from longitude_trajectory_fields import current_extensions, observed_history, rotation_histories
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def patch_faraday(flux, voltage, pre_voltage, duration, nt, flux_unit):
    """Compare edge voltage with flux rates and changes."""
    total = voltage + flux_unit * np.column_stack(
        (flux[:, nt : 2 * nt], np.diff(flux[:, :nt], axis=1))
    )
    steady = pre_voltage + flux_unit * flux[:, 2 * nt]
    return total, steady, total - steady[:, None] * duration


def enclosed_currents(line, residual, high_order, region, nt):
    """Compare circulation and source current on the same loops."""
    at = high_order & region
    return dict(
        count=int(at.sum()),
        maximum_A=float(abs(line[at, :nt]).max()),
        maximum_error_A=float(abs(residual[at, :nt]).max()),
        maximum_rate_A_per_s=float(abs(line[at, nt:]).max()),
        maximum_error_rate_A_per_s=float(abs(residual[at, nt:]).max()),
        maximum_edge_rule_change_A=float(
            abs(line[at, :nt] - line[(~high_order) & region, :nt]).max()
        ),
    )


def measure(folder, history, output, *, rotations=None):
    """Observe both boundaries and Ampère loops on the same history."""
    pr = {}
    s, tr = observed_history(folder, history, pr)
    if rotations is not None:
        s, tr = rotation_histories(s, tr, rotations, pr)
    gh = tr["geometry_sha256"]

    def read(stem, keys=None):
        a, m = read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    tag = "k48-m48" if tr["rule"].startswith("k48") else "k64-m80"
    arc, ac = read("longitude-current-finite-patch-and-volume-contours-" + tag)
    patches = ac["patches"]
    extensions = list(current_extensions(s))
    ids = np.concatenate((s["current_ids"], *(idx for idx, *_ in extensions)))

    def contours(prefix, rule):
        stem = (
            "independent-patch-and-volume-currents"
            if prefix == "local-8x32"
            else "boundary-and-volume-contours"
        )
        arrays, info = read(f"{prefix}-{stem}-{rule}")
        assert info["patches"] == patches
        return arrays, info

    added = [contours(prefix, tag)[0] for _, prefix, *_ in extensions]
    z = read("meridional-independent-finite-patch-current-and-circulation")[0]
    base = read("free-harmonic-fields-on-physical-patches-L024")[0]
    surface = read("independent-harmonic-electric-patches-L128")[0]
    orb = read("physical-normal-partner-potentials-25-128", ["orders", "free_potentials"])[0]
    nnew = read(
        "longitude-current-poloidal-energy-and-compact-flux-L192-q288",
        ["degrees", "orders", "source_normal"],
    )[0]
    ell = nnew["degrees"]
    m = nnew["orders"]
    upper = np.array([p["side"] == "upper" for p in patches])
    crosses = np.array([p["apex_bounds"][0] < OUTER < p["apex_bounds"][1] for p in patches])
    interior = np.array([p["strip"] >= 2 for p in patches])
    groups = {
        "lower": ~upper,
        "upper": upper,
        "lower_crosses_sheet": (~upper) & crosses,
        "closed_interior": interior,
    }
    N = np.empty((2, len(ell), 119))
    N[:, :, 103:] = nnew["source_normal"]
    for stem, sel, key in (
        (
            "low13-tube-Green-volume-with-source-resolved-panels-R36",
            ell <= 13,
            "physical_two_boundary_normal",
        ),
        (
            "orthogonal-poloidal-volume-energy-of-curved-currents-degrees14-to24",
            (ell > 13) & (ell <= 24),
            "normal",
        ),
        (
            "direct-FAC-sheet-and-two-potential-normal-fields-L128",
            (ell > 24) & (ell <= 128),
            "total_normal",
        ),
        ("both-physical-boundary-normals-of-all-103-fields-through192", ell > 128, "total_normal"),
    ):
        a, _ = read(stem, ["degrees", "orders", key])
        at = (a["degrees"] >= ell[sel].min()) & (a["degrees"] <= ell[sel].max())
        np.testing.assert_array_equal(m[sel], a["orders"][at])
        np.testing.assert_array_equal(ell[sel], a["degrees"][at])
        N[:, sel, :103] = a[key][:, at]
    for idx, prefix, source, _ in extensions:
        p, _ = read(f"{prefix}-{source}-{tr['source_rule']}", ["source_normal", "orders"])
        np.testing.assert_array_equal(p["orders"], m)
        assert p["source_normal"].shape[-1] == len(idx)
        N = np.concatenate((N, p["source_normal"]), axis=-1)
    sm = ell <= 24
    mid = (ell > 24) & (ell <= 128)
    use = surface["degrees"] > 24
    if "tail_ids" in s:
        tail = (ell > 128) & (ell <= tr["free_degree"])
        np.testing.assert_array_equal(ell[tail], s["tail_degrees"])
        np.testing.assert_array_equal(m[tail], s["tail_orders"])
        edges, em = read(
            "longitude-L192-harmonic-voltages-and-patch-currents",
            ["degrees", "orders", "q12_surface", "q24_surface", "q12_electric", "q24_electric"],
        )
        np.testing.assert_array_equal(m, edges["orders"])
        assert em["patches"] == patches
    np.testing.assert_array_equal(base["degrees"], ell[sm])
    np.testing.assert_array_equal(surface["orders"][use], m[mid])
    np.testing.assert_array_equal(orb["orders"], m[mid])
    FH, FM = read("two-leg-footprint-physical-observer-all-native-fields")
    maps = []
    oldids = np.r_[np.arange(83), 243:248]
    for e, a in [(12, 24), (24, 48)]:
        old, om = read(f"closed-circuit-independent-physical-patch-maps-e{e}-a{a}")
        area, am = read(f"closed-circuit-independent-boundary-area-moments-L192-q{e}")
        assert om["patches"] == am["patches"] == patches
        np.testing.assert_array_equal(m, area["orders"])

        current = {
            key: np.column_stack(
                (old[key][:, oldids], *(a[f"q{e}_" + key] for a in (z, arc, *added)))
            )
            for key in ("surface", "volume", "electric")
        }
        maps.append(
            (
                e,
                dict(
                    edge=current["surface"],
                    vol=current["volume"],
                    electric=current["electric"],
                    sheet=old["sheet"][:, oldids],
                    drive=old["drive"],
                    normal=area["normal_flux"],
                    area=area["signed_area"],
                ),
            )
        )
    ft = []
    for tag in ("k48-m48", "k64-m80"):
        old, om = read("complete-volume-ampere-enclosures-" + tag)
        add, am = read("longitude-current-finite-patch-and-volume-contours-" + tag)
        assert om["path_settings"] == am["path_settings"]
        np.testing.assert_array_equal(old["patch_indices"], add["patch_indices"])
        line = np.column_stack((old["contour"], add["contour"]))
        vol = np.column_stack((old["transported_FAC"], add["transported_FAC"]))
        for _, prefix, *_ in extensions:
            extra, em = contours(prefix, tag)
            assert em["path_settings"] == om["path_settings"]
            np.testing.assert_array_equal(old["patch_indices"], extra["patch_indices"])
            line = np.column_stack((line, extra["contour"]))
            vol = np.column_stack((vol, extra["transported_FAC"]))
        ft.append((tag, om["path_settings"], line, vol, old["transported_sheet"]))
    t = s["times"]
    nt = len(t)
    dt = np.diff(t)
    duration = np.r_[np.ones(nt), dt]
    units = tr["units"]
    r0 = units["reference_radius_m"]
    b0 = units["magnetic_scale_T"]
    volt = r0**2 * b0
    amp = r0 * b0 / MU0
    area_m2 = abs(maps[-1][1]["area"]) * r0**2
    rows = []
    save = {"degrees": ell, "orders": m}
    for setting in tr["rows"]:
        case = setting["case"]
        ix = s[case + "_retained"]
        Y = np.zeros((len(s["unit_drive"]), 3 * nt))
        x = s[case + "_state"]
        vel = s[case + "_rate"]
        mean = s[case + "_mean"]
        pre = s[case + "_pre_rate"]
        # Columns are x(t), v(t), pre-rate, then the three mean states.
        Y[ix] = np.column_stack((x, vel, pre, mean))
        J = Y[ids]
        low = Y[88:1336].reshape(2, sum(sm), -1)
        high = (
            orb["free_potentials"] @ Y[1351 : s["longitude_ids"][0]]
            + s["high_free"] @ Y[s["partner_ids"]]
        )
        eix = np.r_[np.arange(nt), 2 * nt + 1 : 3 * nt]
        totals = []
        foot = {}
        for key in FM["fields"]:
            jump = FH["independent_traced_pair_" + key] @ Y[:83, : 2 * nt]
            foot[key] = dict(
                max_abs_state=float(abs(jump[:, :, :nt]).max()),
                max_abs_rate=float(abs(jump[:, :, nt:]).max()),
            )
            save[case + "_foot_" + key] = jump
        fields = N @ J
        if "tail_ids" in s:
            ph = s["tail_free"] @ Y[s["tail_ids"]]
        for side, R in enumerate((INNER, OUTER)):
            fields[side, sm] += potential_modes(ell[sm], R, low[0], -low[1])[0]
            fields[side, mid] += potential_modes(ell[mid], R, high[0], -high[1])[0]
            if "tail_ids" in s:
                fields[side, tail] += potential_modes(ell[tail], R, ph[0], -ph[1])[0]
        save[case + "_Br_nT"] = (1e9 * b0) * fields[:, :, :nt]
        for e, mp in maps:
            out = mp["edge"] @ J
            fac = mp["vol"] @ J
            sheet = mp["sheet"] @ J[:88]
            E = mp["electric"] @ J
            flux = np.zeros((len(upper), 3 * nt))
            below = np.zeros_like(flux)
            for side, sel in enumerate((~upper, upper)):
                br = fields[side]
                flux[sel] = mp["normal"][sel] @ br
                below[sel] = mp["normal"][sel][:, ell <= 128] @ br[ell <= 128]
                out[sel] += (
                    base[f"q{e}_surface"][sel] @ low[side]
                    + surface[f"q{e}_surface"][sel][:, use] @ high[side]
                )
                E[sel] += (
                    base[f"q{e}_electric"][sel] @ low[side]
                    + surface[f"q{e}_electric"][sel][:, use] @ high[side]
                )
                if "tail_ids" in s:
                    out[sel] += edges[f"q{e}_surface"][sel][:, tail] @ ph[side]
                    E[sel] += edges[f"q{e}_electric"][sel][:, tail] @ ph[side]
            side_sign = np.where(upper, -1, 1)[:, None]
            balance = amp * (out + side_sign * (fac + sheet))
            if rotations is None:
                after = tr["drive_scale"] * mp["drive"]
            else:
                # int_S curl(E) = integral around the oriented edge.
                # Testing the drive on n x grad_S Y measures
                # -int Y curl_S(E) dS. No finite spatial differences.
                start = 88 + sum(sm)
                dofs = slice(start, start + sum(sm))
                factor = -(2 * ell[sm] + 1) / (4 * np.pi * OUTER**2)
                moments = mp["normal"][upper][:, sm] * factor
                np.testing.assert_allclose(
                    moments @ s["unit_drive"][dofs], mp["drive"][upper], atol=2e-16
                )
                after = mp["drive"].copy()
                after[upper] += moments @ s[case + "_upper_step"][dofs]
            totalE = volt * (E[:, eix] + after[:, None]) * duration
            preE = volt * (E[:, 0] + mp["drive"])

            total, steady, induced = patch_faraday(flux, totalE, preE, duration, nt, volt)
            small, _, _ = patch_faraday(below, totalE, preE, duration, nt, volt)
            totals.append(
                dict(
                    current=balance,
                    outflow=amp * out,
                    FAC=amp * fac,
                    sheet=amp * sheet,
                    total=total,
                    steady=steady,
                    induced=induced,
                    band128=small,
                    lower_voltage=totalE,
                    Br_flux_Wb=volt * flux,
                )
            )
        coarse, fine = totals
        stats = {}
        for label, sel in groups.items():
            scale = 1e9 / area_m2[sel, None]
            rms = {
                key: np.sqrt(np.mean((a[sel] * scale) ** 2, axis=0)).tolist()
                for key, a in (
                    ("total", fine["total"]),
                    ("induced", fine["induced"]),
                    ("quadrature", fine["total"] - coarse["total"]),
                    ("band", fine["total"] - fine["band128"]),
                )
            }
            stats[label] = dict(
                max_current_error_A=float(abs(fine["current"][sel, :nt]).max()),
                max_edge_current_A=float(abs(fine["outflow"][sel, :nt]).max()),
                max_error_rate_A_per_s=float(abs(fine["current"][sel, nt : 2 * nt]).max()),
                prestep_max_nT_per_s=float(abs(fine["steady"][sel] * scale[:, 0]).max()),
                total_RMS_nT_per_s_then_nT=rms["total"],
                induced_RMS_nT_per_s_then_nT=rms["induced"],
                area_and_edge_rule_change_RMS=rms["quadrature"],
                field_band128_to192_RMS=rms["band"],
            )
        for key, a in fine.items():
            save[case + "_patch_" + key] = a
        volume = []
        for tag, settings, L, f, sh in ft:
            line = amp * L @ J[:, : 2 * nt]
            vfac = amp * f @ J[:, : 2 * nt]
            sheet = amp * sh @ J[:103, : 2 * nt]
            residual = line - vfac - sheet
            best = np.array([p["edge_order"] == 8 for p in settings])
            cs = np.array([p["apex"][0] < OUTER < p["apex"][1] for p in settings])

            volume.append(
                dict(
                    rule=tag,
                    all=enclosed_currents(line, residual, best, np.ones_like(cs), nt),
                    crossing=enclosed_currents(line, residual, best, cs, nt),
                    one_side=enclosed_currents(line, residual, best, ~cs, nt),
                )
            )
            for key, a in (("line", line), ("fac", vfac), ("sheet", sheet), ("error", residual)):
                save[case + "_" + tag + "_volume_" + key] = a
        rows.append(dict(case=case, surface=stats, interface=foot, volume=volume))
    with output.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **save)
    with output.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                trajectory_sha256=tr["sha256"],
                geometry_sha256=gh,
                times_s=t.tolist(),
                rule=tr["rule"],
                patches=patches,
                area_m2=area_m2.tolist(),
                rows=rows,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("folder", "history", "destination"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--rotations", type=Path, help="Three rotated steps on the same physical space."
    )
    a = p.parse_args()
    measure(a.folder, a.history, a.destination, rotations=a.rotations)
