"""Change the closed FAC space at a fixed physical upper drive step.

At switch-on the two surface Faraday laws supply the normal-rate
increments. The zero-normal mass is the Schur complement of their
harmonic continuation. Use it only for this instantaneous check.
All old FACs and separating sheets remain. Add complete Fourier
pairs with a physical longitude return; no held-out loop is fitted.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh, solve
from scripts.tools.boundary_flux_response import split_normal_mass
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def checkpoint_sum(cache):
    """Sum all radial panels, verifying rule, radii and controls."""
    manifests = [json.loads(f.read_text()) for f in sorted(cache.glob("lane-*.json"))]
    if not manifests:
        raise ValueError("Shell preparation is not finished.")
    first = manifests[0]
    assert all(m["key"] == first["key"] for m in manifests)
    files = sorted(cache.glob("*.npz"))
    if len(files) != first["count"]:
        raise ValueError("The radial rule is incomplete.")
    sums = {}
    grad = 0.0
    max_net = 0.0
    radii = []
    weights = []
    files_sha = {}
    for path in files:
        with path.open("rb") as fp:
            files_sha[str(path)] = hashlib.file_digest(fp, "sha256").hexdigest()
        with np.load(path) as z:
            assert str(z["key"]) == first["key"]
            radii.append(float(z["radius"]))
            weights.append(float(z["weight"]))
            for k in (
                "self_work",
                "mutual",
                "perimeter",
                "gradient_self",
                "original_control_error",
                "original_control",
            ):
                y = weights[-1] * z[k]
                sums[k] = sums[k] + y if k in sums else y.copy()
            grad = max(grad, float(z["gradient_residual"]))
            max_net = max(max_net, float(z["net_shell_current"]))
    assert len(np.unique(radii)) == len(radii) and min(weights) > 0
    norm = np.linalg.norm
    diagnostics = dict(
        count=len(files),
        gradient_residual=grad,
        net=max_net,
        control_flux_relative=float(
            norm(sums["original_control_error"]) / norm(sums["original_control"])
        ),
        cartesian_gradient_self_relative=float(
            norm(sums["gradient_self"] - sums["self_work"]) / norm(sums["self_work"])
        ),
    )
    return first, sums, diagnostics, files_sha


def evaluate(folder, cache, tor, output):
    """Compare solved switch rates and never-replaced physical tests."""
    manager, native, cal, provenance = checkpoint_sum(cache)
    gh = manager["geometry_sha256"]

    def read(stem, keys, day=19):
        file = folder / (stem + f"-202611{day}.npz")
        a, info = read_arrays(file, provenance, keys=keys)
        assert info["geometry_sha256"] == gh
        return a, info

    def meta(name):
        path = folder / (name + "-20261119.json")
        raw = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    main = "k48-m48-global80-local6"
    orig, _ = read(
        "all-103-physical-toroidal-current-fields-" + main, ["perimeter_toroidal", "full_toroidal"]
    )
    torold, tmeta = read(
        "all-103-physical-toroidal-current-fields-" + tor, ["perimeter_toroidal", "full_toroidal"]
    )
    matched, _ = read(
        "matched-128-160-192-all-potential-and-current-switch-on",
        ["degrees", "orders", "analytic_normal_rate"],
    )
    ell = matched["degrees"]
    az = matched["orders"]
    N = np.empty((2, len(ell), 103))
    for name, sel, key in [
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
        z, _ = read(name, ["degrees", "orders", key])
        mask = (z["degrees"] >= min(ell[sel])) & (z["degrees"] <= max(ell[sel]))
        np.testing.assert_array_equal(az[sel], z["orders"][mask])
        N[:, sel] = z[key][:, mask]
    ids = np.array([0, 1, 2, 3, 4, 5, 6, 9])
    solid, _ = read(
        "closed-circuit-field-energy-and-independent-flux-L192", ["scalar_weights", "orders"]
    )
    np.testing.assert_array_equal(solid["orders"], az)
    Fn = normal_flux_moments(
        ell, np.take(solid["scalar_weights"][1], ids, axis=-1).transpose(2, 0, 1)
    )
    old_flux = []
    for i in ids:
        stem = "heldout" if i >= 5 else "retained"
        v, _ = read(
            f"{stem}-250km-independent-field-{i}-q40",
            ["base128_finite_scalar", "native_minus_finite_bare", "additional_source"],
        )
        old_flux.append(
            v["base128_finite_scalar"]
            + v["native_minus_finite_bare"]
            + v["additional_source"].sum(0)
        )
    old_flux = (
        np.array(old_flux) + (torold["perimeter_toroidal"] - orig["perimeter_toroidal"])[ids]
    )
    rows = []
    save = {}
    for band, q, name in [
        (128, 240, "balanced-native-scalar-tor80-curved24-B128-D24"),
        (192, 288, "resolved-poloidal-B192-D24"),
    ]:
        h, hm = read(name, ["mass", "unit_drive"])
        unit = 1e3 * hm["units"]["reference_radius_m"] ** 2 * hm["units"]["magnetic_scale_T"]
        ix = np.r_[np.arange(88), 1336:1351]
        at = ell <= band
        old_mass = h["mass"][np.ix_(ix, ix)] + torold["full_toroidal"] - orig["full_toroidal"]
        old0, co = split_normal_mass(ell[at], old_mass, N[:, at])
        pol, _ = read(
            f"longitude-current-poloidal-energy-and-compact-flux-L{band}-q{q}",
            [
                "degrees",
                "orders",
                "normal",
                "zero_normal_mutual",
                "zero_normal_self",
                "source_mutual",
                "source_self",
                "compact_poloidal_flux",
            ],
        )
        np.testing.assert_array_equal(pol["degrees"], ell[at])
        np.testing.assert_array_equal(pol["orders"], az[at])
        _, cn = split_normal_mass(ell[at], np.zeros((16, 16)), pol["normal"])
        normal_rate = matched["analytic_normal_rate"][:, at].reshape(-1)
        cross = native["mutual"] + pol["zero_normal_mutual"].sum(axis=0)
        wn = native["self_work"] + pol["zero_normal_self"].sum(axis=0)
        full = np.block([[old0, cross.T], [cross, wn]])
        rhs = np.r_[-0.2 * h["unit_drive"][ix] - co @ normal_rate, -cn @ normal_rate]
        Fnorm = Fn[:, :, at].reshape(len(ids), -1)
        # Use the same 250-km perimeters before and after enrichment.
        Fold = old_flux - Fnorm @ N[:, at].reshape(-1, 103)
        Fnew = native["perimeter"][ids] + pol["compact_poloidal_flux"].sum(axis=0)[ids]
        F = np.column_stack((Fold, Fnew))
        fixed = Fnorm @ normal_rate
        kept_old = np.setdiff1d(np.arange(103), [33, 34, 35] if band == 128 else [33, 34, 35, 36])
        allrates = []
        for order in [0, 1, 2, 3, 4, 6, 8]:
            keep = np.r_[kept_old, 103 + np.arange(2 * order)]
            H = full[np.ix_(keep, keep)]
            scale = np.sqrt(H.diagonal())
            M = H / np.outer(scale, scale)
            mine = float(eigvalsh(M, subset_by_index=[0, 0])[0])
            if mine <= 0:
                raise ArithmeticError(f"Nonpositive independent current energy: {mine}")
            rates = np.zeros(119)
            # Use the measured mass, as in the actual evolution. One
            # triangle alone gives different ill-conditioned modes.
            rates[keep] = solve(M, rhs[keep] / scale, assume_a="gen") / scale
            independent = unit * (F @ rates + fixed)
            weak = unit * (full @ rates - rhs)
            # Test old field by integrating the actual added currents;
            # source_mutual uses curl(new), not the old mass equation.
            measured = unit * (
                (native["mutual"] + pol["source_mutual"].sum(axis=0)) @ rates[:103]
                + (native["gradient_self"] + pol["source_self"].sum(axis=0)) @ rates[103:]
                + cn @ normal_rate
            )
            energy_res = (H @ rates[keep] - rhs[keep]) / scale
            row = dict(
                band=band,
                longitude_order=order,
                retained_RMS_mV=float(np.linalg.norm(independent[:5]) / np.sqrt(5)),
                withheld_RMS_mV=float(np.linalg.norm(independent[5:]) / np.sqrt(3)),
                eight_signed_mV=independent.tolist(),
                longitude_weak_mV=weak[103:].tolist(),
                longitude_measurement_mV=measured.tolist(),
                min_scaled_current_energy=mine,
                relative_equations=float(
                    np.linalg.norm(energy_res) / np.linalg.norm(rhs[keep] / scale)
                ),
            )
            if band == 192 and order == 0:
                reference = next(
                    r
                    for r in meta("joint-two-by-two-toroidal-switch")["rows"]
                    if r["energy"] == r["observer"] == tor and r["added"] == 15
                )
                row["original_eight_replay_max_mV"] = float(
                    max(abs(independent - reference["signed_mV"]))
                )
                triangular = solve(M, rhs[keep] / scale, assume_a="pos") / scale
                replay = unit * (F[:, keep] @ triangular + fixed)
                row["one_triangle_vs_full_eight_max_mV"] = float(max(abs(replay - independent)))
                np.testing.assert_allclose(replay, reference["signed_mV"], rtol=5e-6, atol=4e-5)
            allrates.append(rates)
            rows.append(row)
        save[f"B{band}_current_rates"] = np.stack(allrates)
        save[f"B{band}_remaining_mass"] = full
        save[f"B{band}_normal_coupling"] = cn
        save[f"B{band}_known_normal_rate"] = normal_rate
        save[f"B{band}_switch_rhs"] = rhs
        save[f"B{band}_compact_zero_normal_flux"] = F
        save[f"B{band}_known_normal_flux"] = fixed
    # Independently observed original time-dependent histories: replace
    # only their truncated toroidal flux by the native field functional.
    original, om = read(
        "actual-radial-and-angular-induced-field-sources-for-independent-loops", ["rate_mixed"]
    )
    history, em = read(
        "closed-FAC-independent-magnetic-and-electric-work-L128-r96-q36",
        ["flux_by_degree_mV", "electric_mV"],
    )
    assert om["trajectory_sha256"] == em["trajectory_sha256"]
    sh = history["flux_by_degree_mV"].sum(axis=0)
    bank_flux = unit * native["mutual"] @ original["rate_mixed"]
    true = bank_flux + sh[1:].sum(axis=0) + history["electric_mV"]
    save.update(
        physical_longitude_on_original_histories_mV=true,
        native_minus_SH128_toroidal_mV=bank_flux - sh[0],
    )
    with output.with_suffix(".npz").open("xb") as fp:
        np.savez_compressed(fp, **save)
    with output.with_suffix(".npz").open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    with output.open("x") as fp:
        json.dump(
            dict(
                scope=__doc__,
                rule=tor,
                shell_checks=cal,
                geometry_sha256=gh,
                original_dynamic_hashes=om["trajectory_sha256"],
                original_dynamic_columns=om["columns"],
                signed_longitude_on_original_histories_mV=true.tolist(),
                circuits=[tmeta["circuits"][i] for i in ids],
                sha256=digest,
                rows=rows,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
    print(
        [(r["band"], r["longitude_order"], round(r["withheld_RMS_mV"], 4)) for r in rows],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("toroidal_rule")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    evaluate(a.case, a.cache, a.toroidal_rule, a.output)
