"""Compare global-current re-solves on the same physical observables."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from longitude_trajectory_fields import observed_history, physical_history, step_response_columns
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def compare(folder, output, *, periodic=False):
    """Cross both assemblies and keep the signed circuit terms."""
    pr = {}

    def read(stem, keys):
        return read_arrays(folder / (stem + "-20261119.npz"), pr, keys=keys)

    def report(stem):
        p = folder / (stem + "-20261119.json")
        raw = p.read_bytes()
        pr[str(p)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    ref, rm = read(
        "five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640", ["signed"]
    )
    prefix = "periodic-FAC-m9-16-" if periodic else "global-meridional-3x3-"
    parent_prefix = "global-meridional-3x3-" if periodic else "local-8x32-"
    middle = ("through_10", "through_12") if periodic else ("apex", "longitude")
    if periodic:
        calibration, _ = read(
            prefix + "coupled-k64-m80-fine", ["old_current_ids", "added_current_ids", "flux"]
        )
        calibrated_ids = np.r_[calibration["old_current_ids"], calibration["added_current_ids"]]
    corners = []
    for tag in ("k48-m48", "k64-m80"):
        nt, _ = read(prefix + "native-shell-work-" + tag, ["perimeter"])
        for source in ("coarse", "fine"):
            which = tag + "-" + source
            hist = folder / (prefix + "coupled-" + which + "-20261119.npz")
            s, m = observed_history(folder, hist, pr)
            unit = 1e3 * m["units"]["magnetic_scale_T"] * m["units"]["reference_radius_m"] ** 2
            if periodic:
                parent, parent_meta = read(
                    parent_prefix + "coupled-" + which, ["all_paired_finite"]
                )
                assert parent_meta["sha256"] == m["parent"]
                parent_finite = parent["all_paired_finite"]
            else:
                tagref = next(
                    i
                    for i, z in enumerate(rm["rows"])
                    if (z["shell"], z["source"], z["case"]) == (tag, source, "u8_v32_paired")
                )
                assert rm["rows"][tagref]["trajectory"] == m["parent"]
                parent_finite = ref["signed"][tagref]
            np.testing.assert_allclose(s["original_finite"], parent_finite, rtol=0, atol=3e-5)
            r = report(prefix + "independent-ribbons-" + which)
            bounds = report(prefix + "independent-boundaries-currents-" + which)
            energy = report(prefix + "independent-energy-" + which)
            own = report(prefix + "individual-physical-work-" + which)
            for obs in (r, bounds, energy):
                assert (
                    obs["trajectory_sha256"] == m["sha256"]
                    and obs["geometry_sha256"] == m["geometry_sha256"]
                )
                assert obs["times_s"] == s["times"].tolist()
            assert (
                own["rows"][-1]["trajectory"] == m["sha256"]
                and own["rows"][-2]["trajectory"] == m["parent"]
            )
            assert len(energy["cases"][0]["field_measurements"]) == 2
            cases = []
            for label in ("original", *middle, "all_currents", "all_paired"):
                h = physical_history(s, label)
                X, V, _, duration = step_response_columns(h, m)
                e = unit * (s["voltage"] @ X) * duration
                f = unit * (s["flux"] @ V) * duration
                val = s[label + "_finite"]
                np.testing.assert_allclose(e + f, val, rtol=2e-7, atol=5e-6)
                # Change only the added toroidal fluxes. A_r samples
                # the traced legs; shell Poisson uses no A_r harmonics.
                alternate = []
                for measure in ("coarse", "fine"):
                    sh, sm = read(
                        prefix + "independent-SH-radial-current-flux-" + measure,
                        ["toroidal_flux_by_degree"],
                    )
                    assert (
                        sm["geometry_sha256"] == m["geometry_sha256"]
                        and sm["bundles"] == rm["bundles"]
                    )
                    correction = (
                        unit
                        * (
                            (sh["toroidal_flux_by_degree"].sum(1) - nt["perimeter"][-5:])
                            @ V[s["added_current_ids"]]
                        )
                        * duration
                    )
                    alternate.append(correction.tolist())
                cases.append(
                    dict(
                        case=label,
                        imbalance=val.tolist(),
                        electric=e.tolist(),
                        flux_rate_or_change=f.tolist(),
                        radial_vector_potential_minus_native=alternate,
                    )
                )
                if periodic:
                    ids = np.r_[s["old_current_ids"], s["added_current_ids"]]
                    np.testing.assert_array_equal(ids, calibrated_ids)
                    # Same calibrated observation on every PHYSICAL
                    # current. The free potentials keep their own
                    # coefficients and the common harmonic path moments.
                    change = (
                        unit
                        * ((calibration["flux"][:, ids] - s["flux"][:, ids]) @ V[ids])
                        * duration
                    )
                    cases[-1]["fixed_current_observation"] = (val + change).tolist()
                    cases[-1]["total_imbalance_after_step"] = (
                        val[:, 1:] + val[:, :1] * duration[1:]
                    ).tolist()
            parent_r = report(parent_prefix + "independent-ribbons-" + which)
            assert parent_r["trajectory_sha256"] == m["parent"] and parent_r["paths"] == r["paths"]
            corners.append(
                dict(
                    shell=tag,
                    source=source,
                    trajectory=m["sha256"],
                    parent=m["parent"],
                    cases=cases,
                    thin_and_wide_rms=r["rows"][-1]["induced_RMS_mV_then_mWb"],
                    parent_thin_and_wide_rms=parent_r["rows"][-1]["induced_RMS_mV_then_mWb"],
                    individual_current_tests=own["rows"],
                    surface_and_volume=bounds["rows"][0],
                    energy=energy["cases"][0],
                    shell_controls=m["shell_controls"],
                )
            )
            if periodic:
                joint = report(prefix + "joint-" + which)
                assert (
                    joint["full_space_history"] == m["sha256"] and joint["parent"] == m["parent"]
                )
                corners[-1]["joint_spatial_refinement"] = joint["rows"]
                stem = "redistribute_3_periodic_16_q64_"
                terms, jm = read(prefix + "joint-" + which, [stem + "electric", stem + "magnetic"])
                assert jm["full_space_history"] == m["sha256"]
                e, f = (terms[stem + name] for name in ("electric", "magnetic"))
                paths = joint["paths"]
                groups = {
                    "closed_sharp": [
                        i for i, path in enumerate(paths[:12]) if path[0] == "closed"
                    ],
                    "upper_connected_sharp": [
                        i for i, path in enumerate(paths[:12]) if path[0] == "cap"
                    ],
                    "three_wide": [12, 13, 14],
                    "remote_100_km": [18],
                    "remote_250_km": [19],
                }
                scales = {}
                for group, indices in groups.items():
                    a, b = e[indices], f[indices]
                    electric, magnetic, imbalance = (
                        np.sqrt(np.mean(v**2, axis=0)) for v in (a, b, a + b)
                    )
                    scale = (electric + magnetic) / 2
                    relative = [
                        float(v / z) if z > 0 else None
                        for v, z in zip(imbalance, scale, strict=True)
                    ]
                    if group != "upper_connected_sharp":
                        # An ideal closed circuit has no induced voltage
                        # at 0+. Its own error is not a reference scale.
                        relative[1] = None
                    scales[group] = dict(
                        electric_RMS=electric.tolist(),
                        magnetic_RMS=magnetic.tolist(),
                        residual_RMS=imbalance.tolist(),
                        relative_to_mean_term_RMS=relative,
                    )
                corners[-1]["physical_scales"] = scales
    whole = report(prefix + "direct-lower-R640-k64-m80-fine")
    fixed = report(prefix + "all-boundary-rates-k64-m80-fine")
    assert (
        whole["rows"][0]["trajectory"] == fixed["trajectory_sha256"] == corners[-1]["trajectory"]
    )
    data = dict(
        scope=__doc__,
        geometry_sha256=rm["geometry_sha256"],
        bundles=rm["bundles"],
        columns="Steady; 0+, 0.5, 5, 20 s in mV; three time-integrated balances in mWb.",
        corners=corners,
        direct_lower_sheet=whole["rows"][0],
        frozen_boundary_rates=fixed["rows"],
        provenance=pr,
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    if periodic:
        direct = report(prefix + "lower-leg-image-k64-m80-fine")
        time = report(prefix + "independent-time-k64-m80-fine")
        for measurement in (direct, time):
            assert measurement["trajectory_sha256"] == corners[-1]["trajectory"]
        native = report(prefix + "native-toroidal-ribbons-k64-m80-fine")
        drive = report(prefix + "closed-drive-overlap-k64-m80-fine")
        geometry = report("five-finite-circuits-independent-IGRF-geometry")
        assert geometry["geometry_sha256"] == rm["geometry_sha256"]
        for measurement in (native, drive):
            assert measurement["trajectory_sha256"] == corners[-1]["trajectory"]
        data.update(
            lower_image=direct["rows"],
            independent_time=time["rows"],
            independent_toroidal=native["rows"],
            closed_drive_overlap=drive["rows"],
            finite_circuit_geometry=[
                {
                    k: v
                    for k, v in entry.items()
                    if k.startswith("maximum_") or k in ("section", "method")
                }
                for entry in geometry["results"]
            ],
        )
    with output.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    val = np.asarray(
        [[np.asarray(case["imbalance"])[-2:, 2] for case in co["cases"]] for co in corners]
    )
    x = np.arange(5)
    colors = ("#3466a2", "#a94a27")
    for j, (label, marker) in enumerate((("100 km", "o"), ("250 km", "s"))):
        a.vlines(
            x, val[:, :, j].min(0), val[:, :, j].max(0), color=colors[j], linewidth=3, alpha=0.4
        )
        a.plot(x, val[-1, :, j], color=colors[j], marker=marker, label=label)
    a.set_xticks(
        x,
        [
            "through 8" if periodic else "original",
            "through 10" if periodic else "+ apex\norders",
            "through 12" if periodic else "+ longitude\norders",
            "through 16\ncurrents only" if periodic else "+ all\ncurrents",
            "through 16\nand potentials" if periodic else "+ all and\npotentials",
        ],
        fontsize=8,
    )
    a.set_title("A   Two distant finite circuits", loc="left", fontsize=11)
    a.set_ylabel("Signed Faraday imbalance at 0.5 s (mV)")
    a.legend(frameon=False, ncol=2)
    last = corners[-1]
    names = [
        "3 other 250 km (RMS)",
        "12 thin paths (RMS)",
        "Distant 100 km (absolute)",
        "Distant 250 km (absolute)",
    ]

    def group(r, v):
        return [r["wide"][1], r["twelve"][1], *abs(v)]

    prev = group(last["parent_thin_and_wide_rms"], val[-1, 0])
    curr = group(last["thin_and_wide_rms"], val[-1, -1])
    y = np.arange(4)
    b.hlines(y, prev, curr, color="#a6aeb0", lw=2)
    b.plot(
        prev,
        y,
        "o",
        mfc="white",
        mec=colors[0],
        label="157 currents" if periodic else "144 currents",
    )
    b.plot(
        curr,
        y,
        "s",
        color=colors[1],
        label="173 + potential partners" if periodic else "157 + potential partners",
    )
    b.set_yticks(y, names, fontsize=8)
    b.set_ylim(3.6, -0.6)
    b.set_title("B   Withheld paths, same trajectory", loc="left", fontsize=11)
    b.set_xlabel("Faraday imbalance at 0.5 s (mV)")
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.52, -0.34), ncol=2, fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    plt.close(fig)
    if periodic:
        plot_physical_checks(
            folder, data, output.with_stem(output.stem + "-physical").with_suffix(".png")
        )


def plot_physical_checks(folder, result, output):
    """Show temporal, spatial and energy checks on one history."""
    last = result["corners"][-1]
    case = last["cases"][-1]
    prefix = "periodic-FAC-m9-16-independent-boundaries-currents-k64-m80-fine-20261119"
    p, pm = read_arrays(folder / (prefix + ".npz"), {}, keys=["both_patch_induced"])
    assert pm["trajectory_sha256"] == last["trajectory"]
    t = np.asarray(pm["times_s"])
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.1), layout="constrained")
    a, b, c = ax
    for path, label, marker in ((3, "100 km", "o"), (4, "250 km", "s")):
        a.plot(t, case["imbalance"][path][1:5], marker=marker, label=label)
    a.axhline(0, color="0.6", lw=0.7)
    a.set_xscale("symlog", linthresh=0.5)
    a.set_xticks(t, ["0+", "0.5", "5", "20"])
    a.set_xlim(-0.035, 24)
    a.set(
        xlabel="Time after step (s)",
        ylabel="Induced imbalance (mV)",
        title="A   Remote closed circuits",
    )
    a.legend(frameon=False)
    patches = pm["patches"]
    u = np.array([np.mean(i["apex_bounds"]) for i in patches])
    upper = np.array([i["side"] == "upper" for i in patches])
    r = 1e9 * p["both_patch_induced"][:, 1] / np.asarray(pm["area_m2"])
    for name, at, marker in (("Ionosphere", ~upper, "o"), ("Upper boundary", upper, "x")):
        b.scatter(u[at], r[at], s=24, marker=marker, label=name, alpha=0.8)
    b.axvline(OUTER, color="0.55", lw=0.8, ls=":", label="Separator apex")
    b.set(
        xlabel="Patch midpoint in apex radius ($R_0$)",
        ylabel="Signed flux-rate error / area (nT/s)",
        title="B   52 patches at 0.5 s",
    )
    b.legend(frameon=False, fontsize=8)
    energy = last["energy"]
    for i, measure in enumerate(energy["field_measurements"]):
        c.plot(
            np.arange(3),
            measure["imbalance_J"],
            marker=("o", "s")[i],
            linestyle=("--", "-")[i],
            label=("Coarse", "Fine")[i] + " field integral",
        )
    c.axhline(0, color="0.6", lw=0.7)
    c.set_xticks(np.arange(3), ["0–0.5", "0.5–5", "5–20"])
    c.set(
        xlabel="Integration interval (s)",
        ylabel="Field-energy change + outward work (J)",
        title="C   Full magnetic budget",
    )
    c.legend(frameon=False, fontsize=8)
    for cell in ax:
        cell.spines[["top", "right"]].set_visible(False)
        cell.grid(alpha=0.15)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--periodic", action="store_true", help="Compare the nested periodic FAC trials."
    )
    a = p.parse_args()
    compare(a.folder, a.output, periodic=a.periodic)
