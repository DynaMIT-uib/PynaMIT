"""Refine FAC redistribution and apex-integrated modes together.

The low/high meridional spaces are the existing (2,2)/(3,3) spaces,
including the same cap currents, separating sheets and local returns.
Extend the independent periodic FAC family through 8, 10, 12 and 16.
Each current has its own free magnetic-potential partner span; none of
the twenty observing circuits supplies a condition to the evolution.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from local_current_convergence import restrict_form
from longitude_trajectory_fields import observed_history, physical_history, step_response_columns
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.solve_coupled_current_potential import equilibrated_load_step


def compare(folder, history, ribbons, output, *, cap_refinement=False):
    """Re-equilibrate at fixed loads before each independent step."""
    pr = {}
    s, meta = observed_history(folder, history, pr)
    parent, pm = read_arrays(
        folder / meta["parent_file"], pr, keys=["parent_retained", "original_finite"]
    )
    assert pm["sha256"] == meta["parent"] and meta["longitude_order"] == 16
    paths, obs = read_arrays(ribbons, pr)
    assert obs["trajectory_sha256"] == meta["sha256"]
    _, geom = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz", pr, keys=["orders"]
    )
    assert geom["geometry_sha256"] == meta["geometry_sha256"]
    if cap_refinement:
        # These are 30 normalized physical bundles (two caps, three
        # envelopes and five longitude phases), minus ONE common
        # reference bundle to conserve net FAC. Every retained
        # difference is therefore balanced, even on a coarse trial.
        cap, cm = read_arrays(
            folder
            / "coupled-broad-upper-connected-current-trial-and-parent-equations-20261118.npz",
            pr,
            keys=["pattern_spec"],
        )
        assert cm["geometry_sha256"] == meta["geometry_sha256"]
        phases = cap["pattern_spec"][:, -1]
        np.testing.assert_array_equal(phases, [i["phase"] for i in cm["spec"]])
        cap_ids = s["current_ids"][54:83]
        assert len(cap_ids) == len(phases) - 1 and phases[0] == 0
    unit = meta["units"]["magnetic_scale_T"] * meta["units"]["reference_radius_m"] ** 2
    n = s["added_current_ids"][0]
    cases = []
    arrays = dict(times=s["times"])
    for order, label in [
        (8, "original"),
        (10, "through_10"),
        (12, "through_12"),
        (16, "all_paired"),
    ]:
        T = s[label + "_transform"]
        for meridional, cap_order in (
            [(3, k) for k in (-1, 0, 1, 2)] if cap_refinement else [(2, 2), (3, 2)]
        ):
            case = (
                f"cap_{cap_order}_periodic_{order}"
                if cap_refinement
                else f"redistribute_{meridional}_periodic_{order}"
            )
            keep = s["parent_retained"] if meridional == 3 else parent["parent_retained"]
            if cap_refinement:
                omit = cap_ids[phases[1:] > 2 * cap_order]
                keep = np.setdiff1d(keep, omit)
            if meridional == 3 and cap_order == 2:
                # These four coupled histories are already on disk.
                state = physical_history(s, label)
            else:
                H = restrict_form(s["mass"], n, keep, T)
                W = restrict_form(s["work"], n, keep, T)
                drive = np.r_[s["unit_drive"][keep], T.T @ s["unit_drive"][n:]]
                values = equilibrated_load_step(
                    H, W, drive, s["times"], drive_scale=meta["drive_scale"]
                )
                trial = dict(s, parent_retained=keep, trial_transform=T)
                for field, value in zip(
                    ("state", "rate", "mean", "pre_rate"), values, strict=True
                ):
                    arrays[case + "_" + field] = value
                    trial["trial_" + field] = value
                state = physical_history(trial, "trial")
            arrays[case + "_parent_indices"] = keep
            X, V, amplitude, duration = step_response_columns(state, meta)
            for q in (48, 64):
                E = np.vstack((paths[f"q{q}_electric_V"], unit * s["voltage"]))
                F = np.vstack((paths[f"q{q}_flux_Wb"], unit * s["flux"]))
                drive = np.r_[paths[f"q{q}_drive_V"], np.zeros(5)]
                e = 1e3 * (E @ X + drive[:, None] * amplitude) * duration
                f = 1e3 * (F @ V) * duration
                arrays[f"{case}_q{q}_electric"] = e
                arrays[f"{case}_q{q}_magnetic"] = f
            residual = e + f
            if meridional == 3 and cap_order == 2:
                np.testing.assert_allclose(
                    residual[-5:], s[label + "_finite"], rtol=3e-7, atol=5e-6
                )
            elif meridional == 2 and order == 8:
                np.testing.assert_allclose(
                    residual[-5:], parent["original_finite"], rtol=0, atol=3e-5
                )
            if meridional == 3 and cap_order == 2 and order == 16:
                np.testing.assert_allclose(residual[:15, 1:], paths["both_q64_induced"], atol=5e-6)
            cases.append(
                dict(
                    case=case,
                    meridional=meridional,
                    periodic=order,
                    broad_cap_order=cap_order,
                    switch_mV=residual[:, 1].tolist(),
                    half_second_mV=residual[:, 2].tolist(),
                )
            )
            print(case, "switch and 0.5 s (mV)", residual[-2:, 1:3].tolist(), flush=True)
    write_packet(
        output,
        arrays,
        dict(
            scope=(
                "Vary regular upper-connected currents independently of closed periodic FAC. "
                "All old separating sheets, baseline currents, the (3,3) closed returns and "
                "the independent parent boundary potentials remain free. Cap order -1 omits "
                "only the broad family. Every restricted trajectory is re-equilibrated."
                if cap_refinement
                else __doc__
            ),
            geometry_sha256=meta["geometry_sha256"],
            full_space_history=meta["sha256"],
            parent=meta["parent"],
            source=meta["source"],
            shell=meta["tag"],
            paths=obs["paths"],
            bundles=geom["bundles"],
            rows=cases,
            columns="Steady; induced at 0+, 0.5, 5, 20 s (mV); three induced interval integrals (mWb).",
            observations="12 sharp + 3 broad fixed paths, followed by 5 finite closed circuits. For the five, the current magnetic flux rule follows the trajectory.",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "history", "ribbons", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--cap", action="store_true", help="Cross cap and closed longitude orders.")
    a = p.parse_args()
    compare(a.folder, a.history, a.ribbons, a.output, cap_refinement=a.cap)
