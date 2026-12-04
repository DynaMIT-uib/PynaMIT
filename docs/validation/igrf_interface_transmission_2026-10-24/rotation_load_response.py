"""Test twenty Faraday circuits under three independent upper drives.

Each axis changes the upper drive from the same physical equilibrium.
Linearity gives the worst signed-error magnitude over unit rotation
axes as the Euclidean norm of the three signed measurements. It is not
a bound for arbitrary upper fields or for unresolved magnetic modes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from local_current_convergence import restrict_form
from physical_ribbon_time_control import rate_step
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import igrf_snapshot, load_tube_geometry, read_arrays
from scripts.tools.solve_coupled_current_potential import magnetic_step


def compare(folder, history, ribbons, forces, output):
    """Re-solve the same fields and independently measure E and flux."""
    pr = {}
    s, m = read_arrays(history, pr)
    obs, om = read_arrays(ribbons, pr)
    _, wm = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz", pr, keys=[]
    )
    assert m["sha256"] == om["trajectory_sha256"] and not m["steady_only"]
    assert wm["geometry_sha256"] == m["geometry_sha256"]
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    pr[str(cfg)] = hashlib.sha256(cfg.read_bytes()).hexdigest()
    cm = json.loads(cfg.read_bytes())
    path = Path(cm["geometry"])
    with path.open("rb") as stream:
        pr[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(path)] == cm["geometry_sha256"] == om["geometry_sha256"] == m["geometry_sha256"]
    assert not np.any(s["q9_lower_drive"])
    u = m["units"]
    unit = u["magnetic_scale_T"] * u["reference_radius_m"] ** 2
    source = []
    for path in forces:
        a, am = read_arrays(path, pr)
        assert am["geometry_sha256"] == m["geometry_sha256"] and am["axes"] == ["x", "y", "z"]
        n = len(a["orders"])
        assert n == 624 and max(a["degrees"]) == 24
        for k, h in (("native_direct", "harmonic_direct"), ("native_parts", "harmonic")):
            f = np.zeros((2, len(s["unit_drive"]), 3))
            f[:, :83] = a[k]
            # Higher free modes have exactly zero work for this driver.
            f[1, 88 + n : 88 + 2 * n] = a[h][1]
            source.append(f)
    f = source[-1]
    assembly_error = np.linalg.norm(f.sum(0)[:, 2] - s["q9_upper_drive"]) / np.linalg.norm(
        s["q9_upper_drive"]
    )
    assert assembly_error < 1e-10
    # Upper-connected circuits have an imposed upper-arc voltage.
    # Closed ones do not. Keep this separate from the magnetic flux.
    geo = load_tube_geometry(Path(cm["geometry"]))
    field = igrf_snapshot()
    knots = observation_knots(cm["options"])
    arcs = []
    for q in (24, 48):
        D = np.zeros((20, 3))
        for i, (region, leg, _, _, ub, vb) in enumerate(om["paths"][:12]):
            if region == "cap":
                loop = ribbon_paths(geo, region, leg, ub, vb, knots, order=q)[0]
                for upper, tab, dl in loop:
                    if upper:
                        pt = tab["points"]
                        normal = pt / np.linalg.norm(pt, axis=1)[:, None]
                        B = field(pt)[0]
                        # Use the full -v x B, independent of the
                        # tangential identity used in the load moments.
                        for j, axis in enumerate(np.eye(3)):
                            electric = (
                                -100
                                * np.cross(np.cross(axis, normal), B)
                                / u["reference_radius_m"]
                            )
                            D[i, j] += unit * np.sum(electric * dl)
        arcs.append(D)
    np.testing.assert_allclose(D[:15, 2], obs["q64_drive_V"], rtol=1e-9, atol=1e-8)
    t = s["times"]
    dt = np.diff(t)
    da = m["drive_scale"] - 1
    duration = np.r_[1, np.ones(len(t)), dt]
    E = np.vstack((obs["q64_electric_V"], unit * s["voltage"]))
    F = np.vstack((obs["q64_flux_Wb"], unit * s["flux"]))
    keep, split = s["parent_retained"], s["added_current_ids"][0]
    arrays = dict(
        times=t,
        arc_voltage_V=D,
        arc_rule_difference_V=arcs[1] - arcs[0],
        parent_indices=keep,
        physical_upper_drives=f.sum(0),
    )
    rows = []
    for order, label in [(8, "original"), (12, "through_12"), (16, "all_paired")]:
        T = s[label + "_transform"]
        H = restrict_form(s["mass"], split, keep, T)
        W = restrict_form(s["work"], split, keep, T)

        def columns(a, trial=T):
            return np.column_stack((a[:, keep], a[:, split:] @ trial))

        flux, voltage = columns(F), columns(E)
        source_parts = np.stack([columns(a.T).T for a in f])
        rhs = source_parts.sum(0)
        scale = np.sqrt(np.diag(H))
        h = H / np.outer(scale, scale)
        measure = flux / scale
        adjoint = solve(h.T, measure.T)
        z = adjoint / scale[:, None]
        dual_defect = measure - adjoint.T @ h
        parts = -1e3 * da * (z.T @ source_parts)
        applied = 1e3 * da * D
        quadrature = []
        for other in source:
            delta = columns((other - f).sum(0).T)
            quadrature.append(float(np.max(abs(1e3 * da * (z.T @ delta.T)))))
        traces = []
        key = f"order{order}_"
        arrays[key + "transform"] = T
        arrays[key + "upper_CF_DF_step_mV"] = parts
        steady = s[label + "_state"][:, 0]
        pre = s[label + "_pre_rate"]
        original_drive = columns(s["q9_upper_drive"][None])[0]
        baseline = magnetic_step(H, W, -(W @ steady + original_drive), t)
        for name, val in zip(("state", "rate", "mean", "mean_rate"), baseline, strict=True):
            arrays[key + "reference_" + name] = (
                val + steady[:, None] if name in ("state", "mean") else val
            )
        # The archived score subtracts a *constant* pre-step field.
        # Our induced field subtracts the independently evolved control.
        # Retain the measured reference drift in that comparison.
        ref_x, ref_v, ref_mean, _ = baseline
        drift = (
            1e3
            * (
                voltage @ np.column_stack((ref_x, ref_mean))
                + flux
                @ np.column_stack(
                    (ref_v - pre[:, None], np.diff(ref_x, axis=1) / dt - pre[:, None])
                )
            )
            * duration[1:]
        )
        arrays[key + "reference_drift_mV_then_mWb"] = drift
        replay_error = []
        for j, axis in enumerate("xyz"):
            # Integrate the *difference* from the unchanged run from
            # zero; do not subtract large independently evolved states.
            x, v, mean, _ = magnetic_step(H, W, -da * rhs[:, j], t)
            a = np.column_stack((steady, x, mean))
            b = np.column_stack((pre, v, np.diff(x, axis=1) / dt))
            applied_voltage = np.column_stack(
                (D[:, 2], np.broadcast_to(da * D[:, j, None], (len(D), len(duration) - 1)))
            )
            electric = 1e3 * (voltage @ a + applied_voltage) * duration
            magnetic = 1e3 * (flux @ b) * duration
            for name, val in (
                ("state", arrays[key + "reference_state"] + x),
                ("rate", arrays[key + "reference_rate"] + v),
                ("mean", arrays[key + "reference_mean"] + mean),
                ("pre", pre),
                ("electric", electric),
                ("magnetic", magnetic),
            ):
                arrays[key + axis + "_" + name] = val
            residual = electric + magnetic
            error = residual[:, 1] - (applied[:, j] + parts[:, :, j].sum(0))
            replay_error.append(float(max(abs(error))))
            # F y + da z.T f = (F-z.T H)y + z.T(Hy+da f).
            # Measure both solve defects; cancellation makes a fixed
            # relative tolerance on a nearly zero voltage inappropriate.
            y = scale * v[:, 0]
            ff = da * rhs[:, j] / scale
            primal_defect = h @ y + ff
            assert np.linalg.norm(primal_defect) / np.linalg.norm(ff) < 1e-6
            magnitude = abs(adjoint.T) @ (abs(h) @ abs(y) + abs(ff)) + abs(measure) @ abs(y)
            bound = abs(dual_defect) @ abs(y) + abs(adjoint.T) @ abs(primal_defect)
            assert np.all(
                abs(error) <= 1e3 * (bound + 8 * len(y) * np.finfo(float).eps * magnitude)
            )
            if axis == "z":
                raw = residual.copy()
                raw[:, 1:] += drift
                arrays[key + "z_resolve_minus_archived_finite"] = raw[-5:] - s[label + "_finite"]
                if order == 16:
                    # Replay the identical old states and measurements
                    # before comparing to a separately integrated step.
                    x0 = s[label + "_state"]
                    v0 = s[label + "_rate"]
                    avg0 = s[label + "_mean"]
                    a0 = np.column_stack((x0 - x0[:, :1], avg0 - x0[:, :1]))
                    b0 = np.column_stack(
                        (v0 - pre[:, None], np.diff(x0, axis=1) / dt - pre[:, None])
                    )
                    replay = 1e3 * (voltage @ a0 + da * D[:, 2, None] + flux @ b0) * duration[1:]
                    np.testing.assert_allclose(replay[:15], obs["both_q64_induced"], atol=3e-5)
                    np.testing.assert_allclose(replay[-5:], s[label + "_finite"][:, 1:], atol=3e-5)
                    arrays[key + "independent_z_replay_difference"] = raw[:, 1:] - replay
            traces.append(residual)
        residual = np.stack(traces, axis=-1)
        arrays[key + "residual"] = residual
        controls = []
        if order == 16:
            # Check fresh time integrations on all three actual drives.
            # The same implicit stage factor serves the three RHSs.
            R = solve_triangular(
                cholesky((h + h.T) / 2, lower=True).T, np.eye(len(h)), lower=False
            )
            hh, ww = R.T @ h @ R, R.T @ (W / np.outer(scale, scale)) @ R
            forcing = -da * (R.T @ (rhs / scale[:, None]))
            ev, ff = (voltage / scale) @ R, (flux / scale) @ R
            for steps in (32, 64):
                val, vel, area = [
                    q.reshape(len(h), -1, 3) for q in rate_step(hh, ww, forcing, t, steps)
                ]
                electric = 1e3 * (
                    np.einsum("pi,ita->pta", ev, np.concatenate((val, area), axis=1))
                    + da * duration[None, 1:, None] * D[:, None, :]
                )
                magnetic = 1e3 * np.einsum(
                    "pi,ita->pta", ff, np.concatenate((vel, np.diff(val, axis=1)), axis=1)
                )
                target = residual[:, 1:]
                dE = electric - np.stack(
                    [arrays[key + a + "_electric"][:, 1:] for a in "xyz"], axis=-1
                )
                dB = magnetic - np.stack(
                    [arrays[key + a + "_magnetic"][:, 1:] for a in "xyz"], axis=-1
                )
                diff = electric + magnetic - target
                arrays[f"implicit{steps}_error"] = diff
                controls.append(
                    dict(
                        steps=steps,
                        max_abs_by_time_and_axis=np.max(abs(diff), axis=0).tolist(),
                        max_half_second_electric_mV=abs(dE[:, 1]).max(axis=0).tolist(),
                        max_half_second_magnetic_mV=abs(dB[:, 1]).max(axis=0).tolist(),
                    )
                )
        rows.append(
            dict(
                closed_order=order,
                max_forward_adjoint_replay_mV=replay_error,
                max_independent_z_finite_replay=np.max(
                    abs(arrays[key + "z_resolve_minus_archived_finite"]), axis=0
                ).tolist(),
                independent_time=controls,
                drive_rule_change_max_mV=max(quadrature),
                switch_worst_mV=np.linalg.norm(residual[:, 1], axis=-1).tolist(),
                half_second_worst_mV=np.linalg.norm(residual[:, 2], axis=-1).tolist(),
                remote_switch_axes_mV=residual[-2:, 1].tolist(),
                remote_half_second_axes_mV=residual[-2:, 2].tolist(),
                remote_switch_CF_DF_mV=parts[:, -2:].tolist(),
            )
        )
        print(order, "worst startup (remote mV)", rows[-1]["switch_worst_mV"][-2:], flush=True)
    write_packet(
        output,
        arrays,
        dict(
            scope=__doc__,
            geometry_sha256=m["geometry_sha256"],
            original_z_history=m["sha256"],
            axes=["x", "y", "z"],
            units=u,
            drive_scale=m["drive_scale"],
            paths=om["paths"],
            finite_bundles=wm["bundles"],
            rows=rows,
            original_drive_relative_error=assembly_error,
            provenance=pr,
            columns="Steady; 0+, 0.5, 5, 20 s in mV; three interval balances in mWb.",
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "history", "ribbons", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--drives", nargs=2, type=Path, required=True)
    a = p.parse_args()
    compare(a.folder, a.history, a.ribbons, a.drives, a.output)
