"""Verify the exact-step trajectory by independent implicit time steps.

Differentiate the constant-load equation once. After the jump the
magnetic rate v satisfies H v' + W v = 0 with H v(0+) = −delta_f.
Integrate v to obtain displacement and integrate displacement once
more for interval electric work. No equilibrium subtraction, matrix
exponential, eigenvectors or time difference of a magnetic state is
needed. This is a diagnostic integrator, not a new model option.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from longitude_trajectory_fields import observed_history, step_response_columns
from scipy.linalg import cholesky, lu_factor, lu_solve, solve, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def rate_step(H, W, forcing, times, steps):
    """Apply second-order, L-stable, diagonally implicit Runge–Kutta."""
    gamma = 1 - 1 / np.sqrt(2)
    v = solve(H, forcing)
    y = np.zeros_like(v)
    yy, vv, integrals = [y], [v], []
    for delta in np.diff(times):
        h = delta / steps
        factor = lu_factor(H + gamma * h * W)
        area = np.zeros_like(y)
        for _ in range(steps):
            hv = H @ v
            first = lu_solve(factor, hv)
            second = lu_solve(factor, hv - (1 - gamma) * h * (W @ first))
            intermediate = y + gamma * h * first
            y = y + h * ((1 - gamma) * first + gamma * second)
            area += h * ((1 - gamma) * intermediate + gamma * y)
            v = second
        yy.append(y)
        vv.append(v)
        integrals.append(area)
    return tuple(np.column_stack(q) for q in (yy, vv, integrals))


def measure(folder, path, ribbons, destination, steps):
    """Check physical voltages and fluxes on the exact same history."""
    # Verify the time rule and both integrals on an analytic decay.
    tcheck = np.array([0, 0.5, 2.0])
    exact = np.exp(-tcheck)
    expected = (1 - exact, exact, np.diff(tcheck + exact))
    errors = []
    for n in (8, 16, 32):
        actual = rate_step(np.eye(1), np.eye(1), np.ones(1), tcheck, n)
        errors.append(
            [float(np.max(abs(a[0] - b))) for a, b in zip(actual, expected, strict=True)]
        )
    assert np.min(np.array(errors[:-1]) / np.array(errors[1:])) > 3.6
    pr = {}
    s, tr = observed_history(folder, path, pr)
    a, rm = read_arrays(
        ribbons,
        pr,
        keys=[
            "q64_flux_Wb",
            "q64_electric_V",
            "q64_drive_V",
            "both_q64_induced",
            "both_q64_electric",
            "both_q64_magnetic",
        ],
    )
    assert tr["sha256"] == rm["trajectory_sha256"]
    ix = s["both_retained"]
    scale = np.sqrt(s["mass"][ix, ix])
    H = s["mass"][np.ix_(ix, ix)] / np.outer(scale, scale)
    W = s["work"][np.ix_(ix, ix)] / np.outer(scale, scale)
    da = tr["drive_scale"] - 1
    forcing = -da * s["unit_drive"][ix] / scale
    t = s["times"]
    dt = np.diff(t)
    duration = np.r_[np.ones(len(t)), dt]
    E = a["q64_electric_V"][:, ix] / scale
    F = a["q64_flux_Wb"][:, ix] / scale
    drive = a["q64_drive_V"]
    ref = a["both_q64_induced"]
    eref, fref = (
        a["both_q64_" + term][:, 1:] - a["both_q64_" + term][:, :1] * duration
        for term in ("electric", "magnetic")
    )
    if "added_current_ids" in s:
        # These five circuits close on the ionosphere, with no imposed
        # external voltage. Observe them on the same evolution.
        unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
        E = np.vstack((E, unit * s["voltage"][:, ix] / scale))
        F = np.vstack((F, unit * s["flux"][:, ix] / scale))
        drive = np.r_[drive, np.zeros(len(s["flux"]))]
        X, V, _, _ = step_response_columns(s, tr)
        eref = np.vstack((eref, 1e3 * unit * (s["voltage"] @ X[:, 1:]) * duration))
        fref = np.vstack((fref, 1e3 * unit * (s["flux"] @ V[:, 1:]) * duration))
        ref = np.vstack((ref, s["all_paired_finite"][:, 1:]))
    np.testing.assert_allclose(eref + fref, ref, atol=5e-6, rtol=2e-7)
    # Change only coordinates. Keep the full nonsymmetric measured H;
    # do not replace it by the identity or truncate its weak modes.
    L = cholesky((H + H.T) / 2, lower=True)
    T = solve_triangular(L.T, np.eye(len(H)), lower=False)
    H, W, forcing = T.T @ H @ T, T.T @ W @ T, T.T @ forcing
    E, F = E @ T, F @ T
    rows = []
    save = dict(exponential_mV_then_mWb=ref, exponential_electric=eref, exponential_flux=fref)
    for n in steps:
        y, v, area = rate_step(H, W, forcing, t, n)
        flux = 1e3 * F @ np.column_stack((v, np.diff(y, axis=1)))
        electric = 1e3 * (E @ np.column_stack((y, area)) + da * drive[:, None] * duration)
        difference = flux + electric - ref
        row = dict(
            steps_per_interval=n,
            max_twelve_difference_mV_then_mWb=abs(difference[:12]).max(axis=0).tolist(),
            max_three_difference_mV_then_mWb=abs(difference[12:15]).max(axis=0).tolist(),
            wide_RMS_mV_then_mWb=np.sqrt(np.mean((flux + electric)[12:15] ** 2, axis=0)).tolist(),
            max_electric_difference_mV_then_mWb=abs(electric - eref).max(axis=0).tolist(),
            max_flux_difference_mV_then_mWb=abs(flux - fref).max(axis=0).tolist(),
        )
        if len(ref) > 15:
            row["max_five_finite_difference_mV_then_mWb"] = (
                abs(difference[15:]).max(axis=0).tolist()
            )
        save[f"n{n}_flux_mV_then_mWb"] = flux
        save[f"n{n}_electric_mV_then_mWb"] = electric
        rows.append(row)
        print(n, row["max_three_difference_mV_then_mWb"], flush=True)
    write_packet(
        destination,
        save,
        dict(
            scope=__doc__,
            trajectory_sha256=tr["sha256"],
            geometry_sha256=tr["geometry_sha256"],
            times_s=t.tolist(),
            rows=rows,
            manufactured_errors=errors,
            coordinates="Cholesky energy coordinates; full raw mass and Hall work retained",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for p in ("folder", "history", "ribbons", "output"):
        parser.add_argument(p, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, default=[24, 48, 96])
    a = parser.parse_args()
    measure(a.folder, a.history, a.ribbons, a.output, a.steps)
