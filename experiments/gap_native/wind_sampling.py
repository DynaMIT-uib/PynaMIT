"""Check the travelling winds, IGRF example and archived Dong winds.

Keep all harmonic cutoffs fixed. For Dong, change only the prepared
wind coefficients in the original response operators. The archived
equations use the 10 s hold, before adding Earth induction.
"""

import gc
import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M
from kompe.grid import gauss_legendre_grid
from scipy.linalg import expm

from experiments.gap_native import mage_forms
from experiments.gap_native.field_balance import RI, RM
from experiments.gap_native.mage_comparison import conventional_setup, neutral_inputs
from pynamit import InputPreparation, Simulation
from pynamit.results.input_fields import evaluate_projected_input
from pynamit.simulation.electrodynamics.induction import induced_Br_time_derivative


def samples(grid, t, sign):
    """Evaluate the paper wind in south and east components, m/s."""
    x = np.cos(np.deg2rad(grid.theta))
    phase = sign * 2 * np.pi * t[:, None] / 180 - np.deg2rad(grid.phi)
    u = 100 * np.sqrt(15 / (8 * np.pi))
    return np.stack([u * (2 * x**2 - 1) * np.cos(phase), u * x * np.sin(phase)])


def trial(side, sign):
    """Check independent points and the final cycle of the example."""
    i = InputPreparation(Nmax=6, Mmax=1, Ncs=side, RI=RI, RM=RM, main_field_B0=3e-5)
    t = np.arange(0, 721, 5)
    g = i.model_grid
    a = np.ones(g.size)
    i.set_conductance(pedersen=5 * a, hall=8 * a, grid=g)
    i.set_neutral_wind(*samples(g, t, sign), grid=g, time=t)
    u = gauss_legendre_grid(12)
    v = evaluate_projected_input(i, "u", t[:36], grid=u, include_derived=False)
    z = np.stack((v["u_theta"], v["u_phi"]))
    err = np.max(abs(z - samples(u, t[:36], sign).transpose(0, 2, 1)))
    ds = Simulation.from_inputs(i).evolve_inductive_gap(
        t[t >= 540],
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=3,
        load_degree=10,
        radial_nodes_per_piece=8,
    )
    means = [
        float(ds[k].integrate("time") / 180) * 1e-9
        for k in ("joule_power", "closed_joule_power", "alfven_power")
    ]
    if err > 1e-9:
        raise ArithmeticError("The fitted example wind changed between samples.")
    return dict(cells=side, direction=sign, max_error_m_s=err, mean_GW=means)


def constant(side):
    """Measure the regular degree-one part of constant components."""
    i = InputPreparation(Nmax=2, Mmax=2, Ncs=side, RI=RI, RM=RM, main_field_B0=3e-5)
    g = i.model_grid
    a = np.ones(g.size)
    i.set_neutral_wind(a * 20, a, grid=g)
    u = gauss_legendre_grid(16)
    v = evaluate_projected_input(i, "u", 0.0, grid=u, include_derived=False)
    z = np.stack((v["u_theta"] / 20, v["u_phi"]))
    f = np.sin(np.deg2rad(u.theta))
    k = (z * f).sum() / (2 * f @ f)
    return dict(cells=side, sine_factor=k, shape_error=abs(z - k * f).max())


def rank(side):
    """Count independent Helmholtz modes on the diagnostic grid."""
    i = InputPreparation(Nmax=16, Mmax=1, Ncs=side, RI=RI, RM=RM, main_field_B0=3e-5)
    g = i.model_grid
    b = i.geometry.poloidal_basis
    v = np.asarray(b.surface_gradient_array(g, persist=False)).reshape(2, g.size, -1)
    M = np.block([[v[0], -v[1]], [v[1], v[0]]])
    return dict(
        cells=side,
        latitudes=len(np.unique(np.round(g.theta, 8))),
        columns=M.shape[1],
        rank=int(np.linalg.matrix_rank(M)),
    )


def fitted_winds(folder, out):
    """Compare the actual 360 input fits on one independent sphere."""
    grid = gauss_legendre_grid(20)
    results = {}
    for side in (28, 20, 14):
        inputs, steps, times = neutral_inputs(folder, 18, 3, side, 1099, 1458)
        np.testing.assert_array_equal(steps, np.arange(1099, 1459))
        if side == 28:
            fine = inputs.input_series.get_entry("E_neutral_wind", times, False)
            np.savez(out / "fit28", **fine)
        f = evaluate_projected_input(
            inputs, "E_neutral_wind", times, grid=grid, include_derived=False
        )
        if side == 28:
            reference = f
        else:
            results[side] = {}
            for key, field in f.items():
                a = grid.area_weights @ ((field - reference[key]) ** 2)
                b = grid.area_weights @ (reference[key] ** 2)
                results[side][key] = dict(
                    relative_rms=np.sqrt(a.sum() / b.sum()), worst_snapshot=np.sqrt((a / b).max())
                )
        del inputs, f
        gc.collect()
    return results


def magnetic(folder, base, out, first):
    """Change only the wind in each held response."""
    with np.load(base / f"feedback-load-{first}.npz") as data:
        f = data["f"]
        labels = data["steps"]
    last = int(labels[-1]) + 1
    with np.load(out / "fit28.npz") as a:
        fine = dict(a)
    sim, basis, steps, times = conventional_setup(folder, 18, 3, 14, 42, first, last)
    np.testing.assert_array_equal(steps[:-1], labels)
    series = sim.inputs.input_series
    delta = []
    gc.collect()
    for index, time in enumerate(times[:-1]):
        response = sim.response_at_time(time)
        gc.collect()
        inputs = {}
        for k in series.datasets:
            if k != "conductance":
                inputs.update(series.get_entry(k, time, False, fill_value=0))
        E, _ = response.solve_noninductive_response(**inputs)
        empty = np.zeros(len(basis.n))
        old = induced_Br_time_derivative(response, empty, E)
        np.testing.assert_allclose(old, f[index], rtol=1e-8, atol=1e-15)
        inputs.update({k: v[..., first - 1099 + index] for k, v in fine.items()})
        alt, _ = response.solve_noninductive_response(**inputs)
        delta.append(induced_Br_time_derivative(response, empty, alt - E))
        del response
    np.save(out / f"delta{first}.npy", delta)


def rms(field, degree):
    """Compute global vector rms from ground radial Schmidt modes."""
    return np.sqrt(np.mean(np.sum(abs(field) ** 2 / degree, axis=1)))


def response_change(base, out):
    """Propagate the difference with the verified held equations."""
    n = SHBasis(18, 3).n
    scale = 1e9 * (EARTH_RADIUS_M / mage_forms.RI) ** (n - 1)
    dy = None
    steady = []
    dynamic = []
    with np.load(base / "histories.npz") as a:
        history = {key: a[key] for key in ("pynamit", "pynamit_steady", "steps", "times")}
    np.testing.assert_array_equal(np.diff(history["times"]), 10)
    for path in sorted(base.glob("feedback-load-*.npz")):
        first = int(path.stem.split("-")[-1])
        f = np.load(out / f"delta{first}.npy")
        with np.load(path) as data:
            j = len(dynamic)
            np.testing.assert_array_equal(data["steps"], history["steps"][j : j + len(f)])
            for D, df in zip(data["D"], f, strict=True):
                b = np.linalg.solve(D, df)
                if dy is None:
                    dy = b
                dynamic.append(dy * scale)
                steady.append(b * scale)
                dy = b + expm(-10 * D) @ (dy - b)
    if len(dynamic) != len(history["steps"]) - 1:
        raise ValueError("Missing a held response interval.")
    result = {}
    for k, delta in (("pynamit", np.array(dynamic)), ("pynamit_steady", np.array(steady))):
        result[k] = {}
        for span, s in (("all", slice(0, len(delta))), ("1830_to_1831", slice(179, 186))):
            old = history[k][s]
            result[k][span] = dict(
                change_nT=rms(delta[s], n),
                original_nT=rms(old, n),
                change_nT_s=rms(np.diff(delta[s], axis=0) / 10, n),
                original_nT_s=rms(np.diff(old, axis=0) / 10, n),
            )
    return result


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    mode = sys.argv[3]
    if mode == "fit":
        data = fitted_winds(root / "paired", out)
        (out / "wind_fit.json").write_text(json.dumps(data, allow_nan=False))
    elif mode == "report":
        record = dict(
            degree16=[rank(side) for side in (4, 8, 12)],
            example=[trial(side, sign) for side in (6, 12) for sign in (1, -1)],
            constant_components=[constant(side) for side in (4, 8, 16, 32)],
            dong_inputs=json.loads((out / "wind_fit.json").read_text()),
            dong_response=response_change(root / "response", out),
        )
        (out / "wind_sampling.json").write_text(
            json.dumps(record, allow_nan=False, indent=2) + "\n"
        )
    else:
        magnetic(root / "paired", root / "response", out, int(mode))
