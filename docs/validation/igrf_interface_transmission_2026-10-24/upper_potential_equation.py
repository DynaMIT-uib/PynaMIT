"""Separate upper-potential equation error from representation error.

Hold every current and lower potential fixed in a saved intermediate
state. Solve only its existing upper-potential equations, using sample
factors for residuals and a Cholesky block for corrections. No shift,
truncation, extra mode or boundary-law change is permitted. This is an
error-isolation control, NOT a replacement coupled equilibrium.
Evaluate the change in physical endpoint voltages directly; no new
current Green integration is necessary for a free-potential change.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_geometry import potential_boundary_modes
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from scipy.linalg import cho_factor, cho_solve
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot
from steady_ribbon_checks import upper_geometry
from upper_chart_hodge import CHARTS, meridian
from upper_hodge_check import factor_electric, harmonic_hodge


def main():
    """Re-solve one fixed-current block and observe its effect."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-degree", type=int)
    parser.add_argument("--reconstructed-current", type=Path)
    parser.add_argument("--direct-observation", type=Path)
    parser.add_argument("--direct-arrays", type=Path)
    args = parser.parse_args()
    if any((args.reconstructed_current, args.direct_observation, args.direct_arrays)) and not all(
        (args.reconstructed_current, args.direct_observation, args.direct_arrays)
    ):
        parser.error(
            "Supply the current reconstruction and both direct-observation files together."
        )
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    report = json.loads(args.iterate.read_text())
    saved_path = args.iterate.with_suffix(".npz")
    if digest(saved_path) != report["arrays_sha256"]:
        raise ValueError("Changed intermediate state.")
    prep = Path(report["options"]["preparation"])
    factors = Path(report["options"]["upper_work"])
    prepared = json.loads(prep.read_text())
    with np.load(prep.with_suffix(".npz")) as saved:
        trial = {
            k.removeprefix("trial_"): saved[k]
            for k in saved.files
            if k.startswith("trial_upper_") or k == "trial_projection"
        }
    with np.load(saved_path) as saved:
        state = saved["states"][:, 1].copy()
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    first, count = (
        int(trial["upper_interface_start"]),
        trial["upper_potential_coordinates"].shape[-1],
    )
    potential_indices = np.arange(first, first + count)
    columns = np.searchsorted(indices, potential_indices)
    np.testing.assert_array_equal(indices[columns], potential_indices)
    nv = json.loads((factors / "inputs.json").read_text())["upper_rule"][1]
    paths = [
        args.iterate,
        saved_path,
        prep,
        prep.with_suffix(".npz"),
        factors / "inputs.json",
        factors / "upper-indices.npz",
        Path(prepared["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            potential_boundary_modes,
            boundary_electric,
            edge_voltages,
            upper_geometry,
            factor_electric,
            harmonic_hodge,
            chart_quadrature,
            hodge_fields,
            upper_work_factor,
            meridian,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    for p in paths[2:7]:
        if digest(p) != report["provenance"][str(p)]:
            raise ValueError("Use exactly the observed geometry, trial and factors.")
    geometry, field = load_tube_geometry(prepared["geometry"]), igrf_snapshot()
    table = chart_quadrature(
        geometry,
        "upper",
        order=json.loads((factors / "inputs.json").read_text())["upper_rule"][0],
        longitudes=nv,
        coordinate="endpoint_mu",
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    sample_correction = np.zeros((len(table["points"]), 3))
    direct_paths = []
    if args.reconstructed_current:
        reconstruction = json.loads(args.reconstructed_current.read_text())
        current_arrays = args.reconstructed_current.with_suffix(".npz")
        if digest(current_arrays) != reconstruction["arrays_sha256"] or (
            reconstruction["provenance"][str(args.iterate)] != digest(args.iterate)
        ):
            raise ValueError("Use the reconstruction of these exact coefficients.")
        k = reconstruction["records"][-1]["intervals"]
        m = reconstruction["options"]["longitude_degree"]
        current_degree = reconstruction["options"].get("spline_degree", 3)
        with np.load(current_arrays) as saved:
            np.testing.assert_array_equal(saved["states"][:, 1], state)
            np.testing.assert_array_equal(saved["points"], table["points"])
            current_change = saved[f"current_k{k}"][..., 1] - saved["native_current"][..., 1]
            current_potentials = saved[f"potentials_k{k}"]
        direct_report = json.loads(args.direct_observation.read_text())
        direct_inputs = {
            Path(p).resolve(): value for p, value in direct_report["provenance"].items()
        }
        if digest(args.direct_arrays) != direct_inputs[args.direct_arrays.resolve()]:
            raise ValueError("Changed independent direct fields.")
        with np.load(args.direct_arrays) as saved:
            np.testing.assert_array_equal(saved["states"][:, 1], state)
            direct = {key: saved[key] for key in saved.files if key.startswith("direct_")}
        direct_paths = direct_report["original_command_paths"]
        for path in (
            args.reconstructed_current,
            current_arrays,
            args.direct_observation,
            args.direct_arrays,
        ):
            provenance[str(path)] = digest(path)
        x, W = table["points"], table["weights"]
        B = field(x)[0]
        magnitude = np.linalg.norm(B, axis=1)
        rate = (
            MAGNETIC_SCALE_T
            * magnitude
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        sample_correction = upper_work_factor(
            x / OUTER, B / magnitude[:, None], rate, W, current_change[..., None], np.zeros_like(x)
        )[0].reshape(-1, 3)
    A, rhs = np.zeros((count, count)), np.zeros(count)
    started = perf_counter()
    for j in range(nv):
        p = factors / f"upper-{j:03d}.npy"
        expected = report["provenance"][str(p)]
        if digest(p) != expected:
            raise ValueError("Changed upper sample factor.")
        provenance[str(p)] = expected
        F = np.load(p, mmap_mode="r")
        P = F[:, columns]
        A += P.T @ P
        rhs += P.T @ (
            F[:, :-1] @ state[indices] + F[:, -1] + sample_correction[membership == j].ravel()
        )
    factor = cho_factor(A)
    correction = np.zeros(count)
    residual, history = rhs, []
    for step in range(4):
        history.append(float(np.linalg.norm(residual)))
        if step == 3:
            break
        correction -= cho_solve(factor, residual)
        changed = state.copy()
        changed[potential_indices] += correction
        residual = np.zeros(count)
        for j in range(nv):
            F = np.load(factors / f"upper-{j:03d}.npy", mmap_mode="r")
            residual += F[:, columns].T @ (
                F[:, :-1] @ changed[indices]
                + F[:, -1]
                + sample_correction[membership == j].ravel()
            )
    print("Corrected upper equations", history, perf_counter() - started, flush=True)
    harmonic_tests = None
    if args.test_degree:
        if 2 * args.test_degree >= nv:
            parser.error("Keep independent harmonics below sampling Nyquist.")
        rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
        table = chart_quadrature(
            geometry, "upper", order=rule[0], longitudes=nv, coordinate="endpoint_mu"
        )
        _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
        samples = np.empty((len(table["points"]), 3, 2))
        states = np.column_stack((state, changed))
        for j in range(nv):
            F = np.load(factors / f"upper-{j:03d}.npy", mmap_mode="r")
            take = membership == j
            x, W = table["points"][take], table["weights"][take]
            B = field(x)[0]
            magnitude = np.linalg.norm(B, axis=1)
            rate = (
                MAGNETIC_SCALE_T
                * magnitude
                / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
                / REFERENCE_RADIUS_M
            )
            E = (F[:, :-1] @ states[indices] + F[:, -1, None]).reshape(len(x), 3, 2)
            E += sample_correction[take, :, None]
            samples[take] = factor_electric(x / OUTER, B / magnitude[:, None], rate, W, E)
        basis, coefficients, control = harmonic_hodge(table, samples, args.test_degree)
        ell = np.asarray(basis.n)
        norms = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        moments = (
            coefficients[:, 2:]
            * np.sqrt(norms[:, None])
            * MAGNETIC_SCALE_T
            * REFERENCE_RADIUS_M**2
        )
        harmonic_tests = dict(
            control=control, normalization="gradient L2 norm; values in V", groups={}
        )
        for name, mask in (
            ("retained_SH", ell <= trial["upper_potential_degree"]),
            ("omitted_SH", ell > trial["upper_potential_degree"]),
        ):
            if np.any(mask):
                selected = np.flatnonzero(mask)
                peak = selected[np.argmax(abs(moments[mask]), axis=0)]
                harmonic_tests["groups"][name] = dict(
                    maximum_V=np.max(abs(moments[mask]), axis=0).tolist(),
                    peak_degree=ell[peak].tolist(),
                    peak_order=np.asarray(basis.m)[peak].tolist(),
                )
        print("Independent upper harmonic tests", json.dumps(harmonic_tests), flush=True)
    checks = []
    seen = set()
    for item in report["checks"]:
        path = Path(item["path"])
        if path in seen:
            continue
        seen.add(path)
        if digest(path) != report["provenance"][str(path)]:
            raise ValueError("Changed independent path.")
        provenance[str(path)] = digest(path)
        with np.load(path) as saved:
            endpoint = dict(saved)
        top = upper_geometry(geometry, endpoint)
        B = potential_boundary_modes(
            trial, geometry, top, trial["projection"], lower=False, amplitudes=correction[:, None]
        )
        _, E, _ = boundary_electric(field, top["points"], B)
        # boundary_electric returns the homogeneous response separately
        # from the prescribed drive. The latter must NOT be added here.
        voltage = edge_voltages(endpoint, E, upper=True)[:, 0]
        row = dict(path=str(path), upper_voltage_change_V=voltage.tolist())
        if str(path) in direct_paths:
            j = direct_paths.index(str(path))
            _, cf, df = hodge_fields(
                current_potentials,
                top,
                k,
                m,
                charts=CHARTS,
                coordinate=meridian,
                radius=OUTER,
                degree=current_degree,
            )
            current = -(cf + df)[..., 1]
            magnetic = np.cross(top["points"] / OUTER, current)
            coefficients = np.column_stack((state[potential_indices], changed[potential_indices]))
            magnetic = magnetic[..., None] + potential_boundary_modes(
                trial, geometry, top, trial["projection"], lower=False, amplitudes=coefficients
            )
            _, response, drive = boundary_electric(field, top["points"], magnetic)
            total = response + drive[..., None]
            low = edge_voltages(endpoint, direct[f"direct_lower_E_{j}"])[..., 1]
            high_old = edge_voltages(endpoint, direct[f"direct_upper_E_{j}"], upper=True)[..., 1]
            high = edge_voltages(endpoint, total, upper=True)
            row.update(
                old_upper_V=high_old.tolist(),
                corrected_upper_V=high.tolist(),
                old_ribbon_V=(high_old - low).tolist(),
                corrected_ribbon_V=(high - low[:, None]).tolist(),
                old_upper_loop_V=float(high_old.sum()),
                corrected_upper_loop_V=high.sum(axis=0).tolist(),
                lower_loop_V=float(low.sum()),
            )
        checks.append(row)
    if any(digest(Path(p)) != expected for p, expected in provenance.items()):
        raise ValueError("Changed input during this control.")
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        upper_correction=correction,
        initial_state=state,
        rhs=rhs,
        final_residual=residual,
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                fixed_current_control=True,
                changes_running_solve=False,
                options={k: str(v) for k, v in vars(args).items()},
                history=history,
                harmonic_tests=harmonic_tests,
                checks=checks,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
