"""Inspect saved temporal convergence and quadratic-energy reciprocity.

Reuse the saved full-state V, H V and W V products; do not solve or
modify the trajectory. Distinguish x.T H xdot from the derivative of
the quadratic magnetic energy when the computed H is not symmetric.
Compare both state and rate refinements in this computed magnetic norm;
a settled magnetic field does not imply a settled magnetic rate.
This is an algebraic/time diagnostic using the saved H, not an
independent field-energy or Faraday check. Those remain separate.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, qr, solve


def energy_checks(states, rates, V, HV, scale):
    """Evaluate both magnetic pairings in the saved response space.

    The scaled columns Q=scale*V are orthonormal. Report their defect
    and reconstruction errors instead of silently fitting missing
    components. No symmetrized mass is used to change the evolution.
    The rate norm is xdot.T H xdot, not an energy derivative; its
    units are the state's magnetic norm squared divided by seconds^2.
    """
    Q = scale[:, None] * V
    z = Q.T @ (scale[:, None] * states)
    zdot = Q.T @ (scale[:, None] * rates)
    Hstates, Hrates = HV @ z, HV @ zdot
    forward = np.sum(states * Hrates, axis=0)
    reverse = np.sum(rates * Hstates, axis=0)
    return dict(
        orthogonality_defect=np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1])),
        state_reconstruction_error=np.linalg.norm(scale[:, None] * (V @ z - states), axis=0),
        state_norm=np.linalg.norm(scale[:, None] * states, axis=0),
        rate_reconstruction_error=np.linalg.norm(scale[:, None] * (V @ zdot - rates), axis=0),
        rate_norm=np.linalg.norm(scale[:, None] * rates, axis=0),
        quadratic_energy=0.5 * np.sum(states * Hstates, axis=0),
        magnetic_rate_norm_squared=np.sum(rates * Hrates, axis=0),
        quadratic_energy_rate=0.5 * (forward + reverse),
        magnetic_work=forward,
        reciprocity_rate_difference=forward - reverse,
    )


def interval_checks(V, HV, WV, initial, saved, *, drive_scale):
    """Inspect the same reduced evolution between its saved times.

    A thin QR of the scaled full residual columns avoids cancellation
    in a squared Gram norm. No singular value or direction is dropped.
    Check that norm against explicit full-space residuals, and compare
    the reconstructed saved values/rates with the actual checkpoint.
    The dense-grid maximum is sampled, not a continuous-time bound.
    """
    scale, seed = initial["scale"], initial["state"]
    final_time = saved["times"][-1]
    times = np.unique(
        np.r_[
            saved["times"],
            np.linspace(0, final_time, 2001),
            final_time * np.geomspace(5e-7, 1, 401),
        ]
    )
    sample = np.searchsorted(times, saved["times"])
    mass, work = V.T @ HV, V.T @ WV
    generator = -solve(mass, work)
    z0 = (scale[:, None] * V).T @ (scale * ((1 - drive_scale) * seed))
    values = np.column_stack([expm(t * generator) @ z0 for t in times])
    rates = generator @ values
    constant = drive_scale * initial["residual"]
    columns = np.column_stack((HV, WV, constant)) / scale[:, None]
    # mode='r' avoids retaining Q. Only the structural zero rows below
    # the triangle are omitted; this is not a numerical rank cutoff.
    triangle = qr(columns, mode="r")[0][: min(columns.shape)].copy()
    del columns
    coefficients = np.vstack((rates, values, np.ones(len(times))))
    normalization = abs(1 - drive_scale) * np.linalg.norm(initial["forcing"] / scale)
    if normalization == 0:
        raise ValueError("A nonzero drive change is needed for the temporal residual scale.")
    residual = np.linalg.norm(triangle @ coefficients, axis=0) / normalization
    maximum = int(np.argmax(residual))
    check = np.unique(np.r_[sample, maximum])
    explicit = (HV @ rates[:, check] + WV @ values[:, check] + constant[:, None]) / scale[:, None]
    explicit_norm = np.linalg.norm(explicit, axis=0) / normalization
    reconstructed = drive_scale * seed[:, None] + V @ values[:, sample]
    reconstructed_rate = V @ rates[:, sample]
    return dict(
        times_s=times.tolist(),
        full_temporal_residual=residual.tolist(),
        sampled_maximum=dict(value=float(residual[maximum]), time_s=float(times[maximum])),
        saved_time_defects=residual[sample].tolist(),
        saved_state_reconstruction_error=np.linalg.norm(
            scale[:, None] * (reconstructed - saved["state"]), axis=0
        ).tolist(),
        saved_rate_reconstruction_error=np.linalg.norm(
            scale[:, None] * (reconstructed_rate - saved["rate"]), axis=0
        ).tolist(),
        explicit_check_times_s=times[check].tolist(),
        explicit_full_residual=explicit_norm.tolist(),
        qr_norm_difference=(residual[check] - explicit_norm).tolist(),
        qualification="Same projected exponential and full saved H/W products. Sampled maxima are not continuous-time bounds or independent Faraday validation.",
    )


def main():
    """Write a hash-linked diagnostic, preserving the saved evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed run's .parts directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    paths = sorted(args.run.glob("trajectory-*.npz"))
    if not paths:
        parser.error("No saved trajectories in this run.")
    provenance = {}

    def read_report(path):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    def read_arrays(path):
        report = read_report(path.with_suffix(".json"))
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if report["sha256"] != provenance[str(path)]:
            raise ValueError("Changed saved arrays: " + str(path))
        with np.load(path) as values:
            return {k: values[k] for k in values.files}, report

    manifest = read_report(args.run / "inputs.json")
    initial_path = Path(manifest["solve"]).with_suffix(".npz")
    initial, _ = read_arrays(initial_path)
    if provenance[str(initial_path)] != manifest["provenance"][str(initial_path)]:
        raise ValueError("Initialization does not belong to this run.")
    # This explicit scale is saved by the full-work initialization
    # control. Do not invent one for an incompatible historical run.
    scale = initial["scale"]
    columns, rows, prior, prior_times = [], [], None, None
    for path in paths:
        saved, report = read_arrays(path)
        if report["provenance"][str(initial_path)] != provenance[str(initial_path)]:
            raise ValueError("Trajectory does not belong to this initialization.")
        for i in range(len(columns) + 1, report["dimension"] + 1):
            direction, _ = read_arrays(args.run / f"direction-{i:03d}.npz")
            columns.append((direction["V"], direction["HV"], direction["WV"]))
        V, HV, WV = (np.column_stack(a) for a in zip(*columns, strict=True))
        states, rates = saved["state"], saved["rate"]
        checks = energy_checks(states, rates, V, HV, scale)
        response = energy_checks(states - initial["state"][:, None], rates, V, HV, scale)
        checks["response_magnetic_norm_squared"] = 2 * response["quadratic_energy"]
        checks["stored_work_difference"] = checks["magnetic_work"] - saved["energy_rate"]
        checks["quadratic_energy_balance"] = checks["quadratic_energy_rate"] + saved[
            "boundary_power"
        ].sum(axis=0)
        checks["initial_state_error"] = np.linalg.norm(scale * (states[:, 0] - initial["state"]))
        if prior is not None:
            np.testing.assert_array_equal(saved["times"], prior_times)
            change = energy_checks(states - prior[0], rates - prior[1], V, HV, scale)
            checks["state_refinement_change"] = np.linalg.norm(
                scale[:, None] * (states - prior[0]), axis=0
            )
            checks["rate_refinement_change"] = np.linalg.norm(
                scale[:, None] * (rates - prior[1]), axis=0
            )
            checks["state_refinement_magnetic_norm_squared"] = 2 * change["quadratic_energy"]
            checks["rate_refinement_magnetic_norm_squared"] = change["magnetic_rate_norm_squared"]
        rows.append(
            dict(
                dimension=report["dimension"],
                trajectory_sha256=report["sha256"],
                times_s=saved["times"].tolist(),
                full_temporal_residual=report["relative_temporal_residual"],
                checks={k: np.asarray(v).tolist() for k, v in checks.items()},
                interval=interval_checks(
                    V, HV, WV, initial, saved, drive_scale=report["controls"]["drive_scale"]
                ),
                units=report["units"],
            )
        )
        prior, prior_times = (states, rates), saved["times"]
    source = Path(__file__)
    provenance[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        rows=rows,
        provenance=provenance,
        executed_source=source.read_text(),
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    latest = rows[-1]
    print(
        json.dumps(
            dict(
                dimension=latest["dimension"],
                full_temporal_residual=latest["full_temporal_residual"],
                interval_maximum=latest["interval"]["sampled_maximum"],
                checks=latest["checks"],
            ),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
