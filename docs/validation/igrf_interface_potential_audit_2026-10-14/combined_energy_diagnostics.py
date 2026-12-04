"""Reproduce the 2026-10-24 energy-correction and residual comparisons.

This is a fixed experiment, not an acceptance classifier. State/rate
changes use the fine complete magnetic-energy norm. Ribbon errors use
the independent endpoint electric-field norm. Different norms are not
combined into one accuracy claim.

For this linear fixed-load experiment, d(t)*x(0) is the instantaneous
steady response. Splitting its residual from the transient residual
locates error; it DOES NOT change the solution or subtract a physical
error from the acceptance checks.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Compare saved fields without re-fitting their residuals."""
    root = Path(__file__).parent
    destination = root / "combined-energy-diagnostics-2026-10-24.json"
    if destination.exists():
        raise FileExistsError(destination)
    history = root / "joint-complete-energy-fine-2026-10-24.npz"
    report_path = history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    paths = [history, report_path, Path(__file__)]
    with history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        raise ValueError("The fine trajectory changed.")
    with np.load(history) as h:
        H, state, rate, times = h["H"], h["state"], h["rate"], h["times"]
    state_norm = np.sqrt(np.einsum("ti,ij,tj->t", state, H, state))
    rate_norm = np.sqrt(np.einsum("ti,ij,tj->t", rate, H, rate))
    changes = []
    for name in (
        "joint-complete-energy-coarse-2026-10-24",
        "joint-physical-near-energy-q8-n128-near12",
        "joint-piecewise-energy-q8",
    ):
        path = root / (name + ".npz")
        details = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != details["sha256"]:
                raise ValueError(f"Changed comparison history: {path}")
        paths.extend((path, path.with_suffix(".json")))
        with np.load(path) as h:
            np.testing.assert_array_equal(h["times"], times)
            dx, dr = h["state"] - state, h["rate"] - rate
        changes.append(
            dict(
                history=str(path),
                relative_state_change=(
                    np.sqrt(np.einsum("ti,ij,tj->t", dx, H, dx)) / state_norm
                ).tolist(),
                relative_noninitial_rate_change=(
                    np.sqrt(np.einsum("ti,ij,tj->t", dr[1:], H, dr[1:])) / rate_norm[1:]
                ).tolist(),
            )
        )
    checks = {}
    for name in ("boundaries", "normal-ribbons", "current-ribbons"):
        path = root / f"complete-energy-fine-{name}-2026-10-24.json"
        checks[name] = json.loads(path.read_text())
        if checks[name]["history_sha256"] != digest:
            raise ValueError(f"Check belongs to a different trajectory: {path}")
        paths.append(path)
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    geometry_path = Path(steady["options"]["geometry"])
    paths.extend((steady_path, geometry_path))
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            raise ValueError(f"Changed physical input: {path}")
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    field, drive = igrf_snapshot(), drive_amplitude(times)
    if drive[0] != 1:
        raise ValueError("This decomposition assumes the benchmark's unit initial drive.")
    ribbons = []
    for row in checks["current-ribbons"]["results"]:
        key = {k: row[k] for k in ("region", "angle", "longitude", "leg")}
        original = next(
            r
            for r in checks["boundaries"]["ribbons"]
            if all(r[k] == v for k, v in key.items())
            and r["degree"] == 96
            and r["ribbon_order"] == 48
        )
        endpoint = 1 if row["region"] == "closed" else row["leg"]
        boundary = next(
            r
            for r in checks["boundaries"]["boundaries"]
            if all(r[k] == v for k, v in key.items() if k != "leg")
            and r["leg"] == endpoint
            and r["lower"]
            and r["degree"] == 96
        )
        x, J = tube_jacobian(
            geometry[row["region"]], np.array([[row["angle"], row["longitude"], 1.0]])
        )
        B = field(x[0, endpoint][None])[0][0]
        B /= np.linalg.norm(B)
        flux = sum(
            np.asarray(row[k])
            for k in ("poloidal_current_flux", "upper_flux", "complete_lower_flux")
        )
        flux += row["complete_toroidal"][-1]["complete_flux"]
        residual = flux + original["endpoint_covector_difference"]
        error = np.linalg.solve(
            np.vstack((J[0, :2, endpoint], B)), np.vstack((residual, np.zeros(len(times))))
        )
        electric = np.asarray(boundary["electric"]).T
        scale = np.maximum(
            np.linalg.norm(electric, axis=0), np.linalg.norm(electric - error, axis=0)
        )
        np.testing.assert_allclose(
            np.linalg.norm(error, axis=0) / scale,
            row["complete_toroidal"][-1]["relative_electric_defect"],
            rtol=1e-9,
            atol=1e-12,
        )
        static = error[:, 0, None] * drive
        ribbons.append(
            dict(
                **key,
                relative_total=(np.linalg.norm(error, axis=0) / scale).tolist(),
                relative_steady=(np.linalg.norm(static, axis=0) / scale).tolist(),
                relative_transient=(np.linalg.norm(error - static, axis=0) / scale).tolist(),
            )
        )
    normal = []
    for row in checks["normal-ribbons"]["lower_normal_control"]:
        if row["order"] != 20:
            continue
        residual = np.asarray(row["faraday_defect"])
        scale = np.linalg.norm(row["corrected_total_rate"][1:])
        static = residual[0] * drive
        normal.append(
            dict(
                **{k: row[k] for k in ("region", "angle", "longitude", "leg")},
                relative_total=float(np.linalg.norm(residual[1:]) / scale),
                relative_steady=float(np.linalg.norm(static[1:]) / scale),
                relative_transient=float(np.linalg.norm((residual - static)[1:]) / scale),
            )
        )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        times=times.tolist(),
        history_changes=changes,
        ribbon_decomposition=ribbons,
        lower_normal_decomposition=normal,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", destination, flush=True)


if __name__ == "__main__":
    main()
