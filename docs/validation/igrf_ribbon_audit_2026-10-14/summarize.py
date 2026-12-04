"""Summarize independent ribbon checks and their acceptance limits."""

import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_boundary_work import lower_loads
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields, steady_endpoint_checks
from scripts.tools.check_igrf_source_solve import boundary_electric


def main():
    """Record necessary-condition failures and numerical controls."""
    folder = Path(__file__).parent
    output = folder / "report.json"
    if output.exists():
        raise FileExistsError(output)
    paths = [Path(__file__), Path("scripts/tools/check_igrf_ribbon_history.py")]
    histories, refinement = {}, {}
    for region in ("cap", "closed"):
        coarse_path, fine_path = (folder / f"{region}-{name}.json" for name in ("q8", "q12-s24"))
        coarse, fine = (json.loads(p.read_text()) for p in (coarse_path, fine_path))
        paths.extend((coarse_path, fine_path))
        histories[region] = [
            dict(
                history=r["history"],
                relative_defect=r["relative_defect"],
                defect_norm=np.linalg.norm(r["vector_defect"], axis=0).tolist(),
            )
            for r in coarse["histories"]
        ]
        c, f = coarse["histories"][-1], fine["histories"][-1]
        reference = np.maximum(
            np.linalg.norm(f["end_electric"], axis=0), np.linalg.norm(f["mapped_electric"], axis=0)
        )
        refinement[region] = dict(
            quadrature_difference_relative=(
                np.linalg.norm(np.array(c["vector_defect"]) - f["vector_defect"], axis=0)
                / reference
            ).tolist(),
            maximum_defect_change=float(
                np.max(np.linalg.norm(np.array(c["vector_defect"]) - f["vector_defect"], axis=0))
            ),
        )

    root = folder.parent
    source = root / "igrf_upper_work_audit_2026-10-14"
    history_path = source / "transmission-q16-n16.npz"
    lower_path = root / "igrf_work_audit_2026-10-14/lower-q16.loads.npz"
    upper_path, lifting_path = source / "upper-q16.loads.npz", source / "transmission-q16.maps.npz"
    geometry_path = root / "igrf_trace_audit_2026-10-13/geometry.npz"
    paths.extend((history_path, lower_path, upper_path, lifting_path, geometry_path))
    h, lower, upper, lift, geometry = (
        dict(np.load(p))
        for p in (history_path, lower_path, upper_path, lifting_path, geometry_path)
    )
    field = igrf_snapshot()
    with backend_context("numpy"):
        basis = SHBasis(8, 8, legendre_method="scipy")
        K = lower_loads(lower, basis, h["coordinates"])
        extra = int(h["potential_count"]) - 178
        K = np.concatenate((K[..., :160], np.zeros((len(K), 3, extra)), K[..., 160:]), axis=-1)
        _, Ei, _ = boundary_electric(field, lower["points"], K, sheet_current=K)
        Ei = Ei @ h["state"][0]
        B, _ = history_fields(
            h,
            dict(upper, footprint=upper["footprint_potential"], upper_potential=lift["upper"]),
            basis,
        )
        _, Em, drive = boundary_electric(field, upper["points"], B)
        Em = Em @ h["state"][0] + drive
    geometries = {
        region: dict(
            region=region,
            **{k: geometry[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
        for region in ("closed", "cap")
    }
    global_checks = steady_endpoint_checks(geometries, field, lower, upper, Ei, Em)
    report = dict(
        full_model_accepted=False,
        endpoint_checks=histories,
        quadrature_control=refinement,
        steady_work_grid_checks=global_checks,
        work_grid_scope="Area-weighted steady endpoint mismatch on reused work nodes. Not an independent off-grid or dynamic ribbon check.",
        conclusion="The current trajectory fails a necessary ideal/Faraday endpoint condition, including at steady state. Quadrature and separate smooth-potential refinements do not remove it.",
        remaining=[
            "Coupled FAC/potential-space convergence of endpoint laws and boundary Faraday",
            "Dynamic re-solve with controlled complete magnetic energy, including all cross terms",
            "Separating-interface and volume Faraday checks on those same trajectories",
            "Physical timescale regime and a bounded accuracy statement; MAGE-data validation is separate",
        ],
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    for name in ("lower-control-q16", "current-q8-p3", "current-q12-p3"):
        path = folder / (name + ".json")
        if path.exists():
            report[name] = json.loads(path.read_text())
            report["provenance"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(quadrature_control=refinement, steady_work_grid_checks=global_checks), indent=2
        )
    )


if __name__ == "__main__":
    main()
