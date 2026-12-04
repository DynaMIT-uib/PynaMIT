"""Re-solve with both refined boundaries and summarize fixed controls.

Read durable magnetic maps; do not repeat their expensive integrals.
Run with PYTHONPATH=.:src:../kompe/src and an unused --output-dir.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.math import backend_context
from scripts.tools.check_igrf_curve_quadrature import INNER, OUTER
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    assemble_source_system,
    differential_checks,
    energy_check,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
if (args.output_dir / "report.json").exists() or (args.output_dir / "combined.npz").exists():
    parser.error("Refusing to overwrite a previous summary.")
folder = Path(__file__).resolve().parent
baseline_folder = folder.parent / "igrf_grazing_audit_2026-10-14"
geometry_path = folder.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
names = ("upper-q16", "upper-q24", "inner-q16")
controls = {name: json.loads((folder / f"igrf-curves-{name}.json").read_text()) for name in names}
arrays = {name: dict(np.load(folder / f"igrf-curves-{name}.npz")) for name in names}
a, b = arrays["upper-q16"], arrays["upper-q24"]
difference = a["state"] - b["state"]
refinement = np.sqrt(
    np.einsum("ti,ij,tj->t", difference, b["H"], difference)
    / np.einsum("ti,ij,tj->t", b["state"], b["H"], b["state"])
)
upper_energy = energy_check(a, b["state"], b["rate"], b["times"])
saved = b.copy()
saved["samples_inner_magnetic"] = arrays["inner-q16"]["samples_inner_magnetic"]
tables = {
    domain: {
        key.removeprefix(f"samples_{domain}_"): value
        for key, value in saved.items()
        if key.startswith(f"samples_{domain}_")
    }
    for domain in ("inner", "upper", "volume")
}
probes = dict(np.load(folder / "igrf-curves-upper-q24.probes.npz"))
with np.load(folder / "igrf-curves-inner-q16.probes.npz") as data:
    probes.update({key: data[key] for key in data if key.startswith("inner_")})
geometries = {}
with np.load(geometry_path) as data:
    for region in ("closed", "cap"):
        g = {key: data[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
        g.update(
            region=region,
            boundaries={
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            },
        )
        geometries[region] = g
field = igrf_snapshot()
with backend_context("numpy"):
    assembly = assemble_source_system(
        field,
        tables,
        saved["coordinates"],
        normal_degree=8,
        trace_degree=8,
        footprint_potentials=True,
        lower_current=tables["inner"]["sheet_current"],
    )
    T = saved["evolution_coordinates"]
    H, D, f = T.T @ assembly["H"] @ T, T.T @ assembly["D"] @ T, T.T @ assembly["f"]
    evolution = np.linalg.solve(H, -np.column_stack((D, f)))
    state, rate = trajectory(
        dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), saved["times"]
    )
    state, rate = state @ T.T, rate @ T.T
    saved.update(
        assembly,
        state=state,
        rate=rate,
        reduced_A=evolution[:, :-1],
        reduced_forcing=evolution[:, -1],
    )
    del saved["A"], saved["forcing"]
    checks, _ = differential_checks(
        field,
        geometries,
        saved,
        normal_degree=8,
        trace_degree=8,
        radial_degree=1,
        longitude_degree=1,
        order=32,
        step=0.002,
        probe_fields=probes,
        lower_current_method="direct",
        footprint_potentials=True,
        transmission_lifting=True,
        grazing_lifting=True,
    )
    coarse = dict(np.load(baseline_folder / "coarse-energy.npz"))
    coarse_energy = energy_check(coarse, state, rate, saved["times"])
interfaces = json.loads((baseline_folder / "interfaces-n8.json").read_text())
# These physical current-contour maps are independent of the trajectory.
# Their old source quadrature is deliberately retained, not relabelled
# as a new numerical contour integration with the curve rule.
interface_checks = []
for item in interfaces["checks"]:
    circulation = np.array(item["circulation_operator"])
    enclosed = np.array(item["enclosed_current_operator"])
    interface_checks.append(
        {
            name: dict(
                circulation=(values @ circulation).tolist(),
                enclosed=(values @ enclosed).tolist(),
                defect=(values @ (circulation - enclosed)).tolist(),
                relative_to_peak=float(
                    np.max(abs(values @ (circulation - enclosed))) / np.max(abs(values @ enclosed))
                ),
            )
            for name, values in [
                ("state", state[:, int(assembly["potential_count"]) :]),
                ("rate", rate[:, int(assembly["potential_count"]) :]),
            ]
        }
    )
np.savez_compressed(args.output_dir / "combined.npz", **saved)
np.savez_compressed(args.output_dir / "combined.probes.npz", **probes)
report = dict(
    full_model_accepted=False,
    conclusion="Upper magnetic quadrature converges but is not the principal source of the remaining normal-Faraday error.",
    benchmark="benchmark.json",
    upper_refinement=dict(
        trajectory_relative_energy_norm=refinement.tolist(),
        coarse_operators_on_fine_trajectory=upper_energy,
    ),
    controls={
        name: dict(
            domains=r["control"]["domains"],
            order=r["control"]["order"],
            segments=r["control"]["segments"],
            magnetic_table_relative_change=r["magnetic_table_relative_change"],
            trajectory_change_energy_norm=r["trajectory_change_energy_norm"],
            checks=r["checks"],
        )
        for name, r in controls.items()
    },
    combined=dict(
        checks=checks,
        energy=energy_check(assembly, state, rate, saved["times"]),
        independent_coarse_energy=coarse_energy,
        interface_checks=interface_checks,
    ),
    limits=[
        "Fixed degree/order-13 IGRF, fixed conductances and analytic upper velocity drive; not a MAGE-data run.",
        "State space, boundary observation quadratures and volume energy samples held fixed.",
        "Independent coarse energy shares the volume samples; it is not a complete energy uncertainty budget.",
        "Volume-current and finite-area checks reapply previously independent current operators to the new trajectory; they do not test new curve-rule contour quadrature.",
        "Large strong boundary Faraday defects remain. Full volume-electric and distributional interface reconstruction are not accepted.",
        "Static adaptive quadrature estimates and benchmark differences are not uniform error bounds.",
        "No production Simulation enabling, new exterior dynamics, current smoothing or extra evolved coordinates.",
    ],
    reproduction=dict(
        environment="PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1",
        benchmark="python docs/validation/igrf_curve_audit_2026-10-14/benchmark.py --output /tmp/NEW-benchmark.json",
        controls="python scripts/tools/check_igrf_curve_quadrature.py --history docs/validation/igrf_grazing_audit_2026-10-14/loaded-n8.json --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz --probes docs/validation/igrf_grazing_audit_2026-10-14/fresh-probes.json --order ORDER --segments 128 --domains DOMAIN --output /tmp/NEW-control.json",
        summary="python docs/validation/igrf_curve_audit_2026-10-14/summarize.py --output-dir /tmp/NEW-summary",
    ),
    provenance_note="Control output paths under /private/tmp are the original destinations; exact results were copied here. Executed audit sources are archived. Subsequent source changes only read the saved probe step and capture provenance at start; numerical definitions are unchanged. The benchmark's subsequent import sorting is also nonnumerical.",
)
paths = [
    *folder.glob("*.json"),
    *folder.glob("*.npz"),
    *folder.glob("*.py"),
    *folder.glob("*.xml"),
    folder / "executed-audit-sources.tar.gz",
    baseline_folder / "loaded-n8.json",
    baseline_folder / "loaded-n8.npz",
    baseline_folder / "coarse-energy.npz",
    baseline_folder / "interfaces-n8.json",
    geometry_path,
]
report["file_sha256"] = {
    str(path.relative_to(folder.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in paths
}
(args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        dict(
            upper_refinement=refinement.tolist(),
            combined_faraday=[
                max(abs(np.array(c["faraday_defect"]))) for c in checks if c["domain"] != "volume"
            ],
            coarse_energy=coarse_energy["relative_defect"],
        )
    ),
    flush=True,
)
