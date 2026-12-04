"""Summarize lower-work refinements on one selected history."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_source_solve import energy_check

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Refusing to overwrite a previous report.")
folder = Path(__file__).resolve().parent
baseline_path = folder.parent / "igrf_curve_audit_2026-10-14/combined.npz"
baseline = dict(np.load(baseline_path))
reports = {q: json.loads((folder / f"lower-q{q}.json").read_text()) for q in [12, 16]}
arrays = {q: dict(np.load(folder / f"lower-q{q}.npz")) for q in [12, 16]}
fine = arrays[16]
delta = arrays[12]["state"] - fine["state"]
relative = np.sqrt(
    np.einsum("ti,ij,tj->t", delta, fine["H"], delta)
    / np.einsum("ti,ij,tj->t", fine["state"], fine["H"], fine["state"])
)
interfaces_path = folder.parent / "igrf_grazing_audit_2026-10-14/interfaces-n8.json"
interfaces = json.loads(interfaces_path.read_text())["checks"]


def contour_checks(history):
    """Reapply independent finite-area current maps to one history."""
    checks = []
    for item in interfaces:
        circulation = np.array(item["circulation_operator"])
        enclosed = np.array(item["enclosed_current_operator"])
        check = {}
        for key in ["state", "rate"]:
            amplitudes = history[key][:, int(history["potential_count"]) :]
            defect = amplitudes @ (circulation - enclosed)
            check[key] = dict(
                defect=defect.tolist(),
                relative_to_peak=float(np.max(abs(defect)) / np.max(abs(amplitudes @ enclosed))),
            )
        checks.append(check)
    return checks


current_checks = contour_checks(fine)
regular = {q: dict(np.load(folder / f"regular-cap-q{q}.npz")) for q in [12, 16]}
a, b = regular[12], regular[16]
delta_regular = a["state"] - b["state"]
regular_relative = np.sqrt(
    np.einsum("ti,ij,tj->t", delta_regular, b["H"], delta_regular)
    / np.einsum("ti,ij,tj->t", b["state"], b["H"], b["state"])
)
report = dict(
    full_model_accepted=False,
    lower_work_controls={
        q: {
            key: reports[q][key]
            for key in [
                "control",
                "trajectory_change_energy_norm",
                "checks",
                "steady_lower_curl_rms_by_degree",
                "elapsed_seconds",
            ]
        }
        for q in reports
    },
    observation_refinement=dict(
        q12_to_q16_relative_energy_norm=relative.tolist(),
        q12_work_on_q16_trajectory=energy_check(
            arrays[12], fine["state"], fine["rate"], fine["times"]
        ),
        q8_work_on_q16_trajectory=energy_check(
            baseline, fine["state"], fine["rate"], fine["times"]
        ),
    ),
    same_q16_trajectory=dict(
        energy=energy_check(fine, fine["state"], fine["rate"], fine["times"]),
        checks=reports[16]["checks"],
        current_contours=current_checks,
    ),
    conditional_lower_space={
        q: json.loads((folder / f"conditional-q{q}.json").read_text()) for q in [8, 12, 16]
    },
    broader_conditional_probes={
        q: json.loads((folder / f"conditional-broad-q{q}.json").read_text()) for q in [12, 16]
    },
    source_spot_checks=json.loads((folder / "source-check.json").read_text()),
    regular_cap_enrichment=dict(
        controls={
            q: json.loads((folder / f"regular-cap-q{q}.json").read_text()) for q in [12, 16]
        },
        q12_to_q16_relative_energy_norm=regular_relative.tolist(),
        q12_operators_on_q16_trajectory=energy_check(a, b["state"], b["rate"], b["times"]),
        q16_current_contours=contour_checks(b),
    ),
    limits=[
        "Upper work, geometry and current-containing energy quadratures are held fixed. Only the enriched controls refine the potential Green energy block.",
        "Source order 16 is held fixed; its four-point check is not a uniform error bound.",
        "Conditional potential-space solves hold the original FAC state fixed; they are not integrated gap histories.",
        "Only two lower and one upper strong boundary probes are checked on the full histories.",
        "Finite-area current operators are reused from an independent earlier calculation, not reintegrated.",
        "The discrete energy identity is an assembly property, not a full physical energy validation.",
        "No MAGE input, volume-electric reconstruction, new exterior physics or production enabling.",
    ],
)
paths = [
    baseline_path,
    interfaces_path,
    Path(__file__),
    *sorted(folder.glob("*.npz")),
    *sorted(folder.glob("*.json")),
    Path("scripts/tools/check_igrf_boundary_work.py"),
    Path("scripts/tools/check_igrf_lower_space.py"),
    Path("scripts/tools/check_igrf_regular_cap.py"),
]
report["provenance"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
args.output.write_text(json.dumps(report, indent=2) + "\n")
print(
    json.dumps(
        dict(
            refinement=relative.tolist(),
            maximum_current_contour_defect=max(
                item[key]["relative_to_peak"]
                for item in current_checks
                for key in ["state", "rate"]
            ),
            work_discrepancy=report["observation_refinement"]["q12_work_on_q16_trajectory"][
                "relative_defect"
            ],
        )
    ),
    flush=True,
)
