"""Attribute the known block-only curl change to work inconsistency.

The old potential block D0 and consistently integrated block D1 use
the same trial. Keep the original current forcing f fixed in BOTH
solves: D0*c0=-f, D1*c1=-f. For a local curl functional L, solve
D1.T*z=L. Then L*(c1-c0)=-z*(D1-D0)*c0, exactly. This quantifies
the earlier block-only control, not the pending consistent re-solve.

G=sym(D1) is the Pedersen form. Its primal/dual norms give the bound
|delta curl| <= sqrt(z*G*z) * ||delta equation||_(G^-1).
The gain below normalizes this bound by the original free-potential
dissipation and total local |E|/a. It depends on this state and probe;
it is not a continuum condition number or a relative E-field error.
No currents, source fields, equations or tolerances are changed here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import potential_boundary_modes
from potential_block_check import changed_potential_probes
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, solve
from steady_check import boundary_electric, igrf_snapshot, read_steady, tube_jacobian


def main():
    """Measure the sensitivity using the independently integrated D."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--manufactured-report", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    parent, geometry, before = read_steady(args.parent)
    refined, _, after = read_steady(args.refined)
    report = json.loads(args.manufactured_report.read_text())
    if report["steady_sha256"] != after["sha256"]:
        parser.error("The manufactured matrix must use this refined trial.")
    final = report["rows"][-1]
    matrix_path = args.manufactured_report.with_name(
        f"{args.manufactured_report.stem}-q{final['order']}-n{final['longitudes']}.npz"
    )
    if (
        hashlib.sha256(matrix_path.read_bytes()).hexdigest()
        != report["provenance"][str(matrix_path)]
    ):
        parser.error("Changed manufactured matrix.")
    probes = json.loads(args.probes.read_text())
    if probes["steady_sha256"] != before["sha256"]:
        parser.error("Use independent probes of the parent state.")
    trial = {k.removeprefix("trial_"): v for k, v in refined.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    old_count = int(parent["trial_upper_interface_start"])
    with np.load(args.refined) as saved:
        D0 = saved["D"]
        forcing = saved["f"][:count] + D0[:count, count:] @ parent["steady"][old_count:]
        D0 = D0[:count, :count]
    with np.load(matrix_path) as saved:
        D1 = saved["matrix"]
    factor = lu_factor(D1)
    c0, c1 = solve(D0, -forcing), lu_solve(factor, -forcing)
    G = (D1 + D1.T) / 2
    power = c0 @ G @ c0
    defect = (D1 - D0) @ c0
    dual = np.sqrt(defect @ cho_solve(cho_factor(G), defect))
    rows = changed_potential_probes(parent, refined, geometry, c0, probes["results"])
    field = igrf_snapshot()
    for row in rows:
        a, v, leg, region, step = (row[k] for k in ("angle", "longitude", "leg", "region", "step"))
        offsets = np.vstack(
            (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
        )
        labels = np.array([a, v, 1]) + offsets
        x, J = tube_jacobian(geometry[region], labels)
        table = dict(
            points=x[:, leg],
            labels=labels,
            region=np.full(9, int(region == "cap")),
            leg=np.full(9, leg),
            surface_jacobian=J[:, :2, leg],
        )
        K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
        L = surface_curl_at_probe(x[:, leg], J[:, :, leg], E, step)
        z = lu_solve(factor, L, trans=1)
        scale = np.linalg.norm(row["electric"]) / np.linalg.norm(x[0, leg])
        predicted = -z @ defect
        b = field(x[:1, leg])[0][0]
        c = b @ (x[0, leg] / np.linalg.norm(x[0, leg])) / np.linalg.norm(b)
        row.update(
            principal_ellipticity_ratio=float(c**2),
            normalized_curl_change=float(L @ (c1 - c0) / scale),
            adjoint_prediction=float(predicted / scale),
            relative_work_to_curl_gain=float(np.sqrt(z @ G @ z * power) / scale),
            fraction_of_dual_bound=float(abs(predicted) / (np.sqrt(z @ G @ z) * dual)),
        )
    paths = [
        args.parent,
        args.refined,
        args.probes,
        args.manufactured_report,
        matrix_path,
        Path(__file__),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        current_forcing_reintegrated=False,
        relative_dual_defect=float(dual / np.sqrt(power)),
        rows=rows,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
