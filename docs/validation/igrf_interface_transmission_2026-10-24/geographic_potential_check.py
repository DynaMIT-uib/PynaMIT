"""Test one exact geographic dipole alongside the regional trial.

The manufactured field already supplied the cross work of chi=1e-4 n_z
against every old test. Retain both Hall directions, add its own work
equation, and re-solve the ORIGINAL upper-driven steady problem. This
is an ordinary trial enrichment, not a residual fit or an interface law.
The analytic harmonic is selected by the manufactured target, not by
the sign or size of any ribbon error. No old mode is removed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lower_work_fields import digest
from scripts.tools.check_igrf_currents import INNER
from steady_check import read_steady
from steady_spatial_check import coupled_steady_state
from steady_work_checks import fixed_path_checks


def enrich_work(data):
    """Add one physical potential, retaining nonsymmetric Hall work."""
    # The manufactured zero-Phi drive is -R K_geo, hence this column.
    column = -data["forcing_zero_phi"][:, 1]
    row = 2 * data["target_pairing"][:, 1] - column
    return np.block([[data["D"], column[:, None]], [row[None, :], data["target_norm"][1:2, None]]])


def observation_states(h, baseline, enriched):
    """Use the existing SH evaluator for the added analytic current."""
    if int(h["trial_lower_potential_degree"]) != 0:
        raise ValueError("This control starts from the regional-only trial.")
    lower = int(h["trial_upper_interface_start"])
    augmented = dict(
        h,
        trial_lower_potential_degree=np.array(1),
        trial_upper_interface_start=np.array(lower + 3),
        trial_projection=np.zeros((3, lower)),
        steady=np.zeros(len(baseline) + 3),
    )
    states = np.zeros((len(baseline) + 3, 2))
    states[3:, 0], states[3:, 1] = baseline, enriched[:-1]
    # SH ordering begins with Y10=n_z. The lower scalar convention is
    # chi_lm = -a(2l+1)/(l(l+1)) * coefficient_lm.
    states[0, 1] = enriched[-1] * 1e-4 / (-1.5 * INNER)
    return augmented, states


def main():
    """Preserve the enriched solve and independent physical checks."""
    source = Path(__file__).read_text()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manufactured", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--perimeter-order", type=int, default=8)
    parser.add_argument("--source-order", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence path.")
    report = json.loads(args.manufactured.with_suffix(".json").read_text())
    if digest(args.manufactured) != report["sha256"]:
        parser.error("Manufactured result changed.")
    path = Path(report["options"]["steady"])
    h, geometry, parent = read_steady(path)
    if digest(path) != report["provenance"][str(path)]:
        parser.error("The source trial changed.")
    with np.load(args.manufactured) as data, np.load(path) as saved:
        # This extension must use the same fully integrated old block.
        np.testing.assert_allclose(data["D"], saved["D"], rtol=2e-11, atol=2e-17)
        D = enrich_work(data)
        f = np.r_[saved["f"], 0.0]  # New test is lower-only; drive is upper-only.
    steady, algebraic = coupled_steady_state(D, f)
    augmented, states = observation_states(h, h["steady"], steady)
    checks, arrays = fixed_path_checks(
        augmented,
        geometry,
        perimeter_order=args.perimeter_order,
        source_order=args.source_order,
        states=states,
    )
    np.savez_compressed(
        args.output, D=D, f=f, steady=steady, states=states, executed_source=source, **arrays
    )
    paths = [
        args.manufactured,
        args.manufactured.with_suffix(".json"),
        path,
        path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    summary = dict(
        added_potential="chi = 1e-4 n_z",
        coefficient=float(steady[-1]),
        algebraic=algebraic,
        checks=checks,
        sha256=digest(args.output),
        provenance={str(p): digest(p) for p in paths},
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    for case in (0, 1):
        print(
            case,
            {
                kind: max(
                    abs(row.get("defect_V", row.get("ribbon_defect_V")))
                    for row in checks
                    if row["case"] == case and row["kind"] == kind
                )
                for kind in ("lower_loop", "closed_ribbon", "cap_ribbon")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
