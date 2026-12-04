"""Separate source-space, inverse-quadrature and work-quadrature errors.

The physical magnetic trial, both boundary laws, upper work and forcing
are fixed. Only numerical evaluation of the lower work changes. Each
control is a complete lower operator, never a selected matrix repair.
Manufactured forcing is reused from independently evaluated Green
fields. The original upper-only driven problem is also re-solved.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from lower_work_fields import digest
from manufactured_steady import recovery
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import igrf_snapshot, read_steady
from steady_spatial_check import coupled_steady_state
from steady_work import lower_loads

# K, M resolve the inverse; NV, Q integrate its stiffness/source.
# The separate (NV, Q) work rule never changes that inverse.
CONTROLS = {
    "baseline": ((24, 24, 64, 6), (64, 6)),
    "work": ((24, 24, 64, 6), (96, 10)),
    "inverse_quadrature": ((24, 24, 96, 10), (96, 10)),
    "radial": ((48, 24, 96, 10), (96, 10)),
    "longitude": ((24, 32, 96, 10), (96, 10)),
    "both": ((48, 32, 96, 10), (96, 10)),
    "inverse_angle": ((24, 24, 64, 10), (96, 10)),
    "inverse_longitude": ((24, 24, 96, 6), (96, 10)),
    "inverse_q16": ((24, 24, 96, 16), (96, 10)),
    "inverse_q24": ((24, 24, 96, 24), (96, 10)),
}


def main():
    """Save every controlled re-solve and its exact numerical rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--manufactured",
        type=Path,
        help="Independent Green forcing; omit for original-forcing checks only.",
    )
    parser.add_argument("--controls", choices=CONTROLS, nargs="+", default=list(CONTROLS))
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    args = parser.parse_args()
    h, geometry, parent = read_steady(args.steady)
    data = None
    if args.manufactured:
        manufactured = json.loads(args.manufactured.with_suffix(".json").read_text())
        if not manufactured["options"]["green_parts"]:
            parser.error("Use independent Green forcing, not historical finite-inverse fields.")
        if (
            digest(args.manufactured) != manufactured["sha256"]
            or digest(args.steady) != manufactured["provenance"][str(args.steady)]
        ):
            parser.error("Manufactured forcing and trial must match their saved provenance.")
        with np.load(args.manufactured) as saved:
            data = dict(saved)
    with np.load(args.steady) as saved:
        forcing, upper_D = saved["f"], saved["upper_D"]
    dependencies = [
        Path(__file__),
        Path(__file__).with_name("steady_work.py"),
        Path(__file__).with_name("circuit_sheet_work.py"),
        Path(__file__).with_name("closed_hodge_check.py"),
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
    ]
    if args.manufactured:
        dependencies.extend((args.manufactured, args.manufactured.with_suffix(".json")))
    args.output.mkdir()
    provenance = {str(p): digest(p) for p in dependencies}
    executed_source = {str(p): p.read_text() for p in dependencies if p.suffix == ".py"}
    field = igrf_snapshot()
    first_log = (
        int(h["trial_upper_interface_start"])
        + h["trial_upper_potential_coordinates"].shape[-1]
        + h["current_amplitudes"].shape[1]
    )
    for name in args.controls:
        started = perf_counter()
        inverse, work = CONTROLS[name]
        lower_D = np.zeros((len(h["steady"]),) * 2)
        for table, K in lower_loads(h, geometry, inverse, work_rule=work):
            E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
            lower_D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
        D = lower_D + upper_D
        report, extra = {}, {}
        if data is not None:
            report, states, _ = recovery(D, data, data["exact_state"])
            error = states[first_log:, [0, 2]] - data["exact_state"][first_log:, None]
            report["logarithmic_FAC_relative_error"] = (
                np.linalg.norm(error, axis=0) / np.linalg.norm(data["exact_state"][first_log:])
            ).tolist()
            extra["manufactured_states"] = states
        steady, residual = coupled_steady_state(D, forcing)
        change = steady - h["steady"]
        report["original_state_relative_load_change"] = float(
            np.sqrt(change @ D @ change / (steady @ D @ steady))
        )
        output = args.output / (name + ".npz")
        arrays = dict(h, lower_D=lower_D, upper_D=upper_D, D=D, f=forcing, steady=steady, **extra)
        np.savez_compressed(output, **arrays)
        result = dict(
            report,
            inverse_rule=inverse,
            work_rule=work,
            geometry=parent["geometry"],
            provenance=provenance,
            executed_source=executed_source,
            sha256=digest(output),
            algebraic_residual=residual,
            elapsed_seconds=perf_counter() - started,
        )
        output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        print(name, json.dumps(report), "seconds", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
