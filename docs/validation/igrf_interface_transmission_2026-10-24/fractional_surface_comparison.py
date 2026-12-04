"""Compare same-trace energy and work on unchanged physical tests.

All comparisons use exact nested knot insertion and its transpose.
No scalar, current or physical trajectory is fitted. Coefficient-work
norms diagnose quadrature and auxiliary-space errors; they are not
physical error bounds or a complete dynamic mass validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.surface_scalar import splines
from magnetic_fields import read_arrays
from surface_resolvent import prolong


def main():
    """Retain unfavorable fine-direction and raw gauge diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fractional", type=Path, nargs="+", required=True)
    parser.add_argument("--layer", type=Path, nargs="*", default=[])
    parser.add_argument("--tests", type=int, nargs="+", default=[8, 16, 32, 64, 192])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed comparisons; choose a new output.")
    provenance, rows, inputs = {}, [], []
    for path in args.fractional + args.layer:
        values, report = read_arrays(path.with_suffix(".npz"), provenance)
        if inputs and report["state_sha256"] != inputs[0]["state_sha256"]:
            raise ValueError("Compare identical physical states.")
        upper = report["options"]["boundary"] == "upper"
        if inputs and upper != inputs[0]["upper"]:
            raise ValueError("Compare the same physical boundary.")
        state = json.loads(Path(report["options"]["solve"]).read_text())
        k, m, _, _, p = state["options"][("upper" if upper else "lower") + "_source"]
        if path in args.fractional:
            shape = tuple(values["shape"])
            work = np.zeros(shape)
            work.ravel()[values["free"]] = values["work"][:, 0]
            k, pairing = report["options"]["intervals"], report["gram"][0][0]
        else:
            width = 2 * m + 1
            shape = ((2 if upper else 4) * (k + p - 1) + 1, width)
            work = np.zeros(shape)
            work.ravel()[width : -(width - 1)] = values["source_DF_work"]
            pairing = report["pairing"]
        # Only nongauge physical test directions are compared below.
        # A layer report omits its gauge row, so no constant test is
        # inferred from that incomplete coefficient vector.
        rows.append((path, report, work, k, m, p))
        inputs.append(
            dict(
                path=str(path),
                state_sha256=report["state_sha256"],
                upper=upper,
                energy=pairing,
                constant_work=(float(work[:, 0].sum()) if path in args.fractional else None),
            )
        )
    reference = len(args.fractional) - 1
    comparisons = []
    for coarse in args.tests:
        projected = []
        for _, report, work, k, m, p in rows:
            charts = 2 if report["options"]["boundary"] == "upper" else 4
            count = charts * (coarse + p - 1) + 1
            # This small nodal embedding is independent of Fourier
            # order; its transpose counts each shared join once.
            E = prolong(np.eye(count), (splines(coarse, p),) * charts, (splines(k, p),) * charts)
            mapped = E.T @ work
            width = 2 * m + 1
            projected.append(mapped.ravel()[width : -(width - 1)])
        norm = np.linalg.norm(projected[reference])
        comparisons.append(
            dict(
                test_intervals=coarse,
                reference_norm=float(norm),
                relative_differences=[
                    float(np.linalg.norm(x - projected[reference]) / norm) for x in projected
                ],
                work_norms=[float(np.linalg.norm(x)) for x in projected],
            )
        )
    result = dict(
        scope=__doc__,
        inputs=inputs,
        reference=str(args.fractional[-1]),
        relative_energy_differences=[
            (row["energy"] / inputs[reference]["energy"] - 1) for row in inputs
        ],
        comparisons=comparisons,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        full_model_accepted=False,
    )
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(energies=result["relative_energy_differences"], comparisons=comparisons), indent=2
        )
    )


if __name__ == "__main__":
    main()
