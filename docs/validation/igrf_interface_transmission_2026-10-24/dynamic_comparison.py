"""Compare matched trajectories in magnetic and boundary-load norms.

Use the finer history's H and the common physical work form D for BOTH
histories, including their difference. Nearly dependent coordinates
make raw coefficient changes unsuitable as physical error measures.
These norms do not bound local Faraday errors or quadrature errors in
the common forms. Report absolute rate norms at the initial steady
state; relative differences between roundoff-sized rates are not useful.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def difference_norms(reference, comparison, form):
    """Squared physical norms, allowing skew Hall/roundoff parts."""
    delta = comparison - reference
    reference_norm = np.einsum("ti,ij,tj->t", reference, form, reference, optimize=True)
    difference_norm = np.einsum("ti,ij,tj->t", delta, form, delta, optimize=True)
    if np.any(reference_norm < 0) or np.any(difference_norm < 0):
        raise ArithmeticError("Negative quadratic norm; do not floor or discard it.")
    return dict(
        reference_squared_norm=reference_norm.tolist(),
        difference_squared_norm=difference_norm.tolist(),
        relative_norm=[
            float(np.sqrt(d / r)) if r else None
            for d, r in zip(difference_norm, reference_norm, strict=True)
        ],
    )


def main():
    """Compare two histories on one shared physical trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Finer dynamic history.")
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    reports, arrays, provenance = [], [], {}
    for path in (args.reference, args.comparison):
        report = json.loads(path.with_suffix(".json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != report["sha256"]:
            parser.error(f"Changed history: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
        reports.append(report)
        with np.load(path) as h:
            arrays.append({k: h[k] for k in ("state", "rate", "times")})
    if reports[0]["reference_sha256"] != reports[1]["reference_sha256"]:
        parser.error("The histories must share the same steady state, trial and work.")
    np.testing.assert_array_equal(arrays[0]["times"], arrays[1]["times"])
    forms = {}
    for option, name in (("energy", "H"), ("reference", "D")):
        path = Path(reports[0]["options"][option])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != reports[0]["provenance"][str(path)]:
            parser.error(f"Changed physical form: {path}")
        provenance[str(path)] = digest
        with np.load(path) as h:
            forms[name] = h[name]
    result = {}
    for quantity in ("state", "rate"):
        result[quantity] = {}
        for name, form in forms.items():
            values = difference_norms(arrays[0][quantity], arrays[1][quantity], form)
            if quantity == "rate":
                values["relative_norm"][0] = None
            result[quantity][name] = values
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                options={k: str(v) for k, v in vars(args).items()},
                times=arrays[0]["times"].tolist(),
                norms=result,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for quantity, norms in result.items():
        print(
            quantity, {name: values["relative_norm"] for name, values in norms.items()}, flush=True
        )


if __name__ == "__main__":
    main()
