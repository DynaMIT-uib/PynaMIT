"""Locate ribbon errors using independent steady voltages at each end.

Reuse hash-verified physical Green observations of the exact state.
Compare each endpoint's electric line integral with the independent
scalar voltage difference, including its sign. The same voltage is
required at conjugate ends. Its two biases therefore explain the
ribbon defect without a fitted field or another magnetic evaluation.
Crossing loops retain both regions but are not conjugate ribbons.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import UNIT
from lower_work_fields import digest
from steady_check import read_steady
from steady_reference_comparison import reference_fields, voltage
from steady_ribbon_checks import upper_geometry
from steady_voltage import read_reference


def exact_arc_voltage(table, mask, axis, references):
    """Signed potential difference at the actual path corners."""
    labels = table["labels"]
    ends = np.repeat(labels[mask][:1], 2, axis=0)
    ends[:, axis] = [labels[:, axis].min(), labels[:, axis].max()]
    corners = dict(
        labels=ends,
        region=np.repeat(table["region"][mask][:1], 2),
        leg=np.repeat(table["leg"][mask][:1], 2),
    )
    J = table["surface_jacobian"][mask]
    dq = np.linalg.solve(
        J @ J.transpose(0, 2, 1), np.einsum("pac,pc->pa", J, table["tangent"][mask])[..., None]
    )[..., 0]
    direction = np.sign(dq[:, axis].sum())
    return np.array(
        [
            -direction
            * np.diff(voltage.potential_traces(corners, **r["space"])[0] @ r["state"])[0]
            * UNIT
            for r in references
        ]
    )


def main():
    """Attribute path defects to their individual boundary ends."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    path_report = json.loads(args.paths.read_text())
    h, geometry, parent = read_steady(Path(path_report["options"]["steady"]))
    if parent["sha256"] != path_report["reference_sha256"]:
        parser.error("Changed observed physical state.")
    references, provenance = [], {str(args.paths): digest(args.paths)}
    states_path = Path(path_report["states"])
    if digest(states_path) != path_report["states_sha256"]:
        parser.error("Changed observed state columns.")
    with np.load(states_path) as z:
        np.testing.assert_array_equal(z["states"][:, -1], h["steady"])
    provenance[str(states_path)] = path_report["states_sha256"]
    for path in args.voltage:
        arrays = path.with_suffix(".npz")
        references.append(read_reference(path, parent["provenance"][parent["geometry"]]))
        provenance.update({str(p): digest(p) for p in (path, arrays)})
    rows = []
    for record in path_report["observations"]:
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            parser.error(f"Changed physical observations: {path}")
        provenance[str(path)] = record["sha256"]
        with np.load(path) as z:
            lower = dict(z)
        for boundary in ("lower", "upper") if "upper_points" in lower else ("lower",):
            table = lower
            if boundary == "upper":
                table = upper_geometry(geometry, lower)
                np.testing.assert_allclose(table["points"], lower["upper_points"], atol=2e-14)
                table.update(tangent=lower["upper_tangent"], electric=lower["upper_electric"])
            _, reference_E = reference_fields(table, references)
            a, v = table["labels"][:, :2].T
            arcs = []
            if len(np.unique(table["region"])) == 1:
                arcs = list(enumerate((v == v.min(), v == v.max(), a == a.min(), a == a.max())))
            for edge, mask in [(-1, np.ones(len(a), dtype=bool)), *arcs]:
                actual = UNIT * np.einsum(
                    "pci,pc->i", table["electric"][mask], table["tangent"][mask]
                )
                integrated = UNIT * np.einsum(
                    "pci,pc->i", reference_E[mask], table["tangent"][mask]
                )
                exact = (
                    np.zeros(len(references))
                    if edge == -1
                    else exact_arc_voltage(table, mask, int(edge >= 2), references)
                )
                rows.append(
                    dict(
                        observation=path.name,
                        boundary=boundary,
                        edge=edge,
                        physical_voltages_V=actual.tolist(),
                        exact_reference_voltages_V=exact.tolist(),
                        reference_integral_error_V=(integrated - exact).tolist(),
                        endpoint_bias_V=(actual[:, None] - exact).tolist(),
                    )
                )
    dependencies = [
        Path(__file__),
        Path(reference_fields.__code__.co_filename),
        Path(read_reference.__code__.co_filename),
        Path(voltage.potential_traces.__code__.co_filename),
        Path(upper_geometry.__code__.co_filename),
    ]
    provenance.update({str(p): digest(p) for p in dependencies})
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=parent["sha256"],
        cases=path_report["cases"],
        voltage=[str(p) for p in args.voltage],
        rows=rows,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Maximum reference path quadrature error (mV):",
        1000 * max(abs(v) for row in rows for v in row["reference_integral_error_V"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
