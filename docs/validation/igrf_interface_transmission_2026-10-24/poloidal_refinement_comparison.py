"""Separate poloidal source, angular and energy-integration refinements.

Compare identical physical current directions, including all mixed
pairings. Observe the free current field, its zero-normal part, and
the current field corrected to zero TOTAL boundary scalar traces.
The latter two include potential liftings, not new current laws.
These are current-component checks, not complete coupled histories.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import magnetic_energy, potential_traces_from_normal
from kompe import SHBasis
from lower_work_fields import digest
from magnetic_fields import read_arrays
from scipy.linalg import eigh, eigvalsh
from steady_check import INNER, OUTER


def current_forms(degrees, gram, boundary):
    """Retain boundary-normal liftings and their cross energies.

    Potential lifting energy is R^2<U,Br(R)>-a^2<chi,Br(a)>.
    Subtracting it leaves the energy of the zero-normal current field.
    Separately, U=-R*Bcf_current(R) imposes zero TOTAL upper scalar;
    chi=0 leaves the lower potential jump zero. This uses the same
    normal traces and all cross terms, not only current self energy.
    """
    norm = 4 * np.pi / (2 * degrees + 1)
    normal = boundary[:, 0]
    chi, upper = potential_traces_from_normal(degrees, normal)
    lifting = upper.T @ ((OUTER**2 * norm)[:, None] * normal[1])
    lifting -= chi.T @ ((INNER**2 * norm)[:, None] * normal[0])
    zero_scalar = magnetic_energy(
        degrees,
        np.zeros_like(chi),
        -OUTER * boundary[1, 1],
        normal,
        gram,
        current_amplitudes=np.eye(len(gram)),
    )
    return dict(free=gram, zero_normal=gram - lifting, zero_total_scalar=zero_scalar)


def main():
    """Keep the three refinement questions separate on common probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="Earlier fixed-source quadrature report.")
    parser.add_argument("--toroidal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    provenance = {}
    arrays, report = read_arrays(args.refinement.with_suffix(".npz"), provenance)
    toroidal, tr = read_arrays(args.toroidal.with_suffix(".npz"), provenance)
    if report["state_sha256"] != tr["state_sha256"] or report["probes"] != tr["probes"]:
        raise ValueError("Use the same state and current probes for both field components.")
    np.testing.assert_array_equal(arrays["amplitudes"], toroidal["amplitudes"])
    saved = report["probes"].index(["saved-state", None, None])
    fields = {}
    for i, row in enumerate(report["results"]):
        ell = arrays["degrees"][arrays["degrees"] <= row["degree"]]
        key = (row["degree"], row["integration_order"])
        fields[key] = current_forms(ell, arrays["grams"][i], arrays[f"boundary_{i}"])
    degrees = sorted({key[0] for key in fields})
    orders = sorted({key[1] for key in fields})
    latest = fields[max(degrees), max(orders)]
    metrics = {name: toroidal["gap_gram"] + gram for name, gram in latest.items()}
    cases = []
    for degree in degrees:
        for low, high in zip(orders[:-1], orders[1:], strict=True):
            cases.append(
                (
                    dict(change="energy_quadrature", degree=degree, orders=[low, high]),
                    fields[degree, low],
                    fields[degree, high],
                )
            )
    for low, high in zip(degrees[:-1], degrees[1:], strict=True):
        cases.append(
            (
                dict(change="angular_band", degrees=[low, high], order=max(orders)),
                fields[low, max(orders)],
                fields[high, max(orders)],
            )
        )
    if args.previous:
        old, previous = read_arrays(args.previous.with_suffix(".npz"), provenance)
        if (
            previous["state_sha256"] != report["state_sha256"]
            or previous["probes"] != report["probes"]
        ):
            raise ValueError("The previous source must describe the same physical directions.")
        degree = previous["options"]["degree"]
        index = int(np.argmax(previous["options"]["orders"]))
        ell = np.asarray(SHBasis(degree, degree, legendre_method="scipy").n)
        parent_path = Path(previous["options"]["reference"])
        parent = json.loads(parent_path.read_text())
        provenance[str(parent_path)] = digest(parent_path)
        if provenance[str(parent_path)] != previous["provenance"][str(parent_path)]:
            raise ValueError("The previous source settings have changed.")
        cases.append(
            (
                dict(
                    change="source_expansion_and_longitude_sampling",
                    degree=degree,
                    radial_orders=[
                        parent["options"]["radial_order"],
                        report["options"]["radial_order"],
                    ],
                    longitude_samples=[
                        parent["options"]["longitudes"],
                        report["options"]["longitudes"],
                    ],
                    energy_orders=[previous["options"]["orders"][index], max(orders)],
                ),
                current_forms(ell, old["grams"][index], old["traces"][index]),
                fields[degree, max(orders)],
            )
        )
    rows = []
    for controls, old, new in cases:
        observed = {}
        for name, metric in metrics.items():
            scale = np.sqrt(np.diag(metric))
            normalized = metric / scale[:, None] / scale[None, :]
            difference = new[name] - old[name]
            values, vectors = eigh(difference / scale[:, None] / scale[None, :], normalized)
            observed[name] = dict(
                relative_form_extremes=values[[0, -1]].tolist(),
                saved_state_relative_change=float(difference[saved, saved] / metric[saved, saved]),
                worst_unit_diagonal_coordinates=vectors[:, np.argmax(abs(values))].tolist(),
                metric_extreme_eigenvalues=eigvalsh(normalized)[[0, -1]].tolist(),
                raw_scaled_reciprocity=float(
                    np.linalg.norm(normalized - normalized.T) / np.linalg.norm(normalized)
                ),
            )
        rows.append(dict(controls=controls, components=observed))
    for function in (main, current_forms, magnetic_energy, potential_traces_from_normal):
        path = Path(function.__code__.co_filename)
        provenance[str(path)] = digest(path)
    result = dict(
        scope=__doc__,
        state_sha256=report["state_sha256"],
        probes=report["probes"],
        comparisons=rows,
        metric="The SAME finest T+P component form in each comparison, not an independent physical error bound.",
        eigenvalue_convention="Read raw lower triangles, report reciprocity; do not repair matrices or alter eigenvalues.",
        provenance=provenance,
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
