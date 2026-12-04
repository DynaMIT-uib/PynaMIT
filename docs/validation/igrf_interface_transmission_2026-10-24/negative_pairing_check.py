"""Isolate lower cross-energy errors on fixed negative-energy probes.

Separate free/tied scalar contributions before testing individual
Biot--Savart source elements. Compare surface Stokes quadrature with
the analytically integrated harmonic kernel on the SAME source and
scalar field. Source distance and surface quadrature vary separately.
This is a diagnostic, not a replacement energy or trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dynamic_current_flux import inner_normal_moments
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from kompe import SHBasis
from potential_current_energy import source_current_pairing, stokes_current_pairing
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import INNER, read_steady
from weak_potential_energy import potential_sources


def main():
    """Keep the fields fixed while isolating the observation rule."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24, 48])
    parser.add_argument("--longitudes", type=int, default=192)
    parser.add_argument("--poisson-order", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}

    def record(path):
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if report["sha256"] != digest:
            raise ValueError(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
        return report

    report = record(args.diagnostic)
    energy_path = Path(report["options"]["energy"])
    er = record(energy_path)
    reference = Path(er["options"]["reference"])
    record(reference)
    h, geometry, parent = read_steady(reference)
    if parent["sha256"] != er["reference_sha256"]:
        raise ValueError("Different physical trial.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    with np.load(args.diagnostic) as data:
        fields, ell = data["fields"], data["degrees"]
    with np.load(energy_path) as data:
        scalar = data["lower_jump"][:, :lc] @ fields[:lc]
        tied = data["lower_jump"][:, first:] @ fields[first:]
        normal = data["current_normal"][0] @ fields[first:]
    path = Path(er["options"]["lower_current_pairing"])
    record(path)
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    decomposition = {}
    with np.load(path) as data:
        potential = data["potential_amplitudes"].T @ fields
        for name, rows, coefficients in (
            ("free", slice(None, lc), scalar),
            ("tied", slice(lc, None), tied),
        ):
            decomposition[name] = {
                family: np.diag(-potential[rows].T @ data[family][rows] @ fields[first:]).tolist()
                for family in ("closed", "cap", "sheet")
            }
            decomposition[name]["harmonic_by_degree"] = {
                str(degree): np.diag(
                    -coefficients[ell <= degree].T
                    @ (norm[ell <= degree, None] * normal[ell <= degree])
                ).tolist()
                for degree in (12, 32, 64, 96)
            }

    # Probe real traced current directions at ordinary and near-endpoint
    # locations. These kernel tests do not change the FAC sources.
    positions, directions, labels_saved = [], [], []
    for region, name in enumerate(("closed", "cap")):
        angle, longitude, fraction = np.meshgrid(
            [0.3, 0.8, 1.3], [0.23, 1.41], [0.5, 0.99, 0.9994], indexing="ij"
        )
        labels = np.column_stack((angle.ravel(), longitude.ravel(), fraction.ravel()))
        x, jacobian = tube_jacobian(geometry[name], labels)
        positions.append(x.reshape(-1, 3))
        directions.append(jacobian[:, 2].reshape(-1, 3))
        labels_saved.extend([region, leg, *label] for label in labels for leg in (0, 1))
    positions, directions = np.concatenate(positions), np.concatenate(directions)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    basis = SHBasis(int(ell.max()), int(ell.max()), legendre_method="scipy")
    moments = inner_normal_moments(
        positions, directions[..., None] * np.eye(len(positions))[:, None], basis, radius=INNER
    )
    exact = scalar.T @ (norm[:, None] * moments)
    low = scalar[ell <= 64].T @ (norm[ell <= 64, None] * moments[ell <= 64])
    coefficients = lower_potential_coefficients(trial, trial["projection"], fields[:lc])
    rows = []
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        decomposition=decomposition,
        source_labels=labels_saved,
        source_height=(np.linalg.norm(positions, axis=1) - INNER).tolist(),
        harmonic_pairing=exact.tolist(),
        harmonic_64_96_change=(exact - low).tolist(),
        quadrature=rows,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    if args.poisson_order is not None:
        x, _, charges, _ = potential_sources(
            trial,
            geometry,
            fields[:lc],
            order=args.poisson_order,
            longitudes=args.longitudes,
            degree=1,
            radial_source="continuous",
        )
        pairing = source_current_pairing(
            x, charges, positions, directions, np.eye(len(positions)), radius=INNER
        )
        result["poisson_pairing"] = pairing.tolist()
        result["poisson_difference"] = (pairing - exact).tolist()
        result["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            "Poisson order",
            args.poisson_order,
            "max absolute",
            np.max(abs(pairing - exact)),
            "seconds",
            round(result["elapsed_seconds"], 1),
            flush=True,
        )
        del x, charges
    for order in args.orders:
        table = chart_quadrature(
            geometry,
            "inner",
            order=order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
        )
        pairing = np.zeros_like(exact)
        for start in range(0, len(table["points"]), 256):
            part = {k: v[start : start + 256] for k, v in table.items()}
            _, gradient = lower_potential_traces(
                trial,
                geometry,
                part,
                trial["projection"],
                coefficients=coefficients,
                include_scalar=False,
            )
            weights = -part["weights"][:, None, None] * np.cross(
                part["points"][..., None] / INNER, gradient, axisa=1, axisb=1, axisc=1
            )
            pairing += stokes_current_pairing(
                part["points"],
                weights.transpose(1, 0, 2),
                positions,
                directions,
                np.eye(len(positions)),
            )
        difference = pairing - exact
        row = dict(
            order=order,
            pairing=pairing.tolist(),
            difference=difference.tolist(),
            relative_source_error=(
                np.linalg.norm(difference, axis=0) / np.linalg.norm(exact, axis=0)
            ).tolist(),
        )
        rows.append(row)
        result["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            "Surface order",
            order,
            "max absolute",
            np.max(abs(difference)),
            "seconds",
            round(result["elapsed_seconds"], 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
