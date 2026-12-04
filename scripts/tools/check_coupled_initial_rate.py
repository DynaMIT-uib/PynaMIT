"""Check initial surface Faraday against rigid rotation of the IGRF.

Before the step both boundary electric fields are curl-free up to the
measured steady defect. The magnetic state is continuous at the step.
Only the upper drive changes: its normal induction is
-delta_omega * d_phi(B0r). Compare this independent target with the
normal rates of the reconstructed fields, not with a fitted work row.
All radial components use the outward spherical direction on both
boundaries. Report area RMS by degree, including the zero-target modes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.observe_coupled_fields import INNER, OUTER, potential_modes


def rigid_rotation_rate(background, radial, observed, angular_speed):
    """Return -omega * d_phi(Br) in the observed real SH basis."""
    nc = len(background.cosine_index_pairs)
    cosine = dict(zip(background.cosine_index_pairs, radial[:nc], strict=True))
    sine = dict(zip(background.sine_index_pairs, radial[nc:], strict=True))
    # Modes absent from the background have exactly zero forcing.
    return angular_speed * np.array(
        [-m * sine.get((n, m), 0.0) for n, m in observed.cosine_index_pairs]
        + [m * cosine.get((n, m), 0.0) for n, m in observed.sine_index_pairs]
    )


def rms_by_degree(degrees, coefficients):
    """Whole-sphere RMS of each Schmidt degree, from 1 to L."""
    return np.sqrt(
        [np.bincount(degrees, weights=row**2 / (2 * degrees + 1))[1:] for row in coefficients]
    )


def main():
    """Observe one or more histories of the same benchmark and step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("magnetic", type=Path, nargs="+", help="Magnetic observation JSONs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh result path.")
    background, coefficients = igrf_coefficients()
    radial = (background.n + 1) * OUTER ** (-background.n - 2) * coefficients
    rows, pairs, samples, provenance = [], [], [], {}
    for path in args.magnetic:
        magnetic = json.loads(path.read_text())
        options = magnetic["options"]
        trajectory = Path(options["trajectory"])
        report = json.loads(trajectory.with_suffix(".json").read_text())
        if report["sha256"] != magnetic["trajectory_sha256"]:
            raise ValueError(f"Different trajectory in {path} and {trajectory}.")
        manifest = trajectory.parent / "inputs.json"
        for p in (path, trajectory.with_suffix(".json"), manifest):
            provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        for p, expected in (
            (path.with_suffix(".npz"), magnetic["sha256"]),
            (trajectory, report["sha256"]),
        ):
            with p.open("rb") as f:
                provenance[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
            if provenance[str(p)] != expected:
                raise ValueError(f"Changed observation or trajectory: {p}")
        units = report["units"]
        scale = units["magnetic_scale_T"]
        delta_omega = (
            (report["controls"]["drive_scale"] - 1) * 100 / (OUTER * units["reference_radius_m"])
        )
        basis = SHBasis(options["degree"], options["degree"], legendre_method="scipy")
        with np.load(path.with_suffix(".npz")) as observed:
            times = observed["times"]
            np.testing.assert_array_equal(times, report["controls"]["times"])
            if times[0] != 0:
                raise ValueError("The first saved field must be the steady initial state.")
            degrees = observed["degrees"]
            np.testing.assert_array_equal(basis.n, degrees)
            # Columns are states followed by rates, not adjacent times.
            traces = observed["traces"][..., [0, len(times)]]
            current = observed["current_boundary"][..., [0, len(times)]]
        upper = traces[1, 0] - OUTER * current[1, 1]
        normal = scale * np.stack(
            [
                current[s, 0] + potential_modes(degrees, r, traces[0, 0], upper)[0]
                for s, r in enumerate((INNER, OUTER))
            ]
        )
        expected = np.zeros_like(normal[..., 1])
        expected[1] = scale * rigid_rotation_rate(background, radial, basis, delta_omega)
        error = rms_by_degree(degrees, normal[..., 1] - expected)
        rows.append(
            dict(
                magnetic=str(path),
                trajectory_sha256=report["sha256"],
                dimension=report["dimension"],
                controls=options,
                error_rms_by_degree_T_per_s=error.tolist(),
                all_observed_error_rms_T_per_s=np.linalg.norm(error, axis=1).tolist(),
                target_rms_T_per_s=np.linalg.norm(
                    rms_by_degree(degrees, expected), axis=1
                ).tolist(),
            )
        )
        for previous, (other_degrees, other, other_id) in enumerate(samples):
            if other_id != provenance[str(manifest)]:
                raise ValueError(
                    "Compare the same frozen spatial model, initialization and forcing."
                )
            cutoff = min(degrees.max(), other_degrees.max())
            common, old = degrees <= cutoff, other_degrees <= cutoff
            np.testing.assert_array_equal(degrees[common], other_degrees[old])
            change = normal[:, common] - other[:, old]
            pairs.append(
                dict(
                    rows=[previous, len(rows) - 1],
                    field_change_rms_by_degree_T=rms_by_degree(
                        degrees[common], change[..., 0]
                    ).tolist(),
                    rate_change_rms_by_degree_T_per_s=rms_by_degree(
                        degrees[common], change[..., 1]
                    ).tolist(),
                )
            )
        samples.append((degrees, normal, provenance[str(manifest)]))
    source = Path(__file__)
    for p in (
        source,
        Path(igrf_coefficients.__code__.co_filename),
        Path(potential_modes.__code__.co_filename),
    ):
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        sides=["lower", "upper"],
        degrees="Arrays start at degree 1.",
        rows=rows,
        comparisons=pairs,
        provenance=provenance,
        executed_source=source.read_text(),
        full_model_accepted=False,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in rows:
        print(row["dimension"], row["controls"]["degree"], row["all_observed_error_rms_T_per_s"])


if __name__ == "__main__":
    main()
