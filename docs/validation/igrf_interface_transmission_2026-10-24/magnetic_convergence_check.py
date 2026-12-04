"""Compare magnetic observers and exact sheet energy on one state.

Keep harmonic increments separate from source/radial quadrature
changes. Complete the known sheet--sheet toroidal term by an exact
Green identity, not by fitting or extrapolating the energy tail.
Report the remaining potential, poloidal and volume-current tails;
success here is not a dynamic Faraday or full-state operator test.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER


def energy_spectrum(data, options):
    """Integrate the total field before dividing energy into degrees."""
    basis = SHBasis(options["degree"], options["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    current = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=data["coefficients"],
    )
    if current["coefficients"].shape[-1] != 1:
        raise ValueError("This comparison observes one physical state, not unit fields.")
    chi = data["traces"][0, 0]
    U = data["traces"][1, 0] - OUTER * data["current_boundary"][1, 1]

    def field(radius):
        particular = magnetic_field_coefficients(
            current, [radius], quadrature_order=options["green_order"]
        )[0]
        return (particular + potential_modes(ell, radius, chi, U))[..., 0]

    components = np.zeros((4, len(ell)))
    components[0] = INNER**3 * norm / ell * field(INNER)[0] ** 2
    z, w = roots_legendre(options["energy_order"])
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        metric = weight * radius**2 * norm * np.stack((np.ones_like(N), N, N))
        components[1:] += metric * field(radius) ** 2
    return np.stack([np.bincount(ell, weights=c) for c in components])


def main():
    """Preserve signed comparisons and the exact observation inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, nargs="+", required=True)
    parser.add_argument("--sheets", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    provenance, state = {}, None
    records, arrays = [], []
    for path in (*args.observations, *args.sheets):
        report = json.loads(path.read_text())
        array_path = path.with_suffix(".npz")
        digest = hashlib.sha256(array_path.read_bytes()).hexdigest()
        if digest != report["sha256"]:
            raise ValueError("Changed observation: " + str(array_path))
        if state is not None and state != report["state_sha256"]:
            raise ValueError("All observations must describe the identical state.")
        state = report["state_sha256"]
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance[str(array_path)] = digest
        records.append(report)
        with np.load(array_path) as data:
            arrays.append(dict(data))
    count = len(args.observations)
    sheet_results = records[count:]
    rows, changes = [], []
    previous = None
    for path, report, data in zip(args.observations, records[:count], arrays[:count], strict=True):
        degree = report["options"]["degree"]
        spectrum = energy_spectrum(data, report["options"])
        finite = report["finite_band_energy"]["direct"][0][0]
        completed = []
        for sheet_path, sheet in zip(args.sheets, sheet_results, strict=True):
            selected = sheet["options"]["degrees"].index(degree)
            correction = sheet["missing_sheet_toroidal"][selected]
            completed.append(
                dict(
                    sheet_observation=str(sheet_path),
                    sheet_completion=correction,
                    total=finite + correction,
                )
            )
        row = dict(
            observation=str(path),
            degree=degree,
            options=report["options"],
            finite_energy=finite,
            sheet_completed_energy=completed,
            component_names=["lower_ball", "gap_radial", "gap_cf", "gap_df"],
            energy_per_degree=spectrum.tolist(),
            relative_spectrum_identity=float(abs(spectrum.sum() - finite) / abs(finite)),
            physical_checks=report["checks"],
        )
        if previous is not None:
            prev, prev_data = previous
            common_degree = min(degree, prev["degree"])
            selected, before = (
                data["degrees"] <= common_degree,
                prev_data["degrees"] <= common_degree,
            )
            a, b = (
                data["magnetic_stencils"][..., selected, :],
                prev_data["magnetic_stencils"][..., before, :],
            )
            np.testing.assert_array_equal(data["radii"], prev_data["radii"])
            np.testing.assert_array_equal(data["step"], prev_data["step"])
            changes.append(
                dict(
                    observations=[prev["observation"], str(path)],
                    degrees=[prev["degree"], degree],
                    relative_common_field_change=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                    relative_finite_energy_change=(finite - prev["finite_energy"]) / finite,
                    relative_sheet_completed_changes=[
                        (new["total"] - old["total"]) / new["total"]
                        for new, old in zip(completed, prev["sheet_completed_energy"], strict=True)
                    ],
                )
            )
        previous = row, data
        rows.append(row)
        print("Compared magnetic degree", degree, "energy", finite, flush=True)
    for function in (main, potential_modes, magnetic_field_coefficients):
        path = Path(function.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        state_sha256=state,
        provenance=provenance,
        comparisons=rows,
        changes=changes,
        sheet_controls=[
            {
                k: r[k]
                for k in (
                    "options",
                    "complete_sheet_toroidal",
                    "finite_sheet_toroidal",
                    "relative_reciprocity_error",
                    "elapsed_seconds",
                )
            }
            for r in sheet_results
        ],
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(changes, indent=2), flush=True)


if __name__ == "__main__":
    main()
