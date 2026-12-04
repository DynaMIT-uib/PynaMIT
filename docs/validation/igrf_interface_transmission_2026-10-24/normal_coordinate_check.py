"""Verify an exact energy-coordinate change on saved magnetic fields.

The current particular field is made zero-normal on both spheres by
subtracting a potential field. Add that same potential to the free
potential coordinates. Neither total boundary normal is clamped, no
current or sheet is removed, and the physical field and loads must
remain unchanged. This does not establish convergence of an SH tail
or supply a time-dependent full-state energy operator.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from coupled_magnetic_check import field_and_energy
from experiments.igrf.spectral_energy import (
    boundary_trace_coefficients,
    potential_modes,
    potential_traces_from_normal,
)
from kompe import SHBasis
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER


def main():
    """Compare both decompositions without changing any saved field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    checks, provenance = [], {}
    for path in args.observations:
        report = json.loads(path.read_text())
        data_path = path.with_suffix(".npz")
        digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if digest != report["sha256"]:
            raise ValueError("Changed magnetic observation: " + str(data_path))
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance[str(data_path)] = digest
        with np.load(data_path) as data:
            degree = report["options"]["degree"]
            basis = SHBasis(degree, degree, legendre_method="scipy")
            ell = np.asarray(basis.n)
            np.testing.assert_array_equal(ell, data["degrees"])
            currents = dict(
                basis=basis,
                source="independent-segments",
                current_field="free",
                coefficients=data["coefficients"],
            )
            radii = (data["radii"][:, None] + data["step"] * np.array([-2, -1, 0, 1, 2])).ravel()
            green_order = report["options"]["green_order"]
            field, boundary, energy = field_and_energy(
                currents,
                data["traces"][0, 0],
                data["traces"][1, 0],
                radii=radii,
                green_order=green_order,
                energy_order=report["options"]["energy_order"],
            )
            chi = data["traces"][0, 0]
            U = data["traces"][1, 0] - OUTER * boundary[1, 1]
            image_chi, image_U = potential_traces_from_normal(ell, boundary[:, 0])
            zero = dict(currents, current_field="zero-normal")
            zero_boundary = magnetic_field_coefficients(
                zero, [INNER, OUTER], quadrature_order=green_order
            )
            changed = magnetic_field_coefficients(zero, radii, quadrature_order=green_order)
            changed += np.stack(
                [potential_modes(ell, r, chi + image_chi, U + image_U) for r in radii]
            )
            old_loads = boundary_trace_coefficients(ell, chi, U, boundary)
            new_loads = boundary_trace_coefficients(
                ell, chi + image_chi, U + image_U, zero_boundary
            )
            checks.append(
                dict(
                    observation=str(path),
                    state_sha256=report["state_sha256"],
                    degree=degree,
                    repeated_field_relative=float(
                        np.linalg.norm(
                            field.reshape(data["magnetic_stencils"].shape)
                            - data["magnetic_stencils"]
                        )
                        / np.linalg.norm(field)
                    ),
                    transformed_field_relative=float(
                        np.linalg.norm(changed - field) / np.linalg.norm(field)
                    ),
                    transformed_loads_relative=float(
                        np.linalg.norm(new_loads - old_loads) / np.linalg.norm(old_loads)
                    ),
                    zero_normal_relative=float(
                        np.linalg.norm(zero_boundary[:, 0]) / np.linalg.norm(boundary[:, 0])
                    ),
                    energy=energy,
                )
            )
    for function in (main, field_and_energy, potential_modes, magnetic_field_coefficients):
        path = Path(function.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        checks=checks,
        provenance=provenance,
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
