"""Change the energy cutoff without evolving a different trajectory.

Reassemble the full gap-plus-ball energy, including all cross terms,
using the same regional scalar jumps and current coordinates. Evaluate
every matrix on the supplied state and ODE rate. A poorly resolved
energy form is reported, never repaired or used for a time solve.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from lower_enrichment import lower_energy
from scripts.tools.check_igrf_loaded import energy_resolution
from scripts.tools.check_igrf_source_solve import energy_check
from upper_projection import upper_energy


def main():
    """Separate physical-energy integration from time integration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed energy check.")
    root = Path(__file__).parent
    source_path = root.parent / "igrf_work_resolution_audit_2026-10-14/energy-fine-l48.sources.npz"
    h, sources = (dict(np.load(p)) for p in (args.history, source_path))
    basis = SHBasis(
        int(h["lower_interface_degree"]), int(h["lower_interface_degree"]), legendre_method="scipy"
    )
    reference = energy_check(h, h["state"], h["rate"], h["times"])
    results = []
    for path in args.baseline:
        baseline = dict(np.load(path))
        for key in ("coordinates", "lower_potential_degree", "upper_potential_coordinates"):
            np.testing.assert_array_equal(h[key], baseline[key])
        H = lower_energy(baseline, basis, h["lower_interface_coefficients"], sources)
        # Reprojected upper traces require all their cross terms too.
        # The baseline supplies current self-energy, not an old upper
        # projection that may silently replace this history's field.
        cutoff = int(baseline["energy_degree"])
        correction_basis = SHBasis(
            int(h["boundary_correction_degree"]),
            int(h["boundary_correction_degree"]),
            legendre_method="scipy",
        )
        H = upper_energy(
            dict(
                h,
                H=H,
                energy_degree=cutoff,
                boundary_correction_coefficients=h["boundary_correction_coefficients"][
                    np.asarray(correction_basis.n) <= cutoff
                ],
            ),
            sources,
            h["upper_interface_coefficients"],
        )
        if int(baseline["energy_degree"]) == int(h["energy_degree"]):
            np.testing.assert_allclose(H, h["H"], rtol=0, atol=2e-15)
        T = h["evolution_coordinates"]
        reduced = T.T @ H @ T
        minimum = float(np.linalg.eigvalsh(reduced)[0])
        check = energy_check(dict(h, H=H), h["state"], h["rate"], h["times"])
        row = dict(
            energy_degree=int(baseline["energy_degree"]),
            minimum_energy_eigenvalue=minimum,
            positive_energy=minimum > 0,
            energy_resolution=energy_resolution(reduced),
            energy_relative_increment=float(
                np.max(abs(np.array(check["energy"]) / reference["energy"] - 1))
            ),
            energy_rate_relative_increment=float(
                np.max(
                    abs(
                        np.array(check["energy_rate"])[1:] / np.array(reference["energy_rate"])[1:]
                        - 1
                    )
                )
            ),
            energy=check,
        )
        results.append(row)
        print({k: v for k, v in row.items() if k != "energy"}, flush=True)
    paths = [
        Path(__file__),
        root / "lower_enrichment.py",
        root / "upper_projection.py",
        args.history,
        source_path,
        *args.baseline,
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history=str(args.history),
                note="Cutoff increments are not bounds on the omitted tail. Nonpositive forms are failed integration controls, not physical evolution matrices.",
                reference_energy=reference,
                results=results,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
