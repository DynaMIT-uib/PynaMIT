"""Check stored Green samples along the actual forcing-jump directions.

Evaluate the original force-free volume-current projection, not a curl
of its radial interpolant. Contract the nine known rate jumps before
Green integration. Both Fourier phases remain. Compare identical table
nodes at Green orders 64/96/128, with unchanged harmonic degree and
source quadrature. This checks samples, not interpolation or a re-solve.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.math import as_linear_map
from scripts.tools.check_gap_reconstruction import (
    continuous_poloidal_coefficients,
    dipole_current_log_coefficients,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Check Green samples independently of radial node density."""
    root = Path("docs/validation")
    output = root / "mage_separator_green_samples_2026-10-11.json"
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    table = Path("simulation/validation-gap-2026-10-07/current32-sector6-field512-P512.npz")
    forcing = root / "mage_separator_forcing_Q64_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    started = perf_counter()
    with np.load(geometry) as saved:
        native = json.loads(str(saved["metadata_json"]))["source_metadata"]["native"]
        U = saved["Pu"].shape[1]
        indices = saved["current_indices"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis = SHBasis(512, 6)
    with np.load(forcing) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["completed"] and metadata["cases"][6]["degree"] == 32
        rate = saved["rates"][U : U + len(indices), 6]
    regular = indices < currents.coefficient_count
    coefficients = np.zeros((currents.coefficient_count, rate.shape[1]))
    coefficients[indices[regular]] = rate[regular]
    coordinates = as_linear_map(coefficients)
    selected_nodes = [128, 256, 384, 504]
    with np.load(table) as saved:
        np.testing.assert_array_equal(saved["current_indices"], indices[regular])
        radii = saved["radii"][selected_nodes]
        original = np.stack(
            [saved[key][selected_nodes] @ rate[regular] for key in ("radial", "tangential")]
        )
        source_order = int(saved["source_order"])
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    weights = np.stack((norm, n * (n + 1) * norm)) / (4 * np.pi)

    def angular_rms(values):
        return np.sqrt(np.einsum("cn,crnk->crk", weights, values**2))

    scale = angular_rms(original).max(axis=1)
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        table_node_indices=selected_nodes,
        radii_m=radii.tolist(),
        samples=metadata["samples"],
        field_parts=["radial", "horizontal_poloidal"],
        field_axes=["part", "radius", "SH_coefficient", "knot"],
        fixed_angular_rms_scale_T_s=scale.tolist(),
        source_order=source_order,
        checks=[],
        sources=[],
    )
    for p in (
        Path(__file__),
        table,
        forcing,
        geometry,
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
    ):
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    arrays = dict(original=original)
    sampled, last = 0, 0.0

    def source(r):
        nonlocal sampled, last
        values = (
            currents.projection_operator(
                basis, r, component="divergence_free", quadrature_order=source_order
            )
            @ coordinates
        )
        sampled += len(r)
        elapsed = perf_counter() - started
        if elapsed - last > 30:
            report["progress"] = dict(source_radii=sampled, elapsed_seconds=elapsed)
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(report["progress"], flush=True)
            last = elapsed
        return values.to_array()

    for order in (64, 96, 128):
        report["active_green_order"] = order
        output.write_text(json.dumps(report, indent=2) + "\n")
        values = np.stack(
            continuous_poloidal_coefficients(
                basis,
                source,
                radii,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=order,
                logarithmic_coefficients=lambda r: dipole_current_log_coefficients(
                    currents, basis, r, coefficients=coefficients
                ),
            )
        )
        arrays[f"Q{order}/field"] = values
        discrepancy = angular_rms(values - original) / scale[:, None, :]
        report["checks"].append(
            dict(
                green_order=order,
                table_sample_error_fraction=discrepancy.tolist(),
                maximum_table_sample_error_fraction=discrepancy.max(axis=(1, 2)).tolist(),
                elapsed_seconds=perf_counter() - started,
            )
        )
        np.savez_compressed(output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report))
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["checks"][-1]["maximum_table_sample_error_fraction"], flush=True)
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    np.savez_compressed(output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report))
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
