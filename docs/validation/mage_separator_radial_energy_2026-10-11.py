"""Refine radial interpolation without recomputing the Green table.

Integrate changes of the full poloidal current Gram, including the
unchanged paired and grazing sheets' cross terms. Compare cubic and
quintic Hermite interpolation on nested subsets of the SAME P512
table. No current, potential trace, forcing or physical law changes.
The reference is the candidate's cubic P512 field. These increments
change an assembly; they are not corrections to measured residuals.

The two real m=6 phases have identical self-Grams and zero cross-Gram.
Compute one and embed both explicitly. Keep just the matching SH rows
and current columns; zero Fourier couplings need no storage or work.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.basis import BasisSubset
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.check_gap_reconstruction import poloidal_field_interpolator
from scripts.tools.check_grazing_current import grazing_poloidal_coefficients

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_neumann_coefficients


def main():
    """Integrate exact differences of the recorded interpolants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadrature-order", type=int, required=True)
    parser.add_argument("--table", type=Path, help="Optional compact replacement Green table.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    table = Path("simulation/validation-gap-2026-10-07/current32-sector6-field512-P512.npz")
    control = root / "mage_radial_energy_P512_2026-10-08.npz"
    with np.load(geometry) as saved:
        indices = saved["current_indices"]
        native = json.loads(str(saved["metadata_json"]))["source_metadata"]["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    basis = SHBasis(512, 6)
    phase = np.broadcast_to(currents.orders[None, :, None], currents.raw_shape).ravel()
    phase = phase[np.argmax(abs(currents.embedding.to_matrix()), axis=0)]
    selected_phase = np.r_[phase, currents.orders, currents.orders][indices]
    positive, negative = (np.flatnonzero(selected_phase == m) for m in (6, -6))
    assert positive.size == negative.size == 101
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    keep = np.flatnonzero(signed == -6)
    radial_basis = BasisSubset(basis, keep)
    N = radial_basis.n * (radial_basis.n + 1)
    norms = 4 * np.pi / (2 * radial_basis.n + 1)
    with np.load(table) as saved:
        nodes, columns = saved["radii"], saved["current_indices"]
        source_order = int(saved["source_order"])
        selected_columns = np.flatnonzero(phase[columns] == 6)
        np.testing.assert_array_equal(indices[positive[:-2]], columns[selected_columns])
        values = [
            saved[name][:, keep][:, :, selected_columns] for name in ("radial", "tangential")
        ]
    fields = {}
    for degree, panels in ((3, 128), (3, 256), (3, 512), (5, 128), (5, 256), (5, 512)):
        stride = 512 // panels
        fields[degree, panels] = poloidal_field_interpolator(
            radial_basis, nodes[::stride], *(v[::stride] for v in values), degree=degree
        )
    reference_field = fields[3, 512]
    if args.table is not None:
        with np.load(args.table) as saved:
            metadata = json.loads(str(saved["metadata_json"]))
            assert metadata["completed"]
            np.testing.assert_array_equal(saved["harmonic_indices"], keep)
            np.testing.assert_array_equal(saved["current_indices"], indices[positive[:-2]])
            replacement_nodes = saved["radii"]
            panels = int(saved["panels"])
            if panels > 512 or 512 % panels:
                raise ValueError("Replacement panels must nest in the 512-panel energy grid.")
            np.testing.assert_array_equal(nodes[:: 512 // panels], replacement_nodes)
            values = [saved[key] for key in ("radial", "tangential")]
        fields = {
            (degree, panels // stride): poloidal_field_interpolator(
                radial_basis,
                replacement_nodes[::stride],
                *(v[::stride] for v in values),
                degree=degree,
            )
            for degree in (3, 5)
            for stride in (4, 2, 1)
        }
    del values
    increments = {
        key: np.zeros((101, 101)) for key in fields if key != (3, 512) or args.table is not None
    }
    z, w = roots_legendre(args.quadrature_order)
    radii = (nodes[:-1, None] + np.diff(nodes)[:, None] * (z + 1) / 2).ravel()
    weights = (np.diff(nodes)[:, None] * w / 2).ravel()
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        quadrature_order=args.quadrature_order,
        energy_quadrature_panels=512,
        reference_interpolation_degree=3,
        reference_panels=512,
        replacement_table=None if args.table is None else str(args.table),
        cases=[],
        sources=[],
    )
    for p in (
        Path(__file__),
        geometry,
        table,
        control,
        Path("scripts/tools/check_gap_reconstruction.py"),
        Path("scripts/tools/check_grazing_current.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
    ):
        report["sources"].append(
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        )
    if args.table is not None:
        report["sources"].append(
            dict(
                path=str(args.table.resolve()),
                sha256=hashlib.sha256(args.table.read_bytes()).hexdigest(),
            )
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for first in range(0, len(radii), 4):
        r, weight = radii[first : first + 4], weights[first : first + 4]
        selected, value, derivative, angular, phase_derivative = _junction_neumann_coefficients(
            basis, np.array([6]), r / a, R / a, source_order
        )
        rows = np.searchsorted(keep, selected)
        np.testing.assert_array_equal(keep[rows], selected)
        paired = np.zeros((2, len(r), len(keep), 1))
        paired[0, :, rows] = (-derivative[..., None] * phase_derivative).transpose(1, 0, 2)
        paired[1, :, rows] = (
            (angular - a / r[:, None] * value)[..., None] * phase_derivative
        ).transpose(1, 0, 2)
        grazing = np.stack(
            grazing_poloidal_coefficients(
                basis,
                np.array([6]),
                r,
                inner_radius=a,
                outer_radius=R,
                quadrature_order=source_order,
            )
        )[:, :, keep]
        W = (weight * r**2)[:, None] * norms[None, :] / MU0
        measure = np.sqrt(np.stack((W, W * N[None, :])))
        base_regular = np.stack(reference_field(r))
        base = (
            np.concatenate((base_regular, paired, grazing), axis=-1) * measure[..., None]
        ).reshape(-1, 101)
        for key, increment in increments.items():
            # Only the regular-current part changes. The zero columns
            # keep its cross terms with both unchanged sheet families.
            delta = np.zeros_like(base).reshape(2, len(r), len(keep), 101)
            delta[..., :-2] = (np.stack(fields[key](r)) - base_regular) * measure[..., None]
            delta = delta.reshape(-1, 101)
            cross = delta.T @ base
            increment += cross + cross.T + delta.T @ delta
        if first % 256 == 0:
            report["progress"] = dict(
                sampled_radii=first + len(r),
                total_radii=len(radii),
                elapsed_seconds=perf_counter() - started,
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(report["progress"], flush=True)
    arrays = dict(current_indices=indices)
    for (degree, panels), increment in increments.items():
        full = np.zeros((len(indices), len(indices)))
        for ids in (positive, negative):
            full[np.ix_(ids, ids)] = increment
        key = f"H{degree}_P{panels}/increment"
        arrays[key] = full
        report["cases"].append(dict(interpolation_degree=degree, panels=panels, key=key))
    if args.table is None:
        saved = np.load(control)
        for panels in (128, 256):
            expected = -saved["Q12/P512/increment"]
            if panels == 128:
                expected = expected - saved["Q12/P256/increment"]
            error = arrays[f"H3_P{panels}/increment"] - expected
            report["cases"][(0 if panels == 128 else 1)]["maximum_original_replay_fraction"] = (
                float(np.max(abs(error)) / np.max(abs(expected)))
            )
        saved.close()
    report.update(completed=True, elapsed_seconds=perf_counter() - started)
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["cases"], flush=True)


if __name__ == "__main__":
    main()
