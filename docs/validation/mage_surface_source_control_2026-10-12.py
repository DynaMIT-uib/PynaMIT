"""Refine the current Green integrals in the P256 sheet electric field.

Only the volume-current toroidal field depends on this source order.
The paired/terminating fields and the regional potential gradient are
unchanged. The sheet law and weak curl are linear, so their increments
cancel exactly. Integrate the signed volume contribution rather than
repeat those expensive unchanged terms. This is a diagnostic increment,
not a subtracted residual, altered history or fitted field correction.
Magnetic normal-field source/image controls remain separate.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_lifted_surface_modes import fourier_curl_moments
from scripts.tools.check_normal_trace import sheet_electric_field

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Keep the same quadrature, coordinates, samples and two phases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    root = Path("docs/validation")
    history = root / "mage_panel_green_P256_history_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    anchor = root / "mage_panel_green_P256_surface_modes_2026-10-11.json"
    reference = json.loads(anchor.read_text())
    assert reference["completed"] and reference["quadrature_orders"][-1] == 8192
    with np.load(geometry) as saved:
        meta = json.loads(str(saved["metadata_json"]))["source_metadata"]
        U, indices = saved["Pu"].shape[1], saved["current_indices"]
    with np.load(history) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        state = saved["D192/base_state"][U : U + len(indices)]
    assert metadata["completed"] and metadata["samples"] == reference["samples"]
    settings, native = meta["settings"], meta["native"]
    assert settings["conductance_contrast"][1] == 0
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    selected = indices < currents.coefficient_count
    batch = state.shape[1:]
    state = state[selected].reshape(selected.sum(), -1)
    indices = indices[selected]
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][name] for name in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, batch[0]) for v in (etaP, etaH))
    basis = SHBasis(3072, 6)
    rows = np.asarray(basis.index_pairs)[:, 1] == 6
    degrees = np.arange(6, 3073)
    orders = [64, 128, 256]
    grid = dipole_boundary_grid(currents, 8192, 1, closed_coordinate="sine")
    curls = np.zeros((len(orders), len(degrees), 2, state.shape[1]))
    started, last = perf_counter(), 0.0
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        samples=metadata["samples"],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        quadrature_order=8192,
        source_orders=orders,
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                history,
                geometry,
                anchor,
                Path(__file__),
                Path("scripts/tools/check_lifted_surface_modes.py"),
                Path("scripts/tools/check_normal_trace.py"),
                Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
            )
        ],
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for first in range(0, grid.size, 128):
        part = slice(first, first + 128)
        theta = np.deg2rad(grid.theta[part])
        P_all = np.asarray(basis.legendre(theta))
        P, dP = P_all[:, rows], np.asarray(basis.legendre_derivative(theta, P_all))[:, rows]
        weights = np.asarray(grid.area_weights[part]) / (2 * np.pi)
        for i, order in enumerate(orders):
            electric = []
            for phi in (0, 15):
                points = SphericalGrid(theta=grid.theta[part], phi=phi)
                toroidal = (
                    currents.toroidal_field_operator(points, a, quadrature_order=order).to_array()[
                        ..., indices
                    ]
                    @ state
                )
                K = np.stack((-toroidal[2], toroidal[1])) / MU0
                E = sheet_electric_field(points, K, M, etaP, etaH)
                E[..., 1::2] /= (1 + settings["conductance_contrast"][0] * np.cos(theta))[:, None]
                electric.append(E)
            curls[i] += fourier_curl_moments(
                P, dP, np.sin(theta), weights, np.stack(electric, axis=2), order=6, radius=a
            )
        elapsed = perf_counter() - started
        if elapsed - last >= 60:
            report["progress"] = dict(sampled_latitudes=part.stop, elapsed_seconds=elapsed)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(report["progress"], flush=True)
            last = elapsed
    curls *= ((2 * degrees + 1) / 4)[None, :, None, None]
    curls = curls.reshape((3, len(degrees), 2) + batch)
    curls = np.concatenate((curls, curls[..., 1:] - curls[..., :1]), axis=-1)
    bands = []
    for lo, hi in ((1, 384), (385, 1536), (1537, 3072)):
        keep = (lo <= degrees) & (degrees <= hi)
        increments = np.diff(curls, axis=0)[:, keep]
        rms = np.sqrt(np.sum(increments**2 / (2 * degrees[keep, None, None, None] + 1), axis=1))
        bands.append(dict(degrees=[lo, hi], source_uncertainty_T_s=rms.max(axis=0).tolist()))
    report.update(completed=True, bands=bands, elapsed_seconds=perf_counter() - started)
    np.savez_compressed(
        args.output.with_suffix(".npz"), volume_curl=curls, metadata_json=json.dumps(report)
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Sheet current-source control completed", report["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
