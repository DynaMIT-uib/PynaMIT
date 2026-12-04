"""Separate the candidate's electric line source from its weak residual.

Check analytic increasing-theta jumps against actual one-sided fields,
on the unchanged enriched trajectory, both loads and all rate samples.
Keep the line contribution in Faraday; never subtract it or constrain
the state. Finite offsets are diagnostic probes, not a sheet width.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_lifted_surface_modes import fourier_jump_moments
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_normal_trace import sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Evaluate independent limits without extrapolating to zero."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument(
        "--surface", type=Path, help="Optional weak-curl report on the SAME history."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("docs/validation")
    output = args.output
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    history, surface = args.history, args.surface
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    assert settings["conductance_contrast"][1] == 0
    with np.load(history) as saved:
        state = saved["D192/base_state"]
        history_metadata = json.loads(str(saved["metadata_json"]))
        assert history_metadata["completed"]
        samples = history_metadata["samples"]
    batch = state.shape[1:]
    state = state.reshape(len(state), -1)
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    _, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(6, 6),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=6,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    k, nj = currents.coefficient_count, len(currents.orders)
    full_current = np.zeros((k + 2 * nj, state.shape[1]))
    full_current[data["current_indices"]] = state[U : U + J]
    jump = footprint_electric_jumps(
        (jumps[..., data["inner_indices"]] @ state[:U]).reshape((2, nj) + batch),
        full_current[k : k + nj].reshape((nj,) + batch),
        full_current[k + nj :].reshape((nj,) + batch),
        phases=currents.orders,
        grazing_orders=currents.orders,
        radius_ratio=a / R,
        dipole_moment=M,
        conductances=[meta["sheet_conductance_S"][name] for name in ("reference", "response")],
        contrast=settings["conductance_contrast"],
        phi=np.array([0.0, 15.0]),
    )
    centre = np.arcsin(np.sqrt(a / R))
    centres = np.array([centre, np.pi - centre])
    offsets = np.logspace(-3, -10, 8)
    theta = centres[:, None, None, None] + offsets[None, None, :, None] * np.array([-1, 1])
    theta = np.broadcast_to(theta, (2, 2, len(offsets), 2))
    phi = np.broadcast_to(np.array([0, 15])[None, :, None, None], theta.shape)
    grid = SphericalGrid(theta=np.rad2deg(theta.ravel()), phi=phi.ravel())
    th, ph = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    etaP, etaH = conductance_to_resistance(
        *np.array([meta["sheet_conductance_S"][name] for name in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, len(samples)) for v in (etaP, etaH))
    fields = []
    for order in (64, 128, 256):
        B = (
            np.concatenate(
                (
                    currents.toroidal_field_operator(grid, a, quadrature_order=order).to_array(),
                    _junction_toroidal_field(currents.orders, th, ph, np.ones(grid.size), R / a),
                    grazing_toroidal_field(currents.orders, th, ph, np.ones(grid.size), R / a),
                ),
                axis=-1,
            )[..., data["current_indices"]]
            @ state[U : U + J]
        )
        magnetic_jump = B[1:] - gradient(grid)[..., data["inner_indices"]] @ state[:U]
        K = np.stack((-magnetic_jump[1], magnetic_jump[0])) / MU0
        E = sheet_electric_field(grid, K, M, etaP, etaH)
        E[..., 1::2] /= (1 + settings["conductance_contrast"][0] * np.cos(th))[:, None]
        fields.append(E.reshape((2,) + theta.shape + batch))
    # Form the correction after independently evaluating both totals.
    fields = np.stack(fields)
    fields = np.concatenate((fields, fields[..., 1:] - fields[..., :1]), axis=-1)
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    differences = fields[:, 1, :, :, :, 1] - fields[:, 1, :, :, :, 0]
    limit_error = np.linalg.norm(differences[-1] - jump[:, :, None], axis=1)
    # Compare each electric side, not just their cancelling difference.
    quadrature_error = (
        np.linalg.norm(np.diff(fields[:, 1], axis=0), axis=2).max(axis=0).sum(axis=2)
    )

    basis, n = SHBasis(3072, 6), np.arange(6, 3073)
    P = basis.legendre(centres)[:, np.asarray(basis.index_pairs)[:, 1] == 6]
    line = fourier_jump_moments(P, np.sin(centres), jump, radius=a)
    line *= ((2 * n + 1) / 4)[None, :, None, None, None]
    if surface is not None:
        with np.load(surface) as saved:
            surface_meta = json.loads(str(saved["metadata_json"]))
            assert surface_meta["completed"] and samples == surface_meta["samples"]
            with history.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if not any(row["sha256"] == digest for row in surface_meta["sources"]):
                raise ValueError("The weak-curl report must evaluate this exact history.")
            sides = saved["physical_sides"][-1]
    bands = []
    for low, high in ((1, 384), (385, 1536), (1537, 3072)):
        keep = (n >= low) & (n <= high)
        weight = (2 * n[keep] + 1)[:, None, None, None]
        line_rms = np.sqrt(np.sum(line[:, keep] ** 2 / weight, axis=1))
        bands.append(
            dict(
                degrees=[low, high],
                line_rms_T_s=line_rms.tolist(),
                maximum_line_rms_T_s=line_rms.max(axis=(1, 2)).tolist(),
            )
        )
        if surface is not None:
            residual_rms = np.sqrt(np.sum(sides[:, keep].sum(axis=0) ** 2 / weight, axis=0))
            bands[-1]["maximum_total_residual_rms_T_s"] = residual_rms.max(axis=(0, 1)).tolist()
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=samples,
        states=["reference", "response", "correction"],
        phases=[6, -6],
        hemispheres=["north", "south"],
        offsets_radians=offsets.tolist(),
        source_quadrature_orders=[64, 128, 256],
        electric_field_axes=[
            "rule",
            "theta/phi",
            "hemisphere",
            "phase",
            "offset",
            "minus/plus",
            "sample",
            "state",
        ],
        jump_axes=["hemisphere", "phase", "sample", "state"],
        line_coefficient_axes=["hemisphere", "degree", "phase", "sample", "state"],
        maximum_jump_longitude_amplitude_V_m=np.linalg.norm(jump, axis=1).max(axis=1).tolist(),
        maximum_limit_error_by_offset_V_m=limit_error.max(axis=(0, 2)).tolist(),
        maximum_field_quadrature_uncertainty_by_offset_V_m=quadrature_error.max(
            axis=(0, 2)
        ).tolist(),
        bands=bands,
        qualifications=[
            "The analytic nonzero jump is retained. Close one-sided agreement checks its sign, units and implementation, not its physical acceptability.",
            "Line and regular-field moments can cancel at finite harmonic degree. The total weak residual is therefore not an upper bound for the unmatched line source.",
            "No field value or rate is corrected; no finite interface thickness, extrapolated zero or changed acceptance scale is introduced.",
            "The current source quadrature is refined independently of the approach to the interface. Offsets need not show uniform rates when different regular terms dominate.",
            "This lower-footprint audit does not validate the entire separating surface or the upper grazing circle.",
        ],
        sources=[],
    )
    for path in (
        geometry,
        history,
        *([] if surface is None else [surface]),
        Path(__file__),
        Path("scripts/tools/check_lifted_surface_modes.py"),
        Path("scripts/tools/check_mage_gap_history.py"),
        Path("scripts/tools/check_regional_traces.py"),
        Path("scripts/tools/check_grazing_current.py"),
        Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output.with_suffix(".npz"),
        electric_fields=fields,
        analytic_jump=jump,
        line_coefficients=line,
        metadata_json=json.dumps(report),
    )
    print(json.dumps({k: v for k, v in report.items() if k.startswith("maximum_")}), flush=True)


if __name__ == "__main__":
    main()
