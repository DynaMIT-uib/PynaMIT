"""Resolve the native pilot's axisymmetric current-space warning.

The axisymmetric current field is exactly toroidal: its poloidal Green
coefficients vanish. Re-solve its invariant sector with the ordinary
reconstruction driver, then compare finite-area K/E/Br with the frozen
full-pilot m=0 scales. This is a targeted current refinement, not a new
physical model or acceptance of nonaxisymmetric fields.

Check the degree-24 sector against the original full history first.
No new input fit, altered initial state, smoothing or regularization.
The parent and sector use independent boundary quadratures; their
baseline agreement is reported, not assumed from coordinate labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import backend_context
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import potential_trace_operators
from scripts.tools.check_mage_observables import latitude_moments
from scripts.tools.check_normal_trace import footprint_test_grid, sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Measure every time and band in the already re-solved sector."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path, help="Completed finite-area JSON/NPZ report.")
    p.add_argument("checkpoints", type=Path, nargs=3)
    p.add_argument("--order", type=int, default=32)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pilot = json.loads(args.pilot.read_text())
    if not pilot["completed"]:
        raise ValueError("Use the completed frozen field observer.")
    parent_source = pilot["sources"][0]
    parent_path = Path(parent_source["path"])
    with parent_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != parent_source["sha256"]:
            raise ValueError("The frozen pilot checkpoint has changed.")
    with np.load(parent_path) as parent:
        parent_meta = json.loads(str(parent["assembly_metadata_json"]))
        input_basis = SHBasis(parent_meta["input_degree"], parent_meta["input_order"])
        m0 = np.flatnonzero(input_basis.cosine_order.ravel() == 0)
        inputs = {
            name: parent[name] if name == "input/time_seconds" else parent[name][..., m0, :]
            for name in parent.files
            if name.startswith("input/")
        }
    measurements, degrees = {}, []
    baseline_settings = None
    for path in args.checkpoints:
        with np.load(path) as saved:
            meta = json.loads(str(saved["assembly_metadata_json"]))
            s, native = meta["settings"], meta["native"]
            if (
                meta["longitude_order"] != 0
                or s["conductance_contrast"] != [0.4, 0]
                or meta["initialization"] != "own-equilibrium"
            ):
                raise ValueError("Use the axisymmetric sector of the declared pilot.")
            for name in (
                "native",
                "input_degree",
                "input_assumptions",
                "model_assumptions",
                "sheet_conductance_S",
                "initialization",
            ):
                if meta[name] != parent_meta[name]:
                    raise ValueError(f"The sector refinement changed {name}.")
            if any(not np.array_equal(saved[name], value) for name, value in inputs.items()):
                raise ValueError("Retain exactly the pilot's m=0 input arrays.")
            fixed_settings = {
                name: value
                for name, value in s.items()
                if name not in ("current_degree", "output")
            }
            if degrees:
                if fixed_settings != baseline_settings:
                    raise ValueError("Refine only the current state degree.")
            else:
                baseline_settings = fixed_settings
                if meta["current_degree"] != parent_meta["current_degree"]:
                    raise ValueError("Start from the pilot's current degree.")
            key = f"{s['inner_degree']}/"
            Pu, Pv = saved[key + "Pu"], saved[key + "Pv"]
            states = np.stack([saved[key + name] for name in ("reference", "response")], -1)
            times = saved["times"]
            if not np.array_equal(times, pilot["times_seconds"]):
                raise ValueError("Keep the pilot's full output clock.")
        degree = meta["current_degree"]
        degrees.append(degree)
        a, R, M = (
            native[name] for name in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3")
        )
        currents = DipoleCurrentBasis(degree, 0, inner_radius=a, outer_radius=R, dipole_moment=M)
        nu, nv = Pu.shape[1], Pv.shape[1]
        values = states.reshape(states.shape[0], -1)
        field = prepare_current_boundary_field(
            currents,
            SHBasis(1, 0),
            np.zeros((2, 1, currents.coefficient_count)),
            quadrature_order=256,
            grazing_orders=[0],
            current_map=values[nu:-nv],
        )
        basis = SHBasis(s["continuation"], 0)
        normal, _ = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
        br = normal(np.stack((Pu @ values[:nu], Pv @ values[-nv:])))[0]
        _, gradient, _, _, _ = regional_potential_traces(
            SHBasis(1, 0),
            s["inner_degree"],
            cap_degree=s["cap_degree"],
            inner_radius=a,
            outer_radius=R,
            energy_degree=1,
            quadrature_order=8,
            cap_coordinates=s["cap_coordinates"],
            closed_coordinates=s["closed_coordinates"],
        )
        etaP, etaH = conductance_to_resistance(
            *np.asarray(
                [meta["sheet_conductance_S"][name] for name in ("reference", "response")]
            ).T
        )
        etaP, etaH = (np.tile(v, times.size) for v in (etaP, etaH))

        # Used synchronously below, before the checkpoint loop advances.
        def evaluate(points):
            B = field(points, a).to_array()  # noqa: B023
            jump = B[1:] - gradient(points) @ values[:nu]  # noqa: B023
            K = np.stack((-jump[1], jump[0])) / MU0
            E = sheet_electric_field(points, K, M, etaP, etaH)  # noqa: B023
            E[..., 1::2] /= (1 + 0.4 * np.cos(np.deg2rad(points.theta)))[:, None]
            return np.concatenate(
                (K, E, basis.scalar_evaluation_operator(points, persist=False)(br)[None])  # noqa: B023
            )

        for width in (2.0, 5.0):
            row = [row for row in pilot["checks"] if row["half_width_degrees"] == width][-1]
            centres = row["centres_deg"]
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=0,
                quadrature_order=args.order,
                band_half_width_degrees=width,
                extra_colatitudes=centres[2:],
            )
            measured, _ = latitude_moments(grid, centres, width, 0, evaluate)
            measured = measured[:, :, 0].reshape((5, len(centres), times.size, 2))
            measurements[f"{width}/{degree}"] = np.concatenate(
                (measured, measured[..., 1:] - measured[..., :1]), axis=-1
            )
        print("Measured current degree", degree, flush=True)
    if np.any(np.diff(degrees) <= 0):
        raise ValueError("Use three increasing current degrees.")
    report = dict(
        completed=True,
        full_model_accepted=False,
        meaning=__doc__,
        degrees=degrees,
        quadrature_order=args.order,
        fields=pilot["fields"],
        states=pilot["states"],
        times_seconds=times.tolist(),
        checks=[],
    )
    with np.load(args.pilot.with_suffix(".npz")) as frozen:
        for width in (2.0, 5.0):
            row = [row for row in pilot["checks"] if row["half_width_degrees"] == width][-1]
            phase = row["phases"].index(0)
            scale = frozen[f"{width}/phase_scale"][:, :, phase]
            parent = frozen[f"{width}/{row['quadrature_order']}"][:, :, phase, 0]
            levels = np.stack([measurements[f"{width}/{degree}"] for degree in degrees])
            fractions = abs(np.diff(levels, axis=0)) / scale[None, :, :, None, :]
            checks = []
            for i, step in enumerate(fractions):
                f, b, t, state = np.unravel_index(step.argmax(), step.shape)
                checks.append(
                    dict(
                        degrees=degrees[i : i + 2],
                        maximum_increment_fraction=float(step.max()),
                        passes_quarter_budget=bool(np.all(step <= 0.0025)),
                        field=pilot["fields"][f],
                        centre_deg=row["centres_deg"][b],
                        time_seconds=float(times[t]),
                        state=pilot["states"][state],
                        signed_increment=float(
                            levels[i + 1, f, b, t, state] - levels[i, f, b, t, state]
                        ),
                        frozen_scale=float(scale[f, b, state]),
                        units=pilot["units"][f],
                    )
                )
            report["checks"].append(
                dict(
                    half_width_degrees=width,
                    baseline_difference_fraction=float(
                        (abs(levels[0] - parent) / scale[:, :, None, :]).max()
                    ),
                    increments=checks,
                )
            )
    report["sources"] = []
    for path in (
        args.pilot,
        args.pilot.with_suffix(".npz"),
        parent_path,
        *args.checkpoints,
        Path(__file__),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))
    np.savez_compressed(args.output.with_suffix(".npz"), **measurements)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
