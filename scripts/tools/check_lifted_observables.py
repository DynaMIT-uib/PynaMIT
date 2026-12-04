"""Measure lower-sheet K and E on the joint lifted state refinements.

Use the original finite-area kernels, phases, scales and error budgets.
The lifted boundary jump is T-grad(u_tilde): do not add its cancelled
current-potential lift a second time. These four observables do not
cover the separately reconstructed Br or the upper/gap field equations.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_observables import latitude_moments
from scripts.tools.check_normal_trace import footprint_test_grid, sheet_electric_field
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import _junction_toroidal_field
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def main():
    """Refine observer quadrature with the solved states fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path)
    parser.add_argument("--orders", type=int, nargs=3, default=[32, 48, 64])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    if min(args.orders) < 1 or np.any(np.diff(args.orders) <= 0):
        parser.error("Use three increasing positive quadrature orders.")
    started = perf_counter()
    root = Path("docs/validation")
    with np.load(args.histories) as saved:
        history = json.loads(str(saved["metadata_json"]))
        if not history["completed"]:
            raise ValueError("Use completed re-solved histories.")
        values = np.stack(
            [saved["_".join(map(str, row)) + "/state"] for row in history["levels"]], axis=1
        )
    geometry = Path(history.get("geometry", root / "mage_corrected_sector6_2026-10-07.npz"))
    pilot_path = root / "mage_observables_prepared_2026-10-07.json"
    with np.load(geometry) as saved:
        data = dict(saved)
    geometry_meta = json.loads(str(data["metadata_json"]))
    meta = geometry_meta["source_metadata"]
    s, native = meta["settings"], meta["native"]
    if s["conductance_contrast"][1] != 0:
        raise ValueError("Exact single-sector longitude integration requires axisymmetric loads.")
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    pilot = json.loads(pilot_path.read_text())
    np.testing.assert_array_equal(
        np.unique([row["time_seconds"] for row in history["samples"]]), pilot["times_seconds"]
    )
    shape = values.shape[1:]
    values = values.reshape(len(values), -1)
    U, J = data["Pu"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(
        geometry_meta.get("current_degree", 32), 6, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    _, gradient, _, _, _ = regional_potential_traces(
        SHBasis(6, 6),
        geometry_meta.get("closed_degree", 128),
        cap_degree=geometry_meta.get("cap_degree", 64),
        inner_radius=a,
        outer_radius=R,
        energy_degree=6,
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][name] for name in history["states"]]).T
    )
    etaP, etaH = (np.tile(v, values.shape[1] // 2) for v in (etaP, etaH))

    def evaluate(points):
        fields = []
        for phi in (0, 15):
            g = SphericalGrid(theta=points.theta, phi=phi)
            theta = np.deg2rad(g.theta)
            longitude = np.deg2rad(g.phi)
            toroidal = (
                np.concatenate(
                    (
                        currents.toroidal_field_operator(g, a, quadrature_order=256).to_array(),
                        _junction_toroidal_field(
                            currents.orders, theta, longitude, np.ones(g.size), R / a
                        ),
                        grazing_toroidal_field(
                            currents.orders, theta, longitude, np.ones(g.size), R / a
                        ),
                    ),
                    axis=-1,
                )[..., data["current_indices"]]
                @ values[U : U + J]
            )
            jump = toroidal[1:] - gradient(g)[..., data["inner_indices"]] @ values[:U]
            K = np.stack((-jump[1], jump[0])) / MU0
            E = sheet_electric_field(g, K, M, etaP, etaH)
            E[..., 1::2] /= (1 + s["conductance_contrast"][0] * np.cos(theta))[:, None]
            fields.append(np.concatenate((K, E)))
        # The old normalized C2/Fourier tests give pi/4 times each
        # nonzero real Fourier coefficient. Keep that normalization.
        return np.stack(fields, axis=2) * np.pi / 4

    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        comparison_kind="re_solved_state_space_with_fixed_history_observer_refinement",
        levels=history["levels"],
        samples=history["samples"],
        fields=pilot["fields"][:4],
        units=pilot["units"][:4],
        states=["reference", "response", "correction"],
        phases=[6, -6],
        axes=["field", "latitude_band", "phase", "refinement", "sample", "state"],
        increment_fraction=0.0025,
        quadrature_fraction=0.0001,
        checks=[],
        sources=[],
        qualification="Four lower-sheet fields only; no Br, whole-model or full-G2 pass.",
    )
    arrays = {}
    for width in (2.0, 5.0):
        original = [r for r in pilot["checks"] if r["half_width_degrees"] == width][-1]
        centres = original["centres_deg"]
        phases = [original["phases"].index(6), original["phases"].index(-6)]
        with np.load(pilot_path.with_suffix(".npz")) as frozen:
            scale = frozen[f"{width}/phase_scale"][:4, :, phases]
        if np.any(scale <= 0):
            raise ValueError("Retain nonzero original pilot scales, not numerical floors.")
        measured = []
        for order in args.orders:
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=0,
                quadrature_order=order,
                band_half_width_degrees=width,
                extra_colatitudes=centres[2:],
            )
            field, _ = latitude_moments(grid, centres, width, 0, evaluate)
            field = field[:, :, 0].reshape((4, len(centres), 2) + shape)
            field = np.concatenate((field, field[..., 1:] - field[..., :1]), axis=-1)
            arrays[f"{width}/{order}"] = field
            measured.append(field)
            print("Sheet observables", width, order, perf_counter() - started, flush=True)
        uncertainty = abs(np.diff(measured, axis=0)).max(axis=0)
        increments = abs(np.diff(measured[-1], axis=3))
        # Each re-solved history needs its own observer uncertainty;
        # sum the two errors before assessing their difference.
        pair_error = uncertainty[:, :, :, :-1] + uncertainty[:, :, :, 1:]
        denominator = scale[..., None, None, :]
        passed = increments + pair_error <= 0.0025 * denominator
        quadrature_passed = uncertainty <= 0.0001 * denominator
        arrays[f"{width}/frozen_scale"] = scale
        arrays[f"{width}/uncertainty"] = uncertainty
        arrays[f"{width}/increments"] = increments
        arrays[f"{width}/increment_passed"] = passed
        arrays[f"{width}/quadrature_passed"] = quadrature_passed
        report["checks"].append(
            dict(
                half_width_degrees=width,
                centres_deg=centres,
                quadrature_orders=args.orders,
                maximum_increment_fractions=(increments / denominator)
                .max(axis=(0, 1, 2, 4, 5))
                .tolist(),
                maximum_increment_plus_uncertainty_fractions=(
                    (increments + pair_error) / denominator
                )
                .max(axis=(0, 1, 2, 4, 5))
                .tolist(),
                maximum_quadrature_fraction=float((uncertainty / denominator).max()),
                all_increments_pass=bool(passed.all()),
                all_quadratures_pass=bool(quadrature_passed.all()),
                failed_increment_measurements=int(np.count_nonzero(~passed)),
                increment_measurements=passed.size,
            )
        )
    for path in (
        geometry,
        args.histories,
        pilot_path,
        pilot_path.with_suffix(".npz"),
        Path(__file__),
        Path("scripts/tools/check_mage_observables.py"),
        Path("scripts/tools/check_normal_trace.py"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path), sha256=digest))
    report["completed"] = True
    report["elapsed_seconds"] = perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
    )
    print(json.dumps(report["checks"]), flush=True)


if __name__ == "__main__":
    main()
