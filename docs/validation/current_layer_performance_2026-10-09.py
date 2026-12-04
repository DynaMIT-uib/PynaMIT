"""Time the same current-field quadratures before/after selection.

Run with one BLAS thread and PYTHONPATH=.:src:../kompe/src. Supply a
directory containing the preserved pre-change dipole_junction.py and
check_gap_reconstruction.py. Their hashes are recorded in the report.
This checks evaluation cost and equivalence, not model convergence.
"""

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from kompe import SHBasis, SphericalGrid
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Compare saved kernels with the selected-coordinate evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    modules, hashes = {}, {}
    for name in ("dipole_junction", "check_gap_reconstruction"):
        path = args.baseline_directory / f"{name}.py"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location(f"baseline_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    old = modules["check_gap_reconstruction"]
    # The old helper must call the OLD kernels, not today's imports.
    for name in ("dipole_current_layer_field_operator", "junction_double_layer_field_operator"):
        setattr(old, name, getattr(modules["dipole_junction"], name))
    geometry = Path("docs/validation/mage_corrected_sector6_2026-10-07.npz")
    history = Path("docs/validation/mage_lifted_quadratic_E5120_2026-10-08.npz")
    with np.load(geometry) as data:
        native = json.loads(str(data["metadata_json"]))["source_metadata"]["native"]
        indices = data["current_indices"]
        U = data["Pu"].shape[1]
    with np.load(history) as data:
        rate = data["D192/base_rate"][U : U + len(indices)]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    settings = dict(flux_order=32, surface_order=160, image_order=64, image_degree=64)
    baseline = old.prepare_current_layer_field(
        currents, grazing_orders=currents.orders, **settings
    )
    selected = prepare_current_layer_field(
        currents, grazing_orders=currents.orders, current_indices=indices, **settings
    )
    report = dict(
        settings=settings,
        baseline_sha256=hashes,
        source_sha256={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(inspect.getfile(SHBasis)),
                geometry,
                history,
                Path("src/pynamit/simulation/electrodynamics/dipole_junction.py"),
                Path("scripts/tools/check_gap_reconstruction.py"),
                Path("scripts/tools/check_lifted_endpoints.py"),
            )
        },
        full_coordinate_count=currents.coefficient_count + 2 * len(currents.orders),
        selected_coordinate_count=len(indices),
        cases=[],
        scope="Same quadratures at four existing off-interface volume probes; all saved rates. Not a convergence or full-runtime benchmark.",
    )
    arrays = {}
    for i, (theta, phi, radius) in enumerate(
        zip((25, 75, 100, 155), (17, 73, 153, 291), (7.2e6, 7.8e6, 8.6e6, 7.6e6), strict=True)
    ):
        grid = SphericalGrid(theta=[theta], phi=[phi])
        case = dict(theta_deg=theta, phi_deg=phi, radius_m=radius)
        values = []
        for name, evaluator in (("baseline", baseline), ("selected", selected)):
            wall, cpu = perf_counter(), process_time()
            operator = evaluator(grid, radius)
            case[name + "_wall_s"] = perf_counter() - wall
            case[name + "_cpu_s"] = process_time() - cpu
            value = operator.to_array()
            if name == "baseline":
                value = value[..., indices]
            values.append(value)
        np.testing.assert_allclose(values[1], values[0], rtol=2e-12, atol=2e-13)
        arrays[f"probe{i}/baseline"], arrays[f"probe{i}/selected"] = values
        difference = np.einsum("cpi,ijk->cpjk", values[1] - values[0], rate)
        reference = np.einsum("cpi,ijk->cpjk", values[0], rate)
        case["max_operator_difference"] = float(np.max(abs(values[1] - values[0])))
        case["max_rate_difference_T_s"] = float(np.max(abs(difference)))
        case["rate_difference_over_peak"] = float(np.max(abs(difference)) / np.max(abs(reference)))
        wall = perf_counter()
        repeated = selected(grid, radius).to_array()
        case["selected_warm_wall_s"] = perf_counter() - wall
        np.testing.assert_array_equal(repeated, values[1])
        case["cold_speedup"] = case["baseline_wall_s"] / case["selected_wall_s"]
        report["cases"].append(case)
        print(json.dumps(case), flush=True)
    args.output.with_suffix(".npz").parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
