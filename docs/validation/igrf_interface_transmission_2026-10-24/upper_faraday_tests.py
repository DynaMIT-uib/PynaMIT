"""Test steady upper Faraday outside the retained potential space.

For any scalar chi on the upper sphere, g_test=-n cross grad(chi)
has zero work against an exact electric gradient. Evaluate the magnetic
state's physical load and an independent voltage reference on the same
rule. No additional field is solved for or fitted. Separate omitted
harmonics, radial powers and longitude modes from the retained tests.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from experiments.igrf.boundary_geometry import potential_boundary_modes, upper_potential_traces
from interface_current_refinement import extend_interface_currents
from kompe import SHBasis
from lower_work_fields import digest
from scripts.tools.check_igrf_tube_field import tube_jacobian
from sources import upper_current_fields
from steady_check import boundary_electric, chart_quadrature, igrf_snapshot, read_steady
from steady_reference_comparison import reference_fields
from steady_voltage import read_reference


def main():
    """Evaluate new physical test moments with a zero-work control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--interface-checkpoint",
        type=Path,
        help="Optionally compare an interface-extension checkpoint with its parent state.",
    )
    parser.add_argument("--voltage", type=Path, required=True)
    parser.add_argument(
        "--test-space", nargs=3, type=int, required=True, metavar=("SH", "RADIAL", "LONGITUDE")
    )
    parser.add_argument("--rule", nargs=3, type=int, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed observations; choose a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    fine, states = h, h["steady"][:, None]
    columns = ["independent_gradient_control", "steady"]
    if args.interface_checkpoint is not None:
        assembly = json.loads((args.interface_checkpoint.parent / "inputs.json").read_text())
        if assembly["provenance"][str(args.steady)] != parent["sha256"]:
            parser.error("The interface checkpoint must extend this exact state.")
        if (
            digest(args.interface_checkpoint)
            != json.loads(args.interface_checkpoint.with_suffix(".json").read_text())["sha256"]
        ):
            parser.error("Changed physical-work checkpoint.")
        fine, _, _, _ = extend_interface_currents(
            geometry, h, assembly["options"]["longitude_degree"]
        )
        with np.load(args.interface_checkpoint) as z:
            states = np.column_stack((fine["steady"], z["state"]))
        columns = ["independent_gradient_control", "before", "interface_work_step"]
    reference = read_reference(args.voltage, parent["provenance"][parent["geometry"]])
    trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    degree, radial, m = args.test_space
    test_trial = dict(
        trial,
        upper_potential_degree=degree,
        upper_interface_radial_degree=radial,
        upper_interface_longitude_degree=m,
    )
    basis = SHBasis(degree, degree)
    width = 2 * m + 1
    count = basis.coefficient_count + (radial + 2) * width
    ell = np.asarray(basis.n)
    orders = np.tile(np.r_[0, np.repeat(np.arange(1, m + 1), 2)], radial + 2)
    powers = np.repeat(np.arange(radial + 2), width)
    old_radial, old_m = (
        int(trial["upper_interface_radial_degree"]),
        int(trial["upper_interface_longitude_degree"]),
    )
    groups = dict(
        retained_SH=np.flatnonzero(ell <= int(trial["upper_potential_degree"])),
        added_SH=np.flatnonzero(ell > int(trial["upper_potential_degree"])),
        retained_regional=basis.coefficient_count
        + np.flatnonzero((orders <= old_m) & ((powers < old_radial) | (powers >= radial))),
        added_radial=basis.coefficient_count
        + np.flatnonzero((orders <= old_m) & (powers >= old_radial) & (powers < radial)),
        added_longitude=basis.coefficient_count + np.flatnonzero(orders > old_m),
    )
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    ncurrent = fine["current_amplitudes"].shape[1]
    field = igrf_snapshot()
    q, nv, source = args.rule
    table = chart_quadrature(geometry, "upper", order=q, longitudes=nv, coordinate="endpoint_mu")
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.voltage,
        args.voltage.with_suffix(".npz"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(f.__code__.co_filename)
            for f in (
                upper_current_fields,
                upper_potential_traces,
                reference_fields,
                extend_interface_currents,
                boundary_electric,
                chart_quadrature,
            )
        ],
    ]
    if args.interface_checkpoint is not None:
        paths += [args.interface_checkpoint, args.interface_checkpoint.with_suffix(".json")]
    provenance = {str(p): digest(p) for p in paths}
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    signature = dict(
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed observer inputs.")
    elif any(parts.iterdir()):
        parser.error("Unidentified observer checkpoints.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")

    def evaluate(j):
        path = parts / f"longitude-{j:03d}.npz"
        if path.exists():
            if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Changed upper test observation.")
            return dict(np.load(path))
        sample = {k: v[membership == j] for k, v in table.items()}
        _, J = tube_jacobian(geometry["cap"], sample["labels"])
        sample["surface_jacobian"] = J[np.arange(len(J)), :2, sample["leg"]]
        B = potential_boundary_modes(
            trial,
            geometry,
            sample,
            trial["projection"],
            lower=False,
            amplitudes=states[lower:first],
        )
        B += upper_current_fields(
            geometry,
            sample,
            fine,
            order=source,
            cap_longitude_degree=int(fine["cap_longitude_degree"]),
            amplitudes=states[first : first + ncurrent],
        )
        load, E, drive = boundary_electric(field, sample["points"], B)
        _, gradient = upper_potential_traces(test_trial, geometry, sample)
        tests, Et, _ = boundary_electric(field, sample["points"], gradient)
        Eref = reference_fields(sample, [reference])[1]
        electric = np.concatenate((Eref, E + drive[..., None]), axis=-1)
        weights = sample["weights"]
        result = dict(
            work=np.einsum("pci,pcj,p->ij", tests, electric, weights, optimize=True),
            norm=np.einsum("pci,pci,p->i", tests, Et, weights),
            power=np.einsum("pci,pci,p->i", load, E, weights),
        )
        np.savez_compressed(path, **result)
        path.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(path))) + "\n")
        return result

    started = perf_counter()
    work = np.zeros((count, len(columns)))
    norm, power = np.zeros(count), np.zeros(states.shape[1])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j, result in enumerate(pool.map(evaluate, range(nv)), 1):
            work += result["work"]
            norm += result["norm"]
            power += result["power"]
            if j % 8 == 0:
                print(
                    "Upper Faraday tests",
                    j,
                    "/",
                    nv,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    if np.any(norm <= 0) or np.any(power <= 0):
        raise ValueError("Each physical test and state must have positive upper dissipation.")
    normalized = work / np.sqrt(norm[:, None] * power[0])
    summary = {
        name: dict(
            maximum=np.max(abs(normalized[ids]), axis=0).tolist(),
            worst_indices=ids[np.argmax(abs(normalized[ids]), axis=0)].tolist(),
        )
        for name, ids in groups.items()
        if len(ids)
    }
    for p, value in provenance.items():
        if digest(Path(p)) != value:
            raise ValueError(f"Changed observer input: {p}")
    np.savez_compressed(
        args.output.with_suffix(".npz"), work=work, norm=norm, power=power, states=states, **groups
    )
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        summary=summary,
        columns=columns,
        preparation=signature,
        sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
