"""Steady interface domain for the declared direct current sources.

In local physical coordinates (x,t), t=n cross grad(x), write
K=grad(psi)+n cross grad(chi), Delta psi=-j_r and E=R K.
For j_r=j_log log|x| and chi=chi_log x^2 log|x|, Faraday gives

    beta_log_dot + 2 R_tt chi_log - R_tx j_log = 0.

The canonical polynomial/grazing FAC trial has no logarithmic j_r.
Its tied sheet and square-root liftings supply the corresponding
singular terms, but not this free logarithmic curvature. Therefore
chi_log=0 in a steady solution wherever R_tt>0. This is an operator
domain condition, not a residual fit or a small-coefficient cutoff.
It does NOT justify excluding chi_log from time-dependent solutions:
beta_log belongs to the TOTAL normal magnetic field and can evolve.

This controlled steady solve retains every current, separating sheet,
regular potential and boundary law. Already paired logarithmic FACs
are also supported: their tied potential cancels the current's leading
logarithm, so only the independent free curvature is constrained.
Unpaired logarithmic currents require a different coupled condition.
The full restricted system is re-solved and the omitted original weak
equations are reported. This is not a replacement dynamic model or
evidence of full physical validation.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, qr
from steady_check import read_steady


def steady_potential_coordinates(trial):
    """Remove exactly the free logarithmic curvature, not small modes.

    The dense regional coordinates mix regular and singular functions.
    A full QR isolates the exact coefficient constraints. Its complete
    nullspace preserves EVERY regular direction; no rank decision,
    smoothing scale, pseudoinverse or tolerance selects modes.
    Return the smaller scalar basis and its map into the old basis.
    """
    if not trial["lower_interface_logarithmic"]:
        raise ValueError("This control requires a trial with free logarithmic curvature.")
    coordinates = trial["lower_interface_coordinates"]
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    bubbles = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
    gauge = int(
        trial.get("lower_interface_hermite_traces", False)
        and trial["lower_interface_shared_footprints"]
    )
    first = (4 * bubbles + 2) * width - gauge
    singular = np.arange(first, first + 4 * width)
    regular = np.setdiff1d(np.arange(coordinates.shape[0]), singular)
    orthogonal, _ = qr(coordinates[singular].T, mode="full")
    retained = orthogonal[:, len(singular) :]
    old_count = int(trial["upper_interface_start"])
    native = old_count - coordinates.shape[1]
    new_count = old_count - len(singular)
    transform = np.zeros((old_count, new_count))
    transform[:native, :native] = np.eye(native)
    transform[native:, native:] = retained
    result = dict(
        trial,
        lower_interface_logarithmic=np.array(False),
        lower_interface_coordinates=coordinates[regular] @ retained,
        projection=trial["projection"][:, regular],
        upper_interface_start=np.array(new_count),
    )
    return result, transform


def unrestricted_potential_coordinates(trial):
    """Restore independent logarithmic curvature for magnetic evolution.

    Keep every existing scalar and gradient exactly, then append the
    four logarithmic footprint families. Their coefficients are free:
    Faraday relates their electric curl to the TOTAL normal-field rate,
    not to the steady relation between current and tied potential.

    This is a basis extension only. It supplies neither boundary work
    nor magnetic energy, and cannot turn a fixed-current control into
    a coupled steady state or a validated transient. The old lower
    coefficients remain a prefix, followed by zero new coefficients.
    """
    if trial["lower_interface_logarithmic"]:
        raise ValueError("The potential trial already has independent logarithmic curvature.")
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    bubbles = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
    gauge = int(
        trial.get("lower_interface_hermite_traces", False)
        and trial["lower_interface_shared_footprints"]
    )
    first, added = (4 * bubbles + 2) * width - gauge, 4 * width
    old = trial["lower_interface_coordinates"]
    rows = np.r_[np.arange(first), np.arange(first, len(old)) + added]
    coordinates = np.zeros((len(old) + added, old.shape[1] + added))
    coordinates[rows, : old.shape[1]] = old
    coordinates[first : first + added, old.shape[1] :] = np.eye(added)
    projection = np.zeros((len(trial["projection"]), len(old) + added))
    projection[:, rows] = trial["projection"]
    return dict(
        trial,
        lower_interface_logarithmic=np.array(True),
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=trial["upper_interface_start"] + added,
    )


def paired_log_work(h, geometry, *, parts, checkpoint, workers):
    """Integrate the new source and BOTH Hall cross directions.

    Reuse unchanged physical source samples, never the old state.
    The work rule and its source order come from their manifest; the
    interface Fourier degree comes from the potential trial. There is
    no independently chosen singular-potential degree or interpolation.
    Original potential tests are retained here to diagnose the tests
    outside the reduced steady trial as well.
    """
    from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
    from sources import closed_log_scalar_fields
    from steady_check import INNER, boundary_electric, igrf_snapshot

    manifest = json.loads((parts / "inputs.json").read_text())
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    current_count, base = h["current_amplitudes"].shape[1], h["coordinates"].shape[1]
    active = np.r_[np.arange(lc), first + np.arange(current_count)]
    size, added = first + current_count, h["closed_log_amplitudes"].shape[1]
    cross, reverse = np.zeros((size, added)), np.zeros((added, size))
    block, force = np.zeros((added, added)), np.zeros(added)
    field, started = igrf_snapshot(), perf_counter()

    def integrate(index):
        with np.load(parts / f"lower-{index:03d}.npz") as saved:
            table = {k: saved[k] for k in ("points", "labels", "region", "leg", "weights")}
            old_current = saved["current_gradients"].copy()
            old_current[..., :base] += np.cross(
                table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
            )
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        path = checkpoint / f"lower-{index:03d}.npz"
        if path.exists():
            with np.load(path) as saved:
                new_K = saved["load"]
        else:
            fields = closed_log_scalar_fields(
                geometry, table, h, field=field, order=manifest["options"]["source_order"]
            )
            new_K = fields["current_gradients"] + np.cross(
                table["points"][..., None] / INNER, fields["lifting_gradients"], axis=1
            )
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(pending, load=new_K)
            pending.replace(path)
        free = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        old_K = np.concatenate((free, old_current), axis=-1)
        _, old_E, drive = boundary_electric(field, table["points"], old_K, sheet_current=old_K)
        _, new_E, _ = boundary_electric(field, table["points"], new_K, sheet_current=new_K)
        weights = table["weights"]
        return (
            np.einsum("pci,pcj,p->ij", old_K, new_E, weights, optimize=True),
            np.einsum("pci,pcj,p->ij", new_K, old_E, weights, optimize=True),
            np.einsum("pci,pcj,p->ij", new_K, new_E, weights, optimize=True),
            np.einsum("pci,pc,p->i", new_K, drive, weights, optimize=True),
        )

    longitudes = manifest["options"]["longitudes"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, longitudes, workers):
            indices = range(start, min(start + workers, longitudes))
            for index, (forward, backward, diagonal, rhs) in zip(
                indices, pool.map(integrate, indices), strict=True
            ):
                cross[active] += forward
                reverse[:, active] += backward
                block += diagonal
                force += rhs
                print(
                    "Paired logarithmic work",
                    index + 1,
                    "/",
                    longitudes,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    return cross, reverse, block, force


def main():
    """Re-solve the existing current space in its steady domain."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--parts",
        type=Path,
        help="Add paired logarithmic FACs using the parent's saved direct-source work rule.",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a fresh output; existing evidence is not overwritten.")
    started = perf_counter()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    h, geometry, parent = read_steady(args.steady)
    if str(h.get("lower_source_representation", "")) != "direct-green":
        parser.error("Use the direct Green current representation.")
    if "lower_current_potential_indices" in h:
        parser.error("This steady control does not support extra current-scalar potentials.")
    if "closed_log_amplitudes" in h:
        if not h.get("closed_log_steady_lifting", False):
            parser.error("An unpaired logarithmic FAC needs its coupled potential condition.")
        if args.parts is not None:
            parser.error("Paired logarithmic FACs are already present; do not add them twice.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    reduced, T = steady_potential_coordinates(trial)
    count = int(trial["upper_interface_start"])
    with np.load(args.steady) as saved:
        original, forcing = saved["D"], saved["f"]
    # A congruence of the complete bilinear form, not a patched block.
    # Both Hall directions and every potential/current coupling remain.
    D = np.block(
        [
            [T.T @ original[:count, :count] @ T, T.T @ original[:count, count:]],
            [original[count:, :count] @ T, original[count:, count:]],
        ]
    )
    f = np.r_[T.T @ forcing[:count], forcing[count:]]
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    extra_cross = None
    if args.parts is not None:
        manifest = json.loads((args.parts / "inputs.json").read_text())
        if Path(manifest["options"]["output"]).resolve() != args.steady.resolve():
            parser.error("Use source checkpoints belonging to this exact parent assembly.")
        if manifest["provenance"] != parent["provenance"]:
            parser.error("Source checkpoint and parent solve provenance differ.")
        # One interface degree for the transported current and its
        # potential lifting; this is not a second resolution setting.
        degree = int(trial["lower_interface_longitude_degree"])
        width = 2 * degree + 1
        raw = np.zeros((5 * width, width))
        raw[:width] = np.eye(width)
        h.update(
            closed_log_amplitudes=raw,
            closed_log_longitude_degree=np.array(degree),
            closed_log_steady_lifting=np.array(True),
        )
        paths += [
            args.parts / "inputs.json",
            Path(__file__).with_name("sources.py"),
            Path("experiments/igrf/boundary_checks.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        paths += [
            Path("scripts/tools") / name
            for name in (
                "check_igrf_tube_field.py",
                "check_igrf_boundary_field.py",
                "check_igrf_source_solve.py",
            )
        ]
        checkpoint = args.output.with_suffix(".parts")
        checkpoint.mkdir(exist_ok=True)
        signature = dict(
            provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            interface_degree=degree,
            scope="steady-paired-logarithm",
        )
        marker = checkpoint / "inputs.json"
        if marker.exists():
            if json.loads(marker.read_text()) != signature:
                parser.error("Changed coupled source inputs; use a fresh output.")
        elif any(checkpoint.iterdir()):
            parser.error("Source checkpoint lacks its manifest.")
        else:
            marker.write_text(json.dumps(signature, indent=2) + "\n")
        extra_cross, backward, block, rhs = paired_log_work(
            h, geometry, parts=args.parts, checkpoint=checkpoint, workers=args.workers
        )
        cross = np.r_[T.T @ extra_cross[:count], extra_cross[count:]]
        reverse = np.c_[backward[:, :count] @ T, backward[:, count:]]
        D = np.block([[D, cross], [reverse, block]])
        f = np.r_[f, rhs]
    scale = np.sqrt(np.diag(D))
    cho_factor((D + D.T) / (2 * scale[:, None] * scale[None, :]))
    steady = np.linalg.solve(D, -f)
    added = 0 if extra_cross is None else extra_cross.shape[1]
    old_size = len(steady) - added
    expanded = np.r_[T @ steady[: T.shape[1]], steady[T.shape[1] : old_size]]
    original_residual = original @ expanded + forcing
    if extra_cross is not None:
        original_residual += extra_cross @ steady[old_size:]
    h.update({"trial_" + k: v for k, v in reduced.items()})
    h.update(D=D, f=f, steady=steady, interface_balance_scope=np.array("steady-only"))
    np.savez_compressed(args.output, **h)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        interface_balance_scope="steady-only",
        options={k: str(v) for k, v in vars(args).items()},
        geometry=parent["geometry"],
        physical_options=parent["physical_options"],
        parent_steady_sha256=parent["sha256"],
        dimension=len(steady),
        removed_free_logarithmic_potentials=count - T.shape[1],
        added_shared_logarithmic_currents=added,
        independent_singular_potential_degree=None,
        scaled_symmetric_work_cholesky=True,
        relative_steady_residual=float(np.linalg.norm(D @ steady + f) / np.linalg.norm(f)),
        original_test_residual=original_residual.tolist(),
        original_test_maximum_relative_work=float(
            np.max(abs(original_residual) / np.sqrt(np.diag(original) * (steady @ D @ steady)))
        ),
        original_test_residual_note="Unretained original weak tests are reported, not assumed zero. Independent equations still require validation.",
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Saved restricted steady interface control",
        args.output,
        "dimension",
        len(steady),
        flush=True,
    )


if __name__ == "__main__":
    main()
