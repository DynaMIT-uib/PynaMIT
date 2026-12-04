"""Refine closed potentials using reciprocal source-space work.

Keep every old FAC, sheet, upper trace and boundary law. Insert local
closed-region spline knots with independent amplitudes on both legs.
Compute both Hall cross directions through the Poisson adjoint,
instead of tabulating every old unit-current field at new nodes.
The old work block remains unchanged: this isolates the added space,
not a repair or acceptance of the entire earlier work quadrature.
No magnetic energy or dynamic trajectory is rebuilt.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from circuit_sheet_work import lower_source_rings
from closed_hodge_check import CHARTS, surface_poisson
from experiments.igrf.boundary_geometry import regional_traces
from kompe.constants import MU0
from lower_work_fields import digest
from potential_refinement import refine_regional_trial
from scipy.linalg import cho_factor
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_interface_potential import regional_refinement_traces
from sheet_source_work import current_work_moments
from steady_check import INNER, boundary_electric, igrf_snapshot, read_steady
from steady_spatial_check import coupled_steady_state


def main():
    """Assemble an independent extension, preserving old equations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--knots", type=float, nargs="+", required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True, metavar=("K", "M", "NV", "Q"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(1)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed references; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    if int(trial["lower_potential_degree"]):
        parser.error("This control extends a complete regional-only lower space.")
    fine = refine_regional_trial(trial, args.knots)
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    count, size = int(fine["upper_interface_start"]) - lc, len(h["steady"])
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    old_closed = len(trial.get("lower_closed_knots", [])) * width
    all_closed = len(args.knots) * width
    # Raw refinement functions are grouped by leg; physical coefficients
    # retain all old columns, then append new functions on both legs.
    added_closed = np.r_[old_closed:all_closed, all_closed + old_closed : 2 * all_closed]
    k, m, nv, order = args.rule
    if m < int(trial["lower_interface_longitude_degree"]) or nv <= 2 * m or min(k, order) < 2:
        parser.error("Resolve the physical Fourier space in the independent inverse.")
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            lower_source_rings,
            surface_poisson,
            regional_traces,
            refine_regional_trial,
            regional_refinement_traces,
            current_work_moments,
            boundary_electric,
        )
    ]
    signature = dict(
        parent_sha256=parent["sha256"],
        knots=args.knots,
        rule=args.rule,
        code_and_inputs={str(p): digest(p) for p in paths},
    )
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed checkpoint inputs; use a fresh output.")
    elif any(parts.iterdir()):
        parser.error("Unidentified preparation files.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    prepared = parts / "hodge.npz"
    started = perf_counter()
    if prepared.exists():
        with np.load(prepared) as saved:
            potentials, raw, diagonal = saved["potentials"], saved["raw"], saved["diagonal"]
    else:
        raw = np.zeros((len(trial["lower_interface_coordinates"]), 2 * count))
        diagonal = np.zeros((count, count))
        field = igrf_snapshot()

        def samples():
            for region, leg in CHARTS:
                number = 0
                for _a, _, q, dual, W, table in lower_source_rings(
                    fine, geometry, (region, leg), k, nv, order
                ):
                    n = table["points"] / INNER
                    _, gradient = regional_refinement_traces(
                        table["labels"],
                        table["region"],
                        table["leg"],
                        table["surface_jacobian"],
                        knots=args.knots,
                        radial_degree=int(trial["lower_interface_order"]),
                        radial_intervals=int(trial["lower_interface_intervals"]),
                        longitude_degree=int(trial["lower_interface_longitude_degree"]),
                        spline_coefficients=fine["lower_closed_spline_coefficients"],
                    )
                    gradient = gradient[..., added_closed]
                    K = np.cross(n[..., None], gradient, axis=1)
                    E = np.zeros((nv, 3, 2 * count))
                    if np.any(K):
                        _, forward, drive = boundary_electric(
                            field, table["points"], K, sheet_current=K
                        )
                        np.testing.assert_array_equal(drive, 0)
                        # The adjoint reverses only the Hall term.
                        B = field(table["points"])[0]
                        b = B / np.linalg.norm(B, axis=1)[:, None]
                        sp, sh = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
                        perpendicular = np.cross(
                            b[..., None], np.cross(K, b[..., None], axis=1), axis=1
                        )
                        symmetric = (
                            perpendicular
                            * (sp / (sp**2 + sh**2))[:, None, None]
                            / (MU0 * REFERENCE_RADIUS_M)
                        )
                        E = np.concatenate((forward, 2 * symmetric - forward), axis=-1)
                        diagonal[:] += np.einsum("pci,pcj,p->ij", K, forward, W, optimize=True)
                        _, G = regional_traces(
                            table,
                            geometry,
                            int(trial["lower_interface_order"]),
                            logarithmic=bool(trial["lower_interface_logarithmic"]),
                            shared_footprints=bool(trial["lower_interface_shared_footprints"]),
                            radial_intervals=int(trial["lower_interface_intervals"]),
                            longitude_degree=int(trial["lower_interface_longitude_degree"]),
                            hermite_traces=bool(trial["lower_interface_hermite_traces"]),
                            closed_log_remainder=bool(
                                trial.get("lower_closed_log_remainder", False)
                            ),
                            closed_knots=trial.get("lower_closed_knots", ()),
                            closed_spline_coefficients=trial.get(
                                "lower_closed_spline_coefficients"
                            ),
                            cap_knots=trial.get("lower_cap_knots", ()),
                            cap_spline_coefficients=trial.get("lower_cap_spline_coefficients"),
                        )
                        active = np.flatnonzero(np.any(G != 0, axis=(0, 1)))
                        weighted = np.cross(E, n[..., None], axis=1) * W[:, None, None]
                        raw[active] += G[..., active].reshape(
                            -1, len(active)
                        ).T @ weighted.reshape(-1, 2 * count)
                    yield (region, leg), q, dual, n, W, E
                    number += 1
                    if number % 128 == 0:
                        print(
                            "Adjoint work",
                            region,
                            leg,
                            number,
                            "seconds",
                            round(perf_counter() - started, 1),
                            flush=True,
                        )

        potentials = surface_poisson(samples(), k, m, nv, source="electric")
        np.savez_compressed(prepared, potentials=potentials, raw=raw, diagonal=diagonal)
        print("Saved electric Hodge preparation", round(perf_counter() - started, 1), flush=True)
    work_path = parts / "work.npz"
    if work_path.exists():
        with np.load(work_path) as saved:
            forward, reverse = saved["forward"], saved["reverse"]
    else:
        source_trial = dict(h, **{"trial_" + key: value for key, value in fine.items()})
        currents = current_work_moments(source_trial, geometry, potentials, args.rule)
        potential = trial["lower_interface_coordinates"].T @ raw
        forward, reverse = np.zeros((size, count)), np.zeros((count, size))
        forward[:lc], reverse[:, :lc] = potential[:, :count], potential[:, count:].T
        forward[first:], reverse[:, first:] = currents[:, :count], currents[:, count:].T
        np.savez_compressed(work_path, forward=forward, reverse=reverse)
        print("Integrated all current-source work", round(perf_counter() - started, 1), flush=True)
    del potentials
    with np.load(args.steady) as saved:
        old_D, old_f = saved["D"], saved["f"]
    # Scale only new coordinates, retaining every physical direction.
    scale = np.sqrt(np.diag(diagonal))
    fine["lower_interface_coordinates"][:, lc:] /= scale
    forward, reverse = forward / scale, reverse / scale[:, None]
    diagonal = diagonal / scale[:, None] / scale
    kept = np.r_[:lc, lc + count : size + count]
    added = np.arange(lc, lc + count)
    D, f = np.zeros((size + count, size + count)), np.zeros(size + count)
    D[np.ix_(kept, kept)], f[kept] = old_D, old_f
    del old_D, old_f
    D[np.ix_(kept, added)], D[np.ix_(added, kept)], D[np.ix_(added, added)] = (
        forward,
        reverse,
        diagonal,
    )
    equilibration = np.sqrt(np.diag(D))
    positive = np.empty(D.shape, order="F")
    np.add(D, D.T, out=positive)
    positive /= 2
    positive /= equilibration[:, None]
    positive /= equilibration
    cho_factor(positive, overwrite_a=True)
    del positive
    state, residual = coupled_steady_state(D, f)
    h.update({"trial_" + key: value for key, value in fine.items()})
    h.update(D=D, f=f, steady=state)
    pending = args.output.with_suffix(".pending.npz")
    np.savez_compressed(pending, **h)
    pending.replace(args.output)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        sha256=digest(args.output),
        parent_steady_sha256=parent["sha256"],
        geometry=parent["geometry"],
        provenance={parent["geometry"]: parent["provenance"][parent["geometry"]]},
        work_rule=parent["work_rule"],
        added_work_rule=args.rule,
        preparation=signature,
        added_potentials=count,
        retained_relative_residual=residual,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Completed coupled potential refinement", count, residual, flush=True)


if __name__ == "__main__":
    main()
