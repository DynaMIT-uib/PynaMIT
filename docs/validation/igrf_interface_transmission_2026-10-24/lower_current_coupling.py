"""Assemble the full lower scalar/current pairing without a cutoff.

For free and FAC-tied scalars, use rho=-Delta_S chi with the bounded
analytic inverse-Laplacian Biot--Savart kernel. The explicit gradient
control uses Stokes: integral chi*Br_J equals -integral
(n cross grad chi).A_J. These are the same physical bilinear form,
but the unbounded Stokes kernel needs stronger near-contact integration.
The selected representation changes quadrature, not the physics.
Retain every volume FAC and separating sheet, without new state.

The saved pairing is integral chi*Br_J dS. Its energy sign is negative.
This preparation alone does not refine current self energy, upper
traces or the free-potential Gram, and does not certify a trajectory.
Optional columns/history contract diagnostic fields BEFORE integration;
such a result cannot be installed as a full-trial energy replacement.
Explicit diagnostic fields also combine free and tied scalar sources
before pairing, retaining their cancellations in the physical field.
Contracted diagnostics retain each volume slice, so integration errors
can be located along the actual field lines without a second solve.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from dynamic_current_flux import current_source_quadrature, sheet_flux_pairing
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    lower_surface_jacobian,
)
from potential_current_energy import source_current_pairing, stokes_current_pairing
from potential_source_energy import lifting_sources
from scipy.sparse import block_diag, csr_array, vstack
from scipy.special import roots_legendre
from scripts.tools.check_igrf_source_solve import chart_quadrature
from steady_check import INNER, igrf_snapshot, read_steady
from volume_current_pairing import volume_flux_pairing
from volume_sources import saved_current_coordinates
from weak_potential_energy import potential_sources


def main():
    """Prepare the bilinear form with restartable quadrature."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--potential-order", type=int, required=True)
    parser.add_argument("--potential-longitudes", type=int, required=True)
    parser.add_argument(
        "--free-potential-form",
        choices=("gradient", "poisson"),
        default="poisson",
        help="Gradient: Gauss points per panel. Poisson control: half the flux-interpolation count.",
    )
    parser.add_argument("--tied-order", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Relative-current longitude workers; start with single-threaded native BLAS.",
    )
    longitude_rule = parser.add_mutually_exclusive_group(required=True)
    longitude_rule.add_argument("--source-longitudes", type=int)
    longitude_rule.add_argument(
        "--relative-order",
        type=int,
        help="Direct Gauss integration of relative longitude, for every volume slice.",
    )
    parser.add_argument(
        "--near-source-longitudes",
        type=int,
        help="Refine Poisson volume integration near the lower endpoint; paired with --near-source-fraction.",
    )
    parser.add_argument(
        "--near-source-fraction",
        type=float,
        help="Use the finer longitude rule at f >= this value (f=1 is the ionosphere). No sources are removed.",
    )
    parser.add_argument("--along-order", type=int, required=True)
    parser.add_argument("--longitude-shift", type=float, default=0.0)
    parser.add_argument("--columns", type=int, nargs="+")
    parser.add_argument("--history", type=Path)
    parser.add_argument(
        "--field-amplitudes",
        type=Path,
        help="Verified state_amplitudes for fixed-field diagnostics, not a full energy preparation.",
    )
    parser.add_argument(
        "--volume-pairing",
        type=Path,
        help="Reuse verified closed/cap pairings with identical fields and rules; reintegrate the sheet.",
    )
    parser.add_argument(
        "--sheet-pairing",
        type=Path,
        help="Reuse the unchanged sheet term while refining volume-current integration.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stop-after-volume-slices",
        type=int,
        help="Checkpoint and stop after this many new volume slices; omit to resume to completion.",
    )
    args = parser.parse_args()
    if args.workers < 1 or (args.workers != 1 and args.relative_order is None):
        parser.error("Positive longitude workers require relative Gauss quadrature.")
    if args.workers > 1 and any(
        os.environ.get(key) != "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    ):
        parser.error(
            "Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 1 before launching longitude workers."
        )
    if args.stop_after_volume_slices is not None and args.stop_after_volume_slices < 1:
        parser.error("The slice execution budget must be positive.")
    if args.relative_order is not None and (
        args.free_potential_form != "poisson"
        or args.relative_order < 1
        or args.longitude_shift != 0
    ):
        parser.error("Relative quadrature needs the Poisson form, positive order and no shift.")
    if (args.near_source_longitudes is None) != (args.near_source_fraction is None):
        parser.error("Specify both near-source longitude count and starting fraction.")
    if args.near_source_longitudes is not None and (
        args.relative_order is not None
        or args.free_potential_form != "poisson"
        or not 0 < args.near_source_fraction < 1
        or args.near_source_longitudes <= args.source_longitudes
    ):
        parser.error("Near-source refinement needs the Poisson form, 0<f<1 and a finer count.")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh evidence path; unfinished checkpoints resume automatically.")
    if args.history is not None and args.columns is None:
        parser.error("Contracted history checks require explicit diagnostic columns.")
    if args.field_amplitudes is not None and (
        args.columns is not None or args.history is not None
    ):
        parser.error("Choose explicit fields or selected-column/history diagnostics, not both.")
    started, provenance = perf_counter(), {}
    print("Loading trial and geometry:", args.reference, flush=True)
    h, geometry, parent = read_steady(args.reference)
    er = json.loads(args.energy.with_suffix(".json").read_text())
    with args.energy.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != er["sha256"]:
            parser.error("Changed energy preparation.")
    geometry_hash = hashlib.sha256(Path(parent["geometry"]).read_bytes()).hexdigest()
    if er["reference_sha256"] != parent["sha256"] or er["geometry_sha256"] != geometry_hash:
        parser.error("Energy and current sources must use the identical trial and geometry.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    regular, logarithmic = saved_current_coordinates(h)
    nc = regular.shape[1]
    fields = None
    if args.field_amplitudes is not None:
        report = json.loads(args.field_amplitudes.with_suffix(".json").read_text())
        with args.field_amplitudes.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if report["sha256"] != digest or report["reference_sha256"] != parent["sha256"]:
            parser.error("Changed diagnostic fields or different physical trial.")
        with np.load(args.field_amplitudes) as saved:
            fields = saved["state_amplitudes"]
            np.testing.assert_array_equal(saved["field_amplitudes"], fields[first:])
        if fields.ndim != 2 or fields.shape[0] != first + nc or not np.all(np.isfinite(fields)):
            parser.error("Each diagnostic field must specify every physical state coordinate.")
    columns = np.arange(lc) if args.columns is None else np.asarray(args.columns)
    free_count = len(columns) if fields is None else fields.shape[1]
    # Prepare unit fields in bounded batches. The full dense source
    # table would exceed memory although almost all entries are zero.
    # This changes no nodes, fields, weights or nonzero coefficients.
    free_weights = None
    if args.free_potential_form == "gradient":
        table = chart_quadrature(
            geometry,
            "inner",
            order=args.potential_order,
            longitudes=args.potential_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints={
                region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
            },
        )
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        if fields is None:
            tests = np.zeros((lc, len(columns)))
            tests[columns, np.arange(len(columns))] = 1
        else:
            tests = fields[:lc]
        coefficients = lower_potential_coefficients(trial, trial["projection"], tests)
        del tests
        gradient_blocks = [[], [], []]
        # Batch points, not just coefficient columns: the regional
        # basis itself is evaluated before its coefficient contraction.
        # Never build that dense basis on the complete surface.
        for start in range(0, len(table["points"]), 1024):
            stop = min(start + 1024, len(table["points"]))
            part = {key: value[start:stop] for key, value in table.items()}
            _, gradient = lower_potential_traces(
                trial,
                geometry,
                part,
                trial["projection"],
                coefficients=coefficients,
                include_scalar=False,
            )
            current = np.cross(
                part["points"][..., None] / INNER, gradient, axisa=1, axisb=1, axisc=1
            )
            for component, blocks in enumerate(gradient_blocks):
                blocks.append(csr_array(-part["weights"][:, None] * current[:, component]))
            del current, gradient
            if stop % 16384 == 0 or stop == len(table["points"]):
                print(
                    "Prepared free scalar gradients",
                    stop,
                    "/",
                    len(table["points"]),
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
        free_weights = tuple(vstack(blocks, format="csr") for blocks in gradient_blocks)
        del gradient_blocks, coefficients
        rows = np.unique(np.concatenate([w.nonzero()[0] for w in free_weights]))
        free_weights = tuple(w[rows] for w in free_weights)
        free_points, free_longitude = table["points"][rows], table["labels"][rows, 1]
        positions, longitude = np.empty((0, 3)), np.empty(0)
        charges = csr_array((0, free_count))
        del table
    else:
        if fields is None:
            tests = np.zeros((lc, len(columns)))
            tests[columns, np.arange(len(columns))] = 1
        else:
            tests = fields[:lc]
        # Traverse geometry once. potential_sources emits sparse panel
        # blocks rather than a global dense point-by-field table.
        positions, _, charges, _ = potential_sources(
            trial,
            geometry,
            tests,
            order=args.potential_order,
            longitudes=args.potential_longitudes,
            degree=None,
            radial_source="continuous",
            sparse=True,
            progress=True,
        )
        charges = csr_array(charges)
        del tests
        print(
            "Prepared free scalar fields",
            free_count,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
        rows = np.unique(charges.nonzero()[0])
        longitude = (rows % args.potential_longitudes) * (2 * np.pi / args.potential_longitudes)
        positions, charges = positions[rows], charges[rows]
    if args.columns is None:
        # These are exactly the current slots read by lifting_sources:
        # the original base coordinates and the added closed logarithms.
        # Source ownership belongs to the trial, not an old energy Gram.
        base = h["coordinates"].shape[1]
        regular_count = h["current_amplitudes"].shape[1]
        if fields is None:
            tied = np.eye(nc)[:, np.r_[np.arange(base), np.arange(regular_count, nc)]]
            potential_map = np.zeros((first + nc, lc + tied.shape[1]))
            potential_map[:lc, :lc] = np.eye(lc)
            potential_map[first:, lc:] = tied
        else:
            tied = fields[first:]
            potential_map = fields.copy()
        x, _, q = lifting_sources(
            h,
            geometry,
            igrf_snapshot(),
            tied,
            order=args.tied_order,
            longitudes=args.potential_longitudes,
        )
        positions = np.concatenate((positions, x.reshape(-1, 3)))
        longitude = np.r_[
            longitude,
            np.tile(
                np.arange(args.potential_longitudes) * (2 * np.pi / args.potential_longitudes),
                len(x),
            ),
        ]
        tied_charges = csr_array(q.reshape(-1, tied.shape[1]))
        charges = (
            block_diag((charges, tied_charges), format="csr")
            if fields is None
            else vstack((charges, tied_charges), format="csr")
        )
    else:
        potential_map = np.zeros((first + nc, len(columns)))
        potential_map[columns, np.arange(len(columns))] = 1
    current_map = np.eye(nc)
    if fields is not None:
        current_map = fields[first:]
        regular = regular @ current_map
        logarithmic = None if logarithmic is None else logarithmic @ current_map
    if args.history is not None:
        report = json.loads(args.history.with_suffix(".json").read_text())
        with args.history.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if report["sha256"] != digest or report["reference_sha256"] != parent["sha256"]:
            parser.error("Changed history or different physical coordinates.")
        with np.load(args.history) as saved:
            current_map = saved["rate"].T[first:]
        regular = regular @ current_map
        logarithmic = None if logarithmic is None else logarithmic @ current_map
    # Hash implementation inputs, not just the top-level driver, before
    # resuming expensive but deterministic quadrature.
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        args.energy,
        args.energy.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(__file__).with_name(name)
            for name in (
                "potential_current_energy.py",
                "dynamic_current_flux.py",
                "weak_potential_energy.py",
                "potential_source_energy.py",
                "volume_sources.py",
                "volume_current_pairing.py",
            )
        ],
        Path("experiments/igrf/boundary_geometry.py"),
        *[
            Path("scripts/tools") / name
            for name in (
                "check_igrf_source_solve.py",
                "check_igrf_tube_field.py",
                "check_igrf_boundary_field.py",
                "check_igrf_interface_potential.py",
                "check_igrf_mapping.py",
                "check_igrf_loaded.py",
            )
        ],
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.history is not None:
        paths += [args.history, args.history.with_suffix(".json")]
    if args.field_amplitudes is not None:
        paths += [args.field_amplitudes, args.field_amplitudes.with_suffix(".json")]
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # An execution budget changes neither quadrature nor checkpoint
    # contents. It may change when resuming the identical calculation.
    checkpoint_options = {
        k: v for k, v in options.items() if k not in ("stop_after_volume_slices", "workers")
    }
    signature = json.dumps(dict(options=checkpoint_options, provenance=provenance), sort_keys=True)
    checkpoint = args.output.with_suffix(".progress.npz")
    families = ("closed", "cap", "sheet")
    pairings = np.zeros((len(families), charges.shape[1], current_map.shape[1]))
    slice_data = (
        {"volume_slices": np.zeros((2 * args.along_order, *pairings.shape[1:]))}
        if args.history is not None or fields is not None
        else {}
    )
    next_slice = 0
    next_sheet_point, sheet_rules = 0, []
    for component, path in (("volume", args.volume_pairing), ("sheet", args.sheet_pairing)):
        if path is None:
            continue
        previous = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            digest != previous["sha256"]
            or previous["reference_sha256"] != parent["sha256"]
            or previous["geometry_sha256"] != geometry_hash
        ):
            parser.error(f"Changed {component} pairing or different physical trial.")
        keys = (
            "potential_order",
            "potential_longitudes",
            "free_potential_form",
            "tied_order",
            "along_order",
        )
        if component == "volume":
            keys += (
                "source_order",
                "source_longitudes",
                "relative_order",
                "near_source_longitudes",
                "near_source_fraction",
                "longitude_shift",
                "columns",
                "history",
                "field_amplitudes",
            )
        for key in keys:
            if previous["options"].get(key) != options[key]:
                parser.error(f"{component.capitalize()} pairing uses a different {key}.")
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved["potential_amplitudes"], potential_map)
            np.testing.assert_array_equal(saved["current_amplitudes"], current_map)
            if component == "volume":
                pairings[:2] = np.stack((saved["closed"], saved["cap"]))
                if slice_data:
                    # Older verified forms may lack per-slice records.
                    slice_data = (
                        {"volume_slices": saved["volume_slices"]}
                        if "volume_slices" in saved
                        else {}
                    )
                next_slice = 2 * args.along_order
            else:
                pairings[2] = saved["sheet"]
                sheet_rules = previous["sheet_rules"]
                next_sheet_point = len(positions)
                if free_weights is not None:
                    next_sheet_point += len(free_points)
        for source in (path, path.with_suffix(".json")):
            with source.open("rb") as stream:
                provenance[str(source)] = hashlib.file_digest(stream, "sha256").hexdigest()
        signature = json.dumps(
            dict(options=checkpoint_options, provenance=provenance), sort_keys=True
        )
        print("Reused", component, "pairing:", path, flush=True)
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            if str(saved["signature"]) != signature:
                parser.error("Changed checkpoint inputs; use a fresh path.")
            pairings, next_slice = saved["pairings"], int(saved["next_slice"])
            next_sheet_point = int(saved["next_sheet_point"])
            sheet_rules = json.loads(str(saved["sheet_rules"]))
            if slice_data:
                slice_data["volume_slices"] = saved["volume_slices"]
    print(
        "Prepared scalar sources",
        len(positions),
        "nonzeros",
        charges.nnz,
        "pairing",
        pairings.shape[1:],
        "seconds",
        round(perf_counter() - started, 1),
        flush=True,
    )
    if free_weights is not None:
        # The independent gradient control retains its explicit
        # vector-potential sources. The selected Poisson form projects
        # Fourier moments before expanding the current coordinates.
        source_slices = current_source_quadrature(
            geometry,
            regular,
            logarithmic,
            degree=int(h["current_degree"]),
            longitude_degree=int(h["current_longitude_degree"]),
            order=args.source_order,
            longitudes=args.source_longitudes,
            along_order=args.along_order,
            longitude_shift=args.longitude_shift,
        )
    z, w = roots_legendre(args.along_order)
    fractions, weights = (z + 1) / 2, w / 2
    completed_slices = 0
    for index in range(2 * args.along_order):
        family = families[index // args.along_order]
        fraction = index % args.along_order
        if free_weights is not None:
            _, x, direction, density = next(source_slices)
        if index < next_slice:
            continue
        if free_weights is None:
            source_longitudes = args.source_longitudes
            if (
                args.near_source_longitudes is not None
                and fractions[fraction] >= args.near_source_fraction
            ):
                source_longitudes = args.near_source_longitudes
            value, _ = volume_flux_pairing(
                geometry[family],
                positions,
                charges,
                longitude,
                regular,
                logarithmic,
                degree=int(h["current_degree"]),
                longitude_degree=int(h["current_longitude_degree"]),
                fraction=fractions[fraction],
                order=args.source_order,
                radius=INNER,
                source_longitudes=source_longitudes,
                relative_order=args.relative_order,
                longitude_shift=args.longitude_shift,
                progress=True,
                workers=args.workers,
            )
            value *= weights[fraction]
            pairings[families.index(family)] += value
            if slice_data:
                slice_data["volume_slices"][index] += value
        else:
            value = stokes_current_pairing(free_points, free_weights, x, direction, density)
            pairings[families.index(family), :free_count] += value
            if slice_data:
                slice_data["volume_slices"][index, :free_count] += value
            if len(positions):
                value = source_current_pairing(
                    positions, charges, x, direction, density, radius=INNER
                )
                pairings[families.index(family)] += value
                if slice_data:
                    slice_data["volume_slices"][index] += value
        pending = checkpoint.with_suffix(".pending.npz")
        next_slice = index + 1
        np.savez_compressed(
            pending,
            pairings=pairings,
            next_slice=next_slice,
            next_sheet_point=next_sheet_point,
            sheet_rules=json.dumps(sheet_rules),
            signature=signature,
            **slice_data,
        )
        pending.replace(checkpoint)
        print(
            "Integrated",
            family,
            index + 1,
            "/",
            2 * args.along_order,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
        completed_slices += 1
        if completed_slices == args.stop_after_volume_slices:
            print(
                "Execution budget reached; unfinished form checkpointed:", checkpoint, flush=True
            )
            return
    width = 2 * int(h["current_longitude_degree"]) + 1
    size = (int(h["current_degree"]) + 1) * width
    sheet = regular[3 * size :].reshape(2, width, -1)
    current_columns = np.flatnonzero(np.any(sheet != 0, axis=(0, 1)))
    sheet_tables = [(positions, charges, longitude, INNER)]
    if free_weights is not None:
        sheet_tables.insert(0, (free_points, free_weights, free_longitude, None))
    offset, total = 0, sum(len(t[0]) for t in sheet_tables)
    for points, weights, longitude, poisson_radius in sheet_tables:
        for start in range(
            max(0, next_sheet_point - offset), len(points), 4 * args.potential_longitudes
        ):
            stop = min(start + 4 * args.potential_longitudes, len(points))
            if poisson_radius is None:
                blocks = tuple(w[start:stop] for w in weights)
                columns = np.unique(np.concatenate([b.indices for b in blocks]))
                block = np.stack([b[:, columns].toarray() for b in blocks], axis=1)
            else:
                block = weights[start:stop]
                columns = np.unique(block.indices)
                block = block[:, columns]
            pairing, rule = sheet_flux_pairing(
                geometry["cap"],
                points[start:stop],
                block,
                longitude[start:stop],
                sheet[:, :, current_columns],
                along_order=args.along_order,
                rtol=1e-8,
                poisson_radius=poisson_radius,
            )
            pairings[2][np.ix_(columns, current_columns)] += pairing
            sheet_rules.append(dict(start=offset + start, stop=offset + stop, **rule))
            pending = checkpoint.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                pairings=pairings,
                next_slice=next_slice,
                next_sheet_point=offset + stop,
                sheet_rules=json.dumps(sheet_rules),
                signature=signature,
                **slice_data,
            )
            pending.replace(checkpoint)
            print(
                "Integrated continuous sheet",
                offset + stop,
                "/",
                total,
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
        offset += len(points)
    pairing = pairings.sum(axis=0)
    np.savez_compressed(
        args.output,
        pairing=pairing,
        potential_amplitudes=potential_map,
        current_amplitudes=current_map,
        **dict(zip(families, pairings, strict=True)),
        **slice_data,
    )
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        full_trial=args.columns is None and args.history is None and fields is None,
        reference_sha256=parent["sha256"],
        geometry_sha256=geometry_hash,
        options=options,
        provenance=provenance,
        sha256=digest,
        elapsed_seconds=perf_counter() - started,
        pairing_shape=list(pairing.shape),
        sheet_rules=sheet_rules,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Saved source/current form", args.output, flush=True)


if __name__ == "__main__":
    main()
