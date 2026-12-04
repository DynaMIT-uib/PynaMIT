"""Refine the lower potential mesh without changing currents or loads.

Exact B-spline knot insertion embeds every old scalar and gradient in
the finer mesh. The complementary coefficients span the missing fine
splines; they are independent potentials, not fitted electric fields.
The same scalar continues into the gap with zero upper scalar trace.
Assemble both Hall cross directions and re-solve the coupled steady
problem. No energy matrix or dynamic validation is implied by this test.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_potential_coordinate_matrix,
    lower_surface_jacobian,
    potential_boundary_modes,
    regional_traces,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, lu_factor, lu_solve, qr, solve_triangular
from scripts.tools.check_igrf_interface_potential import closed_refinement_splines
from steady_check import (
    INNER,
    boundary_electric,
    chart_quadrature,
    igrf_snapshot,
    interpolate_lower_potential_gradient,
    read_steady,
)


def lower_fourier_rows(trial, longitude_degree):
    """Raw rows retaining Fourier orders and the analytic gauge."""
    fine_degree = int(trial["lower_interface_longitude_degree"])
    if not 0 <= longitude_degree <= fine_degree:
        raise ValueError("The selected Fourier degree must lie inside the trial.")
    gauge = bool(
        trial["lower_interface_hermite_traces"] and trial["lower_interface_shared_footprints"]
    )
    width = 2 * fine_degree + 1
    rows = (
        np.arange(len(trial["lower_interface_coordinates"]) + gauge)
        .reshape(-1, width)[:, : 2 * longitude_degree + 1]
        .ravel()
    )
    if gauge:
        radial = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
        omitted = 4 * radial * width
        rows = rows[rows != omitted]
        rows -= rows > omitted
    return rows


def refine_longitude_trial(trial, longitude_degree):
    """Embed old potentials and append independent Fourier modes.

    Radial functions, interface traces and the single constant gauge
    are unchanged. Old conditioned coordinates and their harmonic
    subtraction are copied, not refitted. New raw functions initially
    have unit coefficients; work-diagonal scaling can normalize them
    without mixing or discarding physical directions.
    """
    old_degree = int(trial["lower_interface_longitude_degree"])
    if longitude_degree <= old_degree:
        raise ValueError("The new lower Fourier degree must add modes.")
    coordinates = trial["lower_interface_coordinates"]
    if coordinates.shape[0] != coordinates.shape[1]:
        raise ValueError("Fourier extension requires a complete regional potential space.")
    gauge = bool(
        trial["lower_interface_hermite_traces"] and trial["lower_interface_shared_footprints"]
    )
    families = (len(coordinates) + gauge) // (2 * old_degree + 1)
    count = families * (2 * longitude_degree + 1) - gauge
    fine = dict(
        trial,
        lower_interface_longitude_degree=np.array(longitude_degree),
        lower_interface_coordinates=np.zeros((count, count)),
        projection=np.zeros((len(trial["projection"]), count)),
        upper_interface_start=trial["upper_interface_start"] + count - len(coordinates),
    )
    rows = lower_fourier_rows(fine, old_degree)
    added = np.setdiff1d(np.arange(count), rows)
    fine["lower_interface_coordinates"][rows, : len(coordinates)] = coordinates
    fine["lower_interface_coordinates"][added, len(coordinates) + np.arange(len(added))] = 1
    fine["projection"][:, rows] = trial["projection"]
    return fine, added


def added_lower_load(trial, geometry, table, rows):
    """K=n cross grad(chi) for added raw Fourier potentials.

    New Fourier columns have no harmonic subtraction. Retain the
    full radial space, including inserted splines and interface traces.
    """
    _, gradient = regional_traces(
        table,
        geometry,
        int(trial["lower_interface_order"]),
        logarithmic=bool(trial["lower_interface_logarithmic"]),
        shared_footprints=bool(trial["lower_interface_shared_footprints"]),
        radial_intervals=int(trial["lower_interface_intervals"]),
        longitude_degree=int(trial["lower_interface_longitude_degree"]),
        hermite_traces=bool(trial["lower_interface_hermite_traces"]),
        closed_log_remainder=bool(trial.get("lower_closed_log_remainder", False)),
        closed_knots=trial.get("lower_closed_knots", ()),
        closed_spline_coefficients=trial.get("lower_closed_spline_coefficients"),
        cap_knots=trial.get("lower_cap_knots", ()),
        cap_spline_coefficients=trial.get("lower_cap_spline_coefficients"),
    )
    return np.cross(table["points"][..., None] / INNER, gradient[..., rows], axis=1)


def spline_refinement(degree, intervals, fine_intervals, *, cap):
    """Exact spline embedding, its left inverse and complement.

    QR acts only on the small, exact one-dimensional coefficient map.
    It neither projects physical fields nor discards small singular
    values. Endpoint exclusions are those of lower_interface_traces.
    """
    if fine_intervals <= intervals or fine_intervals % intervals:
        raise ValueError("The refined interval count must be a larger multiple of the old one.")
    knots = np.r_[np.zeros(degree), np.linspace(0, 1, intervals + 1), np.ones(degree)]
    spline = BSpline(knots, np.eye(intervals + degree), degree)
    for i in range(1, fine_intervals):
        if i % (fine_intervals // intervals):
            spline = spline.insert_knot(i / fine_intervals)
    selected = slice(4, None) if cap else slice(2, -2)
    embedding = spline.c[selected, selected]
    q, r = np.linalg.qr(embedding, mode="complete")
    count = embedding.shape[1]
    left_inverse = solve_triangular(r[:count], q[:, :count].T)
    return embedding, left_inverse, q[:, count:]


def refine_regional_trial(trial, knots, *, region="closed"):
    """Insert regional knots without changing any interface trace.

    Retain all old coordinates exactly. Each new radial spline has
    independent Fourier amplitudes on both legs. No other region or
    endpoint value/slope direction is added or removed.
    """
    if region not in ("closed", "cap"):
        raise ValueError("Choose the closed belt or cap.")
    prefix = f"lower_{region}_"
    old = np.asarray(trial.get(prefix + "knots", []))
    knots = np.asarray(knots)
    if len(knots) <= len(old) or not np.array_equal(knots[: len(old)], old):
        raise ValueError("Append new knots, preserving the existing sequence.")
    native = np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    if (
        len(np.unique(knots)) != len(knots)
        or np.any((knots <= 0) | (knots >= 1))
        or np.any(np.isin(knots, native))
    ):
        raise ValueError("Use distinct new knots inside existing elements.")
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    C = trial["lower_interface_coordinates"]
    after = 2 * len(trial.get("lower_cap_knots", [])) * width if region == "closed" else 0
    base = len(C) - 2 * len(old) * width - after
    kept = np.r_[
        :base,
        base + np.arange(len(old) * width),
        base + len(knots) * width + np.arange(len(old) * width),
        base + 2 * len(knots) * width + np.arange(after),
    ]
    size = base + 2 * len(knots) * width + after
    added = np.setdiff1d(np.arange(size), kept)
    coordinates = np.zeros((size, C.shape[1] + len(added)))
    coordinates[kept, : C.shape[1]] = C
    coordinates[added, C.shape[1] + np.arange(len(added))] = 1
    projection = np.zeros((len(trial["projection"]), size))
    projection[:, kept] = trial["projection"]
    degree = int(trial["lower_interface_order"])
    t = np.r_[np.zeros(degree), native, np.ones(degree)]
    native_spline = BSpline(t, np.eye(len(native) + degree - 1), degree)
    for knot in knots:
        native_spline = native_spline.insert_knot(knot)
    # Embed the old functions exactly before selecting the complement.
    # A sequential choice of short splines can become nearly dependent
    # when many cells are refined together. Pivoted QR selects a stable
    # set of fine-grid coefficient axes; it discards no direction.
    if prefix + "spline_coefficients" in trial:
        old_t = np.sort(np.r_[t, old])
        spline = BSpline(old_t, trial[prefix + "spline_coefficients"], degree)
        for knot in knots[len(old) :]:
            spline = spline.insert_knot(knot)
        old_coefficients = spline.c
    else:
        if region == "cap" and len(old):
            raise ValueError("A saved cap refinement needs explicit spline coordinates.")
        columns = []
        for j, spline in enumerate(closed_refinement_splines(old, degree, len(native) - 1)):
            for knot in knots[j + 1 :]:
                spline = spline.insert_knot(knot)
            columns.append(spline.c)
        old_coefficients = (
            np.column_stack(columns) if columns else np.empty((len(native_spline.c), 0))
        )
    selected = slice(4, None) if region == "cap" else slice(2, -2)
    embedding = np.column_stack((native_spline.c[:, selected], old_coefficients))[selected]
    _, _, pivot = qr(embedding.T, pivoting=True, mode="economic")
    selected = pivot[embedding.shape[1] :] + (4 if region == "cap" else 2)
    extra = np.zeros((len(native_spline.c), len(selected)))
    extra[selected, np.arange(len(selected))] = 1
    coefficients = np.column_stack((old_coefficients, extra))
    counts = np.r_[trial.get(prefix + "refinement_counts", np.arange(len(old) + 1)), len(knots)]
    return dict(
        trial,
        **{
            prefix + "knots": knots,
            prefix + "spline_coefficients": coefficients,
            prefix + "refinement_counts": counts,
        },
        lower_interface_coordinates=coordinates,
        projection=projection,
        upper_interface_start=trial["upper_interface_start"] + len(added),
    )


def refine_trial(trial, intervals):
    """Retain old coordinates before the new mesh directions.

    The harmonic subtraction is just an existing coordinate convention.
    Transport it by the exact spline embedding, not a new SH fit. Thus
    the retained scalar fields are identical, and the added fields are
    genuine fine-mesh splines. All other regional traces are unchanged.
    """
    if any(len(trial.get(f"lower_{region}_knots", ())) for region in ("closed", "cap")):
        raise ValueError("Extend an already refined trial by regional knot insertion.")
    degree, old_intervals = (
        int(trial["lower_interface_order"]),
        int(trial["lower_interface_intervals"]),
    )
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    old_radial, new_radial = old_intervals + degree - 4, intervals + degree - 4
    old_block, new_block = old_radial * width, new_radial * width
    coordinates, projection = trial["lower_interface_coordinates"], trial["projection"]
    extra = 4 * (new_block - old_block)
    embedding = np.zeros((len(coordinates) + extra, len(coordinates)))
    complement = np.zeros((len(coordinates) + extra, extra))
    projected = np.zeros((len(projection), len(coordinates) + extra))
    for region in (0, 1):
        insert, inverse, added = spline_refinement(
            degree, old_intervals, intervals, cap=bool(region)
        )
        insert, inverse, added = (np.kron(a, np.eye(width)) for a in (insert, inverse, added))
        for leg in (0, 1):
            index = 2 * region + leg
            old = slice(index * old_block, (index + 1) * old_block)
            new = slice(index * new_block, (index + 1) * new_block)
            columns = slice(index * extra // 4, (index + 1) * extra // 4)
            embedding[new, old], complement[new, columns] = insert, added
            projected[:, new] = projection[:, old] @ inverse
    # Shared value/slope traces, logarithmic functions and any omitted
    # constant gauge keep their original order after the four bubbles.
    embedding[4 * new_block :, 4 * old_block :] = np.eye(len(coordinates) - 4 * old_block)
    projected[:, 4 * new_block :] = projection[:, 4 * old_block :]
    refined = dict(trial)
    refined.update(
        lower_interface_intervals=np.array(intervals),
        lower_interface_coordinates=np.column_stack((embedding @ coordinates, complement)),
        projection=projected,
        upper_interface_start=trial["upper_interface_start"] + extra,
    )
    return refined


def subtract_retained_potentials(trial, refined, overlap):
    """Change coordinates from new to new-minus-old scalar fields.

    Keep all old fields, so this triangular basis change is invertible.
    Encode both regional and SH parts in the existing trial format.
    The raw complementary spline coefficients are orthonormal and
    orthogonal to the embedded old spline coefficients.
    """
    count = trial["lower_interface_coordinates"].shape[1]
    native = int(trial["upper_interface_start"]) - count
    coordinates = refined["lower_interface_coordinates"].copy()
    complement = coordinates[:, count:].copy()
    coordinates[:, count:] -= coordinates[:, :count] @ overlap[native:]
    harmonic = lower_potential_coordinate_matrix(trial)[:native, :native] @ overlap[:native]
    return dict(
        refined,
        lower_interface_coordinates=coordinates,
        projection=refined["projection"] + harmonic @ complement.T,
    )


def boundary_blocks(h, geometry, trial, refined, rule, *, source_parts=None, log_parts=None):
    """Integrate added physical loads before forming quadratic work."""
    lc = int(trial["upper_interface_start"])
    count = int(refined["upper_interface_start"]) - lc
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    base = h["coordinates"].shape[1]
    active = np.r_[np.arange(lc), np.arange(first, len(h["steady"]))]
    size = len(h["steady"])
    cross, reverse = np.zeros((size, count)), np.zeros((count, size))
    block, force = np.zeros((count, count)), np.zeros(count)
    added_coordinates = np.eye(lc + count)[:, lc:]
    field = igrf_snapshot()

    def batches():
        if source_parts is not None:
            manifest = json.loads((source_parts / "inputs.json").read_text())
            for index in range(manifest["options"]["longitudes"]):
                with np.load(source_parts / f"lower-{index:03d}.npz") as saved:
                    table = {k: saved[k] for k in ("points", "labels", "region", "leg", "weights")}
                    current = saved["current_gradients"].copy()
                    current[..., :base] += np.cross(
                        table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
                    )
                    if "log_current" in saved:
                        if log_parts is not None:
                            raise ValueError(
                                "Logarithmic loads are already in the source samples."
                            )
                        current = np.concatenate((current, saved["log_current"]), axis=-1)
                if log_parts is not None:
                    with np.load(log_parts / f"lower-{index:03d}.npz") as saved:
                        current = np.concatenate((current, saved["load"]), axis=-1)
                table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
                yield table, current
        else:
            scalar, grid, interpolation = lower_scalar_source(h, {}, kind="current")
            tied, _, tied_interpolation = lower_scalar_source(h, {}, kind="lifting")
            for start in range(0, len(rule["points"]), 256):
                table = {k: v[start : start + 256] for k, v in rule.items()}
                jac = lower_surface_jacobian(geometry, table)
                table["surface_jacobian"] = jac
                current = interpolate_lower_potential_gradient(
                    scalar, grid, table, jac, **interpolation
                )
                lifting = interpolate_lower_potential_gradient(
                    tied, grid, table, jac, **tied_interpolation
                )
                current[..., :base] += np.cross(
                    table["points"][..., None] / INNER, lifting, axis=1
                )
                yield table, current

    for index, (table, current) in enumerate(batches()):
        old = np.concatenate(
            (
                potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True),
                current,
            ),
            axis=-1,
        )
        new = potential_boundary_modes(
            refined,
            geometry,
            table,
            refined["projection"],
            lower=True,
            amplitudes=added_coordinates,
        )
        old_load, old_E, drive = boundary_electric(field, table["points"], old, sheet_current=old)
        new_load, new_E, _ = boundary_electric(field, table["points"], new, sheet_current=new)
        weight = table["weights"]
        cross[active] += np.einsum("pci,pcj,p->ij", old_load, new_E, weight, optimize=True)
        reverse[:, active] += np.einsum("pci,pcj,p->ij", new_load, old_E, weight, optimize=True)
        block += np.einsum("pci,pcj,p->ij", new_load, new_E, weight, optimize=True)
        force += np.einsum("pci,pc,p->i", new_load, drive, weight, optimize=True)
        if index % 8 == 0:
            print("Potential mesh work batch", index + 1, flush=True)
    return cross, reverse, block, force


def orthogonalize_fields(trial, refined, geometry):
    """QR of sampled sheet-current fields, without normal equations.

    These points define coordinates, not the physical work quadrature
    or validation probes. A full-rank sample changes no trial function
    space. Retain every QR column, including small independent fields.
    Keep the old coordinates unchanged and normalize only new fields.
    """
    old = int(trial["upper_interface_start"])
    count = int(refined["upper_interface_start"])
    rule = chart_quadrature(
        geometry,
        "inner",
        order=4,
        longitudes=96,
        coordinate="dipole_mu",
        radial_intervals=int(refined["lower_interface_intervals"]),
    )
    samples = np.empty((3 * len(rule["points"]), count), order="F")
    added = np.eye(count)[:, old:]
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        before = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        after = potential_boundary_modes(
            refined, geometry, table, refined["projection"], lower=True, amplitudes=added
        )
        rows = slice(3 * start, 3 * (start + len(table["points"])))
        samples[rows] = (
            np.concatenate((before, after), axis=-1) * np.sqrt(table["weights"])[:, None, None]
        ).reshape(-1, count)
    print("QR of potential fields", samples.shape, flush=True)
    R = qr(samples, mode="r", overwrite_a=True, check_finite=False)[0][:count].copy()
    del samples
    overlap = solve_triangular(R[:old, :old], R[:old, old:])
    refined = subtract_retained_potentials(trial, refined, overlap)
    coordinates = refined["lower_interface_coordinates"].copy()
    native = old - trial["lower_interface_coordinates"].shape[1]
    coordinates[:, old - native :] = solve_triangular(
        R[old:, old:].T, coordinates[:, old - native :].T, lower=True
    ).T
    return dict(refined, lower_interface_coordinates=coordinates), R


def main():
    """Assemble and solve one nested potential-mesh control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--intervals", type=int, required=True)
    parser.add_argument("--work-order", type=int)
    parser.add_argument("--longitudes", type=int)
    parser.add_argument(
        "--source-parts",
        type=Path,
        help="Reuse the parent's direct source samples and exact work rule.",
    )
    parser.add_argument(
        "--log-parts", type=Path, help="Matching paired logarithmic load samples, when present."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        args.output.with_suffix(suffix).exists()
        for suffix in (".npz", ".json", ".coordinates.npz", ".work.npz")
    ):
        parser.error("Choose a fresh output; existing evidence is not overwritten.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    if "lower_current_potential_indices" in h:
        parser.error("Independent potential tails are not supported by this mesh control.")
    direct = str(h.get("lower_source_representation", "")) == "direct-green"
    source_paths = []
    if direct:
        if args.source_parts is None or args.work_order is not None or args.longitudes is not None:
            parser.error(
                "Direct-source controls require --source-parts and inherit its work rule."
            )
        manifest = json.loads((args.source_parts / "inputs.json").read_text())
        sample_state = Path(manifest["options"]["output"])
        samples, _, sample_report = read_steady(sample_state)
        if sample_report["provenance"] != manifest["provenance"]:
            parser.error("Changed source sample provenance.")
        geometry_path = str(Path(parent["geometry"]))
        if manifest["provenance"][geometry_path] != parent["provenance"][geometry_path]:
            parser.error("Source fields and state must share the same geometry.")
        for key in ("current_amplitudes", "coordinates", "lifting"):
            np.testing.assert_array_equal(samples[key], h[key])
        source_paths = [
            sample_state,
            sample_state.with_suffix(".json"),
            args.source_parts / "inputs.json",
        ]
        if "closed_log_amplitudes" in h:
            if not h.get("closed_log_steady_lifting", False):
                parser.error("The logarithmic sources must have their paired potential.")
            if "closed_log_amplitudes" in samples:
                if args.log_parts is not None:
                    parser.error("The coupled source samples already contain logarithmic loads.")
                for key in (
                    "closed_log_amplitudes",
                    "closed_log_longitude_degree",
                    "closed_log_steady_lifting",
                ):
                    np.testing.assert_array_equal(samples[key], h[key])
            else:
                if args.log_parts is None:
                    parser.error("Supply the separately added paired source's --log-parts.")
                if args.log_parts.resolve() != args.steady.with_suffix(".parts").resolve():
                    parser.error("Use the logarithmic samples registered with this paired state.")
                log_manifest = json.loads((args.log_parts / "inputs.json").read_text())
                if log_manifest["provenance"][str(sample_state)] != sample_report[
                    "sha256"
                ] or log_manifest["interface_degree"] != int(h["closed_log_longitude_degree"]):
                    parser.error("Logarithmic and polynomial samples must share the source trial.")
                source_paths.append(args.log_parts / "inputs.json")
        elif args.log_parts is not None:
            parser.error("This state has no logarithmic source family.")
    elif (
        args.source_parts is not None or args.log_parts is not None or "closed_log_amplitudes" in h
    ):
        parser.error("Saved scalar controls require the canonical polynomial-current trial.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    refined = refine_trial(trial, args.intervals)
    lc = int(trial["upper_interface_start"])
    count = int(refined["upper_interface_start"]) - lc
    with np.load(args.steady) as saved:
        old_D, old_f = saved["D"], saved["f"]
    rule = (
        None
        if direct
        else chart_quadrature(
            geometry,
            "inner",
            order=16 if args.work_order is None else args.work_order,
            longitudes=128 if args.longitudes is None else args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=args.intervals,
            radial_breakpoints=h["lower_source_breakpoints"],
        )
    )
    refined, R = orthogonalize_fields(trial, refined, geometry)
    # Save the numerical coordinate preparation independently of the
    # solve. An unsuccessful positivity check must not discard all
    # diagnostics or masquerade as an accepted steady state.
    np.savez_compressed(
        args.output.with_suffix(".coordinates.npz"),
        R=R,
        **{"trial_" + k: v for k, v in refined.items()},
    )
    cross, reverse, block, force = boundary_blocks(
        h, geometry, trial, refined, rule, source_parts=args.source_parts, log_parts=args.log_parts
    )
    np.savez_compressed(
        args.output.with_suffix(".work.npz"),
        cross=cross,
        reverse=reverse,
        block=block,
        force=force,
        parent_sha256=np.array(parent["sha256"]),
    )
    inverse = lu_solve(lu_factor(old_D), cross)
    schur = block - reverse @ inverse
    added = np.linalg.solve(schur, -force - reverse @ h["steady"])
    retained = h["steady"] - inverse @ added
    # Keep the canonical order: lower potentials, upper potentials,
    # complete transported currents. No special evaluation tail.
    order = np.r_[np.arange(lc), np.arange(lc, len(old_f)) + count, lc + np.arange(count)]
    D, f, state = np.empty((len(order), len(order))), np.empty(len(order)), np.empty(len(order))
    D[np.ix_(order, order)] = np.block([[old_D, cross], [reverse, block]])
    f[order], state[order] = np.r_[old_f, force], np.r_[retained, added]
    scale = np.sqrt(np.diag(D))
    cho_factor((D + D.T) / (2 * scale[:, None] * scale[None, :]))
    h.update({"trial_" + k: v for k, v in refined.items()})
    h.update(D=D, f=f, steady=state)
    np.savez_compressed(args.output, **h)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        *source_paths,
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        physical_options=dict(parent["physical_options"], lower_intervals=args.intervals),
        geometry=parent["geometry"],
        parent_steady_sha256=parent["sha256"],
        dimension=len(state),
        added_potential_count=count,
        work_rule_inherited=direct,
        quadrature_caveat="The spatial control holds the parent's work rule fixed. Independent boundary and work-rule convergence checks are still required."
        if direct
        else None,
        relative_steady_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        schur_condition=float(np.linalg.cond(schur)),
        scaled_symmetric_work_cholesky=True,
        executed_source=Path(__file__).read_text(),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Saved potential mesh refinement", args.output, flush=True)


if __name__ == "__main__":
    main()
