"""Check a frozen source-work iterate without stopping its solver.

Combine the driven seed and its homogeneous correction directions.
Observe both the seed and this iterate through independent physical
Green fields on the same boundary paths. With --electric-only, check
only the saved electric Hodge fields, before the independent magnetic
reconstruction. This diagnostic is not a replacement for the direct
fields. No power is inferred by linearly combining
quadratic checkpoint powers. This is not a converged steady solution,
a dynamic trajectory, or full magnetic-energy validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import closed_voltage_check, dual_vectors, hodge_fields
from coordinated_steady_check import physical_path_checks
from experiments.igrf.surface_scalar import splines
from lower_work_fields import digest
from patch_grid import patch_grid, potential_knots
from steady_check import OUTER, read_steady
from steady_ribbon_checks import upper_geometry
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def iterate_fields(parts, step, seed):
    """Freeze affine state, work and paired CF/DF electric scalars.

    Each checkpoint must have its producer's checksum and drive flag.
    Keep all four Hodge columns ordered [CF_seed, CF_iterate, DF_seed,
    DF_iterate]. The mutable history is read once; its selected row is
    then copied into the observation report and never reread.
    """
    history = json.loads((parts / "history.json").read_text())
    if step < 0 or step >= len(history) or history[step]["step"] != step:
        raise ValueError("Choose an available iteration, including zero for the seed.")
    snapshot = history[step]
    coefficients = np.asarray(snapshot["correction_coefficients"])
    if coefficients.shape != (step,):
        raise ValueError("Incomplete recorded correction coefficients.")
    provenance = {}
    fields = {}
    directions = {key: [] for key in ("state", "work")}
    for index, coefficient in enumerate(np.r_[1.0, coefficients]):
        path = parts / ("seed.npz" if index == 0 else f"direction-{index}.npz")
        checksum = path.with_suffix(".json")
        expected = json.loads(checksum.read_text())["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Changed physical-work checkpoint: {path}")
        provenance[str(path)], provenance[str(checksum)] = expected, digest(checksum)
        with np.load(path) as saved:
            if bool(saved["driven"]) != (index == 0):
                raise ValueError("Only the seed may contain the affine drive.")
            if saved["state"].shape != seed.shape:
                raise ValueError("All directions must use the same physical coordinates.")
            if index == 0:
                np.testing.assert_array_equal(saved["state"], seed)
                fields = {
                    key: np.repeat(saved[key][..., None], 2, axis=-1) for key in ("state", "work")
                }
                for key in ("potentials", "upper_potentials"):
                    if saved[key].shape[-1] != 2:
                        raise ValueError("Each checkpoint must contain paired CF/DF scalars.")
                    fields[key] = np.repeat(saved[key], 2, axis=-1)
            else:
                for key in ("state", "work"):
                    directions[key].append(saved[key])
                for key in ("potentials", "upper_potentials"):
                    fields[key][..., [1, 3]] += coefficient * saved[key]
    # Match the solver's contraction order for physical coefficients.
    if step:
        for key in directions:
            fields[key][..., 1] = (
                fields[key][..., 0] + np.column_stack(directions[key]) @ coefficients
            )
    return fields, snapshot, provenance


def electric_path_checks(h, geometry, fields, inputs, *, order):
    """Observe saved CF and DF fields on the independent checks' paths.

    Split quadrature at physical-potential AND electric-inverse knots.
    Both endpoint paths share field-line labels and oriented tangents.
    The returned voltages have two columns: seed and frozen iterate.
    These use the work operator's electric reconstruction, not a fresh
    magnetic Green evaluation. Crossing paths have surface loops only.
    """
    k, m = inputs["physical_work_rule"][:2]
    upper_k, upper_m = inputs["upper_rule"][:2]
    degree, upper_degree = inputs["lower_inverse_degree"], inputs["upper_inverse_degree"]
    closed, cap = potential_knots(h)
    q = np.unique(splines(k, degree).t)[1:-1]
    closed = np.union1d(closed, q)
    cap = np.union1d(cap, np.sqrt(q * (2 - q)))
    q = np.unique(splines(upper_k, upper_degree).t)[1:-1]
    cap = np.union1d(cap, np.sin(q * np.pi / 2))
    rows = []
    for region, bounds in (
        ("closed", [1.425, 1.4875]),
        ("cap", [1.5125, 1.575]),
        ("crossing", [1.4875, 1.5125]),
    ):
        for longitude in (0.7, 4.6):
            legs = []
            for leg in (0, 1):
                table, dl, incidence, _ = patch_grid(
                    geometry,
                    leg,
                    bounds,
                    (longitude - np.pi / 48, longitude + np.pi / 48),
                    (closed, cap),
                    order=order,
                )
                table["tangent"] = dl * incidence[:, :1]
                _, cf, df = hodge_fields(fields["potentials"], table, k, m, degree=degree)
                cf_edges, df_edges = edge_voltages(table, cf), edge_voltages(table, df)
                total = cf_edges + df_edges
                legs.append(total)
                row = dict(
                    region=region,
                    longitude=longitude,
                    leg=leg,
                    lower_cf_edges_V=cf_edges.tolist(),
                    lower_df_edges_V=df_edges.tolist(),
                    lower_loop_V=total.sum(axis=0).tolist(),
                )
                if region == "cap":
                    upper = upper_geometry(geometry, table)
                    coordinate_tangent = np.einsum(
                        "pac,pc->pa", dual_vectors(table["surface_jacobian"])[0], table["tangent"]
                    )
                    table["upper_tangent"] = np.einsum(
                        "pac,pa->pc", upper["surface_jacobian"], coordinate_tangent
                    )
                    _, cf, df = hodge_fields(
                        fields["upper_potentials"],
                        upper,
                        upper_k,
                        upper_m,
                        charts=UPPER_CHARTS,
                        coordinate=upper_meridian,
                        radius=OUTER,
                        degree=upper_degree,
                    )
                    cf_edges = edge_voltages(table, cf, upper=True)
                    df_edges = edge_voltages(table, df, upper=True)
                    row.update(
                        upper_cf_edges_V=cf_edges.tolist(),
                        upper_df_edges_V=df_edges.tolist(),
                        upper_loop_V=(cf_edges + df_edges).sum(axis=0).tolist(),
                        ribbon_kind="upper_minus_lower",
                        ribbon_V=(cf_edges + df_edges - total).tolist(),
                    )
                rows.append(row)
            if region == "closed":
                rows[-2].update(
                    ribbon_kind="closed_leg1_minus_leg0", ribbon_V=(legs[1] - legs[0]).tolist()
                )
    return rows


def main():
    """Use existing physical checks on immutable intermediate fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True, help="Exact starting state.")
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument(
        "--electric-only",
        action="store_true",
        help="Observe saved electric fields without the independent magnetic reconstruction.",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    arrays = args.output.with_suffix(".npz")
    if any(path.exists() for path in (args.output, parts, arrays)):
        parser.error("Preserve completed observations; choose a fresh output.")
    if args.workers < 1:
        parser.error("Use at least one worker.")
    started = perf_counter()
    h, geometry, parent = read_steady(args.steady)
    inputs_path = args.parts / "inputs.json"
    inputs = json.loads(inputs_path.read_text())
    if inputs["provenance"][str(args.steady)] != parent["sha256"]:
        raise ValueError("Use the exact starting state of this solve.")
    # These fields must belong to the current physical operator, not
    # to an older source evaluator with the same array shapes.
    for path, expected in inputs["provenance"].items():
        if path.endswith(".py") and digest(Path(path)) != expected:
            raise ValueError(f"Changed running numerical source: {path}")
    fields, snapshot, provenance = iterate_fields(args.parts, args.step, h["steady"])
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        inputs_path,
        Path(parent["geometry"]),
        Path(__file__),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    paths += [
        Path(__file__).with_name(name + ".py")
        for name in (
            "closed_hodge_check",
            "coordinated_steady_check",
            "sources",
            "steady_check",
            "steady_ribbon_checks",
            "steady_patch_checks",
            "potential_space_check",
            "patch_grid",
            "boundary_error_budget",
            "upper_chart_hodge",
        )
    ]
    provenance.update({str(path): digest(path) for path in paths})
    degree = inputs["lower_inverse_degree"]
    modal, spectrum = closed_voltage_check(
        fields["potentials"], geometry, *inputs["physical_work_rule"], degree=degree
    )
    parts.mkdir()
    np.savez_compressed(arrays, **fields, modal=modal)
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        intermediate_only=True,
        dynamic_solve=False,
        changes_running_solve=False,
        checks_complete=False,
        snapshot=snapshot,
        starting_state=str(args.steady),
        lower_rule=inputs["physical_work_rule"],
        lower_inverse_degree=degree,
        upper_rule=inputs["upper_rule"],
        upper_inverse_degree=inputs["upper_inverse_degree"],
        mapping_spectrum=spectrum,
        provenance=provenance,
        arrays_sha256=digest(arrays),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Frozen intermediate fields", args.step, spectrum, flush=True)
    if args.electric_only:
        result.update(
            electric_only=True,
            independent_magnetic_checks=False,
            electric_checks={
                str(order): electric_path_checks(h, geometry, fields, inputs, order=order)
                for order in (12, 24)
            },
            elapsed_seconds=perf_counter() - started,
        )
        for path, expected in provenance.items():
            if digest(Path(path)) != expected:
                raise ValueError(f"Changed immutable observation input: {path}")
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            "Completed saved-electric checks; independent checks pending", args.output, flush=True
        )
        return
    checks, observations = physical_path_checks(
        h,
        geometry,
        fields["state"],
        parts,
        longitudes=[0.7, 4.6],
        perimeter_order=12,
        source_order=32,
        flux_order=48,
        workers=args.workers,
    )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed immutable observation input: {path}")
    result.update(
        checks_complete=True,
        checks=checks,
        observations=observations,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed independent intermediate checks", args.output, flush=True)


if __name__ == "__main__":
    main()
