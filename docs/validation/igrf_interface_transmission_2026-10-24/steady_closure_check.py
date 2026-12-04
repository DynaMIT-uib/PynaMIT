"""Attribute fixed steady ribbon defects to electric Hodge components.

Reconstruct the lower load from the saved magnetic state, then measure
E_CF=grad chi and E_DF=n cross grad psi independently on the whole
joined sphere. Neither zero curl nor conjugacy is imposed. Compare
their path integrals against saved direct-Green fields on the identical
state and physical paths. Refining this diagnostic does not re-solve
the physical model or certify its equations.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import sheet_electric_fields
from closed_hodge_check import UNIT, closed_voltage_check, hodge_fields, surface_poisson
from lower_work_fields import digest
from patch_grid import surface_coordinates
from steady_check import INNER, OUTER, read_steady
from steady_work_checks import embed_state


def gradient_edge_voltages(
    coefficients,
    geometry,
    apex_bounds,
    longitude_bounds,
    intervals,
    m,
    *,
    inverse_degree=3,
    loop_oriented=True,
):
    """Integrate grad(chi) by its scalar endpoints on both legs.

    Edges are low longitude, high longitude, low apex, high apex.
    A positive patch loop reverses the second and third edges. The
    fixed-path observer instead stores increasing-coordinate tangents;
    use loop_oriented=False when comparing to those saved fields.
    """
    u0, u1 = apex_bounds
    v0, v1 = longitude_bounds
    result = []
    for leg in (0, 1):
        table = surface_coordinates(geometry, leg, [u0, u1, u0, u1], [v0, v0, v1, v1])[0]
        scalar = hodge_fields(coefficients, table, intervals, m, degree=inverse_degree)[0][:, 0]
        voltage = UNIT * (scalar[[1, 3, 2, 3]] - scalar[[0, 2, 0, 1]])
        result.append(voltage * [1, -1, -1, 1] if loop_oriented else voltage)
    return np.array(result)


def closed_patch_fields(samples):
    """Reuse the unique closed loop from a shared-edge patch strip.

    Select stored points and their signed line weights. Neither fields
    nor paths are reconstructed or fitted. Multiple closed patches
    need an explicit separate report, rather than an arbitrary choice.
    """
    incidence = samples["incidence"]
    columns = [
        i
        for i in range(incidence.shape[1])
        if np.all(samples["region"][incidence[:, i] != 0] == 0)
    ]
    if len(columns) != 1:
        raise ValueError("Use a report with exactly one closed patch per strip.")
    signs = incidence[:, columns[0]]
    take = signs != 0
    result = {
        key: samples[key][take]
        for key in ("points", "labels", "region", "leg", "surface_jacobian", "tangent", "electric")
    }
    result["tangent"] = result["tangent"] * signs[take, None]
    return result


def read_work_hodge(path, state, state_hash):
    """Read the electric Hodge field of this exact evaluated state.

    A refinement report names its final independent evaluation, not
    an earlier search iterate. Historical step-based reports retain
    their original convention at this file boundary. In a batch,
    select the exact state and its paired CF/DF fields together.
    Complete and lower-only audits own their arrays directly.
    """
    report = json.loads(path.read_text())
    if "work_checkpoints" in report:
        if report["sha256"] != state_hash:
            raise ValueError("The refinement must describe this identical state.")
        if "final_work_checkpoint" in report:
            saved_path = Path(report["final_work_checkpoint"])
        else:
            step = report["history"][-1]["step"]
            saved_path = path.with_suffix(".parts") / f"step-{step}.npz"
        checksums = {Path(p).resolve(): sha for p, sha in report["work_checkpoints"].items()}
        expected = checksums[saved_path.resolve()]
        rule = report["physical_work_rule"]
    else:
        if report["steady_sha256"] != state_hash:
            raise ValueError("The saved Hodge arrays must describe this identical state.")
        saved_path = path.with_suffix(".npz")
        if report.get("complete_work_action", False):
            expected, rule = report["sha256"], report["options"]["lower_rule"]
        else:
            expected, rule = report["arrays_sha256"], report["rule"]
    if digest(saved_path) != expected:
        raise ValueError("Changed electric Hodge arrays.")
    with np.load(saved_path) as saved:
        potential = saved["potentials"]
        if "work_checkpoints" in report or report.get("complete_work_action", False):
            if "states" in saved:
                states = saved["states"]
                matches = np.flatnonzero(np.all(states == state[:, None], axis=0))
                if len(matches) != 1 or potential.shape[-1] != 2 * states.shape[1]:
                    raise ValueError(
                        "The Hodge batch must identify one exact state and its CF/DF pair."
                    )
                field = matches[0]
                potential = potential[..., [field, states.shape[1] + field]]
            else:
                np.testing.assert_array_equal(saved["state"], state)
        return (*rule, potential), saved_path


def main():
    """Separate source-inverse, Hodge and physical errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    observer = parser.add_mutually_exclusive_group(required=True)
    observer.add_argument("--paths", type=Path, help="Batched steady_work_checks report.")
    observer.add_argument(
        "--patch-report", type=Path, help="Single-state steady_patch_checks report."
    )
    parser.add_argument("--case", type=int, default=0)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inverse-rule", type=int, nargs=4)
    source.add_argument(
        "--work-reports",
        type=Path,
        nargs="+",
        help="Reuse hash-checked electric Hodge scalars from same-state lower-work or refinement reports.",
    )
    parser.add_argument("--hodge-rules", nargs="+", help="K:M pairs for --inverse-rule.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    if bool(args.inverse_rule) != bool(args.hodge_rules):
        parser.error("Use --hodge-rules with --inverse-rule, not --work-reports.")
    if args.inverse_rule:
        rules = [tuple(map(int, s.split(":"))) for s in args.hodge_rules]
        k, m, nv, order = args.inverse_rule
        if any(len(r) != 2 or min(r) < 1 or k % r[0] or nv <= 2 * r[1] for r in rules):
            parser.error("Use Hodge knots nested in the source rule and resolved Fourier orders.")
    h, geometry, parent = read_steady(args.steady)
    physical, observed_paths = {}, []
    if args.paths is not None:
        paths = json.loads(args.paths.read_text())
        if paths["steady_sha256"][args.case] != parent["sha256"]:
            parser.error("The physical paths must observe this exact state.")
        path_arrays = args.paths.with_suffix(".npz")
        if digest(path_arrays) != paths["arrays_sha256"]:
            parser.error("Changed independent Green observations.")
        with np.load(path_arrays) as saved:
            physical = dict(saved)
        carrier = Path(paths["cases"][-1])
        fine, _, _ = read_steady(carrier)
        np.testing.assert_array_equal(physical["states"][:, args.case], embed_state(h, fine))
        longitudes = paths["paths"]["longitudes"]
        observed_paths = [args.paths, path_arrays, carrier, carrier.with_suffix(".json")]
    else:
        paths = json.loads(args.patch_report.read_text())
        if paths["steady_sha256"] != parent["sha256"] or args.case != 0:
            parser.error("Use the same single state for the patch report.")
        observed_paths = [args.patch_report]
        longitudes = []
        for strip in paths["strips"]:
            path = Path(strip["field_file"])
            if digest(path) != strip["field_sha256"]:
                parser.error("Changed physical patch fields.")
            with np.load(path) as saved:
                table = closed_patch_fields(saved)
            row = strip["rows"][0]
            longitude, leg = row["longitude"], row["leg"]
            prefix = f"closed-v{longitude}-leg{leg}_"
            if prefix + "electric" in physical:
                parser.error("Use one observation rule per physical patch.")
            table["electric"] = table["electric"][..., None]
            physical.update({prefix + key: value for key, value in table.items()})
            observed_paths.append(path)
            longitudes.append(longitude)
        longitudes = sorted(set(longitudes))
    started = perf_counter()
    arrays, records = {}, []
    if args.work_reports:
        prepared = []
        for path in args.work_reports:
            fields, saved_path = read_work_hodge(path, h["steady"], parent["sha256"])
            # Older cubic reports predate the explicit degree field.
            # Reusing arrays must retain their actual scalar basis.
            inverse_degree = json.loads(path.read_text()).get("lower_inverse_degree", 3)
            prepared.append((*fields, inverse_degree))
            observed_paths += [path, saved_path]
    else:
        first = (
            int(h["trial_upper_interface_start"])
            + h["trial_upper_potential_coordinates"].shape[-1]
        )
        samples, arrays["charge"] = sheet_electric_fields(
            h,
            geometry,
            h["steady"][:, None],
            *args.inverse_rule,
            qtest=np.zeros(len(h["steady"]) - first),
        )
        samples = [(c, q, d, n, w, parts.sum(axis=2)) for c, q, d, n, w, _, parts in samples]
        print("Fixed-state lower electric field prepared", flush=True)
        prepared = (
            (
                intervals,
                degree,
                nv,
                order,
                surface_poisson(samples, intervals, degree, nv, source="electric"),
                3,
            )
            for intervals, degree in rules
        )
    for intervals, m, nv, order, coeff, inverse_degree in prepared:
        modal, voltage = closed_voltage_check(
            coeff, geometry, intervals, m, nv, order, degree=inverse_degree
        )
        power = abs(modal[..., 0]) ** 2 / (2 * np.arange(len(modal)) + 1)[:, None]
        power[:, 1:] *= 2
        if nv % 2 == 0:
            power[:, -1] /= 2  # Only an even grid has a Nyquist bin.
        voltage["flux_times_voltage_Fourier_rms_V"] = np.sqrt(power.sum(axis=0)).tolist()
        key = f"k{intervals}-m{m}"
        arrays[key + "_hodge"] = coeff
        arrays[key + "_voltage_moments"] = modal
        cutoff = int(h["trial_lower_interface_longitude_degree"])
        orders = np.r_[0, np.arange(1, m + 1), np.arange(1, m + 1)]
        # Split psi, not physical Fourier components after geometry.
        split = np.repeat(coeff, 2, axis=-1)
        split[:, orders > cutoff, 2] = 0
        split[:, orders <= cutoff, 3] = 0
        rows = []
        for longitude in longitudes:
            parts, corners = [], []
            for leg in (0, 1):
                prefix = f"closed-v{longitude}-leg{leg}_"
                table = {
                    name.removeprefix(prefix): a
                    for name, a in physical.items()
                    if name.startswith(prefix)
                }
                _, cf, df = hodge_fields(split, table, intervals, m, degree=inverse_degree)
                # Synthesize both parts; do not fit the remainder.
                values = np.concatenate(
                    (
                        cf[..., :1],
                        df.sum(axis=-1, keepdims=True),
                        df,
                        table["electric"][..., [args.case]],
                    ),
                    axis=-1,
                )
                a, v = table["labels"][:, :2].T
                masks = (v == v.min(), v == v.max(), a == a.min(), a == a.max())
                if leg == 0:
                    corners = gradient_edge_voltages(
                        coeff,
                        geometry,
                        INNER + (OUTER - INNER) * np.sin([a.min(), a.max()]) ** 2,
                        [v.min(), v.max()],
                        intervals,
                        m,
                        inverse_degree=inverse_degree,
                        loop_oriented=args.paths is None,
                    )
                parts.append(
                    np.array(
                        [
                            UNIT * np.einsum("pcf,pc->f", values[mask], table["tangent"][mask])
                            for mask in masks
                        ]
                    )
                )
            for edge, (cf, df, retained, omitted, direct) in enumerate(parts[0] - parts[1]):
                rows.append(
                    dict(
                        longitude=longitude,
                        edge=edge,
                        CF_V=cf,
                        CF_endpoint_V=float(corners[0, edge] - corners[1, edge]),
                        DF_V=df,
                        DF_retained_psi_longitude_V=retained,
                        DF_unretained_psi_longitude_V=omitted,
                        direct_V=direct,
                        reconstruction_error_V=cf + df - direct,
                    )
                )
        records.append(
            dict(
                rule=[intervals, m],
                inverse_degree=inverse_degree,
                longitude_count=nv,
                quadrature_order=order,
                closed_voltage=voltage,
                ribbons=rows,
                physical_potential_longitude_cutoff=cutoff,
                path_orientation="increasing_coordinates" if args.paths else "positive_patch_loop",
            )
        )
        print(key, json.dumps(rows[-1]), flush=True)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    dependencies = [
        args.steady,
        *observed_paths,
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("closed_hodge_check.py"),
        Path(__file__).with_name("circuit_sheet_work.py"),
        Path(__file__).with_name("steady_work_checks.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        steady_sha256=parent["sha256"],
        options={
            k: str(v)
            if isinstance(v, Path)
            else [str(p) for p in v]
            if k == "work_reports" and v
            else v
            for k, v in vars(args).items()
        },
        records=records,
        elapsed_seconds=perf_counter() - started,
        provenance={str(p): digest(p) for p in dependencies},
        executed_source={str(p): p.read_text() for p in dependencies if p.suffix == ".py"},
        arrays_sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
