"""Check interface transmission on the saved conforming IGRF trajectory.

Evaluate the exact scalar/source interpolants used by the boundary work,
not the earlier direct-Green trial. Approach each interface from both
sides. Report finite-distance errors without extrapolation, clipping,
or modifying the state. These are necessary interface conditions, not
an independent full-volume Faraday or energy validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_potential_gradient,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import drive_amplitude, source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_jacobian,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def paired_table(geometry, angles, longitudes, *, lower):
    """Approach one physical interface from its neighbouring charts.

    Lower layout: (region, leg, distance, longitude). Upper layout:
    (leg, distance, longitude). All probes are off degenerate charts.
    """
    blocks, jacobians = [], []
    for region in ("closed", "cap") if lower else ("cap",):
        a = np.pi / 2 - angles if region == "closed" else angles
        angle, longitude = np.meshgrid(a, longitudes, indexing="ij")
        labels = np.column_stack((angle.ravel(), longitude.ravel(), np.full(angle.size, lower)))
        points, jacobian = tube_jacobian(geometry[region], labels)
        for leg in (0, 1):
            blocks.append(
                dict(
                    points=points[:, leg],
                    labels=labels,
                    region=np.full(len(labels), region == "cap"),
                    leg=np.full(len(labels), leg),
                )
            )
            jacobians.append(jacobian[:, :, leg])
    return {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}, np.concatenate(
        jacobians
    )


def main():
    """Measure the unchanged trajectory's interface traces."""
    from experiments.igrf.boundary_geometry import cap_current_modes, potential_boundary_modes
    from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--angles", type=float, nargs="+", default=[0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125]
    )
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument(
        "--upper-source-order",
        type=int,
        help="Compare freshly integrated upper sources with the saved interpolant. This is a source-accuracy control, not a re-solve.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite interface evidence.")
    angles = np.asarray(args.angles)
    if np.any((angles <= 0) | (angles >= np.pi / 2)) or args.longitudes < 2:
        parser.error("Use interior angles and at least two longitudes.")
    record = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"]:
        parser.error("Changed trajectory.")
    steady_path = Path(record["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    paths = [steady_path, Path(options["geometry"])]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    for key in ("upper", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed boundary source: {path}")
        paths.append(path)
    # The trajectory owns its lower scalar values, slopes and traces.
    # Do not inflate its dense H/D matrices merely to evaluate fields.
    with np.load(args.history) as saved:
        names = ("state", "rate", "times", "coordinates", "cap_coordinates")
        h = {k: saved[k] for k in saved.files if k in names or k.startswith("trial_")}
        h.update(read_lower_scalar_sources(saved))
    if "lower_current_values" not in h or not str(h["lower_lifting_interpolation"]).startswith(
        "conforming-"
    ):
        parser.error("This check requires the conforming current and lifting scalars.")
    geometry = load_tube_geometry(options["geometry"])
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    base = h["coordinates"].shape[1]
    closed = (options["closed_degree"] + 1) * (2 * options["closed_longitude_degree"] + 1) - 100
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    current = amplitudes[first:]
    raw = h["coordinates"] @ current[:base]
    nt, fields = len(h["times"]), amplitudes.shape[1]
    longitude = np.arange(args.longitudes) * 2 * np.pi / args.longitudes
    field, results = igrf_snapshot(), []
    drive = np.r_[drive_amplitude(h["times"]), np.zeros(nt)]
    for lower in (True, False):
        table, jacobian = paired_table(geometry, angles, longitude, lower=lower)
        n = table["points"] / (INNER if lower else OUTER)
        if lower:
            cf, grid, parameters = lower_scalar_source(h, {}, kind="current", amplitudes=current)
            load = interpolate_lower_potential_gradient(cf, grid, table, jacobian, **parameters)
            cf_load = load.copy()
            chi, grid, parameters = lower_scalar_source(h, {}, amplitudes=current[:base])
            gradient = interpolate_lower_potential_gradient(
                chi, grid, table, jacobian, **parameters
            )
            tied_load = np.cross(n[..., None], gradient, axis=1)
            load += tied_load
            free = amplitudes[:lc]
        else:
            with np.load(options["upper"]) as source:
                load = upper_boundary_source_field(source) @ raw
                q, nv = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
            with np.load(options["cap_current_sources"]) as cap:
                load += cap["upper_cap_current"] @ current[base + closed :]
            load = interpolate_upper_sources(
                load.reshape(2, q, nv, 3, fields), np.sin(angles), args.longitudes
            ).reshape(-1, 3, fields)
            if args.upper_source_order is not None:
                table["curl_free_current"] = upper_curl_free_current_array(
                    geometry,
                    table,
                    order=args.upper_source_order,
                    radial_degree=3,
                    longitude_degree=12,
                )
                table["upper_potential"], _ = grazing_potential_array(
                    tube_sheet_geometry(geometry["cap"]),
                    table["points"],
                    longitude_degree=12,
                    probe_longitudes=longitude,
                )
                direct = upper_boundary_source_field(table) @ raw
                direct += (
                    cap_current_modes(
                        geometry,
                        table,
                        h["cap_coordinates"],
                        source_order=args.upper_source_order,
                        longitude_degree=options["cap_longitude_degree"],
                        lower=False,
                    )
                    @ current[base + closed :]
                )
                print("Maximum upper source change", float(np.max(abs(direct - load))), flush=True)
                load = direct
            free = amplitudes[lc:first]
        # Keep temporary harmonic/regional arrays bounded. This is the
        # same free potential and derivative as the saved work form.
        free_load = np.empty_like(load)
        for start in range(0, len(n), 128):
            select = slice(start, start + 128)
            part = {k: v[select] for k, v in table.items()}
            free_load[select] = potential_boundary_modes(
                trial, geometry, part, h["trial_projection"], lower=lower, amplitudes=free
            )
        load += free_load
        K, electric, forcing = boundary_electric(
            field, table["points"], load, sheet_current=load if lower else None
        )
        electric += forcing[..., None] * drive
        B0 = field(table["points"])[0]
        b0 = B0 / np.linalg.norm(B0, axis=1)[:, None]
        ideality = np.einsum("pc,pcf->pf", b0, electric)
        seam_labels = np.column_stack(
            (np.zeros_like(longitude), longitude, np.full_like(longitude, lower))
        )
        seam, seam_jac = tube_jacobian(geometry["cap"], seam_labels)
        tangent = seam_jac[:, 1]
        length = np.linalg.norm(tangent, axis=-1)
        tangent /= length[..., None]
        shape = (
            (2, 2, len(angles), len(longitude), 3, fields)
            if lower
            else (2, len(angles), len(longitude), 3, fields)
        )
        electric = electric.reshape(shape)
        points = table["points"].reshape(shape[:-1])
        loads = K.reshape(shape)
        pairs = range(2) if lower else (None,)
        for leg in pairs:
            pair = electric[:, leg] if lower else electric
            pair_points = points[:, leg] if lower else points
            t = tangent[:, leg if lower else 0]
            along = np.einsum("vc,savcf->savf", t, pair)
            jump = along[1] - along[0]
            scale = np.max(np.linalg.norm(pair, axis=-2), axis=(0, 1, 2))
            distance = np.linalg.norm(pair_points[1] - pair_points[0], axis=-1)
            row = dict(
                lower=lower,
                leg=leg,
                distance_between_traces=distance.tolist(),
                electric_along_curve=along.tolist(),
                electric_jump=jump.tolist(),
                electric_scale=scale.tolist(),
                max_jump_by_angle=np.max(abs(jump), axis=1).tolist(),
            )
            if lower:
                components = {}
                for name, value in (
                    ("current", cf_load),
                    ("tied_potential", tied_load),
                    ("free_potential", free_load),
                ):
                    part_e = boundary_electric(field, table["points"], value, sheet_current=value)[
                        1
                    ].reshape(shape)[:, leg]
                    components[name] = np.einsum("vc,avcf->avf", t, part_e[1] - part_e[0]).tolist()
                row["electric_jump_components"] = components
                # nu points from the closed region into the cap.
                normal = seam[:, leg] / INNER
                nu = np.cross(t, normal)
                nu *= np.sign(np.einsum("vc,vc->v", nu, pair_points[1, 0] - seam[:, leg]))[:, None]
                current_jump = np.einsum("vc,avcf->avf", nu, loads[1, leg] - loads[0, leg])
                sheet = tube_sheet_geometry(geometry["cap"])
                flux = (np.exp(1j * longitude[:, None] * sheet["orders"]) @ sheet["flux"]).real
                sigma = (
                    source_profile("sheet", np.full_like(longitude, OUTER), longitude, 3, 12)
                    @ raw[-50:].reshape(2, 25, fields)[leg]
                )
                endpoint_flux = (
                    (1 if leg == 0 else -1) * flux[:, None] * sigma / length[:, leg, None]
                )
                row.update(
                    current_normal_jump=current_jump.tolist(),
                    sheet_endpoint_flux=endpoint_flux.tolist(),
                    current_balance_defect=(current_jump + endpoint_flux).tolist(),
                    max_current_balance_defect_by_angle=np.max(
                        abs(current_jump + endpoint_flux), axis=1
                    ).tolist(),
                )
            results.append(row)
            nonzero = np.r_[np.arange(nt), np.arange(nt + 1, fields)]
            print(
                "Interface",
                "lower" if lower else "upper",
                leg,
                "max scaled electric differences",
                np.max(np.max(abs(jump[..., nonzero]), axis=1) / scale[nonzero], axis=1).tolist(),
                flush=True,
            )
        print("Maximum absolute ideality defect", float(np.max(abs(ideality))), flush=True)
        results[-1]["maximum_absolute_ideality_defect"] = float(np.max(abs(ideality)))
    paths += [
        args.history,
        args.history.with_suffix(".json"),
        Path(__file__),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                upper_source_order=args.upper_source_order,
                times=h["times"].tolist(),
                angles=angles.tolist(),
                apex_longitudes=longitude.tolist(),
                field_columns="Total E at saved times, then homogeneous boundary response to saved magnetic ODE rates (not dE/dt).",
                interfaces=results,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
