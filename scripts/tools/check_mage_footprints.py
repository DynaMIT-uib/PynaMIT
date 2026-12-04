"""Check native regional histories against fixed-width Faraday tests.

Read the experimental continuous-current/regional-potential checkpoint,
not a production Simulation result. Integrate the actual sheet electric
law, including both current sheets and analytic singular tails. Refine
the normal trace independently of the state and the electric quadrature.
No evolution, fitting, smoothing or boundary-law change is performed.
With --startup-integrals, use the exact affine time integrals saved by
check_mage_startup and test delta Br+curl_S(integral E dt), in tesla.
The sheet law is fixed within that held interval; the time integral
therefore commutes with its linear field reconstruction.

The reported finite set of weak tests is not a bound on a complete
Faraday residual norm. The two total solutions must be checked before
their difference; shared defects can cancel in the correction. Check all
saved times and both rate limits at interior input knots. The magnetic
state is continuous there; its rate changes by the saved forcing jump.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import prepare_current_layer_field
from scripts.tools.check_normal_trace import (
    footprint_test_grid,
    footprint_weak_faraday,
    sheet_electric_field,
)
from scripts.tools.check_regional_traces import regional_potential_traces

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.ionospheric_closure import conductance_to_resistance


def history_samples(saved, key, time_indices=None):
    """Read states and both held-input rate limits without evolving.

    The regional checkpoint stores xdot=A*x+forcing[:, interval], with
    right-held rates at interior knots and the last interval's left
    rate at the final endpoint. ``forcing`` already includes the inverse
    magnetic metric. Its (coordinate,input) array may be shared by the
    loads, or (coordinate,input,load) may retain different load maps.
    Thus the missing
    left rate is right_rate+forcing[:, previous]-forcing[:, current].
    Do not difference saved states or interpolate across a forcing jump.

    Return sample metadata and (coordinate,sample,reference/response)
    arrays. Negative time indices follow Python indexing; by default
    retain every saved time. This is an experimental checkpoint reader,
    not a general SimulationResults interface.
    """
    times, inputs = np.asarray(saved["times"]), np.asarray(saved["input/time_seconds"])
    if (
        times.ndim != 1
        or not times.size
        or inputs.ndim != 1
        or inputs.size < 2
        or not np.isfinite(times).all()
        or not np.isfinite(inputs).all()
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(inputs) <= 0)
        or times[0] < inputs[0]
        or times[-1] > inputs[-1]
    ):
        raise ValueError("Use increasing finite saved times within the held-input history.")
    indices = np.arange(times.size)
    if time_indices is not None:
        indices = indices[np.asarray(time_indices, dtype=int)]
        if np.unique(indices).size != indices.size:
            raise ValueError("Select each saved time at most once.")
        indices.sort()
    states = np.stack([saved[key + name] for name in ("reference", "response")], axis=-1)
    rates = np.stack([saved[key + name + "_rate"] for name in ("reference", "response")], axis=-1)
    forcing = np.asarray(saved[key + "forcing"])
    if forcing.ndim == 2:
        forcing = forcing[..., None]
    if (
        states.ndim != 3
        or states.shape[1] != times.size
        or rates.shape != states.shape
        or forcing.shape
        not in ((states.shape[0], inputs.size, 1), (states.shape[0], inputs.size, 2))
    ):
        raise ValueError("Saved states, rates and state-space forcing have incompatible shapes.")
    samples, columns, selected_rates = [], [], []
    for i in indices:
        time = times[i]
        interval = min(np.searchsorted(inputs, time, side="right") - 1, inputs.size - 2)
        interior_knot = interval > 0 and time == inputs[interval]
        default_side = "interior"
        if time == inputs[0]:
            default_side = "right"
        elif time == inputs[-1]:
            default_side = "left"
        for side in ("left", "right") if interior_knot else (default_side,):
            left = interior_knot and side == "left"
            columns.append(i)
            rate = rates[:, i]
            if left:
                rate = rate + (forcing[:, interval - 1] - forcing[:, interval])
            selected_rates.append(rate)
            samples.append(
                dict(
                    history_index=int(i),
                    time_seconds=float(time),
                    rate_side=side,
                    input_interval_index=int(interval - left),
                )
            )
    return samples, states[:, columns], np.stack(selected_rates, axis=1)


def startup_samples(saved, key, replay, *, integrated=True):
    """Read exact affine samples for an unchanged startup.

    Both spatial audits use this boundary: integral(x) supplies the
    sheet electric integral, while delta(x) supplies the magnetic
    change. With integrated=False, use the saved states and rates
    instead. Keep the zero offset and both total solutions; the initial
    rate is the new load's right limit, not a differenced state.
    """
    # Older startup replays describe only interval zero. New files
    # explicitly name the knot; do not assume a later replay is startup.
    interval = int(replay.get("input_interval_index", 0))
    inputs = saved["input/time_seconds"]
    if not 0 <= interval < inputs.size - 1:
        raise ValueError("The replay must name an existing input interval.")
    start = np.searchsorted(saved["times"], inputs[interval])
    if start == saved["times"].size or saved["times"][start] != inputs[interval]:
        raise ValueError("The checkpoint must contain the replay's initial state.")
    initial = np.stack(
        (saved[key + "reference"][:, start], saved[key + "response"][:, start]), axis=-1
    )
    if json.loads(str(replay["source_metadata_json"])) != json.loads(
        str(saved["assembly_metadata_json"])
    ) or not np.array_equal(replay["initial"], initial):
        raise ValueError("Startup integrals must belong to this unchanged checkpoint.")
    offsets = replay["offsets"]
    if (
        not np.isfinite(offsets).all()
        or offsets[0] != 0
        or np.any(np.diff(offsets) <= 0)
        or offsets[-1] > inputs[interval + 1] - inputs[interval]
    ):
        raise ValueError("Replay offsets must increase from zero within the selected interval.")
    electric, magnetic = (
        (replay["integrals"], replay["changes"])
        if integrated
        else (replay["states"], replay["rates"])
    )
    if electric.shape != initial.shape[:1] + (offsets.size, 2) or magnetic.shape != electric.shape:
        raise ValueError("Startup arrays must retain coordinate/time/load axes.")
    samples = []
    for t in offsets:
        side = "interior"
        if integrated:
            side = "integrated"
        elif t == 0:
            side = "right"
        elif t == inputs[interval + 1] - inputs[interval]:
            side = "left"
        samples.append(
            dict(
                offset_seconds=float(t),
                time_seconds=float(inputs[interval] + t),
                rate_side=side,
                input_interval_index=interval,
            )
        )
    return samples, electric, magnetic


def main():
    """Evaluate a saved history without changing its physical inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--startup-integrals", type=Path, help="Startup replay NPZ, not a rate history."
    )
    parser.add_argument("--normal-degrees", type=int, nargs="+", default=[1536, 3072])
    parser.add_argument("--normal-order", type=int, default=4096)
    parser.add_argument(
        "--boundary-table",
        type=Path,
        help="Evaluation-only boundary reconstruction in the SAME current coordinates.",
    )
    parser.add_argument(
        "--boundary-field-degree",
        type=int,
        help="Evaluation-only current-field cutoff within the saved boundary table; no re-solve.",
    )
    parser.add_argument("--quadrature-orders", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--half-widths", type=float, nargs="+", default=[2.0, 5.0])
    parser.add_argument(
        "--extra-colatitudes",
        type=float,
        nargs="+",
        default=[],
        help="Additional fixed latitude-band centres in degrees, besides both footprints.",
    )
    parser.add_argument(
        "--time-indices",
        type=int,
        nargs="+",
        help="Saved time indices; default all, -1 for final.",
    )
    parser.add_argument(
        "--quadrature-coordinate", choices=("cosine", "sqrt-distance"), default="sqrt-distance"
    )
    args = parser.parse_args()
    started = perf_counter()
    if min(args.normal_degrees) < 1 or min(args.quadrature_orders) < 1:
        parser.error("Normal degrees and quadrature orders must be positive.")
    with np.load(args.checkpoint) as saved:
        meta = json.loads(str(saved["assembly_metadata_json"]))
        settings, native = meta["settings"], meta["native"]
        if settings["conductance_contrast"][1] != 0:
            raise NotImplementedError("This longitude quadrature requires an axisymmetric load.")
        if settings["trace_space"] != "regional" or any(
            name in saved for name in ("state_embedding", "current_embedding", "inner_log/P")
        ):
            raise NotImplementedError(
                "This audit needs the untransformed regional state ordering."
            )
        key = str(settings["inner_degree"]) + "/"
        if args.startup_integrals is None:
            samples, electric_coordinates, magnetic_coordinates = history_samples(
                saved, key, args.time_indices
            )
        else:
            if args.time_indices is not None:
                parser.error("Startup integrals use their own offsets; omit --time-indices.")
            with np.load(args.startup_integrals) as replay:
                samples, electric_coordinates, magnetic_coordinates = startup_samples(
                    saved, key, replay
                )
        # Apply each spatial matrix once to all samples and both loads.
        electric_coordinates = electric_coordinates.reshape(electric_coordinates.shape[0], -1)
        magnetic_coordinates = magnetic_coordinates.reshape(magnetic_coordinates.shape[0], -1)
        Pu, Pv = saved[key + "Pu"], saved[key + "Pv"]
        closed_embedding = saved["closed_embedding"] if "closed_embedding" in saved else None
        inputs = saved["input/time_seconds"]
        digest = hashlib.sha256()
        for name in sorted(name for name in saved.files if name.startswith("input/")):
            values = saved[name]
            digest.update(f"{name}:{values.dtype}:{values.shape}".encode())
            digest.update(values.tobytes())
    a, R, moment = (
        native[name] for name in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3")
    )
    nu, nv = Pu.shape[1], Pv.shape[1]
    m = meta["longitude_order"]
    continuation = SHBasis(settings["continuation"], m)
    if min(args.normal_degrees) < continuation.max_degree:
        parser.error("Normal degrees must retain the saved smooth image continuation.")
    # The free Newton trace has multiplier n(n+1)/(2n+1). The finite
    # gap adds rapidly decaying images and the upper potential trace.
    n = np.asarray(continuation.n)
    image = (n * n / (2 * n + 1) * (a / R) ** (2 * n + 1))[:, None] * (
        Pu @ magnetic_coordinates[:nu]
    )
    image -= (n * (a / R) ** (n - 1))[:, None] * (Pv @ magnetic_coordinates[-nv:])
    del Pu, Pv
    basis = SHBasis(max(args.normal_degrees), m)
    P, gradient, _, _, _ = regional_potential_traces(
        basis,
        settings["inner_degree"],
        cap_degree=settings["cap_degree"],
        cap_coordinates=settings.get("cap_coordinates", "integrated"),
        closed_coordinates=settings.get("closed_coordinates", "integrated"),
        inner_radius=a,
        outer_radius=R,
        energy_degree=basis.max_degree,
        quadrature_order=args.normal_order,
        closed_embedding=closed_embedding,
    )
    n = np.asarray(basis.n)
    normal = (n * (n + 1) / (2 * n + 1))[:, None] * (P @ magnetic_coordinates[:nu])
    normal[n <= continuation.max_degree] += image
    del P
    normal_evaluations = [
        (SHBasis(degree, m), normal[basis.n <= degree]) for degree in args.normal_degrees
    ]
    currents = DipoleCurrentBasis(
        meta["current_degree"], m, inner_radius=a, outer_radius=R, dipole_moment=moment
    )
    g = settings["grazing_order"]
    grazing_orders = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    table_path = Path(
        meta["inner_boundary_refinement"]["table"]
        if "inner_boundary_refinement" in meta
        else settings["boundary_table"]
    )
    source_order = meta.get("boundary_source_order", meta["current_source_order"])
    reconstruction = meta.get("current_reconstruction", {"method": "harmonic"})
    boundary_method = meta.get("current_boundary_field", reconstruction["method"])
    if boundary_method == "layers":
        if args.boundary_table is not None or args.boundary_field_degree is not None:
            parser.error("Layer checkpoints do not use boundary harmonic tables.")
        current_field = prepare_current_layer_field(
            currents,
            grazing_orders=grazing_orders,
            **{key: value for key, value in reconstruction.items() if key != "method"},
        )
        table_path = table_degree = field_degree = source_order = None
    elif boundary_method == "harmonic":
        if args.boundary_table is not None:
            table_path = args.boundary_table
        with np.load(table_path) as table:
            if args.boundary_table is not None:
                if (
                    not np.array_equal(
                        [
                            table[name]
                            for name in ("inner_radius", "outer_radius", "dipole_moment")
                        ],
                        [a, R, moment],
                    )
                    or int(table["current_degree"]) != currents.degree
                    or int(table["max_order"]) != m
                    or str(table["current_coordinates"]) != currents.coordinate_convention
                ):
                    raise ValueError(
                        "A boundary refinement must preserve geometry and current coordinates."
                    )
                source_order = int(table["source_order"])
            table_basis = SHBasis(int(table["degree"]), m)
            table_degree = table_basis.max_degree
            field_degree = (
                table_degree if args.boundary_field_degree is None else args.boundary_field_degree
            )
            if not max(1, m) <= field_degree <= table_degree:
                parser.error(
                    "The boundary cutoff must resolve longitude and lie within the table."
                )
            tangential = table["tangential"][:, table_basis.n <= field_degree]
            if "current_indices" in table:
                indices = table["current_indices"]
                missing = np.setdiff1d(np.arange(currents.coefficient_count), indices)
                if np.any(electric_coordinates[nu + missing]):
                    raise ValueError("The boundary table omits nonzero history currents.")
                expanded = np.zeros(
                    (2, SHBasis(field_degree, m).coefficient_count, currents.coefficient_count)
                )
                expanded[..., indices] = tangential
                tangential = expanded
            current_field = prepare_current_boundary_field(
                currents,
                SHBasis(field_degree, m),
                tangential,
                quadrature_order=source_order,
                grazing_orders=grazing_orders,
                singularities=True,
                current_map=as_linear_map(electric_coordinates[nu:-nv]),
            )
    else:
        raise ValueError("Unknown saved current reconstruction.")
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][name] for name in ("reference", "response")]).T
    )
    etaP, etaH = np.tile(etaP, len(samples)), np.tile(etaH, len(samples))
    report = dict(
        completed=False,
        checkpoint=str(args.checkpoint.resolve()),
        source_metadata=meta,
        input_sha256=digest.hexdigest(),
        samples=samples,
        input_times_seconds=inputs.tolist(),
        measurement_axes=["test", "sample", "state"],
        boundary_table=None if table_path is None else str(table_path.resolve()),
        current_reconstruction=reconstruction,
        boundary_source_order=source_order,
        boundary_table_degree=table_degree,
        boundary_field_degree=field_degree,
        normal_degrees=args.normal_degrees,
        normal_projection_order=args.normal_order,
        quadrature_coordinate=args.quadrature_coordinate,
        normal_image_degree=continuation.max_degree,
        extra_colatitudes_degrees=args.extra_colatitudes,
        balance="time-integrated" if args.startup_integrals is not None else "instantaneous",
        units="T" if args.startup_integrals is not None else "T/s",
        states=["reference", "response", "correction"],
        meaning="Fixed-width signed weak Faraday tests; no solve, filtering or complete tail bound.",
        checks=[],
    )
    print("Prepared native footprint audit", perf_counter() - started, flush=True)
    for width in args.half_widths:
        for order in args.quadrature_orders:
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=m,
                quadrature_order=order,
                band_half_width_degrees=width,
                coordinate=args.quadrature_coordinate,
                extra_colatitudes=args.extra_colatitudes,
            )
            # Both test functions and their derivatives vanish outside
            # these fixed bands. Do not evaluate unused physical fields.
            theta = np.deg2rad(grid.theta)
            centre, band = np.arcsin(np.sqrt(a / R)), np.deg2rad(width)
            centres = np.r_[centre, np.pi - centre, np.deg2rad(args.extra_colatitudes)]
            inside = np.any(abs(theta[:, None] - centres) < band, axis=1)
            grid = SphericalGrid(
                theta=grid.theta[inside],
                phi=grid.phi[inside],
                area_weights=grid.area_weights[inside],
            )
            electric, normal_rates = [], []
            for start in range(0, grid.size, 128):
                points = SphericalGrid(
                    theta=grid.theta[start : start + 128], phi=grid.phi[start : start + 128]
                )
                B = (
                    current_field(points, a).to_array()
                    if boundary_method == "harmonic"
                    else current_field(points, a)(electric_coordinates[nu:-nv])
                )
                jump = B[1:] - gradient(points) @ electric_coordinates[:nu]
                K = np.stack((-jump[1], jump[0])) / MU0
                E = sheet_electric_field(points, K, moment, etaP, etaH)
                th, ph = np.deg2rad(points.theta), np.deg2rad(points.phi)
                latitude, longitude = settings["conductance_contrast"]
                profile = 1 + latitude * np.cos(th) + longitude * np.sin(th) * np.cos(ph)
                E[..., 1::2] /= profile[:, None]
                electric.append(E)
                values = []
                for normal_basis, coefficients in normal_evaluations:
                    values.append(
                        normal_basis.scalar_evaluation_operator(points, persist=False)(
                            coefficients
                        )
                    )
                normal_rates.append(np.stack(values, axis=-1))
            electric = np.concatenate(electric, axis=1)
            normal_rates = np.concatenate(normal_rates, axis=0)
            for i, degree in enumerate(args.normal_degrees):
                labels, residual, rate, curl = footprint_weak_faraday(
                    grid,
                    normal_rates[..., i],
                    electric,
                    inner_radius=a,
                    outer_radius=R,
                    max_order=m,
                    band_half_width_degrees=width,
                    extra_colatitudes=args.extra_colatitudes,
                )
                residual, rate, curl = (
                    v.reshape(len(labels), len(samples), 2) for v in (residual, rate, curl)
                )
                residual, rate, curl = (
                    np.concatenate((v, v[..., 1:] - v[..., :1]), axis=-1)
                    for v in (residual, rate, curl)
                )
                item = dict(
                    half_width_degrees=width,
                    quadrature_order=order,
                    normal_degree=degree,
                    labels=labels,
                    residual_norm=np.linalg.norm(residual, axis=0).tolist(),
                    curl_norm=np.linalg.norm(curl, axis=0).tolist(),
                )
                if args.startup_integrals is None:
                    item.update(
                        residual_T_s=residual.tolist(),
                        normal_rate_T_s=rate.tolist(),
                        curl_T_s=curl.tolist(),
                        max_abs_residual_T_s=abs(residual).max(axis=0).tolist(),
                        normal_rate_norm=np.linalg.norm(rate, axis=0).tolist(),
                    )
                else:
                    item.update(
                        residual_T=residual.tolist(),
                        normal_change_T=rate.tolist(),
                        integrated_curl_T=curl.tolist(),
                        max_abs_residual_T=abs(residual).max(axis=0).tolist(),
                        normal_change_norm=np.linalg.norm(rate, axis=0).tolist(),
                    )
                report["checks"].append(item)
                print(
                    width,
                    order,
                    degree,
                    abs(residual).max(axis=(0, 1)).tolist(),
                    "seconds",
                    perf_counter() - started,
                    flush=True,
                )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["completed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
