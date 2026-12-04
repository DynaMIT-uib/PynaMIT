"""Integrate lower-jump energy in the physical boundary trial.

Use the scalar Green form, not an extra harmonic tail or a fitted
penalty. Analytically separate the retained native harmonics; integrate
the actual regional/current-lifting remainder and its harmonic cross
terms. Current-tied lower potentials are included on both matrix axes.
Upper reflection, upper potentials, current self-energy and the
potential/current pairings retain their independently prepared moments.

This is a quadrature experiment, NOT a validated replacement matrix.
In particular Taylor-subtracted product quadrature need not be positive
at insufficient resolution. Save its spectrum and do not repair it.
Independent source-conforming quadrature and matched-trajectory checks
are needed before accepting any resulting evolution.
"""

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import kompe
import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_traces, lower_surface_jacobian
from experiments.igrf.scalar_sources import lower_lifting_columns, lower_scalar_source
from experiments.igrf.spectral_energy import magnetic_energy
from kompe import SHBasis
from kompe.math import LinearMap
from scipy.spatial import cKDTree
from scipy.special import betainc
from scripts.tools.check_igrf_boundary_field import endpoint_panels, endpoint_rule
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
    interpolate_lower_sources,
    lower_potential_endpoints,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    scalar_jump_energy,
    scalar_jump_normal_field,
)
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_source_solve import chart_quadrature, energy_check, spherical_arrays
from scripts.tools.check_igrf_tube_field import lower_surface_offset, tube_jacobian


def harmonic_split_gram(coefficients, degrees, remainder_moments, remainder_gram, active):
    """Exact H(p+r), with p harmonic and r evaluated without projection.

    Moments are physical integrals of Y*r (not harmonic coefficients).
    Only active columns have a nonzero remainder. The cross term is
    measured, not assumed zero because p resembles a projection.
    """
    ell = np.asarray(degrees)
    multiplier = ell * (ell + 1) / (INNER * (2 * ell + 1))
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    gram = coefficients.T @ ((norm * multiplier)[:, None] * coefficients)
    cross = coefficients.T @ (multiplier[:, None] * remainder_moments)
    gram[:, active] += cross
    gram[active, :] += cross.T
    gram[np.ix_(active, active)] += remainder_gram
    return gram


def lower_remainder_moments(h, geometry, source, *, order, longitudes):
    """Integrate smooth harmonic cross terms separately from the kernel.

    A rule adequate for the singular remainder energy need not resolve
    its products with every native harmonic. These are ordinary surface
    moments of the SAME scalar remainder, not fitted Faraday rows.
    Remove scalar gauges before summation and keep all lifting columns.
    """
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    degree = int(trial["lower_potential_degree"])
    basis = SHBasis(degree, degree, legendre_method="scipy")
    size = basis.coefficient_count
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    active = np.r_[np.arange(size, lc), first + np.arange(h["coordinates"].shape[1])]
    ell = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
    polynomial = h["lower_jump"][ell <= degree][:, active]
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=h.get("lower_source_breakpoints", ()),
    )
    conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
    if conforming:
        scalar_source, source, interpolation = lower_scalar_source(h, source)
    else:
        scalar_source = source["footprint_potential"][:, 3] @ h["lifting"]
    lifting = None if conforming else interpolate_lower_sources(scalar_source, source, rule)
    moments = np.zeros((size, len(active)))
    harmonic_mean, scalar_mean = np.zeros(size), np.zeros(len(active))
    for start in range(0, len(rule["points"]), 256):
        part = slice(start, start + 256)
        table = {k: v[part] for k, v in rule.items()}
        free = lower_potential_traces(
            trial, geometry, table, trial["projection"], include_gradient=False
        )[0]
        Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
        tied = (
            evaluate_lower_source_interpolant(
                scalar_source,
                source,
                table["labels"],
                table["region"],
                table["leg"],
                **interpolation,
            )
            if conforming
            else lifting[part]
        )
        scalar = np.column_stack((free[:, size:], tied)) - Y @ polynomial
        if start == 0:
            origin = scalar[0].copy()
        scalar -= origin
        weighted = table["weights"][:, None] * scalar
        moments += Y.T @ weighted
        scalar_mean += weighted.sum(axis=0)
        harmonic_mean += table["weights"] @ Y
    moments -= np.outer(harmonic_mean, scalar_mean / rule["weights"].sum())
    return moments


def longitude_partition(difference, extent):
    """Near-rule weight; the distant rule uses exactly its complement.

    A C5 transition preserves high-order periodic quadrature. A hard
    cell cut would reduce the distant longitude sum to midpoint order.
    This partitions an integral, not the physical Green kernel.
    """
    if extent == np.pi:
        return np.ones_like(difference)
    distance = abs((difference + np.pi) % (2 * np.pi) - np.pi)
    t = np.clip(2 * distance / extent - 1, 0, 1)
    return betainc(6, 6, 1 - t)


def surface_green_action(
    geometry,
    rule,
    values,
    gradient,
    evaluate,
    *,
    intervals,
    order,
    observation_indices=None,
    radial_breakpoints=(),
    checkpoint_dir=None,
    kind="normal",
):
    """Integrate near and distant parts of the same physical kernel.

    Select source panels by physical distance and size, not adjacency
    in the degenerate footprint coordinate. A smooth longitude weight
    transfers the near interaction to source-aligned Duffy quadrature;
    its exact complement stays on the ordinary periodic source rule.
    Transverse joins already have separate Gauss rules. No kernel is
    softened and no coincident source integral is omitted.
    At a footprint, also grade the neighbouring chart to the actual
    observation/interface separation. A panel without a coincident
    source can still contain a nearly singular integral.
    kind='normal' evaluates the Taylor-subtracted scalar normal field;
    kind='single-layer' evaluates integral(values / (4*pi*distance))
    independently on each flattened field/component column. The latter
    needs no gradient subtraction. Both use the same physical panels.
    This extra grading belongs to the vertex triangles, not their
    smooth distant longitude rectangles. Physical scalar joins keep
    their separate source panels throughout.

    evaluate(table) returns the SAME physical scalar fields as values,
    as an array, LinearMap or tuple of column blocks, without
    interpolating the free potentials.
    A map can integrate source columns before expanding point values.
    Arbitrary scalar gauges
    must be identical in both. This returns an action, not a repaired
    energy matrix; reciprocity and flux are independent diagnostics.
    observation_indices restricts evaluation to selected rule points,
    while retaining the whole source rule and its physical field.
    checkpoint_dir stores completed longitude blocks. Its caller must
    verify identical inputs and code before resuming those blocks.
    """
    if kind not in ("normal", "single-layer"):
        raise ValueError("Choose normal or single-layer Green action.")
    points, weights = rule["points"], rule["weights"]
    angles, longitude = rule["labels"][:, :2].T
    nv = len(np.unique(longitude))
    if nv < 4:
        raise ValueError("Near patches require at least four longitude cells.")
    v_index = np.rint(longitude * nv / (2 * np.pi)).astype(int)
    knots = np.union1d(np.linspace(0, 1, intervals + 1), radial_breakpoints)
    intervals = len(knots) - 1
    edges = {
        0: np.arcsin(knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2))),
        1: np.arcsin(knots),
    }
    for e in edges.values():
        e[0], e[-1] = 0, np.pi / 2
    panel = np.empty(len(points), int)
    for region in (0, 1):
        rows = rule["region"] == region
        panel[rows] = np.searchsorted(edges[region], angles[rows], side="right") - 1
    source_rows = {
        (r, leg, j): np.flatnonzero((rule["region"] == r) & (rule["leg"] == leg) & (panel == j))
        for r in (0, 1)
        for leg in (0, 1)
        for j in range(intervals)
    }
    observations = (
        np.arange(len(points)) if observation_indices is None else np.asarray(observation_indices)
    )
    patches = [[] for _ in observations]
    dv = 2 * np.pi / nv
    for region in (0, 1):
        labels = np.stack(
            np.meshgrid(edges[region], np.arange(nv) * dv, [1], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        corners = tube_jacobian(geometry["cap" if region else "closed"], labels)[0]
        corners = corners.reshape(intervals + 1, nv, 2, 3)
        for leg in (0, 1):
            for j in range(intervals):
                candidates = source_rows[region, leg, j]
                cloud = points[candidates].reshape(-1, nv, 3)
                width = np.max(
                    np.linalg.norm(corners[j + 1, :, leg] - corners[j, :, leg], axis=-1)
                )
                spacing = np.max(np.linalg.norm(cloud - np.roll(cloud, 1, axis=1), axis=-1))
                # Include every panel with a physically close source.
                # Four source cells resolve each side of the C5 taper;
                # this numerical length decreases with the source mesh.
                neighbours = cKDTree(points[candidates]).query_ball_point(
                    points[observations], width + 4 * spacing
                )
                for output_index, nearby in enumerate(neighbours):
                    if not nearby:
                        continue
                    i = observations[output_index]
                    offsets = (v_index[candidates[nearby]] - v_index[i] + nv // 2) % nv - nv // 2
                    extent = min(np.pi, 2 * (np.max(abs(offsets)) + 4) * dv)
                    patches[output_index].append((region, leg, j, extent))
    longitude_weights = {}
    for parts in patches:
        for _, _, _, extent in parts:
            if extent not in longitude_weights:
                longitude_weights[extent] = longitude_partition(np.arange(nv) * dv, extent)
    action = np.zeros_like(values[observations])
    for start in range(0, len(observations), 128):
        stop = min(start + 128, len(observations))
        selected = observations[start:stop]
        offset = points[None] - points[selected, None]
        chord = np.linalg.norm(offset, axis=-1) / INNER
        # The coincident sample belongs entirely to the Duffy rule.
        chord[np.arange(stop - start), selected] = np.inf
        kernel = (
            weights[None] / (4 * np.pi * INNER * chord)
            if kind == "single-layer"
            else weights[None] * (chord**-3 + 1 / (4 * chord)) / (4 * np.pi * INNER**3)
        )
        for row, output_index in enumerate(range(start, stop)):
            i = observations[output_index]
            for region, leg, j, extent in patches[output_index]:
                candidates = source_rows[region, leg, j]
                offsets = (v_index[candidates] - v_index[i]) % nv
                kernel[row, candidates] *= 1 - longitude_weights[extent][offsets]
        action[start:stop] = kernel @ values
        if kind == "normal":
            action[start:stop] -= kernel.sum(axis=1)[:, None] * values[selected]
            action[start:stop] -= np.einsum(
                "pc,pck->pk", np.einsum("pq,pqc->pc", kernel, offset), gradient[selected]
            )
    print("Integrated distant", kind, "action", flush=True)
    # Endpoint panels recur on the same longitude. Cache only these
    # and one observation angle, rather than the whole experiment.
    cache, previous_v, previous_angle = {}, None, None
    ordering = np.lexsort(
        (
            rule["leg"][observations],
            angles[observations],
            rule["region"][observations],
            longitude[observations],
        )
    )
    restored = np.zeros(len(observations), dtype=bool)
    longitude_groups = {
        v: np.flatnonzero(longitude[observations] == v) for v in np.unique(longitude[observations])
    }
    if checkpoint_dir is not None:
        for v, rows in longitude_groups.items():
            path = checkpoint_dir / f"{kind}-{int(np.rint(v / dv)):04d}.npz"
            if path.exists():
                with np.load(path) as saved:
                    np.testing.assert_array_equal(saved["indices"], observations[rows])
                    action[rows] = saved["action"]
                restored[rows] = True
        print("Restored near", kind, "actions", int(restored.sum()), flush=True)
    near_started = time.monotonic()
    for count, output_index in enumerate(ordering):
        if restored[output_index]:
            continue
        i = observations[output_index]
        if longitude[i] != previous_v:
            cache.clear()
            previous_v = longitude[i]
        elif (int(rule["region"][i]), angles[i]) != previous_angle:
            cache = {key: val for key, val in cache.items() if key[-1]}
        previous_angle = int(rule["region"][i]), angles[i]
        for region, leg, panel_index, extent in patches[output_index]:
            left, right = edges[region][panel_index : panel_index + 2]
            if region == rule["region"][i]:
                vertex = np.clip(angles[i], left, right)
            else:
                vertex = left if region == 1 else right
            divisions = np.array([left, right])
            if region != rule["region"][i]:
                observation = tube_jacobian(
                    geometry["cap" if rule["region"][i] else "closed"], rule["labels"][i : i + 1]
                )[0][0]
                footprint = tube_jacobian(
                    geometry["cap" if region else "closed"],
                    np.array([[vertex, longitude[i], 1.0]]),
                )[0][0]
                # Use the smaller of the two physical separations so
                # one source rule resolves both legs and can be reused.
                distance = np.min(np.linalg.norm(observation - footprint, axis=1)) / INNER
                divisions = endpoint_panels((left, right), cap=bool(region), separation=distance)
            reusable = len(divisions) == 2 and vertex in (left, right)
            key = (region, left, right, vertex, extent, tuple(divisions), reusable)
            if key not in cache:
                offsets, w = endpoint_rule(
                    vertex,
                    longitude[i],
                    order=order,
                    normal_coordinate="cos" if region else "sin",
                    angle_bounds=(left, right),
                    longitude_extent=extent,
                    angle_breakpoints=divisions,
                    relative=True,
                )
                labels = offsets + [vertex, longitude[i]]
                labels = np.column_stack((labels, np.ones(len(labels))))
                w *= longitude_partition(offsets[:, 1], extent)
                x, J = tube_jacobian(geometry["cap" if region else "closed"], labels)
                measure = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
                parts = []
                for source_leg in (0, 1):
                    table = dict(
                        points=x[:, source_leg],
                        labels=labels,
                        region=np.full(len(x), region),
                        leg=np.full(len(x), source_leg),
                        surface_jacobian=J[:, :2, source_leg],
                    )
                    # Prepare a leg's fields only if its kernel is used.
                    parts.append([table, None, w * measure[:, source_leg], offsets])
                cache[key] = parts
            table, source_values, source_weights, offsets = cache[key][leg]
            if source_values is None:
                source_values = evaluate(table)
                cache[key][leg][1] = source_values
            if kind == "normal":
                action[output_index] += scalar_jump_normal_field(
                    points[i],
                    values[i],
                    gradient[i],
                    table["points"],
                    source_values,
                    source_weights,
                )
            else:
                displacement = table["points"] - points[i]
                if region == rule["region"][i] and leg == rule["leg"][i]:
                    # Change arithmetic, not geometry or kernel. The
                    # polynomial difference retains sub-ulp motion.
                    near = (
                        np.linalg.norm(displacement, axis=-1) < INNER * np.finfo(float).eps ** 0.25
                    )
                    if np.any(near):
                        displacement[near] = lower_surface_offset(
                            geometry["cap" if region else "closed"],
                            rule["labels"][i, :2],
                            offsets[near] + [vertex - angles[i], 0],
                            leg,
                        )
                distance = np.linalg.norm(displacement, axis=-1)
                if np.any(distance == 0):
                    raise FloatingPointError("Unresolved coincident single-layer source.")
                action[output_index] += (source_weights / (4 * np.pi * distance)) @ source_values
            if not np.all(np.isfinite(action[output_index])):
                raise FloatingPointError(f"Nonfinite {kind} action at observation {i}.")
        if checkpoint_dir is not None and (
            count + 1 == len(ordering)
            or longitude[observations[ordering[count + 1]]] != longitude[i]
        ):
            rows = longitude_groups[longitude[i]]
            path = checkpoint_dir / f"{kind}-{v_index[i]:04d}.npz"
            temporary = path.with_suffix(".partial.npz")
            np.savez(temporary, indices=observations[rows], action=action[rows])
            temporary.replace(path)
        if count % 128 == 0 or count + 1 == len(ordering):
            print(
                f"Integrated near {kind} actions",
                count + 1,
                "/",
                len(observations),
                "seconds",
                round(time.monotonic() - near_started, 2),
                flush=True,
            )
    return action


def main():
    """Assemble a candidate Green energy and optionally re-solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--order", required=True, type=int)
    parser.add_argument("--longitudes", required=True, type=int)
    parser.add_argument(
        "--moment-order",
        required=True,
        type=int,
        help="Separate smooth quadrature for every native harmonic cross term.",
    )
    parser.add_argument(
        "--near-order", type=int, help="Replace singular source rectangles by Duffy quadrature."
    )
    parser.add_argument("--solve", action="store_true")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Save/resume complete longitude blocks, requiring unchanged inputs and code.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    start_time = time.monotonic()
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    h = dict(np.load(args.history))
    if "boundary_trace_coefficients" in h:
        parser.error("This experiment uses the direct physical boundary trial.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    steady_path = Path(report["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady trial.")
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    paths = [Path(options["geometry"]), Path(options["lower"])]
    for path in paths:
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != steady["provenance"][str(path)]
            ):
                parser.error(f"Changed physical input: {path}")
    paths += [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        Path(__file__),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path(__file__).with_name("trace_energy.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path(__file__).with_name("conforming_sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    # A checkpoint contains numerical actions, not just geometry.
    # Invalidate it after changes to the basis/backend implementation
    # as well as changes to this audit's sources or quadrature.
    paths += sorted(Path(kompe.__file__).parent.rglob("*.py"))
    dependencies = dict(numpy=np.__version__, scipy=version("scipy"))
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest = args.checkpoint_dir / "inputs.json"
        inputs = dict(
            provenance=provenance,
            dependencies=dependencies,
            order=args.order,
            longitudes=args.longitudes,
            moment_order=args.moment_order,
            near_order=args.near_order,
        )
        if manifest.exists():
            if json.loads(manifest.read_text()) != inputs:
                parser.error("Checkpoint inputs/code differ: use a new checkpoint directory.")
        elif any(args.checkpoint_dir.iterdir()):
            parser.error("Checkpoint directory has files but no input manifest.")
        else:
            manifest.write_text(json.dumps(inputs, indent=2) + "\n")
    geometry = {}
    with np.load(paths[0]) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=h.get("lower_source_breakpoints", ()),
    )
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    native = SHBasis(
        int(trial["lower_potential_degree"]),
        int(trial["lower_potential_degree"]),
        legendre_method="scipy",
    )
    ell = np.asarray(native.n)
    degrees = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
    polynomial = h["lower_jump"][degrees <= int(trial["lower_potential_degree"])]
    # Native harmonics are exact; independent upper traces and the
    # added bounded-current coordinates have identically zero chi.
    active = np.r_[np.arange(len(ell), lc), first + np.arange(h["coordinates"].shape[1])]
    with np.load(paths[1]) as source:
        source_rule = {k: source[k] for k in ("points", "labels", "region", "leg")}
        conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
        if conforming:
            values, source_rule, interpolation = lower_scalar_source(h, source)
            lifting = values[:, None]
        else:
            lifting = source["footprint_potential"][:, 3:7] @ h["lifting"]
    if not conforming:
        lifting = interpolate_lower_sources(lifting, source_rule, rule)
    scalar = np.empty((len(rule["points"]), len(active)))
    gradient = np.empty((len(scalar), 3, len(active)))
    regional_count = lc - len(ell)
    for start in range(0, len(scalar), 256):
        part = slice(start, start + 256)
        table = {k: v[part] for k, v in rule.items()}
        if conforming:
            jacobian = lower_surface_jacobian(geometry, table)
            table["surface_jacobian"] = jacobian
        value, derivative = lower_potential_traces(trial, geometry, table, trial["projection"])
        scalar[part, :regional_count] = value[:, len(ell) :]
        gradient[part, :, :regional_count] = derivative[..., len(ell) :]
        if conforming:
            scalar[part, regional_count:] = evaluate_lower_source_interpolant(
                lifting[:, 0],
                source_rule,
                table["labels"],
                table["region"],
                table["leg"],
                **interpolation,
            )
            gradient[part, :, regional_count:] = interpolate_lower_potential_gradient(
                lifting[:, 0], source_rule, table, jacobian, **interpolation
            )
        else:
            scalar[part, regional_count:] = lifting[part, 0]
            gradient[part, :, regional_count:] = lifting[part, 1:4]
        _, _, Y, G = spherical_arrays(table["points"], native)
        scalar[part] -= Y @ polynomial[:, active]
        gradient[part] -= G @ polynomial[:, active] / INNER
        # A fixed scalar origin removes large constant gauges before
        # the remaining surface sums, without altering Br or currents.
        if start == 0:
            origin = scalar[0].copy()
        scalar[part] -= origin
    del lifting
    weights = rule["weights"]
    mean = weights @ scalar / weights.sum()
    scalar -= mean
    with np.load(paths[1]) as source:
        moments = lower_remainder_moments(
            h, geometry, source, order=args.moment_order, longitudes=args.longitudes
        )
    print(
        "Prepared complete lower traces",
        scalar.shape,
        "seconds",
        time.monotonic() - start_time,
        flush=True,
    )
    normal_diagnostics = None
    if args.near_order is None:
        remainder = scalar_jump_energy(
            rule["points"], weights, scalar, gradient=gradient, batch_size=128
        )
    else:
        from experiments.igrf.boundary_geometry import regional_traces

        coordinates = trial["lower_interface_coordinates"]
        regional = np.column_stack(
            (coordinates, np.zeros((len(coordinates), h["coordinates"].shape[1])))
        )
        harmonics = -trial["projection"] @ regional - polynomial[:, active]
        # The fixed p3/m12 trial's cap lifting depends only on its
        # grazing residue: (2/3 P0 - 1/2 P1 - 1/6 P2)/t.
        # Integrate those 50 cap shapes and 50 sheet shapes, then apply
        # the original current-coordinate map. No FAC is removed.
        with np.load(paths[1]) as source:
            lifting_values, lifting_map = lower_lifting_columns(h, source)
        raw_interpolation = (
            interpolation
            if "lower_lifting_values" in h
            else dict(endpoint_values=lower_potential_endpoints(lifting_values[:, 0], source_rule))
            if conforming
            else {}
        )
        transform = np.vstack(
            (
                harmonics,
                regional,
                np.column_stack((np.zeros((len(lifting_map), regional_count)), lifting_map)),
            )
        )

        def free_fields(table, *, derivative=False):
            _, _, Y, G = spherical_arrays(table["points"], native, include_gradient=derivative)
            R, RG = regional_traces(
                table,
                geometry,
                int(trial["lower_interface_order"]),
                logarithmic=bool(trial["lower_interface_logarithmic"]),
                shared_footprints=bool(trial["lower_interface_shared_footprints"]),
                radial_intervals=int(trial["lower_interface_intervals"]),
                longitude_degree=int(trial["lower_interface_longitude_degree"]),
                hermite_traces=bool(trial.get("lower_interface_hermite_traces", False)),
                include_gradient=derivative,
            )
            return (
                np.column_stack((Y, R)),
                np.concatenate((G / INNER, RG), axis=2) if derivative else None,
            )

        def raw_fields(table, *, derivative=False):
            if conforming and derivative:
                table = dict(table, surface_jacobian=lower_surface_jacobian(geometry, table))
            free, free_gradient = free_fields(table, derivative=derivative)
            if conforming:
                lift = evaluate_lower_source_interpolant(
                    lifting_values[:, 0],
                    source_rule,
                    table["labels"],
                    table["region"],
                    table["leg"],
                    **raw_interpolation,
                )
                gradient = None
                if derivative:
                    gradient = interpolate_lower_potential_gradient(
                        lifting_values[:, 0],
                        source_rule,
                        table,
                        table["surface_jacobian"],
                        **raw_interpolation,
                    )
            else:
                fields = evaluate_lower_source_interpolant(
                    lifting_values if derivative else lifting_values[:, :1],
                    source_rule,
                    table["labels"],
                    table["region"],
                    table["leg"],
                )
                lift, gradient = fields[:, 0], fields[:, 1:4] if derivative else None
            return (
                np.column_stack((free, lift)),
                np.concatenate((free_gradient, gradient), axis=2) if derivative else None,
            )

        raw_values = np.empty((len(scalar), len(transform)))
        raw_gradient = np.empty((len(scalar), 3, len(transform)))
        for start in range(0, len(scalar), 256):
            part = slice(start, start + 256)
            raw_values[part], raw_gradient[part] = raw_fields(
                {k: v[part] for k, v in rule.items()}, derivative=True
            )
        raw_origin = raw_values[0].copy()
        raw_values -= raw_origin
        raw_mean = weights @ raw_values / weights.sum()
        raw_values -= raw_mean

        def evaluate(table):
            free = free_fields(table)[0]
            split = free.shape[1]
            # Keep cancellation inside the dense free-potential
            # integrand. Only the tied-source columns use the adjoint.
            free -= raw_origin[:split]
            free -= raw_mean[:split]
            origin = raw_origin[split:] + raw_mean[split:]

            def matvec(amplitudes):
                value = evaluate_lower_source_interpolant(
                    lifting_values[:, 0] @ amplitudes,
                    source_rule,
                    table["labels"],
                    table["region"],
                    table["leg"],
                    **{k: v @ amplitudes for k, v in raw_interpolation.items()},
                )
                return value - origin @ amplitudes

            def rmatvec(weights):
                integral = evaluate_lower_source_interpolant(
                    lifting_values[:, 0],
                    source_rule,
                    table["labels"],
                    table["region"],
                    table["leg"],
                    quadrature_weights=weights,
                    **raw_interpolation,
                )
                return integral - weights.sum() * origin

            return free, LinearMap((len(free), len(origin)), float, matvec, rmatvec)

        # Apply the coordinate map to linear normal-field actions, not
        # at every source node and NOT to a rounded raw energy Gram.
        # Observation values remain the directly evaluated trial, so
        # the delicate overlap is combined before the final pairing.
        normal = (
            surface_green_action(
                geometry,
                rule,
                raw_values,
                raw_gradient,
                evaluate,
                intervals=int(trial["lower_interface_intervals"]),
                order=args.near_order,
                radial_breakpoints=h.get("lower_source_breakpoints", ()),
                checkpoint_dir=args.checkpoint_dir,
            )
            @ transform
        )
        pairing = -scalar.T @ (weights[:, None] * normal)
        normal_diagnostics = dict(
            flux=(weights @ normal).tolist(),
            relative_reciprocity_defect=float(
                np.linalg.norm(pairing - pairing.T) / np.linalg.norm(pairing)
            ),
        )
        # Polarization of the quadratic Green energy. Keep the
        # independently measured reciprocity defect, not an implicit
        # assumption that the two quadratures have already converged.
        remainder = (pairing + pairing.T) / 2
    del scalar, gradient
    gram = harmonic_split_gram(polynomial, ell, moments, remainder, active)
    H = magnetic_energy(
        degrees,
        h["lower_jump"],
        h["upper_trace"],
        h["current_normal"],
        h["current_energy"],
        lower_free_space_gram=gram,
    )
    resolution = energy_resolution(H)
    print(
        "Surface energy resolution",
        resolution,
        "seconds",
        time.monotonic() - start_time,
        flush=True,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        energy_resolution=resolution,
        points=len(rule["points"]),
        # This checks the final matrix AFTER polarization. Only the
        # directed normal-action pairings test Green reciprocity.
        assembled_matrix_symmetry_defect=float(np.max(abs(H - H.T))),
        normal_action=normal_diagnostics,
        numerical_dependencies=dependencies,
        solved=False,
        provenance=provenance,
    )
    if args.solve and resolution["numerically_resolved"]:
        h["H"] = H
        rhs = np.linalg.solve(H, -np.column_stack((h["D"], h["f"])))
        h["state"], h["rate"] = trajectory(
            dict(H=H, A=rhs[:, :-1], forcing=rhs[:, -1]), h["times"]
        )
        result["algebraic_energy"] = energy_check(h, h["state"], h["rate"], h["times"])
        result["solved"] = True
        h["lower_free_space_gram"] = gram
        h["lower_remainder_moments"] = moments
        np.savez_compressed(destination, **h)
        # Current-source bands and interpolation belong to this same
        # physical trial. Preserve their provenance for field readers,
        # but replace inherited acceptance/results with this experiment.
        result = dict(
            report,
            **result,
            surface_energy_options=result["options"],
            lower_energy_representation="surface-green",
            independent_dynamic_boundary_validation=False,
        )
        result["options"] = report["options"]
        result["provenance"] = report["provenance"] | provenance
    else:
        np.savez_compressed(
            destination, H=H, lower_free_space_gram=gram, lower_remainder_moments=moments
        )
    # Older reports used this name for post-symmetrization roundoff,
    # not for the independently evaluated Green reciprocity defect.
    result.pop("maximum_reciprocity_defect", None)
    with destination.open("rb") as stream:
        result["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    result["elapsed_seconds"] = time.monotonic() - start_time
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
