"""Test a higher-order interface remainder without changing physics.

Add one closed radial shape mu^2*(1-mu)^3*log(1-mu), with the existing
Fourier degree on both legs. It has zero scalar, slope and curvature
at the footprint, so it alters neither FAC nor leading transmission.
All coefficients remain independent potential amplitudes. No physical
state, geometry, boundary law or running preparation is changed.

The original logarithmic manufactured target is exactly in this enlarged
space; that case checks implementation, not generalization. A fourth
target multiplies it by exp(1-mu) and is NOT in the enlarged space.
Also retain the original smooth and cap targets as independent controls.
Normalize added fields after subtracting their Pedersen projection onto
old fields. This invertible coordinate change retains every old and new
field; it introduces no SVD cutoff, regularization or fitted residual.

--steady instead extends a saved closed-current-refined coupled solve.
It reuses its exact physical source samples and all unchanged work,
adds BOTH Hall cross directions, then re-solves every coefficient.
No independent magnetic-energy or dynamic acceptance is implied.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from approximation_check import exact_fields, meridians, resistance
from experiments.igrf.boundary_checks import surface_curl_at_probe
from experiments.igrf.boundary_geometry import potential_boundary_modes
from kompe import SHBasis
from scipy.linalg import cho_factor, cho_solve, solve
from scripts.tools.check_igrf_interface_potential import closed_log_remainder_traces
from steady_check import INNER, OUTER, boundary_electric, igrf_snapshot, read_steady, tube_jacobian


def remainder_fields(table, degree):
    """One C2 logarithmic radial remainder and its surface current."""
    scalar, gradient = closed_log_remainder_traces(
        table["labels"],
        table["region"],
        table["leg"],
        table["surface_jacobian"],
        longitude_degree=degree,
    )
    n = table["points"] / INNER
    return scalar, np.cross(n[..., None], gradient, axis=1)


def target_fields(table):
    """Original targets plus an independent variable log remainder."""
    scalar, current = exact_fields(table)
    a = table["labels"][:, 0]
    s, c = np.sin(a), np.cos(a)
    u = INNER + (OUTER - INNER) * s**2
    mu = s * np.sqrt(OUTER / u)
    d = INNER * c**2 / (u * (1 + mu))
    weight = np.exp(d)
    derivative = -weight * INNER * np.sqrt(OUTER) * c / u**1.5
    n = table["points"] / INNER
    ja, jv = table["surface_jacobian"].transpose(1, 0, 2)
    area = np.einsum("pc,pc->p", n, np.cross(ja, jv))
    gradient = np.cross(jv, n) * (derivative / area)[:, None]
    extra = weight[:, None] * current[..., 1] + scalar[:, 1, None] * np.cross(n, gradient)
    return np.column_stack((scalar, weight * scalar[:, 1])), np.concatenate(
        (current, extra[..., None]), axis=-1
    )


def check(trial, geometry, old, added, overlap):
    """Evaluate both solves on independent nodes and probe stencils."""
    degree = int(trial["lower_interface_longitude_degree"])
    field = igrf_snapshot()
    # Apply the coordinate change once, then evaluate physical fields.
    coefficients = old - overlap @ added
    error, norm, electric_error, electric_norm = (np.zeros(old.shape[1]) for _ in range(4))
    for table in meridians(trial, geometry, order=19, longitudes=97):
        target = np.tile(target_fields(table)[1], 2)
        actual = potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=True, amplitudes=coefficients
        )
        actual += remainder_fields(table, degree)[1] @ added
        R = resistance(field, table["points"])
        E = np.einsum("pcd,pdk->pck", R, actual - target)
        target_E = np.einsum("pcd,pdk->pck", R, target)
        for total, values in (
            (error, actual - target),
            (norm, target),
            (electric_error, E),
            (electric_norm, target_E),
        ):
            total += np.einsum("pck,pck,p->k", values, values, table["weights"])
    rows = [
        dict(
            relative_current_L2=np.sqrt(error / norm).reshape(2, 4)[k].tolist(),
            relative_electric_L2=np.sqrt(electric_error / electric_norm).reshape(2, 4)[k].tolist(),
            probes=[],
        )
        for k in (0, 1)
    ]
    for region, angle in [("closed", np.pi / 2 - 0.00375), ("cap", 0.00375)]:
        for leg in (0, 1):
            for step in (1e-4, 5e-5):
                labels = np.array([angle, 2.7, 1.0]) + np.vstack(
                    (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
                )
                x, J = tube_jacobian(geometry[region], labels)
                table = dict(
                    points=x[:, leg],
                    labels=labels,
                    region=np.full(9, int(region == "cap")),
                    leg=np.full(9, leg),
                    surface_jacobian=J[:, :2, leg],
                )
                actual = potential_boundary_modes(
                    trial,
                    geometry,
                    table,
                    trial["projection"],
                    lower=True,
                    amplitudes=coefficients,
                )
                actual += remainder_fields(table, degree)[1] @ added
                target = np.tile(target_fields(table)[1], 2)
                E = np.einsum("pcd,pdk->pck", resistance(field, table["points"]), actual - target)
                curl = surface_curl_at_probe(x[:, leg], J[:, :, leg], E, step)
                scale = np.sqrt(electric_norm / (4 * np.pi * INNER**2)) / INNER
                for k, row in enumerate(rows):
                    row["probes"].append(
                        dict(
                            region=region,
                            leg=leg,
                            step=step,
                            normalized_curl=(abs(curl) / scale).reshape(2, 4)[k].tolist(),
                        )
                    )
    return rows


def coupled_solve(path, output):
    """Add the remainder to a complete current/potential trial.

    The closed-current refinement records its parent and all added
    Green fields. Reuse these fields on the identical work rule;
    neither new source integration nor a current/potential fit is used.
    """
    from closed_current_refinement import added_closed_modes, lower_cross_work
    from experiments.igrf.boundary_geometry import lower_surface_jacobian
    from scipy.linalg import cho_factor, lu_factor, lu_solve
    from scipy.linalg.lapack import get_lapack_funcs

    started = perf_counter()
    h, geometry, parent = read_steady(path)
    if "closed_degree" not in parent:
        raise ValueError(
            "Use a recorded closed-current refinement with its original source parts."
        )
    if h.get("trial_lower_closed_log_remainder", False):
        raise ValueError("This trial already contains the remainder.")
    source_path = Path(parent["options"]["steady"])
    source, _, source_report = read_steady(source_path)
    if source_report["sha256"] != parent["parent_steady_sha256"]:
        raise ValueError("Changed parent current trial.")
    added, insertion, _ = added_closed_modes(source, parent["closed_degree"])
    raw = source["current_amplitudes"]
    np.testing.assert_array_equal(
        h["current_amplitudes"], np.column_stack((raw[:, :insertion], added, raw[:, insertion:]))
    )
    for key in source:
        if key.startswith("trial_") or key in ("coordinates", "lifting", "closed_log_amplitudes"):
            np.testing.assert_array_equal(h[key], source[key])
    parts, current_parts = source_path.with_suffix(".parts"), path.with_suffix(".parts")
    manifest = json.loads((parts / "inputs.json").read_text())
    if manifest["options"] != source_report["options"]:
        raise ValueError("The source fields do not belong to the recorded parent work rule.")
    degree = int(h["trial_lower_interface_longitude_degree"])
    count, base = 2 * (2 * degree + 1), h["coordinates"].shape[1]
    size = len(h["steady"])
    field = igrf_snapshot()
    files = [
        path,
        path.with_suffix(".json"),
        source_path,
        source_path.with_suffix(".json"),
        parts / "inputs.json",
        current_parts / "inputs.json",
        Path(parent["geometry"]),
        Path(__file__),
        Path(lower_cross_work.__code__.co_filename),
        Path(potential_boundary_modes.__code__.co_filename),
        Path(closed_log_remainder_traces.__code__.co_filename),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    longitudes = manifest["options"]["longitudes"]
    lower = int(h["trial_upper_interface_start"])
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}

    def integrate_work(overlap):
        forward, reverse = np.zeros((size, count)), np.zeros((count, size))
        diagonal, forcing = np.zeros((count, count)), np.zeros(count)
        for i in range(longitudes):
            old_file, new_file = (
                directory / f"lower-{i:03d}.npz" for directory in (parts, current_parts)
            )
            for file in (old_file, new_file):
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                if file == old_file and parent["provenance"][str(file)] != digest:
                    raise ValueError(f"Changed original source fields: {file}")
                provenance[str(file)] = digest
            with np.load(old_file) as saved, np.load(new_file) as new:
                table = {k: saved[k] for k in ("points", "labels", "weights", "region", "leg")}
                current = np.concatenate(
                    (
                        saved["current_gradients"][..., :insertion],
                        new["current"],
                        saved["current_gradients"][..., insertion:],
                    ),
                    axis=-1,
                )
                current[..., :base] += np.cross(
                    table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
                )
                current = np.concatenate((current, saved["log_current"]), axis=-1)
            table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
            remainder = remainder_fields(table, degree)[1]
            if overlap is not None:
                # Subtract fields BEFORE quadratic work. Subtracting
                # rounded Gram matrices loses this small complement.
                remainder -= potential_boundary_modes(
                    trial, geometry, table, trial["projection"], lower=True, amplitudes=overlap
                )
            a, b, c, f = lower_cross_work(h, geometry, table, current, remainder, field)
            forward += a
            reverse += b
            diagonal += c
            forcing += f
            if (i + 1) % 16 == 0:
                print(
                    "Coupled remainder",
                    "raw" if overlap is None else "complement",
                    i + 1,
                    "/",
                    longitudes,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
        return forward, reverse, diagonal, forcing

    forward, reverse, _, _ = integrate_work(None)
    with np.load(path) as saved:
        lower_work = saved["D"][:lower, :lower]
    overlap = cho_solve(
        cho_factor((lower_work + lower_work.T) / 2), (forward[:lower] + reverse[:, :lower].T) / 2
    )
    forward, reverse, diagonal, forcing = integrate_work(overlap)
    old_indices = np.r_[np.arange(lower), np.arange(lower, size) + count]
    new_indices = lower + np.arange(count)
    D, f = np.zeros((size + count, size + count)), np.zeros(size + count)
    with np.load(path) as saved:
        D[np.ix_(old_indices, old_indices)] = saved["D"]
        f[old_indices] = saved["f"]
    D[np.ix_(old_indices, new_indices)] = forward
    D[np.ix_(new_indices, old_indices)] = reverse
    D[np.ix_(new_indices, new_indices)] = diagonal
    f[new_indices] = forcing
    # Preserve new work independently of whether factorization succeeds.
    # This is not a solved state or a physical acceptance claim.
    np.savez_compressed(
        output.with_suffix(".work.npz"),
        forward=forward,
        reverse=reverse,
        diagonal=diagonal,
        forcing=forcing,
        overlap=overlap,
    )
    scale = np.sqrt(np.diag(D))
    scaled = D / (scale[:, None] * scale[None, :])
    cho_factor((scaled + scaled.T) / 2)
    factor = lu_factor(scaled)
    state = lu_solve(factor, -f / scale) / scale
    condition, info = get_lapack_funcs("gecon", (scaled,))(factor[0], np.linalg.norm(scaled, 1))
    if info:
        raise ArithmeticError(f"LAPACK condition estimate failed: {info}")
    coordinates = h["trial_lower_interface_coordinates"]
    extended = np.zeros((coordinates.shape[0] + count, coordinates.shape[1] + count))
    extended[:-count, :-count], extended[-count:, -count:] = coordinates, np.eye(count)
    native = lower - coordinates.shape[1]
    extended[:-count, -count:] = -coordinates @ overlap[native:]
    ell = np.asarray(
        SHBasis(
            int(trial["lower_potential_degree"]),
            int(trial["lower_potential_degree"]),
            legendre_method="scipy",
        ).n
    )
    ordering = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    native_scalar = np.zeros((native, count))
    native_scalar[ordering] = (
        -INNER * (2 * ell[ordering] + 1) / (ell[ordering] * (ell[ordering] + 1))
    )[:, None] * overlap[:native]
    h.update(
        trial_lower_interface_coordinates=extended,
        trial_projection=np.column_stack((h["trial_projection"], native_scalar)),
        trial_lower_closed_log_remainder=np.array(True),
        trial_upper_interface_start=np.array(lower + count),
        D=D,
        f=f,
        steady=state,
    )
    np.savez_compressed(output.with_suffix(".npz"), **h)
    report = dict(
        scope="Coupled closed FAC and x^3 log potential refinement; unchanged physical loads.",
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        physical_options=parent.get("physical_options", {}),
        parent_steady_sha256=parent["sha256"],
        parent_steady=str(path),
        closed_degree=parent["closed_degree"],
        added_potentials=count,
        coordinate_change="Subtract the lower Pedersen overlap in fields before integrating; all old and new modes remain.",
        dimension=len(state),
        work_rule=manifest["options"],
        scaled_symmetric_work_cholesky=True,
        scaled_reciprocal_condition_estimate=float(condition),
        relative_steady_residual=float(
            np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
        ),
        sha256=hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest(),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved coupled remainder solve", output, "condition", condition, flush=True)


def main():
    """Enrich one fixed trial, retaining and reusing its old matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", type=Path)
    group.add_argument("--steady", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(
        p.exists()
        for p in (
            args.output,
            args.output.with_suffix(".npz"),
            args.output.with_suffix(".work.npz"),
        )
    ):
        parser.error("Use a fresh evidence path.")
    if args.steady is not None:
        coupled_solve(args.steady, args.output)
        return
    started = perf_counter()
    report = json.loads(args.baseline.read_text())
    rule = report["rows"][-1]
    order, longitudes = rule["order"], rule["longitudes"]
    matrix_path = args.baseline.with_name(f"{args.baseline.stem}-q{order}-n{longitudes}.npz")
    state = Path(report["state"])
    for path in (matrix_path, state):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed baseline input: {path}")
    h, geometry, _ = read_steady(state)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    count = int(trial["upper_interface_start"])
    degree = int(trial["lower_interface_longitude_degree"])
    extra = 2 * (2 * degree + 1)
    with np.load(matrix_path) as saved:
        D0, rhs0 = saved["matrix"], saved["forcing"]
    G = (D0 + D0.T) / 2
    field = igrf_snapshot()
    projection = np.zeros((count, extra))
    fourth = np.zeros(count)
    for index, table in enumerate(meridians(trial, geometry, order=order, longitudes=longitudes)):
        K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        Q = remainder_fields(table, degree)[1]
        R = resistance(field, table["points"])
        symmetric = (R + R.transpose(0, 2, 1)) / 2
        projection += np.einsum(
            "pci,pcj,p->ij",
            K,
            np.einsum("pcd,pdj->pcj", symmetric, Q),
            table["weights"],
            optimize=True,
        )
        target = target_fields(table)[1][..., 3]
        fourth += np.einsum(
            "pci,pc,p->i", K, np.einsum("pcd,pd->pc", R, target), table["weights"], optimize=True
        )
        if (index + 1) % 32 == 0:
            print("Remainder projection", index + 1, flush=True)
    overlap = cho_solve(cho_factor(G), projection)
    D = np.zeros((count + extra, count + extra))
    D[:count, :count] = D0
    rhs = np.zeros((count + extra, 4))
    rhs[:count] = np.column_stack((rhs0, fourth))
    for index, table in enumerate(meridians(trial, geometry, order=order, longitudes=longitudes)):
        K = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
        Q = remainder_fields(table, degree)[1] - K @ overlap
        E = boundary_electric(field, table["points"], K, sheet_current=K)[1]
        EQ = boundary_electric(field, table["points"], Q, sheet_current=Q)[1]
        w = table["weights"]
        D[:count, count:] += np.einsum("pci,pcj,p->ij", K, EQ, w, optimize=True)
        D[count:, :count] += np.einsum("pci,pcj,p->ij", Q, E, w, optimize=True)
        D[count:, count:] += np.einsum("pci,pcj,p->ij", Q, EQ, w, optimize=True)
        target = np.einsum(
            "pcd,pdk->pck", resistance(field, table["points"]), target_fields(table)[1]
        )
        rhs[count:] += np.einsum("pci,pck,p->ik", Q, target, w, optimize=True)
        if (index + 1) % 32 == 0:
            print("Remainder work", index + 1, flush=True)
    scale = np.sqrt(np.diag(D))
    balanced = D / scale[:, None] / scale[None]
    # Fail rather than shift a nonpositive form or drop an added mode.
    cho_factor((balanced + balanced.T) / 2)
    coefficients = solve(balanced, rhs / scale[:, None]) / scale[:, None]
    original = solve(D0, rhs[:count])
    residual = float(np.linalg.norm(D @ coefficients - rhs) / np.linalg.norm(rhs))
    rows = check(
        trial,
        geometry,
        np.column_stack((original, coefficients[:count])),
        np.column_stack((np.zeros((extra, 4)), coefficients[count:])),
        overlap,
    )
    rows[0]["trial"] = "original"
    rows[1]["trial"] = "with closed x^3 log remainder"
    result = args.output.with_suffix(".npz")
    np.savez_compressed(
        result,
        matrix=D,
        forcing=rhs,
        overlap=overlap,
        coefficients=coefficients,
        original_coefficients=original,
    )
    provenance = dict(report["provenance"])
    for path in (
        args.baseline,
        matrix_path,
        result,
        Path(__file__),
        Path(__file__).with_name("approximation_check.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        added_potentials=extra,
        order=order,
        longitudes=longitudes,
        cases=[
            "closed smooth exponential",
            "closed logarithmic remainder (now exactly representable)",
            "cap fractional remainder",
            "independent exp-weighted closed logarithmic remainder",
        ],
        relative_algebraic_residual=residual,
        rows=rows,
        seconds=perf_counter() - started,
        provenance=provenance,
    )
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps({k: v for k, v in output.items() if k != "provenance"}, allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
