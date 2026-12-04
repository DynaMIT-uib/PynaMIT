"""Predict boundary Faraday moments from the saved full ODE residual.

For b=grad(Phi)+b_current, Green's identity gives the magnetic
free-potential rows -integral eta*Brdot dS on BOTH spheres. The upper
free scalar is minus the upper total trace. Rotated-gradient work is
-integral eta*curl_S(E) dS. Hence -eta_coeff.T*(H xdot+W x+f)/r^2
must equal integral eta*(Brdot+curl_S E) dOmega.

Use exactly representable chart polynomials, not fitted error profiles.
Evaluate electric work directly and project these test functions, not
the evolving solution, for pairing with independently reconstructed
normal fields. Keep all magnetic bands, refinements and signed errors.
Interior bubbles vanish at chart ends. Joined tests instead cross every
interface continuously, so their weak electric work retains jump terms.
Neither family replaces full-ribbon/current checks or changes a state.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.interpolate import BSpline
from scipy.special import comb
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    UPPER_CHARTS,
    boundary_fields,
    boundary_quadrature,
    hodge_fields,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    potential_modes,
    read_arrays,
    source_pairings,
    splines,
    upper_meridian,
)

# isort: split
# The observer above locates the frozen chart implementation.
from closed_hodge_check import dual_vectors


def potential_test_shape(q, patch, chart_count, *, family):
    """Scalar test and q derivative, with continuous joined traces.

    Interior tests are independent degree-six chart bubbles. The
    degree-four joined envelope follows the pole-to-pole chart order
    and vanishes at the poles, but not at the separating curves.
    These are test functions, not approximations to physical inputs.
    """
    if family == "interior":
        return 64 * q**3 * (1 - q) ** 3, 192 * q**2 * (1 - q) ** 2 * (1 - 2 * q)
    if family != "joined":
        raise ValueError("Choose interior or joined potential tests.")
    reverse = patch < chart_count // 2
    s = (patch + (1 - q if reverse else q)) / chart_count
    value = 16 * s**2 * (1 - s) ** 2
    derivative = 32 * s * (1 - s) * (1 - 2 * s) * (-1 if reverse else 1) / chart_count
    return value, derivative


def potential_test_coefficients(rule, charts, *, family):
    """Represent analytic tests exactly in the saved scalar trial."""
    intervals, m, p = rule
    required_degree = 6 if family == "interior" else 4
    if m < 1 or p < required_degree:
        raise ValueError("The scalar trial must contain the requested test polynomials and m=1.")
    basis = splines(intervals, p)
    local = []
    knots, multiplicity = np.unique(basis.t, return_counts=True)
    for patch in range(len(charts)):
        if family == "interior":
            bernstein = np.array([0, 0, 0, 3.2, 0, 0, 0])
        else:
            a, b = patch / len(charts), (patch + 1) / len(charts)
            if patch < len(charts) // 2:
                a, b = b, a
            # Bernstein products of s^2 and (1-s)^2 on this chart.
            # All terms are nonnegative; no collocation solve or
            # cancellation of alternating power coefficients is needed.
            left = np.array([a * a, 2 * a * b, b * b])
            right = np.array([(1 - a) ** 2, 2 * (1 - a) * (1 - b), (1 - b) ** 2])
            bernstein = 16 * np.convolve(left, right) / comb(4, np.arange(5))
        d = len(bernstein) - 1
        elevated = np.convolve(
            bernstein * comb(d, np.arange(d + 1)), comb(p - d, np.arange(p - d + 1))
        ) / comb(p, np.arange(p + 1))
        polynomial = BSpline(np.r_[np.zeros(p + 1), np.ones(p + 1)], elevated, p)
        for knot, n in zip(knots[1:-1], multiplicity[1:-1], strict=True):
            polynomial = polynomial.insert_knot(knot, int(n))
        np.testing.assert_array_equal(polynomial.t, basis.t)
        local.append(polynomial.c)
    local = np.column_stack(local)
    check = np.linspace(0, 1, 501)
    exact = [
        potential_test_shape(check, patch, len(charts), family=family)
        for patch in range(len(charts))
    ]
    value_error = float(np.max(abs(basis(check) @ local - np.column_stack([a[0] for a in exact]))))
    derivative_error = float(
        np.max(abs(basis(check, nu=1) @ local - np.column_stack([a[1] for a in exact])))
    )
    np.testing.assert_allclose(value_error, 0, atol=2e-13)
    np.testing.assert_allclose(derivative_error, 0, atol=2e-11)
    count = len(local)
    fields = 3 if family == "joined" else 3 * len(charts)
    coefficients = np.zeros((len(charts) * (count - 1) + 1, 2 * m + 1, fields))
    for patch in range(len(charts)):
        rows = slice(patch * (count - 1), patch * (count - 1) + count)
        samples = local[::-1, patch] if patch < len(charts) // 2 else local[:, patch]
        first = 0 if family == "joined" else 3 * patch
        for phase, mode in enumerate((0, 1, m + 1)):
            if family == "joined" and patch:
                np.testing.assert_allclose(
                    coefficients[rows.start, mode, phase], samples[0], atol=2e-14
                )
            coefficients[rows, mode, first + phase] = samples
    nodes, width = coefficients.shape[:2]
    fixed = np.r_[np.arange(width), np.arange((nodes - 1) * width + 1, nodes * width)]
    free = np.setdiff1d(np.arange(nodes * width), fixed)
    np.testing.assert_array_equal(coefficients.reshape(nodes * width, -1)[fixed], 0)
    return coefficients, free, value_error, derivative_error


def main():
    """Compare predicted and physical signed moments on one history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--magnetic", type=Path, nargs="+", required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--longitudes", type=int, default=640)
    parser.add_argument("--test-family", choices=("interior", "joined"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    if any(output.with_suffix(s).exists() for s in (".json", ".npz", ".progress.json")):
        parser.error("Choose fresh output files; preserve previous evidence.")
    if min(args.orders) < 2 or args.longitudes < 3:
        parser.error("Use positive resolved boundary quadrature.")
    started, provenance = perf_counter(), {}
    parts = args.trajectory.parent
    saved, report = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    manifest_path = parts / "inputs.json"
    provenance[str(manifest_path)] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    initial_path = Path(json.loads(manifest_path.read_text())["solve"]).with_suffix(".npz")
    seed, seed_report = read_arrays(initial_path, provenance)
    if report["provenance"][str(initial_path)] != seed_report["sha256"]:
        raise ValueError("Initialization does not belong to this history.")
    columns = [
        read_arrays(parts / f"direction-{i:03d}.npz", provenance)[0]
        for i in range(1, report["dimension"] + 1)
    ]
    V, HV, WV = (np.column_stack([a[key] for a in columns]) for key in ("V", "HV", "WV"))
    scale, multiplier = seed["scale"], report["controls"]["drive_scale"]
    Q = scale[:, None] * V
    z = Q.T @ (scale[:, None] * (saved["state"] - multiplier * seed["state"][:, None]))
    dz = Q.T @ (scale[:, None] * saved["rate"])
    reconstruction = [
        np.linalg.norm(scale[:, None] * error, axis=0)
        for error in (
            V @ z + multiplier * seed["state"][:, None] - saved["state"],
            V @ dz - saved["rate"],
        )
    ]
    residual = HV @ dz + WV @ z + multiplier * seed["residual"][:, None]
    del columns, V, HV, WV, Q
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed geometry.")
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    nt, normals, magnetic_reports = len(saved["times"]), {}, []
    for magnetic_path in args.magnetic:
        path = magnetic_path.with_suffix(".npz")
        label = str(path.with_suffix(".json"))
        if label in normals:
            raise ValueError("Each magnetic observation must be distinct.")
        metadata = path.with_suffix(".json")
        mr = json.loads(metadata.read_text())
        provenance[str(metadata)] = hashlib.sha256(metadata.read_bytes()).hexdigest()
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        if provenance[str(path)] != mr["sha256"] or mr["trajectory_sha256"] != report["sha256"]:
            raise ValueError("Magnetic record does not match its data or this history.")
        if mr["provenance"][str(geometry_path)] != provenance[str(geometry_path)]:
            raise ValueError("Magnetic observer used different geometry.")
        # Read boundary arrays without loading the volume samples.
        with np.load(path) as data:
            np.testing.assert_array_equal(data["times"], saved["times"])
            current, traces, ell = (
                data["current_boundary"][..., nt:],
                data["traces"][..., nt:],
                data["degrees"],
            )
        upper = traces[1, 0] - OUTER * current[1, 1]
        normal = np.stack(
            [
                current[i, 0] + potential_modes(ell, r, traces[0, 0], upper)[0]
                for i, r in enumerate((INNER, OUTER))
            ]
        )
        normals[label] = (ell, normal)
        magnetic_reports.append(str(metadata))
    degree = int(max(max(ell) for ell, _ in normals.values()))
    if args.longitudes <= 2 * degree:
        parser.error("Resolve the retained magnetic longitude band.")
    basis = SHBasis(degree, degree, legendre_method="scipy")
    degrees = np.asarray(basis.n)
    rows, arrays, offset = [], {}, len(saved["amplitudes"])
    for upper in (False, True):
        name, radius, charts, coordinate = (
            ("upper", OUTER, UPPER_CHARTS, upper_meridian)
            if upper
            else ("lower", INNER, CHARTS, meridian)
        )
        coefficients, free, value_error, derivative_error = potential_test_coefficients(
            report["options"][name + "_scalar"], charts, family=args.test_family
        )
        tests = coefficients.reshape(-1, coefficients.shape[-1])[free]
        predicted = -(tests.T @ residual[offset : offset + len(tests)]) / radius**2
        offset += len(tests)
        for order in args.orders:
            electric = np.zeros((tests.shape[1], nt))
            moments = np.zeros((basis.coefficient_count, tests.shape[1]))
            checked_patches = set()
            for block, (table, area) in enumerate(
                boundary_quadrature(
                    report["options"],
                    geometry,
                    upper=upper,
                    order=order,
                    longitudes=args.longitudes,
                    harmonic_degree=degree,
                )
            ):
                region = "cap" if table["region"][0] else "closed"
                patch = charts.index((region, int(table["leg"][0])))
                take = (
                    slice(None)
                    if args.test_family == "joined"
                    else slice(3 * patch, 3 * patch + 3)
                )
                angle, phi = table["labels"][:, :2].T
                q, dq = coordinate(angle, region)
                bubble, slope = potential_test_shape(
                    q, patch, len(charts), family=args.test_family
                )
                phase = np.column_stack((np.ones_like(phi), np.cos(phi), np.sin(phi)))
                dphase = np.column_stack((np.zeros_like(phi), -np.sin(phi), np.cos(phi)))
                dual = dual_vectors(table["surface_jacobian"])[0]
                gradient = dual[:, 0, :, None] * (slope * dq)[:, None, None] * phase[:, None]
                gradient += dual[:, 1, :, None] * bubble[:, None, None] * dphase[:, None]
                if patch not in checked_patches:
                    indices = np.linspace(0, len(q) - 1, 17, dtype=int)
                    sample = {key: value[indices] for key, value in table.items()}
                    local_coefficients = coefficients[..., take]
                    values, native_gradient, _ = hodge_fields(
                        np.concatenate(
                            (local_coefficients, np.zeros_like(local_coefficients)), axis=-1
                        ),
                        sample,
                        *report["options"][name + "_scalar"][:2],
                        degree=report["options"][name + "_scalar"][-1],
                        charts=charts,
                        coordinate=coordinate,
                        radius=radius,
                    )
                    np.testing.assert_allclose(
                        values[:, :3], (bubble[:, None] * phase)[indices], rtol=3e-11, atol=3e-13
                    )
                    np.testing.assert_allclose(
                        native_gradient, gradient[indices], rtol=3e-10, atol=3e-11
                    )
                    checked_patches.add(patch)
                rotated = np.cross(table["points"][..., None] / radius, gradient, axis=1)
                _, E, _ = boundary_fields(
                    saved,
                    report["options"],
                    table,
                    upper=upper,
                    field=field,
                    drive_scale=multiplier,
                )
                solid_angle = area / radius**2
                electric[take] -= np.einsum("p,pck,pcf->kf", solid_angle, rotated, E[..., :nt])
                moments[:, take] += source_pairings(
                    table["points"],
                    basis,
                    solid_angle[:, None] * bubble[:, None] * phase,
                    method="ducc",
                )
                if block % 32 == 0:
                    print(
                        "Potential-row observation",
                        name,
                        order,
                        block,
                        perf_counter() - started,
                        flush=True,
                    )
            for label, (ell, normal) in normals.items():
                selected = degrees <= max(ell)
                np.testing.assert_array_equal(degrees[selected], ell)
                magnetic = moments[selected].T @ normal[int(upper)]
                physical = magnetic + electric
                delta = physical - predicted
                defect_norm = np.linalg.norm(physical, axis=0)
                difference_norm = np.linalg.norm(delta, axis=0)
                rows.append(
                    dict(
                        boundary=name,
                        order=order,
                        longitudes=args.longitudes,
                        magnetic=label,
                        test_labels=(
                            ["joined-" + phase for phase in ("constant", "cos1", "sin1")]
                            if args.test_family == "joined"
                            else [
                                f"{region}-leg{leg}-{phase}"
                                for region, leg in charts
                                for phase in ("constant", "cos1", "sin1")
                            ]
                        ),
                        electric_moments_T_per_s=(MAGNETIC_SCALE_T * electric).tolist(),
                        magnetic_moments_T_per_s=(MAGNETIC_SCALE_T * magnetic).tolist(),
                        physical_defect_T_per_s=(MAGNETIC_SCALE_T * physical).tolist(),
                        predicted_defect_T_per_s=(MAGNETIC_SCALE_T * predicted).tolist(),
                        difference_T_per_s=(MAGNETIC_SCALE_T * delta).tolist(),
                        relative_difference_by_time=[
                            float(a / b) if b != 0 else None
                            for a, b in zip(difference_norm, defect_norm, strict=True)
                        ],
                        polynomial_value_error=value_error,
                        polynomial_derivative_error=derivative_error,
                    )
                )
                print(
                    "Compared potential rows",
                    {
                        k: rows[-1][k]
                        for k in ("boundary", "order", "magnetic", "relative_difference_by_time")
                    },
                    flush=True,
                )
            arrays[f"{name}_q{order}_test_harmonic_integrals"] = moments
            arrays[f"{name}_q{order}_electric"] = electric
            arrays[f"{name}_predicted"] = predicted
            output.with_suffix(".progress.json").write_text(
                json.dumps(
                    dict(rows=rows, elapsed_seconds=perf_counter() - started),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    if offset != len(residual):
        raise ValueError("Free-potential row ordering did not cover the full state.")
    for function in (
        boundary_fields,
        boundary_quadrature,
        potential_modes,
        load_tube_geometry,
        igrf_snapshot,
        dual_vectors,
        source_pairings,
    ):
        path = Path(function.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        times_s=saved["times"].tolist(),
        trajectory=str(args.trajectory),
        units="Signed angular moments of dimensionless test functions times physical Brdot+curl(E), in T/s. No fitted scale or offset.",
        reconstruction_errors=[a.tolist() for a in reconstruction],
        test_family=args.test_family,
        options=dict(orders=args.orders, longitudes=args.longitudes),
        magnetic_reports=magnetic_reports,
        rows=rows,
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
        sha256=hashlib.sha256(output.with_suffix(".npz").read_bytes()).hexdigest(),
        full_model_accepted=False,
    )
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed", output, flush=True)


if __name__ == "__main__":
    main()
