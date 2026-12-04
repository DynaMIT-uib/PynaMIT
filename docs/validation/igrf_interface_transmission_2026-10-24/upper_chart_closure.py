"""Test steady upper closure in one nonoverlapping scalar space.

Hold FACs, sheets and lower fields fixed. Write g=g_current-n cross
grad(U). The boundary law E_t=Z g+drive has zero surface curl when

    integral (n cross grad(v)).Z.(n cross grad(U))
      = integral (n cross grad(v)).(Z g_current+drive).

This is a weighted scalar Poisson problem. Reuse the joined-chart
variational solver with sqrt(Z)-weighted test gradients, not a second
matrix assembly or a mixed SH/regional coordinate conversion. The
continuous scalar trace and natural flux balance retain the interface
equation; its electric jump must also be checked independently.
This is a fixed-current control, not a new coupled trajectory.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import dual_vectors, fourier, hodge_fields, splines, surface_poisson
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, boundary_electric, igrf_snapshot
from steady_ribbon_checks import upper_geometry
from upper_chart_hodge import CHARTS, meridian


def impedance_samples(
    geometry, field, current, rule, *, drive_scale=1, current_degree=3, potential_degree=3
):
    """Weighted scalar gradients and physical forcing on both caps.

    Current=(CF/DF potentials, intervals, Fourier order). Rule gives
    trial intervals, Fourier order, longitude nodes and Gauss order.
    The fixed current is evaluated from its analytic spline derivatives,
    not interpolated native Green samples or a residual matrix.
    """
    C, k, current_m = current
    intervals, _, nv, order = rule
    basis = splines(k, current_degree)
    count = len(basis.c)
    # The prescribed current has its own knots. Resolve both spaces
    # in the work integral instead of holding source quadrature fixed.
    edges = np.union1d(splines(intervals, potential_degree).t, basis.t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    weights = (np.diff(edges)[:, None] * w).ravel() / 2
    v = np.arange(nv) * 2 * np.pi / nv
    V, Vv = fourier(v, current_m)
    for patch, chart in enumerate(CHARTS):
        leg = chart[1]
        block = C[patch * (count - 1) : patch * (count - 1) + count]
        if patch == 0:
            block = block[::-1]
        for value, weight in zip(q, weights, strict=True):
            labels = np.column_stack((np.full(nv, value * np.pi / 2), v, np.zeros(nv)))
            x, J = tube_jacobian(geometry["cap"], labels)
            x, jac = x[:, leg], J[:, :2, leg].copy()
            jac[:, 0] *= np.pi / 2
            dual, area = dual_vectors(jac)
            n = x / OUTER
            derivative_q = V @ np.einsum("i,imf->mf", basis(value, nu=1), block)
            derivative_v = Vv @ np.einsum("i,imf->mf", basis(value), block)
            gradient = dual[:, 0, :, None] * derivative_q[:, None]
            gradient += dual[:, 1, :, None] * derivative_v[:, None]
            cf, stream = np.split(gradient, 2, axis=-1)
            g = -cf - np.cross(n[..., None], stream, axis=1)
            B = field(x)[0]
            magnitude = np.linalg.norm(B, axis=1)
            rate = (
                MAGNETIC_SCALE_T
                * magnitude
                / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
                / REFERENCE_RADIUS_M
            )
            velocity = 100 * np.cross([0, 0, 1], n)
            drive = -drive_scale * np.cross(velocity, B) / REFERENCE_RADIUS_M
            rotated = np.cross(n[:, None], dual).transpose(0, 2, 1)
            weighted, _ = upper_work_factor(
                n, B / magnitude[:, None], rate, np.ones(nv), rotated, np.zeros_like(x)
            )
            forcing, affine = upper_work_factor(
                n, B / magnitude[:, None], rate, np.ones(nv), g, drive
            )
            forcing = forcing.reshape(nv, 3, -1) + affine.reshape(nv, 3, 1)
            yield (
                chart,
                value,
                weighted.reshape(nv, 3, 2).transpose(0, 2, 1),
                n,
                area * weight * 2 * np.pi / nv,
                forcing,
            )


def path_quadrature(geometry, endpoint, intervals, current_intervals, order):
    """Split the same physical rectangle at all meridional basis knots.

    Recover orientation from the saved physical tangents. Changing
    quadrature must not change the path, field-line labels or units.
    """
    a, v = endpoint["labels"][:, :2].T
    amin, amax, vmin, vmax = a.min(), a.max(), v.min(), v.max()
    original = upper_geometry(geometry, endpoint)
    masks = (v == vmin, v == vmax, a == amin, a == amax)
    signs = [
        np.sign(
            np.einsum(
                "pc,pc->",
                endpoint["upper_tangent"][take],
                original["surface_jacobian"][take, axis],
            )
        )
        for take, axis in zip(masks, (0, 0, 1, 1), strict=True)
    ]
    if not np.all(np.abs(signs) == 1) or len(np.unique(endpoint["leg"])) != 1:
        raise ValueError("Require an oriented rectangular cap path on one leg.")
    knots = np.union1d(splines(intervals).t, splines(current_intervals).t) * np.pi / 2
    edges = np.r_[amin, knots[(knots > amin) & (knots < amax)], amax]
    z, w = roots_legendre(order)
    angles = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    wa = (np.diff(edges)[:, None] * w).ravel() / 2
    zv, wv = roots_legendre(4 * order)
    longitudes = (vmin + vmax + (vmax - vmin) * zv) / 2
    wv = wv * (vmax - vmin) / 2
    labels, weights, axes = [], [], []
    for edge, sign in enumerate(signs):
        if edge < 2:
            labels.append(
                np.column_stack(
                    (angles, np.full(len(angles), (vmin, vmax)[edge]), np.zeros(len(angles)))
                )
            )
            weights.append(sign * wa)
            axes.append(np.zeros(len(angles), dtype=int))
        else:
            labels.append(
                np.column_stack(
                    (
                        np.full(len(longitudes), (amin, amax)[edge - 2]),
                        longitudes,
                        np.zeros(len(longitudes)),
                    )
                )
            )
            weights.append(sign * wv)
            axes.append(np.ones(len(longitudes), dtype=int))
    labels = np.concatenate(labels)
    table = upper_geometry(
        geometry,
        dict(
            labels=labels,
            region=np.ones(len(labels), dtype=int),
            leg=np.full(len(labels), endpoint["leg"][0]),
        ),
    )
    table["upper_tangent"] = (
        table["surface_jacobian"][np.arange(len(labels)), np.concatenate(axes)]
        * np.concatenate(weights)[:, None]
    )
    return table


def main():
    """Refine the upper equation of one completed steady solution."""
    from experiments.igrf.boundary_geometry import upper_potential_traces
    from kompe.math import as_linear_map
    from steady_check import read_steady
    from upper_current_poisson import current_potentials

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=4,
        action="append",
        required=True,
        metavar=("INTERVALS", "FOURIER", "LONGITUDES", "GAUSS"),
    )
    parser.add_argument("--degree", type=int, help="Default: the saved potential degree.")
    parser.add_argument(
        "--current-rule", type=int, nargs=4, help="Default: the saved upper source-inverse rule."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve evidence; choose a fresh output.")
    h, geometry, solved = read_steady(args.steady)
    observed = json.loads(args.validation.read_text())
    if (
        not observed["checks_complete"]
        or observed["dynamic_solve"]
        or observed["reference_sha256"] != solved["sha256"]
    ):
        parser.error("Use completed observations of this exact steady state.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    degree = int(trial["upper_spline_degree"]) if args.degree is None else args.degree
    current_rule = args.current_rule or solved["physical_upper_work_rule"]
    inverse_degree = solved["upper_inverse_degree"]
    for intervals, m, nv, order in [current_rule, *args.rule]:
        if min(intervals, order, degree) < 1 or m < 0 or nv <= 2 * m:
            parser.error("Use positive orders and longitude quadrature resolving the space.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.validation,
        Path(solved["geometry"]),
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            current_potentials,
            surface_poisson,
            hodge_fields,
            upper_work_factor,
            upper_potential_traces,
            tube_jacobian,
            load_tube_geometry,
            boundary_electric,
            igrf_snapshot,
            edge_voltages,
            upper_geometry,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    lower = int(trial["upper_interface_start"])
    coordinates = as_linear_map(trial["upper_potential_coordinates"])
    first = lower + coordinates.shape[1]
    # The following closed logarithmic modes have no upper trace.
    raw = (
        h["current_amplitudes"]
        @ h["steady"][first : first + h["current_amplitudes"].shape[1], None]
    )
    started = perf_counter()
    C, charge, _ = current_potentials(
        geometry,
        raw,
        int(h["current_degree"]),
        int(h["current_longitude_degree"]),
        current_rule,
        spline_degree=inverse_degree,
    )
    print("Fixed-current inverse complete", perf_counter() - started, flush=True)
    k, current_m, _, _ = current_rule
    field = igrf_snapshot()
    old_k = int(trial["upper_spline_intervals"])
    old_degree = int(trial["upper_spline_degree"])
    old_m = int(trial["upper_interface_longitude_degree"])
    count, width = 2 * (len(splines(old_k, old_degree).c) - 1) + 1, 2 * old_m + 1
    original = np.zeros((count, width, 1))
    original.reshape(-1, 1)[width : (count - 1) * width + 1] = (
        coordinates @ h["steady"][lower:first, None]
    )

    probes = []
    for record in observed["observations"]:
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            raise ValueError("Changed independent boundary fields.")
        with np.load(path) as saved:
            if "upper_electric" not in saved:
                continue
            endpoint = dict(saved)
        provenance[str(path)] = record["sha256"]
        probes.append((path, endpoint))

    def electric(table, U, intervals, m, potential_degree):
        """Apply the load law without projecting its electric field."""
        _, cf, df = hodge_fields(
            C,
            table,
            k,
            current_m,
            charts=CHARTS,
            coordinate=meridian,
            radius=OUTER,
            degree=inverse_degree,
        )
        magnetic = np.cross(table["points"][..., None] / OUTER, -cf - df, axis=1)
        _, gradient, _ = hodge_fields(
            np.concatenate((U, np.zeros_like(U)), axis=-1),
            table,
            intervals,
            m,
            charts=CHARTS,
            coordinate=meridian,
            radius=OUTER,
            degree=potential_degree,
        )
        _, response, drive = boundary_electric(field, table["points"], magnetic + gradient)
        return response[..., 0] + drive

    parts.mkdir()
    current_path = parts / "current.npz"
    np.savez_compressed(
        current_path, potentials=C, charge=charge, raw=raw, original_potential=original
    )
    result = dict(
        scope=__doc__,
        complete=False,
        full_model_accepted=False,
        fixed_currents=True,
        fixed_lower_boundary=True,
        changes_state=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        reference_sha256=solved["sha256"],
        geometry=solved["geometry"],
        current_rule=current_rule,
        inverse_degree=inverse_degree,
        potential_degree=degree,
        current_sha256=digest(current_path),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        records=[],
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for index, rule in enumerate(args.rule):
        intervals, m, nv, order = rule
        U = surface_poisson(
            impedance_samples(
                geometry,
                field,
                (C, k, current_m),
                rule,
                current_degree=inverse_degree,
                potential_degree=degree,
            ),
            intervals,
            m,
            nv,
            source="electric",
            charts=CHARTS,
            degree=degree,
        )[..., :1]
        row = dict(rule=rule, coefficients=U.size, paths=[])
        for path, endpoint in probes:
            top = upper_geometry(geometry, endpoint)
            # Verify the original scalar uses the saved coordinates.
            original_gradient = upper_potential_traces(trial, geometry, top)[1] @ (
                coordinates @ h["steady"][lower:first, None]
            )
            _, old_gradient, _ = hodge_fields(
                np.concatenate((original, np.zeros_like(original)), axis=-1),
                top,
                old_k,
                old_m,
                charts=CHARTS,
                coordinate=meridian,
                radius=OUTER,
                degree=old_degree,
            )
            np.testing.assert_allclose(
                original_gradient,
                old_gradient,
                rtol=2e-12,
                atol=2e-14 * np.max(abs(original_gradient)),
            )
            direct = edge_voltages(endpoint, endpoint["upper_electric"][..., -1], upper=True)
            low = edge_voltages(endpoint, endpoint["electric"][..., -1])
            old = edge_voltages(
                endpoint, electric(top, original, old_k, old_m, old_degree), upper=True
            )
            new = edge_voltages(endpoint, electric(top, U, intervals, m, degree), upper=True)
            checks = []
            # Resolve knots in both original and refined fields.
            for q in (8, 12):
                table = path_quadrature(geometry, endpoint, intervals, k, q)
                before = edge_voltages(
                    table, electric(table, original, old_k, old_m, old_degree), upper=True
                )
                after = edge_voltages(table, electric(table, U, intervals, m, degree), upper=True)
                checks.append(
                    dict(
                        order=q,
                        points=len(table["points"]),
                        original_upper_V=before.tolist(),
                        refined_upper_V=after.tolist(),
                        original_loop_V=float(before.sum()),
                        refined_loop_V=float(after.sum()),
                    )
                )
            row["paths"].append(
                dict(
                    path=str(path),
                    direct_upper_V=direct.tolist(),
                    lower_V=low.tolist(),
                    source_inverse_upper_V=old.tolist(),
                    refined_upper_V=new.tolist(),
                    direct_ribbon_V=(direct - low).tolist(),
                    refined_ribbon_V=(new - low).tolist(),
                    knot_split_path_checks=checks,
                )
            )

        v = np.arange(max(160, nv)) * 2 * np.pi / max(160, nv)
        interface = upper_geometry(
            geometry,
            dict(
                labels=np.column_stack(
                    (np.zeros(2 * len(v)), np.tile(v, 2), np.zeros(2 * len(v)))
                ),
                leg=np.repeat([0, 1], len(v)),
                region=np.ones(2 * len(v), dtype=int),
            ),
        )
        tangent = interface["surface_jacobian"][:, 1]
        tangent = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        trace = np.einsum("pc,pc->p", electric(interface, U, intervals, m, degree), tangent)
        jump = np.diff(trace.reshape(2, -1), axis=0)
        row["electric_interface_jump_rms_V_per_m"] = float(
            MAGNETIC_SCALE_T * REFERENCE_RADIUS_M * np.sqrt(np.mean(jump**2))
        )
        row["elapsed_seconds"] = perf_counter() - started
        path = parts / f"potential-{index}.npz"
        np.savez_compressed(path, potential=U)
        row.update(arrays=str(path), sha256=digest(path))
        result["records"].append(row)
        for name, expected in provenance.items():
            if digest(Path(name)) != expected:
                raise ValueError(f"Changed input: {name}")
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(row, flush=True)
    result.update(complete=True, elapsed_seconds=perf_counter() - started)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
