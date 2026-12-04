"""Separate both endpoint fields in the upper field-line charts.

The upper observer joins two caps on their actual grazing curve and
uses the same scalar Poisson primitive as the four-chart lower observer.
Only observations are projected: the magnetic state and boundary laws
remain untouched. Interpolation uses the native quadrature coordinate;
controls vary both that interpolation and the Hodge mesh.
Saved direct endpoint fields measure the reconstruction error separately
from the CF mapping and rotational contributions.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import CHARTS as LOWER_CHARTS
from closed_hodge_check import dual_vectors, fourier, hodge_fields, splines, surface_poisson
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import INNER, OUTER, read_steady

CHARTS = (("cap", 1), ("cap", 0))


def meridian(angle, region):
    """Upper latitude coordinate regular at equator and poles."""
    return 2 * angle / np.pi, np.full_like(angle, 2 / np.pi)


def sampling_coordinate(angle):
    """Native Gauss parameter: sin(angle)=sin(pi*s/2)^2.

    Interpolating in latitude instead clusters the grazing nodes so
    strongly that high-order local polynomials amplify errors severely.
    This coordinate change alters interpolation, not the physical field.
    """
    return 2 / np.pi * np.arcsin(np.sqrt(np.sin(angle)))


def interpolate_meridian(nodes, values, target, count):
    """Local polynomial interpolation of native Cartesian samples."""
    if count < 2 or count > len(nodes):
        raise ValueError("Use at least two and no more than all native meridional samples.")
    starts = np.clip(np.searchsorted(nodes, target) - count // 2, 0, len(nodes) - count)
    result = np.empty((len(target), *values.shape[1:]))
    for start in np.unique(starts):
        rows = starts == start
        interpolator = BarycentricInterpolator(
            nodes[start : start + count], values[start : start + count]
        )
        result[rows] = interpolator(target[rows])
    return result


def chart_samples(geometry, table, electric, intervals, order, interpolation_order):
    """Interpolate E; use direct geometry and knot-split quadrature."""
    nv = len(np.unique(table["labels"][:, 1]))
    v = np.arange(nv) * 2 * np.pi / nv
    z, w = roots_legendre(order)
    edges = np.unique(splines(intervals).t)
    mid, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
    q = (mid[:, None] + half[:, None] * z).ravel()
    weights = (half[:, None] * w).ravel()
    for chart in CHARTS:
        leg = chart[1]
        take = table["leg"] == leg
        labels = table["labels"][take].reshape(-1, nv, 3)
        np.testing.assert_allclose(
            labels[:, :, 1], np.broadcast_to(v, labels.shape[:2]), atol=1e-14
        )
        nodes = sampling_coordinate(labels[:, 0, 0])
        E = interpolate_meridian(
            nodes,
            electric[take].reshape(len(nodes), nv, 3, -1),
            sampling_coordinate(q * np.pi / 2),
            interpolation_order,
        )
        for i, value in enumerate(q):
            labels = np.column_stack((np.full(nv, value * np.pi / 2), v, np.zeros(nv)))
            x, J = tube_jacobian(geometry["cap"], labels)
            jacobian = J[:, :2, leg].copy()
            jacobian[:, 0] *= np.pi / 2
            dual, area = dual_vectors(jacobian)
            n = x[:, leg] / OUTER
            # Independent analytic gradient and rotation, not a solved
            # or interpolated field. Its unused Hodge part is a control.
            axis = np.array([0.3, -0.4, 0.7])
            gradient = (axis - n * (n @ axis)[:, None]) / OUTER
            controls = np.stack((gradient, np.cross(n, gradient)), axis=-1)
            yield (
                chart,
                value,
                dual,
                n,
                area * weights[i] * (2 * np.pi / nv),
                np.concatenate((E[i], controls), axis=-1),
            )


def cap_mapping_moments(geometry, lower, upper, degree, longitude, nv, order):
    """Pair CF voltage mismatch with bounded, mean-free cap currents.

    Each endpoint tuple is (CF coefficients, spline intervals, order).
    The physical tests have alpha=[P_p(2*mu-1)-(-1)^p]/mu, with
    mu=sin(angle), the usual polar envelope and Fourier factor. Subtract
    their net flux with the constant-alpha mode, exactly as in the
    model's bounded cap-current coordinates. No interface residue or
    sheet is added. Every lower/upper Hodge knot splits the quadrature.

    Return raw source work and the L2 norm of its signed flux density
    with respect to dmu*dv. Work divided by that norm and sqrt(2*pi)
    is a voltage diagnostic, NOT the solver's dissipation norm.
    """
    if degree < 4 or longitude < 0 or nv <= 2 * longitude:
        raise ValueError("Use bounded cap degrees >= 4 and resolved longitude tests.")
    lc, lk, lm = lower
    uc, uk, um = upper
    lb, ub = splines(lk), splines(uk)
    le, ue = np.unique(lb.t), np.unique(ub.t)
    edges = np.union1d(np.sqrt(le * (2 - le)), np.sin(np.pi * ue / 2))
    z, w = roots_legendre(order)
    mid, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
    mu = (mid[:, None] + half[:, None] * z).ravel()
    weights = (half[:, None] * w).ravel()
    angle, v = np.arcsin(mu), np.arange(nv) * 2 * np.pi / nv
    # Stable lower q=1-cos(a), and upper q=2*a/pi.
    lq, uq = mu**2 / (1 + np.sqrt(1 - mu**2)), 2 * angle / np.pi
    voltage = []
    for leg in (0, 1):
        values = []
        for C, basis, q, m, charts in ((lc, lb, lq, lm, LOWER_CHARTS), (uc, ub, uq, um, CHARTS)):
            patch, count = charts.index(("cap", leg)), len(basis.c) - 1
            block = C[patch * count : (patch + 1) * count + 1]
            if patch < len(charts) // 2:
                block = block[::-1]
            values.append(
                np.einsum("qi,imf,vm->qvf", basis(q), block, fourier(v, m)[0], optimize=True)
            )
        voltage.append(values[1] - values[0])
    delta = np.stack(voltage, axis=-2)
    polynomial = legvander(2 * mu - 1, degree)[:, 4:] - (-1.0) ** np.arange(4, degree + 1)
    size = (degree - 3, 2 * longitude + 1)
    work = np.zeros((*size, 2, lc.shape[-1]))
    balance, norm, cross = np.zeros((3, *size))
    base_work = np.zeros((2, lc.shape[-1]))
    base_flux = base_norm = 0.0
    for i, a in enumerate(angle):
        density = current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            a,
            v,
            radial_degree=0,
            longitude_degree=longitude,
            cap_profile="grazing",
        ) / np.cos(a)
        # du/da has cancelled the 1/mu grazing factor in the source
        # primitive; dividing by cos(a) changes da to dmu, not physics.
        A, W = polynomial[i, :, None], weights[i] * 2 * np.pi / nv
        constant = 2 * mu[i] * density[:, 0]
        work += A[..., None, None] * np.einsum("vm,vlf->mlf", density, delta[i])[None] * W
        balance += A * density.sum(axis=0)[None] * W
        norm += A**2 * (density**2).sum(axis=0)[None] * W
        cross += A * (density.T @ constant)[None] * W
        base_flux += constant.sum() * W
        base_work += np.einsum("v,vlf->lf", constant, delta[i]) * W
        base_norm += (constant @ constant) * W
    mean = balance / base_flux
    work -= mean[..., None, None] * base_work
    return work, np.sqrt(norm - 2 * mean * cross + mean**2 * base_norm)


def cf_longitude_bands(lower, upper, endpoint, upper_endpoint, bands):
    """Partition the actual CF ribbon voltage, not a current-test norm.

    Endpoint tuples hold CF coefficients, spline intervals and Fourier
    order. Orders refer to the shared field-line chart longitude, not
    geographic longitude or spherical-harmonic degree. Filtering scalar
    coefficients retains the physical metric when evaluating gradients.
    This decomposition diagnoses the saved solution; it does not fix it.
    """
    result = []
    for start, stop in bands:
        voltages = []
        for data, table, is_upper in ((lower, endpoint, False), (upper, upper_endpoint, True)):
            C, k, m = data
            orders = np.r_[0, np.arange(1, m + 1), np.arange(1, m + 1)]
            selected = C * ((orders >= start) & (orders <= stop))[None, :, None]
            # hodge_fields expects CF and DF columns; the latter vanish.
            selected = np.concatenate((selected, np.zeros_like(selected)), axis=-1)
            options = dict(charts=CHARTS, coordinate=meridian, radius=OUTER) if is_upper else {}
            _, cf, _ = hodge_fields(selected, table, k, m, **options)
            voltages.append(edge_voltages(endpoint, cf, upper=is_upper))
        result.append(voltages[1] - voltages[0])
    return np.stack(result)


def main():
    """Refine a fixed sampled field, retaining signed error budgets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--samples", type=Path, required=True, help="Completed upper_hodge_check JSON."
    )
    parser.add_argument("--intervals", type=int, nargs="+", default=[16, 32, 48])
    parser.add_argument("--longitude-degree", type=int, default=48)
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--interpolation-order", type=int, default=12)
    parser.add_argument("--current-tests", type=int, nargs=2, metavar=("DEGREE", "ORDER"))
    parser.add_argument("--current-quadrature", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    observed = json.loads(args.validation.read_text())
    sample_report = json.loads(args.samples.read_text())
    if digest(args.validation) != sample_report["provenance"][str(args.validation)]:
        raise ValueError("Use upper samples from this identical validation batch.")
    arrays_path = args.samples.with_suffix(".npz")
    if digest(arrays_path) != sample_report["arrays_sha256"]:
        raise ValueError("Changed sampled upper fields.")
    with np.load(arrays_path) as saved:
        table = {k: saved[k] for k in ("points", "labels", "region", "leg", "weights")}
        electric, states = saved["electric"], saved["states"]
    path = Path(observed["options"]["steady"])
    h, geometry, report = read_steady(path)
    if report["sha256"] != observed["reference_sha256"]:
        raise ValueError("Use the identical physical state.")
    nv = len(np.unique(table["labels"][:, 1]))
    if min(args.intervals) < 2 or args.longitude_degree < 0 or 2 * args.longitude_degree >= nv:
        parser.error("Use positive meshes and a longitude order below native Nyquist.")
    paths = [
        args.validation,
        args.samples,
        arrays_path,
        path,
        path.with_suffix(".json"),
        Path(report["geometry"]),
        Path(__file__),
    ]
    paths.extend(
        Path(function.__code__.co_filename)
        for function in (
            surface_poisson,
            hodge_fields,
            tube_jacobian,
            current_flux_density,
            source_profile,
            edge_voltages,
            read_steady,
            digest,
        )
    )
    provenance = {str(p): digest(p) for p in paths}
    lower = []
    for column, key in enumerate(("seed_work_checkpoint", "final_work_checkpoint")):
        p = Path(report[key])
        if digest(p) != report["work_checkpoints"][str(p)]:
            raise ValueError("Changed lower work audit.")
        with np.load(p) as saved:
            np.testing.assert_array_equal(saved["state"], states[:, column])
            lower.append(saved["potentials"])
        provenance[str(p)] = digest(p)
    lower = np.concatenate(lower, axis=-1)[..., [0, 2, 1, 3]]
    probes = []
    for record in observed["observations"]:
        p = Path(record["path"])
        if digest(p) != record["sha256"]:
            raise ValueError("Changed direct endpoint fields.")
        provenance[str(p)] = record["sha256"]
        with np.load(p) as saved:
            endpoint = dict(saved)
        if "upper_electric" not in endpoint:
            continue
        _, cf, df = hodge_fields(lower, endpoint, *report["physical_work_rule"][:2])
        upper = dict(
            points=endpoint["upper_points"],
            labels=endpoint["labels"].copy(),
            region=endpoint["region"],
            leg=endpoint["leg"],
        )
        upper["labels"][:, 2] = 0
        _, J = tube_jacobian(geometry["cap"], upper["labels"])
        upper["surface_jacobian"] = J[np.arange(len(J)), :2, upper["leg"]]
        probes.append(
            (p, endpoint, upper, edge_voltages(endpoint, cf), edge_voltages(endpoint, df))
        )
    bands = []
    if args.current_tests:
        cutoff = int(h["cap_longitude_degree"])
        maximum = max(args.longitude_degree, report["physical_work_rule"][1])
        limits = sorted({0, cutoff + 1, args.current_tests[1] + 1, maximum + 1})
        bands = [
            (a, min(b - 1, maximum))
            for a, b in zip(limits[:-1], limits[1:], strict=True)
            if a <= maximum
        ]
    outputs, checks, moments, started = {}, [], [], perf_counter()
    for intervals in args.intervals:
        coeff = surface_poisson(
            chart_samples(
                geometry,
                table,
                electric,
                intervals,
                args.quadrature_order,
                args.interpolation_order,
            ),
            intervals,
            args.longitude_degree,
            nv,
            source="electric",
            charts=CHARTS,
        )
        outputs[f"coefficients_k{intervals}"] = coeff
        if args.current_tests:
            P, M = args.current_tests
            work, norm = cap_mapping_moments(
                geometry,
                (lower[..., :2], *report["physical_work_rule"][:2]),
                (coeff[..., :2], intervals, args.longitude_degree),
                P,
                M,
                report["physical_work_rule"][2],
                args.current_quadrature,
            )
            normalized = work / norm[..., None, None] / np.sqrt(2 * np.pi)
            normalized *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
            outputs[f"mapping_work_k{intervals}"] = work
            outputs[f"mapping_test_norm_k{intervals}"] = norm
            degrees = np.broadcast_to(np.arange(4, P + 1)[:, None], norm.shape)
            orders = np.broadcast_to(np.r_[0, np.repeat(np.arange(1, M + 1), 2)], norm.shape)
            high_p, high_m = degrees > h["cap_degree"], orders > h["cap_longitude_degree"]
            for name, selected in (
                ("retained", ~high_p & ~high_m),
                ("higher_degree", high_p & ~high_m),
                ("higher_order", ~high_p & high_m),
                ("both_higher", high_p & high_m),
            ):
                if not np.any(selected):
                    continue
                positions = np.argmax(abs(normalized[selected]), axis=0)
                moments.append(
                    dict(
                        intervals=intervals,
                        group=name,
                        maximum_normalized_voltage_V=np.max(
                            abs(normalized[selected]), axis=0
                        ).tolist(),
                        worst_degrees=degrees[selected][positions].tolist(),
                        worst_orders=orders[selected][positions].tolist(),
                    )
                )
        for p, endpoint, upper, lcf, ldf in probes:
            band_voltage = (
                cf_longitude_bands(
                    (lower[..., :2], *report["physical_work_rule"][:2]),
                    (coeff[..., :2], intervals, args.longitude_degree),
                    endpoint,
                    upper,
                    bands,
                )
                if bands
                else None
            )
            _, ucf, udf = hodge_fields(
                coeff,
                upper,
                intervals,
                args.longitude_degree,
                charts=CHARTS,
                coordinate=meridian,
                radius=OUTER,
            )
            normal = upper["points"] / OUTER
            axis = np.array([0.3, -0.4, 0.7])
            gradient = (axis - normal * (normal @ axis)[:, None]) / OUTER
            analytic = np.stack((gradient, np.cross(normal, gradient)), axis=-1)
            control_error = np.linalg.norm(
                ucf[..., 2:] + udf[..., 2:] - analytic, axis=(0, 1)
            ) / np.linalg.norm(analytic, axis=(0, 1))
            control_leak = np.array(
                [np.linalg.norm(udf[..., 2]), np.linalg.norm(ucf[..., 3])]
            ) / np.linalg.norm(analytic, axis=(0, 1))
            ucf, udf = (edge_voltages(endpoint, E[..., :2], upper=True) for E in (ucf, udf))
            lo = edge_voltages(endpoint, endpoint["electric"])
            up = edge_voltages(endpoint, endpoint["upper_electric"], upper=True)
            checks.append(
                dict(
                    observation=str(p),
                    intervals=intervals,
                    cf_mismatch_V=(ucf - lcf).tolist(),
                    cf_longitude_band_V=band_voltage.tolist() if bands else None,
                    upper_df_V=udf.tolist(),
                    minus_lower_df_V=(-ldf).tolist(),
                    upper_reconstruction_error_V=(ucf + udf - up).tolist(),
                    lower_reconstruction_error_V=(lcf + ldf - lo).tolist(),
                    ribbon_V=(up - lo).tolist(),
                    control_reconstruction_relative=control_error.tolist(),
                    control_leakage_relative=control_leak.tolist(),
                )
            )
        print(
            "Completed upper chart Hodge",
            intervals,
            "seconds",
            perf_counter() - started,
            flush=True,
        )
    if any(digest(Path(p)) != expected for p, expected in provenance.items()):
        raise ValueError("An input or numerical source changed during this observation.")
    np.savez_compressed(args.output.with_suffix(".npz"), **outputs)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                changes_state=False,
                full_model_accepted=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                cases=observed["cases"],
                checks=checks,
                current_tests=moments,
                longitude_bands=bands,
                current_test_normalization="source-flux L2 in (sin(angle), longitude) times sqrt(2*pi)",
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
