"""Compare prepared and freshly integrated steady boundary curls.

Use the SAME steady coefficients and potential gradients on both sides.
This separates source interpolation from potential-space error; neither
a conditional refit nor an energy change is made. The drive, FACs and
separating sheets are retained. Only lower source interpolation is
tested here; this is not a complete boundary or dynamic validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import (
    potential_boundary_modes,
    refined_lower_potential_traces,
)
from experiments.igrf.spectral_energy import refined_current_coordinates
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    footprint_transmission_factor,
)
from scripts.tools.check_igrf_tube_field import lower_current_potential, tube_jacobian


def main():
    """Compare interpolated and direct sources on one steady state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--refinement",
        type=Path,
        help="Coupled potential-refinement report to check instead of the original steady state.",
    )
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument(
        "--reuse-scalars",
        type=Path,
        help="Reuse hashed CF samples, or extend a complete operator table to a finer longitude grid.",
    )
    parser.add_argument(
        "--prepare-operators",
        action="store_true",
        help="Save all current/transmission scalar columns for rebuilding work, not only this state's fields.",
    )
    parser.add_argument(
        "--scalar-grid-orders",
        type=int,
        nargs="+",
        default=[],
        help="Compare paired current/transmission potentials on these Gauss grids. No re-solve.",
    )
    parser.add_argument("--scalar-longitudes", type=int, default=64)
    parser.add_argument(
        "--ring-longitudes",
        type=int,
        default=0,
        help="Check longitude differentiation on two fresh probe rings, at this count and its half/quarter.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prepare_operators and not args.scalar_grid_orders:
        parser.error("Operator preparation needs scalar grid orders.")
    if args.ring_longitudes and (args.ring_longitudes < 16 or args.ring_longitudes % 8):
        parser.error("Ring sampling needs a multiple of eight, at least sixteen.")
    if args.ring_longitudes and args.prepare_operators:
        parser.error("The ring check contracts one state; run operator preparation separately.")
    if args.scalar_grid_orders and (args.scalar_longitudes < 4 or args.scalar_longitudes % 2):
        parser.error("Scalar grids require an even longitude count of at least four.")
    if args.output.exists():
        parser.error("Refusing to overwrite a source comparison.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if digest != report["sha256"]:
        parser.error("History differs from its recorded hash.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Steady trial differs from the history input.")
    options = steady["options"]
    paths = [args.history, args.history.with_suffix(".json"), steady_path]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        path = Path(options[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed boundary source: {path}")
        paths.append(path)
    paths += [
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    with np.load(args.history) as saved:
        h = {
            k: saved[k]
            for k in saved.files
            if k.startswith("trial_")
            or k in ("state", "coordinates", "lifting", "cap_coordinates")
        }
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    state = h["state"][0]
    refinement = None
    if args.refinement is not None:
        details = json.loads(args.refinement.read_text())
        path = args.refinement.with_suffix(".npz")
        if details["history_sha256"] != digest or not details["coupled_steady"]:
            parser.error("Refinement must be a coupled solve of this exact reference history.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != details["sha256"]:
            parser.error("Refined steady state differs from its report.")
        with np.load(path) as saved:
            if "closed_knots" not in saved:
                parser.error("This comparison requires a closed-knot refinement.")
            refinement = {k: saved[k] for k in ("closed_knots", "added")}
            refinement["lower_longitude_degree"] = int(
                saved["lower_longitude_degree"]
                if "lower_longitude_degree" in saved
                else trial["lower_interface_longitude_degree"]
            )
            state = saved["state"]
        provenance.update(
            {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.refinement, path)}
        )
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    count = h["coordinates"].shape[1]
    source, closed, cap = (
        dict(np.load(options[k]))
        for k in ("lower", "closed_current_sources", "cap_current_sources")
    )
    for key in ("points", "labels", "region", "leg"):
        # The same chart labels were evaluated before/after an algebraic
        # geometry rewrite. Permit roundoff, not shifted chart labels.
        tolerance = 64 * np.finfo(float).eps * INNER if key == "points" else 0
        np.testing.assert_allclose(source[key], closed[key], atol=tolerance, rtol=0)
        np.testing.assert_array_equal(source[key], cap["inner_" + key])
    extra = closed["closed_current"].shape[-1]
    raw = h["coordinates"] @ state[first : first + count]
    current = source["sheet_current"] @ raw
    current += closed["closed_current"] @ state[first + count : first + count + extra]
    current += cap["inner_cap_current"] @ state[first + count + extra :]
    gradient = source["footprint_potential"][:, 4:7] @ (
        h["lifting"] @ state[first : first + count]
    )
    values = np.stack((current, gradient), axis=-1)
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for radius, key in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g

    def extra_gradient(table):
        jac = np.empty((len(table["points"]), 3, 3))
        for region in ("closed", "cap"):
            selected = table["region"] == int(region == "cap")
            if np.any(selected):
                _, J = tube_jacobian(geometry[region], table["labels"][selected])
                jac[selected] = J[np.arange(len(J)), :, table["leg"][selected]]
        return (
            refined_lower_potential_traces(
                trial,
                table,
                jac,
                closed_knots=refinement["closed_knots"],
                longitude_degree=refinement["lower_longitude_degree"],
            )[1]
            @ refinement["added"]
        )

    scalar_tables, interface_checks = [], []
    field = igrf_snapshot()
    if args.scalar_grid_orders or args.ring_longitudes:
        embedding, degree, m = refined_current_coordinates(
            h["coordinates"],
            options["closed_degree"],
            options["closed_longitude_degree"],
            h["cap_coordinates"],
            options["cap_longitude_degree"],
        )
        amplitudes = embedding if args.prepare_operators else (embedding @ state[first:])[:, None]
        # Transmission sources use the ORIGINAL cap/sheet profiles,
        # weighted by the physical resistance law. They add no FAC.
        lifting_amplitudes = np.vstack(
            (np.zeros((len(raw) - len(h["lifting"]), count)), h["lifting"])
        )
        if not args.prepare_operators:
            lifting_amplitudes = lifting_amplitudes @ state[first : first + count, None]
        cf_count, lifting_count = amplitudes.shape[1], lifting_amplitudes.shape[1]
        reused = None
        if args.reuse_scalars is not None:
            reused = json.loads(args.reuse_scalars.read_text())
            if (
                reused["history_sha256"] != digest
                or reused["options"]["source_order"] != args.source_order
            ):
                parser.error("Reused scalars must have this history and source order.")
            old_refinement = reused["options"]["refinement"]
            if (old_refinement is None) != (args.refinement is None) or (
                args.refinement is not None
                and reused["provenance"][old_refinement] != provenance[str(args.refinement)]
            ):
                parser.error("Reused scalars must describe this exact steady state.")
            provenance[str(args.reuse_scalars)] = hashlib.sha256(
                args.reuse_scalars.read_bytes()
            ).hexdigest()
        for order in args.scalar_grid_orders:
            table = chart_quadrature(
                geometry,
                "inner",
                order=order,
                longitudes=args.scalar_longitudes,
                coordinate="dipole_mu",
            )
            scalar = np.empty((len(table["points"]), cf_count + lifting_count))
            current_gradient = np.empty((len(table["points"]), 3, cf_count + lifting_count))
            complete = np.zeros(len(table["points"]), dtype=bool)
            if reused is not None:
                path = args.reuse_scalars.with_suffix(f".scalar{order}.npz")
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha != reused["provenance"][str(path)]:
                    parser.error("Reused scalar table differs from its recorded hash.")
                with np.load(path) as previous:
                    if args.prepare_operators:
                        if not reused["options"].get("prepare_operators"):
                            parser.error("Operator extension requires a complete operator table.")
                        np.testing.assert_array_equal(previous["current_amplitudes"], amplitudes)
                        np.testing.assert_array_equal(
                            previous["transmission_amplitudes"], lifting_amplitudes
                        )
                        complete = np.isin(
                            table["labels"][:, 1], np.unique(previous["labels"][:, 1])
                        )
                    selected = (
                        complete if args.prepare_operators else np.ones(len(complete), dtype=bool)
                    )
                    for key in ("points", "labels", "region", "leg"):
                        np.testing.assert_array_equal(table[key][selected], previous[key])
                    columns = (
                        int(previous["current_columns"]) if "current_columns" in previous else 1
                    )
                    if args.prepare_operators:
                        if columns != cf_count:
                            parser.error(
                                "Operator extension must retain the original column split."
                            )
                        scalar[complete] = previous["potential"]
                        current_gradient[complete] = previous["current"]
                    elif columns == 1:
                        scalar[:, :1] = previous["potential"][:, :1]
                        current_gradient[:, :, :1] = previous["current"][:, :, :1]
                    else:
                        np.testing.assert_array_equal(previous["current_amplitudes"], embedding)
                        scalar[:, 0] = previous["potential"][:, :columns] @ state[first:]
                        current_gradient[:, :, 0] = (
                            previous["current"][:, :, :columns] @ state[first:]
                        )
                provenance[str(path)] = sha
            longitudes, membership = np.unique(table["labels"][:, 1], return_inverse=True)
            for i in range(len(longitudes)):
                selected = membership == i
                if np.all(complete[selected]):
                    continue
                samples = {k: v[selected] for k, v in table.items()}
                if reused is None or args.prepare_operators:
                    scalar[selected, :cf_count], current_gradient[selected, :, :cf_count] = (
                        lower_current_potential(
                            geometry,
                            samples,
                            amplitudes,
                            order=args.source_order,
                            radial_degree=degree,
                            longitude_degree=m,
                        )
                    )
                scalar[selected, cf_count:], current_gradient[selected, :, cf_count:] = (
                    lower_current_potential(
                        geometry,
                        samples,
                        lifting_amplitudes,
                        order=args.source_order,
                        radial_degree=3,
                        longitude_degree=12,
                        source_weight=lambda x, xv: footprint_transmission_factor(field, x, xv),
                    )
                )
                if (i + 1) % 8 == 0:
                    print(
                        "Paired scalar preparation", order, i + 1, "/", len(longitudes), flush=True
                    )
            checkpoint = args.output.with_suffix(f".scalar{order}.npz")
            if checkpoint.exists():
                parser.error("Refusing to overwrite scalar source evidence.")
            np.savez_compressed(
                checkpoint,
                **table,
                potential=scalar,
                current=current_gradient,
                fields=np.array(["current", "transmission"]),
                current_columns=cf_count,
                current_amplitudes=amplitudes,
                transmission_amplitudes=lifting_amplitudes,
            )
            provenance[str(checkpoint)] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if args.prepare_operators:
                scalar = np.column_stack(
                    (
                        scalar[:, :cf_count] @ state[first:],
                        scalar[:, cf_count:] @ state[first : first + count],
                    )
                )
                current_gradient = np.stack(
                    (
                        current_gradient[..., :cf_count] @ state[first:],
                        current_gradient[..., cf_count:] @ state[first : first + count],
                    ),
                    axis=-1,
                )
            scalar_tables.append((order, table, scalar[:, :1], "lagrange", None))
            scalar_tables.append((order, table, scalar, "lagrange", None))
            slopes = np.empty_like(scalar)
            for region in ("closed", "cap"):
                selected = table["region"] == int(region == "cap")
                _, J = tube_jacobian(geometry[region], table["labels"][selected])
                a = table["labels"][selected, 0]
                dmu = np.cos(a)
                if region == "closed":
                    dmu *= (
                        INNER * np.sqrt(OUTER) / (INNER + (OUTER - INNER) * np.sin(a) ** 2) ** 1.5
                    )
                slopes[selected] = (
                    np.einsum(
                        "pc,pcf->pf",
                        J[np.arange(selected.sum()), 0, table["leg"][selected]],
                        current_gradient[selected],
                    )
                    / dmu[:, None]
                )
            scalar_tables.append((order, table, scalar[:, :1], "hermite", slopes[:, :1]))
            scalar_tables.append((order, table, scalar, "hermite", slopes))
            # A gradient identity within each chart is not sufficient:
            # the scalar Green potential must also agree across each
            # footprint. Do not enforce agreement by averaging traces.
            longitude = np.arange(128) * 2 * np.pi / 128
            scale = INNER * np.sqrt(np.mean(np.sum(current_gradient**2, axis=1), axis=0))
            for interpolation, derivative in (("lagrange", None), ("hermite", slopes)):
                for leg in (0, 1):
                    traces = []
                    for region, angle in ((0, np.pi / 2), (1, 0.0)):
                        labels = np.column_stack((np.full(128, angle), longitude, np.ones(128)))
                        traces.append(
                            evaluate_lower_source_interpolant(
                                scalar,
                                table,
                                labels,
                                np.full(128, region),
                                np.full(128, leg),
                                mu_derivatives=derivative,
                            )
                        )
                    jump = traces[0] - traces[1]
                    interface_checks.append(
                        dict(
                            grid_order=order,
                            interpolation=interpolation,
                            leg=leg,
                            fields=["current", "transmission"],
                            potential_jump_rms=np.sqrt(np.mean(jump**2, axis=0)).tolist(),
                            potential_jump_relative_to_radius_times_current_rms=(
                                np.sqrt(np.mean(jump**2, axis=0)) / scale
                            ).tolist(),
                        )
                    )
    ring_checks = []
    if args.ring_longitudes:
        # The independent gradient integral supplies dpsi/dlongitude.
        # Compare it with Fourier differentiation of psi itself. This
        # changes sampling only: no FAC, potential or geometry mode is
        # removed, and there is no transverse interpolation on a ring.
        for region, angle in (("closed", 1.3), ("cap", 0.15)):
            longitude = np.arange(args.ring_longitudes) * 2 * np.pi / args.ring_longitudes
            labels = np.column_stack(
                (np.full(len(longitude), angle), longitude, np.ones(len(longitude)))
            )
            points, jac = tube_jacobian(geometry[region], labels)
            ring = dict(
                points=points.reshape(-1, 3),
                labels=np.repeat(labels, 2, axis=0),
                region=np.full(2 * len(labels), int(region == "cap")),
                leg=np.tile(np.arange(2), len(labels)),
            )
            potential = np.empty((len(ring["points"]), 2))
            gradient = np.empty((len(ring["points"]), 3, 2))
            for start in range(0, len(potential), 16):
                part = slice(start, start + 16)
                sample = {k: v[part] for k, v in ring.items()}
                for index, (coefficients, source_degree, source_m, weight) in enumerate(
                    (
                        (amplitudes, degree, m, None),
                        (
                            lifting_amplitudes,
                            3,
                            12,
                            lambda x, xv: footprint_transmission_factor(field, x, xv),
                        ),
                    )
                ):
                    potential[part, index : index + 1], gradient[part, :, index : index + 1] = (
                        lower_current_potential(
                            geometry,
                            sample,
                            coefficients,
                            order=args.source_order,
                            radial_degree=source_degree,
                            longitude_degree=source_m,
                            source_weight=weight,
                        )
                    )
                print(
                    "Source ring",
                    region,
                    start + len(sample["points"]),
                    "/",
                    len(potential),
                    flush=True,
                )
            derivative = np.einsum(
                "plc,plcf->plf", jac[:, 1], gradient.reshape(len(labels), 2, 3, 2)
            )
            checkpoint = args.output.with_suffix(f".{region}-ring.npz")
            if checkpoint.exists():
                parser.error("Refusing to overwrite ring source evidence.")
            np.savez_compressed(
                checkpoint,
                **ring,
                potential=potential,
                gradient=gradient,
                longitude_derivative=derivative,
            )
            provenance[str(checkpoint)] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            for stride in (4, 2, 1):
                ring_values = potential.reshape(len(labels), 2, 2)[::stride]
                direct = derivative[::stride]
                modes = np.fft.fftfreq(len(ring_values), 1 / len(ring_values))
                spectral = np.fft.ifft(
                    1j * modes[:, None, None] * np.fft.fft(ring_values, axis=0), axis=0
                ).real
                ring_checks.append(
                    dict(
                        region=region,
                        angle=angle,
                        longitudes=len(ring_values),
                        fields=["current", "transmission"],
                        relative_longitude_derivative_rms=(
                            np.linalg.norm(spectral - direct, axis=0)
                            / np.linalg.norm(direct, axis=0)
                        ).tolist(),
                    )
                )
                print("Ring derivative", ring_checks[-1], flush=True)
    lines = (("closed", 0.8, 1.3), ("closed", 1.3, 2.4), ("cap", 0.15, 1.7), ("cap", 0.4, 0.7))
    step = 2e-4
    offsets = np.vstack(
        (np.zeros(3), [k * step * e for e in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    prepared, scalar_checks = {}, []
    for region, angle, longitude in lines:
        labels = np.array([angle, longitude, 1.0]) + offsets
        positions, jac = tube_jacobian(geometry[region], labels)
        for leg in (0, 1):
            points, J = positions[:, leg], jac[:, :, leg]
            table = dict(
                points=points,
                labels=labels,
                region=np.full(len(points), int(region == "cap")),
                leg=np.full(len(points), leg),
            )
            particular = evaluate_lower_source_interpolant(
                values, source, labels, table["region"], table["leg"]
            )
            K = particular[..., 0] + np.cross(points / INNER, particular[..., 1])
            K += potential_boundary_modes(
                trial,
                geometry,
                table,
                h["trial_projection"],
                lower=True,
                amplitudes=state[:lc, None],
            )[..., 0]
            if refinement is not None:
                K += np.cross(points / INNER, extra_gradient(table))
            _, E, _ = boundary_electric(field, points, K[..., None], sheet_current=K[..., None])
            E = E[..., 0]
            derivative = np.einsum("s,asc->ac", [1, -8, 8, -1], E[1:].reshape(2, 4, 3)) / (
                12 * step
            )
            curl = (J[0, 1] @ derivative[0] - J[0, 0] @ derivative[1]) / (
                points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
            )
            source_derivative = np.einsum(
                "s,asck->ack", [1, -8, 8, -1], particular[1:].reshape(2, 4, 3, 2)
            ) / (12 * step)
            source_curl = (J[0, 1] @ source_derivative[0] - J[0, 0] @ source_derivative[1]) / (
                points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
            )
            rotated = np.cross(points / INNER, K)
            dk = np.einsum("s,asc->ac", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3)) / (12 * step)
            divergence = (J[0, 1] @ dk[0] - J[0, 0] @ dk[1]) / (
                points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
            )
            prepared[region, angle, longitude, leg] = dict(
                curl=float(curl),
                divergence=float(divergence),
                current_scale=float(np.linalg.norm(K[0]) / INNER),
                cf_curl_relative_to_current_over_radius=float(
                    INNER * abs(source_curl[0]) / np.linalg.norm(particular[0, :, 0])
                ),
                lifting_curl_relative_to_gradient_over_radius=float(
                    INNER * abs(source_curl[1]) / np.linalg.norm(particular[0, :, 1])
                ),
            )
            for order, scalar_table, scalar, interpolation, slopes in scalar_tables:
                gradients = interpolate_lower_potential_gradient(
                    scalar, scalar_table, table, J, mu_derivatives=slopes
                )
                cf = gradients[..., 0]
                alternative = K - particular[..., 0] + cf
                paired = scalar.shape[1] == 2
                lift = gradients[..., 1] if paired else particular[..., 1]
                if paired:
                    alternative += np.cross(points / INNER, lift - particular[..., 1])
                _, e, _ = boundary_electric(
                    field, points, alternative[..., None], sheet_current=alternative[..., None]
                )
                de = np.einsum("s,asc->ac", [1, -8, 8, -1], e[1:, :, 0].reshape(2, 4, 3)) / (
                    12 * step
                )
                scalar_curl = (J[0, 1] @ de[0] - J[0, 0] @ de[1]) / (
                    points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                rotated = np.cross(points / INNER, alternative)
                dk = np.einsum("s,asc->ac", [1, -8, 8, -1], rotated[1:].reshape(2, 4, 3)) / (
                    12 * step
                )
                divergence = (J[0, 1] @ dk[0] - J[0, 0] @ dk[1]) / (
                    points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                dcf = np.einsum("s,asc->ac", [1, -8, 8, -1], cf[1:].reshape(2, 4, 3)) / (12 * step)
                cf_curl = (J[0, 1] @ dcf[0] - J[0, 0] @ dcf[1]) / (
                    points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                # Separate identities cannot be certified by their
                # cancelling errors in the total current divergence.
                rotated_cf = np.cross(points / INNER, cf)
                dcf_rotated = np.einsum(
                    "s,asc->ac", [1, -8, 8, -1], rotated_cf[1:].reshape(2, 4, 3)
                ) / (12 * step)
                cf_divergence = (J[0, 1] @ dcf_rotated[0] - J[0, 0] @ dcf_rotated[1]) / (
                    points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                dlift = np.einsum("s,asc->ac", [1, -8, 8, -1], lift[1:].reshape(2, 4, 3)) / (
                    12 * step
                )
                lifting_divergence = -(J[0, 1] @ dlift[0] - J[0, 0] @ dlift[1]) / (
                    points[0] / INNER @ np.cross(J[0, 0], J[0, 1])
                )
                scalar_checks.append(
                    dict(
                        region=region,
                        angle=angle,
                        longitude=longitude,
                        leg=leg,
                        grid_order=order,
                        interpolation=interpolation,
                        paired_transmission=paired,
                        curl=float(scalar_curl),
                        current=cf[0].tolist(),
                        electric=e[0, :, 0].tolist(),
                        divergence=float(divergence),
                        cf_divergence=float(cf_divergence),
                        lifting_divergence=float(lifting_divergence),
                        lifting_divergence_relative_to_current_over_radius=float(
                            lifting_divergence * INNER / np.linalg.norm(alternative[0])
                        ),
                        current_scale=float(np.linalg.norm(alternative[0]) / INNER),
                        cf_curl_relative_to_current_over_radius=float(
                            abs(cf_curl) * INNER / np.linalg.norm(cf[0])
                        ),
                        relative_current_change=float(
                            np.linalg.norm(cf[0] - particular[0, :, 0])
                            / np.linalg.norm(particular[0, :, 0])
                        ),
                    )
                )
    direct = steady_checks(
        trial,
        geometry,
        h["trial_projection"],
        h["coordinates"],
        h["lifting"],
        state,
        source_order=args.source_order,
        step=step,
        closed_degree=options["closed_degree"],
        closed_longitude_degree=options["closed_longitude_degree"],
        cap_coordinates=h["cap_coordinates"],
        cap_longitude_degree=options["cap_longitude_degree"],
        cap_legs=(0, 1),
        lines=lines,
        extra_lower_gradient=extra_gradient if refinement is not None else None,
    )
    rows = []
    for row in direct:
        if not row.get("lower", False):
            continue
        interpolated = prepared[row["region"], row["angle"], row["longitude"], row["leg"]]
        scale = np.linalg.norm(row["electric"]) / INNER
        item = dict(
            row,
            prepared_curl=interpolated["curl"],
            prepared_divergence=interpolated["divergence"],
            prepared_current_continuity_relative_to_current_over_radius=float(
                abs(interpolated["divergence"] + row["radial_current"])
                / interpolated["current_scale"]
            ),
            cf_curl_relative_to_current_over_radius=interpolated[
                "cf_curl_relative_to_current_over_radius"
            ],
            lifting_curl_relative_to_gradient_over_radius=interpolated[
                "lifting_curl_relative_to_gradient_over_radius"
            ],
            source_interpolation_curl_change=float(interpolated["curl"] - row["curl"]),
            relative_interpolation_change=float(abs(interpolated["curl"] - row["curl"]) / scale),
        )
        rows.append(item)
        for alternative in scalar_checks:
            if all(alternative[k] == row[k] for k in ("region", "angle", "longitude", "leg")):
                alternative["current_continuity_relative_to_current_over_radius"] = float(
                    abs(alternative["divergence"] + row["radial_current"])
                    / alternative["current_scale"]
                )
                alternative["cf_continuity_signed_relative_to_current_over_radius"] = float(
                    (alternative["cf_divergence"] + row["radial_current"])
                    / alternative["current_scale"]
                )
                alternative["relative_electric_change_from_direct"] = float(
                    np.linalg.norm(np.asarray(alternative["electric"]) - row["electric"])
                    / np.linalg.norm(row["electric"])
                )
                alternative["curl_relative_to_electric_over_radius"] = float(
                    abs(alternative["curl"]) / scale
                )
        print(
            "Source comparison",
            row["region"],
            row["angle"],
            row["leg"],
            "direct curl",
            row["curl_relative_to_electric_over_radius"],
            "interpolation change",
            item["relative_interpolation_change"],
            flush=True,
        )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=digest,
                checks=rows,
                scalar_checks=scalar_checks,
                scalar_interface_checks=interface_checks,
                ring_checks=ring_checks,
                scalar_slopes="Independent current integral at the scalar source order",
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
