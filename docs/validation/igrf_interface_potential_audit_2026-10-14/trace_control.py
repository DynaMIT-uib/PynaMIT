"""Separate spatial restrictions at fixed currents.

Conditional steady upper solves use the complete direct work maps. They
are diagnostics, not coupled histories. Off-grid curls use independently
prepared source maps. A C0 trial is deliberately a diagnostic control:
its free gradient jump requires a separate transmission check.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.interpolate import BSpline
from scipy.linalg import qr, solve_triangular
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    interface_potential_traces,
)
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    potential_field_array,
    regular_upper_potential,
    spherical_arrays,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Compare scalar spaces with the same frozen physical sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--degrees", nargs="+", type=int)
    parser.add_argument("--interpolated-work", nargs=2, type=int, metavar=("ORDER", "LONGITUDES"))
    parser.add_argument(
        "--qr",
        action="store_true",
        help="Solve the identical upper SPD work form by QR, without normal equations or truncation",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    history_path = root / "fine-work-p10-l48.npz"
    reference_path = previous / "dynamic-fine-l48.npz"
    work_path = root / "upper-q24-budget.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    driver_path = root.parent / "igrf_ribbon_audit_2026-10-14/current_control.py"
    diagnostic_path = root.parent / "igrf_upper_residual_audit_2026-10-14/audit.py"
    h, reference, work = (dict(np.load(p)) for p in (history_path, reference_path, work_path))
    with np.load(geometry_path) as data:
        geometry = dict(
            region="cap",
            **{k: data[f"cap_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
    previous_tools = runpy.run_path(str(diagnostic_path))
    load_arrays = runpy.run_path(str(driver_path))["load_arrays"]
    field = igrf_snapshot()
    basis = SHBasis(12, 12, legendre_method="scipy")
    old_state = h["reference_embedding"] @ h["state"][0]
    _, E, drive = load_arrays(
        field,
        work,
        reference["coordinates"],
        basis,
        SHBasis(16, 16, legendre_method="scipy"),
        lower=False,
    )
    fixed_electric = E @ old_state + drive
    raw_current = reference["coordinates"] @ old_state[-reference["coordinates"].shape[1] :]
    smooth_count = (
        basis.coefficient_count + SHBasis(16, 16, legendre_method="scipy").coefficient_count
    )

    def component_electric(table, magnetic, *, merged_lift):
        """Linear components need not separately balance net current."""
        footprint = table["footprint_potential"] if merged_lift else table["footprint"]
        smooth = np.concatenate(
            (
                potential_field_array(table["points"], basis),
                regular_upper_potential(
                    table["points"], SHBasis(16, 16, legendre_method="scipy"), above_degree=12
                )[0],
            ),
            axis=-1,
        )
        values = [
            smooth @ old_state[:smooth_count],
            footprint[:, :3] @ old_state[smooth_count : -reference["coordinates"].shape[1]],
        ]
        values += [
            magnetic[..., lo:hi] @ raw_current[lo:hi]
            for lo, hi in ((0, 100), (100, 300), (300, 350))
        ]
        if not merged_lift:
            values[-1] += table["upper_potential"][:, :3] @ (
                raw_current[-50:-25] - raw_current[-25:]
            )
        _, electric, drive = boundary_electric(field, table["points"], np.stack(values, axis=-1))
        return np.concatenate((electric, drive[..., None]), axis=-1)

    components = component_electric(work, work["magnetic"], merged_lift=True)
    np.testing.assert_allclose(components.sum(-1), fixed_electric, atol=2e-18, rtol=1e-12)
    if args.interpolated_work is not None:
        # Conditional control: freeze the known electric fields,
        # contributions and interpolate each cap separately. Evaluate
        # unknown potentials and loads directly at the finer nodes.
        q, nv = args.interpolated_work
        work = chart_quadrature(
            {"cap": geometry}, "upper", order=q, longitudes=nv, coordinate="dipole_mu"
        )
        components = previous_tools["interpolate_sources"](
            components.reshape(2, 24, 64, -1), work["labels"], work["leg"]
        ).reshape(-1, 3, components.shape[-1])
        fixed_electric = components.sum(-1)
    _, jac = tube_jacobian(geometry, work["labels"])
    jac = jac[np.arange(len(jac)), :, work["leg"]]
    probes, paths = (
        [],
        [
            Path(__file__),
            history_path,
            reference_path,
            work_path,
            geometry_path,
            driver_path,
            diagnostic_path,
        ],
    )
    maps_path = previous / "boundary-probes.maps.npz"
    paths.append(maps_path)
    with np.load(maps_path) as data:
        prefix = "cap_0_0_0.0002_"
        original = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
    for leg, source in [
        (0, original),
        (0, root / "igrf-upper-direct-0-0.015.npz"),
        (1, root / "igrf-upper-direct-1-0.08.npz"),
        (0, root / "igrf-upper-direct-0-0.8.npz"),
    ]:
        if isinstance(source, Path):
            paths.append(source)
            source = dict(np.load(source))
        B, _ = history_fields(reference, source, basis)
        _, known, drive = boundary_electric(field, source["points"], (B @ old_state)[..., None])
        _, J = tube_jacobian(geometry, source["labels"])
        probes.append((source, leg, J[:, :, leg], known[..., 0] + drive))
    seam = np.column_stack((np.zeros(8), np.arange(8) * np.pi / 4 + 0.37, np.zeros(8)))
    seam_points, seam_jac = tube_jacobian(geometry, seam)
    tangent = seam_jac[:, 1, 0].copy()
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    results = []
    for continuity, p, m in [
        ("C1", 6, 12),
        ("C1", 8, 12),
        ("C1", 10, 12),
        ("C1", 10, 8),
        ("C1", 10, 16),
        ("C1", 14, 12),
        ("C1-log", 6, 12),
        ("C1-log", 8, 12),
        ("C1-log", 10, 12),
        ("C1-spline", 6, 12),
        ("C1-spline", 8, 12),
        ("C1-spline", 10, 12),
        ("SH+edge", 2, 12),
        ("SH+edge", 4, 12),
        ("SH+edge", 6, 12),
        ("SH+edge-log", 2, 12),
        ("SH+edge-log", 4, 12),
        ("SH+edge-log", 6, 12),
        ("SH+edge-log-series", 2, 12),
        ("SH+edge-log-series", 3, 12),
        ("SH+edge-log-series", 4, 12),
        ("SH+cap", 4, 12),
        ("SH+cap", 6, 12),
        ("SH+cap", 8, 12),
        ("SH+local", 2, 12),
        ("SH+local", 4, 12),
        ("SH+local", 6, 12),
        ("SH+Br", 4, 12),
        ("SH+Br", 6, 12),
        ("SH+Br", 8, 12),
        ("SH+Br", 10, 12),
        ("SH+Br-log", 4, 12),
        ("SH+Br-log", 6, 12),
        ("SH+Br-log", 8, 12),
        ("SH+Br-both", 4, 12),
        ("SH+Br-both", 6, 12),
        ("SH+Br-both", 8, 12),
        ("C0", 6, 12),
        ("C0", 8, 12),
        ("C0", 10, 12),
    ]:
        if args.families is not None and continuity not in args.families:
            continue
        if args.degrees is not None and p not in args.degrees:
            continue

        def gradient(labels, legs, J, *, continuity=continuity, p=p, m=m):
            if continuity == "SH+edge-log":
                points, _ = tube_jacobian(geometry, labels)
                points = points[np.arange(len(labels)), legs]
                return enriched_potential_traces(
                    points,
                    labels,
                    legs,
                    J,
                    SHBasis(16, 16, legendre_method="scipy"),
                    interface_order=p,
                    longitude_degree=m,
                )[1]
            if continuity == "SH+cap":
                interior = interface_potential_traces(
                    labels, legs, J, radial_degree=p, longitude_degree=m
                )[1][..., 4 * m + 1 :]
                points, _ = tube_jacobian(geometry, labels)
                points = points[np.arange(len(labels)), legs]
                radius, _, _, smooth = spherical_arrays(
                    points, SHBasis(16, 16, legendre_method="scipy")
                )
                return np.concatenate((smooth / radius[:, None, None], interior), axis=-1)
            if continuity.startswith("SH+Br"):
                points, _ = tube_jacobian(geometry, labels)
                points = points[np.arange(len(labels)), legs]
                radius, _, _, smooth = spherical_arrays(
                    points, SHBasis(16, 16, legendre_method="scipy")
                )
                background, background_coefficients = igrf_coefficients()
                _, _, Y0, G0 = spherical_arrays(points, background)
                degree = np.asarray(background.n)
                radial = radius[:, None] ** (-degree - 2) * (degree + 1)
                br = (Y0 * radial) @ background_coefficients
                grad_br = np.einsum(
                    "pck,pk,k->pc", G0, radial / radius[:, None], background_coefficients
                )
                _, _, Y, G = spherical_arrays(points, SHBasis(p, p, legendre_method="scipy"))
                Y = np.column_stack((np.ones(len(points)), Y))
                G = np.concatenate((np.zeros((len(points), 3, 1)), G), axis=-1)
                f, derivative = br * abs(br), 2 * abs(br)
                if continuity == "SH+Br-log":
                    log = np.log(abs(br), out=np.zeros_like(br), where=br != 0)
                    f, derivative = br**2 * log, br * (2 * log + 1)
                edge = f[:, None, None] * G / radius[:, None, None]
                edge += derivative[:, None, None] * grad_br[..., None] * Y[:, None]
                if continuity == "SH+Br-both":
                    log = np.log(abs(br), out=np.zeros_like(br), where=br != 0)
                    logarithmic = (br**2 * log)[:, None, None] * G / radius[:, None, None]
                    logarithmic += (
                        (br * (2 * log + 1))[:, None, None] * grad_br[..., None] * Y[:, None]
                    )
                    edge = np.concatenate((edge, logarithmic), axis=-1)
                return np.concatenate((smooth / radius[:, None, None], edge), axis=-1)
            if continuity.startswith("SH+edge") or continuity == "SH+local":
                value, derivative = interface_potential_traces(
                    labels, legs, J, radial_degree=2, longitude_degree=m
                )
                width = 2 * m + 1
                u = (
                    value[:, 2 * width - 1 : 2 * width - 1 + width]
                    + value[:, 2 * width - 1 + width :]
                )
                gu = (
                    derivative[..., 2 * width - 1 : 2 * width - 1 + width]
                    + derivative[..., 2 * width - 1 + width :]
                )
                gmu = derivative[..., width - 1] * (1 - 2 * legs)[:, None]
                mu = np.sin(labels[:, 0])
                if continuity == "SH+local":
                    v = labels[:, 1]
                    F = np.column_stack(
                        [np.ones(len(v))]
                        + [f(j * v) for j in range(1, m + 1) for f in (np.cos, np.sin)]
                    )
                    Fv = np.column_stack(
                        [np.zeros(len(v))]
                        + [
                            h
                            for j in range(1, m + 1)
                            for h in (-j * np.sin(j * v), j * np.cos(j * v))
                        ]
                    )
                    ja, jv = J[:, 0], J[:, 1]
                    aa, av, vv = (
                        np.einsum("pc,pc->p", u, v) for u, v in ((ja, ja), (ja, jv), (jv, jv))
                    )
                    gv = (aa[:, None] * jv - av[:, None] * ja) / (aa * vv - av**2)[:, None]
                edge = []
                for k in range(p):
                    if continuity == "SH+local":
                        radial = mu ** (k + 2) * (1 - mu) ** 4
                        dmu = mu ** (k + 1) * (1 - mu) ** 3 * ((k + 2) * (1 - mu) - 4 * mu)
                        term = (
                            radial[:, None, None] * gv[..., None] * Fv[:, None, :]
                            + dmu[:, None, None] * gmu[..., None] * F[:, None, :]
                        )
                    else:
                        term = mu[:, None, None] ** k * gu
                        if k:
                            term += k * mu[:, None, None] ** (k - 1) * u[:, None] * gmu[..., None]
                    edge.append((1 - 2 * legs[:, None, None]) ** (k + 1) * term)
                if continuity.startswith("SH+edge-log"):
                    log = np.log(mu, out=np.zeros_like(mu), where=mu > 0)
                    ratio = np.divide(u, mu[:, None], out=np.zeros_like(u), where=mu[:, None] > 0)
                    leading = gu * log[:, None, None] + gmu[..., None] * ratio[:, None]
                    for k in range(p if continuity == "SH+edge-log-series" else 1):
                        logarithmic = mu[:, None, None] ** k * leading
                        if k:
                            logarithmic += (
                                k
                                * mu[:, None, None] ** (k - 1)
                                * u[:, None]
                                * log[:, None, None]
                                * gmu[..., None]
                            )
                        edge.extend(logarithmic * (legs == leg)[:, None, None] for leg in (0, 1))
                x, _ = tube_jacobian(geometry, labels)
                x = x[np.arange(len(labels)), legs]
                radius, _, _, grad = spherical_arrays(x, SHBasis(16, 16, legendre_method="scipy"))
                return np.concatenate([grad / radius[:, None, None], *edge], axis=-1)
            if continuity.startswith("C1"):
                base = interface_potential_traces(
                    labels, legs, J, radial_degree=p, longitude_degree=m
                )[1]
                if continuity == "C1":
                    return base
                # A C1 edge shape mu^2 log(mu): its value and gradient
                # vanish at the seam, while its second derivative is
                # logarithmic. No displacement or smoothing of mu=0.
                value, extra = interface_potential_traces(
                    labels, legs, J, radial_degree=2, longitude_degree=m
                )
                if continuity == "C1-spline":
                    width = 2 * m + 1
                    F = np.column_stack((np.ones(len(labels)), value[:, : width - 1]))
                    GF = np.concatenate(
                        (np.zeros((len(labels), 3, 1)), extra[..., : width - 1]), axis=-1
                    )
                    Gmu = extra[..., width - 1] * (1 - 2 * legs)[:, None]
                    knots = np.r_[np.zeros(4), np.arange(1, p - 2) / (p - 2), np.ones(4)]
                    spline = BSpline(knots, np.eye(len(knots) - 4), 3)
                    radial = spline(np.sin(labels[:, 0]))[:, 2:]
                    derivative = spline.derivative()(np.sin(labels[:, 0]))[:, 2:]
                    spatial = (
                        radial[:, None, :, None] * GF[:, :, None, :]
                        + derivative[:, None, :, None]
                        * Gmu[:, :, None, None]
                        * F[:, None, None, :]
                    )
                    return np.concatenate(
                        [extra[..., : 2 * width - 1]]
                        + [
                            (spatial * (legs == leg)[:, None, None, None]).reshape(
                                len(labels), 3, -1
                            )
                            for leg in (0, 1)
                        ],
                        axis=-1,
                    )
                value, extra = value[:, 4 * m + 1 :], extra[..., 4 * m + 1 :]
                mu = np.sin(labels[:, 0])
                log = np.log(mu, out=np.zeros_like(mu), where=mu > 0)
                ratio = np.divide(
                    value, mu[:, None], out=np.zeros_like(value), where=mu[:, None] > 0
                )
                ja, jv = J[:, 0], J[:, 1]
                aa, av, vv = (
                    np.einsum("pc,pc->p", u, v) for u, v in ((ja, ja), (ja, jv), (jv, jv))
                )
                grad_mu = (
                    np.cos(labels[:, 0, None])
                    * (vv[:, None] * ja - av[:, None] * jv)
                    / (aa * vv - av**2)[:, None]
                )
                extra = extra * log[:, None, None] + grad_mu[..., None] * ratio[:, None]
                return np.concatenate((base, extra), axis=-1)
            return previous_tools["regional_gradient"](labels, legs, J, p, m)

        g, E, _ = boundary_electric(
            field, work["points"], gradient(work["labels"], work["leg"], jac)
        )
        D = np.einsum("pci,pcj,p->ij", g, E, work["weights"], optimize=True)
        rhs = -np.einsum("pci,pc,p->i", g, fixed_electric, work["weights"], optimize=True)
        coefficients = np.linalg.solve(D, rhs)
        scale = np.sqrt(np.diag(D))
        equilibrated = D / scale[:, None] / scale[None, :]
        alternate = np.linalg.solve(equilibrated, rhs / scale) / scale
        check = dict(
            continuity=continuity, radial_degree=p, longitude_degree=m, size=len(rhs), probes=[]
        )
        check["equilibrated_solve_relative_field_difference"] = float(
            np.linalg.norm(E @ (alternate - coefficients)) / np.linalg.norm(E @ coefficients)
        )
        check["equilibrated_condition_number"] = float(np.linalg.cond(equilibrated))
        if (continuity, p, m) == ("C1", 10, 12):
            start = int(h["upper_interface_start"])
            expected = h["state"][0, start : start + len(rhs)]
            check["coupled_coefficient_relative_difference"] = float(
                np.linalg.norm(coefficients - expected) / np.linalg.norm(expected)
            )
        rhs_components = -np.einsum("pci,pcj,p->ij", g, components, work["weights"], optimize=True)
        c_components = np.linalg.solve(D, rhs_components)
        if args.qr:
            normal = work["points"] / np.linalg.norm(work["points"], axis=1)[:, None]
            nn = normal[..., None] * normal[:, None, :]
            projector = np.eye(3) - nn
            magnetic = np.cross(normal[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
            _, impedance, _ = boundary_electric(field, work["points"], magnetic)
            impedance = projector @ impedance
            speed = np.trace(impedance, axis1=1, axis2=2)
            # The normal extension is only for an invertible 3x3 factor;
            # both the trial currents and prescribed E are tangential.
            L = np.linalg.cholesky(impedance + speed[:, None, None] * nn)
            weight = np.sqrt(work["weights"])
            design = (L.transpose(0, 2, 1) @ g * weight[:, None, None]).reshape(-1, len(rhs))
            target = -np.linalg.solve(L, projector @ components) * weight[:, None, None]
            Q, R = qr(design, mode="economic")
            c_components = solve_triangular(R, Q.T @ target.reshape(-1, components.shape[-1]))
            qr_coefficients = c_components.sum(-1)
            check["normal_equations_vs_qr_field_difference"] = float(
                np.linalg.norm(E @ (qr_coefficients - coefficients))
                / np.linalg.norm(E @ qr_coefficients)
            )
            coefficients = qr_coefficients
        check["component_curls"] = {
            name: []
            for name in (
                "lower_potential",
                "footprint_potential",
                "closed_current",
                "cap_current",
                "sheets",
                "drive",
            )
        }
        for source, leg, J, known in probes:
            _, unknown, _ = boundary_electric(
                field, source["points"], gradient(source["labels"], np.full(len(J), leg), J)
            )
            electric = unknown @ coefficients + known
            step = source["labels"][0, 0] - source["labels"][2, 0]
            curl = previous_tools["surface_curl"](
                electric, J[0], source["points"][0] / np.linalg.norm(source["points"][0]), step
            )
            check["probes"].append(
                dict(leg=leg, labels=source["labels"][0].tolist(), steady_curl=curl)
            )
            if "component_curls" in check:
                values = (
                    component_electric(source, source["magnetic"], merged_lift=False)
                    + unknown @ c_components
                )
                for i, name in enumerate(check["component_curls"]):
                    check["component_curls"][name].append(
                        previous_tools["surface_curl"](
                            values[..., i],
                            J[0],
                            source["points"][0] / np.linalg.norm(source["points"][0]),
                            step,
                        )
                    )
        seam_electric = []
        for leg in (0, 1):
            _, delta, _ = boundary_electric(
                field,
                seam_points[:, leg],
                gradient(seam, np.full(len(seam), leg), seam_jac[:, :, leg]),
            )
            seam_electric.append(np.einsum("pc,pc->p", tangent, delta @ coefficients))
        check["free_potential_seam_electric_jump"] = (seam_electric[0] - seam_electric[1]).tolist()
        results.append(check)
        print(
            continuity,
            p,
            m,
            [r["steady_curl"] for r in check["probes"]],
            "seam jump",
            max(abs(np.array(check["free_potential_seam_electric_jump"]))),
            flush=True,
        )
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    args.output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                scope=__doc__,
                interpolated_work=args.interpolated_work,
                qr=args.qr,
                results=results,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
