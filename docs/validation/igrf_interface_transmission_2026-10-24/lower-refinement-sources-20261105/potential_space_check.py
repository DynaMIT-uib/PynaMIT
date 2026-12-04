"""Physical lower-potential spatial refinement at identical source work.

Solve nested two-, four- and eight-interval spaces with the SAME saved
work matrix, source forcing, FACs, sheets and upper potentials. Knot
insertion embeds the coarse scalar and gradient exactly. Restrict the
bilinear form by congruence, not by fitting a residual or filtering E.
Reevaluate each solved potential on the independent shared-edge patches.
This isolates spatial approximation from work-quadrature changes and
current re-solving; it is not a coupled trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander
from patch_grid import surface_coordinates
from physical_loop_checks import loop_balance
from potential_refinement import refine_trial
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_loaded import source_profile
from steady_check import (
    INNER,
    OUTER,
    boundary_electric,
    igrf_snapshot,
    potential_boundary_modes,
    read_steady,
    tube_sheet_geometry,
)


def normal_current_flux(h, geometry, leg, apex_bounds, longitude_bounds, *, order):
    """Oriented volume and sheet FAC through one lower patch.

    Integrate the conserved endpoint source measures independently of
    the perimeter's Green currents. Native apex angles resolve the
    cap's square-root singularity without a cutoff. A crossed sheet
    contributes its line measure, never a thin area approximation.
    At the closed endpoint, product weights integrate the known
    2*log(cos(angle)) factor without sampling its singular derivative.
    Return volume and sheet terms in the same audit units as K.dl.
    """
    first = int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[1]
    count = h["current_amplitudes"].shape[1]
    raw = h["current_amplitudes"] @ h["steady"][first : first + count]
    p, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    u0, u1 = apex_bounds
    v0, v1 = longitude_bounds
    z, w = roots_legendre(order)
    v = (v0 + v1) / 2 + (v1 - v0) / 2 * z
    # Convert (u,v) orientation to the outward radial flux convention.
    table, du, dv = surface_coordinates(geometry, leg, [u0], [(v0 + v1) / 2])
    orientation = np.sign(np.einsum("pc,pc->", table["points"], np.cross(du, dv)))
    sign = orientation * (1 - 2 * leg)
    volume, sheet = 0.0, 0.0
    for region, left, right in (("closed", u0, min(u1, OUTER)), ("cap", max(u0, OUTER), u1)):
        if right <= left:
            continue
        endpoints = np.array([left, right])
        angles = (
            np.arcsin(np.sqrt((endpoints - INNER) / (OUTER - INNER)))
            if region == "closed"
            else np.arcsin(np.sqrt(1 - OUTER / endpoints))
        )
        a0, a1 = angles
        angle, longitude = np.broadcast_arrays(
            ((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], v[None, :]
        )
        boundary = geometry[region]["boundaries"][INNER]
        flux = current_flux_density(
            boundary, angle, longitude, radial_degree=p, longitude_degree=m, cap_profile="grazing"
        )
        start = 0 if region == "closed" else size * (1 + leg)
        values = flux @ raw[start : start + size]
        weights = ((a1 - a0) * (v1 - v0) / 4 * w[:, None] * w[None, :]).ravel()
        volume += sign * float(weights @ values)
        if region == "closed" and "closed_log_amplitudes" in h:
            lm = int(h["closed_log_longitude_degree"])
            amplitudes = h["closed_log_amplitudes"] @ h["steady"][first + count :]
            log_flux = current_flux_density(
                boundary,
                angle,
                longitude,
                radial_degree=0,
                longitude_degree=lm,
                cap_profile="grazing",
            )
            if right == OUTER:
                # Let d=pi/2-angle=span*(1-z)/2. Exactly,
                # log(cos(angle))=log(d)+log(sinc(d/pi)).
                # Integrate the log((1-z)/2) part against the
                # polynomial interpolant, not by point sampling.
                degree = np.arange(order)
                moments = -np.ones(order)
                moments[1:] /= degree[1:] * (degree[1:] + 1)
                log_weights = w / 2 * (legvander(z, order - 1) @ ((2 * degree + 1) * moments))
                span = a1 - a0
                smooth = np.log(span) + np.log(np.sinc(span * (1 - z) / (2 * np.pi)))
                angle_weights = span * (2 * log_weights + w * smooth)
            else:
                angle_weights = (a1 - a0) * w * np.log(np.cos(angle[:, 0]))
            weights = (angle_weights[:, None] * ((v1 - v0) / 2 * w[None, :])).ravel()
            volume += sign * float(weights @ (log_flux @ amplitudes[: 2 * lm + 1]))
    if u0 < OUTER < u1:
        geometry_sheet = tube_sheet_geometry(geometry["cap"])
        flux = (np.exp(1j * v[:, None] * geometry_sheet["orders"]) @ geometry_sheet["flux"]).real
        profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, m)
        density = profile @ raw[3 * size + leg * width : 3 * size + (leg + 1) * width]
        sheet = sign * float((v1 - v0) / 2 * w @ (flux * density))
    return np.array([volume, sheet])


def coarser_trial(trial, intervals):
    """Coarse splines expressed exactly in the parent coordinates."""
    old_intervals = int(trial["lower_interface_intervals"])
    if intervals >= old_intervals or old_intervals % intervals:
        raise ValueError("Coarse intervals must divide the parent interval count.")
    coordinates = trial["lower_interface_coordinates"]
    width = 2 * int(trial["lower_interface_longitude_degree"]) + 1
    count = len(coordinates) - 4 * (old_intervals - intervals) * width
    native = int(trial["upper_interface_start"]) - coordinates.shape[1]
    coarse = dict(
        trial,
        lower_interface_intervals=np.array(intervals),
        lower_interface_coordinates=np.eye(count),
        upper_interface_start=np.array(native + count),
        projection=np.zeros((len(trial["projection"]), count)),
    )
    embedding = refine_trial(coarse, old_intervals)["lower_interface_coordinates"][:, :count]
    coarse["projection"] = trial["projection"] @ embedding
    transform = np.zeros((int(trial["upper_interface_start"]), native + count))
    transform[:native, :native] = np.eye(native)
    transform[native:, native:] = solve(coordinates, embedding)
    return coarse, transform


def coarser_longitude_trial(trial, longitude_degree):
    """Restrict Fourier order without changing radial/interface shapes.

    Every radial function carries the same Fourier ordering. The one
    analytically removed constant gauge is accounted for before row
    selection; no physical mean or small numerical mode is removed.
    Native harmonics and the existing harmonic subtraction are retained.
    """
    old_degree = int(trial["lower_interface_longitude_degree"])
    if not 0 <= longitude_degree < old_degree:
        raise ValueError("Choose a lower Fourier degree inside the saved space.")
    coordinates = trial["lower_interface_coordinates"]
    width = 2 * old_degree + 1
    has_gauge = bool(
        trial["lower_interface_hermite_traces"] and trial["lower_interface_shared_footprints"]
    )
    rows = (
        np.arange(len(coordinates) + has_gauge)
        .reshape(-1, width)[:, : 2 * longitude_degree + 1]
        .ravel()
    )
    if has_gauge:
        radial = int(trial["lower_interface_intervals"]) + int(trial["lower_interface_order"]) - 4
        gauge = 4 * radial * width
        rows = rows[rows != gauge]
        rows -= rows > gauge
    native = int(trial["upper_interface_start"]) - coordinates.shape[1]
    transform = np.zeros((int(trial["upper_interface_start"]), native + len(rows)))
    transform[:native, :native] = np.eye(native)
    transform[native:, native:] = solve(coordinates, np.eye(len(coordinates))[:, rows])
    coarse = dict(
        trial,
        lower_interface_longitude_degree=np.array(longitude_degree),
        lower_interface_coordinates=np.eye(len(rows)),
        projection=trial["projection"][:, rows],
        upper_interface_start=np.array(native + len(rows)),
    )
    return coarse, transform


def main():
    """Re-solve nested spaces and compare the same physical patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh evidence filename.")
    correction, patches = (json.loads(p.read_text()) for p in (args.correction, args.patches))
    source_manifest = args.correction.with_suffix(".parts") / "inputs.json"
    provenance = dict(
        json.loads(source_manifest.read_text())["provenance"], **correction["provenance"]
    )
    provenance.update(patches["provenance"])
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            parser.error(f"Changed source, geometry or patch dependency: {path}")
    parent, geometry, before = read_steady(Path(correction["options"]["parent"]))
    refined, _, after = read_steady(Path(correction["options"]["refined"]))
    if after["parent_steady_sha256"] != before["sha256"]:
        parser.error("The saved refinement must embed this parent.")
    old = {k.removeprefix("trial_"): v for k, v in parent.items() if k.startswith("trial_")}
    fine = {k.removeprefix("trial_"): v for k, v in refined.items() if k.startswith("trial_")}
    with np.load(args.correction.with_suffix(".npz")) as saved:
        D, f, solution = (
            saved["potential_block"],
            saved["current_forcing"],
            saved["lower_potential"],
        )
    coarse, T = coarser_trial(old, int(old["lower_interface_intervals"]) // 2)
    old_count = int(old["upper_interface_start"])
    D0, f0 = D[:old_count, :old_count], f[:old_count]
    small_D, small_f = T.T @ D0 @ T, T.T @ f0
    small = solve(small_D, -small_f)
    middle = solve(D0, -f0)
    coefficients = np.zeros((len(f), 3))
    coefficients[:old_count, 0] = T @ small
    coefficients[:old_count, 1] = middle
    coefficients[:, 2] = solution
    intervals = [int(t["lower_interface_intervals"]) for t in (coarse, old, fine)]
    counts = [len(small), len(middle), len(solution)]
    residuals = [
        float(np.linalg.norm(A @ x + b) / np.linalg.norm(b))
        for A, x, b in ((small_D, small, small_f), (D0, middle, f0), (D, solution, f))
    ]
    print("Solved nested potential spaces", counts, "residuals", residuals, flush=True)
    rows, field = [], igrf_snapshot()
    current_rows = []
    for strip in patches["strips"]:
        path = Path(strip["field_file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != strip["field_sha256"]:
            parser.error(f"Changed patch fields: {path}")
        with np.load(path) as saved:
            table = {
                k: saved[k] for k in ("points", "labels", "region", "leg", "surface_jacobian")
            }
            tangent, incidence = saved["tangent"], saved["incidence"]
            reference, previous = saved["electric"][..., 0], saved["electric"][..., 1]
            K = potential_boundary_modes(
                fine, geometry, table, fine["projection"], lower=True, amplitudes=coefficients
            )
            electric = (
                saved["source_electric"][..., None]
                + boundary_electric(field, table["points"], K, sheet_current=K)[1]
            )
            current = saved["current"][..., None] + K
        # Check the fine re-evaluation, and independently verify that
        # coarse fields are the same scalars/gradients in both bases.
        np.testing.assert_allclose(electric[..., -1], previous, rtol=2e-10, atol=1e-18)
        first = potential_boundary_modes(
            coarse, geometry, table, coarse["projection"], lower=True, amplitudes=small[:, None]
        )[..., 0]
        np.testing.assert_allclose(first, K[..., 0], rtol=2e-10, atol=1e-17)
        for column, metadata in enumerate(strip["rows"]):
            selected = incidence[:, column] != 0
            dl = tangent[selected] * incidence[selected, column, None]
            checks = [
                loop_balance(
                    table["points"][selected],
                    dl,
                    np.stack((reference[selected], electric[selected, :, k]), axis=-1),
                )
                for k in range(3)
            ]
            normal = table["points"][selected] / INNER
            lengths = np.linalg.norm(dl, axis=1)
            difference = np.diff(electric[selected], axis=-1)
            difference -= normal[..., None] * np.einsum("pc,pck->pk", normal, difference)[:, None]
            ref = (
                reference[selected]
                - normal * np.sum(normal * reference[selected], axis=1)[:, None]
            )
            field_changes = np.sqrt(
                np.einsum("pck,pck,p->k", difference, difference, lengths)
                / np.einsum("pc,pc,p->", ref, ref, lengths)
            )
            rows.append(
                dict(
                    longitude=metadata["longitude"],
                    leg=metadata["leg"],
                    apex_offsets=metadata["apex_offsets"],
                    perimeter_order=metadata["perimeter_order"],
                    source_order=metadata["source_order"],
                    normalized_circulation=[c["normalized_circulation"][1] for c in checks],
                    circulation_V=[c["circulation_V"][1] for c in checks],
                    relative_change_from_parent=[
                        c["relative_tangential_field_change"] for c in checks
                    ],
                    relative_field_change_by_refinement=field_changes.tolist(),
                )
            )
            # Current continuity uses the same solved fields, but
            # an independently integrated physical FAC source term.
            outflow = np.einsum("pc,pck->k", np.cross(dl, normal), current[selected])
            perimeter = lengths.sum()
            current_scale = np.sqrt(
                np.einsum("pc,pc,p->", current[selected, :, -1], current[selected, :, -1], lengths)
                / perimeter
            )
            longitude_bounds = (
                float(table["labels"][:, 1].min()),
                float(table["labels"][:, 1].max()),
            )
            fluxes = [
                normal_current_flux(
                    parent,
                    geometry,
                    metadata["leg"],
                    OUTER + np.array(metadata["apex_offsets"]),
                    longitude_bounds,
                    order=q,
                )
                for q in (24, 48)
            ]
            current_rows.append(
                dict(
                    longitude=metadata["longitude"],
                    leg=metadata["leg"],
                    apex_offsets=metadata["apex_offsets"],
                    perimeter_order=metadata["perimeter_order"],
                    source_order=metadata["source_order"],
                    source_flux_orders=[24, 48],
                    volume_sheet_flux=[v.tolist() for v in fluxes],
                    integrated_outflow=outflow.tolist(),
                    perimeter_current_scale=float(perimeter * current_scale),
                    normalized_balance=[
                        ((outflow + v.sum()) / (perimeter * current_scale)).tolist()
                        for v in fluxes
                    ],
                )
            )
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        coefficients=coefficients,
        intervals=intervals,
        dimensions=counts,
    )
    for path in (
        args.correction,
        args.patches,
        Path(__file__),
        Path(__file__).with_name("potential_refinement.py"),
        args.output.with_suffix(".npz"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                coupled_solution=False,
                intervals=intervals,
                dimensions=counts,
                algebraic_residuals=residuals,
                rows=rows,
                current_rows=current_rows,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
