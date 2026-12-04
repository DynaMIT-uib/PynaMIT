"""Test closed-FAC approximation through independent cell currents.

Fit integrated currents from the voltage reference, NOT magnetic work or
ribbon errors. This is an approximation diagnostic, never a replacement
state. Both hemispheres are evaluated independently. Shared cell edges
cancel exactly; source fluxes use independent interior quadrature.
The finite interior band excludes the equator and separator themselves.
No singular sheet is removed from, or altered in, the physical solve.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from patch_grid import surface_coordinates
from potential_space_check import normal_current_flux
from scipy.linalg import qr, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_voltage import endpoint_table, solved_fields, voltage
from volume_sources import saved_current_coordinates


def reference_cell_currents(geometry, state, space, angles, longitudes, *, order):
    """Outward radial FAC from -div(K), integrating each edge once.

    Radial cells must split the reference spline knots. The last
    longitude edge is the periodic copy of the first, not reevaluated.
    Angles and currents retain separate hemisphere and cell axes.
    """
    z, w = roots_legendre(order)
    a = (angles[:-1, None] + angles[1:, None] + np.diff(angles)[:, None] * z) / 2
    wa = np.diff(angles)[:, None] * w / 2
    dv = 2 * np.pi / longitudes
    v = np.arange(longitudes) * dv
    vv = v[:, None] + dv * (z + 1) / 2
    av, va = np.broadcast_arrays(a[:, :, None], v[None, None])
    aa, vv = np.broadcast_arrays(angles[:, None, None], vv[None])
    labels = np.column_stack(
        (np.r_[av.ravel(), aa.ravel()], np.r_[va.ravel(), vv.ravel()], np.ones(av.size + aa.size))
    )
    field, result = igrf_snapshot(), []
    for leg in (0, 1):
        density = np.empty(len(labels))
        for start in range(0, len(labels), 64):
            sl = slice(start, start + 64)
            table = endpoint_table(geometry, "closed", leg, labels[sl])
            _, K = solved_fields(
                field, geometry, state, table, space, lower=True, drive=voltage.benchmark_drive
            )
            n = table["points"] / INNER
            J = table["surface_jacobian"]
            orientation = np.sign(np.einsum("pc,pc->p", n, np.cross(J[:, 0], J[:, 1])))
            along_a = np.arange(start, min(start + 64, len(labels))) < av.size
            tangent = np.where(along_a[:, None], J[:, 0], J[:, 1])
            density[sl] = orientation * np.einsum("pc,pc->p", K, np.cross(tangent, n))
        vertical = np.einsum("aqv,aq->av", density[: av.size].reshape(av.shape), wa)
        horizontal = np.einsum("avq,q->av", density[av.size :].reshape(aa.shape), w * dv / 2)
        # -outward sheet-current flux is the outward radial FAC.
        result.append(-(vertical - np.roll(vertical, -1, axis=1) + np.diff(horizontal, axis=0)))
    return np.array(result)


def current_cell_modes(geometry, angles, longitudes, degree, m, log_m, *, order):
    """Closed-tube flux per polynomial and logarithmic source."""
    z, w = roots_legendre(order)
    dv = 2 * np.pi / longitudes
    v = (np.arange(longitudes)[:, None] + (z + 1) / 2) * dv
    result = []
    for left, right in zip(angles[:-1], angles[1:], strict=True):
        a, longitude = np.broadcast_arrays(
            ((left + right + (right - left) * z) / 2)[:, None, None], v[None]
        )
        flux = current_flux_density(
            geometry["closed"]["boundaries"][INNER],
            a,
            longitude,
            radial_degree=0,
            longitude_degree=m,
            cap_profile="grazing",
        ).reshape(*a.shape, 2 * m + 1)
        P = legvander(2 * np.sin(a[:, 0, 0]) ** 2 - 1, degree)
        regular = np.einsum("avqm,ap,a,q->vpm", flux, P, w, w).reshape(longitudes, -1)
        logarithmic = np.einsum(
            "avqm,a,q->vm", flux[..., : 2 * log_m + 1], 2 * w * np.log(np.cos(a[:, 0, 0])), w
        )
        result.append(np.column_stack((regular, logarithmic)) * ((right - left) * dv / 4))
    return np.stack(result)


def fit_cell_currents(modes, currents):
    """Unregularized, column-scaled QR; retain every supplied mode."""
    A = modes.reshape(-1, modes.shape[-1])
    target = currents.reshape(len(A), -1)
    scale = np.linalg.norm(A, axis=0)
    Q, R = qr(A / scale, mode="economic")
    coefficients = solve_triangular(R, Q.T @ target) / scale[:, None]
    return (
        coefficients,
        (A @ coefficients - target).reshape(currents.shape),
        float(np.min(abs(np.diag(R))) / np.max(abs(np.diag(R)))),
    )


def main():
    """Keep projection error distinct from magnetic-solve error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, nargs=2, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[13, 15, 19, 23])
    parser.add_argument("--longitude-degree", type=int)
    parser.add_argument("--patch-report", type=Path, help="Independent held-out current patches.")
    parser.add_argument("--cells", type=int, default=64)
    parser.add_argument("--longitudes", type=int, default=80)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Choose fresh outputs; preserve existing evidence.")
    h, geometry, parent = read_steady(args.steady)
    native_m = int(h["current_longitude_degree"])
    m = native_m if args.longitude_degree is None else args.longitude_degree
    lm = int(h["closed_log_longitude_degree"])
    if m < max(native_m, lm):
        parser.error("Keep the saved Fourier modes when diagnosing an enlarged space.")
    if args.longitudes <= 2 * m or args.cells < 16 or args.cells % 16:
        parser.error("Resolve all Fourier modes; use a positive multiple of 16 radial cells.")
    q = np.r_[np.arange(args.cells // 16, args.cells) / args.cells, 1 - 1 / (2 * args.cells)]
    angles = np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
    ]
    paths += [p for path in args.voltage for p in (path, path.with_suffix(".npz"))]
    paths += [Path(solved_fields.__code__.co_filename), Path(voltage.__file__)]
    paths += [Path(saved_current_coordinates.__code__.co_filename)]
    paths += sorted(Path("scripts/tools").glob("check_igrf_*.py"))
    patches = []
    if args.patch_report:
        patch_report = json.loads(args.patch_report.read_text())
        if patch_report["options"]["voltage"] != [str(p) for p in args.voltage] or (
            patch_report["provenance"][parent["geometry"]]
            != parent["provenance"][parent["geometry"]]
        ):
            parser.error("Held-out patches must use these reference states and geometry.")
        for path in args.voltage:
            if patch_report["provenance"][str(path)] != digest(path):
                parser.error("Changed held-out reference.")
        patches = [p for p in patch_report["resolved_patches"] if p["region"] == "closed"]
        paths += [args.patch_report, Path(normal_current_flux.__code__.co_filename)]
    provenance = {str(p): digest(p) for p in paths}
    references = []
    for path in args.voltage:
        report = json.loads(path.read_text())
        arrays = path.with_suffix(".npz")
        if (
            digest(arrays) != report["sha256"]
            or report["geometry_sha256"] != parent["provenance"][parent["geometry"]]
            or report["options"]["case"] != "benchmark"
            or report["options"]["geometry_evaluation"] != "polynomial"
            or args.cells % report["space"]["intervals"]
        ):
            parser.error("Use matching voltage references whose knots divide the cell grid.")
        with np.load(arrays) as saved:
            state = saved["state"]
        references.append(
            reference_cell_currents(
                geometry, state, report["space"], angles, args.longitudes, order=args.order
            )
        )
        print("Reference cells", path, flush=True)
    reference = np.array(references)
    modes = current_cell_modes(
        geometry, angles, args.longitudes, max(args.degrees), m, lm, order=args.order
    )
    # Average independently observed hemispheres only for the fit.
    # Their disagreement remains separately visible, never cancelled.
    target = ((reference[:, 0] - reference[:, 1]) / 2).transpose(1, 2, 0)
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M / MU0
    records, coefficients = [], {}

    def rms(x):
        return float(np.sqrt(np.mean(x**2)) * unit)

    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    coordinates, logarithmic = saved_current_coordinates(h)
    raw = coordinates @ h["steady"][first:]
    width = 2 * native_m + 1
    regular = raw[: (int(h["current_degree"]) + 1) * width].reshape(-1, width)
    if np.any(regular[max(args.degrees) + 1 :] != 0):
        parser.error("Diagnostic modes must cover the saved closed FAC degree.")
    regular = regular[: max(args.degrees) + 1]
    logs = logarithmic @ h["steady"][first:]
    padded = np.zeros((max(args.degrees) + 1, 2 * m + 1))
    padded[: len(regular), :width] = regular
    actual = modes @ np.r_[padded.ravel(), logs[: 2 * lm + 1]]
    for degree in args.degrees:
        selected = np.r_[
            : (degree + 1) * (2 * m + 1), modes.shape[-1] - (2 * lm + 1) : modes.shape[-1]
        ]
        coef, residual, ratio = fit_cell_currents(modes[..., selected], target)
        coefficients[str(degree)] = coef
        held_out = []
        for patch in patches:
            bounds, vbounds, leg = patch["apex_bounds"], patch["longitude_bounds"], patch["leg"]
            table, du, dv = surface_coordinates(
                geometry, leg, [np.mean(bounds)], [patch["longitude"]]
            )
            orientation = np.sign(np.sum(table["points"] * np.cross(du, dv)))
            size, width = (degree + 1) * (2 * m + 1), 2 * m + 1
            raw = np.zeros((3 * size + 2 * width, 1))
            raw[:size, 0] = coef[:size, -1]
            source = dict(
                trial_upper_interface_start=np.array(0),
                trial_upper_potential_coordinates=np.empty((0, 0)),
                current_amplitudes=raw,
                current_degree=np.array(degree),
                current_longitude_degree=np.array(m),
                closed_log_amplitudes=np.eye(2 * lm + 1),
                closed_log_longitude_degree=np.array(lm),
                steady=np.r_[1.0, coef[size:, -1]],
            )
            fitted = (
                orientation
                * unit
                * normal_current_flux(source, geometry, leg, bounds, vbounds, order=48).sum()
            )
            held_out.append(
                dict(
                    leg=leg,
                    longitude=patch["longitude"],
                    fitted_A=float(fitted),
                    reference_A=patch["reference_A"],
                )
            )
        records.append(
            dict(
                degree=degree,
                coordinates=len(selected),
                error_rms_A=[rms(residual[..., j]) for j in range(2)],
                qr_diagonal_ratio=ratio,
                held_out_patches=held_out,
            )
        )
        print(records[-1], flush=True)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays, angles=angles, reference=reference, magnetic=actual, **coefficients
    )
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed current-approximation input: {path}")
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        rows=records,
        reference_rms_A=rms(target[..., -1]),
        magnetic_error_rms_A=rms(actual - target[..., -1]),
        array_current_unit_A=float(unit),
        apex_bounds=(INNER + (OUTER - INNER) * np.sin(angles[[0, -1]]) ** 2).tolist(),
        reference_change_rms_A=rms(target[..., 1] - target[..., 0]),
        endpoint_mismatch_rms_A=[rms(r[0] + r[1]) for r in reference],
        options={
            k: [str(p) for p in v] if k == "voltage" else str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
        },
        sha256=digest(arrays),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
