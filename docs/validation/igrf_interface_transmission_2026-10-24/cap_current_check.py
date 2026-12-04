"""Six bounded-cap FAC work tests on one unchanged steady solution.

The two new p=6,m=0 directions accompany retained p=4/5 controls on
both legs. They use the same complete spherical Green inverse as the
model, never a diagnostic harmonic cutoff. Lower scalar values and
slopes define the ordinary angle-Hermite interpolant; upper test loads
are integrated directly. No magnetic energy or state is changed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts.tools.check_igrf_boundary_work import interpolate_lower_potential_gradient
from scripts.tools.check_igrf_currents import OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, chart_quadrature
from scripts.tools.check_igrf_tube_field import lower_current_potential, tube_jacobian

DIRECTORY = Path(__file__).parent
sys.path.insert(0, str(DIRECTORY))
from experiments.igrf.boundary_geometry import (  # noqa: E402
    cap_current_coordinates,
    cap_current_modes,
    lower_surface_jacobian,
    potential_boundary_modes,
)
from experiments.igrf.scalar_sources import lower_scalar_source  # noqa: E402
from sources import boundary_values  # noqa: E402
from steady_check import read_steady  # noqa: E402
from work import lower_scalar_maps  # noqa: E402


def main():
    """Test current representation on one fixed model solution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--upper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-order", type=int, default=24)
    parser.add_argument("--source-longitudes", type=int, default=64)
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--work-order", type=int, default=16)
    parser.add_argument("--work-longitudes", type=int, default=64)
    parser.add_argument("--probe-order", type=int, default=32)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output; existing evidence is not overwritten.")
    if args.grid_order < 12 or min(args.source_order, args.work_order, args.probe_order) < 2:
        parser.error("Use at least twelve scalar nodes and positive integration rules.")
    started = perf_counter()
    h, geometry, history = read_steady(args.steady)
    upper_report = json.loads(args.upper.with_suffix(".json").read_text())
    with args.upper.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != upper_report["sha256"]:
            raise ValueError("Changed prepared upper sources.")
    geometry_path = Path(history["geometry"])
    if (
        upper_report["provenance"][upper_report["options"]["geometry"]]
        != history["provenance"][str(geometry_path)]
    ):
        raise ValueError("Upper sources and steady solution use different geometry.")
    field = igrf_snapshot()
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    current = h["steady"][first : first + h["current_amplitudes"].shape[1], None]
    base = h["coordinates"].shape[1]
    lower_sources = {
        kind: lower_scalar_source(h, {}, kind=kind, amplitudes=amplitudes)
        for kind, amplitudes in (("current", current), ("lifting", current[:base]))
    }
    T, balance = cap_current_coordinates(geometry, 6, 0)
    raw = np.zeros((23, 6))
    raw[7:14, :3], raw[14:21, 3:] = T, T
    cap_count = h["cap_coordinates"].shape[1]
    cap_start = h["current_amplitudes"].shape[1] - 2 * cap_count
    cap_m = int(upper_report["physical_options"]["cap_longitude_degree"])
    width = 2 * cap_m + 1
    controls = np.array(
        [cap_start, cap_start + width, cap_start + cap_count, cap_start + cap_count + width]
    )
    test_controls = np.array([0, 1, 3, 4])
    source = chart_quadrature(
        geometry,
        "inner",
        order=args.grid_order,
        longitudes=args.source_longitudes,
        coordinate="dipole_mu",
    )
    source["current_values"] = np.empty((len(source["points"]), 6))
    source["current_gradients"] = np.empty((len(source["points"]), 3, 6))
    source.update(current_amplitudes=raw, current_longitude_degree=np.array(0))
    longitude, membership = np.unique(source["labels"][:, 1], return_inverse=True)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=history["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        tests=[f"leg{leg}_p{p}_m0" for leg in (0, 1) for p in (4, 5, 6)],
        net_current_residual=(balance @ T).tolist(),
        retained_control_indices=controls.tolist(),
    )
    for i in range(1 if args.pilot_only else len(longitude)):
        selected = membership == i
        table = {k: source[k][selected] for k in ("points", "labels", "region", "leg")}
        t0 = perf_counter()
        values, gradient = lower_current_potential(
            geometry, table, raw, order=args.source_order, radial_degree=6, longitude_degree=0
        )
        source["current_values"][selected] = values
        source["current_gradients"][selected] = gradient
        if i == 0:
            report["first_lower_longitude_seconds"] = perf_counter() - t0
        if i % 8 == 0:
            print(
                "Lower scalar",
                i + 1,
                "/",
                len(longitude),
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    # Zero grazing residue means these tests have NO tied transmission
    # potential. Reuse the complete scalar preparation with that exact
    # zero, including its existing common endpoint and flux traces.
    if not args.pilot_only:
        source.update(
            lifting=np.zeros((250, 6)),
            lifting_values=np.zeros_like(source["current_values"]),
            lifting_gradients=np.zeros_like(source["current_gradients"]),
        )
        prepared = lower_scalar_maps(source, geometry)
        scalar, grid, interpolation = lower_scalar_source(prepared, {}, kind="current")
    with np.load(args.upper) as saved:
        np.testing.assert_array_equal(saved["current_amplitudes"], h["current_amplitudes"])
        upper = {k: saved[k] for k in ("points", "labels", "region", "leg", "weights")}
        all_longitudes, membership = np.unique(upper["labels"][:, 1], return_inverse=True)
        if len(all_longitudes) % args.work_longitudes:
            parser.error("Work longitudes must divide the prepared upper longitude count.")
        stride = len(all_longitudes) // args.work_longitudes
        selected = membership % stride == 0
        upper = {k: v[selected] for k, v in upper.items()}
        upper["weights"] *= stride
        magnetic = saved["current_field"][selected] @ current
        retained_upper = saved["current_field"][selected][..., controls]
    upper_work, lower_work = np.zeros(6), np.zeros(6)
    upper_control_work_difference = np.zeros(4)
    upper_control_error = np.zeros(4)
    longitude, membership = np.unique(upper["labels"][:, 1], return_inverse=True)
    for i in range(1 if args.pilot_only else len(longitude)):
        selected = membership == i
        table = {k: v[selected] for k, v in upper.items()}
        t0 = perf_counter()
        test_B = cap_current_modes(
            geometry, table, T, source_order=args.source_order, longitude_degree=0, lower=False
        )
        if i == 0:
            report["first_upper_longitude_seconds"] = perf_counter() - t0
        upper_control_error = np.maximum(
            upper_control_error,
            np.max(
                np.linalg.norm(test_B[..., test_controls] - retained_upper[selected], axis=1),
                axis=0,
            ),
        )
        free = potential_boundary_modes(
            trial,
            geometry,
            table,
            trial["projection"],
            lower=False,
            amplitudes=h["steady"][lc:first, None],
        )
        _, E, drive = boundary_electric(field, table["points"], magnetic[selected] + free)
        # B_test=-n cross K_test; the upper load is g_test=-K_test.
        g = -np.cross(table["points"][..., None] / OUTER, test_B, axis=1)
        g_reference = -np.cross(
            table["points"][..., None] / OUTER, retained_upper[selected], axis=1
        )
        upper_control_work_difference += np.einsum(
            "pci,pc,p->i",
            g[..., test_controls] - g_reference,
            E[..., 0] + drive,
            table["weights"],
            optimize=True,
        )
        upper_work += np.einsum(
            "pci,pc,p->i", g, E[..., 0] + drive, table["weights"], optimize=True
        )
        if i % 8 == 0:
            print(
                "Upper work",
                i + 1,
                "/",
                len(longitude),
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    if not args.pilot_only:
        breakpoints = np.union1d(
            h["lower_source_breakpoints"], prepared["lower_source_breakpoints"]
        )
        if "closed_log_breakpoints" in h:
            breakpoints = np.union1d(breakpoints, h["closed_log_breakpoints"])
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.work_order,
            longitudes=args.work_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=breakpoints,
        )
        lower_control_difference = np.zeros(4)
        reference, ref_grid, ref_options = lower_scalar_source(
            h, {}, kind="current", columns=controls
        )
        for start in range(0, len(rule["points"]), 256):
            table = {k: v[start : start + 256] for k, v in rule.items()}
            jacobian = lower_surface_jacobian(geometry, table)
            table["surface_jacobian"] = jacobian
            _, E, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=args.source_order,
                cap_m=cap_m,
                lower_sources=lower_sources,
            )
            K = interpolate_lower_potential_gradient(
                scalar, grid, table, jacobian, **interpolation
            )
            K_control = interpolate_lower_potential_gradient(
                reference, ref_grid, table, jacobian, **ref_options
            )
            lower_work += np.einsum("pci,pc,p->i", K, E, table["weights"], optimize=True)
            lower_control_difference += np.einsum(
                "pci,pc,p->i",
                K[..., test_controls] - K_control,
                E,
                table["weights"],
                optimize=True,
            )
        labels = np.array([[1.54, 0.7, 1], [0.03, 0.7, 1], [0.45, 1.4, 1], [1.2, 0.7, 1]])
        probes = []
        for region, subset in (("closed", labels[:1]), ("cap", labels[1:])):
            points, _ = tube_jacobian(geometry[region], subset)
            probes.append(
                dict(
                    points=np.concatenate((points[:, 0], points[:, 1])),
                    labels=np.tile(subset, (2, 1)),
                    region=np.full(2 * len(subset), int(region == "cap")),
                    leg=np.repeat([0, 1], len(subset)),
                )
            )
        table = {k: np.concatenate([p[k] for p in probes]) for k in probes[0]}
        jacobian = lower_surface_jacobian(geometry, table)
        interpolated = interpolate_lower_potential_gradient(
            scalar, grid, table, jacobian, **interpolation
        )
        _, direct = lower_current_potential(
            geometry, table, raw, order=args.probe_order, radial_degree=6, longitude_degree=0
        )
        report.update(
            lower_work=lower_work.tolist(),
            upper_work=upper_work.tolist(),
            total_work=(lower_work + upper_work).tolist(),
            lower_retained_preparation_work_difference=lower_control_difference.tolist(),
            upper_retained_max_absolute_field_difference=upper_control_error.tolist(),
            upper_retained_work_difference=upper_control_work_difference.tolist(),
            retained_reference_total_work=(
                (lower_work + upper_work)[test_controls]
                - lower_control_difference
                - upper_control_work_difference
            ).tolist(),
            off_grid=dict(
                labels=table["labels"].tolist(),
                region=table["region"].tolist(),
                leg=table["leg"].tolist(),
                interpolated_gradient=interpolated.tolist(),
                direct_gradient=direct.tolist(),
                maximum_relative_gradient_difference=(
                    np.max(np.linalg.norm(interpolated - direct, axis=1), axis=0)
                    / np.max(np.linalg.norm(direct, axis=1), axis=0)
                ).tolist(),
            ),
        )
    report["elapsed_seconds"] = perf_counter() - started
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.upper,
        args.upper.with_suffix(".json"),
        Path(history["geometry"]),
        Path(__file__),
        DIRECTORY / "work.py",
        DIRECTORY / "steady_check.py",
        Path(__file__).with_name("sources.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    report["provenance"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report["reproduction_source"] = Path(__file__).read_text()
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output, "seconds", round(report["elapsed_seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
