"""Independent boundary power on one saved state or trajectory.

Integrate K.E below and g.E above from the physical boundary laws,
not the evolution matrix. Include the prescribed drive separately.
The lower-ball energy is included in the companion volume report,
so the lower work uses the sheet current K, not the gap trace alone.
All current/potential cross terms enter by summing fields first.

Compare dW/dt + P_lower + P_upper with zero on exactly the same
history and times. Surface and source quadrature remain explicit;
the companion volume calculation still shares some source forms
with evolution. This report alone cannot certify their accuracy.
For a steady state dW/dt is analytically zero: that mode checks only
boundary power, not a reconstructed magnetic energy or a trajectory.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from experiments.igrf.boundary_geometry import lower_surface_jacobian
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import chart_quadrature
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady
from steady_ribbon_checks import upper_geometry


def boundary_power(current, electric_parts, weights):
    """Return homogeneous loss and prescribed-drive work per time.

    Current axes are (point,Cartesian,time). Electric parts have an
    additional component-family axis before time, with drive last.
    Contract the TOTAL current with each electric contribution: pairing
    only matching source families would discard physical cross terms.
    """
    homogeneous = electric_parts[..., :-1, :].sum(axis=-2)
    return np.stack(
        [
            np.einsum("pct,pct,p->t", current, field, weights, optimize=True)
            for field in (homogeneous, electric_parts[..., -1, :])
        ]
    )


def energy_balance(volume, history_hash, times, lower, upper):
    """Combine independent work with the same magnetic energy rate."""
    if volume["history_sha256"] != history_hash or not np.array_equal(volume["times"], times):
        raise ValueError("Boundary power and energy must use the same trajectory and times.")
    rate = np.asarray(volume["energy_rate"])
    if rate.shape != np.shape(lower)[1:] or np.shape(lower) != np.shape(upper):
        raise ValueError("Power contributions must retain the complete time axis.")
    if not all(np.all(np.isfinite(v)) for v in (rate, lower, upper)):
        raise ValueError("Energy rate and boundary work must be finite.")
    loss, drive = lower + upper
    defect = rate + loss + drive
    scale = abs(rate) + abs(loss) + abs(drive)
    return dict(
        energy_rate=rate.tolist(),
        loss=loss.tolist(),
        drive_work=drive.tolist(),
        defect=defect.tolist(),
        normalization=scale.tolist(),
        relative_defect=[float(d / s) if s else None for d, s in zip(defect, scale, strict=True)],
    )


def main():
    """Reintegrate complete boundaries; never refit a state or rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    state = parser.add_mutually_exclusive_group(required=True)
    state.add_argument("--history", type=Path)
    state.add_argument("--steady", type=Path)
    parser.add_argument("--volume-report", type=Path)
    parser.add_argument("--rules", nargs="+", required=True, help="surface:longitude:source")
    parser.add_argument(
        "--sheet-rule",
        nargs=4,
        type=int,
        metavar=("INTERVALS", "FOURIER", "LONGITUDES", "GAUSS"),
        help="Compute lower K.E by joined-sphere Poisson work. Each upper rule integrates its own (unsplined) chart.",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.history) != bool(args.volume_report):
        parser.error(
            "A dynamic history requires a volume report; a steady check does not use one."
        )
    thread_environment = verify_worker_environment(args.workers)
    if args.output.exists():
        parser.error("Use a fresh report; preserve earlier validation evidence.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if args.workers < 1 or any(len(r) != 3 or min(r) < 2 for r in rules):
        parser.error("Use positive workers and three quadrature orders >= 2.")
    started = perf_counter()
    report = json.loads(args.history.with_suffix(".json").read_text()) if args.history else None
    reference = Path(report["options"]["reference"]) if args.history else args.steady
    h, geometry, parent = read_steady(reference)
    if args.history:
        volume = json.loads(args.volume_report.read_text())
        if report["reference_sha256"] != parent["sha256"]:
            parser.error("The physical boundary trial differs from the history.")
        with args.history.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != report["sha256"]:
                parser.error("Changed magnetic history.")
        with np.load(args.history) as saved:
            states, times = saved["state"], saved["times"]
        state_hash = report["sha256"]
        drive = drive_amplitude(times)
    else:
        states, times = h["steady"][None], np.array([0.0])
        state_hash, drive = parent["sha256"], np.ones(1)
        # This zero rate is a steady-state assumption, NOT a measured
        # volume-energy result. Label that distinction in the report.
        volume = dict(
            history_sha256=state_hash,
            times=times,
            energy_rate=np.zeros(1),
            independently_refined_source_forms=False,
        )
    # Validate the companion report before starting costly integration.
    energy_balance(volume, state_hash, times, np.zeros((2, len(times))), np.zeros((2, len(times))))
    field = igrf_snapshot()
    paths = [
        reference,
        reference.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(boundary_values.__code__.co_filename),
        Path(chart_quadrature.__code__.co_filename),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.history:
        paths += [args.history, args.history.with_suffix(".json"), args.volume_report]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if args.sheet_rule:
        from circuit_sheet_work import sheet_electric_fields

        intervals, m, nv, gauss = args.sheet_rule
        if min(args.sheet_rule) < 2 or nv <= 2 * m:
            parser.error("Invalid sheet quadrature.")
        for name in ("circuit_sheet_work.py", "closed_hodge_check.py"):
            path = Path(__file__).with_name(name)
            provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        samples, _ = sheet_electric_fields(
            h,
            geometry,
            states.T,
            intervals,
            m,
            nv,
            gauss,
            total_current=True,
            qtest=np.zeros(
                len(h["steady"])
                - int(h["trial_upper_interface_start"])
                - h["trial_upper_potential_coordinates"].shape[-1]
            ),
        )
        sheet_power = np.zeros((2, len(times)))
        for _, _, _, _, W, K, E in samples:
            sheet_power[0] += np.einsum("pct,pct,p->t", K, E.sum(axis=2), W, optimize=True)
    rows = []
    for order, longitudes, source_order in rules:
        powers = []
        for lower in (True, False):
            if lower and args.sheet_rule:
                powers.append(sheet_power)
                continue
            rule = chart_quadrature(
                geometry,
                "inner" if lower else "upper",
                order=order,
                longitudes=longitudes,
                coordinate="endpoint_mu",
                radial_intervals=1
                if args.sheet_rule
                else int(h["trial_lower_interface_intervals"]),
                radial_breakpoints={
                    region: h.get(f"trial_lower_{region}_knots", ())
                    for region in ("closed", "cap")
                }
                if lower
                else (),
            )
            _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)

            def integrate(
                index, rule=rule, membership=membership, lower=lower, source_order=source_order
            ):
                table = {k: v[membership == index] for k, v in rule.items()}
                table["surface_jacobian"] = (
                    lower_surface_jacobian(geometry, table)
                    if lower
                    else upper_geometry(geometry, table)["surface_jacobian"]
                )
                current, _, electric_parts = boundary_values(
                    h,
                    geometry,
                    field,
                    table,
                    lower=lower,
                    source_order=source_order,
                    cap_m=int(h["cap_longitude_degree"]),
                    amplitudes=states.T,
                    drive_scale=drive,
                )
                measured = boundary_power(current, electric_parts, table["weights"])
                if not np.isfinite(measured).all():
                    raise ArithmeticError(
                        f"Nonfinite boundary power at longitude index {index} (lower={lower})."
                    )
                return measured

            power = np.zeros((2, len(times)))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for index, value in enumerate(pool.map(integrate, range(longitudes))):
                    power += value
                    print(
                        "Boundary power",
                        "lower" if lower else "upper",
                        order,
                        index + 1,
                        "/",
                        longitudes,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
            powers.append(power)
        rows.append(
            dict(
                surface_order=order,
                longitudes=longitudes,
                source_order=source_order,
                lower_loss=powers[0][0].tolist(),
                lower_drive=powers[0][1].tolist(),
                upper_loss=powers[1][0].tolist(),
                upper_drive=powers[1][1].tolist(),
                **energy_balance(volume, state_hash, times, *powers),
            )
        )
    for p, digest in provenance.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed during boundary work: {p}")
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=bool(args.history),
        **({"history_sha256": state_hash} if args.history else {"steady_sha256": state_hash}),
        analytic_steady_energy_rate=not bool(args.history),
        times=times.tolist(),
        rows=rows,
        independent_boundary_work=True,
        thread_environment=thread_environment,
        independently_refined_volume_source_forms=volume["independently_refined_source_forms"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
