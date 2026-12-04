"""Audit potential rows against independently reconstructed Br rates.

For a retained scalar test chi with zero upper trace, Green's identity
requires -integral(chi*Br_dot) = H_test*xdot. This is a test of magnetic
representation, separate from the ODE identity H*xdot+D*x+f=0. Optional
direct electric integration checks the other side using physical loads
on a fresh surface rule. It does not use D to define that integral.

Report signed terms for each test and time. Their differences must not
be hidden by normalization against total electric-field or state energy.
No state, rate, interface condition or boundary load is changed here.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from dynamic_flux_check import band_normal_rate
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_boundary_modes
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from magnetic_energy import free_potential_harmonics
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import chart_quadrature
from sources import boundary_values
from steady_check import INNER, igrf_snapshot, read_steady


def normal_rate_pairing(degrees, test_scalar, normal_rate):
    """Integrate chi_test*Br_dot on the sphere, in audit units.

    Real harmonics have squared norm 4*pi/(2*l+1); both arrays retain
    their harmonic axis. This is a field integral, not an energy row.
    """
    measure = INNER**2 * 4 * np.pi / (2 * np.asarray(degrees) + 1)
    return test_scalar.T @ (measure[:, None] * normal_rate)


def electric_work(table, test_current, electric):
    """Independent surface integral; components precede field/time."""
    return np.einsum("pci,pct,p->it", test_current, electric, table["weights"], optimize=True)


def main():
    """Keep matrix identities separate from physical field integrals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--columns", type=int, nargs="+", required=True)
    parser.add_argument("--band", type=Path)
    parser.add_argument("--projection-order", type=int, default=24)
    parser.add_argument("--projection-longitudes", type=int, default=256)
    parser.add_argument("--electric-order", type=int)
    parser.add_argument("--electric-longitudes", type=int, default=64)
    parser.add_argument("--source-order", type=int, default=24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh evidence path.")
    thread_environment = verify_worker_environment(
        args.workers if args.electric_order is not None else 1
    )
    started, provenance = perf_counter(), {}

    def verify(path, digest):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed input: {path}")
        provenance[str(path)] = digest

    hr = json.loads(args.history.with_suffix(".json").read_text())
    verify(args.history, hr["sha256"])
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if hr["reference_sha256"] != parent["sha256"]:
        parser.error("History and boundary trial differ.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    columns = np.asarray(args.columns)
    if np.any(columns < 0) or np.any(columns >= lc) or args.workers < 1:
        parser.error("Select retained lower-potential columns and positive workers.")
    tests = np.zeros((lc, len(columns)))
    tests[columns, np.arange(len(columns))] = 1
    with np.load(args.history) as saved:
        states, rates, times = saved["state"], saved["rate"], saved["times"]
    energy_path = Path(hr["options"]["energy"])
    er = json.loads(energy_path.with_suffix(".json").read_text())
    verify(energy_path, er["sha256"])
    if (
        er["reference_sha256"] != parent["sha256"]
        or er["geometry_sha256"] != hr["geometry_sha256"]
    ):
        parser.error("Energy and history use different physical trials.")
    with np.load(energy_path) as saved:
        degree = int(saved["energy_degree"])
        ell = np.asarray(SHBasis(degree, degree).n)
        nc = saved["current_normal"].shape[-1]
        normal = (
            potential_modes(
                ell, INNER, saved["lower_jump"] @ rates.T, saved["upper_trace"] @ rates.T
            )[0]
            + saved["current_normal"][0] @ rates[:, -nc:].T
        )
        scalar = saved["lower_jump"][:, columns]
        mass = saved["H"][columns] @ rates.T
    with np.load(reference) as saved:
        work = saved["D"][columns] @ states.T + saved["f"][columns, None] * drive_amplitude(times)
    degrees = [degree]
    flux = [normal_rate_pairing(ell, scalar, normal)]
    if args.band is not None:
        br = json.loads(args.band.with_suffix(".json").read_text())
        verify(args.band, br["sha256"])
        if (
            br["reference_sha256"] != parent["sha256"]
            or br["geometry_sha256"] != hr["geometry_sha256"]
        ):
            parser.error("Observer band must describe the identical physical trial.")
        low, high = br["band"]
        if low != degree + 1:
            parser.error("The added observer band must immediately follow the baseline.")
        with np.load(args.band) as saved:
            np.testing.assert_array_equal(
                saved["state_amplitudes"], np.column_stack((states.T, rates.T))
            )
            normal = band_normal_rate(saved, len(times))
        basis = SHBasis(high, high, min_degree=low, legendre_method="scipy")
        scalar = free_potential_harmonics(
            trial,
            geometry,
            basis,
            lower=True,
            amplitudes=tests,
            order=args.projection_order,
            longitudes=args.projection_longitudes,
        )
        flux.append(flux[-1] + normal_rate_pairing(basis.n, scalar, normal))
        degrees.append(high)
    result = dict(
        scope=__doc__,
        thread_environment=thread_environment,
        full_model_accepted=False,
        columns=columns.tolist(),
        times=times.tolist(),
        mass_pairing=mass.tolist(),
        assembled_work=work.tolist(),
        assembled_ode_defect=(mass + work).tolist(),
        observers=[
            dict(degree=degree, flux_pairing=f.tolist(), green_identity_defect=(f + mass).tolist())
            for degree, f in zip(degrees, flux, strict=True)
        ],
    )
    if args.electric_order is not None:
        # Exact support only: retaining nonzero test currents never
        # drops a small value or removes a geometric neighbourhood.
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.electric_order,
            longitudes=args.electric_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints={
                region: trial.get(f"lower_{region}_knots", ()) for region in ("closed", "cap")
            },
        )
        field, electric_integral = igrf_snapshot(), np.zeros_like(mass)
        _, membership = np.unique(rule["labels"][:, 1], return_inverse=True)

        def longitude_work(index):
            table = {k: v[membership == index] for k, v in rule.items()}
            table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
            current = potential_boundary_modes(
                trial, geometry, table, trial["projection"], lower=True, amplitudes=tests
            )
            active = np.any(current != 0, axis=(1, 2))
            if not np.any(active):
                return np.zeros_like(mass), 0
            table = {k: v[active] for k, v in table.items()}
            _, electric, _ = boundary_values(
                h,
                geometry,
                field,
                table,
                lower=True,
                source_order=args.source_order,
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=states.T,
                drive_scale=drive_amplitude(times),
            )
            return electric_work(table, current[active], electric), len(electric)

        points = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, (value, count) in enumerate(
                pool.map(longitude_work, range(args.electric_longitudes))
            ):
                electric_integral += value
                points += count
                print(
                    "Independent electric work",
                    index + 1,
                    "/",
                    args.electric_longitudes,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
        result.update(
            electric_point_count=points,
            independent_work=electric_integral.tolist(),
            work_reintegration_defect=(electric_integral - work).tolist(),
            independent_faraday_defects=[(f - electric_integral).tolist() for f in flux],
        )
    for path in (
        reference,
        reference.with_suffix(".json"),
        args.history.with_suffix(".json"),
        energy_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        Path(__file__).with_name("magnetic_energy.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result.update(
        history_sha256=hr["sha256"],
        provenance=provenance,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved independent weak checks", args.output, flush=True)


if __name__ == "__main__":
    main()
