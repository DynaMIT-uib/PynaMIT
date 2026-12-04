"""Use one physical ribbon observer across re-solved spatial trials.

Observe both ionospheric voltages from their load laws. Add the free
lower potential, transported toroidal field, particular poloidal field
and regular potential separately. Recompute the current's upper image
from the same sources as its particular field. Subtract its original
image from the saved regular potential before adding the direct one.
Only the remaining regular potential uses stored harmonic traces;
report its cutoff dependence separately from the spatial trial.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from closed_ribbon_observer import (
    CLOSED_APEX_BOUNDS,
    lower_curve_flux,
    lower_source_flux,
    ribbon_loop,
    ribbon_path_parts,
)
from kompe import SHBasis
from magnetic_fields import read_arrays
from patch_grid import surface_coordinates
from poloidal_ribbon_flux import ribbon_current_flux
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_source_solve import spherical_arrays
from sources import boundary_values
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from toroidal_ribbon_flux import current_ribbon
from volume_sources import saved_current_coordinates
from weak_potential_energy import potential_sources


def observe_ribbons(
    h,
    g,
    ep,
    cases,
    times,
    states,
    rates,
    initial,
    longitudes,
    *,
    refined,
    apex_edges=CLOSED_APEX_BOUNDS,
    relative_order=None,
):
    """Contract sources once, then integrate each physical loop."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    current = rates[first:]
    regular, log = saved_current_coordinates(h)
    regular = regular @ current
    log = log @ current
    deg, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    field = igrf_snapshot()
    intervals = int(trial["lower_interface_intervals"])
    native = np.arange(1, intervals) / intervals
    knots = (
        np.union1d(native, trial.get("lower_closed_knots", ())),
        np.union1d(native, trial.get("lower_cap_knots", ())),
    )
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    if refined:
        scalar_rule = (24, 768, 112)
        pol_rule = (32, 24, 32, 96, 16)
        tor_rule = (36, 36, 112)
        electric_rule = (24, 32)
    else:
        scalar_rule = (20, 512, 96)
        pol_rule = (22, 18, 18, 72, 12)
        tor_rule = (24, 24, 80)
        electric_rule = (16, 28)
    panel, nlon, tied = scalar_rule
    x, _, q, _ = potential_sources(
        trial, g, rates[:lc], order=panel, longitudes=nlon, degree=None, radial_source="continuous"
    )
    y, _, s = lifting_sources(h, g, field, current, order=tied, longitudes=nlon)
    x = np.concatenate((x, y.reshape(-1, 3)))
    q = np.concatenate((q, s.reshape(-1, rates.shape[1])))
    with np.load(ep) as saved:
        degree = int(saved["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        chi = saved["lower_jump"] @ rates
        upper = saved["upper_trace"] @ rates
        br = saved["current_normal"][1] @ current
    # Free particular Bcf(R)=-Br(R)/(l+1). Removing its compensating
    # boundary scalar leaves the prescribed TOTAL trace. Keep the
    # reflection of the free lower potential in the regular field.
    imposed = (
        upper
        - OUTER * br / (ell + 1)[:, None]
        - (ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1))[:, None] * chi
    )
    rows = []
    for lon, bounds in product(longitudes, zip(apex_edges[:-1], apex_edges[1:], strict=True)):
        _, points, dl, labels = ribbon_loop(
            g, lon, knots, 48, apex_bounds=bounds, with_labels=True
        )
        segments = ribbon_path_parts(labels).ravel()
        lower_parts = np.array(
            [
                unit
                * (
                    lower_source_flux(points[segments == j], dl[segments == j], x, q, INNER)
                    if relative_order is None
                    else lower_curve_flux(
                        points[segments == j],
                        dl[segments == j],
                        x.reshape(-1, nlon, 3),
                        q.reshape(-1, nlon, rates.shape[1]),
                        INNER,
                        lon,
                        order=relative_order,
                    )
                )
                for j in range(3)
            ]
        )
        lower = lower_parts.sum(axis=0)
        weights = np.zeros((3, len(ell)))
        for start in range(0, len(points), 16):
            part = slice(start, start + 16)
            r, n, _, G = spherical_arrays(points[part], basis)
            dg = np.einsum("pc,pck->pk", np.cross(dl[part], n), G)
            entries = -unit * (r[:, None] / OUTER) ** ell * dg / (ell + 1)
            for j in np.unique(segments[part]):
                weights[j] += entries[segments[part] == j].sum(axis=0)
        regular_parts = weights @ imposed
        weight = weights.sum(axis=0)
        other = regular_parts.sum(axis=0)
        spectral_image = weight @ (OUTER * br / (ell + 1)[:, None])
        print("Upper/lower potential ready", flush=True)
        tor = (
            current_ribbon(
                g,
                lon,
                regular,
                log,
                deg,
                m,
                path_order=tor_rule[0],
                source_order=tor_rule[1],
                longitude_order=tor_rule[2],
                apex_bounds=bounds,
            ).sum(axis=0)
            * unit
        )
        poloidal_parts = ribbon_current_flux(
            g, lon, knots, regular, log, deg, m, pol_rule, apex_bounds=bounds, by_path=True
        ).sum(axis=1)
        free, image = poloidal_parts.sum(axis=0)
        magnetic_parts = lower_parts + regular_parts + poloidal_parts.sum(axis=1)
        # A_r dr contributes on curved sides, not on footprint arcs.
        magnetic_parts[2] += tor
        print("Current sources ready", flush=True)
        ends, _, _ = ribbon_loop(g, lon, knots, electric_rule[0], apex_bounds=bounds)
        volts = []
        load_states = np.column_stack((states, initial))
        drive = drive_amplitude(np.r_[times, np.zeros(len(times))])
        for table, dl in ends:
            _, E, _ = boundary_values(
                h,
                g,
                field,
                table,
                lower=True,
                source_order=electric_rule[1],
                cap_m=int(h["cap_longitude_degree"]),
                amplitudes=load_states,
                drive_scale=drive,
            )
            volts.append(unit * np.einsum("pc,pck->k", dl, E))
        total = lower + tor + free + image + other
        voltage, steady_voltage = np.split(volts[1] - volts[0], 2)
        defect = voltage + total
        scale = []
        for leg in (0, 1):
            _, xu, xv = surface_coordinates(g, leg, np.mean(bounds), lon)
            transverse = xv - xu * (np.sum(xv * xu) / np.sum(xu * xu))
            scale.append(float(np.linalg.norm(transverse) * REFERENCE_RADIUS_M / 1000))
        for i, (case, time) in enumerate(zip(cases, times, strict=True)):
            rows.append(
                dict(
                    intervals=int(case[0]),
                    closed_degree=int(case[1]),
                    time_s=float(time),
                    longitude=lon,
                    apex_bounds=list(bounds),
                    footprint_transverse_km_per_rad=scale,
                    start_V=volts[0][i],
                    end_V=volts[1][i],
                    voltage_difference_V=voltage[i],
                    initial_voltage_difference_V=steady_voltage[i],
                    lower_free_V=lower[i],
                    toroidal_V=tor[i],
                    poloidal_free_V=free[i],
                    upper_image_V=image[i],
                    spectral_upper_image_V=spectral_image[i],
                    remaining_regular_V=other[i],
                    remaining_regular_increment_65_96_V=weight[ell > 64] @ imposed[ell > 64, i],
                    flux_rate_V=total[i],
                    oriented_footprints_and_gap_V=magnetic_parts[:, i].tolist(),
                    footprint_terms_V=dict(
                        lower_free=lower_parts[:2, i].tolist(),
                        regular=regular_parts[:2, i].tolist(),
                        poloidal_free=poloidal_parts[:2, 0, i].tolist(),
                        upper_image=poloidal_parts[:2, 1, i].tolist(),
                    ),
                    defect_V=defect[i],
                )
            )
        print("Apex longitude", lon, "residual (mV)", 1000 * defect, flush=True)
    return rows, dict(
        scalar_rule=scalar_rule,
        toroidal_rule=tor_rule,
        poloidal_rule=pol_rule,
        electric_rule=electric_rule,
        regular_degree=degree,
        potential_relative_order=relative_order,
    )


def main():
    """Batch the states and rates before source integration."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--histories", type=Path, help="Re-solved nested trials")
    inputs.add_argument("--history", type=Path, help="One original trajectory")
    parser.add_argument(
        "--time", type=float, nargs="+", required=True, help="Exact saved times (seconds)."
    )
    parser.add_argument(
        "--longitudes",
        type=float,
        nargs="+",
        required=True,
        help="Field-line apex longitudes (rad)",
    )
    parser.add_argument(
        "--split-apex-at",
        type=float,
        nargs="+",
        default=(),
        help="Split original ribbon at these interior apex radii (reference radii).",
    )
    parser.add_argument("--refined", action="store_true")
    parser.add_argument(
        "--relative-order",
        type=int,
        help="Integrate potential-source longitude relative to each ribbon.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    provenance = {}
    trajectories, report = read_arrays(args.history or args.histories, provenance)
    ref, ep = (Path(report["options"][k]) for k in ("reference", "energy"))
    h, g, parent = read_steady(ref)
    with ep.open("rb") as stream:
        provenance[str(ep)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        parent["sha256"] != report["reference_sha256"]
        or provenance[str(ep)] != report["provenance"][str(ep)]
    ):
        parser.error("Different physical fields or magnetic form.")
    provenance[str(ref)] = parent["sha256"]
    t = trajectories["times"].tolist()
    if any(time not in t for time in args.time):
        parser.error("Select saved times; this observer does not interpolate trajectories.")
    ix = [t.index(time) for time in args.time]
    if args.histories:
        cases = trajectories["cases"]
        states, rates = trajectories["state"], trajectories["rate"]
    else:
        cases = [(h["trial_lower_interface_intervals"], parent["closed_degree"])]
        states, rates = trajectories["state"][None], trajectories["rate"][None]
    # Flatten (trial, time) into the field axis. Every requested field
    # shares the same source geometry and Green-kernel integrations.
    initial = np.repeat(states[:, t.index(0)], len(ix), axis=0).T
    times = np.tile(args.time, len(cases))
    cases = np.repeat(cases, len(ix), axis=0)
    states = states[:, ix].reshape(-1, states.shape[-1]).T
    rates = rates[:, ix].reshape(-1, rates.shape[-1]).T
    edges = np.r_[CLOSED_APEX_BOUNDS[0], args.split_apex_at, CLOSED_APEX_BOUNDS[1]]
    if np.any(np.diff(edges) <= 0):
        parser.error("Split radii must be strictly ordered inside the original ribbon.")
    rows, rules = observe_ribbons(
        h,
        g,
        ep,
        cases,
        times,
        states,
        rates,
        initial,
        args.longitudes,
        refined=args.refined,
        apex_edges=edges,
        relative_order=args.relative_order,
    )
    for fun in (
        main,
        ribbon_current_flux,
        current_ribbon,
        potential_sources,
        lower_source_flux,
        boundary_values,
    ):
        path = Path(fun.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                rows=rows,
                **{("histories_sha256" if args.histories else "history_sha256"): report["sha256"]},
                provenance=provenance,
                **rules,
                full_model_accepted=False,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
