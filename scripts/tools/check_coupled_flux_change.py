"""Check time-integrated Faraday on fixed ribbons of an IGRF history.

Compare the change of independently reconstructed magnetic flux between
saved states with the voltage from the two physical boundary laws
integrated over each interval. The ideal field-line legs contribute to
the magnetic flux but not the electric work. No magnetic rate or time
difference quotient enters the flux. The affine post-step loads act on
the exact interval mean of the computed reduced trajectory; this does
not assume it solves the full ODE.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.linalg import expm, solve
from scripts.tools.observe_coupled_faraday import (
    CurrentBasis,
    boundary_fields,
    igrf_snapshot,
    load_tube_geometry,
    observation_knots,
    read_arrays,
    ribbon_paths,
    vector_potential,
)

# isort: split
from boundary_current import lower_current, upper_current


def interval_means(generator, initial, times):
    """Return endpoints and interval means of z'=G z."""
    times = np.asarray(times)
    if times.ndim != 1 or len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Use increasing step-response times, starting at zero.")
    endpoints = np.column_stack([expm(t * generator) @ initial for t in times])
    augmented = np.zeros((len(initial) + 1, len(initial) + 1))
    means = []
    for j, dt in enumerate(np.diff(times)):
        # Integral_0^1 exp(s dt G) z_j ds, without inverting G or
        # subtracting nearly equal fields at short intervals.
        augmented[:-1, :-1] = dt * generator
        augmented[:-1, -1] = endpoints[:, j]
        means.append(expm(augmented)[:-1, -1])
    return endpoints, np.column_stack(means)


def mean_boundary_sources(saved, report, states, rates, geometry, field, provenance):
    """Evaluate the Poisson sources and free scalars on interval means.

    Column zero checks the saved initial state/rate and source packing.
    Other columns are interval means, not additional samples. The rates
    are the analytic mean ODE rates. Only states enter the voltage.
    """
    options = report["options"]
    prep_path = Path(options["steady"])
    with prep_path.open("rb") as stream:
        provenance[str(prep_path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if provenance[str(prep_path)] != report["provenance"][str(prep_path)]:
        raise ValueError("Changed lower source breakpoints.")
    with np.load(prep_path) as prep:
        breaks = {
            k: prep[k]
            for k in (
                "trial_lower_interface_intervals",
                "trial_lower_closed_knots",
                "trial_lower_cap_knots",
            )
            if k in prep
        }
    current = CurrentBasis(geometry, **report["current_basis"])
    coordinates = current.coordinates()
    values = np.column_stack((states, rates))
    offset, fields = current.count, states.shape[1]
    native, errors = {}, {}
    for name in ("lower", "upper"):
        rule = options[name + "_source"]
        boundary = (
            lower_current(breaks, geometry, coordinates, field, rule[:4], degree=rule[4])
            if name == "lower"
            else upper_current(geometry, coordinates, rule[:4], degree=rule[4])
        )
        form = boundary.form
        form.factor()
        rhs, _ = boundary.source_rhs(values[: current.count])
        source = form.solve(rhs).reshape(*form.shape, 2, 2, fields)
        del rhs, form, boundary
        native[name + "_source"] = source
        reference = saved[name + "_source"][..., 0]
        error = np.linalg.norm((source[..., 0] - reference).reshape(-1, 2), axis=0)
        size = np.linalg.norm(reference.reshape(-1, 2), axis=0)
        errors[name] = dict(absolute=error.tolist(), reference_norm=size.tolist())
        if np.any(error > 1e-8 * size):
            raise ArithmeticError(
                f"Could not reproduce the saved {name} source: {error}, scales {size}"
            )
        nodes, modes = saved[name + "_scalar"].shape[:2]
        # Same pole regularity and scalar gauge as the saved state.
        free = np.ones((nodes, modes), dtype=bool)
        free[0], free[-1, 1:] = False, False
        chi = np.zeros((nodes, modes, 2 * fields))
        chi[free] = values[offset : offset + free.sum()]
        offset += free.sum()
        for suffix, group in (
            ("_scalar", slice(0, fields)),
            ("_scalar_rate", slice(fields, None)),
        ):
            native[name + suffix] = chi[..., group]
            np.testing.assert_array_equal(
                native[name + suffix][..., 0], saved[name + suffix][..., 0]
            )
    if offset != len(states):
        raise ValueError("The two free scalars did not consume the full spatial state.")
    return native, errors


def main():
    """Compare signed flux changes and voltage integrals in webers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--faraday", type=Path, required=True, help="Instantaneous physical path record"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh result path.")
    started, provenance = perf_counter(), {}
    sources = {
        Path(__file__),
        *(
            Path(f.__code__.co_filename)
            for f in (
                CurrentBasis.__init__,
                lower_current,
                boundary_fields,
                ribbon_paths,
                vector_potential,
                igrf_snapshot,
                load_tube_geometry,
            )
        ),
    }
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    path_record = json.loads(args.faraday.read_text())
    provenance[str(args.faraday)] = hashlib.sha256(args.faraday.read_bytes()).hexdigest()
    options = path_record["options"]
    trajectory = Path(options["trajectory"])
    parts = trajectory.parent
    saved, report = read_arrays(trajectory, provenance)
    if report["sha256"] != path_record["trajectory_sha256"]:
        raise ValueError("The paths and trajectory do not match.")
    time = saved["times"]
    np.testing.assert_array_equal(path_record["times_s"], time)
    manifest_path = parts / "inputs.json"
    provenance[str(manifest_path)] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text())
    initial_path = Path(manifest["solve"]).with_suffix(".npz")
    seed, initial_report = read_arrays(initial_path, provenance)
    if initial_report["sha256"] != report["provenance"][str(initial_path)]:
        raise ValueError("Changed steady initialization.")
    columns = [
        read_arrays(parts / f"direction-{j:03d}.npz", provenance)[0]
        for j in range(1, report["dimension"] + 1)
    ]
    V, HV, WV = (np.column_stack([c[key] for c in columns]) for key in ("V", "HV", "WV"))
    scale, gamma = seed["scale"], report["controls"]["drive_scale"]
    generator = -solve(V.T @ HV, V.T @ WV)
    z0 = (scale[:, None] * V).T @ (scale * ((1 - gamma) * seed["state"]))
    ends, means = interval_means(generator, z0, time)
    endpoint_error = np.linalg.norm(
        scale[:, None] * (gamma * seed["state"][:, None] + V @ ends - saved["state"]), axis=0
    )
    scaled_state = np.linalg.norm(scale[:, None] * saved["state"], axis=0)
    if np.max(endpoint_error / scaled_state) > 1e-9:
        raise ArithmeticError("The projected exponential did not reproduce this trajectory.")
    states = np.column_stack((saved["state"][:, 0], gamma * seed["state"][:, None] + V @ means))
    rates = np.column_stack((saved["rate"][:, 0], V @ (generator @ means)))
    del columns, V, HV, WV
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed tube geometry.")
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    native, source_errors = mean_boundary_sources(
        saved, report, states, rates, geometry, field, provenance
    )
    print("Verified interval means and native boundary sources", source_errors, flush=True)
    magnetic_path = Path(options["magnetic"])
    mr = json.loads(magnetic_path.read_text())
    provenance[str(magnetic_path)] = hashlib.sha256(magnetic_path.read_bytes()).hexdigest()
    if (
        mr["trajectory_sha256"] != report["sha256"]
        or mr["sha256"] != path_record["magnetic_sha256"]
    ):
        raise ValueError("Different magnetic observation or trajectory.")
    if any(
        r["provenance"][str(geometry_path)] != provenance[str(geometry_path)]
        for r in (mr, path_record)
    ):
        raise ValueError("The field or paths used a different physical geometry.")
    arrays = magnetic_path.with_suffix(".npz")
    with arrays.open("rb") as stream:
        provenance[str(arrays)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if provenance[str(arrays)] != mr["sha256"]:
        raise ValueError("Changed magnetic observation.")
    degree = mr["options"]["degree"]
    with np.load(arrays) as observed:
        np.testing.assert_array_equal(time, observed["times"])
        # Endpoint flux differences use states, never stored rates.
        traces = np.diff(observed["traces"][..., : len(time)], axis=-1)
        currents = dict(
            basis=SHBasis(degree, degree, legendre_method="scipy"),
            coefficients=np.diff(observed["coefficients"][..., : len(time)], axis=-1),
            current_field="free",
            source="independent-segments",
        )
    units = report["units"]
    flux_unit = units["magnetic_scale_T"] * units["reference_radius_m"] ** 2
    knots = observation_knots(report["options"])
    electric, magnetic, rows = {}, {}, []
    for item in path_record["ribbons"]:
        order, q = item["order"], item["flux_order"]
        path = (
            item["region"],
            item["leg"],
            tuple(item["apex_bounds"]),
            tuple(item["longitude_bounds"]),
        )
        if (path, order) not in electric:
            arcs, _, _, _ = ribbon_paths(geometry, *path, knots, order=order)
            circulation = np.zeros(len(time))
            for upper, table, dl in arcs:
                _, E, _ = boundary_fields(
                    native,
                    report["options"],
                    table,
                    upper=upper,
                    field=field,
                    drive_scale=np.r_[1.0, np.full(len(time) - 1, gamma)],
                )
                circulation += np.einsum("pc,pcf->f", dl, E[..., : len(time)])
            electric[path, order] = flux_unit * circulation
        if (path, q) not in magnetic:
            _, xyz, r, dl = ribbon_paths(geometry, *path, knots, order=q)
            delta_A = vector_potential(
                currents, traces, xyz, r, green_order=options["green_order"]
            )
            magnetic[path, q] = flux_unit * np.einsum("pc,kpcf->kf", dl, delta_A)
        voltage = electric[path, order]
        change = magnetic[path, q]
        integrated = np.diff(time) * voltage[1:]
        defect = change.sum(axis=0) + integrated
        rows.append(
            dict(
                **{
                    k: item[k]
                    for k in (
                        "order",
                        "flux_order",
                        "region",
                        "leg",
                        "direction",
                        "longitude",
                        "apex_bounds",
                        "longitude_bounds",
                    )
                },
                reference_voltage_V=float(voltage[0]),
                reference_voltage_reproduction_error_V=float(
                    voltage[0] - item["reference_defect_V"]
                ),
                mean_voltage_V=voltage[1:].tolist(),
                integrated_voltage_Wb=integrated.tolist(),
                poloidal_flux_change_Wb=change[0].tolist(),
                toroidal_flux_change_Wb=change[1].tolist(),
                faraday_defect_Wb=defect.tolist(),
                response_defect_Wb=(defect - np.diff(time) * voltage[0]).tolist(),
            )
        )
    if any(hashlib.sha256(p.read_bytes()).hexdigest() != provenance[str(p)] for p in sources):
        raise ValueError("An observation source changed during the calculation.")
    source = Path(__file__)
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        magnetic_sha256=mr["sha256"],
        times_s=time.tolist(),
        endpoint_relative_error=(endpoint_error / scaled_state).tolist(),
        native_source_errors=source_errors,
        ribbons=rows,
        provenance=provenance,
        executed_source=source.read_text(),
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Saved interval flux and voltage checks", args.output, flush=True)


if __name__ == "__main__":
    main()
