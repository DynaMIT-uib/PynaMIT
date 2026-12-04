"""Boundary sources and field evaluation on conforming IGRF geometry.

Only invertible free-potential coordinate maps are retained from the
reference trial. Current balance, transmission liftings and every Green
integral are recomputed. Lower sources supply values and gradients;
upper sources are evaluated directly at the eventual work nodes. No old
work, energy or trajectory is copied into this preparation.

boundary_values applies the physical load laws to those fields for
either a steady state or a batch of time-dependent amplitudes.
radial_current transports the same FAC coordinates to either sphere.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import (
    cap_current_coordinates,
    cap_current_modes,
    potential_boundary_modes,
)
from experiments.igrf.scalar_sources import lower_scalar_source
from experiments.igrf.spectral_energy import refined_current_coordinates
from scripts.tools.check_igrf_boundary_field import endpoint_coordinates
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_potential_gradient,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    current_coordinates,
    footprint_transmission_factor,
)
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    lower_current_potential,
    tube_sheet_geometry,
    upper_curl_free_current_array,
)
from scripts.tools.check_igrf_upper_space import grazing_potential_array


def current_trial(geometry, options):
    """Balanced FAC and sheets, with their physical liftings."""
    Q, balance = current_coordinates(geometry, radial_degree=3, longitude_degree=12)
    lifting = Q[-250:].copy()
    lifting[:200] = cap_residue_lifting(lifting[:200].reshape(2, 4, 25, -1)).reshape(200, -1)
    cap, cap_balance = cap_current_coordinates(
        geometry, options["cap_degree"], options["cap_longitude_degree"]
    )
    S, degree, m = refined_current_coordinates(
        Q,
        options["closed_degree"],
        options["closed_longitude_degree"],
        cap,
        options["cap_longitude_degree"],
    )
    return dict(
        coordinates=Q,
        lifting=lifting,
        cap_coordinates=cap,
        cap_degree=np.array(options["cap_degree"]),
        cap_longitude_degree=np.array(options["cap_longitude_degree"]),
        current_amplitudes=S,
        current_degree=np.array(degree),
        current_longitude_degree=np.array(m),
        balance=balance,
        cap_balance=cap_balance,
    )


def lower_scalar_fields(geometry, table, trial, *, field, order, amplitudes=None):
    """Green potentials and gradients of the declared FACs and sheets.

    -Delta_S psi = j_r, including the separating line sources.
    K = grad_S psi + n cross grad_S chi; chi is the weighted
    transmission potential, not another FAC or an independently fitted
    field. Evaluate both at the requested physical points. No scalar
    interpolation, endpoint extrapolation or derivative correction is
    used. Contract a state/rate batch before integrating when supplied.
    """
    current, lifting = trial["current_amplitudes"], trial["lifting"]
    if amplitudes is not None:
        current = current @ amplitudes
        lifting = lifting @ amplitudes[: trial["coordinates"].shape[1]]
    values, gradients = lower_current_potential(
        geometry,
        table,
        current,
        order=order,
        radial_degree=int(trial["current_degree"]),
        longitude_degree=int(trial["current_longitude_degree"]),
    )
    # The cubic carrier owns the singular residues and sheets. Its
    # Fourier width may grow independently of the bounded bulk FACs.
    width = trial["coordinates"].shape[0] // 14
    lifting_values, lifting_gradients = lower_current_potential(
        geometry,
        table,
        np.vstack((np.zeros((4 * width, lifting.shape[1])), lifting)),
        order=order,
        radial_degree=3,
        longitude_degree=(width - 1) // 2,
        source_weight=lambda x, xv: footprint_transmission_factor(field, x, xv),
    )
    return dict(
        current_values=values,
        current_gradients=gradients,
        lifting_values=lifting_values,
        lifting_gradients=lifting_gradients,
    )


def closed_log_scalar_fields(geometry, table, trial, *, field, order, amplitudes=None):
    """One transported log FAC and its steady transmission potential.

    psi = G(j_r), chi = G(kappa*j_r), kappa = -R_tx/R_tt.
    Consequently R_tx*psi_log + R_tt*chi_log = 0 at each footprint.
    The same alpha follows both closed legs; chi has no independent
    coefficients and its rotated gradient introduces no extra FAC.
    Smooth contributions of this lifting are completed by the regular
    free potentials. Weight SOURCES, not the evaluated gradient: the
    latter would not in general be a scalar gradient.

    This supplies the steady part of the interface balance. A dynamic
    representation must additionally retain the total magnetic log rate.
    """
    raw = trial["closed_log_amplitudes"]
    if amplitudes is not None:
        raw = raw @ amplitudes
    fields = {}
    for kind, weight in (
        ("current", None),
        ("lifting", lambda x, xv: footprint_transmission_factor(field, x, xv)),
    ):
        value, gradient = lower_current_potential(
            geometry,
            table,
            raw,
            order=order,
            radial_degree=0,
            longitude_degree=int(trial["closed_log_longitude_degree"]),
            closed_profile="logarithmic",
            source_weight=weight,
        )
        fields[kind + "_values"], fields[kind + "_gradients"] = value, gradient
    return fields


def upper_current_fields(geometry, table, trial, *, order, cap_longitude_degree, amplitudes=None):
    """Tangential B of all FACs and sheets at actual upper work nodes.

    Closed FAC columns have no upper endpoint load. The particular
    current's poloidal trace is cancelled by its boundary potential;
    the independent sheet lifting and bounded cap loads remain explicit.
    New preparations own both cap degrees. Older artifacts require
    the explicit longitude degree from their recorded physical options;
    the coordinate row count alone cannot identify that Fourier family.
    Optional amplitudes (current coordinate, field) evaluate only those
    fields, without forming a full map or its closed-current zero block.
    Adaptive sheet quadrature still uses the raw unit-source columns,
    so its absolute error criterion is not weakened by tiny amplitudes.
    """
    if "cap_degree" in trial or "cap_longitude_degree" in trial:
        if "cap_degree" not in trial or "cap_longitude_degree" not in trial:
            raise ValueError("Saved cap coordinates require both radial and longitude degrees.")
        degree, m = int(trial["cap_degree"]), int(trial["cap_longitude_degree"])
        if cap_longitude_degree != m:
            raise ValueError(
                "Requested cap longitude degree differs from the saved current trial."
            )
        if len(trial["cap_coordinates"]) != (degree + 1) * (2 * m + 1):
            raise ValueError(
                "Saved cap coordinate rows do not match their radial/Fourier degrees."
            )
    width = trial["coordinates"].shape[0] // 14
    interface_m = (width - 1) // 2
    raw = upper_curl_free_current_array(
        geometry, table, order=order, radial_degree=3, longitude_degree=interface_m
    )
    potential, _ = grazing_potential_array(
        tube_sheet_geometry(geometry["cap"]),
        table["points"],
        longitude_degree=interface_m,
        probe_longitudes=np.unique(table["labels"][:, 1]),
    )
    base = trial["coordinates"].shape[1]
    count = trial["current_amplitudes"].shape[1]
    cap_count = 2 * trial["cap_coordinates"].shape[1]
    coordinates = trial["coordinates"]
    if amplitudes is not None:
        coordinates = coordinates @ amplitudes[:base]
    field = (
        upper_boundary_source_field(dict(table, curl_free_current=raw, upper_potential=potential))
        @ coordinates
    )
    cap = cap_current_modes(
        geometry,
        table,
        trial["cap_coordinates"],
        source_order=order,
        longitude_degree=cap_longitude_degree,
        lower=False,
        amplitudes=None if amplitudes is None else amplitudes[count - cap_count :],
    )
    if amplitudes is not None:
        return field + cap
    closed_count = count - field.shape[-1] - cap.shape[-1]
    return np.concatenate((field, np.zeros((*field.shape[:2], closed_count)), cap), axis=-1)


def boundary_values(
    h,
    geometry,
    field,
    table,
    *,
    lower,
    source_order,
    cap_m,
    direct_lower=False,
    lower_sources=None,
    amplitudes=None,
    drive_scale=1,
):
    """Evaluate the same physical boundary fields at independent points.

    Direct-source states always evaluate their physical Green field.
    For older interpolated states the optional direct lower integral
    tests the scalar representation; it changes evaluation only, never
    the solved state.
    Upper sources are always integrated directly, as in the new solve.
    Repeated probes of a fixed state can pass its contracted lower
    scalar sources explicitly; these are not cached inside the state.
    Optional amplitudes have axes (state coordinate, field). Integrate
    the Green kernels once for the whole batch; the returned fields
    retain this final axis and components precede it. Without a batch,
    retain the ordinary single-state output shapes. drive_scale sets
    the prescribed reference amplitude, independently of the state.
    """
    batched = amplitudes is not None
    values = np.asarray(amplitudes) if batched else h["steady"][:, None]
    if values.ndim != 2 or values.shape[0] != len(h["steady"]):
        raise ValueError("Boundary amplitudes must have axes (state coordinate, field).")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    direct_lower = direct_lower or str(h.get("lower_source_representation", "")) == "direct-green"
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    current_count = h["current_amplitudes"].shape[1]
    current = values[first : first + current_count]
    base = h["coordinates"].shape[1]
    interface_width = h["coordinates"].shape[0] // 14
    if lower:
        gradients = []
        sources = [("current", current), ("lifting", current[:base])]
        if "lower_current_potential_indices" in h:
            # Reuse CF source scalars as independent DF potentials.
            # These amplitudes add no FAC or sheet-current residue.
            potential = np.zeros_like(current)
            potential[h["lower_current_potential_indices"]] = values[first + current_count :]
            sources.append(("current", potential))
        for index, (kind, amplitudes) in enumerate(sources):
            if direct_lower:
                raw = (
                    h["current_amplitudes"] @ amplitudes
                    if kind == "current"
                    else np.vstack(
                        (
                            np.zeros((4 * interface_width, values.shape[1])),
                            h["lifting"] @ amplitudes,
                        )
                    )
                )
                _, gradient = lower_current_potential(
                    geometry,
                    table,
                    raw,
                    order=source_order,
                    radial_degree=int(h["current_degree"]) if kind == "current" else 3,
                    longitude_degree=int(h["current_longitude_degree"])
                    if kind == "current"
                    else (interface_width - 1) // 2,
                    source_weight=(lambda x, xv: footprint_transmission_factor(field, x, xv))
                    if kind == "lifting"
                    else None,
                )
            else:
                scalar, grid, interpolation = (
                    lower_scalar_source(h, {}, kind=kind, amplitudes=amplitudes)
                    if lower_sources is None or index == 2
                    else lower_sources[kind]
                )
                gradient = interpolate_lower_potential_gradient(
                    scalar, grid, table, table["surface_jacobian"], **interpolation
                )
            gradients.append(gradient)
        if "closed_log_amplitudes" in h:
            # This separate source family carries the same alpha along
            # both closed legs. Its logarithmic scalar is not replaced
            # by the polynomial-current interpolant or an extra sheet.
            amplitudes = values[first + current_count :]
            if h.get("closed_log_steady_lifting", False):
                if not direct_lower:
                    raise ValueError("Paired logarithmic sources require direct Green evaluation.")
                logarithmic = closed_log_scalar_fields(
                    geometry, table, h, field=field, order=source_order, amplitudes=amplitudes
                )
                gradient = logarithmic["current_gradients"]
                gradients[1] += logarithmic["lifting_gradients"]
            elif direct_lower:
                _, gradient = lower_current_potential(
                    geometry,
                    table,
                    h["closed_log_amplitudes"] @ amplitudes,
                    order=source_order,
                    radial_degree=0,
                    longitude_degree=int(h["closed_log_longitude_degree"]),
                    closed_profile="logarithmic",
                )
            else:
                from closed_log_sources import evaluate_closed_log_sources

                _, gradient = evaluate_closed_log_sources(
                    h, geometry, table, amplitudes=amplitudes
                )
            gradients[0] += gradient
        tied = np.cross(table["points"][..., None] / INNER, gradients[1], axis=1)
        components = [gradients[0], tied]
        if "lower_current_potential_indices" in h:
            components.append(np.cross(table["points"][..., None] / INNER, gradients[2], axis=1))
        free = values[:lc]
    else:
        components = [
            upper_current_fields(
                geometry,
                table,
                h,
                order=source_order,
                cap_longitude_degree=cap_m,
                amplitudes=current,
            )
        ]
        free = values[lc:first]
    components.append(
        potential_boundary_modes(
            trial, geometry, table, trial["projection"], lower=lower, amplitudes=free
        )
    )
    fields = np.concatenate(components, axis=-1)
    load, electric, drive = boundary_electric(
        field, table["points"], fields, sheet_current=fields if lower else None
    )
    load = load.reshape(*load.shape[:2], len(components), values.shape[1])
    electric = electric.reshape(*electric.shape[:2], len(components), values.shape[1])
    drive = np.broadcast_to(drive[..., None] * drive_scale, (*drive.shape, values.shape[1]))
    result = (
        load.sum(axis=-2),
        electric.sum(axis=-2) + drive,
        np.concatenate((electric, drive[..., None, :]), axis=-2),
    )
    return result if batched else tuple(value[..., 0] for value in result)


def radial_current(h, field, table):
    """Transport retained FACs: j_r=alpha B_r on either sphere."""
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    count = h["current_amplitudes"].shape[1]
    raw = h["current_amplitudes"] @ h["steady"][first : first + count]
    p, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    width = (p + 1) * (2 * m + 1)
    result = np.empty(len(table["points"]))
    for region in ("closed", "cap"):
        for leg in (0, 1):
            selected = (table["region"] == int(region == "cap")) & (table["leg"] == leg)
            labels, points = table["labels"][selected], table["points"][selected]
            if not len(points):
                continue
            u = endpoint_coordinates(region, labels[:, 0])[0]
            profile = source_profile(region, u, labels[:, 1], p, m, cap_profile="grazing")
            start = 0 if region == "closed" else width * (leg + 1)
            alpha = profile @ raw[start : start + width]
            if region == "closed" and "closed_log_amplitudes" in h:
                log_m = int(h["closed_log_longitude_degree"])
                log_raw = h["closed_log_amplitudes"] @ h["steady"][first + count :]
                log_profile = source_profile(region, u, labels[:, 1], 0, log_m)
                log_profile *= (2 * np.log(np.cos(labels[:, 0])))[:, None]
                alpha += log_profile @ log_raw[: 2 * log_m + 1]
            result[selected] = alpha * np.einsum(
                "pc,pc->p", field(points)[0], points / np.linalg.norm(points, axis=1)[:, None]
            )
    return result


def main():
    """Prepare and checkpoint one boundary's complete source maps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), required=True)
    parser.add_argument("--grid-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--longitude-indices", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite completed sources.")
    if args.grid_order < 12 or args.longitudes < 2 or args.source_order < 2:
        parser.error("Use a scalar grid of order >=12 and positive integration rules.")
    reference = json.loads(args.reference.with_suffix(".json").read_text())
    with args.reference.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference["sha256"]:
            parser.error("Changed reference trial.")
    steady_path = Path(reference["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != reference["provenance"][str(steady_path)]
    ):
        parser.error("Changed reference trial specification.")
    options = json.loads(steady_path.read_text())["options"]
    geometry = load_tube_geometry(args.geometry)
    trial = current_trial(geometry, options)
    with np.load(args.reference) as saved:
        # The reference provides a basis, not precomputed mathematics
        # on another geometry. These full-rank coordinate maps preserve
        # the trial span; their numerical conditioning is checked later.
        trial.update({k: saved[k] for k in saved.files if k.startswith("trial_")})
    lower = args.boundary == "lower"
    table = chart_quadrature(
        geometry,
        "inner" if lower else "upper",
        order=args.grid_order,
        longitudes=args.longitudes,
        coordinate="dipole_mu" if lower else "endpoint_mu",
    )
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        steady_path,
        args.geometry,
        Path(__file__),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/spectral_energy.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    configuration = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("longitude_indices", "output")
    }
    manifest = dict(options=configuration, physical_options=options, provenance=provenance)
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("Checkpoint inputs changed; choose a fresh output path.")
    elif any(directory.iterdir()):
        parser.error("Checkpoint files exist without a manifest.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    np.savez_compressed(directory / "trial.npz", **trial)
    longitudes, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    indices = range(len(longitudes)) if args.longitude_indices is None else args.longitude_indices
    if any(i < 0 or i >= len(longitudes) for i in indices):
        parser.error("Longitude index outside this rule.")
    field, started = igrf_snapshot(), perf_counter()
    for index in indices:
        checkpoint = directory / f"longitude-{index:03d}.npz"
        if checkpoint.exists():
            continue
        rows = membership == index
        samples = {k: v[rows] for k, v in table.items()}
        if lower:
            samples.update(
                lower_scalar_fields(geometry, samples, trial, field=field, order=args.source_order)
            )
        else:
            samples["current_field"] = upper_current_fields(
                geometry,
                samples,
                trial,
                order=args.source_order,
                cap_longitude_degree=options["cap_longitude_degree"],
            )
        pending = checkpoint.with_suffix(".pending.npz")
        np.savez_compressed(pending, **samples)
        pending.replace(checkpoint)
        print(
            "Prepared",
            args.boundary,
            index + 1,
            "/",
            len(longitudes),
            "seconds",
            round(perf_counter() - started, 2),
            flush=True,
        )
    if args.longitude_indices is not None:
        return
    arrays = dict(table, **trial)
    for index in range(len(longitudes)):
        rows = membership == index
        with np.load(directory / f"longitude-{index:03d}.npz") as data:
            for key in table:
                np.testing.assert_array_equal(table[key][rows], data[key])
            for key in data.files:
                if key in table:
                    continue
                if key not in arrays:
                    arrays[key] = np.empty((len(membership), *data[key].shape[1:]))
                arrays[key][rows] = data[key]
    np.savez_compressed(args.output, **arrays)
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                manifest,
                scope=__doc__,
                solved=False,
                full_model_accepted=False,
                sha256=digest,
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Completed", args.output, flush=True)


if __name__ == "__main__":
    main()
