"""Combine matched potential/current energies on the unchanged trial.

The lower all-space form is integrated without a harmonic cutoff.
Harmonic traces supply the upper regular field, its reflection and
every potential/current cross term. The particular current energy
already includes the lower ball, gap, sheets and logarithmic FACs.
The upper potential subtracts the particular current's scalar trace:
the prescribed coordinate is the TOTAL upper tangential potential.
An independent upper-free-energy form can integrate the free/free
upper block without truncation. Its current and reflected cross terms
remain harmonic, explicitly separate convergence checks.

This assembles energy only. Harmonic and quadrature refinement, fresh
boundary work and independent trajectory checks remain required.
No eigenvalue repair, discarded mode or inherited trajectory is used.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from energy_block_convergence import quadratic_form_spectrum
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    potential_boundary_modes,
    upper_potential_parameters,
)
from experiments.igrf.spectral_energy import magnetic_energy
from experiments.igrf.surface_scalar import splines
from kompe import SHBasis
from magnetic_fields import read_fields
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import potential_source_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def align_potential_form(saved, previous, current, *, lower):
    """Reuse unchanged unit potentials after current refinement.

    Check this boundary's potential trial, base liftings and logarithmic
    sources exactly; the other boundary's free basis may change.
    Added polynomial FACs have zero tied scalar, not
    zero magnetic field. Only the current-axis indices change; every
    saved energy and source moment stays untouched. No state or
    current-energy matrix is transferred by this operation.
    """
    names = {
        k
        for k in previous.keys() | current.keys()
        if k.startswith("trial_lower_" if lower else "trial_upper_")
    }
    if lower:
        names.update(("trial_projection", "trial_upper_interface_start"))
    else:
        names.discard("trial_upper_interface_start")
    if any(
        k not in previous or k not in current or not np.array_equal(previous[k], current[k])
        for k in names
    ):
        raise ValueError("Potential reuse requires the identical scalar trial.")
    if not lower:
        np.testing.assert_array_equal(
            saved["upper_coordinates"], current["trial_upper_potential_coordinates"]
        )
        return dict(saved)
    for key in ("coordinates", "lifting", "closed_log_amplitudes", "closed_log_longitude_degree"):
        if not np.array_equal(previous[key], current[key]):
            raise ValueError(f"Changed tied-potential source: {key}")
    if bool(previous.get("closed_log_steady_lifting", False)) != bool(
        current.get("closed_log_steady_lifting", False)
    ):
        raise ValueError("Changed tied-potential source: closed_log_steady_lifting")
    base = previous["coordinates"].shape[1]
    old_count, new_count = (d["current_amplitudes"].shape[1] for d in (previous, current))
    logs = current["closed_log_amplitudes"].shape[1]
    old = saved["current_amplitudes"]
    if old.shape[0] != old_count + logs or np.any(old[base:old_count] != 0):
        raise ValueError("Only the explicit base/log tied-potential fields can be reused.")
    remapped = np.zeros((new_count + logs, old.shape[1]))
    remapped[:base], remapped[new_count:] = old[:base], old[old_count:]
    return dict(saved, current_amplitudes=remapped)


def load_potential_form(path, current, reference_hash, geometry_hash, *, lower, reuse, provenance):
    """Read a verified form; field-equivalent reuse requires opt-in."""
    report_path = path.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        raise ValueError(f"Changed potential form: {path}")
    if report["options"].get("fields") is not None:
        field_path = Path(report["options"]["fields"])
        previous, fields = read_fields(field_path, provenance)
        if (
            provenance[str(field_path)] != report["provenance"][str(field_path)]
            or fields["geometry_sha256"] != geometry_hash
        ):
            raise ValueError("Changed potential fields or geometry.")
        with np.load(path) as data:
            saved = dict(data)
        if lower and not report["options"]["all_potentials"]:
            raise ValueError("Full energy requires all unit potentials.")
        if fields["reference_sha256"] != reference_hash:
            if not reuse:
                raise ValueError(
                    "Different trial: explicitly request verified potential-form reuse."
                )
            saved = align_potential_form(saved, previous, current, lower=lower)
        provenance[str(path)] = digest
        provenance[str(report_path)] = hashlib.sha256(report_path.read_bytes()).hexdigest()
        return saved, report
    previous_path = Path(report["options"]["reference"])
    previous_report_path = previous_path.with_suffix(".json")
    previous_report = json.loads(previous_report_path.read_text())
    previous_hash = report["provenance"][str(previous_path)]
    if (
        previous_report["sha256"] != previous_hash
        or hashlib.sha256(previous_report_path.read_bytes()).hexdigest()
        != report["provenance"][str(previous_report_path)]
        or report["provenance"][previous_report["geometry"]] != geometry_hash
    ):
        raise ValueError("Potential forms must retain their recorded trial and geometry.")
    with np.load(path) as data:
        saved = dict(data)
    if lower and not report["options"]["all_potentials"]:
        raise ValueError("Full energy requires all unit potentials, not contracted old states.")
    if previous_hash != reference_hash:
        if not reuse:
            raise ValueError("Different trial: explicitly request verified potential-form reuse.")
        with previous_path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != previous_hash:
                raise ValueError("Changed original potential trial.")
        for name, expected in report["provenance"].items():
            source = Path(name)
            if (
                source.suffix == ".py"
                and hashlib.sha256(source.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"Potential-field implementation changed: {name}")
        with np.load(previous_path) as previous:
            saved = align_potential_form(saved, previous, current, lower=lower)
        provenance[str(previous_path)] = previous_hash
        provenance[str(previous_report_path)] = report["provenance"][str(previous_report_path)]
    provenance[str(path)] = digest
    provenance[str(report_path)] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    return saved, report


def embed_lower_energy(saved, degrees, *, lower_count, upper_count, current_count):
    """Embed the saved unit-field pairings, retaining every tied term.

    The full lower-energy driver saves all free unit coordinates and
    those currents with a possible tied scalar. Missing current columns
    have exactly zero tied potential, not zero magnetic field. Arbitrary
    contracted probes cannot stand in for a full energy preparation.
    """
    free, currents = saved["potential_amplitudes"], saved["current_amplitudes"]
    if free.shape[0] != lower_count or currents.shape[0] != current_count:
        raise ValueError("Lower energy uses different free/current coordinates.")
    maps = np.vstack((free, currents))
    indices = np.argmax(maps, axis=0)
    if (
        np.any(np.count_nonzero(maps, axis=0) != 1)
        or np.any(maps[indices, np.arange(len(indices))] != 1)
        or len(np.unique(indices)) != len(indices)
        or not np.array_equal(free[:, :lower_count], np.eye(lower_count))
        or np.any(free[:, lower_count:] != 0)
        or np.any(currents[:, :lower_count] != 0)
    ):
        raise ValueError("Full energy requires the saved independent unit-field preparation.")
    first = lower_count + upper_count
    state_indices = np.where(indices < lower_count, indices, indices + upper_count)
    size = first + current_count
    gram = np.zeros((size, size))
    gram[np.ix_(state_indices, state_indices)] = saved["gram"]
    norm = 4 * np.pi / (2 * degrees + 1)
    multiplier = degrees * (degrees + 1) * norm
    if any(
        saved[key].shape[0] != len(degrees) for key in ("source_moments", "tied_source_moments")
    ):
        raise ValueError(
            "Free and tied source moments must cover the same requested trace degree."
        )
    if "tied_moment_degrees" in saved and not np.array_equal(
        saved["tied_moment_degrees"], degrees
    ):
        raise ValueError("Tied source moments use a different harmonic ordering.")
    chi = np.zeros((len(degrees), size))
    chi[:, :lower_count] = saved["source_moments"] / multiplier[:, None]
    chi[:, state_indices[lower_count:]] = saved["tied_source_moments"] / multiplier[:, None]
    return gram, chi


def potential_trace_quadrature(trial, geometry, degree, *, lower, order, longitudes):
    """Resolve the native scalar pieces AND the harmonic test functions.

    A polar panel uniform in mu can be wide in angle. Splitting only
    at native knots aliases high-degree test harmonics even for a
    degree-one scalar. Subdivide those panels until the estimated
    angular phase change is at most `order` radians per panel.
    This sets an integration resolution, not additional field modes
    or an error certificate: refine order and longitude independently.
    """
    joined_upper = not lower and "upper_spline_intervals" in trial
    if lower:
        native_degree = int(
            trial[
                "lower_potential_harmonic_degree"
                if "lower_potential_harmonics" in trial
                else "lower_potential_degree"
            ]
        )
        edges = {
            region: np.union1d(
                np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1),
                trial.get(f"lower_{region}_knots", ()),
            )
            for region in ("closed", "cap")
        }
    elif joined_upper:
        native_degree = 0
        edges = dict(
            cap=np.unique(
                splines(int(trial["upper_spline_intervals"]), int(trial["upper_spline_degree"])).t
            )
        )
    else:
        native_degree = upper_potential_parameters(trial)[0]
        edges = dict(cap=np.array([0.0, 1.0]))
    for region, knots in edges.items():
        if joined_upper:
            angle = np.pi / 2 * knots
        elif region == "cap":
            angle = np.arcsin(knots)
        else:
            angle = np.arctan2(np.sqrt(INNER) * knots, np.sqrt(OUTER) * np.sqrt(1 - knots**2))
        pieces = np.ceil(np.diff(angle) * (degree + native_degree + 1) / order).astype(int)
        added = np.concatenate(
            [
                np.linspace(a, b, n + 1)[1:-1]
                for a, b, n in zip(angle[:-1], angle[1:], pieces, strict=True)
            ]
        )
        if joined_upper:
            added = 2 / np.pi * added
        elif region == "cap":
            added = np.sin(added)
        else:
            s = np.sin(added)
            added = np.sqrt(OUTER) * s / np.sqrt(INNER + (OUTER - INNER) * s**2)
        edges[region] = np.union1d(knots, added)
    return chart_quadrature(
        geometry,
        "inner" if lower else "upper",
        order=order,
        longitudes=longitudes,
        coordinate="angle" if joined_upper else "endpoint_mu",
        radial_breakpoints=edges,
    )


def free_potential_harmonics(trial, geometry, basis, *, lower, order, longitudes, amplitudes=None):
    """Project actual surface gradients without a constant-gauge term.

    The lower scalar and gradient are the same regional/SH trial used
    by the work integral. The upper scalar uses the same joined trace,
    or historical SH/interface trial. Optional amplitudes combine fields
    BEFORE evaluation and projection, preserving small differences
    between overlapping trial functions.
    """
    count = (
        int(trial["upper_interface_start"])
        if lower
        else trial["upper_potential_coordinates"].shape[-1]
    )
    coefficients = None
    if amplitudes is not None:
        count = amplitudes.shape[1]
        if lower:
            coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes)
    moments = np.zeros((basis.coefficient_count, count))
    radius = INNER if lower else OUTER
    rule = potential_trace_quadrature(
        trial, geometry, int(np.max(basis.n)), lower=lower, order=order, longitudes=longitudes
    )
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        if lower:
            _, gradient = lower_potential_traces(
                trial,
                geometry,
                table,
                trial["projection"],
                coefficients=coefficients,
                include_scalar=False,
            )
        else:
            gradient = potential_boundary_modes(
                trial, geometry, table, None, lower=False, amplitudes=amplitudes
            )
        G = spherical_arrays(table["points"], basis)[3] / radius
        moments += np.einsum("pck,pcj,p->kj", G, gradient, table["weights"], optimize=True)
    ell = np.asarray(basis.n)
    return moments / (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]


def main():
    """Read field maps, assemble every energy term, and report rank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--lower-energy", type=Path, required=True)
    parser.add_argument("--current-energy", type=Path, required=True)
    parser.add_argument(
        "--reuse-potential-forms",
        action="store_true",
        help="Reuse another trial's unit-potential integrals only after exact field/geometry checks; never reuse its current energy or trajectory.",
    )
    parser.add_argument(
        "--upper-free-energy",
        type=Path,
        help="Source-integrated upper free/free energy; current cross terms still use harmonic traces.",
    )
    parser.add_argument(
        "--lower-traces",
        type=Path,
        help="Reuse unchanged lower harmonics from a matching assembly; order/source-order then refine upper traces only.",
    )
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument(
        "--lower-order",
        type=int,
        help="Lower-trace Gauss order per integration panel; defaults to --order. Both traces split native knots and resolve harmonic test functions.",
    )
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output name; preserve earlier validation evidence.")
    started, provenance, reports = perf_counter(), {}, {}
    for path in (args.reference, args.current_energy):
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["sha256"]:
            parser.error(f"Changed energy input: {path}")
        reports[path] = report
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    parent, current_report = (reports[p] for p in (args.reference, args.current_energy))
    geometry_path = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    reference_hash = provenance[str(args.reference)]
    if (
        parent["provenance"][str(geometry_path)] != geometry_hash
        or current_report["geometry_sha256"] != geometry_hash
        or current_report["reference_sha256"] != reference_hash
    ):
        parser.error("All terms must describe the same complete physical trial and geometry.")
    h = dict(np.load(args.reference))
    lower, lower_report = load_potential_form(
        args.lower_energy,
        h,
        reference_hash,
        geometry_hash,
        lower=True,
        reuse=args.reuse_potential_forms,
        provenance=provenance,
    )
    potential_references = {str(args.lower_energy): lower_report["options"]["reference"]}
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc, uc = int(trial["upper_interface_start"]), trial["upper_potential_coordinates"].shape[-1]
    regular, logarithmic = h["current_amplitudes"].shape[1], h["closed_log_amplitudes"].shape[1]
    nc, first = regular + logarithmic, lc + uc
    source_degree = int(lower_report["options"]["degree"])
    if (
        not source_degree
        <= args.degree
        <= max(b[1] for b in np.load(args.current_energy)["bands"])
    ):
        parser.error("Trace degree must cover saved lower moments and fit prepared current bands.")
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    ell, count = np.asarray(basis.n), first + nc
    native = ell <= source_degree
    Hfree, native_chi = embed_lower_energy(
        lower, ell[native], lower_count=lc, upper_count=uc, current_count=nc
    )
    current_maps = lower["current_amplitudes"][:, lc:]
    del lower
    expected_tied = np.r_[np.arange(h["coordinates"].shape[1]), regular + np.arange(logarithmic)]
    if not np.array_equal(current_maps, np.eye(nc)[:, expected_tied]):
        parser.error("Saved tied scalars must cover every base and logarithmic current.")
    chi, U = np.zeros((len(ell), count)), np.zeros((len(ell), count))
    chi[native] = native_chi
    geometry = load_tube_geometry(geometry_path)
    if args.lower_traces is not None:
        reused = json.loads(args.lower_traces.with_suffix(".json").read_text())
        with args.lower_traces.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            digest != reused["sha256"]
            or reused["reference_sha256"] != reference_hash
            or reused["geometry_sha256"] != geometry_hash
            or reused["provenance"][str(args.lower_energy)] != provenance[str(args.lower_energy)]
        ):
            parser.error(
                "Reused lower traces must describe identical physical fields and geometry."
            )
        with np.load(args.lower_traces) as saved:
            if int(saved["energy_degree"]) < args.degree:
                parser.error("Reused lower harmonics do not cover the requested trace degree.")
            old = SHBasis(int(saved["energy_degree"]), int(saved["energy_degree"]))
            chi = saved["lower_jump"][np.asarray(old.n) <= args.degree]
        np.testing.assert_array_equal(chi[native], native_chi)
        provenance[str(args.lower_traces)] = digest
        provenance[str(args.lower_traces.with_suffix(".json"))] = hashlib.sha256(
            args.lower_traces.with_suffix(".json").read_bytes()
        ).hexdigest()
    elif args.degree > source_degree:
        higher = SHBasis(
            args.degree, args.degree, min_degree=source_degree + 1, legendre_method="scipy"
        )
        chi[~native, :lc] = free_potential_harmonics(
            trial,
            geometry,
            higher,
            lower=True,
            order=args.order if args.lower_order is None else args.lower_order,
            longitudes=args.longitudes,
        )
        points, _, charges = lifting_sources(
            h,
            geometry,
            igrf_snapshot(),
            current_maps,
            order=args.source_order,
            longitudes=args.longitudes,
        )
        points, charges = points.reshape(-1, 3), charges.reshape(-1, len(expected_tied))
        moments = np.zeros((higher.coefficient_count, len(expected_tied)))
        for start in range(0, len(points), 256):
            Y = spherical_arrays(points[start : start + 256], higher, include_gradient=False)[2]
            moments += Y.T @ charges[start : start + 256]
        degree = ell[~native]
        chi[np.ix_(~native, first + expected_tied)] = (
            moments / (4 * np.pi * degree * (degree + 1) / (2 * degree + 1))[:, None]
        )
    print("Lower scalar traces ready", args.degree, round(perf_counter() - started, 1), flush=True)
    U[:, lc:first] = free_potential_harmonics(
        trial, geometry, basis, lower=False, order=args.order, longitudes=args.longitudes
    )
    Q = h["coordinates"]
    interface_width = Q.shape[0] // 14
    _, upper_sources = potential_source_moments(
        igrf_snapshot(),
        geometry,
        basis,
        radial_degree=3,
        longitude_degree=(interface_width - 1) // 2,
        order=args.source_order,
        longitudes=args.longitudes,
    )
    factor = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    U[:, first : first + Q.shape[1]] = (
        2
        * factor[:, None]
        * (upper_sources @ (Q[-2 * interface_width : -interface_width] - Q[-interface_width:]))
    )
    print("Upper total-potential traces ready", round(perf_counter() - started, 1), flush=True)
    boundary, covered = np.zeros((2, 2, len(ell), nc)), np.zeros(len(ell), dtype=bool)
    with np.load(args.current_energy) as current:
        np.testing.assert_array_equal(
            current["current_coordinates"][:, :regular], h["current_amplitudes"]
        )
        np.testing.assert_array_equal(current["current_coordinates"][:, regular:], 0)
        np.testing.assert_array_equal(current["closed_log_coordinates"][:, :regular], 0)
        # The trial's raw layout also reserves cap and sheet rows;
        # volume preparation stores only the nonzero closed family.
        width = 2 * int(h["closed_log_longitude_degree"]) + 1
        np.testing.assert_array_equal(h["closed_log_amplitudes"][width:], 0)
        np.testing.assert_array_equal(
            current["closed_log_coordinates"][:, regular:], h["closed_log_amplitudes"][:width]
        )
        for i, (lo, hi) in enumerate(current["bands"]):
            selected = (ell >= lo) & (ell <= hi)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                parser.error("Current boundary bands overlap.")
            band = SHBasis(int(hi), int(hi), min_degree=int(lo))
            boundary[:, :, selected] = current[f"band_{i}_boundary"][
                :, :, np.asarray(band.n) <= args.degree
            ]
            covered[selected] = True
        if not np.all(covered):
            parser.error("Current boundary bands leave missing harmonics.")
        J = current["current_energy"]
    U[:, first:] -= OUTER * boundary[1, 1]
    H = magnetic_energy(ell, chi, U, boundary[:, 0], J, lower_free_space_gram=Hfree)
    del Hfree
    if args.upper_free_energy is not None:
        saved, upper_report = load_potential_form(
            args.upper_free_energy,
            h,
            reference_hash,
            geometry_hash,
            lower=False,
            reuse=args.reuse_potential_forms,
            provenance=provenance,
        )
        potential_references[str(args.upper_free_energy)] = upper_report["options"]["reference"]
        np.testing.assert_array_equal(
            saved["upper_coordinates"], trial["upper_potential_coordinates"]
        )
        upper_gram = saved["gram"]
        # Only the free/free regular-ball term is replaced. Keep every
        # potential/current and reflected cross term already assembled.
        free_upper = U[:, lc:first]
        metric = OUTER * 4 * np.pi * ell / (2 * ell + 1)
        H[lc:first, lc:first] += upper_gram - free_upper.T @ (metric[:, None] * free_upper)
    spectrum = quadratic_form_spectrum(H)
    diagonal = np.diag(H)
    scale = np.sqrt(diagonal[:, None] * diagonal)
    relative_reciprocity = np.linalg.norm(H - H.T) / np.linalg.norm(H)
    scaled_reciprocity = np.max(abs(H - H.T) / scale)
    print("Combined energy spectrum", spectrum, flush=True)
    np.savez_compressed(
        args.output,
        H=H,
        lower_jump=chi,
        upper_trace=U,
        current_normal=boundary[:, 0],
        energy_degree=args.degree,
    )
    paths = [
        geometry_path,
        Path(__file__),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path(__file__).with_name("energy_block_convergence.py"),
        Path(__file__).with_name("potential_source_energy.py"),
        *[
            Path("scripts/tools") / name
            for name in (
                "check_igrf_spectral_energy.py",
                "check_igrf_interface_potential.py",
                "check_igrf_source_solve.py",
                "check_igrf_tube_field.py",
                "check_igrf_mapping.py",
            )
        ],
    ]
    for path in paths:
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        coordinate_count=count,
        potential_form_references=potential_references,
        quadratic_form=spectrum,
        relative_reciprocity=float(relative_reciprocity),
        maximum_self_energy_scaled_reciprocity=float(scaled_reciprocity),
        reference_sha256=reference_hash,
        geometry_sha256=geometry_hash,
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=digest,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Saved complete-term energy", args.output, result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
