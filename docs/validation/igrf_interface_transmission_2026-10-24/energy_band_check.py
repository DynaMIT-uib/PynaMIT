"""Check a new harmonic band of the SAME mixed magnetic fields.

Free-potential source energies already include all harmonics. Keep
those forms fixed. Add only the new reflected, potential/current and
particular-current terms, including the compensating upper potential.
The two independently specified endpoint potentials are not replaced
by the particular current's boundary traces.

Amplitudes are contracted before source integration and projection.
The saved fields are diagnostic probes, not a new simulation space or
trajectory. A band increment is not a bound on the omitted tail.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import magnetic_energy
from kompe import SHBasis
from magnetic_energy import free_potential_harmonics
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import potential_source_moments
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from volume_sources import saved_current_coordinates


def current_energy_hash(report, name, provenance):
    """Verify inherited current energy through its completion steps."""
    while name not in report["provenance"]:
        parent = report["options"].get("base_energy")
        if parent is None:
            raise ValueError("The baseline does not identify the band's current preparation.")
        path = Path(parent)
        expected = report["provenance"][parent]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report = json.loads(path.with_suffix(".json").read_text())
        if digest != expected or report["sha256"] != digest:
            raise ValueError("Changed parent energy in the source-completion chain.")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    return report["provenance"][name]


def magnetic_energy_band(
    degrees,
    lower_jump,
    upper_free,
    upper_total,
    boundary,
    current_energy,
    *,
    lower_pairing_complete=False,
):
    """Retain all band terms except the already complete free energies.

    boundary has axes (inner/outer,r/cf,harmonic,diagnostic field).
    Its Bcf at R belongs to the particular field. Subtract R*Bcf to
    obtain the potential correction from the TOTAL upper scalar.
    Both cross directions and all mixed diagnostic fields are retained.
    The increment need not be positive: the infinite free-potential
    energies are already present in the baseline.
    A source-completed lower cross term already includes EVERY band.
    In that case exclude its increment too, retaining the new current
    self energy and all upper/reflected terms.
    """
    ell = np.asarray(degrees)
    upper = upper_total - OUTER * boundary[1, 1]
    increment = magnetic_energy(
        ell,
        lower_jump,
        upper,
        boundary[:, 0],
        current_energy,
        lower_free_space_gram=np.zeros_like(current_energy),
        current_amplitudes=np.eye(len(current_energy)),
    )
    if lower_pairing_complete:
        lower_cross = -lower_jump.T @ (
            (INNER**2 * 4 * np.pi / (2 * ell + 1))[:, None] * boundary[0, 0]
        )
        increment -= lower_cross + lower_cross.T
    metric = OUTER * 4 * np.pi * ell / (2 * ell + 1)
    return increment - upper_free.T @ (metric[:, None] * upper_free)


def main():
    """Project actual fields and combine their disjoint current band."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current-band", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument(
        "--lower-order", type=int, help="Rule per lower spline interval; defaults to --order."
    )
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; preserve preceding validation evidence.")
    started, reports, provenance = perf_counter(), {}, {}
    for path in (args.reference, args.fields, args.baseline, args.current_band):
        reports[path] = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reports[path]["sha256"]:
            parser.error(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    parent = reports[args.reference]
    geometry_path = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_hash != parent["provenance"][str(geometry_path)]:
        parser.error("Changed physical geometry.")
    for path in (args.fields, args.baseline, args.current_band):
        if reports[path]["reference_sha256"] != parent["sha256"]:
            parser.error("All fields and energies must describe the identical physical trial.")
    for path in (args.baseline, args.current_band):
        if reports[path]["geometry_sha256"] != geometry_hash:
            parser.error("Energy terms must share the physical geometry.")
    if reports[args.baseline]["options"]["upper_free_energy"] is None:
        parser.error("This increment requires a complete source-integrated upper free energy.")
    current_reference = reports[args.current_band]["options"]["reference_current_field"]
    # Cross-term completion records its immediate parent, rather than
    # repeating every ancestor's inputs. Verify that chain before
    # matching the particular-current preparation used by both forms.
    if (
        current_energy_hash(reports[args.baseline], current_reference, provenance)
        != reports[args.current_band]["provenance"][current_reference]
    ):
        parser.error("The baseline and new band must use the same earlier current energy.")
    h = dict(np.load(args.reference))
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    with np.load(args.fields) as saved:
        fields, amplitudes = saved["state_amplitudes"], saved["field_amplitudes"]
    np.testing.assert_array_equal(fields[first:], amplitudes)
    with np.load(args.baseline) as saved:
        baseline = fields.T @ saved["H"] @ fields
        old_degree = int(saved["energy_degree"])
    regular, logarithmic = saved_current_coordinates(h)
    with np.load(args.current_band) as saved:
        if saved["bands"].shape != (1, 2):
            parser.error("Specify one disjoint new harmonic band.")
        lo, hi = map(int, saved["bands"][0])
        if lo != old_degree + 1:
            parser.error("The new band must follow the baseline without gaps or overlaps.")
        np.testing.assert_array_equal(saved["field_amplitudes"], amplitudes)
        np.testing.assert_array_equal(saved["current_coordinates"], regular @ amplitudes)
        np.testing.assert_array_equal(saved["closed_log_coordinates"], logarithmic @ amplitudes)
        boundary, current_energy = saved["band_0_boundary"], saved["current_poloidal_energy"]
    geometry = load_tube_geometry(geometry_path)
    basis = SHBasis(hi, hi, min_degree=lo, legendre_method="scipy")
    ell = np.asarray(basis.n)
    options = dict(order=args.order, longitudes=args.longitudes)
    chi = free_potential_harmonics(
        trial,
        geometry,
        basis,
        lower=True,
        amplitudes=fields[:lc],
        order=args.order if args.lower_order is None else args.lower_order,
        longitudes=args.longitudes,
    )
    print("Free lower traces ready", round(perf_counter() - started, 1), flush=True)
    points, _, charges = lifting_sources(
        h,
        geometry,
        igrf_snapshot(),
        amplitudes,
        order=args.source_order,
        longitudes=args.longitudes,
    )
    points, charges = points.reshape(-1, 3), charges.reshape(-1, fields.shape[1])
    moments = np.zeros_like(chi)
    for start in range(0, len(points), 256):
        Y = spherical_arrays(points[start : start + 256], basis, include_gradient=False)[2]
        moments += Y.T @ charges[start : start + 256]
    factor = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    chi += factor[:, None] * moments
    upper_free = free_potential_harmonics(
        trial, geometry, basis, lower=False, amplitudes=fields[lc:first], **options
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
    upper_total = upper_free + 2 * factor[:, None] * (
        upper_sources
        @ (
            (Q[-2 * interface_width : -interface_width] - Q[-interface_width:])
            @ amplitudes[: Q.shape[1]]
        )
    )
    lower_pairing_complete = (
        reports[args.baseline]["options"].get("lower_current_pairing") is not None
    )
    increment = magnetic_energy_band(
        ell,
        chi,
        upper_free,
        upper_total,
        boundary,
        current_energy,
        lower_pairing_complete=lower_pairing_complete,
    )
    refined = baseline + increment
    np.savez_compressed(
        args.output,
        baseline_energy=baseline,
        increment=increment,
        refined_energy=refined,
        current_energy_increment=current_energy,
        lower_jump=chi,
        upper_free=upper_free,
        upper_total=upper_total,
        current_boundary=boundary,
        degrees=ell,
        state_amplitudes=fields,
        field_amplitudes=amplitudes,
    )
    paths = [
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("magnetic_energy.py"),
        Path(__file__).with_name("potential_source_energy.py"),
        Path(__file__).with_name("volume_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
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
        reference_sha256=parent["sha256"],
        geometry_sha256=geometry_hash,
        band=[lo, hi],
        lower_pairing_already_complete=lower_pairing_complete,
        baseline_energy=baseline.tolist(),
        increment=increment.tolist(),
        refined_energy=refined.tolist(),
        self_energy_change_relative_to_baseline=(np.diag(increment) / np.diag(baseline)).tolist(),
        current_self_energy_increment_relative_to_baseline=(
            np.diag(current_energy) / np.diag(baseline)
        ).tolist(),
        note="Fixed probe fields and complete free-potential source forms. No band is double-counted; signs are retained. This does not bound omitted harmonics or all trial directions.",
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=digest,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Mixed-energy band increment",
        result["self_energy_change_relative_to_baseline"],
        flush=True,
    )


if __name__ == "__main__":
    main()
