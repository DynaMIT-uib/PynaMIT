"""Locate negative magnetic energy without changing the physical trial.

Export the significantly negative directions of the conditioned energy
as diagnostic fields in ORIGINAL coordinates. This selects probes, not
a smaller simulation space. Reconstruct potential and current fields,
sum them before squaring, and integrate in the gap and lower ball.
Keep the independently assembled self and cross energies separate.

The first volume observer uses the saved current-source moments. Its
radial quadrature and harmonic cutoff vary independently, but neither
certifies missing current harmonics or the source moments themselves.
The exported fields permit cheap source reintegration of precisely the
offending combinations. No eigenvalue floor, discarded simulation mode,
fitted correction or replacement trajectory enters this diagnostic.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from energy_conditioning import change_current_coordinates, current_source_factor
from experiments.igrf.energy_checks import magnetic_volume_gram
from kompe import SHBasis
from scipy.linalg import eigh, eigvalsh, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from steady_check import read_steady


def negative_directions(form, factor, first):
    """Return negative probes in original physical coordinates."""
    conditioned = change_current_coordinates(form, factor, first)
    scale = np.sqrt(np.diag(conditioned))
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ArithmeticError("Expected positive individual magnetic self energies.")
    metric = (conditioned + conditioned.T) / (2 * scale[:, None] * scale)
    largest = eigvalsh(metric, subset_by_index=(len(metric) - 1, len(metric) - 1))[0]
    threshold = len(metric) * np.finfo(metric.dtype).eps * largest
    values, vectors = eigh(metric, subset_by_value=(-np.inf, -threshold))
    fields = vectors / scale[:, None]
    fields[first : first + len(factor)] = solve_triangular(
        factor, fields[first : first + len(factor)]
    )
    residual = metric @ vectors - vectors * values
    return fields, dict(
        eigenvalues=values.tolist(),
        roundoff_threshold=float(threshold),
        eigensystem_absolute_residual=float(np.linalg.norm(residual)),
        raw_energy_pairing=(fields.T @ form @ fields).tolist(),
    )


def component_fields(current, chi, upper):
    """Observe total, potential-only and current-only fields."""
    return (
        dict(
            current,
            coefficients=np.concatenate(
                (
                    current["coefficients"],
                    np.zeros_like(current["coefficients"]),
                    current["coefficients"],
                ),
                axis=-1,
            ),
        ),
        np.concatenate((chi, chi, np.zeros_like(chi)), axis=-1),
        np.concatenate((upper, upper, np.zeros_like(upper)), axis=-1),
    )


def toroidal_gram(current, *, order):
    """Integrate Bdf=-r*jr/[l(l+1)] without poloidal Green kernels."""
    ell = np.asarray(current["basis"].n)
    metric = 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
    z, w = roots_legendre(order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    radius, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    gram = np.zeros((current["coefficients"].shape[-1],) * 2)
    for r, weight in zip(radius, weights, strict=True):
        jr = factored_current(dict(current, coefficients=current["coefficients"][:, 0]), r)
        gram += jr.T @ ((weight * r**4 * metric)[:, None] * jr)
    return gram


def main():
    """Export negative fields and check their separate energy terms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[32, 64, 96])
    parser.add_argument("--orders", type=int, nargs="+", default=[40, 80])
    parser.add_argument("--green-order", type=int, default=112)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fields_path = args.output.with_name(args.output.stem + "-fields.npz")
    if any(
        p.exists()
        for p in (
            args.output,
            args.output.with_suffix(".json"),
            fields_path,
            fields_path.with_suffix(".json"),
        )
    ):
        parser.error("Use fresh evidence paths; never overwrite saved probes or checks.")
    started, provenance = perf_counter(), {}

    def record(path, expected=None):
        report = json.loads(path.with_suffix(".json").read_text())
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["sha256"] or (expected is not None and digest != expected):
            raise ValueError(f"Changed input: {path}")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
        return report

    er = record(args.energy)
    reference = Path(er["options"]["reference"])
    h, _, parent = read_steady(reference)
    record(reference, er["reference_sha256"])
    if parent["provenance"][parent["geometry"]] != er["geometry_sha256"]:
        parser.error("Geometry and energy must describe the same magnetic trial.")
    base_path = Path(er["options"]["base_energy"])
    base_report = record(base_path, er["provenance"][str(base_path)])
    lower_path, upper_path, current_path, coupling_path = (
        Path(er["options"][key])
        for key in ("lower_energy", "upper_free_energy", "current_energy", "lower_current_pairing")
    )
    record(lower_path, base_report["provenance"][str(lower_path)])
    record(upper_path, base_report["provenance"][str(upper_path)])
    current_report = record(current_path, base_report["provenance"][str(current_path)])
    record(coupling_path, er["provenance"][str(coupling_path)])
    lc = int(h["trial_upper_interface_start"])
    first = lc + h["trial_upper_potential_coordinates"].shape[-1]
    with np.load(args.energy) as saved:
        H, degree = saved["H"], int(saved["energy_degree"])
    if max(args.degrees) > degree or min(args.degrees) < 1 or min(args.orders) < 2:
        parser.error("Choose available harmonic degrees and positive quadrature orders.")
    factor = current_source_factor(
        h["current_amplitudes"], int(h["current_degree"]), int(h["current_longitude_degree"])
    )
    fields, spectrum = negative_directions(H, factor, first)
    if not fields.shape[1]:
        parser.error("No significantly negative direction was found.")
    n = fields.shape[1]
    currents = fields[first:]
    np.savez_compressed(fields_path, state_amplitudes=fields, field_amplitudes=currents)
    field_report = dict(
        scope="Negative-energy diagnostic fields, not an evolved history or reduced trial.",
        reference_sha256=parent["sha256"],
        geometry_sha256=er["geometry_sha256"],
        energy_sha256=er["sha256"],
        spectrum=spectrum,
        provenance=provenance.copy(),
        sha256=hashlib.sha256(fields_path.read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    fields_path.with_suffix(".json").write_text(
        json.dumps(field_report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Exported negative fields",
        n,
        spectrum["eigenvalues"],
        "seconds",
        round(perf_counter() - started, 1),
        flush=True,
    )
    assembled = fields.T @ H @ fields
    del H, factor
    with np.load(args.energy) as saved:
        ell = np.asarray(SHBasis(degree, degree).n)
        chi, U = saved["lower_jump"] @ fields, saved["upper_trace"] @ fields
        upper_free = saved["upper_trace"][:, lc:first] @ fields[lc:first]
        normal = saved["current_normal"] @ currents
    with np.load(base_path) as saved:
        baseline = fields.T @ saved["H"] @ fields
    with np.load(lower_path) as saved:
        lower_fields = (
            saved["potential_amplitudes"].T @ fields[:lc]
            + saved["current_amplitudes"].T @ currents
        )
        lower = lower_fields.T @ saved["gram"] @ lower_fields
    with np.load(upper_path) as saved:
        upper = fields[lc:first].T @ saved["gram"] @ fields[lc:first]
    with np.load(coupling_path) as saved:
        np.testing.assert_array_equal(saved["potential_amplitudes"].T @ fields, lower_fields)
        direct_lower_cross = -(lower_fields.T @ saved["pairing"] @ currents)
    with np.load(current_path) as saved:
        current_energy = currents.T @ saved["current_energy"] @ currents
        toroidal = currents.T @ saved["current_toroidal_energy"] @ currents
    norm = 4 * np.pi / (2 * ell + 1)
    lower_metric, upper_metric = INNER * norm * ell * (ell + 1) / (2 * ell + 1), OUTER * norm * ell
    lower_harmonic = chi.T @ (lower_metric[:, None] * chi)
    upper_harmonic = upper_free.T @ (upper_metric[:, None] * upper_free)
    reflected = chi.T @ ((lower_metric * (INNER / OUTER) ** (2 * ell + 1))[:, None] * chi)
    regular = U - (INNER / OUTER) ** (ell[:, None] + 1) * chi
    regular_energy = regular.T @ (upper_metric[:, None] * regular)
    potential = lower - reflected + regular_energy + upper - upper_harmonic
    harmonic_lower_cross = -chi.T @ ((INNER**2 * norm)[:, None] * normal[0])
    upper_cross = U.T @ ((OUTER**2 * norm)[:, None] * normal[1])
    completed = (
        potential
        + current_energy
        + direct_lower_cross
        + direct_lower_cross.T
        + upper_cross
        + upper_cross.T
    )
    reassembled_base = (
        potential
        + current_energy
        + harmonic_lower_cross
        + harmonic_lower_cross.T
        + upper_cross
        + upper_cross.T
    )
    arrays = dict(
        fields=fields,
        assembled=assembled,
        baseline=baseline,
        reassembled=completed,
        potential_energy=potential,
        current_energy=current_energy,
        current_toroidal_energy=toroidal,
        lower_source_energy=lower,
        lower_harmonic_energy=lower_harmonic,
        upper_source_energy=upper,
        upper_harmonic_energy=upper_harmonic,
        reflected_energy=-reflected,
        regular_energy=regular_energy,
        harmonic_lower_cross=harmonic_lower_cross,
        direct_lower_cross=direct_lower_cross,
        upper_cross=upper_cross,
    )
    print(
        "Energy components",
        {
            k: np.diag(v).tolist()
            for k, v in arrays.items()
            if k.endswith("energy") or k in ("assembled", "baseline")
        },
        flush=True,
    )
    coefficients = None
    covered = np.zeros(len(ell), dtype=bool)
    for name in current_report["options"]["sources"]:
        path = Path(name)
        record(path, current_report["provenance"][name])
        with np.load(path) as data:
            low, high = int(data["min_degree"]), int(data["degree"])
            selected = (ell >= low) & (ell <= high)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                raise ValueError("Current source bands overlap.")
            values = data["coefficients"] @ currents
            values = values[:, :, np.asarray(SHBasis(high, high, min_degree=low).n) <= degree]
        if coefficients is None:
            coefficients = np.zeros((len(values), 3, len(ell), n))
        elif len(values) > len(coefficients):
            coefficients = np.pad(
                coefficients, ((0, len(values) - len(coefficients)), (0, 0), (0, 0), (0, 0))
            )
        coefficients[: len(values), :, selected] = values
        covered[selected] = True
    if not np.all(covered):
        raise ValueError("Current source bands leave missing harmonics.")
    # Save contracted sources once. Further checks need only these small
    # arrays, not another read or rebuild of the full current operator.
    arrays.update(current_coefficients=coefficients, degrees=ell, lower_jump=chi, upper_trace=U)
    rows = []
    for cutoff in args.degrees:
        selected = ell <= cutoff
        basis = SHBasis(cutoff, cutoff, legendre_method="scipy")
        current = dict(
            basis=basis,
            coefficients=coefficients[:, :, selected],
            source="independent-segments",
            current_field="free",
        )
        split_current, split_chi, split_U = component_fields(current, chi[selected], U[selected])
        for order in args.orders:
            volume = magnetic_volume_gram(
                split_current, split_chi, split_U, order=order, green_order=args.green_order
            )
            finite_toroidal = toroidal_gram(current, order=order)
            complete = (
                volume[:n, :n]
                + lower
                - chi[selected].T @ (lower_metric[selected, None] * chi[selected])
            )
            complete += upper - upper_free[selected].T @ (
                upper_metric[selected, None] * upper_free[selected]
            )
            complete += toroidal - finite_toroidal
            row = dict(
                degree=cutoff,
                order=order,
                finite_volume_energy=np.diag(volume)[:n].tolist(),
                potential_only=np.diag(volume)[n : 2 * n].tolist(),
                current_only=np.diag(volume)[2 * n :].tolist(),
                complete_self_forms_energy=np.diag(complete).tolist(),
                finite_toroidal_energy=np.diag(finite_toroidal).tolist(),
            )
            if cutoff == degree:
                source_completed = (
                    complete
                    + direct_lower_cross
                    + direct_lower_cross.T
                    - harmonic_lower_cross
                    - harmonic_lower_cross.T
                )
                row.update(
                    source_completed_energy=np.diag(source_completed).tolist(),
                    difference_from_assembled=np.diag(source_completed - assembled).tolist(),
                )
            rows.append(row)
            arrays[f"volume_l{cutoff}_q{order}"] = volume
            print(
                "Volume check",
                json.dumps(row),
                "seconds",
                round(perf_counter() - started, 1),
                flush=True,
            )
    np.savez_compressed(args.output, **arrays)
    provenance[str(Path(__file__))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        reference_sha256=parent["sha256"],
        geometry_sha256=er["geometry_sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        spectrum=spectrum,
        rows=rows,
        component_assembly_maximum_difference=float(np.max(abs(completed - assembled))),
        baseline_assembly_maximum_difference=float(np.max(abs(reassembled_base - baseline))),
        source_moments_independently_reintegrated=False,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
