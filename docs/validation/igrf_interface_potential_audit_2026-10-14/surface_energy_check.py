"""Check surface-Green energy using contracted physical currents.

Combine state/rate amplitudes BEFORE source integration, unlike the
matrix assembly. For continuous chi, K=n cross grad(chi).
The free-space magnetic Gram is integral(K_i dot A_j), with
A_j(x)=integral(K_j(y)/(4*pi*|x-y|)) dS_y (mu0=1). Integration by parts
of curl(A_i) dot curl(A_j) gives -integral(chi_i Br_j).
Thus only a weak 1/r kernel is needed, with no subtraction of nearly
equal scalar values. Discontinuous scalar jumps would additionally
require line currents and are outside this check's contract.
Include free and FAC-tied parts and all their cross terms. The remaining
finite-gap, upper and current terms keep their prepared representation.
This does not certify their omitted tails or the separate boundary
closure. No energy from an older trajectory is used.

With --split-harmonics, reintegrate only the singular remainder and
reuse the separately refined smooth harmonic moments. That mode checks
singular quadrature, not the smooth moments a second time.
"""

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import kompe
import numpy as np
from experiments.igrf.boundary_geometry import (
    lower_potential_coefficients,
    lower_potential_traces,
    lower_surface_jacobian,
)
from experiments.igrf.energy_checks import independent_energy_balances
from experiments.igrf.scalar_sources import lower_scalar_source
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import interpolate_lower_potential_gradient
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_source_solve import chart_quadrature
from surface_energy import surface_green_action


def lower_green_gram(
    h,
    geometry,
    source,
    amplitudes,
    *,
    order,
    longitudes,
    near_order,
    split_harmonics,
    checkpoint_dir=None,
    provenance=None,
):
    """Integrate complete lower scalar pairings of any field columns.

    Contract amplitudes before integration. Return the physical Gram
    and the unsymmetrized Green pairing separately, so reciprocity
    errors remain visible rather than being hidden by symmetrization.
    """
    if checkpoint_dir is not None:
        if provenance is None:
            raise ValueError("A resumable integral requires recorded input provenance.")
        paths = [
            *Path(__file__).parent.glob("*.py"),
            *Path("scripts/tools").glob("check_igrf_*.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/energy_checks.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        paths += sorted(Path(kompe.__file__).parent.rglob("*.py"))
        inputs = dict(
            provenance=provenance,
            code={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            dependencies=dict(numpy=np.__version__, scipy=version("scipy")),
            amplitudes=hashlib.sha256(np.ascontiguousarray(amplitudes).tobytes()).hexdigest(),
            shape=list(amplitudes.shape),
            order=order,
            longitudes=longitudes,
            near_order=near_order,
            split_harmonics=split_harmonics,
            kernel="surface-current-single-layer",
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest = checkpoint_dir / "inputs.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != inputs:
                raise ValueError("Checkpoint inputs/code differ; use a new directory.")
        elif any(checkpoint_dir.iterdir()):
            raise ValueError("Checkpoint directory has files but no input manifest.")
        else:
            manifest.write_text(json.dumps(inputs, indent=2) + "\n")
    trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + len(trial["upper_potential_coordinates"])
    coefficients = lower_potential_coefficients(trial, trial["projection"], amplitudes[:lc])
    smooth_gram = np.zeros((amplitudes.shape[1], amplitudes.shape[1]))
    if split_harmonics:
        native_degree = int(trial["lower_potential_degree"])
        native_ell = np.asarray(SHBasis(native_degree, native_degree).n)
        full_ell = np.asarray(SHBasis(int(h["energy_degree"]), int(h["energy_degree"])).n)
        polynomial = h["lower_jump"][full_ell <= native_degree] @ amplitudes
        coefficients = (coefficients[0] - polynomial, coefficients[1])
        multiplier = native_ell * (native_ell + 1) / (INNER * (2 * native_ell + 1))
        norm = INNER**2 * 4 * np.pi / (2 * native_ell + 1)
        active = np.r_[
            np.arange(len(native_ell), lc), first + np.arange(h["coordinates"].shape[1])
        ]
        moments = h["lower_remainder_moments"] @ amplitudes[active]
        cross = polynomial.T @ (multiplier[:, None] * moments)
        smooth_gram = polynomial.T @ ((norm * multiplier)[:, None] * polynomial)
        smooth_gram += cross + cross.T
    source_rule = {k: source[k] for k in ("points", "labels", "region", "leg")}
    lift_amplitudes = amplitudes[first : first + h["coordinates"].shape[1]]
    conforming = str(h.get("lower_lifting_interpolation", "")).startswith("conforming-")
    if not conforming and lift_amplitudes.size:
        raise ValueError("Current-energy integration requires a conforming scalar lifting.")
    if conforming:
        values, source_rule, interpolation = lower_scalar_source(
            h, source, amplitudes=lift_amplitudes
        )
        lifting = values
    else:
        lifting = None
        interpolation = {}
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(trial["lower_interface_intervals"]),
        radial_breakpoints=h.get("lower_source_breakpoints", ()),
    )

    def evaluate(table):
        jacobian = table.get("surface_jacobian")
        if jacobian is None:
            jacobian = lower_surface_jacobian(geometry, table)
            table = dict(table, surface_jacobian=jacobian)
        _, derivative = lower_potential_traces(
            trial,
            geometry,
            table,
            trial["projection"],
            coefficients=coefficients,
            include_scalar=False,
        )
        if conforming:
            derivative += interpolate_lower_potential_gradient(
                lifting, source_rule, table, jacobian, **interpolation
            )
        current = np.cross(
            table["points"][:, :, None] / INNER, derivative, axisa=1, axisb=1, axisc=1
        )
        return current.reshape(len(current), -1)

    values = np.empty((len(rule["points"]), 3 * amplitudes.shape[1]))
    for start in range(0, len(values), 256):
        part = slice(start, start + 256)
        values[part] = evaluate({k: v[part] for k, v in rule.items()})
    potential = surface_green_action(
        geometry,
        rule,
        values,
        None,
        evaluate,
        intervals=int(trial["lower_interface_intervals"]),
        order=near_order,
        radial_breakpoints=h.get("lower_source_breakpoints", ()),
        checkpoint_dir=checkpoint_dir,
        kind="single-layer",
    )
    current = values.reshape(len(values), 3, -1)
    potential = potential.reshape(current.shape)
    pairing = np.einsum("pci,pcj,p->ij", current, potential, rule["weights"], optimize=True)
    free_gram = smooth_gram + (pairing + pairing.T) / 2
    integrated_current = np.einsum("p,pci->ci", rule["weights"], current)
    return free_gram, pairing, integrated_current


def main():
    """Reintegrate complete lower energy on one trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--near-order", type=int, required=True)
    parser.add_argument("--split-harmonics", action="store_true")
    parser.add_argument("--boundary-checks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    if args.output.exists():
        parser.error("Refusing to overwrite a check.")
    report = json.loads(args.history.with_suffix(".json").read_text())
    digest = hashlib.sha256(args.history.read_bytes()).hexdigest()
    if report["sha256"] != digest:
        parser.error("Supply an unchanged trajectory.")
    representation = report.get("lower_energy_representation", "harmonic")
    if representation not in ("harmonic", "surface-green"):
        parser.error(f"Unsupported lower energy representation: {representation}")
    h = dict(np.load(args.history))
    if args.split_harmonics and "lower_remainder_moments" not in h:
        parser.error("Harmonic subtraction needs the separately integrated smooth moments.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    geometry_path, lower_path = Path(options["geometry"]), Path(options["lower"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != report["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady trial.")
    for path in (geometry_path, lower_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != steady["provenance"][str(path)]:
            parser.error(f"Changed physical input: {path}")
    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        geometry_path,
        lower_path,
        Path(__file__),
        Path(__file__).with_name("surface_energy.py"),
        Path(__file__).with_name("conforming_sources.py"),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_boundary_field.py"),
        Path("scripts/tools/check_igrf_interface_potential.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/energy_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    if args.boundary_checks:
        paths.append(args.boundary_checks)
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))
    with np.load(lower_path) as source:
        free_gram, pairing, integrated_current = lower_green_gram(
            h,
            geometry,
            source,
            amplitudes,
            order=args.order,
            longitudes=args.longitudes,
            near_order=args.near_order,
            split_harmonics=args.split_harmonics,
            checkpoint_dir=args.checkpoint_dir,
            provenance=provenance,
        )
    assembled = amplitudes.T @ h["H"] @ amplitudes
    basis = SHBasis(int(h["energy_degree"]), int(h["energy_degree"]), legendre_method="scipy")
    ell = np.asarray(basis.n)
    if representation == "surface-green":
        previous_lower = amplitudes.T @ h["lower_free_space_gram"] @ amplitudes
    else:
        # Historical band assemblies use this explicit finite harmonic
        # Gram. Subtract exactly that form, not a guessed tail or bound.
        chi = h["lower_jump"] @ amplitudes
        metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
        previous_lower = chi.T @ (metric[:, None] * chi)
    complete = assembled - previous_lower + free_gram
    nt = len(h["times"])
    energy = np.diag(complete)[:nt] / 2
    rate = np.diag(complete[:nt, nt:])
    # The physical Green operator is reciprocal. Keep both numerical
    # directions visible, normalized by the COMPLETE field norms, not
    # by a small remainder after harmonic subtraction.
    directed = complete + (pairing - pairing.T) / 2
    norm2 = np.diag(complete)
    if np.any(norm2 <= 0):
        raise ValueError("Nonpositive complete field norm; refine the independent integral.")
    state_rate_norm = np.sqrt(norm2[:nt] * norm2[nt:])
    # This rule resolves an energy integral, not every high-degree
    # normal-field moment. The latter follow from Green reciprocity
    # and are tested separately with adequately resolved SH quadrature.
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        history_sha256=digest,
        original_lower_energy_representation=representation,
        independent_lower_energy_kernel="surface-current-single-layer",
        smooth_cross_terms=(
            "Reused separately refined harmonic moments; this check isolates singular quadrature."
            if args.split_harmonics
            else "Reintegrated together with the complete scalar field."
        ),
        times=h["times"].tolist(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        energy=energy.tolist(),
        energy_rate=rate.tolist(),
        relative_energy_change=(np.diag(complete)[:nt] / np.diag(assembled)[:nt] - 1).tolist(),
        energy_rate_change=(rate - np.diag(assembled[:nt, nt:])).tolist(),
        state_rate_pairing=np.diag(directed[:nt, nt:]).tolist(),
        rate_state_pairing=np.diag(directed[nt:, :nt]).tolist(),
        state_times_rate_norm=state_rate_norm.tolist(),
        norm_scaled_reciprocity=(
            np.diag(pairing[:nt, nt:] - pairing[nt:, :nt].T) / state_rate_norm
        ).tolist(),
        norm_scaled_pairing_change=(
            (rate - np.diag(assembled[:nt, nt:])) / state_rate_norm
        ).tolist(),
        integrated_surface_current=integrated_current.tolist(),
        relative_reciprocity_defect=float(
            np.linalg.norm(pairing - pairing.T) / np.linalg.norm(pairing)
        ),
    )
    if args.boundary_checks:
        result["independent_balances"] = independent_energy_balances(
            digest,
            h["times"],
            [dict(order=args.order, degree=int(h["energy_degree"]), energy_rate=rate.tolist())],
            json.loads(args.boundary_checks.read_text()),
        )
    result["provenance"] = provenance
    result["elapsed_seconds"] = time.monotonic() - started
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved independent surface check", args.output, flush=True)


if __name__ == "__main__":
    main()
