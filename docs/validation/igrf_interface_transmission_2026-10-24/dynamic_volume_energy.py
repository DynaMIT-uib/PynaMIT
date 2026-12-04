"""Independent radial volume energy on a fixed direct-source history.

Sum potential and particular magnetic fields BEFORE pairing them in
the gap and lower ball. This checks the boundary-trace assembly by a
different integration identity, including every current/potential
cross term. The full toroidal and free-potential source forms remain
fixed and explicitly identified. A source-completed lower/current
form must be selected explicitly too: reusing that form checks its
assembly, not its integration accuracy. This check does not
independently certify boundary work.

Contract states and ODE rates before volume evaluation. Report the
energy, its time derivative and the norm of the magnetic rate: a small
energy change alone need not resolve db/dt. No time differencing,
refitting, symmetrized evolution or discarded mode enters.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.energy_checks import magnetic_volume_gram
from kompe import SHBasis
from magnetic_energy import load_potential_form
from scripts.tools.check_igrf_currents import INNER, OUTER


def complete_lower_current_energy(gram, harmonic_pairing, source_pairing, potentials, currents):
    """Replace -integral chi*Br_J dS in both directed energy pairings.

    potentials and currents map the observed fields to source-form
    coordinates. harmonic_pairing already pairs those observed fields.
    This includes current-tied scalar potentials and state/rate cross
    terms; it does not replace self energies or symmetrize the input.
    """
    delta = potentials.T @ source_pairing @ currents - harmonic_pairing
    return gram - delta - delta.T


def main():
    """Compare volume and trace identities on the identical fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--energy", type=Path)
    parser.add_argument(
        "--lower-current-pairing",
        type=Path,
        help="Explicit full source form; required for a source-completed evolution energy.",
    )
    parser.add_argument("--order", type=int, default=80)
    parser.add_argument("--green-order", type=int, default=112)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Data (.npz) or report (.json) path; both are saved with this stem.",
    )
    args = parser.parse_args()
    if args.output.suffix not in (".npz", ".json"):
        parser.error("Choose a .npz data path or .json report path.")
    # Resolve both artifact paths before checks or computation.
    # A .json request must not become NumPy's implicit .json.npz file.
    args.output = args.output.with_suffix(".npz")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; preserve earlier volume checks.")
    started, provenance = perf_counter(), {}
    history = json.loads(args.history.with_suffix(".json").read_text())
    reference_path = Path(history["options"]["reference"])
    energy_path = args.energy or Path(history["options"]["energy"])
    reports = {args.history: history}
    reports[reference_path] = json.loads(reference_path.with_suffix(".json").read_text())
    reports[energy_path] = json.loads(energy_path.with_suffix(".json").read_text())
    energy_report = reports[energy_path]
    evolution_pairing = energy_report["options"].get("lower_current_pairing")
    if evolution_pairing is not None and args.lower_current_pairing is None:
        parser.error("Select --lower-current-pairing; truncated cross energy is not comparable.")
    if args.lower_current_pairing is not None:
        reports[args.lower_current_pairing] = json.loads(
            args.lower_current_pairing.with_suffix(".json").read_text()
        )
        if not reports[args.lower_current_pairing]["full_trial"]:
            parser.error("The lower/current form must cover the complete physical trial.")
    current_path = Path(energy_report["options"]["current_energy"])
    reports[current_path] = json.loads(current_path.with_suffix(".json").read_text())
    parent = reports[reference_path]
    geometry_path = Path(parent["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_hash != parent["provenance"][str(geometry_path)]:
        parser.error("Changed physical geometry.")
    for path, report in reports.items():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["sha256"]:
            parser.error(f"Changed input: {path}")
        if path != reference_path and (
            report["reference_sha256"] != parent["sha256"]
            or report["geometry_sha256"] != geometry_hash
        ):
            parser.error("All energy terms must use the history's physical trial.")
        provenance[str(path)] = digest
        provenance[str(path.with_suffix(".json"))] = hashlib.sha256(
            path.with_suffix(".json").read_bytes()
        ).hexdigest()
    with np.load(reference_path) as data:
        h = {k: data[k] for k in data.files if k not in ("D", "f")}
    with np.load(args.history) as data:
        states, rates, times = data["state"], data["rate"], data["times"]
    amplitudes = np.column_stack((states.T, rates.T))
    lower_count = int(h["trial_upper_interface_start"])
    first = lower_count + h["trial_upper_potential_coordinates"].shape[-1]
    with np.load(energy_path) as data:
        degree = int(data["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        chi, U = data["lower_jump"] @ amplitudes, data["upper_trace"] @ amplitudes
        upper_free = data["upper_trace"][:, lower_count:first] @ amplitudes[lower_count:first]
        assembled = amplitudes.T @ data["H"] @ amplitudes
        normal = data["current_normal"][0] @ amplitudes[first:]
    lower, _ = load_potential_form(
        Path(energy_report["options"]["lower_energy"]),
        h,
        parent["sha256"],
        geometry_hash,
        lower=True,
        reuse=True,
        provenance=provenance,
    )
    lower_fields = (
        lower["potential_amplitudes"].T @ amplitudes[:lower_count]
        + lower["current_amplitudes"].T @ amplitudes[first:]
    )
    complete_lower = lower_fields.T @ lower["gram"] @ lower_fields
    del lower
    upper, _ = load_potential_form(
        Path(energy_report["options"]["upper_free_energy"]),
        h,
        parent["sha256"],
        geometry_hash,
        lower=False,
        reuse=True,
        provenance=provenance,
    )
    complete_upper = (
        amplitudes[lower_count:first].T @ upper["gram"] @ amplitudes[lower_count:first]
    )
    with np.load(current_path) as data:
        gram = amplitudes[first:].T @ data["current_toroidal_energy"] @ amplitudes[first:]
        # Like the complete toroidal term, this disjoint band is shared
        # with assembly, not an independent test of its convergence.
        shared_current_tail = "current_with_image_tail" in data
        if shared_current_tail:
            gram += amplitudes[first:].T @ data["current_with_image_tail"] @ amplitudes[first:]
    covered = np.zeros(len(ell), dtype=bool)
    for name in reports[current_path]["options"]["sources"]:
        path = Path(name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != reports[current_path]["provenance"][name]:
            parser.error("Changed current moments.")
        provenance[name] = digest
        with np.load(path) as data:
            low, high = int(data["min_degree"]), int(data["degree"])
            selected = (ell >= low) & (ell <= high)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                parser.error("Current bands overlap.")
            full_basis = SHBasis(high, high, min_degree=low)
            coefficients = data["coefficients"] @ amplitudes[first:]
            coefficients = coefficients[:, :, np.asarray(full_basis.n) <= degree]
        currents = dict(
            basis=SHBasis(
                min(high, degree), min(high, degree), min_degree=low, legendre_method="scipy"
            ),
            coefficients=coefficients,
            source="independent-segments",
            current_field="free",
        )
        gram += magnetic_volume_gram(
            currents,
            chi[selected],
            U[selected],
            order=args.order,
            green_order=args.green_order,
            toroidal_gram=np.zeros_like(gram),
        )
        covered[selected] = True
        print(
            "Integrated mixed volume band",
            low,
            min(high, degree),
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    if not np.all(covered):
        parser.error("Current bands leave missing harmonics.")
    lower_metric = INNER * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    upper_metric = OUTER * 4 * np.pi * ell / (2 * ell + 1)
    gram += complete_lower - chi.T @ (lower_metric[:, None] * chi)
    gram += complete_upper - upper_free.T @ (upper_metric[:, None] * upper_free)
    shared_pairing = False
    if args.lower_current_pairing is not None:
        with np.load(args.lower_current_pairing) as data:
            gram = complete_lower_current_energy(
                gram,
                chi.T @ ((INNER**2 * 4 * np.pi / (2 * ell + 1))[:, None] * normal),
                data["pairing"],
                data["potential_amplitudes"].T @ amplitudes,
                data["current_amplitudes"].T @ amplitudes[first:],
            )
        if evolution_pairing is not None:
            shared_pairing = (
                provenance[str(args.lower_current_pairing)]
                == energy_report["provenance"][evolution_pairing]
            )
    nt = len(times)
    symmetric = (gram + gram.T) / 2
    squared_norm = np.diag(gram)
    reference_norm = np.diag(assembled)
    norm_difference = squared_norm - reference_norm
    # A zero reference norm has no relative error. Keep its absolute
    # difference visible; neither a floor nor a reported zero is valid.
    relative_change = [
        float(change / reference) if reference != 0 else None
        for change, reference in zip(norm_difference, reference_norm, strict=True)
    ]
    np.savez_compressed(args.output, volume_gram=gram, assembled_gram=assembled, times=times)
    for path in (
        geometry_path,
        Path(__file__),
        Path(__file__).with_name("magnetic_energy.py"),
        Path(magnetic_volume_gram.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=True,
        shared_lower_current_pairing=shared_pairing,
        shared_high_degree_current_energy=shared_current_tail,
        independently_refined_source_forms=False,
        history_sha256=history["sha256"],
        reference_sha256=parent["sha256"],
        times=times.tolist(),
        energy=(squared_norm[:nt] / 2).tolist(),
        energy_rate=np.diag(symmetric[:nt, nt:]).tolist(),
        magnetic_rate_squared_norm=squared_norm[nt:].tolist(),
        energy_difference=(norm_difference[:nt] / 2).tolist(),
        rate_squared_norm_difference=norm_difference[nt:].tolist(),
        relative_energy_change=relative_change[:nt],
        relative_rate_norm_change=relative_change[nt:],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Volume energy differences", result["relative_energy_change"], flush=True)


if __name__ == "__main__":
    main()
