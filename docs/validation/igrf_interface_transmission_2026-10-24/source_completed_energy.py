"""Assemble complete source-integrated energy from its physical terms.

Green's identity fixes the lower cross term as -integral chi*Br_J dS.
Include both directed contributions, including the diagonal and
current/current entries from current-tied scalar potentials. Every
unit scalar and current must be covered.

Read the saved harmonic field traces, lower/upper source Grams and
current self energy, not a previous H or its replacement history.
Their quadrature errors still require independent checks. No energy
floor, omitted mode, residual fitting or symmetrization is used.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from energy_block_convergence import quadratic_form_spectrum
from kompe import SHBasis
from magnetic_energy import embed_lower_energy
from magnetic_fields import TRACE_KEYS, read_fields, read_form
from magnetic_forms import magnetic_energy


def main():
    """Require matching full forms before constructing a new energy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--lower-energy", type=Path, required=True)
    parser.add_argument("--upper-free-energy", type=Path, required=True)
    parser.add_argument("--current-energy", type=Path, required=True)
    parser.add_argument("--coupling", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve existing energy evidence; use a fresh output.")
    started, provenance = perf_counter(), {}
    h, fields = read_fields(args.fields, provenance)
    coupled, coupling = read_form(args.coupling, fields, provenance)
    if not coupling["full_trial"]:
        parser.error("Full energy requires a full-trial coupling, not contracted diagnostics.")
    lc = int(h["trial_upper_interface_start"])
    first = lc + h["trial_upper_potential_coordinates"].shape[-1]
    lower, lower_report = read_form(args.lower_energy, fields, provenance)
    if not lower_report["options"]["all_potentials"]:
        parser.error("Full energy requires all unit potentials.")
    values = coupled["pairing"]
    P, J = coupled["potential_amplitudes"], coupled["current_amplitudes"]
    nc = J.shape[0]
    np.testing.assert_array_equal(J, np.eye(nc))
    expected = np.zeros_like(P)
    expected[:lc, :lc] = np.eye(lc)
    expected[first:, lc:] = lower["current_amplitudes"][:, lc:]
    np.testing.assert_array_equal(P, expected)
    indices = np.argmax(P, axis=0)
    if (
        np.any(np.count_nonzero(P, axis=0) != 1)
        or np.any(P[indices, np.arange(len(indices))] != 1)
        or len(np.unique(indices)) != len(indices)
    ):
        parser.error("The saved source form must contain every independent unit potential.")
    arrays = {key: h[key] for key in TRACE_KEYS}
    ell = np.asarray(SHBasis(int(arrays["energy_degree"]), int(arrays["energy_degree"])).n)
    if np.any(arrays["lower_jump"][:, np.setdiff1d(np.arange(len(P)), indices)] != 0):
        parser.error("Uncovered lower scalar coordinates; do not install partial energy.")
    source_degree = int(lower_report["options"]["degree"])
    lower_gram, _ = embed_lower_energy(
        lower, ell[ell <= source_degree], lower_count=lc, upper_count=first - lc, current_count=nc
    )
    del lower
    upper, _ = read_form(args.upper_free_energy, fields, provenance)
    np.testing.assert_array_equal(
        upper["upper_coordinates"], h["trial_upper_potential_coordinates"]
    )
    current, _ = read_form(args.current_energy, fields, provenance)
    current_gram = current["current_energy"]
    lower_cross = np.zeros((len(P), nc))
    lower_cross[indices] = values
    arrays["H"] = magnetic_energy(
        ell,
        arrays["lower_jump"],
        arrays["upper_trace"],
        arrays["current_normal"],
        current_gram,
        lower_free_space_gram=lower_gram,
        upper_free_space_gram=upper["gram"],
        lower_current_pairing=lower_cross,
        upper_start=lc,
    )
    del lower_gram, upper, current_gram, lower_cross
    np.savez_compressed(args.output, **arrays)
    spectrum = (
        quadratic_form_spectrum(arrays["H"])
        if np.all(np.diag(arrays["H"]) >= 0)
        else dict(
            negative_self_energy_count=int(np.count_nonzero(np.diag(arrays["H"]) < 0)),
            note="Negative self energy; no repair or normalization attempted.",
        )
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("magnetic_fields.py"),
        Path(__file__).with_name("energy_block_convergence.py"),
        Path(__file__).with_name("magnetic_forms.py"),
        Path(__file__).with_name("magnetic_energy.py"),
    ):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={
            **{key: str(value) for key, value in vars(args).items() if key != "coupling"},
            "lower_current_pairing": str(args.coupling),
        },
        reference_sha256=fields["reference_sha256"],
        geometry_sha256=fields["geometry_sha256"],
        coordinate_count=len(P),
        assembly="Direct lower/upper potential, current and cross-energy terms; previous H unused.",
        quadratic_form=spectrum,
        elapsed_seconds=perf_counter() - started,
        provenance=provenance,
        sha256=digest,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Saved candidate energy", args.output, spectrum, flush=True)


if __name__ == "__main__":
    main()
