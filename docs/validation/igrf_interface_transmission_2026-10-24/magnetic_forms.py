"""Direct magnetic energy and flux terms for the finite spherical gap.

Source-integrated terms enter once, alongside the finite-domain
potential terms. No previously assembled energy or truncated magnetic
observer is an input. Audit units use mu0=1; quadratic energy is H/2.
The harmonic upper/reflected terms still need convergence checks.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER


def lower_reflected_flux_pairing(degrees, test_scalar, lower_rate, upper_rate):
    """Integrate lower tests against the regular gap field's Br rate.

    lower_rate and upper_rate are the harmonic rates of the lower scalar
    jump chi and the upper potential trace U, including current-tied
    potentials. test_scalar has axes (harmonic,test); the result has
    axes (test,rate). The free lower field and particular current are
    separate contributions, not quantities subtracted from this result.
    """
    ell = np.asarray(degrees)
    attenuation = (INNER / OUTER) ** ell
    upper_from_lower = ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1)
    regular_rate = upper_rate - upper_from_lower[:, None] * lower_rate
    measure = INNER * 4 * np.pi * ell / (2 * ell + 1) * attenuation
    return test_scalar.T @ (measure[:, None] * regular_rate)


def magnetic_energy(
    degrees,
    lower_jump,
    upper_trace,
    current_normal,
    current_energy,
    *,
    lower_free_space_gram,
    upper_free_space_gram,
    lower_current_pairing,
    upper_start,
):
    """Assemble all physical terms, including tied-current cross terms.

    State order is (lower potentials, upper potentials, currents).
    lower_free_space_gram covers the entire state, including the
    current-tied lower scalar. lower_current_pairing is the integral
    chi*Br_J, with axes (state,current). upper_free_space_gram covers
    free upper potentials only; it is their regular-ball energy, not the
    complete finite-gap upper contribution.

    Upper free columns must have zero lower jump. The exact lower
    reflection and mixed upper terms are evaluated from the declared
    harmonic traces. No cross term is discarded or symmetry imposed.
    """
    size, current_count = lower_jump.shape[1], len(current_energy)
    current_start = size - current_count
    upper_count = len(upper_free_space_gram)
    if upper_start < 0 or upper_start + upper_count != current_start:
        raise ValueError("Upper potentials must immediately precede the currents.")
    if (
        np.shape(lower_free_space_gram) != (size, size)
        or np.shape(upper_free_space_gram) != (upper_count, upper_count)
        or np.shape(current_energy) != (current_count, current_count)
        or np.shape(lower_current_pairing) != (size, current_count)
        or np.shape(upper_trace) != np.shape(lower_jump)
        or np.shape(current_normal) != (2, len(degrees), current_count)
    ):
        raise ValueError("Magnetic forms must cover the same complete state and current axes.")
    upper = slice(upper_start, current_start)
    if np.any(lower_jump[:, upper] != 0) or np.any(lower_current_pairing[upper] != 0):
        raise ValueError("Free upper potentials must have exactly zero lower scalar jump.")
    if np.any(lower_free_space_gram[upper] != 0) or np.any(lower_free_space_gram[:, upper] != 0):
        raise ValueError("The lower all-space form cannot contain a free upper field.")

    ell = np.asarray(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    attenuation = (INNER / OUTER) ** (ell + 1)
    reflected = INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    reflected *= (INNER / OUTER) ** (2 * ell + 1)
    H = np.array(lower_free_space_gram, copy=True)
    H -= lower_jump.T @ (reflected[:, None] * lower_jump)

    # Hpot = H_infinity(chi) - H_reflection(chi)
    #        + R*l*||U-(a/R)^(l+1)*chi||^2.
    # Integrate the free upper/upper block directly. Compute only the
    # remaining blocks from harmonics, rather than later replacing it.
    regular = upper_trace - attenuation[:, None] * lower_jump
    rest = np.r_[np.arange(upper_start), np.arange(current_start, size)]
    upper_indices = np.arange(upper_start, current_start)
    metric = OUTER * norm * ell
    H[np.ix_(rest, rest)] += regular[:, rest].T @ (metric[:, None] * regular[:, rest])
    H[np.ix_(upper_indices, rest)] += regular[:, upper].T @ (metric[:, None] * regular[:, rest])
    H[np.ix_(rest, upper_indices)] += regular[:, rest].T @ (metric[:, None] * regular[:, upper])
    H[upper, upper] = upper_free_space_gram

    # Both directed cross terms belong in integral |Bp+BJ|^2 dV,
    # including the diagonal when a lower potential is tied to J.
    cross = -lower_current_pairing + upper_trace.T @ (
        (OUTER**2 * norm)[:, None] * current_normal[1]
    )
    H[:, current_start:] += cross
    H[current_start:, :] += cross.T
    H[current_start:, current_start:] += current_energy
    return H


def main():
    """Compare direct assembly with saved terms, without a solve."""
    from dynamic_faraday_balance import faraday_balance

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balance", type=Path, required=True)
    parser.add_argument(
        "--energy", type=Path, help="Optional directly assembled energy to compare."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    balance = json.loads(args.balance.read_text())
    provenance = {}
    for name, expected in balance["provenance"].items():
        with Path(name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            parser.error(f"Changed saved comparison input: {name}")
        provenance[name] = digest
    electric = json.loads(Path(balance["options"]["electric_report"]).read_text())
    history = Path(electric["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    potential = json.loads(Path(balance["options"]["potential_report"]).read_text())
    if (
        potential["history_sha256"] != balance["history_sha256"]
        or hr["sha256"] != balance["history_sha256"]
    ):
        parser.error("All physical terms must describe the identical trajectory.")
    with np.load(history) as saved:
        states, rates = saved["state"], saved["rate"]
        np.testing.assert_array_equal(saved["times"], balance["times"])
    with np.load(hr["options"]["energy"]) as saved:
        degree = int(saved["energy_degree"])
        ell = np.asarray(SHBasis(degree, degree).n)
        chi, upper = saved["lower_jump"], saved["upper_trace"]
        reflected = lower_reflected_flux_pairing(
            ell, chi[:, balance["columns"]], chi @ rates.T, upper @ rates.T
        )
        previous_energy = saved["H"] if args.energy is not None else None
    free = -np.asarray(potential["direct_free_pairing"])
    current = np.asarray(balance["source_current_pairing"])
    flux = free + current + reflected
    terms = faraday_balance(
        np.asarray(balance["mass_pairing"]),
        np.asarray(balance["assembled_work"]),
        flux,
        np.asarray(balance["independent_work"]),
    )
    result = dict(
        scope="Direct physical-term assembly of the saved quadratures. This is a reassociation check, not independent quadrature or full-model validation.",
        full_model_accepted=False,
        history_sha256=balance["history_sha256"],
        columns=balance["columns"],
        times=balance["times"],
        free_potential_flux_pairing=free.tolist(),
        current_flux_pairing=current.tolist(),
        upper_reflected_flux_pairing=reflected.tolist(),
        reassociation_difference=(flux - np.asarray(balance["completed_flux_pairing"])).tolist(),
        **{key: value.tolist() for key, value in terms.items()},
    )
    if args.energy is not None:
        er = json.loads(args.energy.with_suffix(".json").read_text())
        with args.energy.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != er["sha256"] or any(
            er[key] != hr[key] for key in ("reference_sha256", "geometry_sha256")
        ):
            parser.error("Direct energy must use the same physical trial and geometry.")
        provenance[str(args.energy)] = digest
        with np.load(args.energy) as saved:
            delta = saved["H"] - previous_energy
            np.testing.assert_array_equal(saved["lower_jump"], chi)
            np.testing.assert_array_equal(saved["upper_trace"], upper)
        result["energy_reassociation"] = dict(
            relative_matrix_difference=float(
                np.linalg.norm(delta) / np.linalg.norm(previous_energy)
            ),
            maximum_absolute_matrix_difference=float(np.max(abs(delta))),
            state_pairing_difference=np.einsum(
                "ti,ij,tj->t", states, delta, states, optimize=True
            ).tolist(),
            rate_pairing_difference=np.einsum(
                "ti,ij,tj->t", rates, delta, rates, optimize=True
            ).tolist(),
            state_rate_pairing_difference=np.einsum(
                "ti,ij,tj->t", states, delta, rates, optimize=True
            ).tolist(),
        )
    for path in (args.balance, Path(__file__)):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    result.update(provenance=provenance, executed_source=Path(__file__).read_text())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved direct physical-term comparison", args.output, flush=True)


if __name__ == "__main__":
    main()
