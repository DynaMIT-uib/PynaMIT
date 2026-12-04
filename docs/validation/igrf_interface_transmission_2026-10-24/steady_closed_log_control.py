"""Isolate the closed logarithmic family in a steady-space control.

Retain all regular FACs, separating sheets, cap singular sources and
both free potentials. Set only the closed logarithmic amplitudes to
zero and re-solve the retained equations. This tests a subspace, not a
new boundary law. It does NOT establish that the logarithmic family
can be removed from the dynamic model or the general steady problem.

Motivation: for a common steady voltage and smooth loads, closed-tube
current continuity gives a locally elliptic scalar equation wherever
both ionospheric endpoints have nonzero B_r. If its boundary trace is
smooth, a nonzero distance**2*log(distance) voltage term cannot satisfy
that equation. Its second normal derivative is logarithmic, with a
strictly positive principal coefficient. This suggests testing whether
large closed-log amplitudes are a finite-space artifact. Smoothness of
the coupled junction trace remains a hypothesis, not an imposed fact.

The omitted equations remain explicitly reported. Inherited work is
not independently accurate, and this first screen is not acceptance.
Use independent physical-work and Faraday checks before interpreting
an improvement. No current or electric observation enters the solve.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lower_work_fields import digest
from steady_check import read_steady
from steady_spatial_check import coupled_steady_state


def regular_closed_state(h, D, f):
    """Keep regular FACs and sheets; omit the closed-log family."""
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    end = first + h["current_amplitudes"].shape[1]
    if len(f) != end + h["closed_log_amplitudes"].shape[1]:
        raise ValueError(
            "Expected potentials, regular currents, then closed logarithmic currents."
        )
    state = np.zeros_like(f)
    state[:end], retained = coupled_steady_state(D[:end, :end], f[:end])
    scale = np.sqrt(np.diag(D))
    omitted = np.linalg.norm((D[end:] @ state + f[end:]) / scale[end:])
    omitted /= np.linalg.norm(f / scale)
    return state, dict(
        retained_relative_residual=retained,
        omitted_relative_residual=float(omitted),
        retained_coordinates=end,
        omitted_coordinates=len(f) - end,
    )


def main():
    """Preserve the parent, all source coordinates and omitted tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose fresh outputs; preserve existing evidence.")
    h, _, parent = read_steady(args.steady)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(coupled_steady_state.__code__.co_filename),
    ]
    provenance = {str(p): digest(p) for p in paths}
    with np.load(args.steady) as saved:
        D, f = saved["D"], saved["f"]
    state, residual = regular_closed_state(h, D, f)
    print(residual, flush=True)
    for path, expected in provenance.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Changed steady-subspace input: {path}")
    np.savez_compressed(args.output, **dict(h, steady=state))
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        inherited_work=True,
        subspace_control=True,
        geometry=parent["geometry"],
        parent_steady=str(args.steady),
        parent_steady_sha256=parent["sha256"],
        residual=residual,
        sha256=digest(args.output),
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
