"""Re-solve one interface-adapted lower potential space.

Undo the regional/native overlap subtraction before removing the
independent native coordinates. This preserves the original regional
functions, including their logarithms, not their high-pass remnants.
All currents, tied liftings, upper potentials and cross terms remain.
The explicit embedding restricts the physical trial space, never an
eigenspace chosen by a numerical cutoff. No dynamics is accepted here.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.linalg import solve
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_loaded import energy_resolution


def main():
    """Test one regional space with unchanged physical integrals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a trial.")
    prior = json.loads(args.energy.with_suffix(".json").read_text())
    if hashlib.sha256(args.energy.read_bytes()).hexdigest() != prior["sha256"]:
        parser.error("Changed input assembly.")
    steady_path = Path(prior["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != prior["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady inputs.")
    steady = json.loads(steady_path.read_text())
    old = dict(np.load(args.energy))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    if not bool(h.get("lower_interface_hermite_traces", False)):
        parser.error("Use the exactly gauge-free regional trial.")
    basis = SHBasis(int(h["lower_potential_degree"]), int(h["lower_potential_degree"]))
    ell = np.asarray(basis.n)
    order = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    native, lower = len(ell), int(h["upper_interface_start"])
    regional = lower - native
    # Work in raw, explicitly defined scalar functions, not the old
    # coordinate normalization built after subtracting native modes.
    T = np.zeros((len(old["D"]), len(old["D"]) - native))
    T[native:lower, :regional] = solve(h["lower_interface_coordinates"], np.eye(regional))
    factor = -INNER * (2 * ell + 1) / (ell * (ell + 1))
    T[:native, :regional] = h["projection"][order] / factor[order, None]
    T[lower:, regional:] = np.eye(len(old["D"]) - lower)
    D, H, f = T.T @ old["D"] @ T, T.T @ old["H"] @ T, T.T @ old["f"]
    scale = np.sqrt(np.diag(D))
    scaled = D / scale[:, None] / scale[None, :]
    state = solve(scaled, -f / scale) / scale
    h.update(
        lower_potential_degree=np.array(0),
        upper_interface_start=np.array(regional),
        lower_interface_coordinates=np.eye(regional),
        projection=np.empty((0, regional)),
    )
    saved = dict(
        D=D,
        H=H,
        f=f,
        state=state,
        lower_jump=old["lower_jump"] @ T,
        upper_trace=old["upper_trace"] @ T,
        embedding=T,
        **{
            k: old[k]
            for k in (
                "coordinates",
                "lifting",
                "cap_coordinates",
                "current_normal",
                "current_energy",
                "energy_degree",
            )
        },
        **{"trial_" + k: v for k, v in h.items()},
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_validation=False,
        options=steady["options"],
        energy_assembly_resolution=energy_resolution(H),
        relative_algebraic_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        provenance={
            **steady["provenance"],
            **prior["provenance"],
            **{
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    args.energy,
                    args.energy.with_suffix(".json"),
                    steady_path,
                    Path(__file__),
                )
            },
        },
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Re-solved", len(D), "coordinates", report["energy_assembly_resolution"], flush=True)


if __name__ == "__main__":
    main()
