"""Re-solve after changing only the cap potential's bounded lifting.

The physical FAC space, singular residues, lower/upper laws, magnetic
energy, work quadrature and free-potential space are unchanged. Every
raw Green field and cross term is reused. Only the embedding of the
particular cap potential changes. This tests a numerical lifting
choice, not a new current profile or magnetospheric boundary condition.
Independent checks on the saved trajectory are still required.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Retain the exact residue and remove unnecessary polar lifting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite an existing experiment.")
    h = dict(np.load(args.history))
    p, width = int(h["radial_degree"]), 2 * int(h["longitude_degree"]) + 1
    start = int(h["upper_interface_start"]) + h["upper_interface_coefficients"].shape[1]
    count = h["coordinates"].shape[1]
    T = h["evolution_coordinates"].copy()
    if T.shape[1] != start + count:
        parser.error("Use a history with independent lower traces replacing bounded cap modes.")
    cap = slice(start, start + 2 * (p + 1) * width)
    old = T[cap].reshape(2, p + 1, width, -1)
    lifting = cap_residue_lifting(old)
    residue_error = np.einsum("p,lpmk->lmk", (-1.0) ** np.arange(p + 1), lifting - old)
    np.testing.assert_allclose(residue_error, 0, atol=2e-15)
    T[cap] = lifting.reshape(-1, T.shape[1])
    Hr, Dr, fr = T.T @ h["H"] @ T, T.T @ h["D"] @ T, T.T @ h["f"]
    minimum_H = float(np.linalg.eigvalsh(Hr)[0])
    minimum_D = float(np.linalg.eigvalsh((Dr + Dr.T) / 2)[0])
    if minimum_H <= 0 or minimum_D <= 0:
        raise ArithmeticError("The unchanged physical energy/work form is not positive.")
    print("Evolving unchanged forms with new lifting", minimum_H, minimum_D, flush=True)
    evolution = np.linalg.solve(Hr, -np.column_stack((Dr, fr)))
    state, rate = trajectory(dict(H=Hr, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"])
    h.update(
        state=state @ T.T,
        rate=rate @ T.T,
        evolution_coordinates=T,
        cap_pole_vanishing_lifting=np.array(True),
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **h)
    paths = [
        Path(__file__),
        args.history,
        Path("scripts/tools/check_igrf_regular_cap.py"),
        Path("scripts/tools/check_igrf_loaded.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        minimum_energy_eigenvalue=minimum_H,
        minimum_symmetric_work_eigenvalue=minimum_D,
        maximum_residue_change=float(np.max(abs(residue_error))),
        energy=energy_check(h, h["state"], h["rate"], h["times"]),
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        history_sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
