"""Isolate lower-potential error in the steady endpoint mismatch.

FAC, transmission amplitudes and the upper endpoint law remain fixed.
This is a conditional control, not a coupled solution or acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_lower_space import steady_lower_potential
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays


def main():
    """Refine the lower potential without changing its FAC load."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument("--ribbons", type=Path, nargs="+", required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed control.")
    history, lower = dict(np.load(args.history)), dict(np.load(args.loads))
    state, count = history["state"][0], int(history["potential_count"])
    raw_current = history["coordinates"] @ state[count:]
    footprint = state[count - 18 : count]
    n = lower["points"] / np.linalg.norm(lower["points"], axis=-1)[:, None]
    fixed = lower["sheet_current"] @ raw_current + np.cross(
        n, lower["footprint_potential"][:, 4:7] @ footprint
    )
    field = igrf_snapshot()
    checks = []
    with backend_context("numpy"):
        for degree in args.degrees:
            basis = SHBasis(degree, degree, legendre_method="scipy")
            coefficients, _ = steady_lower_potential(
                field, lower["points"], lower["weights"], fixed, basis
            )
            for path in args.ribbons:
                ribbon = json.loads(path.read_text())
                original = next(
                    r for r in ribbon["histories"] if r["history"] == str(args.history)
                )
                maps = dict(np.load(path.with_suffix(".maps.npz")))
                endpoint = []
                for key in ("start", "end"):
                    x, jac = maps[key + "_points"], maps[key + "_jacobian"][0]
                    if key + "_sheet_current" not in maps:
                        endpoint.append((np.array(original["start_electric"])[:, 0], jac))
                        continue
                    _, n, _, gradient = spherical_arrays(x, basis)
                    K = maps[key + "_sheet_current"] @ raw_current + np.cross(
                        n, maps[key + "_footprint"][:, 4:7] @ footprint + gradient @ coefficients
                    )
                    _, E, _ = boundary_electric(field, x, K[..., None], sheet_current=K[..., None])
                    endpoint.append((E[0, :, 0], jac))
                (E0, j0), (E1, j1) = endpoint
                B0 = field(maps["end_points"])[0][0]
                delta = np.linalg.solve(
                    np.vstack((j1[:2], B0 / np.linalg.norm(B0))),
                    np.r_[j1[:2] @ E1 - j0[:2] @ E0, 0],
                )
                checks.append(
                    dict(
                        degree=degree,
                        ribbon=str(path),
                        electric_defect=delta.tolist(),
                        relative_defect=float(
                            np.linalg.norm(delta)
                            / max(np.linalg.norm(E1), np.linalg.norm(E1 - delta))
                        ),
                    )
                )
    paths = [
        Path(__file__),
        args.history,
        args.loads,
        *args.ribbons,
        *[p.with_suffix(".maps.npz") for p in args.ribbons],
        Path("scripts/tools/check_igrf_lower_space.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    report = dict(
        full_model_accepted=False,
        conditional_only=True,
        checks=checks,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
