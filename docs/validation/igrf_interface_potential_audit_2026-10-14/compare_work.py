"""Compare work quadratures in an unchanged magnetic trial space."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Evaluate both work budgets on each identical saved trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed comparison.")
    coarse, fine = (dict(np.load(path)) for path in (args.coarse, args.fine))
    if "lower_interface_coordinates" in coarse:
        # Work-rule QR normalization changes coordinates, not fields.
        # Express the fine calculation in the coarse coordinates before
        # comparing matrices, trajectories, or work budgets.
        for key in (
            "lower_interface_order",
            "lower_interface_degree",
            "lower_interface_logarithmic",
            "lower_interface_shared_footprints",
            "lower_interface_start",
            "upper_interface_start",
        ):
            np.testing.assert_array_equal(coarse[key], fine[key])
        block = np.linalg.solve(
            fine["lower_interface_coordinates"], coarse["lower_interface_coordinates"]
        )
        for key in ("lower_interface_coefficients", "lower_interface_projection"):
            np.testing.assert_allclose(fine[key] @ block, coarse[key], atol=2e-12, rtol=2e-11)
        selected = slice(int(fine["lower_interface_start"]), int(fine["upper_interface_start"]))
        embedding = np.eye(len(fine["H"]))
        embedding[selected, selected] = block
        for key in ("H", "D"):
            fine[key] = embedding.T @ fine[key] @ embedding
        fine["f"] = embedding.T @ fine["f"]
        for key in ("state", "rate"):
            fine[key][:, selected] = np.linalg.solve(block, fine[key][:, selected].T).T
        np.testing.assert_allclose(coarse["H"], fine["H"], atol=2e-13, rtol=2e-10)
    else:
        np.testing.assert_array_equal(coarse["H"], fine["H"])
    for key in (
        "times",
        "reference_embedding",
        "evolution_coordinates",
        "coordinates",
        "upper_interface_coefficients",
    ):
        np.testing.assert_array_equal(coarse[key], fine[key])
    changes = {}
    for quantity in ("state", "rate"):
        difference = fine[quantity] - coarse[quantity]
        error = np.einsum("ti,ij,tj->t", difference, fine["H"], difference)
        reference = np.einsum("ti,ij,tj->t", fine[quantity], fine["H"], fine[quantity])
        # The initial rate is zero by construction; report its absolute
        # error, not a relative error divided by roundoff.
        keep = slice(1, None) if quantity == "rate" else slice(None)
        changes[quantity] = dict(
            squared_energy_norm_error=error.tolist(),
            squared_energy_norm_reference=reference.tolist(),
            relative_time_norm=float(np.sqrt(np.sum(error[keep]) / np.sum(reference[keep]))),
        )
    budgets = {}
    for name, history in (("coarse_trajectory", coarse), ("fine_trajectory", fine)):
        budgets[name] = {
            rule: energy_check(assembly, history["state"], history["rate"], history["times"])
            for rule, assembly in (("coarse_work", coarse), ("fine_work", fine))
        }
    paths = [
        Path(__file__),
        args.coarse,
        args.fine,
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                times=fine["times"].tolist(),
                energy_norm_changes=changes,
                same_trajectory_budgets=budgets,
                provenance={
                    str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
                },
            ),
            indent=2,
        )
        + "\n"
    )
    print(changes, flush=True)


if __name__ == "__main__":
    main()
