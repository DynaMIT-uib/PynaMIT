"""Join boundary, current and independent energy checks by history hash.

Keep successful algebraic checks separate from failed spatial
convergence. Evaluate both energy cutoffs on each identical cutoff-48
trajectory, including every current--potential cross term.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_source_solve import energy_check


def main():
    """Join independent checks without declaring acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve-report", type=Path, nargs="+")
    parser.add_argument("--boundary-report", type=Path)
    parser.add_argument("--current-report", type=Path)
    parser.add_argument("--interface-report", type=Path)
    parser.add_argument("--history", type=Path, nargs="+")
    parser.add_argument(
        "--coarse-history",
        type=Path,
        nargs="+",
        help="Matching lower-energy-cutoff history for each requested history.",
    )
    parser.add_argument("--work-comparison", type=Path, nargs="+", default=[])
    parser.add_argument("--source-check", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--compare-lower-spaces",
        action="store_true",
        help="Compare adjacent nested lower spaces with identical upper coordinates and work rules.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed summary.")
    root = Path(__file__).resolve().parent.relative_to(Path.cwd())
    solve_paths = args.solve_report or [root / "mixed-final.json"]
    report_paths = [
        args.boundary_report or root / "mixed-final-boundaries.json",
        args.current_report or root / "mixed-final-currents.json",
        args.interface_report or root / "mixed-final-interface-p4.json",
    ]
    boundaries, currents, interface = [json.loads(p.read_text()) for p in report_paths]
    solved = [row for p in solve_paths for row in json.loads(p.read_text())["histories"]]
    paths = [
        Path(__file__),
        *solve_paths,
        *report_paths,
        *args.work_comparison,
        *args.source_check,
    ]
    rows = []
    history_paths = args.history or [root / f"mixed-final-p{p}-l48.npz" for p in (2, 4, 6)]
    if args.coarse_history is not None and len(args.coarse_history) != len(history_paths):
        parser.error("Supply one coarse history per fine history.")
    for index, history_path in enumerate(history_paths):
        history = dict(np.load(history_path))
        order = int(history["upper_interface_radial_degree"])
        coarse_path = (
            args.coarse_history[index]
            if args.coarse_history is not None
            else root / f"mixed-final-p{order}-l32.npz"
        )
        paths += [history_path, coarse_path]
        coarse = dict(np.load(coarse_path))
        for key in (
            "times",
            "reference_embedding",
            "evolution_coordinates",
            "upper_interface_coefficients",
            "upper_potential_coordinates",
            "coordinates",
        ):
            np.testing.assert_array_equal(history[key], coarse[key])
        digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
        entry = next(row for row in solved if row["history"] == str(history_path))
        assert digest == entry["sha256"]
        for report in (boundaries, currents):
            assert digest == report["provenance"][str(history_path)]
        if str(history_path) in interface["provenance"]:
            assert digest == interface["provenance"][str(history_path)]
        for comparison in args.work_comparison + args.source_check:
            proof = json.loads(comparison.read_text())["provenance"]
            if str(history_path) in proof:
                assert digest == proof[str(history_path)]
        checks = [row for row in boundaries["results"] if row["history"] == str(history_path)]
        contours = [row for row in currents["histories"] if row["history"] == str(history_path)]
        selected = [
            row for row in checks if row["continuation_degree"] == 64 and row["step"] < 3e-4
        ]
        fine_energy = energy_check(history, history["state"], history["rate"], history["times"])
        coarse_energy = energy_check(
            dict(history, H=coarse["H"]), history["state"], history["rate"], history["times"]
        )
        energy_change = float(
            np.max(abs(np.asarray(coarse_energy["energy"]) / fine_energy["energy"] - 1))
        )
        # The initial steady rate is zero, not a relative denominator.
        rate_change = float(
            np.max(
                abs(
                    np.asarray(coarse_energy["energy_rate"])[1:]
                    / np.asarray(fine_energy["energy_rate"])[1:]
                    - 1
                )
            )
        )
        rows.append(
            dict(
                history=str(history_path),
                sha256=digest,
                interface_order=order,
                lower_potential_degree=int(history.get("lower_potential_degree", 12)),
                lower_interface_order=int(history.get("lower_interface_order", -1)),
                lower_interface_logarithmic=bool(
                    history.get("lower_interface_logarithmic", False)
                ),
                lower_interface_shared_footprints=bool(
                    history.get("lower_interface_shared_footprints", False)
                ),
                lower_interface_coefficients=history.get(
                    "lower_interface_coefficients", np.empty((0, 0))
                ).shape[1],
                lower_replaces_bounded_cap=bool(history.get("lower_replaces_bounded_cap", False)),
                evolved_size=history["evolution_coordinates"].shape[1],
                potential_coefficients=history["upper_interface_coefficients"].shape[1],
                boundary_checks=len(checks),
                boundary_probes=selected,
                current_contours=len(contours),
                interface_checked=str(history_path) in interface["provenance"],
                current_state_max=max(row["state"]["relative_time_norm"] for row in contours),
                current_rate_max=max(row["rate"]["relative_time_norm"] for row in contours),
                fine_energy=fine_energy,
                coarse_energy_on_identical_trajectory=coarse_energy,
                energy_cutoff_relative_increment=energy_change,
                energy_rate_cutoff_relative_increment=rate_change,
                minimum_energy_eigenvalue=float(
                    np.linalg.eigvalsh(
                        history["evolution_coordinates"].T
                        @ history["H"]
                        @ history["evolution_coordinates"]
                    )[0]
                ),
            )
        )
        print(order, "energy increments", energy_change, rate_change, flush=True)
    space_comparisons = []
    if args.compare_lower_spaces:
        for coarse_path, fine_path in zip(history_paths[:-1], history_paths[1:], strict=True):
            coarse, fine = (dict(np.load(p)) for p in (coarse_path, fine_path))
            for key in (
                "times",
                "upper_interface_coefficients",
                "upper_potential_coordinates",
                "coordinates",
            ):
                np.testing.assert_array_equal(coarse[key], fine[key])
            coarse_degree = int(coarse["lower_potential_degree"])
            fine_degree = int(fine["lower_potential_degree"])
            if fine_degree == coarse_degree and "lower_interface_coefficients" in coarse:
                p0, p1 = (int(h["lower_interface_order"]) for h in (coarse, fine))
                log0, log1 = (
                    bool(h.get("lower_interface_logarithmic", False)) for h in (coarse, fine)
                )
                shared0, shared1 = (
                    bool(h.get("lower_interface_shared_footprints", False)) for h in (coarse, fine)
                )
                if (
                    p1 < p0
                    or (log0 and not log1)
                    or (shared0 and not shared1)
                    or (p1 == p0 and log0 == log1 and shared0 == shared1)
                ):
                    parser.error(
                        "List nested lower spaces: increase order or add logarithmic/shared traces."
                    )
                width = 2 * int(fine["longitude_degree"]) + 1
                block = (p1 + 1) * width
                selected = np.concatenate(
                    [i * block + np.arange((p0 + 1) * width) for i in range(4)]
                    + [np.arange(4 * block, 4 * block + (2 + 4 * int(log0)) * width)]
                    + (
                        [
                            np.arange(
                                4 * block + (2 + 4 * int(log1)) * width,
                                4 * block + (6 + 4 * int(log1)) * width,
                            )
                        ]
                        if shared0
                        else []
                    )
                )
                raw = np.zeros(
                    (
                        fine["lower_interface_coordinates"].shape[0],
                        coarse["lower_interface_coordinates"].shape[0],
                    )
                )
                raw[selected] = coarse["lower_interface_coordinates"]
                regional = np.linalg.solve(fine["lower_interface_coordinates"], raw)
                start = int(coarse["lower_interface_start"])
                nc, nf = int(coarse["upper_interface_start"]), int(fine["upper_interface_start"])
                embedding = np.zeros((len(fine["H"]), len(coarse["H"])))
                old = np.r_[np.arange(start), np.arange(nc, len(coarse["H"]))]
                new = np.r_[np.arange(start), np.arange(nf, len(fine["H"]))]
                embedding[new, old] = 1
                embedding[start:nf, start:nc] = regional
            elif fine_degree <= coarse_degree:
                parser.error("List strictly increasing lower spaces for the nested comparison.")
            else:
                basis = SHBasis(fine_degree, fine_degree, legendre_method="scipy")
                degrees = np.asarray(basis.n)
                order = np.r_[np.flatnonzero(degrees <= 12), np.flatnonzero(degrees > 12)]
                retained = np.r_[
                    np.flatnonzero(degrees[order] <= coarse_degree),
                    np.arange(len(degrees), len(fine["H"])),
                ]
                embedding = np.zeros((len(fine["H"]), len(coarse["H"])))
                embedding[retained, np.arange(len(retained))] = 1
            row = dict(coarse=str(coarse_path), fine=str(fine_path))
            for key in ("H", "D"):
                restricted = embedding.T @ fine[key] @ embedding
                row[key + "_restricted_relative_difference"] = float(
                    np.linalg.norm(restricted - coarse[key]) / np.linalg.norm(coarse[key])
                )
                np.testing.assert_allclose(restricted, coarse[key], atol=2e-13, rtol=2e-10)
            for key in ("state", "rate"):
                embedded = coarse[key] @ embedding.T
                delta = fine[key] - embedded
                row[key + "_relative_energy_time_norm"] = float(
                    np.sqrt(
                        np.einsum("ti,ij,tj->", delta, fine["H"], delta)
                        / np.einsum("ti,ij,tj->", fine[key], fine["H"], fine[key])
                    )
                )
            space_comparisons.append(row)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                reason="Independent boundary and electric reconstruction remain subject to the reported residuals. Energy increments are not tail bounds; no full-model acceptance is inferred from an algebraic energy identity.",
                histories=rows,
                lower_space_comparisons=space_comparisons,
                interface=interface,
                work_comparisons={str(p): json.loads(p.read_text()) for p in args.work_comparison},
                source_checks={str(p): json.loads(p.read_text()) for p in args.source_check},
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
