"""Re-solve with additional regular upper harmonics."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import differential_checks, energy_check
from scripts.tools.check_igrf_upper_space import enrich_upper_system, upper_faraday_checks


def main():
    """Keep old states; add independent upper potential coordinates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a previous experiment.")
    root = Path("docs/validation")
    geometry_path = root / "igrf_trace_audit_2026-10-13/geometry.npz"
    options_path = root / "igrf_grazing_audit_2026-10-14/loaded-n8.json"
    probe_options_path = root / "igrf_grazing_audit_2026-10-14/fresh-probes.json"
    probe_path = root / "igrf_curve_audit_2026-10-14/combined.probes.npz"
    broad_path = Path(__file__).parent / "broad-probes.json"
    interfaces_path = root / "igrf_grazing_audit_2026-10-14/interfaces-n8.json"
    paths = [
        Path(__file__),
        args.history,
        args.loads,
        geometry_path,
        options_path,
        probe_options_path,
        probe_path,
        broad_path,
        broad_path.with_suffix(".npz"),
        interfaces_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    saved, upper = dict(np.load(args.history)), dict(np.load(args.loads))
    original = json.loads(options_path.read_text())["options"]
    probe_options = json.loads(probe_options_path.read_text())
    broad_options = json.loads(broad_path.read_text())
    probes, broad = dict(np.load(probe_path)), dict(np.load(broad_path.with_suffix(".npz")))
    with np.load(geometry_path) as data:
        geometries = {
            r: dict(
                region=r,
                **{k: data[f"{r}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for r in ("closed", "cap")
        }
    with backend_context("numpy"):
        field = igrf_snapshot()
        basis = SHBasis(
            original["normal_degree"], original["normal_degree"], legendre_method="scipy"
        )
        fine = SHBasis(args.degree, args.degree, legendre_method="scipy")
        history = enrich_upper_system(field, saved, upper, basis, fine)
        history.update(coordinates=saved["coordinates"], times=saved["times"])
        T = history["evolution_coordinates"]
        H, D, f = T.T @ history["H"] @ T, T.T @ history["D"] @ T, T.T @ history["f"]
        eigenvalues = np.linalg.eigvalsh(H)
        evolution = np.linalg.solve(H, -np.column_stack((D, f)))
        state, rate = trajectory(
            dict(H=H, A=evolution[:, :-1], forcing=evolution[:, -1]), history["times"]
        )
        history.update(
            state=state @ T.T,
            rate=rate @ T.T,
            reduced_A=evolution[:, :-1],
            reduced_forcing=evolution[:, -1],
        )
        checks, _ = differential_checks(
            field,
            geometries,
            history,
            normal_degree=original["normal_degree"],
            trace_degree=original["trace_degree"],
            radial_degree=original["radial_degree"],
            longitude_degree=original["longitude_degree"],
            order=probe_options["source_order"],
            step=probe_options["difference_step"],
            probe_fields=probes,
            lower_current_method="direct",
            footprint_potentials=True,
            transmission_lifting=True,
            grazing_lifting=True,
            upper_degree=args.degree,
        )
        upper_checks = upper_faraday_checks(
            field,
            history,
            broad,
            broad_options,
            normal_degree=original["normal_degree"],
            upper_degree=args.degree,
        )
        contours = []
        for item in json.loads(interfaces_path.read_text())["checks"]:
            circulation = np.array(item["circulation_operator"])
            enclosed = np.array(item["enclosed_current_operator"])
            result = {}
            for key in ("state", "rate"):
                currents = history[key][:, int(history["potential_count"]) :]
                defect = currents @ (circulation - enclosed)
                result[key] = dict(
                    defect=defect.tolist(),
                    relative_to_peak=float(np.max(abs(defect)) / np.max(abs(currents @ enclosed))),
                )
            contours.append(result)
    np.savez_compressed(args.output.with_suffix(".npz"), **history)
    report = dict(
        full_model_accepted=False,
        degree=args.degree,
        evolved_size=T.shape[1],
        minimum_energy_eigenvalue=float(eigenvalues[0]),
        energy=energy_check(history, history["state"], history["rate"], history["times"]),
        checks=checks,
        upper_checks=upper_checks,
        current_contours=contours,
        scope="Upper-only regular potential enrichment, full cross terms. Old energy block retains its earlier quadrature uncertainty; current contours reuse independently integrated maps.",
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                degree=args.degree,
                size=T.shape[1],
                minimum_energy_eigenvalue=eigenvalues[0],
                faraday=[
                    max(abs(np.asarray(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
                broad_upper_maximum=max(
                    max(abs(np.asarray(c["faraday_defect"]))) for c in upper_checks
                ),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
