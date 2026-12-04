"""Compare completed upper controls and check each actual trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import energy_check
from scripts.tools.check_igrf_tube_field import tube_sheet_geometry
from scripts.tools.check_igrf_upper_space import grazing_potential_array, upper_faraday_checks


def main():
    """Record residuals, work checks and refinement changes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, nargs="+", required=True)
    parser.add_argument("--compare", type=Path, nargs=2, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refined-probes", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a previous report.")
    folder = Path(__file__).parent
    interfaces_path = folder.parent / "igrf_grazing_audit_2026-10-14/interfaces-n8.json"
    interfaces = json.loads(interfaces_path.read_text())["checks"]
    broad_options = json.loads((folder / "broad-probes.json").read_text())
    refined_paths = args.refined_probes or [folder / "refined-probe.json"]
    refined_options = [json.loads(p.read_text()) for p in refined_paths]
    broad = dict(np.load(folder / "broad-probes.npz"))
    refined = [dict(np.load(p.with_suffix(".npz"))) for p in refined_paths]
    geometry_path = folder.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    refined_lifted = None
    histories, details = {}, {}
    with backend_context("numpy"):
        field = igrf_snapshot()
        for path in args.histories:
            h = dict(np.load(path))
            histories[str(path)] = h
            degree = int(h["upper_degree"]) if "upper_degree" in h else None
            check_maps, spot_maps = broad, refined
            if "upper_grazing_lifting" in h:
                with np.load(path.with_suffix(".checks.npz")) as data:
                    check_maps = {
                        k.removeprefix("broad_"): v
                        for k, v in data.items()
                        if k.startswith("broad_")
                    }
                if refined_lifted is None:
                    with np.load(geometry_path) as data:
                        g = dict(
                            region="cap",
                            **{
                                k: data["cap_" + k]
                                for k in ("coefficients", "derivatives", "orders")
                            },
                        )
                        g["boundaries"] = {INNER: dict(coefficients=data["cap_inner"])}
                    geometry = tube_sheet_geometry(g)
                    refined_lifted = []
                    for maps in refined:
                        maps = {k: v.copy() for k, v in maps.items()}
                        for key in list(maps):
                            if key.endswith("_magnetic"):
                                x = maps[key.removesuffix("_magnetic") + "_points"]
                                V, _ = grazing_potential_array(geometry, x, longitude_degree=1)
                                maps[key][..., -6:-3] += V[:, :3]
                                maps[key][..., -3:] -= V[:, :3]
                        refined_lifted.append(maps)
                spot_maps = refined_lifted
            checks = upper_faraday_checks(
                field, h, check_maps, broad_options, normal_degree=8, upper_degree=degree
            )
            spot = []
            for maps, options in zip(spot_maps, refined_options, strict=True):
                spot.extend(
                    upper_faraday_checks(
                        field, h, maps, options, normal_degree=8, upper_degree=degree
                    )
                )
            refined_checks = []
            for c in spot:
                match = next(
                    b for b in checks if b["leg"] == c["leg"] and b["labels"] == c["labels"]
                )
                refined_checks.append(
                    dict(
                        check=c,
                        change=(np.array(c["faraday_defect"]) - match["faraday_defect"]).tolist(),
                    )
                )
            contours = []
            for item in interfaces:
                circulation = np.array(item["circulation_operator"])
                enclosed = np.array(item["enclosed_current_operator"])
                result = {}
                for name in ("state", "rate"):
                    current = h[name][:, int(h["potential_count"]) :]
                    defect = current @ (circulation - enclosed)
                    result[name] = dict(
                        defect=defect.tolist(),
                        relative_to_peak=float(
                            np.max(abs(defect)) / np.max(abs(current @ enclosed))
                        ),
                    )
                contours.append(result)
            details[str(path)] = dict(
                evolved_size=h["evolution_coordinates"].shape[1],
                upper_checks=checks,
                maximum_upper_defect=max(max(abs(np.array(c["faraday_defect"]))) for c in checks),
                refined_first_probe=spot[0],
                refined_probes=refined_checks,
                first_probe_refinement_change=(
                    np.array(spot[0]["faraday_defect"]) - checks[0]["faraday_defect"]
                ).tolist(),
                current_contours=contours,
                energy=energy_check(h, h["state"], h["rate"], h["times"]),
                original_report=json.loads(path.with_suffix(".json").read_text()),
            )
        comparisons = []
        for coarse, fine in args.compare:
            a, b = histories[str(coarse)], histories[str(fine)]
            if a["state"].shape != b["state"].shape:
                # Fine harmonics filtered by degree retain the coarse
                # cosine/sine ordering. Old coordinates stay unchanged.
                upper = SHBasis(
                    int(b["upper_degree"]), int(b["upper_degree"]), legendre_method="scipy"
                )
                n = np.asarray(upper.n)
                n = n[n > 8]
                rows = np.r_[
                    np.arange(160),
                    160 + np.flatnonzero(n <= int(a.get("upper_degree", 8))),
                    np.arange(160 + len(n), len(b["H"])),
                ]
                state = np.zeros_like(b["state"])
                state[:, rows] = a["state"]
                work = None
            else:
                state = a["state"]
                work = energy_check(a, b["state"], b["rate"], b["times"])
            delta = state - b["state"]
            norm = np.sqrt(
                np.einsum("ti,ij,tj->t", delta, b["H"], delta)
                / np.einsum("ti,ij,tj->t", b["state"], b["H"], b["state"])
            )
            comparisons.append(
                dict(
                    coarse=str(coarse),
                    fine=str(fine),
                    relative_trajectory_energy_norm=norm.tolist(),
                    coarse_operators_on_fine=work,
                )
            )
    paths = [
        Path(__file__),
        interfaces_path,
        *args.histories,
        *(p.with_suffix(".json") for p in args.histories),
        *(
            p.with_suffix(".checks.npz")
            for p in args.histories
            if "upper_grazing_lifting" in histories[str(p)]
        ),
        geometry_path,
        *refined_paths,
        *(p.with_suffix(".npz") for p in refined_paths),
        *folder.glob("*probes.*"),
        *folder.glob("refined-probe.*"),
        *folder.glob("conditional-*.json"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    report = dict(
        full_model_accepted=False,
        histories=details,
        comparisons=comparisons,
        conditional_controls={
            p.name: json.loads(p.read_text()) for p in folder.glob("conditional-*.json")
        },
        limitations=[
            "Fixed IGRF and conductances; analytic velocity drive, not a MAGE-data trajectory.",
            "Current coordinates, lower boundary space and old energy block are not refined here.",
            "New upper harmonic energies include the lower ball and all cross terms through Green's identity.",
            "A discrete energy identity is not an independent full-energy accuracy bound.",
            "The single source/stencil refinement is not a uniform error estimate.",
            "Finite-area current maps are reapplied, not reintegrated; volume-electric and distributional interface acceptance remain incomplete.",
        ],
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                Path(k).stem: dict(size=v["evolved_size"], upper_maximum=v["maximum_upper_defect"])
                for k, v in details.items()
            },
            indent=2,
        )
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
