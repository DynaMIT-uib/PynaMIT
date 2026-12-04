"""Evaluate two-sided electric limits without fitting the field."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_loaded import drive_amplitude
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    potential_field_array,
    regular_upper_potential,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Keep the common apex-curve tangent explicit in the comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, nargs="+", required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a previous report.")
    geometry_path = Path("docs/validation/igrf_trace_audit_2026-10-13/geometry.npz")
    with np.load(geometry_path) as data:
        geometry = dict(
            region="cap",
            **{k: data[f"cap_{k}"] for k in ("coefficients", "derivatives", "orders")},
        )
    probes = dict(np.load(args.probes.with_suffix(".npz")))
    options = json.loads(args.probes.read_text())
    result = {}
    with backend_context("numpy"):
        field = igrf_snapshot()
        basis = SHBasis(8, 8, legendre_method="scipy")
        for path in args.histories:
            h = dict(np.load(path))
            fine = (
                SHBasis(int(h["upper_degree"]), int(h["upper_degree"]), legendre_method="scipy")
                if "upper_degree" in h
                else None
            )
            checks = []
            for item in options["checks"]:
                key = item["probe_key"]
                x = probes[key + "_points"][:1]
                extra = (
                    regular_upper_potential(x, fine, above_degree=8)[0]
                    if fine is not None
                    else np.empty((1, 3, 0))
                )
                B = np.concatenate(
                    (
                        potential_field_array(x, basis),
                        extra,
                        probes[key + "_footprint_potential"][:1, :3],
                        probes[key + "_magnetic"][:1] @ h["coordinates"],
                    ),
                    axis=-1,
                )
                g, E, drive = boundary_electric(field, x, B)
                electric = E[0] @ h["state"].T + drive[0, :, None] * drive_amplitude(h["times"])
                apex, jac = tube_jacobian(geometry, np.array([[0.0, item["labels"][1], 0.0]]))
                tangent = jac[0, 1, 0] / np.linalg.norm(jac[0, 1, 0])
                checks.append(
                    dict(
                        item,
                        curve_tangent_electric=(tangent @ electric).tolist(),
                        electric_norm=np.linalg.norm(electric, axis=0).tolist(),
                        load=(g[0] @ h["state"].T).T.tolist(),
                        normal_magnetic=(
                            x[0] @ B[0] @ h["state"].T / np.linalg.norm(x[0])
                        ).tolist(),
                        apex_radial_field=float(
                            field(apex[:, 0])[0][0] @ apex[0, 0] / np.linalg.norm(apex[0, 0])
                        ),
                    )
                )
            result[str(path)] = checks
    paths = [
        Path(__file__),
        args.probes,
        args.probes.with_suffix(".npz"),
        geometry_path,
        *args.histories,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                full_model_accepted=False,
                limits=result,
                scope="Finite two-sided approach to the actual upper grazing curve; values are not extrapolated to the singular curve.",
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )
    for path, checks in result.items():
        north = {(c["labels"][0], c["labels"][1]): c for c in checks if c["leg"] == 0}
        south = {(c["labels"][0], c["labels"][1]): c for c in checks if c["leg"] == 1}
        print(path)
        for key, a in north.items():
            b = south[key]
            print(
                key,
                "steady tangent difference",
                a["curve_tangent_electric"][0] - b["curve_tangent_electric"][0],
                "last difference",
                a["curve_tangent_electric"][-1] - b["curve_tangent_electric"][-1],
            )


if __name__ == "__main__":
    main()
