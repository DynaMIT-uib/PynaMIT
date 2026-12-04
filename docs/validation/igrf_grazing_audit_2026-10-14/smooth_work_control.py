"""Reproduce the smooth-work control using saved current maps.

Run from the repository root with its usual PYTHONPATH and an output
directory. This holds every current-containing work block fixed. It is
not a replacement assembly or a full quadrature-convergence study.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    differential_checks,
    potential_field_array,
    spherical_arrays,
    trajectory,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
folder = Path(__file__).resolve().parent
geometry_file = folder.parent / "igrf_trace_audit_2026-10-13" / "geometry.npz"
geom = {}
with np.load(geometry_file) as saved:
    for region in ("closed", "cap"):
        g = {key: saved[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")}
        g["region"] = region
        g["boundaries"] = {
            r: dict(
                radius=r, region=region, orders=g["orders"], coefficients=saved[f"{region}_{name}"]
            )
            for r, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
        }
        geom[region] = g
field = igrf_snapshot()
with backend_context("numpy"):
    probes = dict(np.load(folder / "fresh-probes.npz"))
    for degree in [4, 6, 8]:
        stored = dict(np.load(folder / f"loaded-n{degree}.npz"))
        basis = SHBasis(degree, degree, legendre_method="scipy")
        count = basis.coefficient_count
        for order, longitudes in [(16, 48), (24, 72)]:
            D = np.zeros((2 * count, 2 * count))
            f = np.zeros(2 * count)
            for domain in ["inner", "upper"]:
                s = chart_quadrature(geom, domain, order=order, longitudes=longitudes)
                B = potential_field_array(s["points"], basis)
                lower = None
                if domain == "inner":
                    r, n, Y, grad = spherical_arrays(s["points"], basis)
                    lower = np.concatenate(
                        (
                            n[..., None] * Y[:, None] + grad / np.asarray(basis.n),
                            np.zeros((len(r), 3, count)),
                        ),
                        axis=-1,
                    )
                load, E, drive = boundary_electric(field, s["points"], B, lower=lower)
                D += np.einsum("pci,pcj,p->ij", load, E, s["weights"], optimize=True)
                f += np.einsum("pci,pc,p->i", load, drive, s["weights"], optimize=True)
            stored["D"][: 2 * count, : 2 * count] = D
            stored["f"][: 2 * count] = f
            T = stored["evolution_coordinates"]
            H = T.T @ stored["H"] @ T
            diss = T.T @ stored["D"] @ T
            drive = T.T @ stored["f"]
            A = np.linalg.solve(H, -np.column_stack((diss, drive)))
            state, rate = trajectory(dict(H=H, A=A[:, :-1], forcing=A[:, -1]), stored["times"])
            stored.update(state=state @ T.T, rate=rate @ T.T)
            checks, _ = differential_checks(
                field,
                geom,
                stored,
                normal_degree=degree,
                trace_degree=8,
                radial_degree=1,
                longitude_degree=1,
                order=32,
                step=0.002,
                probe_fields=probes,
                lower_current_method="direct",
                footprint_potentials=True,
                transmission_lifting=True,
                grazing_lifting=True,
            )
            print(
                "CONTROL",
                degree,
                order,
                [
                    max(abs(np.asarray(c["faraday_defect"])))
                    for c in checks
                    if c["domain"] != "volume"
                ],
                flush=True,
            )
            name = args.output_dir / f"igrf-smooth-work-n{degree}-q{order}"
            if name.with_suffix(".json").exists() or name.with_suffix(".npz").exists():
                raise FileExistsError(name)
            np.savez_compressed(name.with_suffix(".npz"), **stored)
            name.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        degree=degree,
                        order=order,
                        longitudes=longitudes,
                        checks=checks,
                        minimum_dissipation_eigenvalue=float(
                            np.linalg.eigvalsh((diss + diss.T) / 2)[0]
                        ),
                    ),
                    indent=2,
                )
                + "\n"
            )
