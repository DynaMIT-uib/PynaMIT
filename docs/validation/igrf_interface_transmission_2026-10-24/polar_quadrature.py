"""Compare the installed polar rule with its historical controls.

For the dipole lower cap, sin(theta)=sqrt(a/R)*cos(angle). The physical
longitude scale therefore vanishes as cos(angle). Rescale the source
longitude coordinate before constructing Duffy triangles, then restore
the complete physical period and its measure. This changes integration
nodes only. No polar cap, source mode or Green singularity is removed.

Check an analytic axisymmetric dipole current and complete fixed IGRF
sources on the same near-polar nodes. These are local integration tests,
not boundary-equation closure or full-model validation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scripts.tools import check_igrf_tube_field as tube
from scripts.tools.check_igrf_boundary_field import endpoint_rule, lower_current_rule
from scripts.tools.check_igrf_currents import INNER, OUTER
from sources import boundary_values
from steady_check import igrf_snapshot, read_steady


def compared_rule(variant, angle, longitude, *, region, **kwargs):
    """Keep failed controls in the audit, not in the numerical API."""
    if variant == "polar-panels":
        return lower_current_rule(angle, longitude, region=region, **kwargs)
    if variant not in ("standard", "metric"):
        raise ValueError("Choose standard, metric or polar-panels.")
    scale = np.cos(angle) if variant == "metric" and region == "cap" else 1.0
    offsets, weights, correction = endpoint_rule(
        angle,
        longitude,
        normal_coordinate="cos" if region == "cap" else "sin",
        relative=True,
        logarithmic=True,
        longitude_extent=np.pi * scale,
        **kwargs,
    )
    offsets[:, 1] /= scale
    return offsets, weights / scale, correction / scale


def main():
    """Compare the two rules against independent fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh evidence path.")
    state, geometry, report = read_steady(args.parent)
    state["steady"][: int(state["trial_upper_interface_start"])] = 0
    with np.load(args.checkpoint) as saved:
        indices = np.concatenate(
            [np.flatnonzero((saved["region"] == 1) & (saved["leg"] == leg))[-3:] for leg in (0, 1)]
        )
        table = {
            k: saved[k][indices]
            for k in ("points", "labels", "weights", "region", "leg", "surface_jacobian")
        }
    field, rows = igrf_snapshot(), []
    for variant, order in [("standard", q) for q in (24, 32, 48, 64)] + [
        (v, q) for v in ("metric", "polar-panels") for q in (16, 24, 32, 48)
    ]:
        nodes = []

        def measured(*args, variant=variant, nodes=nodes, **kwargs):
            result = compared_rule(variant, *args, **kwargs)
            nodes.append(len(result[0]))
            return result

        started = perf_counter()
        with patch.object(tube, "lower_current_rule", measured):
            _, E, parts = boundary_values(
                state,
                geometry,
                field,
                table,
                lower=True,
                source_order=order,
                cap_m=int(state["cap_longitude_degree"]),
            )
        row = dict(
            variant=variant,
            order=order,
            seconds=perf_counter() - started,
            source_nodes=sum(nodes),
            electric=E.tolist(),
            components=parts.tolist(),
        )
        rows.append(row)
        print("Polar", json.dumps(row, allow_nan=False), flush=True)
    reference = np.asarray(rows[-1]["electric"])
    for row in rows:
        row["relative_E_change"] = (
            np.linalg.norm(np.asarray(row["electric"]) - reference, axis=1)
            / np.linalg.norm(reference, axis=1)
        ).tolist()

    # Dipole radial flux gives K_theta exactly, without Green kernels.
    def dipole(points):
        radius = np.linalg.norm(points, axis=-1)
        n = points / radius[..., None]
        return (3 * n[..., 2, None] * n - [0, 0, 1]) / radius[..., None] ** 3, None, None

    dipole_geometry = {
        region: tube.prepare_tube_geometry(
            dipole, region, degree=20, along_degree=16, longitudes=4
        )
        for region in ("closed", "cap")
    }
    x, _ = tube.tube_jacobian(dipole_geometry["cap"], table["labels"])
    samples = dict(table, points=x[np.arange(len(x)), table["leg"]])
    n = samples["points"] / INNER
    sine = np.linalg.norm(n[:, :2], axis=1)
    etheta = (n * n[:, 2, None] - [0, 0, 1]) / sine[:, None]
    # 1-sin(angle)=cos(angle)^2/(1+sin(angle)), even very near a pole.
    angle = samples["labels"][:, 0]
    flux = np.cos(angle) ** 2 / (1 + np.sin(angle))
    expected = -2 * flux[:, None] * etheta / (INNER * OUTER * sine[:, None])
    analytic = []
    for variant, order in [("standard", q) for q in (16, 32, 64)] + [
        (v, q) for v in ("metric", "polar-panels") for q in (16, 24, 32)
    ]:

        def quadrature(*args, variant=variant, **kwargs):
            return compared_rule(variant, *args, **kwargs)

        with patch.object(tube, "lower_current_rule", quadrature):
            _, K = tube.lower_current_potential(
                dipole_geometry,
                samples,
                np.array([[0], [1], [1], [0], [0]]),
                order=order,
                radial_degree=0,
                longitude_degree=0,
            )
        row = dict(
            variant=variant,
            order=order,
            relative_current_error=(
                np.linalg.norm(K[..., 0] - expected, axis=1) / np.linalg.norm(expected, axis=1)
            ).tolist(),
        )
        analytic.append(row)
        print("Dipole", json.dumps(row, allow_nan=False), flush=True)
    paths = [
        Path(__file__),
        args.checkpoint,
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("sources.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                steady_sha256=report["sha256"],
                labels=table["labels"].tolist(),
                legs=table["leg"].tolist(),
                igrf=rows,
                dipole=analytic,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
