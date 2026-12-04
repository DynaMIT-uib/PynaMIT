"""Locate incompatible ideal extensions in a polynomial boundary chart.

At B0.n=0 a bounded ideal extension requires B0.E_t=0. Check this
condition without dividing by B0.n. Compare the fitted lower equator
with the existing exact-tangency geometry control; neither changes the
saved magnetic state. This diagnoses an inverse-load norm, not ribbons
at the separate closed/cap footprint or full model validity.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from grazing_geometry import grazing_endpoint_map
from lower_work_fields import digest
from scipy.optimize import brentq
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import igrf_snapshot, read_steady
from steady_reference_comparison import reference_fields
from steady_voltage import endpoint_table, read_reference


def main():
    """Record a root and test its tangential compatibility."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--voltage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    _, geometry, parent = read_steady(args.steady)
    data = args.voltage.with_suffix(".npz")
    references = [read_reference(args.voltage, parent["provenance"][parent["geometry"]])]
    field = igrf_snapshot()
    longitude = np.arange(64) * 2 * np.pi / 64
    labels = np.column_stack((np.zeros(64), longitude, np.ones(64)))
    table = endpoint_table(geometry, "closed", 0, labels)

    def quantities(table):
        B = field(table["points"])[0]
        b = B / np.linalg.norm(B, axis=1)[:, None]
        n = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
        _, E = reference_fields(table, references)
        return dict(
            normal=np.einsum("pc,pc->p", b, n),
            tangential_ideality_defect=np.einsum("pc,pc->p", b, E[..., 0]),
            tangential_electric_norm=np.linalg.norm(E[..., 0], axis=1),
        )

    equator = quantities(table)
    selected = int(np.argmax(abs(equator["normal"])))
    v = longitude[selected]

    def endpoint(angle, leg, mapper=tube_jacobian):
        return endpoint_table(
            geometry, "closed", leg, np.array([[angle, v, 1.0]]), endpoint_map=mapper
        )

    roots = []
    for leg in (0, 1):

        def normal(angle, leg=leg):
            return float(quantities(endpoint(angle, leg))["normal"][0])

        if normal(0.0) * normal(1e-3) < 0:
            angle = brentq(normal, 0.0, 1e-3, xtol=1e-16)
            roots.append(
                dict(
                    leg=leg,
                    angle=angle,
                    **{k: float(a[0]) for k, a in quantities(endpoint(angle, leg)).items()},
                )
            )
    old = endpoint(0.0, 0)
    corrected = endpoint(0.0, 0, grazing_endpoint_map(field, geometry))
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.voltage,
        data,
        Path(parent["geometry"]),
        Path(__file__),
        *[
            Path(f.__code__.co_filename)
            for f in (
                grazing_endpoint_map,
                reference_fields,
                endpoint_table,
                tube_jacobian,
                igrf_snapshot,
            )
        ],
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        steady_sha256=parent["sha256"],
        longitude=float(v),
        polynomial_apex_normal=float(equator["normal"][selected]),
        artificial_interior_roots=roots,
        constrained_endpoint={k: float(a[0]) for k, a in quantities(corrected).items()},
        position_change_m=float(
            np.linalg.norm(old["points"] - corrected["points"]) * REFERENCE_RADIUS_M
        ),
        options={k: str(v) for k, v in vars(args).items()},
        provenance={str(p): digest(p) for p in paths},
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("provenance", "executed_source")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
