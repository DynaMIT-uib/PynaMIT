"""Geometry-conforming source quadrature on the upper cap charts.

The polar metric is da^2 + cos(a)^2 dv^2 to leading order. Use
source panels with comparable polar radii, and scale their longitude
coordinate to physical distance before the Duffy transformation.
Near grazing, also resolve the other leg's distance across the seam.
This changes integration nodes, never sources, interfaces or kernels.
"""

import numpy as np
from scripts.tools.check_igrf_boundary_field import endpoint_rule, upper_current_rule


def main():
    """Manufacture an exact current field on actual IGRF cap charts."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from scripts.tools.check_igrf_boundary_field import curl_free_sheet_kernel
    from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
    from steady_check import OUTER

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve evidence; choose a fresh output.")
    paths = [args.geometry, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (tube_jacobian, load_tube_geometry, endpoint_rule, curl_free_sheet_kernel)
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    geometry = load_tube_geometry(args.geometry)["cap"]
    axis, longitude = np.array([0.3, -0.4, 0.7]), 1.178
    rows = []
    for angle in (0.003, np.pi / 2 - 0.00446):
        points = tube_jacobian(geometry, np.array([[angle, longitude, 0.0]]))[0][0]
        n = points / OUTER
        # j_r = n.axis, -Delta_S psi = j_r, K = grad_S psi.
        expected = OUTER / 2 * (axis - n * (n @ axis)[:, None])
        for name, rule, order in (
            ("flat", endpoint_rule, 32),
            ("graded", upper_current_rule, 16),
            ("graded", upper_current_rule, 24),
        ):
            q, w = rule(angle, longitude, order=order, longitude_order=64)
            actual = np.zeros_like(expected)
            for start in range(0, len(q), 2048):
                part = q[start : start + 2048]
                labels = np.column_stack((part, np.zeros(len(part))))
                x, J = tube_jacobian(geometry, labels)
                area = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=-1)
                flux = (x @ axis) / OUTER * area
                K = curl_free_sheet_kernel(points, x.reshape(-1, 3), radius=OUTER)
                actual += np.einsum(
                    "bplc,pl,p->bc", K.reshape(2, -1, 2, 3), flux, w[start : start + 2048]
                )
            row = dict(
                angle=angle,
                longitude=longitude,
                rule=name,
                order=order,
                source_nodes=len(q),
                actual=actual.tolist(),
                expected=expected.tolist(),
                relative_error=(
                    np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
                ).tolist(),
            )
            rows.append(row)
            print(row, flush=True)
    if any(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() != value
        for p, value in provenance.items()
    ):
        raise ValueError("Changed input during the manufactured test.")
    args.output.write_text(
        json.dumps(
            dict(
                scope="Exact degree-one surface Green inverse on the actual traced IGRF charts.",
                full_model_accepted=False,
                changes_state=False,
                provenance=provenance,
                records=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
