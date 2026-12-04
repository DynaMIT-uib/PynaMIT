"""Count physical constraints separately from trial-space restrictions.

This checks the existing finite IGRF model. Full rank of an embedding
or positivity of a work form is not a continuum existence theorem.
The normal fields are magnetic outputs, not prescribed boundary data.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import current_coordinates
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Check explicit current/trace constraints on one saved system."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an earlier constraint audit.")
    root = Path(__file__).parent
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    h = dict(np.load(args.history))
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometry[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            geometry[region]["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=data[f"{region}_orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for radius, name in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
    p, m = int(h["radial_degree"]), int(h["longitude_degree"])
    _, balance = current_coordinates(geometry, radial_degree=p, longitude_degree=m)
    Q, T = h["coordinates"], h["evolution_coordinates"]
    width, count = 2 * m + 1, Q.shape[1]
    start = int(h["upper_interface_start"]) + h["upper_interface_coefficients"].shape[1]
    lift_count = 2 * (p + 2) * width
    assert start + lift_count + count == len(T)
    # Two cap endpoint residues plus two sheet jumps. These constrain
    # potential lifting relative to FAC, not FAC amplitudes themselves.
    residue = np.zeros((4 * width, lift_count))
    for leg in (0, 1):
        for degree in range(p + 1):
            rows = leg * width + np.arange(width)
            columns = (leg * (p + 1) + degree) * width + np.arange(width)
            residue[rows, columns] = (-1.0) ** degree
    residue[2 * width :, 2 * (p + 1) * width :] = np.eye(2 * width)
    C = np.zeros((len(residue), len(T)))
    C[:, start : start + lift_count] = residue
    C[:, -count:] = -residue @ Q[-lift_count:]
    # The conditional free traces have no upper/lower cross-load:
    # lower chi has zero upper trace; upper Phi is regular in the ball.
    expected_free = start
    np.testing.assert_array_equal(T[:expected_free, :expected_free], np.eye(expected_free))
    np.testing.assert_array_equal(T[:expected_free, expected_free:], 0)
    np.testing.assert_array_equal(T[-count:, :expected_free], 0)
    np.testing.assert_array_equal(T[-count:, expected_free:], np.eye(count))
    np.testing.assert_allclose(C @ T, 0, atol=2e-15)
    np.testing.assert_allclose(
        (balance @ Q) / np.linalg.norm(balance), 0, atol=32 * np.finfo(float).eps
    )
    Hr, Dr = T.T @ h["H"] @ T, T.T @ h["D"] @ T
    # At the magnetic equator the scalar surface operator loses one
    # principal direction. Check whether the field crosses that curve
    # transversely, rather than silently replacing B_r=0 by epsilon.
    v = np.arange(128) * 2 * np.pi / 128
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    points = tube_jacobian(geometry["closed"], labels)[0][:, 0]
    n, field = points / INNER, igrf_snapshot()
    B = field(points)[0]
    b = B / np.linalg.norm(B, axis=1)[:, None]
    c = np.einsum("pc,pc->p", b, n)
    tangent = b - c[:, None] * n
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    curvatures = []
    for step in (2e-5, 1e-5):
        normal_cosines = []
        for sign in (-1, 1):
            direction = n * np.cos(step) + sign * tangent * np.sin(step)
            B = field(INNER * direction)[0]
            normal_cosines.append(np.einsum("pc,pc->p", B, direction) / np.linalg.norm(B, axis=1))
        curvatures.append((normal_cosines[1] - normal_cosines[0]) / (2 * INNER * step))
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        raw_currents=len(Q),
        independent_currents=count,
        net_current_constraints=1,
        net_current_relative_defect=float(np.linalg.norm(balance @ Q) / np.linalg.norm(balance)),
        free_lower_potentials=int(h["upper_interface_start"]),
        free_upper_potentials=int(h["upper_interface_coefficients"].shape[1]),
        lifting_coordinates=lift_count,
        independent_physical_residue_conditions=int(np.linalg.matrix_rank(C)),
        additional_bounded_lifting_coordinates_fixed=lift_count - len(residue),
        bounded_part_representation="Independent C1 scalar jumps approximate the bounded part; tying entire lifting profiles is a trial-space choice, not 150 additional physical conditions.",
        evolved_coordinates=T.shape[1],
        embedding_full_column_rank=True,
        embedding_rank_reason="An identity block contains every free boundary potential and every independent current.",
        minimum_energy_eigenvalue=float(np.linalg.eigvalsh(Hr)[0]),
        minimum_symmetric_work_eigenvalue=float(np.linalg.eigvalsh((Dr + Dr.T) / 2)[0]),
        lower_equator=dict(
            samples=len(v),
            maximum_abs_normal_field_cosine=float(np.max(abs(c))),
            along_field_normal_cosine_derivative_min=float(np.min(curvatures[-1])),
            along_field_normal_cosine_derivative_max=float(np.max(curvatures[-1])),
            curvature_difference_control=float(np.max(abs(curvatures[0] - curvatures[1]))),
            units="inverse reference radius; diagnostic on the traced lower equator",
        ),
        caveat="The discrete ODE is not overdetermined. This does not establish completeness of the trial space or ideal/Faraday reconstruction across the interfaces.",
        provenance={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                args.history,
                geometry_path,
                Path("scripts/tools/check_igrf_source_solve.py"),
            )
        },
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
