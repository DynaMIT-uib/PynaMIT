"""Audit ideal Faraday mapping of reconstructed, evolving IGRF currents.

The magnetic source checkpoint is fixed, not refitted to electric data.
For b=br*Y*er+bcf*grad_Omega(Y)+bdf*er cross grad_Omega(Y),
use E*_r=r*bdf*Y, E*_df=r*br/[n(n+1)], E*_cf=0. Then curl(E*)=-b.
Integrating dPhi=E*.dx along B0 makes E=E*-grad(Phi) ideal. Neighbouring
line integrals differentiate Phi independently of the ribbon flux of b.

Coordinates are in IGRF reference radii L, magnetic columns in B*, and
electric columns in B*L per unit amplitude rate. This tests prescribed
rates, NOT a solution selected by both ionospheric and upper loads.
It cannot validate interfaces between independently seeded tubes.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.math import backend_context
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_evolution import spherical_frame
from scripts.tools.check_igrf_mapping import igrf_snapshot

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators


def induction_fields(reconstruction, positions):
    """Evaluate Cartesian magnetic columns and Faraday primitives.

    B and E* use the same continuous radial Green field, not separately
    interpolated arrays. Chunking bounds temporary quadrature storage;
    it changes neither the source nor the numerical quadrature.
    """
    positions = np.asarray(positions)
    shape = positions.shape[:-1] + (3, 2)
    result = [np.empty(shape).reshape(-1, 3, 2) for _ in range(2)]
    basis = reconstruction["basis"]
    N = np.asarray(basis.n) * (np.asarray(basis.n) + 1)
    for start in range(0, positions.size // 3, 24):
        x = positions.reshape(-1, 3)[start : start + 24]
        r = np.linalg.norm(x, axis=1)
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(x[:, 2] / r)), phi=np.rad2deg(np.arctan2(x[:, 1], x[:, 0]))
        )
        modes = magnetic_field_coefficients(reconstruction, r)
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
        grad = np.asarray(basis.surface_gradient_array(grid, persist=False))
        rotated = np.stack((-grad[1], grad[0]))
        br = np.einsum("pk,pkm->pm", Y, modes[:, 0])
        bh = np.einsum("cpk,pkm->cpm", grad, modes[:, 1]) + np.einsum(
            "cpk,pkm->cpm", rotated, modes[:, 2]
        )
        er = r[:, None] * np.einsum("pk,pkm->pm", Y, modes[:, 2])
        eh = r[None, :, None] * np.einsum("cpk,pkm->cpm", rotated, modes[:, 0] / N[None, :, None])
        frame = spherical_frame(grid)
        for target, values in zip(
            result, (np.concatenate((br[None], bh)), np.concatenate((er[None], eh))), strict=True
        ):
            target[start : start + len(x)] = np.einsum("icp,ipm->pcm", frame, values)
    return tuple(array.reshape(shape) for array in result)


def current_mapping_data(
    field, reconstruction, latitude, longitude, *, step, order, rtol=2e-12, cap_coordinate="sqrt"
):
    """Compare ideal E and ribbon induction on a connected tube.

    Trace only the background in the ODE. Event localization may try
    points outside the shell, where the reconstruction is undefined.
    Integrate E* afterwards on strictly interior Gaussian nodes.
    Phi starts at zero on the ionosphere for every neighbouring line.
    Here br=0 on both spheres, hence E*_t=0 there as well.
    For a sheet, r approaches RM with a square-root magnetic cusp.
    Cap coordinate f=1-(1-t)^2 and its exact Jacobian resolve this
    endpoint without smoothing it or adding quadrature points.
    """
    angles = np.deg2rad([90 - latitude, longitude])
    nodes, weights = roots_legendre(order)
    positions, integrals, lengths, endpoints, signs = [], [], [], [], []
    offsets = np.array([[0, 0], [-step, 0], [step, 0], [0, -step], [0, step]])
    for theta, phi in angles + offsets:
        start = INNER * np.array(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
        )
        sign = np.sign(field(start)[0] @ start)

        def rhs(_s, x, sign=sign):
            B = field(x)[0]
            return sign * B / np.linalg.norm(B)

        def inner(_s, x):
            return np.linalg.norm(x) - INNER

        def outer(_s, x):
            return np.linalg.norm(x) - OUTER

        inner.direction, outer.direction = -1, 1
        inner.terminal = outer.terminal = True
        solution = solve_ivp(
            rhs,
            (0, 20),
            start,
            method="DOP853",
            rtol=rtol,
            atol=rtol / 20,
            events=(inner, outer),
            dense_output=True,
        )
        if not solution.success or not any(event.size for event in solution.t_events):
            raise RuntimeError("IGRF line did not reach a boundary: " + solution.message)
        endpoint = "ionosphere" if solution.t_events[0].size else "upper"
        t = (nodes + 1) / 2
        if (
            reconstruction["source"] == "sheet"
            and endpoint == "upper"
            and cap_coordinate == "sqrt"
        ):
            fractions, measure = np.r_[0, 1 - (1 - t) ** 2, 1], weights * (1 - t)
        else:
            fractions, measure = np.r_[0, t, 1], weights / 2
        length = solution.t[-1]
        x = solution.sol(length * fractions).T
        tangent = field(x[1:-1])[0]
        tangent *= sign / np.linalg.norm(tangent, axis=1)[:, None]
        rate, primitive = induction_fields(reconstruction, x[1:-1])
        integrals.append(length * np.einsum("p,pc,pcm->m", measure, tangent, primitive))
        positions.append(x)
        lengths.append(length)
        signs.append(sign)
        endpoints.append(endpoint)
        if len(positions) == 1:
            magnetic_rate = rate
    if len(set(endpoints)) != 1:
        raise ValueError("The neighbouring traces cross a connectivity boundary.")
    x = positions[0]
    derivatives = np.stack([(positions[2] - positions[1]), (positions[4] - positions[3])]) / (
        2 * step
    )
    phi_derivative = np.stack([(integrals[2] - integrals[1]), (integrals[4] - integrals[3])]) / (
        2 * step
    )
    B = field(x)[0]
    tangent = signs[0] * B / np.linalg.norm(B, axis=1)[:, None]
    tangents = derivatives[:, [0, -1]].transpose(1, 0, 2)
    frame = np.concatenate((tangents.transpose(0, 2, 1), tangent[[0, -1], :, None]), axis=-1)
    gradients = np.linalg.inv(frame)[:, :2]
    # Boundary tangents annihilate E*_r; br=0 makes E*_t=0.
    electric = np.zeros((2, 3, 1, 2))
    electric[1, :, 0] = -gradients[1].T @ phi_derivative
    area = np.cross(lengths[0] * tangent[None, 1:-1], derivatives[:, 1:-1])
    return dict(
        ribbon=dict(
            area_weights=area.transpose(0, 2, 1)[:, :, None] * measure,
            endpoint_tangents=tangents[..., None],
            endpoint_gradients=gradients[..., None],
        ),
        magnetic_rate=magnetic_rate.transpose(1, 0, 2),
        electric=electric,
        main_field=B[[0, -1]],
        endpoint=endpoints[0],
        length=lengths[0],
    )


def seeded_potential(field, reconstruction, positions, *, order):
    """Integrate Phi from an apex or upper-sphere seed, in B*L^2.

    Phi=0 at the apex of closed lines, or at each cap's upper endpoint.
    These seed surfaces join at the actual grazing curve. This is one
    prescribed-rate construction, not an extra condition to impose on
    an independently loaded solution. Electric fields obey E.B0=0 by
    integrating dPhi=E*.dx. The gradient leaves Faraday unchanged.
    """
    nodes, weights = roots_legendre(order)
    results = []
    for position in np.asarray(positions).reshape(-1, 3):
        sign = np.sign(field(position)[0] @ position)

        def rhs(_s, x, sign=sign):
            B = field(x)[0]
            return sign * B / np.linalg.norm(B)

        def apex(_s, x, sign=sign):
            return sign * (field(x)[0] @ x) / np.linalg.norm(x)

        def outer(_s, x):
            return np.linalg.norm(x) - OUTER

        apex.direction, outer.direction = -1, 1
        apex.terminal = outer.terminal = True
        solution = solve_ivp(
            rhs,
            (0, 20),
            position,
            method="DOP853",
            rtol=2e-12,
            atol=1e-13,
            events=(apex, outer),
            dense_output=True,
        )
        if not solution.success or not any(event.size for event in solution.t_events):
            raise RuntimeError("The potential trace did not reach its seed: " + solution.message)
        t, measure = (nodes + 1) / 2, weights / 2
        if solution.t_events[1].size and reconstruction["source"] == "sheet":
            measure, t = weights * (1 - t), 1 - (1 - t) ** 2
        length = solution.t[-1]
        x = solution.sol(length * t).T
        tangent = field(x)[0]
        tangent *= sign / np.linalg.norm(tangent, axis=1)[:, None]
        primitive = induction_fields(reconstruction, x)[1]
        results.append(-length * np.einsum("p,pc,pcm->m", measure, tangent, primitive))
    return np.asarray(results).reshape(np.shape(positions)[:-1] + (2,))


def separator_electric_checks(field, reconstruction):
    """Check one-sided Phi and tangential E at the actual separator.

    At fixed r the other sheet coordinate is apex longitude v. The
    The other tangent follows B0 and has E.B0=0 by construction.
    The reported covector is E.X_v; normal E may jump. Finite offsets
    must converge, not be mistaken for coincident points. The truncated
    magnetic field is smooth: this checks electric seed stitching, not
    acceptance of an infinite-degree magnetic-sheet jump.
    """
    cases = []
    for order in (48, 72):
        for offset in (0.02, 0.01, 0.005, 0.0025):
            records = []
            for radius, longitude in ((1.2, 0.0), (1.35, np.pi / 2)):
                step = 2.5e-4
                u, v = np.broadcast_arrays(
                    np.array([OUTER - offset, OUTER + offset])[:, None],
                    longitude + np.array([-step, 0, step])[None],
                )
                x, _, _ = apex_sphere_samples(field, u.ravel(), v.ravel(), radius)
                x = x.reshape(2, 2, 3, 3)  # leg, side, longitude, Cartesian
                Phi = seeded_potential(field, reconstruction, x, order=order)
                Xv = (x[:, :, 2] - x[:, :, 0]) / (2 * step)
                Phi_v = (Phi[:, :, 2] - Phi[:, :, 0]) / (2 * step)
                primitive = induction_fields(reconstruction, x[:, :, 1])[1]
                covector = np.einsum("lsc,lscm->lsm", Xv, primitive) - Phi_v
                records.append(
                    dict(
                        radius_reference_radii=radius,
                        apex_longitude_rad=longitude,
                        potential=Phi[:, :, 1].tolist(),
                        electric_covector=covector.tolist(),
                    )
                )
            potential = np.asarray([row["potential"] for row in records])
            electric = np.asarray([row["electric_covector"] for row in records])
            cases.append(
                dict(
                    order=order,
                    apex_radius_offset=offset,
                    potential_jump_norm=np.linalg.norm(
                        potential[:, :, 1] - potential[:, :, 0], axis=(0, 1)
                    ).tolist(),
                    electric_tangential_jump_norm=np.linalg.norm(
                        electric[:, :, 1] - electric[:, :, 0], axis=(0, 1)
                    ).tolist(),
                    potential_mean_norm=np.linalg.norm(
                        potential.mean(axis=2), axis=(0, 1)
                    ).tolist(),
                    electric_tangential_mean_norm=np.linalg.norm(
                        electric.mean(axis=2), axis=(0, 1)
                    ).tolist(),
                    probes=records,
                )
            )
            print(
                json.dumps({key: value for key, value in cases[-1].items() if key != "probes"}),
                flush=True,
            )
    return cases


def main():
    """Replay source checkpoints and refine the mapping controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--degree", type=int)
    parser.add_argument("--orders", type=int, nargs="+", default=[24, 48])
    parser.add_argument("--steps", type=float, nargs="+", default=[5e-4, 2.5e-4])
    parser.add_argument("--cap-coordinate", choices=("arclength", "sqrt"), default="sqrt")
    parser.add_argument(
        "--separator",
        action="store_true",
        help="Also check a globally specified potential seed across the separator.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a report.")
    with backend_context("numpy"):
        with np.load(args.checkpoint, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            degree = args.degree or metadata["degree"]
            if degree > metadata["degree"]:
                parser.error("Cannot expand the checkpoint's angular space.")
            original = SHBasis(metadata["degree"], metadata["degree"], legendre_method="scipy")
            reconstruction = dict(
                basis=SHBasis(degree, degree, legendre_method="scipy"),
                coefficients=saved["coefficients"][:, :, np.asarray(original.n) <= degree],
                source=metadata["source"],
            )
        field = igrf_snapshot()
        cases = []
        for latitude, longitude in [(60, 90), (20, 0), (-20, 90), (-60, 210)]:
            for order in args.orders:
                for step in args.steps:
                    data = current_mapping_data(
                        field,
                        reconstruction,
                        latitude,
                        longitude,
                        step=step,
                        order=order,
                        cap_coordinate=args.cap_coordinate,
                    )
                    transport, induction = ribbon_electric_field_operators(data["ribbon"])
                    mapped = transport(data["electric"][0]) + induction(data["magnetic_rate"])
                    direct = data["electric"][1]
                    error = np.linalg.norm(mapped - direct, axis=(0, 1)) / np.linalg.norm(
                        direct, axis=(0, 1)
                    )
                    result = dict(
                        latitude_deg=latitude,
                        longitude_deg=longitude,
                        endpoint=data["endpoint"],
                        order=order,
                        step_rad=step,
                        relative_mapping_error=error.tolist(),
                        direct_electric=direct.tolist(),
                        mapped_electric=np.asarray(mapped).tolist(),
                        main_field=data["main_field"].tolist(),
                    )
                    cases.append(result)
                    print(
                        json.dumps(
                            {
                                key: value
                                for key, value in result.items()
                                if key not in ("direct_electric", "mapped_electric", "main_field")
                            }
                        ),
                        flush=True,
                    )
        separator = separator_electric_checks(field, reconstruction) if args.separator else None
        paths = [
            Path(__file__),
            Path("scripts/tools/check_igrf_current_reconstruction.py"),
            Path("scripts/tools/check_igrf_mapping.py"),
        ]
        args.output.write_text(
            json.dumps(
                dict(
                    command=sys.argv,
                    source_sha256={
                        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
                    },
                    source_checkpoint=str(args.checkpoint),
                    source_checkpoint_sha256=hashlib.sha256(
                        args.checkpoint.read_bytes()
                    ).hexdigest(),
                    source=metadata["source"],
                    degree=degree,
                    full_model_accepted=False,
                    scope="Prescribed nonuniform rate; ideal mapping on separate connected tubes, not loaded closure or interface acceptance",
                    cases=cases,
                    separator=separator,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
