"""Conforming lower-footprint geometry, independently of a trajectory.

The shared free-potential slope is dchi/du, where u is apex radius.
Both charts must therefore share X_u on the lower sphere. Matching
X and the vanishing X_angle alone is insufficient: X_u is recovered
from X_angle_angle/u_angle_angle at this quadratic endpoint.

This prepares a NEW geometry. Its sources, work and energy must be
reassembled together before use in a new dynamical solution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_sphere_samples
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian


def footprint_tangent(geometry, longitude):
    """Recover X_u from the normalized endpoint polynomial."""
    closed = geometry["region"] == "closed"
    z, uaa = (1.0, -2 * (OUTER - INNER)) if closed else (-1.0, 2 * OUTER)
    c = geometry["coefficients"].sum(axis=1)
    phase = np.exp(1j * longitude[:, None] * geometry["orders"])
    q, qa, qaa = [
        np.einsum(
            "pv,vlc->plc", phase, cheb.chebval(z, cheb.chebder(c, m=k)) * (4 / np.pi) ** k
        ).real
        for k in range(3)
    ]
    norm = np.linalg.norm(q, axis=-1)[..., None]
    n = q / norm
    na = (qa - n * np.sum(n * qa, axis=-1)[..., None]) / norm
    naa = (qaa - n * np.sum(n * qaa, axis=-1)[..., None]) / norm
    naa -= 2 * np.sum(n * qa, axis=-1)[..., None] / norm * na
    naa -= np.sum(na**2, axis=-1)[..., None] * n
    return INNER * naa / uaa


def shared_lower_geometry(geometry, derivative, degree):
    """Add the shared physical endpoint derivative as a Hermite datum.

    Preserve every traced angular node, the separator position and
    first angle derivative, and the polar position. A single additional
    angular coefficient supplies the missing endpoint curvature. The
    fraction factor f^2 leaves the upper/apex position and tangent
    unchanged. Derive ALL Jacobians and boundary maps from the resulting
    polynomial; never patch a derivative separately from its position.
    """
    closed = geometry["region"] == "closed"
    z = (
        -np.cos(np.arange(degree + 1) * np.pi / degree)
        if closed
        else -np.cos(2 * np.arange(degree + 1) * np.pi / (2 * degree + 1))
    )
    location, uaa = (1.0, -2 * (OUTER - INNER)) if closed else (-1.0, 2 * OUTER)
    c = geometry["coefficients"]
    if len(c) != degree + (2 if closed else 3):
        raise ValueError("Supply the traced angular degree of this constrained geometry.")
    count = len(c) + 1
    constraints = [
        cheb.chebvander(z, count - 1),
        (4 / np.pi * cheb.chebval(location, cheb.chebder(np.eye(count))))[None],
    ]
    if not closed:
        constraints.append(np.ones((1, count)))
    constraints.append(
        ((4 / np.pi) ** 2 * cheb.chebval(location, cheb.chebder(np.eye(count), m=2)))[None]
    )
    bubble = np.linalg.solve(np.vstack(constraints), np.r_[np.zeros(count - 1), 1.0])
    longitude = np.arange(len(geometry["orders"])) * 2 * np.pi / len(geometry["orders"])
    phase = np.exp(1j * longitude[:, None] * geometry["orders"])
    q = np.einsum("pv,vlc->plc", phase, cheb.chebval(location, c.sum(axis=1))).real
    norm = np.linalg.norm(q, axis=-1)[..., None]
    normal = q / norm
    delta = norm * uaa / INNER * (derivative - footprint_tangent(geometry, longitude))
    delta -= normal * np.sum(normal * delta, axis=-1)[..., None]
    delta = np.fft.fft(delta, axis=0) / len(longitude)
    fraction = np.zeros(c.shape[1])
    fraction[:3] = [3 / 8, 1 / 2, 1 / 8]
    c = np.pad(c, ((0, 1), (0, 0), (0, 0), (0, 0), (0, 0)))
    c += (
        bubble[:, None, None, None, None] * fraction[None, :, None, None, None] * delta[None, None]
    )
    result = dict(geometry, coefficients=c, derivatives=2 * cheb.chebder(c, axis=1))
    result["boundaries"] = {}
    for radius, endpoint in geometry["boundaries"].items():
        end = (
            c.sum(axis=1)
            if radius == INNER
            else np.einsum("t,atvlc->avlc", (-1.0) ** np.arange(c.shape[1]), c)
        )
        old = endpoint["coefficients"]
        coefficients = np.concatenate(
            (
                end.reshape(len(c), len(longitude), 6),
                np.pad(old[..., 6:], ((0, 1), (0, 0), (0, 0))),
            ),
            axis=-1,
        )
        result["boundaries"][radius] = dict(endpoint, coefficients=coefficients)
    return result


def main():
    """Independently trace and check the shared endpoint derivative."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--steps", type=float, nargs=2, default=[0.002, 0.001])
    parser.add_argument(
        "--history",
        type=Path,
        help="Also isolate the saved free-potential fields; this does not re-solve the trajectory.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite geometry evidence.")
    geometry = load_tube_geometry(args.geometry)
    nv = len(geometry["cap"]["orders"])
    longitude = np.arange(nv) * 2 * np.pi / nv
    field, derivatives = igrf_snapshot(), []
    for step in args.steps:
        positions = [
            apex_sphere_samples(
                field, np.full(nv, OUTER + k * step), longitude, INNER, rtol=2e-13
            )[0].transpose(1, 0, 2)
            for k in (-2, -1, 1, 2)
        ]
        derivative = np.einsum("s,svlc->vlc", [1, -8, 8, -1], positions) / (12 * step)
        derivatives.append(derivative)
        print("Traced common lower derivative", step, flush=True)
    new = {
        region: shared_lower_geometry(g, derivatives[-1], args.degree)
        for region, g in geometry.items()
    }
    arrays = {}
    for region, g in new.items():
        arrays.update({f"{region}_{k}": g[k] for k in ("coefficients", "derivatives", "orders")})
        for radius, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else []):
            arrays[f"{region}_{name}"] = g["boundaries"][radius]["coefficients"]
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    old = [footprint_tangent(geometry[r], longitude) for r in ("closed", "cap")]
    fitted = [footprint_tangent(new[r], longitude) for r in ("closed", "cap")]
    scale = np.linalg.norm(derivatives[-1], axis=-1)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        degree=args.degree,
        steps=args.steps,
        derivative_refinement_relative=float(
            np.max(np.linalg.norm(derivatives[0] - derivatives[1], axis=-1) / scale)
        ),
        old_tangent_mismatch_relative=np.max(
            np.linalg.norm(old[0] - old[1], axis=-1) / scale, axis=0
        ).tolist(),
        new_tangent_mismatch_relative=np.max(
            np.linalg.norm(fitted[0] - fitted[1], axis=-1) / scale, axis=0
        ).tolist(),
    )
    observations = []
    for region in ("closed", "cap"):
        for angle in (0.05, 0.4, 1.1, 1.5):
            labels = np.column_stack((np.full(nv, angle), longitude, np.full(nv, 0.7)))
            before, old_jac = tube_jacobian(geometry[region], labels)
            after, jac = tube_jacobian(new[region], labels)
            B0 = field(after)[0]
            alignment = np.linalg.norm(np.cross(jac[:, 2], B0), axis=-1) / (
                np.linalg.norm(jac[:, 2], axis=-1) * np.linalg.norm(B0, axis=-1)
            )
            old_B0 = field(before)[0]
            old_alignment = np.linalg.norm(np.cross(old_jac[:, 2], old_B0), axis=-1) / (
                np.linalg.norm(old_jac[:, 2], axis=-1) * np.linalg.norm(old_B0, axis=-1)
            )
            observations.append(
                dict(
                    region=region,
                    angle=angle,
                    maximum_position_change=float(np.max(np.linalg.norm(after - before, axis=-1))),
                    maximum_field_alignment_error=float(alignment.max()),
                    previous_field_alignment_error=float(old_alignment.max()),
                )
            )
    report["volume_geometry_checks"] = observations
    dense_longitude = (np.arange(4 * nv) + 0.37) * 2 * np.pi / (4 * nv)
    tangent = [footprint_tangent(new[r], dense_longitude) for r in ("closed", "cap")]
    report["off_grid_tangent_mismatch_relative"] = float(
        np.max(
            np.linalg.norm(tangent[0] - tangent[1], axis=-1) / np.linalg.norm(tangent[0], axis=-1)
        )
    )
    extra_paths = []
    if args.history is not None:
        from check import paired_table
        from experiments.igrf.boundary_geometry import potential_boundary_modes
        from scripts.tools.check_igrf_source_solve import boundary_electric

        record = json.loads(args.history.with_suffix(".json").read_text())
        with args.history.open("rb") as stream:
            history_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            history_hash != record["sha256"]
            or hashlib.sha256(args.geometry.read_bytes()).hexdigest()
            != record["provenance"][str(args.geometry)]
        ):
            parser.error(
                "The free-potential control requires the unchanged history and original geometry."
            )
        with np.load(args.history) as saved:
            trial = {
                k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")
            }
            amplitudes = np.column_stack((saved["state"].T, saved["rate"].T))[
                : int(trial["upper_interface_start"])
            ]
        angles = np.array([0.0025, 0.00125, 0.000625, 0.0003125, 0.00015625, 0.000078125])
        v = np.arange(128) * 2 * np.pi / 128
        controls = []
        for name, g in (("original", geometry), ("shared_derivative", new)):
            table, _ = paired_table(g, angles, v, lower=True)
            load = np.empty((len(table["points"]), 3, amplitudes.shape[1]))
            for start in range(0, len(load), 128):
                part = {k: value[start : start + 128] for k, value in table.items()}
                load[start : start + 128] = potential_boundary_modes(
                    trial, g, part, trial["projection"], lower=True, amplitudes=amplitudes
                )
            electric = boundary_electric(field, table["points"], load, sheet_current=load)[
                1
            ].reshape(2, 2, len(angles), len(v), 3, -1)
            labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
            _, J = tube_jacobian(g["cap"], labels)
            t = J[:, 1] / np.linalg.norm(J[:, 1], axis=-1)[..., None]
            jump = np.einsum("vlc,lavcf->lavf", t, electric[1] - electric[0])
            controls.append(
                dict(
                    geometry=name,
                    jump=jump.tolist(),
                    maximum_by_leg_angle_field=np.max(abs(jump), axis=2).tolist(),
                )
            )
        report["free_potential_control"] = dict(
            scope="Only the free-potential component at fixed amplitudes; no mixed-geometry trajectory is accepted.",
            history_sha256=history_hash,
            angles=angles.tolist(),
            results=controls,
        )
        extra_paths = [
            args.history,
            args.history.with_suffix(".json"),
            Path(__file__).with_name("check.py"),
        ]
    report["provenance"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in extra_paths
        + [
            args.geometry,
            args.output.with_suffix(".npz"),
            Path(__file__),
            Path("scripts/tools/check_igrf_tube_field.py"),
            Path("scripts/tools/check_igrf_currents.py"),
        ]
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("provenance", "volume_geometry_checks", "scope", "free_potential_control")
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
