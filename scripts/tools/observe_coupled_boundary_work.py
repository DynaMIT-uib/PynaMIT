"""Integrate boundary work over a saved coupled IGRF trajectory.

Measure K.E on the lower sphere and g.E on the upper sphere. The
affine drive is part of E. Integrate their quadratic time dependence
on the actual reduced exponential, not a line between output times.
No magnetic energy or evolution work matrix supplies the power.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.linalg import expm, solve
from scripts.tools.check_coupled_flux_change import mean_boundary_sources
from scripts.tools.observe_coupled_fields import (
    boundary_fields,
    boundary_quadrature,
    igrf_snapshot,
    load_tube_geometry,
    read_arrays,
)


def quadratic_time_moment(generator, initial, dt):
    """Integrate c c.T for c'=A c, including a constant drive.

    The upper-right block of the short-time exponential, times P.T,
    gives the integral for one subinterval (P=exp(h A)). Double its
    duration by adding the propagated integral. This needs no inverse
    of A and never exponentiates a stiff *backward* mode over the run.
    """
    n = len(initial)
    doublings = int(np.ceil(np.log2(max(1.0, dt * np.linalg.norm(generator, 1)))))
    h = dt * 2.0**-doublings
    block = np.zeros((2 * n, 2 * n))
    block[:n, :n], block[n:, n:] = generator, -generator.T
    block[:n, n:] = np.outer(initial, initial)
    step = expm(h * block)
    P = step[:n, :n]
    moment = step[:n, n:] @ P.T
    for _ in range(doublings):
        moment += P @ moment @ P.T
        P = P @ P
    return moment


def boundary_work_gram(native, report, geometry, field, drive, *, upper, order, longitudes):
    """Integrate J_i.E_j over the physical surface."""
    n = len(drive)
    work = np.zeros((n, n))
    for table, area in boundary_quadrature(
        report["options"], geometry, upper=upper, order=order, longitudes=longitudes
    ):
        J, E, _ = boundary_fields(
            native, report["options"], table, upper=upper, field=field, drive_scale=drive
        )
        work += J[..., :n].reshape(-1, n).T @ (area[:, None, None] * E[..., :n]).reshape(-1, n)
    return work


def main():
    """Save signed physical work on every interval of one trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument(
        "--surface-rule",
        metavar=("ORDER", "LONGITUDES"),
        type=int,
        nargs=2,
        action="append",
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh observation filename.")
    provenance = {}
    saved, report = read_arrays(args.trajectory, provenance)
    parts = args.trajectory.parent
    manifest = parts / "inputs.json"
    geometry_path = Path(report["geometry"])
    for path in (
        Path(__file__),
        manifest,
        geometry_path,
        Path(mean_boundary_sources.__code__.co_filename),
        Path(boundary_fields.__code__.co_filename),
        Path(igrf_snapshot.__code__.co_filename),
    ):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        raise ValueError("Changed physical geometry.")
    steady_path = Path(json.loads(manifest.read_text())["solve"]).with_suffix(".npz")
    seed, steady = read_arrays(steady_path, provenance)
    if steady["sha256"] != report["provenance"][str(steady_path)]:
        raise ValueError("Different steady initialization.")
    n = report["dimension"]
    directions = [
        read_arrays(parts / f"direction-{k:03d}.npz", provenance)[0] for k in range(1, n + 1)
    ]
    V, HV, WV = (np.column_stack([d[k] for d in directions]) for k in ("V", "HV", "WV"))
    A = -solve(V.T @ HV, V.T @ WV)
    del HV, WV, directions
    gamma, scale = report["controls"]["drive_scale"], seed["scale"]
    z0 = (scale[:, None] * V).T @ (scale * ((1 - gamma) * seed["state"]))
    # c=(1,z-z0) so the physical state is x(0)+V@(z-z0). Only the
    # first electric field column carries the external post-step drive.
    G = np.zeros((n + 1, n + 1))
    G[1:, 0], G[1:, 1:] = A @ z0, A
    initial = np.eye(1, n + 1).ravel()
    time = saved["times"]
    c = np.column_stack([expm(t * G) @ initial for t in time])
    states = np.column_stack((saved["state"][:, 0], V))
    replay = np.linalg.norm(scale[:, None] * (states @ c - saved["state"]), axis=0)
    replay /= np.linalg.norm(scale[:, None] * saved["state"], axis=0)
    if np.max(replay) > 1e-9:
        raise ArithmeticError("Exponential does not reproduce the saved trajectory.")
    moments = np.stack(
        [
            quadratic_time_moment(G, start, dt)
            for start, dt in zip(c.T[:-1], np.diff(time), strict=True)
        ]
    )
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    # The shared native-source evaluator verifies its first value/rate
    # pair against the saved one. Rates never enter this work integral.
    rates = np.zeros_like(states)
    rates[:, 0] = saved["rate"][:, 0]
    native, errors = mean_boundary_sources(
        saved, report, states, rates, geometry, field, provenance
    )
    del states, rates
    unit = (
        report["units"]["magnetic_scale_T"] ** 2 * report["units"]["reference_radius_m"] ** 3 / MU0
    )
    controls = []
    for order, longitudes in args.surface_rule:
        gram = unit * np.stack(
            [
                boundary_work_gram(
                    native,
                    report,
                    geometry,
                    field,
                    gamma * initial,
                    upper=upper,
                    order=order,
                    longitudes=longitudes,
                )
                for upper in (False, True)
            ]
        )
        work = np.einsum("sij,kij->sk", gram, moments)
        power = np.einsum("ik,sij,jk->sk", c, gram, c)
        controls.append(
            dict(
                surface_rule=[order, longitudes],
                work_J=work.tolist(),
                power_W=power.tolist(),
                power_minus_saved_W=(power - unit * saved["boundary_power"]).tolist(),
            )
        )
        print("Boundary work [J], lower/upper:", work.tolist(), flush=True)
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        times_s=time.tolist(),
        sphere_order=["lower outward from storage", "upper including affine drive"],
        endpoint_relative_replay=replay.tolist(),
        native_source_replay=errors,
        controls=controls,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
