"""Separate time-trial error from Faraday at fixed magnetic rate.

For the saved trajectory form r = H dx/dt + W x + f. Compute the
physical boundary voltage of a state increment satisfying W dx = -r
to measured accuracy, without using any Faraday observation. Adding
that voltage to the original loop defect tests the spatial equation
at fixed magnetic rate. This is not a new trajectory.

Inverse-work Arnoldi puts W^-1 H V_m in V_(m+1) in exact arithmetic.
Reuse the saved physical W products and measure the full remainder,
including the nonzero steady residual. Apply the same calculation to
the true interval means of the reduced exponential, not interpolated
time samples. Hall terms, both free potentials and FACs are retained.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import qr, solve, solve_triangular
from scripts.tools.check_coupled_flux_change import interval_means, mean_boundary_sources
from scripts.tools.observe_coupled_faraday import (
    boundary_fields,
    igrf_snapshot,
    load_tube_geometry,
    map_upper,
    observation_knots,
    patch_grid,
    read_arrays,
    ribbon_paths,
)


def step_work(V, HV, WV, scale, seed, steady_defect, gamma, times):
    """Full work equation on instantaneous and interval-mean fields."""
    generator = -solve(V.T @ HV, V.T @ WV)
    z0 = (scale[:, None] * V).T @ (scale * ((1 - gamma) * seed))
    endpoints, means = interval_means(generator, z0, times)
    z = np.column_stack((endpoints, means))
    dz = generator @ z
    r = HV @ dz + WV @ z + gamma * steady_defect[:, None]
    dr = HV @ (generator @ dz) + WV @ dz
    return z, dz, r, dr


def compatible_increments(V, HV, WV, extra, Wextra, scale, seed, steady_defect, gamma, times):
    """Cancel measured full work in the extended trial, never in E."""
    z, dz, r, dr = step_work(V, HV, WV, scale, seed, steady_defect, gamma, times)

    basis, work = np.column_stack((V, extra)), np.column_stack((WV, Wextra))
    columns = work / scale[:, None]
    norms = np.linalg.norm(columns, axis=0)
    Q, R, piv = qr(columns / norms, mode="economic", pivoting=True)
    # QR changes coordinates, not the physics or the number of modes.
    # Check the actual remaining full equation after the solve.
    rhs = -np.column_stack((r, dr)) / scale[:, None]
    coeff = np.empty((basis.shape[1], rhs.shape[1]))
    coeff[piv] = solve_triangular(R, Q.T @ rhs)
    coeff /= norms[:, None]
    c, dc = np.split(coeff, 2, axis=1)
    return dict(
        displacement=V @ z,
        rate=V @ dz,
        increment=basis @ c,
        increment_rate=basis @ dc,
        raw=r,
        remaining=r + work @ c,
        coefficients=c,
        scaled_work_condition=float(np.linalg.cond(R)),
    )


def loop_voltages(native, observation, report, geometry, field):
    """Integrate E.dx on the very same oriented physical perimeters."""
    options = report["options"]
    knots = observation_knots(options)
    channels = native["lower_scalar"].shape[-1]
    # First column replays the original post-step field at t=0.
    # All others are increments; there is no increment in the drive.
    drive = np.r_[report["controls"]["drive_scale"], np.zeros(channels - 1)]
    unit = report["units"]["magnetic_scale_T"] * report["units"]["reference_radius_m"] ** 2
    result = []
    original_order = max(observation["options"]["orders"])
    flux_order = max(observation["options"]["flux_orders"])
    for kind, items in (("patch", observation["patches"]), ("ribbon", observation["ribbons"])):
        for item in items:
            if item["order"] != original_order or item["flux_order"] != flux_order:
                continue
            if kind == "patch":
                half = observation["options"]["longitude_width"] / 2
                lo, hi = item["longitude"] - half, item["longitude"] + half
                table, dl, incidence, _ = patch_grid(
                    geometry,
                    item["leg"],
                    item["apex_bounds"],
                    (lo, hi),
                    knots,
                    order=original_order,
                )
                if item["upper"]:
                    table, dl = map_upper(geometry, table, dl)
                arcs = [(item["upper"], table, dl * incidence[:, :1])]
                key = [item[k] for k in ("upper", "leg", "longitude", "apex_bounds")]
                reference = item["electric_circulation_V"][0]
            else:
                key = [
                    item[k]
                    for k in (
                        "region",
                        "leg",
                        "direction",
                        "longitude",
                        "apex_bounds",
                        "longitude_bounds",
                    )
                ]
                arcs, _, _, _ = ribbon_paths(
                    geometry, key[0], key[1], key[4], key[5], knots, order=original_order
                )
                reference = item["electric_voltage_V"][0]
            volts = np.zeros(channels)
            for upper, table, dl in arcs:
                _, E, _ = boundary_fields(
                    native, options, table, upper=upper, field=field, drive_scale=drive
                )
                volts += unit * np.einsum("pc,pcf->f", dl, E[..., :channels])
            np.testing.assert_allclose(volts[0], reference, rtol=1e-10, atol=4e-10)
            nt = len(observation["times_s"])
            result.append(
                dict(
                    kind=kind,
                    path=key,
                    replay_error_V=volts[0] - reference,
                    increment_V=volts[1 : nt + 1].tolist(),
                    increment_integral_Wb=(
                        np.diff(observation["times_s"]) * volts[nt + 1 :]
                    ).tolist(),
                )
            )
    return result


def main():
    """Measure the fixed-rate work increment on actual loops."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--faraday", type=Path, required=True)
    parser.add_argument(
        "--direct",
        type=Path,
        help="Independent W inverse at the same initial rate, instead of a next Arnoldi vector",
    )
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists() or a.output.suffix != ".json":
        parser.error("Preserve earlier results; supply a new JSON output.")
    provenance = {}

    def metadata(path):
        data = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    saved, tr = read_arrays(a.trajectory, provenance)
    obs = metadata(a.faraday)
    if obs["trajectory_sha256"] != tr["sha256"]:
        raise ValueError("The loops must belong to this trajectory.")
    np.testing.assert_array_equal(saved["times"], obs["times_s"])
    parts = a.trajectory.parent
    init = Path(metadata(parts / "inputs.json")["solve"]).with_suffix(".npz")
    seed, _ = read_arrays(init, provenance)
    m = tr["dimension"]
    fields = [
        read_arrays(parts / f"direction-{i:03d}.npz", provenance)[0] for i in range(1, m + 1)
    ]
    V, HV, WV = (np.column_stack([col[k] for col in fields]) for k in ("V", "HV", "WV"))
    del fields
    if a.direct:
        rec = metadata(a.direct)
        with a.direct.with_suffix(".npz").open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if rec["original_trajectory_sha256"] != tr["sha256"] or rec["array_sha256"] != actual:
            raise ValueError("Independent work increment and trajectory do not match.")
        provenance[str(a.direct.with_suffix(".npz"))] = actual
        with np.load(a.direct.with_suffix(".npz")) as f:
            extra = f["delta_state"]
            Wextra = f["compatible_work_defect"] - f["original_work_defect"]
    else:
        cols, _ = read_arrays(parts / f"direction-{m + 1:03d}.npz", provenance)
        extra, Wextra = cols["V"], cols["WV"]
    gamma, scale = tr["controls"]["drive_scale"], seed["scale"]
    times = saved["times"]
    result = compatible_increments(
        V, HV, WV, extra, Wextra, scale, seed["state"], seed["residual"], gamma, times
    )
    nt = len(times)
    for got, want in (
        (result["displacement"][:, :nt] + gamma * seed["state"][:, None], saved["state"]),
        (result["rate"][:, :nt], saved["rate"]),
    ):
        error = np.linalg.norm(scale[:, None] * (got - want), axis=0)
        size = np.linalg.norm(scale[:, None] * want, axis=0)
        if np.any(error > 1.0e-10 * size):
            raise ArithmeticError("Failed to reproduce the saved physical trajectory.")
    g = Path(tr["geometry"])
    with g.open("rb") as stream:
        provenance[str(g)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        provenance[str(g)] != tr["provenance"][str(g)]
        or provenance[str(g)] != obs["provenance"][str(g)]
    ):
        raise ValueError("Changed trajectory or observation geometry.")
    norm = abs(1 - gamma) * np.linalg.norm(seed["forcing"] / scale)
    norms = {
        k: (np.linalg.norm(result[k] / scale[:, None], axis=0) / norm).tolist()
        for k in ("raw", "remaining")
    }
    print("Full work defects, before and after:", norms, flush=True)
    geometry, field = load_tube_geometry(g), igrf_snapshot()
    native, source_errors = mean_boundary_sources(
        saved,
        tr,
        np.column_stack((saved["state"][:, 0], result["increment"])),
        np.column_stack((saved["rate"][:, 0], result["increment_rate"])),
        geometry,
        field,
        provenance,
    )
    print("Reproduced both saved source fields", source_errors, flush=True)
    for fn in (
        main,
        mean_boundary_sources,
        loop_voltages,
        boundary_fields,
        patch_grid,
        ribbon_paths,
        interval_means,
    ):
        path = Path(fn.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = loop_voltages(native, obs, tr, geometry, field)
    a.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                trajectory_sha256=tr["sha256"],
                directions=m,
                times_s=times.tolist(),
                normalization="Euclidean norm after dividing work rows by their physical solver scales, relative to the drive change; not a voltage error bound.",
                work_relative=norms,
                scaled_work_condition=result["scaled_work_condition"],
                extended_state_coefficients=result["coefficients"].tolist(),
                source_replay=source_errors,
                rows=rows,
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
