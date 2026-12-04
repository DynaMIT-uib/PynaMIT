"""Test resolved surface Faraday against the full spatial work equation.

Keep the observed magnetic rates and endpoint changes. Reevaluate both
electric loads at a state satisfying the spatial equation at that rate.
No voltage or observed magnetic flux is used to choose this state.
It is a diagnostic, not a replacement trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import qr, solve, solve_triangular
from scripts.tools.check_coupled_flux_change import interval_means, mean_boundary_sources
from scripts.tools.observe_resolved_faraday import (
    SHBasis,
    boundary_observations,
    igrf_snapshot,
    load_tube_geometry,
    read_arrays,
)


def state_at_fixed_rate(work, mass_rate):
    """Solve W V a = -H dx/dt on all work rows by pivoted QR.

    The columns of W V may have very different scales. QR with pivoting
    only reorders columns. It does not discard a direction.
    Out-of-span work remains in the reported full-row residual.
    """
    scale = np.linalg.norm(work, axis=0)
    if np.any(scale == 0):
        raise ValueError("The spatial work test contains a zero direction.")
    Q, R, perm = qr(work / scale, mode="economic", pivoting=True)
    if np.min(abs(R.diagonal())) <= np.finfo(R.dtype).eps * max(R.shape) * abs(R).max():
        raise ValueError("The spatial work test has numerically dependent directions.")
    a = np.empty((len(perm), mass_rate.shape[1]))
    a[perm] = solve_triangular(R, -(Q.T @ mass_rate))
    return a / scale[:, None]


def physical_rate_pairs(run, saved, report, provenance):
    """Return both states at a shared physical rate."""
    manifest = run.parent / "inputs.json"
    provenance[str(manifest)] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    seed_path = Path(json.loads(manifest.read_text())["solve"]).with_suffix(".npz")
    seed, meta = read_arrays(seed_path, provenance)
    if meta["sha256"] != report["provenance"][str(seed_path)]:
        raise ValueError("The saved trajectory uses a different steady state.")
    n = report["dimension"]
    columns = []
    # Inverse Arnoldi supplies W^-1 H V_n in span(V_1,...,V_{n+1}).
    for j in range(1, n + 2):
        col, info = read_arrays(run.parent / f"direction-{j:03d}.npz", provenance)
        if j != info["dimension"]:
            raise ValueError("A response direction is out of sequence.")
        columns.append(col)
    V, H, W = (np.column_stack([col[k] for col in columns]) for k in ("V", "HV", "WV"))
    del columns
    gamma, scale = report["controls"]["drive_scale"], seed["scale"]
    centre = gamma * seed["state"][:, None]
    t = saved["times"]
    G = -solve(V[:, :n].T @ H[:, :n], V[:, :n].T @ W[:, :n])
    scaled_basis = scale[:, None] * V
    np.testing.assert_allclose(scaled_basis.T @ scaled_basis, np.eye(n + 1), atol=1e-10)
    first = scaled_basis[:, :n].T @ (scale * (saved["state"][:, 0] - centre[:, 0]))
    ends, means = interval_means(G, first, t)
    replay = scale[:, None] * (centre + V[:, :n] @ ends - saved["state"])
    relative = np.linalg.norm(replay, axis=0) / np.linalg.norm(
        scale[:, None] * saved["state"], axis=0
    )
    if relative.max() > 1e-9:
        raise ArithmeticError("The exponential does not reproduce the stored history.")

    # Use the actual increment for the interval-mean rate. It is not
    # a finite-difference estimate of a rate at an endpoint.
    actual = np.column_stack((saved["state"], centre + V[:, :n] @ means))
    rate = np.column_stack((saved["rate"], np.diff(saved["state"]) / np.diff(t)))
    rate_coordinates = scaled_basis[:, :n].T @ (scale[:, None] * rate)
    H /= scale[:, None]
    W /= scale[:, None]
    magnetic_work = H[:, :n] @ rate_coordinates
    coeff = state_at_fixed_rate(W, magnetic_work)
    compatible = centre + V @ coeff
    # Keep the residual of the common steady reference.
    steady_coordinate = scaled_basis[:, 0] @ (scale * seed["state"])
    steady_work = W[:, 0] * steady_coordinate + seed["forcing"] / scale
    work_defect = magnetic_work + gamma * steady_work[:, None]
    residual = [
        np.linalg.norm(work_defect + load, axis=0)
        for load in (W[:, :n] @ np.column_stack((ends, means)), W @ coeff)
    ]
    return (
        actual,
        compatible,
        rate,
        dict(
            state_replay=relative.tolist(),
            raw_work_norm=residual[0].tolist(),
            compatible_work_norm=residual[1].tolist(),
            drive_step_norm=float(abs(1 - gamma) * np.linalg.norm(seed["forcing"] / scale)),
        ),
    )


def main():
    """Compare independent magnetic and electric spherical harmonics."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectory", "instantaneous", "intervals", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--surface-rule", type=int, nargs=2, action="append", required=True)
    args = parser.parse_args()
    binary = args.output.with_suffix(".npz")
    if args.output.suffix != ".json" or args.output.exists() or binary.exists():
        parser.error("Choose a new JSON result and companion NPZ.")

    provenance = {}
    saved, tr = read_arrays(args.trajectory.with_suffix(".npz"), provenance)
    snap, sr = read_arrays(args.instantaneous.with_suffix(".npz"), provenance)
    flux, fr = read_arrays(args.intervals.with_suffix(".npz"), provenance)
    t = saved["times"]
    cols = [i for i, c in enumerate(sr["columns"]) if c["sha256"] == tr["sha256"]]
    np.testing.assert_array_equal([sr["columns"][i]["time_s"] for i in cols], t)
    np.testing.assert_array_equal(fr["times_s"], t)
    np.testing.assert_array_equal(snap["degrees"], flux["degrees"])
    np.testing.assert_array_equal(snap["orders"], flux["orders"])
    (case,) = (i for i, c in enumerate(fr["cases"]) if c["trajectory_sha256"] == tr["sha256"])
    width = len(t) - 1
    sl = slice(case * width, (case + 1) * width)

    # Choose the finest archived endpoint quadrature of each operand.
    def finest(prefix):
        return flux[
            max(
                (k for k in flux if k.startswith(prefix) and k.endswith("_T")),
                key=lambda k: int(k[len(prefix) : -2]),
            )
        ]

    B = np.concatenate(
        (snap["normal_rate"][..., cols], finest("normal_change_q")[..., sl]), axis=-1
    )
    old_curl = np.concatenate(
        (snap["curl"][..., cols], finest("integrated_curl_q")[..., sl]), axis=-1
    )
    degree = sr["options"]["degree"]
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    np.testing.assert_array_equal(ell, snap["degrees"])
    np.testing.assert_array_equal(basis.m, snap["orders"])
    geom = Path(tr["geometry"])
    provenance[str(geom)] = hashlib.sha256(geom.read_bytes()).hexdigest()
    if tr["provenance"][str(geom)] != provenance[str(geom)]:
        raise ValueError("The trajectory's geometry has changed.")
    geometry, field = load_tube_geometry(geom), igrf_snapshot()
    actual, compatible, rate, work = physical_rate_pairs(args.trajectory, saved, tr, provenance)
    states = np.column_stack((saved["state"][:, 0], actual, compatible))
    rates = np.column_stack((saved["rate"][:, 0], rate, rate))
    native, source_replay = mean_boundary_sources(
        saved, tr, states, rates, geometry, field, provenance
    )
    gamma = tr["controls"]["drive_scale"]
    drives = np.full(states.shape[1], gamma)
    del states, rates, rate, actual, compatible
    factor = tr["units"]["magnetic_scale_T"] * np.r_[np.ones(len(t)), np.diff(t)]
    payload = dict(degrees=ell, orders=np.asarray(basis.m), magnetic=B, archive_electric=old_curl)
    results = []

    def rms(x, cutoff):
        take = ell <= cutoff
        return np.sqrt(np.einsum("skf,k,skf->sf", x[:, take], 1 / (2 * ell[take] + 1), x[:, take]))

    for q, nv in args.surface_rule:
        _, curls = boundary_observations(
            native,
            tr["options"],
            geometry,
            basis,
            field=field,
            drives=drives,
            order=q,
            longitudes=nv,
        )
        orig, compat = (op * factor for op in np.split(curls[..., 1:], 2, axis=-1))
        payload[f"actual_electric_{q}_{nv}"] = orig
        payload[f"fixed_rate_electric_{q}_{nv}"] = compat
        for cutoff in (c for c in (24, 48, 80) if c <= degree):
            scale = rms(B, cutoff)
            raw, fixed = rms(B + orig, cutoff), rms(B + compat, cutoff)
            results.append(
                dict(
                    rule=[q, nv],
                    degree=cutoff,
                    magnetic_rms=(1e12 * scale).tolist(),
                    actual_defect=(1e12 * raw).tolist(),
                    compatible_defect=(1e12 * fixed).tolist(),
                    actual_percent=np.ma.divide(100 * raw, scale).tolist(),
                    compatible_percent=np.ma.divide(100 * fixed, scale).tolist(),
                    archive_electric_replay=(1e12 * rms(orig - old_curl, cutoff)).tolist(),
                )
            )
    np.savez_compressed(binary, **payload)
    with binary.open("rb") as f:
        binary_hash = hashlib.file_digest(f, "sha256").hexdigest()
    for func in (
        physical_rate_pairs,
        interval_means,
        mean_boundary_sources,
        boundary_observations,
    ):
        f = Path(func.__code__.co_filename)
        provenance[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        trajectory_sha256=tr["sha256"],
        geometry_sha256=provenance[str(geom)],
        times_s=t.tolist(),
        sides=["lower", "upper"],
        columns="pT/s at the saved instants, then pT of endpoint increment over each interval. The stored signed harmonic coefficients are SI.",
        spatial_work=work,
        source_replay=source_replay,
        bands=results,
        sha256=binary_hash,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
