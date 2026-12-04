"""Steady A/B: replace closed FAC work by a mapped-E least-squares fit.

No added state, smoothing or penalty. Eliminate all unchanged work
rows first, so every trial correction already satisfies them. Fit the
total ideal field on both ends of each closed line, in the physical
area norm. Entire longitude strips are withheld; no observation ring
or external voltage reference enters this fit.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from lower_longitude_refinement import lower_source_layout
from lower_work_fields import digest, lower_current_samples
from scipy.linalg import lstsq, solve
from scripts.tools.check_igrf_source_solve import boundary_electric
from steady_check import INNER, igrf_snapshot, read_steady


def closed_coordinates(h, first):
    """Extract the closed monopole hidden by the net-current QR.

    Rotating these coordinates does not change the trial. It lets us
    replace just the physical closed-current test rows, rather than
    accidentally replacing a mixture of cap, sheet and closed tests.
    """
    raw = h["current_amplitudes"]
    stop = (int(h["current_degree"]) + 1) * (2 * int(h["current_longitude_degree"]) + 1)
    closed = np.any(raw[:stop] != 0, axis=0)
    other = np.any(raw[stop:] != 0, axis=0)
    pure = np.flatnonzero(closed & ~other)
    mixed = np.flatnonzero(closed & other)
    np.testing.assert_array_equal(raw[1:stop, mixed], 0)
    q = raw[0, mixed]
    Q = np.linalg.qr(q[:, None], mode="complete")[0]
    np.testing.assert_allclose(raw[stop:, mixed] @ Q[:, 0], 0, atol=1e-13)
    np.testing.assert_allclose(h["lifting"][:, mixed] @ Q[:, 0], 0, atol=1e-13)
    logs = np.arange(first + raw.shape[1], len(h["steady"]))
    if len(logs) != h["closed_log_amplitudes"].shape[1]:
        raise ValueError("Unknown trailing state families.")
    return np.r_[first + pure, first + mixed[0], logs], first + mixed, Q


def admissible_responses(D, closed, mixed, Q):
    """Return physical responses that preserve retained work rows."""
    rotated = D.copy()
    rotated[:, mixed] = rotated[:, mixed] @ Q
    rotated[mixed] = Q.T @ rotated[mixed]
    scale = np.sqrt(np.diag(rotated))
    keep = np.setdiff1d(np.arange(len(D)), closed)
    A = rotated[np.ix_(keep, keep)] / scale[keep, None] / scale[keep]
    rhs = -rotated[np.ix_(keep, closed)] / scale[keep, None] / scale[closed]
    T = np.zeros((len(D), len(closed)))
    T[keep] = solve(A, rhs) / scale[keep, None]
    T[closed, np.arange(len(closed))] = 1 / scale[closed]
    T[mixed] = Q @ T[mixed]
    return T, scale, keep


def physical_residual(J, b, weights, E):
    """Minimum area-weighted correction of the two physical E fields.

    Equal covectors require J_N E_N - J_S E_S = 0. A correction
    must be perpendicular to B at each end. Project the weighted
    pair onto the two constraint normals in that four-dimensional
    ideal-field space. Neither Br nor an apex-coordinate norm enters.
    Axes start with (leg, point). The final E axis batches states.
    """
    projected = J - np.einsum("lpac,lpc->lpa", J, b)[..., None] * b[:, :, None, :]
    C = np.concatenate(
        (
            projected[0] / np.sqrt(weights[0])[:, None, None],
            -projected[1] / np.sqrt(weights[1])[:, None, None],
        ),
        axis=-1,
    )
    C /= np.linalg.norm(C, axis=-1, keepdims=True)
    _, s, Vh = np.linalg.svd(C, full_matrices=False)
    if np.any(s[:, -1] <= 6 * np.finfo(float).eps * s[:, 0]):
        raise ArithmeticError("The interior paired covectors lost rank.")
    y = np.concatenate(
        (np.sqrt(weights[0])[:, None, None] * E[0], np.sqrt(weights[1])[:, None, None] * E[1]),
        axis=1,
    )
    return Vh @ y


def main():
    """Fit two complementary folds; record original work and fields."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(exist_ok=False)
    h, geometry, parent = read_steady(args.steady)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    parts = args.steady.with_suffix(".parts")
    source = Path(json.loads((parts / "inputs.json").read_text())["options"]["current_source"])
    base, lineage, old, new, _ = lower_source_layout(source, h, parent)
    closed, mixed, Q = closed_coordinates(h, first)
    with np.load(args.steady) as z:
        D, f = z["D"], z["f"]
    A = h["steady"]
    T, scale, keep = admissible_responses(D, closed, mixed, Q)
    amplitudes = np.column_stack((A, T))
    field = igrf_snapshot()
    nlon = parent["work_rule"]["longitudes"]

    def fields(i, amps, free, *, only_closed):
        table, currents, extra = lower_current_samples(base, lineage, parts, parent, i)
        take = table["region"] == 0 if only_closed else slice(None)
        table = {k: v[take] for k, v in table.items()}
        K = currents[take] @ amps[first + old] + extra[take] @ amps[first + new]
        _, grad = lower_potential_traces(
            trial, geometry, table, trial["projection"], coefficients=free, include_scalar=False
        )
        K += np.cross(table["points"][..., None] / INNER, grad, axis=1)
        _, E, drive = boundary_electric(field, table["points"], K, sheet_current=K)
        np.testing.assert_array_equal(drive, 0)
        return table, E

    free = lower_potential_coefficients(trial, trial["projection"], amplitudes[:lower])

    def strip(i):
        tab, E = fields(i, amplitudes, free, only_closed=True)
        n, s = tab["leg"] == 0, tab["leg"] == 1
        np.testing.assert_array_equal(tab["labels"][n], tab["labels"][s])
        b = field(tab["points"])[0]
        b /= np.linalg.norm(b, axis=1, keepdims=True)

        def pair(a):
            return np.stack((a[n], a[s]))

        return physical_residual(
            pair(tab["surface_jacobian"]), pair(b), pair(tab["weights"]), pair(E)
        ).reshape(-1, len(closed) + 1)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        strips = np.stack(list(pool.map(strip, range(nlon))))
    print("Prepared closed-line response", strips.shape, flush=True)
    states = [A]
    records = []
    for fold in (0, 1):
        train = strips[fold::2].reshape(-1, len(closed) + 1)
        fit, y = train[:, 1:], -train[:, 0]
        norm = np.linalg.norm(fit, axis=0)
        dy, _, rank, singular = lstsq(fit / norm, y, lapack_driver="gelsd")
        if rank != len(closed):
            raise ArithmeticError(
                f"Mapped-E fit rank {rank}, expected {len(closed)}; no truncation permitted."
            )
        dy /= norm
        states.append(A + T @ dy)
        record = dict(rank=int(rank), condition=float(singular[0] / singular[-1]))
        for label, data in (
            ("fit", train),
            ("holdout", strips[1 - fold :: 2].reshape(train.shape)),
        ):
            record[label + "_relative_to_A"] = float(
                np.linalg.norm(data[:, 0] + data[:, 1:] @ dy) / np.linalg.norm(data[:, 0])
            )
        records.append(record)
    states = np.column_stack(states)
    residual = D @ states + f[:, None]
    total_work = np.sum(states * residual, axis=0)
    drive_work = f @ states
    residual[mixed] = Q.T @ residual[mixed]
    residual /= scale[:, None]
    force = f.copy()
    force[mixed] = Q.T @ force[mixed]
    denom = np.linalg.norm(force / scale)
    np.savez_compressed(
        directory / "states.npz", states=states, scaled_work_residual=residual, closed=closed
    )
    free = lower_potential_coefficients(trial, trial["projection"], states[:lower])

    def sample(i):
        table, E = fields(i, states, free, only_closed=False)
        return {**{k: table[k] for k in ("labels", "region", "leg")}, "electric": E}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        blocks = list(pool.map(sample, range(nlon)))
    surface = directory / "surface.npz"
    np.savez_compressed(surface, **{k: np.stack([b[k] for b in blocks]) for k in blocks[0]})
    report = dict(
        scope=__doc__,
        cases=["A-work", "B-even", "B-odd"],
        n_coordinates=len(A),
        closed_fit_coordinates=len(closed),
        folds=records,
        steady=str(args.steady),
        reference_sha256=parent["sha256"],
        geometry=parent["geometry"],
        geometry_sha256=parent["provenance"][parent["geometry"]],
        work_rule=parent["work_rule"],
        surface_sha256=digest(surface),
        states_sha256=digest(directory / "states.npz"),
        retained_relative_residual=(np.linalg.norm(residual[keep], axis=0) / denom).tolist(),
        omitted_relative_residual=(np.linalg.norm(residual[closed], axis=0) / denom).tolist(),
        normalized_steady_power=(
            total_work / (abs(total_work - drive_work) + abs(drive_work))
        ).tolist(),
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    (directory / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved direct-conjugacy controls", records, flush=True)


if __name__ == "__main__":
    main()
