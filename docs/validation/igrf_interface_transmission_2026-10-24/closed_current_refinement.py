"""Refine closed FACs in an existing direct-source steady solve.

Keep both free-potential spaces, cap currents, separating sheets and
boundary laws fixed. New closed FACs follow both legs and have no upper
endpoint load. Integrate their lower Green fields at the parent's work
nodes; retain both Hall cross directions. Reuse the unchanged work
block, not an old trajectory or energy matrix. This is a steady spatial
convergence control, not acceptance of the dynamic model.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_geometry import lower_surface_jacobian, potential_work_moments
from kompe.constants import MU0
from scipy.linalg import cho_factor
from scripts.tools.check_igrf_currents import INNER
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import lower_current_potential
from steady_check import read_steady


def closed_degree_indices(h, degree):
    """Retain a nested closed FAC degree, preserving all other families.

    These are Legendre degrees in the field-line label, not spherical
    harmonic degrees or a radial conducting-field approximation. Only
    independent, pure high-degree closed columns may be removed; mixed
    coordinates would require a genuine subspace transformation.
    """
    raw = h["current_amplitudes"]
    width = 2 * int(h["current_longitude_degree"]) + 1
    closed = (int(h["current_degree"]) + 1) * width
    support = np.any(raw[:closed].reshape(-1, width, raw.shape[1]) != 0, axis=(1, 2))
    actual = int(np.flatnonzero(support)[-1])
    if not 0 <= degree <= actual:
        raise ValueError(f"Closed degree must be between 0 and the retained degree {actual}.")
    stop = (degree + 1) * width
    removed = np.flatnonzero(np.any(raw[stop:closed] != 0, axis=0))
    if np.any(raw[:stop, removed] != 0) or np.any(raw[closed:, removed] != 0):
        raise ValueError("High closed degrees are mixed with retained current families.")
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    keep = np.ones(len(h["steady"]), dtype=bool)
    keep[first + removed] = False
    return np.flatnonzero(keep)


def added_closed_modes(h, degree):
    """Add Legendre/Fourier modes beyond the actual closed support.

    current_degree describes padded storage, not the retained degree.
    New columns precede cap columns, preserving their physical order.
    """
    raw = h["current_amplitudes"]
    width = 2 * int(h["current_longitude_degree"]) + 1
    stored_degree = int(h["current_degree"])
    closed = raw[: (stored_degree + 1) * width].reshape(stored_degree + 1, width, -1)
    previous = int(np.flatnonzero(np.any(closed != 0, axis=(1, 2)))[-1])
    if not previous < degree <= stored_degree:
        raise ValueError("Refine beyond the retained degree and within the existing storage.")
    rows = np.arange((previous + 1) * width, (degree + 1) * width)
    added = np.zeros((len(raw), len(rows)))
    added[rows, np.arange(len(rows))] = 1
    insertion = raw.shape[1] - 2 * h["cap_coordinates"].shape[1]
    return added, insertion, previous


def lower_cross_work(h, geometry, table, old_current, added_current, field):
    """D_old,new, D_new,old and D_new,new with the full Hall law.

    R.T K = 2 R_sym K - R K. The antisymmetric Hall contribution must
    not be transposed as though the whole physical work were symmetric.
    Batch potential moments before applying their large coordinate map.
    """
    _, electric, drive = boundary_electric(
        field, table["points"], added_current, sheet_current=added_current
    )
    n = table["points"] / INNER
    B = field(table["points"])[0]
    direction = B / np.linalg.norm(B, axis=1)[:, None]
    sigmaP, sigmaH = 5 * (1 + 0.2 * n[:, 2]), 3 * (1 + 0.1 * n[:, 0])
    etaP = sigmaP / (sigmaP**2 + sigmaH**2)
    perpendicular = np.cross(
        direction[..., None], np.cross(added_current, direction[..., None], axis=1), axis=1
    )
    symmetric = etaP[:, None, None] * perpendicular / (MU0 * REFERENCE_RADIUS_M)
    transpose_electric = 2 * symmetric - electric
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    forward = np.zeros((len(h["steady"]), added_current.shape[-1]))
    reverse = np.zeros_like(forward)
    for output, value in ((forward, electric), (reverse, transpose_electric)):
        output[:lc] = potential_work_moments(
            trial, geometry, table, trial["projection"], value, lower=True
        )
        output[first:] = np.einsum(
            "pci,pcj,p->ij", old_current, value, table["weights"], optimize=True
        )
    diagonal = np.einsum("pci,pcj,p->ij", added_current, electric, table["weights"], optimize=True)
    forcing = np.einsum("pci,pc,p->i", added_current, drive, table["weights"])
    return forward, reverse.T, diagonal, forcing


def main():
    """Prepare source blocks, assemble cross work and re-solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prepare", type=int, nargs="+", help="Prepare only these longitude indices."
    )
    args = parser.parse_args()
    started = perf_counter()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    h, geometry, parent = read_steady(args.steady)
    if str(h["lower_source_representation"]) != "direct-green":
        raise ValueError("This refinement requires direct Green sources.")
    added, current_insertion, previous = added_closed_modes(h, args.degree)
    parts = args.steady.with_suffix(".parts")
    inputs = parts / "inputs.json"
    parent_manifest = json.loads(inputs.read_text())
    if parent_manifest["options"] != parent["options"]:
        raise ValueError("The parent work rule does not match its source cache.")
    longitudes = parent["options"]["longitudes"]
    source_order = parent["options"]["source_order"]
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        inputs,
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(potential_work_moments.__code__.co_filename),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        *(parts / f"lower-{i:03d}.npz" for i in range(longitudes)),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = dict(degree=args.degree, steady=str(args.steady), source_order=source_order)
    manifest = dict(options=options, provenance=provenance)
    checkpoint = args.output.with_suffix(".parts")
    checkpoint.mkdir(exist_ok=True)
    metadata = checkpoint / "inputs.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != manifest:
            raise ValueError("Checkpoint inputs changed; use a fresh output path.")
    elif any(checkpoint.iterdir()):
        raise ValueError("Checkpoint exists without its manifest.")
    else:
        metadata.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.prepare is not None and any(i < 0 or i >= longitudes for i in args.prepare):
        raise ValueError("Preparation index is outside the parent's longitude rule.")
    field = igrf_snapshot()
    forward = np.zeros((len(h["steady"]), added.shape[1]))
    reverse, diagonal = np.zeros(forward.T.shape), np.zeros((added.shape[1], added.shape[1]))
    forcing = np.zeros(added.shape[1])
    indices = range(longitudes) if args.prepare is None else args.prepare
    for i in indices:
        with np.load(parts / f"lower-{i:03d}.npz") as saved:
            table = {k: saved[k] for k in ("points", "labels", "weights", "region", "leg")}
            old_current = saved["current_gradients"].copy()
            base = h["coordinates"].shape[1]
            old_current[..., :base] += np.cross(
                table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
            )
            if "closed_log_amplitudes" in h:
                old_current = np.concatenate((old_current, saved["log_current"]), axis=-1)
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        path = checkpoint / f"lower-{i:03d}.npz"
        if not path.exists():
            _, current = lower_current_potential(
                geometry,
                table,
                added,
                order=source_order,
                radial_degree=int(h["current_degree"]),
                longitude_degree=int(h["current_longitude_degree"]),
            )
            a, b, c, f = lower_cross_work(h, geometry, table, old_current, current, field)
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(pending, current=current, forward=a, reverse=b, diagonal=c, f=f)
            pending.replace(path)
        with np.load(path) as saved:
            forward += saved["forward"]
            reverse += saved["reverse"]
            diagonal += saved["diagonal"]
            forcing += saved["f"]
        print(
            "Closed-current work",
            i + 1,
            "/",
            longitudes,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    if args.prepare is not None:
        return
    lc = int(h["trial_upper_interface_start"])
    insertion = lc + h["trial_upper_potential_coordinates"].shape[-1] + current_insertion
    count = added.shape[1]
    old_indices = np.r_[np.arange(insertion), np.arange(insertion, len(forward)) + count]
    new_indices = insertion + np.arange(count)
    D, f = np.zeros((len(forward) + count, len(forward) + count)), np.zeros(len(forward) + count)
    with np.load(args.steady) as saved:
        D[np.ix_(old_indices, old_indices)] = saved["D"]
        f[old_indices] = saved["f"]
    D[np.ix_(old_indices, new_indices)] = forward
    D[np.ix_(new_indices, old_indices)] = reverse
    D[np.ix_(new_indices, new_indices)] = diagonal
    f[new_indices] = forcing
    scale = np.sqrt(np.diag(D))
    scaled = D / (scale[:, None] * scale[None, :])
    cho_factor((scaled + scaled.T) / 2)
    steady = np.linalg.solve(scaled, -f / scale) / scale
    raw = h["current_amplitudes"]
    h["current_amplitudes"] = np.column_stack(
        (raw[:, :current_insertion], added, raw[:, current_insertion:])
    )
    h.update(D=D, f=f, steady=steady)
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed during refinement: {path}")
    np.savez_compressed(args.output, **h)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options=options,
        geometry=parent["geometry"],
        physical_options=parent.get("physical_options", {}),
        parent_steady_sha256=parent["sha256"],
        previous_closed_degree=previous,
        closed_degree=args.degree,
        new_current_coordinates=count,
        dimension=len(steady),
        scaled_symmetric_work_cholesky=True,
        relative_steady_residual=float(
            np.linalg.norm((D @ steady + f) / scale) / np.linalg.norm(f / scale)
        ),
        lower_source_representation="direct-green",
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        provenance=provenance,
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "provenance"}, indent=2))


if __name__ == "__main__":
    main()
