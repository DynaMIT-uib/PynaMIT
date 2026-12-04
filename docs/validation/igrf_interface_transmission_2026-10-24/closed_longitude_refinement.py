"""Complete closed FAC longitude support without changing radial degree.

Retain every potential, cap current, separating sheet and logarithmic
FAC. New closed currents connect both ionospheres and have no upper
tangential load in the total-upper-potential coordinates. Compute both
Hall cross directions at the same work nodes and re-solve equilibrium.
No residual is fitted, filtered or used to construct the new modes.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_longitude_refinement import (
    extend_cap_currents,
    regional_source_block,
    regional_source_lineage,
)
from closed_current_refinement import lower_cross_work
from experiments.igrf.boundary_geometry import lower_surface_jacobian
from scipy.linalg import cho_factor
from scripts.tools.check_igrf_tube_field import lower_current_potential
from steady_check import igrf_snapshot, read_steady


def extend_closed_longitudes(h, longitude_degree):
    """Pad raw Fourier rows exactly and add the missing closed modes."""
    raw = h["current_amplitudes"]
    p, old_m = int(h["current_degree"]), int(h["current_longitude_degree"])
    old_width = 2 * old_m + 1
    old_size = (p + 1) * old_width
    closed = raw[:old_size].reshape(p + 1, old_width, -1)
    degree = int(np.flatnonzero(np.any(closed != 0, axis=(1, 2)))[-1])
    old_closed_m = (int(np.flatnonzero(np.any(closed != 0, axis=(0, 2)))[-1]) + 1) // 2
    if longitude_degree <= old_closed_m:
        raise ValueError("The new closed longitude degree must add modes.")
    m = max(old_m, longitude_degree)
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    padded = np.zeros((3 * size + 2 * width, raw.shape[1]))
    padded[: 3 * size].reshape(3, p + 1, width, -1)[:, :, :old_width] = raw[
        : 3 * old_size
    ].reshape(3, p + 1, old_width, -1)
    padded[3 * size :].reshape(2, width, -1)[:, :old_width] = raw[3 * old_size :].reshape(
        2, old_width, -1
    )
    radial, angular = np.meshgrid(
        np.arange(degree + 1),
        np.arange(2 * old_closed_m + 1, 2 * longitude_degree + 1),
        indexing="ij",
    )
    rows = (radial * width + angular).ravel()
    extra = np.zeros((len(padded), len(rows)))
    extra[rows, np.arange(len(rows))] = 1
    insertion = raw.shape[1] - 2 * h["cap_coordinates"].shape[1]
    current = np.column_stack((padded[:, :insertion], extra, padded[:, insertion:]))
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    state_insertion = first + insertion
    kept = np.r_[
        np.arange(state_insertion), np.arange(state_insertion, len(h["steady"])) + len(rows)
    ]
    added = state_insertion + np.arange(len(rows))
    refined = dict(h, current_amplitudes=current, current_longitude_degree=np.array(m))
    return refined, extra, kept, added, degree, old_closed_m


def main():
    """Reuse exact source fields and solve the enlarged closed space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--regional-source",
        type=Path,
        required=True,
        help="Exact regional parent before the completed cap-longitude extension.",
    )
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prepare", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    base, _, base_report = read_steady(args.regional_source)
    if parent["parent_steady_sha256"] != base_report["sha256"]:
        parser.error("The supplied regional source is not this state's recorded parent.")
    if (
        parent["geometry"] != base_report["geometry"]
        or parent["work_rule"] != base_report["work_rule"]
    ):
        parser.error("Retained and added work must use identical geometry and quadrature.")
    reproduced, _, _, cap_kept, cap_added = extend_cap_currents(
        geometry, base, int(base["cap_degree"]), int(h["cap_longitude_degree"])
    )
    for key in ("current_amplitudes", "cap_coordinates", "closed_log_amplitudes", "lifting"):
        np.testing.assert_array_equal(reproduced[key], h[key])
    refined, extra, kept, added, degree, old_m = extend_closed_longitudes(h, args.longitude_degree)
    lineage = regional_source_lineage(base, base_report)
    rule = lineage["rule"]
    count = rule["longitudes"]
    indices = list(range(count)) if args.prepare is None else args.prepare
    if args.workers < 1 or any(i < 0 or i >= count for i in indices):
        parser.error("Invalid worker count or preparation indices.")
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    regular = h["current_amplitudes"].shape[1]
    padded_old = refined["current_amplitudes"][:, kept[first : first + regular] - first]
    # The cap extension's physical fields were not saved with its work
    # blocks. Reevaluate only those added cap fields, together with the
    # new closed fields. The older unit fields are hash-verified below.
    sources = np.column_stack((padded_old[:, cap_added - first], extra))
    ncap = len(cap_added)
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.regional_source,
        args.regional_source.with_suffix(".json"),
        Path(parent["geometry"]),
        *lineage["paths"],
        Path(__file__),
        Path(__file__).with_name("cap_longitude_refinement.py"),
        Path(__file__).with_name("closed_current_refinement.py"),
        Path(__file__).with_name("steady_check.py"),
        Path(lower_surface_jacobian.__code__.co_filename),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("prepare", "workers")
    }
    manifest = dict(options=options, provenance=provenance)
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("Changed preparation inputs; use a fresh output.")
    elif any(directory.iterdir()):
        parser.error("Unidentified source parts; use a fresh output.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    field, started = igrf_snapshot(), perf_counter()

    def integrate(i):
        path = directory / f"longitude-{i:03d}.npz"
        if path.exists():
            return
        table, old_base, digests = regional_source_block(base, lineage, i, lower=True)
        table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
        _, fields = lower_current_potential(
            geometry,
            table,
            sources,
            order=rule["source_order"],
            radial_degree=int(h["current_degree"]),
            longitude_degree=int(refined["current_longitude_degree"]),
        )
        old = np.zeros((*old_base.shape[:2], len(h["steady"]) - first))
        old[..., cap_kept[first:] - first] = old_base
        old[..., cap_added - first] = fields[..., :ncap]
        forward, reverse, diagonal, forcing = lower_cross_work(
            h, geometry, table, old, fields[..., ncap:], field
        )
        pending = path.with_suffix(".pending.npz")
        np.savez_compressed(
            pending,
            forward=forward,
            reverse=reverse,
            diagonal=diagonal,
            f=forcing,
            added_current=fields[..., ncap:],
            provenance=np.array(json.dumps(digests)),
        )
        pending.replace(path)
        print(
            "Closed longitude work",
            i + 1,
            "/",
            count,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(indices), args.workers):
            list(pool.map(integrate, indices[start : start + args.workers]))
    if args.prepare is not None:
        return
    size = len(kept) + len(added)
    D, f = np.zeros((size, size)), np.zeros(size)
    with np.load(args.steady) as saved:
        D[np.ix_(kept, kept)], f[kept] = saved["D"], saved["f"]
    for i in range(count):
        with np.load(directory / f"longitude-{i:03d}.npz") as saved:
            D[np.ix_(kept, added)] += saved["forward"]
            D[np.ix_(added, kept)] += saved["reverse"]
            D[np.ix_(added, added)] += saved["diagonal"]
            f[added] += saved["f"]
            provenance.update(json.loads(str(saved["provenance"])))
    scale = np.sqrt(np.diag(D))
    balanced = D / scale[:, None] / scale
    cho_factor((balanced + balanced.T) / 2)
    state = np.linalg.solve(balanced, -f / scale) / scale
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during refinement: {path}")
    refined.update(D=D, f=f, steady=state)
    np.savez_compressed(args.output, **refined)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        parent_steady_sha256=parent["sha256"],
        previous_closed_longitude_degree=old_m,
        closed_longitude_degree=args.longitude_degree,
        closed_degree=degree,
        added_currents=len(added),
        dimension=size,
        relative_steady_residual=float(
            np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
        ),
        physical_options=dict(
            parent["physical_options"], closed_longitude_degree=args.longitude_degree
        ),
        work_rule=rule,
        options=options,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved closed-longitude solve", args.output, flush=True)


if __name__ == "__main__":
    main()
