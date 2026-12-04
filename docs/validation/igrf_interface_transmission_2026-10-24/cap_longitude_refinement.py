"""Extend cap longitude support in the direct-source regional trial.

At each new longitude order include ALL bounded radial polynomials,
not only degrees >=4: the original cubic currents stop at order 12.
Retain every old field, potential, logarithmic FAC and separating sheet.
Integrate only the added fields and both cross-work directions, then
re-solve the coupled equilibrium. No residual defines a basis function.
This is a steady approximation control, not dynamic/energy acceptance.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_current_refinement import added_closed_modes, lower_cross_work
from experiments.igrf.boundary_geometry import (
    cap_current_coordinates,
    cap_current_modes,
    lower_surface_jacobian,
    potential_work_moments,
)
from scipy.linalg import cho_factor
from scripts.tools.check_igrf_tube_field import lower_current_potential
from steady_check import INNER, boundary_electric, chart_quadrature, igrf_snapshot, read_steady


def extend_cap_currents(geometry, h, degree, longitude_degree):
    """Embed old sources exactly and append balanced, bounded FACs.

    [P_p(2t-1)-(-1)^p]/t, p=1..P, spans bounded polynomials
    of degree 0..P-1. A constant-alpha subtraction balances each
    leg's net current without introducing a grazing residue or sheet.
    The existing low-order space already supplies that constant.
    """
    old_p, old_m = int(h["cap_degree"]), int(h["cap_longitude_degree"])
    p = degree
    raw_p, raw_m = int(h["current_degree"]), int(h["current_longitude_degree"])
    if not (
        old_p <= p <= raw_p
        and old_m <= longitude_degree <= raw_m
        and (old_p, old_m) != (p, longitude_degree)
    ):
        raise ValueError("Enlarge cap degrees within the saved raw-current layout.")
    width, old_width = 2 * longitude_degree + 1, 2 * old_m + 1
    _, balance = cap_current_coordinates(geometry, p, longitude_degree)
    nold = h["cap_coordinates"].shape[1]
    radial, angular = np.meshgrid(np.arange(1, p + 1), np.arange(width), indexing="ij")
    missing = (radial > old_p) | (angular >= old_width)
    radial, angular = radial[missing], angular[missing]
    count = len(radial)
    extra = np.zeros(((p + 1) * width, count))
    extra[radial * width + angular, np.arange(count)] = 1
    extra[angular, np.arange(count)] = -((-1.0) ** radial)
    mean = balance @ extra / (balance[0] + balance[width])
    extra[0] -= mean
    extra[width] -= mean
    cap = np.zeros((len(extra), nold + count))
    rows = np.arange(len(extra)).reshape(p + 1, width)[: old_p + 1, :old_width].ravel()
    cap[rows, :nold] = h["cap_coordinates"]
    cap[:, nold:] = extra
    old_raw = h["current_amplitudes"]
    first = old_raw.shape[1] - 2 * nold
    keep = np.r_[np.arange(first + nold), np.arange(first + nold, old_raw.shape[1]) + count]
    added = np.r_[first + nold + np.arange(count), first + 2 * nold + count + np.arange(count)]
    raw = np.zeros((len(old_raw), old_raw.shape[1] + 2 * count))
    raw[:, keep] = old_raw
    raw_width = 2 * raw_m + 1
    size = (raw_p + 1) * raw_width
    cap_rows = np.arange(size).reshape(raw_p + 1, raw_width)[: p + 1, :width].ravel()
    for leg in (0, 1):
        raw[np.ix_((leg + 1) * size + cap_rows, added[leg * count : (leg + 1) * count])] = extra
    potentials = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    logs = len(h["steady"]) - potentials - old_raw.shape[1]
    old_indices = np.r_[
        np.arange(potentials), potentials + keep, potentials + raw.shape[1] + np.arange(logs)
    ]
    new_indices = potentials + added
    refined = dict(
        h,
        cap_coordinates=cap,
        cap_balance=balance,
        cap_degree=np.array(p),
        cap_longitude_degree=np.array(longitude_degree),
        current_amplitudes=raw,
    )
    return refined, extra, raw[:, added], old_indices, new_indices


def upper_cross_work(h, geometry, table, old_field, added_field, field):
    """Upper work with all potential/current pairings."""
    load, electric, drive = boundary_electric(field, table["points"], added_field)
    old_load, _, _ = boundary_electric(field, table["points"], old_field)
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    cross = np.zeros((len(h["steady"]), added_field.shape[-1]))
    cross[lc:first] = potential_work_moments(
        trial, geometry, table, trial["projection"], electric, lower=False
    )
    cross[first : first + old_field.shape[-1]] = np.einsum(
        "pci,pcj,p->ij", old_load, electric, table["weights"], optimize=True
    )
    block = np.einsum("pci,pcj,p->ij", load, electric, table["weights"], optimize=True)
    forcing = np.einsum("pci,pc,p->i", load, drive, table["weights"])
    return cross, cross.T, block, forcing


def regional_source_lineage(h, parent):
    """Resolve the regional trial's unchanged physical source records.

    Both current refinements reuse this exact source history, not
    similarly named caches or regenerated current-coordinate maps.
    """
    closed_path = Path(parent["parent_steady"])
    closed, _, closed_report = read_steady(closed_path)
    source_path = Path(closed_report["options"]["steady"])
    source, _, source_report = read_steady(source_path)
    if (
        parent["parent_steady_sha256"] != closed_report["sha256"]
        or closed_report["parent_steady_sha256"] != source_report["sha256"]
    ):
        raise ValueError("Changed source lineage.")
    geometry_path = parent["geometry"]
    for report in (closed_report, source_report):
        if (
            report["geometry"] != geometry_path
            or report["provenance"][geometry_path] != parent["provenance"][geometry_path]
        ):
            raise ValueError("Refinement and retained work need one geometry.")
    for k in ("current_amplitudes", "closed_log_amplitudes", "lifting"):
        np.testing.assert_array_equal(h[k], closed[k])
    extra_closed, insertion, _ = added_closed_modes(source, closed_report["closed_degree"])
    np.testing.assert_array_equal(
        h["current_amplitudes"],
        np.column_stack(
            (
                source["current_amplitudes"][:, :insertion],
                extra_closed,
                source["current_amplitudes"][:, insertion:],
            )
        ),
    )
    parts, closed_parts = source_path.with_suffix(".parts"), closed_path.with_suffix(".parts")
    rule = source_report["options"]
    if (
        rule != parent["work_rule"]
        or json.loads((parts / "inputs.json").read_text())["options"] != rule
    ):
        raise ValueError("Source samples and retained work use different quadrature.")
    return dict(
        parent=parent,
        rule=rule,
        parts=parts,
        closed_parts=closed_parts,
        insertion=insertion,
        extra_closed=extra_closed,
        paths=[
            closed_path,
            closed_path.with_suffix(".json"),
            source_path,
            source_path.with_suffix(".json"),
            parts / "inputs.json",
            closed_parts / "inputs.json",
        ],
    )


def regional_source_block(h, lineage, index, *, lower):
    """Read a boundary's unit currents, with their physical ordering."""
    parts, closed_parts = lineage["parts"], lineage["closed_parts"]
    insertion, extra_closed = lineage["insertion"], lineage["extra_closed"]
    parent = lineage["parent"]
    path = parts / f"{'lower' if lower else 'upper'}-{index:03d}.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if lower and parent["provenance"][str(path)] != digest:
        raise ValueError(f"Changed source: {path}")
    provenance = {str(path): digest}
    with np.load(path) as saved:
        table = {k: saved[k] for k in ("points", "labels", "weights", "region", "leg")}
        if lower:
            closed_path = closed_parts / f"lower-{index:03d}.npz"
            digest = hashlib.sha256(closed_path.read_bytes()).hexdigest()
            if parent["provenance"][str(closed_path)] != digest:
                raise ValueError(f"Changed closed source: {closed_path}")
            provenance[str(closed_path)] = digest
            with np.load(closed_path) as added:
                current = np.concatenate(
                    (
                        saved["current_gradients"][..., :insertion],
                        added["current"],
                        saved["current_gradients"][..., insertion:],
                    ),
                    axis=-1,
                )
            base = h["coordinates"].shape[1]
            current[..., :base] += np.cross(
                table["points"][..., None] / INNER, saved["lifting_gradients"], axis=1
            )
            current = np.concatenate((current, saved["log_current"]), axis=-1)
        else:
            current = np.concatenate(
                (
                    saved["current_field"][..., :insertion],
                    np.zeros((*saved["current_field"].shape[:2], extra_closed.shape[1])),
                    saved["current_field"][..., insertion:],
                ),
                axis=-1,
            )
    return table, current, provenance


def main():
    """Prepare added source work and solve one complete equilibrium."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--prepare", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output; completed evidence is preserved.")
    h, geometry, parent = read_steady(args.steady)
    refined, cap, raw, kept, added = extend_cap_currents(
        geometry, h, int(h["cap_degree"]), args.longitude_degree
    )
    lineage = regional_source_lineage(h, parent)
    parts, rule = lineage["parts"], lineage["rule"]
    count, source_order = rule["longitudes"], rule["source_order"]
    indices = list(range(count)) if args.prepare is None else args.prepare
    if args.workers < 1 or any(i < 0 or i >= count for i in indices):
        parser.error("Invalid worker count or preparation index.")
    files = [
        args.steady,
        args.steady.with_suffix(".json"),
        *lineage["paths"],
        Path(parent["geometry"]),
        Path(__file__),
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted(Path("experiments/igrf").glob("*.py")),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    files += [parts / f"upper-{i:03d}.npz" for i in range(count)]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    checkpoint = args.output.with_suffix(".parts")
    checkpoint.mkdir(exist_ok=True)
    manifest_path = checkpoint / "inputs.json"
    manifest = dict(provenance=provenance, longitude_degree=args.longitude_degree, work_rule=rule)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Changed inputs; use a fresh checkpoint directory.")
    elif any(checkpoint.iterdir()):
        raise ValueError("Source parts require a manifest.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    field, started = igrf_snapshot(), perf_counter()
    upper_rule = chart_quadrature(
        geometry, "upper", order=rule["upper_order"], longitudes=count, coordinate="endpoint_mu"
    )
    _, upper_membership = np.unique(upper_rule["labels"][:, 1], return_inverse=True)

    def integrate(i):
        target = checkpoint / f"longitude-{i:03d}.npz"
        if target.exists():
            return
        local_provenance, terms = {}, []
        for lower in (True, False):
            table, old, digests = regional_source_block(h, lineage, i, lower=lower)
            for path, digest in digests.items():
                if path in provenance and provenance[path] != digest:
                    raise ValueError(f"Source changed during refinement: {path}")
            local_provenance.update(digests)
            if lower:
                table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
                _, new = lower_current_potential(
                    geometry,
                    table,
                    raw,
                    order=source_order,
                    radial_degree=int(h["current_degree"]),
                    longitude_degree=int(h["current_longitude_degree"]),
                )
                terms.append(lower_cross_work(h, geometry, table, old, new, field))
            else:
                for key, value in table.items():
                    np.testing.assert_array_equal(value, upper_rule[key][upper_membership == i])
                new = cap_current_modes(
                    geometry,
                    table,
                    cap,
                    source_order=source_order,
                    longitude_degree=args.longitude_degree,
                    lower=False,
                )
                terms.append(upper_cross_work(h, geometry, table, old, new, field))
        a, b, c, f = (x + y for x, y in zip(*terms, strict=True))
        pending = target.with_suffix(".pending.npz")
        np.savez_compressed(
            pending,
            forward=a,
            reverse=b,
            diagonal=c,
            f=f,
            provenance=np.array(json.dumps(local_provenance)),
        )
        pending.replace(target)
        print(
            "Cap longitude work",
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
        with np.load(checkpoint / f"longitude-{i:03d}.npz") as saved:
            D[np.ix_(kept, added)] += saved["forward"]
            D[np.ix_(added, kept)] += saved["reverse"]
            D[np.ix_(added, added)] += saved["diagonal"]
            f[added] += saved["f"]
            provenance.update(json.loads(str(saved["provenance"])))
    scale = np.sqrt(np.diag(D))
    balanced = D / (scale[:, None] * scale[None, :])
    cho_factor((balanced + balanced.T) / 2)
    state = np.linalg.solve(balanced, -f / scale) / scale
    refined.update(D=D, f=f, steady=state)
    for path, digest in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during refinement: {path}")
    np.savez_compressed(args.output, **refined)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        geometry=parent["geometry"],
        parent_steady_sha256=parent["sha256"],
        physical_options=dict(
            parent["physical_options"],
            cap_degree=int(h["cap_degree"]),
            cap_longitude_degree=args.longitude_degree,
        ),
        added_currents=len(added),
        dimension=size,
        work_rule=rule,
        relative_steady_residual=float(
            np.linalg.norm((D @ state + f) / scale) / np.linalg.norm(f / scale)
        ),
        scaled_symmetric_work_cholesky=True,
        provenance=provenance,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        elapsed_seconds=perf_counter() - started,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Saved coupled longitude refinement", args.output, flush=True)


if __name__ == "__main__":
    main()
