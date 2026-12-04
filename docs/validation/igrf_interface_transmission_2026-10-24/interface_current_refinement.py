"""Enlarge a current family and re-solve all coupled fields.

Bounded cap polynomials cannot change lim(t alpha), t=sin(a).
Refine their radial degree, or give the grazing residue and both
separating sheets a larger common Fourier bandwidth. Retain every old
field, balance only total current, and carry the same lower transmission
and upper cusp fields. No observed residual defines a trial function.
"""

import numpy as np
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import current_coordinates


def current_rows(degree, width, target_degree, target_width):
    """Embed closed/cap Legendre-Fourier blocks and the two sheets."""
    size = (target_degree + 1) * target_width
    volume = np.arange(size).reshape(target_degree + 1, target_width)[: degree + 1, :width].ravel()
    return np.concatenate(
        [leg * size + volume for leg in range(3)]
        + [3 * size + np.arange(width), 3 * size + target_width + np.arange(width)]
    )


def extend_interface_currents(geometry, h, longitude_degree):
    """Append missing residues and sheets; retain the old space exactly.

    The cubic carrier's layout is (closed, cap0, cap1, sheet0, sheet1),
    with four radial polynomials in each volume block. Its rows define
    its Fourier width; the higher-degree bulk layout is separate.
    A bounded constant-alpha subtraction enforces global current balance
    without altering any added residue or line-sheet amplitude.
    """
    old_width = h["coordinates"].shape[0] // 14
    width = 2 * longitude_degree + 1
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    if not old_width < width <= 2 * M + 1:
        raise ValueError("Enlarge the interface band within the stored bulk-current layout.")
    if h["coordinates"].shape[0] != 14 * old_width or h["lifting"].shape[0] != 10 * old_width:
        raise ValueError("Expected the cubic interface carrier and its matching lifting.")
    _, balance = current_coordinates(geometry, radial_degree=3, longitude_degree=longitude_degree)
    delta = width - old_width
    extra = np.zeros((14 * width, 4 * delta))
    angular = np.arange(old_width, width)
    for leg in (0, 1):
        for p, coefficient in enumerate((2 / 3, -1 / 2, -1 / 6)):
            extra[(4 * (1 + leg) + p) * width + angular, leg * delta + np.arange(delta)] = (
                coefficient
            )
        extra[(12 + leg) * width + angular, (2 + leg) * delta + np.arange(delta)] = 1
    # (P0+P1)/t=2: zero residue, no sheet, nonzero total flux.
    mean = balance @ extra / (balance[4 * width] + balance[5 * width])
    extra[4 * width] -= mean
    extra[5 * width] -= mean
    base = h["coordinates"].shape[1]
    Q = np.zeros((14 * width, base + extra.shape[1]))
    Q[current_rows(3, old_width, 3, width), :base] = h["coordinates"]
    Q[:, base:] = extra
    lifting = Q[4 * width :].copy()
    lifting[: 8 * width] = cap_residue_lifting(
        lifting[: 8 * width].reshape(2, 4, width, -1)
    ).reshape(8 * width, -1)
    # Preserve historical columns bit-for-bit, including their lifting.
    rows = current_rows(3, old_width, 3, width)[4 * old_width :] - 4 * width
    lifting[rows, :base] = h["lifting"]
    raw = np.zeros(
        (len(h["current_amplitudes"]), h["current_amplitudes"].shape[1] + extra.shape[1])
    )
    kept_current = np.r_[
        np.arange(base), np.arange(base, h["current_amplitudes"].shape[1]) + extra.shape[1]
    ]
    raw[:, kept_current] = h["current_amplitudes"]
    raw[np.ix_(current_rows(3, width, P, 2 * M + 1), base + np.arange(extra.shape[1]))] = extra
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    added = first + base + np.arange(extra.shape[1])
    kept = np.r_[
        np.arange(first + base), np.arange(first + base, len(h["steady"])) + extra.shape[1]
    ]
    state = np.zeros(len(h["steady"]) + len(added))
    state[kept] = h["steady"]
    fine = dict(h, coordinates=Q, lifting=lifting, current_amplitudes=raw, steady=state)
    return fine, kept, added, balance


def main():
    """Assemble bordered work and continue the same equilibrium.

    Lower and upper stages can run separately. The solve stage retains
    the parent's independently evaluated old-row residual, then checks
    every row by physical work. The inherited matrix is only a
    preconditioner; it never replaces the new physical residual.
    """
    import argparse
    import json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from time import perf_counter

    from cap_longitude_refinement import extend_cap_currents
    from check_blas_concurrency import verify_worker_environment
    from circuit_sheet_work import chart_gradients, fourier, sheet_current_potentials, splines
    from experiments.igrf.boundary_geometry import potential_boundary_modes
    from lower_work_fields import digest
    from scipy.linalg import lu_factor, lu_solve
    from sheet_source_work import lower_cross_work, lower_source_work
    from sources import upper_current_fields
    from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot, read_steady

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--preconditioner", type=Path, required=True)
    family = parser.add_mutually_exclusive_group(required=True)
    family.add_argument("--longitude-degree", type=int, help="Interface residue and sheet band.")
    family.add_argument("--cap-degree", type=int, help="Bounded cap-current radial degree.")
    parser.add_argument("--lower-rule", nargs=4, type=int, required=True)
    parser.add_argument("--upper-rule", nargs=3, type=int, required=True)
    parser.add_argument("--audit-rule", nargs=4, type=int, required=True)
    parser.add_argument("--stage", choices=("lower", "upper", "solve"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_worker_environment(args.workers)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Preserve completed states; choose a fresh output.")
    h, geometry, parent = read_steady(args.steady)
    old, _, operator = read_steady(args.preconditioner)
    if set(h) != set(old) or parent["geometry"] != operator["geometry"]:
        parser.error("The preconditioner must describe the same physical space and geometry.")
    for key in h:
        if key != "steady":
            np.testing.assert_array_equal(h[key], old[key], err_msg=key)
    del old
    if not parent.get("complete_work_action", False):
        parser.error("Continue a state with a complete independent work audit.")
    if args.upper_rule != parent["physical_upper_work_rule"]:
        parser.error("Retained upper work must use the same quadrature as its new cross terms.")
    longitude_degree = (
        int(h["cap_longitude_degree"]) if args.cap_degree is not None else args.longitude_degree
    )
    for rule in (args.lower_rule, args.audit_rule):
        if min(rule) < 2 or rule[1] < longitude_degree or rule[2] <= 2 * rule[1]:
            parser.error("The work rule must resolve the added Fourier band.")
    if args.cap_degree is None:
        fine, kept, added, _ = extend_interface_currents(geometry, h, args.longitude_degree)
    else:
        fine, _, _, kept, added = extend_cap_currents(
            geometry, h, args.cap_degree, longitude_degree
        )
        state = np.zeros(len(kept) + len(added))
        state[kept] = h["steady"]
        fine["steady"] = state
    trial = {k.removeprefix("trial_"): v for k, v in fine.items() if k.startswith("trial_")}
    lower = int(trial["upper_interface_start"])
    first = lower + trial["upper_potential_coordinates"].shape[-1]
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    last = parent["history"][-1]["step"]
    parent_work = args.steady.with_suffix(".parts") / f"step-{last}.npz"
    parent_upper = args.steady.with_suffix(".parts") / "upper-work.npz"
    if (
        digest(parent_work) != parent["work_checkpoints"][str(parent_work)]
        or digest(parent_upper) != parent["upper_work_sha256"]
    ):
        parser.error("Changed parent work evidence.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        args.preconditioner,
        args.preconditioner.with_suffix(".json"),
        Path(parent["geometry"]),
        parent_work,
        parent_upper,
    ]
    paths += [
        Path(__file__),
        *[
            Path(f.__code__.co_filename)
            for f in (
                sheet_current_potentials,
                lower_cross_work,
                lower_source_work,
                potential_boundary_modes,
                upper_current_fields,
                chart_quadrature,
                boundary_electric,
                current_coordinates,
                cap_residue_lifting,
                extend_cap_currents,
            )
        ],
    ]
    provenance = {str(p): digest(p) for p in paths}
    options = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "stage"
    }
    signature = dict(options=options, provenance=provenance)
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed assembly inputs; use a fresh output.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoints.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()

    def save(path, **arrays):
        pending = path.with_suffix(".pending.npz")
        np.savez_compressed(pending, **arrays)
        pending.replace(path)
        path.with_suffix(".json").write_text(json.dumps(dict(sha256=digest(path))) + "\n")

    def read(path):
        if digest(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError(f"Changed checkpoint: {path}")
        return dict(np.load(path))

    if args.stage == "lower":
        output = parts / "lower-work.npz"
        if output.exists():
            read(output)
            print("Lower work already complete", flush=True)
            return
        state = np.zeros((len(fine["steady"]), len(added)))
        state[added, np.arange(len(added))] = 1
        C, charge, rows, tables = sheet_current_potentials(
            fine, geometry, state, *args.lower_rule, qtest=np.zeros(len(fine["steady"]) - first)
        )
        print("Added-current Poisson solve complete", perf_counter() - started, flush=True)
        basis = splines(args.lower_rule[0])
        V, Vv = fourier(
            2 * np.pi * np.arange(args.lower_rule[2]) / args.lower_rule[2], args.lower_rule[1]
        )

        def samples():
            for (chart, q, dual, n, W, _), table in zip(rows, tables, strict=True):
                gradient = chart_gradients(C, chart, basis, q, dual, V, Vv)
                K = gradient[..., 1 : 1 + len(added)] + np.cross(
                    n[..., None], gradient[..., 1 + len(added) :], axis=1
                )
                yield chart, q, dual, n, W, table, K

        forward, reverse = lower_cross_work(fine, geometry, samples(), args.lower_rule)
        np.testing.assert_allclose(
            forward[added], reverse[added].T, rtol=1e-8, atol=1e-12 * np.max(abs(forward[added]))
        )
        save(output, forward=forward, reverse=reverse, charge=charge)
        print("Saved both lower Hall work directions", perf_counter() - started, flush=True)
        return

    current_count = fine["current_amplitudes"].shape[1]
    base, cap = fine["coordinates"].shape[1], 2 * fine["cap_coordinates"].shape[1]
    current_columns = np.r_[np.arange(base), np.arange(current_count - cap, current_count)]
    indices = np.r_[np.arange(lower, first), first + current_columns]
    new_local = np.searchsorted(indices, added)
    if args.stage == "upper":
        output = parts / "upper-work.npz"
        if output.exists():
            read(output)
            print("Upper work already complete", flush=True)
            return
        q, nv, source = args.upper_rule
        table = chart_quadrature(
            geometry, "upper", order=q, longitudes=nv, coordinate="endpoint_mu"
        )
        _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
        field = igrf_snapshot()

        def contribution(j):
            path = parts / f"upper-{j:03d}.npz"
            if path.exists():
                return read(path)
            sample = {k: v[membership == j] for k, v in table.items()}
            B = np.concatenate(
                (
                    potential_boundary_modes(
                        trial, geometry, sample, trial["projection"], lower=False
                    ),
                    upper_current_fields(
                        geometry,
                        sample,
                        fine,
                        order=source,
                        cap_longitude_degree=int(fine["cap_longitude_degree"]),
                    )[..., current_columns],
                ),
                axis=-1,
            )
            load = -np.cross(sample["points"][..., None] / OUTER, B, axis=1)
            _, E, drive = boundary_electric(field, sample["points"], B[..., new_local])
            block = np.einsum("pci,pcj,p->ij", load, E, sample["weights"], optimize=True)
            forcing = np.einsum("pci,pc,p->i", load[..., new_local], drive, sample["weights"])
            save(path, block=block, forcing=forcing)
            return dict(block=block, forcing=forcing)

        cross, forcing = np.zeros((len(indices), len(added))), np.zeros(len(added))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for j, result in enumerate(pool.map(contribution, range(nv)), 1):
                cross += result["block"]
                forcing += result["forcing"]
                if j % 8 == 0:
                    print(
                        "Upper current work",
                        j,
                        "/",
                        nv,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
        with np.load(parent_upper) as z:
            old_local = np.searchsorted(indices, kept[z["indices"]])
            D, f = np.zeros((len(indices), len(indices))), np.zeros(len(indices))
            D[np.ix_(old_local, old_local)], f[old_local] = z["D"], z["f"]
        D[:, new_local] = cross
        D[np.ix_(new_local, old_local)] = cross[old_local].T
        f[new_local] = forcing
        save(output, indices=indices, D=D, f=f)
        print("Saved complete upper current form", perf_counter() - started, flush=True)
        return

    a, u = read(parts / "lower-work.npz"), read(parts / "upper-work.npz")
    n = len(fine["steady"])
    D, f = np.zeros((n, n)), np.zeros(n)
    with np.load(args.preconditioner) as z:
        D[np.ix_(kept, kept)], f[kept] = z["D"], z["f"]
    D[:, added], D[np.ix_(added, kept)] = a["forward"], a["reverse"][kept].T
    D[np.ix_(indices, added)] += u["D"][:, new_local]
    old_upper_local = np.flatnonzero(~np.isin(indices, added))
    D[np.ix_(added, indices[old_upper_local])] += u["D"][np.ix_(new_local, old_upper_local)]
    f[added] = u["f"][new_local]
    residual = np.zeros(n)
    with np.load(parent_work) as z:
        np.testing.assert_array_equal(z["state"], h["steady"])
        residual[kept] = z["work"]
    residual[added] = D[np.ix_(added, kept)] @ h["steady"] + f[added]
    scale = np.sqrt(np.diag(D))
    print("Factoring coupled preconditioner", n, "unknowns; added", len(added), flush=True)
    factor = lu_factor(D / scale[:, None] / scale)
    x = fine["steady"] - lu_solve(factor, residual / scale) / scale
    del D
    forcing_norm = np.linalg.norm(f / scale)
    history = []
    for step in range(args.iterations + 1):
        path = parts / f"step-{step}.npz"
        if path.exists():
            result = read(path)
            np.testing.assert_array_equal(result["state"], x)
            work = result["work"]
        else:
            work, power, potentials, charge = lower_source_work(
                fine, geometry, x[:, None], args.audit_rule
            )
            work = work[:, 0]
            work[indices] += u["D"] @ x[indices] + u["f"]
            save(path, state=x, work=work, power=power, potentials=potentials, charge=charge)
        record = dict(
            step=step,
            scaled_residual_relative_to_drive=float(np.linalg.norm(work / scale) / forcing_norm),
            elapsed_seconds=perf_counter() - started,
        )
        history.append(record)
        print("Independent complete work", record, flush=True)
        if step < args.iterations:
            x -= lu_solve(factor, work / scale) / scale
    for p, expected in provenance.items():
        if digest(Path(p)) != expected:
            raise ValueError(f"Changed physical input: {p}")
    save(args.output, **dict(fine, steady=x))
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        complete_work_action=True,
        sha256=digest(args.output),
        geometry=parent["geometry"],
        options=options,
        provenance=provenance,
        history=history,
        physical_work_rule=args.audit_rule,
        physical_upper_work_rule=args.upper_rule,
        added_coordinates=len(added),
        upper_work_sha256=digest(parts / "upper-work.npz"),
        work_checkpoints={
            str(parts / f"step-{j}.npz"): digest(parts / f"step-{j}.npz")
            for j in range(args.iterations + 1)
        },
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Saved independently re-evaluated current-space solution", args.output, flush=True)


if __name__ == "__main__":
    main()
