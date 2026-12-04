"""Check a FAC/potential correction without its solve matrix.

Evaluate R K on identical baseline and corrected physical paths.
Compare current outflow against independently integrated FACs, including
the unchanged sheets. A fresh electric Hodge solve then observes every
old current equation and the newly added voltage moments. A successful
small current block is not a complete coupled or dynamic validation.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings
from closed_hodge_check import (
    CHARTS,
    UNIT,
    closed_voltage_check,
    fourier,
    hodge_fields,
    splines,
    surface_poisson,
)
from lower_surface_checks import path_knots
from lower_surface_closure import lower_resistance
from lower_work_fields import digest
from patch_grid import patch_grid, surface_coordinates
from potential_space_check import normal_current_flux
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from sheet_source_work import current_work_moments
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from steady_patch_checks import patch_balances


def added_normal_flux(
    geometry, leg, apex_bounds, longitude_bounds, degrees, m, amplitudes, *, order
):
    """Integrate the added closed FACs with the patch orientation."""
    left, right = apex_bounds[0], min(apex_bounds[1], OUTER)
    if right <= left:
        return 0.0  # These added sources have no cap or sheet current.
    v0, v1 = longitude_bounds
    a0, a1 = np.arcsin(np.sqrt((np.array([left, right]) - INNER) / (OUTER - INNER)))
    z, w = roots_legendre(order)
    a, v = np.broadcast_arrays(
        ((a0 + a1) / 2 + (a1 - a0) / 2 * z)[:, None], ((v0 + v1) / 2 + (v1 - v0) / 2 * z)[None]
    )
    flux = (
        current_flux_density(
            geometry["closed"]["boundaries"][INNER],
            a,
            v,
            radial_degree=max(degrees),
            longitude_degree=m,
            cap_profile="bounded",
        )
        .reshape(a.size, max(degrees) + 1, 2 * m + 1)[:, degrees]
        .reshape(a.size, -1)
    )
    table, du, dv = surface_coordinates(geometry, leg, [left], [(v0 + v1) / 2])
    orientation = np.sign(np.einsum("pc,pc->", table["points"], np.cross(du, dv)))
    weight = ((a1 - a0) * (v1 - v0) / 4 * w[:, None] * w[None]).ravel()
    return float(orientation * (1 - 2 * leg) * (weight @ (flux @ amplitudes)))


def main():
    """Preserve both physical fields and all observed residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--original-equations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--orders", type=int, nargs="+", default=[12, 24])
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve previous evidence; choose fresh output files.")
    cfg = json.loads(args.correction.read_text())
    if digest(args.correction.with_suffix(".npz")) != cfg["sha256"]:
        parser.error("Changed correction arrays.")
    for path, sha in cfg["provenance"].items():
        if digest(Path(path)) != sha:
            parser.error("Changed correction input: " + path)
    surface_path = Path(cfg["options"]["surface"])
    surface = json.loads(surface_path.read_text())
    control_path = Path(surface["options"]["control"])
    control = json.loads(control_path.read_text())
    validation = Path(control["options"]["validation"])
    state_path = Path(json.loads(validation.read_text())["options"]["steady"])
    h, geometry, parent = read_steady(state_path)
    with np.load(control_path.with_suffix(".parts") / "source.npz") as z:
        before_source = z["source_coefficients"][..., 1:]
    with np.load(surface_path.with_suffix(".npz")) as z:
        before_scalar = z["coefficients"]
    with np.load(args.correction.with_suffix(".npz")) as z:
        after_source, after_scalar, amplitudes = (
            z[key] for key in ("source_coefficients", "scalar_coefficients", "amplitudes")
        )
    # Paired Hodge arrays contain all CF scalars before all DF scalars.
    source = np.stack(
        (before_source[..., 0], after_source[..., 0], before_source[..., 1], after_source[..., 1]),
        axis=-1,
    )
    scalar = np.stack((before_scalar, after_scalar), axis=-1)
    k, m, nv, order = rule = cfg["source_rule"]
    degree = cfg["source_degree"]
    original = json.loads(args.original_equations.read_text())
    if (
        original["rule"] != rule
        or original["inverse_degree"] != degree
        or original["provenance"][str(state_path)] != digest(state_path)
        or digest(args.original_equations.with_suffix(".npz")) != original["sha256"]
    ):
        parser.error("The original lower work must use this state and inverse rule.")
    actual_path = Path(parent["final_work_checkpoint"])
    if digest(actual_path) != parent["work_checkpoints"][str(actual_path)]:
        parser.error("Changed original complete work.")
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    with np.load(args.original_equations.with_suffix(".npz")) as z:
        original_lower_work = z["old_current_work"]
    with np.load(actual_path) as z:
        unchanged_upper_work = z["work"][first:] - original_lower_work
    ks, ms, ps = cfg["scalar_rule"]
    field = igrf_snapshot()
    knots = path_knots((k, degree), (ks, ps))
    B, BS = splines(k, degree), splines(ks, ps)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    VS, VSv = fourier(2 * np.pi * np.arange(nv) / nv, ms)
    paths_used = [
        args.correction,
        args.correction.with_suffix(".npz"),
        args.original_equations,
        args.original_equations.with_suffix(".npz"),
        actual_path,
        Path(__file__),
        Path(hodge_fields.__code__.co_filename),
        Path(lower_resistance.__code__.co_filename),
        Path(patch_grid.__code__.co_filename),
        Path(current_work_moments.__code__.co_filename),
    ]
    provenance = {str(path): digest(path) for path in paths_used}
    started = perf_counter()

    def fields(table):
        _, cf, df = hodge_fields(source, table, k, m, degree=degree)
        _, _, free = hodge_fields(
            np.concatenate((np.zeros_like(scalar), scalar), axis=-1), table, ks, ms, degree=ps
        )
        K = cf + df + free
        return K, lower_resistance(field, table["points"]) @ K

    edges = OUTER + np.array([-0.075, -0.0125, 0.0125, 0.075])
    patches, legs = {}, {}
    for quadrature in args.orders:
        for longitude in (0.7, 4.6):
            bounds = (longitude - np.pi / 48, longitude + np.pi / 48)
            for leg in (0, 1):
                table, ds, incidence, cells = patch_grid(
                    geometry, leg, edges, bounds, knots, order=quadrature
                )
                K, E = fields(table)
                for column, (i, j) in enumerate(cells):
                    use = incidence[:, column] != 0
                    flux = np.array(
                        [
                            normal_current_flux(h, geometry, leg, edges[[i, j]], bounds, order=q)
                            for q in (24, 48)
                        ]
                    )
                    extra = np.array(
                        [
                            added_normal_flux(
                                geometry,
                                leg,
                                edges[[i, j]],
                                bounds,
                                cfg["options"]["degrees"],
                                cfg["options"]["longitude_degree"],
                                amplitudes,
                                order=q,
                            )
                            for q in (24, 48)
                        ]
                    )
                    for state in (0, 1):
                        current_flux = flux.copy()
                        current_flux[:, 0] += state * extra
                        patches.setdefault(str(quadrature), []).append(
                            dict(
                                state=state,
                                leg=leg,
                                longitude=longitude,
                                apex_bounds=edges[[i, j]].tolist(),
                                **patch_balances(
                                    table["points"][use],
                                    ds[use] * incidence[use, column, None],
                                    E[use, :, state],
                                    K[use, :, state],
                                    current_flux,
                                ),
                            )
                        )
                tab, dl, _, _ = patch_grid(
                    geometry, leg, edges[:2], (longitude, longitude + 0.1), knots, order=quadrature
                )
                use = tab["labels"][:, 1] == longitude
                tab = {key: value[use] for key, value in tab.items()}
                _, E = fields(tab)
                legs[(quadrature, longitude, leg)] = UNIT * np.einsum("pc,pcf->f", dl[use], E)
            print("Observed physical paths", quadrature, longitude, flush=True)
    ribbons = [
        dict(order=q, longitude=v, mismatch_V=(legs[q, v, 1] - legs[q, v, 0]).tolist())
        for q in args.orders
        for v in (0.7, 4.6)
    ]
    # Save completed paths before the independent work audit.
    path_report = args.output.with_suffix(".paths.json")
    if path_report.exists():
        raise FileExistsError(path_report)
    path_report.write_text(
        json.dumps(
            dict(
                states=["baseline", "correction"],
                ribbons=ribbons,
                patches=patches,
                provenance=provenance,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    trial = {key.removeprefix("trial_"): x for key, x in h.items() if key.startswith("trial_")}

    def electric_samples():
        for chart in CHARTS:
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, k, nv, order
            ):
                n = table["points"] / INNER
                G = chart_gradients(source, chart, B, q, dual, V, Vv)
                F = chart_gradients(scalar, chart, BS, q, dual, VS, VSv)
                K = G[..., :2] + np.cross(n[..., None], G[..., 2:] + F, axis=1)
                yield chart, q, dual, n, W, lower_resistance(field, table["points"]) @ K
            print("Observed electric work", chart, perf_counter() - started, flush=True)

    potentials = surface_poisson(electric_samples(), k, m, nv, source="electric", degree=degree)
    modal, voltage = closed_voltage_check(potentials, geometry, k, m, nv, order, degree=degree)
    work = current_work_moments(h, geometry, potentials, rule, degree=degree)
    complete_current_work = work + unchanged_upper_work[:, None]
    raw = h["current_amplitudes"]
    size = (int(h["current_degree"]) + 1) * (2 * int(h["current_longitude_degree"]) + 1)
    pure = (np.linalg.norm(raw[size:], axis=0) == 0) & (np.linalg.norm(raw[:size], axis=0) > 0)
    pure[: h["coordinates"].shape[1]] = False
    indices = np.flatnonzero(pure)
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    bands = {}
    for name, lo, hi, ml, mh in (
        ("retained", 0, P, 0, M),
        ("higher_radial", P + 1, 40, 0, M),
        ("higher_longitude", 0, 40, M + 1, nv // 2),
    ):
        power = (
            abs(modal[lo : hi + 1, ml : mh + 1]) ** 2
            / (2 * np.arange(lo, hi + 1) + 1)[:, None, None]
        )
        factor = np.where(np.arange(ml, mh + 1), 2.0, 1.0)
        if mh == nv // 2:
            factor[-1] = 1.0
        bands[name] = np.sqrt(np.sum(power * factor[None, :, None], axis=(0, 1))).tolist()
    for path, sha in provenance.items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed observer input: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        potentials=potentials,
        voltage_moments=modal,
        old_current_work=work,
        old_complete_current_work=complete_current_work,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete_coupled_solve=False,
        states=["baseline", "correction"],
        options={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        ribbons=ribbons,
        patches=patches,
        voltage=voltage,
        voltage_band_norms_V=bands,
        old_pure_closed_work_norm=np.linalg.norm(work[indices], axis=0).tolist(),
        old_complete_current_work_norm=np.linalg.norm(complete_current_work, axis=0).tolist(),
        current_rows_start=first,
        pure_closed_indices=indices.tolist(),
        provenance=provenance,
        sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                ribbons=ribbons,
                voltage=voltage,
                voltage_band_norms_V=bands,
                old_pure_closed_work_norm=result["old_pure_closed_work_norm"],
                old_complete_current_work_norm=result["old_complete_current_work_norm"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
