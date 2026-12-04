"""Test omitted closed FACs with their lower potential readjusted.

For each added, transported FAC profile, reconstruct K_CF and solve
the lower scalar equation for chi. The resulting current is
    K_response = K_CF + n cross grad(chi).
Condense these scalar responses into the selected current equations:
    D_ij = integral K_CF,i . R K_response,j,
    r_i = integral K_CF,i . E_baseline,   D delta_alpha = -r.
Keep both Hall directions. No observed ribbon supplies a solve datum.

This is a conditional correction, not a complete coupled equilibrium:
old FAC amplitudes, separating sheets and upper loads remain fixed.
Check their residuals and independent physical paths before drawing
conclusions. No magnetic energy or dynamic acceptance is asserted.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_sheet_work import chart_gradients, lower_source_rings
from closed_hodge_check import CHARTS, fourier, splines, surface_poisson
from closed_local_sources import flux_samples
from lower_surface_closure import lower_resistance, surface_closure
from lower_work_fields import digest
from steady_check import INNER, igrf_snapshot, read_steady

from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def condensed_work(samples):
    """Pair physical current tests, responses and the baseline E.

    Samples contain K_CF, K_response, K_baseline, R and area weights.
    The total-response pairing independently checks elimination of the
    free scalar rows. Do not symmetrize the Hall part of either matrix.
    """
    D, r, energy = None, None, None
    for test, response, baseline, R, weight in samples:
        electric = R @ response
        baseline_E = np.einsum("pcd,pd->pc", R, baseline)
        block = np.einsum("pci,pcj,p->ij", test, electric, weight, optimize=True)
        forcing = np.einsum("pci,pc,p->i", test, baseline_E, weight, optimize=True)
        total = np.einsum("pci,pcj,p->ij", response, electric, weight, optimize=True)
        if D is None:
            D, r, energy = block, forcing, total
        else:
            D += block
            r += forcing
            energy += total
    return D, r, energy


def main():
    """Checkpoint responses, then solve the small current block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--longitude-degree", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose fresh outputs.")
    report = json.loads(args.surface.read_text())
    for path, sha in report["provenance"].items():
        if digest(Path(path)) != sha:
            parser.error("Changed input: " + path)
    if digest(args.surface.with_suffix(".npz")) != report["sha256"]:
        parser.error("Changed scalar coefficients.")
    control_path = Path(report["options"]["control"])
    control = json.loads(control_path.read_text())
    validation = Path(control["options"]["validation"])
    state_path = Path(json.loads(validation.read_text())["options"]["steady"])
    h, geometry, parent = read_steady(state_path)
    width = 2 * int(h["current_longitude_degree"]) + 1
    raw = h["current_amplitudes"][: (int(h["current_degree"]) + 1) * width]
    support = np.any(raw.reshape(-1, width, raw.shape[1]) != 0, axis=(1, 2))
    previous_degree = int(np.flatnonzero(support)[-1])
    if min(args.degrees) <= previous_degree or len(set(args.degrees)) != len(args.degrees):
        parser.error("Add distinct degrees beyond the actual closed-current support.")
    source_path = control_path.with_suffix(".parts") / "source.npz"
    with np.load(source_path) as z:
        baseline_source = z["source_coefficients"][..., 1:]
    with np.load(args.surface.with_suffix(".npz")) as z:
        baseline_scalar = z["coefficients"]
    k, m, nv, order = rule = control["inverse_rule"]
    degree = control["inverse_degree"]
    ks, ms, ps = (report["options"][key] for key in ("intervals", "longitude_degree", "degree"))
    if not 0 <= args.longitude_degree <= m or k % ks:
        parser.error("Resolve the added current longitudes and split all scalar knots.")
    trial = {key.removeprefix("trial_"): x for key, x in h.items() if key.startswith("trial_")}
    options = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    paths = [
        args.surface,
        args.surface.with_suffix(".npz"),
        control_path,
        source_path,
        state_path,
        state_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(surface_closure.__code__.co_filename),
        Path(flux_samples.__code__.co_filename),
        Path(surface_poisson.__code__.co_filename),
        Path(chart_gradients.__code__.co_filename),
        Path(perpendicular_resistance_tensor.__code__.co_filename),
    ]
    provenance = {str(path): digest(path) for path in paths}
    signature = dict(options=options, provenance=provenance)
    parts = args.output.with_suffix(".parts")
    parts.mkdir(exist_ok=True)
    manifest = parts / "inputs.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            parser.error("Changed checkpoint inputs; use a fresh output path.")
    elif any(parts.iterdir()):
        parser.error("Unidentified checkpoint files.")
    else:
        manifest.write_text(json.dumps(signature, indent=2) + "\n")
    started = perf_counter()
    current_file = parts / "current-sources.npz"
    count = len(args.degrees) * (2 * args.longitude_degree + 1)
    if not current_file.exists():
        charge, absolute_charge = np.zeros(count), np.zeros(count)

        def current_sources():
            for row in flux_samples(
                geometry, k, nv, order, args.longitude_degree, degrees=args.degrees
            ):
                charge[:] += row[-1].sum(axis=0)
                absolute_charge[:] += abs(row[-1]).sum(axis=0)
                yield row

        C = surface_poisson(current_sources(), k, m, nv, source="current_flux", degree=degree)
        if np.max(abs(charge) / absolute_charge) > 1e-12:
            raise ArithmeticError("Closed FAC sources do not conserve current.")
        np.savez_compressed(
            current_file, coefficients=C, charge=charge, absolute_charge=absolute_charge
        )
        print("Prepared closed FAC sources", perf_counter() - started, flush=True)
    with np.load(current_file) as z:
        C, charge, absolute_charge = (
            z[key] for key in ("coefficients", "charge", "absolute_charge")
        )
    B, BS = splines(k, degree), splines(ks, ps)
    v = 2 * np.pi * np.arange(nv) / nv
    V, Vv = fourier(v, m)
    VS, VSv = fourier(v, ms)
    field = igrf_snapshot()
    responses, diagnostics = [], []
    for column in range(count):
        path = parts / f"scalar-{column:03d}.npz"
        if not path.exists():

            def scalar_samples(column=column):
                for chart in CHARTS:
                    for _, _, q, dual, W, table in lower_source_rings(
                        trial, geometry, chart, k, nv, order
                    ):
                        K = chart_gradients(C[..., column : column + 1], chart, B, q, dual, V, Vv)[
                            ..., 0
                        ]
                        R = lower_resistance(field, table["points"])
                        yield (
                            chart,
                            q,
                            dual,
                            table["points"] / INNER,
                            W,
                            R,
                            np.einsum("pcd,pd->pc", R, K),
                        )

            scalar, check = surface_closure(scalar_samples(), ks, ms, nv, degree=ps)
            np.savez_compressed(path, coefficients=scalar)
            path.with_suffix(".json").write_text(json.dumps(check, indent=2) + "\n")
        with np.load(path) as z:
            responses.append(z["coefficients"])
        diagnostics.append(json.loads(path.with_suffix(".json").read_text()))
        print(
            "Readjusted lower scalar", column + 1, "/", count, perf_counter() - started, flush=True
        )
    scalars = np.stack(responses, axis=-1)
    all_sources = np.concatenate((C, baseline_source), axis=-1)
    all_scalars = np.concatenate((scalars, baseline_scalar[..., None]), axis=-1)

    def work_samples():
        for chart in CHARTS:
            for _, _, q, dual, W, table in lower_source_rings(
                trial, geometry, chart, k, nv, order
            ):
                n = table["points"] / INNER
                G = chart_gradients(all_sources, chart, B, q, dual, V, Vv)
                F = chart_gradients(all_scalars, chart, BS, q, dual, VS, VSv)
                baseline = G[..., -2] + np.cross(n, G[..., -1] + F[..., -1])
                response = G[..., :count] + np.cross(n[..., None], F[..., :count], axis=1)
                yield (
                    G[..., :count],
                    response,
                    baseline,
                    lower_resistance(field, table["points"]),
                    W,
                )
            print("Integrated condensed work", chart, perf_counter() - started, flush=True)

    D, r, energy = condensed_work(work_samples())
    np.linalg.cholesky((energy + energy.T) / 2)
    amplitudes = np.linalg.solve(D, -r)
    corrected_source = baseline_source.copy()
    corrected_source[..., 0] += C @ amplitudes
    corrected_scalar = baseline_scalar + scalars @ amplitudes
    for path, sha in provenance.items():
        if digest(Path(path)) != sha:
            raise ValueError("Changed correction input: " + path)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        current_response_coefficients=C,
        scalar_response_coefficients=scalars,
        amplitudes=amplitudes,
        work_matrix=D,
        forcing=r,
        response_work=energy,
        source_coefficients=corrected_source,
        scalar_coefficients=corrected_scalar,
    )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete_coupled_solve=False,
        omitted_equations_checked=False,
        options=options,
        source_rule=rule,
        source_degree=degree,
        scalar_rule=[ks, ms, ps],
        previous_current_degree=previous_degree,
        new_current_coordinates=count,
        amplitudes=amplitudes.tolist(),
        max_relative_net_current=float(np.max(abs(charge) / absolute_charge)),
        scalar_diagnostics=diagnostics,
        current_block_condition=float(np.linalg.cond(D)),
        scalar_elimination_relative_error=float(
            np.linalg.norm(D - energy) / np.linalg.norm(energy)
        ),
        new_current_residual_norm=float(np.linalg.norm(D @ amplitudes + r)),
        new_current_residual_relative=float(np.linalg.norm(D @ amplitudes + r) / np.linalg.norm(r))
        if np.any(r)
        else None,
        provenance=provenance,
        checkpoint_hashes={str(path): digest(path) for path in sorted(parts.glob("*.npz"))},
        sha256=digest(args.output.with_suffix(".npz")),
        elapsed_seconds=perf_counter() - started,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        "Solved conditional FAC/potential block",
        amplitudes.tolist(),
        perf_counter() - started,
        flush=True,
    )


if __name__ == "__main__":
    main()
