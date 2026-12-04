"""Compare nested closed-current solves on identical physical probes.

Batch states and both hemispheres before source integration. Each saved
state is embedded exactly in the finest current basis, without fitting.
Direct Green currents, tied potentials and free potentials
enter the same boundary laws. Differentiate independently of the work
matrix and retain point distances from the separating footprint.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_checks import surface_curl_at_probe
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from sources import boundary_values, radial_current
from steady_check import igrf_snapshot, read_steady, tube_jacobian


def nested_current_states(states):
    """Embed unchanged fields with zero new FAC or potential entries."""
    fine = states[-1]
    lower = int(fine["trial_upper_interface_start"])
    first = lower + fine["trial_upper_potential_coordinates"].shape[-1]
    cap = 2 * fine["cap_coordinates"].shape[1]
    count = fine["current_amplitudes"].shape[1]
    result = []
    for h in states:
        old_lower = int(h["trial_upper_interface_start"])
        extension = old_lower != lower
        if extension:
            if h.get("trial_lower_closed_log_remainder", False) or not fine.get(
                "trial_lower_closed_log_remainder", False
            ):
                raise ValueError(
                    "Only the exact closed-remainder potential extension is supported."
                )
            extra = 2 * (2 * int(fine["trial_lower_interface_longitude_degree"]) + 1)
            if lower != old_lower + extra:
                raise ValueError("The lower potential extension has an unexpected size.")
            old_map, new_map = (x["trial_lower_interface_coordinates"] for x in (h, fine))
            np.testing.assert_array_equal(new_map[:-extra, :-extra], old_map)
            np.testing.assert_array_equal(new_map[-extra:, :-extra], 0)
            np.testing.assert_array_equal(
                fine["trial_projection"][:, :-extra], h["trial_projection"]
            )
        for key in fine:
            if extension and key in (
                "trial_upper_interface_start",
                "trial_lower_interface_coordinates",
                "trial_projection",
                "trial_lower_closed_log_remainder",
            ):
                continue
            if key.startswith("trial_") or key in (
                "coordinates",
                "lifting",
                "closed_log_amplitudes",
                "cap_coordinates",
            ):
                np.testing.assert_array_equal(h[key], fine[key])
        old = h["current_amplitudes"].shape[1]
        current_indices = np.r_[np.arange(old - cap), np.arange(count - cap, count)]
        np.testing.assert_array_equal(
            h["current_amplitudes"], fine["current_amplitudes"][:, current_indices]
        )
        indices = np.r_[
            np.arange(old_lower),
            np.arange(lower, first),
            first + current_indices,
            np.arange(first + count, len(fine["steady"])),
        ]
        value = np.zeros(len(fine["steady"]))
        value[indices] = h["steady"]
        result.append(value)
    return np.column_stack(result)


def main():
    """Check direct fields and save individual equation residuals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steadies", type=Path, nargs="+", required=True)
    parser.add_argument("--source-order", type=int, default=32)
    parser.add_argument("--step", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    field_paths = [args.output.with_suffix(f".{side}.npz") for side in ("lower", "upper")]
    if any(p.exists() for p in [args.output, *field_paths]):
        parser.error("Use a fresh evidence path.")
    if len(args.steadies) < 2 or args.step <= 0:
        parser.error("Compare at least two nested states with a positive derivative step.")
    started = perf_counter()
    loaded = [read_steady(p) for p in args.steadies]
    states = nested_current_states([h for h, _, _ in loaded])
    h, geometry, parent = loaded[-1]
    for _, _, report in loaded:
        assert report["geometry"] == parent["geometry"]
    field = igrf_snapshot()
    offsets = np.vstack(
        (np.zeros(3), [k * args.step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    probes = [
        (region, a, v)
        for region, angles in (("closed", [0.8, 1.3, 1.54]), ("cap", [0.03, 0.4]))
        for a in angles
        for v in (0.7, 4.6)
    ]
    samples, batch_checks = {}, []
    for lower in (True, False):
        blocks, jacobians, identifiers = [], [], []
        for region, a, v in probes:
            if region == "closed" and not lower:
                continue
            labels = np.array([a, v, float(lower)]) + offsets
            points, J = tube_jacobian(geometry[region], labels)
            for leg in (0, 1):
                blocks.append(
                    dict(
                        points=points[:, leg],
                        labels=labels,
                        region=np.full(len(labels), region == "cap"),
                        leg=np.full(len(labels), leg),
                        surface_jacobian=J[:, :2, leg],
                    )
                )
                jacobians.append(J[:, :, leg])
                identifiers.append((region, a, v, leg, lower))
        table = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        load, E, _ = boundary_values(
            h,
            geometry,
            field,
            table,
            lower=lower,
            source_order=args.source_order,
            cap_m=int(h["cap_longitude_degree"]),
            amplitudes=states,
            direct_lower=True,
        )
        # Preserve the expensive independent fields even if a subsequent
        # check fails. A field file is not a pass.
        np.savez_compressed(field_paths[0 if lower else 1], **table, load=load, electric=E)
        # Compare the complete batched composition with the existing
        # single-state evaluator before using it for physical checks.
        single_point = {k: v[:1] for k, v in table.items()}
        for index, state in enumerate(states.T):
            old_load, old_E, _ = boundary_values(
                dict(h, steady=state),
                geometry,
                field,
                single_point,
                lower=lower,
                source_order=args.source_order,
                cap_m=int(h["cap_longitude_degree"]),
                direct_lower=True,
            )
            errors = [
                float(np.linalg.norm(new - old[0]) / np.linalg.norm(old[0]))
                for new, old in ((load[0, :, index], old_load), (E[0, :, index], old_E))
            ]
            batch_checks.append(
                dict(
                    lower=lower,
                    state=index,
                    relative_load_error=errors[0],
                    relative_electric_error=errors[1],
                    arithmetic_gate_passed=max(errors) < 1e-8,
                )
            )
        jr = np.column_stack([radial_current(dict(h, steady=x), field, table) for x in states.T])
        for i, (identifier, J) in enumerate(zip(identifiers, jacobians, strict=True)):
            rows = slice(9 * i, 9 * (i + 1))
            points = table["points"][rows]
            n = points / np.linalg.norm(points, axis=1)[:, None]
            B = field(points[:1])[0][0]
            unit_B = B / np.linalg.norm(B)
            curl = surface_curl_at_probe(points, J, E[rows], args.step)
            divergence = surface_curl_at_probe(
                points, J, np.cross(n[..., None], load[rows], axis=1), args.step
            )
            scale = np.linalg.norm(E[rows][0], axis=0) / np.linalg.norm(points[0])
            kscale = np.linalg.norm(load[rows][0], axis=0) / np.linalg.norm(points[0])
            samples[identifier] = dict(
                J=J[0],
                electric=E[rows][0],
                current=load[rows][0],
                unit_B=unit_B,
                points=points[0],
                curl=curl,
                relative_curl=abs(curl) / scale,
                relative_current_defect=abs(divergence + (1 if lower else -1) * jr[rows][0])
                / kscale,
            )
        print(
            "Compared batched boundary",
            "lower" if lower else "upper",
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    rows = []
    for region, a, v in probes:
        for leg in (0,) if region == "closed" else (0, 1):
            first = (
                samples[region, a, v, 0, True]
                if region == "closed"
                else samples[region, a, v, leg, False]
            )
            second = (
                samples[region, a, v, 1, True]
                if region == "closed"
                else samples[region, a, v, leg, True]
            )
            defect = np.linalg.solve(
                np.vstack((second["J"][:2], second["unit_B"])),
                np.vstack(
                    (
                        second["J"][:2] @ second["electric"] - first["J"][:2] @ first["electric"],
                        np.zeros(states.shape[1]),
                    )
                ),
            )
            scale = np.maximum(
                np.linalg.norm(second["electric"], axis=0),
                np.linalg.norm(second["electric"] - defect, axis=0),
            )
            # Physical meridian distance to this footprint.
            z, w = roots_legendre(24)
            edge = np.pi / 2 if region == "closed" else 0.0
            q = np.column_stack(((a + edge) / 2 + (a - edge) / 2 * z, np.full(24, v), np.ones(24)))
            _, J = tube_jacobian(geometry[region], q)
            distances = (
                abs(a - edge)
                / 2
                * np.einsum("q,ql->l", w, np.linalg.norm(J[:, 0], axis=-1))
                * REFERENCE_RADIUS_M
                / 1000
            )
            rows.append(
                dict(
                    region=region,
                    angle=a,
                    longitude=v,
                    leg=leg,
                    footprint_distances_km=distances.tolist(),
                    relative_mapping_error=(np.linalg.norm(defect, axis=0) / scale).tolist(),
                    endpoint_relative_curls=[
                        first["relative_curl"].tolist(),
                        second["relative_curl"].tolist(),
                    ],
                    endpoint_current_defects=[
                        first["relative_current_defect"].tolist(),
                        second["relative_current_defect"].tolist(),
                    ],
                )
            )
    paths = [
        *field_paths,
        *args.steadies,
        *(p.with_suffix(".json") for p in args.steadies),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("sources.py"),
        Path(__file__).with_name("steady_check.py"),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        state_paths=[str(p) for p in args.steadies],
        source_order=args.source_order,
        step=args.step,
        batch_checks=batch_checks,
        batch_equivalence_gate_passed=all(row["arithmetic_gate_passed"] for row in batch_checks),
        rows=rows,
        elapsed_seconds=perf_counter() - started,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
