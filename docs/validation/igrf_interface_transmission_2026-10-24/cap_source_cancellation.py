"""Separate source quadrature from cancellation of FAC columns.

Evaluate the identical cap-current polynomial by Clenshaw recurrence,
combine both legs' physical sources BEFORE the Green integration, and
refine transverse and longitude quadrature separately. No field, source,
interface, or model degree is changed. This is a frozen-state audit.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial.legendre import legval
from scripts.tools.check_igrf_boundary_field import (
    curl_free_sheet_kernel,
    endpoint_rule,
    endpoint_sheet_current,
    endpoint_sources,
    upper_current_rule,
)
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, chart_quadrature, igrf_snapshot


def combined_cap_current(
    geometry, points, coefficients, angle, longitude, rule, *, quadrature=endpoint_rule
):
    """Integrate actual sources rather than separately rounded columns.

    Coefficient axes: (polynomial, leg, interleaved Fourier, field).
    The two-leg flux orientation is supplied by endpoint_sources.
    """
    order, longitude_order = rule
    q, weights = quadrature(angle, longitude, order=order, longitude_order=longitude_order)
    m = (coefficients.shape[2] - 1) // 2
    result = np.zeros((*points.shape, coefficients.shape[-1]))
    for start in range(0, len(q), 2048):
        a, v = q[start : start + 2048].T
        positions, flux = endpoint_sources(
            geometry, a, v, radial_degree=0, longitude_degree=0, cap_profile="grazing"
        )
        fourier = source_profile("cap", OUTER / np.cos(a) ** 2, v, 0, m, cap_profile="bounded")
        polynomial = legval(2 * np.sin(a) - 1, coefficients)
        source = np.einsum("lmfp,pm->plf", polynomial, fourier, optimize=True)
        source *= flux
        kernel = curl_free_sheet_kernel(points, positions.reshape(-1, 3), radius=OUTER).reshape(
            len(points), len(a), 2, 3
        )
        result += np.einsum(
            "bplc,plf,p->bcf", kernel, source, weights[start : start + 2048], optimize=True
        )
    return result


def main():
    """Keep fields fixed while isolating two numerical operations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-longitudes", type=int, nargs="+")
    parser.add_argument("--native-probes", type=int, nargs="+")
    parser.add_argument("--source-rule", type=int, nargs=2, action="append")
    parser.add_argument("--graded", action="store_true")
    args = parser.parse_args()
    if args.native_longitudes is None and (args.native_probes or args.source_rule or args.graded):
        parser.error("Focused source controls require native longitudes.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    paths = [
        args.iterate,
        args.iterate.with_suffix(".npz"),
        prep,
        prep.with_suffix(".npz"),
        geometry_path,
    ]
    provenance = {str(p): digest(p) for p in paths}
    if provenance[str(paths[1])] != observed["arrays_sha256"]:
        raise ValueError("Changed frozen state.")
    for p in paths[2:]:
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed physical input.")
    for function in (
        combined_cap_current,
        endpoint_rule,
        endpoint_sources,
        endpoint_sheet_current,
        curl_free_sheet_kernel,
        source_profile,
        tube_jacobian,
        load_tube_geometry,
        upper_work_factor,
        chart_quadrature,
        igrf_snapshot,
        upper_current_rule,
    ):
        p = Path(function.__code__.co_filename)
        provenance[str(p)] = digest(p)
    with np.load(prep.with_suffix(".npz")) as saved:
        h = dict(saved)
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        states = saved["states"]
    states = np.column_stack((states, states[:, 1] - states[:, 0]))
    first = int(h["trial_upper_interface_start"]) + len(h["trial_upper_potential_coordinates"])
    S = h["current_amplitudes"]
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    coefficients = (S @ states[first : first + S.shape[1]])[size : 3 * size]
    coefficients = coefficients.reshape(2, P + 1, width, 3).transpose(1, 0, 2, 3)
    geometry = load_tube_geometry(geometry_path)
    endpoint = geometry["cap"]["boundaries"][OUTER]
    labels = np.array([[a, v, 0.0] for a in (0.04, 0.25, 0.6, 1.2) for v in (0.3, 1.2)])
    points = tube_jacobian(geometry["cap"], labels)[0]
    arrays = dict(coefficients=coefficients, labels=labels, points=points)
    rules = ((32, 32), (32, 64), (48, 64), (64, 96), (96, 128))
    if args.native_longitudes is not None:
        # Isolate bounded cap columns. They carry neither a line source
        # nor its tied transmission potential, so compare identical g.
        full_coefficients = coefficients
        P, M = int(h["cap_degree"]), int(h["cap_longitude_degree"])
        cap = h["cap_coordinates"]
        count = cap.shape[1]
        selected = np.arange(first + S.shape[1] - 2 * count, first + S.shape[1])
        coefficients = (
            (cap @ states[selected].reshape(2, count, 3))
            .reshape(2, P + 1, 2 * M + 1, 3)
            .transpose(1, 0, 2, 3)
        )
        padded = np.zeros_like(full_coefficients)
        padded[: P + 1, :, : 2 * M + 1] = coefficients
        # Also integrate the COMPLETE volume current. Quadrature errors
        # of the large cancelling components may cancel as well; a
        # component error alone cannot certify the total field error.
        coefficients = np.concatenate((padded, full_coefficients), axis=-1)
        factors = Path(observed["options"]["upper_work"])
        manifest = factors / "inputs.json"
        index_path = factors / "upper-indices.npz"
        rule = json.loads(manifest.read_text())["upper_rule"]
        for p in (manifest, index_path):
            provenance[str(p)] = digest(p)
            if provenance[str(p)] != observed["provenance"][str(p)]:
                raise ValueError("Changed native factor geometry.")
        with np.load(index_path) as saved:
            indices = saved["indices"]
        columns = np.searchsorted(indices, selected)
        np.testing.assert_array_equal(indices[columns], selected)
        table = chart_quadrature(
            geometry, "upper", order=rule[0], longitudes=rule[1], coordinate="endpoint_mu"
        )
        _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
        samples, points, labels, weights = [], [], [], []
        for j in args.native_longitudes:
            rows = np.flatnonzero(membership == j)
            if not len(rows):
                parser.error("Choose an existing native longitude index.")
            order = np.lexsort((table["leg"][rows], table["labels"][rows, 0]))
            p = factors / f"upper-{j:03d}.npy"
            provenance[str(p)] = digest(p)
            if provenance[str(p)] != observed["provenance"][str(p)]:
                raise ValueError("Changed factor samples.")
            F = np.load(p, mmap_mode="r")
            y = (F[:, columns] @ states[selected]).reshape(len(rows), 3, 3)
            samples.append(y[order].reshape(-1, 2, 3, 3))
            points.append(table["points"][rows[order]].reshape(-1, 2, 3))
            labels.append(table["labels"][rows[order]].reshape(-1, 2, 3)[:, 0])
            weights.append(table["weights"][rows[order]].reshape(-1, 2))
        points, labels = np.concatenate(points), np.concatenate(labels)
        weights, samples = np.concatenate(weights), np.concatenate(samples)
        B = igrf_snapshot()(points.reshape(-1, 3))[0].reshape(points.shape)
        magnitude = np.linalg.norm(B, axis=-1)
        direction = B / magnitude[..., None]
        rate = (
            MAGNETIC_SCALE_T
            * magnitude
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        arrays.update(
            coefficients=coefficients,
            labels=labels,
            points=points,
            native_samples=samples,
            weights=weights,
            direction=direction,
            rate=rate,
        )
        if args.native_probes is not None:
            take = np.asarray(args.native_probes)
            points, labels = points[take], labels[take]
            weights, samples = weights[take], samples[take]
            direction, rate = direction[take], rate[take]
            arrays.update(
                points=points,
                labels=labels,
                weights=weights,
                native_samples=samples,
                direction=direction,
                rate=rate,
                native_probe_indices=take,
            )
        rules = args.source_rule or ((32, 32), (48, 64))
    records, started = [], perf_counter()
    for rule in rules:
        field = np.stack(
            [
                combined_cap_current(
                    endpoint,
                    x,
                    coefficients,
                    a,
                    v,
                    rule,
                    quadrature=upper_current_rule if args.graded else endpoint_rule,
                )
                for (a, v, _), x in zip(labels, points, strict=True)
            ]
        )
        arrays[f"field_{rule[0]}_{rule[1]}"] = field
        row = dict(
            rule=rule,
            field_norm=np.linalg.norm(field.reshape(-1, field.shape[-1]), axis=0).tolist(),
            elapsed_seconds=perf_counter() - started,
        )
        if args.native_longitudes is not None:
            physical = upper_work_factor(
                (points / OUTER).reshape(-1, 3),
                direction.reshape(-1, 3),
                rate.ravel(),
                weights.ravel(),
                -field.reshape(-1, 3, field.shape[-1]),
                np.zeros_like(points).reshape(-1, 3),
            )[0].reshape(*samples.shape[:-1], field.shape[-1])
            arrays[f"samples_{rule[0]}_{rule[1]}"] = physical
            row["cached_field_difference_relative"] = (
                np.linalg.norm((physical[..., :3] - samples).reshape(-1, 3), axis=0)
                / np.linalg.norm(physical[..., :3].reshape(-1, 3), axis=0)
            ).tolist()
        records.append(row)
        print(row, flush=True)
    # Same nodes and kernel, opposite contraction order: the difference
    # here is arithmetic, not an integration- or resolution change.
    if args.native_longitudes is None:
        columns = endpoint_sheet_current(
            endpoint,
            points[0],
            angle=labels[0, 0],
            longitude=labels[0, 1],
            order=32,
            radial_degree=P,
            longitude_degree=M,
            cap_profile="grazing",
        )
        column_field = np.einsum(
            "bclm,lmf->bcf", columns, coefficients.transpose(1, 0, 2, 3).reshape(2, -1, 3)
        )
        arrays["column_field_probe0"] = column_field
        records.append(
            dict(
                same_rule_contraction_difference=(column_field - arrays["field_32_32"][0]).tolist()
            )
        )
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed input during audit.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                changes_state=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                fields=(
                    ["seed", "step2", "step2-minus-seed"]
                    if args.native_longitudes is None
                    else [
                        "bounded-seed",
                        "bounded-step2",
                        "bounded-difference",
                        "all-volume-seed",
                        "all-volume-step2",
                        "all-volume-difference",
                    ]
                ),
                records=records,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
