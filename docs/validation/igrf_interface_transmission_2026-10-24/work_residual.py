"""Separate integration errors in the lower steady Faraday equations.

Keep one complete state fixed. Reuse direct Green samples from two
work rules at identical longitudes, changing only their radial rule.
Retained potential tests pair separately with the FAC, transmission
and free-potential electric fields. These signed contributions must
cancel in the integrated steady equations; small total power alone
does not establish that cancellation.

With one sample directory, test additional potential directions over
the complete saved quadrature instead. This distinguishes missing
spatial tests from retained equations at the assembly nodes; it does
not independently certify that quadrature. No field, mode, interface
condition or tolerance is changed. Source manifests record the kernel
used for each set of samples, which need not be the current kernel.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_ladder import nested_cap_space
from experiments.igrf.boundary_geometry import (
    lower_surface_jacobian,
    potential_boundary_modes,
    refined_lower_potential_traces,
)
from scipy.linalg import cho_factor, cho_solve
from steady_check import (
    INNER,
    boundary_electric,
    igrf_snapshot,
    lower_current_potential,
    read_steady,
)


def lower_test_work(h, geometry, samples, *, current, lifting, closed_knots=None):
    """Pair free-potential tests with the three physical load parts.

    ``current`` and ``lifting`` are amplitudes in the saved sample
    columns, not new source definitions. Use the supplied weights;
    the caller determines whether these include the longitude rule.
    Optional new knots and bounded-cap Green scalars are DF potential
    tests only. They do not alter the full physical solution evaluated
    here. Existing Green gradients also evaluate those scalar tests;
    no additional source integration is necessary.
    """
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    table = dict(samples)
    table["surface_jacobian"] = lower_surface_jacobian(geometry, table)
    free = potential_boundary_modes(trial, geometry, table, trial["projection"], lower=True)
    fields = np.stack(
        (
            samples["current_gradients"] @ current,
            np.cross(table["points"] / INNER, samples["lifting_gradients"] @ lifting),
            free @ h["steady"][: free.shape[-1]],
        ),
        axis=-1,
    )
    field = igrf_snapshot()
    _, electric, drive = boundary_electric(field, table["points"], fields, sheet_current=fields)
    electric = np.concatenate((electric, drive[..., None]), axis=-1)
    moments = np.einsum("pci,pcj,p->ij", free, electric, table["weights"], optimize=True)
    total_K, total_E = fields.sum(axis=-1), electric.sum(axis=-1)
    power = np.einsum("pc,pc,p->", total_K, total_E, table["weights"])
    result = dict(retained_moments=moments, power=float(power))
    if "closed_test_gradients" in samples:
        tests = samples["closed_test_gradients"]
        _, test_E, _ = boundary_electric(field, table["points"], tests, sheet_current=tests)
        result["closed_current_moments"] = np.einsum(
            "pci,pcj,p->ij", tests, electric, table["weights"], optimize=True
        )
        result["closed_current_norm_squared"] = np.einsum(
            "pci,pci,p->i", tests, test_E, table["weights"], optimize=True
        )
    if closed_knots is not None:
        cap_count = 2 * h["cap_coordinates"].shape[1]
        if samples["current_gradients"].shape[-1] != h["current_amplitudes"].shape[1]:
            raise ValueError("Potential-space tests require the same saved current columns.")
        _, added = refined_lower_potential_traces(
            trial,
            table,
            table["surface_jacobian"],
            closed_knots=closed_knots,
            longitude_degree=int(trial["lower_interface_longitude_degree"]),
        )
        for name, gradient in (
            ("knot", added),
            ("cap_scalar", samples["current_gradients"][..., -cap_count:]),
        ):
            tests = np.cross(table["points"][..., None] / INNER, gradient, axis=1)
            _, test_E, _ = boundary_electric(field, table["points"], tests, sheet_current=tests)
            result[name + "_moments"] = np.einsum(
                "pci,pcj,p->ij", tests, electric, table["weights"], optimize=True
            )
            result[name + "_norm_squared"] = np.einsum(
                "pci,pci,p->i", tests, test_E, table["weights"], optimize=True
            )
            if name == "knot":
                # New splines overlap the retained potential space.
                # Measure their genuinely new directions in the full
                # Pedersen metric, not in unprojected column norms.
                _, free_E, _ = boundary_electric(field, table["points"], free, sheet_current=free)
                block = np.einsum("pci,pcj,p->ij", tests, test_E, table["weights"], optimize=True)
                result["knot_gram"] = (block + block.T) / 2
                result["knot_retained_gram"] = (
                    np.einsum("pci,pcj,p->ij", free, test_E, table["weights"], optimize=True)
                    + np.einsum("pci,pcj,p->ij", free_E, tests, table["weights"], optimize=True)
                ) / 2
    return result


def additional_test_residual(
    retained_gram, cross_gram, added_gram, retained_work, added_work, power
):
    """Work on the part of added tests outside the retained space.

    The Schur complement is their physical dissipative norm after an
    invertible subtraction of retained fields. A positive metric gives
    a coordinate-independent dual norm over this finite test span,
    not an error bound for every missing direction. A nonpositive
    computed metric is reported, never repaired by clipping or a cutoff.
    """
    overlap = cho_solve(cho_factor(retained_gram), cross_gram)
    novel = added_gram - cross_gram.T @ overlap
    novel = (novel + novel.T) / 2
    scale = np.sqrt(np.diag(added_gram))
    scaled = novel / scale[:, None] / scale[None, :]
    eigenvalues = np.linalg.eigvalsh(scaled)
    residual = (added_work - overlap.T @ retained_work) / scale
    positive = bool(eigenvalues[0] > 0)
    return dict(
        positive_metric=positive,
        scaled_metric_eigenvalue_range=[float(eigenvalues[0]), float(eigenvalues[-1])],
        relative_dual_work=float(
            np.sqrt(residual @ cho_solve(cho_factor(scaled), residual) / power)
        )
        if positive
        else None,
    )


def sample_coordinates(h, parts):
    """Locate the complete state's currents in a nested preparation."""
    manifest = json.loads((parts / "inputs.json").read_text())
    source_path = Path(manifest["options"]["steady"])
    source, _, metadata = read_steady(source_path)
    if metadata["sha256"] != manifest["provenance"][str(source_path)]:
        raise ValueError("Changed source trial for the saved work samples.")
    # The source preparation can contain additional cap modes. Embed
    # the state using whole balanced coordinates, never a least-squares
    # fit or an individual term of their mean subtraction.
    reduced, kept = nested_cap_space(source, int(h["cap_degree"]), int(h["cap_longitude_degree"]))
    for key in h:
        if key.startswith("trial_") or key in ("current_amplitudes", "lifting", "coordinates"):
            np.testing.assert_array_equal(reduced[key], h[key])
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    current = np.zeros(source["current_amplitudes"].shape[1])
    current[kept[first:] - first] = h["steady"][first:]
    return current, current[: source["coordinates"].shape[1]], manifest


def main():
    """Compare quadrature rules or test missing potential directions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument(
        "--parts",
        type=Path,
        nargs="+",
        required=True,
        help="One full saved rule for spatial tests, or coarse/fine rules for comparison",
    )
    parser.add_argument(
        "--indices", type=int, nargs="+", help="Coarse longitude indices for two-rule comparison"
    )
    parser.add_argument("--closed-knots", type=float, nargs="*", default=[])
    parser.add_argument("--closed-current-degrees", type=int, nargs="*", default=[])
    parser.add_argument("--current-source-order", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite diagnostic evidence.")
    if len(args.parts) not in (1, 2):
        parser.error("Use one rule for spatial tests or two for a quadrature comparison.")
    if len(args.parts) == 1 and args.indices is not None:
        parser.error("Spatial tests integrate every saved longitude, not a selected subset.")
    if (
        args.workers < 1
        or args.current_source_order < 2
        or any(p < 0 for p in args.closed_current_degrees)
    ):
        parser.error("Use positive worker/source orders and nonnegative current degrees.")
    if len(args.parts) == 2 and (
        args.indices is None or args.closed_knots or args.closed_current_degrees
    ):
        parser.error("Quadrature comparison requires indices and does not add spatial tests.")
    h, geometry, metadata = read_steady(args.steady)
    count = int(h["trial_upper_interface_start"])
    with np.load(args.steady) as saved:
        Dpp = saved["D"][:count, :count]
        scale = np.sqrt(np.diag(Dpp))
    coordinates = [sample_coordinates(h, parts) for parts in args.parts]
    manifests = [item[2] for item in coordinates]
    if len(args.parts) == 1:
        parts = args.parts[0]
        current, lifting, manifest = coordinates[0]
        geometry_path = Path(metadata["geometry"])
        if (
            manifest["provenance"][str(geometry_path)]
            != metadata["provenance"][str(geometry_path)]
        ):
            parser.error("Saved samples and state must share identical geometry.")
        paths = [
            args.steady,
            args.steady.with_suffix(".json"),
            geometry_path,
            parts / "inputs.json",
            Path(__file__),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("experiments/igrf/boundary_geometry.py"),
            Path("scripts/tools/check_igrf_source_solve.py"),
            Path("experiments/igrf/boundary_checks.py"),
            Path("experiments/igrf/scalar_sources.py"),
            Path("experiments/igrf/spectral_energy.py"),
        ]
        if args.closed_current_degrees:
            paths += [
                Path("scripts/tools/check_igrf_tube_field.py"),
                Path("scripts/tools/check_igrf_boundary_field.py"),
            ]
            degree = max(args.closed_current_degrees)
            raw = np.zeros((3 * (degree + 1) * 3 + 6, 3 * len(args.closed_current_degrees)))
            # Closed FACs share alpha on both legs, so each test has
            # zero net current without a cap or sheet correction.
            # The complete lower Green gradient is its CF load; the
            # upper load is zero in this boundary-coordinate trial.
            rows = (3 * np.asarray(args.closed_current_degrees)[:, None] + np.arange(3)).ravel()
            raw[rows, np.arange(len(rows))] = 1
        total, started = {}, perf_counter()

        def longitude_work(index):
            path = parts / f"lower-{index:03d}.npz"
            with np.load(path) as saved:
                samples = {k: saved[k] for k in saved.files}
            if args.closed_current_degrees:
                _, samples["closed_test_gradients"] = lower_current_potential(
                    geometry,
                    samples,
                    raw,
                    order=args.current_source_order,
                    radial_degree=degree,
                    longitude_degree=1,
                )
            return lower_test_work(
                h,
                geometry,
                samples,
                current=current,
                lifting=lifting,
                closed_knots=args.closed_knots,
            )

        n = manifest["options"]["longitudes"]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for start in range(0, n, args.workers):
                indices = range(start, min(start + args.workers, n))
                for index, values in zip(indices, pool.map(longitude_work, indices), strict=True):
                    for key, value in values.items():
                        total[key] = total.get(key, 0) + value
                    paths.append(parts / f"lower-{index:03d}.npz")
                    print(
                        "Spatial-test work",
                        index + 1,
                        "/",
                        n,
                        "seconds",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
        reference = np.sqrt(total["power"])
        peak = dict(
            retained=float(
                np.max(np.abs(total["retained_moments"].sum(axis=1)) / scale) / reference
            )
        )
        for name in (
            "knot",
            "cap_scalar",
            *(("closed_current",) if args.closed_current_degrees else ()),
        ):
            normalized = total[name + "_moments"].sum(axis=1) / np.sqrt(
                total[name + "_norm_squared"]
            )
            peak[name] = float(np.max(np.abs(normalized), initial=0) / reference)
        result = dict(
            scope="Additional spatial tests of one unchanged solution at its saved work nodes; not independent work integration accuracy.",
            full_model_accepted=False,
            solved=False,
            steady_sha256=metadata["sha256"],
            component_order=["FAC", "transmission", "free_potential", "drive"],
            normalization="Each moment divided by its dissipative test norm and sqrt(lower power); a test indicator, not a field-error percentage or basis-independent bound.",
            peak_normalized_test_work=peak,
            added_knot_span=additional_test_residual(
                (Dpp + Dpp.T) / 2,
                total["knot_retained_gram"],
                total["knot_gram"],
                total["retained_moments"].sum(axis=1),
                total["knot_moments"].sum(axis=1),
                total["power"],
            )
            if args.closed_knots
            else None,
            knot_ordering="leg, inserted knot, Fourier [1, cos(v), sin(v), ...]",
            cap_scalar_ordering="same as final bounded-cap columns of current_amplitudes",
            closed_current_ordering="declared Legendre degree, Fourier [1, cos(v), sin(v)]",
            options=dict(
                steady=str(args.steady),
                parts=str(parts),
                closed_knots=args.closed_knots,
                closed_current_degrees=args.closed_current_degrees,
                current_source_order=args.current_source_order,
                workers=args.workers,
            ),
            source_manifest=manifest,
            integrals={
                k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in total.items()
            },
            provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            elapsed_seconds=perf_counter() - started,
        )
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Saved potential-space tests", peak, flush=True)
        return
    n0, n1 = [item["options"]["longitudes"] for item in manifests]
    if n1 % n0 or any(not 0 <= i < n0 for i in args.indices):
        parser.error("Use nested longitude rules and indices inside the coarse rule.")
    if manifests[0]["options"]["source_order"] != manifests[1]["options"]["source_order"]:
        parser.error("Hold source integration order fixed in this radial-work control.")
    geometry_path = metadata["geometry"]
    if any(
        m["provenance"][geometry_path] != metadata["provenance"][geometry_path] for m in manifests
    ):
        parser.error("Both sample sets must use the state's identical geometry.")
    paths = [
        args.steady,
        args.steady.with_suffix(".json"),
        Path(geometry_path),
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("cap_ladder.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    rows, totals = [], np.zeros((2, count, 4))
    powers = np.zeros(2)
    for index in args.indices:
        pair, power, longitude = [], [], None
        for rule, (parts, (current, lifting, manifest)) in enumerate(
            zip(args.parts, coordinates, strict=True)
        ):
            n = manifest["options"]["longitudes"]
            path = parts / f"lower-{index * n // n0:03d}.npz"
            with np.load(path) as saved:
                samples = {k: saved[k] for k in saved.files}
            v = np.unique(samples["labels"][:, 1])
            if len(v) != 1 or (longitude is not None and v[0] != longitude):
                raise ValueError("Paired samples must lie at the identical longitude.")
            longitude = float(v[0])
            # Divide out the periodic weight; only radial quadrature
            # changes in this comparison, not the longitude measure.
            samples["weights"] *= n / (2 * np.pi)
            values = lower_test_work(h, geometry, samples, current=current, lifting=lifting)
            moment, dissipation = values["retained_moments"], values["power"]
            pair.append(moment / scale[:, None])
            power.append(dissipation)
            totals[rule] += pair[-1]
            powers[rule] += dissipation
            paths.append(path)
        difference = pair[1] - pair[0]
        reference = np.linalg.norm(pair[1], axis=0)
        row = dict(
            coarse_longitude_index=index,
            longitude=longitude,
            moment_difference_norm_by_component=np.linalg.norm(difference, axis=0).tolist(),
            fine_moment_norm_by_component=reference.tolist(),
            total_moment_difference_norm=float(np.linalg.norm(difference.sum(axis=1))),
            total_fine_moment_norm=float(np.linalg.norm(pair[1].sum(axis=1))),
            lower_power_per_radian=power,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    paths += [parts / "inputs.json" for parts in args.parts]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        solved=False,
        steady_sha256=metadata["sha256"],
        component_order=["FAC", "transmission", "free_potential", "drive"],
        normalization="Each retained test divided by sqrt of its original dissipative work; not a basis-independent error bound.",
        coverage="Matched longitudes only; these sums are not a complete spherical integral.",
        options={
            "steady": str(args.steady),
            "parts": [str(p) for p in args.parts],
            "indices": args.indices,
        },
        source_manifests=manifests,
        signed_moment_sums=totals.tolist(),
        lower_power_sums=powers.tolist(),
        rows=rows,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
