"""Independent two-field lower magnetic energy on one saved trajectory.

Integrate the scalar-difference Green form, including the current-tied
lower potential. No harmonic split, reused smooth moments, gradient
subtraction or symmetrized normal action enters that energy. The normal
action is evaluated alongside it ONLY for comparison. Preserve the
directional pairings, flux defects and observation integrands.

This checks one test/rate pair, not a new energy matrix or trajectory.
All values use the audit's mu0=1 units. Coordinate normalization changes
neither physical field; the two saved scale factors restore its units.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from experiments.igrf.scalar_sources import lower_scalar_source, read_lower_scalar_sources
from potential_energy_quadrature import source_potential_integrals
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    interpolate_lower_potential_gradient,
)
from scripts.tools.check_igrf_source_solve import chart_quadrature


def main():
    """Compare the complete scalar in two independent Green forms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--lower-index", type=int, required=True)
    parser.add_argument("--time-index", type=int, default=1)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--source-order", type=int, required=True)
    parser.add_argument("--source-longitude-order", type=int, default=24)
    parser.add_argument(
        "--probe", nargs=4, action="append", metavar=("REGION", "ANGLE", "LONGITUDE", "LEG")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples_path = args.output.with_suffix(".samples.npz")
    if args.output.exists() or samples_path.exists():
        parser.error("Refusing to overwrite independent energy evidence.")
    if min(args.order, args.longitudes, args.source_order, args.source_longitude_order) < 1:
        parser.error("Quadrature orders and longitude count must be positive.")
    started = time.monotonic()
    report = json.loads(args.history.with_suffix(".json").read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Changed saved trajectory.")
    steady_path = Path(report["options"]["steady"])
    geometry_path = Path(json.loads(steady_path.read_text())["options"]["geometry"])
    for path in (steady_path, geometry_path):
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    with np.load(args.history) as saved:
        h = {k: saved[k] for k in saved if k.startswith("trial_")}
        h.update(read_lower_scalar_sources(saved, kinds=("lifting",)))
        if "lower_lifting_values" not in h:
            parser.error("Use a saved conforming scalar source, including its slopes and traces.")
        trial = {k[6:]: v for k, v in h.items() if k.startswith("trial_")}
        lc = int(trial["upper_interface_start"])
        times = saved["times"]
        if not 0 <= args.lower_index < lc or not 0 <= args.time_index < len(times):
            parser.error("Select a valid free lower-potential coordinate and sample time.")
        rate = saved["rate"][args.time_index]
        fields = np.column_stack((np.zeros_like(rate), rate))
        fields[args.lower_index, 0] = 1
        metric = saved["H"]
        norms = np.sqrt(np.einsum("ik,ij,jk->k", fields, metric, fields))
        if not np.all(np.isfinite(norms) & (norms > 0)):
            parser.error("The selected test and rate need positive resolved magnetic norms.")
        fields /= norms
        assembled = fields.T @ metric @ fields
        assembled_lower = fields.T @ saved["lower_free_space_gram"] @ fields
        del metric
    first = lc + len(trial["upper_potential_coordinates"])
    count = h["lower_lifting_values"].shape[-1]
    values, source, interpolation = lower_scalar_source(
        h, {}, amplitudes=fields[first : first + count]
    )

    def scalar_lifting(table, *, include_gradient):
        """Evaluate the contracted scalar and its gradient."""
        scalar = evaluate_lower_source_interpolant(
            values, source, table["labels"], table["region"], table["leg"], **interpolation
        )
        gradient = None
        if include_gradient:
            gradient = interpolate_lower_potential_gradient(
                values, source, table, table["surface_jacobian"], **interpolation
            )
        return scalar, gradient

    with np.load(geometry_path) as data:
        geometry = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    paths = [args.history.with_suffix(".json"), steady_path, geometry_path]
    paths += sorted(Path(__file__).parent.glob("*.py"))
    paths += sorted(Path("scripts/tools").glob("check_igrf_*.py"))
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        complete=False,
        history_sha256=digest,
        time=float(times[args.time_index]),
        field_scales=norms.tolist(),
        assembled_magnetic_gram=assembled.tolist(),
        assembled_lower_gram=assembled_lower.tolist(),
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    breaks = h.get("lower_source_breakpoints", ())
    targets = None
    if args.probe:
        probes = []
        for region, angle, longitude, leg in args.probe:
            angle, longitude, leg = float(angle), float(longitude), int(leg)
            if (
                region not in ("closed", "cap")
                or not 0 < angle < np.pi / 2
                or leg not in (0, 1)
                or not np.isfinite(longitude)
            ):
                parser.error("A probe needs closed/cap, an interior angle, longitude and leg0/1.")
            probes.append((region, angle, longitude, leg))
    else:
        targets = chart_quadrature(
            geometry,
            "inner",
            order=args.order,
            longitudes=args.longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(trial["lower_interface_intervals"]),
            radial_breakpoints=breaks,
        )
        ordering = np.lexsort(
            (targets["leg"], targets["labels"][:, 0], targets["region"], targets["labels"][:, 1])
        )
        targets = {k: v[ordering] for k, v in targets.items()}
        probes = [
            ("cap" if r else "closed", q[0], q[1], int(leg))
            for q, r, leg in zip(targets["labels"], targets["region"], targets["leg"], strict=True)
        ]
    scalar = np.empty((len(probes), 2))
    normal = np.empty_like(scalar)
    density = np.empty((len(probes), 2, 2))
    integrals = source_potential_integrals(
        geometry,
        trial,
        trial["projection"],
        fields[:lc],
        probes,
        order=args.source_order,
        longitude_order=args.source_longitude_order,
        energy_density=True,
        scalar_lifting=scalar_lifting,
        radial_breakpoints=breaks,
    )
    print("Integrating complete scalar pairs", len(probes), "observations", flush=True)
    for i, (value, field, pair) in enumerate(integrals):
        scalar[i], normal[i], density[i] = value, field, pair
        if (i + 1) % 64 == 0 or i + 1 == len(probes):
            result.update(completed_observations=i + 1, elapsed_seconds=time.monotonic() - started)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print("Scalar difference", i + 1, "/", len(probes), flush=True)
    if targets is not None:
        weights = targets["weights"]
        centered = scalar - scalar[0]
        mean = weights @ centered / weights.sum()
        centered -= mean
        positive = np.einsum("p,pij->ij", weights, density)
        directed = -centered.T @ (weights[:, None] * normal)
        result.update(
            difference_form_gram=positive.tolist(),
            directed_normal_gram=directed.tolist(),
            difference_from_assembled_lower=(positive - assembled_lower).tolist(),
            normal_field_flux=(weights @ normal).tolist(),
            scalar_mean=(scalar[0] + mean).tolist(),
            observation_area=float(weights.sum()),
        )
    else:
        result.update(
            probes=probes, scalar=scalar.tolist(), normal=normal.tolist(), density=density.tolist()
        )
    np.savez_compressed(
        samples_path, **(targets or {}), scalar=scalar, normal=normal, density=density
    )
    result.update(
        complete=True,
        whole_sphere=targets is not None,
        elapsed_seconds=time.monotonic() - started,
        samples=str(samples_path),
        samples_sha256=hashlib.sha256(samples_path.read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved independent scalar difference check", args.output, flush=True)


if __name__ == "__main__":
    main()
