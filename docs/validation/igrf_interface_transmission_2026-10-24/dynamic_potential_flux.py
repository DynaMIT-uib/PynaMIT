"""Observe lower magnetic flux without truncating its free potential.

For rho=-Delta_S chi, the free-space normal field is Br=Delta_S(T*rho),
where T is the bounded potential-energy kernel. The surface divergence
theorem gives its patch flux as integral_boundary nu.grad_S(T*rho) dl.
Thus only a first derivative of the exact kernel is needed, evaluated
on the saved perimeter. No pointwise Laplacian, harmonic tail fit or
new physical state is introduced. Keep reflected/upper/current fields
at the recorded harmonic degree; replace only the free potential.

The kernel gradient is bounded but has a directional cusp at a source.
Source and perimeter quadrature still require independent refinement.
Exact coincident point-source quadrature is unsupported: it needs a
source-cell integral, not a dropped or softened diagonal.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from dynamic_flux_check import band_normal_rate
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from patch_grid import patch_area, patch_grid, potential_knots
from potential_source_energy import lifting_sources
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from weak_potential_energy import potential_sources


def potential_flux_edges(points, tangent, source_points, charges, *, radius, batch_size=8):
    """Return each weighted edge's flux contribution, with field axes.

    nu*dl = tangent cross n for the supplied oriented perimeter. With
    d=|x-y|/a, grad_x T=-(x-y)/[4*pi*|x-y|*(1+d/2)] before tangential
    projection. The conormal is tangent, so that projection cancels
    in the dot product. Direct coordinate subtraction retains close
    separations without cancellation of large squared radii.
    """
    conormal = np.cross(tangent, points / radius)
    result = np.empty((len(points), charges.shape[1]))
    for first in range(0, len(points), batch_size):
        selected = slice(first, first + batch_size)
        delta = points[selected, None] - source_points
        distance = np.linalg.norm(delta, axis=-1)
        if np.any(distance == 0):
            raise ValueError("Coincident sources require integrated source cells.")
        kernel = -np.einsum("pc,psc->ps", conormal[selected], delta)
        kernel /= 4 * np.pi * distance * (1 + distance / (2 * radius))
        result[selected] = kernel @ charges
    return result


def main():
    """Reobserve one saved strip without changing its electric field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-report", type=Path, required=True)
    parser.add_argument("--field-file", type=Path, required=True)
    parser.add_argument(
        "--band", type=Path, help="Optional next magnetic band on the same states/rates."
    )
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--tied-source-order", type=int, required=True)
    parser.add_argument("--flux-order", type=int, default=32)
    parser.add_argument(
        "--perimeter-order",
        type=int,
        help="Refine magnetic flux only; keep the saved electric integral.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    started, provenance = perf_counter(), {}
    patch = json.loads(args.patch_report.read_text())
    history = Path(patch["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    if hr["sha256"] != patch["history_sha256"]:
        parser.error("Changed trajectory.")
    reference, energy_path = (Path(hr["options"][k]) for k in ("reference", "energy"))
    er = json.loads(energy_path.with_suffix(".json").read_text())
    for path, digest in (
        (history, hr["sha256"]),
        (energy_path, er["sha256"]),
        (args.field_file, patch["provenance"][str(args.field_file)]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(f"Changed evidence: {path}")
        provenance[str(path)] = digest
    h, geometry, parent = read_steady(reference)
    if er["reference_sha256"] != parent["sha256"] or hr["reference_sha256"] != parent["sha256"]:
        parser.error("All fields must use the same physical trial.")
    if er["geometry_sha256"] != hr["geometry_sha256"]:
        parser.error("Magnetic and electric fields use different geometry.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    with np.load(history) as saved:
        states, rates, times = saved["state"].T, saved["rate"].T, saved["times"]
    points, _, charges, _ = potential_sources(
        trial,
        geometry,
        rates[:lc],
        order=args.order,
        longitudes=args.longitudes,
        degree=1,
        radial_source="continuous",
    )
    tied_points, _, tied_charges = lifting_sources(
        h,
        geometry,
        igrf_snapshot(),
        rates[first:],
        order=args.tied_source_order,
        longitudes=args.longitudes,
    )
    points = np.concatenate((points, tied_points.reshape(-1, 3)))
    charges = np.concatenate((charges, tied_charges.reshape(-1, len(times))))
    with np.load(args.field_file) as saved:
        table = dict(saved)
    electric = table["incidence"].T @ np.einsum("pc,pct->pt", table["tangent"], table["electric"])
    bounds = (table["labels"][:, 1].min(), table["labels"][:, 1].max())
    leg = int(table["leg"][0])
    edges = OUTER + np.asarray(patch["options"]["offsets"])
    knots = potential_knots(h)
    if args.perimeter_order is not None:
        table, tangent, incidence, patches = patch_grid(
            geometry, leg, edges, bounds, knots, order=args.perimeter_order
        )
        table.update(tangent=tangent, incidence=incidence, patches=patches)
    free_flux = table["incidence"].T @ potential_flux_edges(
        table["points"], table["tangent"], points, charges, radius=INNER
    )
    print("Direct free-potential flux ready", perf_counter() - started, flush=True)
    with np.load(energy_path) as saved:
        degree = int(saved["energy_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        chi = saved["lower_jump"] @ rates
        free_normal = -(ell * (ell + 1) / (INNER * (2 * ell + 1)))[:, None] * chi
        normal = potential_modes(ell, INNER, chi, saved["upper_trace"] @ rates)[0]
        normal += saved["current_normal"][0] @ rates[-saved["current_normal"].shape[-1] :]
    fields = [(basis, normal, free_normal)]
    if args.band is not None:
        report = json.loads(args.band.with_suffix(".json").read_text())
        digest = hashlib.sha256(args.band.read_bytes()).hexdigest()
        if (
            digest != report["sha256"]
            or report["reference_sha256"] != parent["sha256"]
            or report["geometry_sha256"] != hr["geometry_sha256"]
        ):
            parser.error("The added band must use the identical physical trial and geometry.")
        low, high = report["band"]
        if low != degree + 1:
            parser.error("The added band must follow the baseline without a gap or overlap.")
        basis = SHBasis(high, high, min_degree=low, legendre_method="scipy")
        ell = np.asarray(basis.n)
        with np.load(args.band) as saved:
            np.testing.assert_array_equal(
                saved["state_amplitudes"], np.column_stack((states, rates))
            )
            normal = band_normal_rate(saved, len(times))
            free_normal = (
                -(ell * (ell + 1) / (INNER * (2 * ell + 1)))[:, None]
                * saved["lower_jump"][:, len(times) :]
            )
        fields.append((basis, normal, free_normal))
        degree = high
        provenance[str(args.band)] = digest
        provenance[str(args.band.with_suffix(".json"))] = hashlib.sha256(
            args.band.with_suffix(".json").read_bytes()
        ).hexdigest()
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    rows = []
    for column, (i, j) in enumerate(table["patches"]):
        interior, area = patch_area(
            geometry, leg, edges[[i, j]], bounds, knots, order=args.flux_order
        )
        dS = np.einsum("pc,pc->p", area, interior["points"] / INNER)
        original, truncated = np.zeros(len(times)), np.zeros(len(times))
        for basis, normal, free_normal in fields:
            Y = spherical_arrays(interior["points"], basis, include_gradient=False)[2]
            observed = dS @ Y
            original += observed @ normal
            truncated += observed @ free_normal
        flux = original - truncated + free_flux[column]
        rows.append(
            dict(
                apex_bounds=edges[[i, j]].tolist(),
                circulation_V=(electric[column] * unit).tolist(),
                original_flux_rate_V=(original * unit).tolist(),
                truncated_free_flux_V=(truncated * unit).tolist(),
                direct_free_flux_V=(free_flux[column] * unit).tolist(),
                source_resolved_flux_rate_V=(flux * unit).tolist(),
                faraday_defect_V=((electric[column] + flux) * unit).tolist(),
            )
        )
    for path in (
        args.patch_report,
        reference,
        reference.with_suffix(".json"),
        history.with_suffix(".json"),
        energy_path.with_suffix(".json"),
        Path(parent["geometry"]),
        Path(__file__),
        Path(__file__).with_name("weak_potential_energy.py"),
        Path(__file__).with_name("potential_source_energy.py"),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=hr["sha256"],
                times=times.tolist(),
                remaining_field_degree=degree,
                leg=leg,
                longitude_bounds=list(bounds),
                rows=rows,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance=provenance,
                elapsed_seconds=perf_counter() - started,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Saved direct-source patch flux", args.output, flush=True)


if __name__ == "__main__":
    main()
