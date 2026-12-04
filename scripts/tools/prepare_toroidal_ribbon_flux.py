"""Toroidal flux on fixed field-line ribbons from physical currents.

On each shell let F a be the transported current load, L the positive
surface Poisson operator and D the oriented evaluation on ribbon legs.
The flux is integral D L^-1 F a dr. Here we solve for the *tests*,
not the currents: integrate F.T L^-1 D.T once, then apply it to states,
rates or endpoint differences. The field-line paths, current sheets,
angular trial and gauge are identical to the independent forward solver.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scripts.tools.observe_native_ribbon_flux import (
    INNER,
    OUTER,
    CurrentBasis,
    cap_coordinate,
    fourier,
    load_tube_geometry,
    poisson_inverse,
    ribbon_edges,
    shell_current_source,
)


def leg_difference_loads(form, radius, edges, incidence):
    """Point-evaluation differences in the joined shell trial."""
    load = np.zeros((*form.shape, incidence.shape[1]))
    for chart_index, (region, leg) in enumerate(form.charts):
        take = [i for i, edge in enumerate(edges) if edge[:2] == (region, leg)]
        if not take:
            continue
        apex, longitude = np.array([edges[i][2:] for i in take]).T
        q = (
            np.sqrt(OUTER * (apex - radius) / (apex * (OUTER - radius)))
            if region == "closed"
            else cap_coordinate(np.arcsin(np.sqrt(1 - OUTER / apex)), radius)[0]
        )
        local = np.arange(form.local_count)
        if chart_index < len(form.charts) // 2:
            local = local[::-1]
        rows = chart_index * (form.local_count - 1) + local
        load[rows] += np.einsum(
            "pi,pm,pk->imk",
            form.bases[chart_index](q),
            fourier(longitude, (form.width - 1) // 2)[0],
            incidence[take],
        )
    return load


def toroidal_flux_weights(geometry, coordinates, ribbons, rule, *, radial_order):
    """Integrate the flux map on both sides of closed apexes."""
    edges, incidence = ribbon_edges(ribbons)
    top = np.array([u if region == "closed" else OUTER for region, _, u, _ in edges])
    breaks = np.unique(np.r_[INNER, top])
    x, w = roots_legendre(radial_order)
    weights = np.zeros((len(ribbons), coordinates["regular"].shape[1]))
    max_residual = 0.0
    for lo, hi in zip(breaks[:-1], breaks[1:], strict=True):
        # r=hi-s² removes a closed line's integrable apex singularity.
        s = (x + 1) * np.sqrt(hi - lo) / 2
        for r, dr in zip(hi - s**2, w * s * np.sqrt(hi - lo), strict=True):
            take = np.flatnonzero(r < top)
            source = shell_current_source(
                geometry,
                coordinates,
                r,
                (rule["intervals"], rule["m"], rule["longitudes"], rule["order"]),
                degree=rule["degree"],
            )
            form = source.form
            load = leg_difference_loads(form, r, [edges[i] for i in take], incidence[take])
            # Inactive ribbons have no load above their apex.
            active = np.flatnonzero(np.any(incidence[take], axis=0))
            solve, _ = poisson_inverse(form, rtol=rule["rtol"])
            dual = solve(load[..., active])
            potentials = np.zeros((*form.shape, 2, len(active)))
            potentials[..., 0, :] = dual  # only radial current on this shell
            weights[active] += dr * source.source_adjoint(potentials).T
            for k, j in enumerate(active):
                work = form.gradient_work(form.gradient(dual[..., k])).ravel()
                rhs = load[..., j].ravel().copy()
                work[form.fixed], rhs[form.fixed] = 0, 0
                max_residual = max(max_residual, np.linalg.norm(work - rhs))
        print("Integrated toroidal flux weights through radius", hi, flush=True)
    return weights, float(max_residual)


def main():
    """Prepare one map for a fixed geometry and current space."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument(
        "--trajectory", type=Path, required=True, help="Geometry and current space only"
    )
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--radial-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    binary = a.output.with_suffix(".npz")
    if a.output.suffix != ".json" or a.output.exists() or binary.exists():
        parser.error("Choose a fresh JSON/NPZ pair.")
    trfile = a.trajectory.with_suffix(".json")
    tr, paths = (json.loads(f.read_text()) for f in (trfile, a.paths))
    gp = Path(tr["geometry"])
    rule = json.loads(a.controls.read_text())["toroidal"]
    provenance = {}
    for f in (
        trfile,
        a.paths,
        a.controls,
        gp,
        Path(__file__),
        *(
            Path(fn.__code__.co_filename)
            for fn in (
                shell_current_source,
                poisson_inverse,
                ribbon_edges,
                cap_coordinate,
                fourier,
            )
        ),
    ):
        with f.open("rb") as stream:
            provenance[str(f)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not (provenance[str(gp)] == tr["provenance"][str(gp)] == paths["geometry_sha256"]):
        raise ValueError("Different field-line geometry.")
    geo = load_tube_geometry(gp)
    current = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    ribbons = [
        dict(region=region, leg=leg, apex_bounds=u, longitude_bounds=v)
        for region, leg, _, _, u, v in paths["paths"]
    ]
    weights, residual = toroidal_flux_weights(
        geo, current, ribbons, rule, radial_order=a.radial_order
    )
    np.savez_compressed(binary, weights=weights)
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        scope=__doc__,
        paths=paths["paths"],
        geometry_sha256=provenance[str(gp)],
        current_basis=tr["current_basis"],
        rule=rule,
        radial_order=a.radial_order,
        max_absolute_poisson_work_residual=residual,
        sha256=digest,
        provenance=provenance,
        units="Dimensionless flux per current coordinate; multiply by B_scale a_ref² for Wb.",
    )
    a.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
