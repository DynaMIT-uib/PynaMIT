"""Reconstruct the identical upper current from divergence and curl.

On the complete sphere g=-grad(psi)-n cross grad(eta), with
-Delta psi=div(g) and -Delta eta=curl(g). The prescribed FAC flux
and separating-sheet line measures supply both sources directly.
This independent inverse uses the existing joined-chart Poisson
solver, not endpoint Green samples or a fitted magnetic state.
It changes the numerical boundary inverse, not the coupled model.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import dual_vectors, hodge_fields, splines, surface_poisson
from experiments.igrf.boundary_work import upper_work_factor
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial.legendre import legval
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, chart_quadrature, igrf_snapshot
from upper_chart_hodge import CHARTS, meridian
from upper_current_integrity import grazing_line_sources


def current_potentials(geometry, raw, degree, longitude_degree, rule, *, spline_degree=3):
    """Invert physical volume and line sources with a mean-free gauge.

    Raw rows retain the saved ordering: closed volume, cap leg 0,
    cap leg 1, sheet leg 0, sheet leg 1. Closed currents have no upper
    trace. Rule is (intervals, Fourier order, longitudes, Gauss order).
    Return potentials, net flux and the sampled physical source rows.
    Potentials have all divergence columns before curl columns.
    """
    intervals, m, nv, order = rule
    width, fields = 2 * longitude_degree + 1, raw.shape[-1]
    size = (degree + 1) * width
    if raw.shape[0] != 3 * size + 2 * width or 2 * m >= nv:
        raise ValueError("Use complete current coordinates and resolved longitude quadrature.")
    edges = np.unique(splines(intervals, spline_degree).t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    wq = (np.diff(edges)[:, None] * w).ravel() / 2
    v, dv = np.arange(nv) * 2 * np.pi / nv, 2 * np.pi / nv
    rows = []
    for chart in CHARTS:
        leg = chart[1]
        coefficients = raw[(1 + leg) * size : (2 + leg) * size].reshape(degree + 1, width, fields)
        for value, weight in zip(q, wq, strict=True):
            angle = value * np.pi / 2
            labels = np.column_stack((np.full(nv, angle), v, np.zeros(nv)))
            x, J = tube_jacobian(geometry["cap"], labels)
            jac = J[:, :2, leg].copy()
            jac[:, 0] *= np.pi / 2
            dual, area = dual_vectors(jac)
            W = area * weight * dv
            profile = current_flux_density(
                geometry["cap"]["boundaries"][OUTER],
                angle,
                v,
                radial_degree=0,
                longitude_degree=longitude_degree,
                cap_profile="grazing",
            )
            density = profile @ legval(2 * np.sin(angle) - 1, coefficients)
            charge = np.zeros((nv, 2 * fields))
            charge[:, :fields] = (1 - 2 * leg) * density * (weight * np.pi / 2 * dv)
            rows.append((chart, value, dual, x[:, leg] / OUTER, W, charge))
    _, divergence, curl = grazing_line_sources(geometry, longitude_degree, nv)
    sheet = raw[3 * size : 3 * size + width] - raw[3 * size + width :]
    line = np.column_stack((divergence @ sheet, curl @ sheet))
    # A shared scalar trace carries the sheet once, not once per cap.
    lines = [(CHARTS[0], 0.0, line)]
    charge = sum(row[-1].sum(axis=0) for row in rows) + line.sum(axis=0)
    area = sum(row[-2].sum() for row in rows)
    mean = charge / area
    samples = ((c, q, d, n, W, Q - W[:, None] * mean) for c, q, d, n, W, Q in rows)
    potentials = surface_poisson(
        samples,
        intervals,
        m,
        nv,
        source="current_flux",
        line_sources=lines,
        charts=CHARTS,
        degree=spline_degree,
    )
    return potentials, charge, rows


def main():
    """Compare independent surface inverses at fixed coefficients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--current-check", type=Path, required=True)
    parser.add_argument("--intervals", type=int, nargs="+", default=[64, 96, 128])
    parser.add_argument("--longitude-degree", type=int, default=56)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--quadrature", type=int, default=8)
    parser.add_argument("--spline-degree", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve existing evidence; choose a fresh output.")
    observed = json.loads(args.iterate.read_text())
    check = json.loads(args.current_check.read_text())
    prep = Path(observed["options"]["preparation"])
    factors = Path(observed["options"]["upper_work"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    paths = [
        args.iterate,
        args.iterate.with_suffix(".npz"),
        args.current_check,
        args.current_check.with_suffix(".npz"),
        prep,
        prep.with_suffix(".npz"),
        geometry_path,
        factors / "inputs.json",
        factors / "upper-indices.npz",
    ]
    provenance = {str(p): digest(p) for p in paths}
    for report, p in ((observed, paths[1]), (check, paths[3])):
        if digest(p) != report["arrays_sha256"]:
            raise ValueError("Changed saved arrays.")
    if check["provenance"][str(args.iterate)] != digest(args.iterate):
        raise ValueError("Compare the same frozen state.")
    for p in paths[4:]:
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed physical input.")
    for function in (
        current_potentials,
        dual_vectors,
        hodge_fields,
        surface_poisson,
        current_flux_density,
        load_tube_geometry,
        tube_jacobian,
        chart_quadrature,
        grazing_line_sources,
        igrf_snapshot,
        upper_work_factor,
        meridian,
    ):
        p = Path(function.__code__.co_filename)
        provenance[str(p)] = digest(p)
    with np.load(prep.with_suffix(".npz")) as saved:
        # No lower-potential coordinate matrix is needed by this audit.
        h = {
            k: saved[k]
            for k in (
                "trial_upper_interface_start",
                "trial_upper_potential_coordinates",
                "current_amplitudes",
                "current_degree",
                "current_longitude_degree",
            )
        }
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        states = saved["states"]
    states = np.column_stack((states, states[:, 1] - states[:, 0]))
    with np.load(args.current_check.with_suffix(".npz")) as saved:
        np.testing.assert_array_equal(saved["states"], states)
        old_current = saved["current"]
    lower = int(h["trial_upper_interface_start"])
    first = lower + h["trial_upper_potential_coordinates"].shape[-1]
    coordinates = h["current_amplitudes"]
    raw = coordinates @ states[first : first + coordinates.shape[1]]
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    native_rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
    geometry = load_tube_geometry(geometry_path)
    table = chart_quadrature(
        geometry,
        "upper",
        order=native_rule[0],
        longitudes=native_rule[1],
        coordinate="endpoint_mu",
    )
    _, J = tube_jacobian(geometry["cap"], table["labels"])
    table["surface_jacobian"] = J[np.arange(len(J)), :2, table["leg"]]
    n, W = table["points"] / OUTER, table["weights"]
    B = igrf_snapshot()(table["points"])[0]
    magnitude = np.linalg.norm(B, axis=1)
    direction = B / magnitude[:, None]
    rate = (
        MAGNETIC_SCALE_T
        * magnitude
        / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
        / REFERENCE_RADIUS_M
    )
    old_factor = upper_work_factor(n, direction, rate, W, old_current, np.zeros_like(n))[0]
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    full = np.empty_like(old_factor.reshape(-1, 3, 3))
    for j in range(native_rule[1]):
        p = factors / f"upper-{j:03d}.npy"
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed native factor.")
        F = np.load(p, mmap_mode="r")
        # Homogeneous full magnetic field: no reference drive is added.
        full[membership == j] = (F[:, :-1] @ states[indices]).reshape(-1, 3, 3)
    full = full.reshape(-1, 3)
    norms = np.linalg.norm(full, axis=0)
    arrays = dict(
        states=states,
        native_current=old_current,
        native_samples=full,
        points=table["points"],
        labels=table["labels"],
        leg=table["leg"],
        weights=W,
    )
    records, previous, started = [], None, perf_counter()
    for intervals in args.intervals:
        rule = (intervals, args.longitude_degree, args.longitudes, args.quadrature)
        potentials, charge, _ = current_potentials(
            geometry, raw, P, M, rule, spline_degree=args.spline_degree
        )
        _, cf, df = hodge_fields(
            potentials,
            table,
            intervals,
            args.longitude_degree,
            charts=CHARTS,
            coordinate=meridian,
            radius=OUTER,
            degree=args.spline_degree,
        )
        current = -cf - df
        factor = upper_work_factor(n, direction, rate, W, current, np.zeros_like(n))[0]
        corrected = full + factor - old_factor
        difference = current - old_current
        row = dict(
            intervals=intervals,
            spline_degree=args.spline_degree,
            elapsed_seconds=perf_counter() - started,
            current_relative=np.sqrt(
                np.einsum("pci,pci,p->i", difference, difference, W)
                / np.einsum("pci,pci,p->i", old_current, old_current, W)
            ).tolist(),
            load_change_relative=(np.linalg.norm(factor - old_factor, axis=0) / norms).tolist(),
            power_ratio=(np.linalg.norm(corrected, axis=0) ** 2 / norms**2).tolist(),
            cross_work_ratio=(np.sum(full * corrected, axis=0) / norms**2).tolist(),
            net_source=charge.tolist(),
        )
        if previous is not None:
            row["refinement_change_relative"] = (
                np.linalg.norm(factor - previous, axis=0) / norms
            ).tolist()
        arrays[f"current_k{intervals}"] = current
        arrays[f"potentials_k{intervals}"] = potentials
        previous = factor
        records.append(row)
        print(row, flush=True)
    if any(digest(Path(p)) != value for p, value in provenance.items()):
        raise ValueError("Changed input during the comparison.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                changes_state=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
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
