"""Observe toroidal ribbon flux without a global harmonic cutoff.

On each sphere, -Delta_S psi=j_r and b_T=-n cross grad_S psi, so
A_T=psi*n and A_T.dl=psi*dr. Boundary arcs on a sphere contribute
zero. Integrate the actual field-line legs, using their labels on
each sphere; these are not radial conducting lines. A radius-dependent
scalar gauge cancels around each complete ribbon.

The source includes volume FACs, logarithmic currents and separating
sheets. Only the auxiliary Poisson space and radial integration are
approximated. Observe saved ODE rates and magnetic endpoint changes
in the same shell solves. No time differencing defines a rate. This
changes no evolution,
current, boundary load or electric field. Replacing the finite-band
toroidal flux is a sector control, not full Faraday acceptance: the
poloidal field and both potential continuations still need controls.
"""

# Reuse the frozen experiment's source and surface operators.
# ruff: noqa: E402

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre

AUDIT = (
    Path(__file__).resolve().parents[2] / "docs/validation/igrf_interface_transmission_2026-10-24"
)
sys.path.insert(0, str(AUDIT))

# isort: split
from current_basis import CurrentBasis
from experiments.igrf.surface_scalar import fourier
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import cap_coordinate, shell_current_source
from surface_form import poisson_inverse


def ribbon_edges(ribbons):
    """Return unique oriented field-line legs and edge/ribbon incidence.

    Every edge integral is oriented from the lower sphere upward.
    Closed ribbon orientation is lower leg 0 -> apex -> lower leg 1;
    a cap ribbon goes upper -> lower on its chosen hemisphere.
    """
    edges, columns = {}, []
    for row in ribbons:
        region, leg = row["region"], row["leg"]
        u0, u1 = row["apex_bounds"]
        v0, v1 = row["longitude_bounds"]
        if not (u0 <= u1 and v0 <= v1 and (u0 != u1) != (v0 != v1)):
            raise ValueError("Vary exactly one ordered field-line label along a ribbon.")
        if region == "closed" and INNER < u0 <= u1 < OUTER:
            legs = ((0, 1), (1, -1))
        elif region == "cap" and OUTER < u0 <= u1 and leg in (0, 1):
            legs = ((leg, -1),)
        else:
            raise ValueError("Use interior closed apexes or cap apexes above the upper sphere.")
        column = {}
        for side, sign in legs:
            for u, v, direction in ((u0, v0, 1), (u1, v1, -1)):
                edge = (region, side, u, v)
                index = edges.setdefault(edge, len(edges))
                column[index] = sign * direction
        columns.append(column)
    incidence = np.zeros((len(edges), len(ribbons)))
    for j, column in enumerate(columns):
        for i, sign in column.items():
            incidence[i, j] = sign
    return list(edges), incidence


def shell_potential(geometry, coordinates, radius, edges, rule):
    """Evaluate the joined Poisson scalar on active physical legs.

    Keep each chart's actual, radius-dependent spline knots. The
    scalar's arbitrary constant cancels only after oriented assembly.
    Report the independently recomputed source residual, not just CG's
    recursive tolerance; neither is a pointwise field-error bound.
    """
    source = shell_current_source(
        geometry,
        coordinates,
        radius,
        (rule["intervals"], rule["m"], rule["longitudes"], rule["order"]),
        degree=rule["degree"],
    )
    form = source.form
    count = coordinates["regular"].shape[1]
    loads = source.source_load(np.eye(count))[..., 0, :]
    solve, _ = poisson_inverse(form, rtol=rule["rtol"])
    potential = solve(loads)
    patch, coordinate, longitude = [], [], []
    for region, leg, u, v in edges:
        # u=r+(R-r)*sin(theta)^2 on a closed shell; its joined
        # coordinate is sin(theta)*sqrt(R/u). These are the same
        # field-line labels used by the transported current source.
        q = (
            np.sqrt(OUTER * (u - radius) / (u * (OUTER - radius)))
            if region == "closed"
            else cap_coordinate(np.arcsin(np.sqrt(1 - OUTER / u)), radius)[0]
        )
        patch.append(form.charts.index((region, leg)))
        coordinate.append(q)
        longitude.append(v)
    patch, coordinate = np.asarray(patch), np.asarray(coordinate)
    values = np.empty((len(edges), form.width, count))
    # Above a closed line's apex only the other legs remain. Evaluate
    # just the occupied charts, with their actual knots and joined
    # coefficient orientation. No artificial sample is added to an
    # empty chart merely to construct a sparse design matrix.
    for i in np.unique(patch):
        local = np.arange(form.local_count)
        if i < len(form.charts) // 2:
            local = local[::-1]
        coefficients = potential[i * (form.local_count - 1) + local]
        basis = form.bases[i]
        values[patch == i] = BSpline(basis.t, coefficients, basis.k)(coordinate[patch == i])
    values = np.einsum("pm,pmf->pf", fourier(longitude, rule["m"])[0], values)
    work = np.column_stack(
        [form.gradient_work(form.gradient(potential[..., i])).ravel() for i in range(count)]
    )
    rhs = loads.reshape(-1, count).copy()
    work[form.fixed], rhs[form.fixed] = 0, 0
    return values, dict(
        net_current=np.asarray(source.net_source @ np.eye(count)).tolist(),
        poisson_residual_norm=np.linalg.norm(work - rhs, axis=0).tolist(),
        source_norm=np.linalg.norm(rhs, axis=0).tolist(),
        area_relative_error=float(form.weights.sum() / (4 * np.pi * radius**2) - 1),
    )


def toroidal_ribbon_flux(geometry, coordinates, amplitudes, ribbons, rule, *, radial_order):
    """Integrate all ribbons together, preparing each sphere once.

    Split at closed-line apexes. In each radial interval use r=hi-s^2
    with its exact Jacobian, resolving the square-root turning point.
    A closed edge exists only below its own apex; both hemispheres
    end there together. No endpoint displacement or clipping is used.
    ``radial_order`` is the Gauss order per radial interval, not the
    number of physical modes. Return flux in benchmark units.
    """
    coordinates = dict(
        coordinates,
        regular=coordinates["regular"] @ amplitudes,
        logarithmic=coordinates["logarithmic"] @ amplitudes,
    )
    edges, incidence = ribbon_edges(ribbons)
    top = np.asarray([u if region == "closed" else OUTER for region, _, u, _ in edges])
    breaks = np.unique(np.r_[INNER, top])
    flux = np.zeros((len(ribbons), amplitudes.shape[1]))
    z, w = roots_legendre(radial_order)
    shells = []
    for lo, hi in zip(breaks[:-1], breaks[1:], strict=True):
        s = np.sqrt(hi - lo) * (z + 1) / 2
        for radius, weight in zip(hi - s**2, np.sqrt(hi - lo) * s * w, strict=True):
            active = np.flatnonzero(radius < top)
            values, detail = shell_potential(
                geometry, coordinates, radius, [edges[i] for i in active], rule
            )
            flux += weight * (incidence[active].T @ values)
            shells.append(dict(radius=float(radius), weight=float(weight), **detail))
        print("Observed toroidal ribbons through radius", hi, "shells", len(shells), flush=True)
    return flux, dict(radial_order=radial_order, radial_breaks=breaks.tolist(), shells=shells)


def main():
    """Compare native and harmonic flux on the same saved ribbons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--radial-orders", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.radial_orders) < 2:
        parser.error("Use fresh output and radial orders >=2.")
    started = perf_counter()
    observed = json.loads(args.observation.read_text())
    provenance = dict(observed["provenance"])
    for name, digest in provenance.items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
    saved, report = read_arrays(
        Path(observed["options"]["trajectory"]).with_suffix(".npz"), provenance
    )
    if report["sha256"] != observed["trajectory_sha256"]:
        raise ValueError("The ribbon observation belongs to a different trajectory.")
    np.testing.assert_array_equal(saved["times"], observed["times_s"])
    for name, digest in report["provenance"].items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
        provenance[name] = digest
    for path in (args.observation, args.controls, Path(__file__)):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    geometry = load_tube_geometry(Path(report["geometry"]))
    current = CurrentBasis(geometry, **report["current_basis"])
    rule = json.loads(args.controls.read_text())["toroidal"]
    rows = [
        row
        for row in observed["ribbons"]
        if row["order"] == max(observed["options"]["orders"])
        and row["flux_order"] == max(observed["options"]["flux_orders"])
    ]
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    nt = len(saved["times"])
    # A linear magnetic observation: the first columns give dPhi/dt;
    # the others give Phi(t_b)-Phi(t_a) without using a derivative.
    fields = np.column_stack((saved["amplitude_rates"], np.diff(saved["amplitudes"], axis=1)))
    coordinates = current.coordinates()
    result = dict(
        scope=__doc__,
        trajectory_sha256=report["sha256"],
        original_observation=str(args.observation),
        times_s=saved["times"].tolist(),
        controls=rule,
        refinements=[],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
        completed=False,
        full_model_accepted=False,
    )
    for order in args.radial_orders:
        flux, detail = toroidal_ribbon_flux(
            geometry, coordinates, fields, rows, rule, radial_order=order
        )
        comparisons = []
        for row, values in zip(rows, unit * flux, strict=True):
            toroidal = values[:nt]
            comparisons.append(
                dict(
                    **row,
                    native_toroidal_flux_rate_V=toroidal.tolist(),
                    native_toroidal_endpoint_flux_change_Wb=values[nt:].tolist(),
                    toroidal_flux_change_V=(toroidal - row["toroidal_flux_rate_V"]).tolist(),
                    native_toroidal_faraday_defect_V=(
                        toroidal + row["poloidal_flux_rate_V"] + row["electric_voltage_V"]
                    ).tolist(),
                )
            )
        result["refinements"].append(dict(order=order, rows=comparisons, integration=detail))
        result["elapsed_seconds"] = perf_counter() - started
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, digest in provenance.items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
    result["completed"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
