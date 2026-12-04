"""Relate omitted current moments to steady ribbon voltages.

For each cap, let delta = Phi_upper - Phi_lower and let F be its
conserved grazing flux density. Current tests measure moments of
F*(delta-c), where c is ONE common potential gauge. Reconstruct that
weighted voltage from the orthonormal current polynomials and Fourier
phases, then divide by F only at the declared off-interface probes.

This is a decomposition of an existing residual, not a correction to
the solution or a replacement for a coupled refinement. Neither the
evolution matrix nor the source/work adjoint enters these moments.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from closed_hodge_check import CHARTS, UNIT, meridian, splines
from closed_local_sources import labels_fourier
from current_basis import CapPolynomials
from lower_work_fields import digest
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER, OUTER
from upper_chart_hodge import CHARTS as UPPER_CHARTS
from upper_chart_hodge import meridian as upper_meridian


def voltage_coefficients(coefficients, rules, angle):
    """Phi_M-Phi_I in volts, ordered (leg, angle, 1/cos/sin phase)."""
    width = 2 * max(rule[1] for rule in rules) + 1
    result = np.zeros((2, len(angle), width))
    for upper, (C, rule) in enumerate(zip(coefficients, rules, strict=True)):
        basis = splines(rule[0], rule[-1])
        count, m = len(basis.c), rule[1]
        # Electric Hodge uses [1, all cos, all sin]; current tests
        # use [1, cos(1), sin(1), ...]. Convert at this boundary.
        phases = np.r_[
            0, np.column_stack((np.arange(1, m + 1), np.arange(m + 1, 2 * m + 1))).ravel()
        ]
        charts = UPPER_CHARTS if upper else CHARTS
        q = (upper_meridian if upper else meridian)(angle, "cap")[0]
        values = basis(q)
        for leg in (0, 1):
            patch = charts.index(("cap", leg))
            block = C[patch * (count - 1) : patch * (count - 1) + count, :, 0]
            if patch < len(charts) // 2:
                block = block[::-1]
            result[leg, :, : 2 * m + 1] += (1 - 2 * upper) * UNIT * (values @ block[:, phases])
    return result


def weighted_voltage_projection(delta, flux, angle, weights, longitude, basis):
    """Project both cap residuals with one current-balance gauge.

    beta is orthonormal in q=2*a/pi, while the real Fourier norms are
    2*pi for the constant and pi for each nonconstant phase. The common
    gauge uses the bounded degree-one, constant-phase cap0 test, just
    as the global current constraint; there is no per-cap adjustment.
    """
    beta = basis.values(angle)
    phases = labels_fourier(longitude, basis.order)
    dv = 2 * np.pi / len(longitude)
    measure = flux * weights[:, None] * dv
    anchor = beta[:, 1, 0, None] * measure
    gauge = np.sum(anchor * delta[0]) / anchor.sum()
    angular = ((delta - gauge) * measure) @ phases
    moments = np.einsum("qpm,lqm->lpm", beta, angular)
    norms = (np.pi / 2) * np.r_[2 * np.pi, np.full(2 * basis.order, np.pi)]
    return moments / norms, float(gauge)


def projected_voltage(coefficients, basis, angle, longitude, flux):
    """Recover delta-c on an interior tensor grid."""
    beta = basis.values(angle)
    phases = labels_fourier(longitude, basis.order)
    weighted = np.einsum("apm,lpm,vm->lav", beta, coefficients, phases)
    return weighted / flux[None]


def retained_voltage_projection(coefficients, basis, degree, order):
    """Project onto the actual nested current space, not index slices.

    Its grazing mode is orthogonalized against all bounded polynomials
    at that degree. Enrichment changes that mode as well as adding
    bounded directions. Only the complete physical space nests.
    For each phase, T maps the smaller orthonormal basis into the larger
    one; T*T.T is its orthogonal projector in the declared q measure.
    """
    if degree > basis.degree or order > basis.order:
        raise ValueError("The observer must contain the requested current space.")
    target = CapPolynomials(degree, order, coordinate=basis.coordinate)
    z, w = roots_legendre(max(128, 2 * basis.degree + 8))
    a = (z + 1) * np.pi / 4
    observed, retained = basis.values(a), target.values(a)
    phases = np.r_[0, np.repeat(np.arange(1, order + 1), 2)]
    powers = target.powers[phases]
    result = np.zeros_like(coefficients)
    # Equal polar envelopes share the same meridional projector.
    for power in np.unique(powers):
        indices = np.flatnonzero(powers == power)
        phase = indices[0]
        T = observed[:, :, phase].T @ ((w / 2)[:, None] * retained[:, :, phase])
        result[:, :, indices] = T @ (T.T @ coefficients[:, :, indices])
    return result


def current_space_parts(coefficients, basis, retained_degree, retained_order):
    """Split nested spaces, including the physical grazing mode."""
    retained = retained_voltage_projection(coefficients, basis, retained_degree, retained_order)
    extended = retained_voltage_projection(
        coefficients, basis, retained_degree + 5, retained_order
    )
    same_longitude = np.zeros_like(coefficients)
    same_longitude[:, :, : 2 * retained_order + 1] = coefficients[:, :, : 2 * retained_order + 1]
    return dict(
        all=coefficients,
        retained=retained,
        first_five_omitted=extended - retained,
        higher_meridional=same_longitude - extended,
        higher_longitude=coefficients - same_longitude,
    )


def main():
    """Observe the residual without changing the saved state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[64, 80])
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--longitudes", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    started = perf_counter()
    stem = args.solve.with_suffix("")
    paths = [args.solve, stem.with_suffix(".npz")]
    paths += [
        Path(str(stem) + suffix) for suffix in ("-checks.json", "-voltage.json", "-voltage.npz")
    ]
    solve, checks, hodge = [json.loads(p.read_text()) for p in (paths[0], paths[2], paths[3])]
    assert digest(paths[1]) == solve["sha256"]
    assert digest(paths[4]) == hodge["sha256"]
    assert checks["state_sha256"] == hodge["state_sha256"] == solve["sha256"]
    assert checks["checks_complete"]
    geometry_path = Path(solve["geometry"])
    assert digest(geometry_path) == solve["provenance"][str(geometry_path)]
    paths += [geometry_path, Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (CapPolynomials.__init__, current_flux_density, splines, meridian, upper_meridian)
    ]
    provenance = {str(p): digest(p) for p in paths}
    geometry = load_tube_geometry(geometry_path)
    with np.load(paths[4]) as z:
        coefficients = [z["lower"], z["upper"]]
    rules = hodge["rules"]
    order = max(rule[1] for rule in rules)
    if args.longitudes <= 2 * order:
        parser.error("Resolve the observed electric Fourier space.")
    degrees = sorted(args.degrees)
    retained, retained_m = solve["current_basis"]["cap"]
    if min(degrees) < retained + 5:
        parser.error("Include at least the first five omitted cap degrees.")
    spaces = [splines(rule[0], rule[-1]) for rule in rules]
    lower_knots = 2 * np.arcsin(np.sqrt(np.unique(spaces[0].t)[1:-1] / 2))
    edges = np.union1d(np.r_[0, lower_knots, np.pi / 2], np.unique(spaces[1].t) * np.pi / 2)
    v = (np.arange(args.longitudes) + 0.5) * 2 * np.pi / args.longitudes
    V = labels_fourier(v, order)
    probe_v = np.array(checks["longitudes"])
    probe_a = np.arcsin(np.sqrt(1 - OUTER / np.array(checks["apex_edges"][2:])))

    def flux(a, longitude):
        return current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            a[:, None],
            longitude[None],
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )[:, 0].reshape(len(a), len(longitude))

    probe_flux = flux(probe_a, probe_v)
    probe_delta = (
        voltage_coefficients(coefficients, rules, probe_a) @ labels_fourier(probe_v, order).T
    )
    # E=grad(chi), Phi=-chi. The saved orientation is upper minus
    # lower along increasing apex radius: delta(a0)-delta(a1).
    exact = probe_delta[:, 0] - probe_delta[:, 1]
    physical = np.array(
        [
            [
                next(
                    r["ribbon_defect_V"]
                    for r in checks["ribbons"]
                    if r["region"] == "cap"
                    and r["leg"] == leg
                    and r["longitude"] == longitude
                    and r["order"] == max(checks["orders"])
                )
                for longitude in probe_v
            ]
            for leg in (0, 1)
        ]
    )
    rows = []
    for quadrature in args.orders:
        z, w = roots_legendre(quadrature)
        a = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
        wa = (np.diff(edges)[:, None] * w).ravel() / 2
        density = flux(a, v)
        delta = voltage_coefficients(coefficients, rules, a) @ V.T
        for degree in degrees:
            basis = CapPolynomials(degree, order, coordinate="angle")
            C, gauge = weighted_voltage_projection(delta, density, a, wa, v, basis)
            blocks = {}
            for name, selected in current_space_parts(C, basis, retained, retained_m).items():
                evaluated = projected_voltage(selected, basis, probe_a, probe_v, probe_flux)
                blocks[name] = (evaluated[:, 0] - evaluated[:, 1]).tolist()
            remainder = exact - np.array(blocks["all"])
            row = dict(
                degree=degree,
                order=order,
                quadrature=quadrature,
                common_gauge_V=gauge,
                ribbon_parts_V=blocks,
                reconstruction_max_error_V=float(np.max(abs(remainder))),
                reconstruction_rms_error_V=float(np.sqrt(np.mean(remainder**2))),
            )
            rows.append(row)
            print("Observed moment-to-ribbon reconstruction", row, flush=True)
    report = dict(
        scope=__doc__,
        changes_state=False,
        full_model_accepted=False,
        state_sha256=solve["sha256"],
        solve=str(args.solve),
        retained_cap=[retained, retained_m],
        decomposition="Orthogonal projections onto nested physical current spaces; not coefficient-index slices.",
        probe_longitudes=probe_v.tolist(),
        probe_angles=probe_a.tolist(),
        physical_ribbons_V=physical.tolist(),
        hodge_cf_ribbons_V=exact.tolist(),
        physical_minus_cf_V=(physical - exact).tolist(),
        rows=rows,
        provenance=provenance,
        source=Path(__file__).read_text(),
        elapsed_seconds=perf_counter() - started,
    )
    for path, signature in provenance.items():
        if digest(Path(path)) != signature:
            raise ValueError("Changed observation input: " + path)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
