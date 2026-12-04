"""Independent sheet-work integral for the finite-width closed circuit.

Resolve the actual sources on four joined ionospheric charts. Solve
surface Poisson equations for the curl-free current and tied scalar;
the separating sheets enter as line measures. Add the native lower
potential gradient, then apply the forward Hall/Pedersen law. No D,
interpolated electric fields or previously assembled load samples
enter this observer. All scalar Greens use the mean-free source.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_circuit_work import circuit_coordinates
from closed_hodge_check import CHARTS, dual_vectors, fourier, meridian, splines, surface_poisson
from closed_ribbon_observer import CLOSED_APEX_BOUNDS
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from magnetic_fields import read_arrays
from numpy.polynomial.legendre import legval, legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import boundary_electric, footprint_transmission_factor
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from volume_sources import saved_current_coordinates


def angle_source_rule(edges, order, *, logarithmic):
    """Angle and log-cosine measures on the same open Gauss nodes.

    For a closed chart ending at pi/2, only the final panel is
    singular. Exact Legendre log moments integrate its logarithm;
    log(span*sinc(delta/pi)) is smooth. These are source integration
    weights, not a shift, clipping or smoothing of the physical FAC.
    Reuse them on the lower sphere and interior magnetic shells.
    """
    z, w = roots_legendre(order)
    angles = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    weights = (np.diff(edges)[:, None] * w).ravel() / 2
    log_measure = np.zeros_like(weights)
    if logarithmic:
        log_measure = weights * (2 * np.log(np.cos(angles)))
        span = edges[-1] - edges[-2]
        degree = np.arange(order)
        moments = -np.ones(order)
        moments[1:] /= degree[1:] * (degree[1:] + 1)
        log_weights = w / 2 * (legvander(z, order - 1) @ ((2 * degree + 1) * moments))
        delta = span * (1 - z) / 2
        log_measure[-order:] = span * (
            2 * log_weights + w * (np.log(span) + np.log(np.sinc(delta / np.pi)))
        )
    return angles, weights, log_measure


def lower_source_rule(trial, chart, intervals, order):
    """Integrate FACs at every source/potential spline breakpoint."""
    region, leg = chart
    cap = region == "cap"
    native = np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    native = np.union1d(native, trial.get(f"lower_{region}_knots", []))
    native = native**2 / (1 + np.sqrt(1 - native**2)) if cap else native
    q = np.union1d(np.unique(splines(intervals).t), native)
    edges = (
        2 * np.arcsin(np.sqrt(q / 2))
        if cap
        else np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
    )
    return angle_source_rule(edges, order, logarithmic=not cap)


def lower_source_rings(trial, geometry, chart, intervals, nv, order):
    """Physical geometry at the shared source and potential knots."""
    region, leg = chart
    angles, weights, _ = lower_source_rule(trial, chart, intervals, order)
    v = 2 * np.pi * np.arange(nv) / nv
    for a, wa in zip(angles, weights, strict=True):
        labels = np.column_stack((np.full_like(v, a), v, np.ones_like(v)))
        x, J = tube_jacobian(geometry[region], labels)
        x, J = x[:, leg], J[:, :2, leg]
        q, dq = meridian(a, region)
        Jq = J.copy()
        Jq[:, 0] /= dq
        dual, area = dual_vectors(Jq)
        W = area * dq * wa * (2 * np.pi / nv)
        table = dict(
            points=x,
            labels=labels,
            leg=np.full(nv, leg),
            region=np.full(nv, int(region == "cap")),
            surface_jacobian=J,
        )
        yield a, wa, q, dual, W, table


def sheet_current_potentials(h, g, states, intervals, m, nv, order, *, qtest=None, degree=3):
    """Solve for the test, state CF, and tied DF current potentials."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    if qtest is None:
        qtest, _ = circuit_coordinates(h, g)
    test = np.zeros(len(h["steady"]))
    test[first : first + len(qtest)] = qtest
    A = np.column_stack((test, states))
    coords, logmap = saved_current_coordinates(h)
    reg, log = coords @ A[first:], logmap @ A[first:]
    tied = h["lifting"] @ states[first : first + h["coordinates"].shape[1]]
    lift_width = h["lifting"].shape[0] // 10
    lift_size = 4 * lift_width
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    width = 2 * M + 1
    size = width * (P + 1)
    v = 2 * np.pi * np.arange(nv) / nv
    dv = 2 * np.pi / nv
    field = igrf_snapshot()
    rows = []
    lines = []
    tables = []
    for region, leg in CHARTS:
        cap = region == "cap"
        sign = (1, -1)[leg]
        log_weights = lower_source_rule(trial, (region, leg), intervals, order)[2]
        for (a, wa, q, dual, W, data), wlog in zip(
            lower_source_rings(trial, g, (region, leg), intervals, nv, order),
            log_weights,
            strict=True,
        ):
            x, J = data["points"], data["surface_jacobian"]
            xhat = x / INNER
            tables.append(data)
            t = 2 * np.sin(a) - 1 if cap else 2 * np.sin(a) ** 2 - 1
            k = (1 + leg) if cap else 0
            raw = legval(t, reg[k * size : (k + 1) * size].reshape(P + 1, width, -1))
            profile = current_flux_density(
                g[region]["boundaries"][INNER],
                a,
                v,
                radial_degree=0,
                longitude_degree=M,
                cap_profile="grazing",
            )
            current = wa * (profile @ raw)
            if cap:
                tied_raw = legval(
                    t, tied[leg * lift_size : (leg + 1) * lift_size].reshape(4, lift_width, -1)
                )
                tied_flux = wa * (profile[:, :lift_width] @ tied_raw)
            else:
                extra = (
                    current_flux_density(
                        g[region]["boundaries"][INNER],
                        a,
                        v,
                        radial_degree=0,
                        longitude_degree=(len(log) - 1) // 2,
                        cap_profile="grazing",
                    )
                    @ log
                )
                current += wlog * extra
                tied_flux = (
                    wlog * extra[:, 1:]
                    if h.get("closed_log_steady_lifting", False)
                    else np.zeros_like(extra[:, 1:])
                )
            kappa = footprint_transmission_factor(field, x, J[:, 1])
            charge = sign * dv * np.column_stack((current, kappa[:, None] * tied_flux))
            rows.append(((region, leg), q, dual, xhat, W, charge))
        if not cap:
            continue
        labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
        x, J = tube_jacobian(g["cap"], labels)
        sh = tube_sheet_geometry(g["cap"])
        F = (np.exp(1j * v[:, None] * sh["orders"]) @ sh["flux"]).real
        kappa = footprint_transmission_factor(field, x[:, leg], J[:, 1, leg])
        profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, M)
        jr = profile @ reg[3 * size + leg * width : 3 * size + (leg + 1) * width]
        lift = (
            profile[:, :lift_width]
            @ tied[2 * lift_size + leg * lift_width : 2 * lift_size + (leg + 1) * lift_width]
        )
        lines.append(
            (
                (region, leg),
                0.0,
                (sign * dv * F)[:, None] * np.column_stack((jr, kappa[:, None] * lift)),
            )
        )
    charge = sum(d.sum(axis=0) for *_, d in rows) + sum(d.sum(axis=0) for _, _, d in lines)
    area = sum(W.sum() for *_, W, _ in rows)
    mean = charge / area
    # On a sphere the inverse Laplacian omits the constant harmonic.
    # A scalar gauge pin alone would instead put a point source there.
    samples = ((c, q, d, n, W, Q - W[:, None] * mean) for c, q, d, n, W, Q in rows)
    C = surface_poisson(
        samples, intervals, m, nv, source="current_flux", line_sources=lines, degree=degree
    )
    return C, charge, rows, tables


def chart_gradients(C, chart, basis, q, dual, V, Vv, *, charts=CHARTS):
    """Physical scalar gradients on a chart ring at fixed q."""
    j = charts.index(chart)
    num = len(basis.c)
    block = C[j * (num - 1) : j * (num - 1) + num]
    if j < len(charts) // 2:
        block = block[::-1]
    dq = V @ np.einsum("i,imf->mf", basis(q, nu=1), block)
    dv = Vv @ np.einsum("i,imf->mf", basis(q), block)
    return dual[:, 0, :, None] * dq[:, None, :] + dual[:, 1, :, None] * dv[:, None, :]


def sheet_electric_fields(
    h, g, states, intervals, m, nv, order, *, qtest=None, total_current=False, degree=3
):
    """Pair E with the test sheet or the full current for power."""
    C, charge, rows, tables = sheet_current_potentials(
        h, g, states, intervals, m, nv, order, qtest=qtest, degree=degree
    )
    trial = {k.removeprefix("trial_"): value for k, value in h.items() if k.startswith("trial_")}
    free = lower_potential_coefficients(
        trial, trial["projection"], states[: int(trial["upper_interface_start"])]
    )
    field = igrf_snapshot()
    basis = splines(intervals, degree)
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    nstate = states.shape[1]

    def samples():
        for (chart, q, dual, n, W, _), table in zip(rows, tables, strict=True):
            _, native = lower_potential_traces(
                trial, g, table, trial["projection"], coefficients=free, include_scalar=False
            )
            grad = chart_gradients(C, chart, basis, q, dual, V, Vv)
            Kt = grad[:, :, 0]
            families = [
                grad[:, :, 1 : 1 + nstate],
                np.cross(n[..., None], grad[:, :, 1 + nstate :], axis=1),
                np.cross(n[..., None], native, axis=1),
            ]
            K = np.concatenate(families, axis=-1)
            _, E, drive = boundary_electric(field, INNER * n, K, sheet_current=K)
            np.testing.assert_array_equal(drive, 0)
            sheet = K.reshape(*K.shape[:2], 3, nstate).sum(axis=2) if total_current else Kt
            yield chart, q, dual, n, W, sheet, E.reshape(*E.shape[:2], 3, nstate)

    return samples(), charge


def sheet_work(h, g, states, intervals, m, nv, order, *, qtest=None):
    """Resolve full-sphere closure and return signed work."""
    samples, charge = sheet_electric_fields(h, g, states, intervals, m, nv, order, qtest=qtest)
    parts = np.zeros((3, states.shape[1]))
    for _, _, _, _, W, Kt, E in samples:
        parts += np.einsum("pc,pckf,p->kf", Kt, E, W)
    return parts * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2), charge


def ribbon_voltages(h, g, states, v, intervals, m, nv, order):
    """Integrate the independent sheet field on both return arcs."""
    C = sheet_current_potentials(h, g, states, intervals, m, nv, order)[0]
    trial = {k.removeprefix("trial_"): value for k, value in h.items() if k.startswith("trial_")}
    free = lower_potential_coefficients(
        trial, trial["projection"], states[: int(trial["upper_interface_start"])]
    )
    basis = splines(intervals)
    V, Vv = fourier(v, m)
    field = igrf_snapshot()
    lo, hi = np.arcsin(np.sqrt((CLOSED_APEX_BOUNDS - INNER) / (OUTER - INNER)))
    # Split physical and observer knots, including local refinement.
    knots = np.union1d(
        np.unique(basis.t), np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    )
    knots = np.union1d(knots, trial.get("lower_closed_knots", []))
    a = np.arcsin(knots * np.sqrt(INNER / (OUTER - (OUTER - INNER) * knots**2)))
    edges = np.r_[lo, a[(a > lo) & (a < hi)], hi]
    z, w = roots_legendre(order)
    angles = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    weights = (np.diff(edges)[:, None] * w).ravel() / 2
    nstate = states.shape[1]
    volts = np.zeros((2, len(v), nstate))
    for a, wa in zip(angles, weights, strict=True):
        labels = np.column_stack((np.full_like(v, a), v, np.ones_like(v)))
        x, jac = tube_jacobian(g["closed"], labels)
        q, dq = meridian(a, "closed")
        for leg in (0, 1):
            J = jac[:, :2, leg]
            table = dict(
                points=x[:, leg],
                labels=labels,
                leg=np.full(len(v), leg),
                region=np.zeros(len(v), dtype=int),
                surface_jacobian=J,
            )
            _, native = lower_potential_traces(
                trial, g, table, trial["projection"], coefficients=free, include_scalar=False
            )
            dual, _ = dual_vectors(J)
            dual[:, 0] *= dq
            grad = chart_gradients(C, ("closed", leg), basis, q, dual, V, Vv)
            K = grad[:, :, 1 : 1 + nstate] + np.cross(
                x[:, leg, :, None] / INNER, native + grad[:, :, 1 + nstate :], axis=1
            )
            _, E, _ = boundary_electric(field, x[:, leg], K, sheet_current=K)
            volts[leg] += wa * np.einsum("vc,vcf->vf", J[:, 0], E)
    return volts * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)


def main():
    """Refine chart intervals and Fourier support on a fixed history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--projection", type=Path, help="Use the projected regular closed FAC.")
    parser.add_argument(
        "--rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("INTERVALS", "FOURIER", "LONGITUDES", "GAUSS"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ribbon-longitudes",
        type=float,
        nargs="+",
        help="Observe the two original return arcs at these apex longitudes (rad).",
    )
    args = parser.parse_args()
    if args.output.exists() or min(args.rule) < 2 or args.rule[2] <= 2 * args.rule[1]:
        parser.error("Choose a fresh output and a resolved Fourier quadrature.")
    pr = {}
    history, hr = read_arrays(args.history, pr)
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different physical fields.")
    ix = [history["times"].tolist().index(t) for t in (5, 20)]
    states = history["state"][ix].T
    if args.ribbon_longitudes:
        if args.projection:
            parser.error("A projected test current is not a footprint arc.")
        voltages = ribbon_voltages(h, g, states, np.asarray(args.ribbon_longitudes), *args.rule)
        result = dict(
            longitudes=args.ribbon_longitudes,
            leg_voltage_V=voltages.tolist(),
            end_minus_start_V=(voltages[1] - voltages[0]).tolist(),
        )
    else:
        qtest, definition = circuit_coordinates(
            h,
            g,
            projection=args.projection,
            history_sha256=hr["sha256"],
            reference=(hr["options"]["reference"], parent["sha256"]),
        )
        parts, charge = sheet_work(h, g, states, *args.rule, qtest=qtest)
        result = dict(
            test=definition,
            electric_V=parts.sum(axis=0).tolist(),
            CF_tiedDF_freeDF_V=parts.tolist(),
            integrated_sources=charge.tolist(),
        )
    for f in (
        main,
        surface_poisson,
        lower_potential_traces,
        circuit_coordinates,
        boundary_electric,
    ):
        p = Path(f.__code__.co_filename)
        pr[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                times=[5, 20],
                rule=args.rule,
                **result,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
