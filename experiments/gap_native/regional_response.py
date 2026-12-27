"""Verify regional current balance with the production operators.

Use the same 100 m/s degree-two neutral wind as the common-current
studies. Average the two spatial phases at all times. The two
periodic solutions have opposite senses, each with period 180 s.
The step starts with zero linkage and a suddenly applied fixed wind.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.linalg import cho_factor, cho_solve, expm, lu_factor, lu_solve, solve
from scipy.special import roots_legendre

from experiments.gap_native import operators as O
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.oblique_jump import jump_per_amp
from experiments.gap_native.regional_endpoint import endpoint_equations, endpoint_response
from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_grazing_gradient,
    gap_upper_boundary,
    load_spline,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_load,
)
from pynamit.simulation.electrodynamics.gap_stream import eliminate_stream
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

OMEGA = 2 * np.pi / 180
CASES = ("steady", "east", "west", "step_1", "step_30", "step_3000")
FREQUENCIES = np.array([OMEGA, -OMEGA])
TIMES = (1, 30, 3000)


def edge_weights(rows, width):
    """Fit one-sided values at the edge of a Gauss interval."""
    u = 1 + roots_legendre(rows)[0][:width]
    fit = np.polynomial.legendre.legvander(2 * u / u[-1] - 1, min(width - 2, 5))
    return ((-1.0) ** np.arange(fit.shape[1])) @ np.linalg.pinv(fit)


def traces(currents, K, E, line, rows, columns, width):
    """Compare one-sided sheet currents and electric fields.

    Project onto the tangent to a label parallel and its south
    normal. Extrapolate in the Gauss coordinate on each side.
    Recover the radial line source in amperes per label radian.
    """
    grid = currents["grid"]
    r = G._shell_vectors(grid).T
    az = np.deg2rad(grid.phi)
    east = np.stack((-np.sin(az), np.cos(az), np.zeros_like(az)))
    south = np.cross(east.T, r.T).T
    chart = r.reshape(3, 4, rows, columns)
    k = np.fft.fftfreq(columns, d=1 / columns)
    tangent = np.fft.ifft(1j * k * np.fft.fft(chart, axis=-1), axis=-1).real.reshape(3, -1)
    length = np.linalg.norm(tangent, axis=0)
    along = np.stack([np.sum(axis * tangent, axis=0) / length for axis in (south, east)])
    normal = np.stack((along[1], -along[0]))
    weights = edge_weights(rows, width)

    def edges(samples):
        values = samples.reshape(4, rows, columns, -1)
        caps = np.stack((values[0, ::-1], values[3]))
        belt = np.stack((values[1], values[2, ::-1]))
        return np.einsum("k,bkpt->bpt", weights, (caps - belt)[:, :width])

    def rms(x):
        return np.sqrt(np.mean(abs(x) ** 2, axis=(0, 1)))

    jump = edges(np.einsum("ip,ipt->pt", normal * length * RI, K))
    target = np.array([-1, 1])[:, None, None] * line
    tangential = edges(np.einsum("ip,ipt->pt", along, E))
    across = edges(np.einsum("ip,ipt->pt", normal, E))
    return dict(
        charge_A=rms(jump - target),
        line_A=rms(line),
        along_uV_m=1e6 * rms(tangential),
        across_uV_m=1e6 * rms(across),
    )


def phasor(H, D, f, omega):
    """Refine a periodic solution once in the original work equation.

    Near cancellation between cap and line terms can amplify a
    small solve residual in the independent rate check.
    """
    # Store Z in the order used by LAPACK and factor it in place.
    impedance = np.empty(H.shape, dtype=np.result_type(H, D, 1j * omega), order="F")
    np.multiply(H, 1j * omega, out=impedance)
    impedance += D
    system = lu_factor(impedance, overwrite_a=True)
    x = lu_solve(system, f)
    # Keep the real work matrices in their original storage. A
    # complex product would duplicate a full matrix beside the LU.
    resistive = D @ x.real + 1j * (D @ x.imag)
    flux = H @ x.real + 1j * (H @ x.imag)
    residual = f - resistive - 1j * omega * flux
    return x + lu_solve(system, residual)


def states(H, D, f, equations, *, keep_prediction=False):
    """Compute periodic phasors and the exact step response."""
    scale = 1 / np.sqrt(H.diagonal())
    H = (scale[:, None] * H) * scale
    D = (scale[:, None] * D) * scale
    f = scale * f
    steady = solve(D, f)
    periodic = [phasor(H, D, f, omega) for omega in FREQUENCIES]
    factor = cho_factor(H)
    decay = cho_solve(factor, D)
    transient = [steady - expm(-dt * decay) @ steady for dt in TIMES]
    y = np.column_stack((steady, *periodic, *transient))
    rate = cho_solve(factor, f[:, None] - D @ y)
    np.testing.assert_allclose(
        rate[:, 1:3], y[:, 1:3] * (1j * FREQUENCIES), atol=1e-7 * np.max(abs(y)), rtol=1e-6
    )
    if equations is None:
        return scale[:, None] * y, scale[:, None] * rate, {}
    ordinary, transfer = equations
    prediction = endpoint_response(ordinary, decay, steady, y[:, 1:3], FREQUENCIES, TIMES)
    direct = ordinary[0] @ y
    through = transfer[0] @ y
    predicted = endpoint_response(transfer, decay, steady, y[:, 1:3], FREQUENCIES, TIMES)

    def rms(values):
        return 1e9 * np.sqrt(np.mean(abs(values) ** 2, axis=(0, 1)))

    endpoint = dict(
        direct_nA_m2=rms(direct),
        predicted_nA_m2=rms(prediction),
        current_error_nA_m2=rms(direct - prediction),
        south_predicted_nA_m2=rms(prediction[:1]),
        north_predicted_nA_m2=rms(prediction[1:]),
        through_A=np.sqrt(np.mean(abs(through) ** 2, axis=0)),
        through_voltage_A=np.sqrt(np.mean(abs(predicted) ** 2, axis=0)),
        through_error_A=np.sqrt(np.mean(abs(through - predicted) ** 2, axis=0)),
    )
    if keep_prediction:
        endpoint["voltage_current"] = prediction
    return scale[:, None] * y, scale[:, None] * rate, endpoint


def check_upper(top, basis, load, size, fac, outer, rate):
    """Check both upper radial fields by the exact dipole kernel."""
    from experiments.gap_native import common_trace as T
    from experiments.gap_native import rim_dipole as R

    inverse = cho_factor(load["K"])
    phi = cho_solve(inverse, load["J"] @ fac)
    factors = basis.n * (basis.n + 1) / RM
    samples = basis.scalar_evaluation_array(top["grid"], persist=False)
    rate_r = samples @ (factors[:, None] * rate)
    flux = load["cap_values"] @ (top["area"][:, None] * rate_r)
    psi = cho_solve(inverse, -flux) / T.IMPEDANCE**2
    terms = R.rim_fields(phi, psi, size)
    green = R.green_fields(top, basis, fac, outer, outer_rate=rate)
    result = dict(upper_error_uV_m=1e3 * np.max(abs((terms - green).sum(axis=-1)), axis=1))
    return result


def upper_sheet(field, items, basis, radius, rows, columns, upper, load_order, local_voltage):
    """Compute the surface work and magnetic moments of one return."""
    top = gap_upper_boundary(
        field,
        items,
        RI,
        radius,
        cap_count=max(rows, 64, 4 * upper if local_voltage else 0),
        longitude_count=columns,
        flux_weighted_sheets=field.kind == "igrf",
    )
    if field.kind == "igrf":
        top["gradient_map"] = gap_grazing_gradient(top, columns)
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    load = gap_alfven_load(
        top,
        density,
        load_degree=upper,
        max_order=load_order,
        sheet_basis=basis,
        local_profiles=local_voltage,
    )
    return top, load


def lower_sheet(field, items, basis, radius, options, degree, order):
    """Return ionospheric work and both phases of the 100 m/s wind."""
    sheet = gap_ionosphere_currents(
        field,
        items,
        RI,
        radius,
        basis,
        **options,
        stream_degree=degree or None,
        stream_order=order,
    )
    grid = sheet["grid"]
    D = gap_ionospheric_load(sheet, 5 / 89, 8 / 89)
    model = dict(
        order=1,
        latitude=90 - grid.theta,
        longitude=np.deg2rad(grid.phi),
        currents=sheet,
        Q=np.eye(len(D)),
    )
    wind, source = O.neutral_wind(model, 100)
    return sheet, D, wind, source


def study(
    geometry,
    n,
    m,
    count,
    degree,
    rows,
    columns,
    upper,
    load_order,
    radial,
    profiles,
    *,
    split=True,
    closed_count=None,
    lower_orders=None,
    local_voltage=False,
    save_shells=False,
    shells=None,
):
    """Build the native current, linkage and two boundary operators."""
    if local_voltage and geometry != "igrf":
        raise ValueError("Use the polynomial upper space for the dipole check.")
    spline = load_spline(upper) if local_voltage else None
    if geometry == "igrf":
        field, reference = fields(fixed_igrf=True)
        basis = SHBasis(n, n)
    elif geometry == "dipole":
        field, reference = MainField(kind="dipole", epoch=2020, B0=3e-5), None
        basis = SHBasis(n, m)
    else:
        raise ValueError(geometry)
    items = gap_current_items(m, closed_count or count, count - 1, current_basis=profiles)
    nf = len(items)
    options = dict(
        cap_count=rows,
        closed_count=rows,
        longitude_count=columns,
        reference_field=reference,
        flux_weighted_sheets=reference is not None,
        equivalent_degree=n,
    )
    rule = G.gap_radial_rule(RI, RM, n, nodes_per_piece=radial, items=items if split else ())
    controls = (
        geometry,
        profiles,
        n,
        m,
        count,
        closed_count or count,
        rows,
        columns,
        radial,
        split,
    )
    if save_shells:
        # Volume sources are independent of upper and lower currents.
        volume = G.gap_inductance(field, items, RI, RM, basis, **options, radial_rule=rule)
        return dict(
            controls=controls,
            radius=rule["radius"],
            toroidal=volume["toroidal"],
            sources=volume["sources"],
        )
    source_terms = {}
    if shells is not None:
        with np.load(shells) as archive:
            if not (
                np.array_equal(archive["controls"], np.asarray(controls))
                and np.array_equal(archive["radius"], rule["radius"])
            ):
                raise ValueError("The field, current space and shell quadrature must match.")
            source_terms = dict(toroidal=archive["toroidal"], sources=archive["sources"])
    top, load = upper_sheet(
        field, items, basis, RM, rows, columns, upper, load_order, local_voltage
    )
    Q = gap_circuit_basis(field, items, RI, RM, len(basis.n), upper=top)
    print("Magnetic work", geometry, n, m, count, len(items), flush=True)
    magnetic = G.gap_inductance(
        field,
        items,
        RI,
        RM,
        basis,
        **options,
        radial_rule=rule,
        **source_terms,
        upper_moments=load["sheet_moments"],
    )
    H = Q.T @ magnetic["H"] @ Q
    normalized = Q / np.sqrt(H.diagonal())
    equation = endpoint_equations(
        field,
        top,
        basis,
        load,
        load_order,
        upper,
        normalized[:nf],
        magnetic["P_outer"].T @ normalized,
        spline=spline,
    )
    print("Ionosphere", rows, columns, degree, flush=True)
    orders = lower_orders or [basis.max_order]
    sheet, D, wind, source = lower_sheet(field, items, basis, RM, options, degree, max(orders))
    jump = jump_per_amp(field, columns)
    runs = {}
    for order in orders:
        count = nf + (3 * degree + 1) * (2 * order + 1) - 1 if degree else len(D)
        response = solve_sheet(
            sheet,
            D[:count, :count].copy(),
            source[:count],
            wind,
            top,
            load,
            H,
            Q,
            magnetic,
            equation,
            jump,
            basis,
            upper,
            load_order,
            rows,
            columns,
            spline=spline,
        )
        runs[str(order)] = response
        print("Lower order", order, response["east"], flush=True)
    return runs if lower_orders else response


def solve_sheet(
    sheet,
    D,
    source,
    wind,
    top,
    load,
    H,
    Q,
    magnetic,
    equation,
    jump,
    basis,
    upper,
    load_order,
    rows,
    columns,
    *,
    spline=None,
):
    """Close a lower sheet at fixed magnetic and upper resolution."""
    nf = top["item_count"]
    dipole = basis.max_order < basis.max_degree
    if sheet["stream_projection"] is not None:
        lift, offset, D, rhs = eliminate_stream(
            sheet["stream_projection"][:, : len(D) - nf],
            D,
            source[:, None],
            closure_projection=sheet["closure_projection"],
        )
    else:
        lift, offset, rhs = np.eye(len(D)), np.zeros((len(D), 1)), source[:, None]
    D[:nf, :nf] += load["D"]
    state, rate, endpoint = states(H, Q.T @ D @ Q, Q.T @ rhs[:, 0], equation)
    y = Q @ state
    a = lift @ y + offset
    # Avoid promoting the full sampled current basis to complex.
    K = np.einsum("aip,it->apt", sheet["current"][:, : len(a)], a)
    b = sheet["field"] / np.linalg.norm(sheet["field"], axis=0)
    resistance = perpendicular_resistance_tensor(5 / 89, 8 / 89, b)[1:, 1:]
    field_loss = np.einsum("abp,bpt->apt", resistance, K)
    E = field_loss + wind[:, :, None]
    W = 0.5 * sheet["area"][:, None] * (K.conj() * field_loss).sum(axis=0).real
    closed = W[sheet["closed"]].sum(axis=0)
    upper_W = 0.5 * np.sum(y[:nf].conj() * (load["D"] @ y[:nf]), axis=0).real
    supplied = 0.5 * (source.conj() @ a).real
    storage = 0.5 * np.sum(state.conj() * (H @ rate), axis=0).real
    balance = np.abs(supplied - W.sum(axis=0) - upper_W - storage) / supplied
    line = (top["sheet_current"].T @ y[:nf]).reshape(2, columns, -1)
    jump_nT = 1e9 * np.sqrt(np.mean(abs(jump[..., None] * line) ** 2, axis=1))
    ell = basis.n
    ground = (ell * (ell + 1) / RI * (EARTH_RADIUS_M / RI) ** (ell - 1))[:, None] * (
        magnetic["P_inner"].T @ y
    )
    # First and last cap rows run in opposite directions.
    radial = top["jr"].T @ y[:nf]
    z = top["tau"].reshape(-1, columns)
    start = np.argsort(z[:, 0])[:2]
    rim = radial.reshape(-1, columns, len(CASES))[start]
    report = dict(
        belt_MW=1e-6 * closed,
        cap_MW=1e-6 * (W.sum(axis=0) - closed),
        upper_MW=1e-6 * upper_W,
        balance=balance,
        south_jump_nT=jump_nT[0],
        north_jump_nT=jump_nT[1],
        ground_nT=1e9 * np.sqrt(0.5 * np.sum(abs(ground) ** 2 / ell[:, None], axis=0)),
        rim_nA_m2=1e9 * np.sqrt(np.mean(abs(rim) ** 2, axis=(0, 1))),
        **endpoint,
        **traces(sheet, K, E, line, rows, columns, 8),
    )
    alternative = traces(sheet, K, E, line, rows, columns, 10)
    report["along_10_uV_m"] = alternative["along_uV_m"]
    report["charge_10_A"] = alternative["charge_A"]
    if not np.all(balance < 1e-6):
        raise ArithmeticError(f"Energy balance {balance}")
    if dipole:
        V = magnetic["P_outer"].T
        check = check_upper(top, basis, load, upper, y[:nf], V @ y, V @ Q @ rate)
        report.update(check)
    if not dipole:
        from experiments.gap_native import common_trace as T

        inverse = cho_factor(load["K"])
        phi = cho_solve(inverse, load["J"] @ y[:nf])
        flux, _ = T.magnetic_moments(
            top, basis, magnetic["P_outer"].T @ Q @ rate, load_order, upper, spline=spline
        )
        psi = cho_solve(inverse, -flux) / T.IMPEDANCE**2
        unit = top["field"] / np.linalg.norm(top["field"], axis=0)
        normal = top["gradient_map"][:, 0]
        along = T.rotate(normal / np.linalg.norm(normal, axis=0))
        diagnostics = []
        for j in range(len(CASES)):
            gradient = T.passive_field(top, phi[:, j], load_order, upper, spline=spline)
            stream = T.passive_field(top, psi[:, j], load_order, upper, spline=spline)
            total, Er, closing, loop = T.total_field(unit, gradient, stream)
            diag = T.collar(top, Er, closing + loop, line[:, :, j].sum(axis=0))
            electric = np.sum(total * along, axis=0)
            edge = T.collar(top, electric, closing + loop, line[:, :, j].sum(axis=0))
            diag["along_uV_m"] = 1e3 * edge["difference_mVm"]
            diag["ideal_relative"] = float(
                np.max(abs((unit[1:] * total).sum(axis=0) + unit[0] * Er)) / np.max(abs(total))
            )
            diagnostics.append(diag)
        for key in (
            "jump_error_A",
            "relative_jump_error",
            "difference_mVm",
            "ideal_relative",
            "along_uV_m",
        ):
            report["upper_" + key] = np.array([row[key] for row in diagnostics])
    results = {
        case: {key: float(value[j]) for key, value in report.items()}
        for j, case in enumerate(CASES)
    }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("geometry", choices=("dipole", "igrf"))
    parser.add_argument("n", type=int, help="magnetic degree")
    parser.add_argument("m", type=int, help="aligned order, one for the dipole test")
    parser.add_argument("count", type=int, help="profiles per cap")
    parser.add_argument("degree", type=int, help="stream slopes per region")
    parser.add_argument("rows", type=int, help="latitude nodes per half belt or cap")
    parser.add_argument("columns", type=int, help="meridians")
    parser.add_argument("upper", type=int, help="upper potential degree")
    parser.add_argument("load_order", type=int, help="upper potential order")
    parser.add_argument("radial", type=int, help="shells per interval")
    parser.add_argument("closed_count", type=int, nargs="?", help="profiles in belt")
    parser.add_argument("lower_orders", type=int, nargs="*", help="lower stream orders")
    parser.add_argument("profiles", choices=("legendre", "local"))
    parser.add_argument(
        "--global-radial",
        dest="split",
        action="store_false",
        help="ignore knots for the radial quadrature control",
    )
    parser.add_argument(
        "--local-voltage", action="store_true", help="use the common IGRF voltage splines"
    )
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument(
        "--save-shells", action="store_true", help="write just the volume integrals"
    )
    panel.add_argument("--shells", type=Path, help="reuse matching volume integrals")
    inputs = vars(parser.parse_args())
    output = inputs.pop("output")
    result = study(**inputs)
    if inputs["save_shells"]:
        np.savez(output, **result)
    else:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
