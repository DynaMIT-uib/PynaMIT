"""Separate the cap current from the line at a grazing crossing.

The cap basis spans p(z)/z times a smooth polar factor. Isolate
p(0) as a free coefficient at unchanged degree, or remove just
that coefficient while retaining both independent sheet currents.
Compare with a voltage prediction using magnetic and sheet traces.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.linalg import block_diag, cho_factor, cho_solve

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as trace
from experiments.gap_native import graded_currents as C
from experiments.gap_native import lower_igrf as lower
from experiments.gap_native import lower_reference as L
from experiments.gap_native import magnetic_continuity as M
from experiments.gap_native import order_study as orders
from experiments.gap_native import paired_boundary as P
from experiments.gap_native import paired_igrf as I
from experiments.gap_native import paired_traces as T
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import storage_study as W
from experiments.gap_native import surface_storage as S
from experiments.gap_native.grazing_overlap import potential_derivative
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def cap_coordinates(p, c, *, bounded=False):
    """Return the map from pole, regular current and line to FAC.

    Each regular mode is z times a normalized shifted Legendre
    polynomial in the cap numerator. The pole has numerator one.
    The two separate line coefficients stay in physical units.
    """
    product = W.regular_numerator(p)
    if not bounded:
        product = np.column_stack((np.eye(p + 1)[:, 0], product))
    return block_diag(np.eye(c), product, product, np.eye(2))


def dipole(path, level):
    """Test the polar coefficient for both travelling wind signs."""
    model = S.model_at(path, level, 0)
    nodes, K, Q, H, D, potential = S.system_at(model, level, 2, "none")
    y, report = L.response(nodes, K, Q, H, D)
    Y = Q @ y
    p, c = level[1:3]
    m = np.sqrt(1 - RI / RM)
    b, _, _ = W.rim_prediction(model, Y, "none", potential)
    impedance = 0.4 * m / (1 + 3 * m**2) + S.IMPEDANCE + 1j * OMEGA * MU0 * m * RM
    prediction = -1j * OMEGA * b / impedance
    k = np.arange(p + 1)
    radial = -2 * M.MOMENT / RM**3
    measured = radial * ((-1.0) ** k * np.sqrt(2 * k + 1)) @ Y[c : c + p + 1]
    report.update(
        level=level,
        field_nT=M.parts(1e9 * b),
        current_nA_m2=M.parts(1e9 * measured),
        predicted_nA_m2=M.parts(1e9 * prediction),
        relative=(abs(measured - prediction) / abs(prediction)).tolist(),
    )
    for bounded in (False, True):
        block = cap_coordinates(p, c, bounded=bounded)
        U = block_diag(block, block)
        V = block_diag(U, np.eye(K.shape[2] - len(D)))
        x, result = L.response(nodes, K @ V, Q @ V, H, U.T @ D @ U)
        X = Q @ (V @ x)
        error = X - Y
        ratio = (
            np.sum(error.conj() * (H @ error), axis=0).real
            / np.sum(Y.conj() * (H @ Y), axis=0).real
        )
        line, cap, _ = M.line_currents(model["items"], X, RM, np.array([1.0, 0.01]))
        result.update(
            energy_norm=np.sqrt(ratio).tolist(),
            north_line_A=M.parts(line[1]),
            north_band_A=M.parts(cap[1]),
        )
        if not bounded:
            result["pole_nA_m2"] = M.parts(1e9 * radial * x[c])
        report["bounded" if bounded else "split"] = result
    print(level[:3], "error (%)", np.round(100 * np.array(report["relative"]), 5))
    return report


def leg_impedances(field, longitude, count, *, toroidal_only=False):
    """Trace the grazing tube and integrate the magnetic coefficient.

    The area per dy d lambda on a shell is flux / |B_r|. At
    R_I eliminate the current parallel to the edge at fixed
    voltage along that edge. Along each leg integrate the area
    divided by the squared transverse separation per radian.
    With toroidal_only use the surface length squared instead,
    to test the jump seen with a smooth poloidal field.
    """
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    apex, flux = A.apex_surface(field, RM, np.rad2deg(longitude))
    flux *= scale
    nodes, w = np.polynomial.legendre.leggauss(count)
    z = (nodes + 1) / 2
    dr = (RM - RI) * z * w
    radii = np.r_[RM - (RM - RI) * z**2, RI]
    lines = A.descending_crossings(field, apex, radii)
    magnetic = np.zeros((2, len(longitude)))
    resistance = np.empty_like(magnetic)
    for radius, pair, weight in zip(radii, lines, np.r_[dr, 0], strict=True):
        for k, grid in enumerate(pair):
            tangent = B.tangent(grid, len(longitude), radius)
            main = np.asarray(field.evaluate(grid, radius))
            unit = main / np.linalg.norm(main, axis=0)
            area = flux / abs(main[0])
            normal2 = np.sum(tangent**2, axis=0)
            if not toroidal_only:
                normal2 -= np.sum(unit[1:] * tangent, axis=0) ** 2
            magnetic[k] += MU0 * weight * area / normal2
            if radius == RI:
                R = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
                along = np.einsum("ip,ijp,jp->p", tangent, R, tangent)
                resistance[k] = np.linalg.det(R.transpose(2, 0, 1)) * area / along
    return resistance, magnetic


def potential_series(phi, longitude, order, degree, *, spline=None, amplitudes=None):
    """Return the longitude slope and z² and z³ coefficients in V."""
    k = np.arange(degree - 1)
    # At z = 0, P_k^(2,m)(1) = (k+2 choose 2). Its derivative
    # in z is -k(k+m+3)/3 times that value. Only the common rim
    # voltage acquires a quadratic term from (1-z²)^(m/2).
    quadratic = (k + 1) * (k + 2) / 2
    rim2 = rim3 = 0.0
    if spline is not None:
        second0 = spline(0, 2) / 2 if spline.k >= 2 else np.zeros(degree + 1)
        third0 = spline(0, 3) / 6 if spline.k >= 3 else np.zeros(degree + 1)
        quadratic = second0[2:]
        rim2, rim3 = second0[:2].sum(), third0[:2].sum()
    shape = (2, len(longitude), phi.shape[1])
    second = np.zeros(shape, dtype=np.result_type(phi, float))
    third = np.zeros(shape, dtype=np.result_type(phi, float))
    along = np.zeros(shape[1:], dtype=np.result_type(phi, float))
    start = 0
    for m in range(order + 1):
        angle = m * longitude[:, None]
        cubic = -quadratic * k * (k + m + 3) / 3 if spline is None else third0[2:]
        phases = [(np.cos(angle), -m * np.sin(angle))]
        if m:
            phases.append((np.sin(angle), m * np.cos(angle)))
        for phase, slope in phases:
            if m:
                second += (rim2 - m / 2) * phase * phi[start]
                third += rim3 * phase * phi[start]
                along += slope * phi[start]
                start += 1
            for i in (1, 0):  # north block, then south block
                block = phi[start : start + degree - 1]
                second[i] += phase * (quadratic @ block)
                third[i] += phase * (cubic @ block)
                start += len(block)
    if start != len(phi):
        raise ValueError("Check the two cap orders and potential degree.")
    if amplitudes is not None:
        # Resolve the three traces first. The series is linear,
        # and evaluating both full maps can be much more costly.
        n = len(longitude)
        along = along @ amplitudes
        second = (second.reshape(2 * n, -1) @ amplitudes).reshape(2, n, -1)
        third = (third.reshape(2 * n, -1) @ amplitudes).reshape(2, n, -1)
    return along, second, third


def density_limit(geometry, series):
    """Differentiate r F = sigma (d_y phi - c d_lambda phi)/R.

    Here y=z². G vanishes along the rim. On either open chart,
    -sigma d_z F = R J j_r at the edge, excluding its line.
    """
    r, dr, c, dc, J = (geometry[k][..., None] for k in ("r", "dr", "c", "dc", "J"))
    along, second, third = series
    flux = (second - c * along) / (RM * r)
    derivative = (1.5 * third - dc * along) / (RM * r) - dr / r * flux
    return -derivative / (RM * J), flux * np.array([-1, 1])[:, None, None]


def rim_coefficients(top, grid, first):
    """Fit the two one-sided z derivatives and the common geometry."""
    ids, z, _, phi = grid
    take = slice(first, first + 5)
    rows = ids.reshape(2, len(z), -1)[:, take].reshape(2, -1)
    chart = P.geometry(top, rows, 0)
    nodes = z[take]
    inverse = np.linalg.inv(np.vander(nodes / nodes[-1], increasing=True))

    def fit(v, k=0):
        values = v.reshape(2, len(nodes), len(phi))
        return np.einsum("i,bij->bj", inverse[k], values) / nodes[-1] ** k

    d = np.linalg.norm(chart["U"], axis=-1)
    return dict(
        J=fit(chart["J"]),
        d=fit(d),
        r=fit(chart["r"]),
        dr=fit(chart["r"], 1),
        c=fit(chart["slope"]),
        dc=fit(chart["slope"], 1),
        br=fit(top["field"][0, rows] / chart["tau"]),
    )


def upper_limits(top, grid, phi, psi, beta, basis, *, order=12, degree=48):
    """Evaluate the gap-side field, total flux and along-edge E."""
    ids, z, _, longitude = grid
    index = ids[:, : 7 * len(longitude)]
    chart = P.geometry(top, index, 0)
    shape = (2, 7, len(longitude), -1)
    tangent, axis = (chart[k] for k in ("T", "axis"))
    j = index.ravel()
    sample = SphericalGrid(theta=top["theta"][j], phi=top["phi"][j])
    rotation = B.gradient_rotation(basis, sample, beta)
    # Contract the potentials before interpolating in z.
    gradients = []
    amplitudes = np.column_stack((phi, psi))
    for direction in top["gradient_map"]:
        values = np.empty((len(j), amplitudes.shape[1]), dtype=amplitudes.dtype)
        for start in range(0, len(j), 128):
            block = slice(start, start + 128)
            idx = j[block]
            gradient = potential_derivative(
                top["tau"][idx],
                top["branch"][idx],
                top["longitude"][idx],
                direction[:, idx],
                order,
                degree,
            )
            values[block] = gradient @ amplitudes
        gradients.append(values)
    grad, stream = np.split(np.stack(gradients).transpose(0, 2, 1), 2, axis=1)
    E, radial, K, loop = trace.total_field(chart["unit"].reshape(-1, 3).T[:, None], grad, stream)

    def project(tangent, v):
        return np.einsum("ji,iwj->jw", tangent.reshape(-1, 2), v).reshape(shape)

    voltage = RM * project(tangent, E)
    total = K + loop
    # F = det(K + W, T), B_eta = xi dot (mu0 K - rotation/R).
    flux = project(tangent, trace.rotate(total))
    magnetic = project(axis, MU0 * K - rotation / RM)
    return dict(F=flux, along=voltage, B=magnetic, Er=radial.T.reshape(shape))


def prediction(geometry, upper, resistance, magnetic, scale, omega):
    """Give the three contributions to outward current in A/m²."""
    J, d, r, dr, dc = (geometry[name][..., None] for name in ("J", "d", "r", "dr", "dc"))
    sign = np.array([-1, 1])[:, None, None]
    change = 1j * omega * RM * scale * d * upper["B"]
    load = -RM * dr * upper["F"]
    tilt = sign * dc * upper["along"]
    impedance = r + resistance[..., None] + 1j * omega * magnetic[..., None]
    factor = -sign / (RM**2 * J * impedance)
    return np.stack((factor * change, factor * load, factor * tilt))


def compare_poles(current, terms):
    """Preserve complex differences before averaging in longitude."""
    estimate = terms.sum(axis=0)
    observed = np.array(C.by_leg(current))
    rms = np.array(C.by_leg(current - estimate))
    return dict(
        current_nA_m2=(1e9 * observed).tolist(),
        predicted_nA_m2=C.by_leg(1e9 * estimate),
        relative=(rms / observed).tolist(),
        terms_nA_m2=[C.by_leg(1e9 * t) for t in terms],
        magnetic_only_relative=(np.array(C.by_leg(current - terms[0])) / observed).tolist(),
    )


def cap_solutions(base, folder, items, levels):
    """Solve a small set of subspaces with a common upper sheet."""
    nf = len(items)
    basis = SHBasis(16, 16)
    _, net, K, potentials, flux, _, H, _, outer, _ = lower.magnetic_terms(
        base, 16, np.arange(nf), base / "load-12-48.npz"
    )
    with np.load(folder / "reduced.npz") as reduced:
        D, force = reduced["D"], reduced["f"]
    free = orders.balanced(net)
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    Q = block_diag(free, np.eye(len(H) - nf))
    inductance = Q.T @ H @ Q
    del H
    states, errors = [], []
    for order, degree in levels:
        keep = [
            m <= order and (kind not in ("north", "south") or k <= degree)
            for kind, k, m, _ in items
        ]
        if not keep[pivot]:
            raise ValueError("The eliminated item must remain in every subspace.")
        columns = np.flatnonzero(np.r_[np.delete(keep, pivot), np.ones(len(basis.n), bool)])
        take = np.ix_(columns, columns)
        y, error = L.solve(inductance[take], D[take], force[columns])
        states.append(Q[:, columns] @ y)
        errors.append(error)
    del Q, inductance, D, free
    # Evaluate the same upper operators on all wind columns once.
    field = np.column_stack(states)
    omega = np.tile(OMEGA, len(states))
    beta = basis.n[:, None] * (outer.T @ field)
    source = (basis.n[:, None] + 1) * beta / RM
    factor = cho_factor(K.T, overwrite_a=True)
    psi = -cho_solve(factor, flux @ (1j * omega * source)) / S.IMPEDANCE**2
    phi = potentials @ field[:nf]
    return dict(errors=errors, states=field, phi=phi, psi=psi, beta=beta)


def sheet_balance(line, voltage, flux, impedance, scale):
    """Check both sheet combinations using the complex upper fields.

    Use the difference of the two loop voltages and the jump of
    the normal upper current. Keep the two winds in separate columns.
    """
    measured = (line[1] - line[0]) / 2
    total = line[0] + line[1]
    closing = RM * (flux[0] - flux[1])
    difference = scale * (voltage[0] - voltage[1])
    asymmetry = impedance[1] - impedance[0]
    series = impedance[0] + impedance[1]
    predicted = (difference - asymmetry * total / 2) / series
    combined = (difference - asymmetry * closing / 2) / series
    return {
        key: T.rms(values).tolist()
        for key, values in (
            ("sum_A", total),
            ("sum_error_A", total - closing),
            ("through_A", measured),
            ("through_voltage_A", predicted),
            ("through_error_A", measured - predicted),
            ("combined_error_A", measured - combined),
        )
    }


def igrf(base, folder, output, items, levels):
    """Compare current and field traces on the same tubes."""
    aligned, cap = levels[-1]
    nf = len(items)
    blocks = []
    for start in range(0, len(levels), 3):
        with np.load(output / f"poles-{start}.npz") as data:
            blocks.append(dict(data))
    errors = np.concatenate([b["errors"] for b in blocks])
    states, phi, psi, beta = [
        np.column_stack([b[name] for b in blocks]) for name in ("states", "phi", "psi", "beta")
    ]
    field, _ = fields(fixed_igrf=True)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    top, grid = I.native_grid(base, items)
    del top["jr"]
    _, z, _, longitude = grid
    resistance, magnetic = leg_impedances(field, longitude, 32)
    rc, mc = leg_impedances(field, longitude, 20)
    geometry = [rim_coefficients(top, grid, k) for k in (1, 2)]
    pole, _ = C.limits(items, longitude, 1)
    report = dict(
        quadrature=[20, 32],
        resistance_ohm=[float(resistance.min()), float(resistance.max())],
        magnetic_H=[float(magnetic.min()), float(magnetic.max())],
        resistance_change=float(np.max(abs(rc / resistance - 1))),
        magnetic_change=float(np.max(abs(mc / magnetic - 1))),
        cases=[],
    )
    values = upper_limits(top, grid, phi, psi, beta, SHBasis(16, 16))
    tests = []
    for first, geo in enumerate(geometry, start=1):
        upper = {name: T.edge(v, z, first) for name, v in values.items()}
        tests.append(
            prediction(geo, upper, resistance, magnetic, scale, np.tile(OMEGA, len(levels)))
        )
    voltage = T.edge(values["Er"], z, 1)
    flux = T.edge(values["F"], z, 1)
    impedance = resistance[..., None] + 1j * OMEGA * magnetic[..., None]
    for i, ((order, degree), error) in enumerate(zip(levels, errors, strict=True)):
        take = slice(2 * i, 2 * i + 2)
        x = states[:, take]
        current = geometry[0]["br"][..., None] * (pole @ x[:nf])
        terms = tests[0][..., take]
        result = compare_poles(current, terms)
        line = (top["sheet_current"].T @ x[:nf]).reshape(2, -1, 2)
        result["sheet"] = sheet_balance(
            line, voltage[..., take], flux[..., take], impedance, scale
        )
        result.update(
            order=order,
            cap=degree,
            residual=error,
            trace_change_nA_m2=C.by_leg(1e9 * (tests[1][..., take] - terms).sum(axis=0)),
        )
        if degree == cap and order == aligned:
            if cap == 12:
                with np.load(folder / "currents.npz") as saved:
                    result["state_check"] = float(
                        np.linalg.norm(x - saved["field"]) / np.linalg.norm(x)
                    )
            widths = (1.0, 0.01)
            band = [C.bands(field, items, longitude, 1, scale, h) @ x[:nf] for h in widths]
            result.update(
                height_m=widths, band_A_rad=[C.by_leg(v) for v in band], trace_A_rad=C.by_leg(line)
            )
        print(order, degree, np.round(result["relative"], 4), np.round(result["current_nA_m2"], 5))
        report["cases"].append(result)
    return report


def cap_sweep(base, folder, order):
    """Condense lower work at order six and cap degree 28."""
    items = gap_current_items(6, 8, 28)
    n = len(items) - 1
    nh = 16 * 18
    h = n + 2 * (2 * order + 1) - 1
    mixed = np.zeros((h + nh, h + nh))
    wind = np.zeros(h + nh, complex)
    for region in ("south", "belt", "north"):
        degree = 32 if region == "belt" else 36
        matrix, source, X, offset = F.region_work(folder, region, degree, order, items=items)
        mixed += matrix
        wind += source
        del matrix, X
    D, f, _, _ = F.lower_equations(mixed, wind, n, nh)
    del mixed
    with np.load(base / "surface.npz") as data:
        J = data["J"]
        free = orders.balanced(data["net"])
    with np.load(base / "load-12-48.npz") as load:
        D[:n, :n] += free.T @ (J.T @ load["phi"]) @ free
    np.savez(folder / "reduced", D=D, f=f)


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "dipole":
        levels = [
            [24, 28, 16, 44, 72, 84, 48],
            [48, 36, 24, 64, 92, 88, 64],
            [64, 48, 32, 66, 100, 92, 76],
        ]
        data = [dipole(Path(args[0]) / "finer.npz", level) for level in levels]
        data.append(dipole(Path(args[0]) / "fine.npz", levels[-1]))
    elif stage in ("igrf", "cap"):
        if stage == "igrf":
            base, lower_folder = map(Path, args[:2])
            aligned, cap, batch = 12, 12, args[2:]
        else:
            base, lower_folder = root, root / "lower"
            aligned, cap, batch = 6, 28, args
        items = gap_current_items(aligned, 8, cap)
        levels = [(m, cap) for m in range(6, aligned, 2)] + [
            (aligned, p) for p in range(6, cap + 1, 2)
        ]
        # Limit the peak memory of the complex solves. The trace
        # calculation reads only the resulting state columns.
        if batch:
            start = int(batch[0])
            columns = cap_solutions(base, lower_folder, items, levels[start : start + 3])
            np.savez(root / f"poles-{start}", **columns)
            sys.exit(0)
        data = igrf(base, lower_folder, root, items, levels)
    elif stage == "upper":
        from experiments.gap_native import rim_igrf

        rim_igrf.upper(root, 16, 6, 28, 8, 64, 64, 12, 48, 1, nested=True)
        sys.exit(0)
    elif stage == "geometry":
        F.geometry(root, root / "lower", 112, 56, items=gap_current_items(6, 8, 28))
        sys.exit(0)
    elif stage == "lower":
        i = int(args[0])
        F.integrate(root, root / "lower", 32 if i in (1, 2) else 36, i, 0, 20)
        sys.exit(0)
    elif stage == "condense":
        cap_sweep(root, root / "lower", int(args[0]))
        sys.exit(0)
    else:
        raise ValueError(stage)
    (root / f"{stage}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
