"""Integrated Faraday and upper-load checks on traced gap fields."""

from contextlib import nullcontext

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap_native import operators as O
from experiments.gap_native import tilted_pairing as T
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import separatrix_magnetic_latitude
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_upper_boundary,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_voltage import gap_line_integrals


def _drive(x, longitude):
    """Return the B.14 switch potential in V at signed cap labels."""
    return 1e3 * x**2 * (1 + x) * np.sqrt(1 - x**2) * np.cos(longitude)


def faraday(
    field,
    reference,
    inner,
    outer,
    items,
    basis,
    inductance,
    Q,
    upper,
    *,
    cap_count,
    closed_count,
    longitude_count,
    node_count,
    aligned=None,
    samples=4,
    lower_orders=(),
):
    """Test a unit external jump and a 1 kV potential switch.

    Use the same physical lines in both tilted constructions. Form
    both drives on the original labels, even for the aligned integral.
    Report signed line residuals scaled by the largest applied voltage.
    """
    closed = separatrix_magnetic_latitude(field, inner, 0.85 * outer)
    rim = separatrix_magnetic_latitude(field, inner, outer)
    tau = 0.6
    cap = np.rad2deg(np.arccos(np.cos(np.deg2rad(rim)) * np.sqrt(1.0 - tau**2)))
    latitude = np.repeat([closed, cap, -cap], samples)
    longitude = np.tile((37.0 + np.arange(samples) * 360.0 / samples) % 360.0, 3)
    labels = longitude
    if aligned is not None:
        labels, _ = T._label_longitude(field, aligned, longitude)
    lines = np.column_stack((latitude, labels))
    with T._untilted_items(field, aligned) if aligned is not None else nullcontext():
        circuits, external = gap_line_integrals(
            field if aligned is None else aligned,
            items,
            inner,
            outer,
            basis,
            lines,
            inductance,
            reference_field=reference,
            cap_count=cap_count,
            closed_count=closed_count,
            longitude_count=longitude_count,
            node_count=node_count,
        )
    de = np.zeros(basis.n.size)
    de[np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]] = 1.0
    step = gap_upper_potential_forcing(
        upper,
        _drive(upper["branch"] * upper["tau"], upper["longitude"]),
        np.zeros_like(upper["sheet_longitude"]),
        equivalent_count=inductance["equivalent_index"].size,
    )
    rhs = np.column_stack((-inductance["F"] @ de, step))
    applied = external @ de
    potential = _drive(np.repeat([0.0, tau, -tau], samples), np.deg2rad(longitude))
    driving = np.column_stack((applied, potential))
    scale = np.max(np.abs(driving[samples:]), axis=0)

    def residuals(space):
        rates = space @ np.linalg.solve(space.T @ inductance["H"] @ space, space.T @ rhs)
        total = (circuits @ rates + driving) / scale
        return {"jump": total[:, 0].tolist(), "switch": total[:, 1].tolist()}

    result = {
        "longitude deg": longitude.tolist(),
        "latitude deg": latitude.tolist(),
        "applied scales": scale.tolist(),
        **residuals(Q),
    }
    # Restrict the raw currents before imposing the single global
    # constraint. No change to line, shell or harmonic quadrature.
    for order in lower_orders:
        count = inductance["equivalent_index"].size
        embedded = _restricted_basis(field, items, inner, outer, count, upper, order)
        result[f"through order {order}"] = residuals(embedded)
    return result


def _restricted_basis(field, items, inner, outer, count, upper, order, cap_degree=None):
    """Embed the free currents at a given order and cap degree."""
    selection = np.array(
        [
            m <= order
            and (cap_degree is None or kind not in ("north", "south") or k <= cap_degree)
            for kind, k, m, _ in items
        ]
    )
    subset = [item for item, keep in zip(items, selection, strict=True) if keep]
    net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    reduced, _, _ = O.circuit_basis(field, subset, inner, outer, count, net_current=net[selection])
    embedded = np.zeros((len(items) + count, reduced.shape[1]))
    embedded[np.r_[selection, np.ones(count, dtype=bool)]] = reduced
    return embedded


def tilted_faraday(
    pieces,
    *,
    exact=False,
    degree=10,
    cap_count=28,
    closed_count=24,
    longitude_count=16,
    node_count=10,
    samples=4,
):
    """Check the same jumps on both degree-10 tilted assemblies."""
    traced, aligned = T.fields()
    primary, product, free = T.inductance_pair(pieces, degree)
    basis = SHBasis(degree, degree)
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    n, m = free.shape
    k = basis.n.size
    Q = np.block([[free, np.zeros((n, k))], [np.zeros((k, m)), np.eye(k)]])
    upper = gap_upper_boundary(traced, items, O.RI, O.RM15, cap_count=28, longitude_count=32)
    dipole = MainField(kind="dipole", epoch=2020, B0=O.BE)
    return faraday(
        traced,
        None if exact else dipole,
        O.RI,
        O.RM15,
        items,
        basis,
        product if exact else primary,
        Q,
        upper,
        cap_count=cap_count,
        closed_count=closed_count,
        longitude_count=longitude_count,
        node_count=node_count,
        aligned=aligned if exact else None,
        samples=samples,
    )


def _aligned_upper(traced, aligned, items, cap_count, longitude_count):
    """Construct the exact tilted metric from axisymmetric flux.

    For apex radius L and aligned sine latitude u on R_M, conservation
    between a strip at the equator and its footprint gives
    R_M^2 |Br| |du| = L |B_theta(L,0)| dL. The label azimuth is the
    longitude of that same apex in the untilted frame.
    """
    with T._untilted_items(traced, aligned):
        upper = gap_upper_boundary(
            aligned, items, O.RI, O.RM15, cap_count=cap_count, longitude_count=longitude_count
        )
    tau = upper["tau"]
    rho = np.sqrt(1.0 - tau**2)
    radius = O.RM15 / rho**2
    derivative = 2.0 * tau * O.RM15 / rho**4
    equator = np.full_like(radius, 90.0)
    Bt = aligned.base.symmetric.field_components(radius, equator, np.zeros_like(radius))[1]
    du = radius * np.abs(Bt) * derivative / (O.RM15**2 * np.abs(upper["field"][0]))
    grid = upper["grid"]
    u = aligned.frame[2] @ T._unit(grid.theta, grid.phi)
    east = np.sqrt(1.0 - u**2)
    labels, dphi = T._label_longitude(aligned, traced, np.rad2deg(upper["longitude"]))
    sheet, _ = T._label_longitude(aligned, traced, np.rad2deg(upper["sheet_longitude"]))
    upper["longitude"] = np.deg2rad(labels)
    upper["sheet_longitude"] = np.deg2rad(sheet)
    cos, sin = upper["azimuth"]
    rotation = np.array([[cos, sin], [-sin, cos]])
    upper["gradient_map"] = rotation * np.array([east / (du * rho), dphi * rho / east])[None]
    return upper


def _load_checks(upper, degree):
    """Check the gauge, dissipation and energy of a grazing probe."""
    field, area = upper["field"], upper["area"]
    strength = np.linalg.norm(field, axis=0)
    load = gap_alfven_load(upper, (strength / 1e6) ** 2 / MU0, load_degree=degree)
    K, D = load["K"], load["D"]
    scale = np.sqrt(np.diag(K))
    eigenvalues = np.linalg.eigvalsh(K / np.outer(scale, scale))
    dissipation = np.linalg.eigvalsh(D)
    mean = load["cap_values"] @ (area / area.sum())
    # V = sqrt(1 - tau^2) cos(phi), glued and rim-regular.
    tau, phi = upper["tau"], upper["longitude"]
    label = [upper["branch"] * tau * np.cos(phi), -np.sin(phi)]
    gradient = np.einsum("abp,bp->ap", upper["gradient_map"], label)
    c = np.abs(field[0]) / strength
    along = np.sum(field[1:] * gradient, axis=0) / strength
    rim = tau == np.min(tau)
    energy = (c * np.sum(gradient**2, axis=0) + along**2 / c) @ area / upper["radius"] ** 2
    checks = {
        "scaled K min": float(eigenvalues[0]),
        "scaled K condition": float(eigenvalues[-1] / eigenvalues[0]),
        "D min over max": float(dissipation[0] / dissipation[-1]),
        "max mean": float(np.max(np.abs(mean))),
        "probe energy times mu0 vA": float(energy),
        "min abs c": float(c.min()),
        "first row max abs a.grad over abs c": float(np.max(np.abs(along[rim]) / c[rim])),
    }
    return load, checks


def load_study(
    field, inner, outer, *, aligned=None, caps=(28, 56, 84), longitudes=32, degrees=(12, 18, 24)
):
    """Compare stiffness and load under separate refinements."""
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    report, loads = {}, {}
    for count in caps:
        upper = gap_upper_boundary(
            field, items, inner, outer, cap_count=count, longitude_count=longitudes
        )
        for degree in degrees if count == caps[-1] else degrees[-1:]:
            name = f"{count} cap nodes, degree {degree}"
            load, report[name] = _load_checks(upper, degree)
            loads[name] = load["K"], load["D"]
            print(name, report[name], flush=True)
            del load
    K, D = loads[name]
    # Compare identical closed circuits on all quadratures. The
    # area-mean gauge makes the response to a net current arbitrary.
    net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    active = np.diag(D) > 0
    free = T.current_free_basis(net[active])
    physical = free.T @ D[np.ix_(active, active)] @ free
    if aligned is not None:
        exact = _aligned_upper(field, aligned, items, caps[-1], longitudes)
        load, report["aligned"] = _load_checks(exact, degrees[-1])
        loads["aligned"] = load["K"], load["D"]
    for key, (stiffness, dissipation) in loads.items():
        if key == name:
            continue
        if stiffness.shape == K.shape:
            report[key]["K relative"] = O.energy_difference(stiffness - K, K)
        diff = dissipation - D
        report[key]["current-free D relative"] = O.energy_difference(
            free.T @ diff[np.ix_(active, active)] @ free, physical
        )
        report[key]["D relative"] = O.energy_difference(
            diff[np.ix_(active, active)], D[np.ix_(active, active)]
        )
    return report


def driven_response(system, coarse):
    """Compare magnetic assemblies on one boundary and current basis.

    Hold the wind, load, current representation and observation nodes
    fixed. Compare the earlier quadrature with the finer system, using
    the latter's H for both energy and jump norms.
    """
    Q, basis = system["Q"], system["basis"]
    H, F = system["H"], system["F"]
    inner = system["inner_radius"]
    degree = np.asarray(basis.n)
    coarse_H, coarse_F = Q.T @ coarse["H"] @ Q, Q.T @ coarse["F"]
    grid = system["currents"]["grid"]
    Y = np.asarray(basis.scalar_evaluation_operator(grid, persist=False).to_array())
    coarse_br = Q.T @ ((coarse["P_inner"] * (degree * (degree + 1) / inner)) @ Y.T)
    trial = dict(system, H=coarse_H, F=coarse_F, br=coarse_br)
    upper = system["upper"]
    net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    nonzonal = [i for i, item in enumerate(system["items"]) if item[2] > 0]
    io = O.ionospheric_load(system, (5.0, 8.0), (5.0, 8.0))
    D = io["D"] + O.alfven_load(system, 1e6)["D"]
    mask = O.bands(system)
    band = mask["closed"] | mask["caps"]
    applied = O.external_field(system, 1e-8, travelling=False)
    jump = -np.linalg.solve(H, F @ applied)
    change = -np.linalg.solve(coarse_H, coarse_F @ applied) - jump
    rates = np.linalg.eigvals(np.linalg.solve(H, D)).real
    trial_rates = np.linalg.eigvals(np.linalg.solve(coarse_H, D)).real
    report = {
        "H": O.energy_difference(coarse_H - H, H),
        "nonzonal share of net row norm": float(
            np.linalg.norm(net[nonzonal]) / np.linalg.norm(net)
        ),
        "net after projection": float(np.linalg.norm(net @ Q[: net.size]) / np.linalg.norm(net)),
        "external jump, Delta y": float(np.sqrt((change @ H @ change) / (jump @ H @ jump))),
        "slowest time s": float(1.0 / rates.min()),
        "slowest relative": float(rates.min() / trial_rates.min() - 1.0),
    }
    wind, forcing = O.neutral_wind(system, 100.0)
    drivers = {
        "neutral wind": (forcing, wind, None),
        "external": (np.zeros(Q.shape[1]), None, O.external_field(system, 1e-8)),
    }
    for driver, (source, electric, external) in drivers.items():
        for period in (30, 120, 600):
            responses = []
            for model in (trial, system):
                y = O.respond(model, D, 2 * np.pi / period, source, external)
                responses.append(O.fields(model, io, y, electric, external))
            for key in ("E", "br"):
                a, b = (response[key] for response in responses)
                relative = O.band_rms(system, a - b, band) / O.band_rms(system, b, band)
                report[f"{driver} {period} s {key}"] = float(relative)
    return report


def order_sensitivity(system, io, D, orders=(1, 2, 3)):
    """Compare current orders at fixed cap resolution and load space.

    Keep the m=1 wind or external driver. Normalize band differences
    by the full-space inductive correction relative to M1, the model
    with rate terms dropped in all field-aligned rows.
    """
    field, items = system["field"], system["items"]
    inner, outer = system["inner_radius"], system["outer_radius"]
    count, upper = system["count"], system["upper"]
    magnetic = system["inductance"]
    band = O.bands(system)
    mask = band["closed"] | band["caps"]
    drive = dict(system, order=1)
    wind, forcing = O.neutral_wind(drive, 100.0)
    external = O.external_field(drive, 1e-8)
    drivers = {
        "neutral wind": (forcing, wind, None),
        "external": (np.zeros_like(forcing), None, external),
    }
    responses = {}
    for order in orders:
        raw = _restricted_basis(field, items, inner, outer, count, upper, order)
        embed = system["Q"].T @ raw
        H = raw.T @ magnetic["H"] @ raw
        F = raw.T @ magnetic["F"]
        model = dict(H=H, F=F, aligned=np.arange(H.shape[0]) < H.shape[0] - count)
        for name, (source, electric, applied) in drivers.items():
            for period in (30, 120, 600):
                for variant in ("new", "M1") if order == orders[-1] else ("new",):
                    y = O.respond(
                        model,
                        embed.T @ D @ embed,
                        2 * np.pi / period,
                        embed.T @ source,
                        applied,
                        variant,
                    )
                    key = name, period, order, variant
                    responses[key] = O.fields(system, io, embed @ y, electric, applied)
    result = {}
    for name in drivers:
        for period in (30, 120, 600):
            fine = responses[name, period, orders[-1], "new"]
            mapped = responses[name, period, orders[-1], "M1"]
            for quantity in ("E", "br"):
                correction = O.band_rms(system, fine[quantity] - mapped[quantity], mask)
                sensitivity = {}
                for order in orders[:-1]:
                    value = responses[name, period, order, "new"][quantity]
                    sensitivity[str(order)] = (
                        O.band_rms(system, value - fine[quantity], mask) / correction
                    )
                result[f"{name} {period} s {quantity}"] = sensitivity
    return result
