"""Native gap operators shared by the step-6 experiments.

One azimuthal order (and order 0) of the production representation on a
centered dipole: H, F and P_inner (``gap_inductance``), the ionospheric
load per hemisphere (``gap_ionosphere``), the Alfven load
(``gap_alfven``), and linear maps from circuit amplitudes to fields at
the ionospheric quadrature nodes: the electric field, the radial current
and the radial magnetic field at R_I. Circuits are the current-free
combinations of the field-aligned items, with the closed-band items kept
as their own columns, and the equivalent currents.

Reference geometry and units follow the standalone reference
(``experiments/gap``): R_I = 6500 km, R_M = 1.5 R_E, B_E = 30 uT.
"""

import os

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0

from experiments.gap.upper_load_dipole import legendre_norm
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import separatrix_magnetic_latitude
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_alfven_load,
    gap_upper_boundary,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
)
from pynamit.simulation.electrodynamics.gap_inductance import (
    gap_inductance,
    gap_radial_rule,
    gap_toroidal_inductance,
)
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
    wind_to_vector_E_tensor,
)

RI, RE, BE = 6500e3, 6371.2e3, 3.0e-5
RM15, RM25 = 9567.15e3, 2.5 * 6378.1e3
CAP_COUNT, CLOSED_COUNT = 64, 48
# Degrees kept clear of the separatrix footprint (as the reference).
BAND = 5.0


def energy_difference(change, reference):
    """Bound y.T change y / y.T reference y on resolved directions.

    Sheet currents are in A per radian, volume-current amplitudes in
    A/(m^2 T). Scale by each item's reference energy before testing
    rank. Otherwise changing units can remove entire sheet directions.
    On a single shell close to R_M the closed profiles become nearly
    dependent. Report the retained dimension together with the range.
    """
    diagonal = np.diag(reference)
    if not np.all(diagonal > 0.0):
        raise ValueError("Each item needs positive reference energy.")
    scale = np.sqrt(diagonal)
    units = np.outer(scale, scale)
    w, V = np.linalg.eigh(reference / units)
    threshold = 1e-12 * w[-1]
    if w[0] < -threshold:
        raise ValueError("The reference energy is indefinite.")
    resolved = w > threshold
    P = V[:, resolved] / np.sqrt(w[resolved])
    scaled = change / units
    relative = P.T @ scaled @ P
    energy = np.linalg.eigvalsh(0.5 * (relative + relative.T))
    return {
        "Jacobi-scaled": float(np.max(np.abs(scaled))),
        "epsilon": float(np.max(np.abs(energy))),
        "energy min": float(energy[0]),
        "energy max": float(energy[-1]),
        "resolved": int(np.sum(resolved)),
        "dimension": int(w.size),
    }


def _regular_constraints(items, members):
    """Return rows that remove the separatrix structure of a group.

    No sheet currents, and the cap current per unit tau vanishes at the
    separatrix footprint (tau = 0), so the 1/tau behaviour is absent:
    the reference's regularization of its extended model (B.12).
    """
    rows = []
    for side in ("north", "south"):
        row = np.zeros(len(members))
        for column, i in enumerate(members):
            kind, index = items[i][:2]
            if kind == f"sheet_{side}":
                selector = np.zeros(len(members))
                selector[column] = 1.0
                rows.append(selector)
            elif kind == side:
                row[column] = np.sqrt(2 * index + 1.0) * (-1.0) ** index
        rows.append(row)
    return np.array(rows)


def circuit_basis(
    field,
    items,
    inner_radius,
    outer_radius,
    equivalent_count,
    regular=False,
    *,
    upper=None,
    net_current=None,
):
    """Return Q and the masks of closed-band and field-aligned columns.

    Closed-band items carry no net current and stay as their own
    columns; the other items of each (order, parity) are combined into
    current-free combinations; then the equivalent currents. With
    ``regular``, the combinations carry no separatrix structure
    (``_regular_constraints``). On a non-axisymmetric field, pass the
    upper quadrature or its integrated net current per item. One
    current constraint then couples all orders.
    """
    coupled = upper is not None or net_current is not None
    if net_current is not None:
        if upper is not None:
            raise ValueError("Pass the upper rule or its integrated current only once.")
        net = net_current
    elif upper is None:
        grids = gap_footprint_grids(field, inner_radius, outer_radius, 2000, items=items)
        net = net_radial_current(items, field, grids, inner_radius, outer_radius)
    else:
        net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    closed = [i for i, item in enumerate(items) if item[0] == "closed"]
    identity = np.eye(len(items))
    columns = [identity[:, i] for i in closed]
    groups = sorted({(item[2], item[3]) for item in items if item[0] != "closed"})
    for group in groups:
        members = [i for i, item in enumerate(items) if item[0] != "closed" and item[2:] == group]
        if regular:
            constraints = _regular_constraints(items, members)
            if group[0] == 0 and not coupled:
                net_rows = np.atleast_2d(net[members]).reshape(-1, len(members))
                constraints = np.vstack((constraints, net_rows))
            _, singular, vt = np.linalg.svd(constraints)
            rank = int(np.sum(singular > 1e-12 * singular[0]))
            free = vt[rank:].T
        else:
            free = (
                current_free_basis(net[members])
                if group[0] == 0 and not coupled
                else np.eye(len(members))
            )
        for k in range(free.shape[1]):
            column = np.zeros(len(items))
            column[members] = free[:, k]
            columns.append(column)
    Z = np.column_stack(columns)
    if coupled:
        cap = Z[:, len(closed) :]
        Z = np.column_stack((Z[:, : len(closed)], cap @ current_free_basis(net @ cap)))
    Q = np.block(
        [
            [Z, np.zeros((len(items), equivalent_count))],
            [np.zeros((equivalent_count, Z.shape[1])), np.eye(equivalent_count)],
        ]
    )
    size = Q.shape[1]
    closed_mask = np.zeros(size, dtype=bool)
    closed_mask[: len(closed)] = True
    aligned_mask = np.zeros(size, dtype=bool)
    aligned_mask[: Z.shape[1]] = True
    return Q, closed_mask, aligned_mask


def build(
    order=1,
    outer_radius=RM15,
    degree=80,
    closed_count=6,
    cap_degree=6,
    load_degree=24,
    with_inductance=True,
    regular=False,
    field=None,
    *,
    inner_radius=None,
    reference_field=None,
    toroidal_longitudes=None,
    poloidal_longitudes=None,
    boundary_cap_count=CAP_COUNT,
    cap_count=56,
    closed_nodes=48,
    radial_rule=None,
    toroidal=None,
    sources=None,
):
    """Assemble the native operators of one azimuthal order (and 0).

    Conductance- and speed-dependent parts are separate
    (``ionospheric_load``, ``alfven_load``). Without inductance (steady
    states only), H, F and the radial magnetic field maps are None.
    ``regular`` removes the separatrix structure (``circuit_basis``).
    ``field`` replaces the centered dipole (for example a traced one).
    Use inner_radius to match a dipole control to a traced case.
    For IGRF use all model-frame harmonic orders. A centered dipole
    supplies the subtraction geometry. Toroidal pairing and harmonic
    projections take independent longitude rules. Precomputed pieces
    must share the field, items and radial rule. Refine the two
    boundary cap rules independently of the shell quadrature.
    """
    field = MainField(kind="dipole", epoch=2020, B0=BE) if field is None else field
    inner = field.inner_radius if getattr(field, "traced", False) else RI
    if inner_radius is not None:
        if getattr(field, "traced", False) and inner != inner_radius:
            raise ValueError("The inner radius must match the traced footprints.")
        inner = inner_radius
    if field.kind == "igrf" and reference_field is None:
        reference_field = MainField(kind="dipole", epoch=2020)
    general = reference_field is not None
    items = gap_current_items(max_order=order, closed_count=closed_count, cap_degree=cap_degree)
    basis = SHBasis(degree, degree if general else order)
    if poloidal_longitudes is None:
        poloidal_longitudes = max(32, 4 * (degree + order + 1)) if general else 4 * order + 2
    boundary_columns = poloidal_longitudes if general else 4 * order + 2
    # Dense K persists. With induction it coexists with Y, the
    # circuit radial fields and the external radial fields. The
    # blocked current evaluation avoids a second full copy of K.
    limit = os.environ.get("PYNAMIT_GAP_RSS_LIMIT")
    points = 2 * (boundary_cap_count + CLOSED_COUNT) * boundary_columns
    elements = 2 * points * (len(items) + basis.n.size)
    if with_inductance:
        elements += points * (len(items) + 3 * basis.n.size)
    minimum = elements * np.dtype(float).itemsize
    if limit is not None and minimum > int(limit):
        raise MemoryError(
            f"Dense ionospheric currents and requested field maps require {minimum / 2**20:.0f} "
            f"MiB, above the guarded limit of {int(limit) / 2**20:.0f} MiB."
        )
    currents = gap_ionosphere_currents(
        field,
        items,
        inner,
        outer_radius,
        basis,
        equivalent_degree=degree,
        cap_count=boundary_cap_count,
        closed_count=CLOSED_COUNT,
        longitude_count=boundary_columns,
        reference_field=reference_field,
    )
    upper = gap_upper_boundary(
        field,
        items,
        inner,
        outer_radius,
        cap_count=boundary_cap_count,
        longitude_count=boundary_columns,
    )
    count = currents["equivalent_index"].size
    Q, closed, aligned = circuit_basis(
        field, items, inner, outer_radius, count, regular, upper=upper if general else None
    )
    grid = currents["grid"]
    latitude = 90.0 - np.asarray(grid.theta)
    longitude = np.deg2rad(np.asarray(grid.phi))
    system = {
        "field": field,
        "items": items,
        "basis": basis,
        "order": order,
        "inner_radius": inner,
        "outer_radius": outer_radius,
        "load_degree": load_degree,
        "count": count,
        "Q": Q,
        "closed": closed,
        "aligned": aligned,
        "H": None,
        "currents": currents,
        "upper": upper,
        "latitude": latitude,
        "longitude": longitude,
        "area": currents["area"],
        "separatrix": float(separatrix_magnetic_latitude(field, inner, outer_radius)),
    }
    if general:
        # Classify conjugate bands in apex coordinates. Keep model
        # coordinates for geographic wind and harmonic evaluation.
        lat, lon = field.model_to_geo_coordinates(latitude, np.asarray(grid.phi))
        system["label_latitude"] = field.geographic_to_magnetic_coordinates(lat, lon)[0]
    if not with_inductance:
        return system

    if radial_rule is None:
        radial_rule = gap_radial_rule(inner, outer_radius, degree)
    if toroidal is None and (general or toroidal_longitudes is not None):
        toroidal = gap_toroidal_inductance(
            field,
            items,
            inner,
            outer_radius,
            radial_rule,
            reference_field=reference_field,
            cap_count=cap_count,
            closed_count=closed_nodes,
            longitude_count=toroidal_longitudes,
        )
    inductance = gap_inductance(
        field,
        items,
        inner,
        outer_radius,
        basis,
        equivalent_degree=degree,
        cap_count=cap_count,
        closed_count=closed_nodes,
        longitude_count=poloidal_longitudes,
        reference_field=reference_field,
        radial_rule=radial_rule,
        toroidal=toroidal,
        sources=sources,
    )
    jr = currents["jr"]
    Y = np.asarray(basis.scalar_evaluation_operator(grid, persist=False).to_array())
    n = np.asarray(basis.n, dtype=float)
    # Radial field at R_I: circuits and inward continuation.
    br_circuits = (inductance["P_inner"] * (n * (n + 1) / inner)) @ Y.T
    br_external = ((inner / outer_radius) ** (n - 1))[:, None] * Y.T
    system.update(
        {
            "H": Q.T @ inductance["H"] @ Q,
            "F": Q.T @ inductance["F"],
            "norms": inductance["norms"],
            "inductance": inductance,
            "jr": Q[: len(items)].T @ jr,
            "br": Q.T @ br_circuits,
            "br_external": br_external,
        }
    )
    return system


def hemispheric_resistances(system, north, south):
    """Return etaP, etaH at the nodes from (SigmaP, SigmaH) per side."""
    northern = system.get("label_latitude", system["latitude"]) > 0
    SigmaP = np.where(northern, north[0], south[0])
    SigmaH = np.where(northern, north[1], south[1])
    return conductance_to_resistance(SigmaP, SigmaH)


def ionospheric_load(system, north, south):
    """Return D_ion (reduced), its hemispheric parts and the E maps."""
    currents, Q = system["currents"], system["Q"]
    etaP, etaH = hemispheric_resistances(system, north, south)
    northern = system.get("label_latitude", system["latitude"]) > 0
    parts = {}
    for name, mask in (("north", northern), ("south", ~northern)):
        load = gap_ionospheric_load(currents, etaP * mask, etaH * mask)
        parts[name] = Q.T @ load @ Q
    field = currents["field"]
    unit = field / np.linalg.norm(field, axis=0)
    R = np.asarray(perpendicular_resistance_tensor(etaP, etaH, unit))[1:, 1:]
    K = np.einsum("aip,ik->akp", currents["current"], Q)
    return {
        "D": parts["north"] + parts["south"],
        "north": parts["north"],
        "south": parts["south"],
        "E": np.einsum("abp,bkp->akp", R, K),  # (2, circuits, nodes)
    }


def alfven_load(system, speed):
    """Return the reduced Alfven load for a uniform speed (m/s)."""
    upper = system["upper"]
    density = np.sum(upper["field"] ** 2, axis=0) / (MU0 * speed**2)
    load = gap_alfven_load(
        upper, density, load_degree=system["load_degree"], equivalent_count=system["count"]
    )
    Q = system["Q"]
    return {"D": Q.T @ load["D"] @ Q, "load": load}


def potential_wind(system, amplitude, degree=None, travelling=True, sense=-1):
    """Return E_wind = -grad Phi_w and its forcing.

    Phi_w = A P~_l^m(x) w(phi) / sqrt(2 pi), with P~ the orthonormal
    Legendre functions (the reference's normalization); the default
    degree is m + 1, the reference's potential wind. With
    ``travelling``, w = exp(i sense m phi) as cos + i sense sin;
    otherwise w = cos(m phi). The reference's dipole points the other
    way (B out of the northern hemisphere): its exp(i m phi) is the
    mirror image of the native exp(-i m phi), hence the default sense.
    """
    m = system["order"]
    degree = m + 1 if degree is None else degree
    x = np.sin(np.deg2rad(system["latitude"]))
    sine = np.sqrt(1.0 - x**2)
    P, dP = legendre_norm(degree, m, x)
    f, df = P[degree - m] / np.sqrt(2 * np.pi), dP[degree - m] / np.sqrt(2 * np.pi)
    phi = system["longitude"]
    E, forcing = 0.0, 0.0
    components = ((1.0, 0.0), (1j * sense, np.pi / (2 * m))) if travelling else ((1.0, 0.0),)
    for weight, shift in components:
        angle = m * (phi - shift)
        gradient = amplitude * np.stack(
            (-sine * df * np.cos(angle), -m * f * np.sin(angle) / sine)
        )
        E_part = -gradient / system["inner_radius"]
        E = E + weight * E_part
        forcing = forcing + weight * (
            system["Q"].T @ gap_ionospheric_forcing(system["currents"], E_part)
        )
    return E, forcing


def neutral_wind(system, speed, degree=None, travelling=True, sense=-1):
    """Return E_wind = -(u x B)_h of a divergent wind and its forcing.

    u = U R grad_S(P~_l^m(x) w(phi) / sqrt(2 pi)) with U = ``speed``
    (m/s); P~, w, the default degree and ``sense`` as in
    ``potential_wind``. PynaMIT's wind map: the horizontal part of
    -u x B involves B_r only, -B_r (u_phi, -u_theta), so the meridional
    EMF vanishes on the dip equator, where the thin-sheet resistance
    eta_P b_r**2 does. The potential wind's meridional EMF does not
    (l - m odd): its closed-band steady Joule heating is not integrable.
    """
    m = system["order"]
    degree = m + 1 if degree is None else degree
    x = np.sin(np.deg2rad(system["latitude"]))
    sine = np.sqrt(1.0 - x**2)
    P, dP = legendre_norm(degree, m, x)
    f, df = P[degree - m] / np.sqrt(2 * np.pi), dP[degree - m] / np.sqrt(2 * np.pi)
    to_E = np.asarray(wind_to_vector_E_tensor(system["currents"]["field"]))[1:]
    phi = system["longitude"]
    E, forcing = 0.0, 0.0
    components = ((1.0, 0.0), (1j * sense, np.pi / (2 * m))) if travelling else ((1.0, 0.0),)
    for weight, shift in components:
        angle = m * (phi - shift)
        u = speed * np.stack((-sine * df * np.cos(angle), -m * f * np.sin(angle) / sine))
        E_part = np.einsum("ijp,jp->ip", to_E, u)
        E = E + weight * E_part
        forcing = forcing + weight * (
            system["Q"].T @ gap_ionospheric_forcing(system["currents"], E_part)
        )
    return E, forcing


def compatible_pattern(x, longitude, m=1):
    """Return the reference's compatible incoming potential, per volt.

    F(theta) cos(m phi), F = cos**2 (1 + cos) sin**m of theta.
    """
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    return np.cos(theta) ** 2 * (1 + np.cos(theta)) * np.sin(theta) ** m * np.cos(m * longitude)


def convection(system, amplitude, travelling=True, sense=-1):
    """Return the forcing of an incoming potential A F w on R_M (V).

    F(theta) is ``compatible_pattern``; w = exp(i sense m phi) with
    ``travelling``, else cos (see ``potential_wind`` for the sense).
    """
    upper, m = system["upper"], system["order"]
    total = 0.0
    components = ((1.0, 0.0), (1j * sense, np.pi / (2 * m))) if travelling else ((1.0, 0.0),)
    for weight, shift in components:
        x_caps = upper["branch"] * upper["tau"]
        caps = amplitude * compatible_pattern(x_caps, upper["longitude"] - shift, m)
        sheet_longitude = upper["sheet_longitude"] - shift
        sheets = amplitude * compatible_pattern(0.0 * sheet_longitude, sheet_longitude, m)
        forcing = gap_upper_potential_forcing(
            upper, caps, sheets, equivalent_count=system["count"]
        )
        total = total + weight * forcing
    return system["Q"].T @ total


def external_field(system, amplitude, degree=1, travelling=True, sense=-1):
    """Return the coefficients e of an external radial field on R_M (T).

    The field A Y(x) w(phi), Y on the unit-normalized real harmonic of
    the given degree and order (the reference's normalization), with
    w = exp(i sense m phi) if ``travelling``, else cos.
    """
    basis = system["basis"]
    e = np.zeros(basis.n.size, dtype=complex)
    pair = np.flatnonzero((basis.n == degree) & (basis.m == system["order"]))
    weights = (1.0, 1j * sense) if travelling else (1.0,)
    for k, weight in zip(pair[: len(weights)], weights, strict=True):
        e[k] = weight * amplitude / np.sqrt(system["norms"][k])
    return e if travelling else e.real


def respond(system, D, omega, forcing, external=None, variant="new"):
    """Return the periodic response, or that of a reduced variant.

    (i w H + D) y = s - i w F e for the new model.

    ``variant`` "M1" drops the rate term (and the external ribbon flux)
    from every field-aligned row, "M1c" from the closed-band rows only.
    """
    H, F = system["H"], system["F"]
    rhs = forcing.astype(complex)
    if external is not None:
        rhs = rhs - 1j * omega * (F @ external)
    rate = 1j * omega * H
    if variant != "new":
        rows = system["aligned"] if variant == "M1" else system["closed"]
        rate = rate.copy()
        rate[rows] = 0.0
        rhs[rows] = forcing[rows]
    return np.linalg.solve(rate + D, rhs)


def fields(system, ionosphere, y, wind=None, external=None):
    """Return the electric field, radial current and b_r at R_I."""
    E = np.einsum("akp,k->ap", ionosphere["E"], y)
    if wind is not None:
        E = E + wind
    br = system["br"].T @ y
    if external is not None:
        br = br + system["br_external"].T @ external
    return {"E": E, "jr": system["jr"].T @ y, "br": br}


def bands(system):
    """Return masks of the closed band and caps, BAND degrees clear."""
    lat, sep = system.get("label_latitude", system["latitude"]), system["separatrix"]
    closed = np.abs(lat) < sep - BAND
    caps = np.abs(lat) > sep + BAND
    return {
        "closed": closed,
        "closed N": closed & (lat > 0),
        "closed S": closed & (lat < 0),
        "caps": caps,
        "cap N": caps & (lat > 0),
        "cap S": caps & (lat < 0),
    }


def band_rms(system, value, mask):
    """Return the area-weighted band RMS of a scalar or vector field.

    Times sqrt(2): the RMS amplitude of the e^(i m phi) mode, the
    reference's complex-amplitude norm.
    """
    value = np.asarray(value)
    power = np.sum(np.abs(value) ** 2, axis=0) if value.ndim == 2 else np.abs(value) ** 2
    area = system["area"][mask]
    return float(np.sqrt(2.0 * np.sum(power[mask] * area) / np.sum(area)))
