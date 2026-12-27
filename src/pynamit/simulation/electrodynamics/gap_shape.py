"""Stationary two-cap boundary on field-line labels.

CPU geometry and harmonic work for a prescribed flux per apex radian.
The surface is not a magnetic shell of the spherical volume solver.
The current measure includes two open rims. The passing current never
enters the load. Solid harmonics refer to one common radius R0.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve

from pynamit.geomagnetism.field_lines import _unit_field
from pynamit.geomagnetism.open_flux import _apex_rim, open_tube_surface
from pynamit.simulation.electrodynamics.gap_alfven import gap_hemispheric_load
from pynamit.simulation.electrodynamics.gap_currents import fac_rule_matrix, sheet_current_matrix
from pynamit.simulation.electrodynamics.gap_evolution import gap_circuit_basis
from pynamit.simulation.electrodynamics.gap_inductance import (
    _differentiation_matrix,
    _rotated_harmonic_blocks,
    _unit_gauss,
)
from pynamit.simulation.electrodynamics.gap_return import _arc_coordinates, _lobe_integral
from pynamit.simulation.electrodynamics.gap_shear import (
    check_rim_voltage,
    close_cap_rim,
    shear_return,
)


def surface_derivatives(surface, positions):
    """Differentiate in physical normalized angle and longitude.

    The Fourier derivative follows a row. Subtract its drift in
    physical angle to obtain the derivative at fixed tube label.
    """
    t, phi = surface["latitude_nodes"], surface["longitude_deg"]
    rows, columns = len(t), len(phi)
    xyz = positions.reshape(2, rows, columns, 3)
    D = surface["derivative"] if "derivative" in surface else _differentiation_matrix(rows)
    dt = np.einsum("kij,sjkc->sikc" if D.ndim == 3 else "ij,sjkc->sikc", 2 * D, xyz)
    m = np.fft.fftfreq(columns, 1 / columns)
    dp = np.fft.ifft(np.fft.fft(xyz, axis=2) * (1j * m[:, None]), axis=2).real
    if "angle_drift" in surface:
        dp -= surface["angle_drift"][None, :, :, None] * dt
    return dt, dp


def _label_tangents(surface, positions):
    """Differentiate Cartesian points on each unit label hemisphere."""
    t = surface["latitude_nodes"]
    south, east = surface_derivatives(surface, positions)
    south *= 2 / np.pi
    south[1] *= -1
    east /= np.cos(t).reshape(1, len(t), -1, 1)
    south, east = south.reshape(-1, 3), east.reshape(-1, 3)
    return south, east


def _surface_metric(field, surface):
    """Obtain local orthonormal frames, areas and the inverse chart.

    Columns of the physical Jacobian are south and east derivatives
    on the unit label sphere. The first tangent follows the field
    at the rim. Use the exact transported flux in the normal entry
    after independently checking the differentiated geometry.
    """
    r0, radius = surface["reference_radius"], surface["radius"]
    south, east = _label_tangents(surface, surface["position"])
    cross = np.cross(south, east)
    jac = np.linalg.norm(cross, axis=1)
    normal = cross / jac[:, None]
    radial = surface["position"] / radius[:, None]
    cosine = np.sum(normal * radial, axis=1)
    if not np.all(cosine > 0):
        raise ValueError("The termination must be a resolved star-shaped surface.")
    first = south / np.linalg.norm(south, axis=1, keepdims=True)
    second = np.cross(normal, first)
    axes = np.stack((normal, first, second))
    transpose = np.einsum("ipc,jpc->pij", np.stack((south, east)), axes[1:])
    gradient = np.linalg.inv(transpose / r0).transpose(1, 2, 0)
    grid = SphericalGrid(
        theta=np.rad2deg(np.arctan2(np.hypot(radial[:, 0], radial[:, 1]), radial[:, 2])),
        phi=np.rad2deg(np.arctan2(radial[:, 1], radial[:, 0])) % 360,
    )
    br, bt, bp = field.field_components(radius, grid.theta, grid.phi)
    angle = np.deg2rad(grid.phi)
    e = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    s = np.cross(e, radial)
    basis = np.stack((s, e))
    vector = br[:, None] * radial + bt[:, None] * s + bp[:, None] * e
    local = np.einsum("ipc,pc->ip", axes, vector)
    area = jac * np.tile(surface["label_weight"].ravel(), 2)
    flux = -surface["side"] * np.tile(surface["flux_weight"].ravel(), 2)
    defect = np.max(abs(local[0] * area / flux - 1))
    if not np.isfinite(defect) or defect > 0.01:
        raise ValueError("The chart does not resolve the transported flux. Refine both angles.")
    local[0] = flux / area
    # n = (rhat - grad_Omega log R) (n . rhat).
    slope = -np.einsum("ipc,pc->ip", basis, normal) / cosine
    return dict(
        grid=grid,
        normal=normal,
        tangent=axes[1:],
        field=local,
        gradient_map=gradient,
        area=area,
        solid_angle=area * cosine / radius**2,
        log_slope=slope,
        flux_defect=defect,
    )


def shaped_upper_boundary(
    field, items, inner_radius, flux, *, rows=24, shape_power=1, elements=None
):
    """Give the physical upper chart, signed current measures and rims.

    The field components here are normal, first tangent and second
    tangent. As in the spherical solver, the column of the FAC basis
    is alpha = j_parallel / |B|. Each flux value is in Wb/rad.
    """
    rule = None if elements is None else elements.rule(rows)
    fitted = elements is not None and elements.contour
    if fitted:
        flux = _apex_rim(field, inner_radius, flux)
        if len(elements.contour) != len(flux.longitude):
            raise ValueError("Use one fitted contour label per apex longitude.")
        physical, weights, drift = elements.physical_rule(rows)
        rule = physical, weights
    surface = open_tube_surface(
        field, inner_radius, flux, rows=rows, shape_power=shape_power, rule=rule
    )
    if elements is not None:
        surface["derivative"], surface["edge_rule"] = elements.geometry(rows)
        surface["weights"] = rule[1]
        if fitted:
            surface["angle_drift"] = drift
            surface["reference_nodes"] = elements.rule(rows)[0]
    top = _surface_metric(field, surface)
    if elements is not None:
        top["elements"] = elements
    phi = surface["longitude_deg"]
    tau = surface["tau"]
    rule = dict(tau=tau, longitude=phi)
    if fitted:
        rule["reference_tau"] = np.sin(surface["reference_nodes"] * np.pi / 2)
    # The cap profile and the line limit carry the same longitude
    # dependence of dPsi / d(tau²) at the boundary.
    jac = surface["rim_flux_density"] * np.cos(np.deg2rad(surface["rim_latitude"])) ** -2
    profile = jac / jac[0]
    top["rim_profile"] = profile
    cap, rim = [], []
    for name in ("south", "north"):
        cap.append(fac_rule_matrix(items, rule, name, None))
        rim.append(sheet_current_matrix(items, phi, "sheet_" + name) * profile[:, None])
    edge = np.vstack(rim).T
    edge[[item[0] == "sheet_closed" for item in items]] = 0
    top.update(
        surface=surface,
        radius=surface["reference_radius"],
        branch=surface["side"],
        tau=np.tile(tau.ravel() if fitted else np.repeat(tau, len(phi)), 2),
        longitude=np.tile(np.radians(phi), 2 * rows),
        jr=np.vstack(cap).T * top["field"][0],
        sheet_branch=np.repeat([-1.0, 1.0], len(phi)),
        sheet_longitude=np.tile(np.radians(phi), 2),
        sheet_weight=np.full(2 * len(phi), 2 * np.pi / len(phi)),
        edge_current=edge,
        max_order=max(item[2] for item in items),
        item_count=len(items),
    )
    return top


def _launch_geometry(field, top):
    """Give Cartesian directions and radius ratios on each branch."""
    s = top["surface"]
    r = s["radius"]
    apex = s["apex_position"]
    height = np.linalg.norm(apex, axis=1)
    sign = -s["side"][:, None]
    return (
        s["position"] / r[:, None],
        sign * _unit_field(field, s["position"]),
        apex / height[:, None],
        sign * _unit_field(field, apex),
        np.sqrt(r / height),
        s["crossing"],
    )


def lobe_directions(arc):
    """Return directions of the magnetic paths at 1/r = 0."""
    p = arc[-1]
    u = 1 - p / np.sqrt(1 + p**2)
    d, _ = _arc_coordinates(*arc, u[:, None])
    d = d[:, 0]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def tube_shear_form(surface, positions, axis, alfven_speed):
    """Shear work (S) in south/east unit label derivatives.

    Project the two separation vectors perpendicular to the outward
    tube direction. For their Gram matrix g, the transverse area
    times inverse metric is sqrt(det g) g^-1. Compute its cofactor
    using the oriented area to retain accuracy near tangency.
    Pass launch positions (m) with the outgoing unit field, or
    unit endpoints as both arguments for the radial asymptote.
    """
    if not np.isfinite(alfven_speed) or alfven_speed <= 0:
        raise ValueError("Supply a positive shear speed in m/s.")
    if axis.shape != positions.shape or not np.allclose(
        (axis * axis).sum(axis=1), 1, atol=1e-11, rtol=0
    ):
        raise ValueError("Supply one outward unit vector per open tube.")
    south, east = _label_tangents(surface, positions)
    jac = (axis * np.cross(south, east)).sum(axis=1)
    if not np.all(np.isfinite(jac) & (jac > 0)):
        raise ValueError("Open tubes must preserve transverse orientation. Check both grids.")
    # The cofactor Gram uses rotated separation vectors, so no
    # nearly singular metric is inverted at the cap edge.
    dual = np.cross(axis[:, None], np.stack((east, -south), axis=1))
    weights = np.tile(surface["label_weight"].ravel(), 2) / (jac * MU0 * alfven_speed)
    return (dual @ dual.transpose(0, 2, 1)) * weights[:, None, None]


def shaped_return_integrals(field, top, basis, *, nodes=None, arc=None):
    """Integrate W_k = (R0/r)^l T_k . d rhat from each launch point.

    The two radial rim paths give zero. Use the physical launch
    radius in the geometry, then rescale to the common test radius.
    """
    if arc is None:
        arc = _launch_geometry(field, top)
    r = top["surface"]["radius"]
    degree = np.asarray(basis.n)
    nodes = max(48, int(max(degree)) + 8) if nodes is None else nodes
    u, weight = _unit_gauss(nodes)
    chunk = max(1, 2**18 // (nodes * len(degree)))
    line = np.empty((len(r), len(degree)))
    for start in range(0, len(r), chunk):
        rows = slice(start, start + chunk)
        line[rows] = _lobe_integral(basis, tuple(a[rows] for a in arc), u, weight)
        line[rows] *= (top["radius"] / r[rows, None]) ** degree
    return line


def _symmetric(a):
    return (a + a.T) * 0.5


def shaped_magnetic_work(top, basis):
    """Two-sided harmonic energy per pair of trace coefficients (1/H).

    On r = R(omega) the normal magnetic flux 2-form is sum c_k dW_k.
    The decaying field has potential sum c_k l (R0/r)^(l+1) Y_k / R0.
    Match its normal trace weakly to a regular potential in the ball.
    The regular field is the change in field at fixed interior
    currents. This energy enters once, including the far side.
    """
    if not basis.omits_constant_mode():
        raise ValueError("Use magnetic harmonics of positive degree.")
    degree = np.asarray(basis.n, float)
    count = degree.size
    S = np.zeros((count, count))
    B = np.zeros_like(S)
    E = np.zeros_like(S)
    flux = np.empty((len(top["area"]), count))
    x = top["surface"]["radius"] / top["radius"]
    for rows, rotated in _rotated_harmonic_blocks(basis, top["grid"]):
        grid = SphericalGrid(theta=top["grid"].theta[rows], phi=top["grid"].phi[rows])
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
        slope = top["log_slope"][:, rows]
        dot = slope[0, :, None] * rotated[1] - slope[1, :, None] * rotated[0]
        a = x[rows, None]
        w = top["solid_angle"][rows, None]
        regular = a**degree
        outgoing = degree / regular
        flux[rows] = outgoing * ((degree + 1) * Y + dot)
        test = (w * regular * Y).T
        # S is the interior Dirichlet integral in units of R0.
        S += test @ (a * regular * (degree * Y - dot))
        B += test @ flux[rows]
        E += (w * outgoing * Y / a).T @ flux[rows]
    rel = max(np.linalg.norm(k - k.T) / np.linalg.norm(k) for k in (S, E))
    if not np.isfinite(rel) or rel > 1e-4:
        raise ValueError("Harmonic flux quadrature lost reciprocity. Refine the angular grid.")
    scale = MU0 * top["radius"]
    factor = cho_factor(_symmetric(S))
    inner = cho_solve(factor, B)
    exterior = _symmetric(E) / scale
    interior = _symmetric(B.T @ inner) / scale
    # The opposite normal on the exterior gives a sum of energies.
    G = exterior + interior
    return dict(
        G=G,
        factor=cho_factor(G),
        exterior=exterior,
        exterior_form=_symmetric(E),
        interior=interior,
        regular_potential=-inner,
        interior_factor=factor,
        basis=basis,
        flux=flux,
        reciprocity_defect=rel,
    )


def shaped_sheet_work(magnetic, trace, moments):
    """Change the magnetic return on an otherwise unchanged domain.

    Inputs are (circuits, harmonics). The reference trace c is in Wb.
    Supply the change of the W moments in A relative to the reference
    closure. Return the increment of H (including both mutual terms)
    and the increment of c. Never reuse a spherical volume after a
    shape change.
    """
    delta = cho_solve(magnetic["factor"], moments.T).T
    mutual = trace @ moments.T
    return mutual + mutual.T + _symmetric(delta @ moments.T), delta


def shaped_gap_boundary(
    field,
    items,
    inner_radius,
    flux,
    basis,
    *,
    alfven_speed,
    rows=24,
    load_degree=12,
    load_order=None,
    shape_power=1,
    radiation="launch",
    magnetic_return="shear",
    elements=None,
):
    """Assemble the shaped magnetic return and passive shear work.

    "launch" matches the field where it crosses the surface.
    "asymptote" maps the work voltage to a radial outgoing shear
    line on the angular endpoints of the very same magnetic paths.
    The latter assumes ideal instantaneous transfer to that line.
    Both use a specified wave speed (m/s) and separate cap gauges.
    magnetic_return="shear" derives the equivalent moments from the
    local transverse magnetic field and its normal flux. It requires
    launch matching. The control "lobes" integrates exterior paths.

    The result acts on a circuit space on this same geometry.
    The independent columns of Q enforce separate net currents and
    solve for neutral edge variations. The work of external driving
    is minus the incoming open-circuit voltage paired with dI.
    """
    if not any(k == "sheet_closed" for k, *_ in items):
        raise ValueError("The separate lobes require a passing rim and two open rims.")
    m = max(item[2] for item in items)
    order = m if load_order is None else load_order
    if not np.isfinite(alfven_speed) or alfven_speed <= 0 or order < m:
        raise ValueError("Supply a positive wave speed and resolve the current phases.")
    rim = _apex_rim(field, inner_radius, flux)
    if len(rim.longitude) <= 2 * max(order, np.max(abs(basis.m))) or rows < load_degree:
        raise ValueError("Resolve the sheet harmonics and voltage profiles in both angles.")
    if radiation not in ("launch", "asymptote"):
        raise ValueError("Choose radiation='launch' or 'asymptote'.")
    if magnetic_return not in ("lobes", "shear"):
        raise ValueError("Choose magnetic_return='lobes' or 'shear'.")
    if magnetic_return == "shear" and radiation != "launch":
        raise ValueError("The shear return requires local launch matching.")
    top = shaped_upper_boundary(
        field, items, inner_radius, rim, rows=rows, shape_power=shape_power, elements=elements
    )
    arc = _launch_geometry(field, top) if magnetic_return == "lobes" else None
    if radiation == "launch":
        density = np.sum(top["field"] ** 2, axis=0) / (MU0 * alfven_speed**2)
        tube_form = None
    else:
        density = None
        end = lobe_directions(arc)
        tube_form = tube_shear_form(top["surface"], end, end, alfven_speed)
    load = gap_hemispheric_load(
        top, density, load_degree=load_degree, max_order=order, tube_form=tube_form
    )
    load["radiation"] = radiation
    close_cap_rim(top, load, items, order)
    Q = gap_circuit_basis(
        field, items, inner_radius, None, 0, upper=top, hemispheric=True, lobe_loss=load["D"]
    )
    magnetic = shaped_magnetic_work(top, basis)
    load["factor"] = cho_factor(load["K"])
    if magnetic_return == "shear":
        line, rim, moments = shear_return(top, load, basis, alfven_speed, order, load_degree)
    else:
        line = shaped_return_integrals(field, top, basis, arc=arc)
        rim = np.zeros((len(top["sheet_weight"]), line.shape[1]))
        moments = (top["jr"] * top["area"]) @ line
    return dict(
        upper=top,
        load=load,
        magnetic=magnetic,
        line=line,
        rim_line=rim,
        moments=moments,
        magnetic_return=magnetic_return,
        Q=Q,
    )


def _generator(boundary, reference):
    """Accept one generator trace at the rim up to the cap gauges."""
    values = np.asarray(reference)
    load = boundary["load"]
    if values.ndim not in (1, 2) or values.shape[0] != len(load["K"]):
        raise ValueError("Supply open-circuit voltage coefficients in load order.")
    check_rim_voltage(boundary["upper"]["neutral_edge_tests"], load["sheet_values"].T @ values)
    return values


def shaped_boundary_forcing(boundary, reference):
    """Pair a matched generator (twice the incoming voltage) with dI.

    The returned forcing is in the raw item order of the boundary.
    Apply Q.T or the transpose of the chosen neutral trial basis.
    """
    return -(boundary["load"]["J"].T @ _generator(boundary, reference))


def shaped_boundary_voltage(boundary, currents, trace_rate, *, reference=None):
    """Return voltage at sampled crossings and at the two rims (V).

    Currents are raw item amplitudes satisfying the cap constraints.
    The time derivative of c includes all imposed and induced flux.
    The generator uses load coefficients with a common rim trace.
    The inductive correction converts the load voltage w to Phi in
    the W gauge. It is not a second voltage drop in the circuit.
    """
    load = boundary["load"]
    currents = np.asarray(currents)
    trace_rate = np.asarray(trace_rate)
    if currents.ndim not in (1, 2) or trace_rate.shape != (
        boundary["line"].shape[1],
        *currents.shape[1:],
    ):
        raise ValueError("Supply one total flux rate per harmonic for each current vector.")
    v = cho_solve(load["factor"], load["J"] @ currents)
    if reference is not None:
        values = _generator(boundary, reference)
        if values.ndim == 1 and v.ndim == 2:
            values = values[:, None]
        v += values
    w = load["cap_values"].T @ v
    edge = load["sheet_values"].T @ v
    return dict(
        w=w,
        phi=w + boundary["line"] @ trace_rate,
        rim=edge + boundary["rim_line"] @ trace_rate,
        w_rim=edge,
        coefficients=v,
    )


def match_gap_field(boundary, particular, energy, moments):
    """Complete a solenoidal particular solution of Ampère's law.

    Supply b_p in Cartesian T per amplitude, (points,3,circuits) just
    inside this upper surface. Its curl must give the actual currents
    including all interior sheets, with the prescribed outward current
    on the surface. Energy is its full interior Gram matrix (including
    the Earth), moments the requested equivalent sheet moments in A,
    (circuits,harmonics). The added regular field extends through the
    inner sphere. Only its sum with b_p is the physical interior field.

    Return H, flux coefficients C (harmonics,circuits) in Wb, F for a
    prescribed incident flux in the same basis, and the coefficients
    of the additive scalar potential in Y (r/R0)^l / R0. The correction
    to the magnetic field is minus its gradient.
    """
    top, mag = boundary["upper"], boundary["magnetic"]
    basis = mag["basis"]
    n = np.asarray(basis.n, float)
    radius = top["surface"]["radius"]
    grid = top["grid"]
    r0 = top["radius"]
    normal = top["normal"]
    particular = np.asarray(particular, dtype=float)
    if particular.ndim != 3 or particular.shape[:2] != normal.shape:
        raise ValueError("Supply interior magnetic traces with axes (points,3,circuits).")
    size = particular.shape[2]
    moments = np.asarray(moments, dtype=float)
    if np.shape(energy) != (size, size) or moments.shape != (size, len(n)):
        raise ValueError("Match the energy and sheet moments to the interior circuits.")
    bn = np.einsum("pc,pcj->pj", normal, particular)
    flux = top["area"][:, None] * bn
    if np.any(abs(flux.sum(axis=0)) > 1e-6 * np.linalg.norm(particular, axis=1).T @ top["area"]):
        raise ValueError("The interior field has nonzero net magnetic flux.")
    # K_p = -n x b_p / mu0, with physical surface measure.
    K = np.cross(particular.transpose(2, 0, 1), normal) * (top["area"] / MU0)[None, :, None]
    angle = np.radians(grid.phi)
    east = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    south = np.cross(east, top["surface"]["position"] / radius[:, None])
    ktheta = np.einsum("jpc,pc->pj", K, south)
    kphi = np.einsum("jpc,pc->pj", K, east)
    f = np.zeros((len(n), bn.shape[1]))
    source = moments.T.copy()
    for rows, rotated in _rotated_harmonic_blocks(basis, grid):
        nodes = SphericalGrid(theta=grid.theta[rows], phi=grid.phi[rows])
        potential = np.asarray(basis.scalar_evaluation_array(nodes, persist=False))
        x = (radius[rows, None] / r0) ** n
        f += (x * potential).T @ flux[rows]
        # Subtract <W,K_p>. The helper uses rhat x grad Y = -T.
        scale = x * radius[rows, None]
        source += (rotated[0] / scale).T @ ktheta[rows] + (rotated[1] / scale).T @ kphi[rows]
    normal_potential = cho_solve(mag["interior_factor"], f)
    F = source - mag["regular_potential"].T @ f / (MU0 * r0)
    C = cho_solve(mag["factor"], F)
    d = normal_potential + mag["regular_potential"] @ C
    confined = energy - f.T @ normal_potential / (MU0 * r0)
    H = _symmetric(confined + C.T @ F)
    return dict(H=H, C=C, F=F.T, correction=d, confined=_symmetric(confined))
