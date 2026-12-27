"""Couple two shear legs and a pressure response to PynaMIT.

The pressure model describes an equilibrated pair of labels.
Use its voltage at the midpoint of each path to avoid immediate
coupling across a long line. This places one compact load at
the center, an approximation for finite transit. The weak work
map transfers pressure current back to the gap through both legs.
All amplitudes use SI and exp(s t), Re(s)>0 for finite histories.
"""

import numpy as np
from scipy.constants import c, mu_0

from experiments.gap_native.mage_lateral import acoustic_impedance
from experiments.gap_native.mage_return import profile, scattering, sections
from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_band import band_voltage_functions
from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length
from pynamit.simulation.inductive_gap import (
    assemble_gap,
    gap_interface_forcing,
    gap_interface_state,
)

LATITUDE = np.arange(25.0, 58.0, 2.5)


def wind_gap(re_m, degree=14, order=1):
    """Even zonal wind amplitude, exciting a common voltage at m=1."""
    rc = 1.5 * re_m
    lower, upper = np.radians([LATITUDE[0] - 1.25, LATITUDE[-1] + 1.25])
    inputs = InputPreparation(
        Nmax=8, Mmax=order, Ncs=9, RI=re_m + 110e3, RM=rc / np.cos(upper) ** 2, main_field_B0=3e-5
    )
    g = inputs.model_grid
    one = np.ones(g.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=g)
    east = 100 * np.sin(np.radians(g.theta)) ** 2 * np.cos(order * np.radians(g.phi))
    inputs.set_neutral_wind(0 * one, east, grid=g)
    return assemble_gap(
        inputs,
        [0, 1],
        coupling_radius=rc,
        coupling_interval=dipole_arc_length(rc, np.sin(lower)) / 1e6,
        arc_speed=1e6,
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=4,
        load_degree=degree,
        max_order=order,
        load_order=order,
        current_basis="flux",
    )


def legs(system, paths, tubes, count=16, *, split=0.5, speed="boris", quadrature=4):
    """Map the two covariant electric components into four lines.

    Use orthogonal transverse directions with the measured width
    and area. Neglect cross metric terms. The same northern labels
    describe both crossings. End and junction voltage coordinates
    can differ in their physical characteristic admittance.
    """
    idx = tubes["index"]
    p = np.radians(paths["lat_deg"][idx])
    phi = np.radians(paths["lon_deg"][idx])
    # Hold the measured profile in each cell. Integrate the
    # smooth voltage gradients separately to resolve high modes.
    node, weight = np.polynomial.legendre.leggauss(quadrature)
    weight *= np.radians(1.25) * np.radians(30)
    p = (p[:, None] + np.radians(1.25) * node).ravel()
    phi = np.repeat(phi, quadrature)
    port = system["interface"]
    order = system["attrs"]["load_order"]
    _, gradient, labels = band_voltage_functions(
        np.sin(p),
        np.ones_like(p),
        phi,
        port["tau_o"],
        order,
        system["attrs"]["load_degree"],
        tau_tie=port["tau_tie"],
    )
    if labels != port["labels"][: len(labels)]:
        raise ValueError("The port labels differ from the dipole quadrature.")
    north = np.array([j for j, (_, _, name) in enumerate(labels) if name.startswith("north")])
    south = np.array(
        [
            labels.index((m, phase, name.replace("north", "south")))
            for m, phase, name in (labels[j] for j in north)
        ]
    )
    # Potential derivatives d/dp, d/dphi. Both electric components
    # carry a minus sign at all three vertices, canceling in work.
    Gp = -gradient[0, north].T
    Gphi = gradient[1, north].T * np.cos(p[:, None])
    tau, Yp = profile(paths, idx, speed)
    # Orthogonal metric factors are reciprocal. sqrt(Yp Yphi)
    # equals the characteristic conductance of a plane wave.
    vlimit = paths["ca_m_s"][idx, None]
    if speed == "physical":
        vlimit = c
    Yphi = (np.hypot(1 / paths["va_m_s"][idx], 1 / vlimit) / mu_0) ** 2 / Yp
    j = round((tau.shape[1] - 1) * split)
    if not 0 < j < tau.shape[1] - 1:
        raise ValueError("Place the junction strictly inside the arc.")
    Gp = Gp.reshape(len(idx), quadrature, -1)
    Gphi = Gphi.reshape(len(idx), quadrature, -1)
    branches = []
    for nodes, ix in [(slice(0, j + 1), north), (slice(None, j - 1, -1), south)]:
        t = abs(tau[:, nodes] - tau[:, nodes][:, :1])
        for Y, G in [(Yp, Gp), (Yphi, Gphi)]:
            adm = Y[:, nodes]
            dt, inner = sections(t, adm, count)
            ends = adm[:, [0, -1]]
            A = np.sqrt(ends)[:, :, None, None] * np.sqrt(weight)[None, None, :, None] * G[:, None]
            branches.append((ix, dt, inner, ends, A))
    # Include the instantaneous OCB edge transfer. The outgoing
    # potential depends on incoming voltage even at fixed gap state.
    n = len(labels)
    bulk, edge = 2 * port["values"][:n].T, 2 * port["edge_values"][:n].T
    drive = gap_interface_forcing(system, bulk, edge)
    zero = np.zeros((len(system["H"]), n))
    edge_drop = gap_interface_state(system, zero, potential=bulk, edge_potential=edge)[
        "coefficients"
    ]
    gap_drop = gap_interface_state(system, np.eye(len(system["H"])))["coefficients"]
    return dict(
        drive=drive,
        edge_drop=edge_drop,
        gap_drop=gap_drop,
        branches=branches,
        north=north,
        south=south,
        azimuth_gradient=Gphi,
        pressure_gradient=Gphi * np.sqrt(weight / tubes["flux"][:, None])[:, :, None],
        K=port["K"][: len(labels), : len(labels)],
    )


def shear_admittance(line, s):
    """Joint terminal and center admittance in modal volts."""
    n = len(line["north"])
    center = np.arange(2 * n, 3 * n)
    Y = np.zeros((3 * n, 3 * n), complex)
    for indices, dt, inner, ends, A in line["branches"]:
        S = scattering(dt, inner, ends, -1j * s)
        # Currents into a line are (1-S)(1+S)^(-1) times its
        # normalized voltage. Apply the dual map on the left.
        # Keep the two trial voltages independent until the
        # cross terms have been assembled. A common trial voltage
        # alone would erase the antisymmetric current channel.
        local = 2 * np.linalg.inv(np.eye(2) + S) - np.eye(2)
        for a, i in enumerate((indices, center)):
            for b, j in enumerate((indices, center)):
                current = local[:, a, b, None, None] * A[:, b]
                Y[np.ix_(i, j)] += A[:, a].reshape(-1, n).T @ current.reshape(-1, n)
    return Y


def pressure_admittance(tubes, gradient, s, *, sound=None, balanced=False):
    """Compute the entropy and parallel gas response.

    sound=None uses only the equilibrated spring. For sound=N keep
    N acoustic modes on each arc. The balanced spring is a separate
    static sensitivity and omits a dynamic magnetic compression law.
    """
    if np.real(s) < 0 or s == 0:
        raise ValueError("Use nonzero Laplace frequency with Re(s)>=0.")
    if balanced and sound is not None:
        raise ValueError("The finite-beta control uses equilibrated pressure.")
    Z = tubes["balanced" if balanced else "stiffness"] / s
    if sound is not None:
        Z = Z + acoustic_impedance(s, tubes["omega2"], tubes["mass"], tubes["edge_mass"], sound)
    n = gradient.shape[-1]
    return gradient.reshape(-1, n).T @ (Z[:, None, None] * gradient).reshape(-1, n)


def close_junction(shear, pressure, K):
    """Eliminate the central voltage, then convert to gap waves."""
    n = len(K)
    voltage = -np.linalg.solve(shear[n:, n:] + pressure, shear[n:, :n])
    Y = shear[:n, :n] + shear[:n, n:] @ voltage
    R = 2 * np.linalg.solve(K + Y, K) - np.eye(n)
    return R, voltage


def response(system, line, shear, pressure, s):
    """Solve the gap and check the work at all three vertices."""
    K = line["K"]
    R, middle = close_junction(shear, pressure, K)
    n = len(K)
    H, D = system["H"], system["D"]
    wind = system["forcing"][:, 0]
    # b = a + drop, a = R b. Scale currents and voltages by
    # diagonal power norms before solving the mixed system.
    M = np.block(
        [
            [D + s * H, -line["drive"]],
            [
                -K @ R @ line["gap_drop"][:n],
                K @ (np.eye(n) - R @ (np.eye(n) + line["edge_drop"][:n])),
            ],
        ]
    )
    scale = np.sqrt(np.r_[np.diag(D), np.diag(K)])
    solution = (
        np.linalg.solve(M / np.outer(scale, scale), np.r_[wind, np.zeros(n)] / scale) / scale
    )
    y, a = solution[:-n], solution[-n:]
    drop = line["gap_drop"] @ y + line["edge_drop"] @ a
    current = K @ drop[:n]
    voltage = 2 * a + drop[:n]
    bottom = system["currents"]
    sheet = bottom["current"].transpose(0, 2, 1) @ (system["Q"] @ y)
    E = np.einsum("ijp,jp->ip", system["resistance"], sheet)
    joule = np.vdot(sheet, E * bottom["area"]).real
    input_power = np.vdot(y, wind).real
    escape = np.vdot(drop[n:], system["interface"]["K"][n:, n:] @ drop[n:]).real
    stored = s.real * np.vdot(y, H @ y).real
    balance = (
        abs(input_power - joule - escape - stored - np.vdot(voltage, current).real) / input_power
    )
    center = middle @ voltage
    q = pressure @ center
    full = np.r_[voltage, center]
    port_current = shear @ full
    scale = np.linalg.norm(current)
    residual = np.linalg.norm(port_current - np.r_[current, -q]) / scale
    work = np.vdot(full, port_current).real + np.vdot(center, q).real
    error = abs(work - np.vdot(voltage, current).real) / input_power
    if balance > 1e-8 or error > 1e-8 or residual > 1e-7:
        raise ArithmeticError("The gap and exterior disagree on current or work.")
    return dict(
        current=current,
        voltage=voltage,
        q=q,
        center=center,
        pair=current[line["north"]] + current[line["south"]],
        joule=joule,
        wind=input_power,
        y=y,
        incoming=a,
        pressure_work=np.vdot(center, q).real,
        defect=max(error, balance),
        residual=residual,
    )
