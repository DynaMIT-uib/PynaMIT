"""Alfvén work at a spherical cut in a traced tube chart.

The voltage basis uses a reference latitude with fixed endpoints
at each physical break. Its two gradient components transform by
the dual of the actual traced surface map. The prescribed current
is a measure per unit tube label and apex longitude. Dividing by
the physical surface area gives outward FAC density at the cut.
"""

import numpy as np
from kompe import SphericalGrid
from scipy.linalg import cho_solve

from pynamit.simulation.electrodynamics.gap_band import crossing_constraints, crossing_load
from pynamit.simulation.electrodynamics.gap_crossing_chart import crossing_edge, crossing_patch
from pynamit.simulation.electrodynamics.gap_crossing_currents import (
    crossing_density,
    crossing_label,
)
from pynamit.simulation.electrodynamics.gap_inductance import _unit_gauss


def traced_crossing_load(chart, items, speed, order, degree, rows):
    """Construct the wave ports and their work on a spherical cut.

    Return the crossing quadrature and voltage load. The coordinate
    tau is the sine of absolute reference latitude. physical_tau
    is sqrt(1 - r_c/L) at actual apex radius L, which can depend
    on longitude along a single edge. The two legs of each closed
    tube share the same apex labels. All areas are in m².
    """
    ri, r0, phi = chart["ri"], chart["r0"], chart["phi"]
    tie, ocb = chart["tau_tie"], chart["tau_o"]
    field = chart["field"]
    rc = ri * r0
    lon = np.radians(phi)
    dphi = 2 * np.pi / len(phi)
    nodes, weights = _unit_gauss(rows)
    regions = ("band", "cap") if tie < ocb else ("cap",)
    keys = (
        "theta",
        "phi",
        "area",
        "jr",
        "tau",
        "branch",
        "longitude",
        "physical_tau",
        "gradient_map",
    )
    parts = {key: [] for key in keys}
    # Order the crossings south pole to north pole, retaining
    # separate traces on the two sides of each OCB.
    for side in (-1, 1):
        for region in regions[::side]:
            q, w = nodes[::side], weights[::side]
            if region == "band" and tie:
                # Resolve the d tau / tau load near the inner edge.
                q, w = q**2, 2 * q * w
            tau, derivative = crossing_label(chart, region, q)
            dtau = derivative / (2 * tau)
            p = crossing_patch(chart, r0, side, region, q, w)
            area = ri**2 * p["area"]
            current = crossing_density(items, phi, side, region, q)
            current *= -side * dphi * w[:, None, None]
            parts["jr"].append(current.reshape(-1, len(items)).T / area)
            parts["area"].append(area)
            parts["theta"].append(p["grid"].theta)
            parts["phi"].append(p["grid"].phi)
            parts["branch"].append(np.full(len(area), float(side)))
            parts["longitude"].append(np.tile(lon, rows))
            parts["physical_tau"].append(p["physical_tau"])
            parts["tau"].append(np.repeat(tau, len(phi)))
            # Label derivatives are -side*c*d_tau and d_phi/c.
            # The dual vectors include the tilt of each contour.
            c = np.sqrt(1 - tau**2)
            south = -side * p["gq"][1:] * np.repeat(dtau / c, len(phi))
            east = p["gp"][1:] * np.repeat(c, len(phi))
            parts["gradient_map"].append(r0 * np.stack((south, east), axis=1))
    top = {name: np.concatenate(v, axis=-1) for name, v in parts.items()}
    grid = SphericalGrid(theta=top.pop("theta"), phi=top.pop("phi"))
    top.update(
        radius=rc,
        grid=grid,
        field=np.array(field.field_components(rc, grid.theta, grid.phi)),
        tau_tie=tie,
        tau_o=ocb,
        band=top["tau"] < ocb,
        edge_longitude=np.tile(lon, 2),
        edge_branch=np.repeat([-1.0, 1.0], len(phi)),
        edge_weight=np.full(2 * len(phi), dphi),
    )
    edges = ("tie", "ocb", "ocb") if tie < ocb else ("ocb",)
    grids = [crossing_edge(chart, side, edge) for edge in edges for side in (-1, 1)]
    sheet = SphericalGrid(
        theta=np.concatenate([g.theta for g in grids]), phi=np.concatenate([g.phi for g in grids])
    )
    physical = {"tie": chart["physical_tie"], "ocb": chart["physical_o"]}
    top["edge_physical_tau"] = np.concatenate([np.tile(physical[edge], 2) for edge in edges])
    load = crossing_load(field, items, top, speed, order, degree, sheet_grid=sheet)
    crossing_constraints(top, load, items, order)

    # A traced load mixes Fourier orders. Eliminate transfers
    # beyond the FAC order before the circuit solve eliminates
    # the retained pairs. Correct both charge readout and work.
    n = top["edge_variations"].shape[1]
    tests = top["neutral_edge_tests"][n:]
    if len(tests):
        U = load["sheet_values"] @ tests.T
        response = top["edge_response"][:, n:]
        transfer = np.linalg.solve(U.T @ response, -response.T @ load["J"])
        top["edge_current"] += transfer.T @ (tests / top["sheet_weight"])
        load["J"] += U @ transfer
        loss = load["J"].T @ cho_solve(load["factor"], load["J"])
        load["D"] = 0.5 * (loss + loss.T)
    return top, load
