"""Reduced cold induction on fixed field lines.

This is a choice of subspace and observables for global_induction.
The exterior is supplied explicitly. Use matched_study.delays only
for the synthetic return experiment. Inputs and outputs are SI.
"""

import numpy as np
from kompe.constants import MU0

from experiments.gap_native.angular_maps import map_values
from experiments.gap_native.continuity_maps import edge_apices
from experiments.gap_native.continuity_return import SEP
from experiments.gap_native.global_fields import RE, RI, interior_coefficients
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.matched_study import FILL, TOP
from experiments.gap_native.weak_study import COARSE


def discretization(degree=6, max_order=4, rows=18, cells=24, shells=2, quadrature=3):
    """Use common geometry for the model and refinement tests."""
    return dict(
        degree=degree,
        max_order=max_order,
        rows=rows,
        cells=cells,
        radial=6,
        radial_shells=shells,
        radial_quadrature=quadrature,
        vacuum_degree=48,
        travel_time=True,
        regular_current=True,
        sheet_panels=COARSE,
        flux_modes=(3, 2),
        fast_modes=(7, 4),
        arc_top=TOP,
        plasmapause=FILL,
        separatrix=SEP,
    )


def assemble_reduced(chart, *, profiles=2, snapshot=None, wind=0.0, incoming=None, cut=None):
    """Assemble once for a fixed chart, wind and series generator.

    Use a 24-longitude chart for the 37 by 24 FAC map. Wind is the
    amplitude in m/s of the eastward order-one wind. The optional
    incoming(side, q, phi) supplies the cap voltage pair in V.
    Profiles count voltage functions per transverse component.
    Zero gives a stiff interior, independent of the density input.
    Without a snapshot, finite profiles use the analytic density.
    """
    if len(chart["phi"]) < 24:
        raise ValueError("Use at least 24 longitudes for the compact model.")
    return assemble(
        chart,
        **discretization(),
        order=profiles,
        speed=wind,
        incoming=incoming,
        cut=cut,
        snapshot=snapshot,
        sample_apex=edge_apices(37),
    )


def broad_fields(model, state, diagnostic):
    """Return linear ground modes in T and sheet samples in A/m.

    The Euclidean norm of each vector is a global RMS. The ground
    modes include all three components through degree four without
    Earth induction. The sheet samples retain direction and carry
    square-root surface weights. Invert in time before taking norms.
    """
    space = model["space"]
    n = np.asarray(space.get("interior_basis", space["basis"]).n)
    keep = n <= 4
    n = n[keep]
    # Schmidt harmonics: integrating radial and tangential squares
    # gives (n² + n(n+1)) / (2n+1) = n per coefficient.
    scale = MU0 / RI * (RE / RI) ** (n - 1) * np.sqrt(n)
    ground = scale * interior_coefficients(space, state["z"])[keep]
    area = np.concatenate([leg["w"] * leg["foot"]["area"] for leg in model["legs"]])
    sheet = np.sqrt(area / area.sum())[:, None] * np.vstack(diagnostic["sheet"])
    return ground, sheet


def response(model, s, return_time):
    """Solve at one Laplace point with the residual exterior delay.

    Return field-normal FAC averages in A/m², area in m², weighted
    linear fields, the Joule form in W and relative work imbalance.
    Use the global solve directly for individual current traces.
    """
    state = solve(model, s, return_time=return_time)
    diagnostic = diagnose(model, state, s)
    ground, sheet = broad_fields(model, state, diagnostic)
    values = map_values(model, state, s, sample_rim=False)
    return dict(
        ground=ground,
        sheet=sheet,
        fac=values["fac"] * 1e-9,
        area=values["area"],
        joule=diagnostic["joule"],
        work=diagnostic["error"],
    )
