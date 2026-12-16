"""Linkage evolution of the gap circuits.

The circuit amplitudes y obey one ordinary initial-value problem for
the flux linkage ``p = H y + F e`` (handoff, Section 1)::

    dp/dt = s - D y,

with the external radial-field coefficients ``e(t)`` on R_M and the
forcing ``s(t)`` as inputs: H and F from ``gap_inductance``, D and the
wind forcing from ``gap_ionosphere`` (the Alfven load adds to both
later), restricted to the current-free circuits ``Q``
(``gap_circuit_basis``): ``Q.T H Q``, ``Q.T F``, ``Q.T D Q``, ``Q.T s``.

* A jump of e leaves p continuous: ``H dy = -F de``, which freezes the
  radial field through R_I. The energy changes by
  ``-(y+ + y-).F de / 2``.
* An impulse of the forcing, such as an impulse of the incoming
  potential, changes p by its time integral.
* With ``U = y.H.y / 2``, ``dU/dt = y.s - y.D_P y - y.F de/dt``, where
  D_P is the symmetric part of D: the Hall part does no work.

Inputs are piecewise linear between knots; a repeated knot marks a jump.
Between knots the problem is integrated exactly with Kompe's exponential
propagator, in energy coordinates ``z = C^T y`` with ``H = C C^T``::

    dz/dt = -C^-1 D C^-T z + C^-1 (s - F de/dt),

so that neither H nor a stage matrix is inverted explicitly, and
``U = z.z / 2``. The linear forcing and its rate are carried as extra
states (as in ``induction.prepare_gap_evolution``), so one prepared
propagator serves every interval.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import as_linear_map, prepare_linear_evolution
from scipy.linalg import block_diag, cholesky, solve_triangular

from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_footprint_grids,
    net_radial_current,
)


def gap_circuit_basis(
    main_field,
    items,
    inner_radius,
    outer_radius,
    equivalent_count,
    *,
    point_count=2000,
    upper=None,
):
    """Return the independent circuits Q (circuits, independent).

    The current-free combinations of the field-aligned ``items`` (zero
    net radial current through R_I) and every equivalent current, in
    the row order of ``gap_inductance``. The columns represent closed
    tubes, zero-net-current combinations of cap and rim currents,
    then equivalent currents. With a supplied upper rule impose
    the same constraint at R_M, including both rim currents.
    """
    if upper is None:
        grids = gap_footprint_grids(
            main_field, inner_radius, outer_radius, point_count, items=items
        )
        net = net_radial_current(items, main_field, grids, inner_radius, outer_radius)
    else:
        net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    # Each closed tube already carries zero net current. Mixing it
    # into the cap constraint hides its small magnetic energy when
    # the gap is thin. Keep closed, crossing and sheet modes separate.
    closed = np.array([item[0] == "closed" for item in items], dtype=bool)
    crossing = current_free_basis(net[~closed])
    count = int(closed.sum())
    free = np.zeros((len(items), count + crossing.shape[1]))
    free[closed, :count] = np.eye(count)
    free[~closed, count:] = crossing
    return block_diag(free, np.eye(equivalent_count))


def gap_energy_factor(H):
    """Return the lower-triangular C with ``H = C C^T``.

    The Cholesky factor of the Jacobi-scaled H, scaled back.
    """
    H = np.asarray(H, dtype=float)
    scale = np.sqrt(np.diag(H))
    return scale[:, None] * cholesky(H / np.outer(scale, scale), lower=True)


def gap_impulse_response(inductance, basis, inner, outer, Q, external, forcing):
    """Solve H dy = s - F de with the equivalent sheet eliminated.

    Supply gap_inductance with equivalent_degree=0 and the matching
    current-free FAC basis Q. Each column of external is a jump of
    the external radial field at R_M (T). The corresponding column
    of forcing is an impulse of the FAC forcing in raw item order.
    No impulse acts on the equivalent currents. Include one equivalent
    current per harmonic of basis, so the total radial field at R_I
    is frozen mode by mode.

    Return the raw FAC and equivalent amplitudes and the induced
    poloidal scalar at R_M (T m). This also applies to instantaneous
    rates with de/dt and s on the right. It does not eliminate the
    equivalent currents from resistive evolution.
    """
    if inductance["equivalent_index"].size:
        raise ValueError("Supply a FAC-only inductance with equivalent_degree=0.")
    n = np.asarray(basis.n, dtype=float)
    external, forcing = np.asarray(external), np.asarray(forcing)
    if (
        external.ndim != 2
        or external.shape[0] != n.size
        or forcing.shape != (Q.shape[0], external.shape[1])
    ):
        raise ValueError("Supply one column per drive in external and forcing.")
    # Each equivalent sheet has P_I = a k and P_M = a k (R_I/R_M)^(n+1).
    # Its mutual inductance with the FAC items is the work on R_I.
    ratio = inner / outer
    a = MU0 * inner / (2.0 * n + 1.0)
    mutual = inductance["P_inner"] * (inner**2 * n * (n + 1) * inductance["norms"])
    incident = (inner * ratio ** (n - 1) / (n * (n + 1)))[:, None] * external
    # Substitute a k = -(P_I^FAC + P_I^incident) into the FAC rows.
    feedback = mutual / a
    H = inductance["H"] - feedback @ inductance["P_inner"].T
    rhs = forcing - inductance["F"] @ external + feedback @ incident
    C = gap_energy_factor(Q.T @ H @ Q)
    z = solve_triangular(C, Q.T @ rhs, lower=True)
    fac = Q @ solve_triangular(C.T, z)
    sheet = -incident - inductance["P_inner"].T @ fac
    induced = inductance["P_outer"].T @ fac + (ratio ** (n + 1))[:, None] * sheet
    return fac, sheet / a[:, None], induced


def gap_linkage_evolution(
    H, F, D, knots, external, forcing, output_times, *, initial_amplitudes, impulses=()
):
    """Integrate ``d/dt (H y + F e) = s - D y`` for linear inputs.

    Parameters
    ----------
    H, F, D : array_like
        Inductance (n, n), external linkage (n, k) and load (n, n) of
        the current-free circuits.
    knots : array_like
        Nondecreasing input times in s. A time given twice is a jump of
        the inputs there; between knots the inputs are linear.
    external, forcing : array_like
        Samples of e (k, knots) in tesla and of s (n, knots) in watt
        per unit amplitude.
    output_times : array_like
        Increasing times within the range of the knots.
    initial_amplitudes : array_like
        Amplitudes y at the first knot, before any jump there.
    impulses : sequence of (float, array_like)
        Linkage impulses (time, Delta p) at knot times, applied after
        the input jumps at that time.

    Returns
    -------
    dict
        ``amplitudes`` y and ``linkage`` p, both (n, outputs), and the
        magnetic ``energy`` U (outputs) in J and incident ``external``
        field (k, outputs) in T. Outputs at a knot follow its jumps
        and impulses.
    """
    H, F, D = (np.asarray(a, dtype=float) for a in (H, F, D))
    knots, output_times = np.asarray(knots, float), np.asarray(output_times, float)
    external, forcing = np.asarray(external, float), np.asarray(forcing, float)
    if np.any(np.diff(knots) < 0) or np.any(np.diff(output_times) <= 0):
        raise ValueError("Knots must be nondecreasing and output times increasing.")
    if output_times[0] < knots[0] or output_times[-1] > knots[-1]:
        raise ValueError("Output times must lie within the knots.")
    count = H.shape[0]
    C = gap_energy_factor(H)

    def lower(values):
        return solve_triangular(C, values, lower=True)

    A = -lower(lower(D).T).T
    zero, identity = np.zeros((count, count)), np.eye(count)
    # State (z, u, v): dz/dt = A z + u, du/dt = v, dv/dt = 0.
    generator = np.block([[A, identity, zero], [zero, zero, identity], [zero, zero, zero]])
    advance = prepare_linear_evolution(
        as_linear_map(generator), np.zeros(3 * count), method="exponential"
    )
    times, first, counts = np.unique(knots, return_index=True, return_counts=True)
    last = first + counts - 1
    outputs = np.searchsorted(output_times, times)
    linkage_impulses = {}
    for time, value in impulses:
        k = np.searchsorted(times, time)
        if k == len(times) or times[k] != time:
            raise ValueError("Impulses must be at knot times.")
        linkage_impulses[k] = linkage_impulses.get(k, 0.0) + np.asarray(value, float)

    Z = np.empty((count, output_times.size))
    incident = np.empty((external.shape[0], output_times.size))
    z = C.T @ np.asarray(initial_amplitudes, float)
    for k, start in enumerate(times):
        # At a jump, C Δz = Δp - F Δe. Report the state after it.
        left = last[k]
        if left != first[k]:
            z -= lower(F @ (external[:, left] - external[:, first[k]]))
        if k in linkage_impulses:
            z += lower(linkage_impulses[k])
        if start == output_times[-1]:
            Z[:, -1], incident[:, -1] = z, external[:, left]
            break

        # Propagate from the right limit to the next left limit.
        # Every requested sample in [start, end) belongs to this step.
        right = first[k + 1]
        step = times[k + 1] - start
        rate = (external[:, right] - external[:, left]) / step
        u = lower(forcing[:, left] - F @ rate)
        v = lower((forcing[:, right] - forcing[:, left]) / step)
        block = slice(outputs[k], outputs[k + 1])
        offsets = output_times[block] - start
        incident[:, block] = external[:, left, None] + rate[:, None] * offsets
        finished = block.stop == output_times.size
        samples = offsets if finished else np.append(offsets, step)
        initial = np.concatenate((z, u, v))
        values = np.concatenate([a[:count] for a in advance(initial, samples)], axis=1)
        Z[:, block] = values[:, : offsets.size]
        if finished:
            break
        z = values[:, -1]
    return {
        "amplitudes": solve_triangular(C, Z, lower=True, trans="T"),
        "external": incident,
        "linkage": C @ Z + F @ incident,
        "energy": 0.5 * np.sum(Z**2, axis=0),
    }
