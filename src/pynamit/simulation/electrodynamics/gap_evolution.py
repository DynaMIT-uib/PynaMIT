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
``U = z.z / 2``. Each interval has a constant or affine drive.
A ramp needs just one additional scalar for elapsed time.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import as_linear_map, prepare_linear_evolution
from scipy.linalg import block_diag, cholesky, eig, solve_triangular

from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_footprint_grids,
    net_radial_current,
)


def lobe_rim_variations(items, upper):
    """Neutral north minus south minus passing currents at the rim.

    Use the measured flux per apex longitude for both sides. In a
    traced field a nonconstant Fourier phase can have a nonzero
    integrated current. Remove it with the constant phase.
    """
    kind = np.array([item[0] for item in items])
    north = kind == "sheet_north"
    south = kind == "sheet_south"
    passing = kind == "sheet_closed"
    total = upper["edge_current"][north] @ upper["sheet_weight"]
    neutral = np.vstack((-total[1:] / total[0], np.eye(len(total) - 1)))
    Z = np.zeros((len(items), len(total) - 1))
    Z[north], Z[south], Z[passing] = neutral, -neutral, -neutral
    return Z


def gap_circuit_basis(
    main_field,
    items,
    inner_radius,
    outer_radius,
    equivalent_count,
    *,
    point_count=2000,
    upper=None,
    hemispheric=False,
    lobe_loss=None,
):
    """Return the independent circuits Q (circuits, independent).

    The current-free combinations of the field-aligned ``items`` (zero
    net radial current through R_I) and every equivalent current, in
    the row order of ``gap_inductance``. The columns represent closed
    tubes, zero-net-current combinations of cap and rim currents,
    then equivalent currents. With a supplied upper rule impose
    the same constraint at R_M, including both rim currents.

    With ``hemispheric=True`` (requires ``upper``) impose zero net
    current through R_M separately on the northern and the southern
    crossings, each with its edge line current: each cap's open lines
    close through their own load, so no circuit can pass current from
    one cap to the other outside the gap. It can still do so through
    closed lines inside the gap.

    For separate lobes pass the cap work matrix as lobe_loss.
    The two radial limits carry no magnetic difference. The
    algebraic load equation fixes the neutral rim variations.
    """
    if lobe_loss is not None and not hemispheric:
        raise ValueError("Separate lobes require independent cap loads.")
    split = upper is not None and "edge_variations" in upper
    if split:
        if lobe_loss is None:
            raise ValueError("Provide the wave load to resolve coincident OCB currents.")
        net = upper["net"]
    elif upper is None:
        if hemispheric:
            raise ValueError("Per-cap neutrality needs the upper crossing rule.")
        grids = gap_footprint_grids(
            main_field, inner_radius, outer_radius, point_count, items=items
        )
        net = net_radial_current(items, main_field, grids, inner_radius, outer_radius)
    elif hemispheric:
        if np.any(np.isnan(upper["sheet_branch"])):
            raise ValueError("Per-cap neutrality needs the leg of every line-current point.")
        # Cap crossings and the edge line current of each cap.
        net = np.stack(
            [
                upper["jr"][:, upper["branch"] == side] @ upper["area"][upper["branch"] == side]
                + upper["edge_current"][:, upper["sheet_branch"] == side]
                @ upper["sheet_weight"][upper["sheet_branch"] == side]
                for side in (1.0, -1.0)
            ]
        )
    else:
        net = upper["jr"] @ upper["area"] + upper["sheet_current"] @ upper["sheet_weight"]
    # Each closed tube already carries zero net current. Mixing it
    # into the cap constraint hides its small magnetic energy when
    # the gap is thin. Keep closed, crossing and sheet modes separate.
    closed = np.array([item[0] in ("closed", "tied", "sheet_tied") for item in items], dtype=bool)
    active = ~closed
    if split:
        # Additional connector phases above the FAC truncation
        # are pure ribbons. Their edge pair has no free long legs.
        order = max(m for kind, _, m, _ in items if kind == "closed")
        active &= np.array([m <= order for _, _, m, _ in items])
        # Only the sum enters the gap. Keep each m=0 edge for
        # neutrality and solve the nonconstant difference below.
        active &= np.array(
            [not kind.startswith("sheet_band_") or m == 0 for kind, _, m, _ in items]
        )
    elif lobe_loss is not None:
        # Omit the passing phases temporarily. The constant is not
        # a free return variation because each cap must be neutral.
        active &= np.array([kind != "sheet_closed" or m == 0 for kind, _, m, _ in items])
    crossing = current_free_basis(net[..., active])
    count = int(closed.sum())
    free = np.zeros((len(items), count + crossing.shape[1]))
    free[closed, :count] = np.eye(count)
    free[active, count:] = crossing
    if split and upper["tau_tie"] > 0:
        # Use short loops as independent circuits, so their small
        # energy is not a difference of long-leg inductances. Their
        # passing current is cancelled on both legs below the cut.
        kinds = np.array([item[0] for item in items])
        phase = np.array([item[2] > 0 for item in items])
        passing = (kinds == "sheet_tied") & phase
        edge = "sheet_fold_" if upper["tau_tie"] < upper["tau_o"] else "sheet_"
        free[(kinds == edge + "north") & phase] -= free[passing]
        free[(kinds == edge + "south") & phase] += free[passing]
    if lobe_loss is not None:
        directions = upper["edge_variations"] if split else lobe_rim_variations(items, upper)
        if directions.shape[1]:
            work = directions.T @ lobe_loss
            # Z has no field inside the gap, lower current, or
            # incident linkage. Z^T D_A (W+Z c)=0 fixes its current.
            free -= directions @ np.linalg.solve(work @ directions, work @ free)
    return block_diag(free, np.eye(equivalent_count))


def separate_rim_slopes(Q, H, items, equivalent_count):
    """Separate cap slopes in magnetic energy coordinates.

    Q already imposes charge and rim voltage constraints. Work in the
    field-aligned block, keeping the final equivalent sheets unchanged.
    On that block S spans the zero-slope space. Subtract the magnetic
    projection onto S from its complement, then normalize only that
    small block. The same Q maps states out and pulls all work back.
    """
    slope = [
        i
        for i, (region, p, _, _) in enumerate(items)
        if region in ("north", "south") and isinstance(p, int)
    ]
    count = Q.shape[1] - equivalent_count
    fac = Q[: len(items), :count]
    energy = fac.T @ H[: len(items), : len(items)] @ fac
    if not np.all(np.diag(energy) > 0):
        raise ValueError("Nonpositive circuit energy. Refine the radial and angular rules.")
    scale = np.sqrt(np.diag(energy))
    energy /= np.outer(scale, scale)
    rows = fac[slope] / scale
    rows /= np.linalg.norm(rows, axis=1)[:, None]
    U, R = np.linalg.qr(rows.T, mode="complete")
    k = len(slope)
    if np.linalg.matrix_rank(R[:k]) != k:
        raise ValueError("The independent circuits do not resolve all rim slopes.")
    W, S = U[:, :k], U[:, k:]
    cross = S.T @ energy
    E = W - S @ np.linalg.solve(cross @ S, cross @ W)
    L = cholesky(E.T @ energy @ E, lower=True)
    T = np.column_stack((S, solve_triangular(L, E.T, lower=True).T))
    return block_diag((fac / scale) @ T, np.eye(equivalent_count))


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


def _relaxation_modes(A, scale):
    """Separate fast ribbon decay from the main gap response.

    In energy coordinates R = -A is the power matrix. Balance the
    energy and dissipated work over an intermediate time scale.
    In the resulting coordinates H v = tau D v. Solving for times
    instead of rates keeps the slow modes accurate even as a
    ribbon's inductance tends to zero. The Hall term is retained.
    """
    identity = np.eye(len(A))
    L = cholesky(identity - scale * (A + A.T) / 2, lower=True)
    B = solve_triangular(L, identity, lower=True)
    H = B @ B.T
    D = -B @ A @ B.T
    tau, V = eig(H, scale * D)
    tau *= scale
    if not np.all(np.isfinite(tau) & (tau.real > 0)):
        raise ValueError("Unresolved relaxation times. Check the arc width and quadrature.")
    if np.linalg.cond(V) > 1 / np.sqrt(np.finfo(float).eps):
        raise ValueError("The gap relaxation modes are too ill-conditioned for modal evolution.")
    # z = B.T V b, tau b' + b = (D V)^-1 B u.
    return tau[:, None], B.T @ V, np.linalg.solve(V, L.T), np.linalg.solve(D @ V, B)


def gap_linkage_evolution(
    H,
    F,
    D,
    knots,
    external,
    forcing,
    output_times,
    *,
    initial_amplitudes,
    impulses=(),
    return_rates=False,
    resolve_fast_modes=False,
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
        Samples of e (k, knots) in the units of F (T on a sphere, Wb
        in the shaped trace basis) and of s (n, knots) in watt
        per unit amplitude.
    output_times : array_like
        Increasing times within the range of the knots.
    initial_amplitudes : array_like
        Amplitudes y at the first knot, before any jump there.
    impulses : sequence of (float, array_like)
        Linkage impulses (time, Delta p) at knot times, applied after
        the input jumps at that time.
    return_rates : bool
        Also return amplitude_rate and external_rate on the smooth
        pieces. Use post-jump states and right slopes. At the last
        knot keep the preceding slope (zero for a single knot).
        These rates exclude any distributional jump terms.
    resolve_fast_modes : bool
        For a short-arc connector, separate relaxation times when
        the fastest rate times the span exceeds 1/sqrt(eps). At
        that point repeated squaring can lose half the precision.

    Returns
    -------
    dict
        ``amplitudes`` y and ``linkage`` p, both (n, outputs), and the
        magnetic ``energy`` U (outputs) in J and incident ``external``
        data (k, outputs) in the same units as external. Knot outputs
        follow jumps and impulses.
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
    span = output_times[-1] - knots[0]
    modal = False
    if resolve_fast_modes and span > 0:
        fastest = np.linalg.norm(A, ord=np.inf)
        modal = fastest * span > 1 / np.sqrt(np.finfo(float).eps)
        if modal:
            tau, modes, project, response = _relaxation_modes(A, np.sqrt(span / fastest))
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
    if modal and return_rates:
        dZ = np.empty_like(Z)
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
            if modal and return_rates:
                # Use the right slope at an interior output knot.
                if k + 1 < len(times):
                    right = first[k + 1]
                    rate = (external[:, right] - external[:, left]) / (times[k + 1] - start)
                if k + 1 < len(times) or left != first[k] or k in linkage_impulses:
                    dZ[:, -1] = A @ z + lower(forcing[:, left] - F @ rate)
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
        if modal:
            # tau b' + b = b0 + t b1. Differentiate the modal
            # solution directly to avoid subtracting two large
            # terms after the fast currents have equilibrated.
            start_mode, b0, b1 = project @ z, response @ u, response @ v
            x = samples / tau
            decay = np.exp(-x)
            growth = -np.expm1(-x)
            ramp = np.where(abs(x) < 1e-5, samples * x * (0.5 - x / 6), samples - tau * growth)
            values = (
                modes @ (start_mode[:, None] * decay + b0[:, None] * growth + b1[:, None] * ramp)
            ).real
            values[:, samples == 0] = z[:, None]
            if return_rates:
                slopes = (
                    modes @ ((b0 - start_mode)[:, None] / tau * decay + b1[:, None] * growth)
                ).real
                dZ[:, block] = slopes[:, : offsets.size]
                if not finished and times[k + 1] == output_times[-1]:
                    dZ[:, -1] = slopes[:, -1]
        else:
            # z' = A z + u + t v. Represent only the scalar clock of
            # a ramp. Carrying a separate linear mode per circuit even
            # on a constant interval amplifies long-time roundoff.
            scale = np.max(np.abs(v), initial=0)
            if scale:
                matrix = np.zeros((count + 1, count + 1))
                matrix[:count, :count] = A
                matrix[:count, count] = v / scale
                initial, drive = np.append(z, 0), np.append(u, scale)
            else:
                matrix, initial, drive = A, z, u
            advance = prepare_linear_evolution(as_linear_map(matrix), drive, method="exponential")
            values = np.concatenate([a[:count] for a in advance(initial, samples)], axis=1)
        Z[:, block] = values[:, : offsets.size]
        if finished:
            break
        z = values[:, -1]
    result = {
        "amplitudes": solve_triangular(C, Z, lower=True, trans="T"),
        "external": incident,
        "linkage": C @ Z + F @ incident,
        "energy": 0.5 * np.sum(Z**2, axis=0),
    }
    if return_rates:
        # A and C already give the linkage derivative in energy
        # coordinates. No second factorization of H is needed.
        rate = np.zeros_like(incident)
        if times.size > 1:
            slopes = (external[:, first[1:]] - external[:, last[:-1]]) / np.diff(times)
            interval = np.searchsorted(times[1:-1], output_times, side="right")
            rate = slopes[:, interval]
        if not modal:
            drive = np.array([np.interp(output_times, knots, row) for row in forcing])
            dZ = A @ Z + lower(drive - F @ rate)
        result["amplitude_rate"] = solve_triangular(C, dZ, lower=True, trans="T")
        result["external_rate"] = rate
    return result
