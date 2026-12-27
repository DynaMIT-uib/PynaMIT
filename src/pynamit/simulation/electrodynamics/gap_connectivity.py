"""Experimental moving electrical connectivity on a fixed shaped gap.

The magnetic domain, main field and flux labels stay fixed. Pairs
crossing the cut can meet at a remote junction or terminate in two
matched loads. Only the shear work port is extended. There is no
plasma advection, reconnection voltage or moving material contour.

CPU quadrature and time stepping for the assembled shaped system.
"""

from dataclasses import dataclass

import numpy as np
from kompe.constants import MU0
from scipy.linalg import lu_factor, lu_solve, null_space, solve_triangular
from scipy.sparse import csr_array, vstack
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from pynamit.geomagnetism.open_flux import _descend, open_flux_per_longitude
from pynamit.simulation.electrodynamics.alfven import alfven_surface_form
from pynamit.simulation.electrodynamics.gap_alfven import _hemispheric_basis
from pynamit.simulation.electrodynamics.gap_evolution import gap_energy_factor


def junction_scattering(frames):
    """Join two lossless legs in common label coordinates.

    Stack the two 2 by 2 work factors R (R.T R = local shear form)
    in A. With incident b and returned a, impose a + b in range(A)
    and A.T @ (b - a) = 0. This gives equal conjugate voltage
    gradients and opposite dual currents. Order is south then north.
    """
    A = np.asarray(frames, dtype=float)
    if A.ndim != 3 or A.shape[1:] != (4, 2) or not np.isfinite(A).all():
        raise ValueError("Supply a finite (pairs,4,2) stack of shear factors.")
    q, r = np.linalg.qr(A)
    if np.any(np.linalg.matrix_rank(r) < 2):
        raise ValueError("The common gradient must have two independent components.")
    return 2 * q @ q.swapaxes(1, 2) - np.eye(4)


def _label_factors(top, speed, selected):
    """Factor the local shear work on common unsigned cap labels."""
    field = top["field"][:, selected]
    normal = np.zeros_like(field)
    normal[0] = 1.0
    density = np.sum(field**2, axis=0) / (MU0 * speed**2)
    lift, weight = alfven_surface_form(field, density, normal, top["area"][selected])
    chart = top["gradient_map"][:, :, selected] / top["radius"]
    chart[:, 0] *= top["branch"][selected]
    gradients = np.einsum("ijp,jkp->pik", lift[:, 1:], chart)
    metric = weight[:, None, None] * (gradients.transpose(0, 2, 1) @ gradients)
    return np.linalg.cholesky(metric).transpose(0, 2, 1)


def _leg_lengths(field, surface, selected):
    """Arc length from each crossing to its reference apex, in m."""
    apex = surface["apex_position"][selected]
    radius = surface["radius"][selected]
    if field.kind == "dipole":
        p = surface["crossing"][selected]
        root = np.sqrt(3)
        return (
            np.linalg.norm(apex, axis=1)
            * (p * np.sqrt(1 + 3 * p**2) + np.arcsinh(root * p) / root)
            / 2
        )
    xyz, lengths = _descend(field, apex, radius, surface["side"][selected], return_length=True)
    if not np.allclose(xyz, surface["position"][selected], rtol=1e-10, atol=1e-3):
        raise ValueError("Use the same traced main field as the shaped magnetic gap.")
    return lengths


@dataclass(frozen=True)
class GapConnections:
    """Paired shear channels that can change status during a run.

    Bounds and labels in Wb/rad, travel times in s. The columns of
    voltage span admissible work voltages in the load metric. In
    these coordinates current maps gap amplitudes to sqrt(W).
    Evaluation gives four gradients per pair in the power norm,
    with permanently open rows omitted.
    """

    minimum: np.ndarray
    limit: np.ndarray
    column: np.ndarray
    label: np.ndarray
    travel: np.ndarray
    scattering: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    evaluation: np.ndarray | LinearOperator


def gap_connections(system, field, minimum_flux, *, load_degree, load_order):
    """Prepare an ideal shear continuation for a fixed shaped gap.

    Supply the chart field and voltage resolution used at assembly.
    The cut bounds the largest open cap. Give the smallest open flux
    at each longitude in Wb/rad to omit always outgoing pairs. Each
    exterior leg keeps its launch metric and speed up to a junction
    at the reference apex. Only the two arc lengths enter propagation.
    """
    boundary = system["boundary"]
    if boundary["magnetic_return"] != "shear" or boundary["load"]["radiation"] != "launch":
        raise ValueError("Use the shear return with a matched launch load.")
    top = boundary["upper"]
    surface = top["surface"]
    lon = surface["longitude_deg"]
    limit = open_flux_per_longitude(field, surface["rim_radius"], lon)
    minimum = np.asarray(minimum_flux, dtype=float)
    if minimum.shape != limit.shape or not np.all(
        (minimum > 0) & (minimum <= limit * (1 + 1e-10))
    ):
        raise ValueError("Bound the open flux at every longitude by the fixed cut.")
    n = len(surface["side"]) // 2
    radii = np.linalg.norm(surface["apex_position"][:n], axis=1)
    column = np.arange(n) % len(lon)
    labels = open_flux_per_longitude(field, radii, lon[column])
    pairs = np.flatnonzero(labels > minimum[column])
    port = system["interface"]
    speed = port["alfven_speed"]
    # Work voltages must have a common resolved rim up to cap gauges.
    # V.T K V = I and V V.T J = K^{-1} J for the assembled circuits.
    edge = port["neutral_edge_tests"] @ port["edge_values"].T
    L = np.linalg.cholesky(port["K"])
    Z = null_space(solve_triangular(L, edge.T, lower=True).T)
    V = solve_triangular(L, Z, lower=True, trans="T")
    J = port["J"] @ system["Q"][: len(system["items"])]
    B = V.T @ J
    if np.linalg.norm(L.T @ (V @ B) - solve_triangular(L, J, lower=True)) > 1e-9 * np.linalg.norm(
        B
    ):
        raise ValueError("The assembled currents do not satisfy the common rim constraint.")
    if not pairs.size:
        return GapConnections(
            minimum.copy(),
            limit,
            column[pairs],
            labels[pairs],
            np.empty((0, 2)),
            np.empty((0, 4, 4)),
            V,
            B,
            np.empty((0, len(B))),
        )
    selected = np.column_stack((pairs, pairs + n)).ravel()
    travel = _leg_lengths(field, surface, selected).reshape(-1, 2) / speed
    frames = _label_factors(top, speed, selected)
    elements = top.get("elements")

    def gradients(rows):
        points = selected[rows]
        _, slopes, owner = _hemispheric_basis(
            top["tau"][points],
            top["branch"][points],
            top["longitude"][points],
            load_order,
            load_degree,
            elements=elements,
        )
        if not np.array_equal(owner, port["owner"]):
            raise ValueError("Use the same voltage basis as the launch load.")
        slopes[0] *= top["branch"][points]
        return (frames[rows] @ slopes.transpose(2, 0, 1)).reshape(-1, len(owner))

    if elements is None:
        evaluation = gradients(slice(None)) @ V
    else:
        # Only the local stencil precedes whitening. Assemble it in
        # row blocks and retain the adjoint of this same operator.
        block = max(1, 2**18 // len(V))
        U = vstack(
            [csr_array(gradients(slice(i, i + block))) for i in range(0, len(selected), block)],
            format="csr",
        )
        evaluation = aslinearoperator(U) @ aslinearoperator(V)
    return GapConnections(
        minimum.copy(),
        limit,
        column[pairs],
        labels[pairs],
        travel,
        junction_scattering(frames.reshape(-1, 4, 2)),
        V,
        B,
        evaluation,
    )


class ShearHistory:
    """Lossless independent delays to and from the switching junction.

    History entries are midpoint waves in sqrt(W). A minimum of one
    tick per leg keeps the junction explicit. Times must stay fixed
    across switches. The initial state is quiet unless prefilled with
    a stationary outgoing wave for an initially open system.
    """

    def __init__(self, connections, step, *, open_initial=None):
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Supply a positive time step in seconds.")
        self.connections = connections
        self.step = step
        self.ticks = np.maximum(1, np.rint(connections.travel / step).astype(int))
        self._start = self.ticks.cumsum().reshape(-1, 2) - self.ticks
        self._index = self._start.copy()
        self.outgoing = np.zeros((self.ticks.sum(), 2))
        self.returning = np.zeros_like(self.outgoing)
        if open_initial is not None:
            wave = connections.evaluation @ (connections.current @ open_initial)
            self.outgoing[:] = np.repeat(wave.reshape(-1, 2), self.ticks.ravel(), axis=0)

    def energy(self):
        """Sum both sets of packets independently, in joules."""
        return self.step * sum(w.ravel() @ w.ravel() for w in (self.outgoing, self.returning))

    def incoming(self):
        """Wave just reaching the fixed gap, in sqrt(W)."""
        return self.returning[self._index].ravel()

    def transport(self, outgoing, flux):
        """Scatter on arrival and return the escaping power in W."""
        c = self.connections
        closed = c.label > flux[c.column]
        arrivals = self.outgoing[self._index].reshape(-1, 4)
        returned = np.einsum("pij,pj->pi", c.scattering, arrivals)
        returned[~closed] = 0
        escaped = arrivals[~closed].ravel()
        self.returning[self._index] = returned.reshape(-1, 2, 2)
        self.outgoing[self._index] = outgoing.reshape(-1, 2, 2)
        self._index += 1
        self._index = np.where(self._index == self._start + self.ticks, self._start, self._index)
        return escaped @ escaped


def evolve_connections(system, history, flux, forcing, initial, *, incident_flux=None):
    """Advance one history by implicit midpoint in magnetic coordinates.

    Supply flux (ticks, longitude) in Wb/rad and generalized forcing
    (amplitudes, ticks), both at midpoints, and initial gap amplitudes.
    Optional incident magnetic flux (harmonics, ticks+1) in Wb enters
    the linkage at endpoints. It is independent of the open flux.
    The shear history is advanced in place for continuation. Outputs
    are endpoint amplitudes, midpoint generator coefficients g in V
    and total escaped power in W, including permanently open pairs.
    """
    c = history.connections
    q = np.asarray(flux, dtype=float)
    force = np.asarray(forcing, dtype=float)
    y0 = np.asarray(initial, dtype=float)
    n = len(system["H"])
    if (
        q.ndim != 2
        or q.shape[1] != len(c.limit)
        or not np.all((q >= c.minimum * (1 - 1e-10)) & (q <= c.limit * (1 + 1e-10)))
    ):
        raise ValueError("Keep all open fluxes within the prepared bounds.")
    if (
        force.shape != (n, len(q))
        or y0.shape != (n,)
        or not (np.isfinite(force).all() and np.isfinite(y0).all())
    ):
        raise ValueError("Supply a finite initial state and forcing for each interval.")
    dt = history.step
    if incident_flux is not None:
        e = np.asarray(incident_flux, dtype=float)
        if e.shape != (system["F"].shape[1], len(q) + 1) or not np.isfinite(e).all():
            raise ValueError("Supply incident flux at every endpoint.")
        force = force - system["F"] @ np.diff(e, axis=1) / dt
    C = gap_energy_factor(system["H"])
    D = solve_triangular(C, system["D"], lower=True)
    D = solve_triangular(C, D.T, lower=True).T
    B = solve_triangular(C, c.current.T, lower=True).T
    P = c.evaluation
    PT = P.T
    rhs = solve_triangular(C, force, lower=True)
    half = dt / 2
    factor = lu_factor(np.eye(n) + half * D)
    z = np.empty((n, len(q) + 1), order="F")
    z[:, 0] = C.T @ y0
    generator = np.zeros((len(B), len(q)), order="F")
    radiation = np.zeros(len(q))
    # D already contains B.T @ B in the energy coordinates.
    for k, profile in enumerate(q):
        source = rhs[:, k]
        if c.label.size:
            a = history.incoming()
            generator[:, k] = 2 * (PT @ a)
            source = source - B.T @ generator[:, k]
        mid = lu_solve(factor, z[:, k] + half * source, check_finite=False)
        z[:, k + 1] = 2 * mid - z[:, k]
        if c.label.size:
            # a+b must be an admissible gradient. Reflect the component
            # orthogonal to that space with a minus sign, without loss.
            voltage = B @ mid + generator[:, k]
            trace = P @ voltage
            radiation[k] = voltage @ voltage - trace @ trace
            radiation[k] += history.transport(trace - a, profile)
    y = solve_triangular(C, z, lower=True, trans="T")
    if not c.label.size:
        wave = c.current @ ((y[:, 1:] + y[:, :-1]) / 2)
        radiation = np.sum(wave**2, axis=0)
    return dict(amplitudes=y, generator=c.voltage @ generator, escaped=radiation)
