"""Controlled MAGE-driven dipole-gap experiments.

The scalar reference projection uses a stationary FAC/voltage load.
History integration accepts any prepared linear gap response and its
assembled forcing, including a full tangential E–B boundary condition.
Neither boundary choice is a transparent general-MHD reconstruction.
"""

import numpy as np
from kompe.constants import MU0
from kompe.math import get_array_module, prepare_linear_evolution


def project_gap_reference(
    gap, boundary, potential, radial_current=None, *, magnetic_field=None, grid=None
):
    """Project a native boundary reference, retaining its input losses.

    Potential samples use (point,time), in V, at gap.outer_radius.
    Supply spherical perturbation magnetic_field (3,point,time), in T,
    or radial_current (point,time), in A/m², on that SAME sphere.
    For magnetic input, Ampere's law is integrated by parts:
      J_k = integral(grad_S Y_k . (rhat x b) dS) / mu0.
    This avoids differentiating sampled B and conserves net current.
    The normal and curl-free magnetic parts do not drive this scalar
    shear load. Report the magnetic remainder instead of inventing FAC.
    Cell-centred B is not a boundary trace; its reconstruction belongs
    at the native-data boundary, not in this projection.
    The source quadrature grid defaults to gap.grid, but may be finer
    to resolve native inputs independently of the magnetic state space.
    Fit voltage in the gap's finite-energy, gauge-free voltage space.
    Integrate outward current against the SAME voltage basis to obtain
    dual moments J in A; then chi = phi - solve(Y_A,J). Only chi drives
    the response. E and FAC are not imposed independently.

    The scalar fit is area weighted, with no damping or SVD cutoff.
    Report the omitted voltage, unresolved current, and net reference
    current explicitly. A finite magnetic space cannot represent a
    net current through a closed sphere; do not silently subtract it
    from the source or claim that its constant moment was fitted.
    """
    grid = gap.grid if grid is None else grid
    if grid.area_weights is None or np.any(grid.area_weights <= 0):
        raise ValueError("Boundary projection requires positive solid-angle quadrature weights.")
    if (radial_current is None) == (magnetic_field is None):
        raise ValueError("Supply either magnetic_field or radial_current on the boundary.")
    magnetic = magnetic_field is not None
    samples = magnetic_field if magnetic else radial_current
    xp = get_array_module(potential, samples, *boundary["admittance"].backend_operands)
    potential, samples = xp.asarray(potential), xp.asarray(samples)
    if (
        potential.ndim != 2
        or potential.shape[0] != grid.size
        or samples.shape != ((3,) + potential.shape if magnetic else potential.shape)
    ):
        raise ValueError(
            "Boundary potential and magnetic/current samples must share point/time axes."
        )
    if not bool(xp.all(xp.isfinite(potential)) & xp.all(xp.isfinite(samples))):
        raise ValueError("Boundary reference samples must be finite.")
    values = gap.voltage_basis.scalar_evaluation_operator(grid) @ gap.voltage_embedding
    Y = values.to_matrix()
    area = gap.outer_radius**2 * xp.asarray(grid.area_weights)
    weighted = Y.T * area
    gram = weighted @ Y
    gauge = xp.sum(area[:, None] * potential, axis=0) / xp.sum(area)
    voltage = xp.linalg.solve(gram, weighted @ (potential - gauge))
    if magnetic:
        gradient = (
            gap.voltage_basis.surface_gradient_operator(grid) @ gap.voltage_embedding
        ).to_array() / gap.outer_radius
        rotated = xp.stack((-samples[2], samples[1]))
        current = xp.einsum("cpk,p,cpt->kt", gradient, area, rotated) / MU0
        magnetic_gram = xp.einsum("cpk,p,cpl->kl", gradient, area, gradient)
        represented = MU0 * xp.einsum(
            "cpk,kt->cpt", gradient, xp.linalg.solve(magnetic_gram, current)
        )
        represented = xp.stack((xp.zeros_like(samples[0]), represented[1], -represented[0]))
        residual = {"magnetic_remainder": samples - represented}
        net_current = xp.zeros(potential.shape[-1])
    else:
        current = weighted @ samples
        residual = {"current_remainder": samples - values(xp.linalg.solve(gram, current))}
        net_current = xp.sum(area[:, None] * samples, axis=0)
    incoming = voltage - xp.linalg.solve(boundary["admittance"].to_matrix(), current)
    return {
        "incoming_voltage": incoming,
        "voltage": voltage,
        "current_moments": current,
        "potential_remainder": potential - gauge - values(voltage),
        "potential_gauge": gauge,
        "net_current": net_current,
        **residual,
    }


def evolve_gap_history(
    state_operator,
    input_times,
    forcing,
    initial_state,
    sample_times,
    *,
    method="exponential",
    dt=None,
    rtol=1e-10,
    atol=1e-18,
):
    """Evolve xdot = state_operator(x) + forcing at exact input knots.

    Assemble forcing from the chosen boundary and sheet input operators
    before calling. Its shape is state_operator.input_shape + (time,).
    Each forcing sample is held from its input timestamp until the next.
    Times are seconds in one clock; the final input bounds the history.
    No output sample moves an input event, and no extrapolation occurs.
    Initial state is explicit. Return (*state_shape,time) values on
    sample_times, using ordinary Kompe evolution without a new solver.
    """
    input_times, sample_times = (
        np.asarray(input_times, dtype=float),
        np.asarray(sample_times, dtype=float),
    )
    for times in (input_times, sample_times):
        if (
            times.ndim != 1
            or not times.size
            or np.any(~np.isfinite(times))
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Input and sample times must be finite, nonempty and increasing.")
    if (
        input_times.size < 2
        or sample_times[0] < input_times[0]
        or sample_times[-1] > input_times[-1]
    ):
        raise ValueError("Sample times must lie within at least two input knots.")
    A = state_operator
    xp = get_array_module(initial_state, forcing, *A.backend_operands)
    forcing = xp.asarray(forcing)
    state = xp.asarray(initial_state)
    if forcing.shape != A.input_shape + (input_times.size,) or state.shape != A.input_shape:
        raise ValueError("Forcing history and initial state must match the state operator.")
    if not bool(xp.all(xp.isfinite(forcing)) & xp.all(xp.isfinite(state))):
        raise ValueError("Forcing history and initial state must be finite.")
    output = []
    if sample_times[0] == input_times[0]:
        output.append(state[..., None])
        if sample_times.size == 1:
            return output[0]
    for i, (start, end) in enumerate(zip(input_times[:-1], input_times[1:], strict=True)):
        requested = sample_times[(sample_times > start) & (sample_times <= end)] - start
        # Advance to the next input event only if later output needs it.
        # A short requested history must not solve the unrequested tail.
        offsets = np.unique(np.r_[requested, min(end, sample_times[-1]) - start])
        advance = prepare_linear_evolution(
            A, forcing[..., i], method=method, dt=dt, rtol=rtol, atol=atol
        )
        values = xp.concatenate(list(advance(state, offsets)), axis=-1)
        output.append(values[..., : requested.size])
        state = values[..., -1]
        if end >= sample_times[-1]:
            break
    return xp.concatenate(output, axis=-1)
