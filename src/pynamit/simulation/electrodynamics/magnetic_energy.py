"""Weak Faraday induction in a prescribed magnetic-field space.

The space is solenoidal, with a potential field below the ionosphere.
Its gap current must be field-aligned unless its nonaligned volume
work is explicitly supplied as an induction operator. The outer
normal field may be prescribed or included in the magnetic coordinates.
This module compiles the work equation; it does not construct or repair
the magnetic space.
"""

from kompe.math import (
    as_linear_map,
    get_array_module,
    pointwise_component_map,
    synchronize_linalg_result,
)


def magnetic_energy_evolution_operators(
    energy_metric,
    sheet_current,
    sheet_resistance,
    sheet_area_weights,
    *,
    volume_induction=None,
    boundary_current=None,
    boundary_admittance=None,
    boundary_magnetic_load=None,
    boundary_impedance=None,
    boundary_area_weights=None,
):
    """Compile magnetic induction from sheet and boundary work.

    For real magnetic coordinates x, U=x.T H x/2. ``energy_metric``
    is H: the magnetic-field Gram operator over the modeled region
    and the potential field below the sheet. A compatible finite
    exterior continuation can contribute H_ext in the same coordinates:
    pass H_gap + H_ext, with the load maps at its actual termination.
    Magnetic matching and any coordinate constraints belong to that
    reconstruction. Do not count an included continuation twice.
    ``sheet_current`` maps x to
    horizontal K in A/m, shaped (2,N). ``sheet_resistance`` maps K to
    horizontal E in V/m, including the pointwise antisymmetric Hall
    part. ``sheet_area_weights`` are positive physical areas in m².

    Optional ``boundary_current`` maps x to *current moments* J:
    J_k=integral(Y_k*j_out dS), in amperes. Its dual variable is the
    boundary voltage coefficient, in volts, in the same scalar basis.
    If this voltage describes the entire boundary E, that field is
    curl-free and its normal B is fixed. Alternatively it can describe
    only the radiating sector after compatible magnetic storage has
    been included in H; the total E at the matching surface need not
    be curl-free. The magnetic reconstruction defines which contract
    is being used. A fixed reference alone never fixes the response's
    normal field.
    ``boundary_admittance`` is the positive, gauge-fixed operator Y_A
    in J=Y_A*(voltage-chi). Chi is the prescribed scalar drive,
    not an independently prescribed boundary current.

    Alternatively, ``boundary_magnetic_load`` maps x to the full
    tangential g=-n cross b/mu0, shaped (3,N), in A/m. Supply its
    ``boundary_impedance`` Z and positive ``boundary_area_weights``
    in m². The electric law is E_t=Z*g+E_drive. This adds
    -G.T S_M (Z G x + E_drive) to weak Faraday and returns the map
    from E_drive as the third result. Unlike the scalar voltage load,
    this law allows surface curl(E). The magnetic space must support
    its normal-Faraday evolution; the normal trace need not be an
    independent coordinate in an invariant subspace such as a pure
    axisymmetric twist. Do not supply both boundary contracts.

    Integrating Faraday's law against the admissible magnetic fields
    gives, with S the sheet-area inner product::

        H xdot = -K.T S (R K x + E_forcing)
                 -J.T (solve(Y_A,J x) + chi)

    The gap volume term is zero when E.B0=0 AND every test field
    has curl(v)/mu0=alpha_v*B0. Otherwise its work is
    -integral(E.(curl(v)/mu0-alpha_v*B0) dV). If radial Faraday or
    another exact identity expresses that integral as (C xdot)_v,
    supply C as ``volume_induction``. The solve then uses H+C::

        (H+C) xdot = sheet work + boundary work
        Udot = x.T H xdot = load/forcing power - x.T C xdot.

    C acts on the same state coordinates as H and has the same units,
    but is NOT an energy metric. It need not be symmetric; do not
    symmetrize it or infer passivity from positive H and passive loads
    alone. The caller derives C for the actual magnetic reconstruction.
    Omitting it does not make a nonaligned current's volume work zero.
    Both footpoints of closed field lines contribute to K, with current
    coordinates identifying the connected segment. Their global magnetic
    field can still reach, and interact with, a full upper impedance.
    Independent ribbon equations are not stacked or least-squares fit.

    For a defect rhat cross grad_Omega(D_v), H+C also has a direct
    modified-test interpretation: u_v=v/mu0+r*D_v*rhat has
    curl(u_v)=alpha_v*B0 and the same tangential boundary trace as
    v/mu0. Testing Faraday with u_v gives the corrected equation.
    For regular fields, its difference from an exact solenoidal
    same-current test w_v/mu0 is grad(chi_v). Their residuals differ
    by integral_boundary chi_v*(Bdot+curl(E)).n dS. Equivalence
    therefore requires those normal-Faraday moments, not merely a
    small matrix residual. Singular interfaces need separate accounting.

    Return ``A, electric_forcing_rate, boundary_forcing_rate``, all
    LinearMaps; the last takes voltage or electric-field samples for
    the chosen boundary contract and is None without an upper load.
    Setup solves
    the square systems once on the configured backend; declared diagonal
    metrics use elementwise division, not dense matrices. There is
    no pseudoinverse, cutoff, shift, or implicit constraint removal.
    Callers must remove true gauge/null coordinates before assembly.

    With no volume correction, positive energy and passive loads give
    the Galerkin model's discrete passivity. Neither that identity nor
    an explicit consistency correction proves that the reconstructed
    current is locally field-aligned. Check this independently.

    A one-way reference x_M requires the explicit correction forcing
    A*x_M + f - x_M_dot. Do not silently drop the reference residual.
    Time-dependent prescribed magnetic traces require their additional
    induction terms and are not inputs to this fixed-space factory.
    """
    H = as_linear_map(energy_metric)
    K = as_linear_map(sheet_current)
    R = as_linear_map(sheet_resistance)
    if H.input_shape != H.output_shape or K.input_shape != H.input_shape:
        raise ValueError("Energy and sheet-current maps must use the same magnetic state.")
    if len(K.output_shape) != 2 or K.output_shape[0] != 2:
        raise ValueError("sheet_current must return horizontal (2,N) values.")
    if R.input_shape != K.output_shape or R.output_shape != K.output_shape:
        raise ValueError("sheet_resistance must act on the sheet-current (2,N) space.")
    induction = H
    if volume_induction is not None:
        C = as_linear_map(volume_induction)
        if C.input_shape != H.input_shape or C.output_shape != H.output_shape:
            raise ValueError("volume_induction must act on the magnetic state coordinates.")
        induction = H + C
    if (boundary_current is None) != (boundary_admittance is None):
        raise ValueError("Supply boundary_current and boundary_admittance together.")
    supplied = tuple(
        value is not None
        for value in (boundary_magnetic_load, boundary_impedance, boundary_area_weights)
    )
    if any(supplied) and not all(supplied):
        raise ValueError(
            "Supply boundary_magnetic_load, boundary_impedance and boundary_area_weights together."
        )
    full_boundary = all(supplied)
    if full_boundary and boundary_current is not None:
        raise ValueError("Choose either the full impedance or the scalar voltage boundary.")
    operands = (*induction.backend_operands, *K.backend_operands, *R.backend_operands)
    if boundary_current is not None:
        J = as_linear_map(boundary_current)
        Y = as_linear_map(boundary_admittance)
        if (
            J.input_shape != H.input_shape
            or Y.input_shape != J.output_shape
            or Y.output_shape != J.output_shape
        ):
            raise ValueError("Boundary maps must pair current moments with their dual voltages.")
        operands += (*J.backend_operands, *Y.backend_operands)
    if full_boundary:
        G = as_linear_map(boundary_magnetic_load)
        Z = as_linear_map(boundary_impedance)
        if (
            G.input_shape != H.input_shape
            or len(G.output_shape) != 2
            or G.output_shape[0] != 3
            or Z.input_shape != G.output_shape
            or Z.output_shape != G.output_shape
        ):
            raise ValueError(
                "Full boundary maps must pair (3,N) tangential magnetic loads and electric fields."
            )
        operands += (*G.backend_operands, *Z.backend_operands)
    xp = get_array_module(sheet_area_weights, *operands)
    areas = xp.asarray(sheet_area_weights, dtype=float)
    if areas.shape != K.output_shape[1:] or not bool(xp.all(xp.isfinite(areas) & (areas > 0))):
        raise ValueError("sheet_area_weights must contain one positive area per sheet point.")
    S = pointwise_component_map(xp.eye(2)[:, :, None] * areas)
    work = -(K.adjoint() @ S).to_matrix()
    if boundary_current is not None:
        work = xp.concatenate((work, -J.adjoint().to_matrix()), axis=1)
    if full_boundary:
        boundary_areas = xp.asarray(boundary_area_weights, dtype=float)
        if boundary_areas.shape != G.output_shape[1:] or not bool(
            xp.all(xp.isfinite(boundary_areas) & (boundary_areas > 0))
        ):
            raise ValueError(
                "boundary_area_weights must contain one positive area per boundary point."
            )
        S_M = pointwise_component_map(xp.eye(3)[:, :, None] * boundary_areas)
        work = xp.concatenate((work, -(G.adjoint() @ S_M).to_matrix()), axis=1)
    # One induction solve for both boundary work terms. H remains
    # the physical energy metric even when the mass is H+C.
    rates = (
        work / induction.diagonal()[:, None]
        if induction.is_diagonal
        else synchronize_linalg_result(xp.linalg.solve(induction.to_matrix(), work))
    )
    if not bool(xp.all(xp.isfinite(rates))):
        raise ValueError(
            "Magnetic induction solve failed; check the magnetic coordinates and mass."
        )
    electric_rate = as_linear_map(
        rates[:, : K.shape[0]], input_shape=K.output_shape, output_shape=H.input_shape
    )
    A = electric_rate @ R @ K
    boundary_rate = None
    if boundary_current is not None:
        voltage = (
            J.to_matrix() / Y.diagonal()[:, None]
            if Y.is_diagonal
            else synchronize_linalg_result(xp.linalg.solve(Y.to_matrix(), J.to_matrix()))
        )
        if not bool(xp.all(xp.isfinite(voltage))):
            raise ValueError("Boundary admittance solve failed; remove voltage gauges.")
        current_to_voltage = as_linear_map(
            voltage, input_shape=H.input_shape, output_shape=J.output_shape
        )
        boundary_rate = as_linear_map(
            rates[:, K.shape[0] :], input_shape=J.output_shape, output_shape=H.input_shape
        )
        A = A + boundary_rate @ current_to_voltage
    if full_boundary:
        boundary_rate = as_linear_map(
            rates[:, K.shape[0] :], input_shape=G.output_shape, output_shape=H.input_shape
        )
        A = A + boundary_rate @ Z @ G
    return A, electric_rate, boundary_rate
