"""Alfvén loads and reduced cold-plasma boundary responses."""

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    null_space_linear_map,
    pointwise_component_map,
    synchronize_linalg_result,
)


def alfven_characteristic_operators(B_ref, mass_density, outward_normal, *, boris_speed=None):
    """Preassemble incoming and outgoing field-aligned wave maps.

    ``B_ref`` (tesla) and the unit ``outward_normal`` have shape
    ``(3, N)`` in the same orthonormal coordinate frame. The positive
    ``mass_density`` is scalar or shaped ``(N,)``, in kg/m³.
    The reference plasma is stationary;
    callers explicitly choose the reference magnetic field and subtract
    reference fields before applying these maps.

    Each returned ``LinearMap`` takes ``(delta_v, delta_b)`` with shape
    ``(2, 3, N)`` (m/s and tesla), and returns a transverse velocity
    characteristic with shape ``(3, N)``::

        w_in  = P_perp delta_v + sign(B_ref · n) P_perp delta_b / a
        w_out = P_perp delta_v - sign(B_ref · n) P_perp delta_b / a
        a = sqrt(mu0 rho_eff)

    The actual incoming/outgoing wave velocities are ``w_in / 2`` and
    ``w_out / 2``. ``P_perp`` removes components along ``B_ref``.
    Trailing batch axes are supported when applying the maps.

    ``boris_speed=None`` uses physical MHD inertia, ``rho_eff = rho``.
    A positive scalar speed in m/s instead uses the transverse Boris
    inertia ``rho_eff = rho + |B_ref|² / (mu0 boris_speed²)``. Both the
    impedance and propagation speed use this same effective inertia.

    These are *field-aligned*, incompressible shear waves with fixed
    local coefficients and no mean flow. They are not the general
    MHD characteristics normal to an oblique boundary. The normal only
    selects which field-aligned channel crosses into the domain; exactly
    tangent fields have no incoming/outgoing split and are rejected.

    The outward wave-energy flux is
    ``|B_ref · n| a (|w_out|² - |w_in|²) / (4 mu0)``. No density floors,
    tangent-field shifts, or automatic reference choices are used.
    """
    B_ref, transverse, magnetic_scale = _alfven_coefficients(
        B_ref, mass_density, outward_normal, boris_speed=boris_speed
    )
    xp = get_array_module(B_ref)
    magnetic = transverse * magnetic_scale
    return tuple(
        as_linear_map(
            pointwise_component_map(xp.concatenate((transverse, sign * magnetic), axis=1)),
            input_shape=(2, 3, B_ref.shape[1]),
        )
        for sign in (1, -1)
    )


def alfven_boundary_operators(B_ref, mass_density, outward_normal, *, boris_speed=None):
    """Preassemble electric/magnetic incoming and outgoing wave maps.

    The stationary reference plasma, field-aligned approximation,
    reference arrays and optional Boris inertia are those of
    :func:`alfven_characteristic_operators`. Each map takes ``(E, b)``
    with shape ``(2, 3, N)`` (V/m and tesla in one orthonormal frame)
    and returns a transverse electric characteristic in V/m::

        C_in  = P_perp E + sign(B_ref · n) v_A bhat × b
        C_out = P_perp E - sign(B_ref · n) v_A bhat × b

    Here ``bhat = B_ref / |B_ref|`` and ``v_A`` includes the selected
    transverse inertia. Trailing batch axes are supported. The actual
    incoming/outgoing fields are ``C_in / 2`` and ``C_out / 2``.

    For a radial reference field, regardless of its polarity,
    ``C_in = E_t + v_A n × b_t``. Prescribing ``C_in(E, b)`` equal to
    ``C_in(E_reference, b_reference)`` holds the incident characteristic
    fixed: the correction has ``C_in(delta_E, delta_b) = 0`` and carries
    only an outgoing wave. This is a local radiation load, not a
    separately prescribed FAC or a general oblique MHD characteristic.

    The reference fields in that affine boundary condition are supplied
    by the caller, not inferred from ``B_ref``, which only fixes the
    local linear wave coefficients. Components along ``B_ref`` are
    removed; this supplies no longitudinal or compressional closure.

    In particular, homogeneous C_in is not a general passive magnetic
    boundary for arbitrary reconstructed b on an oblique surface.
    Writing b = b_perp + b_parallel*bhat, its actual outward Poynting
    flux is ``sign(B_ref·n)*v_A/mu0 * (|b_perp|²*bhat·n
    - b_parallel*b_perp·n)``. The second term vanishes for a pure
    transverse wave, but not for a general potential-field contribution.
    A complete boundary must also make its normal-field evolution
    compatible with Faraday's law; prescribing Br and both components
    of C_in independently can overconstrain that boundary.
    """
    B_ref, transverse, magnetic_scale = _alfven_coefficients(
        B_ref, mass_density, outward_normal, boris_speed=boris_speed
    )
    xp = get_array_module(B_ref)

    # C = -w × B_ref gives P_perp E ± sign(B_ref·n) B_ref×b / a.
    B_cross = xp.cross(B_ref[:, None, :], xp.eye(3)[:, :, None], axis=0)
    magnetic = B_cross * magnetic_scale
    return tuple(
        as_linear_map(
            pointwise_component_map(xp.concatenate((transverse, sign * magnetic), axis=1)),
            input_shape=(2, 3, B_ref.shape[1]),
        )
        for sign in (1, -1)
    )


def alfven_impedance_operator(B_ref, mass_density, outward_normal, *, boris_speed=None):
    """Preassemble a local, memoryless tangential electromagnetic load.

    The reference field B_ref (tesla) and outward unit normal n have
    shape (3,N) in one orthonormal frame. Positive mass_density is
    scalar or shaped (N,), in kg/m³. Optional boris_speed (m/s) uses
    the same transverse inertia as alfven_characteristic_operators.
    All coefficients are fixed at construction.

    The returned pointwise LinearMap maps g (A/m) to E_t (V/m), both
    shaped (3,N), with trailing experiment axes supported::

        E_t = Z g,  g = -n × b_t / mu0
        Z = mu0*v_A * (I - n*n.T - t*t.T/(1+C))
        h = B_ref/abs(B_ref),  t = h - (h.n)*n,  C = abs(h.n)

    Evaluate the equivalent positive form
    ``Z = mu0*v_A * (C*(I-n*n.T) + w*w.T/(1+C))``, w=n cross h,
    to preserve the small physical eigenvalue near grazing incidence.

    Apply this law to the correction relative to a prescribed reference,
    not to the reference itself. Input normal components are removed;
    output is tangential. Its power E_t.g is nonnegative. The tangential
    impedance eigenvalues are mu0*v_A*C along t and mu0*v_A across t;
    a radial reference gives mu0*v_A in both directions.

    For B_ref.n != 0 this is the exact uniform cold-plasma half-space
    impedance at zero tangential wavenumber. Using it pointwise for
    spatially varying fields is a local terminating approximation,
    NOT a transparent exterior for every wave or static magnetic field.
    It has no exterior storage or memory. Normal magnetic evolution
    must still satisfy surface Faraday; this operator does not supply
    a magnetic reconstruction or independently prescribe b_n.

    Exactly grazing fields are supported without a floor or inverse:
    Z has zero eigenvalue along B_ref there, so E_t.B_ref=0 and the
    corresponding magnetic trace is unconstrained by this load.
    This limiting law does not characterize the full exact exterior
    at grazing or determine E_n there. Nor does this operator alone
    prove a well-posed coupled gap model.
    """
    B_ref, normal, h, magnetic_scale = _alfven_reference(
        B_ref, mass_density, outward_normal, boris_speed=boris_speed
    )
    xp = get_array_module(B_ref)
    C = xp.abs(xp.sum(h * normal, axis=0))
    w = xp.cross(normal, h, axis=0)
    tangent = xp.eye(3)[:, :, None] - normal[:, None] * normal[None, :]
    speed = xp.linalg.norm(B_ref, axis=0) * magnetic_scale
    impedance = MU0 * speed * (C * tangent + w[:, None] * w[None, :] / (1 + C))
    return pointwise_component_map(impedance)


def impedance_boundary_traces(electric_field, magnetic_field, impedance, outward_normal, areas):
    """Inspect fields, impedance signals and signed boundary work.

    E (V/m) and perturbation b (T, NOT B0+b) have identical shape
    (3,N,...) in one orthonormal frame. The outward unit normal has
    shape (3,N); positive physical quadrature areas have shape (N,)
    in m². Z is a real instantaneous LinearMap from (3,N) load to E_t.
    Real instantaneous fields may carry trailing time/experiment axes.

    Return backend arrays in a dictionary, without fitting fields or
    enforcing a boundary law::

        tangential_electric = E - n*(n.E)      [V/m]
        magnetic_field = b                    [T, including normal b]
        magnetic_load = g = -n cross b / mu0   [A/m]
        incoming_electric = E_t - Z*g          [V/m]
        outgoing_electric = E_t + Z*g          [V/m]
        power_density = E_t.g                 [W/m², positive outward]
        power = integral E_t.g dS             [W]

    Incoming/outgoing here name *impedance combinations*, not general
    MHD characteristics. For radial, locally uniform Alfvén waves,
    their halves are the incident/reflected electric amplitudes. An
    oblique, spatially varying boundary retains the chosen Z's model
    limitations. No inverse is used, including at grazing incidence.

    Prescribe incoming_electric from a reference; record the resulting
    outgoing_electric, full b and work. Do not impose the reference's
    normal b separately. Normal E is not inferred here: ideal extension
    and surface Faraday compatibility need independent checks.

    Power is the reduced perturbation magnetic-energy boundary work,
    not the complete MHD energy flux. For a reference and a changed
    solution, their POWER DIFFERENCE includes cross terms; it is not
    the power evaluated on their field difference. Likewise this work
    is not necessarily radiation if the exterior retains storage.
    """
    Z = as_linear_map(impedance)
    xp = get_array_module(
        electric_field, magnetic_field, outward_normal, areas, *Z.backend_operands
    )
    E, b, normal, areas = map(xp.asarray, (electric_field, magnetic_field, outward_normal, areas))
    if E.ndim < 2 or E.shape[0] != 3 or b.shape != E.shape:
        raise ValueError("Electric and magnetic fields must share shape (3,N,...).")
    if normal.shape != E.shape[:2] or areas.shape != E.shape[1:2]:
        raise ValueError("Boundary normals and physical areas must have shapes (3,N) and (N,).")
    if Z.input_shape != normal.shape or Z.output_shape != normal.shape:
        raise ValueError("Boundary impedance must map (3,N) magnetic loads to electric fields.")
    if xp.issubdtype(Z.dtype, xp.complexfloating) or any(
        xp.iscomplexobj(value) for value in (E, b, normal, areas)
    ):
        raise ValueError("Boundary work requires real instantaneous fields and geometry.")
    if not all(bool(xp.all(xp.isfinite(value))) for value in (E, b, normal, areas)):
        raise ValueError("Boundary fields and geometry must be finite.")
    if not bool(xp.all(areas > 0)):
        raise ValueError("Boundary areas must be strictly positive, in square metres.")
    if not bool(xp.allclose(xp.sum(normal**2, axis=0), 1, rtol=1e-6, atol=0)):
        raise ValueError("Boundary normals must be unit vectors.")
    batch_axes = (1,) * (E.ndim - 2)
    normal = normal.reshape(normal.shape + batch_axes)
    E_t = E - normal * xp.sum(normal * E, axis=0)
    g = -xp.cross(normal, b, axis=0) / MU0
    loaded = Z(g)
    power_density = xp.sum(E_t * g, axis=0)
    return {
        "tangential_electric": E_t,
        "magnetic_field": b,
        "magnetic_load": g,
        "incoming_electric": E_t - loaded,
        "outgoing_electric": E_t + loaded,
        "power_density": power_density,
        "power": xp.sum(areas.reshape(areas.shape + batch_axes) * power_density, axis=0),
    }


def cold_plasma_half_space_admittance(
    B_ref, mass_density, wavevector, laplace_frequency, *, boris_speed=None
):
    """Exact linear shear/fast response of a uniform exterior.

    Linearize about a stationary, uniform, cold ideal plasma in
    ``z > 0``; the outward normal from the gap into it is ``+z``.
    ``B_ref`` has shape ``(3,)``
    in this Cartesian frame (tesla), and ``mass_density`` is a positive
    scalar in kg/m³. Optional ``boris_speed`` uses the same transverse
    effective inertia as :func:`alfven_characteristic_operators`.

    Use horizontal dependence ``exp(i k·x)`` and Laplace frequency ``p``
    with strictly positive real part. The real ``wavevector`` has shape
    ``(2, *modes)`` in rad/m. ``laplace_frequency`` (1/s) broadcasts
    with ``*modes``. The returned ``LinearMap`` acts on Fourier/
    Laplace amplitudes shaped ``(2, *broadcast_modes)``::

        g = Y(p, k) E_t = -n × b_t / mu0

    Thus E_t is in V/m, g in A/m, and Y in siemens. There are no volume
    variables. Both decaying shear and fast solutions are included;
    normal Faraday and ideality determine the remaining traces::

        p b_n = -i (k_x E_y - k_y E_x)
        E_n = -B_ref_t · E_t / B_ref_n

    The correction exterior is initially unexcited. A pre-existing
    exterior field needs an additional source/history. This is a
    frequency-domain response, NOT an instantaneous time-domain load:
    the fast sector generally requires memory. It does not implement
    curved geometry, variable plasma, flow or conjugate-port return.
    Exactly tangent B_ref is unsupported, since ideality then restricts
    E_t itself instead of determining E_n.

    With ``h=B_ref/|B_ref|``, t=h_t, c=h_n, C=abs(c), r=p/v_A,
    q=sqrt(k²+r²) on the decaying branch, and Jk=(-k_y,k_x),
    the coefficient array is::

        Y = [Jk Jk.T + r(r+C*q) I + r*q/C t t.T
             + i sign(c) r (t k.T - k t.T)] / [mu0*p*(q+C*r)]

    The apparent singularity where shear and fast roots coincide has
    been canceled analytically. No eigenvector inverse, small-frequency
    shift, tangent-field clipping or spectral cutoff is used.
    """
    xp = get_array_module(B_ref, mass_density, wavevector, laplace_frequency)
    h, speed, wavevector = _half_space_coefficients(
        xp.asarray(B_ref), mass_density, wavevector, boris_speed=boris_speed
    )
    p = xp.asarray(laplace_frequency, dtype=complex)
    if not bool(xp.all(xp.isfinite(p) & (p.real > 0))):
        raise ValueError("laplace_frequency must be finite with strictly positive real part.")

    kx, ky, p = xp.broadcast_arrays(wavevector[0], wavevector[1], p)
    k = xp.stack((kx, ky))
    Jk = xp.stack((-ky, kx))
    c, C = h[2], xp.abs(h[2])
    t = h[:2].reshape((2,) + (1,) * p.ndim)
    identity = xp.eye(2).reshape((2, 2) + (1,) * p.ndim)
    r = p / speed
    q = xp.sqrt(kx**2 + ky**2 + r**2)

    # Stable surface response: no subtraction of the large fast-sector
    # term from q*I, even for nearly stationary shear fields.
    admittance = (
        Jk[:, None] * Jk[None, :]
        + r * (r + C * q) * identity
        + r * q / C * t[:, None] * t[None, :]
        + 1j * xp.sign(c) * r * (t[:, None] * k[None, :] - k[:, None] * t[None, :])
    ) / (MU0 * p * (q + C * r))
    return pointwise_component_map(admittance)


def radial_cold_plasma_admittance(degree, radius, alfven_speed, laplace_frequency):
    """Eliminate a spherical radial exterior with constant Alfvén speed.

    This exact linear cold-plasma benchmark assumes B0 proportional
    to r**-2 and density proportional to r**-4 outside the sphere.
    The chosen speed (m/s) is constant throughout that exterior, not
    only its boundary value. No mean flow, pressure, incoming wave or
    initial perturbation. It is NOT a dipole/MAGE approximation.

    For degree l>=1 and Re(p)>0, return a diagonal LinearMap from
    tangential E coefficients (V/m) to g=-rhat cross b/mu0 (A/m).
    Both use (grad_Omega Y_lm, rhat cross grad_Omega Y_lm) order.
    Sampled degree/frequency axes broadcast after that component axis;
    trailing experiment axes are supported. Radius is in metres.

    With x=p*radius/alfven_speed, the two admittances are::

        Y_shear = 1/(mu0*alfven_speed)
        Y_fast  = (l/x + k_(l-1)(x)/k_l(x))/(mu0*alfven_speed)

    The decaying fast electric field has r*E_df proportional to
    r*k_l(p*r/v_A), with k_l a modified spherical Bessel function.
    Its ratio is evaluated by the stable degree recurrence, avoiding
    exponentially small or overflowing Bessel values. The loop is
    setup only; applying the map is backend-native multiplication.

    At low frequency Y_fast=l/(mu0*p*radius)+O(p). This is the
    decaying potential field's storage, with g_df=Br/(mu0*(l+1))
    and Br_dot=l*(l+1)*E_df/radius. The shear load remains exact.
    Full frequency dependence has memory in time; substituting 1/dt
    for p is not a time integrator. No exterior state is added here.
    """
    xp = get_array_module(degree, laplace_frequency)
    ell = xp.asarray(degree)
    p = xp.asarray(laplace_frequency, dtype=complex)
    if ell.size == 0 or ell.dtype.kind not in "iu" or not bool(xp.all(ell >= 1)):
        raise ValueError("Tangential spherical modes require positive integer degrees.")
    if not np.isscalar(radius) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Exterior radius must be a finite positive scalar in metres.")
    if not np.isscalar(alfven_speed) or not np.isfinite(alfven_speed) or alfven_speed <= 0:
        raise ValueError("Exterior Alfvén speed must be a finite positive scalar in m/s.")
    if p.size == 0 or not bool(xp.all(xp.isfinite(p) & (p.real > 0))):
        raise ValueError("Laplace frequency must be finite with positive real part.")
    ell, x = xp.broadcast_arrays(ell, p * radius / alfven_speed)
    ratio = xp.ones_like(x)
    selected = xp.zeros_like(x)
    # k_-1=k_0, k_l=k_(l-2)+(2*l-1)*k_(l-1)/x.
    # Transfer only the scalar loop bound at setup, not the fields.
    for n in range(1, int(xp.max(ell)) + 1):
        ratio = x / (2 * n - 1 + x * ratio)
        selected = xp.where(ell == n, ratio, selected)
    diagonal = xp.stack((xp.ones_like(x), ell / x + selected)) / (MU0 * alfven_speed)
    return diagonal_linear_map(
        diagonal.reshape(-1), input_shape=diagonal.shape, output_shape=diagonal.shape
    )


def quasistatic_half_space_response_operators(
    B_ref, mass_density, wavevector, *, boris_speed=None
):
    """Retain the slow exterior's magnetic storage and shear loading.

    The uniform Cartesian geometry and plasma parameters are those of
    :func:`cold_plasma_half_space_admittance`. Every wavevector must be
    nonzero. This is the explicitly selected approximation
    ``abs(p) << v_A*abs(k)``, not a timestep criterion or an automatic
    solver choice. It is not a curved dipole/MAGE boundary.

    Return two LinearMaps, ``magnetic_response, electric_response``,
    with the causal boundary equation::

        g = magnetic_response(b_n) + electric_response(E_t)
        g = -n × b_t / mu0
        b_n_dot = -i (k_x E_y - k_y E_x)

    For k shaped ``(2, *modes)``, b_n has shape ``(*modes,)`` (tesla),
    E_t and g have shape ``(2, *modes)`` (V/m and A/m). A single k
    uses a scalar b_n. Trailing experiment axes are supported.
    b_n is the physical magnetic trace, not an arbitrary exterior
    relaxation state. Its initial value must match the gap's magnetic
    reconstruction; whether it is independent depends on that space.

    With u=k/abs(k), v=(-u_y,u_x), h=B_ref/abs(B_ref), c=h_z,
    t=h_t and w=t-i*c*u, the equations are::

        g = i*v*b_n/mu0 + D*E_t
        D = w*w.adjoint() / (mu0*v_A*abs(c))

    They give Y(p,k)=abs(k)*v*v.T/(mu0*p)+D, the first two terms of
    the exact slow-frequency expansion. D retains oblique coupling
    between gradient and rotational electric fields; it is rank one,
    not an invertible full impedance. No pseudoinverse is implied.

    Per horizontal Fourier mode the stored energy per area is
    ``U=abs(b_n)**2/(2*mu0*abs(k))``. Surface Faraday gives
    ``Re(E_t.adjoint()*g)=U_dot+abs(w.adjoint()*E_t)**2 /
    (mu0*v_A*abs(c))``: magnetic storage plus nonnegative radiation.
    There is no extra fitted damping, history buffer or fluid state.
    General faster responses require the exact kernel's history.
    Accuracy is not uniform near grazing fields. Check individual
    field directions, not only a norm dominated by magnetic storage.

    At k=0 the slow expansion is inapplicable; the exact half-space
    function supplies that distinct, constant response. This factory
    rejects k=0 instead of silently switching physical approximations.
    """
    h, speed, k = _half_space_coefficients(
        B_ref, mass_density, wavevector, boris_speed=boris_speed
    )
    xp = get_array_module(h, k)
    magnitude = xp.linalg.norm(k, axis=0)
    if bool(xp.any(magnitude == 0)):
        raise ValueError("The quasistatic expansion requires nonzero wavevector at every mode.")
    u = k / magnitude
    v = xp.stack((-u[1], u[0]))
    t = h[:2].reshape((2,) + (1,) * magnitude.ndim)
    w = t - 1j * h[2] * u
    magnetic = as_linear_map(
        pointwise_component_map((1j / MU0 * v)[:, None]), input_shape=magnitude.shape
    )
    electric = pointwise_component_map(
        w[:, None] * xp.conjugate(w[None, :]) / (MU0 * speed * xp.abs(h[2]))
    )
    return magnetic, electric


def _half_space_coefficients(B_ref, mass_density, wavevector, *, boris_speed):
    """Validate one uniform plasma and return direction, speed and k."""
    xp = get_array_module(B_ref, mass_density, wavevector)
    B_ref = xp.asarray(B_ref, dtype=float)
    mass_density = xp.asarray(mass_density, dtype=float)
    if B_ref.shape != (3,) or mass_density.ndim != 0:
        raise ValueError("The uniform exterior needs B_ref shaped (3,) and scalar mass_density.")
    B, _, magnetic_scale = _alfven_coefficients(
        B_ref[:, None], mass_density, xp.asarray([[0.0], [0.0], [1.0]]), boris_speed=boris_speed
    )
    k = xp.asarray(wavevector)
    if k.ndim < 1 or k.shape[0] != 2 or xp.iscomplexobj(k):
        raise ValueError("wavevector must be real with shape (2, *modes).")
    k = xp.asarray(k, dtype=float)
    if not bool(xp.all(xp.isfinite(k))):
        raise ValueError("wavevector must be finite.")
    magnitude = xp.linalg.norm(B[:, 0])
    return B[:, 0] / magnitude, magnitude * xp.abs(magnetic_scale[0]), k


def alfven_surface_admittance_operator(
    potential_gradient, B_ref, mass_density, outward_normal, area_weights, *, boris_speed=None
):
    """Map upper-boundary voltage to outward FAC moments.

    ``potential_gradient`` maps voltage coefficients to the surface
    gradient, shaped (3,N) in V/m. ``area_weights`` are physical m².
    B_ref, density, normal and optional Boris inertia follow
    ``alfven_boundary_operators`` and use the same orthonormal frame.
    Potential and gradient must use a common scalar basis Y_k.
    The gradient may come from any declared finite-energy voltage
    functions, not necessarily SH. In particular, an exact current
    response need not have a finite SH voltage expansion.

    Return the weak surface operator for::

        j_out = -div_S(Sigma_A_surface grad_S(voltage-chi))
        Sigma_A_surface = [abs(bhat.n) I_S
                          + bhat_t bhat_t.T/abs(bhat.n)] / (mu0*v_A)

    The output is J_k=integral(Y_k*j_out dS), in amperes, NOT sampled
    current density or ordinary scalar expansion coefficients.
    Thus voltage.T*J is the outward boundary power for chi=0.

    Construct it as ``G_perp.T diag(dS*abs(bhat.n)/(mu0*v_A)) G_perp``.
    G_perp is the surface gradient extended normally so that
    B_ref.G_perp=0. The two oblique factors are reciprocal; replacing
    both by abs(bhat.n) or applying a radial impedance is incorrect.

    This is a scalar FAC/voltage load with curl-free surface E. It
    does not prescribe both electric-vector characteristics or the
    potential magnetic field. Its use requires a separately compatible
    normal-field condition, such as fixed outer Br for the correction.
    That fixed-normal condition is an additional magnetic constraint,
    not a consequence of keeping the external reference unchanged.
    Homogeneous scalar chi does not imply a vanishing incoming vector
    characteristic for arbitrary oblique magnetic traces.
    It is a local radiative approximation, not an exterior transmission
    or reflection model for conjugate ports.

    At grazing fields the potential space must have finite boundary
    energy: bhat_t.grad_S(voltage) must vanish sufficiently rapidly.
    Use quadrature within each crossing patch and enforce that physical
    trace condition in the basis. Exactly tangent quadrature points
    are rejected, not displaced. Unrestricted SH voltage functions
    generally do NOT have a convergent grazing-boundary energy.
    Finite energy defines a weak voltage space, not a pointwise-current
    regularity guarantee: the surface flux may have a jump at grazing,
    contributing a distributional current there. A global weak solve
    includes that interface term; differentiating the two hemispheres
    separately and dropping their flux jump is a different boundary law.
    Omit the constant voltage gauge before inverting this operator.
    """
    gradient = as_linear_map(potential_gradient)
    lift, conductance_weight = alfven_surface_form(
        B_ref, mass_density, outward_normal, area_weights, boris_speed=boris_speed
    )
    xp = get_array_module(lift, *gradient.backend_operands)
    if gradient.output_shape != (3, lift.shape[-1]):
        raise ValueError("potential_gradient must return (3,N) vectors at the boundary points.")
    perpendicular_gradient = pointwise_component_map(lift) @ gradient
    weighted = pointwise_component_map(xp.eye(3)[:, :, None] * conductance_weight)
    return perpendicular_gradient.adjoint() @ weighted @ perpendicular_gradient


def alfven_surface_form(B_ref, mass_density, outward_normal, area_weights, *, boris_speed=None):
    """Return the ideal lift and weighted Alfvén conductance.

    For (3,N) vectors in an orthonormal frame, L extends each
    tangential field perpendicular to B. The weak sheet response
    is L.T w L with w = dS |b.n|/(mu0 v_A). The same factors
    pair voltage gradients and magnetic test currents.
    """
    B_ref, _, magnetic_scale = _alfven_coefficients(
        B_ref, mass_density, outward_normal, boris_speed=boris_speed
    )
    xp = get_array_module(B_ref, area_weights)
    normal = xp.asarray(outward_normal)
    area_weights = xp.asarray(area_weights, dtype=float)
    if area_weights.shape != B_ref.shape[1:] or not bool(
        xp.all(xp.isfinite(area_weights) & (area_weights > 0))
    ):
        raise ValueError("area_weights must contain one positive boundary area per point.")
    B_normal = xp.sum(B_ref * normal, axis=0)
    B_squared = xp.sum(B_ref**2, axis=0)
    # Extend tangential grad(V) to a full gradient perpendicular to B0.
    lift = xp.eye(3)[:, :, None] - normal[:, None] * B_ref[None, :] / B_normal
    speed = xp.sqrt(B_squared) * xp.abs(magnetic_scale)
    conductance_weight = area_weights * xp.abs(B_normal) / (MU0 * speed * xp.sqrt(B_squared))
    return lift, conductance_weight


def dipole_boundary_voltage_embedding(basis):
    """Embed finite-energy dipole boundary voltages in SH coefficients.

    On a sphere centered on an axis-aligned dipole, B_r vanishes at
    theta=90 degrees. A smooth boundary voltage has finite local Alfvén
    energy only if d_theta(V)=0 along this circle. Enforce one exact
    linear constraint per azimuthal Fourier component, rather than
    shifting the equator or truncating small singular values.

    Return a LinearMap from reduced voltage coordinates to the supplied
    SH coefficients. Compose the usual scalar evaluation and surface
    gradient with this embedding; apply its adjoint to current moments.
    No extra basis class or new coefficient normalization is needed.
    The basis must be a mean-free SHBasis in dipole-aligned coordinates.
    The constant voltage gauge is the caller's explicit basis choice.

    Odd equatorial-parity modes are combined, not all deleted: for
    example cos(theta)**3 remains admissible, whereas cos(theta) alone
    does not. This is a conforming *smooth* Galerkin subspace, not a
    claim that the exact weak voltage must be analytic at grazing.
    Nor does every basis vector produce a regular current: for example,
    cos(theta)**2-1/3 has a finite energy but its surface admittance
    flux jumps at the equator. Regular FAC data must be fitted by the
    weak solve; do not impose extra derivative conditions on the basis
    merely to eliminate this flux jump one basis vector at a time.
    Refine the voltage space and quadrature independently.

    The independent trace constraints use a compact Householder null
    space computed once at Kompe's CPU QR boundary. Application remains
    backend-native. This trace construction is specific to a centered
    dipole; do not apply it to an IGRF tangency curve.
    """
    constraints, _, _, _ = _dipole_voltage_trace(basis)
    if constraints.shape[0] == basis.coefficient_count:
        raise ValueError("The selected SH space contains no nonconstant admissible voltage.")
    return null_space_linear_map(np.asarray(constraints))


def _dipole_voltage_trace(basis):
    """Fourier rows of the voltage's theta derivative at the equator."""
    if not isinstance(basis, SHBasis) or np.any(basis.n < 1):
        raise ValueError("Dipole boundary voltages require a mean-free SHBasis.")
    # Nonnegative orders denote cos(m*phi), negative ones sin(m*phi).
    orders = np.concatenate((basis.cosine_order.ravel(), -basis.sine_order.ravel()))
    odd = (basis.n - abs(orders)) % 2 == 1
    constrained_orders = np.unique(orders[odd])
    longitude_count = 2 * basis.max_order + 1
    longitude = np.arange(longitude_count) * 360.0 / longitude_count
    equator = SphericalGrid(theta=np.full(longitude_count, 90.0), phi=longitude)
    derivative = basis.surface_gradient_array(equator)[0]
    xp = get_array_module(derivative)
    phase = xp.asarray(abs(constrained_orders)[:, None] * np.deg2rad(longitude))
    fourier = xp.where(xp.asarray(constrained_orders[:, None] < 0), xp.sin(phase), xp.cos(phase))
    fourier *= xp.asarray(np.where(constrained_orders == 0, 1, 2)[:, None] / longitude_count)
    constraints = fourier @ derivative
    # Parity and Fourier orthogonality are exact, not tolerance tests.
    constraints = xp.where(
        xp.asarray((constrained_orders[:, None] == orders) & odd), constraints, 0
    )
    return constraints, fourier, equator, constrained_orders


def dipole_boundary_induction_operator(normal_basis, voltage_basis, grid, radius):
    """Map prescribed outer Br_dot to a finite-energy surface E.

    Components are spherical (r,theta,phi), with zero radial component.
    Output is in V/m and input in T/s. The tangential field obeys
    -curl_S(E)=Br_dot and E_theta=0 on the dipole's grazing circle.
    This makes its ideal extension E.B0=0 finite at that circle.

    A rotational field alone generally fails the second condition.
    Add a curl-free voltage lifting with the required inhomogeneous
    equatorial derivative. The lifting is chosen area-orthogonal to
    the homogeneous finite-energy voltage gradients. That choice only
    fixes a decomposition: the unknown homogeneous voltage remains
    free, so no physical voltage is suppressed or regularized.
    This is area orthogonality, NOT Alfvén-admittance orthogonality.
    E_part belongs to the prescribed reference normal-field history;
    the outgoing load acts on the fixed-normal correction only.
    Changing this lifting by G*lambda also changes both phi and chi
    by lambda in E_t=-G*phi+E_part and J=Y_A*(phi-chi).

    The voltage basis must contain an odd-equatorial-parity mode for
    each azimuthal order in the prescribed trace. Full SH truncations
    with max_order=max_degree therefore need one EXTRA voltage degree.
    Use explicit bases; missing trace modes are rejected, not dropped.
    The supplied grid must resolve the voltage gradient inner product.
    """
    C, fourier, equator, orders = _dipole_voltage_trace(voltage_basis)
    if not isinstance(normal_basis, SHBasis) or np.any(normal_basis.n < 1):
        raise ValueError("Normal-field induction requires a mean-free SHBasis.")
    normal_orders = np.concatenate(
        (normal_basis.cosine_order.ravel(), -normal_basis.sine_order.ravel())
    )
    trace_modes = (normal_orders != 0) & ((normal_basis.n - abs(normal_orders)) % 2 == 0)
    if not set(-normal_orders[trace_modes]).issubset(set(orders)):
        raise ValueError(
            "The voltage basis needs odd-parity modes for every normal-field trace order; increase its degree/order."
        )
    if not np.isfinite(radius) or radius <= 0 or grid.area_weights is None:
        raise ValueError("Induction requires a positive radius and surface quadrature weights.")
    xp = get_array_module(C)
    N = xp.asarray(normal_basis.n * (normal_basis.n + 1))
    gradient = voltage_basis.surface_gradient_array(grid) / radius
    G = as_linear_map(
        xp.concatenate((xp.zeros((1, grid.size, voltage_basis.coefficient_count)), gradient)),
        input_shape=(voltage_basis.coefficient_count,),
        output_shape=(3, grid.size),
    )
    rotated = normal_basis.rhat_cross_gradient_array(grid) * radius / N
    rotational = as_linear_map(
        xp.concatenate((xp.zeros((1, grid.size, normal_basis.coefficient_count)), rotated)),
        input_shape=(normal_basis.coefficient_count,),
        output_shape=(3, grid.size),
    )
    area = pointwise_component_map(
        xp.eye(3)[:, :, None] * (radius**2 * xp.asarray(grid.area_weights))
    )
    trace = -(radius**2) * (fourier @ normal_basis.surface_gradient_array(equator)[1]) / N

    # Constrained surface Hodge lifting. Homogeneous voltages remain
    # unknowns in the boundary load, not constraints on the forcing.
    gram = (G.adjoint() @ area @ G).to_matrix()
    system = xp.block([[gram, C.T], [C, xp.zeros((C.shape[0], C.shape[0]))]])
    rhs = xp.concatenate(((G.adjoint() @ area @ rotational).to_matrix(), trace))
    potential = synchronize_linalg_result(xp.linalg.solve(system, rhs))[
        : voltage_basis.coefficient_count
    ]
    if not bool(xp.all(xp.isfinite(potential))):
        raise ValueError("The boundary voltage lifting requires a resolved, gauge-free space.")
    return rotational - G @ as_linear_map(potential)


def alfven_reference_operators(
    potential_gradient, B_ref, mass_density, outward_normal, area_weights, *, boris_speed=None
):
    """Separate prescribed reference drive from passive scalar loading.

    Geometry and plasma arguments have the same meaning as in
    ``alfven_surface_admittance_operator``. They define one fixed
    linearization, not the evolving MAGE magnetic perturbation.
    ``potential_gradient`` G uses a gauge-free voltage space with
    finite Alfvén energy. All vectors share its orthonormal frame.

    Return a dictionary of precomputed LinearMaps:

    * ``admittance``: voltage coefficients -> current moments (A).
    * ``current_moments``: b (3,N), tesla -> current moments (A).
    * ``incoming_voltage``: (E,b), shaped (2,3,N), -> chi (volts).
    * ``electric_remainder``: E (3,N) -> the unrepresented tangential
      electric field (3,N), V/m.

    E and b are the prescribed reference's electric field and magnetic
    perturbation relative to the selected fixed background. They need
    not be a pure incident wave. Surface Ampere integration gives
    J_ref=integral(grad(Y).(n cross b_ref)/mu0 dS). A surface-area
    projection gives phi_ref from E_t=-G phi_ref + E_remainder.
    The incoming drive is then::

        chi_ref = phi_ref - solve(Y_A, J_ref)

    Holding this chi fixes the scalar incident coordinate. A correction
    obeys delta_J=Y_A delta_phi, so adding any represented outgoing
    shear wave leaves chi unchanged. The converse is not true for
    arbitrary oblique magnetic traces: this scalar relation does not
    close their vector characteristic or normal magnetic response.
    Its fields are NOT all zero at the boundary.

    The electric remainder is not silently dropped. It includes any
    rotational field needed for the reference's changing normal B,
    and any gradient outside the chosen voltage space. The fixed-normal
    magnetic-energy factory cannot evolve these additional terms.
    This decomposition alone does not make a general MAGE trajectory
    compatible with the gap model or supply its reference-state history.

    All fits and solves occur at setup, without regularization or a
    singular-value cutoff. Application, batches, and adjoints use the
    configured array backend. No provider fields are modified.
    """
    G = as_linear_map(potential_gradient)
    admittance = alfven_surface_admittance_operator(
        G, B_ref, mass_density, outward_normal, area_weights, boris_speed=boris_speed
    )
    xp = get_array_module(*admittance.backend_operands)
    normal = xp.asarray(outward_normal)
    area_weights = xp.asarray(area_weights)
    area = pointwise_component_map(xp.eye(3)[:, :, None] * area_weights)
    tangent = pointwise_component_map(xp.eye(3)[:, :, None] - normal[:, None] * normal[None, :])
    normal_cross = pointwise_component_map(
        xp.cross(normal[:, None, :], xp.eye(3)[:, :, None], axis=0)
    )

    # E_t=-grad(phi)+remainder in the surface-area inner product.
    gradient_work = (G.adjoint() @ area).to_matrix()
    potential = synchronize_linalg_result(
        xp.linalg.solve((G.adjoint() @ area @ G).to_matrix(), -gradient_work)
    )
    current_moments = (1 / MU0) * G.adjoint() @ area @ normal_cross
    current_voltage = synchronize_linalg_result(
        xp.linalg.solve(admittance.to_matrix(), current_moments.to_matrix())
    )
    if not bool(xp.all(xp.isfinite(potential)) & xp.all(xp.isfinite(current_voltage))):
        raise ValueError("Reference projection requires a resolved, gauge-free voltage space.")
    potential = as_linear_map(potential, input_shape=G.output_shape, output_shape=G.input_shape)
    incoming = as_linear_map(
        xp.concatenate((potential.to_matrix(), -current_voltage), axis=1),
        input_shape=(2, *G.output_shape),
        output_shape=G.input_shape,
    )
    return {
        "admittance": admittance,
        "current_moments": current_moments,
        "incoming_voltage": incoming,
        "electric_remainder": tangent + G @ potential,
    }


def _alfven_coefficients(B_ref, mass_density, outward_normal, *, boris_speed):
    """Validate the plasma and compute its transverse wave coefficients.

    Return B_ref, P_perp and sign(B·n)/sqrt(mu0 rho_eff).
    The density includes transverse Boris inertia when requested.
    Both characteristic representations use this same physical setup.
    """
    B_ref, normal, field_direction, magnetic_scale = _alfven_reference(
        B_ref, mass_density, outward_normal, boris_speed=boris_speed
    )
    xp = get_array_module(B_ref)
    B_normal = xp.sum(B_ref * normal, axis=0)
    if bool(xp.any(B_normal == 0)):
        raise ValueError("A tangent B_ref has no incoming/outgoing wave split.")
    transverse = xp.eye(3)[:, :, None] - field_direction[:, None] * field_direction[None, :]
    return B_ref, transverse, xp.sign(B_normal) * magnetic_scale


def _alfven_reference(B_ref, mass_density, outward_normal, *, boris_speed):
    """Return validated B, n, bhat and 1/sqrt(mu0*rho_eff)."""
    xp = get_array_module(B_ref, mass_density, outward_normal)
    B_ref = xp.asarray(B_ref, dtype=float)
    outward_normal = xp.asarray(outward_normal, dtype=float)
    mass_density = xp.asarray(mass_density, dtype=float)
    if B_ref.ndim != 2 or B_ref.shape[0] != 3:
        raise ValueError("B_ref must have shape (3, N).")
    if outward_normal.shape != B_ref.shape:
        raise ValueError("outward_normal must have the same (3, N) shape as B_ref.")
    if mass_density.ndim != 0 and mass_density.shape != B_ref.shape[1:]:
        raise ValueError("mass_density must be scalar or have shape (N,).")
    if bool(xp.any(~xp.isfinite(mass_density) | (mass_density <= 0))):
        raise ValueError("mass_density must be finite and strictly positive.")
    B_squared = xp.sum(B_ref**2, axis=0)
    if bool(xp.any(~xp.isfinite(B_squared) | (B_squared == 0))):
        raise ValueError("B_ref must be finite and nonzero at every point.")
    if not bool(xp.allclose(xp.sum(outward_normal**2, axis=0), 1, rtol=1e-6, atol=0)):
        raise ValueError("outward_normal must contain finite unit vectors.")
    rho_eff = mass_density
    if boris_speed is not None:
        boris_speed = xp.asarray(boris_speed, dtype=float)
        if boris_speed.ndim != 0 or not bool(xp.isfinite(boris_speed) & (boris_speed > 0)):
            raise ValueError("boris_speed must be a finite, strictly positive scalar.")
        rho_eff = rho_eff + B_squared / (MU0 * boris_speed**2)

    field_direction = B_ref / xp.sqrt(B_squared)
    return B_ref, outward_normal, field_direction, 1 / xp.sqrt(MU0 * rho_eff)
