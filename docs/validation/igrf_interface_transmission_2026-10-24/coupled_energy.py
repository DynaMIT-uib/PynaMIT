"""Complete magnetic energy in the independent boundary/current state.

This is the preparation step for H xdot + W x = -f(t), with
x = (FAC/sheet amplitudes, lower free scalar, upper free scalar).
Only fixed geometry and numerical integration operators are prepared.
Neither boundary potential is statically eliminated during evolution.

The source Poisson, full scalar self-energy and harmonic continuation
may use different integration grids. Exact knot insertion connects
their scalar spaces; it does not fit, smooth or change a physical trace.
The supplied forms must use the same physical field-line charts.
"""

import numpy as np
from experiments.igrf.spectral_energy import (
    magnetic_coordinate_operator,
    magnetic_energy_operator,
    scalar_harmonic_operator,
    source_scalar_operator,
)
from kompe.math import take_linear_map
from scripts.tools.check_igrf_currents import INNER, OUTER
from surface_resolvent import potential_self_operator, scalar_refinement_operator


def assemble_energy(
    boundaries,
    scalars,
    auxiliary_forms,
    harmonic_forms,
    harmonics,
    currents,
    radial_blocks,
    *,
    toroidal,
    resolvent_order,
    rtol,
    harmonic_method,
):
    """Return H and its inspectable harmonic reconstruction map Q.

    Boundary pairs are ordered (lower, upper). ``boundaries`` retain
    factored source Poisson inverses, NOT boundary-load factors.
    ``scalars`` are the independent physical free-potential trials.
    ``auxiliary_forms`` integrate the complete scalar self energies;
    ``harmonic_forms`` integrate their SH continuation on separately
    resolved quadrature. Both auxiliary spaces must contain the source
    and free scalar trials, with equal degree and nested actual knots.

    ``currents`` maps the same FAC/sheet coordinates to Chebyshev
    coefficients of (jr, t*jcf, t*jdf), t=sqrt(R-r). ``radial_blocks``
    contain the corresponding solid-harmonic/current energy integrals.
    ``toroidal`` is a full-gap energy map on CURRENT coordinates, with
    all volume/sheet cross terms. None explicitly keeps the harmonic
    toroidal approximation instead; no automatic selection is made.

    chi = psi_DF_lower(alpha) + chi_free_lower
    U   = psi_DF_upper(alpha) - chi_free_upper
    H   = H_chi_full + H_U_full + Q* (R-D_chi-D_U) Q,
    with the toroidal sector replaced if supplied. The particular
    current field's upper scalar is subtracted inside R, exactly once.
    All physical current/potential and lower/upper cross terms remain.

    H integrates |b|^2 over the gap plus lower ball, without 1/(2*mu0).
    Shapes, raw adjoints and batches come from the numerical maps; no
    dense full-state matrix, rank truncation or correction is formed.
    Integration and solver errors still require independent controls.
    """
    source_maps = [source_scalar_operator(b)[0] for b in boundaries]
    scalar_free = [np.setdiff1d(np.arange(np.prod(form.shape)), form.fixed) for form in scalars]
    nc = currents.shape[1]
    sizes = [nc, *(len(indices) for indices in scalar_free)]
    offsets = np.r_[0, np.cumsum(sizes)]
    selectors = [
        take_linear_map((int(offsets[-1]),), np.arange(start, stop))
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    alpha, lower, upper = selectors
    self_forms, tied_harmonics, free_harmonics = [], [], []
    for is_upper, (boundary, scalar, auxiliary, projection, source, independent) in enumerate(
        zip(
            boundaries,
            scalars,
            auxiliary_forms,
            harmonic_forms,
            source_maps,
            (lower, upper),
            strict=True,
        )
    ):
        radius, sign = (OUTER, -1) if is_upper else (INNER, 1)
        S, energy_free = potential_self_operator(
            auxiliary, radius, upper=bool(is_upper), order=resolvent_order, rtol=rtol
        )
        Es, _ = scalar_refinement_operator(boundary.form, auxiliary, energy_free)
        Ef, _ = scalar_refinement_operator(scalar, auxiliary, energy_free)
        total_trace = Es @ source @ alpha + sign * (Ef @ independent)
        self_forms.append(total_trace.adjoint() @ S @ total_trace)

        # Integrate the SAME traces on the SH observer's grid. The
        # boundary-work quadrature need not resolve this harmonic band.
        P, projection_free = scalar_harmonic_operator(
            projection, harmonics, radius=radius, method=harmonic_method
        )
        Ps, _ = scalar_refinement_operator(boundary.form, projection, projection_free)
        Pf, _ = scalar_refinement_operator(scalar, projection, projection_free)
        tied_harmonics.append(P @ Ps @ source)
        free_harmonics.append(P @ Pf)

    Q = magnetic_coordinate_operator(
        currents, tied_harmonics[0], free_harmonics[0], tied_harmonics[1], free_harmonics[1]
    )
    full_toroidal = None if toroidal is None else alpha.adjoint() @ toroidal @ alpha
    H = magnetic_energy_operator(
        np.asarray(harmonics.n), radial_blocks, Q, *self_forms, full_toroidal=full_toroidal
    )
    return H, Q
