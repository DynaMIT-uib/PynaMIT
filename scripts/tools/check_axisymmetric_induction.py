"""Boundary-first Faraday reconstruction in an axisymmetric dipole.

This is an independent closure experiment, not a Simulation mode. The
boundary electric fields determine a magnetic RATE, without fitting it
to the evolving current basis or solving the magnetic-work equation.

Axisymmetry separates the calculation:
* Surface Faraday fixes both normal rates. Their harmonic continuation
  is the potential magnetic rate; its induction gives E_phi everywhere.
* E=-Omega*grad(psi) in the meridional plane. The endpoint difference
  fixes F_dot through the exact dipole ribbon inductance, with
  b_phi_dot=F_dot/(r*sin(theta)). No radial stepping is needed.

The azimuthal boundary field still has an explicit SH approximation.
Its endpoint remainder must converge; it is NOT silently subtracted
from the prescribed boundary data. Current rates are evaluated as
functions of flux, not projected to a current basis. Values on the axis,
the separating field line and the zero-length equatorial line require
limits and are deliberately outside this off-interface experiment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import get_array_module
from scipy.linalg import qr, solve_triangular
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def axisymmetric_boundary_induction(
    basis,
    inner_electric,
    outer_electric,
    *,
    inner_radius,
    outer_radius,
    dipole_moment,
    quadrature_order,
):
    """Return normal-rate coefficients and an evaluator of (E, B_dot).

    The two electric callbacks take colatitudes in radians and return
    physical spherical arrays (3,N,...), in V/m, on their respective
    surfaces. They must be ideal relative to the fixed dipole. Trailing
    axes may carry experiments or histories. Both normal rates point
    radially outward from Earth and have shape (2,Nsh,...) in T/s.

    The evaluator takes (theta,radius), broadcasting to flat points.
    It returns (3,N,...) arrays in V/m and T/s. E follows BOTH endpoint
    laws, not transport using an already-fitted magnetic rate.

    Assume regular polar E_phi, no magnetic monopole, and a mean-free
    axisymmetric SH basis. Quadrature and normal degree are independent
    controls. Closure is local away from interfaces: this function does
    not establish a weak junction solution or define a time integrator.
    """
    a, R, M = inner_radius, outer_radius, dipole_moment
    if not (0 < a < R < np.inf and np.isfinite(M) and M != 0):
        raise ValueError("Use finite increasing gap radii and a nonzero dipole moment.")
    if basis.max_order != 0 or not basis.omits_constant_mode():
        raise ValueError("This experiment requires a mean-free axisymmetric SH basis.")
    if quadrature_order <= basis.max_degree:
        raise ValueError("Resolve the normal basis with an independent Gaussian quadrature.")
    xp = get_array_module()
    n = xp.asarray(basis.n)

    def boundary_components(theta, radius, electric):
        # In axisymmetry grad(psi) and e_phi span the ideal electric
        # plane. Reject a parallel input rather than projecting it away.
        E = xp.asarray(electric(theta))
        sine, cosine = xp.sin(theta), xp.cos(theta)
        trailing = (1,) * (E.ndim - 2)
        direction = xp.stack((2 * cosine, sine, xp.zeros_like(theta)))
        parallel = xp.einsum("cp,cp...->p...", direction, E)
        scale = xp.linalg.norm(direction, axis=0).reshape((-1,) + trailing)
        scale = scale * xp.linalg.norm(E, axis=0)
        if bool(xp.any(abs(parallel) > 128 * xp.finfo(E.dtype).eps * scale)):
            raise ValueError("The prescribed boundary E must satisfy E dot B0 = 0.")
        grad_psi = M / radius**2 * xp.stack((-(sine**2), 2 * sine * cosine))
        norm = xp.sum(grad_psi**2, axis=0).reshape((-1,) + trailing)
        omega = -xp.einsum("cp,cp...->p...", grad_psi, E[:2]) / norm
        return omega, E[2]

    mu, weights = roots_legendre(quadrature_order)
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=np.zeros_like(mu))
    theta = xp.deg2rad(xp.asarray(grid.theta))
    Y = basis.scalar_evaluation_array(grid)
    gradient = basis.surface_gradient_array(grid)[0]
    weights = xp.asarray(2 * np.pi * weights)
    norms = xp.einsum("pn,p,pn->n", Y, weights, Y)
    # Integrate surface Faraday by parts, retaining the actual E_phi.
    # For regular polar fields the boundary term vanishes. There is
    # no fit, pseudoinverse or singular-value cutoff in this projection.
    normal_rates = []
    for radius, electric in ((a, inner_electric), (R, outer_electric)):
        _, E_phi = boundary_components(theta, radius, electric)
        rate = xp.einsum("pn,p,p...->n...", gradient, weights, E_phi)
        normal_rates.append(rate / (radius * norms).reshape((-1,) + (1,) * (rate.ndim - 1)))
    normal_rate = xp.stack(normal_rates)
    trailing = (1,) * (normal_rate.ndim - 2)
    inner = normal_rate[0]
    outer = normal_rate[1]
    inward = (a / R) ** (n - 1)
    outward = (a / R) ** (n + 2)
    denominator = (1 - inward * outward).reshape((-1,) + trailing)
    regular = (outer - outward.reshape((-1,) + trailing) * inner) / denominator
    irregular = (inner - inward.reshape((-1,) + trailing) * outer) / denominator

    def fields(theta, radius):
        """Evaluate the magnetic rate and ideal electric field."""
        theta, radius = xp.broadcast_arrays(xp.asarray(theta), xp.asarray(radius))
        theta, radius = theta.ravel(), radius.ravel()
        sine, cosine = xp.sin(theta), xp.cos(theta)
        f = a / radius * sine**2
        if bool(xp.any((theta <= 0) | (theta >= xp.pi) | (radius < a) | (radius > R) | (f >= 1))):
            raise ValueError("Evaluate inside the gap, off the axis and zero-length line.")
        if bool(xp.any(f == a / R)):
            raise ValueError("The separating line requires one-sided limits.")
        cap = f < a / R
        mu_I = xp.sqrt(1 - f)
        mu_start = xp.where(cap & (cosine < 0), -mu_I, mu_I)
        omega_start, _ = boundary_components(xp.arccos(mu_start), a, inner_electric)
        # Evaluate only actual upper crossings, not fictitious upper
        # endpoints of closed lines. Restore the original point order.
        parts, indices, separations = [], [], []
        for is_cap, selected, boundary in (
            (False, ~cap, inner_electric),
            (True, cap, outer_electric),
        ):
            index = xp.flatnonzero(selected)
            if not index.size:
                continue
            if not is_cap:
                end_mu = -mu_I[index]
                separation = 2 * mu_I[index]
                end_radius = a
            else:
                sign = xp.where(cosine[index] < 0, -1, 1)
                end_mu = sign * xp.sqrt(1 - R / a * f[index])
                # Rationalize the small difference at the polar end.
                separation = sign * (R / a - 1) * f[index] / (mu_I[index] + abs(end_mu))
                end_radius = R
            omega_end, _ = boundary_components(xp.arccos(end_mu), end_radius, boundary)
            parts.append(omega_end)
            indices.append(index)
            separations.append(separation)
        restore = xp.argsort(xp.concatenate(indices))
        omega_end = xp.concatenate(parts)[restore]
        delta_mu = xp.concatenate(separations)[restore]
        # J=(a/f)^2*(mu_start-mu_end)/M is signed with the path.
        F_rate = (omega_end - omega_start) * (M * f**2 / (a**2 * delta_mu)).reshape(
            (-1,) + trailing
        )
        omega = omega_start + F_rate * (a**2 / (M * f**2) * (mu_start - cosine)).reshape(
            (-1,) + trailing
        )
        grad_psi = M / radius**2 * xp.stack((-(sine**2), 2 * sine * cosine))
        meridional_E = -grad_psi.reshape((2, -1) + trailing) * omega

        points = SphericalGrid(theta=xp.rad2deg(theta), phi=xp.zeros_like(theta))
        Y = basis.scalar_evaluation_array(points, persist=False)
        G = basis.surface_gradient_array(points, persist=False)[0]
        reg = (radius[:, None] / R) ** (n - 1)
        irr = (a / radius[:, None]) ** (n + 2)
        poloidal_rate = xp.stack(
            (
                xp.einsum("pn,n...->p...", Y * reg, regular)
                + xp.einsum("pn,n...->p...", Y * irr, irregular),
                xp.einsum("pn,n...->p...", G * reg / n, regular)
                - xp.einsum("pn,n...->p...", G * irr / (n + 1), irregular),
            )
        )
        E_phi = xp.einsum("pn,n...->p...", G * reg / (n * (n + 1)), regular)
        E_phi += xp.einsum("pn,n...->p...", G * irr / (n * (n + 1)), irregular)
        E_phi *= radius.reshape((-1,) + trailing)
        B_phi_rate = F_rate / (radius * sine).reshape((-1,) + trailing)
        return xp.concatenate((meridional_E, E_phi[None])), xp.concatenate(
            (poloidal_rate, B_phi_rate[None])
        )

    return normal_rate, fields


def axisymmetric_grazing_field(theta, radius, *, inner_radius, outer_radius):
    """Return the field per tesla of a cap-antisymmetric current mode.

    F=a*beta*(f/f_c)*sign(cos(theta))*1_cap, b=F*grad(phi).
    It is solenoidal and field-aligned-current carrying in the gap.
    The two separating half-sheets have opposite strengths. At the
    upper grazing circle b_phi jumps; its surface curl has a line
    contribution to j_r. Total current, including the sheets/line,
    balances. The integrable cap currents alone do not balance.

    This is a candidate weak magnetic mode, NOT a production change
    or a claim that its singular boundary current is acceptable for
    every exterior model. Its boundary work and magnetic energy are
    finite for the chosen degenerate local load. One-sided limits are
    required on its jump; no sheet width is supplied.
    """
    xp = get_array_module(theta, radius)
    theta, radius = xp.broadcast_arrays(xp.asarray(theta), xp.asarray(radius))
    a, R = inner_radius, outer_radius
    f, fc = a / radius * xp.sin(theta) ** 2, a / R
    if bool(xp.any(f == fc)):
        raise ValueError("The grazing current sheet requires one-sided field limits.")
    b_phi = xp.where(f < fc, xp.sign(xp.cos(theta)) * (a / radius) ** 2 * xp.sin(theta) / fc, 0)
    return xp.stack((xp.zeros_like(b_phi), xp.zeros_like(b_phi), b_phi))


def grazing_current_energy(currents, *, quadrature_order):
    """Return cross energy with volume currents and exact self energy.

    The additional axisymmetric field is orthogonal to all potential
    fields, nonzero Fourier orders, and the paired junction field.
    Integrate its cross terms with the zero-normal current space in
    flux coordinates; J supplies the exact radial integral. This
    retains cross energy rather than treating the new mode as an
    independent scalar inductance.
    """
    xp = get_array_module()
    a, R = currents.inner_radius, currents.outer_radius
    z, w = roots_legendre(quadrature_order)
    u, du = (z + 1) / 2, w / 2
    fc = a / R
    mu = np.sqrt(1 - fc * (1 - u * u))
    theta = np.r_[np.arccos(mu), np.arccos(-mu)]
    count = 2 * currents.max_order + 1
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(theta), count),
        phi=np.tile(np.arange(count) * 360 / count, theta.size),
    )
    field = currents.toroidal_field_operator(
        grid, a, quadrature_order=quadrature_order
    ).to_array()[2]
    mean = xp.mean(field.reshape(theta.size, count, -1), axis=1)
    weight = xp.asarray(np.tile((R / a - 1) / (mu + u) * 2 * fc * u * du, 2))
    grazing = axisymmetric_grazing_field(xp.asarray(theta), a, inner_radius=a, outer_radius=R)[2]
    cross = 2 * xp.pi * a**3 / MU0 * xp.einsum("pk,p,p->k", mean, weight, grazing)
    c = np.sqrt(1 - fc)
    self_energy = 8 * xp.pi * a * a * R / (3 * MU0) * c * c / (1 + c)
    return cross, self_energy


def grazing_current_audit(degrees=(2, 4, 8, 16), *, quadrature_order=128):
    """Measure the current-space obstruction for a pure Hall response.

    Start from the smooth magnetic potential u=u1*cos(theta), v=0,
    F=0. The actual sheet law has nonzero Pedersen and Hall terms;
    the upper load is zero because the upper tangential B is zero.
    Normal Faraday is EXACTLY degree one. Endpoint induction produces
    opposite nonzero cap limits of F_dot at the grazing circle.

    Compare old/enriched magnetic-rate reconstructions in the exact
    torsional energy norm. These QR projections are diagnostics, NOT
    equation-residual fits or proposed evolution operators. Report
    off-training-grid errors and the independently known trace jump.
    SciPy QR and report serialization are explicit CPU boundaries.
    """
    xp = get_array_module()
    a, R, M, u1 = 6.5e6, 13e6, 8e15, 0.4e-9
    etaP, etaH = 0.10, 0.06
    fc, c = a / R, np.sqrt(1 - a / R)

    def sheet(theta):
        sine, cosine = xp.sin(theta), xp.cos(theta)
        D = xp.sqrt(1 + 3 * cosine * cosine)
        K_phi = u1 * sine / MU0
        return xp.stack((-etaH * sine / D * K_phi, etaH * 2 * cosine / D * K_phi, etaP * K_phi))

    def upper(theta):
        return xp.zeros((3, theta.size))

    normal, fields = axisymmetric_boundary_induction(
        SHBasis(1, 0),
        sheet,
        upper,
        inner_radius=a,
        outer_radius=R,
        dipole_moment=M,
        quadrature_order=12,
    )
    # Exact nonzero limit, with no extrapolation from near-grazing data.
    cap_F_rate = etaH * u1 * fc**2 / (MU0 * c * np.sqrt(1 + 3 * c * c))

    def samples(order):
        z, w = roots_legendre(order)
        u, du = (z + 1) / 2, w / 2
        cap_f, closed_mu = fc * (1 - u * u), c * u
        cap_mu = np.sqrt(1 - cap_f)
        # B_phi(a)=F/(a*sqrt(f)); these weights are its exact
        # volume energy up to the common factor 2*pi*a^3/mu0.
        cap_weight = (R / a - 1) / (cap_mu + u) * 2 * fc * u * du
        closed_weight = 4 * closed_mu**2 / (1 - closed_mu**2) * c * du
        mu = np.r_[cap_mu, closed_mu, -cap_mu]
        theta = np.arccos(mu)
        weights = np.r_[cap_weight, closed_weight, cap_weight]
        grid = SphericalGrid(theta=np.rad2deg(theta), phi=np.zeros_like(theta))
        target = np.asarray(fields(xp.asarray(theta), a)[1][2])
        return grid, theta, weights, target

    training = samples(quadrature_order)
    checking = samples(quadrature_order + 17)
    results = []
    for degree in degrees:
        currents = DipoleCurrentBasis(degree, 0, inner_radius=a, outer_radius=R, dipole_moment=M)
        spaces = []
        for grid, theta, _weights, _target in (training, checking):
            current = np.asarray(
                currents.toroidal_field_operator(
                    grid, a, quadrature_order=quadrature_order
                ).to_array()[2]
            )
            # Existing junction: F=a*beta on closed lines, zero on caps.
            paired = np.where(np.sin(theta) ** 2 > fc, 1 / np.sin(theta), 0)
            grazing = np.asarray(
                axisymmetric_grazing_field(xp.asarray(theta), a, inner_radius=a, outer_radius=R)[2]
            )
            spaces.append(np.column_stack((current, paired, grazing)))
        row = {"degree": degree}
        for name, extra in (("paired_junction", False), ("independent_half_sheets", True)):
            train = spaces[0] if extra else spaces[0][:, :-1]
            check = spaces[1] if extra else spaces[1][:, :-1]
            sqrt_weight = np.sqrt(training[2])
            Q, T = qr(sqrt_weight[:, None] * train, mode="economic")
            coeff = solve_triangular(T, Q.T @ (sqrt_weight * training[3]))
            error = check @ coeff - checking[3]
            row[name] = {
                "state_count": int(coeff.size),
                "magnetic_rate_relative_energy_error": float(
                    np.sqrt(
                        np.sum(checking[2] * error**2) / np.sum(checking[2] * checking[3] ** 2)
                    )
                ),
                "grazing_F_rate_jump_T_m_s": float(2 * a * coeff[-1]) if extra else 0.0,
            }
        results.append(row)
    return {
        "meaning": "Boundary-first axisymmetric rate audit, not a converged evolution or MAGE validation",
        "geometry": {"inner_radius_m": a, "outer_radius_m": R, "dipole_moment_T_m3": M},
        "normal_rate_T_s": np.asarray(normal).tolist(),
        "required_grazing_F_rate_jump_T_m_s": float(2 * cap_F_rate),
        "quadrature_order": quadrature_order,
        "cases": results,
    }


def main(argv=None):
    """Save a reproducible independent boundary/current-space audit."""
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--degrees", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--quadrature-order", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = grazing_current_audit(args.degrees, quadrature_order=args.quadrature_order)
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(text + "\n")
    print(text)
    return report


if __name__ == "__main__":
    main()
