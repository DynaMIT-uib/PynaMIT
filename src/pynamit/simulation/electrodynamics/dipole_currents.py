"""Integrable currents on connected dipole field-line regions."""

import operator
from itertools import islice

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import (
    LinearMap,
    as_linear_map,
    get_array_module,
    null_space_linear_map,
    pointwise_component_map,
    take_linear_map,
)
from scipy.special import roots_legendre


def _dipole_energy_quadrature(shell_edges, max_order, angular_order, radial_order):
    """Split positive volume quadrature at connectivity and shell edges.

    The radial coordinate c=sqrt(1-r/R) resolves the closing band's
    apex. Cap latitude uses its upper-footpoint cosine u; closed
    latitude uses mu=cos(theta). Return (r,dr,solid-angle grid).
    """
    edges = np.asarray(shell_edges)
    R = edges[-1]
    nodes, weights = roots_legendre(angular_order)
    radial_nodes, radial_weights = roots_legendre(radial_order)
    lower, upper = np.sqrt(1 - edges[1:] / R), np.sqrt(1 - edges[:-1] / R)
    c = (lower[:, None] + upper[:, None] + (upper - lower)[:, None] * radial_nodes) / 2
    dc = (upper - lower)[:, None] * radial_weights / 2
    u, du = (nodes + 1) / 2, weights / 2
    longitude_count = 2 * max_order + 1
    phi = np.arange(longitude_count) * 360 / longitude_count
    for separator, radial_weight in zip(c.ravel(), dc.ravel(), strict=True):
        fraction = 1 - separator**2
        radius = R * fraction
        cap_mu = np.sqrt(separator**2 + fraction * u**2)
        cap_weight = fraction * u / cap_mu * du
        mu = np.r_[-cap_mu, separator * nodes, cap_mu]
        weight = np.r_[cap_weight, separator * weights, cap_weight]
        shape = (mu.size, longitude_count)
        grid = SphericalGrid(
            theta=np.broadcast_to(np.rad2deg(np.arccos(mu))[:, None], shape),
            phi=np.broadcast_to(phi, shape),
            area_weights=np.broadcast_to(weight[:, None] * 2 * np.pi / longitude_count, shape),
        )
        yield radius, 2 * R * separator * radial_weight, grid


class DipoleCurrentBasis:
    """Flux polynomials and Fourier modes for j=alpha*B0.

    f=a*sin(theta)^2/r is constant on a dipole line. Three regions
    carry independent expansions: closed lines, northern cap, southern
    cap. Only closed lines share alpha between hemispheres. Closed
    modes use f^(abs(m)/2)*sqrt(2*k+1)*P_k(z(f))*cos(m*phi), or its
    sine phase, with z mapping [a/R,1] to [-1,1]. Cap modes use
    f^(abs(m)/2)*sqrt(2*k+abs(m)+1)*P_k^(abs(m),0)(2*u-1)/u,
    where u=sqrt(1-f*R/a) is the upper
    footpoint's absolute cosine. Thus upper normal current is regular
    even when alpha has an integrable 1/u limit: jr=alpha*Br.
    The polar factor gives regular longitude modes on the axis.

    Closed Legendre polynomials are orthonormal in d[(f-a/R)/(1-a/R)].
    Cap Jacobi polynomials are orthonormal in (1-u)^abs(m) du. This
    measure removes the polar degeneracy of the f^(abs(m)/2) factor;
    the remaining upper radial-current weight (1+u)^abs(m) is bounded.
    Both are invertible polynomial coordinate choices, not restrictions
    of the current space or magnetic-energy regularization.
    Cap integration uses
    df=-2*(a/R)*u*du, cancelling 1/u analytically, without a cutoff.
    Volume current need not have a finite L2 norm. Compare magnetic
    fields, integrated currents and explicitly off-interface probes.

    Coordinates have magnetic units beta=mu0*M/a^2*alpha. One compact
    orthonormal embedding balances the integrable volume currents,
    equating the two constant, axisymmetric cap integrals. All other
    polynomial/Fourier coordinates are retained. There is no degree
    selection, regularization, or implicit coupling of the cap states.

    This defines the evolving current space, independently of the SH
    and radial resolutions used to reconstruct its magnetic field.
    A separating delta-current sheet is NOT a finite alpha mode; it
    remains a separate magnetic contribution in DipoleGap.

    The cap balance applies to these integrable volume currents. It
    does not cover unpaired separating half-sheets whose limiting
    upper trace carries a grazing current line. Boundary-first Hall
    induction can require that wider weak space; the independent
    axisymmetric audit documents this finite-space restriction.
    """

    coordinate_convention = "orthonormal-jacobi-v1"

    def __init__(self, degree, max_order, *, inner_radius, outer_radius, dipole_moment):
        self.degree, self.max_order = operator.index(degree), operator.index(max_order)
        if self.degree < 0 or self.max_order < 0:
            raise ValueError("Current degree and longitude order must be nonnegative.")
        self.inner_radius, self.outer_radius = float(inner_radius), float(outer_radius)
        self.dipole_moment = float(dipole_moment)
        if not (0 < self.inner_radius < self.outer_radius < np.inf):
            raise ValueError("Use finite increasing positive radii.")
        if not np.isfinite(self.dipole_moment) or self.dipole_moment == 0:
            raise ValueError("The signed dipole moment must be finite and nonzero.")
        self.orders = np.r_[np.arange(max_order + 1), -np.arange(1, max_order + 1)]
        self.orders.flags.writeable = False
        self.raw_shape = (3, self.orders.size, degree + 1)
        balance = np.zeros(self.raw_shape)
        balance[1, 0, 0], balance[2, 0, 0] = 1, -1
        self.embedding = null_space_linear_map(balance.reshape(1, -1))
        self.coefficient_count = self.embedding.shape[1]

    def _polynomial_values(self, z, m):
        """Yield normalized Jacobi modes; order zero is Legendre.

        Broadcast z and the nonnegative integer Fourier order(s) m.
        Iterating degree lets field integrals contract each polynomial
        without storing a latitude-by-quadrature-by-order-by-degree
        array. Point evaluation uses exactly the same recurrence.
        """
        xp = get_array_module(z)
        z = xp.asarray(z)
        previous = xp.ones_like(z) * (m + 1) ** 0.5
        yield previous
        if self.degree == 0:
            return
        current = (m + 3) ** 0.5 * ((m + 2) * z + m) / 2
        yield current
        # Recurrence coefficients depend only on integer labels.
        for k in range(1, self.degree):
            denominator = 2 * (k + 1) * (k + m + 1)
            ratio = ((2 * k + m + 3) / (2 * k + m + 1)) ** 0.5
            slope = ratio * (2 * k + m + 1) * (2 * k + m + 2) / denominator
            offset = ratio * (2 * k + m + 1) * m**2 / (denominator * (2 * k + m))
            before = (
                2
                * k
                * (k + m)
                * (2 * k + m + 2)
                / (denominator * (2 * k + m))
                * ((2 * k + m + 3) / (2 * k + m - 1)) ** 0.5
            )
            previous, current = current, (slope * z + offset) * current - before * previous
            yield current

    def _polynomials(self, z, *, cap=False):
        """Evaluate modes with trailing order/degree or degree axes."""
        xp = get_array_module(z)
        blocks = [
            xp.stack(tuple(self._polynomial_values(z, m)), axis=-1)
            for m in (range(self.max_order + 1) if cap else (0,))
        ]
        return xp.stack(blocks, axis=-2) if cap else blocks[0]

    def alpha_operator(self, grid, radii):
        """Evaluate alpha in A/(T m²) from magnetic coordinates in T."""
        xp = get_array_module(radii)
        radii = xp.broadcast_to(xp.asarray(radii).reshape(-1), (grid.size,))
        if bool(
            xp.any(~xp.isfinite(radii) | (radii < self.inner_radius) | (radii > self.outer_radius))
        ):
            raise ValueError("Evaluation radii must lie within the gap.")
        colatitude = xp.asarray(grid.theta)
        theta, phi = xp.deg2rad(colatitude), xp.deg2rad(xp.asarray(grid.phi))
        sine = xp.where((colatitude == 0) | (colatitude == 180), 0, xp.sin(theta))
        flux = self.inner_radius / radii * sine**2
        fc = self.inner_radius / self.outer_radius
        # Retain u=abs(cos(theta)) at r=R without subtracting sin²
        # from one. Closed points do not belong to the cap chart.
        u_squared = (radii - self.outer_radius + self.outer_radius * xp.cos(theta) ** 2) / radii
        if bool(
            xp.any(
                (u_squared == 0) | ((radii == self.outer_radius) & (xp.asarray(grid.theta) == 90))
            )
        ):
            raise ValueError("A grazing current needs a one-sided or integrated trace.")
        closed = u_squared < 0
        u = xp.sqrt(xp.where(closed, 1, u_squared))
        masks = (closed, ~closed & (theta <= xp.pi / 2), ~closed & (theta > xp.pi / 2))
        orders = xp.asarray(abs(self.orders))
        angle = phi[:, None] * orders
        phase = xp.where(xp.asarray(self.orders < 0), xp.sin(angle), xp.cos(angle))
        phase *= flux[:, None] ** (orders[None] / 2)
        polynomials = (
            self._polynomials(2 * (flux - fc) / (1 - fc) - 1)[:, None],
            self._polynomials(2 * u - 1, cap=True)[:, orders] / u[:, None, None],
        )
        values = xp.concatenate(
            [
                xp.where(
                    mask[:, None, None], polynomials[0 if region == 0 else 1] * phase[..., None], 0
                ).reshape(grid.size, -1)
                for region, mask in enumerate(masks)
            ],
            axis=-1,
        )
        return (self.inner_radius**2 / (MU0 * self.dipole_moment)) * (
            as_linear_map(values) @ self.embedding
        )

    def current_operator(self, grid, radii):
        """Evaluate spherical (jr,jtheta,jphi), in A/m² per tesla."""
        xp = get_array_module(radii)
        alpha = self.alpha_operator(grid, radii).to_array()
        colatitude = xp.asarray(grid.theta)
        theta = xp.deg2rad(colatitude)
        sine = xp.where((colatitude == 0) | (colatitude == 180), 0, xp.sin(theta))
        B0 = (
            self.dipole_moment
            / xp.asarray(radii).reshape(-1) ** 3
            * xp.stack((2 * xp.cos(theta), sine, xp.zeros_like(theta)))
        )
        field = B0[..., None] * alpha[None]
        return as_linear_map(field, input_shape=(self.coefficient_count,))

    def toroidal_field_operator(self, grid, radii, *, quadrature_order):
        """Integrate radial current without an angular bandlimit.

        Return spherical (Br,Btheta,Bphi) in tesla per magnetic current
        coordinate. At each actual radius, solve
        Delta_Omega T = mu0*r*jr, then b_T = rhat cross grad_Omega T.
        The Fourier Green function integrates each latitude region
        directly. In the caps its source measure cancels 1/u exactly;
        the finite magnetic cusp is not fitted by spherical harmonics.
        No radial interpolation, smoothing or new states are needed.

        For m>0 and x=cos(theta), the homogeneous solutions are
        h_L=((1+x)/(1-x))**(m/2), h_R=1/h_L, with Green function
        -h_L(min(x,t))*h_R(max(x,t))/(2*m). The polar source factor
        cancels its singular denominators. Evaluate bounded ratios
        instead of constructing either singular homogeneous solution.
        The m=0 field uses the enclosed radial current and the existing
        net-current constraint. Both pole limits and the upper grazing
        circle are finite and can be evaluated without offsets.

        quadrature_order is a minimum; polynomial closed-region
        integrals are exact. Nonpolynomial cap integrals still require
        quadrature convergence. The result is an ordinary LinearMap
        prepared once, with arbitrary trailing experiment axes.
        """
        order = operator.index(quadrature_order)
        if order < 1:
            raise ValueError("quadrature_order must be positive.")
        order = max(order, (self.max_order + 2 * self.degree + 3) // 2)
        nodes, weights = roots_legendre(order)
        xp = get_array_module(radii)
        radii = xp.broadcast_to(xp.asarray(radii).reshape(-1), (grid.size,))
        if bool(
            xp.any(~xp.isfinite(radii) | (radii < self.inner_radius) | (radii > self.outer_radius))
        ):
            raise ValueError("Evaluation radii must lie within the gap.")
        # The latitude Green integrals do not depend on longitude.
        # Reuse exact (r,theta) pairs, then restore the original points
        # before multiplying by their Fourier phases.
        coordinates, inverse = xp.unique(
            xp.stack((radii, xp.asarray(grid.theta)), axis=1), axis=0, return_inverse=True
        )
        radii, colatitude = coordinates[:, 0], coordinates[:, 1]
        theta, phi = xp.deg2rad(colatitude), xp.deg2rad(xp.asarray(grid.phi))
        pole = (colatitude == 0) | (colatitude == 180)
        x, sine = xp.cos(theta), xp.where(pole, 0, xp.sin(theta))
        radial_fraction = radii / self.outer_radius
        separator = xp.sqrt(1 - radial_fraction)
        flux_scale = self.inner_radius / radii
        fc = self.inner_radius / self.outer_radius
        u_squared = (radii - self.outer_radius + self.outer_radius * x**2) / radii
        u = xp.sqrt(xp.where(u_squared > 0, u_squared, 0))
        north_u, south_u = xp.where(x > 0, u, 0), xp.where(x < 0, u, 0)
        closed_x = xp.minimum(xp.maximum(x, -separator), separator)
        zeros, ones = xp.zeros_like(x), xp.ones_like(x)
        # For each region, split its source integral at the target x.
        # Southern cap mu decreases with u, so its intervals reverse.
        intervals = (
            ((-separator, closed_x), (closed_x, separator)),
            ((zeros, north_u), (north_u, ones)),
            ((south_u, ones), (zeros, south_u)),
        )
        modes = np.arange(self.max_order + 1)[:, None, None]
        integrals = []
        for region, halves in enumerate(intervals):
            pair = []
            for side, (lower, upper) in enumerate(halves):
                coordinate = (lower[:, None] + upper[:, None]) / 2
                coordinate = coordinate + (upper - lower)[:, None] * xp.asarray(nodes) / 2
                measure = (upper - lower)[:, None] * xp.asarray(weights) / 2
                if region == 0:
                    mu = coordinate
                    flux = flux_scale[:, None] * (1 - mu**2)
                    z = 2 * (flux - fc) / (1 - fc) - 1
                    measure = measure * mu
                else:
                    sign = 1 if region == 1 else -1
                    mu = sign * xp.sqrt(
                        1 - radial_fraction[:, None] + radial_fraction[:, None] * coordinate**2
                    )
                    z = 2 * coordinate - 1
                    # mu*dmu/u = +/- (r/R) du, including orientation.
                    measure = measure * (sign * radial_fraction[:, None])
                sign = 1 if side == 0 else -1
                denominator = 1 + sign * x
                # At the opposite pole this half interval is empty;
                # use its exact zero integral, not a shifted pole.
                denominator = xp.where(denominator == 0, 1, denominator)
                ratio = (1 + sign * mu) / denominator[:, None]
                # Closed Legendre modes are shared by Fourier orders;
                # cap Jacobi modes depend on m. Contract bounded degree
                # blocks to limit memory without one JAX call per mode.
                kernel = measure[None] * ratio[None] ** modes
                polynomials = self._polynomial_values(z[None], modes if region else 0)
                moments = []
                while block := tuple(islice(polynomials, 8)):
                    moments.append(xp.einsum("mpq,mpqk->pmk", kernel, xp.stack(block, axis=-1)))
                pair.append(xp.concatenate(moments, axis=-1))
            integrals.append(pair)
        left, right = (xp.stack([region[side] for region in integrals], axis=1) for side in (0, 1))
        orders = xp.asarray(abs(self.orders))
        left, right = left[:, :, orders], right[:, :, orders]
        scale = (
            (self.inner_radius / radii)[:, None] ** 2
            * flux_scale[:, None] ** (orders / 2)
            * sine[:, None] ** xp.maximum(orders - 1, 0)
        )
        theta_amplitude = (left + right) * scale[:, None, :, None]
        phi_amplitude = -(left - right) * scale[:, None, :, None]
        # Axisymmetric Ampere circulation, measured from the nearer
        # pole to avoid subtracting two almost equal total currents.
        enclosed = xp.where(x[:, None, None] >= 0, right[:, :, 0, :], -left[:, :, 0, :])
        axisymmetric = (2 * (self.inner_radius / radii) ** 2 / xp.where(pole, 1, sine))[
            :, None, None
        ] * enclosed
        axisymmetric = xp.where(pole[:, None, None], 0, axisymmetric)
        phi_amplitude = xp.concatenate((axisymmetric[:, :, None], phi_amplitude[:, :, 1:]), axis=2)
        angle = phi[:, None] * orders
        phase = xp.where(xp.asarray(self.orders < 0), xp.sin(angle), xp.cos(angle))
        derivative_phase = xp.where(xp.asarray(self.orders < 0), xp.cos(angle), -xp.sin(angle))
        theta_field = theta_amplitude[inverse] * derivative_phase[:, None, :, None]
        phi_field = phi_amplitude[inverse] * phase[:, None, :, None]
        theta_field = theta_field.reshape(grid.size, -1)
        phi_field = phi_field.reshape(grid.size, -1)
        field = xp.stack((xp.zeros_like(theta_field), theta_field, phi_field))
        # Contract the one-constraint Householder map on the raw
        # coefficient axis, without materializing its dense nullspace.
        field = xp.moveaxis(self.embedding.adjoint()(xp.moveaxis(field, -1, 0)), 0, -1)
        return as_linear_map(field, input_shape=(self.coefficient_count,))

    def toroidal_energy_matrix(self, shell_edges, *, radial_order, quadrature_order):
        """Integrate the untruncated toroidal field's magnetic energy.

        Return H with energy beta.H.beta/2, in joules. Latitude
        quadrature uses cap u and closed-region cos(theta); Fourier
        products are integrated exactly. Latitude uses at least
        degree+max_order+2 nodes per region; radial quadrature uses
        radial_order apex-cosine nodes per supplied shell. No volume
        field arrays or interpolation tables are retained.
        Geometry and Gaussian rules are CPU setup; field evaluation
        and matrix contractions use the configured array backend.
        """
        edges = np.asarray(shell_edges, dtype=float)
        if (
            edges.ndim != 1
            or edges.size < 2
            or not np.all(np.isfinite(edges))
            or np.any(np.diff(edges) <= 0)
            or edges[0] != self.inner_radius
            or edges[-1] != self.outer_radius
        ):
            raise ValueError("Shell edges must span the gap in increasing order.")
        radial_order, quadrature_order = map(operator.index, (radial_order, quadrature_order))
        if min(radial_order, quadrature_order) < 1:
            raise ValueError("Quadrature orders must be positive.")
        angular_order = max(quadrature_order, self.degree + self.max_order + 2)
        xp = get_array_module()
        metric = xp.zeros((self.coefficient_count, self.coefficient_count))
        for radius, radial_weight, grid in _dipole_energy_quadrature(
            edges, self.max_order, angular_order, radial_order
        ):
            field = self.toroidal_field_operator(
                grid, radius, quadrature_order=quadrature_order
            ).to_array()[1:]
            volume = radius**2 * radial_weight / MU0 * xp.asarray(grid.area_weights)
            weighted = (xp.sqrt(volume)[None, :, None] * field).reshape(-1, self.coefficient_count)
            metric = metric + weighted.T @ weighted
        return metric

    def projection_operator(self, basis, radii, *, component, quadrature_order):
        """Project one current component into SH at specified radii.

        component='radial' returns jr coefficients; 'divergence_free'
        returns j_df coefficients for j_df*rhat cross grad_Omega Y.
        Both outputs have shape (Nradii,Nsh) and units A/m². Supply
        midpoint radii for the poloidal magnetic reconstruction. A
        radial SH projection is available for inspection or explicit
        comparison, but the direct toroidal field does not need it.

        Longitude integration is analytic. Latitude quadrature is split
        at physical connectivity boundaries. quadrature_order is a
        minimum; closed-region polynomial products require at least
        ceil((L+M+2*degree+2)/2) Gaussian nodes. Nonpolynomial cap
        integrals still need convergence checks. For horizontal DF
        moments, the constant cap-endpoint numerator is integrated
        analytically, retaining its logarithmic growth near grazing.
        The nonaxisymmetric horizontal-current projection is undefined
        at the outer sphere:
        its generic 1/u grazing trace has a divergent surface integral.
        Axisymmetric horizontal divergence-free current is exactly zero.

        Geometry and Gaussian nodes are CPU setup; numerical arrays
        and the returned map use the configured backend.
        Retain only matching longitude moments. A gather and tensor
        contraction apply them without storing exact-zero couplings
        between unrelated Fourier phases. Materialization remains an
        explicit operation on the returned LinearMap.
        """
        if not isinstance(basis, SHBasis) or not basis.omits_constant_mode():
            raise ValueError("Use a mean-free SH magnetic basis.")
        if basis.max_order < self.max_order:
            raise ValueError("The magnetic basis must retain every current longitude order.")
        if component not in ("radial", "divergence_free"):
            raise ValueError("component must be 'radial' or 'divergence_free'.")
        radial = component == "radial"
        radii = np.atleast_1d(np.asarray(radii, dtype=float))
        if (
            radii.ndim != 1
            or not radii.size
            or np.any(
                ~np.isfinite(radii) | (radii < self.inner_radius) | (radii > self.outer_radius)
            )
        ):
            raise ValueError("Projection radii must lie within the gap.")
        if not radial and self.max_order and np.any(radii == self.outer_radius):
            raise ValueError(
                "The divergence-free cap-current trace is not integrable at outer_radius."
            )
        order = operator.index(quadrature_order)
        if order < 1:
            raise ValueError("quadrature_order must be positive.")
        xp = get_array_module()
        if not radial and self.max_order == 0:
            return as_linear_map(
                xp.zeros((radii.size, basis.coefficient_count, self.coefficient_count)),
                input_shape=(self.coefficient_count,),
            )
        exact_order = (basis.max_degree + self.max_order + 2 * self.degree + 3) // 2
        nodes, weights = roots_legendre(max(order, exact_order))
        N = xp.asarray(basis.n * (basis.n + 1))
        norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / N
        cosine_columns = {pair: i for i, pair in enumerate(basis.cosine_index_pairs)}
        columns = [cosine_columns[(n, m)] for n, m in zip(basis.n, basis.m, strict=True)]
        order_columns = [
            np.flatnonzero(basis.cosine_order.ravel() == m) for m in range(basis.max_order + 1)
        ]
        # Latitude moments depend on |m|, not on the real Fourier
        # phase. Integrate only matching orders, then restore SH order
        # and apply the analytic cosine/sine factors below.
        moment_rows = np.argsort(np.concatenate(order_columns))[columns]
        signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
        resolved = abs(signed) <= self.max_order
        phase_columns = np.array(
            [
                list(self.orders).index(int(order if radial else -order)) if keep else 0
                for order, keep in zip(signed, resolved, strict=True)
            ]
        )
        if radial:
            factor = 2 * xp.asarray(resolved * np.where(signed == 0, 2 * np.pi, np.pi))
            denominator = norms
        else:
            factor = xp.asarray(resolved * np.pi * signed)
            denominator = norms * N
        fc = self.inner_radius / self.outer_radius
        if not radial:
            endpoint_values = (
                fc ** (xp.asarray(abs(signed))[:, None] / 2)
                * self._polynomials(xp.asarray(-1.0), cap=True)[
                    xp.asarray(np.minimum(abs(signed), self.max_order))
                ]
            )
        rows = []
        for radius in radii:
            blocks = []
            limit = self.inner_radius / radius
            for region in range(3):
                lower, upper = (fc, limit) if region == 0 else (0, min(fc, limit))
                if lower >= upper:
                    blocks.append(xp.zeros((basis.coefficient_count, self.degree + 1)))
                    continue
                if region == 0:
                    lo, hi = np.sqrt(1 - upper / limit), np.sqrt(1 - lower / limit)
                    mu = (hi + lo + (hi - lo) * nodes) / 2
                    weight = (hi - lo) * weights / 2
                    mu, weight = np.r_[mu, -mu], np.tile(weight, 2)
                    flux = limit * (1 - mu**2)
                    z = 2 * (flux - fc) / (1 - fc) - 1
                    weight *= mu if radial else 1
                else:
                    u = (nodes + 1) / 2
                    flux = fc * (1 - u**2)
                    fraction = radius / self.outer_radius
                    grazing = np.sqrt((self.outer_radius - radius) / self.outer_radius)
                    mu = np.sqrt(grazing**2 + fraction * u**2)
                    # dmu/u = fc/(limit*mu) du. The extra signed
                    # mu in jr cancels this denominator exactly.
                    weight = (
                        fraction * weights / 2 * ((1 if region == 1 else -1) if radial else 1 / mu)
                    )
                    z = 2 * u - 1
                    if region == 2:
                        mu = -mu
                grid = SphericalGrid(theta=np.rad2deg(np.arccos(mu)), phi=0)
                Y = basis.scalar_evaluation_array(grid, persist=False)
                polynomials = self._polynomials(xp.asarray(z), cap=region != 0)
                flux, weight = xp.asarray(flux), xp.asarray(weight)
                moments = []
                for m, selected in enumerate(order_columns):
                    if m > self.max_order or (m == 0 and not radial):
                        moments.append(xp.zeros((selected.size, self.degree + 1)))
                        continue
                    values = polynomials[:, m] if region else polynomials
                    weighted = (weight * flux ** (m / 2))[:, None] * values
                    moments.append(Y[:, selected].T @ weighted)
                integral = xp.concatenate(moments, axis=0)[moment_rows]
                if region and not radial:
                    # rho*integral_0^1 du/sqrt(c²+rho*u²)
                    # = sqrt(rho)*asinh(sqrt(rho)/c). Subtract the
                    # numerator at u=0 before numerical integration;
                    # its logarithmic part is known exactly.
                    endpoint_grid = SphericalGrid(
                        theta=np.rad2deg(np.arccos(grazing if region == 1 else -grazing)), phi=0
                    )
                    endpoint_Y = basis.scalar_evaluation_array(endpoint_grid, persist=False)[
                        0, columns
                    ]
                    exact_weight = xp.sqrt(fraction) * xp.arcsinh(xp.sqrt(fraction) / grazing)
                    integral = integral + (
                        endpoint_Y[:, None] * endpoint_values * (exact_weight - xp.sum(weight))
                    )
                integral = integral * factor[:, None] * (self.inner_radius**2 / (MU0 * radius**3))
                blocks.append(integral / denominator[:, None])
            rows.append(xp.stack(blocks))
        # SH mode is the pointwise axis; region/polynomial are the
        # input components and radius is the output component.
        compact = xp.stack(rows)
        moments = pointwise_component_map(
            compact.transpose(0, 1, 3, 2).reshape(
                radii.size, 3 * (self.degree + 1), basis.coefficient_count
            )
        )
        indices = np.arange(np.prod(self.raw_shape)).reshape(self.raw_shape)
        indices = indices[:, phase_columns, :].transpose(0, 2, 1).ravel()
        phases = take_linear_map((np.prod(self.raw_shape),), indices)
        projection = (
            moments @ as_linear_map(phases, output_shape=moments.input_shape) @ self.embedding
        )

        def dense_array(array):
            # Scatter each matching phase directly into the requested
            # matrix. Applying the factored map to a full identity
            # would expand every repeated SH gather for every input.
            size = radii.size * basis.coefficient_count
            columns = indices.reshape(3, self.degree + 1, basis.coefficient_count)
            columns = columns.transpose(2, 0, 1).reshape(basis.coefficient_count, -1)
            columns = array.tile(array.asarray(columns), (radii.size, 1))
            row = array.arange(size)[:, None]
            values = array.asarray(compact).transpose(0, 2, 1, 3).reshape(size, -1)
            raw = array.zeros((size, np.prod(self.raw_shape)), dtype=values.dtype)
            if hasattr(raw, "at"):
                raw = raw.at[row, columns].set(values)
            else:
                raw[row, columns] = values
            return self.embedding.rmatmat(raw.T).T

        return LinearMap(
            shape=projection.shape,
            dtype=projection.dtype,
            matvec=projection.matvec,
            rmatvec=projection.rmatvec,
            matmat=projection.matmat,
            rmatmat=projection.rmatmat,
            input_shape=projection.input_shape,
            output_shape=projection.output_shape,
            backend_operands=projection.backend_operands,
            dense_array=dense_array,
        )
