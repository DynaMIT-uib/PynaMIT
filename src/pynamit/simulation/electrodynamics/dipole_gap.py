"""Magnetic state and boundary work in a centered dipole gap."""

from functools import cached_property

import numpy as np
from kompe import SHBasis, SolidHarmonicOperators, SphericalGrid
from kompe.constants import MU0
from kompe.math import (
    as_linear_map,
    diagonal_linear_map,
    get_array_module,
    identity_linear_map,
    null_space_linear_map,
    pointwise_component_map,
    synchronize_linalg_result,
    take_linear_map,
)
from kompe.math.backend import immutable_array
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.alfven import (
    alfven_reference_operators,
    dipole_boundary_induction_operator,
    dipole_boundary_voltage_embedding,
)
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.dipole_junction import (
    junction_coupled_energy_matrix,
    junction_cross_energy,
    junction_current_field_operator,
    junction_energy_metric,
    junction_potential_coefficients,
)
from pynamit.simulation.electrodynamics.field_line_induction import (
    dipole_current_projection_operators,
    dipole_segment_current_operator,
)
from pynamit.simulation.electrodynamics.gap_field import (
    _shell_poloidal_weights,
    gap_boundary_field_operator,
    gap_current_energy_matrix,
    gap_radial_current_field_operator,
    gap_shell_current_field_operator,
)
from pynamit.simulation.electrodynamics.magnetic_energy import magnetic_energy_evolution_operators


def _axisymmetric_mean_alpha(segments, flux, southern):
    """Map segment alpha to (1/f)*integral_0^f alpha(f') df'.

    There is one longitude patch. North/south share the closed-line
    coefficients; the global net-current constraint makes their
    integrals agree there. At f=0 use the exact first-patch limit.
    """
    xp = get_array_module(flux, segments["flux_edges"])
    edges = xp.asarray(segments["flux_edges"])
    flux, southern = xp.asarray(flux).reshape(-1), xp.asarray(southern).reshape(-1)
    covered = xp.clip(flux[:, None] - edges[:-1], 0, xp.diff(edges))
    polar = flux == 0
    weights = covered / xp.where(polar, 1, flux)[:, None]
    weights = xp.where(polar[:, None], xp.arange(edges.size - 1) == 0, weights)
    weights = xp.stack(
        (xp.where(southern[:, None], 0, weights), xp.where(southern[:, None], weights, 0)), axis=1
    )
    select = take_linear_map((segments["psi"].size,), segments["segment_indices"].reshape(-1))
    return as_linear_map(weights.reshape(flux.size, -1)) @ select


def _axisymmetric_current_energy(segments, alpha, *, order, include_junction_current=False):
    """Exact radial integral of the torsional field's energy metric.

    With I(f)=integral_0^f alpha df, b_phi=mu0*M*I/(a*r*sin(theta)).
    A branch contributes
      H = 2*pi*mu0*M²/a * integral (mu_I-mu_end)*(I/f)² df.
    Gauss integration in endpoint cosine resolves the square-root
    apex behavior. No magnetic SH truncation or radial cells enter.
    An optional final coordinate adds F=a*beta*H(f-a/R). Its energy
    and ALL cross terms use the same continuous-field integral.
    """
    xp = get_array_module(*alpha.backend_operands)
    edges = xp.asarray(segments["flux_edges"])
    a, R, M = (segments[key] for key in ("inner_radius", "outer_radius", "dipole_moment"))
    closed = edges[:-1] >= a / R
    limit = xp.where(closed, 1, a / R)
    lower = xp.sqrt((limit - edges[1:]) / limit)
    upper = xp.sqrt((limit - edges[:-1]) / limit)
    nodes, weights = (xp.asarray(value) for value in roots_legendre(order))
    cosine = (upper[:, None] + lower[:, None] + (upper - lower)[:, None] * nodes) / 2
    flux = limit[:, None] * (1 - cosine**2)
    df = limit[:, None] * cosine * (upper - lower)[:, None] * weights
    mu_I = xp.sqrt(1 - flux)
    distance = xp.where(closed[:, None], cosine, flux * (R / a - 1) / (mu_I + cosine))
    weight = xp.tile((2 * xp.pi * MU0 * M**2 / a * distance * df).reshape(-1), 2)
    flux = flux.reshape(-1)
    mean = (
        _axisymmetric_mean_alpha(
            segments, xp.tile(flux, 2), xp.repeat(xp.asarray([False, True]), flux.size)
        )
        @ alpha
    )
    values = mean.to_matrix()
    if include_junction_current:
        jump = xp.where(flux > a / R, a**2 / (MU0 * M * flux), 0)
        values = xp.concatenate((values, xp.tile(jump, 2)[:, None]), axis=1)
    return values.T @ (weight[:, None] * values)


class DipoleGap:
    """Assemble a dipole magnetic space and its boundary work.

    ``outer_normal='prescribed'`` retains the controlled scalar-load
    experiment. Prescribing
    Br at the outer sphere fixes the correction's normal field as
    well; keeping a MAGE reference unchanged does not imply that
    constraint. The scalar FAC load is a separate boundary assumption.
    ``outer_normal='dynamic'`` instead appends outer Br coefficients
    to the state, retaining their magnetic energy and all cross terms.
    Use ``impedance_evolution_operators`` for a full tangential E/B
    boundary. This is a chosen termination, not an exact transparent
    exterior; it adds neither exterior volume states nor memory.

    Centered-dipole coordinates (r,theta,phi) use metres and degrees.
    currents is a DipoleCurrentBasis or comes from dipole_gap_segments;
    basis is mean-free SH;
    grid supplies spherical quadrature with solid-angle area_weights.
    shell_edges spans the gap. Both quadrature orders are explicit.
    current_field_basis optionally supplies a finer, auxiliary SH
    expansion for the volume-current field. It adds no state variables.
    The normal-field space uses basis; the junction's auxiliary
    poloidal space contains both magnetic bases. The scalar
    prescribed-normal load uses voltage_basis. Refine these separately.

    Optional inner_normal_embedding and outer_normal_embedding map
    independent normal-state coordinates into this SH basis. They
    select a Galerkin trial space, not an equilibrium constraint:
    both amplitudes still evolve. Potential continuation, sheet
    current, cross energies and volume induction use the same maps.
    The outer embedding is only used with outer_normal='dynamic'.
    inner_Br_operator and outer_Br_operator always return SH
    coefficients, even when the normal state is not stored in SH.

    The dynamic state x concatenates inner normal coordinates and
    reduced current coordinates beta, all in tesla, followed by optional
    junction coordinates and (in dynamic mode) outer normal coordinates.
    Normal coordinates are SH coefficients unless an embedding is given.
    The current normalization
    is beta=mu0*M/RI²*alpha before the zero-net-current embedding, where
    j=alpha*B0. The signed M retains dipole polarity. alpha_operator
    evaluates per-segment alpha, in A/(T m²), for the patch basis only.
    current_operator(grid,radii) evaluates the prescribed volume j for
    either representation. A DipoleCurrentBasis separates polynomial
    current resolution from the magnetic approximation. Its toroidal
    field is evaluated directly by a Fourier Green integral, without
    projecting the grazing current into SH or interpolating it radially.
    The remaining poloidal current field uses the SH/radial expansion.
    Its horizontal DF curl error contributes a precomputed
    volume_induction operator C: induction uses H+C, while H alone
    remains the magnetic energy. No new evolving state is introduced.

    With include_junction_current=True, Fourier current coordinates add
    F=a*beta_sheet(phi)*H(f-a/R), f=a*sin(theta)^2/r. The primitive
    field F*grad(phi) has the exact field-aligned current-sheet jump.
    For nonzero longitude orders an exact toroidal field and a
    finite-SH poloidal field retain div(B)=0 and the sheet jump.
    Only the horizontal DF current has an unresolved angular tail.
    junction_orders lists cosine
    orders 0..M followed by sine orders -1..-M. alpha_operator reports
    only volume current; junction_amplitude_operator returns the sheet
    amplitudes in tesla. No finite alpha is assigned to a delta current.
    Use boundary quadrature split at the footprint and patch edges.

    The same junction field supplies every boundary/interior evaluation
    and its energy. Its auxiliary poloidal degree includes all retained
    normal and volume-current magnetic modes. The unresolved DF tail
    is therefore orthogonal to every retained radial magnetic field;
    it contributes no additional volume-induction rows. This is a
    controlled current approximation, not exact local field alignment.
    The m=0 sheet is elementary and exact everywhere off its jump.

    Closed segments share alpha between hemispheres. The volume
    currents balance globally, and the paired junction contributes
    zero net current separately. A compact QR null space imposes
    that volume balance, not regularization. This finite space does
    not include independently terminating half-sheets with a grazing
    current line; general Hall induction can require them. Outer Br
    has its own potential continuation,
    either prescribed separately or included in the dynamic state.

    Geometry and current projections are prepared once. The space is
    approximate: refine segment, SH, radial and quadrature resolutions
    independently and check force-free and ribbon residuals. Energy
    passivity alone is not a local convergence certificate.

    A single longitude patch is axisymmetric. Its current field is
    evaluated directly from the flux integral of alpha, with exact
    curl(b)=mu0*alpha*B0 away from the optional current sheet, and
    div(b)=0 everywhere. The sheet's magnetic jump retains its separate
    distributional current. No magnetic harmonics truncate this field;
    the energy uses the same field. General
    Longitude-dependent patch currents retain the SH approximation.
    radial_current and horizontal_current are SH coefficient maps for
    that approximation; they are None for the exact axisymmetric field.
    With DipoleCurrentBasis, radial_current is also None: no redundant
    SH projection of the directly integrated radial current is stored.

    Both upper loads are algebraic and memoryless: no exterior
    state is evolved. Independent termination omits remote return and
    does not have the smooth short-connector limit of adjacent closed
    lines. Even a regular initial current can develop a separating
    current sheet. Check field and integrated-current convergence;
    a narrowing FAC peak is not a resolved physical current density.
    The Hall-free torsional benchmark admits this weak limit, but does
    not validate general curved evolution. See boundary_response.rst.
    """

    def __init__(
        self,
        currents,
        basis,
        grid,
        shell_edges,
        *,
        current_quadrature_order,
        radial_quadrature_order,
        voltage_basis=None,
        current_field_basis=None,
        include_junction_current=False,
        outer_normal="prescribed",
        inner_normal_embedding=None,
        outer_normal_embedding=None,
    ):
        if outer_normal not in ("prescribed", "dynamic"):
            raise ValueError("outer_normal must be 'prescribed' or 'dynamic'.")
        if outer_normal == "dynamic" and voltage_basis is not None:
            raise ValueError("A dynamic outer normal field does not use a scalar voltage_basis.")
        if outer_normal == "prescribed" and outer_normal_embedding is not None:
            raise ValueError("Prescribed outer Br uses the full SH coefficient space.")
        self.outer_normal = outer_normal
        if not isinstance(basis, SHBasis) or not basis.omits_constant_mode():
            raise ValueError("DipoleGap requires a mean-free SHBasis.")
        if not isinstance(include_junction_current, (bool, np.bool_)):
            raise TypeError("include_junction_current must be a boolean.")
        self.current_basis = currents if isinstance(currents, DipoleCurrentBasis) else None
        self.segments = (
            None
            if self.current_basis is not None
            else {name: immutable_array(value) for name, value in currents.items()}
        )
        segments = self.segments
        self.basis, self.grid = basis, grid
        count = basis.coefficient_count
        self.inner_normal_embedding, self.outer_normal_embedding = (
            identity_linear_map((count,)) if value is None else as_linear_map(value)
            for value in (inner_normal_embedding, outer_normal_embedding)
        )
        for embedding in (self.inner_normal_embedding, self.outer_normal_embedding):
            if (
                embedding.output_shape != (count,)
                or len(embedding.input_shape) != 1
                or not 0 < embedding.shape[1] <= count
            ):
                raise ValueError(
                    "Normal embeddings must map independent coordinates to SH coefficients."
                )
        self.current_field_basis = basis if current_field_basis is None else current_field_basis
        if (
            not isinstance(self.current_field_basis, SHBasis)
            or not self.current_field_basis.omits_constant_mode()
        ):
            raise ValueError("The current-field expansion requires a mean-free SHBasis.")
        # The junction poloidal field and volume-work pairing must
        # retain every normal and volume-current radial-field mode.
        self._integration_basis = SHBasis(
            max(basis.max_degree, self.current_field_basis.max_degree),
            max(basis.max_order, self.current_field_basis.max_order),
        )
        for source in (basis, self.current_field_basis):
            if source.signature == self._integration_basis.signature:
                # Identical harmonics must not retain duplicate grid
                # evaluations in separate in-memory basis caches.
                self._integration_basis = source
                break
        self.shell_edges = immutable_array(shell_edges)
        if self.current_basis is not None:
            self.inner_radius = self.current_basis.inner_radius
            self.outer_radius = self.current_basis.outer_radius
            self.dipole_moment = self.current_basis.dipole_moment
        else:
            self.inner_radius = float(segments["inner_radius"])
            self.outer_radius = float(segments["outer_radius"])
            self.dipole_moment = float(segments["dipole_moment"])
        edges = self.shell_edges
        if (
            edges.ndim != 1
            or edges.size < 2
            or not np.all(np.isfinite(edges))
            or np.any(np.diff(edges) <= 0)
            or edges[0] != self.inner_radius
            or edges[-1] != self.outer_radius
        ):
            raise ValueError("shell_edges must increase from inner_radius to outer_radius.")
        self.solid_harmonics = SolidHarmonicOperators(basis)
        self.current_field_harmonics = (
            self.solid_harmonics
            if self.current_field_basis is basis
            else SolidHarmonicOperators(self.current_field_basis)
        )
        if grid.area_weights is None or np.any(grid.area_weights <= 0):
            raise ValueError("The gap grid requires positive solid-angle quadrature weights.")

        # beta has magnetic units; this scale is NOT state whitening.
        alpha = None
        if self.current_basis is None:
            embedding = null_space_linear_map(
                np.asarray(segments["current_balance_weights"])[None]
            )
            alpha = (self.inner_radius**2 / (MU0 * self.dipole_moment)) * embedding
        self._alpha = alpha
        self._axisymmetric = self.current_basis is None and segments["longitude_edges"].size == 2
        self.current_quadrature_order = current_quadrature_order
        self.junction_orders = immutable_array(
            np.r_[0, np.arange(1, basis.max_order + 1), -np.arange(1, basis.max_order + 1)]
            if include_junction_current
            else np.empty(0, dtype=int)
        )
        axisymmetric_junction = include_junction_current and basis.max_order == 0
        # The analytic axisymmetric field needs neither SH current
        # coefficients nor radial interpolation. Retain those maps
        # only for the general reconstruction that actually uses them.
        self.radial_current = self.horizontal_current = None
        if self.current_basis is not None:
            self.horizontal_current = self.current_basis.projection_operator(
                self.current_field_basis,
                (edges[:-1] + edges[1:]) / 2,
                component="divergence_free",
                quadrature_order=current_quadrature_order,
            )
        elif not self._axisymmetric:
            radial, horizontal = dipole_current_projection_operators(
                self.segments,
                self.current_field_basis,
                shell_edges=self.shell_edges,
                quadrature_order=current_quadrature_order,
            )
            self.radial_current = radial @ alpha
            self.horizontal_current = horizontal @ alpha
        count = basis.coefficient_count
        current_count = (
            self.current_basis.coefficient_count
            if self.current_basis is not None
            else alpha.shape[1]
        )
        junction_count = self.junction_orders.size
        inner_count = self.inner_normal_embedding.shape[1]
        outer_count = self.outer_normal_embedding.shape[1]
        inner_current_count = inner_count + current_count + junction_count
        self.state_shape = (
            inner_current_count + (outer_count if outer_normal == "dynamic" else 0),
        )
        self.inner_normal_coordinates = take_linear_map(self.state_shape, np.arange(inner_count))
        self.outer_normal_coordinates = (
            take_linear_map(self.state_shape, np.arange(inner_current_count, self.state_shape[0]))
            if outer_normal == "dynamic"
            else None
        )
        self.inner_Br_operator = self.inner_normal_embedding @ self.inner_normal_coordinates
        self.outer_Br_operator = (
            self.outer_normal_embedding @ self.outer_normal_coordinates
            if self.outer_normal_coordinates is not None
            else None
        )
        self.volume_current_coordinates = take_linear_map(
            self.state_shape, np.arange(inner_count, inner_count + current_count)
        )
        self.alpha_operator = (
            alpha @ self.volume_current_coordinates if alpha is not None else None
        )
        self.junction_amplitude_operator = (
            take_linear_map(
                self.state_shape, np.arange(inner_count + current_count, inner_current_count)
            )
            if include_junction_current
            else None
        )

        xp = get_array_module()
        self._inner_trace = take_linear_map((2, count), 0, axis=0).adjoint()
        self._outer_trace = take_linear_map((2, count), 1, axis=0).adjoint()
        a, R = self.inner_radius, self.outer_radius
        n = xp.asarray(basis.n)
        # Integral |grad Y|² = n(n+1)*integral |Y|². Kompe supplies
        # the exact gradient RMS for either SH normalization.
        norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
        C = (2 * n + 1) / (n * (n + 1) * (1 - (a / R) ** (2 * n + 1)))
        radial_metric = a**3 * C * norms / MU0

        # Potential fields are energy-orthogonal to fields with zero
        # normal trace on both spheres. Integrate SH sectors by angular
        # orthogonality; the connected basis supplies its untruncated
        # toroidal field's energy separately.
        if self.current_basis is not None and include_junction_current:
            # Integrate the actual combined field. Separate self/cross
            # quadratures can lose positivity for canceling currents.
            current_metric = junction_coupled_energy_matrix(
                self.current_basis,
                self.current_field_basis,
                self.horizontal_current,
                self._integration_basis,
                self.junction_orders,
                self.shell_edges,
                quadrature_order=current_quadrature_order,
                radial_order=radial_quadrature_order,
            )
        else:
            current_metric = (
                _axisymmetric_current_energy(
                    self.segments,
                    alpha,
                    order=current_quadrature_order,
                    include_junction_current=axisymmetric_junction,
                )
                if self._axisymmetric
                else gap_current_energy_matrix(
                    self.current_field_basis,
                    self.radial_current,
                    self.horizontal_current,
                    self.shell_edges,
                    order=radial_quadrature_order,
                )
            )
            if self.current_basis is not None:
                current_metric += self.current_basis.toroidal_energy_matrix(
                    self.shell_edges,
                    quadrature_order=current_quadrature_order,
                    radial_order=radial_quadrature_order,
                )
            if include_junction_current and not (axisymmetric_junction and self._axisymmetric):
                junction_metric = junction_energy_metric(
                    self._integration_basis,
                    self.junction_orders,
                    inner_radius=a,
                    outer_radius=R,
                    quadrature_order=current_quadrature_order,
                )
                cross = junction_cross_energy(
                    self._volume_current_field_operator,
                    self.current_field_basis,
                    self.junction_orders,
                    self.shell_edges,
                    quadrature_order=radial_quadrature_order,
                )
                current_metric = xp.block(
                    [[current_metric, cross], [cross.T, junction_metric.to_matrix()]]
                )
        # Under-resolved fields and poorly conditioned coordinates can
        # both produce numerically unresolved magnetic directions.
        # Reject at machine rank; never discard or damp those states.
        eigenvalues = xp.linalg.eigvalsh(current_metric)
        rank_roundoff = (
            self.state_shape[0]
            * xp.finfo(current_metric.dtype).eps
            * xp.maximum(xp.max(radial_metric), eigenvalues[-1])
        )
        if not bool(xp.all(xp.isfinite(eigenvalues)) & (eigenvalues[0] > rank_roundoff)):
            raise ValueError(
                "The magnetic energy is numerically unresolved in these current coordinates. "
                "Check field/radial/quadrature resolution and current-coordinate conditioning. "
                f"Smallest energy eigenvalue: {float(eigenvalues[0]):.6g}; "
                f"roundoff threshold: {float(rank_roundoff):.6g}."
            )
        inner_energy = (
            self.inner_normal_embedding.adjoint()
            @ diagonal_linear_map(radial_metric)
            @ self.inner_normal_embedding
        ).to_matrix()
        zero = xp.zeros((inner_count, current_count + junction_count))
        self.energy_metric = as_linear_map(
            xp.block([[inner_energy, zero], [zero.T, current_metric]])
        )
        self.outer_cross_metric = as_linear_map(
            xp.concatenate(
                (
                    (
                        self.inner_normal_embedding.adjoint()
                        @ diagonal_linear_map(-(R**3) * (a / R) ** (n + 2) * C * norms / MU0)
                    ).to_matrix(),
                    xp.zeros((current_count + junction_count, count)),
                )
            )
        )
        ratio = (a / R) ** (2 * n + 1)
        self.outer_energy_metric = diagonal_linear_map(
            R**3 * (1 / n + ratio / (n + 1)) / (1 - ratio) * norms / MU0
        )
        if self.outer_Br_operator is not None:
            cross = (self.outer_cross_metric @ self.outer_normal_embedding).to_matrix()
            outer_energy = (
                self.outer_normal_embedding.adjoint()
                @ self.outer_energy_metric
                @ self.outer_normal_embedding
            ).to_matrix()
            self.energy_metric = as_linear_map(
                xp.block([[self.energy_metric.to_matrix(), cross], [cross.T, outer_energy]])
            )

        self.volume_induction, self.outer_volume_induction = self._volume_induction_operators(
            radial_quadrature_order
        )

        # Prepare reusable physical traces in point batches. A fine SH
        # continuation can represent a small normal subspace; never
        # retain full-grid SH arrays merely to contract that subspace.
        sheet, outer_sheet, upper, outer_upper = [], [], [], []
        for start in range(0, grid.size, 256):
            points = SphericalGrid(
                theta=grid.theta[start : start + 256], phi=grid.phi[start : start + 256]
            )
            below = (
                basis.surface_gradient_operator(points)
                @ diagonal_linear_map(1 / n)
                @ self.inner_Br_operator
            ).to_array()
            for radius in (a, R):
                field, continuation = self.field_operators(points, radius)
                if self.outer_Br_operator is not None:
                    field = field + continuation @ self.outer_Br_operator
                values = field.to_array()
                if radius == a:
                    jump = values[1:] - below
                    sheet.append(xp.stack((-jump[1], jump[0])) / MU0)
                else:
                    upper.append(values)
                if self.outer_Br_operator is None:
                    values = continuation.to_array()
                    if radius == a:
                        outer_sheet.append(xp.stack((-values[2], values[1])) / MU0)
                    else:
                        outer_upper.append(values)
        self.sheet_current = as_linear_map(
            xp.concatenate(sheet, axis=1), input_shape=self.state_shape
        )
        self.outer_field = as_linear_map(
            xp.concatenate(upper, axis=1), input_shape=self.state_shape
        )
        self.outer_to_sheet_current = (
            as_linear_map(xp.concatenate(outer_sheet, axis=1), input_shape=(count,))
            if outer_sheet
            else None
        )
        self.outer_trace_field = (
            as_linear_map(xp.concatenate(outer_upper, axis=1), input_shape=(count,))
            if outer_upper
            else None
        )
        normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, grid.size))
        normal_cross = pointwise_component_map(
            xp.cross(normal[:, None], xp.eye(3)[:, :, None], axis=0)
        )
        self.outer_magnetic_load = (-1 / MU0) * normal_cross @ self.outer_field
        # The full impedance does not use a boundary voltage basis or
        # an imposed Br-rate lifting. Br evolves by Faraday.
        if self.outer_Br_operator is not None:
            return
        self.voltage_basis = basis if voltage_basis is None else voltage_basis
        self.voltage_embedding = dipole_boundary_voltage_embedding(self.voltage_basis)
        gradient = as_linear_map(
            xp.concatenate(
                (
                    xp.zeros((1, grid.size, self.voltage_basis.coefficient_count)),
                    self.voltage_basis.surface_gradient_array(grid) / R,
                )
            ),
            input_shape=(self.voltage_basis.coefficient_count,),
            output_shape=(3, grid.size),
        )
        self.voltage_gradient = gradient @ self.voltage_embedding
        self.outer_rate_to_E = dipole_boundary_induction_operator(
            basis, self.voltage_basis, grid, R
        )
        area = pointwise_component_map(
            xp.eye(3)[:, :, None] * (R**2 * xp.asarray(grid.area_weights))
        )
        self.outer_electric_work = (1 / MU0) * (normal_cross @ self.outer_field).adjoint() @ area

    def _volume_current_field_operator(self, grid, radii):
        """Evaluate the field of the regular segment currents."""
        if self._axisymmetric:
            xp = get_array_module(radii, *self._alpha.backend_operands)
            radii = xp.asarray(radii)
            radii = xp.full(grid.size, radii) if radii.ndim == 0 else radii.reshape(-1)
            theta = xp.deg2rad(xp.asarray(grid.theta))
            flux = self.inner_radius / radii * xp.sin(theta) ** 2
            mean = _axisymmetric_mean_alpha(self.segments, flux, theta > xp.pi / 2)
            scale = MU0 * self.dipole_moment * xp.sin(theta) / radii**2
            field = pointwise_component_map(
                xp.stack((xp.zeros_like(scale), xp.zeros_like(scale), scale))[:, None]
            ) @ as_linear_map(mean, output_shape=(1, grid.size))
            return field @ self._alpha
        toroidal = (
            self.current_basis.toroidal_field_operator(
                grid, radii, quadrature_order=self.current_quadrature_order
            )
            if self.current_basis is not None
            else gap_radial_current_field_operator(
                self.current_field_harmonics, grid, radii, self.shell_edges
            )
            @ self.radial_current
        )
        return toroidal + (
            gap_shell_current_field_operator(
                self.current_field_harmonics, grid, radii, self.shell_edges
            )
            @ self.horizontal_current
        )

    def _volume_induction_operators(self, radial_order):
        """Retain work from the connected field's transverse curl error.

        Direct toroidal integration recovers jr and the horizontal
        curl-free current. The remaining error is horizontal DF:
        delta_j = rhat cross grad_Omega D. Angular integration by
        parts and pointwise radial Faraday give

            integral(E.delta_j dV) = integral(r^3 D Br_dot dr dOmega).

        Thus (H+C) xdot is the induction pairing, with
        C[v,w]=integral(r^3 D_v Br_w dr dOmega). H remains magnetic
        energy; C is generally nonsymmetric and is never symmetrized.
        No volume E samples or extra dynamical coordinates are needed.
        SH orthogonality integrates the angular pairing exactly; only
        source projection and radial integration require quadrature.

        At finite normal degree, sheet Faraday is enforced only after
        projection. If F_r=Br_dot+curl_Omega(E)/r is nonzero, the exact
        volume work also contains -integral(r^3 D F_r dr dOmega).
        C does not remove that finite-space residual: independent
        sheet, interior and endpoint checks must show convergence.
        Adding this residual alone is not a closure: magnetic work
        then also contains integral(b_v.F/mu0), and ribbon-transported
        E need not satisfy the other endpoint's law. The complete
        accounting is derived in boundary_response.rst.

        Return C and its columns for independently prescribed outer Br.
        Exact axisymmetric spaces need neither. The older SH-projected
        patch space also has radial/CF curl errors, so this DF-only
        identity is not a correction for that experimental space.
        """
        if self.current_basis is None or self.current_basis.max_order == 0:
            return None, None
        xp = get_array_module(*self.horizontal_current.backend_operands)
        basis, field_basis = self.basis, self.current_field_basis
        integration_basis = self._integration_basis
        degrees = xp.asarray(integration_basis.n)
        norms = (
            4
            * xp.pi
            * integration_basis.scalar_smoothness_operator().diagonal() ** 2
            / (degrees * (degrees + 1))
        )
        modes = (
            *integration_basis.cosine_index_pairs,
            *((n, -m) for n, m in integration_basis.sine_index_pairs),
        )
        mode_index = {mode: i for i, mode in enumerate(modes)}
        embeddings = []
        for source in (basis, field_basis):
            source_modes = (
                *source.cosine_index_pairs,
                *((n, -m) for n, m in source.sine_index_pairs),
            )
            indices = np.asarray([mode_index[mode] for mode in source_modes])
            n = xp.asarray(source.n)
            source_norms = (
                4 * xp.pi * source.scalar_smoothness_operator().diagonal() ** 2 / (n * (n + 1))
            )
            embeddings.append(
                take_linear_map((integration_basis.coefficient_count,), indices).adjoint()
                @ diagonal_linear_map(xp.sqrt(source_norms / norms[indices]))
            )
        normal_embedding, current_embedding = embeddings
        cells = self.horizontal_current.to_array()
        current_count = self.current_basis.coefficient_count
        normal_count = basis.coefficient_count
        inner_correction = xp.zeros((current_count, normal_count))
        current_correction = xp.zeros((current_count, current_count))
        junction_correction = xp.zeros((current_count, self.junction_orders.size))
        outer_correction = xp.zeros((current_count, normal_count))
        nodes, weights = roots_legendre(radial_order)
        a, R = self.inner_radius, self.outer_radius
        n = xp.asarray(basis.n)
        A, B = (a / R) ** (n - 1), (a / R) ** (n + 2)
        denominator = 1 - A * B
        for cell, (lower, upper) in enumerate(
            zip(self.shell_edges[:-1], self.shell_edges[1:], strict=True)
        ):
            # The cap-current projection has an integrable logarithmic
            # limit at R. Use apex cosine away from R, and its square
            # root in the final cell: dr turns log(R-r) into x^3 log(x).
            c_lower, c_upper = np.sqrt(1 - upper / R), np.sqrt(1 - lower / R)
            c = (c_lower + c_upper + (c_upper - c_lower) * nodes) / 2
            radii = R * (1 - c * c)
            dr = R * c * (c_upper - c_lower) * weights
            if upper == R:
                coordinate = (nodes + 1) / 2
                radii = R - (R - lower) * coordinate**4
                dr = 2 * (R - lower) * coordinate**3 * weights
            represented = current_embedding(cells[cell])
            # Stream the same radial nodes. The normal-field maps are
            # diagonal in SH, so contract their columns directly rather
            # than materializing radius-by-mode-by-mode arrays. Keeping
            # the other column blocks separate also avoids a sampled
            # full-state Br array. C retains its nonsymmetric pairing.
            for radius, radial_weight in zip(radii, dr, strict=True):
                actual = self.current_basis.projection_operator(
                    integration_basis,
                    [radius],
                    component="divergence_free",
                    quadrature_order=self.current_quadrature_order,
                ).to_array()[0]
                volume_weights = radius**3 * radial_weight * norms
                defect = (represented - actual) * volume_weights[:, None]

                normal_defect = normal_embedding.adjoint()(defect).T
                regular, irregular = (radius / R) ** (n - 1), (a / radius) ** (n + 2)
                inner_correction = (
                    inner_correction
                    + normal_defect * ((irregular - B * regular) / denominator)[None]
                )
                outer_correction = (
                    outer_correction
                    + normal_defect * ((regular - A * irregular) / denominator)[None]
                )

                radial_weights, _ = _shell_poloidal_weights(
                    field_basis.n, xp.asarray([radius]), xp.asarray(self.shell_edges)
                )
                radial_current = xp.einsum("sk,skb->kb", radial_weights[0], cells)
                current_defect = current_embedding.adjoint()(defect)
                current_correction = current_correction + current_defect.T @ radial_current

                if self.junction_orders.size:
                    _, junction_radial = junction_potential_coefficients(
                        integration_basis,
                        self.junction_orders,
                        [radius],
                        inner_radius=a,
                        outer_radius=R,
                        quadrature_order=self.current_quadrature_order,
                    )
                    junction_correction = junction_correction - defect.T @ junction_radial[0]
        inner_correction = (
            as_linear_map(inner_correction) @ self.inner_normal_embedding
        ).to_matrix()
        dynamic_outer = (
            (as_linear_map(outer_correction) @ self.outer_normal_embedding).to_matrix()
            if self.outer_Br_operator is not None
            else xp.zeros((current_count, 0))
        )
        correction = xp.concatenate(
            (inner_correction, current_correction, junction_correction, dynamic_outer), axis=1
        )
        rows = self.volume_current_coordinates.adjoint()
        C = rows @ as_linear_map(correction)
        outer = (
            None if self.outer_Br_operator is not None else rows @ as_linear_map(outer_correction)
        )
        return C, outer

    def _current_field_operator(self, grid, radii):
        """Sum the volume-current and junction-sheet fields.

        The solenoidal toroidal/poloidal junction representation is
        identical at the boundaries and inside the gap.
        """
        field = self._volume_current_field_operator(grid, radii) @ self.volume_current_coordinates
        if self.junction_amplitude_operator is None:
            return field
        sheet = junction_current_field_operator(
            self._integration_basis,
            self.junction_orders,
            grid,
            radii,
            inner_radius=self.inner_radius,
            outer_radius=self.outer_radius,
            quadrature_order=self.current_quadrature_order,
        )
        return field + sheet @ self.junction_amplitude_operator

    def current_operator(self, grid, radii):
        """Evaluate volume j=alpha*B0, excluding the junction delta."""
        if self.current_basis is not None:
            return (
                self.current_basis.current_operator(grid, radii) @ self.volume_current_coordinates
            )
        return (
            dipole_segment_current_operator(self.segments, radii, grid.theta, grid.phi)
            @ self.alpha_operator
        )

    def field_operators(self, grid, radii):
        """Return the inner/current and outer-normal contributions to B.

        The first map takes state coordinates but omits outer Br;
        the second takes outer Br coefficients. In prescribed mode
        these are independent inputs. In dynamic mode use field_operator
        for the complete field without manually selecting outer Br.
        """
        potential = gap_boundary_field_operator(
            self.solid_harmonics,
            grid,
            radii,
            inner_radius=self.inner_radius,
            outer_radius=self.outer_radius,
        )
        return (
            potential @ self._inner_trace @ self.inner_Br_operator
            + self._current_field_operator(grid, radii),
            potential @ self._outer_trace,
        )

    def field_operator(self, grid, radii):
        """Map the magnetic state to spherical (Br,Btheta,Bphi).

        In prescribed mode this is the state-dependent part only;
        field_operators supplies the independent outer continuation.
        """
        field, outer = self.field_operators(grid, radii)
        return field if self.outer_Br_operator is None else field + outer @ self.outer_Br_operator

    @cached_property
    def outer_normal_rate_operator(self):
        """Map prescribed dBr(RM)/dt to dynamic xdot.

        E_part supplies -curl_S E_part = Br_dot and the finite ideal
        grazing trace. Weak Faraday gives::

            (H+C) xdot = outer_electric_work E_part
                         - (H_xz+C_xz) Br_dot + ...

        H_xz and C_xz both couple the magnetic continuation's rate.
        The q rows cancel analytically. Current coordinates retain the
        inductive drive from the continuation through the curved gap.
        """
        if self.outer_normal != "prescribed":
            raise ValueError("The dynamic outer normal field is not independently prescribed.")
        work = (
            self.outer_electric_work @ self.outer_rate_to_E
        ).to_matrix() - self.outer_cross_metric.to_matrix()
        induction = self.energy_metric
        if self.volume_induction is not None:
            induction = induction + self.volume_induction
            work = work - self.outer_volume_induction.to_matrix()
        xp = get_array_module(work)
        return as_linear_map(
            synchronize_linalg_result(xp.linalg.solve(induction.to_matrix(), work))
        )

    def boundary_operators(self, mass_density, *, boris_speed=None):
        """Prepare independent upper loads, not conjugate transmission.

        This local scalar FAC/voltage approximation is passive but does
        not ensure a smooth cap/closed-line junction. See the class's
        stated scope before treating refinement as physical validation.
        """
        if self.outer_normal != "prescribed":
            raise ValueError(
                "Use a full impedance, not a scalar voltage load, for dynamic outer Br."
            )
        xp = get_array_module(mass_density)
        theta = xp.deg2rad(xp.asarray(self.grid.theta))
        normal = xp.broadcast_to(xp.asarray([[1.0], [0.0], [0.0]]), (3, self.grid.size))
        B0 = (
            self.dipole_moment
            / self.outer_radius**3
            * xp.stack((2 * xp.cos(theta), xp.sin(theta), xp.zeros_like(theta)))
        )
        return alfven_reference_operators(
            self.voltage_gradient,
            B0,
            mass_density,
            normal,
            self.outer_radius**2 * xp.asarray(self.grid.area_weights),
            boris_speed=boris_speed,
        )

    def evolution_operators(self, sheet_resistance, boundary):
        """Compile fixed sheet/loading response with varying outer Br.

        Return named maps for::

            xdot = A*x + electric*E_f + incoming*chi
                        + outer_normal*Br_M + outer_normal_rate*Br_M_dot

        x and Br_M are separate coordinates, both in tesla. E_f is
        (2,N) in V/m, chi is in reduced boundary-voltage coordinates.
        The scalar chi describes the REFERENCE incoming drive; only
        the correction is outgoing. No MAGE fields are inferred here.

        boundary is a preassembled load on self.grid. For fixed outer
        Br it may use its own finite-energy voltage functions instead
        of this geometry's default SH voltage space. Incoming chi and
        boundary-field evaluation must use those same functions.
        """
        if self.outer_normal != "prescribed":
            raise ValueError("Use impedance_evolution_operators for dynamic outer Br.")
        R = as_linear_map(sheet_resistance)
        J = boundary["current_moments"] @ self.outer_field
        A, electric, incoming = magnetic_energy_evolution_operators(
            self.energy_metric,
            self.sheet_current,
            R,
            self.inner_radius**2 * self.grid.area_weights,
            boundary_current=J,
            boundary_admittance=boundary["admittance"],
            volume_induction=self.volume_induction,
        )
        # The outer normal continuation is potential: it has zero FAC.
        return {
            "state": A,
            "electric": electric,
            "incoming": incoming,
            "outer_normal": electric @ R @ self.outer_to_sheet_current,
            "outer_normal_rate": self.outer_normal_rate_operator,
        }

    def impedance_evolution_operators(self, sheet_resistance, impedance):
        """Compile a memoryless full E/B termination with free outer Br.

        The state contains inner Br, connected current coordinates,
        optional junction amplitudes, then outer Br. On the upper
        sphere, g=-rhat cross b/mu0 and E_t=Z*g+E_drive. ``impedance``
        is Z on spherical (3,N) vectors, tangential in both input
        and output.
        A grazing-compatible choice is alfven_impedance_operator; a
        scalar isotropic impedance generally violates finite ideal E
        at a dipole's equator. No inverse of Z is needed.

        Return maps for::

            ydot = state*y + electric*E_f + boundary_electric*E_drive

        E_f is horizontal (2,N); E_drive is tangential spherical (3,N),
        both in V/m. Weak Faraday evolves BOTH normal magnetic traces.
        The full magnetic energy includes their cross term.

        For one-way driving use E_drive=E_reference,t-Z*g_reference,
        so the CORRECTION obeys delta E_t=Z*delta g. The reference is
        not changed or separately imposed as outer Br. Its E and B
        traces must refer to the same surface, frame and background.
        E_drive must also have an ideal-compatible grazing trace;
        the impedance cannot repair an incompatible reference E.
        This method does not project native MAGE data. A prescribed
        reference in magnetic-state coordinates can use the existing
        prepare_magnetic_correction with its explicit residual.

        Energy accounting and surface Faraday do not prove local gap
        convergence. Check force-free, ribbon and grazing-interface
        residuals separately, especially for nonaxisymmetric currents.
        """
        if self.outer_normal != "dynamic":
            raise ValueError("Full impedance evolution requires outer_normal='dynamic'.")
        state, electric, boundary_electric = magnetic_energy_evolution_operators(
            self.energy_metric,
            self.sheet_current,
            sheet_resistance,
            self.inner_radius**2 * self.grid.area_weights,
            boundary_magnetic_load=self.outer_magnetic_load,
            boundary_impedance=impedance,
            boundary_area_weights=self.outer_radius**2 * self.grid.area_weights,
            volume_induction=self.volume_induction,
        )
        return {"state": state, "electric": electric, "boundary_electric": boundary_electric}
