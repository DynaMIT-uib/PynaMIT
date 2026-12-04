"""Spherical-harmonic magnetic reconstruction inside a radial gap.

Poloidal fields use analytic radial-cell Green functions and explicit
normal-field conditions on both bounding spheres. Radial current fixes
the toroidal field through Ampere's law. All vector components are
orthonormal ``(r, theta, phi)`` components in the grid's frame.
"""

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from kompe.math import (
    LinearMap,
    as_linear_map,
    dense_full_rank_least_squares_map,
    get_array_module,
    take_linear_map,
    vstack_linear_maps,
)
from scipy.special import roots_legendre


def gap_current_projection_operators(current_at_radius, poloidal_transform, *, shell_edges):
    """Project prescribed volume current onto SH radial cells and edges.

    ``current_at_radius(r)`` returns a LinearMap from the caller's
    current coordinates to spherical ``(jr,jtheta,jphi)`` values in
    A/m² on ``poloidal_transform.grid``. The input coordinates can be
    local flux-segment alpha, boundary jr coefficients, or another
    explicitly chosen current representation. Every radius uses the
    same input space. This factory does not infer field-line mapping.

    Return two LinearMaps from that input space:

    * Radial-current SH coefficients on edges: ``(Nedges,Nsh)``.
    * Divergence-free horizontal-current SH coefficients at cell
      midpoints: ``(Ncells,Nsh)``, where
      ``j_df = rhat x grad_Omega(sum(coefficients * Y))``.

    Both outputs have units A/m². The transform explicitly determines
    the angular bandlimit, sampling grid and spatial fitting weights;
    both analyses require full column rank, with no singular-value
    truncation. Regularization is rejected. The transform's solver
    tolerance does not remove projection modes. Finite SH projection
    does not exactly preserve discontinuous field alignment or patch
    edges.
    It does not enforce global net-current balance: for local dipole
    segments the caller must impose their ``current_balance_weights``
    constraint before using the curl-generated magnetic reconstruction.

    ``shell_edges`` are increasing positive radii in metres. The field
    operators integrate midpoint horizontal currents as radial cells
    and interpolate r²jr locally in inverse radius. Both r^-2 radial
    and r^-3 constant-alpha dipole currents are then exact.
    Compact coefficient maps are materialized once and reused for any
    field or ribbon sample grid; shell-by-shell gridded current maps
    are not retained.
    Full-rank factors are constructed at an explicit CPU boundary.
    """
    shell_edges = np.asarray(shell_edges, dtype=float)
    if (
        shell_edges.ndim != 1
        or shell_edges.size < 2
        or not np.all(np.isfinite(shell_edges))
        or shell_edges[0] <= 0
        or np.any(np.diff(shell_edges) <= 0)
    ):
        raise ValueError("shell_edges must be finite, positive, increasing radii.")
    if poloidal_transform.reg_lambda is not None:
        raise ValueError("Gap-current projection must be unregularized.")
    grid = poloidal_transform.grid
    basis = poloidal_transform.basis
    scalar_analysis = dense_full_rank_least_squares_map(
        poloidal_transform.scalar_synthesis_operator.to_matrix(backend="numpy"),
        sqrt_weights=poloidal_transform.sqrt_weights,
        input_shape=(grid.size,),
        output_shape=(basis.coefficient_count,),
    )
    radial_samples = as_linear_map(
        take_linear_map((3, grid.size), [0], axis=0), output_shape=(grid.size,)
    )
    helmholtz_synthesis = poloidal_transform.helmholtz_synthesis_operator
    helmholtz_analysis = dense_full_rank_least_squares_map(
        helmholtz_synthesis.to_matrix(backend="numpy"),
        sqrt_weights=poloidal_transform.helmholtz_sqrt_weights,
        input_shape=helmholtz_synthesis.output_shape,
        output_shape=helmholtz_synthesis.input_shape,
    )
    df_analysis = (
        basis.helmholtz_divergence_free_potential_operator()
        @ helmholtz_analysis
        @ take_linear_map((3, grid.size), [1, 2], axis=0)
    )
    projected = []
    for radii, analysis in (
        (shell_edges, scalar_analysis @ radial_samples),
        ((shell_edges[:-1] + shell_edges[1:]) / 2, df_analysis),
    ):
        rows = []
        for radius in radii:
            current = current_at_radius(radius)
            if current.output_shape != (3, grid.size):
                raise ValueError("current_at_radius must return spherical (3, grid.size) values.")
            coefficients = analysis @ current
            rows.append(as_linear_map(coefficients.to_matrix(), input_shape=current.input_shape))
        projected.append(
            as_linear_map(
                vstack_linear_maps(rows), output_shape=(len(radii), basis.coefficient_count)
            )
        )
    if projected[0].input_shape != projected[1].input_shape:
        raise ValueError("current_at_radius must use one input shape at all radii.")
    return tuple(projected)


def _evaluation_coordinates(solid_harmonics, grid, radii):
    """Validate the mean-free SH space and physical evaluation radii."""
    n = np.asarray(solid_harmonics.basis.n)
    if n.size == 0 or np.any(n < 1):
        raise ValueError("Gap reconstruction requires a nonempty, mean-free SH basis.")
    xp = get_array_module(radii)
    radii = xp.asarray(radii, dtype=float)
    if radii.ndim == 0:
        radii = xp.broadcast_to(radii, (grid.size,))
    elif radii.shape == grid.shape or radii.shape == (grid.size,):
        radii = radii.reshape(-1)
    else:
        raise ValueError("radii must be scalar or match the evaluation grid.")
    if grid.size == 0 or bool(xp.any(~xp.isfinite(radii) | (radii <= 0))):
        raise ValueError("Evaluation radii must be finite and strictly positive.")
    return n, radii


def _radial_cells(shell_edges, radii):
    """Validate shell edges and containment of evaluation points."""
    xp = get_array_module(shell_edges, radii)
    edges = xp.asarray(shell_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("shell_edges must be a one-dimensional array with at least two edges.")
    if bool(xp.any(~xp.isfinite(edges) | (edges <= 0))) or bool(xp.any(xp.diff(edges) <= 0)):
        raise ValueError("shell_edges must be finite, positive and strictly increasing.")
    if bool(xp.any((radii < edges[0]) | (radii > edges[-1]))):
        raise ValueError("Evaluation radii must lie between the inner and outer boundaries.")
    return edges


def _radial_flux_weights(radii, edges):
    """Edge indices and weights for r²jr and its radial derivative.

    Interpolate the flux with a local cubic in inverse radius, using
    four adjacent edges around each cell. Two or three supplied
    edges give a linear or quadratic polynomial. The derivative is
    that of the same interpolant, not a separately fitted current.
    """
    xp = get_array_module(radii, edges)
    cell = xp.minimum(xp.searchsorted(edges, radii, side="right") - 1, edges.size - 2)
    width = min(4, edges.size)
    start = xp.clip(cell - 1, 0, edges.size - width)
    indices = start[:, None] + xp.arange(width)
    nodes = edges[0] / edges[indices]
    coordinate = edges[0] / radii
    diagonal = xp.eye(width, dtype=bool)[None]
    denominator = xp.where(diagonal, 1, nodes[:, :, None] - nodes[:, None, :])
    factors = xp.where(diagonal, 1, (coordinate[:, None, None] - nodes[:, None, :]) / denominator)
    lagrange = xp.prod(factors, axis=-1)
    # Differentiate the product explicitly. Unlike L/(x-x_j), this
    # also evaluates exactly at interpolation nodes without 0/0.
    derivative = sum(
        xp.prod(xp.where(xp.arange(width) == j, 1, factors), axis=-1)
        * xp.where(diagonal[:, :, j], 0, 1 / denominator[:, :, j])
        for j in range(width)
    )
    weights = lagrange * edges[indices] ** 2
    derivative_weights = -edges[0] / radii[:, None] ** 2 * derivative * edges[indices] ** 2
    return indices.T, weights.T, derivative_weights.T


def _cell_poloidal_weights(degrees, radii, edges):
    """Integrate cell current against the solid-harmonic branches."""
    xp = get_array_module(radii, edges)
    r = radii[:, None, None]
    lower, upper = edges[None, :-1, None], edges[None, 1:, None]
    n = xp.asarray(degrees)[None, None, :]

    # Inactive intervals have equal endpoints at r BEFORE taking powers.
    # Powered ratios consequently stay on their physical radial branch.
    inside_lower = xp.minimum(lower, r)
    inside_upper = xp.minimum(upper, r)
    outside_lower = xp.maximum(lower, r)
    outside_upper = xp.maximum(upper, r)
    irregular = r / (n + 3) * ((inside_upper / r) ** (n + 3) - (inside_lower / r) ** (n + 3))
    exponent = xp.where(n == 2, 1, 2 - n)
    regular = xp.where(
        n == 2,
        r * xp.log(outside_upper / outside_lower),
        r / exponent * ((outside_upper / r) ** exponent - (outside_lower / r) ** exponent),
    )
    scale = -MU0 / (2 * n + 1)
    return scale * regular, scale * irregular


def _shell_poloidal_weights(degrees, radii, edges):
    """Cell Green functions with zero normal field on both spheres."""
    xp = get_array_module(radii, edges)
    degree = xp.asarray(degrees)[None, None, :]
    regular, irregular = _cell_poloidal_weights(degrees, radii, edges)
    boundary_regular, boundary_irregular = _cell_poloidal_weights(
        degrees, edges[xp.asarray([0, edges.size - 1])], edges
    )
    inner_free, outer_free = boundary_regular + boundary_irregular
    # Regular/irregular images at RM/RI cancel both normal-field traces.
    A = (edges[0] / edges[-1]) ** (degree - 1)
    B = (edges[0] / edges[-1]) ** (degree + 2)
    denominator = 1 - A * B
    inner_image = (A * outer_free - inner_free) / denominator
    outer_image = (B * inner_free - outer_free) / denominator
    regular = regular + (radii[:, None, None] / edges[-1]) ** (degree - 1) * outer_image
    irregular = irregular + (edges[0] / radii[:, None, None]) ** (degree + 2) * inner_image
    radial = degree * (degree + 1) * (regular + irregular)
    tangential = (degree + 1) * regular - degree * irregular
    return radial, tangential


def gap_current_energy_matrix(basis, radial_current, horizontal_current, shell_edges, *, order):
    """Integrate the magnetic energy of zero-normal-trace gap currents.

    The two LinearMaps share input coordinates and return edge jr and
    cell j_df coefficients, with shapes (Nedges,Nsh) and (Ncells,Nsh).
    With radial_current=None, integrate only the poloidal field of
    j_df. An independently reconstructed toroidal field then supplies
    its own energy; the two sectors are angularly orthogonal.
    These use the same radial reconstruction as the field operators.
    Return H such that magnetic energy is x.H.x/2, in joules when
    the maps return A/m² and shell_edges are metres.

    For B = sum(b_r Y rhat + b_cf grad_Omega Y
                + b_df rhat cross grad_Omega Y), angular orthogonality
    gives integral |B|² dOmega = sum(norm_Y * [|b_r|²
                            + n(n+1)(|b_cf|² + |b_df|²)]).
    Thus no volume-sized field evaluation grid is needed. Only the
    radial integral uses quadrature, with `order` Gaussian nodes per
    cell. The angular norms retain the supplied SH normalization.
    No states are removed, smoothed, or rescaled.
    """
    if not isinstance(basis, SHBasis) or not basis.omits_constant_mode():
        raise ValueError("Gap energy requires a mean-free SHBasis.")
    horizontal_current = as_linear_map(horizontal_current)
    jdf = horizontal_current.to_array()
    xp = get_array_module(jdf)
    edges = xp.asarray(shell_edges, dtype=float)
    edges = _radial_cells(edges, edges)
    count = basis.coefficient_count
    if horizontal_current.output_shape != (edges.size - 1, count):
        raise ValueError("Horizontal current must match the radial cells and SH basis.")
    jdf = jdf.reshape(edges.size - 1, count, -1)
    nodes, weights = roots_legendre(order)
    dr = xp.diff(edges)[:, None] * xp.asarray(weights) / 2
    radii = (edges[:-1, None] + edges[1:, None]) / 2
    radii = radii + xp.diff(edges)[:, None] * xp.asarray(nodes) / 2
    radii, dr = radii.ravel(), dr.ravel()
    n = xp.asarray(basis.n)
    N = n * (n + 1)
    radial, tangential = _shell_poloidal_weights(basis.n, radii, edges)
    poloidal_r = xp.einsum("rsk,skb->rkb", radial, jdf)
    poloidal_t = xp.einsum("rsk,skb->rkb", tangential, jdf)
    norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2 / N
    volume = (radii**2 * dr / MU0)[:, None] * norms
    weighted = xp.concatenate(
        (
            (xp.sqrt(volume)[..., None] * poloidal_r).reshape(-1, jdf.shape[-1]),
            (xp.sqrt(volume * N)[..., None] * poloidal_t).reshape(-1, jdf.shape[-1]),
        )
    )
    energy = weighted.conj().T @ weighted
    if radial_current is not None:
        radial_current = as_linear_map(radial_current)
        if (
            radial_current.output_shape != (edges.size, count)
            or radial_current.input_shape != horizontal_current.input_shape
        ):
            raise ValueError(
                "Current maps must share inputs and match the radial cells and SH basis."
            )
        jr = radial_current.to_array().reshape(edges.size, count, -1)
        indices, flux_weights, _ = _radial_flux_weights(radii, edges)
        r_jr = sum(
            (weight / radii)[:, None, None] * jr[index]
            for index, weight in zip(indices, flux_weights, strict=True)
        )
        toroidal = -MU0 * r_jr / N[None, :, None]
        weighted = (xp.sqrt(volume * N)[..., None] * toroidal).reshape(-1, jr.shape[-1])
        energy += weighted.conj().T @ weighted
    return energy


def _poloidal_field_operator(basis, grid, radial_weights, tangential_weights, radius_indices):
    """Contract degree-only radial kernels with angular harmonics."""
    n = np.asarray(basis.n)
    groups = tuple(np.flatnonzero(n == degree) for degree in np.unique(n))
    inverse_order = np.argsort(np.concatenate(groups))
    scalar = basis.scalar_evaluation_operator(grid, persist=False).to_array()
    gradient = basis.surface_gradient_operator(grid, persist=False).to_array()
    angular = tuple((scalar[:, indices], gradient[:, :, indices]) for indices in groups)
    radius_count, source_count, _ = radial_weights.shape
    point_count = grid.size
    samples = take_linear_map((radius_count,), radius_indices)
    input_shape = (source_count, n.size)
    output_shape = (3, point_count)
    input_size, output_size = source_count * n.size, 3 * point_count
    operands = (radial_weights, tangential_weights, *(a for pair in angular for a in pair))

    def matmat(block):
        xp = get_array_module(block, *operands)
        values = xp.asarray(block).reshape(input_shape + (-1,))
        radial = xp.zeros((point_count, values.shape[-1]), dtype=values.dtype)
        tangential = xp.zeros((2, point_count, values.shape[-1]), dtype=values.dtype)
        for i, (indices, (Y, gradient)) in enumerate(zip(groups, angular, strict=True)):
            coefficients = values[:, indices, :]
            radial_coefficients = xp.einsum(
                "rs,skb->rkb", xp.asarray(radial_weights[:, :, i]), coefficients, optimize=True
            )
            tangential_coefficients = xp.einsum(
                "rs,skb->rkb", xp.asarray(tangential_weights[:, :, i]), coefficients, optimize=True
            )
            if radius_count == 1:
                # On a sphere, contract shared coefficients directly.
                # Broadcasting them to (point,mode,batch) can otherwise
                # dwarf both the operator and its materialized result.
                radial = radial + xp.asarray(Y) @ radial_coefficients[0]
                tangential = tangential + xp.einsum(
                    "cpk,kb->cpb", xp.asarray(gradient), tangential_coefficients[0]
                )
                continue
            radial_coefficients = samples.matmat(
                radial_coefficients.reshape(radius_count, -1)
            ).reshape(point_count, len(indices), -1)
            tangential_coefficients = samples.matmat(
                tangential_coefficients.reshape(radius_count, -1)
            ).reshape(point_count, len(indices), -1)
            radial = radial + xp.einsum("pk,pkb->pb", xp.asarray(Y), radial_coefficients)
            tangential = tangential + xp.einsum(
                "cpk,pkb->cpb", xp.asarray(gradient), tangential_coefficients
            )
        return xp.concatenate((radial[None], tangential), axis=0).reshape(output_size, -1)

    def rmatmat(block):
        xp = get_array_module(block, *operands)
        values = xp.asarray(block).reshape(output_shape + (-1,))
        coefficients = []
        for i, (Y, gradient) in enumerate(angular):
            if radius_count == 1:
                radial = (xp.conj(xp.asarray(Y)).T @ values[0])[None]
                tangential = xp.einsum("cpk,cpb->kb", xp.conj(xp.asarray(gradient)), values[1:])[
                    None
                ]
                coefficients.append(
                    xp.einsum("rs,rkb->skb", xp.conj(xp.asarray(radial_weights[:, :, i])), radial)
                    + xp.einsum(
                        "rs,rkb->skb", xp.conj(xp.asarray(tangential_weights[:, :, i])), tangential
                    )
                )
                continue
            radial = xp.conj(xp.asarray(Y))[:, :, None] * values[0, :, None, :]
            tangential = xp.einsum("cpk,cpb->pkb", xp.conj(xp.asarray(gradient)), values[1:])
            radial = samples.rmatmat(radial.reshape(point_count, -1)).reshape(
                radius_count, Y.shape[1], -1
            )
            tangential = samples.rmatmat(tangential.reshape(point_count, -1)).reshape(
                radius_count, Y.shape[1], -1
            )
            coefficients.append(
                xp.einsum(
                    "rs,rkb->skb",
                    xp.conj(xp.asarray(radial_weights[:, :, i])),
                    radial,
                    optimize=True,
                )
                + xp.einsum(
                    "rs,rkb->skb",
                    xp.conj(xp.asarray(tangential_weights[:, :, i])),
                    tangential,
                    optimize=True,
                )
            )
        return xp.concatenate(coefficients, axis=1)[:, inverse_order, :].reshape(input_size, -1)

    return LinearMap(
        shape=(output_size, input_size),
        dtype=np.result_type(*(value.dtype for value in operands)),
        matvec=lambda values: matmat(values.reshape(input_size, 1)).reshape(-1),
        rmatvec=lambda values: rmatmat(values.reshape(output_size, 1)).reshape(-1),
        matmat=matmat,
        rmatmat=rmatmat,
        input_shape=input_shape,
        output_shape=output_shape,
        backend_operands=operands,
    )


def gap_shell_current_field_operator(solid_harmonics, grid, radii, shell_edges):
    """Map divergence-free horizontal cell currents to magnetic field.

    Input ``j_df`` has shape ``(Ncells, Nsh)`` in A/m² and represents
    ``j_df * (rhat × grad_Ω Y)`` with a constant coefficient in each
    radial cell. ``shell_edges`` and evaluation ``radii`` are in metres;
    radii are scalar or match the grid. Output is ``(3, grid.size)`` in
    tesla, with trailing batch axes retained.

    Regular and irregular Green functions are integrated analytically
    across each cell, including a cell containing an evaluation point.
    Potential image fields impose ``Br = 0`` at BOTH bounding spheres.
    The corresponding prescribed-normal-field response is supplied
    separately by :func:`gap_boundary_field_operator`.

    Radial weights are shared by all harmonic orders of each degree
    and all points at the same radius. The adjoint accumulates samples
    at each radius before applying these same compact kernels.
    The full point-by-cell-by-coefficient matrix is not constructed.
    This map reconstructs the field of the horizontal divergence-free
    current only; radial current supplies a separate toroidal field.
    """
    n, radii = _evaluation_coordinates(solid_harmonics, grid, radii)
    edges = _radial_cells(shell_edges, radii)
    radii, indices = get_array_module(radii).unique(radii, return_inverse=True)
    return _poloidal_field_operator(
        solid_harmonics.basis, grid, *_shell_poloidal_weights(np.unique(n), radii, edges), indices
    )


def gap_boundary_field_operator(solid_harmonics, grid, radii, *, inner_radius, outer_radius):
    """Map ``(Br_inner, Br_outer)`` coefficients to a potential field.

    Input has shape ``(2, Nsh)`` in tesla. Both normal components point
    in the positive radial direction, not outward from the gap domain.
    Radii are in metres, with ``inner_radius < outer_radius``. Output
    has shape ``(3, grid.size)`` in ``(r, theta, phi)`` order and tesla.
    The field is curl-free and satisfies both prescribed Br traces.
    Only mean-free SH spaces are accepted; no monopole flux is invented.
    """
    n, radii = _evaluation_coordinates(solid_harmonics, grid, radii)
    edges = _radial_cells([inner_radius, outer_radius], radii)
    xp = get_array_module(radii, edges)
    radii, indices = xp.unique(radii, return_inverse=True)
    degree = xp.asarray(np.unique(n))[None, None, :]
    N = degree * (degree + 1)
    A = (edges[0] / edges[1]) ** (degree - 1)
    B = (edges[0] / edges[1]) ** (degree + 2)
    denominator = N * (1 - A * B)
    regular = (
        (radii[:, None, None] / edges[1]) ** (degree - 1)
        * xp.concatenate((-B, xp.ones_like(B)), axis=1)
        / denominator
    )
    irregular = (
        (edges[0] / radii[:, None, None]) ** (degree + 2)
        * xp.concatenate((xp.ones_like(A), -A), axis=1)
        / denominator
    )
    return _poloidal_field_operator(
        solid_harmonics.basis,
        grid,
        N * (regular + irregular),
        (degree + 1) * regular - degree * irregular,
        indices,
    )


def gap_radial_current_field_operator(solid_harmonics, grid, radii, shell_edges):
    """Map radial-current coefficients at shell edges to toroidal field.

    Input ``jr`` has shape ``(Nedges, Nsh)`` in A/m². Between edges,
    ``r² jr`` is interpolated locally by a cubic in ``1/r`` (or the
    polynomial supported by fewer than four edges). This preserves both
    ``jr ∝ r⁻²`` radial and ``jr ∝ r⁻³`` constant-alpha dipole currents,
    including their horizontal current from continuity. Ampere gives
    ``b_t = -mu0*r*jr/[n(n+1)] * (rhat × grad_Ω Y)``. Output is a
    ``(3, grid.size)`` tesla array; its radial component is zero.

    This radial discretization fixes the curl-free horizontal current
    through continuity: ``j_cf = d(r² jr)/dr / [n(n+1) r]`` in each
    cell. General segment-current alignment still needs angular and
    radial convergence; exact radial limits do not guarantee it.
    At most four edge selections are needed per evaluation point;
    their adjoints accumulate without a dense interpolation map.
    """
    n, radii = _evaluation_coordinates(solid_harmonics, grid, radii)
    edges = _radial_cells(shell_edges, radii)
    xp = get_array_module(radii, edges)
    indices, flux_weights, _ = _radial_flux_weights(radii, edges)
    weights = flux_weights / radii
    shared_radius = bool(xp.all(radii == radii[0]))
    input_shape = (edges.size, n.size)
    input_size, output_size = edges.size * n.size, 3 * grid.size
    selections = tuple(take_linear_map(input_shape, index, axis=0) for index in indices)
    angular = solid_harmonics.basis.rhat_cross_gradient_operator(grid, persist=False).to_array()
    angular = -MU0 * angular / xp.asarray(n * (n + 1))[None, None, :]

    def matmat(block):
        xp = get_array_module(block, angular, *weights)
        block = xp.asarray(block).reshape(input_size, -1)
        if shared_radius:
            values = block.reshape(input_shape + (-1,))
            coefficients = xp.einsum("s,skb->kb", weights[:, 0], values[indices[:, 0]])
            tangential = xp.einsum("cpk,kb->cpb", xp.asarray(angular), coefficients)
        else:
            tangential = sum(
                xp.einsum(
                    "cpk,pkb,p->cpb",
                    xp.asarray(angular),
                    selection.matmat(block).reshape(grid.size, n.size, -1),
                    xp.asarray(weight),
                )
                for selection, weight in zip(selections, weights, strict=True)
            )
        radial = xp.zeros((1, grid.size, block.shape[-1]), dtype=tangential.dtype)
        return xp.concatenate((radial, tangential), axis=0).reshape(output_size, -1)

    def rmatmat(block):
        xp = get_array_module(block, angular, *weights)
        values = xp.asarray(block).reshape(3, grid.size, -1)
        if shared_radius:
            coefficients = xp.einsum("cpk,cpb->kb", xp.conj(xp.asarray(angular)), values[1:])
            edge_weights = xp.where(
                xp.arange(edges.size)[:, None] == indices[:, 0], weights[:, 0], 0
            ).sum(axis=-1)
            return (xp.conj(edge_weights)[:, None, None] * coefficients[None]).reshape(
                input_size, -1
            )
        coefficients = xp.einsum("cpk,cpb->pkb", xp.conj(xp.asarray(angular)), values[1:])
        return sum(
            selection.rmatmat(
                (coefficients * xp.conj(xp.asarray(weight))[:, None, None]).reshape(
                    grid.size * n.size, -1
                )
            )
            for selection, weight in zip(selections, weights, strict=True)
        )

    return LinearMap(
        shape=(output_size, input_size),
        dtype=angular.dtype,
        matvec=lambda values: matmat(values.reshape(input_size, 1)).reshape(-1),
        rmatvec=lambda values: rmatmat(values.reshape(output_size, 1)).reshape(-1),
        matmat=matmat,
        rmatmat=rmatmat,
        input_shape=input_shape,
        output_shape=(3, grid.size),
        backend_operands=(angular, *weights),
    )
