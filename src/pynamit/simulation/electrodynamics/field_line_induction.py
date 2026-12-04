"""Oriented magnetic ribbon flux for inductive field-line mapping."""

import operator

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.math import (
    LinearMap,
    as_linear_map,
    get_array_module,
    pointwise_component_map,
    take_linear_map,
)
from scipy.special import roots_legendre

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def dipole_gap_segments(flux_edges, longitude_edges, *, inner_radius, outer_radius, dipole_moment):
    """Partition a dipole gap into connected, finite-area flux patches.

    The dimensionless field-line label is ``RI*sin(theta)**2/r`` or
    ``RI*psi/dipole_moment``. ``flux_edges`` increases from 0 to 1
    and must explicitly include ``RI/RM``. ``longitude_edges`` increases
    through exactly 360 degrees about the dipole axis, with any starting
    longitude. In the MAGE SM frame this is magnetic, not geographic,
    longitude. This label does not restrict coupling to longitude
    slices: magnetic reconstruction couples all patches. Radii are
    positive metres, ``RM > RI``; the signed moment is in T m³ for the
    axis-aligned dipole used by :func:`dipole_ribbon_quadrature`.

    A patch above ``RI/RM`` joins the two ionospheres and has ONE alpha.
    A patch below it has independent northern and southern gap segments.
    Alpha means ``j = alpha*B0``, in A/(T m²). It is piecewise constant
    in these local flux/longitude patches, not represented by a global
    analytic harmonic field. Jumps occur only across field-aligned patch
    boundaries, so ``div(j)=0`` also holds in the weak sense in the gap.

    Return ordinary arrays and scalar metadata. Segment ordering is
    closed, north cap, south cap, with longitude changing fastest:

    * ``segment_indices``: shape ``(2, Nflux, Nlongitude)``; northern
      and southern branches share indices only in the closed region.
    * ``hemisphere``: 0 for closed, +1 for north cap, -1 for south cap.
    * ``psi``, ``phi``, ``endpoint_theta``: centerline labels and the
      two endpoint colatitudes in degrees, ready for ribbon quadrature.
      Closed lines run north to south; cap lines run RI to RM.
    * ``endpoint_r``: endpoint radii in metres, shape ``(2,Nsegments)``.
    * ``endpoint_area``: exact spherical patch areas in m², same shape.
    * ``endpoint_magnetic_flux``: exact integrals of positive-radial B0
      over those patches in Wb, with dipole polarity retained.
    * ``current_balance_weights``: net inner-sphere radial current per
      unit alpha. Closed segments contribute zero; north/south caps have
      opposite signed flux measures. A globally curl-generated magnetic
      field requires ``current_balance_weights @ alpha == 0``. This
      physical constraint is returned, NOT imposed or regularized here.

    Edges and the three physical parameters are also retained for
    :func:`dipole_segment_current_operator`. Centerline sampling is not
    exact integration of arbitrary fields across a patch.
    No pole cutoff or equator displacement is introduced: sample labels
    are strictly inside their finite-area patches.
    """
    xp = get_array_module(flux_edges, longitude_edges, inner_radius, outer_radius, dipole_moment)
    radii = xp.asarray([inner_radius, outer_radius], dtype=float)
    moment = xp.asarray(dipole_moment, dtype=float)
    if radii.shape != (2,) or not bool(xp.all(xp.isfinite(radii) & (radii > 0))):
        raise ValueError("inner_radius and outer_radius must be finite positive scalar metres.")
    if not bool(radii[1] > radii[0]):
        raise ValueError("outer_radius must exceed inner_radius.")
    if moment.ndim != 0 or not bool(xp.isfinite(moment) & (moment != 0)):
        raise ValueError("dipole_moment must be a finite, nonzero scalar in T m³.")
    flux_edges = xp.asarray(flux_edges, dtype=float)
    longitude_edges = xp.asarray(longitude_edges, dtype=float)
    for name, edges in (("flux_edges", flux_edges), ("longitude_edges", longitude_edges)):
        if edges.ndim != 1 or edges.size < 2 or not bool(xp.all(xp.isfinite(edges))):
            raise ValueError(f"{name} must be a finite one-dimensional edge array.")
        if not bool(xp.all(xp.diff(edges) > 0)):
            raise ValueError(f"{name} must be strictly increasing.")
    if not bool((flux_edges[0] == 0) & (flux_edges[-1] == 1)):
        raise ValueError("flux_edges must span exactly 0 to 1.")
    boundary = radii[0] / radii[1]
    if not bool(xp.any(flux_edges == boundary)):
        raise ValueError("flux_edges must explicitly include inner_radius/outer_radius.")
    if not bool(longitude_edges[-1] - longitude_edges[0] == 360):
        raise ValueError("longitude_edges must span exactly 360 degrees.")

    cap_count = int(xp.searchsorted(flux_edges, boundary))
    longitude_count = longitude_edges.size - 1
    closed_count = flux_edges.size - 1 - cap_count
    closed_size, cap_size = closed_count * longitude_count, cap_count * longitude_count
    closed = xp.arange(closed_size).reshape(closed_count, longitude_count)
    north = xp.arange(closed_size, closed_size + cap_size).reshape(cap_count, longitude_count)
    south = xp.arange(closed_size + cap_size, closed_size + 2 * cap_size).reshape(
        cap_count, longitude_count
    )
    segment_indices = xp.stack((xp.concatenate((north, closed)), xp.concatenate((south, closed))))
    flux_bins = xp.repeat(
        xp.concatenate(
            (xp.arange(cap_count, flux_edges.size - 1), xp.arange(cap_count), xp.arange(cap_count))
        ),
        longitude_count,
    )
    longitude_bins = xp.tile(xp.arange(longitude_count), closed_count + 2 * cap_count)
    lower, upper = flux_edges[flux_bins], flux_edges[flux_bins + 1]
    label = (lower + upper) / 2
    phi = (longitude_edges[longitude_bins] + longitude_edges[longitude_bins + 1]) / 2
    dphi = xp.deg2rad(xp.diff(longitude_edges)[longitude_bins])
    hemisphere = xp.concatenate(
        (
            xp.zeros(closed_size, dtype=int),
            xp.ones(cap_size, dtype=int),
            -xp.ones(cap_size, dtype=int),
        )
    )
    theta_inner = xp.rad2deg(xp.arcsin(xp.sqrt(label)))
    # Apply arcsin only to caps; closed-line apices lie below RM.
    cap_theta_outer = xp.rad2deg(xp.arcsin(xp.sqrt(label[closed_size:] / boundary)))
    theta_start = xp.where(hemisphere < 0, 180 - theta_inner, theta_inner)
    theta_end = xp.concatenate(
        (
            180 - theta_inner[:closed_size],
            cap_theta_outer[:cap_size],
            180 - cap_theta_outer[cap_size:],
        )
    )
    inner_area = radii[0] ** 2 * (xp.sqrt(1 - lower) - xp.sqrt(1 - upper)) * dphi
    outer_area = (
        radii[1] ** 2
        * (
            xp.sqrt(1 - lower[closed_size:] / boundary)
            - xp.sqrt(1 - upper[closed_size:] / boundary)
        )
        * dphi[closed_size:]
    )
    north_flux = moment / radii[0] * (upper - lower) * dphi
    start_flux = xp.where(hemisphere < 0, -north_flux, north_flux)
    end_flux = xp.where(hemisphere == 0, -north_flux, start_flux)
    return {
        "flux_edges": flux_edges,
        "longitude_edges": longitude_edges,
        "inner_radius": radii[0],
        "outer_radius": radii[1],
        "dipole_moment": moment,
        "segment_indices": segment_indices,
        "hemisphere": hemisphere,
        "psi": moment / radii[0] * label,
        "phi": phi,
        "endpoint_theta": xp.stack((theta_start, theta_end)),
        "endpoint_r": xp.stack(
            (xp.full_like(label, radii[0]), xp.where(hemisphere == 0, radii[0], radii[1]))
        ),
        "endpoint_area": xp.stack(
            (inner_area, xp.concatenate((inner_area[:closed_size], outer_area)))
        ),
        "endpoint_magnetic_flux": xp.stack((start_flux, end_flux)),
        "current_balance_weights": xp.where(hemisphere == 0, 0, start_flux),
    }


def dipole_boundary_grid(
    currents,
    order,
    longitude_count,
    *,
    panels=1,
    cap_coordinate="cosine",
    closed_coordinate="cosine",
):
    """Spherical quadrature resolving both dipole endpoint partitions.

    ``currents`` is a DipoleCurrentBasis or the dictionary returned by
    dipole_gap_segments. Split cos(theta) at the connectivity boundary
    (and every flux-patch edge for a dictionary), on both RI and RM.
    Use `order` Gauss nodes per panel and uniform longitude. Each
    integration interval has `panels` equal panels in its integration
    coordinate. Moderate-order composite rules permit refinement without
    the extreme endpoint clustering of one very high-order rule.
    Discontinuous junction traces are integrated on separate sides.

    The current basis permits an integrable cap current whose magnetic
    field has a square-root cusp at the inner footprint. On each cap
    use mu=c+(1-c)*t², t in [0,1], mirrored in the south, with its
    exact Jacobian. This changes the integration coordinate, not the
    physical field, and requires no offset or smoothing. Alternatively,
    ``cap_coordinate="angle"`` uses theta=theta_h*(1-t²), with Jacobian
    2*theta_h*t*sin(theta). This also resolves the footprint cusp but
    distributes high-degree harmonic oscillations more evenly near the
    pole. Refine order and panels independently; neither coordinate
    guarantees accuracy at an arbitrary field degree. Patch dictionaries
    retain ordinary Gaussian cos(theta) quadrature. Returned weights
    integrate solid angle, whose total is 4*pi.
    For a current basis, closed_coordinate='sine' also grades the
    closed band with mu=c*sin(pi*x/2). Its exact Jacobian resolves
    a closed-side square-root cusp without displacing a singularity.

    Grid metadata and Gaussian nodes are constructed on the CPU.
    This geometry is independent of the magnetic basis and backend.
    """
    order, longitude_count, panels = map(operator.index, (order, longitude_count, panels))
    if min(order, longitude_count, panels) < 1:
        raise ValueError("order, longitude_count and panels must be positive integers.")
    if cap_coordinate not in ("cosine", "angle"):
        raise ValueError("cap_coordinate must be 'cosine' or 'angle'.")
    if closed_coordinate not in ("cosine", "sine"):
        raise ValueError("closed_coordinate must be 'cosine' or 'sine'.")
    current_basis = isinstance(currents, DipoleCurrentBasis)
    if not current_basis and (cap_coordinate != "cosine" or closed_coordinate != "cosine"):
        raise ValueError("Graded angular quadrature requires a DipoleCurrentBasis.")
    if current_basis:
        limit = currents.inner_radius / currents.outer_radius
        flux = np.array([0, limit, 1])
    else:
        flux = np.asarray(currents["flux_edges"])
        limit = float(currents["inner_radius"] / currents["outer_radius"])
    cosine = np.r_[np.sqrt(1 - flux), np.sqrt((limit - flux[flux <= limit]) / limit)]
    edges = np.unique(np.r_[-cosine, cosine])
    nodes, node_weights = roots_legendre(order)
    t = (nodes + 1) / 2
    if panels != 1:
        # Form the angular cap coordinate directly on [0,1]; mapping
        # first to [-1,1] and back loses precision at its endpoints.
        cap_edges = np.linspace(0, 1, panels + 1)
        t = (
            (cap_edges[:-1] + cap_edges[1:])[:, None] + np.diff(cap_edges)[:, None] * nodes
        ).ravel() / 2
        panel_edges = np.linspace(-1, 1, panels + 1)
        nodes = (
            (panel_edges[:-1] + panel_edges[1:])[:, None] + np.diff(panel_edges)[:, None] * nodes
        ).ravel() / 2
        node_weights = (np.diff(panel_edges)[:, None] * node_weights / 2).ravel()
    mu = ((edges[:-1] + edges[1:])[:, None] + np.diff(edges)[:, None] * nodes) / 2
    weights = np.diff(edges)[:, None] * node_weights / 2
    theta = np.rad2deg(np.arccos(mu))
    if current_basis:
        c = np.sqrt(1 - limit)
        if cap_coordinate == "cosine":
            t = (nodes + 1) / 2
            cap_mu = c + (1 - c) * t**2
            cap_weights = (1 - c) * t * node_weights
            theta[0], theta[-1] = (
                np.rad2deg(np.arccos(-cap_mu[::-1])),
                np.rad2deg(np.arccos(cap_mu)),
            )
        else:
            theta_h = np.arcsin(np.sqrt(limit))
            north = theta_h * (1 - t**2)
            cap_weights = theta_h * t * np.sin(north) * node_weights
            # Keep the angle itself: cos followed by arccos needlessly
            # loses coordinate precision near the pole.
            theta[0], theta[-1] = 180 - np.rad2deg(north[::-1]), np.rad2deg(north)
        weights[0], weights[-1] = cap_weights[::-1], cap_weights
        if closed_coordinate == "sine":
            x = mu[1:-1] / c
            theta[1:-1] = np.rad2deg(np.arccos(c * np.sin(np.pi * x / 2)))
            weights[1:-1] *= np.pi / 2 * np.cos(np.pi * x / 2)
    weights = weights.ravel()
    theta, phi = np.meshgrid(
        theta.ravel(), np.arange(longitude_count) * 360 / longitude_count, indexing="ij"
    )
    area = np.broadcast_to(weights[:, None] * 2 * np.pi / longitude_count, theta.shape)
    return SphericalGrid(theta=theta, phi=phi, area_weights=area)


def dipole_segment_current_operator(segments, r, theta, phi):
    """Evaluate local segment alpha as spherical ``(jr,jtheta,jphi)``.

    ``segments`` comes from :func:`dipole_gap_segments`. Coordinates
    broadcast to a nonempty array: r is metres inside the closed radial
    gap, theta is colatitude in [0,180] degrees, phi is longitude in
    degrees. Output is flattened in C order to ``(3,Npoints)`` in A/m²;
    input has one alpha per segment in A/(T m²). Trailing batch axes,
    adjoints and NumPy/JAX use the ordinary LinearMap contract.

    The map evaluates the exact dipole B0 and gathers the piecewise
    constant alpha by invariant flux label and longitude. Closed lines
    share alpha through their apex; cap values remain independent.
    Boundary labels select the patch on their increasing side, with the
    final flux edge included in the last patch and longitude periodic.
    At the axis, supplied phi selects that patch's one-sided trace:
    a discontinuous patch field has no unique value at a shared vertex.
    These trace conventions do not shift coordinates or add constraints.

    Geometry is fixed at construction. Global net-current compatibility
    remains explicit: ``current_balance_weights @ alpha = 0``.
    This evaluation does not silently balance the input.
    """
    xp = get_array_module(r, theta, phi, segments["flux_edges"])
    r, theta, phi = xp.broadcast_arrays(
        *(xp.asarray(value, dtype=float) for value in (r, theta, phi))
    )
    if r.size == 0 or not bool(xp.all(xp.isfinite(r) & xp.isfinite(theta) & xp.isfinite(phi))):
        raise ValueError("Evaluation coordinates must be finite and nonempty.")
    if not bool(xp.all((r >= segments["inner_radius"]) & (r <= segments["outer_radius"]))):
        raise ValueError("Evaluation radii must lie between the gap boundaries.")
    if not bool(xp.all((theta >= 0) & (theta <= 180))):
        raise ValueError("theta must lie between 0 and 180 degrees.")
    r, theta, phi = r.ravel(), theta.ravel(), phi.ravel()
    radians = xp.deg2rad(theta)
    label = segments["inner_radius"] / r * xp.sin(radians) ** 2
    longitude_edges = segments["longitude_edges"]
    longitude = longitude_edges[0] + (phi - longitude_edges[0]) % 360
    flux_index = xp.minimum(
        xp.searchsorted(segments["flux_edges"], label, side="right") - 1,
        segments["flux_edges"].size - 2,
    )
    longitude_index = xp.searchsorted(longitude_edges, longitude, side="right") - 1
    indices = segments["segment_indices"][(theta > 90).astype(int), flux_index, longitude_index]
    B = (
        segments["dipole_moment"]
        / r**3
        * xp.stack((2 * xp.cos(radians), xp.sin(radians), xp.zeros_like(r)))
    )
    select = as_linear_map(
        take_linear_map((segments["psi"].size,), indices), output_shape=(1, r.size)
    )
    return pointwise_component_map(B[:, None]) @ select


def dipole_current_projection_operators(segments, basis, *, shell_edges, quadrature_order):
    """Integrate segment currents into SH radial cells and edges.

    Return the same radial-edge jr and cell-midpoint j_df coefficient
    maps as gap_current_projection_operators, in A/m². The input is
    one alpha per connected dipole segment, in A/(T m²).

    Integrate each constant-alpha patch separately. A global point-grid
    fit aliases moving patch edges into the radial current coefficients;
    differentiating those coefficients can then badly violate field
    alignment even when the magnetic energy remains well behaved.
    Here quadrature follows the physical patch intersections with each
    shell, including a partial patch at a closed line's apex.

    Longitude integrals of each Fourier mode are exact. Gauss-Legendre
    quadrature_order controls the cos(theta) integral inside each patch;
    refine it independently of the SH truncation and radial cells.
    No smoothing, rank truncation, balancing, or pole shift is applied.
    The supplied SH basis must omit the constant mode; callers impose
    current_balance_weights @ alpha = 0 before reconstruction.

    Coordinates and quadrature are prepared on the CPU; field integrals
    and the returned LinearMaps use the configured array backend.
    """
    if not isinstance(basis, SHBasis) or not basis.omits_constant_mode():
        raise ValueError("Dipole-current projection requires a mean-free SHBasis.")
    edges = np.asarray(shell_edges, dtype=float)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or np.any(np.diff(edges) <= 0)
        or edges[0] != segments["inner_radius"]
        or edges[-1] != segments["outer_radius"]
    ):
        raise ValueError("shell_edges must increase from inner_radius to outer_radius.")
    order = operator.index(quadrature_order)
    if order < 1:
        raise ValueError("quadrature_order must be a positive integer.")
    nodes, weights = roots_legendre(order)
    xp = get_array_module(segments["flux_edges"])
    flux_edges = np.asarray(segments["flux_edges"])
    longitude_edges = np.deg2rad(np.asarray(segments["longitude_edges"]))
    indices = np.asarray(segments["segment_indices"])
    a, moment = float(segments["inner_radius"]), float(segments["dipole_moment"])
    segment_count = segments["psi"].size

    # SH orthogonality fixes both norms without an evaluation grid.
    gradient_norms = 4 * xp.pi * basis.scalar_smoothness_operator().diagonal() ** 2
    norms = gradient_norms / xp.asarray(basis.n * (basis.n + 1))
    # P_nm(theta) is shared by the real cosine/sine harmonics. Evaluate
    # it at phi=0 using the basis's own normalization/backend, then
    # integrate the separate longitude factors analytically.
    cosine_columns = {pair: i for i, pair in enumerate(basis.cosine_index_pairs)}
    latitude_columns = xp.asarray(
        [cosine_columns[(n, m)] for n, m in zip(basis.n, basis.m, strict=True)]
    )
    sine = xp.asarray(np.arange(basis.coefficient_count) >= basis.cosine_degree.size)
    m = xp.asarray(basis.m)
    width = xp.asarray(np.diff(longitude_edges))[:, None]
    center = xp.asarray((longitude_edges[1:] + longitude_edges[:-1]) / 2)[:, None]
    integrated_amplitude = width * xp.sinc(m * width / (2 * xp.pi))
    longitude_integral = integrated_amplitude * xp.where(
        sine, xp.sin(m * center), xp.cos(m * center)
    )
    longitude_derivative_integral = (
        integrated_amplitude * m * xp.where(sine, xp.cos(m * center), -xp.sin(m * center))
    )

    maps = []
    for radii, component in ((edges, "radial"), ((edges[:-1] + edges[1:]) / 2, "horizontal")):
        if component == "horizontal" and basis.max_order == 0:
            # Axisymmetric d_phi(Y)=0: no divergence-free projection of
            # the dipole's meridional current, at any quadrature order.
            maps.append(
                as_linear_map(
                    xp.zeros((len(radii), basis.coefficient_count, segment_count)),
                    input_shape=(segment_count,),
                    output_shape=(len(radii), basis.coefficient_count),
                )
            )
            continue
        rows = []
        for radius in radii:
            limit = a / radius
            present = flux_edges[:-1] < limit
            lower = flux_edges[:-1][present]
            upper = np.minimum(flux_edges[1:][present], limit)
            mu_lower = np.sqrt((limit - upper) / limit)
            mu_upper = np.sqrt((limit - lower) / limit)
            mu = (mu_upper + mu_lower)[:, None] / 2
            mu = mu + (mu_upper - mu_lower)[:, None] / 2 * nodes
            dmu = (mu_upper - mu_lower)[:, None] / 2 * weights
            # hemisphere, flux patch, latitude quadrature, harmonic
            cosine = np.array([1, -1])[:, None, None] * mu[None]
            grid = SphericalGrid(theta=np.rad2deg(np.arccos(cosine)), phi=np.zeros_like(cosine))
            latitude = (
                basis.scalar_evaluation_operator(grid, persist=False)
                .to_array()[:, latitude_columns]
                .reshape(*cosine.shape, basis.coefficient_count)
            )
            if component == "radial":
                latitude_integral = xp.einsum(
                    "hfqk,hfq->hfk", latitude, xp.asarray(cosine * dmu[None])
                )
                integral = (
                    2
                    * moment
                    / radius**3
                    * latitude_integral[:, :, None]
                    * longitude_integral[None, None]
                )
                normalization = norms
            else:
                # (rhat x grad Y).j_h = -j_theta * grad_phi(Y).
                # sin(theta) in B_theta cancels that in grad_phi(Y).
                latitude_integral = xp.einsum("hfqk,fq->hfk", latitude, xp.asarray(dmu))
                integral = (
                    -moment
                    / radius**3
                    * latitude_integral[:, :, None]
                    * longitude_derivative_integral[None, None]
                )
                normalization = gradient_norms
            select = take_linear_map((segment_count,), indices[:, present].ravel())
            coefficients = (
                select.adjoint().matmat(integral.reshape(-1, basis.coefficient_count)).T
                / normalization[:, None]
            )
            rows.append(coefficients)
        maps.append(
            as_linear_map(
                xp.stack(rows),
                input_shape=(segment_count,),
                output_shape=(len(radii), basis.coefficient_count),
            )
        )
    return tuple(maps)


def dipole_ribbon_quadrature(
    psi,
    phi,
    theta_start,
    theta_end,
    *,
    dipole_moment,
    quadrature_order=24,
    radial_breaks=None,
    theta_breaks=None,
):
    """Sample magnetic ribbons of an axis-aligned dipole.

    The field-line labels are ``(psi, phi)``, where
    ``psi = dipole_moment * sin(theta)**2 / r`` is in T m² and ``phi``
    is longitude about the dipole axis. All angles are in degrees,
    matching ``SphericalGrid``; derivatives and flux covectors are per
    radian of phi, as in spherical differential operators.
    The signed dipole moment is in T m³;
    ``B0 = dipole_moment/r**3 * (2*cos(theta), sin(theta), 0)`` in
    orthonormal spherical ``(r, theta, phi)`` components. ``psi`` must
    have the same sign as the moment. No dipole polarity or hemisphere
    is inferred. A rotated dipole requires explicit coordinate rotation.

    Inputs broadcast to a one-dimensional collection of field lines.
    ``theta_start`` and ``theta_end`` are explicit endpoint colatitudes
    in degrees, strictly between the poles. Integration follows start
    to end, including decreasing theta or passage through the apex.
    This uses theta quadrature, not radial stepping; there is no
    division by ``dr/dtheta`` at the apex. The caller chooses the
    endpoints for an ionosphere-to-upper-boundary or conjugate segment.
    Optional increasing ``radial_breaks`` (metres) split the quadrature
    at both crossings of each radial cell edge. ``theta_breaks`` adds
    increasing colatitudes in degrees, independently resolving angular
    structure. Radial spacing alone can leave a large angular interval
    near an apex, even in a finely tabulated field. ``quadrature_order``
    applies per resulting interval. Refine the quadrature for the actual
    field being integrated; these knots change no magnetic states.
    Lines are padded with zero-weight intervals for rectangular arrays.

    Return ordinary arrays in a dictionary:

    * ``r``, ``theta``, ``phi``: quadrature coordinates, each shaped
      ``(lines, Q)``; Q includes any interval splitting. Metres for r,
      degrees for angles.
    * ``area_weights``: oriented ``(d x/dtheta) x (d x/dlabel) dtheta``
      with shape ``(2, 3, lines, Q)``. Label order is
      ``(psi, phi)`` and vector components are spherical. Units are
      m²/(T m²) for psi and m² for phi (angles are dimensionless).
    * ``endpoint_tangents``: ``d x/dlabel`` at fixed theta, with shape
      ``(2, 2, 3, lines)``: endpoint, label, component, line. These are
      chart tangents, NOT surface normals or unit vectors. Tangents
      along a spherical endpoint surface differ by a field-aligned
      vector; their contraction with an ideal ``E`` is identical.
    * ``endpoint_gradients``: gradients of (psi, phi), with the same
      shape as endpoint_tangents. These reconstruct an ideal vector
      from its two electric covectors, including at the dipole apex.
    * ``endpoint_r``, ``endpoint_theta``, ``endpoint_phi``: endpoint
      coordinates with shape ``(2, lines)`` in the same order.

    For ``E dot B0 = 0``, endpoint covectors obey
    ``e_end - e_start = -d(flux)/dt``. Both the potential and
    current-carrying parts of the evolving magnetic field contribute
    to this flux. Neither magnetic reconstruction nor a boundary
    condition is supplied by this geometric quadrature.

    Gauss-Legendre nodes are constructed once with SciPy on the CPU;
    geometric array calculations use the configured NumPy/JAX backend.
    """
    xp = get_array_module(psi, phi, theta_start, theta_end, dipole_moment)
    dipole_moment = xp.asarray(dipole_moment, dtype=float)
    if dipole_moment.ndim != 0 or not bool(xp.isfinite(dipole_moment) & (dipole_moment != 0)):
        raise ValueError("dipole_moment must be a finite, nonzero scalar in T m³.")
    psi, phi, theta_start, theta_end = xp.broadcast_arrays(
        *(
            xp.atleast_1d(xp.asarray(value, dtype=float))
            for value in (psi, phi, theta_start, theta_end)
        )
    )
    if psi.ndim != 1 or psi.size == 0:
        raise ValueError("Field-line labels and endpoints must broadcast to a nonempty 1D array.")
    if not bool(xp.all(xp.isfinite(psi) & (psi / dipole_moment > 0))):
        raise ValueError("psi must be finite, nonzero, and have the dipole moment's sign.")
    if not bool(xp.all(xp.isfinite(phi))):
        raise ValueError("phi must be finite, in degrees.")
    endpoints = xp.stack((theta_start, theta_end))
    if not bool(xp.all(xp.isfinite(endpoints) & (endpoints > 0) & (endpoints < 180))):
        raise ValueError("Endpoint theta must lie strictly between 0 and 180 degrees.")
    endpoints_radians = xp.deg2rad(endpoints)
    theta_start, theta_end = endpoints_radians
    quadrature_order = operator.index(quadrature_order)
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be a positive integer.")

    # r(psi, theta) = M sin²(theta)/psi. Angular quadrature remains
    # regular where the field line turns through its radial apex.
    nodes, weights = roots_legendre(quadrature_order)
    if radial_breaks is None and theta_breaks is None:
        half_interval = (theta_end - theta_start)[:, None] / 2
        theta = (theta_end + theta_start)[:, None] / 2 + half_interval * xp.asarray(nodes)
        dtheta = half_interval * xp.asarray(weights)
    else:
        lower, upper = xp.minimum(theta_start, theta_end), xp.maximum(theta_start, theta_end)
        crossings = []
        if radial_breaks is not None:
            breaks = xp.asarray(radial_breaks, dtype=float)
            if (
                breaks.ndim != 1
                or not bool(xp.all(xp.isfinite(breaks) & (breaks > 0)))
                or not bool(xp.all(xp.diff(breaks) > 0))
            ):
                raise ValueError("radial_breaks must be finite positive increasing radii.")
            fraction = psi[:, None] / dipole_moment * breaks
            # A sphere above the apex has no crossing. Its inactive
            # argument is limited, not a point on the actual path.
            north = xp.arcsin(xp.sqrt(xp.minimum(fraction, 1)))
            radial = xp.concatenate((north, xp.pi - north), axis=1)
            crossings.append(xp.where(xp.tile(fraction <= 1, (1, 2)), radial, lower[:, None]))
        if theta_breaks is not None:
            breaks = xp.asarray(theta_breaks, dtype=float)
            if (
                breaks.ndim != 1
                or not bool(xp.all(xp.isfinite(breaks) & (breaks > 0) & (breaks < 180)))
                or not bool(xp.all(xp.diff(breaks) > 0))
            ):
                raise ValueError(
                    "theta_breaks must be increasing colatitudes between 0 and 180 degrees."
                )
            crossings.append(xp.broadcast_to(xp.deg2rad(breaks), (psi.size, breaks.size)))
        crossings = xp.concatenate(crossings, axis=1)
        active = (crossings > lower[:, None]) & (crossings < upper[:, None])
        knots = xp.sort(
            xp.concatenate(
                (lower[:, None], xp.where(active, crossings, lower[:, None]), upper[:, None]),
                axis=1,
            ),
            axis=1,
        )
        left, right = knots[:, :-1], knots[:, 1:]
        # Retain one interval even for an entirely zero-length request.
        keep = xp.any(right > left, axis=0) | (xp.arange(left.shape[1]) == left.shape[1] - 1)
        left, right = left[:, keep, None], right[:, keep, None]
        theta = ((left + right + (right - left) * xp.asarray(nodes)) / 2).reshape(psi.size, -1)
        dtheta = ((right - left) * xp.asarray(weights) / 2).reshape(psi.size, -1)
        # Padding has exactly zero weight. Sample it inside the path,
        # not at a boundary whose recomputed radius may round outside.
        theta = xp.where(dtheta == 0, (lower + upper)[:, None] / 2, theta)
        reverse = (theta_end < theta_start)[:, None]
        theta = xp.where(reverse, theta[:, ::-1], theta)
        dtheta = xp.where(reverse, -dtheta[:, ::-1], dtheta)
    sin_theta, cos_theta = xp.sin(theta), xp.cos(theta)
    r = dipole_moment / psi[:, None] * sin_theta**2
    zero = xp.zeros_like(r)

    # x_theta × x_psi = r²/psi e_phi;
    # x_theta × x_phi = r² (sin(theta) e_r - 2 cos(theta) e_theta).
    area_psi = xp.stack((zero, zero, r**2 / psi[:, None]))
    area_phi = xp.stack((r**2 * sin_theta, -2 * r**2 * cos_theta, zero))
    area_weights = xp.stack((area_psi, area_phi)) * dtheta

    endpoint_r = dipole_moment / psi * xp.sin(endpoints_radians) ** 2
    endpoint_zero = xp.zeros_like(endpoint_r)
    tangent_psi = xp.stack((-endpoint_r / psi, endpoint_zero, endpoint_zero), axis=1)
    tangent_phi = xp.stack(
        (endpoint_zero, endpoint_zero, endpoint_r * xp.sin(endpoints_radians)), axis=1
    )
    gradient_psi = xp.stack(
        (-psi / endpoint_r, 2 * psi / (endpoint_r * xp.tan(endpoints_radians)), endpoint_zero),
        axis=1,
    )
    gradient_phi = xp.stack(
        (endpoint_zero, endpoint_zero, 1 / (endpoint_r * xp.sin(endpoints_radians))), axis=1
    )
    return {
        "r": r,
        "theta": xp.rad2deg(theta),
        "phi": xp.broadcast_to(phi[:, None], r.shape),
        "area_weights": area_weights,
        "endpoint_tangents": xp.stack((tangent_psi, tangent_phi), axis=1),
        "endpoint_gradients": xp.stack((gradient_psi, gradient_phi), axis=1),
        "endpoint_r": endpoint_r,
        "endpoint_theta": endpoints,
        "endpoint_phi": xp.broadcast_to(phi, endpoints.shape),
    }


def ribbon_electric_field_operators(ribbon):
    """Reconstruct ideal E at a ribbon endpoint from E_start and B_dot.

    ``ribbon`` describes a fixed field-line chart x(u1,u2,s), with
    x_s parallel to B0. It supplies ``area_weights`` with shape
    (2,3,lines,quadrature), and ``endpoint_tangents`` and
    ``endpoint_gradients`` with shape (2,2,3,lines): endpoint, label,
    component, line. These are x_ui and grad(ui), respectively.
    Each field and its geometry must use the same orthonormal frame;
    :func:`dipole_ribbon_quadrature` uses spherical components, but
    Cartesian traced geometry works too. Endpoints may be interior
    points, apices, or boundaries. No dipole symmetry is required here.
    Return ``transport, induction`` LinearMaps such that::

        E_end = transport(E_start) + induction(B_dot)

    E_start is the full (3,lines) field in V/m, perpendicular
    to B0. B_dot is the FULL magnetic-field rate in T/s on the ribbon
    quadrature, shaped (3,lines*quadrature). The output is (3,lines)
    in V/m. Trailing batch axes and adjoints are supported. Compose
    induction with magnetic reconstruction maps once to reuse it for
    state rates AND prescribed normal-field rates.

    The equations are e_end=e_start-flux_dot and
    E_end=e_1*grad(u1)+e_2*grad(u2). No division by B0r, electric
    fitting, or additional evolving state is needed. This enforces the
    two along-line Faraday equations. The remaining transverse equation
    follows only if div(B_dot)=0 and Faraday holds at the starting
    surface. Compare with the independently prescribed other-end E;
    this reconstruction does not enforce or repair either boundary law.
    """
    xp = get_array_module(ribbon["endpoint_gradients"])
    endpoint_vector = pointwise_component_map(xp.swapaxes(ribbon["endpoint_gradients"][1], 0, 1))
    start_covector = pointwise_component_map(ribbon["endpoint_tangents"][0])
    return (
        endpoint_vector @ start_covector,
        -endpoint_vector @ ribbon_flux_operator(ribbon["area_weights"]),
    )


def ribbon_flux_operator(area_weights):
    """Map sampled magnetic fields to transverse ribbon flux.

    ``area_weights`` has shape ``(2, 3, lines, quadrature)`` with label
    first and orthonormal vector component second. The map takes B in
    tesla, shaped ``(3, lines*quadrature)``. Its ``(2, lines)`` output
    is flux per transverse coordinate. Flatten quadrature coordinates in
    C order, with the quadrature index changing fastest, and use the
    same vector frame for B and weights. Trailing batch axes work for
    both the forward and adjoint actions.

    For fixed geometry and any compatible magnetic reconstruction map
    G, ``ribbon_flux_operator(weights) @ G`` is the precomputed state to
    ribbon-flux operator. No global dense quadrature matrix is built.
    Weights are borrowed; do not mutate them while the map is in use.
    """
    xp = get_array_module(area_weights)
    area_weights = xp.asarray(area_weights)
    if area_weights.ndim != 4 or area_weights.shape[:2] != (2, 3):
        raise ValueError("area_weights must have shape (2, 3, lines, quadrature).")
    if 0 in area_weights.shape[2:] or not bool(xp.all(xp.isfinite(area_weights))):
        raise ValueError("area_weights must contain finite, nonempty quadrature weights.")
    _, _, lines, quadrature = area_weights.shape
    input_size, output_size = 3 * lines * quadrature, 2 * lines

    def forward(values):
        xp = get_array_module(area_weights, values)
        sampled = values.reshape(3, lines, quadrature, -1)
        flux = xp.einsum("acnq,cnqk->ank", area_weights, sampled)
        return flux.reshape((output_size,) + values.shape[1:])

    def adjoint(values):
        xp = get_array_module(area_weights, values)
        flux = values.reshape(2, lines, -1)
        sampled = xp.einsum("acnq,ank->cnqk", xp.conj(area_weights), flux)
        return sampled.reshape((input_size,) + values.shape[1:])

    return LinearMap(
        (output_size, input_size),
        area_weights.dtype,
        forward,
        adjoint,
        matmat=forward,
        rmatmat=adjoint,
        backend_operands=(area_weights,),
        input_shape=(3, lines * quadrature),
        output_shape=(2, lines),
    )
