"""Physical magnetic-energy quadrature for continuous IGRF sources.

Project the *same transported currents* onto spherical shells and use
the radial Green inverse. Harmonic orthogonality then integrates energy,
including every cross term and the regular lower ball. The harmonic
cutoff is an energy-quadrature parameter, not a changed boundary field
or a truncation of the FAC state. Its convergence must be demonstrated.
No exterior-current energy, eigenvalue shift or fitted flux is included.
"""

import numpy as np
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import magnetic_modes, source_profile
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry


def boundary_flux_moments(
    geometry, basis, radius, *, radial_degree, longitude_degree, order, longitudes
):
    """Integrate Y_lm*j_r dS directly from conserved endpoint flux.

    These are source moments, not projected magnetic fields. They
    generate CF surface loads through the known inverse Laplacian.
    Both volume endpoints and zero-width half-sheet endpoints remain.
    Raw columns agree with the continuous-current reconstruction.
    """
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
    result = np.zeros((basis.coefficient_count, 3 * size + 2 * width))
    z, w = roots_legendre(order)
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    a, longitude = np.broadcast_arrays((z[:, None] + 1) * np.pi / 4, v)
    weights = np.broadcast_to(w[:, None] * np.pi / 4 * 2 * np.pi / longitudes, a.shape).ravel()
    for region in ("closed", "cap") if radius == INNER else ("cap",):
        x, flux = endpoint_sources(
            geometry[region]["boundaries"][radius],
            a,
            longitude,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        for leg in (0, 1):
            start = 0 if region == "closed" else (1 + leg) * size
            for begin in range(0, len(x), 256):
                part = slice(begin, begin + 256)
                Y = spherical_arrays(x[part, leg], basis)[2]
                result[:, start : start + size] += Y.T @ (weights[part, None] * flux[part, leg])
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, int(radius == INNER))))
    x, _ = tube_jacobian(geometry["cap"], labels)
    for leg, sign in enumerate((1, -1)):
        Y = spherical_arrays(x[:, leg], basis)[2]
        result[:, 3 * size + leg * width : 3 * size + (leg + 1) * width] = Y.T @ (
            (sign * flux * 2 * np.pi / longitudes)[:, None] * profile
        )
    return result


def shell_current_moments(
    geometry,
    basis,
    radius,
    *,
    radial_degree,
    longitude_degree,
    order,
    longitudes,
    coordinates=None,
):
    """Integrate (jr,jcf,jdf), with source axes matching the load maps.

    Conserved tube flux gives j dS = +/- alpha F X_f/|r_f| da dv.
    Thus this is the current of the actual interpolated source curves,
    not a separately fitted IGRF current. A square-root coordinate
    resolves closed apices. A sinh coordinate resolves the cap's
    near-grazing logarithm at each strictly interior sampling sphere.
    Optional coordinates contract raw profiles before integration.
    They can describe a trial basis or just saved states and rates.
    """
    if not INNER < radius < OUTER:
        raise ValueError("Current moments require a sphere strictly inside the gap.")
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
    n = np.asarray(basis.n)
    norm = radius**2 * 4 * np.pi / (2 * n + 1)
    count = 3 * size + 2 * width if coordinates is None else coordinates.shape[1]
    result = np.zeros((3, len(n), count))
    nodes, weights = roots_legendre(order)
    s, ws = (nodes + 1) / 2, weights / 2
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    for region in ("closed", "cap"):
        if region == "closed":
            # Keep the small apex-to-sphere distances in factored
            # form. Forming u and then subtracting radius can round
            # u-radius to zero at a valid interior quadrature node.
            inner_distance = np.sqrt(radius - INNER + (OUTER - radius) * s**2)
            outer_distance = np.sqrt((OUTER - radius) * (1 - s**2))
            angle = np.arctan2(inner_distance, outer_distance)
            wa = ws * (OUTER - radius) * s / (inner_distance * outer_distance)
            fraction = np.sqrt(OUTER - radius) * s / inner_distance
        else:
            # Separate the grazing scale from the ordinary angular
            # variation. Both panels cover the exact source domain;
            # their geometric-mean split is a quadrature coordinate,
            # not a current cutoff or a physical transition width.
            epsilon = np.sqrt((OUTER - radius) / OUTER)
            split = np.sqrt(epsilon * np.pi / 2)
            extent = np.arcsinh(split / epsilon)
            angle = np.r_[epsilon * np.sinh(extent * s), split + (np.pi / 2 - split) * s]
            wa = np.r_[ws * extent * epsilon * np.cosh(extent * s), ws * (np.pi / 2 - split)]
            cap_angles, cap_weights = angle, wa
            # Rationalized root of R-r = linear*f + quadratic*f^2.
            quadratic = -tube_radius("cap", angle, 1)[1] - (OUTER - INNER)
            linear = OUTER - INNER - quadratic
            fraction = (
                2
                * (OUTER - radius)
                / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
            )
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        labels = np.column_stack(
            (a.ravel(), longitude.ravel(), np.broadcast_to(fraction[:, None], a.shape).ravel())
        )
        x, dx = tube_jacobian(geometry[region], labels)
        flux = current_flux_density(
            geometry[region]["boundaries"][INNER],
            a,
            longitude,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
        rf = abs(tube_radius(region, labels[:, 0], labels[:, 2])[1])
        measure = np.broadcast_to(wa[:, None], a.shape).ravel() * 2 * np.pi / longitudes / rf
        # Bound harmonic-evaluation storage, independently of source
        # or harmonic resolution. All source nodes and modes remain.
        for begin in range(0, len(x), 256):
            part = slice(begin, begin + 256)
            for leg, direction in enumerate((-1, 1)):
                _, normal, Y, gradient = spherical_arrays(x[part, leg], basis)
                start = 0 if region == "closed" else (1 + leg) * size
                dest = slice(start, start + size)
                profile = flux[part] if coordinates is None else flux[part] @ coordinates[dest]
                tangent = direction * dx[part, 2, leg]
                weighted = measure[part, None] * profile
                if coordinates is not None:
                    dest = slice(None)
                jr = np.sum(normal * tangent, axis=-1)[:, None] * weighted
                result[0, :, dest] += (Y.T @ jr) / norm[:, None]
                # Contract the common field-line tangent first. Every
                # source column differs only by its scalar flux. This
                # avoids three point-by-harmonic-by-source products.
                for component, vector in enumerate((tangent, np.cross(tangent, normal)), start=1):
                    test = np.einsum("pck,pc->pk", gradient, vector)
                    result[component, :, dest] += test.T @ weighted / (norm * n * (n + 1))[:, None]
    # The separating half sheets are independent sources, not a limit
    # of a bounded volume alpha and not a finite-width regularization.
    labels = np.column_stack(
        (np.zeros(longitudes), v, np.full(longitudes, np.sqrt((OUTER - radius) / (OUTER - INNER))))
    )
    x, dx = tube_jacobian(geometry["cap"], labels)
    sheet = tube_sheet_geometry(geometry["cap"])
    F = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    rf = abs(tube_radius("cap", labels[:, 0], labels[:, 2])[1])
    for leg, direction in enumerate((-1, 1)):
        _, normal, Y, gradient = spherical_arrays(x[:, leg], basis)
        dest = slice(3 * size + leg * width, 3 * size + (leg + 1) * width)
        amplitudes = profile if coordinates is None else profile @ coordinates[dest]
        tangent = direction * dx[:, 2, leg]
        weighted = (F * (2 * np.pi / longitudes / rf))[:, None] * amplitudes
        if coordinates is not None:
            dest = slice(None)
        jr = np.sum(normal * tangent, axis=-1)[:, None] * weighted
        result[0, :, dest] += (Y.T @ jr) / norm[:, None]
        for component, vector in enumerate((tangent, np.cross(tangent, normal)), start=1):
            test = np.einsum("pck,pc->pk", gradient, vector)
            result[component, :, dest] += test.T @ weighted / (norm * n * (n + 1))[:, None]
    # Add the exact integral of the subtracted cap kernel minus its
    # quadrature integral. C is the coefficient of log(t), so the
    # singular angular integrand is -C/sqrt(angle^2+t^2/R).
    epsilon = np.sqrt((OUTER - radius) / OUTER)
    approximate = np.sum(cap_weights / np.sqrt(cap_angles**2 + epsilon**2))
    exact = np.arcsinh(np.pi / (2 * epsilon))
    logarithmic = grazing_current_log_coefficients(
        geometry,
        basis,
        coordinates,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        longitudes=longitudes,
    )
    result[1:] += (approximate - exact) * logarithmic[1:]
    return result


def grazing_current_log_coefficients(
    geometry, basis, coordinates, *, radial_degree, longitude_degree, longitudes
):
    """Leading radial logarithms from the prescribed grazing cap FAC.

    Put t=sqrt(R-r). Near the upper grazing curve,
    |r_f|=2*sqrt(R-a)*sqrt(R*angle^2+t^2) to leading order.
    Its cap source integral therefore contributes -log(t)/sqrt(R).
    Evaluate the coefficient at the curve, not at a displaced point.
    Closed currents and the independent sheets add no such logarithm.

    Return coefficients of (t^2*log(t), t*log(t), t*log(t)) in the
    factored (jr,t*jcf,t*jdf) moments. Solenoidality fixes the first
    coefficient from the second: Cjr=-l(l+1)*Ccf/R.
    """
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    labels = np.column_stack((np.zeros_like(v), v, np.zeros_like(v)))
    x, jac = tube_jacobian(geometry["cap"], labels)
    flux = current_flux_density(
        geometry["cap"]["boundaries"][INNER],
        np.zeros_like(v),
        v,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    norm = OUTER**2 * 4 * np.pi / (2 * ell + 1)
    size = (radial_degree + 1) * (2 * longitude_degree + 1)
    count = (
        3 * size + 2 * (2 * longitude_degree + 1) if coordinates is None else coordinates.shape[1]
    )
    result = np.zeros((3, len(ell), count))
    for leg, direction in enumerate((-1, 1)):
        _, normal, _, gradient = spherical_arrays(x[:, leg], basis)
        selected = slice((1 + leg) * size, (2 + leg) * size)
        weighted = flux.copy() if coordinates is None else flux @ coordinates[selected]
        weighted *= -(2 * np.pi / longitudes) / (2 * np.sqrt(OUTER * (OUTER - INNER)))
        tangent = direction * jac[:, 2, leg]
        for component, vector in enumerate((tangent, np.cross(tangent, normal)), start=1):
            test = np.einsum("pck,pc->pk", gradient, vector)
            result[component, :, selected if coordinates is None else slice(None)] += (
                test.T @ weighted
            ) / (norm * N)[:, None]
    result[0] = -N[:, None] * result[1] / OUTER
    return result


def potential_source_moments(
    field, geometry, basis, *, radial_degree, longitude_degree, order, longitudes
):
    """Harmonic moments of the exact lower and upper lifting sources."""
    width, size = 2 * longitude_degree + 1, (radial_degree + 1) * (2 * longitude_degree + 1)
    lower = np.zeros((basis.coefficient_count, 2 * size + 2 * width))
    nodes, weights = roots_legendre(order)
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    a, longitude = np.broadcast_arrays((nodes[:, None] + 1) * np.pi / 4, v)
    labels = np.column_stack((a.ravel(), longitude.ravel(), np.ones(a.size)))
    x, dx = tube_jacobian(geometry["cap"], labels)
    flux = current_flux_density(
        geometry["cap"]["boundaries"][INNER],
        a,
        longitude,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        cap_profile="grazing",
    )
    measure = (
        np.broadcast_to(weights[:, None] * np.pi / 4, a.shape).ravel() * 2 * np.pi / longitudes
    )
    for leg, sign in enumerate((1, -1)):
        weight = footprint_transmission_factor(field, x[:, leg], dx[:, 1, leg])
        for begin in range(0, len(x), 256):
            part = slice(begin, begin + 256)
            Y = spherical_arrays(x[part, leg], basis)[2]
            lower[:, leg * size : (leg + 1) * size] += Y.T @ (
                (sign * measure[part] * weight[part])[:, None] * flux[part]
            )
    sheet = tube_sheet_geometry(geometry["cap"])
    F = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    x, dx = tube_jacobian(geometry["cap"], labels)
    for leg, sign in enumerate((1, -1)):
        Y = spherical_arrays(x[:, leg], basis)[2]
        weight = footprint_transmission_factor(field, x[:, leg], dx[:, 1, leg])
        lower[:, 2 * size + leg * width : 2 * size + (leg + 1) * width] = Y.T @ (
            (sign * F * weight * 2 * np.pi / longitudes)[:, None] * profile
        )
    labels[:, 2] = 0
    x, dx = tube_jacobian(geometry["cap"], labels)
    normal = x[:, 0] / OUTER
    tangent = dx[:, 1, 0] / np.linalg.norm(dx[:, 1, 0], axis=-1)[:, None]
    transverse = np.cross(tangent, normal)
    ratio = np.einsum("pc,pc->p", dx[:, 2, 1], tangent) / np.einsum(
        "pc,pc->p", dx[:, 2, 1], transverse
    )
    Y = spherical_arrays(x[:, 0], basis)[2]
    upper = Y.T @ ((F * ratio * np.pi / longitudes)[:, None] * profile)
    return lower, upper


def energy_modes(
    currents, normal_degree, radius, lower_moments, upper_moments, *, upper_degree=None
):
    """Full (Br,Bcf,Bdf) coefficients, before squaring or restricting.

    Scalar lower kernel: (a/r)^(l+1) P_l/[4*pi*(l+1)].
    Scalar upper kernel: (r/R)^l (2*l+1) P_l/[4*pi*l*(l+1)].
    Both are gradients. The upper lifting multiplies sigma0-sigma1;
    its factor one half is already in upper_moments.
    """
    radius = float(radius)
    n = np.asarray(currents["basis"].n)
    normal_count = np.count_nonzero(n <= normal_degree)
    upper_degree = normal_degree if upper_degree is None else upper_degree
    extra = np.flatnonzero((n > normal_degree) & (n <= upper_degree))
    smooth = 2 * normal_count + len(extra)
    base = magnetic_modes(currents, normal_degree, [radius])[0]
    lower_potential = (INNER / radius) ** (n + 1) / (4 * np.pi * (n + 1))
    modes = np.concatenate(
        (
            base[..., : 2 * normal_count],
            np.zeros((3, len(n), len(extra) + lower_moments.shape[1])),
            base[..., 2 * normal_count :],
        ),
        axis=-1,
    )
    columns = 2 * normal_count + np.arange(len(extra))
    regular = (radius / OUTER) ** n[extra] / radius
    modes[0, extra, columns] = n[extra] * regular
    modes[1, extra, columns] = regular
    cap = slice(smooth, smooth + lower_moments.shape[1])
    modes[0, :, cap] = (-(n + 1) * lower_potential / radius)[:, None] * lower_moments
    modes[1, :, cap] = (lower_potential / radius)[:, None] * lower_moments
    upper_potential = (radius / OUTER) ** n * (2 * n + 1) / (4 * np.pi * n * (n + 1))
    width = upper_moments.shape[1]
    Q = currents["current_coordinates"]
    lifting = upper_moments @ (Q[-2 * width : -width] - Q[-width:])
    modes[0, :, cap.stop :] += (n * upper_potential / radius)[:, None] * lifting
    modes[1, :, cap.stop :] += (upper_potential / radius)[:, None] * lifting
    return modes


def prepare_energy_currents(
    geometry,
    basis,
    coordinates,
    *,
    radial_order,
    radial_degree,
    longitude_degree,
    order,
    longitudes,
):
    """Interpolate regular radial factors of the unchanged FAC modes."""
    z = np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    values = np.empty((radial_order, 3, basis.coefficient_count, coordinates.shape[1]))
    for i, (r, factor) in enumerate(zip(OUTER - t**2, t, strict=True)):
        moments = shell_current_moments(
            geometry,
            basis,
            r,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            order=order,
            longitudes=longitudes,
            coordinates=coordinates,
        )
        values[i] = moments * np.array([1, factor, factor])[:, None, None]
        print(f"Energy source sphere {i + 1}/{radial_order}", flush=True)
    # At first-kind Chebyshev nodes this cosine transform is exactly
    # the interpolation formula. Avoid copying all source arrays into
    # a list, a stacked array, and a dense Vandermonde solve.
    coefficients = dct(values, type=2, axis=0, overwrite_x=True)
    coefficients /= radial_order
    coefficients[0] /= 2
    return dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=coefficients,
        current_coordinates=coordinates,
    )


def magnetic_energy(
    currents, normal_degree, lower_moments, upper_moments, *, order, upper_degree=None
):
    """Integrate gap plus ball, with cross terms, in B*^2 L^3/mu0."""
    n = np.asarray(currents["basis"].n)
    norm = 4 * np.pi / (2 * n + 1)
    nodes, weights = roots_legendre(order)
    t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
    radii = OUTER - t**2
    wr = np.sqrt(OUTER - INNER) * t * weights * radii**2
    inner = energy_modes(
        currents, normal_degree, INNER, lower_moments, upper_moments, upper_degree=upper_degree
    )[0]
    ball = inner.T @ ((INNER**3 * norm / n)[:, None] * inner)
    H = ball.copy()
    for radius, weight in zip(radii, wr, strict=True):
        b = energy_modes(
            currents,
            normal_degree,
            radius,
            lower_moments,
            upper_moments,
            upper_degree=upper_degree,
        )
        metric = weight * norm[None] * np.array([np.ones_like(n), n * (n + 1), n * (n + 1)])
        H += np.einsum("cki,ckj,ck->ij", b, b, metric, optimize=True)
    return H, ball
