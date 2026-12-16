"""Physical magnetic-energy quadrature for continuous IGRF sources.

Project the *same transported currents* onto spherical shells and use
the radial Green inverse. Harmonic orthogonality then integrates energy,
including every cross term and the regular lower ball. The harmonic
cutoff is an energy-quadrature parameter, not a changed boundary field
or a truncation of the FAC state. Its convergence must be demonstrated.
No exterior-current energy, eigenvalue shift or fitted flux is included.
"""

import os

import numpy as np
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import magnetic_modes, source_profile
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry


def source_pairings(points, basis, values, *, vector=False, method="direct"):
    """Pair source measures with Schmidt harmonics or gradients.

    Values already contain quadrature measures: (point,field) for a
    scalar, or (point,Cartesian,field) for a vector. Vector output is
    (CF/DF,harmonic,field), paired with grad_Omega Y and n cross
    grad_Omega Y. No inverse fit, resampling or source projection is
    used. The optional CPU DUCC adjoint evaluates the same weighted
    sums on the same arbitrary source points. Its complex orthonormal
    convention is converted explicitly to Kompe's real Schmidt basis.
    """
    points, values = np.asarray(points), np.asarray(values)
    if method == "direct":
        shape = ((2,) if vector else ()) + (basis.coefficient_count, values.shape[-1])
        result = np.zeros(shape)
        for start in range(0, len(points), 256):
            part = slice(start, start + 256)
            _, normal, Y, gradient = spherical_arrays(points[part], basis, include_gradient=vector)
            if vector:
                result[0] += np.einsum("pck,pcf->kf", gradient, values[part])
                result[1] += np.einsum(
                    "pck,pcf->kf", gradient, np.cross(values[part], normal[..., None], axis=1)
                )
            else:
                result += Y.T @ values[part]
        return result
    if method != "ducc":
        raise ValueError("Harmonic source integration uses 'direct' or 'ducc'.")
    if not basis.schmidt_quasi_normalized:
        raise ValueError("This source audit uses real Schmidt-normalized harmonics.")
    from ducc0.sht import adjoint_synthesis_general

    normal = points / np.linalg.norm(points, axis=1)[:, None]
    theta = np.arctan2(np.linalg.norm(normal[:, :2], axis=1), normal[:, 2])
    phi = np.mod(np.arctan2(normal[:, 1], normal[:, 0]), 2 * np.pi)
    location = np.column_stack((theta, phi))
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    packed = m * (2 * basis.max_degree + 1 - m) // 2 + ell
    cosine_count = np.size(basis.cosine_degree)
    factor = (-1.0) ** m * np.sqrt(4 * np.pi / (2 * ell + 1) * np.where(m == 0, 1, 2))
    if vector:
        etheta = np.column_stack(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
        )
        ephi = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        maps = np.einsum("cpi,pif->fcp", np.stack((etheta, ephi)), values)
        factor *= np.sqrt(ell * (ell + 1))
    else:
        maps = values.T[:, None]
    result = []
    for field in maps:
        alm = adjoint_synthesis_general(
            map=field,
            spin=int(vector),
            lmax=basis.max_degree,
            mmax=basis.max_order,
            loc=location,
            epsilon=3e-13,
            nthreads=1 if os.environ.get("OMP_NUM_THREADS") == "1" else 2,
        )[:, packed]
        real = np.concatenate((alm[:, :cosine_count].real, -alm[:, cosine_count:].imag), axis=1)
        result.append(real * factor)
    paired = np.stack(result, axis=-1)
    return paired if vector else paired[0]


def source_synthesis(points, basis, coefficients, *, vector=False, method="direct"):
    """Euclidean adjoint of ``source_pairings``, on identical nodes.

    Scalar coefficients have axes (harmonic,field); vector coefficients
    have (CF/DF,harmonic,field). Return scalar values or Cartesian
    tangential vectors. No quadrature weights belong here: the source
    pairing receives integrated source measures, so its transpose must
    return unweighted test values. This explicit CPU transform lets an
    energy action return work to source coordinates without constructing
    a point-by-harmonic matrix.
    """
    points, coefficients = np.asarray(points), np.asarray(coefficients)
    if method == "direct":
        shape = (len(points),) + ((3,) if vector else ()) + (coefficients.shape[-1],)
        result = np.empty(shape)
        for start in range(0, len(points), 256):
            part = slice(start, start + 256)
            _, normal, Y, gradient = spherical_arrays(points[part], basis, include_gradient=vector)
            if vector:
                result[part] = gradient @ coefficients[0]
                result[part] += np.cross(normal[..., None], gradient, axis=1) @ coefficients[1]
            else:
                result[part] = Y @ coefficients
        return result
    if method != "ducc":
        raise ValueError("Harmonic source integration uses 'direct' or 'ducc'.")
    if not basis.schmidt_quasi_normalized:
        raise ValueError("This source audit uses real Schmidt-normalized harmonics.")
    from ducc0.sht import synthesis_general

    normal = points / np.linalg.norm(points, axis=1)[:, None]
    theta = np.arctan2(np.linalg.norm(normal[:, :2], axis=1), normal[:, 2])
    phi = np.mod(np.arctan2(normal[:, 1], normal[:, 0]), 2 * np.pi)
    location = np.column_stack((theta, phi))
    ell, m = np.asarray(basis.n), np.asarray(basis.m)
    packed = m * (2 * basis.max_degree + 1 - m) // 2 + ell
    cosine_count = np.size(basis.cosine_degree)
    # Complex synthesis counts each m>0 together with its negative-m
    # conjugate. The factor 1/2 is essential for the real-basis adjoint.
    factor = (-1.0) ** m * np.sqrt(4 * np.pi / (2 * ell + 1) * np.where(m == 0, 1, 2))
    factor /= np.where(m == 0, 1, 2)
    if vector:
        factor *= np.sqrt(ell * (ell + 1))
        coefficients = np.moveaxis(coefficients, -1, 0)
        etheta = np.column_stack(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
        )
        ephi = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        frame = np.stack((etheta, ephi))
    else:
        coefficients = coefficients.T[:, None]
    size = (basis.max_order + 1) * (2 * basis.max_degree + 2 - basis.max_order) // 2
    result = []
    for field in coefficients:
        alm = np.zeros((field.shape[0], size), dtype=complex)
        alm[:, packed[:cosine_count]] = field[:, :cosine_count] * factor[:cosine_count]
        alm[:, packed[cosine_count:]] -= 1j * field[:, cosine_count:] * factor[cosine_count:]
        values = synthesis_general(
            alm=alm,
            spin=int(vector),
            lmax=basis.max_degree,
            mmax=basis.max_order,
            loc=location,
            epsilon=3e-13,
            nthreads=1 if os.environ.get("OMP_NUM_THREADS") == "1" else 2,
        )
        result.append(np.einsum("cp,cpi->pi", values, frame) if vector else values[0])
    return np.stack(result, axis=-1)


def cap_current_flux(geometry, angle, longitude, cap_basis, *, radial_degree, longitude_degree):
    """Conserved cap flux in the declared stable numerator basis.

    The flux is |F|*(du/da)*beta/sin(a). Its common geometric factor
    |F|*(du/da)/sin(a) is finite and is evaluated analytically by
    ``current_flux_density``, including at the grazing curve.
    Evaluate beta=sin(angle)*alpha by its recurrence, never converting
    it back to Legendre coefficients. Pad only the shared source axes;
    those extra cap coordinates have exactly zero amplitude.
    """
    if radial_degree < cap_basis.degree or longitude_degree < cap_basis.order:
        raise ValueError("The source axes must contain the declared cap basis.")
    a, v = (x.ravel() for x in np.broadcast_arrays(angle, longitude))
    flux = current_flux_density(
        geometry, a, v, radial_degree=0, longitude_degree=0, cap_profile="grazing"
    )[:, 0]
    phases = source_profile("sheet", np.full_like(v, OUTER), v, 0, cap_basis.order)
    profile = np.zeros((len(a), radial_degree + 1, 2 * longitude_degree + 1))
    profile[:, : cap_basis.degree + 1, : 2 * cap_basis.order + 1] = (
        cap_basis.values(a) * phases[:, None, :]
    )
    return flux[:, None] * profile.reshape(len(a), -1)


def boundary_flux_moments(
    geometry,
    basis,
    radius,
    *,
    radial_degree,
    longitude_degree,
    order,
    longitudes,
    coordinates=None,
    closed_log_coordinates=None,
    cap_basis=None,
    harmonic_method="direct",
):
    """Integrate Y_lm*j_r dS directly from conserved endpoint flux.

    These are source moments, not projected magnetic fields. They
    generate CF surface loads through the known inverse Laplacian.
    Both volume endpoints and zero-width half-sheet endpoints remain.
    Raw columns agree with the continuous-current reconstruction. With
    coordinates, contract into the supplied fields, adding closed log
    FACs in the same field space as in shell_current_moments. Explicit
    ``cap_basis`` selects the boundary solve's stable numerators.
    """
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
    if closed_log_coordinates is not None:
        if (
            coordinates is None
            or closed_log_coordinates.ndim != 2
            or len(closed_log_coordinates) % 2 != 1
            or closed_log_coordinates.shape[1] != coordinates.shape[1]
        ):
            raise ValueError("Closed log coordinates need odd Fourier rows and matching fields.")
    count = 3 * size + 2 * width if coordinates is None else coordinates.shape[1]
    if harmonic_method != "direct" and coordinates is None:
        raise ValueError("Fast source integration requires contracted current fields.")
    result = np.zeros((basis.coefficient_count, count))
    z, w = roots_legendre(order)
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    for region in ("closed", "cap") if radius == INNER else ("cap",):
        s = (z + 1) / 2
        angle, measure = s * np.pi / 2, w * np.pi / 4
        if region == "closed" and closed_log_coordinates is not None:
            angle, measure = np.pi / 2 * s * (2 - s), w / 2 * np.pi * (1 - s)
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        weights = np.broadcast_to(measure[:, None] * 2 * np.pi / longitudes, a.shape).ravel()
        x, _ = endpoint_sources(
            geometry[region]["boundaries"][radius],
            a,
            longitude,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )
        weighted_flux = np.empty((len(x), 2, count)) if harmonic_method != "direct" else None
        for begin in range(0, len(x), 256):
            part = slice(begin, begin + 256)
            arguments = dict(radial_degree=radial_degree, longitude_degree=longitude_degree)
            source = geometry[region]["boundaries"][radius]
            if region == "cap" and cap_basis is not None:
                flux = cap_current_flux(
                    source, a.ravel()[part], longitude.ravel()[part], cap_basis, **arguments
                )
            else:
                flux = current_flux_density(
                    source,
                    a.ravel()[part],
                    longitude.ravel()[part],
                    cap_profile="grazing",
                    **arguments,
                )
            log_flux = None
            if region == "closed" and closed_log_coordinates is not None:
                log_flux = (
                    current_flux_density(
                        source,
                        a.ravel()[part],
                        longitude.ravel()[part],
                        radial_degree=0,
                        longitude_degree=(len(closed_log_coordinates) - 1) // 2,
                        cap_profile="grazing",
                        closed_profile="logarithmic",
                    )
                    @ closed_log_coordinates
                )
            for leg in (0, 1):
                start = 0 if region == "closed" else (1 + leg) * size
                dest = slice(start, start + size)
                values = flux if coordinates is None else flux @ coordinates[dest]
                if log_flux is not None:
                    values = values + log_flux
                values = (1 - 2 * leg) * values
                if coordinates is not None:
                    dest = slice(None)
                if weighted_flux is None:
                    Y = spherical_arrays(x[part, leg], basis, include_gradient=False)[2]
                    result[:, dest] += Y.T @ (weights[part, None] * values)
                else:
                    weighted_flux[part, leg] = weights[part, None] * values
        if weighted_flux is not None:
            for leg in (0, 1):
                result += source_pairings(
                    x[:, leg], basis, weighted_flux[:, leg], method=harmonic_method
                )
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = np.real(np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"])
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, int(radius == INNER))))
    x, _ = tube_jacobian(geometry["cap"], labels)
    for leg, sign in enumerate((1, -1)):
        dest = slice(3 * size + leg * width, 3 * size + (leg + 1) * width)
        values = profile if coordinates is None else profile @ coordinates[dest]
        if coordinates is not None:
            dest = slice(None)
        result[:, dest] += source_pairings(
            x[:, leg],
            basis,
            (sign * flux * 2 * np.pi / longitudes)[:, None] * values,
            method=harmonic_method,
        )
    return result


def shell_volume_rule(radius, order, *, logarithmic):
    """Resolve turning points and grazing on an interior sphere.

    Return (region, angle, angle-weight, radial fraction) rules and
    the analytic remainder of the cap's subtracted grazing kernel.
    Shared by direct observations and cached source/adjoint actions.
    These are integration coordinates, not modified current profiles.
    """
    if not INNER < radius < OUTER:
        raise ValueError("Current moments require a sphere strictly inside the gap.")
    nodes, weights = roots_legendre(order)
    s, ws = (nodes + 1) / 2, weights / 2
    # Keep apex-to-sphere distances factored. Subtracting rounded apex
    # radii can turn a strictly interior quadrature point into an apex.
    inner_distance = np.sqrt(radius - INNER + (OUTER - radius) * s**2)
    outer_distance = np.sqrt((OUTER - radius) * (1 - s**2))
    angle = np.arctan2(inner_distance, outer_distance)
    wa = ws * (OUTER - radius) * s / (inner_distance * outer_distance)
    fraction = np.sqrt(OUTER - radius) * s / inner_distance
    if logarithmic:
        theta = np.pi / 2 * s * (2 - s)
        inner_distance = np.sqrt(radius - INNER + (OUTER - radius) * np.sin(theta) ** 2)
        angle = np.arctan2(inner_distance, np.sqrt(OUTER - radius) * np.cos(theta))
        fraction = np.sqrt(OUTER - radius) * np.sin(theta) / inner_distance
        wa = ws * np.pi * (1 - s) * fraction
    rules = [("closed", angle, wa, fraction)]
    # Separate the narrow grazing scale from ordinary angular variation.
    # Both panels cover the exact domain; the split is not a cutoff.
    epsilon = np.sqrt((OUTER - radius) / OUTER)
    split = np.sqrt(epsilon * np.pi / 2)
    extent = np.arcsinh(split / epsilon)
    angle = np.r_[epsilon * np.sinh(extent * s), split + (np.pi / 2 - split) * s]
    wa = np.r_[ws * extent * epsilon * np.cosh(extent * s), ws * (np.pi / 2 - split)]
    quadratic = -tube_radius("cap", angle, 1)[1] - (OUTER - INNER)
    linear = OUTER - INNER - quadratic
    fraction = (
        2 * (OUTER - radius) / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
    )
    rules.append(("cap", angle, wa, fraction))
    # C is the coefficient of log(t), t=sqrt(R-r). The subtracted
    # angular kernel is -C/sqrt(angle^2+t^2/R), with known integral.
    remainder = np.sum(wa / np.sqrt(angle**2 + epsilon**2)) - np.arcsinh(np.pi / (2 * epsilon))
    return rules, remainder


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
    closed_log_coordinates=None,
    cap_basis=None,
    harmonic_method="direct",
):
    """Integrate (jr,jcf,jdf), with source axes matching the load maps.

    Conserved tube flux gives j dS = +/- alpha F X_f/|r_f| da dv.
    Thus this is the current of the actual interpolated source curves,
    not a separately fitted IGRF current. A square-root coordinate
    resolves closed apices. A sinh coordinate resolves the cap's
    near-grazing logarithm at each strictly interior sampling sphere.
    Optional coordinates contract raw profiles before integration.
    They can describe a trial basis or just saved states and rates.
    ``closed_log_coordinates`` has axes (Fourier,field) in the same
    contracted field space; it adds the independent closed logarithmic
    FAC to those fields, without a cap or sheet continuation.
    ``cap_basis`` uses the declared numerator recurrence directly, so
    refinement of the current trial does not change its volume field.
    """
    rules, grazing_remainder = shell_volume_rule(
        radius, order, logarithmic=closed_log_coordinates is not None
    )
    if closed_log_coordinates is not None:
        if (
            coordinates is None
            or closed_log_coordinates.ndim != 2
            or len(closed_log_coordinates) % 2 != 1
            or closed_log_coordinates.shape[1] != coordinates.shape[1]
        ):
            raise ValueError("Closed log coordinates need odd Fourier rows and matching fields.")
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
    n = np.asarray(basis.n)
    norm = radius**2 * 4 * np.pi / (2 * n + 1)
    count = 3 * size + 2 * width if coordinates is None else coordinates.shape[1]
    if harmonic_method != "direct" and coordinates is None:
        raise ValueError("Fast source integration requires contracted current fields.")
    result = np.zeros((3, len(n), count))
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    for region, angle, wa, fraction in rules:
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        labels = np.column_stack(
            (a.ravel(), longitude.ravel(), np.broadcast_to(fraction[:, None], a.shape).ravel())
        )
        x, dx = tube_jacobian(geometry[region], labels)
        rf = abs(tube_radius(region, labels[:, 0], labels[:, 2])[1])
        measure = np.broadcast_to(wa[:, None], a.shape).ravel() * 2 * np.pi / longitudes / rf
        weighted_current = np.empty((len(x), 2, 3, count)) if harmonic_method != "direct" else None
        # Bound both source and harmonic storage. In particular, a few
        # actual states must not expand to all point-by-current columns
        # before contraction. All source nodes and modes remain.
        for begin in range(0, len(x), 256):
            part = slice(begin, begin + 256)
            arguments = dict(radial_degree=radial_degree, longitude_degree=longitude_degree)
            source = geometry[region]["boundaries"][INNER]
            if region == "cap" and cap_basis is not None:
                flux = cap_current_flux(
                    source, a.ravel()[part], longitude.ravel()[part], cap_basis, **arguments
                )
            else:
                flux = current_flux_density(
                    source,
                    a.ravel()[part],
                    longitude.ravel()[part],
                    cap_profile="grazing",
                    **arguments,
                )
            log_flux = None
            if region == "closed" and closed_log_coordinates is not None:
                log_flux = (
                    current_flux_density(
                        source,
                        a.ravel()[part],
                        longitude.ravel()[part],
                        radial_degree=0,
                        longitude_degree=(len(closed_log_coordinates) - 1) // 2,
                        cap_profile="grazing",
                        closed_profile="logarithmic",
                    )
                    @ closed_log_coordinates
                )
            for leg, direction in enumerate((-1, 1)):
                start = 0 if region == "closed" else (1 + leg) * size
                dest = slice(start, start + size)
                profile = flux if coordinates is None else flux @ coordinates[dest]
                if log_flux is not None:
                    profile = profile + log_flux
                tangent = direction * dx[part, 2, leg]
                weighted = measure[part, None] * profile
                if coordinates is not None:
                    dest = slice(None)
                if weighted_current is not None:
                    weighted_current[part, leg] = tangent[..., None] * weighted[:, None]
                    continue
                _, normal, Y, gradient = spherical_arrays(x[part, leg], basis)
                jr = np.sum(normal * tangent, axis=-1)[:, None] * weighted
                result[0, :, dest] += (Y.T @ jr) / norm[:, None]
                # Contract the common field-line tangent first. Every
                # source column differs only by its scalar flux. This
                # avoids three point-by-harmonic-by-source products.
                for component, vector in enumerate((tangent, np.cross(tangent, normal)), start=1):
                    test = np.einsum("pck,pc->pk", gradient, vector)
                    result[component, :, dest] += test.T @ weighted / (norm * n * (n + 1))[:, None]
        if weighted_current is not None:
            for leg in (0, 1):
                normal = x[:, leg] / np.linalg.norm(x[:, leg], axis=1)[:, None]
                radial = np.einsum("pc,pcf->pf", normal, weighted_current[:, leg])
                result[0] += (
                    source_pairings(x[:, leg], basis, radial, method=harmonic_method)
                    / norm[:, None]
                )
                result[1:] += (
                    source_pairings(
                        x[:, leg],
                        basis,
                        weighted_current[:, leg],
                        vector=True,
                        method=harmonic_method,
                    )
                    / (norm * n * (n + 1))[None, :, None]
                )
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
        normal = x[:, leg] / np.linalg.norm(x[:, leg], axis=1)[:, None]
        dest = slice(3 * size + leg * width, 3 * size + (leg + 1) * width)
        amplitudes = profile if coordinates is None else profile @ coordinates[dest]
        tangent = direction * dx[:, 2, leg]
        weighted = (F * (2 * np.pi / longitudes / rf))[:, None] * amplitudes
        if coordinates is not None:
            dest = slice(None)
        jr = np.sum(normal * tangent, axis=-1)[:, None] * weighted
        result[0, :, dest] += (
            source_pairings(x[:, leg], basis, jr, method=harmonic_method) / norm[:, None]
        )
        result[1:, :, dest] += (
            source_pairings(
                x[:, leg],
                basis,
                tangent[..., None] * weighted[:, None],
                vector=True,
                method=harmonic_method,
            )
            / (norm * n * (n + 1))[None, :, None]
        )
    logarithmic = grazing_current_log_coefficients(
        geometry,
        basis,
        coordinates,
        radial_degree=radial_degree,
        longitude_degree=longitude_degree,
        longitudes=longitudes,
        cap_basis=cap_basis,
    )
    result[1:] += grazing_remainder * logarithmic[1:]
    return result


def grazing_current_log_coefficients(
    geometry, basis, coordinates, *, radial_degree, longitude_degree, longitudes, cap_basis=None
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
    arguments = dict(radial_degree=radial_degree, longitude_degree=longitude_degree)
    source = geometry["cap"]["boundaries"][INNER]
    if cap_basis is None:
        flux = current_flux_density(
            source, np.zeros_like(v), v, cap_profile="grazing", **arguments
        )
    else:
        flux = cap_current_flux(source, np.zeros_like(v), v, cap_basis, **arguments)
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
