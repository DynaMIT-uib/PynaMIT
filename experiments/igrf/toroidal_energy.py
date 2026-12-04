"""Toroidal magnetic energy from periodic current curves and shells.

Integrate the actual FAC and separating-sheet measures, including mutual
terms. Source fields and their saved amplitudes remain separate inputs.

In the benchmark's mu0=1 units, -Delta_S psi=j_r and
b_T=-n cross grad_S psi. With dI=j_r*dS, the energy per radial interval
is r^2 integral |b_T|^2 dOmega = double_integral G(n,m) dI(n) dI(m),
where G=-(log(1-n.m)-(log(2)-1))/(4*pi). The physical current measures
already contain the surface areas; no extra r^2 multiplies the right
side. The gauge constant cannot repair an unbalanced source current.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry


def gap_shell_quadrature(radial_order, *, apex_edges=(), min_panel_order=1):
    """Return shell radii and positive weights for integral f(r) dr.

    Split at current-support edges or sharp apices. Allocate the global
    order in the closed-line apex angle, r = a + (R-a) sin²(angle).
    The FAC profiles vary in this coordinate throughout the gap, even
    when all observing circuits turn within a narrow range of radii.
    A minimum local order can also resolve a narrow source in its own
    panel. None of these quadrature points is a dynamic unknown.

    Gaussian quadrature in sqrt(hi-r) absorbs the 1/sqrt(hi-r) weight
    of a turning line. Radius therefore decreases within each panel.
    Keep radii and weights paired; sort them together before using
    those radii as interpolation nodes or integration-panel edges.
    """
    if min(radial_order, min_panel_order) < 1:
        raise ValueError("The radial integration orders must be positive.")
    edges = np.unique(np.r_[INNER, apex_edges, OUTER])
    if not (edges[0] == INNER and edges[-1] == OUTER):
        raise ValueError("Current-support edges must lie inside the gap.")
    angle = np.arctan2(np.sqrt(edges - INNER), np.sqrt(OUTER - edges))
    shares = np.diff(angle) / (np.pi / 2)
    orders = np.maximum(min_panel_order, np.ceil(radial_order * shares))
    radii, weights = [], []
    for lo, hi, order in zip(edges[:-1], edges[1:], orders, strict=True):
        z, w = roots_legendre(int(order))
        span = np.sqrt(hi - lo)
        t = span * (z + 1) / 2
        radii.append(hi - t**2)
        weights.append(span * t * w)
    return np.concatenate(radii), np.concatenate(weights)


def periodic_green_action(points, directions, tangents, density, *, target_tangents):
    """Integrate a periodic source curve, including its self trace.

    Unit directions, their longitude derivatives, and flux density
    dI/dv are sampled at the SAME equally spaced v in [0,2*pi), with
    axes (longitude,Cartesian) and (longitude,field). Observation
    points use that longitude grid too, but need not lie on the curve.

    Subtract and integrate a periodic logarithm analytically:
    M=d0^2+4*s^2*sin((v-v0)/2)^2, s^2=|dn_target/dv|*|dn_source/dv|.
    log(M)=log(s^2)+eta-2*sum(exp(-k*eta)*cos(k*(v-v0))/k),
    eta=2*asinh(d0/(2*s)). The remaining log(|n-m|^2/M) is
    integrated by the periodic trapezoidal rule. On the self trace
    its diagonal limit is exactly zero. All resolved density Fourier
    modes, including the Nyquist cosine, are retained. No kernel is
    softened, no self interaction dropped, and no physical width added.

    For coaxial spherical circles M equals the exact chord distance.
    Off-curve subtraction is an exact integral decomposition too, not
    a replacement geometry. Its smooth-remainder and density accuracy
    still require longitude refinement, especially near another curve.
    """
    points, directions, tangents, density = map(
        np.asarray, (points, directions, tangents, density)
    )
    count = len(directions)
    if points.shape != directions.shape or tangents.shape != directions.shape:
        raise ValueError("Curves need matching longitude grids and Cartesian components.")
    if density.ndim != 2 or len(density) != count:
        raise ValueError("Current density must have axes (longitude, field).")
    speed2 = np.sqrt(
        np.sum(tangents**2, axis=1) * np.sum(np.asarray(target_tangents) ** 2, axis=1)
    )
    if np.any(speed2 <= 0):
        raise ValueError("A source curve must have nonzero longitude tangent.")
    v = np.arange(count) * (2 * np.pi / count)
    distance2 = np.sum((points[:, None] - directions[None]) ** 2, axis=-1)
    diagonal = np.diag(distance2)
    model = diagonal[:, None] + 4 * speed2[:, None] * np.sin((v[:, None] - v) / 2) ** 2
    # Only the identical-curve diagonal has M=distance^2=0. This is
    # its analytic ratio limit, not an artificial positive distance.
    ratio = np.ones_like(model)
    np.divide(distance2, model, out=ratio, where=model != 0)
    if np.any(ratio <= 0):
        raise ValueError("Intersecting source curves need an intersection-split rule.")
    eta = 2 * np.arcsinh(np.sqrt(diagonal / (4 * speed2)))
    modes = np.arange(1, count // 2 + 1)
    fourier = np.fft.rfft(density, axis=0) / count
    multiplicity = np.full(len(modes), 2.0)
    if count % 2 == 0:
        multiplicity[-1] = 1
    phase = np.exp((1j * v[:, None] - eta[:, None]) * modes)
    logarithm = (
        2
        * np.pi
        * (
            (np.log(speed2) + eta)[:, None] * fourier[0].real
            - (phase @ ((multiplicity / modes)[:, None] * fourier[1:])).real
        )
    )
    logarithm += (2 * np.pi / count) * np.log(ratio) @ density
    return ((2 * np.log(2) - 1) * (2 * np.pi * fourier[0].real) - logarithm) / (4 * np.pi)


def harmonic_green_action(points, directions, density, degree):
    """Finite spherical inverse-Laplacian kernel on a periodic curve.

    G_L(n,m)=sum_{l=1}^L (2*l+1)*P_l(n.m)/(4*pi*l*(l+1)).
    This is the harmonic addition theorem, not an approximate fit to
    the logarithm. Density is dI/dlongitude on an equally spaced grid.
    Unlike the complete Green function it has a finite diagonal.
    The recurrence avoids a point-by-point-by-harmonic matrix, while
    retaining every order of every degree through L.
    """
    if degree < 1:
        raise ValueError("The retained Green kernel needs positive degree.")
    cosine = np.asarray(points) @ np.asarray(directions).T
    previous, polynomial = np.ones_like(cosine), cosine
    kernel = np.zeros_like(cosine)
    for ell in range(1, degree + 1):
        kernel += (2 * ell + 1) / (4 * np.pi * ell * (ell + 1)) * polynomial
        previous, polynomial = (
            polynomial,
            ((2 * ell + 1) * cosine * polynomial - ell * previous) / (ell + 1),
        )
    return (2 * np.pi / len(directions)) * (kernel @ density)


def sheet_toroidal_pairings(directions, tangents, density, *, harmonic_degree=None):
    """Directed sheet--sheet energy on one sphere.

    Inputs have axes (leg,longitude,Cartesian/field). The signed
    density is dI/dlongitude, including its physical flux measure.
    Return (observed leg,source leg,test field,source field); keep
    mutual terms and reciprocity error visible. The mean-free Green
    convention agrees with the harmonic inverse Laplacian. Separate
    source parts need not balance individually, but the complete
    current must balance when they are recombined.

    By default integrate the complete logarithmic Green function.
    ``harmonic_degree`` instead integrates its exact finite harmonic
    sum on the same nodes, including its finite self diagonal.

    Subtracting this field's finite harmonic energy leaves its exact
    above-cutoff tail, orthogonal to every retained magnetic field.
    Adding that tail leaves all retained volume/sheet cross terms
    unchanged. Missing volume tails and their cross terms remain
    separate approximation errors; they are not declared zero.
    """
    legs, longitudes, fields = density.shape
    pairings = np.empty((legs, legs, fields, fields))
    for observed in range(legs):
        for source in range(legs):
            potential = (
                periodic_green_action(
                    directions[observed],
                    directions[source],
                    tangents[source],
                    density[source],
                    target_tangents=tangents[observed],
                )
                if harmonic_degree is None
                else harmonic_green_action(
                    directions[observed], directions[source], density[source], harmonic_degree
                )
            )
            pairings[observed, source] = (2 * np.pi / longitudes) * density[observed].T @ potential
    return pairings


def toroidal_shell_energy(volume, sheets, bounds, *, order, longitudes):
    """Pair complete radial currents on one sphere without an SH cutoff.

    ``volume(region, angle, v)`` returns unit directions, longitude
    tangents and dI/(dangle*dv), with axes (leg,longitude,Cartesian)
    and (leg,longitude,field). ``bounds`` gives each region's angle
    interval. ``sheets(v)`` returns the same arrays, with dI/dv instead.
    Both callbacks describe the unchanged physical sources.

    Split source-angle quadrature at each observation angle within
    its own chart. This resolves the cusp left after integrating the
    logarithmic longitude singularity; replacing volume sources by a
    single quadrature sum of sheet self energies would miss that cusp.
    The periodic Green rule treats self sheets analytically. Current
    means and all four volume/sheet cross directions remain explicit.
    Return directed pairings, not a symmetrized or repaired matrix.
    """
    z, w = roots_legendre(order)
    v = np.arange(longitudes) * (2 * np.pi / longitudes)

    def rule(lo, hi):
        return (lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2

    # Keep the widely reused unsplit rules. Split-rule source curves
    # are consumed immediately; retaining
    # all of them would use order^2 storage of full current arrays.
    cached = {
        (region, angle): volume(region, angle, v)
        for region, interval in enumerate(bounds)
        for angle in rule(*interval)[0]
    }

    def curves(region, angle):
        key = (region, angle)
        return cached[key] if key in cached else volume(region, angle, v)

    sheet = sheets(v)
    count = sheet[2].shape[-1]
    # Index 0=volume, 1=sheet. Keep both cross directions independently.
    pairings = np.zeros((2, 2, count, count))
    flux = np.zeros((2, count))
    for observed_region in range(len(bounds) + 1):
        is_sheet = observed_region == len(bounds)
        angles, weights = ([None], [1.0]) if is_sheet else rule(*bounds[observed_region])
        for angle, weight in zip(angles, weights, strict=True):
            observation = sheet if is_sheet else curves(observed_region, angle)
            flux[int(is_sheet)] += weight * (2 * np.pi / longitudes) * observation[2].sum((0, 1))
            potential = np.zeros((2, *observation[2].shape))
            for source_region, (lo, hi) in enumerate(bounds):
                edges = [lo, angle, hi] if source_region == observed_region else [lo, hi]
                for left, right in zip(edges[:-1], edges[1:], strict=True):
                    nodes, measures = rule(left, right)
                    for node, measure in zip(nodes, measures, strict=True):
                        source = curves(source_region, node)
                        for observed_leg, points in enumerate(observation[0]):
                            for directions, tangents, density in zip(*source, strict=True):
                                potential[0, observed_leg] += measure * periodic_green_action(
                                    points,
                                    directions,
                                    tangents,
                                    density,
                                    target_tangents=observation[1][observed_leg],
                                )
            for observed_leg, points in enumerate(observation[0]):
                for directions, tangents, density in zip(*sheet, strict=True):
                    potential[1, observed_leg] += periodic_green_action(
                        points,
                        directions,
                        tangents,
                        density,
                        target_tangents=observation[1][observed_leg],
                    )
            pairings[int(is_sheet)] += (
                weight
                * (2 * np.pi / longitudes)
                * np.einsum("lvi,slvj->sij", observation[2], potential, optimize=True)
            )
    return pairings, flux


def volume_current_curve(
    geometry,
    radius,
    angle,
    v,
    amplitudes,
    *,
    radial_degree,
    longitude_degree,
    closed_log_amplitudes=None,
    cap_basis=None,
):
    """One shell curve and its conserved signed volume-current measure.

    Closed sources use sqrt(u-r)=sqrt(R-r)*sin(angle); this resolves
    their turning point without radial stepping or a magnetic fit.
    Cap sources retain the original apex-angle coordinate. At its
    separator, the bounded flux measure includes the grazing FAC
    singularity analytically, as in the independent source moments.
    Amplitudes have axes (leg,profile,field), sharing both closed legs
    when the physical current is connected between hemispheres.
    An explicit cap basis evaluates beta=sin(a)*alpha directly by its
    stable recurrence; no change of physical current space is implied.
    """
    if not INNER < radius < OUTER:
        raise ValueError("Shell current energy requires an interior radius.")
    if geometry["region"] == "closed":
        distance = np.sqrt(radius - INNER + (OUTER - radius) * np.sin(angle) ** 2)
        a = np.arctan2(distance, np.sqrt(OUTER - radius) * np.cos(angle))
        fraction = np.sqrt(OUTER - radius) * np.sin(angle) / distance
        da = fraction
    else:
        a, da = angle, 1.0
        linear = -tube_radius("cap", a, 0)[1]
        quadratic = OUTER - INNER - linear
        fraction = (
            2 * (OUTER - radius) / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
        )
    labels = np.column_stack((np.full_like(v, a), v, np.full_like(v, fraction)))
    points, jacobian = tube_jacobian(geometry, labels)
    # All current profiles on this curve share the same radial
    # polynomial coordinate. Contract it before longitude evaluation,
    # instead of expanding every radial/Fourier/source combination.
    coefficients = amplitudes.reshape(2, radial_degree + 1, 2 * longitude_degree + 1, -1)
    if geometry["region"] == "cap" and cap_basis is not None:
        if radial_degree < cap_basis.degree or longitude_degree < cap_basis.order:
            raise ValueError("The source axes must contain the declared cap basis.")
        values = cap_basis.values([a])[0]
        profiles = np.einsum(
            "dm,ldmf->lmf",
            values,
            coefficients[:, : cap_basis.degree + 1, : 2 * cap_basis.order + 1],
        )
        flux = current_flux_density(
            geometry["boundaries"][INNER],
            a,
            v,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        )
        flux = flux * source_profile("sheet", np.full_like(v, OUTER), v, 0, cap_basis.order)
    else:
        coordinate = (
            2 * np.sin(a) ** 2 - 1 if geometry["region"] == "closed" else 2 * np.sin(a) - 1
        )
        profiles = np.einsum(
            "d,ldmf->lmf", legvander(coordinate, radial_degree).ravel(), coefficients
        )
        flux = current_flux_density(
            geometry["boundaries"][INNER],
            a,
            v,
            radial_degree=0,
            longitude_degree=longitude_degree,
            cap_profile="grazing",
        )
    density = np.einsum("vm,lmf,l->lvf", flux, profiles, [da, -da], optimize=True)
    if closed_log_amplitudes is not None:
        if geometry["region"] != "closed":
            raise ValueError("The closed logarithmic FAC has no cap continuation.")
        log_flux = (
            current_flux_density(
                geometry["boundaries"][INNER],
                a,
                v,
                radial_degree=0,
                longitude_degree=(len(closed_log_amplitudes) - 1) // 2,
                cap_profile="grazing",
                closed_profile="logarithmic",
            )
            @ closed_log_amplitudes
        )
        density += np.array([da, -da])[:, None, None] * log_flux[None]
    return (
        (points / radius).transpose(1, 0, 2),
        (jacobian[:, 1] / radius).transpose(1, 0, 2),
        density,
    )


def sheet_current_curves(geometry, radius, v, amplitudes, *, longitude_degree):
    """Both actual separating curves and signed sheet flux dI/dv."""
    if not INNER < radius < OUTER:
        raise ValueError("Shell current energy requires an interior radius.")
    fraction = np.sqrt((OUTER - radius) / (OUTER - INNER))
    labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, fraction)))
    points, jacobian = tube_jacobian(geometry, labels)
    sheet = tube_sheet_geometry(geometry)
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
    density = np.einsum("vp,v,lpf,l->lvf", profile, flux, amplitudes, [1, -1], optimize=True)
    return (
        (points / radius).transpose(1, 0, 2),
        (jacobian[:, 1] / radius).transpose(1, 0, 2),
        density,
    )


def current_shell_pairings(
    geometry,
    radius,
    amplitudes,
    *,
    radial_degree,
    longitude_degree,
    order,
    longitudes,
    closed_log_amplitudes=None,
    cap_basis=None,
):
    """Directed volume/sheet energies for traced current profiles.

    ``amplitudes`` maps arbitrary test fields, states or rates into the
    declared polynomial/Fourier current coordinates. Contracting before
    integration is exact and avoids expanding unused current columns.
    Optional ``closed_log_amplitudes`` has axes (Fourier,field), sharing
    both closed legs. It multiplies log((R-u)/(R-a)), with no cap or
    sheet continuation. Add it to the current BEFORE pairing: regular,
    logarithmic and sheet cross terms must all be retained.
    """
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
    if closed_log_amplitudes is not None:
        if (
            closed_log_amplitudes.ndim != 2
            or len(closed_log_amplitudes) % 2 != 1
            or closed_log_amplitudes.shape[1] != amplitudes.shape[1]
        ):
            raise ValueError("Closed log amplitudes need odd Fourier rows and matching fields.")
    epsilon = np.sqrt((OUTER - radius) / OUTER)
    split = np.sqrt(epsilon * np.pi / 2)
    extent = np.arcsinh(split / epsilon)

    def volume(region, angle, v):
        embedding = (
            np.broadcast_to(amplitudes[:size], (2, size, amplitudes.shape[1]))
            if region == 0
            else amplitudes[size : 3 * size].reshape(2, size, -1)
        )
        derivative = 1.0
        if region == 0 and closed_log_amplitudes is not None:
            # Grade the integration coordinate toward the logarithmic
            # endpoint, changing neither alpha nor the physical domain.
            derivative = np.pi * (1 - angle)
            angle = np.pi / 2 * angle * (2 - angle)
        elif region == 1:
            derivative = epsilon * extent * np.cosh(extent * angle)
            angle = epsilon * np.sinh(extent * angle)
        directions, tangents, density = volume_current_curve(
            geometry["closed" if region == 0 else "cap"],
            radius,
            angle,
            v,
            embedding,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            closed_log_amplitudes=closed_log_amplitudes if region == 0 else None,
            cap_basis=cap_basis,
        )
        return directions, tangents, derivative * density

    def sheets(v):
        return sheet_current_curves(
            geometry["cap"],
            radius,
            v,
            amplitudes[3 * size :].reshape(2, width, -1),
            longitude_degree=longitude_degree,
        )

    return toroidal_shell_energy(
        volume,
        sheets,
        [(0, 1 if closed_log_amplitudes is not None else np.pi / 2), (0, 1), (split, np.pi / 2)],
        order=order,
        longitudes=longitudes,
    )


def current_gap_pairings(
    geometry,
    amplitudes,
    *,
    radial_degree,
    longitude_degree,
    radial_order,
    order,
    longitudes,
    closed_log_amplitudes=None,
    cap_basis=None,
):
    """Integrate the gap source form, retaining directed pairs.

    This prepares only the requested contracted fields. Its raw matrix
    is kept for reciprocity checks; callers polarize the quadratic form
    explicitly. Net current is checked at each integration sphere.
    """
    radii, weights = gap_shell_quadrature(radial_order)
    pairings = np.zeros((2, 2, amplitudes.shape[1], amplitudes.shape[1]))
    fluxes = []
    for radius, weight in zip(radii, weights, strict=True):
        shell, flux = current_shell_pairings(
            geometry,
            radius,
            amplitudes,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            order=order,
            longitudes=longitudes,
            closed_log_amplitudes=closed_log_amplitudes,
            cap_basis=cap_basis,
        )
        pairings += weight * shell
        fluxes.append(flux)
    return pairings, np.asarray(fluxes)


def history_current_pairings(report, current_amplitudes, *, radial_order, order, longitudes):
    """Integrate fields on one saved current trial independently.

    This file/provider boundary checks the physical geometry and current
    coordinate map, then contracts the requested states or tests BEFORE
    integration. It never reads the assembled magnetic-energy matrix.
    """
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    options = steady["options"]
    geometry_path = Path(options["geometry"])
    sources_path = Path(report["options"]["sources"])
    for path in (steady_path, geometry_path, sources_path):
        with path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != report["provenance"][str(path)]
            ):
                raise ValueError(f"Changed physical current input: {path}")
    with np.load(sources_path) as data:
        amplitudes = data["coordinates"] @ current_amplitudes
        closed_log = (
            data["closed_log_coordinates"] @ current_amplitudes
            if "closed_log_coordinates" in data
            else None
        )
        degree = (
            int(data["current_degree"])
            if "current_degree" in data
            else max(options["closed_degree"], options["cap_degree"])
        )
        longitude_degree = (
            int(data["current_longitude_degree"])
            if "current_longitude_degree" in data
            else max(options["closed_longitude_degree"], options["cap_longitude_degree"])
        )
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_inner"],
                )
            }
            geometry[region] = g
    return current_gap_pairings(
        geometry,
        amplitudes,
        radial_degree=degree,
        longitude_degree=longitude_degree,
        closed_log_amplitudes=closed_log,
        radial_order=radial_order,
        order=order,
        longitudes=longitudes,
    )


def saved_current_pairings(report, current_amplitudes, source_report_path):
    """Contract a saved geometry integral with new amplitudes.

    The full current form is independent of time and forcing. Require
    identical physical geometry, source profiles and coordinates, not
    the same old trajectory. Exclude the saved old-rate diagnostic row
    and column: only the complete current-coordinate block is reusable.
    """
    saved = json.loads(source_report_path.read_text())
    if saved.get("matrix_domain") != "gap":
        raise ValueError("Supply the full gap integral, not a radial sphere.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    source_path = Path(report["options"]["sources"])
    for path in (steady_path, source_path, Path(steady["options"]["geometry"])):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["provenance"][str(path)] or digest != saved["provenance"][str(path)]:
            raise ValueError(f"Current energy describes different physical sources: {path}")
    matrix_path = Path(saved["matrix_path"])
    with matrix_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != saved["matrix_sha256"]:
            raise ValueError("The saved source-energy matrix has changed.")
    with np.load(source_path) as source, np.load(matrix_path) as data:
        if not np.array_equal(source["coordinates"], data["current_coordinates"]):
            raise ValueError("Saved source energy uses different current coordinates.")
        if not np.array_equal(
            source.get("closed_log_coordinates"), data.get("closed_log_coordinates")
        ):
            raise ValueError("Saved source energy uses different logarithmic current coordinates.")
        count = source["coordinates"].shape[1]
        if not np.array_equal(saved["current_indices"], np.arange(count)):
            raise ValueError("Saved source energy must contain EVERY current coordinate.")
        if current_amplitudes.shape[0] != count:
            raise ValueError("Amplitudes must use the saved current coordinates.")
        directed = data["source_pairings"][:, :, :count, :count]
    pairings = np.einsum(
        "ai,uvab,bj->uvij", current_amplitudes, directed, current_amplitudes, optimize=True
    )
    flux = np.asarray([row["flux"] for row in saved["rows"]])[:, :, :count] @ current_amplitudes
    return pairings, flux
