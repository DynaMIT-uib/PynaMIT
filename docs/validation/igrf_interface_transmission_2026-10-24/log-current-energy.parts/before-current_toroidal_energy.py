"""Independent source-space energy of the toroidal magnetic field.

On a sphere, -Delta_S psi=j_r and b_T=-n cross grad_S psi (mu0=1).
Writing dI=j_r*dS, the squared-field integral per radial interval is

    r^2 integral |b_T|^2 dOmega = double_integral G(n,m) dI(n) dI(m),
    G = -(log(1-n.m) - (log(2)-1))/(4*pi).

There is no extra r^2 on the right: it is already in each physical
current flux. The gauge constant does not remove any source mean;
physical current balance must be checked on the COMPLETE source.
Volume FACs and zero-width sheets enter the same quadratic form.
This CPU audit neither changes a trajectory nor accepts the model.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from numpy.polynomial.legendre import legvander
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_spectral_energy import shell_current_moments
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius, tube_sheet_geometry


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
    geometry, radius, angle, v, amplitudes, *, radial_degree, longitude_degree
):
    """One shell curve and its conserved signed volume-current measure.

    Closed sources use sqrt(u-r)=sqrt(R-r)*sin(angle); this resolves
    their turning point without radial stepping or a magnetic fit.
    Cap sources retain the original apex-angle coordinate. At its
    separator, the bounded flux measure includes the grazing FAC
    singularity analytically, as in the independent source moments.
    Amplitudes have axes (leg,profile,field), sharing both closed legs
    when the physical current is connected between hemispheres.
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
    coordinate = 2 * np.sin(a) ** 2 - 1 if geometry["region"] == "closed" else 2 * np.sin(a) - 1
    radial = legvander(coordinate, radial_degree).ravel()
    profiles = np.einsum(
        "d,ldmf->lmf",
        radial,
        amplitudes.reshape(2, radial_degree + 1, 2 * longitude_degree + 1, -1),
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
    geometry, radius, amplitudes, *, radial_degree, longitude_degree, order, longitudes
):
    """Directed volume/sheet energies for traced current profiles.

    ``amplitudes`` maps arbitrary test fields, states or rates into the
    raw Legendre/Fourier current coordinates. Contracting before source
    integration is exact and avoids expanding unused current columns.
    """
    width = 2 * longitude_degree + 1
    size = (radial_degree + 1) * width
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
        if region == 1:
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
        [(0, np.pi / 2), (0, 1), (split, np.pi / 2)],
        order=order,
        longitudes=longitudes,
    )


def current_gap_pairings(
    geometry, amplitudes, *, radial_degree, longitude_degree, radial_order, order, longitudes
):
    """Integrate the gap source form, retaining directed pairs.

    This prepares only the requested contracted fields. Its raw matrix
    is kept for reciprocity checks; callers polarize the quadratic form
    explicitly. Net current is checked at each integration sphere.
    """
    z, w = roots_legendre(radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    pairings = np.zeros((2, 2, amplitudes.shape[1], amplitudes.shape[1]))
    fluxes = []
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        shell, flux = current_shell_pairings(
            geometry,
            radius,
            amplitudes,
            radial_degree=radial_degree,
            longitude_degree=longitude_degree,
            order=order,
            longitudes=longitudes,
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
        radial_degree=max(options["closed_degree"], options["cap_degree"]),
        longitude_degree=max(options["closed_longitude_degree"], options["cap_longitude_degree"]),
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


def main():
    """Check selected current tests and one saved magnetic rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--current-indices", type=int, nargs="+")
    selection.add_argument(
        "--all-currents",
        action="store_true",
        help="Save the full current form to NPZ; do not modify the evolution.",
    )
    parser.add_argument("--time-index", type=int, default=1)
    radial = parser.add_mutually_exclusive_group(required=True)
    radial.add_argument(
        "--radii", type=float, nargs="+", help="Interior spheres in audit Earth-radius units."
    )
    radial.add_argument("--radial-order", type=int)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        default=[],
        help="Optional independent harmonic partial-sum checks.",
    )
    parser.add_argument("--moment-order", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite toroidal-energy evidence.")
    if args.all_currents and (
        args.output.with_suffix(".npz").exists()
        or (args.radii is not None and len(args.radii) != 1)
    ):
        parser.error(
            "Full-current output needs a new NPZ and either a gap integral or one sphere."
        )
    if (
        args.order < 1
        or args.longitudes < 3
        or (args.radial_order is not None and args.radial_order < 1)
    ):
        parser.error("Supply positive quadrature orders and at least three longitudes.")
    if args.radii is not None and any(not INNER < r < OUTER for r in args.radii):
        parser.error(f"Shell radii must lie strictly between {INNER} and {OUTER}.")
    started = time.monotonic()
    report_path = args.history.with_suffix(".json")
    report = json.loads(report_path.read_text())
    with args.history.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != report["sha256"]:
        parser.error("Supply the unchanged saved trajectory.")
    steady_path = Path(report["options"]["steady"])
    steady = json.loads(steady_path.read_text())
    source_path = Path(report["options"]["sources"])
    geometry_path = Path(steady["options"]["geometry"])
    for path in (steady_path, source_path, geometry_path):
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != report["provenance"][str(path)]:
            parser.error(f"Changed trajectory input: {path}")
    with np.load(source_path) as source:
        coordinates = source["coordinates"]
    options = steady["options"]
    degree = max(options["closed_degree"], options["cap_degree"])
    longitude_degree = max(options["closed_longitude_degree"], options["cap_longitude_degree"])
    width = 2 * longitude_degree + 1
    size = (degree + 1) * width
    if coordinates.shape[0] != 3 * size + 2 * width:
        parser.error("The prepared sources do not match the declared FAC profiles.")
    current_indices = (
        np.arange(coordinates.shape[1])
        if args.all_currents
        else np.asarray(args.current_indices if args.current_indices is not None else [299, 324])
    )
    if np.any((current_indices < 0) | (current_indices >= coordinates.shape[1])):
        parser.error("Current test indices are outside the saved current space.")
    with np.load(args.history) as h:
        times = h["times"]
        if not 0 <= args.time_index < len(times):
            parser.error("Time index is outside the saved trajectory.")
        rate = h["rate"][args.time_index]
        # These are coordinate tests, so gather their metric rather
        # than multiplying a dense, mostly zero state embedding.
        H = h["H"]
        indices = len(rate) - coordinates.shape[1] + current_indices
        Hrate = H @ rate
        metric = np.empty((len(current_indices) + 1, len(current_indices) + 1))
        metric[:-1, :-1] = H[np.ix_(indices, indices)]
        metric[:-1, -1] = Hrate[indices]
        metric[-1, :-1] = (rate @ H)[indices]
        metric[-1, -1] = rate @ Hrate
    amplitudes = np.column_stack(
        (coordinates[:, current_indices], coordinates @ rate[-coordinates.shape[1] :])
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
    paths = [
        args.history,
        report_path,
        steady_path,
        source_path,
        geometry_path,
        Path(__file__),
        *[
            Path("scripts/tools") / f"check_igrf_{name}.py"
            for name in ("boundary_field", "tube_field", "spectral_energy", "currents", "loaded")
        ],
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.radial_order:
        z, w = roots_legendre(args.radial_order)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        radii, weights = OUTER - t**2, np.sqrt(OUTER - INNER) * t * w
    else:
        radii, weights = args.radii, np.ones(len(args.radii))
    rows = []
    integrated = np.zeros((2, 2, amplitudes.shape[1], amplitudes.shape[1]))
    integrated_partial_sums = np.zeros(
        (len(args.degrees), amplitudes.shape[1], amplitudes.shape[1])
    )
    reported = (
        np.array([0, len(current_indices) - 1, len(current_indices)])
        if args.all_currents
        else np.arange(amplitudes.shape[1])
    )
    for radius, weight in zip(radii, weights, strict=True):
        pairings, flux = current_shell_pairings(
            geometry,
            radius,
            amplitudes,
            radial_degree=degree,
            longitude_degree=longitude_degree,
            order=args.order,
            longitudes=args.longitudes,
        )
        integrated += weight * pairings
        partial_sums = []
        for index, cutoff in enumerate(args.degrees):
            basis = SHBasis(cutoff, cutoff, legendre_method="scipy")
            ell = np.asarray(basis.n)
            jr = shell_current_moments(
                geometry,
                basis,
                radius,
                radial_degree=degree,
                longitude_degree=longitude_degree,
                order=args.moment_order,
                longitudes=args.longitudes,
                coordinates=amplitudes,
            )[0]
            factor = radius**4 * 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
            gram = jr.T @ (factor[:, None] * jr)
            integrated_partial_sums[index] += weight * gram
            partial_sums.append(
                dict(degree=cutoff, gram=gram[np.ix_(reported, reported)].tolist())
            )
        rows.append(
            dict(
                radius=float(radius),
                radial_weight=float(weight),
                pairings=pairings[:, :, reported][:, :, :, reported].tolist(),
                flux=flux.tolist(),
                harmonic_partial_sums=partial_sums,
            )
        )
        print(
            "Toroidal source energy",
            len(rows),
            "/",
            len(radii),
            "radius",
            radius,
            "seconds",
            round(time.monotonic() - started, 2),
            flush=True,
        )
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        options=vars(args),
        history_sha256=digest,
        time=float(times[args.time_index]),
        current_indices=current_indices.tolist(),
        reported_field_indices=reported.tolist(),
        rows=rows,
        assembled_complete_field_gram=metric[np.ix_(reported, reported)].tolist(),
        provenance=provenance,
        elapsed_seconds=time.monotonic() - started,
        limitations=[
            "This is only the toroidal magnetic sector; potential/poloidal cross terms belong to the separate full-energy check.",
            "Source-angle, longitude and radial rules require independent refinement; their differences are not rigorous tail bounds.",
            "Directed volume/sheet pairings and physical net-current residuals are retained without repairs.",
            "Harmonic partial sums use directly reintegrated current moments, not the saved radial current interpolation.",
            "No trajectory or evolution matrix was changed.",
        ],
    )
    if args.radial_order:
        result["gap_pairings"] = integrated[:, :, reported][:, :, :, reported].tolist()
        result["gap_harmonic_partial_sums"] = [
            dict(
                degree=cutoff, gram=integrated_partial_sums[i][np.ix_(reported, reported)].tolist()
            )
            for i, cutoff in enumerate(args.degrees)
        ]
    if args.all_currents:
        path = args.output.with_suffix(".npz")
        gram = integrated.sum((0, 1))[:-1, :-1]
        spectrum = np.linalg.eigvalsh((gram + gram.T) / 2)
        np.savez_compressed(
            path,
            toroidal_gram=gram,
            source_pairings=integrated,
            harmonic_partial_sums=integrated_partial_sums,
            harmonic_degrees=args.degrees,
            current_coordinates=coordinates,
            assembled_complete_field_gram=metric,
        )
        result.update(
            matrix_path=str(path),
            matrix_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            matrix_domain="gap" if args.radial_order else "one sphere per radial interval",
            symmetric_part_eigenvalue_range=[float(spectrum[0]), float(spectrum[-1])],
            relative_reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        )
    args.output.write_text(json.dumps(result, default=str, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
