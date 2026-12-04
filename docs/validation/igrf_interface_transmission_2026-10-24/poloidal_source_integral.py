"""Poloidal current kernels integrated through coincident source cells.

The energy identity int b1.b2 = int J1.A2 requires continuous source
integration. Pointwise self-pairings are infinite and must not be
deleted or softened. Partition each parameter box at the observation
label, then integrate its pyramids with a Duffy transformation. The
t**(d-1) Jacobian cancels the integrable 1/distance singularity for
sheet (d=2) and volume (d=3) sources.

This observer does not change the evolution's magnetic form. Its
quadrature must converge before it can be used for energy assembly.
Reference: Duffy (1982), doi:10.1137/0719090.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from poloidal_ribbon_flux import poloidal_kernel, unit_rule
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_coordinates
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import (
    physical_curve,
    tube_curve,
    tube_direction_modes,
    tube_jacobian,
    tube_radius,
    tube_sheet_geometry,
)


def periodic_current_elements(geometry, region, source, regular, degree, m, longitudes):
    """Evaluate regular closed or sheet currents on shifted rings.

    Sheet source columns are (longitude offset, along-line fraction);
    closed sources prepend the apex angle. Return X, dX/df and signed
    flux with leading axes (longitude, source, leg). FFT synthesis
    evaluates the existing finite series, with no interpolation, mode
    cutoff or refit. Normalize directions AFTER synthesis, as tube_curve
    does. Logarithmic and cap volume currents are not inputs here.
    """
    offset, fraction = source[:, -2:].T

    def synthesize(coefficients, orders):
        orders = np.rint(orders).astype(int)
        phase = np.exp(1j * offset[:, None] * orders)
        values = coefficients * phase.reshape(phase.shape + (1,) * (coefficients.ndim - 2))
        spectrum = np.zeros((len(source), longitudes, *values.shape[2:]), dtype=complex)
        # Folding modes is exact sampling even below Nyquist; it does
        # not discard them. Integration still needs resolved rings.
        np.add.at(spectrum, (slice(None), orders % longitudes), values)
        return (longitudes * np.fft.ifft(spectrum, axis=1).real).swapaxes(0, 1)

    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    if region == "sheet":
        sheet = tube_sheet_geometry(geometry["cap"])
        c = sheet["coefficients"]
        along = np.polynomial.chebyshev.chebvander(2 * fraction - 1, len(c) - 1)
        ct = 2 * np.polynomial.chebyshev.chebder(c, axis=0)
        directions = synthesize(
            np.tensordot(along, c, axes=(1, 0)).swapaxes(1, 2), sheet["orders"]
        )
        slopes = synthesize(
            np.tensordot(along[:, : len(ct)], ct, axes=(1, 0)).swapaxes(1, 2), sheet["orders"]
        )
        x, tangent = physical_curve(
            "cap", np.zeros((1, len(source))), fraction[None], directions, slopes
        )
        amplitudes = regular[3 * size :].reshape(2, width, -1).swapaxes(0, 1)[None]
        flux = synthesize(sheet["flux"][None], sheet["orders"])
    elif region == "closed":
        chart, angle = geometry["closed"], source[:, 0]
        modes, slopes, inverse = tube_direction_modes(chart, angle, fraction)
        directions = synthesize(modes[inverse], chart["orders"])
        slopes = synthesize(slopes[inverse], chart["orders"])
        x, tangent = physical_curve("closed", angle[None], fraction[None], directions, slopes)
        amplitudes = np.polynomial.legendre.legval(
            2 * np.sin(angle) ** 2 - 1, regular[:size].reshape(degree + 1, width, -1)
        )
        amplitudes = np.moveaxis(amplitudes, -1, 0)[:, :, None, :]
        boundary = chart["boundaries"][INNER]
        c = boundary["coefficients"][..., 6]
        angles, inverse = np.unique(angle, return_inverse=True)
        angular = np.polynomial.chebyshev.chebvander(4 * angles / np.pi - 1, len(c) - 1)
        flux = synthesize((angular @ c)[inverse], boundary["orders"])
        u, du = endpoint_coordinates("closed", angle)
        flux *= (du / u**2)[None]
    else:
        raise ValueError("Use regular closed currents or separating sheets.")
    modes = np.empty_like(amplitudes, dtype=complex)
    modes[:, 0] = amplitudes[:, 0]
    modes[:, 1::2] = (amplitudes[:, 1::2] - 1j * amplitudes[:, 2::2]) / 2
    modes[:, 2::2] = modes[:, 1::2].conj()
    orders = np.r_[0, np.column_stack((np.arange(1, m + 1), -np.arange(1, m + 1))).ravel()]
    density = synthesize(modes, orders)
    return x, tangent, density * flux[:, :, None, None] * np.array([-1, 1])[None, None, :, None]


def source_cell_rule(bounds, centre, order, panels=None, *, corner_power=1):
    """Yield open quadratures covering a box, with no omitted diagonal.

    Partition into tensor cells, inserting centre among their edges.
    Only cells touching centre need the singular transformation;
    ordinary tensor Gauss quadrature covers the smooth remainder.
    In each box cornered at centre, split by the largest normalized
    coordinate. In three dimensions these maps are permutations of
    (t,t*u,t*v), with Jacobian t**2; in two, (t,t*u) with Jacobian t.
    Their interiors are disjoint and their union is the entire box.
    Zero-length pieces occur only when centre lies on its boundary.
    The centre selects an integration map, not a displaced source.
    corner_power sets t=q**power inside the Duffy cells only. Power
    two also resolves the narrow near-source transition at t~distance;
    it changes quadrature variables, never the kernel or source domain.
    """
    bounds, centre = np.asarray(bounds), np.asarray(centre)
    dimension = len(centre)
    panels = np.ones(dimension, dtype=int) if panels is None else np.asarray(panels)
    if (
        dimension not in (2, 3)
        or bounds.shape != (dimension, 2)
        or np.any(bounds[:, 0] >= bounds[:, 1])
        or np.any(centre < bounds[:, 0])
        or np.any(centre > bounds[:, 1])
        or order < 1
        or panels.shape != (dimension,)
        or np.any(panels < 1)
        or np.any(panels != panels.astype(int))
        or corner_power < 1
    ):
        raise ValueError("Use a 2D/3D box, an enclosed centre and positive orders/panel counts.")
    z, w = unit_rule(order)
    nodes = np.stack(np.meshgrid(*([z] * dimension), indexing="ij"), axis=-1).reshape(
        -1, dimension
    )
    weights = np.prod(np.stack(np.meshgrid(*([w] * dimension), indexing="ij")), axis=0).ravel()
    t = nodes[:, 0] ** corner_power
    dt = corner_power * nodes[:, 0] ** (corner_power - 1)
    edges = [
        np.unique(np.r_[np.linspace(*edge, int(n) + 1), c])
        for edge, c, n in zip(bounds, centre, panels, strict=True)
    ]
    for cell in product(*(list(zip(edge[:-1], edge[1:], strict=True)) for edge in edges)):
        lower, upper = np.asarray(cell).T
        if np.any(centre < lower) or np.any(centre > upper):
            yield lower + nodes * (upper - lower), weights * np.prod(upper - lower)
            continue
        lengths = np.where(centre == lower, upper - centre, lower - centre)
        volume = abs(np.prod(lengths))
        for axis in range(dimension):
            fractions = np.broadcast_to(t[:, None], nodes.shape).copy()
            other = np.arange(dimension) != axis
            fractions[:, other] *= nodes[:, 1:]
            yield centre + fractions * lengths, weights * volume * t ** (dimension - 1) * dt


def sheet_source_rule(fraction, order):
    """Split the sheet at equal radius, resolving thin source strips.

    Coordinates are (relative longitude, along-line fraction). Each
    side of the radial split starts with a square corner cell of width
    h, its fraction extent. Subsequent longitude panels double in
    width up to pi. This covers the entire strip with bounded aspect
    ratio near the kernel; no thin triangle spans half a longitude
    circle. A quadratic Duffy map resolves its near-source corner.
    """
    z, w = unit_rule(order)
    v, f = np.meshgrid(z, z, indexing="ij")
    nodes = np.column_stack((v.ravel(), f.ravel()))
    weights = (w[:, None] * w).ravel()
    corners = list(source_cell_rule([[0, 1], [0, 1]], [0, 0], order, corner_power=2))
    for extent, direction in ((fraction, -1), (1 - fraction, 1)):
        if extent == 0:
            continue
        for side in (-1, 1):
            for points, measure in corners:
                yield (
                    np.column_stack(
                        (
                            side * extent * points[:, 0],
                            fraction + direction * extent * points[:, 1],
                        )
                    ),
                    extent**2 * measure,
                )
            left = extent
            while left < np.pi:
                right = min(2 * left, np.pi)
                yield (
                    np.column_stack(
                        (
                            side * (left + (right - left) * nodes[:, 0]),
                            fraction + direction * extent * nodes[:, 1],
                        )
                    ),
                    extent * (right - left) * weights,
                )
                left = right


def current_elements(geometry, region, labels, regular, log, degree, m):
    """Return positions, tangents and signed fluxes before quadrature.

    J dV = (dx/df) dI da dv df for volume FACs; the separating sheets
    have J dV = (dx/df) dI dv df. Both legs follow the traced field,
    with the same (-,+) orientation as the existing ribbon observer.
    """
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    chart = geometry["closed" if region == "closed" else "cap"]
    x, tangent = tube_curve(chart, labels)
    angle, longitude = labels[:, :2].T
    if region == "sheet":
        sheet = tube_sheet_geometry(chart)
        measure = (np.exp(1j * longitude[:, None] * sheet["orders"]) @ sheet["flux"]).real
        profiles = source_profile("sheet", np.full_like(longitude, OUTER), longitude, 0, m)
        density = (
            np.einsum("pm,lmk->plk", profiles, regular[3 * size :].reshape(2, width, -1))
            * measure[:, None, None]
        )
    else:
        profiles = current_flux_density(
            chart["boundaries"][INNER],
            angle,
            longitude,
            radial_degree=0,
            longitude_degree=m,
            cap_profile="grazing",
        )
        # Contract the polynomial coefficients before combining with
        # longitude. This evaluates the same current without building
        # a (points, polynomial * Fourier modes) design array.
        angles, inverse = np.unique(angle, return_inverse=True)
        u = 2 * np.sin(angles) ** (2 if region == "closed" else 1) - 1
        if region == "closed":
            amplitudes = np.polynomial.legendre.legval(
                u, regular[:size].reshape(degree + 1, width, -1)
            )
            density = np.einsum("pm,pmk->pk", profiles, np.moveaxis(amplitudes, -1, 0)[inverse])
            density += (
                current_flux_density(
                    chart["boundaries"][INNER],
                    angle,
                    longitude,
                    radial_degree=0,
                    longitude_degree=(len(log) - 1) // 2,
                    cap_profile="grazing",
                    closed_profile="logarithmic",
                )
                @ log
            )
            density = np.broadcast_to(density[:, None], (len(labels), 2, density.shape[-1]))
        else:
            amplitudes = np.polynomial.legendre.legval(
                u, regular[size : 3 * size].reshape(2, degree + 1, width, -1).swapaxes(0, 1)
            )
            density = np.einsum("pm,plmk->plk", profiles, np.moveaxis(amplitudes, -1, 0)[inverse])
    return x, tangent, density * np.array([-1, 1])[None, :, None]


def current_cells(region, label, order, panels):
    """Integrate across r_source=r_observer without crossing its kink.

    The poloidal projection has a radial derivative jump on that
    entire sphere, not just at coincident points. Split each traced
    source leg there, and apply the Duffy rule within each piece.
    The triangular coordinate change has determinant da/du * df/dt;
    its angle-dependent radial split does not change the FAC tangent.
    Quadratic angle maps resolve the turning point and log endpoint.
    """
    angle, longitude, fraction = label
    radius = tube_radius("closed", angle, fraction)[0]
    turn = np.arcsin(np.sqrt((radius - INNER) / (OUTER - INNER)))
    periodic = (longitude - np.pi, longitude + np.pi)
    angular = (
        [(0, turn, "linear", 1), (turn, angle, "turn", 1), (angle, np.pi / 2, "log", 0)]
        if region == "closed"
        else [(0, np.pi / 2, "linear", 0)]
    )
    for left, right, mapping, centre in angular:
        split = region != "closed" or left >= turn
        for side in range(2 if split else 1):
            bounds = [periodic, (0, 1)]
            corner = [longitude, 1 - side]
            partitions = [4 * panels, panels]
            if region != "sheet":
                bounds.insert(0, (0, 1))
                corner.insert(0, centre)
                partitions.insert(0, panels)
            for nodes, weights in source_cell_rule(bounds, corner, order, partitions):
                v, t = nodes[:, -2:].T
                if region == "sheet":
                    a, da = np.zeros_like(t), 1
                else:
                    u = nodes[:, 0]
                    if mapping == "turn":
                        a, da = left + (right - left) * u**2, 2 * (right - left) * u
                    elif mapping == "log":
                        a = right - (right - left) * (1 - u) ** 2
                        da = 2 * (right - left) * (1 - u)
                    else:
                        a, da = left + (right - left) * u, right - left
                f, df = t, 1
                if split:
                    if region == "closed":
                        cut = np.sqrt(np.sin(a + turn) * np.sin(a - turn)) / np.sin(a)
                    else:
                        linear = -tube_radius("cap", a, 0.0)[1]
                        quadratic = OUTER - INNER - linear
                        cut = (
                            2
                            * (OUTER - radius)
                            / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
                        )
                    df = cut if side == 0 else 1 - cut
                    f = df * t + (0 if side == 0 else cut)
                yield np.column_stack((a, v, f)), weights * da * df


def closed_point_pairing(
    geometry, label, leg, regular, log, degree, m, *, order, image_order, panels=1
):
    """Integrate A.dx/df at one closed-line point from all currents.

    Return axes (closed/cap/sheet, free/image, field). The observation
    is held fixed as the source quadrature changes. The sources split
    at the observation radius, including on the separating sheets;
    this is an integration split, not a new source or radial current.
    The near-field and all opposite-leg contributions are retained.
    Like poloidal_path_flux, convert audit amplitudes to SI line
    integrals (volts for rate amplitudes) exactly once, here.
    """
    positions, jacobian = tube_jacobian(geometry["closed"], np.asarray([label]))
    point, tangent = positions[0, leg], jacobian[0, 2, leg]
    result = np.zeros((3, 2, regular.shape[-1]))
    image_rule = unit_rule(image_order)
    for k, region in enumerate(("closed", "cap", "sheet")):
        for labels, weights in current_cells(region, label, order, panels):
            sources, tangents, density = current_elements(
                geometry, region, labels, regular, log, degree, m
            )
            kernel = poloidal_kernel(point, tangent, sources, tangents, image_rule)
            result[k] += np.einsum("plc,plk,p->ck", kernel, density, weights)
    return result * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def main():
    """Compare source-cell and split-path integration on saved rates."""
    from magnetic_fields import read_arrays
    from poloidal_ribbon_flux import poloidal_path_flux
    from steady_check import read_steady
    from volume_sources import saved_current_coordinates

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--time", type=float, nargs="+", required=True)
    parser.add_argument(
        "--label", type=float, nargs=3, required=True, metavar=("ANGLE", "LONGITUDE", "FRACTION")
    )
    parser.add_argument("--leg", type=int, choices=(0, 1), required=True)
    parser.add_argument("--order", type=int, nargs="+", required=True)
    parser.add_argument(
        "--panels", type=int, default=2, help="Cells per short coordinate; 4x in longitude."
    )
    parser.add_argument("--image-order", type=int, required=True)
    parser.add_argument(
        "--reference-rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("ANGLE", "ALONG", "LONGITUDE", "IMAGE"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output; completed evidence is preserved.")
    if not 0 < args.label[0] < np.pi / 2 or not 0 < args.label[2] < 1:
        parser.error("Select an interior point of a closed field line.")
    if min(*args.order, args.image_order, *args.reference_rule) < 2:
        parser.error("Use quadrature orders >= 2.")
    if args.panels < 1:
        parser.error("Use at least one quadrature panel.")
    provenance = {}
    history, hr = read_arrays(args.history, provenance)
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("History and reference identify different trials.")
    provenance[str(reference)] = parent["sha256"]
    indices = [history["times"].tolist().index(t) for t in args.time]
    regular, log = saved_current_coordinates(h)
    rates = history["rate"][indices, -regular.shape[1] :].T
    regular, log = regular @ rates, log @ rates
    degree, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    labels = np.asarray([args.label])
    points, jacobian = tube_jacobian(geometry["closed"], labels)
    dl = np.zeros_like(points)
    dl[:, args.leg] = jacobian[:, 2, args.leg]
    started = perf_counter()
    # Both source observers return SI line integrals.
    old = poloidal_path_flux(
        geometry,
        args.label[1],
        points.transpose(1, 0, 2),
        dl.transpose(1, 0, 2),
        labels,
        regular,
        log,
        degree,
        m,
        args.reference_rule,
    ).sum(axis=0)
    reference_seconds = perf_counter() - started
    for path in (
        Path(__file__),
        Path(poloidal_path_flux.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
        Path(current_flux_density.__code__.co_filename),
        Path(source_profile.__code__.co_filename),
        reference.with_suffix(".json"),
        Path(parent["geometry"]),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        complete=False,
        full_model_accepted=False,
        scope="Fixed-point current vector potential, not a re-solved trajectory or full energy.",
        history_sha256=hr["sha256"],
        reference_sha256=parent["sha256"],
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        axes=["closed/cap/sheet", "free/image", "saved time"],
        units="V per unit field-line fraction",
        reference_pairings=old.tolist(),
        reference_seconds=reference_seconds,
        rows=[],
        provenance=provenance,
        executed_source=Path(__file__).read_text(),
    )
    print("Split-path reference", reference_seconds, old.sum(axis=(0, 1)), flush=True)
    for order in args.order:
        start = perf_counter()
        value = closed_point_pairing(
            geometry,
            args.label,
            args.leg,
            regular,
            log,
            degree,
            m,
            order=order,
            image_order=args.image_order,
            panels=args.panels,
        )
        seconds = perf_counter() - start
        report["rows"].append(
            dict(
                order=order,
                pairings=value.tolist(),
                difference=(value - old).tolist(),
                seconds=seconds,
            )
        )
        report["complete"] = len(report["rows"]) == len(args.order)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            "Source-cell order",
            order,
            "seconds",
            seconds,
            "total",
            value.sum(axis=(0, 1)),
            flush=True,
        )


if __name__ == "__main__":
    main()
