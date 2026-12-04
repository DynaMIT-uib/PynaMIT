"""Reconstruct IGRF currents with continuous radial Green integrals.

This is a magnetic reconstruction audit, not a loaded gap evolution.
For sheets the two legs share sigma(v)=(cos(v),sin(2v)); the source
is exactly j=sigma(v) B0 delta(u-RM), with no finite thickness. Smooth
volume sources retain the input of check_igrf_current_field unchanged.
Angular SH projection remains finite; pointwise sheet jumps are NOT
certified.

At the grazing sphere, jr_n=sqrt(RM-r)*f_n(r) and
jdf_n=g_n(r)/sqrt(RM-r). Interpolate the smooth f,g, not their singular
products. In radial Green integrals, t=sqrt(RM-r) cancels the jdf
singularity exactly. Both normal magnetic traces are zero. Geometry
and quadrature are CPU setup; sampled fields become ordinary LinearMaps.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.math import as_linear_map, backend_context
from numpy.polynomial import chebyshev as cheb
from scipy.fft import dct
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_field import (
    field_line_current_coefficients,
    reconstruction_checks,
)
from scripts.tools.check_igrf_currents import INNER, OUTER, apex_position, apex_sphere_samples
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, spherical_frame
from scripts.tools.check_igrf_mapping import igrf_snapshot


def prepare_current(field, basis, radial_order, longitude_count, *, source, angular_order=20):
    """Interpolate regular current factors on Chebyshev roots."""
    nodes = np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order)
    radii = (INNER + OUTER) / 2 + (OUTER - INNER) / 2 * nodes
    values, balances = [], []
    for radius in radii:
        current, balance = field_line_current_coefficients(
            field,
            basis,
            radius,
            order=angular_order,
            longitude_count=longitude_count,
            sheet=source == "sheet",
        )
        factor = np.sqrt(OUTER - radius) if source == "sheet" else 1.0
        values.append(current * np.array([1 / factor, factor, factor])[:, None, None])
        balances.append(balance)
        print(f"{source} source sphere {len(values)}/{radial_order}", flush=True)
    values = np.asarray(values)
    # Square interpolation at Chebyshev roots, not a regularized fit.
    coefficients = np.linalg.solve(
        cheb.chebvander(nodes, radial_order - 1), values.reshape(radial_order, -1)
    )
    return dict(
        basis=basis,
        coefficients=coefficients.reshape(values.shape),
        balances=np.asarray(balances),
        source=source,
    )


def continuity_radial_coefficients(coefficients, degrees):
    """Use independent CF moments as radial-current derivative data.

    Solenoidality gives r*djr/dr + 2*jr = l(l+1)*jcf.
    At Chebyshev roots in z=2*sqrt((R-r)/(R-a))-1, this supplies
    derivatives as well as values for jr. Hermite interpolation doubles
    order without another source integral. CF and DF source moments
    remain unchanged, zero-padded in the same polynomial basis.

    This is a radial interpolation of the same current, not a filter
    or a replacement of independent convergence checks. Input factors
    are (jr, sqrt(R-r)*jcf, sqrt(R-r)*jdf), in that order.
    """
    count = len(coefficients)
    theta = np.pi * (np.arange(count) + 0.5) / count
    z = np.cos(theta)
    span = np.sqrt(OUTER - INNER)
    t = span * (z + 1) / 2
    radius = OUTER - t**2
    V = cheb.chebvander(z, count - 1)
    derivative = cheb.chebvander(z, count - 2) @ cheb.chebder(np.eye(count), axis=0)
    shape = coefficients[:, 0].shape
    jr = (V @ coefficients[:, 0].reshape(count, -1)).reshape(shape)
    cf = (V @ coefficients[:, 1].reshape(count, -1)).reshape(shape)
    N = np.asarray(degrees) * (np.asarray(degrees) + 1)
    wanted = -span * (N[None, :, None] * cf - 2 * t[:, None, None] * jr) / radius[:, None, None]
    sampled = (derivative @ coefficients[:, 0].reshape(count, -1)).reshape(shape)
    # p=I(jr)+T_count*q. T_count vanishes at every saved node;
    # choose q there to recover the independently supplied derivative.
    q = (wanted - sampled) / (count * np.sin(count * theta) / np.sin(theta))[:, None, None]
    q = dct(q, type=2, axis=0) / count
    q[0] /= 2
    result = np.zeros((2 * count, *coefficients.shape[1:]), dtype=coefficients.dtype)
    result[:count] = coefficients
    result[count, 0] += q[0]
    result[count + np.arange(1, count), 0] += q[1:] / 2
    result[count - np.arange(1, count), 0] += q[1:] / 2
    return result


def factored_current(reconstruction, radius):
    """Evaluate regular factors, including finite endpoint limits."""
    if reconstruction["source"] == "independent-segments":
        # Independent half sheets have finite jr at grazing; only their
        # horizontal moments carry 1/sqrt(R-r). Use sqrt(R-r), not
        # r, for their radial interpolation. Grazing cap currents
        # also have logarithmic terms: after this factorization they
        # are bounded, but still require a radial convergence check.
        coordinate = 2 * np.sqrt((OUTER - np.asarray(radius)) / (OUTER - INNER)) - 1
    else:
        coordinate = (2 * np.asarray(radius) - INNER - OUTER) / (OUTER - INNER)
    coefficients = reconstruction["coefficients"]
    return (
        cheb.chebvander(coordinate, coefficients.shape[0] - 1)
        @ coefficients.reshape(coefficients.shape[0], -1)
    ).reshape(coordinate.shape + coefficients.shape[1:])


def poloidal_green_array(
    degrees, radial_order, radius, *, source, current_field, quadrature_order=48
):
    """Return the radial Green map, independent of harmonic order.

    Analytic solid-harmonic kernels are integrated on each side of r.
    The change of variable removes the inverse-square-root factor.
    Grazing-cap sources can retain integrable logarithms: quadrature
    refinement is still required. It never samples jdf at the grazing
    sphere or assigns it an artificial finite value.
    Axes are (radius,br/bcf,degree,radial coefficient). The source
    convention is unchanged: smooth currents are unfactored; sheet
    and independent-segment currents retain sqrt(R-r)*jdf. The latter
    uses the square-root radial coordinate. Explicit free/zero-normal
    choices retain or cancel the natural boundary normal traces.
    """
    radius = np.atleast_1d(radius)
    if np.any((radius < INNER) | (radius > OUTER)):
        raise ValueError("Magnetic samples must lie inside the gap.")
    n = np.asarray(degrees)
    N = n * (n + 1)
    nodes, weights = roots_legendre(quadrature_order)
    free = current_field == "free"
    evaluation = radius if free else np.r_[radius, INNER, OUTER]
    t = np.sqrt(OUTER - evaluation)
    lower = np.stack((np.zeros_like(t), t), axis=1)
    upper = np.stack((t, np.full_like(t, np.sqrt(OUTER - INNER))), axis=1)
    samples = (lower + upper)[..., None] / 2 + (upper - lower)[..., None] * nodes / 2
    # jdf(s) ds = -2*g(s) dt, s=RM-t**2.
    source_radius = OUTER - samples**2
    measure = (upper - lower)[..., None] * weights
    if source == "smooth":
        # For smooth sources jdf ds=-2*t*jdf dt.
        measure = measure * samples
    exponent = np.stack((1 - n, n + 2))
    kernel = (source_radius[..., None] / evaluation[:, None, None, None]) ** exponent[
        None, :, None, :
    ]
    coordinate = (
        2 * samples / np.sqrt(OUTER - INNER) - 1
        if source == "independent-segments"
        else (2 * source_radius - INNER - OUTER) / (OUTER - INNER)
    )
    polynomial = cheb.chebvander(coordinate, radial_order - 1)
    # Integrate each radial basis function once, before applying the
    # current columns. This is the same quadrature in the opposite
    # contraction order, avoiding (quadrature, harmonic, source) arrays.
    green = np.einsum("rbqk,rbqt,rbq->rbkt", kernel, polynomial, measure, optimize=True)
    branch = -green / (2 * n + 1)[None, None, :, None]
    regular, irregular = (branch[:, 0], branch[:, 1]) if free else (branch[:-2, 0], branch[:-2, 1])
    if current_field == "zero-normal":
        inner_free, outer_free = branch[-2:].sum(axis=1)
        A, B = (INNER / OUTER) ** (n - 1), (INNER / OUTER) ** (n + 2)
        inner_image = (A[:, None] * outer_free - inner_free) / (1 - A * B)[:, None]
        outer_image = (B[:, None] * inner_free - outer_free) / (1 - A * B)[:, None]
        regular = regular + (radius[:, None, None] / OUTER) ** (n[None, :, None] - 1) * outer_image
        irregular = (
            irregular + (INNER / radius[:, None, None]) ** (n[None, :, None] + 2) * inner_image
        )
    elif current_field != "free":
        raise ValueError("Current fields must use free or zero-normal traces.")
    br = N[None, :, None] * (regular + irregular)
    bcf = (n + 1)[None, :, None] * regular - n[None, :, None] * irregular
    return np.stack((br, bcf), axis=1)


def poloidal_field_coefficients(
    degrees, df_current, radius, *, source, current_field, quadrature_order=48
):
    """Apply one radial Green map per degree to all harmonic orders.

    df_current has axes (radial order,harmonic,field). Grouping by
    degree changes only contraction order; no source mode is omitted.
    Avoid storing an identical kernel for every longitudinal order.
    """
    degrees = np.asarray(degrees)
    ell = np.unique(degrees)
    green = poloidal_green_array(
        ell,
        len(df_current),
        radius,
        source=source,
        current_field=current_field,
        quadrature_order=quadrature_order,
    )
    result = np.empty(
        (len(green), 2, len(degrees), df_current.shape[-1]),
        dtype=np.result_type(df_current, float),
    )
    for index, degree in enumerate(ell):
        selected = degrees == degree
        coefficients = df_current[:, selected].reshape(len(df_current), -1)
        result[:, :, selected] = (
            green[:, :, index].reshape(-1, len(df_current)) @ coefficients
        ).reshape(len(green), 2, selected.sum(), -1)
    return result


def magnetic_field_coefficients(reconstruction, radius, *, quadrature_order=48):
    """Combine poloidal Green fields and toroidal Ampere fields.

    Return spherical (br,bcf,bdf) coefficients in B*. The poloidal
    field depends only on jdf; bdf=-r*jr/[l(l+1)]. Keep these source
    roles separate, avoiding zero/unused current components in
    poloidal-only energy controls.
    """
    radius = np.atleast_1d(radius)
    n = np.asarray(reconstruction["basis"].n)
    N = n * (n + 1)
    poloidal = poloidal_field_coefficients(
        n,
        reconstruction["coefficients"][:, 2],
        radius,
        source=reconstruction["source"],
        current_field=reconstruction.get("current_field", "zero-normal"),
        quadrature_order=quadrature_order,
    )
    jr = factored_current(
        dict(reconstruction, coefficients=reconstruction["coefficients"][:, 0]), radius
    )
    if reconstruction["source"] == "sheet":
        jr = np.sqrt(OUTER - radius)[:, None, None] * jr
    bdf = -radius[:, None, None] * jr / N[None, :, None]
    return np.concatenate((poloidal, bdf[:, None]), axis=1)


def magnetic_field_operator(reconstruction, grid, radius, *, quadrature_order=48):
    """Map current amplitudes to spherical (r,theta,phi) tesla."""
    radius = np.broadcast_to(radius, (grid.size,))
    radii, indices = np.unique(radius, return_inverse=True)
    modes = magnetic_field_coefficients(reconstruction, radii, quadrature_order=quadrature_order)[
        indices
    ]
    basis = reconstruction["basis"]
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    grad = np.asarray(basis.surface_gradient_array(grid, persist=False))
    radial = np.einsum("pk,pkm->pm", Y, modes[:, 0])
    horizontal = np.einsum("cpk,pkm->cpm", grad, modes[:, 1]) + np.einsum(
        "cpk,pkm->cpm", np.stack((-grad[1], grad[0])), modes[:, 2]
    )
    return as_linear_map(
        MAGNETIC_SCALE_T * np.concatenate((radial[None], horizontal)),
        input_shape=(reconstruction["coefficients"].shape[-1],),
    )


def sheet_checks(field, reconstruction, *, longitude_count):
    """Check independent current moments, not a pointwise delta."""
    radii = INNER + (OUTER - INNER) * np.array([0.17, 0.51, 0.89, 0.997])
    basis = reconstruction["basis"]
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    derivative_coefficients = (
        cheb.chebder(reconstruction["coefficients"], axis=0) * 2 / (OUTER - INNER)
    )
    derivative_reconstruction = dict(reconstruction, coefficients=derivative_coefficients)
    moments, balances = zip(
        *[
            field_line_current_coefficients(
                field, basis, radius, order=1, longitude_count=longitude_count, sheet=True
            )
            for radius in radii
        ],
        strict=True,
    )
    moments = np.asarray(moments)
    factor = np.sqrt(OUTER - radii)[:, None, None]
    regular = factored_current(reconstruction, radii)
    represented = regular * np.stack((factor, 1 / factor, 1 / factor), axis=1)
    # div(j)=0 requires (r**2 jr)'=n(n+1)*r*jcf. The right side
    # is integrated afresh at other radii, not differentiated from jr.
    jr_derivative = factor * factored_current(derivative_reconstruction, radii)[:, 0] - regular[
        :, 0
    ] / (2 * factor)
    r = radii[:, None, None]
    cf_from_flux = (2 * r * represented[:, 0] + r**2 * jr_derivative) / (
        r * (n * (n + 1))[None, :, None]
    )
    vector_weight = (norm * n * (n + 1))[None, :, None]
    errors = np.sqrt(
        np.sum(vector_weight * (cf_from_flux - moments[:, 1]) ** 2, axis=1)
        / np.sum(vector_weight * moments[:, 1] ** 2, axis=1)
    )
    values = magnetic_field_coefficients(reconstruction, np.r_[INNER, radii, OUTER])
    refined = magnetic_field_coefficients(
        reconstruction, np.r_[INNER, radii, OUTER], quadrature_order=72
    )
    return dict(
        radii_reference_radii=radii.tolist(),
        relative_current_continuity_errors=errors.tolist(),
        relative_source_interpolation_error=float(
            np.linalg.norm(represented - moments) / np.linalg.norm(moments)
        ),
        relative_green_quadrature_change=float(
            np.linalg.norm(values - refined) / np.linalg.norm(refined)
        ),
        relative_normal_boundary_field=float(
            np.linalg.norm(values[[0, -1], 0]) / np.linalg.norm(values)
        ),
        max_relative_net_current=float(np.max(abs(np.asarray(balances)))),
        magnetic_coefficients=values.tolist(),
    )


def sheet_observable_checks(field, reconstruction, degrees):
    """Resolve sheet energy and eight-degree footprint averages.

    Integrate Cartesian B over spherical caps centred on the actual
    lower footprints and upper grazing curve. A finite-area observable
    does not assert a pointwise value on the singular sheet. Angular
    restriction uses one source projection; it is not a refit.
    Energy matrices are in B*^2 L^3/mu0, so energy is x.T H x/2.
    """
    basis = reconstruction["basis"]
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    modal_energy = []
    for order in (48, 72):
        nodes, weights = roots_legendre(order)
        t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
        r = OUTER - t**2
        measure = np.sqrt(OUTER - INNER) * t * weights * r**2
        H = np.zeros((n.size, 2, 2))
        for start in range(0, order, 24):
            b = magnetic_field_coefficients(reconstruction, r[start : start + 24])
            weight = measure[start : start + 24, None, None] * norm[None, None]
            weight = weight * np.stack((np.ones_like(n), n * (n + 1), n * (n + 1)))[None]
            H += np.einsum("rckm,rckn,rck->kmn", b, b, weight)
        modal_energy.append(H)
    longitude = np.arange(4) * np.pi / 2
    lower, _, _ = apex_sphere_samples(field, np.full(4, OUTER), longitude, INNER)
    upper = np.array([apex_position(field, OUTER, v) for v in longitude])
    centers = [lower.reshape(-1, 3) / INNER, upper / OUTER]
    boundary_modes = magnetic_field_coefficients(reconstruction, [INNER, OUTER])
    averages = []
    for order in (12, 20):
        nodes, weights = roots_legendre(order)
        cosine = (1 + np.cos(np.deg2rad(8))) / 2 + (1 - np.cos(np.deg2rad(8))) * nodes / 2
        azimuth = np.arange(2 * order) * np.pi / order
        # Normalized cap measure; the polar solid-angle factor cancels.
        measure = np.broadcast_to(weights[:, None] / (4 * order), (order, 2 * order)).ravel()
        by_center = []
        for boundary, directions in enumerate(centers):
            for center in directions:
                tangent = np.cross([0, 0, 1], center)
                tangent /= np.linalg.norm(tangent)
                other = np.cross(center, tangent)
                position = cosine[:, None, None] * center + np.sqrt(1 - cosine**2)[
                    :, None, None
                ] * (
                    np.cos(azimuth)[None, :, None] * tangent
                    + np.sin(azimuth)[None, :, None] * other
                )
                x = position.reshape(-1, 3)
                grid = SphericalGrid(
                    theta=np.rad2deg(np.arccos(x[:, 2])),
                    phi=np.rad2deg(np.arctan2(x[:, 1], x[:, 0])),
                )
                Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
                grad = np.asarray(basis.surface_gradient_array(grid, persist=False))
                frame = spherical_frame(grid)
                evaluation = np.stack(
                    (
                        np.einsum("cp,pk,p->ck", frame[0], Y, measure),
                        np.einsum("icp,ipk,p->ck", frame[1:], grad, measure),
                        np.einsum(
                            "icp,ipk,p->ck", frame[1:], np.stack((-grad[1], grad[0])), measure
                        ),
                    )
                )
                by_center.append(np.einsum("ack,akm->kcm", evaluation, boundary_modes[boundary]))
        averages.append(np.asarray(by_center))
    fine_H = modal_energy[-1].sum(axis=0)
    fine_average = averages[-1].sum(axis=1)
    cases = []
    for degree in degrees:
        keep = n <= degree
        H = modal_energy[-1][keep].sum(axis=0)
        average = averages[-1][:, keep].sum(axis=1)
        cases.append(
            dict(
                degree=degree,
                energy_metric=H.tolist(),
                relative_energy_tail_to_finest=(np.diag(fine_H - H) / np.diag(fine_H)).tolist(),
                relative_cap_average_error_to_finest=(
                    np.linalg.norm(average - fine_average, axis=(0, 1))
                    / np.linalg.norm(fine_average, axis=(0, 1))
                ).tolist(),
                cap_average_B_over_Bstar=average.tolist(),
            )
        )
    return dict(
        cap_radius_deg=8,
        centers_unit_vectors=[x.tolist() for x in centers],
        energy_quadrature_relative_change=float(
            np.linalg.norm(modal_energy[0].sum(axis=0) - fine_H) / np.linalg.norm(fine_H)
        ),
        cap_quadrature_relative_change=float(
            np.linalg.norm(averages[0].sum(axis=1) - fine_average) / np.linalg.norm(fine_average)
        ),
        scope="Finite-bandlimit comparisons, not an error bound against an infinite-degree solution or pointwise sheet jump",
        cases=cases,
    )


def main():
    """Record refinements and replay sources without retracing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--degree", type=int, default=24)
    parser.add_argument("--source", choices=("smooth", "sheet"), default="sheet")
    parser.add_argument("--angular-order", type=int, default=20)
    parser.add_argument("--radial-orders", type=int, nargs="+", default=[8, 12, 20])
    parser.add_argument("--longitudes", type=int, default=64)
    parser.add_argument(
        "--angular-degrees",
        type=int,
        nargs="+",
        help="Also compare sheet energy and finite-area fields at these bandlimits.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="Reuse a source checkpoint; --degree may restrict its angular space.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    paths = [
        Path(__file__),
        Path("scripts/tools/check_igrf_current_field.py"),
        Path("scripts/tools/check_igrf_currents.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
    ]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    records = []
    with backend_context("numpy"):
        field = igrf_snapshot()
        basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
        if args.replay:
            with np.load(args.replay, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"]))
                if args.degree > metadata["degree"]:
                    parser.error("Replay cannot increase the saved angular bandlimit.")
                original = SHBasis(metadata["degree"], metadata["degree"], legendre_method="scipy")
                keep = np.flatnonzero(np.asarray(original.n) <= args.degree)
                coefficients = saved["coefficients"][:, :, keep]
                reconstruction = dict(
                    basis=basis, coefficients=coefficients, source=metadata["source"]
                )
            orders = [coefficients.shape[0]]
        else:
            orders = args.radial_orders
        for order in orders:
            if not args.replay:
                reconstruction = prepare_current(
                    field,
                    basis,
                    order,
                    args.longitudes,
                    source=args.source,
                    angular_order=args.angular_order,
                )
                checkpoint = args.output.with_name(f"{args.output.stem}-order{order}.npz")
                with checkpoint.open("xb") as stream:
                    np.savez_compressed(
                        stream,
                        coefficients=reconstruction["coefficients"],
                        metadata=json.dumps(
                            dict(degree=args.degree, source=args.source, source_sha256=hashes)
                        ),
                    )
            else:
                checkpoint = args.replay
            if reconstruction["source"] == "sheet":
                check = sheet_checks(field, reconstruction, longitude_count=args.longitudes + 16)
                if args.angular_degrees:
                    if max(args.angular_degrees) > args.degree:
                        parser.error("Observable bandlimits cannot exceed the source degree.")
                    check["angular_observables"] = sheet_observable_checks(
                        field, reconstruction, args.angular_degrees
                    )
            else:
                check = reconstruction_checks(
                    field,
                    lambda grid, radius, reconstruction=reconstruction: magnetic_field_operator(
                        reconstruction, grid, radius
                    ).to_array(),
                )
                grid = SphericalGrid(
                    theta=[27, 51, 84, 105, 135, 157], phi=[52, 111, 180, 239, 300, 6]
                )
                radii = INNER + (OUTER - INNER) * np.array([0.92, 0.72, 0.52, 0.32, 0.12, 0.81])
                check["additional_probes"] = reconstruction_checks(
                    field,
                    lambda grid, radius, reconstruction=reconstruction: magnetic_field_operator(
                        reconstruction, grid, radius
                    ).to_array(),
                    probe_positions=radii[:, None] * spherical_frame(grid)[0].T,
                )
            records.append(
                dict(
                    radial_order=order,
                    degree=args.degree,
                    source=reconstruction["source"],
                    source_checkpoint=str(checkpoint),
                    source_checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    **check,
                )
            )
            print(
                json.dumps(
                    {
                        key: value
                        for key, value in records[-1].items()
                        if key
                        not in (
                            "magnetic_coefficients",
                            "field_T",
                            "probe_positions_reference_radii",
                            "derivative_checks",
                            "additional_probes",
                            "angular_observables",
                        )
                    }
                    | (
                        {"ampere_errors": check["derivative_checks"][-1]["ampere_relative_error"]}
                        if "derivative_checks" in check
                        else {}
                    )
                ),
                flush=True,
            )
    args.output.write_text(
        json.dumps(
            dict(
                command=sys.argv,
                source_sha256=hashes,
                full_model_accepted=False,
                scope="Magnetic reconstruction; no loaded dynamics or pointwise sheet jump acceptance",
                cases=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
