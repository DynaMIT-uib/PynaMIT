"""Energy of FAC-tied lower potentials, without nested Green solves.

Let rho be the weighted endpoint FAC, including its line sources, and
chi=(-Delta_S)^(-1) rho on a sphere of radius a. The inverse acts on
the zero-mean part; it changes neither the physical FAC nor its CF
load. With audit mu0=1, the free-space magnetic Gram of
K=n cross grad_S chi is

    H(chi_i,chi_j) = integral rho_i(x) T(x,y) rho_j(y) dS_x dS_y,
    T = a/(4*pi) * [1 - 2*log(1 + |x-y|/(2*a))].

H is integral b_i.b_j dV; physical energy also carries 1/(2*mu0)
and the audit's field/length conversion factors.
T has harmonic eigenvalues a^3/[l(l+1)(2*l+1)] and zero monopole.
Its diagonal is FINITE, a/(4*pi), and is retained. This is the exact
inverse-Laplacian/single-layer composition, not a softened kernel.
It includes the regular lower ball and decaying exterior. Finite-gap
reflection, other potentials and volume-current energy remain separate.
All calculations here are independent CPU validation quadratures.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.sparse import issparse
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre, spence, xlogy
from scripts.tools.check_igrf_boundary_field import endpoint_curve, endpoint_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import footprint_transmission_factor, spherical_arrays
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_jacobian,
    tube_sheet_geometry,
)


def potential_source_kernel(chord, radius):
    """Bounded energy kernel for Poisson sources; chord is in metres/a.

    More generally radius and positions can share any length unit.
    With audit lengths this returns the corresponding audit energy.
    The constant fixes the zero monopole, not an adjustable gauge.
    """
    return radius / (4 * np.pi) * (1 - 2 * np.log1p(np.asarray(chord) / 2))


def regular_ball_source_kernel(chord, radius):
    """Energy kernel for the regular harmonic field grad(psi) in a ball.

    With rho=-Delta_S psi, its eigenvalues are R^3/[l(l+1)^2].
    For t=chord/2, sum (2l+1)P_l/[l(l+1)^2] equals
    I(t)-2*log(1+t), where
    I(t)=integral_0^1 -log(u)/sqrt((1-u)^2+4*t^2*u) du.
    The dilogarithm expression below evaluates that integral directly.
    xlogy retains its exact endpoint limit; no small shift is used.
    The finite diagonal is R*pi/24 and the monopole is zero.

    The real expression also extends to t>1, as required by the local
    chord model in periodic cusp subtraction. That model is subtracted
    and restored exactly; actual source points remain on the sphere.
    """
    t = np.asarray(chord) / 2
    integral = np.pi**2 / 3 - spence(t) + 3 * spence(1 + t) + xlogy(np.log1p(t), t)
    return radius / (4 * np.pi) * (integral - 2 * np.log1p(t))


def harmonic_source_pairing(coefficients, degrees, source_moments, *, radius):
    """All-space energy pairing of chi_harmonic and G*rho.

    coefficients expands the free scalar jump in real harmonics;
    source_moments is integral Y*rho dS, NOT expansion coefficients.
    Green's identity cancels the inverse Laplacian against the energy
    multiplier, leaving the monopole-free single layer a/(2*l+1).
    A constant free scalar has no magnetic field. Return every cross
    pairing, with axes (free scalar field, source field). No projection
    of the source field or truncation of its self energy is involved.
    """
    ell = np.asarray(degrees)
    multiplier = np.where(ell == 0, 0, radius / (2 * ell + 1))
    return coefficients.T @ (multiplier[:, None] * source_moments)


def weak_poisson_charges(gradient, jacobian, weights, values, derivatives):
    """Discretize -Delta_S chi by its weak gradient identity.

    On a chart (a,v), integral rho*f dS = integral grad(chi).grad(f)
    dS. Values and derivatives interpolate tests from shared radial
    endpoint nodes to interior Gauss nodes. Longitude is periodic.
    gradient has axes (Gauss,longitude,Cartesian,field), jacobian
    (Gauss,longitude,coordinate,Cartesian). weights integrate da;
    the returned (endpoint-node,longitude,field) charges include dv.

    Only first derivatives of the actual scalar enter. At shared
    physical endpoints charges from both panels add; they are not
    discarded or assigned a sheet width. A constant test has exactly
    zero derivative. This is an auxiliary potential source, NOT FAC.
    Its quadrature error must be checked before energy assembly.
    """
    ja, jv = jacobian[:, :, 0], jacobian[:, :, 1]
    area = np.linalg.norm(np.cross(ja, jv), axis=-1)
    aa, av, vv = (np.sum(a * b, axis=-1) for a, b in ((ja, ja), (ja, jv), (jv, jv)))
    da = np.einsum("qvc,qvcf->qvf", ja, gradient)
    dv = np.einsum("qvc,qvcf->qvf", jv, gradient)
    flux_a = (vv[..., None] * da - av[..., None] * dv) / area[..., None]
    flux_v = (aa[..., None] * dv - av[..., None] * da) / area[..., None]
    charge = np.einsum("qj,q,qvf->jvf", derivatives, weights, flux_a, optimize=True)
    periodic_flux = np.einsum("qj,q,qvf->jvf", values, weights, flux_v, optimize=True)
    count = gradient.shape[1]
    modes = np.arange(count // 2 + 1)
    charge -= np.fft.irfft(
        1j * modes[None, :, None] * np.fft.rfft(periodic_flux, axis=1), n=count, axis=1
    )
    return charge * (2 * np.pi / count)


def poisson_source_quadrature(gradient, jacobian, weights, derivatives, endpoints):
    """Continuous polynomial flux divergence, including panel traces.

    On each Gauss panel interpolate the contravariant fluxes in
    integral grad(chi).grad(f) dS = integral (F_a*f_a+F_v*f_v) da dv.
    Integrate their divergence at Gauss nodes, and retain the signed
    endpoint fluxes. Thus this is exactly the weak source of the
    interpolated flux, not point differentiation of chi or a new FAC.
    Fourier differentiation handles the periodic coordinate. Source
    curves occur at the Gauss nodes followed by the two endpoints.
    Adjacent endpoint contributions cancel as the flux converges.
    Neither the endpoint terms nor the kernel diagonal are dropped.
    """
    ja, jv = jacobian[:, :, 0], jacobian[:, :, 1]
    area = np.linalg.norm(np.cross(ja, jv), axis=-1)
    aa, av, vv = (np.sum(a * b, axis=-1) for a, b in ((ja, ja), (ja, jv), (jv, jv)))
    da = np.einsum("qvc,qvcf->qvf", ja, gradient)
    dv = np.einsum("qvc,qvcf->qvf", jv, gradient)
    flux_a = (vv[..., None] * da - av[..., None] * dv) / area[..., None]
    flux_v = (aa[..., None] * dv - av[..., None] * da) / area[..., None]
    count = gradient.shape[1]
    modes = np.arange(count // 2 + 1)
    rho = -np.einsum("ij,jvf->ivf", derivatives, flux_a, optimize=True)
    rho -= np.fft.irfft(1j * modes[None, :, None] * np.fft.rfft(flux_v, axis=1), n=count, axis=1)
    traces = np.einsum("ij,jvf->ivf", endpoints, flux_a, optimize=True)
    traces *= np.array([-1, 1])[:, None, None]
    return np.concatenate((weights[:, None, None] * rho, traces)) * (2 * np.pi / count)


def source_energy(points, charges, *, radius, batch_size=256, kernel=potential_source_kernel):
    """Pair weighted source measures, including every cross term.

    charges has axes (source,field) and already contains area or line
    quadrature weights. Coincident sources use the finite exact kernel.
    No diagonal is dropped, no source mean is subtracted numerically,
    and no eigenvalue correction or harmonic cutoff is used.
    """
    gram = np.zeros((charges.shape[1], charges.shape[1]))
    for start in range(0, len(points), batch_size):
        selected = slice(start, start + batch_size)
        # cdist subtracts Cartesian coordinates directly, preserving
        # tiny separations without a three-component pair tensor or
        # cancellation in |x|^2+|y|^2-2*x.y. This is a CPU quadrature.
        chord = cdist(points[selected], points) / radius
        gram += charges[selected].T @ (kernel(chord, radius) @ charges)
    return gram


def source_curve_energy(
    points,
    tangents,
    charges,
    *,
    radius,
    order,
    batch_size=16,
    source_curves=None,
    kernel=potential_source_kernel,
):
    """Pair continuous periodic source curves with cusp subtraction.

    Geometry has axes (curve,longitude,Cartesian). Charges have axes
    (curve,longitude,field), or sparse (curve*longitude,field), and
    already include transverse weights and dv. Optional source_curves
    is a second (points,tangents,charges) triple on the same grid;
    the result then has axes (target field,source field). This allows
    free/tied cross terms without padding either source with zeros.
    Keep both directed pairings when checking reciprocity: do not
    replace an independently integrated direction by a transpose.
    Longitude is sampled equally on [0,2*pi). The local chord model
    retains both transverse distance and tangential shear between
    curves: d^2=a+2*c*(1-cos(dv))+2*b*sin(dv). Complete the square in
    phase, integrate the even kernel on [0,pi], and restore its shift
    through the Fourier coefficients. The identical-curve cusp is a
    smooth endpoint. The geometric remainder uses the periodic rule.
    This shifts the analytic model's phase, never a physical source.
    This is an exact integral decomposition; model order, longitude
    and transverse rules still need independent convergence checks.
    """
    n = points.shape[1]
    source_points, source_tangents, source_charges = (
        (points, tangents, charges) if source_curves is None else source_curves
    )
    if source_points.shape[1] != n:
        raise ValueError("Source curves must share the target longitude grid.")
    charges = charges.tocsr() if issparse(charges) else charges.reshape(-1, charges.shape[-1])
    source_charges = (
        source_charges.tocsr()
        if issparse(source_charges)
        else source_charges.reshape(-1, source_charges.shape[-1])
    )
    phase = np.arange(n) * (2 * np.pi / n)
    delta = phase[:, None] - phase
    offset = (np.arange(n)[:, None] - np.arange(n)) % n
    z, w = roots_legendre(order)
    phi = (z + 1) * np.pi / 2
    # Fourier coefficients: (1/pi) integral_0^pi K(phi)*cos(k*phi).
    cosine = w[:, None] / 2 * np.cos(phi[:, None] * np.arange(n // 2 + 1))
    normal, speed = points / radius, np.linalg.norm(tangents, axis=-1) / radius
    source_normal = source_points / radius
    source_speed = np.linalg.norm(source_tangents, axis=-1) / radius
    tangent_direction = np.divide(
        tangents / radius,
        speed[..., None],
        out=np.zeros_like(tangents),
        where=speed[..., None] != 0,
    )
    source_direction = np.divide(
        source_tangents / radius,
        source_speed[..., None],
        out=np.zeros_like(source_tangents),
        where=source_speed[..., None] != 0,
    )
    # Local basis functions are exactly zero on most source curves.
    # Compress only that exact support, retaining arbitrarily small
    # nonzero values and all output columns/cross terms. This avoids
    # dense applications to thousands of absent local fields.
    source_blocks = []
    for j in range(0, len(source_normal), batch_size):
        block = source_charges[j * n : (j + batch_size) * n]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if len(columns):
            density = block[:, columns]
            source_blocks.append((j, columns, density.toarray() if issparse(density) else density))
    gram = np.zeros((charges.shape[-1], source_charges.shape[-1]))
    for i, observed in enumerate(normal):
        block = charges[i * n : (i + 1) * n]
        target_columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if not len(target_columns):
            continue
        potential = np.zeros((n, source_charges.shape[-1]))
        # Batch source curves into one BLAS application. This is the
        # same periodic integral, without one Python call/tiny matrix
        # product per curve pair or a global dense kernel in memory.
        for j, columns, density in source_blocks:
            source = source_normal[j : j + batch_size]
            distance = cdist(observed, source.reshape(-1, 3)).reshape(n, len(source), n)
            distance = distance.transpose(1, 0, 2)
            separation = observed - source
            a = np.sum(separation**2, axis=-1)
            c = speed[i] * source_speed[j : j + batch_size]
            ux, uy = tangent_direction[i], source_direction[j : j + batch_size]
            tangent = np.sqrt(c)[..., None] * (ux + uy) / 2
            b = np.sum(separation * tangent, axis=-1)
            amplitude = np.hypot(c, b)
            shift = np.arctan2(b, c)
            # a+2*c-2*hypot(c,b), without subtracting close numbers.
            # ac-b^2 = |d cross t|^2 + ac*|ux-uy|^2/4 >= 0.
            # Zero denominator means coincident stationary points;
            # their model distance is exactly zero, not a floor.
            determinant = np.sum(np.cross(separation, tangent) ** 2, axis=-1)
            determinant += a * c * np.sum((ux - uy) ** 2, axis=-1) / 4
            denominator = a + 2 * (c + amplitude)
            minimum = np.divide(
                a**2 + 4 * determinant, denominator, out=np.zeros_like(a), where=denominator != 0
            )
            model = np.sqrt(
                minimum[..., None]
                + 4 * amplitude[..., None] * np.sin((delta + shift[..., None]) / 2) ** 2
            )
            nodes = np.sqrt(minimum[..., None] + 4 * amplitude[..., None] * np.sin(phi / 2) ** 2)
            coefficients = (kernel(nodes, radius) @ cosine) * np.exp(
                1j * shift[..., None] * np.arange(n // 2 + 1)
            )
            # n*irfft gives model integration weights divided by dv;
            # charges already contain that measure. The Nyquist
            # cosine is counted once, not twice.
            integrated = n * np.fft.irfft(coefficients, n=n, axis=-1)
            pairing = kernel(distance, radius) - kernel(model, radius)
            pairing += np.take_along_axis(integrated, offset[None], axis=-1)
            potential[:, columns] += pairing.transpose(1, 0, 2).reshape(n, -1) @ density
        gram[target_columns] += block[:, target_columns].T @ potential
    return gram


def relative_source_curve_energy(
    points,
    tangents,
    charges,
    *,
    radius,
    order,
    batch_size=16,
    source_curves=None,
    kernel=potential_source_kernel,
):
    """Direct relative-longitude quadrature, as a reusable linear map.

    Integrate delta=source longitude-target longitude on both halves
    of the period, with delta=+/-pi*t^4, 0<t<1. This change of variable
    resolves close-curve features near zero without moving sources.
    Fourier phase shifts evaluate the sampled source geometry. Fourier
    moments of the ACTUAL kernel then act on all source fields at once.
    Geometry quadrature is independent of field count and amplitudes.

    Charges include longitude and transverse integration weights.
    Tangents are not needed by this direct rule. No distance model,
    diagonal omission, field smoothing or harmonic energy cutoff enters.
    Refine order separately from the absolute longitude grid; compare
    against adaptive relative_curve_pairing, not only this same rule.
    """
    n = points.shape[1]
    source_points, _, source_charges = (
        (points, tangents, charges) if source_curves is None else source_curves
    )
    if source_points.shape[1] != n:
        raise ValueError("Source curves must share the target longitude grid.")
    charges = charges.tocsr() if issparse(charges) else charges.reshape(-1, charges.shape[-1])
    source_charges = (
        source_charges.tocsr()
        if issparse(source_charges)
        else source_charges.reshape(-1, source_charges.shape[-1])
    )
    z, w = roots_legendre(order)
    t, w = (z + 1) / 2, w / 2
    delta = np.r_[-np.pi * t**4, np.pi * t**4]
    weight = np.tile(4 * np.pi * t**3 * w, 2)
    phase = np.exp(1j * delta[:, None] * np.arange(n // 2 + 1))
    analysis = weight[:, None] * phase / (2 * np.pi)
    offset = (np.arange(n)[:, None] - np.arange(n)) % n
    targets = []
    for i, p in enumerate(points / radius):
        block = charges[i * n : (i + 1) * n]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if len(columns):
            density = block[:, columns]
            targets.append((p, columns, density.toarray() if issparse(density) else density))
    gram = np.zeros((charges.shape[-1], source_charges.shape[-1]))
    if not targets:
        return gram
    for j in range(0, len(source_points), batch_size):
        block = source_charges[j * n : (j + batch_size) * n]
        columns = (
            np.unique(block.indices)
            if issparse(block)
            else np.flatnonzero(np.any(block != 0, axis=0))
        )
        if not len(columns):
            continue
        density = block[:, columns]
        density = density.toarray() if issparse(density) else density
        spectrum = np.fft.rfft(source_points[j : j + batch_size] / radius, axis=1)
        shifted = np.fft.irfft(spectrum[:, None] * phase[None, :, :, None], n=n, axis=2)
        for observed, target_columns, charge in targets:
            chord = np.linalg.norm(observed - shifted, axis=-1)
            coefficients = kernel(chord, radius).transpose(0, 2, 1) @ analysis
            weights = n * np.fft.irfft(coefficients, n=n, axis=-1)
            weights = np.take_along_axis(weights, offset[None], axis=-1)
            potential = weights.transpose(1, 0, 2).reshape(n, -1) @ density
            gram[np.ix_(target_columns, columns)] += charge.T @ potential
    return gram


def lifting_sources(h, geometry, field, amplitudes, *, order, longitudes):
    """Evaluate the saved lower potential's weighted FACs and sheets.

    amplitudes maps the full saved current space to requested fields.
    Regular cap and sheet liftings use their saved coordinate map;
    independent closed logarithms follow the regular current block.
    Weight sources by kappa=-R_tx/R_tt, not evaluated gradients.
    Return positions, longitude tangents and integrated source measures
    on curves, with axes (curve,longitude,Cartesian/field).
    """
    base = h["coordinates"].shape[1]
    current_count = h["current_amplitudes"].shape[1]
    regular = h["lifting"] @ amplitudes[:base]
    interface_width = len(regular) // 10
    interface_m = (interface_width - 1) // 2
    cap_size = 4 * interface_width
    logarithmic = h["closed_log_amplitudes"] @ amplitudes[current_count:]
    log_m = int(h["closed_log_longitude_degree"])
    width = 2 * log_m + 1
    if np.any(logarithmic[width:] != 0):
        raise ValueError("The closed log family must not contain cap or sheet sources.")
    nodes, weights = roots_legendre(order)
    s, ws = (nodes + 1) / 2, weights / 2
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    points, tangents, charges = [], [], []
    for region, degree, m, coefficients in (
        ("cap", 3, interface_m, regular[: 2 * cap_size].reshape(2, cap_size, -1)),
        (
            "closed",
            0,
            log_m,
            np.broadcast_to(logarithmic[:width], (2, width, amplitudes.shape[1])),
        ),
    ):
        if region == "closed" and not h.get("closed_log_steady_lifting", False):
            continue
        angle, measure = s * np.pi / 2, ws * np.pi / 2
        if region == "closed":
            angle, measure = np.pi / 2 * s * (2 - s), ws * np.pi * (1 - s)
        a, longitude = np.broadcast_arrays(angle[:, None], v)
        x, flux = endpoint_sources(
            geometry[region]["boundaries"][INNER],
            a,
            longitude,
            radial_degree=degree,
            longitude_degree=m,
            cap_profile="grazing",
            closed_profile="logarithmic" if region == "closed" else "polynomial",
        )
        _, tangent = endpoint_curve(
            geometry[region]["boundaries"][INNER], a.ravel(), longitude.ravel()
        )
        kappa = footprint_transmission_factor(
            field, x.reshape(-1, 3), tangent.reshape(-1, 3)
        ).reshape(-1, 2)
        w = np.broadcast_to(measure[:, None] * 2 * np.pi / longitudes, a.shape).ravel()
        charge = np.einsum("plk,lkf,pl,p->plf", flux, coefficients, kappa, w, optimize=True)
        points.append(
            x.reshape(order, longitudes, 2, 3).transpose(0, 2, 1, 3).reshape(-1, longitudes, 3)
        )
        tangents.append(
            tangent.reshape(order, longitudes, 2, 3)
            .transpose(0, 2, 1, 3)
            .reshape(-1, longitudes, 3)
        )
        charges.append(
            charge.reshape(order, longitudes, 2, -1)
            .transpose(0, 2, 1, 3)
            .reshape(-1, longitudes, amplitudes.shape[1])
        )
    # The true zero-width separating sheets, not a nearby volume rule.
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    x, J = tube_jacobian(geometry["cap"], labels)
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, interface_m)
    kappa = footprint_transmission_factor(field, x.reshape(-1, 3), J[:, 1].reshape(-1, 3)).reshape(
        -1, 2
    )
    charge = np.einsum(
        "vm,lmf,v,vl,l->vlf",
        profile,
        regular[2 * cap_size :].reshape(2, interface_width, -1),
        flux * 2 * np.pi / longitudes,
        kappa,
        [1, -1],
        optimize=True,
    )
    points.append(x.transpose(1, 0, 2))
    tangents.append(J[:, 1].transpose(1, 0, 2))
    charges.append(charge.transpose(1, 0, 2))
    return np.concatenate(points), np.concatenate(tangents), np.concatenate(charges)


def main():
    """Integrate tied-potential energy and harmonic partial sums."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument(
        "--kernel-order",
        type=int,
        required=True,
        help="Quadrature order for the periodic cusp-model Fourier weights.",
    )
    parser.add_argument("--all-currents", action="store_true")
    parser.add_argument(
        "--state-key",
        choices=("reference_state", "steady"),
        default="reference_state",
        help="Saved state for contracted checks; not needed with --all-currents.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Refusing to overwrite potential-energy evidence.")
    report = json.loads(args.reference.with_suffix(".json").read_text())
    for path, digest in (
        (args.reference, report["sha256"]),
        (args.geometry, report["provenance"][report["geometry"]]),
    ):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"Changed physical input: {path}")
    with np.load(args.reference) as data:
        h = dict(data)
    base = h["coordinates"].shape[1]
    count, log_count = h["current_amplitudes"].shape[1], h["closed_log_amplitudes"].shape[1]
    active = np.r_[np.arange(base), count + np.arange(log_count)]
    if args.all_currents:
        amplitudes = np.eye(count + log_count)[:, active]
    else:
        reference = h[args.state_key][-count - log_count :]
        amplitudes = np.zeros((count + log_count, 2))
        amplitudes[:count, 0] = reference[:count]
        amplitudes[count:, 1] = reference[count:]
    started = perf_counter()
    points, tangents, charges = lifting_sources(
        h,
        load_tube_geometry(args.geometry),
        igrf_snapshot(),
        amplitudes,
        order=args.order,
        longitudes=args.longitudes,
    )
    print(
        "Prepared weighted source curves", len(points), "fields", amplitudes.shape[1], flush=True
    )
    gram = source_curve_energy(points, tangents, charges, radius=INNER, order=args.kernel_order)
    points, charges = points.reshape(-1, 3), charges.reshape(-1, charges.shape[-1])
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    moments = np.zeros((len(ell), charges.shape[1]))
    for start in range(0, len(points), 256):
        selected = slice(start, start + 256)
        Y = spherical_arrays(points[selected], basis, include_gradient=False)[2]
        moments += Y.T @ charges[selected]
    # Moments are integrals of Y*rho dS, not source coefficients.
    # Schmidt normalization cancels the remaining (2*l+1) factor.
    multiplier = INNER / (4 * np.pi * ell * (ell + 1))
    partial = moments.T @ (multiplier[:, None] * moments)
    np.savez_compressed(
        args.output,
        gram=gram,
        harmonic_partial_gram=partial,
        source_moments=moments,
        degrees=ell,
        current_amplitudes=amplitudes,
    )
    paths = [
        args.reference,
        args.reference.with_suffix(".json"),
        args.geometry,
        Path(__file__),
        *sorted(Path("scripts/tools").glob("check_igrf_*.py")),
    ]
    provenance = {}
    for path in paths:
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_solve=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_count=len(points),
        current_indices=active.tolist() if args.all_currents else None,
        reciprocity=float(np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)),
        elapsed_seconds=perf_counter() - started,
        sha256=digest,
        provenance=provenance,
    )
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print("Completed potential-source energy", result["elapsed_seconds"], flush=True)


if __name__ == "__main__":
    main()
