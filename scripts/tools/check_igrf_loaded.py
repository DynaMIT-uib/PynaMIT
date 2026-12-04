"""Boundary-loaded IGRF Galerkin experiment, with independent residuals.

Magnetic coordinates describe potential fields at BOTH spheres and
transported currents: closed-line alpha, two independent cap alphas,
and two independent
separating half sheets. A single explicit global net-current constraint
removes the inadmissible monopole current. No boundary normal field is
clamped to a reference. The lower continuation is regular and potential.

This is an experimental finite-space solve, not enabled Simulation API.
Finite SH projection loses exact current alignment. Discrete passivity
alone is NOT acceptance: independently test normal Faraday, ribbon
mapping, interfaces and work on the same trajectory.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import backend_context
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial.legendre import legder, legvander
from scipy.linalg import cholesky, expm, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import (
    factored_current,
    magnetic_field_coefficients,
)
from scripts.tools.check_igrf_currents import (
    INNER,
    OUTER,
    apex_chart,
    apex_leg,
    apex_position,
    apex_sphere_samples,
)
from scripts.tools.check_igrf_evolution import (
    MAGNETIC_SCALE_T,
    REFERENCE_RADIUS_M,
    grazing_quadrature,
    spherical_frame,
)
from scripts.tools.check_igrf_mapping import igrf_coefficients, igrf_snapshot, mapping_check_data

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def source_quadrature(region, radius, order, longitudes):
    """Integrate tube labels, resolving polar and grazing endpoints."""
    v = np.arange(longitudes) * 2 * np.pi / longitudes
    if region == "sheet":
        return np.full_like(v, OUTER), v, np.full_like(v, 2 * np.pi / longitudes)
    nodes, weights = roots_legendre(order)
    if region == "closed":
        t = np.sqrt(OUTER - radius) * (nodes + 1) / 2
        u = radius + t**2
        weight = np.sqrt(OUTER - radius) * t * weights
    else:
        # Quadratic endpoints; neither source nor load is smoothed.
        t = (nodes + 1) / 2
        f = np.sin(np.pi * t / 2) ** 2
        u = OUTER / f
        weight = OUTER * np.pi * np.sin(np.pi * t) / (4 * f**2) * weights
    u, longitude = np.broadcast_arrays(u[:, None], v[None])
    weight = np.broadcast_to(weight[:, None] * 2 * np.pi / longitudes, u.shape)
    return u.ravel(), longitude.ravel(), weight.ravel()


def source_profile(
    region,
    u,
    longitude,
    radial_degree,
    longitude_degree,
    *,
    cap_profile="bounded",
    closed_profile="polynomial",
):
    """Evaluate alpha or sigma in the declared tube coordinates.

    ``grazing`` uses t=sqrt(1-R/u) on a cap and alpha=P(2*t-1)/t.
    At a simple upper tangency Br is proportional to t, so finite
    normal current need not have bounded alpha. The singularity is
    integrable in tube flux: du=2*R*t/(1-t**2)**2 dt. This enlarges
    the current space; it neither smooths a sheet nor fixes a load.
    ``bounded`` retains the earlier experiment for comparisons.

    Closed ``logarithmic`` profiles multiply the polynomial family by
    log((R-u)/(R-a)). This integrable FAC singularity at the separating
    flux surface is shared by both legs of each closed field line.
    It vanishes smoothly at u=a and introduces neither a current sheet
    nor an upper endpoint. Exact u=R is singular; use interior sources,
    not a clipped or softened logarithm.

    cos(angle)^m is a chosen pole-vanishing trial envelope. Apex
    longitude is not generally polar azimuth: this is not a claim
    that arbitrary smooth IGRF fields have this Fourier regularity.
    Source interpolation must not impose that envelope on other fields.
    """
    fourier = np.column_stack(
        [np.ones_like(longitude)]
        + [f(m * longitude) for m in range(1, longitude_degree + 1) for f in (np.cos, np.sin)]
    )
    if region == "sheet":
        return fourier
    coordinate = (
        (2 * u - INNER - OUTER) / (OUTER - INNER) if region == "closed" else 2 * OUTER / u - 1
    )
    if region == "closed":
        if closed_profile == "logarithmic":
            fourier = fourier * np.log((OUTER - u) / (OUTER - INNER))[:, None]
        elif closed_profile != "polynomial":
            raise ValueError("Choose a polynomial or logarithmic closed profile.")
    if region == "cap":
        orders = np.r_[0, np.repeat(np.arange(1, longitude_degree + 1), 2)]
        fourier *= (OUTER / u[:, None]) ** (orders[None] / 2)
        if cap_profile == "grazing":
            t = np.sqrt(1 - OUTER / u)
            coordinate = 2 * t - 1
            fourier /= t[:, None]
        elif cap_profile != "bounded":
            raise ValueError("Choose a bounded or grazing cap profile.")
    return (legvander(coordinate, radial_degree)[..., None] * fourier[:, None]).reshape(len(u), -1)


def current_moments(
    field,
    basis,
    radius,
    *,
    radial_degree,
    longitude_degree,
    order,
    longitudes,
    geometry=None,
    cap_profile="bounded",
):
    """Integrate independent segment/half-sheet sources on traced tubes.

    Closed legs share alpha. Cap and sheet legs do not. Caps use the
    inverse-apex coordinate f=R/u on the WHOLE cap, not a cutoff. Their
    m-th Fourier modes carry the selected envelope f**(m/2). It gives
    a single-valued polar limit, not general physical polar smoothness.
    The continuation of B0 outside the gap only defines labels; no
    exterior current, magnetic energy or dynamics is included.
    The returned signed row is r^2 integral(jr dOmega), not a subtracted
    mean. All quantities here use the dimensionless audit units.
    """
    width = 2 * longitude_degree + 1
    volume_size = (radial_degree + 1) * width
    size = 3 * volume_size + 2 * width
    moments = np.zeros((3, basis.coefficient_count, size))
    balance = np.zeros(size)
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    for region in ("closed", "cap", "sheet"):
        u, longitude, weight = source_quadrature(region, radius, order, longitudes)
        profile = source_profile(
            region, u, longitude, radial_degree, longitude_degree, cap_profile=cap_profile
        )
        position, B, area = (
            geometry[region]
            if geometry is not None and region in geometry
            else apex_sphere_samples(field, u, longitude, radius)
        )
        grid = SphericalGrid(
            theta=np.rad2deg(np.arccos(position[..., 2] / radius)),
            phi=np.rad2deg(np.arctan2(position[..., 1], position[..., 0])),
        )
        spherical_B = np.einsum("icp,pc->ip", spherical_frame(grid), B.reshape(-1, 3)).reshape(
            3, 2, -1
        )
        Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False)).reshape(
            2, -1, basis.coefficient_count
        )
        grad = np.asarray(basis.surface_gradient_array(grid, persist=False)).reshape(
            2, 2, -1, basis.coefficient_count
        )
        for leg in (0, 1):
            start = (
                0
                if region == "closed"
                else (
                    (1 + leg) * volume_size if region == "cap" else 3 * volume_size + leg * width
                )
            )
            destination = slice(start, start + profile.shape[-1])
            weighted = (area[leg] * weight)[:, None] * profile
            current = spherical_B[:, leg, :, None] * weighted[None]
            moments[0, :, destination] += Y[leg].T @ current[0] / norm[:, None]
            for component, vector in enumerate(
                (grad[:, leg], np.stack((-grad[1, leg], grad[0, leg]))), start=1
            ):
                moments[component, :, destination] += (
                    np.einsum("cpk,cpm->km", vector, current[1:], optimize=True)
                    / (norm * n * (n + 1))[:, None]
                )
            balance[destination] += radius**2 * current[0].sum(axis=0)
        if region == "cap" and cap_profile == "grazing":
            # The cap integral contains 1/sqrt((u-R)*(u-r)). Its
            # logarithm grows as r approaches R; a fixed tube rule
            # cannot resolve it. Subtract the endpoint coefficient
            # times k(u)=(R/u)/sqrt((u-R)*(u-r)) and integrate k
            # analytically. This is an exact add/subtract identity,
            # not a changed source or a finite-width current sheet.
            v = np.arange(longitudes) * 2 * np.pi / longitudes
            endpoint_position, endpoint_B, endpoint_area = (
                geometry["sheet"]
                if geometry is not None and "sheet" in geometry
                else apex_sphere_samples(field, np.full_like(v, OUTER), v, radius)
            )
            endpoint_grid = SphericalGrid(
                theta=np.rad2deg(np.arccos(endpoint_position[..., 2] / radius)),
                phi=np.rad2deg(np.arctan2(endpoint_position[..., 1], endpoint_position[..., 0])),
            )
            endpoint_Y = np.asarray(
                basis.scalar_evaluation_array(endpoint_grid, persist=False)
            ).reshape(2, longitudes, -1)
            endpoint_grad = np.asarray(
                basis.surface_gradient_array(endpoint_grid, persist=False)
            ).reshape(2, 2, longitudes, -1)
            endpoint_B = np.einsum(
                "icp,pc->ip", spherical_frame(endpoint_grid), endpoint_B.reshape(-1, 3)
            ).reshape(3, 2, longitudes)
            fourier = source_profile("sheet", np.full_like(v, OUTER), v, 0, longitude_degree)
            endpoint_profile = (
                (-1.0) ** np.arange(radial_degree + 1)[None, :, None] * fourier[:, None]
            ).reshape(longitudes, -1)
            kernel = (OUTER / u) / np.sqrt((u - OUTER) * (u - radius))
            exact = 2 * np.sqrt(OUTER / radius) * np.arcsinh(np.sqrt(radius / (OUTER - radius)))
            correction = exact - weight @ kernel / (2 * np.pi)
            measure = correction * np.sqrt(OUTER * (OUTER - radius)) * 2 * np.pi / longitudes
            for leg in (0, 1):
                start = (1 + leg) * volume_size
                destination = slice(start, start + volume_size)
                current = (
                    endpoint_B[:, leg, :, None]
                    * (measure * endpoint_area[leg, :, None] * endpoint_profile)[None]
                )
                moments[0, :, destination] += endpoint_Y[leg].T @ current[0] / norm[:, None]
                for component, vector in enumerate(
                    (
                        endpoint_grad[:, leg],
                        np.stack((-endpoint_grad[1, leg], endpoint_grad[0, leg])),
                    ),
                    start=1,
                ):
                    moments[component, :, destination] += (
                        np.einsum("cpk,cpm->km", vector, current[1:], optimize=True)
                        / (norm * n * (n + 1))[:, None]
                    )
    return moments, balance


def prepare_currents(field, basis, *, radial_order, geometry=None, **options):
    """Prepare current moments; retain traced geometry for refinement.

    Geometry is independent of harmonic degree and current amplitudes.
    A supplied table must use the same radial and source quadrature.
    Reprojection changes the magnetic representation, not the tubes.
    """
    nodes = np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order)
    t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
    radii = OUTER - t**2
    # Cap and sheet labels do not change between sampling spheres.
    # Trace each once and reuse its dense geometric interpolant.
    if geometry is None:
        geometry = {}
        for region in ("cap", "sheet"):
            u, v, _ = source_quadrature(region, INNER, options["order"], options["longitudes"])
            geometry[region] = apex_sphere_samples(field, u, v, radii)
            print(f"Prepared {region} geometry on all {radial_order} spheres", flush=True)
        closed = []
        for radius in radii:
            u, v, _ = source_quadrature("closed", radius, options["order"], options["longitudes"])
            closed.append(apex_sphere_samples(field, u, v, radius))
            print(f"Prepared closed geometry {len(closed)}/{radial_order}", flush=True)
        geometry["closed"] = tuple(np.stack(a, axis=1) for a in zip(*closed, strict=True))
    values, balances = [], []
    for i, (radius, factor) in enumerate(zip(radii, t, strict=True)):
        moments, balance = current_moments(
            field,
            basis,
            radius,
            geometry={region: tuple(a[:, i] for a in data) for region, data in geometry.items()},
            **options,
        )
        values.append(moments * np.array([1, factor, factor])[:, None, None])
        balances.append(balance)
        print(f"Independent current sources {len(values)}/{radial_order}", flush=True)
    # One physical zero-net-current constraint, not SVD regularization
    # or removal of a current mean from projected values.
    balance = balances[radial_order // 2]
    coordinates = np.linalg.qr(balance[:, None], mode="complete")[0][:, 1:]
    values = np.asarray(values) @ coordinates
    coefficients = np.linalg.solve(
        cheb.chebvander(nodes, radial_order - 1), values.reshape(radial_order, -1)
    ).reshape(values.shape)
    return dict(
        basis=basis,
        source="independent-segments",
        coefficients=coefficients,
        current_coordinates=coordinates,
        current_balance=np.asarray(balances),
        geometry=geometry,
        current_moment_rule="grazing-subtraction"
        if options.get("cap_profile") == "grazing"
        else "direct",
        **options,
    )


def restrict_current_space(currents, metadata, radial_degree, longitude_degree):
    """Restrict alpha/sigma functions without retracing or refitting."""
    P, M = metadata["radial_degree"], metadata["longitude_degree"]
    if not (0 <= radial_degree <= P and 0 <= longitude_degree <= M):
        raise ValueError("A checkpoint can only be restricted to a smaller current space.")
    if (P, M) == (radial_degree, longitude_degree):
        return currents
    width, volume = 2 * M + 1, (P + 1) * (2 * M + 1)
    columns = (
        np.arange(volume)
        .reshape(P + 1, width)[: radial_degree + 1, : 2 * longitude_degree + 1]
        .ravel()
    )
    indices = np.concatenate(
        [columns + k * volume for k in range(3)]
        + [3 * volume + k * width + np.arange(2 * longitude_degree + 1) for k in range(2)]
    )
    balance = currents["current_balance"][:, indices]
    coordinates = np.linalg.qr(balance[len(balance) // 2, None].T, mode="complete")[0][:, 1:]
    transform = currents["current_coordinates"][indices].T @ coordinates
    return dict(
        currents,
        coefficients=currents["coefficients"] @ transform,
        current_coordinates=coordinates,
        current_balance=balance,
    )


def magnetic_modes(currents, normal_degree, radius, *, amplitudes=None):
    """Return (br,bcf,bdf) modes, including both normal magnetic traces.

    Columns are inner/outer potential-field Br, then currents.
    Normal-state values multiply scalar harmonics in B*. Free current
    fields retain their own traces, so these are not the total Br.
    The earlier zero-normal current choice remains a control.
    Optional (state,field) amplitudes are contracted BEFORE Green
    integration. This exact linearity avoids reconstructing hundreds
    of unused columns when checking a handful of solved times.
    """
    radius = np.atleast_1d(radius)
    n = np.asarray(currents["basis"].n)
    normal = np.flatnonzero(n <= normal_degree)
    count = len(normal)
    nc = currents["coefficients"].shape[-1]
    columns = 2 * count + nc if amplitudes is None else amplitudes.shape[1]
    source = (
        currents
        if amplitudes is None
        else dict(currents, coefficients=currents["coefficients"] @ amplitudes[2 * count :])
    )
    modes = np.zeros((len(radius), 3, len(n), columns))
    # Bound Green quadrature memory independently of the state size.
    for j, r in enumerate(radius):
        current_columns = slice(2 * count, None) if amplitudes is None else slice(None)
        modes[j, :, :, current_columns] = magnetic_field_coefficients(source, r)[0]
    degree = n[normal]
    N = degree * (degree + 1)
    A, B = (INNER / OUTER) ** (degree - 1), (INNER / OUTER) ** (degree + 2)
    for boundary in (0, 1):
        regular = (
            (radius[:, None] / OUTER) ** (degree - 1)
            * (-B if boundary == 0 else 1)
            / (N * (1 - A * B))
        )
        irregular = (
            (INNER / radius[:, None]) ** (degree + 2)
            * (1 if boundary == 0 else -A)
            / (N * (1 - A * B))
        )
        br = N * (regular + irregular)
        bcf = (degree + 1) * regular - degree * irregular
        if amplitudes is None:
            modes[:, 0, normal, boundary * count + np.arange(count)] = br
            modes[:, 1, normal, boundary * count + np.arange(count)] = bcf
        else:
            normal_amplitudes = amplitudes[boundary * count : (boundary + 1) * count]
            modes[:, 0, normal] += br[..., None] * normal_amplitudes
            modes[:, 1, normal] += bcf[..., None] * normal_amplitudes
    return modes


def sampled_field(currents, modes, grid):
    """Evaluate one modal array, or one per point, in spherical B*."""
    basis = currents["basis"]
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    grad = np.asarray(basis.surface_gradient_array(grid, persist=False))
    if modes.ndim == 3:
        return np.concatenate(
            ((Y @ modes[0])[None], grad @ modes[1] + np.stack((-grad[1], grad[0])) @ modes[2])
        )
    return np.concatenate(
        (
            np.einsum("pk,pkm->pm", Y, modes[:, 0])[None],
            np.einsum("cpk,pkm->cpm", grad, modes[:, 1])
            + np.einsum("cpk,pkm->cpm", np.stack((-grad[1], grad[0])), modes[:, 2]),
        )
    )


def cartesian_magnetic_modes(currents, normal_degree, positions, *, amplitudes=None):
    """Evaluate all magnetic coordinates at Cartesian gap positions."""
    r = np.linalg.norm(positions, axis=1)
    grid = SphericalGrid(
        theta=np.rad2deg(np.arccos(positions[:, 2] / r)),
        phi=np.rad2deg(np.arctan2(positions[:, 1], positions[:, 0])),
    )
    modes = magnetic_modes(currents, normal_degree, r, amplitudes=amplitudes)
    return MAGNETIC_SCALE_T * np.einsum(
        "icp,ipm->pcm", spherical_frame(grid), sampled_field(currents, modes, grid)
    )


def energy_matrix(currents, normal_degree, *, order):
    """Integrate the full physical magnetic Gram matrix, in joules."""
    n = np.asarray(currents["basis"].n)
    norm = 4 * np.pi / (2 * n + 1)
    nodes, weights = roots_legendre(order)
    t = np.sqrt(OUTER - INNER) * (nodes + 1) / 2
    radius = OUTER - t**2
    measure = np.sqrt(OUTER - INNER) * t * weights * radius**2
    H = None
    for r, weight in zip(radius, measure, strict=True):
        b = magnetic_modes(currents, normal_degree, [r])[0]
        metric = weight * norm[None] * np.array([np.ones_like(n), n * (n + 1), n * (n + 1)])
        contribution = np.einsum("ckm,ckn,ck->mn", b, b, metric, optimize=True)
        H = contribution if H is None else H + contribution
    # The lower potential ball continues the TOTAL inner normal field,
    # including the natural traces of the transported currents.
    inner = magnetic_modes(currents, normal_degree, [INNER])[0, 0]
    H += np.einsum("ki,kj,k->ij", inner, inner, INNER**3 * norm / n, optimize=True)
    return MAGNETIC_SCALE_T**2 * REFERENCE_RADIUS_M**3 / MU0 * H


def boundary_fields(field, currents, normal_degree, grid, *, magnetic=None):
    """Return K, g and full ideal E at each boundary, in SI units.

    Upper drive is an incoming electric characteristic, not a fitted
    rate or a prescribed normal magnetic field. It represents 100 m/s
    azimuthal reference motion. The impedance applies to the response.
    """
    n = np.asarray(currents["basis"].n)
    modes = (
        magnetic_modes(currents, normal_degree, [INNER, OUTER]) if magnetic is None else magnetic
    )
    lower = np.zeros_like(modes[0])
    lower[0] = modes[0, 0]
    lower[1] = modes[0, 0] / n[:, None]
    bI = MAGNETIC_SCALE_T * sampled_field(currents, modes[0] - lower, grid)
    bM = MAGNETIC_SCALE_T * sampled_field(currents, modes[1], grid)
    K = np.stack((-bI[2], bI[1])) / MU0
    G = np.stack((np.zeros_like(bM[0]), bM[2], -bM[1])) / MU0
    frame = spherical_frame(grid)
    backgrounds = [
        np.einsum("icp,pc->ip", frame, MAGNETIC_SCALE_T * field(r * frame[0].T)[0])
        for r in (INNER, OUTER)
    ]
    SigmaP, SigmaH = 5 * (1 + 0.2 * frame[0, 2]), 3 * (1 + 0.1 * frame[0, 0])
    R = np.asarray(
        perpendicular_resistance_tensor(
            SigmaP / (SigmaP**2 + SigmaH**2),
            SigmaH / (SigmaP**2 + SigmaH**2),
            backgrounds[0] / np.linalg.norm(backgrounds[0], axis=0),
        )
    )[:, 1:]
    EI = np.einsum("abp,bpm->apm", R, K)
    normals = np.broadcast_to([[1.0], [0.0], [0.0]], (3, grid.size))
    Z = alfven_impedance_operator(backgrounds[1], 2e-18, normals, boris_speed=1e6)
    EM = np.asarray(Z(G))
    B = backgrounds[1]
    magnitude = np.linalg.norm(B, axis=0)
    speed = magnitude / np.sqrt(MU0 * 2e-18 + magnitude**2 / 1e12)
    EM[0] = (
        -MU0
        * speed[:, None]
        * np.sign(B[0, :, None])
        * np.einsum("cp,cpm->pm", B[1:] / magnitude, G[1:])
    )
    velocity = 100 * np.cross([0, 0, 1], frame[0].T)
    drive = np.einsum("icp,pc->ip", frame, -np.cross(velocity, np.einsum("icp,ip->pc", frame, B)))
    return dict(
        K=K, G=G, resistance=R[1:], impedance=Z, EI=EI, EM=EM, drive=drive, backgrounds=backgrounds
    )


def boundary_batches(grid, size):
    """Batch the unchanged boundary rule to bound working memory."""
    for start in range(0, grid.size, size):
        indices = slice(start, start + size)
        yield SphericalGrid(
            theta=grid.theta[indices],
            phi=grid.phi[indices],
            area_weights=grid.area_weights[indices],
        )


def assemble(field, currents, normal_degree, *, quadrature_degree, batch_size=256):
    """Compile a work solve, subject to independent acceptance tests."""
    background_basis, coefficients = igrf_coefficients()
    grid = grazing_quadrature(
        dict(basis=background_basis, main_coefficients=coefficients),
        quadrature_degree,
        2 * quadrature_degree + 1,
    )
    H = energy_matrix(currents, normal_degree, order=32)
    magnetic = magnetic_modes(currents, normal_degree, [INNER, OUTER])
    # Only one specified drive is needed here. Form the physical work
    # before solving H, rather than materializing maps from every
    # possible electric-field sample to every state coordinate.
    D, f = np.zeros_like(H), np.zeros(H.shape[0])
    for batch in boundary_batches(grid, batch_size):
        traces = boundary_fields(field, currents, normal_degree, batch, magnetic=magnetic)
        areas = [
            (r * REFERENCE_RADIUS_M) ** 2 * np.asarray(batch.area_weights) for r in (INNER, OUTER)
        ]
        D += np.einsum("cpi,cpj,p->ij", traces["K"], traces["EI"][1:], areas[0], optimize=True)
        D += np.einsum("cpi,cpj,p->ij", traces["G"], traces["EM"], areas[1], optimize=True)
        f += np.einsum("cpi,cp,p->i", traces["G"], traces["drive"], areas[1], optimize=True)
    evolution = np.linalg.solve(H, -np.column_stack((D, f)))
    A, forcing = evolution[:, :-1], evolution[:, -1]
    return dict(grid=grid, H=H, A=A, forcing=forcing)


def drive_amplitude(time):
    """Steady before t=0, followed by a smooth twenty-second rise."""
    return 1 + 0.5 * (1 - np.exp(-np.maximum(time, 0) / 20))


def energy_resolution(H):
    """Check that energy numerically distinguishes every coordinate.

    Scale by each coordinate's energy before testing numerical rank.
    A tiny positive eigenvalue can be roundoff in an unresolved Gram
    matrix. The dimension-times-roundoff threshold is a numerical
    solver check, not physical regularization or an accuracy bound.
    A positive finite-cutoff Gram matrix can still severely understate
    energy in some directions. Check representation error separately.
    No entries or modes are changed.
    """
    if np.any(np.diag(H) <= 0):
        raise ArithmeticError("A retained coordinate has nonpositive magnetic energy.")
    scale = np.sqrt(np.diag(H))
    spectrum = np.linalg.eigvalsh(H / scale[:, None] / scale[None, :])
    threshold = len(H) * np.finfo(H.dtype).eps * spectrum[-1]
    return dict(
        scaled_minimum_eigenvalue=float(spectrum[0]),
        scaled_maximum_eigenvalue=float(spectrum[-1]),
        roundoff_rank_threshold=float(threshold),
        unresolved_coordinates=int(np.sum(spectrum <= threshold)),
        numerically_resolved=bool(spectrum[0] > threshold),
    )


def trajectory(assembly, times):
    """Solve the exponential drive in physical energy coordinates.

    H=L L.T and z=L.T x give U=z.T z/2. This invertible change of
    coordinates avoids large artificial generator norms from poorly
    scaled current/potential coefficients. No modes are discarded.
    The audit already assembles dense matrices. Dense scaling/squaring
    avoids the many matrix-vector products of exponential action on
    stiff enriched spaces; it changes neither the ODE nor its modes.
    """
    resolution = energy_resolution(assembly["H"])
    if not resolution["numerically_resolved"]:
        raise ArithmeticError(
            f"Magnetic energy cannot resolve {resolution['unresolved_coordinates']} "
            "retained coordinates. Refine or correct the representation before evolving."
        )
    A, f = assembly["A"], assembly["forcing"]
    initial = np.linalg.solve(A, -f)
    L = cholesky(assembly["H"], lower=True)
    energy_generator = solve_triangular(L, (L.T @ A).T, lower=True).T
    energy_forcing = L.T @ f
    # Two known forcing coordinates are a device for evaluating the
    # affine ODE exactly, not physical magnetospheric state variables.
    augmented = np.zeros((len(initial) + 2, len(initial) + 2))
    augmented[:-2, :-2] = energy_generator
    augmented[:-2, -2], augmented[:-2, -1] = 1.5 * energy_forcing, -0.5 * energy_forcing
    augmented[-1, -1] = -1 / 20
    initial_energy = np.r_[L.T @ initial, 1, 1]
    times = np.asarray(times)
    if np.all(times >= 0) and np.all(times == np.floor(times)):
        # These benchmark times share an exact integer-second lattice.
        # exp(A*n*dt) = exp(A*dt)**n: form one exponential and reuse
        # its binary powers. No mode truncation or time discretization.
        ticks = times.astype(np.int64)
        interval = np.gcd.reduce(ticks)
        energy_state = np.tile(initial_energy, (len(times), 1))
        if interval:
            power, ticks = expm(augmented * interval), ticks // interval
            while np.any(ticks):
                odd = ticks % 2 == 1
                energy_state[odd] = energy_state[odd] @ power.T
                ticks //= 2
                if np.any(ticks):
                    power = power @ power
        energy_state = energy_state[:, :-2]
    else:
        energy_state = np.array([(expm(augmented * time) @ initial_energy)[:-2] for time in times])
    state = solve_triangular(L.T, energy_state.T).T
    rate = state @ A.T + drive_amplitude(np.asarray(times))[:, None] * f
    return state, rate


def normal_faraday_check(field, currents, normal_degree, states, rates, times):
    """Differentiate boundary laws away from assembly nodes."""
    theta = np.deg2rad([26, 44, 69, 86, 111, 142])
    phi = np.deg2rad([19, 83, 151, 204, 277, 331])
    rows = []
    for step in (2e-4, 1e-4):
        offsets = step * np.array([-2, -1, 1, 2])
        grid = SphericalGrid(
            theta=np.rad2deg(
                np.r_[theta, (theta[None] + offsets[:, None]).ravel(), np.tile(theta, 4)]
            ),
            phi=np.rad2deg(np.r_[phi, np.tile(phi, 4), (phi[None] + offsets[:, None]).ravel()]),
        )
        boundary = boundary_fields(field, currents, normal_degree, grid)
        Y = np.asarray(
            currents["basis"].scalar_evaluation_array(
                SphericalGrid(theta=np.rad2deg(theta), phi=np.rad2deg(phi)), persist=False
            )
        )
        normal_modes = magnetic_modes(currents, normal_degree, [INNER, OUTER])[:, 0]
        for index, key, r in ((0, "EI", INNER), (1, "EM", OUTER)):
            E = np.einsum("cpm,tm->cpt", boundary[key], states)
            if index:
                E += boundary["drive"][..., None] * drive_amplitude(times)
            E = E.reshape(3, 9, len(theta), -1)
            derivative_theta = np.einsum(
                "s,spt,sp->pt", [1, -8, 8, -1], E[2, 1:5], np.sin(theta[None] + offsets[:, None])
            ) / (12 * step)
            derivative_phi = np.einsum("s,spt->pt", [1, -8, 8, -1], E[1, 5:9]) / (12 * step)
            curl = (derivative_theta - derivative_phi) / (
                r * REFERENCE_RADIUS_M * np.sin(theta)[:, None]
            )
            rate = MAGNETIC_SCALE_T * Y @ normal_modes[index] @ rates.T
            scale = max(np.linalg.norm(rate), np.linalg.norm(curl))
            rows.append(
                dict(
                    boundary=key,
                    angular_step_rad=step,
                    relative_residual=float(np.linalg.norm(rate + curl) / scale),
                    normal_rate_T_per_s=rate.tolist(),
                    curl_E_T_per_s=curl.tolist(),
                )
            )
    return rows


def ribbon_check(
    field,
    currents,
    normal_degree,
    latitude,
    longitude,
    states,
    rates,
    times,
    *,
    order=48,
    step=1e-4,
):
    """Compare loaded endpoint fields using the full solved rate."""
    data = mapping_check_data(field, latitude, longitude, step=step, order=order)
    x = data["positions"]
    magnetic = cartesian_magnetic_modes(
        currents, normal_degree, x[1:-1], amplitudes=rates.T
    ).transpose(1, 0, 2)
    ends = x[[0, -1]]
    grid = SphericalGrid(
        theta=np.rad2deg(np.arccos(ends[:, 2] / np.linalg.norm(ends, axis=1))),
        phi=np.rad2deg(np.arctan2(ends[:, 1], ends[:, 0])),
    )
    boundary = boundary_fields(field, currents, normal_degree, grid)
    end_key = "EM" if data["endpoint"] == "upper" else "EI"
    electric = np.stack((boundary["EI"][:, 0], boundary[end_key][:, 1]), axis=1)
    electric = np.einsum("icp,ipm->cpm", spherical_frame(grid), electric)
    electric = np.einsum("cpm,tm->cpt", electric, states)
    if data["endpoint"] == "upper":
        drive = np.einsum("icp,ip->cp", spherical_frame(grid), boundary["drive"])
        electric[:, 1] += drive[:, 1, None] * drive_amplitude(times)
    transport, induction = ribbon_electric_field_operators(data["ribbon"])
    mapped = transport(electric[:, :1]) + REFERENCE_RADIUS_M * induction(magnetic)
    residual = np.asarray(mapped)[:, 0] - electric[:, 1]
    return dict(
        latitude_deg=latitude,
        longitude_deg=longitude,
        endpoint=data["endpoint"],
        order=order,
        angular_step_rad=step,
        relative_residual=float(np.linalg.norm(residual) / np.linalg.norm(electric[:, 1])),
        direct_endpoint_E_V_per_m=electric[:, 1].tolist(),
        mapped_endpoint_E_V_per_m=np.asarray(mapped)[:, 0].tolist(),
        residual_V_per_m=residual.tolist(),
    )


def separator_check(
    field,
    currents,
    normal_degree,
    states,
    rates,
    times,
    *,
    order=24,
    step=1e-4,
    offsets=(0.02, 0.01, 0.005, 0.0025),
):
    """Reconstruct loaded E on both sides of the separating sheets.

    At fractional arc s, de_v/ds=-bdot.(X_s cross X_v). Closed lines
    are seeded at the direction=-1 lower footpoint; caps at their
    upper endpoint. Thus agreement is NOT forced by a common seed.
    The other sheet tangent is B0, with zero covector by ideality.
    Report E.X_v/L in V/m, using the same solved state and rate.
    """
    nodes, weights = roots_legendre(order)
    cases = []
    for offset in offsets:
        values = []
        for longitude, fraction in ((0.0, 0.35), (np.pi / 2, 0.65)):
            for direction in (-1, 1):
                sides = []
                for side in (-1, 1):
                    u = OUTER + side * offset
                    if side > 0:
                        leg = apex_leg(field, u, longitude, direction)
                        entry = leg["entry"] / leg["length"]
                        if fraction <= entry:
                            raise ValueError("The interface probe must be inside the gap.")
                        segments = [(direction, entry, fraction, -1)]
                        seed_fraction, seed_radius, key = entry, OUTER, "EM"
                    else:
                        segments = (
                            [(-1, fraction, 1, 1)]
                            if direction == -1
                            else [(-1, 0, 1, 1), (1, 0, fraction, -1)]
                        )
                        seed_fraction, seed_radius, key = 1, INNER, "EI"
                    value = np.zeros(len(times))
                    for segment, (leg_direction, lower, upper, sign) in enumerate(segments):
                        t, measure = (nodes + 1) / 2, weights / 2
                        if side > 0:
                            measure, t = weights * t, t**2
                        samples = np.r_[lower + (upper - lower) * t, seed_fraction]
                        chart = apex_chart(field, u, longitude, leg_direction, samples, step=step)
                        x = chart["positions"]
                        if segment == 0:
                            end = x[-1]
                            grid = SphericalGrid(
                                theta=np.rad2deg(np.arccos(end[2] / seed_radius)),
                                phi=np.rad2deg(np.arctan2(end[1], end[0])),
                            )
                            boundary = boundary_fields(field, currents, normal_degree, grid)
                            E = np.einsum(
                                "icp,ipm,tm->pct", spherical_frame(grid), boundary[key], states
                            )[0]
                            if side > 0:
                                drive = np.einsum(
                                    "icp,ip->pc", spherical_frame(grid), boundary["drive"]
                                )[0]
                                E += drive[:, None] * drive_amplitude(times)
                            value += chart["frame"][-1, :, 1] @ E
                        magnetic = cartesian_magnetic_modes(
                            currents, normal_degree, x[:-1], amplitudes=rates.T
                        )
                        area = np.cross(chart["frame"][:-1, :, 2], chart["frame"][:-1, :, 1])
                        value += (
                            sign
                            * REFERENCE_RADIUS_M
                            * (upper - lower)
                            * np.einsum("p,pc,pct->t", measure, area, magnetic)
                        )
                    sides.append(value)
                values.append(sides)
        values = np.asarray(values)
        difference = values[:, 1] - values[:, 0]
        cases.append(
            dict(
                offset_reference_radii=offset,
                order=order,
                angular_step_rad=step,
                covectors_V_per_m=values.tolist(),
                jump_V_per_m=difference.tolist(),
                relative_jump=float(
                    np.linalg.norm(difference) / np.linalg.norm(values.mean(axis=1))
                ),
            )
        )
    return cases


def ampere_loop_check(field, currents, normal_degree, metadata, states, rates, *, order=16):
    """Compare B circulation with physical FAC through finite patches.

    Patches use actual tube labels on r=1.16, including patches crossing
    the separating sheet. A crossing includes the exact sigma*F line
    integral, not a finite-width sheet. For a delta current these weak
    tests, not pointwise partial-sum curls, are convergence observables.
    Both sides use the same trajectory; neither uses a projected j.
    """
    nodes, weights = roots_legendre(order)
    V = legvander(nodes, order - 1)
    derivative = legvander(nodes, order - 2) @ legder(np.eye(order), axis=0)
    P, M = metadata["radial_degree"], metadata["longitude_degree"]
    width = (P + 1) * (2 * M + 1)
    count = int((np.asarray(currents["basis"].n) <= normal_degree).sum())
    amplitudes = np.concatenate((states, rates))
    raw = amplitudes[:, 2 * count :] @ currents["current_coordinates"].T

    def flux(u, v):
        # At Br=0 the theta_u term drops out of B.(X_u cross X_v).
        positions = apex_position(field, u, v)
        step = 2e-5
        Xv = (apex_position(field, u, v + step) - apex_position(field, u, v - step)) / (2 * step)
        return np.einsum("pc,pc->p", field(positions)[0], np.cross(positions / u[:, None], Xv))

    cases = []
    for center in (0.0, np.pi / 2):
        v0, v1 = center - 0.12, center + 0.12
        for u0, u1 in ((1.18, 1.35), (1.65, 2.3), (1.4, 1.6)):
            cuts = [u0, OUTER, u1] if u0 < OUTER < u1 else [u0, u1]
            edges, reference = [], np.zeros((2, len(amplitudes)))
            for left, right in zip(cuts[:-1], cuts[1:], strict=True):
                if left >= OUTER and metadata.get("cap_profile", "bounded") == "grazing":
                    # Integrate the integrable FAC without truncating
                    # alpha at the separating surface.
                    s0, s1 = np.sqrt(np.array([left, right]) - OUTER)
                    s = (s0 + s1) / 2 + (s1 - s0) * nodes / 2
                    u, du = OUTER + s**2, (s1 - s0) * s * weights
                else:
                    u = (left + right) / 2 + (right - left) * nodes / 2
                    du = (right - left) * weights / 2
                edges += [(u, np.full_like(u, v0), 1), (u, np.full_like(u, v1), -1)]
                us, vs = np.meshgrid(u, (v0 + v1) / 2 + (v1 - v0) * nodes / 2, indexing="ij")
                measure = (v1 - v0) / 2 * np.outer(du, weights).ravel()
                F = flux(us.ravel(), vs.ravel())
                region = "closed" if right <= OUTER else "cap"
                profile = source_profile(
                    region,
                    us.ravel(),
                    vs.ravel(),
                    P,
                    M,
                    cap_profile=metadata.get("cap_profile", "bounded"),
                )
                for leg in (0, 1):
                    start = 0 if region == "closed" else (1 + leg) * width
                    reference[leg] += (measure * F) @ profile @ raw[:, start : start + width].T
            v = (v0 + v1) / 2 + (v1 - v0) * nodes / 2
            edges += [(np.full_like(v, u1), v, 1), (np.full_like(v, u0), v, -1)]
            if u0 < OUTER < u1:
                F = flux(np.full_like(v, OUTER), v)
                profile = source_profile("sheet", np.full_like(v, OUTER), v, P, M)
                for leg in (0, 1):
                    start = 3 * width + leg * (2 * M + 1)
                    reference[leg] += (
                        (weights * (v1 - v0) / 2 * F)
                        @ profile
                        @ raw[:, start : start + 2 * M + 1].T
                    )
            labels = np.array([(u, v) for u, v, _ in edges])
            x, _, _ = apex_sphere_samples(field, labels[:, 0].ravel(), labels[:, 1].ravel(), 1.16)
            grid = SphericalGrid(
                theta=np.rad2deg(np.arccos(x[..., 2] / 1.16)),
                phi=np.rad2deg(np.arctan2(x[..., 1], x[..., 0])),
            )
            B = MAGNETIC_SCALE_T * np.einsum(
                "icp,ipm,tm->pct",
                spherical_frame(grid),
                sampled_field(currents, magnetic_modes(currents, normal_degree, 1.16)[0], grid),
                amplitudes,
            )
            B = B.reshape(2, len(edges), order, 3, len(amplitudes))
            x = x.reshape(2, len(edges), order, 3)
            circulation = np.zeros_like(reference)
            for leg in (0, 1):
                for edge, (_, _, sign) in enumerate(edges):
                    tangent = derivative @ np.linalg.solve(V, x[leg, edge])
                    circulation[leg] += sign * np.einsum(
                        "p,pc,pct->t", weights, tangent, B[leg, edge]
                    )
            reference *= MAGNETIC_SCALE_T
            case = dict(
                apex_radius_range=[u0, u1],
                apex_longitude_range=[v0, v1],
                order=order,
                circulation_T_L=circulation.tolist(),
                current_flux_T_L=reference.tolist(),
            )
            for name, columns in (
                ("state", slice(None, len(states))),
                ("rate", slice(len(states), None)),
            ):
                error = float(np.linalg.norm(circulation[:, columns] - reference[:, columns]))
                scale = float(np.linalg.norm(reference[:, columns]))
                case[name + "_absolute_residual_T_L"] = error
                # A zero physical current has an absolute residual, not
                # a meaningful relative one. Do not add a scale floor.
                case[name + "_relative_residual"] = error / scale if scale else None
            cases.append(case)
    return cases


def volume_check(field, currents, normal_degree, metadata, states, rates):
    """Differentiate the solved field, checking Ampere and div B.

    Tube labels specify alpha independently of magnetic synthesis.
    Probe both the state and its solved rate, away from the sheet.
    Pointwise curls of a projected delta sheet need not converge;
    use ampere_loop_check for finite physical current observables.
    """
    u, v = np.array([1.25, 1.38, 2.0, 3.0]), np.array([0.1, 1.2, 2.4, 4.8])
    position, background, _ = apex_sphere_samples(field, u, v, 1.16)
    points = position.reshape(-1, 3)
    amplitudes = np.concatenate((states, rates))
    count = int((np.asarray(currents["basis"].n) <= normal_degree).sum())
    raw = amplitudes[:, 2 * count :] @ currents["current_coordinates"].T
    P, M = metadata["radial_degree"], metadata["longitude_degree"]
    width = (P + 1) * (2 * M + 1)
    alpha = np.zeros((2, len(u), len(amplitudes)))
    for leg in (0, 1):
        for region, mask, start in (
            ("closed", u < OUTER, 0),
            ("cap", u > OUTER, (1 + leg) * width),
        ):
            profile = source_profile(
                region, u[mask], v[mask], P, M, cap_profile=metadata.get("cap_profile", "bounded")
            )
            alpha[leg, mask] = profile @ raw[:, start : start + width].T
    reference = MAGNETIC_SCALE_T * (background[..., None] * alpha[:, :, None]).reshape(
        -1, 3, len(amplitudes)
    )
    grid = SphericalGrid(
        theta=np.rad2deg(np.arccos(points[:, 2] / 1.16)),
        phi=np.rad2deg(np.arctan2(points[:, 1], points[:, 0])),
    )
    moments = factored_current(currents, np.array([1.16]))[0]
    moments = (
        moments
        * np.array([1, 1 / np.sqrt(OUTER - 1.16), 1 / np.sqrt(OUTER - 1.16)])[:, None, None]
    )
    projected = MAGNETIC_SCALE_T * np.einsum(
        "icp,ipm,tm->pct",
        spherical_frame(grid),
        sampled_field(currents, moments, grid),
        amplitudes[:, 2 * count :],
    )
    checks = []
    for step in (2e-4, 1e-4):
        derivatives = []
        for offset in step * np.eye(3):
            mm, m, p, pp = (
                cartesian_magnetic_modes(
                    currents, normal_degree, points + k * offset, amplitudes=amplitudes.T
                )
                for k in (-2, -1, 1, 2)
            )
            derivatives.append((mm - 8 * m + 8 * p - pp) / (12 * step))
        dx, dy, dz = derivatives
        curl = np.stack((dy[:, 2] - dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1] - dy[:, 0]), axis=1)
        div = dx[:, 0] + dy[:, 1] + dz[:, 2]
        for name, columns in (
            ("state", slice(0, len(states))),
            ("rate", slice(len(states), None)),
        ):
            scale = np.linalg.norm(reference[..., columns])
            checks.append(
                dict(
                    quantity=name,
                    step_reference_radii=step,
                    relative_ampere_residual=float(
                        np.linalg.norm(curl[..., columns] - reference[..., columns]) / scale
                    ),
                    relative_divergence=float(np.linalg.norm(div[..., columns]) / scale),
                    relative_curl_vs_projected_current=float(
                        np.linalg.norm(curl[..., columns] - projected[..., columns]) / scale
                    ),
                    relative_current_projection_error=float(
                        np.linalg.norm(projected[..., columns] - reference[..., columns]) / scale
                    ),
                    curl_B_T_per_m=(curl[..., columns] / REFERENCE_RADIUS_M).tolist(),
                    mu0_alpha_B0_T_per_m=(reference[..., columns] / REFERENCE_RADIUS_M).tolist(),
                )
            )
    return dict(positions_reference_radii=points.tolist(), checks=checks)


def independent_work_check(
    field, currents, normal_degree, assembly, states, rates, times, *, quadrature_degree
):
    """Reintegrate energy and boundary work on this trajectory."""
    H = energy_matrix(currents, normal_degree, order=48)
    background_basis, coefficients = igrf_coefficients()
    grid = grazing_quadrature(
        dict(basis=background_basis, main_coefficients=coefficients),
        quadrature_degree,
        2 * quadrature_degree + 1,
    )
    nodes, weights = roots_legendre(32)
    time = times[-1] * (nodes + 1) / 2
    quadrature_states, _ = trajectory(assembly, time)
    samples = np.concatenate((states, quadrature_states))
    amplitudes = drive_amplitude(np.r_[times, time])
    magnetic = magnetic_modes(currents, normal_degree, [INNER, OUTER], amplitudes=samples.T)
    power = np.zeros(len(samples))
    # An independent integration by parts tests the normal-Faraday
    # equations, not merely the work identity used for assembly.
    basis = currents["basis"]
    n = np.asarray(basis.n)
    keep = n <= normal_degree
    norm = 4 * np.pi / (2 * n + 1)
    curls = np.zeros((2, len(states), len(n)))
    for batch in boundary_batches(grid, 256):
        # Integrate power from the actual fields at every requested
        # time, independently of the assembled quadratic work matrix.
        traces = boundary_fields(field, currents, normal_degree, batch, magnetic=magnetic)
        traces["EM"] += traces["drive"][..., None] * amplitudes
        gradient = np.asarray(basis.surface_gradient_array(batch, persist=False))
        rotated = np.stack((-gradient[1], gradient[0]))
        for index, current, electric, radius in ((0, "K", "EI", INNER), (1, "G", "EM", OUTER)):
            E = traces[electric][1:] if index == 0 else traces[electric]
            power -= (radius * REFERENCE_RADIUS_M) ** 2 * np.einsum(
                "cpt,cpt,p->t", traces[current], E, batch.area_weights, optimize=True
            )
            curls[index] -= np.einsum(
                "cpk,cpt,p->tk",
                rotated,
                traces[electric][1:, :, : len(states)],
                batch.area_weights,
                optimize=True,
            ) / (radius * REFERENCE_RADIUS_M)
    normal_moments = []
    normal_modes = magnetic_modes(currents, normal_degree, [INNER, OUTER])[:, 0]
    for index, key in enumerate(("EI", "EM")):
        curl_moments = curls[index]
        rate_moments = MAGNETIC_SCALE_T * norm * (rates @ normal_modes[index].T)
        normal_moments.append(
            dict(
                boundary=key,
                magnetic_degree=int(n.max()),
                independent_potential_degree=normal_degree,
                normal_rate_moments=rate_moments.tolist(),
                curl_moments=curl_moments.tolist(),
                relative_residual=float(
                    np.linalg.norm(rate_moments + curl_moments) / np.linalg.norm(rate_moments)
                ),
                # Moments are integrals against unnormalised SH.
                # Divide by sqrt(norm) to measure the physical L2
                # residual; checking retained test modes alone
                # cannot detect unresolved boundary Faraday terms.
                l2_relative_residual=float(
                    np.linalg.norm((rate_moments + curl_moments) / np.sqrt(norm))
                    / np.linalg.norm(rate_moments / np.sqrt(norm))
                ),
                retained_l2_relative_residual=float(
                    np.linalg.norm((rate_moments + curl_moments)[:, keep] / np.sqrt(norm[keep]))
                    / np.linalg.norm(rate_moments[:, keep] / np.sqrt(norm[keep]))
                ),
            )
        )
    Udot = np.einsum("ti,ij,tj->t", states, H, rates)
    integrated_power = times[-1] / 2 * (weights @ power[len(states) :])
    power = power[: len(states)]
    energy_change = (states[-1] @ H @ states[-1] - states[0] @ H @ states[0]) / 2
    return dict(
        normal_faraday_moments=normal_moments,
        radial_energy_relative_change=float(np.linalg.norm(H - assembly["H"]) / np.linalg.norm(H)),
        energy_rate_W=Udot.tolist(),
        independent_boundary_power_W=power.tolist(),
        relative_power_residual=float(np.linalg.norm(Udot - power) / np.linalg.norm(Udot)),
        energy_change_J=float(energy_change),
        integrated_boundary_power_J=float(integrated_power),
        relative_integrated_energy_residual=float(
            abs(energy_change - integrated_power) / abs(energy_change)
        ),
    )


def main():
    """Prepare a loaded experiment without inferring acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--reproject", action="store_true", help="Recompute moments from saved geometry."
    )
    parser.add_argument("--degree", type=int, default=16)
    parser.add_argument("--normal-degree", type=int, default=4)
    parser.add_argument("--radial-order", type=int, default=20)
    parser.add_argument("--radial-degree", type=int)
    parser.add_argument("--longitude-degree", type=int)
    parser.add_argument("--source-order", type=int, default=12)
    parser.add_argument("--longitudes", type=int, default=32)
    parser.add_argument("--cap-profile", choices=("bounded", "grazing"))
    parser.add_argument("--current-field", choices=("zero-normal", "free"), default="zero-normal")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing report.")
    if not 1 <= args.normal_degree <= args.degree:
        parser.error("Normal degree must be between one and the magnetic degree.")
    paths = [
        Path(__file__),
        Path("scripts/tools/check_igrf_current_reconstruction.py"),
        Path("scripts/tools/check_igrf_currents.py"),
        Path("scripts/tools/check_igrf_mapping.py"),
        Path("scripts/tools/check_igrf_evolution.py"),
    ]
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with backend_context("numpy"):
        field = igrf_snapshot()
        basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
        if args.checkpoint:
            with np.load(args.checkpoint, allow_pickle=False) as saved:
                metadata = json.loads(str(saved["metadata"]))
                if args.cap_profile is not None and args.cap_profile != metadata.get(
                    "cap_profile", "bounded"
                ):
                    parser.error("A checkpoint retains its cap profile; regenerate to change it.")
                P = metadata["radial_degree"] if args.radial_degree is None else args.radial_degree
                M = (
                    metadata["longitude_degree"]
                    if args.longitude_degree is None
                    else args.longitude_degree
                )
                if P < 0 or M < 0:
                    parser.error("Current degrees must be nonnegative.")
                reproject = (
                    args.reproject
                    or args.degree > metadata["degree"]
                    or P > metadata["radial_degree"]
                    or M > metadata["longitude_degree"]
                )
                if reproject and "geometry_closed_position" not in saved:
                    parser.error(
                        "Higher magnetic or current degree requires saved source geometry."
                    )
                if metadata.get("cap_coordinate") != "inverse-apex-full-cap":
                    parser.error("This audit requires a full-cap source checkpoint.")
                if reproject:
                    geometry = {
                        region: tuple(
                            saved[f"geometry_{region}_{quantity}"]
                            for quantity in ("position", "field", "area")
                        )
                        for region in ("closed", "cap", "sheet")
                    }
                    currents = prepare_currents(
                        field,
                        basis,
                        radial_order=metadata["radial_order"],
                        geometry=geometry,
                        radial_degree=P,
                        longitude_degree=M,
                        order=metadata["source_order"],
                        longitudes=metadata["longitudes"],
                        cap_profile=metadata.get("cap_profile", "bounded"),
                    )
                    prepared_space = dict(metadata, radial_degree=P, longitude_degree=M)
                else:
                    currents = dict(
                        basis=basis,
                        source="independent-segments",
                        coefficients=saved["coefficients"][
                            :,
                            :,
                            np.asarray(SHBasis(metadata["degree"], metadata["degree"]).n)
                            <= args.degree,
                        ],
                        current_coordinates=saved["current_coordinates"],
                        current_balance=saved["current_balance"],
                    )
                    prepared_space = metadata
        else:
            args.cap_profile = "bounded" if args.cap_profile is None else args.cap_profile
            args.radial_degree = 1 if args.radial_degree is None else args.radial_degree
            args.longitude_degree = 1 if args.longitude_degree is None else args.longitude_degree
            currents = prepare_currents(
                field,
                basis,
                radial_order=args.radial_order,
                radial_degree=args.radial_degree,
                longitude_degree=args.longitude_degree,
                order=args.source_order,
                longitudes=args.longitudes,
                cap_profile=args.cap_profile,
            )
            args.checkpoint = args.output.with_suffix(".npz")
            metadata = dict(
                degree=args.degree,
                radial_degree=args.radial_degree,
                longitude_degree=args.longitude_degree,
                cap_coordinate="inverse-apex-full-cap",
                cap_profile=args.cap_profile,
                radial_order=args.radial_order,
                source_order=args.source_order,
                longitudes=args.longitudes,
                command=sys.argv,
                source_sha256=source_hashes,
                current_moment_rule=currents["current_moment_rule"],
            )
            prepared_space = metadata
            with args.checkpoint.open("xb") as stream:
                np.savez_compressed(
                    stream,
                    coefficients=currents["coefficients"],
                    current_coordinates=currents["current_coordinates"],
                    current_balance=currents["current_balance"],
                    metadata=json.dumps(metadata),
                    **{
                        f"geometry_{region}_{quantity}": value
                        for region, values in currents["geometry"].items()
                        for quantity, value in zip(
                            ("position", "field", "area"), values, strict=True
                        )
                    },
                )
        P = metadata["radial_degree"] if args.radial_degree is None else args.radial_degree
        M = (
            metadata["longitude_degree"]
            if args.longitude_degree is None
            else args.longitude_degree
        )
        currents = restrict_current_space(currents, prepared_space, P, M)
        currents["current_field"] = args.current_field
        active_space = dict(metadata, radial_degree=P, longitude_degree=M)
        assembly = assemble(field, currents, args.normal_degree, quadrature_degree=2 * args.degree)
        times = np.array([0, 1, 5, 20, 60])
        states, rates = trajectory(assembly, times)
        report = dict(
            full_model_accepted=False,
            command=sys.argv,
            source_checkpoint=str(args.checkpoint),
            source_checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            source_parameters=metadata,
            current_space=dict(radial_degree=P, longitude_degree=M),
            magnetic_degree=args.degree,
            normal_degree=args.normal_degree,
            current_field=args.current_field,
            current_moment_rule=currents.get(
                "current_moment_rule", metadata.get("current_moment_rule", "direct")
            ),
            times_s=times.tolist(),
            states=states.tolist(),
            rates_per_s=rates.tolist(),
            energy_J=(np.einsum("ti,ij,tj->t", states, assembly["H"], states) / 2).tolist(),
            H=assembly["H"].tolist(),
            A=assembly["A"].tolist(),
            forcing=assembly["forcing"].tolist(),
            equilibrium_relative_residual=float(
                np.linalg.norm(rates[0]) / np.linalg.norm(assembly["forcing"])
            ),
            max_real_eigenvalue_per_s=float(np.linalg.eigvals(assembly["A"]).real.max()),
            current_balance_defect=float(
                np.linalg.norm(currents["current_balance"] @ currents["current_coordinates"])
                / np.linalg.norm(currents["current_balance"])
            ),
        )
        report["normal_faraday"] = normal_faraday_check(
            field, currents, args.normal_degree, states, rates, times
        )
        report["ribbons"] = []
        probes = [(60, 90), (20, 0), (-20, 90), (-60, 210)]
        for offset in (-0.01, 0.01):
            positions, _, _ = apex_sphere_samples(field, [OUTER + offset], [0.0], INNER)
            for point in positions[:, 0]:
                probes.append(
                    (
                        90 - np.rad2deg(np.arccos(point[2] / INNER)),
                        np.rad2deg(np.arctan2(point[1], point[0])),
                    )
                )
        for latitude, longitude in probes:
            check = ribbon_check(
                field, currents, args.normal_degree, latitude, longitude, states, rates, times
            )
            report["ribbons"].append(check)
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in check.items()
                        if k
                        not in (
                            "direct_endpoint_E_V_per_m",
                            "mapped_endpoint_E_V_per_m",
                            "residual_V_per_m",
                        )
                    }
                ),
                flush=True,
            )
        report["energy_check"] = independent_work_check(
            field,
            currents,
            args.normal_degree,
            assembly,
            states,
            rates,
            times,
            quadrature_degree=2 * args.degree + 8,
        )
        report["interfaces"] = separator_check(
            field, currents, args.normal_degree, states, rates, times
        )
        report["volume"] = volume_check(
            field, currents, args.normal_degree, active_space, states, rates
        )
        report["ampere_loops"] = ampere_loop_check(
            field, currents, args.normal_degree, active_space, states, rates
        )
        report["source_sha256"] = source_hashes
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k
                    not in (
                        "states",
                        "rates_per_s",
                        "H",
                        "A",
                        "forcing",
                        "ribbons",
                        "normal_faraday",
                        "interfaces",
                        "volume",
                        "energy_check",
                        "ampere_loops",
                    )
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
