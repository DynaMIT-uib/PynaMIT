"""Synthetic boundary diagnostics on traced IGRF footprints."""

import numpy as np

from experiments.gap_native import operators as O
from pynamit.simulation.electrodynamics.gap_alfven import (
    gap_reference_load_forcing,
    gap_upper_potential_forcing,
)
from pynamit.simulation.electrodynamics.gap_evolution import gap_linkage_evolution
from pynamit.simulation.electrodynamics.gap_inductance import _shell_vectors


def flux_transfer(currents, upper, load, Q):
    """Transfer load moments from the IGRF footprints by magnetic flux.

    On matching label quadratures the first and last parts on R_I
    are the two caps. Compare their individual current measures and
    the work of the transferred load with the direct R_M evaluation.
    Include both sheets in their own line measure, unchanged.
    """
    half = upper["area"].size // 2
    cap = np.r_[0:half, -half:0]
    flux = currents["jr"][:, cap] * currents["area"][cap]
    direct = upper["jr"] * upper["area"]
    moments = load["cap_values"] @ flux.T
    moments += load["sheet_values"] @ (upper["sheet_current"] * upper["sheet_weight"]).T
    n = flux.shape[0]
    J = load["J"][:, :n]
    reduced = Q[:n]
    transferred = Q.T @ gap_reference_load_forcing(load, moments @ reduced)
    D = Q.T @ load["D"] @ Q
    active = np.diag(D) > 0.0
    scale = np.sqrt(np.diag(D)[active])
    error = (transferred - D)[np.ix_(active, active)]
    return {
        "cap measures relative": float(np.linalg.norm(flux - direct) / np.linalg.norm(direct)),
        "load moments relative": float(np.linalg.norm(moments - J) / np.linalg.norm(J)),
        "work Jacobi-scaled": float(np.max(np.abs(error) / np.outer(scale, scale))),
    }


def background(upper, width):
    """Test rule 4 on a 1 kV label potential with nonzero rim slope.

    x = signed tau. Remove only x cos(phi), tapered to zero with
    zero derivative at the edges of a fixed synthetic resolution band.
    Compute the field mismatch for a tangential electric field, and
    the singular integral for decreasing reporting thresholds.
    """
    x = upper["branch"] * upper["tau"]
    phi, area = upper["longitude"], upper["area"]
    b = upper["field"] / np.linalg.norm(upper["field"], axis=0)
    c = np.abs(b[0])
    rho = np.sqrt(1 - x**2)
    taper = np.maximum(1.0 - (x / width) ** 2, 0.0)
    delta = x * taper**2
    slope = taper**2 - 4 * (x / width) ** 2 * taper
    cutoffs = (0.1, 0.03, 0.01, 0.003, 0.001, 0.0)
    result = {
        "band half width in tau": width,
        "peak change V": float(1e3 * np.max(np.abs(delta * np.cos(phi)))),
        "abs c thresholds": cutoffs,
    }
    for name, remove in (("input", 0), ("compatible", 1)):
        profile = (1 + x) * rho - remove * delta
        derivative = rho - x * (1 + x) / rho - remove * slope
        labels = [-rho * derivative * np.cos(phi), -profile * np.sin(phi) / rho]
        E = -1e3 / upper["radius"] * np.einsum("abp,bp->ap", upper["gradient_map"], labels)
        projection = np.sum(E * b[1:], axis=0)
        mismatch = np.sqrt((projection**2 @ area) / (np.sum(E**2, axis=0) @ area))
        weight = projection**2 * area / c
        result[name] = {
            "field mismatch": float(mismatch),
            "grazing integral V^2": [float(weight[c > t].sum()) for t in cutoffs],
        }
    return result


def rapid_ramp(system, D):
    """Compare an unresolved ramp with interval and point sampling.

    Manufacture a uniform magnetic increment dB and a single electric
    field E = -f'(t) dB x (r - r0)/2, r0 = R_M zhat. Thus curl E =
    -f'(t) dB, and Phi = -f'(t) (dB x r0).r/2 accompanies the magnetic
    channel. This is a Faraday-consistent exterior, without imposing
    ideality relative to IGRF. Both coarse runs have the same e(t).
    """
    upper, basis, Q = system["upper"], system["basis"], system["Q"]
    H, F = system["H"], system["F"]
    radius = upper["radius"]
    de = O.external_field(system, 1e-8, degree=1, travelling=False)
    caps = _shell_vectors(upper["grid"])
    sheets = _shell_vectors(upper["sheet_grid"])
    Y = np.asarray(basis.scalar_evaluation_operator(upper["grid"], persist=False).to_array())
    delta = np.linalg.lstsq(caps, Y @ de, rcond=None)[0]
    center = radius * np.array([0.0, 0.0, 1.0])
    potential = -0.5 * radius * np.cross(delta, center)
    impulse = Q.T @ gap_upper_potential_forcing(
        upper, caps @ potential, sheets @ potential, equivalent_count=system["count"]
    )
    # A 0.2 s ramp between snapshots at 0 and 4 s. The corners
    # have both one-sided values for the rectangular potential.
    histories = {
        "resolved": ([0, 1.9, 1.9, 2.1, 2.1, 4], [0, 0, 0, 1, 1, 1], [0, 0, 5, 5, 0, 0]),
        "averaged": ([0, 4], [0, 1], [0.25, 0.25]),
        "sampled": ([0, 4], [0, 1], [0, 0]),
    }
    state = {}
    for name, (knots, magnetic, electric) in histories.items():
        result = gap_linkage_evolution(
            H,
            F,
            D,
            knots,
            np.outer(de, magnetic),
            np.outer(impulse, electric),
            [4.0],
            initial_amplitudes=np.zeros(H.shape[0]),
        )
        state[name] = result["amplitudes"][:, 0]
    reference = state.pop("resolved")
    norm = reference @ H @ reference
    report = {}
    for name, y in state.items():
        error = y - reference
        report[name] = float(np.sqrt((error @ H @ error) / norm))
    # curl of the affine E field, from its Cartesian derivatives.
    derivative = -0.5 * np.cross(delta, np.eye(3))
    curl = np.array(
        [
            derivative[1, 2] - derivative[2, 1],
            derivative[2, 0] - derivative[0, 2],
            derivative[0, 1] - derivative[1, 0],
        ]
    )
    report["relative Faraday residual"] = float(
        np.linalg.norm(Y @ de + caps @ curl) / np.linalg.norm(Y @ de)
    )
    return report


def grazing_observer(system, orders=(1, 2, 3)):
    """Measure the electric trace along B0 on the two grazing curves.

    The compatible switch potential has zero gradient there. For a
    pure magnetic jump the imposed potential impulse is zero. Thus
    the observable in both cases is Bhat dot (rhat x grad_Omega P),
    with the total poloidal scalar P. Normalize by 1 kV / R_M or
    the global RMS of the incident vector potential, respectively.
    """
    from experiments.gap_native.traced_verification import _drive, _restricted_basis

    field, basis = system["field"], system["basis"]
    upper, magnetic = system["upper"], system["inductance"]
    grid, radius = upper["sheet_grid"], upper["radius"]
    field_at_rim = np.asarray(field.evaluate(grid, radius))
    direction = field_at_rim / np.linalg.norm(field_at_rim, axis=0)
    rotated = np.asarray(basis.rhat_cross_gradient_operator(grid, persist=False).to_array())
    trace = np.einsum("cp,cpk->pk", direction[1:], rotated)
    step = gap_upper_potential_forcing(
        upper,
        _drive(upper["branch"] * upper["tau"], upper["longitude"]),
        np.zeros_like(upper["sheet_longitude"]),
        equivalent_count=system["count"],
    )
    de = O.external_field(dict(system, order=1), 1e-8, travelling=False)
    forcing = np.column_stack((-magnetic["F"] @ de, step))
    degree = np.asarray(basis.n)
    incident = radius * de / (degree * (degree + 1))
    rms = np.sqrt(np.sum(magnetic["norms"] * degree * (degree + 1) * incident**2) / (4 * np.pi))
    result = {
        "max radial fraction": float(np.max(np.abs(direction[0]))),
        "max model east component": float(np.max(np.abs(direction[2]))),
    }
    for order in orders:
        space = _restricted_basis(
            field, system["items"], system["inner_radius"], radius, system["count"], upper, order
        )
        dy = space @ np.linalg.solve(space.T @ magnetic["H"] @ space, space.T @ forcing)
        scalar = magnetic["P_outer"].T @ dy
        scalar[:, 0] += incident
        relative = (trace @ scalar) / [rms, 1e3 / radius]
        result[str(order)] = {
            "max jump": float(np.max(np.abs(relative[:, 0]))),
            "max switch": float(np.max(np.abs(relative[:, 1]))),
        }
    return result


def joint_exterior(field, radius, basis, displacement=1e3):
    """Manufacture an ideal exterior and separate its incoming data.

    Near R_M prescribe the electric impulse E = f g rhat x B0, with
    f = displacement (r/R_M)^3 in metres and g the model-frame x
    component of rhat. For an internal potential background of degree
    j, B0 scales as r^(-j-2). At R_M the perturbation -curl E has

    * radial field -f (g j Br + grad_Omega g . B_t) / R_M,
    * tangential field f (2-j) g B_t / R_M.

    Project both components, keeping only the external poloidal
    part and the potential impulse of this same E as forcing.
    Return the internal radial coefficients separately to diagnose
    the replacement by the gap's own sources.
    """
    from kompe import SHBasis, SphericalGrid

    # The product with g raises the highest IGRF degree by one.
    if basis.max_degree < 14 or basis.max_order < 14:
        raise ValueError("The exterior test needs all orders through degree 14.")
    background, data = SHBasis(13, 13), SHBasis(14, 14)
    x, w = np.polynomial.legendre.leggauss(18)
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(np.arccos(x)), 36), phi=np.tile(10.0 * np.arange(36), 18)
    )
    weight = np.repeat(w * (2.0 * np.pi / 36), 36)
    g = _shell_vectors(grid)[:, 0]
    phi = np.deg2rad(np.asarray(grid.phi))
    grad_g = np.stack((np.repeat(x, 36) * np.cos(phi), -np.sin(phi)))
    Br, south, east = np.asarray(field.evaluate(grid, radius))
    tangent = np.stack((south, east))
    Y0 = np.asarray(background.scalar_evaluation_operator(grid, persist=False).to_array())
    grad0 = np.asarray(background.surface_gradient_operator(grid, persist=False).to_array())
    beta = (Y0.T @ (weight * Br)) / ((Y0**2).T @ weight)
    j = background.n
    weighted_br = Y0 @ (j * beta)
    weighted_tangent = grad0 @ ((j - 2) * beta / (j + 1))
    radial = -displacement / radius * (g * weighted_br + np.sum(grad_g * tangent, axis=0))
    horizontal = displacement / radius * g * weighted_tangent
    impulse = displacement * g * np.stack((-east, south))

    Y = np.asarray(data.scalar_evaluation_operator(grid, persist=False).to_array())
    grad = np.asarray(data.surface_gradient_operator(grid, persist=False).to_array())
    rotated = np.stack((-grad[1], grad[0]))
    n, norm = data.n, (Y**2).T @ weight
    N = norm * n * (n + 1)
    br = Y.T @ (radial * weight) / norm
    # B_t,pol = -grad_Omega p. The Gauss potential e gives -n e
    # in the gap solver's external radial-field convention.
    p = -np.einsum("cpk,cp,p->k", grad, horizontal, weight) / N
    gauss = ((n + 1) * p - br) / (2 * n + 1)
    external = np.zeros(basis.n.size)
    external[basis.n <= 14] = -n * gauss
    potential = np.zeros_like(external)
    potential[basis.n <= 14] = -radius * np.einsum("cpk,cp,p->k", grad, impulse, weight) / N
    curl = -np.einsum("cpk,cp,p->k", rotated, impulse, weight) / (radius * norm)
    diagnostics = {
        "displacement m": float(displacement),
        "relative Faraday residual": float(
            np.linalg.norm(radial + Y @ curl) / np.linalg.norm(radial)
        ),
        "mean radial field T": float(radial @ weight / (4 * np.pi)),
        "internal RMS T": float(np.sqrt(norm @ (br + n * gauss) ** 2 / (4 * np.pi))),
        "external RMS T": float(np.sqrt(norm @ (n * gauss) ** 2 / (4 * np.pi))),
        "potential RMS V s": float(np.sqrt(norm @ potential[basis.n <= 14] ** 2 / (4 * np.pi))),
    }
    internal = np.zeros_like(external)
    internal[basis.n <= 14] = br + n * gauss
    return external, potential, internal, diagnostics
