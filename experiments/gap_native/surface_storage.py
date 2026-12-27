"""Test a passive surface inductance on paired dipole crossings.

Keep the reference model intact. Use an axial analytic problem
and an independent upper sheet for order-one travelling winds.
The sheet has the prescribed divergence before minimization.
No propagation or external magnetic field is supplied.
"""

from functools import partial

import numpy as np
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss, legint, legvander
from scipy.linalg import block_diag

from experiments.gap_native import lower_reference as L
from experiments.gap_native import magnetic_continuity as M
from experiments.gap_native.igrf_pairing import RI, RM

IMPEDANCE = MU0 * 1e6


def path_loss(z):
    """Integrate (r-R_M) ds / R_M² over a half dipole arc.

    On the omitted arc x = cos(theta) ranges from 0 to z.
    Here r/R_M = (1-x²)/(1-z²). Map x = z t to retain
    the leading z³ explicitly even on the innermost rows.
    """
    nodes, weights = leggauss(24)
    t = (nodes + 1) / 2
    z = np.asarray(z)
    x = z[..., None] * t
    shape = np.sqrt(1 + 3 * x**2) @ ((1 - t**2) * weights / 2)
    return z**3 * shape / (1 - z**2) ** 2


def sheet_coefficients(z, width, *, distributed=False):
    """Return through and net meridional resistances and storage.

    z = |cos(theta_M)|. At zero width recover the reference law.
    The zonal resistance is a/C in both symmetries. Storage acts
    only on the meridional current passing between legs.
    """
    if not 0 <= width <= 1:
        raise ValueError("Use a dimensionless width from zero to one.")
    C = 2 * z / np.sqrt(1 + 3 * z**2)
    if distributed:
        if width == 0:
            raise ValueError("A connected comparison requires positive width.")
        # Match the old half-amplitude height, h/R_M = w²/8.
        half = width / np.sqrt(8 + width**2)
        optical_depth = np.log(2) * path_loss(z) / path_loss(half)
        ratio = np.tanh(optical_depth / 2)
    else:
        ratio = C**2 / (C**2 + width**2 * (1 - C**2))
    return (
        IMPEDANCE * C * ratio,
        IMPEDANCE * C / ratio,
        IMPEDANCE / C,
        MU0 * RM * C**2 * (1 - ratio) / 2,
    )


def axial(apex, transfer, width, *, storage=1.0, omega=2 * np.pi / 180, time=None):
    """Evaluate northern F (A) of the two smooth axial winds.

    Supply apex radii strictly above R_M. The closed solution
    is unchanged. The upper resistance and inductance densities
    change variables from surface area to dq dphi together.
    """
    if np.any(np.asarray(apex) <= RM) or storage < 0:
        raise ValueError("Use cap radii above R_M and nonnegative storage.")
    q = 1 / np.asarray(apex)
    z = np.sqrt(1 - RM * q)
    m = np.sqrt(1 - RI * q)
    drive = 100 * M.MOMENT / RI * (m if transfer else np.ones_like(m))
    low = 0.4 * m / (q * (1 + 3 * m**2))
    gap = MU0 * (m - z) / q**2
    through, net, _, inductance = sheet_coefficients(z, width)
    upper = (through if transfer else net) / (2 * q * z)
    added = storage * inductance / (2 * q * z) if transfer else np.zeros_like(z)
    d = gap + added
    r = low + upper
    if time is None:
        F = drive / (r + 1j * omega * d)
    else:
        F = drive / r * (-np.expm1(-time * r / d))
    return F, drive, r, gap, added


def primitive(z, count):
    """Integrate shifted Legendre polynomials from 0 to z."""
    return legvander(2 * z - 1, count) @ legint(np.eye(count), lbnd=-1) / 2


def circulation(z, size, transfer, stream=None):
    """Return divergence-free currents with finite upper loss."""
    if stream is None:
        # Integral of z p by parts for a shifted Legendre mode.
        p = legvander(2 * z - 1, size - 1)
        base = primitive(z, size)
        integrated = primitive(z, size + 1) @ legint(np.eye(size), lbnd=-1) / 2
        u = z[:, None] * base - integrated
    else:
        u, p = stream
    v = z[:, None] * ((1 - z**2)[:, None] * p - u)
    if transfer:
        u = np.column_stack((np.ones_like(z), u))
        v = np.column_stack((-z, v))
    return u, v


def sheet_profiles(
    z, w, cap, size, transfer, width, *, profile_integral=None, stream=None, coefficients=None
):
    """Solve one reflection symmetry at order one on the north.

    Write R K_theta = f cos(phi), R K_phi = g sin(phi).
    R² j_r = sin(theta) J cos(phi). Conservation requires
    g=(1-z²)(f'+J)-zf. Integrate -J first. Variations have
    f'=z p(z) so g vanishes at the rim. Only the transfer
    symmetry has a free constant. Net flux at z=0 must
    vanish for positive width by finite dissipation.
    """
    if coefficients is None:
        coefficients = sheet_coefficients(z, width)
    through, net, east, inductance = coefficients
    resistance = through if transfer else net
    if profile_integral is None:
        f = primitive(z, cap + 1) * (2 * M.MOMENT / RM * np.sqrt(2 * np.arange(cap + 1) + 1))
    else:
        f = profile_integral * (2 * M.MOMENT / RM)
    if not transfer and not width:
        # Upper divergence includes the sum of both line sources.
        f = np.column_stack((f, -np.ones_like(z)))
    g = -z[:, None] * f
    u, v = circulation(z, size, transfer, stream)
    wf = np.sqrt(w * resistance)[:, None]
    wg = np.sqrt(w * east)[:, None]
    operator = np.vstack((wf * u, wg * v))
    target = -np.vstack((wf * f, wg * g))
    factors = np.linalg.norm(operator, axis=0)
    y, _, rank, _ = np.linalg.lstsq(operator / factors, target, rcond=None)
    if rank != len(factors):
        raise ArithmeticError("The free upper currents are unresolved.")
    y = y / factors[:, None]
    f += u @ y
    g += v @ y
    loss = 2 * np.pi * ((wf * f).T @ (wf * f) + (wg * g).T @ (wg * g))
    energy = 2 * np.pi * f.T @ ((w * inductance)[:, None] * f) if transfer else np.zeros_like(loss)
    return f, g, loss, energy, (y[0] if transfer else None)


def magnetic_shapes(z, n):
    """Evaluate the zonal and meridional magnetic shapes."""
    # P_n^1/sin(theta) and sin(theta) dP_n^1/dz in Schmidt units.
    ell = np.arange(1, n + 1)
    scale = np.sqrt(2 / (ell * (ell + 1)))
    Y = legvander(z, n)
    A = (Y[:, :-1] - z[:, None] * Y[:, 1:]) / (1 - z**2)[:, None] * ell * scale
    B = z[:, None] * A - ell * (ell + 1) * scale * Y[:, 1:]
    return A, B


def upper_sheet(
    top,
    density,
    *,
    load_degree,
    sheet_basis,
    cap,
    closed,
    width,
    cap_rule=None,
    stream=None,
    distributed=False,
):
    """Compute resistance, inductance and magnetic moments directly.

    Use the reference geometry and Alfvén speed. A north
    cosine generates a sine magnetic scalar. For a sine input
    rotate the same result by a quarter turn. Mirror f and g
    with opposite parities and integrate both hemispheres.
    """
    n = sheet_basis.max_degree
    if top["radius"] != RM or not np.allclose(
        np.sum(top["field"] ** 2, axis=0), MU0 * 1e12 * density, atol=0
    ):
        raise ValueError("This comparison uses R_M=1.5 R_E and 1000 km/s.")
    count = top["tau"].size // 8
    if cap_rule is None:
        nodes, w = leggauss(count)
        z, w = (nodes + 1) / 2, w / 2
        integral = None
    else:
        z, w, integral = cap_rule
    A, B = magnetic_shapes(z, n)
    ell = np.arange(1, n + 1)
    width_phase = closed + 2 * (cap + 2)
    D = np.zeros((width_phase, width_phase))
    H = np.zeros_like(D)
    W = np.zeros((width_phase, n))
    profiles = []
    coefficients = sheet_coefficients(z, width, distributed=distributed)
    for transfer in (True, False):
        f, g, loss, added, edge = sheet_profiles(
            z,
            w,
            cap,
            load_degree,
            transfer,
            width,
            profile_integral=integral,
            stream=stream,
            coefficients=coefficients,
        )
        # J is odd under reflection of equal cap alphas.
        half = np.eye(cap + 1) / 2
        basis = np.zeros((len(loss), width_phase))
        basis[: cap + 1, closed : closed + cap + 1] = half
        basis[: cap + 1, closed + cap + 1 : -2] = half if transfer else -half
        if not transfer and not width:
            basis[-1, -2:] = 0.5
        if transfer:
            rim = edge @ basis / RM
        profiles.append((basis, f, g))
        D += basis.T @ loss @ basis
        H += basis.T @ added @ basis
        active = ell % 2 == int(transfer)
        modes = f.T @ (w[:, None] * A[:, active]) + g.T @ (w[:, None] * B[:, active])
        W[:, active] = 2 * np.pi / RM * (basis.T @ modes)
    moments = np.zeros((2 * width_phase, len(sheet_basis.n)))
    cosine, sine = np.split(np.flatnonzero(sheet_basis.m == 1), 2)
    moments[:width_phase, sine] = W
    moments[width_phase:, cosine] = -W
    return dict(
        D=block_diag(D, D),
        storage=block_diag(H, H),
        sheet_moments=moments,
        profiles=profiles,
        coefficients=coefficients,
        stream=stream,
        z=z,
        w=w,
        rim=rim,
    )


def model_at(path, level, width):
    """Reuse the same closed and cap magnetic integrals."""
    n, p, c, size, upper, _, _ = level
    sheet = partial(upper_sheet, cap=p, closed=c, width=width)
    model = L.dipole_magnetic(path, n, p, c, size, upper, upper_load=sheet)
    model["width"] = width
    return model


def matched_storage(model):
    """Let the surface store energy in the full gap-side B_phi.

    Minimize the added energy over a regular interior potential
    mu0*v. In Schmidt units its interior and return energy form
    is diagonal, mu0*4*pi*R per mode. R F is R B_phi / mu0.
    Only the even part under reflection enters the storage.
    """
    basis = model["basis"]
    load = model["load"]
    P = model["P"]
    z, w = load["z"], load["w"]
    ell = np.arange(1, basis.max_degree + 1, 2)
    A = magnetic_shapes(z, basis.max_degree)[0][:, ell - 1]
    weights = 2 * np.pi * w * load["coefficients"][-1]
    metric = MU0 * 4 * np.pi * RM
    hessian = (A.T * weights) @ A
    hessian[np.diag_indices(len(ell))] += metric
    potential = np.zeros_like(P)
    added = np.zeros_like(model["H"])
    base, f, _ = load["profiles"][0]
    nh = base.shape[1]
    cosine, sine = np.split(np.flatnonzero((basis.m == 1) & (basis.n % 2 == 1)), 2)
    for i, modes, sign in ((0, sine, -1), (1, cosine, 1)):
        grad = sign * A
        F = grad @ ((ell / MU0)[:, None] * P[:, modes].T)
        F[:, i * nh : (i + 1) * nh] += f @ base
        v = np.linalg.solve(hessian, -(grad.T * weights) @ F)
        potential[:, modes] = v.T
        F += grad @ v
        added += (F.T * weights) @ F + metric * v.T @ v
    return added, potential


def system_at(model, level, degree, storage):
    """Assemble both sheets at fixed resolution and given wind."""
    items, basis = model["items"], model["basis"]
    nodes = L.dipole_nodes(items, basis, level[-2], 4, wind_degree=degree)
    K, Q = L.currents(nodes, basis, "free", level[-1])
    return circuit_system(model, nodes, K, Q, storage)


def circuit_system(model, nodes, K, Q, storage):
    """Add the storage and apply the finite-loss restriction."""
    nf = len(model["items"])
    H = model["H"].copy()
    potential = np.zeros_like(model["P"])
    if storage == "field":
        extra, potential = matched_storage(model)
        H += extra
    elif storage == "current":
        H[:nf, :nf] += model["load"]["storage"]
    elif storage != "none":
        raise ValueError(storage)
    D = model["load"]["D"]
    if model["width"] > 0:
        # The net line has infinite loss. Keep the unconstrained
        # through line with opposite outward signs in both phases.
        keep = np.ones(nf, bool)
        for i in (nf // 2 - 1, nf - 1):
            K[:, :, i - 1] -= K[:, :, i]
            Q[:, i - 1] -= Q[:, i]
            keep[i] = False
        cols = np.r_[keep, np.ones(K.shape[2] - nf, bool)]
        K, Q = K[:, :, cols], Q[:, cols]
        D = D[np.ix_(keep, keep)]
    return nodes, K, Q, H, D, potential
