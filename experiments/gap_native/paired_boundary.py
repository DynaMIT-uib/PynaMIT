"""Paired currents on the two crossings of a traced magnetic tube.

Use y = tau² and apex longitude lambda in radians. On each leg
alpha = -branch*y increases southward. F and G are sheet fluxes
in (alpha, lambda), divided by R_M, both in A/m. Their duals
are voltage derivatives divided by R_M. The crossing Jacobian
is included in fluxes, never in voltage derivatives.

This is a native experiment. The unequal tilts, losses and areas
of the two legs are retained. No exterior field is evolved.
"""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import sheet_work
from experiments.gap_native.apex_shells import cap_map, odd_tail
from experiments.gap_native.igrf_pairing import RM
from experiments.gap_native.surface_storage import IMPEDANCE
from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles
from pynamit.simulation.electrodynamics.gap_inductance import cumulative_matrix


def paired_grid(top, columns):
    """Return Gauss rows in t, with physical crossing cosine z(t)."""
    branch = top["branch"]
    index = np.stack([np.flatnonzero(branch == sign) for sign in (-1, 1)])
    for leg in index:
        leg[:] = leg[np.lexsort((top["longitude"][leg], top["tau"][leg]))]
    z, w = leggauss(index.shape[1] // columns)
    t = (z + 1) / 2
    tau, _ = cap_map(t, top.get("rim_slope", 1))
    phi = np.arange(columns) * (2 * np.pi / columns)
    if not (
        index.size == branch.size
        and np.allclose(top["tau"][index], np.repeat(tau, columns), atol=1e-14, rtol=0)
        and np.allclose(top["longitude"][index], np.tile(phi, len(z)), atol=1e-14, rtol=0)
    ):
        raise ValueError("Use the same Gauss rows and periodic longitudes on both legs.")
    return index, t, w / 2, phi


def geometry(top, index, width, apex_offset=0.0, *, match_tilt=True):
    """Pull the Alfvén resistance back to paired flux coordinates.

    The unit sphere tangents U and T point along signed south
    latitude (-branch*tau) and longitude. J is area per d tau
    d lambda. Eliminate the longitude voltage by completing a
    square. Only the remaining resistance and the odd part of
    the tilt are modified. The magnetic direction is U/|U|.
    """
    if not 0 <= width <= 1 or top["radius"] != RM:
        raise ValueError("Use R_M and a width between zero and one.")
    z = top["tau"][index]
    sign = top["branch"][index]
    s = np.sqrt(1 - z**2)
    chart = np.linalg.inv(top["gradient_map"].transpose(2, 1, 0)[index])
    U = chart[..., 0] / s[..., None]
    T = chart[..., 1] * s[..., None]
    J = np.linalg.det(chart)
    B = top["field"].T[index]
    unit = B / np.linalg.norm(B, axis=-1, keepdims=True)
    C = abs(unit[..., 0])
    if np.any(J <= 0) or np.any(C == 0):
        raise ValueError("Require oriented transverse crossings on open rows.")
    t = unit[..., 1:]
    projected = T - t * np.sum(t * T, axis=-1, keepdims=True)
    norm = np.sum(T * projected, axis=-1)
    east = IMPEDANCE * 2 * z * norm / (J * C)
    slope = -sign * np.sum(U * projected, axis=-1) / (2 * z * norm)
    r = IMPEDANCE**2 / east
    height = (RM + apex_offset) * z**2 / s**2
    rho = 4 * height / (4 * height + RM * width**2)
    mean = slope.mean(axis=0)
    shear = mean + rho * (slope - mean) if match_tilt else slope
    L = 2 * MU0 * (RM + apex_offset) * z**2 * (1 - rho) / (1 + 3 * z**2)
    axis = U / np.linalg.norm(U, axis=-1, keepdims=True)
    return dict(
        tau=z,
        sign=sign,
        U=U,
        T=T,
        J=J,
        axis=axis,
        unit=unit,
        east=east,
        r=r,
        slope=slope,
        shear=shear,
        rho=rho,
        L=L,
    )


def resistance(chart, F, G):
    """Return voltage components dual to both sheet fluxes.

    The through mode has equal F on both legs. The difference
    supplies net current. Keep the coupling from unequal leg
    resistances. The determinant in this pair stays r_S r_N.
    """
    r = chart["r"][..., None]
    rho = chart["rho"][..., None]
    tilt = (-chart["sign"] * chart["shear"])[..., None]
    through = F.mean(axis=0)
    net = F - through
    mean = r.mean(axis=0)
    E_lam = chart["east"][..., None] * (G + tilt * F)
    E_alpha = mean * (rho * through + net / rho) + (r - mean) * F + tilt * E_lam
    return E_alpha, E_lam


def sheet(chart, F, G):
    """Map both fluxes to physical south and east currents (A/m)."""
    return (
        chart["U"][..., None] * F[:, :, None]
        + (2 * chart["tau"])[..., None, None] * chart["T"][..., None] * G[:, :, None]
    ) / chart["J"][..., None, None]


def meridional_return(top, grid, amplitudes, jump):
    """Carry the source to the rim along its own meridian.

    Let S = R J j_r dz/dt and D be the two integrals of S
    plus the required line jump. For W = (1 - z²)² choose

        F_sigma = sigma (integral_t^1 S_sigma dt - W D / 2)
        G_sigma = (1 - z²) primitive_lambda(D).

    Only an imbalance D drives the particular eastward
    current. The through current of a localized pair need not
    be cancelled by a global azimuthal stream. All free
    circulations, including the common rim value, remain.
    """
    index, t, weights, phi = grid
    columns = len(phi)
    z, _ = cap_map(t, top["rim_slope"])
    modes = np.arange(columns // 2 + 1)
    odd = modes % 2 == 1
    tail = weights - cumulative_matrix(len(t)) / 2
    primitive = odd_tail(t)
    F = np.empty((*index.shape, amplitudes.shape[1]))
    G = np.empty_like(F)
    omitted = np.zeros(2)
    for start in range(0, amplitudes.shape[1], 36):
        take = slice(start, start + 36)
        delta = np.fft.rfft(jump[:, take], axis=0)
        for i, leg in enumerate(index):
            area = (top["area"][leg] / RM * (columns / (2 * np.pi))).reshape(-1, columns, 1)
            source = (top["jr"][:, leg].T @ amplitudes[:, take]).reshape(len(t), columns, -1)
            density = np.fft.rfft(source * area / weights[:, None, None], axis=1)
            omitted += [np.linalg.norm(density[:, -1]) ** 2, np.linalg.norm(density) ** 2]
            density[:, -1] = 0
            south = np.empty_like(density)
            for use, mat, w in ((~odd, tail, weights), (odd, primitive[1:], primitive[0])):
                v = density[:, use].reshape(len(t), -1)
                delta[use] += (w @ v).reshape(delta[use].shape)
                south[:, use] = (mat @ v).reshape(south[:, use].shape)
            F[i, :, take] = (2 * i - 1) * np.fft.irfft(south, axis=1).reshape(len(leg), -1)
        delta[0] = 0
        flow = np.fft.irfft(delta, axis=0)
        delta[1:] /= 1j * modes[1:, None]
        east = np.fft.irfft(delta, axis=0)
        profile = (1 - z**2)[:, None, None]
        G[:, :, take] = (profile * east).reshape(index.shape[1], -1)
        for i in range(2):
            F[i, :, take] -= (i - 0.5) * (profile**2 * flow).reshape(index.shape[1], -1)
    return F, G, np.sqrt(omitted[0] / max(omitted[1], 1e-60))


def particular(top, grid, amplitudes):
    """Close the radial sources one longitude order at a time.

    Write S = R J j_r and sigma = branch. Conservation gives
    -sigma F' + 2 tau d_lambda G = S. Integrate the mean from
    each pole. For m > 0 choose F with the required line jump
    and slope at zero, then recover G by a periodic primitive.
    The factor s^m keeps both physical components regular at
    the pole for smooth sources.
    """
    index, tau, weights, phi = grid
    columns = len(phi)
    if columns % 2 or not np.allclose(top["sheet_longitude"], np.tile(phi, 2)):
        raise ValueError("Use even periodic columns including the two lines.")
    line = top["sheet_current"] @ top["sheet_weight"]
    total = top["jr"] @ top["area"] + line
    if np.linalg.norm(total @ amplitudes) > 1e-11 * np.linalg.norm(total):
        raise ValueError("Balance the two caps and lines before integrating.")
    jump = (top["sheet_current"].T @ amplitudes).reshape(2, columns, -1).sum(axis=0) / RM
    if "rim_slope" in top:
        return meridional_return(top, grid, amplitudes, jump)
    wave = np.fft.rfft(jump, axis=0)
    integral = cumulative_matrix(len(tau)) / 2
    tail = weights - integral
    z = tau[:, None, None]
    m = np.arange(1, columns // 2)[None, :, None]
    # Remove the odd polar factor before interpolation. A
    # dipole source then has a polynomial primitive. Higher
    # powers would amplify small unresolved polar harmonics.
    polar = (1 - z**2) ** ((m % 2) / 2)
    profile = (1 - z**2) ** (m / 2)
    F = np.empty((*index.shape, amplitudes.shape[1]))
    G = np.empty_like(F)
    omitted = np.zeros(2)
    for i, leg in enumerate(index):
        sign = 2 * i - 1
        area = (top["area"][leg] / RM * (columns / (2 * np.pi))).reshape(-1, columns, 1)
        measure = area / weights[:, None, None]
        for start in range(0, amplitudes.shape[1], 64):
            take = slice(start, start + 64)
            source = (top["jr"][:, leg].T @ amplitudes[:, take]).reshape(len(tau), columns, -1)
            density = np.fft.rfft(source * measure, axis=1)
            driver = density[:, 1:-1] / polar
            base = wave[1:-1, take] / 2 + (integral @ driver.reshape(len(z), -1)).reshape(
                driver.shape
            )
            south = np.zeros_like(density)
            east = np.zeros_like(density)
            south[:, 0] = sign * (tail @ density[:, 0])
            south[:, 1:-1] = -sign * profile * base
            east[:, 1:-1] = (
                (1 - profile / polar) * density[:, 1:-1] + m * z * profile * base / (1 - z**2)
            ) / (2j * z * m)
            omitted += [np.linalg.norm(density[:, -1]) ** 2, np.linalg.norm(density) ** 2]
            for target, component in ((F, south), (G, east)):
                target[i, :, take] = np.fft.irfft(component, axis=1).reshape(len(leg), -1)
    return F, G, np.sqrt(omitted[0] / max(omitted[1], 1e-60))


def stream_profiles(z, sign, m, degree):
    """Return a stream and its east flux before the grade change."""
    s = np.sqrt(1 - z**2)
    f, df = _load_profiles(m, degree, z, sign)
    value = s**m * f
    slope = sign * (s**m * df / z - m * s ** (m - 2) * f) / 2
    return value, slope


def streams(z, sign, longitude, order, degree):
    """Return continuous streams and their fluxes F, G.

    Curl-free tests are unnecessary. Vary all divergence-free
    currents, including the free current across the rim.
    """
    values, south, east = [], [], []
    for m in range(order + 1):
        value, slope = stream_profiles(z, sign, m, degree)
        angle = m * longitude
        for phase, derivative in (
            (np.cos(angle), -m * np.sin(angle)),
            (np.sin(angle), m * np.cos(angle)),
        )[: 1 + int(m > 0)]:
            values.append(value * phase)
            south.append(value * derivative)
            east.append(slope * phase)
    return tuple(np.vstack(rows).T for rows in (values, south, east))


def blocks(top, grid, basis, order, degree, width, apex_offset, *, match_tilt=True):
    """Evaluate paired stream and magnetic tests in small batches."""
    index, t, weights, phi = grid
    z, jac = cap_map(t, top.get("rim_slope", 1))
    points = index.T.ravel()
    sphere = SphericalGrid(theta=top["theta"][points], phi=top["phi"][points])
    for sl, tests in sheet_work.sheet_blocks(basis, sphere, batch=96, scalar=True):
        use = slice(sl.start // 2, min(sl.stop, len(points)) // 2)
        idx = index[:, use]
        chart = geometry(top, idx, width, apex_offset, match_tilt=match_tilt)
        q = np.arange(use.start, use.stop)
        rows = q // len(phi)
        w = (weights * jac)[rows] * (2 * np.pi / len(phi))
        if order is None:
            # Both particular fluxes already minimize the work.
            empty = np.empty((2, len(w), 0))
            modes = tests.reshape(3, len(w), 2, -1).transpose(2, 1, 0, 3)
            yield use, chart, w, empty, empty, empty, modes
            continue
        profiles = streams(
            np.tile(t[rows], 2),
            chart["sign"].ravel(),
            top["longitude"][idx].ravel(),
            order,
            degree,
        )
        psi, F, G = (array.reshape(2, len(w), -1) for array in profiles)
        G *= (t / (z * jac))[rows, None]
        modes = tests.reshape(3, len(w), 2, -1).transpose(2, 1, 0, 3)
        yield use, chart, w, psi, F, G, modes


def sheet_forms(
    top, grid, source, return_flow, basis, order, degree, width, apex_offset, *, match_tilt
):
    """Integrate the resistance, moment, storage and Faraday tests."""
    nf = source.shape[-1]
    ns = 0 if order is None else (2 * order + 1) * (2 * degree - 1) - 1
    nh = len(basis.n)
    size = nf + ns
    loss = np.zeros((size, size))
    storage = np.zeros((size + nh, size + nh))
    # Reuse one product buffer across all rows. Large repeated
    # temporaries can otherwise accumulate in the host allocator.
    product = np.empty_like(storage)
    moment = np.zeros((size, nh))
    flux = np.zeros((ns, nh))
    for use, chart, w, psi, Fs, Gs, modes in blocks(
        top, grid, basis, order, degree, width, apex_offset, match_tilt=match_tilt
    ):
        F = np.concatenate((source[:, use], Fs), axis=-1)
        G = np.concatenate((return_flow[:, use], Gs), axis=-1)
        Ea, El = resistance(chart, F, G)
        work = (2 * RM**2 * w * chart["tau"])[..., None]
        for current, voltage in ((F, Ea), (G, El)):
            np.matmul(
                current.reshape(-1, size).T,
                (work * voltage).reshape(-1, size),
                out=product[:size, :size],
            )
            loss += product[:size, :size]
        K = sheet(chart, F, G)
        area = w * chart["J"]
        Y, rotated = modes[:, :, 2], modes[:, :, :2]
        moment += K.reshape(-1, size).T @ (area[..., None, None] * rotated).reshape(-1, nh)
        if ns:
            flux += psi.reshape(-1, ns).T @ (area[..., None] * Y).reshape(-1, nh)
        if width:
            # D Y = -axis . (-n x grad_Omega Y) / R.
            f = np.concatenate((K, -rotated / RM), axis=-1)
            through = np.einsum("ijk,ijkp->ijp", chart["axis"], f).mean(axis=0)
            weight = RM**2 * (area * chart["L"]).sum(axis=0)
            np.matmul(through.T * weight, through, out=product)
            storage += product
    return (loss + loss.T) / 2, moment, storage, flux


def upper_work(
    top,
    grid,
    amplitudes,
    basis,
    order,
    degree,
    width,
    apex_offset=0,
    *,
    match_tilt=True,
    measure_streams=False,
):
    """Minimize the sheet loss, then project the magnetic work.

    Use the actual area Jacobian for work. Store the three
    blocks of the f energy together. The last columns act on
    beta/mu0. The stream solve also gives the Faraday response
    to a change in the return potential.
    """
    source, return_flow, omitted = particular(top, grid, amplitudes)
    nf = amplitudes.shape[1]
    nh = len(basis.n)
    loss, moment, storage, flux = sheet_forms(
        top,
        grid,
        source,
        return_flow,
        basis,
        order,
        degree,
        width,
        apex_offset,
        match_tilt=match_tilt,
    )
    size = len(loss)
    del source, return_flow
    scale = np.sqrt(loss.diagonal()[nf:])
    factor = cho_factor(loss[nf:, nf:] / scale / scale[:, None])
    circulation = -cho_solve(factor, loss[nf:, :nf] / scale[:, None]) / scale[:, None]
    faraday = -cho_solve(factor, flux / scale[:, None]) / scale[:, None]
    load = loss[:nf, :nf] + loss[:nf, nf:] @ circulation
    lift = np.zeros((size + nh, nf + nh))
    lift[:nf, :nf] = np.eye(nf)
    lift[nf:size, :nf] = circulation
    lift[size:, nf:] = np.eye(nh)
    extra = {}
    if measure_streams:
        # The circulating current of least loss at fixed
        # rotational moments has resistance (M^T L^-1 M)^-1.
        # Check the moments against scalar integration by parts.
        modes = moment[nf:]
        expected = flux * (basis.n * (basis.n + 1))
        response = cho_solve(factor, modes / scale[:, None]) / scale[:, None]
        extra["admittance"] = modes.T @ response
        extra["moment_error"] = np.linalg.norm(modes - expected) / np.linalg.norm(expected)
    return dict(
        **extra,
        resistance=(load + load.T) / 2,
        moment=moment[:nf] + circulation.T @ moment[nf:],
        storage=lift.T @ storage @ lift,
        circulation=circulation,
        faraday=faraday,
        omitted=omitted,
    )


def magnetic_storage(gram, P, ell, *, include_incident=False):
    """Return the minimized storage and regular potential v.

    Rows of P are free FACs, then lower magnetic currents.
    Append one test for each incident radial harmonic when
    requested. Its regular surface potential is -R e_n/n.
    Solve for the responses to all tests together.
    """
    nf = len(P) - len(ell)
    rows = len(P) + len(ell) if include_incident else len(P)
    fixed = np.eye(rows, len(P))
    fixed[: len(P), nf:] = P * (ell / MU0)
    if include_incident:
        k = np.arange(len(ell))
        fixed[len(P) + k, nf + k] = -RM / (MU0 * ell)
    metric = 4 * np.pi * MU0 * RM
    hessian = gram[nf:, nf:].copy()
    hessian[np.diag_indices(len(ell))] += metric
    v = -cho_solve(cho_factor(hessian), gram[nf:] @ fixed.T).T
    fixed[:, nf:] += v
    added = fixed @ gram @ fixed.T + metric * (v @ v.T)
    return added, v
