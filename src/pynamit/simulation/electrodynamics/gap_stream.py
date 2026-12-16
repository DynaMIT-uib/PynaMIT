"""Ionospheric return currents across the last closed field line.

Let K = K_closure - rhat x grad_Omega f, with f in A/m. A continuous
stream f preserves the outward current crossing a footprint. Separate
slopes on its two sides allow the tangential current required by Hall
coupling. Only the retained rotational moments have magnetic linkage.
All arrays here belong to the CPU footprint and linkage solve.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import solve, svd
from scipy.special import eval_jacobi

from pynamit.simulation.electrodynamics.gap_inductance import (
    _label_gradient,
    _rotated_harmonic_blocks,
    _shell_vectors,
    _unit_gauss,
)


def stream_profiles(x, edge, degree, region):
    """Give f and df/dx on one branch, x the sine of label latitude.

    Region -1, 0 or 1 denotes the south cap, belt or north cap.
    The first columns are the two edge values. The rest integrate
    Legendre slopes on the belt in x and on the caps in tau², where
    tau is the upper crossing cosine. The belt mean slope is already
    fixed by the two values.
    """
    f = np.zeros((x.size, 3 * degree + 1))
    slope = np.zeros_like(f)
    if region == 0:
        t = x / edge
        f[:, 0], f[:, 1] = (1 - t) / 2, (1 + t) / 2
        slope[:, :2] = np.array([-1.0, 1.0]) / (2 * edge)
        belt = slice(2, degree + 1)
        modes = np.eye(degree)[:, 1:]
        f[:, belt] = legendre.legvander(t, degree) @ legendre.legint(modes, lbnd=-1)
        slope[:, belt] = legendre.legvander(t, degree - 1)[:, 1:] / edge
    else:
        side = int(region > 0)
        f[:, side] = 1
        start = 1 + (side + 1) * degree
        cap = slice(start, start + degree)
        tau = np.sqrt((x**2 - edge**2) / (1 - edge**2))
        # Integrate P_j(t) d(tau²) = P_j(t) (1+t) dt/2.
        t = 2 * tau - 1
        modes = np.eye(degree + 1, degree)
        j = np.arange(degree)
        density = modes / 2
        density[j + 1, j] = (j + 1) / (4 * j + 2)
        density[j[1:] - 1, j[1:]] = j[1:] / (4 * j[1:] + 2)
        f[:, cap] = legendre.legvander(t, degree + 1) @ legendre.legint(density, lbnd=-1)
        slope[:, cap] = (2 * x[:, None] / (1 - edge**2)) * legendre.legvander(t, degree - 1)
    return f, slope


def footprint_jacobian(grid, rule, edge):
    """Map unit label south/east vectors to geographic south/east."""
    position = _shell_vectors(grid)
    shape = (3, len(rule["x"]), -1)
    north, longitude = _label_gradient(position.T.reshape(shape), rule)
    # The first cap rows approach the edge as tau². A global
    # derivative in tau followed by division by tau amplifies
    # errors from the pole. Differentiate the smooth map locally
    # in x here. No sheet current enters this calculation.
    x = rule["x"]
    if np.min(abs(x)) >= edge:
        distance = (abs(x) - edge) / (1 - edge)
        window = distance < 0.16
        if np.count_nonzero(window) < 8:
            raise ValueError("Resolve the traced cap with at least eight rows near the footprint.")
        near = distance < 0.04
        z = 2 * distance / 0.16 - 1
        fit = legendre.legvander(z[window], 7)
        slope = legendre.legder(np.eye(8))
        evaluate = legendre.legvander(z[near], 6) @ slope
        weights = np.linalg.lstsq(fit.T, evaluate.T, rcond=None)[0].T
        scale = 2 * np.sign(x[near]) * np.sqrt(1 - x[near] ** 2) / (0.16 * (1 - edge))
        north[:, near] = (scale[:, None] * weights) @ position.T.reshape(shape)[:, window]
    along = longitude / np.sqrt(1 - rule["x"] ** 2)[:, None]
    phi = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    south = np.cross(east, position)
    axes = np.stack((south, east))
    directions = np.stack((-north, along)).reshape(2, 3, -1)
    return np.einsum("ipc,jcp->ijp", axes, directions)


def footprint_current_map(part, rule, edge):
    """Map horizontal current from labels to model south and east."""
    if part["dipole"]:
        c, s = rule["azimuth"].reshape(2, -1)
        return np.array([[c, s], [-s, c]])

    J = footprint_jacobian(part["grid"], rule, edge)
    det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
    if not np.all(det > 0):
        raise ValueError("The traced footprint chart lost orientation.")
    return J / det


@lru_cache(maxsize=8)
def _odd_cap_primitive(count):
    """Integrate odd longitude modes from crossing cosine t to 1.

    At a pole the modes contain sqrt(1-t). Expand the smooth
    remainder in shifted Jacobi polynomials P_k^(1/2,0). For k>0
    the integral of each weighted mode from t to the pole is
    t (1-t)^(3/2) P_(k-1)^(3/2,1)(2t-1) / k. Row zero gives
    the full integral. The rest start at the Gauss nodes.
    """
    t = _unit_gauss(count)[0][:, None]
    k = np.arange(count)
    values = np.sqrt(1 - t) * eval_jacobi(k, 0.5, 0, 2 * t - 1)
    start = np.vstack((0.0, t))
    primitive = np.empty((count + 1, count))
    primitive[:, :1] = 2 / 3
    primitive[:, 1:] = start * eval_jacobi(k[1:] - 1, 1.5, 1, 2 * start - 1) / k[1:]
    primitive *= (1 - start) ** 1.5
    return solve(values.T, primitive.T).T


def _cap_correction(density, rule, south):
    """Return the change to the cap primitive and meridian total.

    Half a turn in longitude reverses the odd harmonics. For odd
    grid sizes use the equivalent Fourier projection. The southern
    cap is traversed from the pole, the northern cap towards it.
    """
    columns = density.shape[-1]
    if columns % 2:
        spectrum = np.fft.rfft(density)
        spectrum[..., ::2] = 0
        odd = np.fft.irfft(spectrum, n=columns)
    else:
        odd = 0.5 * (density - np.roll(density, columns // 2, axis=-1))
    tail = _odd_cap_primitive(len(rule["x"]))
    if south:
        partial = tail[1:, ::-1][::-1]
        whole = tail[0, ::-1]
    else:
        partial = tail[0] - tail[1:]
        whole = tail[0]
    return (partial - rule["cumulative"]) @ odd, (whole - rule["weights"]) @ odd


def closure_currents(labels, lines, radius, edge):
    """Close ordinary and line currents in the reference sphere.

    Integrate d_x(s K_south) = radius j_r + d_phi(K_east/s),
    with s = sqrt(1-x²). Each line adds Lambda/radius exactly.
    A smooth return across the belt balances the total of each
    meridian. Its periodic primitive exists for zero net current.
    The free stream determines the physical return distribution.
    """
    total = np.zeros_like(lines[0]["current"])
    integrals = []
    for i, part in enumerate(labels):
        if i in (1, 3):
            total += lines[i // 2]["current"] / radius
        rule = part["rule"]
        density = radius * part["jr"] * rule["dx"][:, None]
        integrals.append(total[:, None] + rule["cumulative"] @ density)
        total += rule["weights"] @ density
        if i in (0, 3):
            partial, whole = _cap_correction(density, rule, i == 0)
            integrals[-1] += partial
            total += whole
            del partial
    columns = total.shape[-1]
    m = np.fft.rfftfreq(columns, 1 / columns)
    wave = np.fft.rfft(total)
    wave[:, 0] = 0
    if columns % 2 == 0:
        wave[:, -1] = 0
    wave[:, 1:] /= 1j * m[1:]
    primitive = np.fft.irfft(wave, n=columns)
    for part, F in zip(labels, integrals, strict=True):
        x = part["rule"]["x"]
        s = np.sqrt(1 - x**2)
        t = np.clip((1 + x / edge) / 2, 0, 1)
        h, dh = t**2 * (3 - 2 * t), 3 * t * (1 - t) / edge
        south = (F - h[:, None] * total[:, None]) / s[:, None]
        east = -(s * dh)[:, None] * primitive[:, None]
        yield np.stack((south, east)).reshape(2, len(total), -1)


def stream_currents(maps, labels, lines, radius, edge, degree, order, currents):
    """Fill the closure and stream currents on the four regions.

    Use sin(theta)^a f(x) times each longitude phase, with a = 1
    for odd m and 2 for nonzero even m. At m=0 fix the constant
    gauge by dropping the southern edge value.
    """
    start = 0
    closure = closure_currents(labels, lines, radius, edge)
    for J, label, region, K in zip(maps, labels, (-1, 0, 0, 1), closure, strict=True):
        rule = label["rule"]
        x, phi = rule["x"], rule["longitude"]
        f, df = stream_profiles(x, edge, degree, region)
        s = np.sqrt(1 - x[:, None] ** 2)
        end = start + len(x) * len(phi)
        count = K.shape[1]
        currents[:, :count, start:end] = np.einsum("abp,bip->aip", J, K)
        target = currents[:, count:, start:end]
        zonal = np.repeat((s * df[:, 1:]).T, len(phi), axis=1)
        k = zonal.shape[0]
        target[:, :k] = J[:, 1, None] * zonal
        for m in range(1, order + 1):
            a = 2 - m % 2
            south = m * s ** (a - 1) * f
            east = s ** (a - 1) * (s**2 * df - a * x[:, None] * f)
            c, u = np.cos(m * phi), np.sin(m * phi)
            for phase, derivative in ((c, -u), (u, c)):
                meridian = np.kron(south.T, derivative)
                along = np.kron(east.T, phase)
                block = slice(k, k + f.shape[1])
                target[:, block] = J[:, 0, None] * meridian + J[:, 1, None] * along
                k = block.stop
        start = end


def stream_projection(basis, grid, solid_angle, stream):
    """Project currents onto the retained -rhat x grad_Omega Y."""
    projection = np.zeros((len(basis.n), stream.shape[1]))
    for rows, rotation in _rotated_harmonic_blocks(basis, grid):
        for A, K in zip(rotation, stream, strict=True):
            projection -= (A.T * solid_angle[rows]) @ K[:, rows].T
    norm = 4 * np.pi * np.asarray(basis.scalar_smoothness_operator().diagonal()) ** 2
    return projection / norm[:, None]


def eliminate_stream(projection, work, forcing, *, closure_projection=None):
    """Close unresolved stream equations at fixed magnetic moments.

    The sampled current coefficients are y = lift @ x + offset.
    x contains the aligned amplitudes followed by the retained
    rotational moments. In the null space of the projection, test
    work @ y = forcing. Keep both Hall blocks, which need not be
    transposes. Each column of forcing is a separate input time.
    The fixed moments include those of the particular closure.
    """
    moments, streams = projection.shape
    aligned = len(work) - streams
    loss = work.diagonal()[aligned:]
    if not np.all(loss > 0):
        raise ValueError("Resolve every current stream with positive Pedersen work.")
    scale = 1 / np.sqrt(loss)
    U, values, V = svd(projection * scale, full_matrices=True)
    tolerance = values[0] * max(projection.shape) * np.finfo(float).eps
    if len(values) != moments or values[-1] <= tolerance:
        raise ValueError("Increase stream_degree to span the retained magnetic harmonics.")
    lift = np.zeros((len(work), aligned + moments))
    lift[:aligned, :aligned] = np.eye(aligned)
    lift[aligned:, aligned:] = (scale[:, None] * V[:moments].T / values) @ U.T
    if closure_projection is not None:
        lift[aligned:, :aligned] = -lift[aligned:, aligned:] @ closure_projection
    null = scale[:, None] * V[moments:].T
    offset = np.zeros_like(forcing, dtype=np.result_type(forcing, float))
    if null.shape[1]:
        rows = null.T @ work[aligned:]
        # The load and lift are real even for travelling winds.
        # Solve for both spatial phases with the same factorization.
        applied = null.T @ forcing[aligned:]
        phases = (applied.real, applied.imag) if np.iscomplexobj(applied) else (applied,)
        rhs = np.column_stack((-rows @ lift, *phases))
        solution = solve(rows[:, aligned:] @ null, rhs, overwrite_a=True)
        lift[aligned:] += null @ solution[:, : lift.shape[1]]
        response = null @ solution[:, lift.shape[1] :]
        if np.iscomplexobj(applied):
            real, imaginary = np.split(response, 2, axis=1)
            response = real + 1j * imaginary
        offset[aligned:] = response
    return lift, offset, lift.T @ work @ lift, lift.T @ (forcing - work @ offset)
