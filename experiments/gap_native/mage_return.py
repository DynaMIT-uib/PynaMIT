"""Incremental, lossless shear response outside a spherical cut.

CPU experiment on fixed GAMERA paths, one transverse polarization.
Use northern seed latitude p and longitude phi in radians. The
electric one-form is v dp. The conjugate current I is defined by
power v I per dp dphi, positive into the path at either terminal.
A power-wave amplitude has units sqrt(W) per sqrt(dp dphi).
"""

from operator import index

import numpy as np
from scipy.constants import c, mu_0


def profile(paths, idx, speed="physical"):
    """Return cumulative flight time (s) and local admittance (S).

    Use indices into a loaded path archive. The last axis follows
    the ray from the north crossing to the south crossing. The
    static transverse inertia includes displacement current with
    the speed of light or the recorded Boris speed. The former is
    a sensitivity calculation with the same archived mass density.
    """
    if not np.all(paths["valid"][idx]):
        raise ValueError("Select only rays with a resolved southern return.")
    if speed == "physical":
        limit = c
    elif speed == "boris":
        limit = np.asarray(paths["ca_m_s"][idx])[..., None]
        if not np.all(np.isfinite(limit) & (limit > 0)):
            raise ValueError("The selected run has no verified Boris speed.")
    else:
        raise ValueError("Choose physical or boris.")
    B = paths["B_T"][idx]
    r = np.linalg.norm(paths["xyz_m"][idx][..., 0, :], axis=-1)
    flux = np.abs(paths["br_T"][idx][..., 0]) * r**2 * np.cos(np.radians(paths["lat_deg"][idx]))
    # Perpendicular area per dp dphi is F/B. The transverse vector
    # between adjacent longitudes has length w. Hence |grad p|=Bw/F.
    metric = B * paths["width_m"][idx] ** 2 / flux[..., None]
    slowness = np.hypot(1 / paths["va_m_s"][idx], 1 / limit)
    Y = metric * slowness / mu_0
    dt = np.diff(paths["s_m"][idx], axis=-1) * (slowness[..., 1:] + slowness[..., :-1]) / 2
    if not (np.all(np.isfinite(Y) & (Y > 0)) and np.all(np.isfinite(dt) & (dt > 0))):
        raise ValueError("Check transverse flux, width and density on the whole path.")
    tau = np.cumsum(dt, axis=-1)
    return np.concatenate((np.zeros_like(tau[..., :1]), tau), axis=-1), Y


def sections(tau, Y, count=8):
    """Compress to equal flight times retaining both static moments.

    A piecewise uniform line with admittance Y in S has magnetic
    inductance dL=dtau/Y and polarization capacitance dC=Y dtau.
    Preserve both integrals in each bin by solving for two positive
    half-bin admittances. Put the larger one on the side with the
    larger first moment of Y. Use a multiple of four sections for
    exact reversal symmetry even in bins with a tied orientation.
    With count=None return the full piecewise constant reference.
    """
    tau, Y = np.asarray(tau, float), np.asarray(Y, float)
    if (
        tau.shape != Y.shape
        or not tau.ndim
        or tau.shape[-1] < 2
        or not np.all(np.isfinite(tau))
        or np.any(tau[..., 0] != 0)
        or not np.all(np.isfinite(Y) & (Y > 0))
    ):
        raise ValueError("Supply positive admittance and cumulative time starting at zero.")
    dt = np.diff(tau, axis=-1)
    if np.any(dt <= 0):
        raise ValueError("Times must be strictly increasing.")
    adm = np.sqrt(Y[..., 1:] * Y[..., :-1])
    if count is None:
        return dt, adm
    count = index(count)
    if count < 2 or count % 2:
        raise ValueError("Use a positive even number of sections.")
    out = np.empty((*Y.shape[:-1], count))
    bins = count // 2
    for i in np.ndindex(Y.shape[:-1]):
        edges = np.linspace(0, tau[i][-1], bins + 1)
        # Integrate each fine element exactly, splitting it at
        # coarse edges. Avoid differences of large cumulative sums.
        t = np.union1d(tau[i], edges)
        mid = (t[1:] + t[:-1]) / 2
        k = np.searchsorted(tau[i][1:], mid).clip(max=len(adm[i]) - 1)
        y = adm[i][k]
        start = np.searchsorted(t, edges[:-1])
        w = np.diff(t) / edges[1]
        mean = np.add.reduceat(w * y, start)
        inverse = np.add.reduceat(w / y, start)
        # mean * inverse >= 1 by Cauchy-Schwarz.
        contrast = np.sqrt(np.maximum(0, 1 - 1 / (mean * inverse)))
        contrast[mean * inverse <= 1 + 16 * np.finfo(float).eps] = 0
        high, low = mean * (1 + contrast), 1 / (inverse * (1 + contrast))
        j = np.searchsorted(edges[1:], mid).clip(max=bins - 1)
        slope = np.add.reduceat(w * y * ((mid - edges[j]) / edges[1] - 0.5), start)
        rising = np.where(abs(slope) > 1e-13 * mean, slope > 0, np.arange(bins) < bins / 2)
        out[i][::2], out[i][1::2] = np.where(rising, low, high), np.where(rising, high, low)
    return np.broadcast_to(tau[..., -1:] / count, out.shape), out


def scattering(delay_s, layer_Y, port_Y, omega):
    """Power-normalized return matrix at angular frequency in rad/s.

    Use exp(+i omega t). Propagate v,I from south to north with
    positive through-current north to south. Convert to terminal
    currents (I_N, -I_S) before evaluating the wave reflection.
    The final two axes are returned end, launched end. Frequency
    and path axes broadcast. Omega with negative imaginary part
    weights the impulse response by a decaying exponential.
    """
    delay_s, layer_Y, ports = (np.asarray(a, float) for a in (delay_s, layer_Y, port_Y))
    if (
        delay_s.shape != layer_Y.shape
        or not delay_s.ndim
        or not delay_s.shape[-1]
        or ports.shape[-1:] != (2,)
        or not all(np.all(np.isfinite(a) & (a > 0)) for a in (delay_s, layer_Y, ports))
    ):
        raise ValueError("Use positive section times, admittances and two port admittances.")
    phase = np.asarray(omega)[..., None] * delay_s
    if not np.all(np.isfinite(phase)):
        raise ValueError("Supply finite angular frequencies.")
    A = D = 1
    B = C = 0
    for j in range(delay_s.shape[-1]):
        y = layer_Y[..., j]
        co, si = np.cos(phase[..., j]), 1j * np.sin(phase[..., j])
        A, B = A * co + B * si * y, B * co + A * si / y
        C, D = C * co + D * si * y, D * co + C * si / y
    yn, ys = np.sqrt(ports[..., 0]), np.sqrt(ports[..., 1])
    A, B, C, D = A * yn / ys, B * yn * ys, C / (yn * ys), D * ys / yn
    denom = A + B + C + D
    cross = 2 / denom
    return np.stack(
        (
            np.stack(((A + B - C - D) / denom, cross), axis=-1),
            np.stack((cross, (-A + B - C + D) / denom), axis=-1),
        ),
        axis=-2,
    )


def junctions(layer_Y, port_Y):
    """Lossless scattering at every impedance step."""
    y, p = np.asarray(layer_Y, float), np.asarray(port_Y, float)
    if y.ndim != 1 or not y.size or p.shape != (2,):
        raise ValueError("Use one ray and two reference admittances.")
    values = np.r_[p[0], y, p[1]]
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Use finite positive admittances in S.")
    left, right = values[:-1], values[1:]
    return (left - right) / (left + right), 2 * np.sqrt(left * right) / (left + right)


def advance(state, outgoing, junction):
    """Return a wave to the gap and advance a line by one section.

    Outgoing and returned waves are power amplitudes at north and
    south. The state holds waves in flight ordered by section, then
    direction (+s, -s). A quiet initial path has zero state. Each
    clock tick lasts T/count seconds. Trailing axes are independent
    excitations. Time stepping requires just two numbers per section.
    """
    r, h = junction
    right = np.concatenate((outgoing[:1], state[:, 0]), axis=0)
    left = np.concatenate((state[:, 1], outgoing[1:]), axis=0)
    shape = (len(r),) + (1,) * (right.ndim - 1)
    r, h = r.reshape(shape), h.reshape(shape)
    to_north, to_south = r * right + h * left, h * right - r * left
    return np.stack((to_north[0], to_south[-1])), np.stack((to_south[:-1], to_north[1:]), axis=1)


def interval_kernel(transit_s, layer_Y, port_Y, step_s, samples):
    """Return causal lag matrices for piecewise constant wave bins.

    Each exact impulse at j*T/N contributes the interval overlap
    to two neighboring lags. This is a projection of the complete
    wave, with no interpolation at internal junctions. The output
    is exact for bin means through the requested horizon. Include
    lag zero implicitly when coupling to a responsive gap.
    """
    if not (
        np.isfinite(transit_s)
        and transit_s > 0
        and np.isfinite(step_s)
        and step_s > 0
        and samples > 0
    ):
        raise ValueError("Use positive flight time, sample interval and horizon.")
    junction = junctions(layer_Y, port_Y)
    count = len(layer_Y)
    tick = transit_s / (count * step_s)
    state = np.zeros((count, 2, 2))
    response = np.zeros((samples, 2, 2))
    pulse = np.eye(2)
    for j in range(int(np.ceil(samples / tick))):
        lag = j * tick
        i = int(lag)
        if i >= samples:
            break
        value, state = advance(state, pulse, junction)
        pulse.fill(0)
        response[i] += (1 - (lag - i)) * value
        if i + 1 < samples:
            response[i + 1] += (lag - i) * value
    return response


def incoming_wave(kernel, launched, reference_out, reference_in):
    """Apply the causal return to departures from a supplied history.

    Use aligned time bins and two power waves per bin (north, south).
    Start with zero perturbation energy. Include every lag up to the
    last bin. Never truncate an active tail to reset the exterior.
    This replays a known launch. In a coupled solve include kernel[0]
    in the implicit boundary equations, as it acts on the same bin.
    """
    waves = np.asarray(launched, float)
    b0, a0, R = (np.asarray(x, float) for x in (reference_out, reference_in, kernel))
    if (
        waves.ndim != 2
        or waves.shape[1] != 2
        or not len(waves)
        or waves.shape != b0.shape
        or waves.shape != a0.shape
        or R.shape[1:] != (2, 2)
        or len(R) < len(waves)
        or not all(np.all(np.isfinite(a)) for a in (waves, b0, a0, R))
    ):
        raise ValueError("Supply aligned (time, 2) wave histories and all (lag, 2, 2) returns.")
    response = a0.copy()
    delta = waves - b0
    for lag, matrix in enumerate(R[: len(waves)]):
        response[lag:] += delta[: len(waves) - lag] @ matrix.T
    return response
