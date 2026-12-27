"""Finite-area currents immediately above the ionosphere.

Each map cell is a rectangle of signed apex label latitude and apex
longitude, whose physical sides follow the traced RI chart. Integrate
the current through its sides. A cell that crosses a patch interface
contains the current in the jump as well as both smooth contributions.
Positive field-aligned current flows away from the ionosphere.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from experiments.gap_native.global_fields import RI


def _patch_rule(q, latitude, rim, side, opened):
    """Integrate in the native poleward coordinate on each patch."""
    if opened:
        angle = np.clip(side * latitude, rim, np.pi / 2)
        x = 2 / np.pi * np.arccos(np.clip(np.cos(angle) / np.cos(rim), 0.0, 1.0))
        x[angle == rim] = 0.0
        x[angle == np.pi / 2] = 1.0
    else:
        x = np.sin(np.clip(side * latitude, 0.0, rim)) / np.sin(rim)
    spline = CubicSpline(q, np.eye(len(q)))
    integral = side * np.diff(spline.antiderivative()(x), axis=0)
    # Only the two exterior edges of a bin contribute. At a rim
    # strictly inside a bin there is no third, internal boundary.
    boundary = spline(x)
    boundary[(x <= 0) | (x >= 1)] = 0.0
    return -side * np.diff(boundary, axis=0), integral


def footprint_grid(model, latitude_bins=37, longitude_bins=24):
    """Prepare the conservative flux rule, areas (m²) and edges (deg).

    Use an odd latitude count so the equator is inside a cell.
    An edge on a current sheet would require a one-sided convention.
    """
    legs = model["legs"]
    cols = int(np.count_nonzero(legs[0]["q"] == legs[0]["q"][0]))
    rows = len(legs[0]["q"]) // cols
    if not (
        isinstance(latitude_bins, int)
        and latitude_bins >= 3
        and latitude_bins % 2 == 1
        and isinstance(longitude_bins, int)
        and 2 <= longitude_bins <= cols
        and rows >= 4
    ):
        raise ValueError(
            "Use odd latitude count >=3, 2..columns longitudes and at least four rows."
        )
    latitude = np.linspace(-np.pi / 2, np.pi / 2, latitude_bins + 1)
    longitude = np.linspace(0, 2 * np.pi, longitude_bins + 1)
    rim = np.arccos(np.sqrt(RI / model["space"]["rm"]))
    if np.min(abs(abs(latitude) - rim)) < 1.0e-12:
        raise ValueError("Choose latitude bins with no edge on the cap rim.")
    # Integrate and difference the same periodic modes on both pairs
    # of edges. A resolved Fourier stream must give zero net flux.
    # The real part selects the cosine at an even grid's Nyquist.
    m = np.fft.fftfreq(cols, 1 / cols)
    jump = np.diff(np.exp(1j * np.outer(longitude, m)), axis=0)
    P = -np.fft.fft(jump, axis=1).real / cols
    integral = np.empty_like(jump)
    integral[:, 0] = np.diff(longitude)
    integral[:, 1:] = jump[:, 1:] / (1j * m[1:])
    H = np.fft.fft(integral, axis=1).real / cols
    surface = 0.0
    normal = 0.0
    rules = []
    for leg in legs:
        rows = len(leg["q"]) // cols
        L, M = _patch_rule(
            leg["q"][::cols], latitude, rim, leg["side"], leg["terminal"] is not None
        )
        f = leg["foot"]
        A = RI**2 * f["area"]
        b = f["field"][:, 0] / np.linalg.norm(f["field"], axis=1)
        surface += M @ A.reshape(rows, cols) @ H.T
        normal += M @ (A * abs(b)).reshape(rows, cols) @ H.T
        # The inverse jump converts the total K to the two edge
        # fluxes (amperes per unit of the other coordinate).
        flux = RI * np.linalg.inv(f["jump"])
        rules.append((L, M, flux, A * f["polar"], f["radial"], f["wind_radial"]))
    if np.min(normal) <= 0 or np.min(surface) <= 0:
        raise ValueError("Resolve the footprint geometry with more quadrature nodes.")
    return dict(
        latitude=np.degrees(latitude),
        longitude=np.degrees(longitude),
        area=surface,
        normal_area=normal,
        rules=rules,
        H=H,
        P=P,
    )


def current_integrals(grid, sheets, drive=1.0):
    """Return outward radial current (A) and radial polarization (C).

    Input consists of four patches of total sheet current in A/m,
    each shaped (rays, south/east) or (rays, south/east, states).
    drive is the instantaneous amplitude of the prescribed wind.
    Use the time derivative of the second output to obtain the
    radial component of the current perpendicular to the field.
    """
    H, P = grid["H"], grid["P"]
    radial = 0.0
    polar = 0.0
    for rule, K in zip(grid["rules"], sheets, strict=True):
        L, M, flux, coeff, row, wind = rule
        # Leading axes are independent solutions or time steps.
        K = np.moveaxis(K, (0, 1), (-2, -1))
        fluxes = (flux @ K[..., None])[..., 0]
        shape = (*K.shape[:-2], M.shape[1], H.shape[1])
        radial += L @ fluxes[..., 0].reshape(shape) @ H.T + M @ fluxes[..., 1].reshape(shape) @ P.T
        Er = np.sum(row * K, axis=-1) + np.asarray(drive)[..., None] * wind
        polar += M @ (coeff * Er).reshape(shape) @ H.T
    return radial, polar


def field_aligned_current(model, grid, state, s):
    """Mean outward parallel density in A/m² under unit forcing.

    Use the solution at Laplace frequency s, in inverse seconds.
    The numerator is the radial flux minus the radial component
    of perpendicular current. The denominator is field-normal area.
    """
    chi = state["z"][-len(model["f"]) :]
    sheets = [
        ((leg["X"] @ x[..., None])[..., 0] + leg["foot"]["stream"] @ chi) / RI
        for leg, x in zip(model["legs"], state["current"], strict=True)
    ]
    radial, polar = current_integrals(grid, sheets)
    return (radial - s * polar) / grid["normal_area"]


def exposure(fac, area, time, *, duration=2.0, rows=3):
    """Average signed FAC over a finite footprint and exposure.

    Return A/m², field-normal areas in m² and end times in seconds.
    At each latitude include the surrounding rows, clipped at the
    poles. Overlapping readouts are correlated. Integrate over the
    preceding duration with the trapezoid rule on a uniform grid.
    """
    t = np.asarray(time)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.all(np.isfinite(t))
        or t[1] <= t[0]
        or not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-10, atol=0.0)
        or not np.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Use increasing uniform times and positive exposure in seconds.")
    steps = round(duration / (t[1] - t[0]))
    if not 1 <= steps < len(t) or not np.isclose(t[steps] - t[0], duration, rtol=1e-10, atol=0.0):
        raise ValueError("Use an exposure spanning an integer number of available steps.")
    if (
        area.ndim != 2
        or not np.all(np.isfinite(area) & (area > 0))
        or fac.shape != (len(t), *area.shape)
        or not isinstance(rows, int)
        or not 1 <= rows <= len(area)
        or rows % 2 == 0
    ):
        raise ValueError("Use positive bin areas, FAC[time, lat, lon] and an odd row count.")
    k = np.arange(len(area))
    select = (abs(k[:, None] - k) <= rows // 2).astype(float)
    # Integrate the current before dividing by the combined area.
    width = select @ area
    current = select @ (fac * area)
    integral = np.cumsum((current[1:] + current[:-1]) / 2, axis=0)
    integral = np.concatenate([np.zeros_like(integral[:1]), integral])
    mean = (integral[steps:] - integral[:-steps]) / (steps * width)
    return mean, width, t[steps:]
