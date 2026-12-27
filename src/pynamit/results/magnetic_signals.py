"""Ground-field and magnetometer signals on requested time grids."""

import numpy as np

from pynamit.results.time_series import (
    median_cadence_seconds,
    resample_to_times,
    time_derivative_at_times,
)

_NED = ("North", "East", "Down")


def _components(component):
    """Select the signed components needed for one signal."""
    if component is None or component == "Magnitude":
        return _NED
    name = component.removeprefix("Abs")
    if name not in _NED:
        raise ValueError(f"Unsupported magnetic component: {component!r}")
    return (name,)


def _sample_signal(
    index, values, times, component, quantity, half_window_points, cadence_seconds, max_gap=None
):
    """Sample signed components in nT before any nonlinear operation."""
    if quantity == "dbdt":
        sampled = time_derivative_at_times(
            index, values, times, half_window_points, cadence_seconds, max_gap_seconds=max_gap
        )
    elif quantity == "b":
        sampled = resample_to_times(index, values, times, max_gap_seconds=max_gap)
    else:
        raise ValueError("quantity must be 'b' or 'dbdt'.")
    if component is None:
        return sampled
    if component == "Magnitude":
        return np.linalg.norm(sampled, axis=0)
    return np.abs(sampled[0]) if component.startswith("Abs") else sampled[0]


def station_signal_at_times(
    measured,
    target_times,
    *,
    component="North",
    quantity="b",
    half_window_points=1,
    cadence_seconds=None,
):
    """Sample geographic magnetometer components in nT or nT/s.

    The DataFrame's North/East/Down columns are in nT. Components are
    resampled or differentiated before computing vector magnitude.
    Use component=None to keep signed north, east and down.
    """
    values = measured[list(_components(component))].to_numpy(dtype=float).T
    cadence = measured.attrs.get("cadence_seconds")
    if cadence is None:
        cadence = median_cadence_seconds(measured.index)
    return _sample_signal(
        measured.index,
        values,
        target_times,
        component,
        quantity,
        half_window_points,
        cadence_seconds,
        cadence if np.isfinite(cadence) else None,
    )


def ground_signal_at_times(
    component,
    radial,
    tangential,
    source_times,
    target_times,
    *,
    quantity="b",
    half_window_points=1,
    cadence_seconds=None,
):
    """Sample geographic model ground fields in nT or nT/s.

    Inputs are in tesla, with tangential order (theta, phi) and time on
    the last axis. Interpolate or differentiate signed components
    before taking an absolute value or the three-component norm.
    Use component=None to keep signed north, east and down.
    """
    names = _components(component)
    # Geographic (north, east, down) = (-theta, phi, -radial).
    components = {"North": tangential[0], "East": tangential[1], "Down": radial}
    values = np.stack([components[key] for key in names], dtype=float)
    for row, name in zip(values, names, strict=True):
        row *= 1e9 if name == "East" else -1e9
    return _sample_signal(
        source_times,
        values,
        target_times,
        component,
        quantity,
        half_window_points,
        cadence_seconds,
    )


def field_variations(signals, component):
    """Remove each field's mean on the same valid times at each site.

    Supply signed samples in nT with time last. For magnitude,
    supply all three signed components on the first axis. Use
    their common support before computing the norm. A lone
    sample has no measurable variation.
    """
    valid = np.isfinite(signals[0])
    for field in signals[1:]:
        valid &= np.isfinite(field)
    if component == "Magnitude":
        valid = valid.all(axis=0)
    count = valid.sum(axis=-1, keepdims=True)
    output = []
    for field in signals:
        total = np.sum(field, axis=-1, where=valid, keepdims=True)
        residual = np.where(valid & (count > 1), field - total / np.maximum(count, 1), np.nan)
        if component == "Magnitude":
            residual = np.linalg.norm(residual, axis=0)
        elif component.startswith("Abs"):
            residual = np.abs(residual)
        output.append(residual)
    return output
