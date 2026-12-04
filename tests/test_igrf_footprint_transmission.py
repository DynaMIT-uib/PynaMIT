"""Analytic one-sided sheet geometry and Hodge-current traces."""

import numpy as np
import pytest
from experiments.igrf.surface_scalar import splines
from numpy.polynomial import chebyshev as cheb
from scripts.tools import observe_footprint_transmission as ft


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_exact_endpoint_frame_and_joined_stream_slopes(region):
    """Use analytic dipole positions and nonzero spline slopes."""
    inner, outer = ft.INNER, ft.OUTER
    degree = 30
    nodes = np.cos(np.arange(degree + 1) * np.pi / degree)
    a = np.pi * (nodes + 1) / 4
    u = inner + (outer - inner) * np.sin(a) ** 2 if region == "closed" else outer / np.cos(a) ** 2
    sin = np.sqrt(inner / u)
    cos = (
        np.sqrt((outer - inner) / u) * np.sin(a) if region == "closed" else np.sqrt(1 - inner / u)
    )
    v = np.arange(8) * np.pi / 4
    d = np.stack(
        np.broadcast_arrays(
            sin[:, None, None] * np.cos(v)[None, :, None],
            sin[:, None, None] * np.sin(v)[None, :, None],
            cos[:, None, None] * [1, -1],
        ),
        axis=-1,
    )
    c = np.linalg.solve(cheb.chebvander(nodes, degree), d.reshape(degree + 1, -1)).reshape(d.shape)
    chart = dict(
        region=region,
        orders=np.fft.fftfreq(8, d=1 / 8),
        coefficients=np.fft.fft(c, axis=1)[:, None] / 8,
    )
    v = np.array([0.7, 2.8, 4.6])
    frame = ft.footprint_frame(chart, v)
    s, z = np.sqrt(inner / outer), np.sqrt(1 - inner / outer)
    eq = np.column_stack((np.cos(v), np.sin(v), np.zeros_like(v)))[:, None]
    uz = np.array([0, 0, 1]) * np.array([1, -1])[None, :, None]
    n = s * eq + z * uz
    xu = inner * (-s / (2 * outer) * eq + inner / (2 * outer**2 * z) * uz)
    xv = np.broadcast_to(inner * s * np.cross([0, 0, 1], eq), xu.shape)
    for computed, reference in zip(frame, (inner * n, xu, xv, np.zeros_like(xu)), strict=True):
        np.testing.assert_allclose(computed, reference, rtol=3e-9, atol=3e-9)
    k, p = 4, 3
    basis = splines(k, p)
    local = np.array([np.mean(basis.t[i + 1 : i + p + 1]) for i in range(len(basis.c))])
    global_s = np.r_[np.concatenate([i + local[:-1] for i in range(4)]), 4]
    source = global_s[:, None, None, None, None] * np.array([[[1.0], [-0.5]], [[-0.75], [0.2]]])
    saved = dict(
        lower_source=source,
        lower_scalar=0.3 * global_s[:, None, None],
        lower_scalar_rate=-0.1 * global_s[:, None, None],
    )
    options = dict(lower_source=[k, 0, 16, 10, p], lower_scalar=[k, 0, p])
    cf, df, free = ft.endpoint_currents(saved, options, frame[:3], v, region)
    # At constant r, phi and u are orthogonal on a dipole. Both
    # charts run backwards on leg 1 and forwards on leg 0.
    dqdu = 1 / (2 * outer) if region == "cap" else inner / (2 * outer * (outer - inner))
    g = dqdu * xu / (xu * xu).sum(-1, keepdims=True) * np.array([1, -1])[None, :, None]
    rot = np.cross(n, g)
    for value, expected in (
        (cf, g[..., None] * [1, -0.5]),
        (df, rot[..., None] * [-0.75, 0.2]),
        (free, rot[..., None] * [0.3, -0.1]),
    ):
        np.testing.assert_allclose(value, expected, rtol=2e-8, atol=2e-9)
