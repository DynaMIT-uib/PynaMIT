"""Smooth parity through an apex, conservative maps and passive work."""

import numpy as np
import pytest
from experiments.gap_native.angular_basis import cap_rule, flux_gradients, flux_stream, profiles
from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.continuity_return import RM, SEP, rms
from experiments.gap_native.global_fields import RE, RI, background, geometry, gradients, harmonics
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.matched_arc import vacuum_remainder
from experiments.gap_native.matched_study import FILL, TOP, delays, smooth_wave
from experiments.gap_native.spatial_caps import _trace_projection, cap_space
from kompe import SphericalGrid

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
SMALL = dict(
    rows=12,
    cells=16,
    degree=3,
    radial=3,
    order=6,
    travel_time=True,
    speed=0,
    incoming=smooth_wave,
    arc_top=TOP,
    plasmapause=FILL,
    flux_modes=(1, 1),
    vacuum_degree=18,
    separatrix=SEP,
)


@pytest.fixture(scope="module")
def chart():
    """Use a dipole with a resolved longitude grid."""
    return background("dipole", 24)


def test_driver_and_onset():
    """Contain the exact incoming potential and its two derivatives."""
    a = np.array([0.0, 0.001, 0.002, 0.2, 0.9, 1.3])
    phi = np.linspace(0.2, 1.5, len(a))
    v = profiles(np.cos(a), phi, (2, 2))
    drive = np.column_stack((np.pi * np.tan(a) * v[:, 1, 2], v[:, 2, 2]))
    np.testing.assert_allclose(1e4 * drive, smooth_wave(1, 2 * a / np.pi, phi), atol=1e-10)
    assert np.all(v[0] == 0)
    np.testing.assert_allclose(v[2, :2, 0] / v[1, :2, 0], [64, 16], rtol=2e-5)


@pytest.mark.parametrize("side", [-1, 1])
def test_even_and_odd_dipole(chart, side):
    """Differentiate f and f cos θ independently in spherical axes."""
    leg = geometry(chart, RM, 10, 12, True, side, arc_top=TOP, flux_modes=(1, 1))
    base = dict(harmonics(3, 3, TOP), rm=RM, arc_top=TOP, flux_modes=(1, 1))
    space = cap_space(chart, base, 1, 18)
    stream = flux_stream(leg, chart, space)
    for foot in (False, True):
        if foot:
            r, th, ph = 1.0, leg["sheet"]["theta"], leg["sheet"]["phi"]
        else:
            r, th, ph = leg["radius"] / RI, leg["theta"], leg["phi"]
            g = gradients(base, r, th, ph)
            full = flux_gradients(space, g, r, leg["sigma"], leg["dual"], leg["profiles"])
        t, p = np.radians(th), np.radians(ph)
        a = np.sqrt(RM / (RI * r))
        c = a * np.sin(t)
        f = (1 - c * c) ** 3 * c * np.cos(p)
        slope = (1 - c * c) ** 2 * (1 - 7 * c * c) * np.cos(p)
        field = np.stack(
            (
                -0.5 * c * slope / r,
                a * np.cos(t) * slope / r,
                -a * (1 - c * c) ** 3 * np.sin(p) / r,
            ),
            axis=-1,
        )
        odd = field * np.cos(t)[..., None]
        odd[..., 1] -= np.sin(t) * f / r
        for j, exact in ((1, field), (4, odd)):
            if foot:
                np.testing.assert_allclose(
                    stream[:, :, j], np.stack((-exact[..., 2], exact[..., 1]), axis=-1), atol=1e-10
                )
            else:
                np.testing.assert_allclose(full[..., g.shape[-1] + j], exact, atol=1e-10)
                factor = 2 / (1 - RI / TOP)
                product = exact * (1 - factor * (1 - 1 / r))[..., None]
                product[..., 0] -= factor / r**2 * f * (np.cos(t) if j == 4 else 1.0)
                np.testing.assert_allclose(full[..., g.shape[-1] + j + 6], product, atol=1e-10)
    G = vacuum_remainder(chart, leg, space)
    np.testing.assert_allclose(G, vacuum_remainder(chart, leg, space, nodes=24), atol=1e-11)
    assert np.linalg.eigvalsh(G).min() > -1e-11


def test_outer_trace(chart):
    """Recover the degree 7 and 8 dipole traces at m=1."""
    base = dict(harmonics(3, 3, TOP), rm=RM, arc_top=TOP, flux_modes=(1, 1))
    basis, _, _, _, Q = _trace_projection(chart, base, 1, 20)
    k = len(base["basis"].n)
    t = np.linspace(3.0, 177.0, 11)
    p = 0.4 * t
    grid = SphericalGrid(theta=t, phi=p)
    Y = np.asarray(basis.scalar_evaluation_array(grid, persist=False))
    c = np.sqrt(RM / TOP) * np.sin(np.radians(t))
    f = c * (1 - c**2) ** 3 * np.cos(np.radians(p))
    for j, exact in ((1, f), (4, f * np.cos(np.radians(t)))):
        np.testing.assert_allclose(Y @ Q[:, k + j], exact, atol=2e-11)


def test_panels():
    """Integrate label moments on all three panels."""
    x, w = cap_rule(24, RM, TOP, SEP)
    assert len(x) == 24 and np.all(w > 0) and np.all(np.diff(x) > 0)
    for m in range(7):
        np.testing.assert_allclose(w @ x**m, 1 / (1 + m), atol=1e-13)
    with pytest.raises(ValueError):
        cap_rule(8, RM, TOP, SEP)


def test_recut_and_maps(chart):
    """Test work, smooth FAC and a pure free stream."""
    s = (1 + 2j * np.pi) / 60
    for cut in (None, 1.5 * RE, RM):
        model = assemble(chart, **SMALL, cut=cut, sample_apex=probes())
        state = solve(model, s, return_time=delays(model))
        v = diagnose(model, state, s)
        a = map_values(model, state, s)
        assert v["error"] < 1e-10 and v["div"] < 1e-10 and v["open"] > 0
        assert a["fac"].shape == (37, 24) and np.min(a["area"]) > 0
        d = rms(a["rim"][:, 0] - a["rim"][:, 1])
        assert 0 < d[-1] < 0.12 * d[-2]
        if cut is None:
            ref = a
        else:
            np.testing.assert_allclose(a["fac"], ref["fac"], atol=1e-9)
            assert max(np.max(y["error"], initial=0.0) for y in exchange(model, state, s)) < 1e-9
    solenoidal = dict(state, current=[np.zeros_like(y) for y in state["current"]])
    j = map_values(model, solenoidal, 0.0)
    np.testing.assert_array_equal(j["fac"], 0)
    np.testing.assert_array_equal(j["rim"], 0)


def test_unsupported(chart):
    """Require resolved modes, a single continuation and a valid rim."""
    for bad in (
        dict(arc_top=None),
        dict(cap_modes=1),
        dict(flux_modes=(1, 13)),
        dict(flux_modes=(0, 1)),
        dict(separatrix=RM),
    ):
        with pytest.raises(ValueError):
            assemble(chart, **dict(SMALL, **bad))


def test_pulse_transfer():
    """Recover the prescribed pulse through a constant transfer."""
    from experiments.gap_native.angular_pulse import history

    s = (11 + 2j * np.pi * np.arange(97)) / 40
    t = np.linspace(-1.0, 15.0, 81)
    pattern = np.arange(6.0).reshape(2, 3)
    transfer = np.broadcast_to(pattern, (len(s), 2, 3))
    envelope = np.sin(np.pi * np.clip(t / 10.0, 0, 1)) ** 6
    np.testing.assert_allclose(
        history(s, transfer, t, 10.0), envelope[:, None, None] * pattern, atol=2e-6
    )
    with pytest.raises(ValueError):
        history(s[::-1], transfer, t, 10.0)
