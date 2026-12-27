"""Magnetic and polarization work on legs continued through RM."""

import numpy as np
import pytest
from experiments.gap_native.continuity_return import (
    RM,
    differences,
    null_time,
    rms,
    sample_radii,
    traces,
)
from experiments.gap_native.global_fields import RE, RI, background, geometry, harmonics, medium
from experiments.gap_native.global_induction import (
    assemble,
    current_trial,
    diagnose,
    exchange,
    solve,
    span_energy,
)
from experiments.gap_native.lower_lines import lower_fractions
from experiments.gap_native.matched_arc import end_angle, vacuum_remainder
from experiments.gap_native.matched_study import FILL, TOP, delays, smooth_wave

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
SMALL = dict(degree=3, radial=3, cells=16, rows=8, order=5, travel_time=True)
S = (1 + 2j * np.pi) / 60


@pytest.fixture(scope="module")
def dipole():
    """Use equal limiting transverse metrics at the apex."""
    return background("dipole", columns=12)


def test_residual_delay():
    """Recover the cubic onset and the full distant path."""
    a = RM + np.array([0.0, 1.0, 2.0, 500.0, 40000.0, 1e6, 1e7])
    b = end_angle(a, RM, TOP)
    t = null_time(a, end_angle=b)
    np.testing.assert_allclose([b[0], t[0]], 0)
    np.testing.assert_allclose([b[2] / b[1], t[2] / t[1]], 8, rtol=1e-6)
    np.testing.assert_allclose(
        null_time(a[3:], end_angle=np.arccos(np.sqrt(RM / a[3:]))), null_time(a[3:]), rtol=1e-8
    )
    assert np.all((t[1:-1] > 0) & (t[1:-1] < null_time(a[1:-1])))
    np.testing.assert_allclose(t[-1], null_time(a[-1:])[0], rtol=1e-12)


def test_remainder(dipole):
    """Check positivity and convergence of the vacuum integral."""
    leg = geometry(dipole, RM, 32, 10, True, 1, arc_top=TOP)
    space = dict(harmonics(3, 3, TOP), rm=RM, arc_top=TOP)
    gram = vacuum_remainder(dipole, leg, space)
    assert np.linalg.eigvalsh(gram)[0] > -1e-14
    np.testing.assert_allclose(
        gram, vacuum_remainder(dipole, leg, space, nodes=24), atol=1e-13, rtol=1e-9
    )


def test_parent_span(dipole):
    """Integrate a linear trial independently on the exterior."""
    leg = geometry(dipole, RM, 6, 16, True, 1, arc_top=TOP)
    leg["line"] = medium(leg, plasmapause=FILL)
    space = dict(harmonics(2, 2, TOP), rm=RM, arc_top=TOP)
    mean, slope = current_trial(leg["line"], 4, travel_time=True)
    frac = lower_fractions(leg, RM)
    L, B, G, A = span_energy(leg, space, mean, slope, frac, 1.0)
    rng = np.random.default_rng(923)
    x = rng.normal(size=mean.shape[-1])
    psi = rng.normal(size=len(G))
    # Constant potential gradient per cell, linear current.
    from experiments.gap_native.global_fields import gradients
    from kompe.constants import MU0

    g = gradients(space, leg["radius"] / RI, leg["theta"], leg["phi"]) @ psi
    w = leg["weight"][:, None] * (1 - frac)
    field = 0.0
    for u in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
        i = mean @ x - 0.5 * (frac + u * (1 - frac))[..., None] * (slope @ x)
        h = (leg["H"] @ i[..., None])[..., 0] - g
        field += 0.5 * MU0 * np.sum(w * leg["area"] * leg["length"] * np.sum(h * h, axis=-1))
    di = slope @ x
    v = np.linalg.solve(leg["line"]["C"], di[..., None])[..., 0]
    kinetic = np.sum(w * np.sum(di * v, axis=-1))
    magnetic = psi @ G @ psi + leg["weight"] @ ((x @ L) @ x + 2 * (x @ B) @ psi)
    np.testing.assert_allclose(magnetic, field, rtol=1e-12)
    np.testing.assert_allclose(leg["weight"] @ ((x @ A) @ x), kinetic, rtol=1e-12)
    assert kinetic > 0 and field > 0


@pytest.mark.parametrize("wave", [False, True])
def test_recut_and_fac(dipole, wave):
    """Move the cut and preserve the state and both traces."""
    driver = dict(speed=0, incoming=smooth_wave) if wave else {}
    for cut in (None, 1.5 * RE, RM):
        m = assemble(
            dipole,
            **SMALL,
            **driver,
            arc_top=TOP,
            plasmapause=FILL,
            cut=cut,
            sample_apex=sample_radii(RM).ravel(),
        )
        x = solve(m, S, return_time=delays(m))
        v = diagnose(m, x, S)
        assert v["open"] >= 0 and v["error"] < 1e-10 and v["div"] < 1e-10
        if cut is None:
            z = x["z"]
        else:
            np.testing.assert_allclose(x["z"], z, atol=1e-7, rtol=1e-8)
            assert max(np.max(a["error"]) for a in exchange(m, x, S) if len(a["error"])) < 1e-8
        a = differences(traces(m, v["sheet"], S, RM))
        df = rms(a["flux"])
        dj = rms(a["fac"][:, 0] - a["fac"][:, 1])
        assert 0 < df[-1] < 0.12 * df[-3]
        assert 0 < dj[-1] < 0.12 * dj[-2]


def test_matched_inputs(dipole):
    """Reject discontinuous, missing or incompatible loads."""
    for opts in (
        {},
        {"light_background": True, "pressure_pa": 1e-9},
        {"plasmapause": FILL, "cap_modes": 1},
        {"plasmapause": FILL[::-1]},
    ):
        with pytest.raises(ValueError):
            assemble(dipole, **SMALL, arc_top=TOP, **opts)
    m = assemble(dipole, **SMALL, arc_top=TOP, light_background=True)
    with pytest.raises(ValueError, match="residual"):
        solve(m, S)


def test_dipole_coefficients(dipole):
    """Recover the two analytic log L dipole inductances per leg."""
    from experiments.gap_native.matched_work import PROBES, intact, retained
    from kompe.constants import MU0

    space = harmonics(3, 3, TOP)
    L = np.repeat(PROBES, len(dipole["phi"]))
    x = np.sqrt(1 - RM / L)
    exact = MU0 * L[:, None, None] * x[:, None, None] * np.eye(2)
    exact[:, 1, 1] *= 1 + x * x
    arc = intact(dipole, 1, space)
    np.testing.assert_allclose(arc[0], exact, rtol=2e-10, atol=1e-13)
    measured = retained(dipole, 1, space, 32)
    for a, b in zip(measured, arc, strict=True):
        assert np.all(np.linalg.norm(a - b, axis=(1, 2)) < 0.002 * np.linalg.norm(b, axis=(1, 2)))


def test_imposed_step_survives(dipole):
    """A step in applied voltage can still drive a sheet at RM."""
    from experiments.gap_native.global_drivers import cap_signal

    def step(side, q, phi):
        return side * cap_signal(side, q, phi)

    m = assemble(
        dipole,
        **SMALL,
        arc_top=TOP,
        plasmapause=FILL,
        speed=0,
        incoming=step,
        sample_apex=sample_radii(RM).ravel(),
    )
    v = diagnose(m, solve(m, S, return_time=delays(m)), S)
    a = differences(traces(m, v["sheet"], S, RM))
    f = rms(a["flux"])
    assert f[-1] > 1e3
    np.testing.assert_allclose(f[-1], f[-3], rtol=1e-4)
