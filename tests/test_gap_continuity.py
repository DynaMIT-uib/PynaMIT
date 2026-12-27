"""Direct sampling of current and shear propagation beyond RM."""

import numpy as np
import pytest
from experiments.gap_native.continuity_maps import edge_apices
from experiments.gap_native.continuity_return import (
    RM,
    RX,
    SEP,
    SPEED,
    differences,
    null_time,
    sample_radii,
    traces,
)
from experiments.gap_native.fac_map import current_integrals, footprint_grid
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, RI, background
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
SMALL = dict(degree=3, radial=3, cells=14, rows=8, order=5, travel_time=True)
S = (1 + 2j * np.pi) / 60


@pytest.fixture(scope="module")
def dipole():
    """Equal terminal tensors on both sides."""
    return background("dipole", columns=12)


def test_extra_rays(dipole):
    """Probes change neither energy nor the quadrature solution."""
    model = assemble(dipole, **SMALL)
    probes = edge_apices()
    sample = assemble(dipole, **SMALL, sample_apex=probes)
    x, y = solve(model, S), solve(sample, S)
    np.testing.assert_allclose(y["z"], x["z"], rtol=1e-8, atol=1e-7)
    for a, b, leg in zip(x["current"], y["current"], sample["legs"], strict=True):
        np.testing.assert_allclose(b[leg["w"] > 0], a, rtol=1e-8, atol=1e-7)
    d = diagnose(sample, y, S)
    assert d["error"] < 1e-11
    grid = footprint_grid(sample, longitude_bins=12)
    radial, _ = current_integrals(grid, d["sheet"])
    assert abs(radial.sum()) < 1e-12 * np.sum(abs(radial))
    legs = sample["legs"][::2]
    actual = np.concatenate([leg["apex"][leg["w"] == 0][::12] for leg in legs])
    np.testing.assert_allclose(actual, probes)


def test_paired_energy_and_recut(dipole):
    """Check scattering against the symmetric two-port impedance."""
    ref = assemble(dipole, **SMALL, incoming=cap_signal)
    model = assemble(dipole, **SMALL, incoming=cap_signal, cut=1.5 * RE)
    delay = null_time(model["legs"][2]["apex"])
    x = solve(model, S, return_time=delay)
    y = solve(ref, S, return_time=delay)
    np.testing.assert_allclose(x["z"], y["z"], rtol=1e-8, atol=1e-7)
    assert max(np.max(t["error"]) for t in exchange(model, x, S)) < 1e-10
    selected = np.isfinite(delay)
    assert selected.any() and not selected.all()
    n, south = x["current"][2:]
    root = np.linalg.cholesky(model["legs"][2]["terminal"])
    u = np.stack([(root.swapaxes(-1, -2) @ state[:, :2, None])[..., 0] for state in (n, south)])
    b = np.stack([np.linalg.solve(root, v[..., None])[..., 0] for v in x["return_voltage"]]) / 2
    v = u + 2 * b
    h = np.tanh(S * delay[selected, None] / 2)
    for sign, z in [(1, 1 / h), (-1, h)]:
        expected = z * (u[0] + sign * u[1])[selected]
        np.testing.assert_allclose((v[0] + sign * v[1])[selected], expected, atol=1e-8)
    assert np.all(b[:, ~selected] == 0)
    # Loss into exterior propagation, including complex shift storage.
    d = diagnose(model, x, S)
    w = model["legs"][2]["w"]
    power = np.sum(w[:, None] * (abs(u + b) ** 2 - abs(b) ** 2))
    assert d["open"] == pytest.approx(power, rel=1e-10)
    assert d["open"] > 0 and d["error"] < 1e-11


def test_terminal_limits(dipole):
    """No-delay is a tie and infinite delay is radiation."""
    m = assemble(dipole, **SMALL)
    a = m["legs"][2]["apex"]
    x = solve(m, S, return_time=np.full_like(a, np.inf))
    np.testing.assert_allclose(x["z"], solve(m, S)["z"], atol=1e-8)
    y = solve(m, S, return_time=np.zeros_like(a))
    n, south = y["current"][2:]
    np.testing.assert_allclose(n[:, :2], -south[:, :2], atol=1e-8)
    assert abs(diagnose(m, y, S)["open"]) < 1e-8 * diagnose(m, y, S)["joule"]
    for invalid in (a * np.nan, -a, a[:-1], a + 1j):
        with pytest.raises(ValueError, match="seconds"):
            solve(m, S, return_time=invalid)


def test_null_delay():
    """The coefficient of log distance is the crossing time RX/v*."""
    delta = np.logspace(-3, -8, 6)
    a = SEP / (1 + delta)
    time = null_time(a)
    assert null_time(RM) == 0
    assert np.all(np.diff(time) > 0)
    assert np.all(np.isinf(null_time([SEP, 1.5 * SEP])))
    np.testing.assert_allclose(time, null_time(a, nodes=64), rtol=1e-10)
    assert (time[-1] - time[-2]) / np.log(10) == pytest.approx(RX / SPEED, rel=1e-5)
    with pytest.raises(ValueError, match="exterior"):
        null_time([RI])


@pytest.mark.parametrize("power", [1, 2, 3])
def test_rim_limit(dipole, power):
    """A continuous incident potential can drive a sheet or a step."""

    def incoming(side, q, phi):
        a = np.pi * q / 2
        dq = 1e4 * power * np.pi * np.sin(a) ** (2 * power - 1) * np.cos(a)
        return np.column_stack((dq, np.zeros_like(dq)))

    model = assemble(
        dipole,
        **SMALL,
        max_order=0,
        speed=0,
        hall=0,
        incoming=incoming,
        sample_apex=sample_radii(RM).ravel(),
    )
    s = 1e-8
    state = solve(model, s)
    sheet = diagnose(model, state, s)["sheet"]
    result = differences(traces(model, sheet, s, RM))
    u = np.sqrt(1 - RI / RM)
    br = 2 * u / np.sqrt(1 + 3 * u**2)
    Y = 2 * u * 5 / br**2
    scale = 2e4 / (MU0 * 1e6 + 1 / Y)
    flux = result["flux"][..., -1, :]
    np.testing.assert_allclose(flux, scale if power == 1 else 0, atol=0.2)
    if power > 1:
        area = RI**2 * (1 - u**2) / (2 * u) * br
        step = (2 * scale / area * 1e9) if power == 2 else 0
        np.testing.assert_allclose(result["fac"][:, 1, -1], step, atol=0.001)


def test_normal_flux_across_numerical_cut(dipole):
    """The cut leaves both the flux and its derivative continuous."""
    cut = 1.5 * RE
    model = assemble(
        dipole, **SMALL, cut=cut, sample_apex=sample_radii(cut).ravel(), light_background=True
    )
    x = solve(model, S, return_time=null_time(model["legs"][2]["apex"]))
    sheet = diagnose(model, x, S)["sheet"]
    v = differences(traces(model, sheet, S, cut))
    for a in [v["flux"], v["tangent"], v["fac"][:, 0] - v["fac"][:, 1]]:
        assert np.linalg.norm(a[:, -1]) < 0.003 * np.linalg.norm(a[:, 0])


def test_sample_limits(dipole):
    """Sampling must leave the quadrature and the apex law defined."""
    for invalid in ([RI], [RM], [np.inf], [[1.1 * RI]]):
        with pytest.raises(ValueError, match="apex"):
            assemble(dipole, **SMALL, sample_apex=invalid)
    with pytest.raises(ValueError, match="cold"):
        assemble(dipole, **SMALL, sample_apex=[1.5 * RE], pressure_pa=1e-9)
