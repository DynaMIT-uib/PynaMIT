"""Analytic cap mapping, vacuum projection and driven whole lines."""

import numpy as np
import pytest
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import (
    RE,
    RI,
    background,
    geometry,
    gradients,
    harmonics,
    interior_field,
)
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.global_transfer import compare
from experiments.gap_native.spatial_caps import (
    _trace_projection,
    cap_gradients,
    cap_shapes,
    cap_space,
    cap_stream,
)
from kompe import SphericalGrid
from kompe.constants import MU0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RM = 2.98 * RE
DRIVE = dict(
    speed=0.0,
    incoming=cap_signal,
    rows=9,
    cells=16,
    order=6,
    radial=4,
    degree=3,
    cap_modes=1,
    vacuum_degree=16,
)


@pytest.fixture(scope="module")
def chart():
    """Use a centered dipole with resolved longitudes."""
    return background("dipole", columns=10)


def test_cap_trace_and_derivatives():
    """Zero value at the rim and regular scalar modes at the pole."""
    q = np.array([0.0, 0.034, 0.6, 1.0])
    phi = np.array([0.0, 1.0, 3.0, 4.0])
    values = cap_shapes(q, phi, 1, 3)
    assert np.all(values[0] == 0.0)
    np.testing.assert_allclose(values[-1, 0, 3:], 0.0, atol=1e-14)
    for j, (dq, dp) in enumerate(((1e-6, 0.0), (0.0, 1e-6)), 1):
        diff = cap_shapes(q + dq, phi + dp, 1, 3) - cap_shapes(q - dq, phi - dp, 1, 3)
        np.testing.assert_allclose(diff[:, 0] / 2e-6, values[:, j], atol=1e-9)
    np.testing.assert_allclose(values[:, 1:, 3] * 1e4, cap_signal(1, q, phi), atol=1e-11)


@pytest.mark.parametrize("side", [-1, 1])
def test_dipole_cap_gradient(chart, side):
    """Differentiate (1-u) sqrt(u) cos(phi) in spherical coordinates."""
    leg = geometry(chart, RM, 12, 16, True, side)
    base = harmonics(3, 4, RM)
    space = cap_space(chart, base, 1, 16)
    stream = cap_stream(leg, chart, space)
    j = 1 if side == 1 else 4
    for foot in (True, False):
        r, theta, phi = (
            (1.0, leg["sheet"]["theta"], leg["sheet"]["phi"])
            if foot
            else (leg["radius"] / RI, leg["theta"], leg["phi"])
        )
        t, p = np.radians(theta), np.radians(phi)
        a = np.sqrt(RM / (RI * r))
        u = (a * np.sin(t)) ** 2
        south = a * (1 - 3 * u) * np.cos(t) * np.cos(p) / r
        east = -a * (1 - u) * np.sin(p) / r
        if foot:
            np.testing.assert_allclose(
                stream[:, :, j], np.column_stack((-east, south)), atol=2e-11
            )
        else:
            g = gradients(base, r, theta, phi)
            G = cap_gradients(space, leg, slice(None), g)
            radial = -0.5 * (1 - 3 * u) * np.sqrt(u) * np.cos(p) / r
            analytic = np.stack((radial, south, east), axis=-1)
            np.testing.assert_allclose(G[..., g.shape[-1] + j], analytic, atol=2e-11)
            # The next radial factor is the first Legendre polynomial.
            b = 2 / (1 - RI / RM)
            factor = 1 - b * (1 - 1 / r)
            expected = factor[..., None] * analytic
            expected[..., 0] -= b / r**2 * (1 - u) * np.sqrt(u) * np.cos(p)
            np.testing.assert_allclose(G[..., g.shape[-1] + 6 + j], expected, atol=2e-11)


def test_vacuum_cap_projection(chart):
    """A double-cap upper m=1 cosine is exactly x z² on the sphere."""
    base = harmonics(3, 4, RM)
    k = len(base["basis"].n)
    sh, inner, outer, low, top = _trace_projection(chart, base, 1, 18)
    coeff = top[:, k + 1] + top[:, k + 4]
    np.testing.assert_allclose(coeff[np.asarray(sh.n) > 3], 0.0, atol=2e-13)
    grid = SphericalGrid(theta=np.linspace(1.0, 179.0, 33), phi=np.linspace(-170.0, 170.0, 33))
    y = np.asarray(sh.scalar_evaluation_array(grid, persist=False))
    t, p = np.radians(grid.theta), np.radians(grid.phi)
    np.testing.assert_allclose(y @ coeff, np.cos(t) ** 2 * np.sin(t) * np.cos(p), atol=1e-13)
    # Integral of x² z^4 over the unit sphere.
    np.testing.assert_allclose((outer - inner) @ (coeff**2), 4 * np.pi / 35, rtol=1e-12)
    assert np.linalg.norm(low[:, k + 1] - top[:, k + 1]) > 0.1


@pytest.mark.parametrize("s", [0.1, (1 + 2j * np.pi) / 60])
def test_driven_cap(chart, s):
    """Check energy, Faraday rows, continuation and recutting."""
    model = assemble(chart, **DRIVE)
    x = solve(model, s)
    values = diagnose(model, x, s)
    assert values["error"] < 2e-12 and values["div"] < 2e-12
    space = model["space"]
    k, m = space["low"].shape
    work = np.zeros(k, complex)
    for leg, K in zip(model["legs"], values["sheet"], strict=True):
        f = leg["foot"]
        E = (f["R"] @ (RI * K)[..., None])[..., 0]
        work += np.einsum("pai,pa,p->i", f["stream"], E, leg["w"] * f["area"])
    z = x["z"]
    voltage = s * MU0 * RI * space["inner_gram"] @ (z[m:] + space["low"] @ z[:m])
    assert np.linalg.norm(voltage + work) < 1e-10 * np.linalg.norm(work)
    grid = SphericalGrid(theta=np.array([21.0, 125.0]), phi=np.array([34.0, 127.0]))
    field = interior_field(space, z, grid)
    assert field.shape == (3, 2) and np.linalg.norm(field) > 0.0
    split = assemble(chart, cut=1.6 * RE, **DRIVE)
    y = solve(split, s)
    np.testing.assert_allclose(
        interior_field(split["space"], y["z"], grid), field, rtol=2e-10, atol=1e-19
    )
    assert max(max(g["error"]) for g in exchange(split, y, s)) < 1e-10


def test_cap_exponential(chart):
    """Independent propagation with all angular modes retained."""
    settings = dict(DRIVE, order=16)
    v = compare(chart, settings, None, periods=[60], cuts=[1.5, 2.5])[60]
    assert v["sheet"] < 0.003
    assert max(c["sheet"] for c in v["split"].values()) < 1e-11


def test_resolve_caps(chart):
    """The vacuum representation must also cover the global modes."""
    with pytest.raises(ValueError, match="Resolve"):
        assemble(chart, cap_modes=2, vacuum_degree=3)
    with pytest.raises(ValueError, match="angular"):
        assemble(chart, max_order=4, degree=3)
