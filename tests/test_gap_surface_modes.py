"""Magnetic near-sheet Green functions and a reciprocal field trace."""

import numpy as np
import pytest
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.global_fields import RI, background, interior_field, regular_field
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover, solve
from experiments.gap_native.matched_study import delays, smooth_wave
from experiments.gap_native.surface_modes import current_trace, line_moments, radial_green
from experiments.gap_native.weak_study import COARSE, degree_mask
from kompe import SHBasis, SphericalGrid
from numpy.polynomial import legendre

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_radial_response():
    """The RI Riesz column approaches the analytic decaying field."""
    degree = np.arange(1, 7)
    r = np.linspace(1.0, 3.92, 100)
    u = 1 - 2 * (1 - 1 / r) / (1 - 1 / r[-1])
    p = radial_green(degree, r[-1], 18, 1)
    y = (legendre.legvander(u, 18) @ p)[..., 0]
    np.testing.assert_allclose(y / y[:, :1], r[None, :] ** (-degree[:, None] - 1), atol=1e-10)


def test_line_reciprocity():
    """Check a uniform auxiliary field and a radial dipole shell."""
    basis = SHBasis(2, 0)
    c, w = legendre.leggauss(12)
    theta = np.arccos(c)
    leg = dict(
        theta=np.degrees(theta)[:, None],
        phi=np.zeros((12, 1)),
        weight=w * 2 * np.pi,
        radius=np.ones((12, 1)) * RI,
        area=np.ones((12, 1)),
        length=np.ones((12, 1)) * RI,
    )
    h = np.stack((c, -np.sin(theta), np.zeros_like(c)), axis=1)
    leg["H"] = h[:, None, :, None]
    mean = np.ones((12, 1, 1, 1))
    np.testing.assert_allclose(line_moments(leg, mean, basis).sum(axis=0), 0, atol=1e-14)
    # A radial P1 auxiliary field gives -2 ∫P1² / 4π.
    leg["H"][:, :, 1] = 0
    np.testing.assert_allclose(
        line_moments(leg, mean, basis).sum(axis=0), [[-2 / 3, 0]], atol=1e-14
    )


@pytest.fixture(scope="module")
def chart():
    """Make one chart for the space comparisons."""
    return background("dipole", 12)


def small(chart, **args):
    """Keep source, stream and two-component dynamics fixed."""
    opts = dict(
        grid_options("budget"),
        rows=18,
        degree=3,
        radial=3,
        cells=12,
        order=4,
        speed=0,
        fast_modes=(2, 1),
        sheet_panels=COARSE,
        incoming=smooth_wave,
    )
    opts.update(args)
    return assemble(chart, **opts)


def test_full_radial_subspace_and_restriction(chart):
    """All Green columns span the ordinary high-degree solution."""
    high = small(chart, degree=7)
    low = small(chart)
    tail = small(chart, surface_modes=(7, 4), trace_modes=(16, 4))
    grid = SphericalGrid(theta=np.arange(10.0, 90.0, 10.0), phi=np.arange(0.0, 80.0, 10.0))
    s = (1 + 2j * np.pi) / 10
    system = condense(tail, s, return_time=delays(tail))
    for model, n in [(low, 3), (high, 7)]:
        control = solve(model, s, return_time=delays(model))
        keep = degree_mask(tail["space"], n, len(tail["f"]))
        actual = recover(*system, keep=keep)
        assert keep.sum() == len(model["H"])
        for x, y in zip(actual["current"], control["current"], strict=True):
            assert np.linalg.norm(x - y) < 1e-8 * np.linalg.norm(y)
        np.testing.assert_allclose(
            interior_field(tail["space"], actual["z"], grid),
            interior_field(model["space"], control["z"], grid),
            rtol=1e-8,
            atol=1e-20,
        )
        assert diagnose(tail, actual, s)["error"] < 1e-11
        c = current_trace(tail, actual)
        assert c.shape == tail["space"]["trace_basis"].n.shape
        assert np.isfinite(regular_field(tail["space"]["trace_basis"], c, grid)).all()


def test_sheet_only(chart):
    """Use both cosine and sine modes of the actual sheet."""
    model = small(chart, surface_modes=(6, 2), trace_modes=(12, 4))
    space = model["space"]
    z = np.zeros(len(model["H"]))
    z[-len(model["f"]) :] = np.random.default_rng(570).standard_normal(len(model["f"]))
    currents = [np.zeros_like(leg["f"]) for leg in model["legs"]]
    actual = current_trace(model, dict(z=z, current=currents))
    basis = space["interior_basis"]
    n = np.asarray(basis.n)
    mask = (n <= 12) & (np.asarray(basis.m) <= 4)
    chi = space["stream_projection"] @ z[-len(model["f"]) :]
    np.testing.assert_allclose(actual, ((n + 1) / (2 * n + 1) * chi)[mask], atol=1e-15)


def test_invalid_subspaces(chart):
    """Reject overlapping or unresolved modes."""
    for args in [
        dict(surface_modes=(3, 1)),
        dict(surface_modes=(5, 5)),
        dict(trace_modes=(10, 6)),
        dict(trace_modes=(40, 2)),
    ]:
        with pytest.raises(ValueError):
            small(chart, **args)


def test_reciprocity_in_resolved_band():
    """For n+1 ≤ radial, the exact exterior test is in the volume space.

    Its trace must agree with the current integral up to midpoint
    quadrature on the legs. Halving the cell size should quarter the
    residual without changing the spherical or line trial spaces.
    """
    from experiments.gap_native.global_fields import interior_coefficients

    chart = background("dipole", 4)
    s = (1 + 2j * np.pi) / 10
    errors = []
    for cells in (24, 48):
        model = small(
            chart,
            rows=24,
            degree=5,
            max_order=1,
            radial=6,
            cells=cells,
            order=6,
            flux_modes=(2, 1),
            vacuum_degree=24,
            fast_modes=None,
            trace_modes=(5, 1),
        )
        solution = solve(model, s, return_time=delays(model))
        space = model["space"]
        basis = space["interior_basis"]
        keep = (np.asarray(basis.n) <= 5) & (np.asarray(basis.m) <= 1)
        trial = interior_coefficients(space, solution["z"])[keep]
        trace = current_trace(model, solution)
        errors.append(np.linalg.norm(trial - trace) / np.linalg.norm(trace))
    assert 3.8 < errors[0] / errors[1] < 4.2
    assert errors[1] < 0.003
