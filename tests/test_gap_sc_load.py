"""Independent limits of the coupled compressional port."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.reduced import discretization
from experiments.gap_native.sc_earth import PROFILES, SPHERE, reflection
from experiments.gap_native.sc_load import boundary, static_return, traces
from experiments.gap_native.sc_return import sheet_return


@pytest.fixture(scope="module")
def aligned():
    """Use the symmetry where axial compression cannot drive shear."""
    opts = discretization(3, 2, 16, 24, 2)
    opts.update(
        rm=8.93e6,
        arc_top=9.57e6,
        plasmapause=None,
        fast_modes=(3, 2),
        vacuum_degree=20,
        flux_modes=(2, 1),
    )
    return assemble(background("dipole", 12), order=0, speed=0, pedersen=5.0, hall=0.0, **opts)


def test_closed_form():
    """With no intervening volume the physical sheet is the port."""
    s = np.array([0.01, 0.01 + 0.2j, 100.0 + 2j])
    c = 8.0e5
    g = reflection(s, 1, PROFILES["BC"])[:, 0]
    for sigma in (0.0, 5.0, 90.0):
        np.testing.assert_allclose(
            static_return(s, RI, c, earth=g, conductance=sigma),
            sheet_return(s, 1, c, sigma, g),
            rtol=1e-9,
        )
    a = 1.5 * RI
    np.testing.assert_allclose(static_return(s, a, c), (2 * c - a * s) / (2 * c + a * s))
    g = (SPHERE / a) ** 3
    tau = a * (1 - g) / (2 + g) / c
    np.testing.assert_allclose(static_return(s, a, c, earth=1), (1 - s * tau) / (1 + s * tau))


@pytest.mark.parametrize("profile", [None, PROFILES["Quebec"]])
def test_sheet_and_rings(aligned, profile):
    """Compare the full solver with the uniform Hall-free solution."""
    a = aligned["space"]["arc_top"]
    c = 1e6
    for s in [0.01 + 0.1j, 1.0e-9 + 0.04j]:
        g = 0.0 if profile is None else reflection(s, 1, profile)[0, 0]
        expected = static_return(s, a, c, earth=g, conductance=5.0)
        value, work, _ = boundary(aligned, s, c, [0, 0, 1], degree=8, profile=profile)
        assert abs(work["residual"]) < 1e-11
        assert abs(work["shear"]) < 1.0e-11
        assert abs(value - expected) < 0.001


def test_passivity(aligned):
    """Check the work of an oblique drive and a paired shear delay."""
    model = aligned
    times = np.full_like(model["legs"][2]["q"], 12.0)
    for s in (0.03, 0.01 + 0.13j, 1e-7 + 1j):
        r, w, state = boundary(
            model, s, 8e5, [0.6, 0, 0.8], profile=PROFILES["BC"], degree=10, delay=times
        )
        assert abs(r) < 1
        assert min(w.values()) > -1e-11
        assert abs(w["residual"]) < 1e-11
        assert np.isfinite(state["z"]).all()
    assert all(freq is not None for _, freq in model["fast"])


def test_reject_invalid_port(aligned):
    """Guard the axis normalization, passive load and input drive."""
    with pytest.raises(ValueError):
        traces(aligned["space"], [1, 0, 1], 4)
    with pytest.raises(ValueError):
        static_return(0.1j, RI, 1e6)
    with pytest.raises(ValueError):
        static_return(0.01, RI, 1e6, conductance=-1)
    with pytest.raises(ValueError):
        boundary(dict(aligned, f=aligned["f"] + 1), 0.01, 1e6, [0, 0, 1])
