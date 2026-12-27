"""Mass, coordinates and join conditions on an inertial lower leg."""

import h5py
import numpy as np
import pytest
from experiments.gap_native.boris_density import AMU_CM3
from experiments.gap_native.boris_density import mass_density as image_density
from experiments.gap_native.lower_density import (
    JOIN_RE,
    OPEN_REFERENCE_RE,
    RE_M,
    mass_density,
    open_density,
    tie_density,
    tie_snapshot,
)
from scipy.constants import atomic_mass

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_chapman_layer_and_join():
    """Check the added oxygen mass and unchanged reference profile."""
    L = np.array([1.6, 2.0, 4.0])
    r = np.array([1.32, 1.5, 1.6])[:, None]
    for case, peak, n in (("day", 300e3, 1e12), ("night", 350e3, 2e11)):
        np.testing.assert_array_equal(mass_density(L, r, case=case), image_density(L, r))
        below = mass_density(L, JOIN_RE - 1e-10, case=case)
        np.testing.assert_allclose(below, image_density(L, JOIN_RE), atol=0, rtol=2e-9)
        rp = 1 + peak / RE_M
        oxygen = 16 * atomic_mass * n
        assert open_density(rp, case=case) == pytest.approx(
            oxygen + 10 * AMU_CM3 * (OPEN_REFERENCE_RE / rp) ** 3, rel=1e-11, abs=0
        )
    assert open_density(OPEN_REFERENCE_RE) == pytest.approx(10 * AMU_CM3, rel=1e-10, abs=0)
    with pytest.raises(ValueError):
        mass_density(1.3, 1.1)
    assert mass_density(1.3, 1.1, short=True) == mass_density(1.6, 1.1)
    with pytest.raises(ValueError):
        open_density(3.1)


@pytest.fixture
def archive(tmp_path):
    """Create staggered geographic columns with a padded top row."""
    path = tmp_path / "tie.nc"
    shape = (1, 4, 2, 4)
    with h5py.File(path, "w") as f:

        def write(key, x, unit):
            f.create_dataset(key, data=x).attrs["units"] = np.bytes_(unit)

        write("lat", [-45.0, 45.0], "degrees_north")
        write("lon", [-180.0, -90.0, 0.0, 90.0], "degrees_east")
        f["ilev"] = np.arange(4, dtype=float)
        f["lev"] = f["ilev"][:] + 0.5
        z = np.array([60.0, 140.0, 300.0, 700.0]) * 1e5
        write("ZG", np.broadcast_to(z[:, None, None], shape), "cm")
        factor = np.arange(1, 9).reshape(2, 4)
        ne = np.array([100.0, 200.0, 300.0, 400.0])
        op = np.array([50.0, 260.0, 300.0, 1e36])
        write("NE", np.broadcast_to(ne[:, None, None] * factor, shape), "cm-3")
        write("OP", np.broadcast_to(op[:, None, None] * factor, shape), "cm-3")
    return path


def test_tie_staggering_and_coordinates(archive):
    """Reconstruct SI mass, including the longitude seam and pole."""
    snapshot = tie_snapshot(archive)
    theta = np.array([45.0, 135.0, 0.0])
    phi = np.array([180.0, -90.0, 1.0])
    heights = np.array([100.0, 220.0, 500.0]) * 1e3
    r = np.broadcast_to(1 + heights / RE_M, (3, 3))
    values = tie_density(snapshot, theta, phi, r)
    # The middle level has OP > NE after centering. Cap OP at NE.
    expected = np.array([16 * 50 + 30 * 100, 16 * 250, 16 * 300 + 30 * 50]) * AMU_CM3
    np.testing.assert_allclose(
        values, expected * np.array([5, 2, 6.5])[:, None], rtol=1e-12, atol=0
    )
    nodes = tie_density(snapshot, np.full((1, 3), 45.0), np.array([[180.0, 225.0, 270.0]]), r[:1])
    np.testing.assert_allclose(nodes, expected[None, :] * [5, 5.5, 6], rtol=1e-12, atol=0)


def test_tie_bridge(archive):
    """Verify the interpolation law at both physical boundaries."""
    snapshot = tie_snapshot(archive, residual_amu=16)
    start = 1 + 500e3 / RE_M
    r = np.array([[start, start + 1e-10, JOIN_RE - 1e-10, JOIN_RE, 1.5, 2.0]])
    rho = tie_density(snapshot, [45.0], [0.0], r, L=[2.0])
    np.testing.assert_allclose(rho[0, 3:], image_density(2.0, r[0, 3:]), rtol=1e-14, atol=0)
    assert rho[0, 0] == pytest.approx(350 * 16 * 7 * AMU_CM3, abs=0, rel=1e-12)
    np.testing.assert_allclose(rho[0, [0, 2]], rho[0, [1, 3]], rtol=2e-8, atol=0)
    with pytest.raises(ValueError):
        tie_density(snapshot, [0.0], [20.0], r, L=1.9)
    with pytest.raises(ValueError):
        tie_density(snapshot, [0.0], [20.0], r, scale_m=np.nan)
    with h5py.File(archive, "a") as f:
        f["NE"].attrs["units"] = np.bytes_("m-3")
    with pytest.raises(ValueError, match="NE"):
        tie_snapshot(archive)
