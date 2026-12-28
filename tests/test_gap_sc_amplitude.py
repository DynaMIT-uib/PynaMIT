"""Test layered Earth induction and native GEO field recovery."""

import numpy as np
import pytest
from experiments.gap_native.sc_earth import PROFILES, SPHERE, induced, reflection
from experiments.gap_native.sc_ground import ground_rows
from experiments.gap_native.sc_native import RE, native_ground
from kompe import SHBasis
from kompe.constants import MU0


def test_chimp_geo_projection(tmp_path):
    """Check phase, radius and NED signs for degrees one and two."""
    h5py = pytest.importorskip("h5py")
    r0 = 6378100.0
    phi, theta = np.radians(np.mgrid[0.25:360:0.5, 179.75:0:-0.5])
    c, s = np.cos(theta), np.sin(theta)
    h = 2 * np.cos(phi) + 3 * np.sin(phi)
    path = tmp_path / "calcdb.h5"
    with h5py.File(path, "w") as f:
        f.attrs.update(CoordinatesID=np.bytes_("GEO"), Re=r0 / 1000)
        f["Radcc"] = np.ones_like(c)[None]
        f["Thetacc"] = theta[None]
        f["Phicc"] = phi[None]
        for i in range(2):
            g = f.create_group(f"Step#{i}")
            g.attrs.update(time=66000 + 10 * i, MJD=55858 + (66000 + 10 * i) / 86400)
            g["dBr"] = (h * s + c + 2 * (3 * c**2 - 1))[None] * i
            g["dBt"] = (h * c - s - 6 * s * c)[None] * i
            g["dBp"] = (3 * np.cos(phi) - 2 * np.sin(phi))[None] * i
    coords = np.array([[0, 0], [0, -90], [0, 0]])
    data = native_ground(path, coords)
    np.testing.assert_array_equal(data["times"], [1200, 1210])
    np.testing.assert_allclose(data["xyz"][..., 1], [[1, 3, 0], [1, 2, 5]], atol=2e-4)
    target = np.zeros_like(data["br"])
    target[1, [0, 1, np.size(SHBasis(48, 48).cosine_degree), 2]] = [1, 2, 3, 4 * RE / r0]
    np.testing.assert_allclose(data["br"], target, atol=1e-12)


def test_uniform_conductor_and_split_layers():
    """Check a uniform sphere with fictitious interfaces."""
    s = np.array([0.009, 0.01 + 0.03j, 0.01 + 0.3j, 18.0])
    rho = 1000
    x = SPHERE * np.sqrt(MU0 * s / rho)
    expected = 1 - 3 / (x * np.tanh(x)) + 3 / x**2
    g = reflection(s, 48, ([0], [rho]))
    np.testing.assert_allclose(g[:, 0], expected, rtol=2e-13)
    split = reflection(s, 48, ([0, 10, 30, 600], [rho] * 4))
    np.testing.assert_allclose(split, g, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("profile", PROFILES.values())
def test_passive_image(profile):
    """An excluded perfect image leaves a positive-real remainder."""
    s = 0.008 + 1j * np.geomspace(0.001, 10, 100)
    g = reflection(s, 48, profile)
    assert np.all(abs(g) < 1)
    assert np.all((s[:, None] * (1 - g)).real > 0)
    np.testing.assert_allclose(reflection(s.conj(), 48, profile), g.conj())
    with pytest.raises(ValueError):
        reflection(s, 48, ([0, 20], [100, 0]))


def test_constant_field_has_no_image():
    """A steady prehistory contributes no secondary field."""
    times = np.arange(1500, 2101, 10)
    run = dict(times=times, br=np.ones((len(times), 2400)))
    _, y = induced(run, PROFILES["BC"])
    np.testing.assert_array_equal(y, 0)


def test_perfect_image_signs():
    """Equator and pole for a uniform northward external field."""
    coords = np.array([[0.0, 90.0], [0.0, 30.0], [0.0, 0.0]])
    regular, _ = ground_rows(coords, vertical=True)
    image, _ = ground_rows(coords, SPHERE, vertical=True)
    np.testing.assert_allclose(regular[..., 0], [[1, 0, 0], [0, 0, -1]], atol=1e-10)
    radii = np.array([6378137.0, 6378137.0 * (1 - 1 / 298.257223563)])
    equator, pole = (SPHERE / radii) ** 3
    np.testing.assert_allclose(
        image[..., 0], [[1 + equator / 2, 0, 0], [0, 0, pole - 1]], atol=1e-10
    )
