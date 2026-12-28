"""Physical checks for the archived auroral concentration study."""

import numpy as np
import pytest
from experiments.gap_native.sc_aurora import (
    MIX_RADIUS,
    contrast,
    pair_frame,
    ribbon,
    section,
    transport,
)
from experiments.gap_native.sc_earth import PROFILES, induced
from experiments.gap_native.sc_ground import ground_rows
from experiments.gap_native.sc_native import native_ground
from kompe.constants import MU0


def test_transport_and_common_gain():
    """Meridional unit vectors agree after transport."""
    u, _, ned = pair_frame(np.array([[30.0, 70.0], [35.0, 35.0], [0.0, 0.0]]))
    north = np.cross(u, ned[:, 1])
    data = (ned @ north[..., None]) * np.array([1.0, 2.0])[:, None, None]
    moved = transport(u, ned, data)
    np.testing.assert_allclose(moved[1], 2 * moved[0], atol=1e-14)
    assert contrast(moved) == pytest.approx(2 / 3)
    assert contrast(3 * moved) == pytest.approx(2 / 3)


def test_uniform_field_current():
    """Check a uniform field using a magnetized sphere."""
    coords = np.array([[0.0, 0.0], [-1.0, 1.0], [0.0, 0.0]])
    br = np.zeros((3, 4))
    br[0] = 100.0
    rows, _ = ground_rows(coords, degree=1, vertical=True)
    data = section(coords, {1: rows @ br}, br, limit=1)
    K = 1.5e-7 / MU0 * np.cos(data["km"] / MIX_RADIUS)
    np.testing.assert_allclose(data["current"], K, rtol=1.0e-7)
    np.testing.assert_allclose(data["projections"][1], 100.0, atol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 50.0, 110.0, 250.0])
def test_joint_ribbon_maximum(offset):
    """Compare the two-site envelope to direct Biot-Savart searches."""
    x = np.arange(-600, 601, 10.0)
    K = np.cos(x / 200.0) * 0.1
    h = 141.0
    sites = np.array([-offset, offset]) + 7

    def field(x):
        return sum(400 * h / (h * h + (x - y) ** 2) for y in sites)

    d = ribbon(x, K, h, sites, shift=120)
    best = field(x[:, None] + np.linspace(-120, 120, 2401)).max(axis=1)
    np.testing.assert_allclose(
        d["nT_per_kA"], field(np.linspace(-400, 400, 80001)).max(), rtol=1e-8
    )
    np.testing.assert_allclose(d["shifted"], np.trapezoid(best * np.maximum(K, 0), x), rtol=2e-7)
    assert d["original"] <= d["shifted"] <= d["unlimited"]


def test_degree_control(tmp_path):
    """Recover a resolved zonal harmonic above the replay cutoff."""
    from experiments.gap_native.sc_earth import RE
    from scipy.special import eval_legendre

    h5py = pytest.importorskip("h5py")
    phi, theta = np.radians(np.mgrid[0.25:360:0.5, 179.75:0:-0.5])
    path = tmp_path / "test.h5"
    with h5py.File(path, "w") as f:
        f.attrs.update(CoordinatesID=np.bytes_("GEO"), Re=RE / 1000)
        f["Radcc"] = np.ones_like(theta)[None]
        f["Thetacc"] = theta[None]
        f["Phicc"] = phi[None]
        for j in range(2):
            g = f.create_group(f"Step#{j}")
            g.attrs.update(time=66000 + 10 * j, MJD=55858 + (66000 + 10 * j) / 86400)
            g["dBr"] = j * eval_legendre(60, np.cos(theta))[None]
            g["dBt"] = g["dBp"] = np.zeros_like(theta)[None]
    data = native_ground(path, np.zeros((3, 1)), degree=60)
    target = np.zeros_like(data["br"])
    target[1, 60 * 61 // 2 - 1] = 1
    np.testing.assert_allclose(data["br"], target, atol=2e-13)
    _, image = induced(data, PROFILES["BC"], degree=60)
    assert image[-1, 60 * 61 // 2 - 1] < 0
    with pytest.raises(ValueError):
        induced(data, PROFILES["BC"])
