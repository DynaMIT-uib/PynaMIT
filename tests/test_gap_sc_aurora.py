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


def test_cap_split_and_scale_ambiguity(monkeypatch):
    """Reciprocal rescaling preserves both magnetic moments."""
    from experiments.gap_native import sc_aurora

    rng = np.random.default_rng(28)
    shape = (4, 2, 5, 360)
    theta = np.linspace(0.1, 0.6, shape[2])
    p, h = rng.uniform(1, 5, size=(2, *shape))
    et, ep = rng.normal(scale=0.01, size=(2, *shape))
    a = np.arange(1, 5)[:, None, None, None]

    def spectra(p, h, et, ep):
        monkeypatch.setattr(sc_aurora, "cap_fields", lambda _: (theta, p, h, et, ep))
        return sc_aurora.cap_spectra(None, 6, split=True, reference=1)

    original = spectra(p, h, et, ep)
    scaled = spectra(p / a, h / a, et * a, ep * a)
    for label in ("Hall", "Pedersen"):
        np.testing.assert_allclose(scaled[label], original[label], atol=1e-13)
    assert np.linalg.norm(scaled["frozen"] - original["frozen"]) > 0.1
    for x in (original, scaled):
        np.testing.assert_allclose(
            x["frozen"] + x["conductance"] + x["mixed"], x["Hall"] + x["Pedersen"], atol=1e-13
        )
        for label in ("conductance", "mixed"):
            np.testing.assert_array_equal(x[label][1], 0)
    steady = spectra(p, h, np.broadcast_to(et[1], shape), np.broadcast_to(ep[1], shape))
    np.testing.assert_array_equal(steady["mixed"], 0)
    np.testing.assert_allclose(steady["conductance"], original["conductance"], atol=1e-13)


def test_scale_caps(monkeypatch):
    """Separate the multipliers and taper in both hemispheres."""
    from experiments.gap_native import sc_attribution as attr

    monkeypatch.setattr(attr, "_geographic_grid_in_sm", lambda lat, lon, _: (lat, lon))

    def sheet(theta, phi):
        return np.ones_like(theta), np.full_like(theta, 2.0)

    scaled = attr.scale_caps(sheet, 4, 0.5)
    theta = np.array([0.0, 25.0, 30.0, 35.0, 90.0, 150.0, 180.0])
    p, h = scaled(theta, theta * 0)
    np.testing.assert_allclose(p, [4, 4, 2.5, 1, 1, 2.5, 4])
    np.testing.assert_allclose(h, [1, 1, 1.5, 2, 2, 1.5, 1])
    with pytest.raises(ValueError):
        attr.scale_caps(sheet, 0, 1)


def test_pfisr_species_mobility():
    """One ion at unit magnetization and magnetized electrons."""
    from experiments.gap_native.sc_pfisr import conductivity
    from scipy.constants import atomic_mass, e

    ne = np.array([1e11])
    field = np.array([5e-5])
    mass = np.array([30.0])
    fit = np.zeros((1, 2, 4))
    fit[..., 0] = 1
    fit[0, 0, 2] = e * field[0] / (mass[0] * atomic_mass)
    value = conductivity(ne, field, mass, fit)
    np.testing.assert_allclose(value, [[0.5, 0.5]] * (ne * e / field))
    fit[0, 0, 2] = 0
    np.testing.assert_array_equal(conductivity(ne, field, mass, fit), 0)


def test_pfisr_sampling():
    """Honor gate masks, common layer bounds and the model clock."""
    from experiments.gap_native.sc_pfisr import START, _average, _columns

    h = np.array([[100.0, 120.0, 146.0], [99.0, 110.0, 147.0]]) * 1e3
    mask = np.array([[True, True, True], [True, False, True]])
    sigma = np.column_stack((np.ones(mask.sum()), h[mask] / 1e3))
    np.testing.assert_allclose(_columns(h, mask, sigma), np.array([[1.0, 123.5]] * 2) * 43e3)
    t = np.arange(0, 60, 10)
    assert _average(t, 2 * t, START + np.array([47, 83]), 45) == pytest.approx(40)
