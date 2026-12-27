"""Analytic profiles for the GAMERA closed-ray extraction."""

import h5py
import numpy as np
import pytest
from experiments.gap_native import mage_return_paths as paths
from scipy.constants import mu_0

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


class Dipole:
    """Uniform mass per volume, fixed flow antiparallel to B."""

    re = 6378.1e3
    moment = -30000.0

    def values(self, p, full=False):
        """Return nT, particles per cm³, nPa and km/s."""
        r = paths.norm(p)[:, None]
        b = self.moment / r**3 * (3 * p[:, 2, None] * p / r**2 - [0, 0, 1])
        if not full:
            return b
        return np.column_stack(
            (b, np.ones(len(p)), np.full(len(p), 0.25), -100 * b / paths.norm(b)[:, None])
        )


def test_dipole_profiles():
    """Resolve dipole length, aperture, flow and flight time."""
    field = Dipole()
    lat = np.array([10.0, 30.0, 52.5])
    rays = paths.profiles(field, lat, np.array([20.0, 90.0, 175.0]), ds=0.002)
    assert rays["valid"].all()
    xyz = rays["xyz_m"]
    np.testing.assert_allclose(paths.norm(xyz[:, [0, -1]]), field.re * paths.RC)
    np.testing.assert_allclose(rays["width_m"], paths.norm(xyz[:, :, :2]), rtol=6e-7)
    np.testing.assert_allclose(rays["u_parallel_m_s"], 100e3)
    np.testing.assert_allclose(rays["u_perp_m_s"], 0, atol=1e-10)
    np.testing.assert_allclose(rays["pressure_Pa"], 0.25e-9, atol=0)
    np.testing.assert_allclose(rays["rho_kg_m3"], 1e6 * paths.MASS, atol=0)
    # x = sin(latitude), r = L (1-x²) and ds/dx = L sqrt(1+3x²).
    a = np.sin(np.radians(lat))
    L = paths.RC / (1 - a**2)
    length = L * field.re * (a * np.sqrt(1 + 3 * a**2) + np.arcsinh(np.sqrt(3) * a) / np.sqrt(3))
    np.testing.assert_allclose(rays["s_m"][:, -1], length, rtol=2e-5)
    speed = abs(field.moment) * 1e-9 / np.sqrt(mu_0 * paths.MASS * 1e6)
    expected = 2 * field.re * L**4 / speed * (a - a**3 + 3 * a**5 / 5 - a**7 / 7)
    time = np.trapezoid(1 / rays["va_m_s"], rays["s_m"], axis=1)
    np.testing.assert_allclose(time, expected, rtol=3e-5)


def test_no_implied_return_at_trace_limit():
    """Long dipole arc outside the tracing volume remains unknown."""
    field = Dipole()
    result = paths.profiles(field, np.array([80.0]), np.array([30.0]))
    assert result["status"][0] == "beyond_limit"
    assert not result["valid"][0]
    assert np.isnan(result["s_m"]).all()
    assert np.isnan(result["width_m"]).all()


def test_native_conjugate_screen(tmp_path):
    """Distinguish the coupled interior, edge, and open flags."""
    field = Dipole()
    field.time = 10.0
    latitude = 30.0
    lon = np.array([0.001, 120.0, 240.0, 359.999])
    rays = paths.profiles(field, np.full_like(lon, latitude), lon, ds=0.002)
    ratio = np.sqrt(6.5e6 / (field.re * paths.RC))
    south = -np.degrees(np.arccos(ratio * np.cos(np.radians(latitude))))
    phi, theta = np.meshgrid(np.linspace(0, 2 * np.pi, 359), [0, np.pi / 2], indexing="ij")
    flags = -np.ones_like(phi)
    flags[120, 0] = 0
    flags[239, 0] = 1
    with h5py.File(tmp_path / "msphere.mhdrcm.h5", "w") as f:
        g = f.create_group("Step#1")
        g.attrs["time"] = field.time
        g["aloct"] = phi
        g["colat"] = theta
        g["IOpen"] = flags
        g["toMHD"] = flags == -1
        g["latc"] = np.full_like(phi, south)
        g["lonc"] = np.degrees(phi)
        g["Nmhd"] = np.ones_like(phi)
        g["Npsph"] = np.full_like(phi, 2)
    coupled = paths.check_mapping(tmp_path, 1, field, rays)
    np.testing.assert_array_equal(coupled, [True, False, False, True])
    np.testing.assert_array_equal(rays["open_flags"], [0, 0, 1, 0])
    error = rays["conjugate_error_deg"]
    assert np.isnan(error[2])
    assert (error[[0, 1, 3]] < 0.002).all()
    np.testing.assert_allclose(rays["nmhd_m3"], 1e6)
    np.testing.assert_allclose(rays["npsph_m3"], 2e6)
