"""Open flux, Faraday work and energy on a shaped upper surface."""

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, polar_cap_flux
from pynamit.geomagnetism.open_flux import last_returning_apex, open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_alfven import gap_hemispheric_load
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_inductance import gap_upper_sheet_work
from pynamit.simulation.electrodynamics.gap_shape import (
    _launch_geometry,
    lobe_directions,
    match_gap_field,
    shaped_boundary_forcing,
    shaped_boundary_voltage,
    shaped_gap_boundary,
    shaped_sheet_work,
    tube_shear_form,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI = EARTH_RADIUS_M + 110e3
RM = RI / np.cos(np.deg2rad(70.0)) ** 2
LON = np.arange(40) * 9.0


def surface(field, amplitude, radiation="launch", magnetic_return="lobes"):
    """Deform the fixed-radius flux and retain its integral."""
    q = open_flux_per_longitude(field, RM, LON)
    scale = 1 + amplitude * np.cos(np.radians(LON))
    q *= scale / np.average(scale, weights=q)
    items = gap_current_items(2, 2, 3, cap_profile="primitive")
    return shaped_gap_boundary(
        field,
        items,
        RI,
        q,
        SHBasis(6, 6),
        alfven_speed=1e6,
        rows=20,
        load_degree=8,
        load_order=3,
        radiation=radiation,
        magnetic_return=magnetic_return,
    )


def _rim_cancellation(boundary):
    """Check the grazing cancellation of dI_k and W_k."""
    top = boundary["upper"]
    surface = top["surface"]
    radius = surface["rim_radius"]
    rim = surface["rim_position"] / radius[:, None]
    phi = np.arctan2(rim[:, 1], rim[:, 0])
    grid = SphericalGrid(theta=np.degrees(np.arccos(rim[:, 2])), phi=np.degrees(phi) % 360)
    basis = boundary["magnetic"]["basis"]
    east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    south = np.cross(east, rim)
    ts = np.asarray(basis.scalar_evaluation_array(grid, gradient_component="phi"))
    te = -np.asarray(basis.scalar_evaluation_array(grid, gradient_component="theta"))
    ref = (top["radius"] / radius[:, None]) ** np.asarray(basis.n)
    unit = surface["position"] / surface["radius"][:, None]
    delta = unit.reshape(2, -1, len(phi), 3) - rim
    linear = ref * (
        (delta * east).sum(axis=-1)[..., None] * te + (delta * south).sum(axis=-1)[..., None] * ts
    )
    path = boundary["line"].reshape(linear.shape)
    path = path - boundary["rim_line"].reshape(2, 1, len(phi), -1)
    # Inspect both sides of the fold. Since the tangent term is
    # first order, the relative remainder should vanish linearly.
    for side in range(2):
        a = linear[side, :3].reshape(3, -1)
        b = path[side, :3].reshape(3, -1)
        rel = np.linalg.norm(a + b, axis=1) / np.linalg.norm(a, axis=1)
        assert rel[0] < 0.03
        assert rel[2] > 8 * rel[0]


def test_flux_shape_and_orientation():
    """Check the analytic dipole cut and its normal flux."""
    field = MainField(B0=30e-6)
    q = open_flux_per_longitude(field, RM, LON)
    assert np.mean(q) * 2 * np.pi == pytest.approx(polar_cap_flux(field, RM), rel=1e-13)
    for invalid in (0.0, -1.0, np.inf, 1e15):
        with pytest.raises(ValueError):
            last_returning_apex(field, RI, invalid, LON)
    b = surface(field, 0.2)
    _rim_cancellation(b)
    top = b["upper"]
    s = top["surface"]
    theta = np.radians(top["grid"].theta)
    rim = RM / (1 + 0.2 * np.cos(np.radians(LON)))
    np.testing.assert_allclose(s["rim_radius"], rim, rtol=1e-13)
    R = top["radius"] + (np.tile(rim, 40) - top["radius"]) * np.sin(theta) ** 2
    np.testing.assert_allclose(s["radius"], R, rtol=1e-13)
    assert top["flux_defect"] < 1e-6
    assert np.sum(top["solid_angle"]) == pytest.approx(4 * np.pi, rel=1e-10)
    # Stokes' theorem on the northern cap. The line integral needs
    # no radial component even where the rim changes radius.
    use = top["branch"] > 0
    mag = b["magnetic"]
    integral = top["solid_angle"][use] @ mag["flux"][use]
    basis = mag["basis"]
    grid = SphericalGrid(theta=np.full_like(LON, 90), phi=LON)
    east = -np.asarray(basis.scalar_evaluation_array(grid, gradient_component="theta"))
    weight = (top["radius"] / rim[:, None]) ** np.asarray(basis.n)
    np.testing.assert_allclose(integral, 2 * np.pi * (east * weight).mean(axis=0), atol=2e-8)


def test_spherical_sheet_work():
    """Compare all self and mutual terms to the original routine."""
    b = surface(MainField(B0=30e-6), 0.0)
    mag = b["magnetic"]
    k = np.asarray(mag["basis"].n)
    rng = np.random.default_rng(75)
    c, m = rng.normal(size=(2, 8, len(k)))
    h, delta = shaped_sheet_work(mag, c, m)
    old, dc = gap_upper_sheet_work(k, 4 * np.pi / (2 * k + 1), c / RM, m / RM, RM)
    np.testing.assert_allclose(h, old, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(delta, dc * RM, rtol=1e-11, atol=1e-12)


def test_igrf_sector_flux():
    """Both footprints use the same tube decision and flux measure."""
    from experiments.gap_native.fixed_igrf import FixedIGRF

    field = TracedMainField(FixedIGRF(110), RI)
    q = open_flux_per_longitude(field, RM, LON)
    assert np.mean(q) * 2 * np.pi == pytest.approx(polar_cap_flux(field, RM), rel=1e-10)
    np.testing.assert_allclose(last_returning_apex(field, RI, q, LON), RM, rtol=1e-10)
    b = surface(field, 0.2)
    _rim_cancellation(b)
    top = b["upper"]
    cut = top["surface"]["rim_radius"]
    flux = top["field"][0] * top["area"]
    sectors = flux.reshape(2, -1, len(LON)).sum(axis=1) * len(LON) / (2 * np.pi)
    np.testing.assert_allclose(sectors[0], -sectors[1], rtol=1e-12)
    np.testing.assert_allclose(sectors[0], open_flux_per_longitude(field, cut, LON), rtol=1e-10)
    assert top["flux_defect"] < 1e-4
    assert b["magnetic"]["reciprocity_defect"] < 1e-6


def test_particular_solution_independence():
    """Adding a uniform curl-free field cannot change the solution."""
    b = surface(MainField(B0=30e-6), 0.2)
    top = b["upper"]
    field = np.broadcast_to(np.eye(3), (len(top["area"]), 3, 3))
    volume = top["solid_angle"] @ top["surface"]["radius"] ** 3 / 3
    H = np.eye(3) * volume / MU0
    mag = b["magnetic"]
    match = match_gap_field(b, field, H, np.zeros((3, len(mag["G"]))))
    assert np.linalg.norm(match["H"]) / np.linalg.norm(H) < 1e-10
    assert np.linalg.norm(match["C"]) / RM**2 < 1e-9
    M = np.random.default_rng(14).normal(size=(3, len(mag["G"])))
    h, c = shaped_sheet_work(mag, np.zeros_like(M), M)
    result = match_gap_field(b, np.zeros_like(field), np.zeros_like(H), M)
    np.testing.assert_allclose(result["H"], h, rtol=1e-12)
    np.testing.assert_allclose(result["C"].T, c, rtol=1e-12)
    np.testing.assert_allclose(result["F"], M, rtol=1e-12)


@pytest.mark.parametrize(
    ("radiation", "magnetic_return"),
    [("launch", "lobes"), ("asymptote", "lobes"), ("launch", "shear")],
)
def test_voltage_and_load_work(radiation, magnetic_return):
    """Compare scalar and Faraday work with raw circuit work."""
    b = surface(MainField(B0=30e-6), 0.2, radiation, magnetic_return)
    top, load = b["upper"], b["load"]
    rng = np.random.default_rng(83)
    y = b["Q"] @ rng.normal(size=b["Q"].shape[1])
    y /= np.linalg.norm(load["J"] @ y)
    rate = rng.normal(size=len(b["magnetic"]["G"]))
    g = np.zeros(len(load["K"]))
    g[0] = 1.0
    v = shaped_boundary_voltage(b, y, rate, reference=g)
    j = y @ top["jr"] * top["area"]
    rim = y @ top["edge_current"] * top["sheet_weight"]
    for sign in (1, -1):
        net = j[top["branch"] == sign].sum() + rim[top["sheet_branch"] == sign].sum()
        assert abs(net) < 1e-11
    power = j @ v["phi"] + rim @ v["rim"] - y @ b["moments"] @ rate
    expected = y @ load["D"] @ y - y @ shaped_boundary_forcing(b, g)
    assert power == pytest.approx(expected, abs=2e-11)
    incoming = 0.5 * g
    outgoing = v["coefficients"] - incoming
    waves = outgoing @ load["K"] @ outgoing - incoming @ load["K"] @ incoming
    assert power == pytest.approx(waves, abs=2e-11)
    assert np.max(abs(top["neutral_edge_tests"] @ v["rim"])) < 1e-11
    g[-1] = 1.0
    with pytest.raises(ValueError, match="common resolved"):
        shaped_boundary_forcing(b, g)


def test_dipole_shear_sections():
    """Check both metrics against closed forms at every latitude."""
    top = surface(MainField(B0=30e-6), 0.0)["upper"]
    s = top["surface"]
    arc = _launch_geometry(MainField(B0=30e-6), top)
    end = lobe_directions(arc)
    t = top["tau"]
    np.testing.assert_allclose(end[:, 2], top["branch"] * t**2, atol=1e-13)
    # For u=tau², dA_label=dtau dphi. The coefficient of the
    # squared south derivative is F(u)/(2 tau (1-u)).
    for position, axis, a in [
        (s["position"], arc[1], np.sqrt(1 + 3 * t**2)),
        (end, end, 1 + t**2),
    ]:
        measured = tube_shear_form(s, position, axis, 1e6)
        scale = np.tile(s["label_weight"].ravel(), 2) / (1e6 * MU0)
        expected = np.zeros_like(measured)
        expected[:, 0, 0] = a / (2 * t)
        expected[:, 1, 1] = 2 * t / a
        np.testing.assert_allclose(measured / scale[:, None, None], expected, rtol=3e-8, atol=1e-8)
    with pytest.raises(ValueError, match="orientation"):
        tube_shear_form(s, end, -end, 1e6)


def test_metric_invariance_and_path_work():
    """Keep the magnetic path and test scale invariance of radiation."""
    field = MainField(B0=30e-6)
    near = surface(field, 0.22)
    far = surface(field, 0.22, "asymptote")
    np.testing.assert_array_equal(near["moments"], far["moments"])
    np.testing.assert_array_equal(near["line"], far["line"])
    K0 = near["load"]["K"]
    K1 = far["load"]["K"]
    assert np.linalg.eigvalsh(K1)[0] > 0
    assert np.linalg.norm(K0 - K1) > 0.01 * np.linalg.norm(K0)
    end = lobe_directions(_launch_geometry(field, near["upper"]))
    s = near["upper"]["surface"]
    a = tube_shear_form(s, end, end, 1e6)
    b = tube_shear_form(s, 3 * end, end, 2e6)
    np.testing.assert_allclose(2 * b, a, rtol=2e-9, atol=2e-12)
    with pytest.raises(ValueError, match="radiation"):
        surface(field, 0.0, "other")


def test_passive_tube_form():
    """Reject even one active or asymmetric cell and mixed loads."""
    top = surface(MainField(B0=30e-6), 0.22)["upper"]
    forms = np.tile(np.eye(2), (top["tau"].size, 1, 1))
    with pytest.raises(ValueError, match="only the transported"):
        gap_hemispheric_load(top, 1e-16, tube_form=forms)
    with pytest.raises(ValueError, match="per crossing"):
        gap_hemispheric_load(top, None, tube_form=forms[:-1])
    for cell in (np.diag([1, -1]), [[1, 0.1], [0, 1]], np.diag([0, 1]), np.diag([np.nan, 1])):
        forms[0] = cell
        with pytest.raises(ValueError, match="symmetric positive definite"):
            gap_hemispheric_load(top, None, tube_form=forms)


def test_local_shear_fourier_limit():
    """Recover the oblique half-space port, including its phase."""
    from pynamit.simulation.electrodynamics.alfven import quasistatic_half_space_response_operators
    from pynamit.simulation.electrodynamics.gap_shear import shear_trace

    for normal, a in ((1.0, 0.0), (0.8, 0.0), (0.6, 0.2), (0.05, -0.8)):
        d = np.sqrt(1 - normal**2 - a**2)
        t = np.array([normal, a, d])
        q = 2.5e-6
        grad = np.array([1j * q, 0.0])
        K, h = shear_trace(t[:, None], grad[:, None, None])
        K = K[:, 0, 0]
        current = 1j * q * K[0]
        # For exp(i q x), a potential field with normal h has H_x=-i h.
        port = (K - np.array([0, 1j * h.item()])) / current
        np.testing.assert_allclose(port, [-1j / q, d / (q * (normal + 1j * a))], atol=1e-10)
        for sign in [-1, 1]:
            field = sign * np.roll(t, -1) * 3e-5
            speed = 1e6
            density = (3e-5 / speed) ** 2 / MU0
            _, exact = quasistatic_half_space_response_operators(field, density, [q, 0.0])
            wave = np.outer(port, port.conj()) * current / (MU0 * speed)
            np.testing.assert_allclose(wave, np.asarray(exact.to_matrix()), atol=2e-13)


def test_dipole_normal_shear_moment():
    """Check a signed spherical moment by an elementary integral."""
    b = surface(MainField(B0=30e-6), 0.0, magnetic_return="shear")
    top = b["upper"]
    x = np.cos(np.radians(top["grid"].theta))
    s = np.sqrt(1 - x**2)
    p = np.radians(top["grid"].phi)
    Y = np.asarray(b["magnetic"]["basis"].scalar_evaluation_array(top["grid"]))
    test = np.linalg.lstsq(Y, s * x * np.sin(p), rcond=None)[0]
    # Work in unit radius and unit conductance. Voltage sin(theta)
    # cos(phi) delivers this density plus half a cosine at each rim.
    j = 3 * abs(x) * s * np.cos(p) / np.sqrt(1 + 3 * x**2)
    rim = 0.5 * np.cos(top["sheet_longitude"])
    m = (j * top["solid_angle"]) @ (b["line"] @ test)
    m += (rim * top["sheet_weight"]) @ (b["rim_line"] @ test)
    # Tangential contribution -17 pi/27, normal +20 pi/27.
    assert m == pytest.approx(np.pi / 9, abs=1e-8)


def test_shear_grazing_and_rim():
    """Check neutral edge shifts and the field at contact."""
    from experiments.gap_native.fixed_igrf import FixedIGRF

    from pynamit.simulation.electrodynamics.gap_evolution import lobe_rim_variations

    for field in [MainField(B0=30e-6), TracedMainField(FixedIGRF(110), RI)]:
        b = surface(field, 0.2, magnetic_return="shear")
        _rim_cancellation(b)
        upper = b["upper"]
        items = gap_current_items(2, 2, 3, cap_profile="primitive")
        Z = lobe_rim_variations(items, upper)
        np.testing.assert_allclose(Z.T @ b["moments"], 0, atol=1e-11)
        np.testing.assert_allclose(upper["neutral_edge_tests"] @ b["rim_line"], 0, atol=1e-11)
        assert np.linalg.norm(b["rim_line"]) > 0.01
    with pytest.raises(ValueError, match="launch"):
        surface(field, 0.2, "asymptote", "shear")
    with pytest.raises(ValueError, match="magnetic_return"):
        surface(field, 0.2, magnetic_return="unknown")


def test_shear_speed_separates_magnetic_work():
    """Vary the uniform speed on a lower, more distorted IGRF cut."""
    from experiments.gap_native.fixed_igrf import FixedIGRF

    field = TracedMainField(FixedIGRF(110), RI)
    flux = open_flux_per_longitude(field, 1.5 * EARTH_RADIUS_M, LON)
    items = gap_current_items(2, 2, 3, cap_profile="primitive")
    basis = SHBasis(6, 6)
    a, b = [
        shaped_gap_boundary(
            field,
            items,
            RI,
            flux,
            basis,
            alfven_speed=speed,
            rows=24,
            load_degree=9,
            load_order=4,
            magnetic_return="shear",
        )
        for speed in (8e5, 1.6e6)
    ]
    for key in ("moments", "line", "rim_line"):
        np.testing.assert_allclose(a[key], b[key], rtol=2e-11, atol=1e-11)
    np.testing.assert_allclose(a["load"]["D"] * 2, b["load"]["D"], rtol=1e-11, atol=1e-11)
    _rim_cancellation(a)


def test_free_magnetic_return_screens_closed_current():
    """A freely circulating sheet can cancel a physical dipole."""
    b = surface(MainField(B0=30e-6), 0.0)
    mag = b["magnetic"]
    degree = np.asarray(mag["basis"].n)
    # A divergence-free lower sheet T_l/RI with current 1 A.
    k = np.flatnonzero(degree == 1)[0]
    c = np.zeros((1, len(degree)))
    c[0, k] = MU0 * RI * (RI / RM) / 3
    H = MU0 * RI * (4 * np.pi / 3) * 2 / 3
    dH, dc = shaped_sheet_work(mag, c, -c @ mag["G"])
    np.testing.assert_allclose(c + dc, 0, atol=5e-14)
    assert -dH.item() / H == pytest.approx((RI / RM) ** 3, rel=1e-10)
