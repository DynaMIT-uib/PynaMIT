"""Global projection, current conservation and drive reduction."""

import numpy as np
import pytest
from experiments.gap_native.global_fields import (
    RE,
    RI,
    background,
    geometry,
    harmonics,
    interior_field,
)
from experiments.gap_native.global_induction import (
    assemble,
    diagnose,
    exchange,
    solve,
    span_energy,
)
from experiments.gap_native.global_pulse import reduce_drive, response
from kompe import SphericalGrid
from kompe.constants import MU0
from scipy.linalg import eigvalsh

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
SMALL = dict(rows=6, cells=10, degree=2, radial=3, order=4)
S = (1 + 2j * np.pi) / 60


@pytest.fixture(scope="module")
def dipole():
    """Supply a full pair of conjugate chart patches."""
    return background("dipole", columns=12)


def test_geometric_orientation(dipole):
    """A q circulation gives the signed azimuthal dipole field."""
    for opened in [False, True]:
        for side in (1, -1):
            leg = geometry(dipole, 2.98 * RE, 8, 16, opened, side)
            H = leg["H"]
            expected = side * RI / (leg["radius"] * np.sin(np.radians(leg["theta"])))
            np.testing.assert_allclose(H[:, :, 2, 0], expected, rtol=1e-11)
            np.testing.assert_allclose(H[:, :, :2, 0], 0, atol=1e-12)
            g = H.swapaxes(-1, -2) @ H
            np.testing.assert_allclose(
                g * leg["area"][..., None, None], np.linalg.inv(leg["M"]), rtol=1e-12, atol=1e-11
            )
            assert leg["drift"] < 1e-11


@pytest.mark.parametrize("ratio", [0.0, 0.7, 3.0])
def test_cold_slab(ratio, monkeypatch):
    """Recover both cold branches from the projected cell energy.

    One real Fourier component in a uniform periodic box suffices.
    Supply its exact gradient as the only potential test.
    """
    k = np.array([ratio, 0.0, 1.0])
    H = np.array([[0.0, 1.0], [-1.0, 0.0], [0.0, 0.0]])
    unit = np.ones((1, 1))
    leg = dict(
        radius=RI * unit,
        theta=unit,
        phi=unit,
        area=unit,
        length=RI * unit,
        weight=np.ones(1),
        H=H[None, None],
        line=dict(C=np.eye(2)[None, None]),
    )

    # Project H perpendicular to k. In units mu0 RI = 1 the
    # polarization stiffness is k_parallel² times the identity.
    def plane_wave(space, r, theta, phi):
        return k[None, None, :, None]

    monkeypatch.setattr("experiments.gap_native.global_induction.gradients", plane_wave)
    mean = np.eye(2)[None, None]
    L, B, G, _ = span_energy(leg, dict(low=unit), mean, 0 * mean, 0.0, 1.0)
    magnetic = (L[0] - B[0] @ np.linalg.solve(G, B[0].T)) / (MU0 * RI)
    omega2 = eigvalsh(k[2] ** 2 * np.eye(2), magnetic)
    np.testing.assert_allclose(omega2, [k[2] ** 2, k @ k], rtol=1e-12)


@pytest.mark.parametrize("pressure", [0.0, 5e-10])
def test_recoupling_and_faraday(dipole, pressure):
    """A cut creates no free sheet even across an apex."""
    ref = assemble(dipole, **SMALL, pressure_pa=pressure)
    x = solve(ref, S)
    assert np.linalg.norm(x["z"]) > 0
    for cut in (RI, 1.5 * RE, ref["legs"][0]["apex"][24], 2.98 * RE):
        m = assemble(dipole, **SMALL, pressure_pa=pressure, cut=cut)
        y = solve(m, S)
        np.testing.assert_allclose(x["z"], y["z"], rtol=1e-9, atol=1e-7)
        data = exchange(m, y, S)
        assert max(max(g["error"]) for g in data) < 1e-10
        assert len(data[0]["ix"]) == np.sum(ref["legs"][0]["apex"] > cut)
        check = diagnose(m, y, S)
        assert max(check["div"], check["error"]) < 1e-11
        assert check["gas"] >= -1e-12 * check["wind"]
        # Test the ionospheric Faraday law separately from power.
        k, p = m["space"]["low"].shape
        interior = y["z"][p:] + m["space"]["low"] @ y["z"][:p]
        emf = np.zeros(k, complex)
        for leg, K in zip(m["legs"], check["sheet"], strict=True):
            f = leg["foot"]
            E = (f["R"] @ (RI * K[..., None]))[..., 0] - f["emf"]
            emf += np.einsum("pai,pa,p->i", f["stream"], E, leg["w"] * f["area"])
        np.testing.assert_allclose(
            emf, -S * MU0 * RI * m["space"]["inner"] * interior, rtol=1e-9, atol=1e-8
        )


def test_regular_continuation():
    """A degree-one interior potential gives uniform vertical B."""
    space = harmonics(2, 3, 2.98 * RE)
    z = np.zeros(sum(space["low"].shape))
    z[space["low"].shape[1]] = RI / MU0
    theta = np.array([15.0, 60.0, 92.0, 172.0])
    grid = SphericalGrid(theta=theta, phi=theta)
    for radius in (RI, RE, RE / 2):
        field = interior_field(space, z, grid, radius)
        expected = np.array(
            [-np.cos(np.radians(theta)), np.sin(np.radians(theta)), np.zeros_like(theta)]
        )
        np.testing.assert_allclose(field, expected, atol=1e-13)


def test_passive_reduction(dipole):
    """The small model interpolates complex states and stays passive."""
    model = assemble(dipole, **SMALL)
    sample = (1 + 2j * np.pi) / np.array([10.0, 30.0, 60.0, 120.0])
    rom = reduce_drive(model, sample)
    for matrix in (rom["H"], rom["A"], rom["top"], rom["R"] + rom["R"].T):
        assert np.linalg.eigvalsh(matrix)[0] >= -1e-10
    for s in sample:
        y = response(rom, s)
        sol = solve(model, s)
        np.testing.assert_allclose(rom["Z"] @ y, sol["z"], rtol=1e-7, atol=1e-7)
    for s in (0.2, 0.001 + 0.033j):
        assert np.vdot(rom["f"], response(rom, s)).real >= 0


def test_controls_and_missing_boundaries(dipole):
    """Reject invalid domains rather than choosing a new return."""
    with pytest.raises(ValueError, match="cut"):
        assemble(dipole, cut=RE)
    with pytest.raises(ValueError, match="profile"):
        assemble(dipole, order=7, cells=4)
    model = assemble(dipole, **SMALL, speed=0)
    with pytest.raises(ValueError, match="frequency"):
        solve(model, 0j)
    z = solve(model, S)
    assert np.all(z["z"] == 0)
    with pytest.raises(ValueError, match="exchange"):
        exchange(model, z, S)


def test_incoming_characteristics_and_independent_power(dipole):
    """Recover prescribed incident waves and net upper-surface work."""
    from experiments.gap_native.global_drivers import cap_signal

    m = assemble(dipole, **SMALL, speed=0.0, incoming=cap_signal, cut=2.98 * RE)
    x = solve(m, S)
    check = diagnose(m, x, S)
    assert check["wind"] == 0 and check["injected"] > 0 and check["error"] < 1e-12
    data = exchange(m, x, S)
    assert len(data[0]["ix"]) == 0
    incoming = outgoing = 0.0
    for trace, leg in zip(data[2:], m["legs"][2:], strict=True):
        v, i = trace["voltage"], trace["current"]
        drop = (leg["terminal"] @ i[..., None])[..., 0]
        a = (v - drop) / 2
        b = (v + drop) / 2
        phi = np.tile(np.deg2rad(dipole["phi"]), SMALL["rows"])
        np.testing.assert_allclose(
            a, cap_signal(leg["side"], leg["q"], phi), rtol=1e-10, atol=1e-8
        )
        Y = np.linalg.inv(leg["terminal"])
        incoming += np.vdot(a, leg["w"][:, None] * (Y @ a[..., None])[..., 0]).real
        outgoing += np.vdot(b, leg["w"][:, None] * (Y @ b[..., None])[..., 0]).real
    assert incoming - outgoing == pytest.approx(
        check["joule"] + S.real * (check["kinetic"] + check["magnetic"]), rel=1e-10
    )
    rom = reduce_drive(m, [S, 2 * S, 3 * S])
    np.testing.assert_allclose(rom["Z"] @ response(rom, S), x["z"], rtol=1e-8, atol=1e-7)
    with pytest.raises(ValueError, match="cap ray"):
        assemble(dipole, **SMALL, incoming=lambda side, q, phi: q)


def test_affine_transfer_and_magnetic_moment():
    """Check both coupling directions against one matrix exponential."""
    from experiments.gap_native.global_transfer import propagate
    from scipy.linalg import expm

    cap = np.array([[1.0, -0.3], [-0.3, 3.0]])
    ell = 0.6 * np.linalg.inv(cap)
    b = np.array([[0.5, -0.4, 0.2], [0.2, 0.9, -0.5]])
    line = dict(
        weight=np.ones(1),
        C=cap[None, None],
        L=ell[None, None],
        B=b[None, None],
        tau=np.full((1, 1), np.sqrt(0.6)),
    )
    # State = (voltage, current, common potential, accumulated B.T I).
    generator = np.zeros((10, 10), complex)
    generator[:2, 2:4] = S * ell
    generator[:2, 4:7] = S * b
    generator[2:4, :2] = S * cap
    generator[7:, 2:4] = b.T
    for width in (0.0, 1e-9, 0.37, 1.0):
        base, mid, end, field = propagate(line, S, np.array([[width]]))
        reference = expm(generator)
        np.testing.assert_allclose(base[0], reference[:4, :7], atol=1e-14)
        np.testing.assert_allclose(mid[0], expm((1 - width) * generator)[:4, :7], atol=1e-14)
        np.testing.assert_allclose(np.hstack((end[0], field)), reference[7:, :7], atol=1e-14)


@pytest.mark.parametrize("incident", [False, True])
def test_nonaxisymmetric_cold_transfer(dipole, incident):
    """Check a free junction and a loaded surface with Hall rotation."""
    from experiments.gap_native.global_drivers import cap_signal
    from experiments.gap_native.global_transfer import compare

    settings = dict(SMALL)
    if incident:
        settings.update(speed=0.0, incoming=cap_signal)
    errors = []
    for nc in [8, 16]:
        row = compare(
            dipole, dict(settings, order=nc, cells=nc), None, periods=[60], cuts=[1.2, 2.2]
        )[60]
        for cut in row["split"].values():
            assert max(cut.values()) < 1e-10
        errors.append(row["sheet"])
        assert max(row["voltage"], row["current"]) < 0.05
    assert errors[1] < errors[0] * 0.4
    assert errors[1] < 0.004


def test_stiff_dipole_keeps_faraday_voltage(dipole, monkeypatch):
    """Recover a loaded meridional inductor without density data."""
    from experiments.gap_native import global_induction as gi

    def forbidden(*args, **kwargs):
        pytest.fail("The stiff interior must not use a mass prescription.")

    monkeypatch.setattr(gi, "medium", forbidden)
    model = assemble(dipole, **dict(SMALL, order=0), hall=0, wind_order=0)
    state = solve(model, S)
    leg = model["legs"][2]
    angle = np.pi * leg["q"] / 2
    L = 2.98 * RE / np.cos(angle) ** 2
    derivative = np.pi * L * np.tan(angle)
    start = np.arccos(np.sqrt(RI / L))
    t = np.linspace(0, 1, SMALL["cells"] + 1) ** 2
    knots = start[:, None] + (angle - start)[:, None] * t
    widths = -np.diff(knots, axis=1)
    inductance = MU0 * derivative * np.sum(widths * np.cos(knots[:, :-1] - widths / 2), axis=1)
    u = np.sin(start)
    sheet = derivative / L * 2 * u / (5 * (1 + 3 * u**2))
    load = MU0 * 1e6 * derivative / L / np.sqrt(1 + 3 * np.sin(angle) ** 2)
    emf = 100 * RI * 3e-5 * (RE / RI) ** 3 * (derivative / L) * np.cos(start) ** 3
    wanted = emf / (sheet + load + S * inductance)
    assert np.linalg.norm(wanted.imag) > 0.01 * np.linalg.norm(wanted)
    np.testing.assert_allclose(state["current"][2][:, 0], wanted, rtol=1e-10)
    assert np.linalg.norm(state["current"][0]) < 1e-10 * np.linalg.norm(wanted)
    for ray in model["legs"]:
        assert not np.any(ray["A"]) and not np.any(ray["foot"]["polar"])
    d = diagnose(model, state, S)
    assert d["kinetic"] == 0 and d["error"] < 1e-11


@pytest.mark.parametrize("order", [0, 2])
def test_reduced_cut_and_reference(dipole, order):
    """Conserve traces with matched returns and zero-weight probes."""
    from experiments.gap_native.global_induction import condense, recover, with_reference
    from experiments.gap_native.matched_study import TOP, delays

    options = dict(SMALL, order=order, sample_apex=RI * np.array([1.3, 3.7]), arc_top=TOP)
    if order:
        options["light_background"] = True
    models = [assemble(dipole, **options, cut=cut) for cut in (None, 1.5 * RE)]
    rng = np.random.default_rng(418)
    shape = (2, len(models[0]["legs"][2]["w"]), 2)
    voltage = rng.normal(size=shape) * (1 + 2j)
    current = rng.normal(size=shape) * (2 - 1j)
    ref, split = [with_reference(m, voltage, current) for m in models]
    delay = delays(ref)
    x = recover(*condense(ref, S, return_time=delay))
    y = solve(split, S, return_time=delay)
    assert np.linalg.norm(x["z"] - y["z"]) < 1e-10 * np.linalg.norm(x["z"])
    assert max(max(t["error"]) for t in exchange(split, y, S)) < 1e-10
    assert diagnose(split, y, S)["error"] < 1e-10


def test_compact_observables():
    """Check linear scaling, the stiff limit and physical units."""
    from experiments.gap_native.angular_maps import map_values
    from experiments.gap_native.matched_study import delays, smooth_wave
    from experiments.gap_native.reduced import assemble_reduced, response

    chart = background("dipole", 24)
    m = assemble_reduced(chart, profiles=0, incoming=smooth_wave)
    delay = delays(m)
    v = response(m, S, delay)
    assert v["work"] < 1e-10 and v["joule"] > 0
    assert v["fac"].shape == (37, 24) and np.all(v["area"] > 0)
    assert v["ground"].shape == (24,)
    state = solve(m, S, return_time=delay)
    maps = map_values(m, state, S, sample_rim=False)
    np.testing.assert_allclose(v["fac"] * 1e9, maps["fac"], atol=1e-16)
    legs = []
    for leg in m["legs"]:
        source = leg["source"]
        legs.append(dict(leg, f=-2 * leg["f"], source=None if source is None else -2 * source))
    twice = response(dict(m, legs=legs), S, delay)
    for key in ("ground", "sheet", "fac"):
        assert np.linalg.norm(v[key]) > 0
        np.testing.assert_allclose(twice[key], -2 * v[key], atol=1e-18)
    assert twice["joule"] == pytest.approx(4 * v["joule"])


def test_broad_rms_against_spatial_integral(dipole):
    """Compare the weighted modes to independent surface integrals."""
    from experiments.gap_native.reduced import broad_fields

    model = assemble(dipole, **dict(SMALL, order=2))
    x = solve(model, S)
    d = diagnose(model, x, S)
    ground, sheet = broad_fields(model, x, d)
    mu, w = np.polynomial.legendre.leggauss(8)
    theta, phi = np.meshgrid(np.degrees(np.arccos(mu)), np.arange(12) * 30, indexing="ij")
    grid = SphericalGrid(theta=theta.ravel(), phi=phi.ravel())
    field = interior_field(model["space"], x["z"], grid).reshape(3, len(mu), -1)
    b2 = np.mean(np.sum(abs(field) ** 2, axis=0), axis=1) @ w / 2
    np.testing.assert_allclose(np.vdot(ground, ground), b2, rtol=1e-11, atol=0)
    area, total = 0.0, 0.0
    for leg, current in zip(model["legs"], d["sheet"], strict=True):
        weights = leg["w"] * leg["foot"]["area"]
        area += weights.sum()
        total += weights @ np.sum(abs(current) ** 2, axis=1)
    np.testing.assert_allclose(np.vdot(sheet, sheet), total / area, rtol=1e-11, atol=0)
