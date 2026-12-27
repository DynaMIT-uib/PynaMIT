"""Manufactured currents and a wind replay in the shaped volume."""

import numpy as np
import pytest
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.open_flux import open_flux_per_longitude
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_elements import CapElements, ElementCurrent
from pynamit.simulation.electrodynamics.gap_evolution import lobe_rim_variations
from pynamit.simulation.electrodynamics.gap_shape import shaped_gap_boundary
from pynamit.simulation.electrodynamics.gap_tubes import (
    shell_patch,
    traced_tube_chart,
    tube_currents,
    tube_strip_currents,
)
from pynamit.simulation.electrodynamics.gap_volume import shaped_inductance, shaped_sheet_patches
from pynamit.simulation.inductive_gap import assemble_shaped_gap

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI = EARTH_RADIUS_M + 110e3
RM = RI / np.cos(np.deg2rad(70)) ** 2
PHI = np.arange(24) * 15.0


def aligned_case(amplitude, power=1):
    """Build a dipolar FAC of unit cap current plus balancing rims."""
    field = MainField(B0=30e-6)
    q = open_flux_per_longitude(field, RM, PHI) * (1 + amplitude * np.cos(np.deg2rad(PHI)))
    chart = traced_tube_chart(field, RI, PHI)
    items = gap_current_items(
        2, 4, 2, current_basis="flux", radius_ratio=RI / RM, cap_profile="primitive"
    )
    b = shaped_gap_boundary(
        field,
        items,
        RI,
        q,
        SHBasis(5, 5),
        alfven_speed=1e6,
        load_degree=8,
        rows=24,
        shape_power=power,
    )
    tubes = tube_currents(chart, items, b)
    y = np.array(
        [float(m == 0 and getattr(index, "index", None) == 0) for _, index, m, _ in items]
    ) / (2 * np.pi * q.mean())
    rim = 1 / (2 * np.pi * b["upper"]["rim_profile"].mean())
    for kind, sign in [("sheet_north", 1), ("sheet_south", -1), ("sheet_closed", -1)]:
        y[items.index((kind, 0, 0, "cos"))] = sign * rim
    return chart, items, b, tubes, y


def test_split_shell_quadrature():
    """Integrate the two sides independently at fixed current knots."""
    chart, _, _, tubes, _ = aligned_case(0.2)
    x, w = np.polynomial.legendre.leggauss(18)
    a = 0.68
    nodes = np.r_[a * (1 + x) / 2, a + (1 - a) * (1 + x) / 2]
    weights = np.r_[a * w / 2, (1 - a) * w / 2]

    def moments(patch):
        return patch["weight"] @ (patch["r"][:, None] ** np.arange(3))

    for closed in (False, True):
        default = shell_patch(chart, tubes, 1.4, 1, closed, 40)
        split = shell_patch(chart, tubes, 1.4, 1, closed, len(nodes), quadrature=(nodes, weights))
        np.testing.assert_array_equal(split["t"], nodes)
        np.testing.assert_allclose(moments(split), moments(default), rtol=1e-10)
    with pytest.raises(ValueError, match="interior shell nodes"):
        shell_patch(chart, tubes, 1.4, 1, True, 2, quadrature=([0, 1], [0.5, 0.5]))
    with pytest.raises(ValueError, match="summing to one"):
        shell_patch(chart, tubes, 1.4, 1, True, 2, quadrature=([0.1, 0.8], [0.2, 0.5]))


def test_tube_circulation():
    """A unit current has no physical line and a known strip flux."""
    for power in (1, 2):
        chart, items, b, tubes, y = aligned_case(0.2, power)
        upper = b["upper"]
        strips = tube_strip_currents(tubes, [0, 0.5])
        np.testing.assert_allclose(strips["line"] @ y, 0, atol=2e-15)
        np.testing.assert_array_equal(
            tube_strip_currents(tubes, 0.5)["closed"][:, 0], strips["closed"][:, 1]
        )
        with pytest.raises(ValueError, match="finite strip"):
            tube_strip_currents(tubes, [np.nan])
        theta = np.deg2rad(upper["surface"]["rim_latitude"])
        # In a dipole the ordinary flux per radian is M cos²(lambda)/RI.
        north = -RM / RI / (2 * np.pi) * np.sin(2 * theta) * np.sin(np.pi / 180)
        total = strips["open"] + strips["closed"]
        np.testing.assert_allclose(total[:, 0] @ y, 0.0, atol=0.0)
        np.testing.assert_allclose(total[:, 1] @ y, np.stack((north, -north)), atol=1e-12)
        Z = lobe_rim_variations(items, upper)
        np.testing.assert_allclose(strips["line"] @ Z, 0, atol=1e-13)
        for sign in (1, -1):
            patch = shell_patch(chart, tubes, tubes["r0"], sign, False, 24)
            xyz = upper["surface"]["position"][upper["branch"] == sign]
            np.testing.assert_allclose(
                patch["axes"][0] * patch["r"][:, None], xyz / RI, atol=1e-10
            )


def test_shaped_ampere_energy():
    """Check an analytic volume integral and a known harmonic sheet."""
    chart, items, b, tubes, y = aligned_case(0.0)
    mag = shaped_inductance(chart, tubes, b, rows=30, intervals=12)
    c = len(y)
    # Ampere gives H_phi proportional to sin(theta) / r².
    exact = MU0 * RI * (1 - RI / RM) * 2 * (RM / RI) ** 2 / (3 * np.pi)
    np.testing.assert_allclose(y @ mag["H"][:c, :c] @ y, exact, rtol=1e-10)
    np.testing.assert_allclose(mag["C"][:, :c] @ y, 0, atol=1e-11)
    n = np.asarray(b["magnetic"]["basis"].n)
    target = 4 * np.pi * n * (n + 1) * MU0 * RI / (2 * n + 1) ** 2
    np.testing.assert_allclose(mag["H"][c:, c:], np.diag(target), atol=1e-4)
    # Maxwell jump of a divergence-free stream harmonic on RI.
    trace = MU0 / RI * n * (n + 1) / (2 * n + 1)
    np.testing.assert_allclose(mag["Br"][:, c:], np.diag(trace), atol=1e-18)
    np.testing.assert_allclose(mag["Br"][:, :c] @ y, 0, atol=1e-24)
    Z = lobe_rim_variations(items, b["upper"])
    np.testing.assert_allclose(Z.T @ mag["H"][:c, :c] @ Z, 0, atol=1e-9)


def test_shaped_surface_energy():
    """The shaped dipole has an independently known particular field."""
    chart, items, b, tubes, y = aligned_case(0.25)
    v = shaped_inductance(chart, tubes, b, rows=20, intervals=10)
    z = len(y)
    # The reference is the analytic radial integral with the two-sided
    # boundary solve of Supplement S6 at degree 5, computed below.
    from pynamit.simulation.electrodynamics.gap_shape import match_gap_field

    top = b["upper"]
    r = top["surface"]["radius"]
    angle = np.radians(top["grid"].theta)
    phi = np.radians(top["grid"].phi)
    east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    amplitude = -RM / (2 * np.pi)
    field = east * (MU0 * amplitude * np.sin(angle) / r**2)[:, None]
    energy = (
        MU0 * amplitude**2 * np.sum(top["solid_angle"] * np.sin(angle) ** 2 * (1 / RI - 1 / r))
    )
    result = match_gap_field(b, field[:, :, None], np.array([[energy]]), y[None] @ b["moments"])
    np.testing.assert_allclose(y @ v["H"][:z, :z] @ y, result["H"].item(), rtol=1e-5)
    np.testing.assert_allclose(v["C"][:, :z] @ y, result["C"][:, 0], atol=3e-3)
    # Both traces use the actual radius on the deformed cut.
    for physical in (False, True):
        parts = shaped_sheet_patches(
            chart,
            tubes,
            b["magnetic"]["basis"],
            rows=24,
            stream_degree=9,
            stream_order=5,
            physical=physical,
        )
        assert sum(p["area"].sum() for p in parts) == pytest.approx(4 * np.pi * RI**2, rel=1e-12)


@pytest.mark.parametrize("magnetic_return", ["lobes", "shear"])
def test_shaped_wind(magnetic_return):
    """Drive the full current basis with winds and Hall work."""
    from pynamit import InputPreparation

    inputs = InputPreparation(Nmax=6, Mmax=1, Ncs=6, RI=RI, RM=RM, main_field_B0=30e-6)
    grid = inputs.model_grid
    x = np.cos(np.deg2rad(grid.theta))
    p = np.deg2rad(grid.phi)
    inputs.set_conductance(pedersen=5 * np.ones(grid.size), hall=8 * np.ones(grid.size), grid=grid)
    wind = 100 * (2 * x**2 - 1) * np.stack([np.cos(p), np.sin(p)])
    inputs.set_neutral_wind(wind, 0 * wind, grid=grid, time=[0.0, 1.0])
    q = open_flux_per_longitude(inputs.main_field, RM, PHI) * (1 + 0.2 * np.cos(np.deg2rad(PHI)))
    result = assemble_shaped_gap(
        inputs,
        [0, 1],
        q,
        alfven_speed=1e6,
        magnetic_degree=4,
        max_order=2,
        closed_count=6,
        cap_degree=3,
        stream_degree=8,
        load_degree=10,
        intervals=6,
        volume_rows=16,
        surface_rows=20,
        magnetic_return=magnetic_return,
    )
    assert np.linalg.eigvalsh(result["H"]).min() > 0
    D = result["D"]
    assert np.linalg.eigvalsh(D + D.T).min() > 0
    assert np.linalg.norm(D - D.T) > 0
    omega = 2 * np.pi / 180
    force = result["forcing"] @ np.array([1, -1j])
    z = np.linalg.solve(D + 1j * omega * result["H"], force)
    x = result["Q"] @ z
    sheet = result["lift"] @ x + result["offset"] @ np.array([1, -1j])
    y = x[: len(result["items"])]
    power = np.vdot(sheet, result["wind"] @ np.array([1, -1j]))
    loss = np.vdot(sheet, result["sheet_work"] @ sheet) + np.vdot(
        y, result["boundary"]["load"]["D"] @ y
    )
    assert abs(power - loss - 1j * omega * np.vdot(z, result["H"] @ z)) < 1e-10 * abs(power)


def _incident_case(kind, local=False, *, combined=False, fitted=False):
    """Build a small shaped system with a common voltage rim."""
    from pynamit import InputPreparation

    if kind == "dipole":
        inputs = InputPreparation(Nmax=4, Mmax=4, Ncs=6, RI=RI, RM=RM, main_field_B0=30e-6)
    else:
        from experiments.gap_native.fixed_igrf import FixedIGRF

        from pynamit.geomagnetism.field_lines import TracedMainField
        from pynamit.simulation.geometry import SimulationGeometry

        base = InputPreparation(
            Nmax=4, Mmax=4, Ncs=6, RI=RI, RM=RM, main_field_kind="igrf", main_field_epoch=2020.0
        )
        geometry = SimulationGeometry(
            base.geometry.horizontal_basis,
            base.model_grid,
            FixedIGRF(110),
            base.config,
            solid_harmonics=base.geometry.solid_harmonics,
            conductance_basis=base.geometry.conductance_basis,
        )
        inputs = InputPreparation.from_geometry(geometry)
    field = inputs.main_field
    if kind == "igrf":
        field = TracedMainField(field, RI)
    grid = inputs.model_grid
    inputs.set_conductance(
        pedersen=np.full(grid.size, 5.0), hall=np.full(grid.size, 8.0), grid=grid
    )
    loc = np.arange(36) * 10.0
    q = open_flux_per_longitude(field, RM, loc) * (1 + 0.12 * np.cos(np.deg2rad(loc)))
    knots = (0.19,) if combined else ()
    breaks = (0.11,) if combined else ()
    mesh = CapElements(0.30, 2, current_knots=knots, voltage_breaks=breaks) if local else None
    if fitted:
        mesh = CapElements(0.30, 2, order=5, contour=0.15 + 0.04 * np.cos(2 * np.radians(loc)))
        if kind == "dipole":
            q = open_flux_per_longitude(field, RM, loc)
    s = assemble_shaped_gap(
        inputs,
        [0, 3],
        q,
        alfven_speed=1e6,
        magnetic_degree=3,
        max_order=1,
        closed_count=5,
        cap_degree=4 if local else 3,
        elements=mesh,
        cap_stream_degree=3 if combined else None,
        stream_degree=6,
        load_degree=8,
        load_order=3,
        intervals=6,
        volume_rows=28 if local else 16,
        surface_rows=32 if local else 24,
    )
    return s, field, q


@pytest.mark.parametrize("kind", ["dipole", "igrf"])
def test_incident_flux_and_shear_power(kind):
    """Check wave power, magnetic work and Faraday voltage."""
    from pynamit.simulation.inductive_gap import evolve_shaped_gap

    s, _, _ = _incident_case(kind)
    b = s["boundary"]
    assert b["magnetic_return"] == "shear"
    K = b["load"]["K"]
    g = np.zeros((len(K), 3))
    # The first two m=1 cosine voltage profiles agree at the two rims.
    g[[14, 22], 1:] = 1000
    flux = np.zeros((len(s["C"]), 3))
    flux[0, -1] = 1e5
    times = [0, 0.5, 1, 2, 3]
    r = evolve_shaped_gap(s, times, driver_times=[0, 1, 3], generator=g, incident_flux=flux)
    np.testing.assert_allclose(r["incoming"][14], [0, 250, 500, 500, 500])
    expected = r["external_rate"] + s["C"] @ r["amplitude_rate"]
    np.testing.assert_allclose(r["total_flux_rate"], expected)
    assert np.linalg.norm(r["external_rate"][:, 2]) == pytest.approx(5e4)
    assert np.linalg.norm(r["total_flux"] - r["external"]) > 0
    x = r["amplitudes"]
    # Poynting work on the equivalent sheet includes the scalar voltage
    # at both edges and the circulation from the *total* flux rate.
    top = b["upper"]
    v = r["voltage"]
    j = r["aligned"]
    W = (top["jr"] * top["area"]) @ v["phi"]
    W += (top["edge_current"] * top["sheet_weight"]) @ v["rim"]
    outward = np.sum(j * (W - b["moments"] @ expected), axis=0)
    incoming, outgoing = r["incoming"], r["outgoing"]
    waves = np.sum(outgoing * (K @ outgoing) - incoming * (K @ incoming), axis=0)
    np.testing.assert_allclose(outward, waves, atol=2e-7, rtol=2e-11)
    sheet = s["lift"] @ (s["Q"] @ x)
    heating = np.sum(sheet * (s["sheet_work"] @ sheet), axis=0)
    storage = np.sum(x * (s["H"] @ r["amplitude_rate"]), axis=0)
    drive = -np.sum((s["C"] @ x) * (b["magnetic"]["G"] @ r["external_rate"]), axis=0)
    np.testing.assert_allclose(storage + heating + outward, drive, atol=1e-6, rtol=1e-9)
    # The flux drive ends before the wind history. Keep its final
    # nonzero slope even though assembly extends to 3 s.
    early = evolve_shaped_gap(s, [0, 2], driver_times=[0, 2], incident_flux=flux[:, [0, 2]])
    np.testing.assert_allclose(early["external_rate"][:, -1], flux[:, 2] / 2)
    g[14, 1] = 500
    with pytest.raises(ValueError, match="common resolved"):
        evolve_shaped_gap(s, times, driver_times=[0, 1, 3], generator=g)
    with pytest.raises(ValueError, match="coefficients"):
        evolve_shaped_gap(s, times, incident_flux=flux)


@pytest.mark.parametrize("kind", ["dipole", "igrf"])
@pytest.mark.parametrize(
    ("local", "combined", "fitted"),
    [(False, False, False), (True, False, False), (True, True, False), (True, True, True)],
)
def test_switching_field_and_work(kind, local, combined, fitted):
    """Switch during a magnetic pulse and account for every packet."""
    from pynamit.simulation.electrodynamics.gap_connectivity import (
        ShearHistory,
        evolve_connections,
        gap_connections,
    )
    from pynamit.simulation.electrodynamics.gap_shape import shaped_boundary_voltage

    s, field, q = _incident_case(kind, local, combined=combined, fitted=fitted)
    c = gap_connections(s, field, 0.74 * q, load_degree=8, load_order=3)
    if local:
        from pynamit.simulation.electrodynamics.alfven import alfven_surface_form
        from pynamit.simulation.electrodynamics.gap_alfven import hemispheric_load_functions

        top = s["boundary"]["upper"]
        # Integrate the physical gradients directly in the launch frame
        # and compare with the sparse power-normalized operator.
        size = len(top["tau"]) // 2
        pairs = np.flatnonzero(top["tau"][:size] ** 2 < 0.30)
        # Only pairs with flux above the minimum participate.
        radii = np.linalg.norm(top["surface"]["apex_position"][pairs], axis=1)
        labels = open_flux_per_longitude(
            field, radii, top["surface"]["longitude_deg"][pairs % len(q)]
        )
        pairs = pairs[labels > 0.74 * q[pairs % len(q)]]
        selected = np.column_stack((pairs, pairs + size)).ravel()
        _, G, _ = hemispheric_load_functions(top, selected, 3, 8)
        field_at_cut = top["field"][:, selected]
        normal = np.zeros_like(field_at_cut)
        normal[0] = 1
        density = np.sum(field_at_cut**2, axis=0) / (MU0 * 1e12)
        lift, weight = alfven_surface_form(field_at_cut, density, normal, top["area"][selected])
        probe = np.random.default_rng(451).normal(size=c.voltage.shape[1])
        v = c.voltage @ probe
        grad = np.einsum("abp,bp->ap", lift, G @ v)
        assert np.sum(grad**2 * weight) == pytest.approx(
            np.linalg.norm(c.evaluation @ probe) ** 2, rel=1e-11
        )
        assert v @ s["interface"]["K"] @ v == pytest.approx(probe @ probe, rel=1e-11)
        np.testing.assert_allclose(
            c.evaluation.T @ (c.evaluation @ probe),
            (c.evaluation @ np.eye(len(probe))).T @ (c.evaluation @ probe),
            atol=1e-11,
        )
    dt = 2.0
    history = ShearHistory(c, dt)
    t = np.arange(96)
    profile = np.where((t >= 4) & (t < 38), 0.74, 1.0)[:, None] * q
    H, D, F = s["H"], s["D"], s["F"]
    y0 = np.zeros(len(H))
    external = np.zeros((F.shape[1], len(t) + 1))
    external[0, 1:15] = np.linspace(0, 1e5, 14)
    f = np.zeros((len(H), len(t)))
    port = s["interface"]
    J = port["J"] @ s["Q"][: len(s["items"])]
    # With all terminals open, all radiation goes straight out.
    # An active buffer and eliminating the same buffer agree on y.
    fixed = gap_connections(s, field, q, load_degree=8, load_order=3)
    assert not fixed.label.size
    control = evolve_connections(
        s, ShearHistory(fixed, dt), np.tile(q, (len(t), 1)), f, y0, incident_flux=external
    )
    r = evolve_connections(s, history, profile, f, y0, incident_flux=external)
    y = r["amplitudes"]
    start = 4 + history.ticks.min()
    np.testing.assert_allclose(y[:, : start + 1], control["amplitudes"][:, : start + 1], atol=1e-9)
    assert np.linalg.norm(y - control["amplitudes"]) > 0.001
    assert history.energy() > 0  # outgoing packets are still in flight
    assert np.any(r["generator"][:, 38:] != 0)
    assert np.all(r["generator"][:, 38 + history.ticks.max() :] == 0)
    mid = (y[:, :-1] + y[:, 1:]) / 2
    de = np.diff(external)
    voltage = J.T @ r["generator"]
    np.testing.assert_allclose(
        H @ np.diff(y) + F @ de, -dt * (D @ mid + voltage), rtol=1e-9, atol=1e-8
    )
    # Reconstruct the actual top voltage, including the magnetic
    # work on the moving solution's total normal flux.
    b = s["boundary"]
    x = s["Q"] @ mid
    j = x[: len(s["items"])]
    rate = (s["C"] @ np.diff(y) + de) / dt
    v = shaped_boundary_voltage(b, j, rate, reference=r["generator"])
    top = b["upper"]
    w = (top["jr"] * top["area"]) @ v["phi"]
    w += (top["edge_current"] * top["sheet_weight"]) @ v["rim"]
    watts = np.sum(j * (w - b["moments"] @ rate), axis=0)
    assert r["escaped"].min() >= -1e-12
    assert dt * sum(watts - r["escaped"]) == pytest.approx(history.energy(), rel=1e-9)
    sheet = s["lift"] @ x
    heat = np.sum(sheet * (s["sheet_work"] @ sheet))
    supply = -np.sum(mid * (F @ de))
    final = y[:, -1]
    total = 0.5 * (final @ H @ final) + history.energy() + dt * (heat + sum(r["escaped"]))
    assert total == pytest.approx(supply, rel=1e-10)
    # A restart across the change must retain both delay queues.
    split = 39
    other = ShearHistory(c, dt)
    a = evolve_connections(
        s, other, profile[:split], f[:, :split], y0, incident_flux=external[:, : split + 1]
    )
    z = evolve_connections(
        s,
        other,
        profile[split:],
        f[:, split:],
        a["amplitudes"][:, -1],
        incident_flux=external[:, split:],
    )
    np.testing.assert_allclose(z["amplitudes"], y[:, split:], atol=1e-9)
    assert other.energy() == pytest.approx(history.energy(), rel=1e-10)
    with pytest.raises(ValueError, match="bounds"):
        evolve_connections(s, other, 1.1 * q[None, :], f[:, :1], final)


@pytest.mark.parametrize("combined", [False, True])
def test_local_strip_current(combined):
    """A constant dipole FAC per Wb gives a ramp in flux coordinates."""
    s, field, q = _incident_case("dipole", local=True, combined=combined)
    chart = traced_tube_chart(field, RI, np.arange(len(q)) * 360 / len(q))
    mesh = CapElements.from_flux(
        chart, q, 0.7 * q, 2, current_knots=(0.19,), voltage_breaks=(0.11,)
    )
    assert mesh.extent == pytest.approx(0.3)
    np.testing.assert_allclose(mesh.voltage_edges, [0, 0.11, 0.19, 0.30])
    with pytest.raises(ValueError, match="bounds"):
        CapElements.from_flux(chart, q, 1.01 * q, 2)
    tubes = s["tubes"]
    widths = np.linspace(0.0, 14.0, 23)
    edge = np.arccos(tubes["rim"] ** (-0.5))
    u = 1 - (np.cos(edge + np.radians(widths[:, None])) / np.cos(edge)) ** 2
    current = tube_strip_currents(tubes, widths)["open"]
    cells = [
        i
        for i, (kind, p, m, _) in enumerate(s["items"])
        if kind == "north" and not m and isinstance(p, ElementCurrent) and p.index < 2
    ]
    assert len(cells) == 2
    edges = [0, 0.19 if combined else 0.15, 0.30]
    for j, i in enumerate(cells):
        width = edges[j + 1] - edges[j]
        expected = np.clip(u - edges[j], 0, width)
        np.testing.assert_allclose(-current[0, :, :, i] / q, expected, atol=1e-5)
        np.testing.assert_allclose(-current[0, -1, :, i] / q, width, atol=1e-8)
        assert np.all(current[1, :, :, i] == 0)


def test_cap_partitions():
    """Refine voltage inside current cells, preserving both meshes."""
    for bad in [(0.2,), (0.2, 0.1), (0.0, 0.2), (0.2, 0.3), (0.1, np.nan)]:
        with pytest.raises(ValueError, match="current knots"):
            CapElements(0.3, 3, current_knots=bad)
    for bad in [(0.0,), (0.1,), (0.03, 0.03), (np.inf,), (0.31,)]:
        with pytest.raises(ValueError, match="voltage breaks"):
            CapElements(0.3, 3, voltage_breaks=bad)
    mesh = CapElements(0.3, 2, current_knots=(0.16,), voltage_breaks=(0.28, 0.11))
    np.testing.assert_allclose(mesh.current_edges, [0, 0.16, 0.30])
    np.testing.assert_allclose(mesh.voltage_edges, [0, 0.11, 0.16, 0.28, 0.30])
    for bad in [(0.1, 0.1), (0.1, 0.0, 0.2), (0.1, 0.1, 0.3)]:
        with pytest.raises(ValueError, match="contour label"):
            CapElements(0.3, 2, contour=bad)
    with pytest.raises(ValueError, match="midpoint"):
        CapElements(0.3, 3, contour=(0.15, 0.16, 0.17))


def test_fitted_dipole():
    """Differentiate a curved ramp independently on both shells."""
    from pynamit.simulation.electrodynamics.gap_alfven import hemispheric_load_functions

    system, field, q = _incident_case("dipole", True, combined=True, fitted=True)
    top = system["boundary"]["upper"]
    phi = top["surface"]["longitude_deg"]
    chart = traced_tube_chart(field, RI, phi)
    a = 0.15 + 0.04 * np.cos(2 * np.radians(phi))
    mesh = CapElements.from_flux(chart, q, 0.7 * q, 2, contour_flux=q * (1 - a))
    np.testing.assert_allclose(mesh.contour, a)
    np.testing.assert_allclose(top["surface"]["radius"], RM, rtol=2e-12)

    # V = 1-u/a(phi) is the first northern voltage hat.
    rows = np.flatnonzero((top["branch"] > 0) & (top["tau"] ** 2 < 0.10))
    values, G, _ = hemispheric_load_functions(top, rows, 3, 8)
    lat = np.pi / 2 - np.radians(top["grid"].theta[rows])
    p = top["longitude"][rows]
    width, slope = 0.15 + 0.04 * np.cos(2 * p), -0.08 * np.sin(2 * p)
    u = np.sin(lat) ** 2
    np.testing.assert_allclose(values[0], 1 - u / width, atol=2e-13)
    np.testing.assert_allclose(RM * G[1, :, 0], np.sin(2 * lat) / width, atol=2e-8)
    np.testing.assert_allclose(RM * G[2, :, 0], u * slope / width**2 / np.cos(lat), atol=2e-8)

    # The sheet stream ramp is f = u/a. At the ionosphere the same
    # tube has u = 1 - RM/RI cos²(lambda), a different Jacobian.
    for patch in system["patches"]():
        if patch["closed"]:
            continue
        side = patch["side"]
        j = len(system["items"]) + 6 + 2 * 3 + 2 * int(side > 0)
        lat = np.pi / 2 - np.radians(patch["grid"].theta)
        p = np.radians(patch["grid"].phi)
        width, slope = 0.15 + 0.04 * np.cos(2 * p), -0.08 * np.sin(2 * p)
        u = 1 - RM / RI * np.cos(lat) ** 2
        active = u < width
        k = RI * patch["current"][:, j]
        np.testing.assert_allclose(
            k[0], -active.astype(float) * u * slope / width**2 / np.cos(lat), atol=1e-10
        )
        np.testing.assert_allclose(k[1], active * RM / RI * np.sin(2 * lat) / width, atol=1e-10)
    # Test the current primitive at endpoints independent of the grid.
    i = next(
        i
        for i, (leg, p, m, _) in enumerate(system["items"])
        if leg == "north" and isinstance(p, ElementCurrent) and not m and not p.index
    )
    widths = np.array([0.0, 0.5, 1.5, 3.5])
    strip = tube_strip_currents(system["tubes"], widths)["open"][0, :, :, i]
    u = 1 - RM / RI * np.cos(np.radians(70 + widths)) ** 2
    np.testing.assert_allclose(-strip / q, np.minimum(u[:, None], a), atol=2e-8)


@pytest.mark.parametrize("side", [-1, 1])
def test_local_stream_slopes(side):
    """Each local slope integrates to one, with no stream jump."""
    from pynamit.simulation.electrodynamics.gap_stream import stream_profiles

    mesh = CapElements(0.3, 2, voltage_breaks=(0.11,))
    edge = 0.8
    u = np.array([0.04, 0.13, 0.21, 0.45])
    x = side * np.sqrt(edge**2 + u * (1 - edge**2))
    f, g = stream_profiles(x, edge, 5, side, cap_degree=3, elements=mesh)
    r = slice(-3, None) if side == 1 else slice(-6, -3)
    np.testing.assert_allclose(f[-1, r], 1)
    np.testing.assert_allclose(
        g[:, r] * (1 - edge**2) / (2 * x[:, None]) * np.diff(mesh.voltage_edges), np.eye(4, 3)
    )
    for v in mesh.voltage_edges[1:]:
        x = side * np.sqrt(edge**2 + (v + np.array([-1e-11, 1e-11])) * (1 - edge**2))
        f, _ = stream_profiles(x, edge, 5, side, cap_degree=3, elements=mesh)
        np.testing.assert_allclose(f[0], f[1], atol=1e-9)


@pytest.mark.parametrize("breaks", [(), (0.14, 0.27)])
def test_local_voltage(breaks):
    """Check voltage continuity at every join and the physical slope."""
    mesh = CapElements(0.3, 3, voltage_breaks=breaks)
    nodes, w = mesh.rule(31)
    np.testing.assert_allclose(w.sum(), 1)
    np.testing.assert_allclose(w @ nodes, 0.5)
    for m in (0, 1, 3):
        degree = 2 * mesh.voltage_count + 5
        for u in mesh.voltage_edges[1:]:
            vals, _, _ = mesh.voltage(np.sqrt([u - 1e-11, u + 1e-11]), m, degree)
            np.testing.assert_allclose(vals[:, 0], vals[:, 1], atol=1e-8)
        u = np.array([0.01, 0.12, 0.25, 0.4, 0.76])
        vals, south, east = mesh.voltage(np.sqrt(u), m, degree)
        plus, minus = [mesh.voltage(np.sqrt(u + step), m, degree)[0] for step in (1e-6, -1e-6)]
        du = (plus - minus) / 2e-6
        np.testing.assert_allclose(south, -2 * np.sqrt(u * (1 - u)) * du, atol=1e-8)
        np.testing.assert_allclose(east, vals / np.sqrt(1 - u) if m else 0, atol=1e-10)
        v, meridional, zonal = mesh.voltage(np.array([1.0]), m, degree)
        assert np.isfinite(v).all()
        np.testing.assert_allclose(meridional, zonal)
        assert (np.linalg.norm(meridional) > 0) == (m == 1)
