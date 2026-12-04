"""Physical interface transmission and conforming endpoint geometry."""

import importlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import lower_interface_traces
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    prepare_tube_geometry,
    tube_jacobian,
)

from tests.test_igrf_current_projection import dipole

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture(scope="module")
def endpoint_geometry():
    """Use the analytic dipole derivative as an independent datum."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/geometry.py"
    )
    functions = runpy.run_path(str(path))
    degree, nv = 12, 8
    longitude = np.arange(nv) * 2 * np.pi / nv
    target = np.zeros((nv, 2, 3))
    target[..., 0] = -INNER * np.sqrt(INNER / OUTER) / (2 * OUTER) * np.cos(longitude[:, None])
    target[..., 1] = -INNER * np.sqrt(INNER / OUTER) / (2 * OUTER) * np.sin(longitude[:, None])
    target[..., 2] = INNER**2 / (2 * OUTER**2 * np.sqrt(1 - INNER / OUTER)) * np.array([1, -1])
    old = {
        region: prepare_tube_geometry(
            dipole, region, degree=degree, along_degree=12, longitudes=nv
        )
        for region in ("closed", "cap")
    }
    new = {
        region: functions["shared_lower_geometry"](g, target, degree) for region, g in old.items()
    }
    return functions, old, new, target, degree, longitude


def test_shared_lower_geometry_retains_nodes_and_endpoint_contracts(endpoint_geometry):
    """One added curvature datum must not destroy traced positions."""
    functions, old, new, target, degree, longitude = endpoint_geometry
    for region, g in new.items():
        z = (
            -np.cos(np.arange(degree + 1) * np.pi / degree)
            if region == "closed"
            else -np.cos(2 * np.arange(degree + 1) * np.pi / (2 * degree + 1))
        )
        labels = np.stack(
            np.meshgrid((z + 1) * np.pi / 4, longitude, [0, 0.3, 1], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        np.testing.assert_allclose(
            tube_jacobian(g, labels)[0], tube_jacobian(old[region], labels)[0], atol=2e-14, rtol=0
        )
        np.testing.assert_allclose(
            functions["footprint_tangent"](g, longitude), target, atol=3e-13, rtol=0
        )
        labels[:, 0] = np.pi / 2 if region == "closed" else 0
        for a, b in zip(tube_jacobian(g, labels), tube_jacobian(old[region], labels), strict=True):
            np.testing.assert_allclose(a, b, atol=2e-13, rtol=0)
        assert len(g["coefficients"]) == len(old[region]["coefficients"]) + 1


def test_shared_geometry_gradient_is_the_derivative_of_its_position(endpoint_geometry):
    """No separately patched Jacobian or boundary-only geometry."""
    _, _, new, _, _, _ = endpoint_geometry
    labels = np.array([[0.17, 0.4, 0.23], [0.67, 2.1, 0.7], [1.3, 3.7, 0.95]])
    step = 2e-5
    for g in new.values():
        _, jac = tube_jacobian(g, labels)
        for k in range(3):
            offset = step * np.eye(3)[k]
            derivative = (
                tube_jacobian(g, labels + offset)[0] - tube_jacobian(g, labels - offset)[0]
            ) / (2 * step)
            np.testing.assert_allclose(jac[:, k], derivative, atol=2e-9, rtol=1e-7)


def test_geometry_loading_preserves_volume_and_all_endpoint_maps(endpoint_geometry, tmp_path):
    """Preparation, work and checks read the same complete geometry."""
    geometry = endpoint_geometry[2]
    arrays = {}
    for region, g in geometry.items():
        arrays.update({f"{region}_{k}": g[k] for k in ("coefficients", "derivatives", "orders")})
        for radius, name in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else []):
            arrays[f"{region}_{name}"] = g["boundaries"][radius]["coefficients"]
    path = tmp_path / "geometry.npz"
    np.savez(path, **arrays)
    restored = load_tube_geometry(path)
    for region, g in geometry.items():
        for key in ("coefficients", "derivatives", "orders"):
            np.testing.assert_array_equal(restored[region][key], g[key])
        assert restored[region]["boundaries"].keys() == g["boundaries"].keys()
        for radius, endpoint in g["boundaries"].items():
            for key in ("radius", "region", "orders", "coefficients"):
                np.testing.assert_array_equal(
                    restored[region]["boundaries"][radius][key], endpoint[key]
                )


def test_common_apex_slope_has_common_physical_gradient(endpoint_geometry):
    """A shared scalar slope is physical only on conforming charts."""
    _, _, new, _, _, _ = endpoint_geometry
    differences = []
    for offset in (0.02, 0.01, 0.005):
        gradients = []
        for region, angle in (("closed", np.pi / 2 - offset), ("cap", offset)):
            labels = np.array([[angle, 0.7, 1.0]])
            _, jac = tube_jacobian(new[region], labels)
            _, G = lower_interface_traces(
                labels,
                np.array([region == "cap"]),
                np.array([0]),
                jac[:, :2, 0],
                radial_degree=2,
                longitude_degree=0,
                shared_footprints=True,
            )
            gradients.append(G[0, :, -3])
        differences.append(np.linalg.norm(gradients[0] - gradients[1]))
    assert differences[-1] < differences[0] / 8


def test_evolving_sheet_needs_no_tangential_electric_jump():
    """An exact force-free sheet can evolve with a normal E jump.

    B0=e_z, b=f(t)*sign(x)*e_y, E=-z*f'(t)*sign(x)*e_x.
    Ampere gives K=2*f*e_z in units mu0=1. Faraday holds even
    distributionally; the jump in E is normal, so curl adds no delta.
    Boundary Poynting flux balances changing magnetic energy.
    """
    x, y, z, time = sp.symbols("x y z t", real=True)
    f = sp.Function("f")(time)
    background = sp.Matrix([0, 0, 1])
    b = sp.Matrix([0, f * sp.sign(x), 0])
    E = sp.Matrix([-z * sp.diff(f, time) * sp.sign(x), 0, 0])

    def curl(value):
        coordinates = (x, y, z)
        return sp.Matrix(
            [
                sp.diff(value[(i + 2) % 3], coordinates[(i + 1) % 3])
                - sp.diff(value[(i + 1) % 3], coordinates[(i + 2) % 3])
                for i in range(3)
            ]
        )

    assert b.diff(time) + curl(E) == sp.zeros(3, 1)
    assert curl(b) == 2 * f * sp.DiracDelta(x) * background
    assert E.dot(background) == 0
    flux = E.cross(b)
    divergence = sum(sp.diff(flux[i], q) for i, q in enumerate((x, y, z)))
    assert sp.simplify(sp.diff(b.dot(b) / 2, time) + divergence) == 0
    # Ideality alone permits this extra E_y, but Faraday does not.
    incompatible = E + sp.Matrix([0, sp.Heaviside(x), 0])
    assert incompatible.dot(background) == 0
    assert b.diff(time) + curl(incompatible) == sp.DiracDelta(x) * background


def test_free_potential_slope_jump_is_fixed_by_footprint_faraday():
    """C1 applies to the remainder, not to the complete potential.

    Locally n=e_z, the footprint tangent is e_y and its conormal
    is e_x. Current continuity supplies [K_x]=sigma. The tied cusp
    supplies [K_y]=beta; a continuous free scalar with a slope jump
    would add gamma to that same component. Distributional Faraday
    fixes beta and leaves no extra gamma when R_yy is positive.
    A normal electric jump is permitted and is not set to zero.
    """
    x = sp.symbols("x", real=True)
    sigma, beta, gamma = sp.symbols("sigma beta gamma", real=True)
    Rxx, Rxy, Ryx = sp.symbols("R_xx R_xy R_yx", real=True)
    Ryy = sp.symbols("R_yy", positive=True)
    current = sp.Heaviside(x) * sp.Matrix([sigma, beta + gamma])
    electric = sp.Matrix([[Rxx, Rxy], [Ryx, Ryy]]) * current
    normal_curl = sp.diff(electric[1], x)
    lifting = -Ryx * sigma / Ryy
    assert sp.simplify(normal_curl.subs(beta, lifting)) == Ryy * gamma * sp.DiracDelta(x)
    assert sp.simplify(normal_curl.subs({beta: lifting, gamma: 0})) == 0
    normal_jump = sp.simplify((electric[0] / sp.Heaviside(x)).subs({beta: lifting, gamma: 0}))
    assert normal_jump == sigma * (Rxx * Ryy - Rxy * Ryx) / Ryy
    # For the actual ideal Pedersen/Hall law,
    # R_yy = etaP*(1-b_y**2) >= etaP*b_z**2 > 0 away
    # from a lower grazing point. Hall does not enter this diagonal.
    etaP = sp.symbols("etaP", positive=True)
    bx = sp.symbols("b_x", real=True)
    bz = sp.symbols("b_z", real=True, nonzero=True)
    assert (etaP * (bx**2 + bz**2)).is_positive


def test_logarithmic_potential_curvature_requires_matching_faraday_balance():
    """C1 potential and finite dissipation do not imply steady Faraday.

    In a flat footprint chart, chi=A*x^2*log(x) has no value or slope
    jump. Its log curl coefficient is nevertheless fixed by Pedersen
    resistance, independently of Hall resistance. This contribution
    must balance the other current terms and normal magnetic rate;
    neither deleting it nor assuming it must vanish is justified.
    """
    x = sp.symbols("x", positive=True)
    A, C, etaP, etaH = sp.symbols("A C etaP etaH", real=True)
    bx, by, bz = sp.symbols("b_x b_y b_z", real=True)
    b = sp.Matrix([bx, by, bz])
    chi = A * x**2 * sp.log(x)
    K = sp.Matrix([0, sp.diff(chi, x), 0])
    E = etaP * (K - b * b.dot(K)) + etaH * K.cross(b)
    normal_curl = sp.diff(E[1], x)
    assert sp.simplify(normal_curl - etaP * (1 - by**2) * A * (2 * sp.log(x) + 3)) == 0
    assert sp.limit(chi, x, 0, dir="+") == 0
    assert sp.limit(sp.diff(chi, x), x, 0, dir="+") == 0
    assert sp.integrate(sp.diff(chi, x) ** 2, (x, 0, 1)) == 5 * A**2 / 27
    # The continuous FAC model does not require the CF forcing to be
    # bounded. A log FAC gives a CF potential C*x^2*log(x), and its
    # Hall/Pedersen contribution can balance nonzero free curvature.
    psi = C * x**2 * sp.log(x)
    K = sp.Matrix([sp.diff(psi, x), sp.diff(chi, x), 0])
    E = etaP * (K - b * b.dot(K)) + etaH * K.cross(b)
    coefficient = etaP * (1 - by**2) * A - (etaP * bx * by + etaH * bz) * C
    assert sp.simplify(sp.diff(E[1], x) - coefficient * (2 * sp.log(x) + 3)) == 0
    assert (
        coefficient.subs(
            {bx: sp.Rational(3, 5), by: 0, bz: sp.Rational(4, 5), etaP: 2, etaH: 3, A: 6 * C / 5}
        )
        == 0
    )


@pytest.mark.parametrize("hermite", [False, True])
def test_steady_interface_domain_preserves_every_regular_scalar_and_gradient(hermite, monkeypatch):
    """The domain constraint preserves every regular field exactly."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/interface_balance.py"
    )
    monkeypatch.syspath_prepend(str(path.parent))
    functions = runpy.run_path(str(path))
    options = dict(
        radial_degree=5,
        radial_intervals=2,
        longitude_degree=1,
        shared_footprints=True,
        hermite_traces=hermite,
    )
    labels = np.array([[0.2, 0.7, 1], [1.2, 2.1, 1], [0.4, 1.3, 1], [1.0, 2.7, 1]])
    regions, legs = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    jacobian = np.tile(np.eye(3)[:2], (4, 1, 1))
    values, gradients = lower_interface_traces(
        labels, regions, legs, jacobian, logarithmic=True, **options
    )
    regular_values, regular_gradients = lower_interface_traces(
        labels, regions, legs, jacobian, logarithmic=False, **options
    )
    rng = np.random.default_rng(795)
    count = values.shape[1]
    C = np.linalg.qr(rng.normal(size=(count, count)))[0] * np.linspace(0.7, 1.3, count)
    P = rng.normal(size=(2, count))
    trial = dict(
        lower_interface_logarithmic=True,
        lower_interface_order=5,
        lower_interface_intervals=2,
        lower_interface_longitude_degree=1,
        lower_interface_shared_footprints=True,
        lower_interface_hermite_traces=hermite,
        lower_interface_coordinates=C,
        projection=P,
        upper_interface_start=count + 2,
    )
    reduced, T = functions["steady_potential_coordinates"](trial)
    coefficients = rng.normal(size=(T.shape[1], 3))
    old_regional = C @ (T @ coefficients)[2:]
    new_regional = reduced["lower_interface_coordinates"] @ coefficients[2:]
    np.testing.assert_allclose(values @ old_regional, regular_values @ new_regional, atol=2e-14)
    np.testing.assert_allclose(
        gradients @ old_regional, regular_gradients @ new_regional, atol=2e-13
    )
    np.testing.assert_allclose(P @ old_regional, reduced["projection"] @ new_regional, atol=2e-14)
    np.testing.assert_allclose(T.T @ T, np.eye(T.shape[1]), atol=2e-15)
    assert T.shape == (count + 2, count + 2 - 12)
    assert np.linalg.matrix_rank(reduced["lower_interface_coordinates"]) == regular_values.shape[1]


def test_logarithmic_interface_balance_retains_the_magnetic_rate():
    """Steady cancellation must not suppress a sheet's magnetic rate."""
    x = sp.symbols("x", positive=True)
    j, beta_rate, Rtx, Rtt = sp.symbols("j beta_rate Rtx Rtt", nonzero=True)
    psi = -j * x**2 * sp.log(x) / 2
    chi = (Rtx * j - beta_rate) * x**2 * sp.log(x) / (2 * Rtt)
    residual = beta_rate * sp.log(x) + sp.diff(Rtx * sp.diff(psi, x) + Rtt * sp.diff(chi, x), x)
    assert sp.simplify(residual) == -3 * beta_rate / 2
    # Smooth terms close the bounded remainder; the logarithm cancels.
    # Incorrectly using the steady lifting leaves the magnetic log rate.
    steady_chi = Rtx * j * x**2 * sp.log(x) / (2 * Rtt)
    wrong = beta_rate * sp.log(x) + sp.diff(
        Rtx * sp.diff(psi, x) + Rtt * sp.diff(steady_chi, x), x
    )
    assert sp.simplify(wrong) == beta_rate * sp.log(x)


def test_log_current_and_potential_use_one_source_basis(monkeypatch):
    """Weight the source, preserving gradients and shared alpha."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    functions = runpy.run_path(str(directory / "sources.py"))
    evaluate = functions["closed_log_scalar_fields"]
    raw = np.zeros((15, 3))
    raw[:3] = np.eye(3)
    amplitudes = np.arange(6).reshape(3, 2)
    calls = []
    weight = np.array([2.0, 3.0])

    def transmission(field, x, xv):
        return weight

    def green(geometry, table, source, **options):
        np.testing.assert_array_equal(source, raw @ amplitudes)
        assert options["radial_degree"] == 0
        assert options["longitude_degree"] == 1
        assert options["closed_profile"] == "logarithmic"
        calls.append(options)
        if options["source_weight"] is not None:
            np.testing.assert_array_equal(options["source_weight"](None, None), weight)
        k = len(calls)
        return np.full((2, 2), k), np.full((2, 3, 2), 10 * k)

    monkeypatch.setitem(evaluate.__globals__, "lower_current_potential", green)
    monkeypatch.setitem(evaluate.__globals__, "footprint_transmission_factor", transmission)
    result = evaluate(
        {},
        {},
        dict(closed_log_amplitudes=raw, closed_log_longitude_degree=1),
        field=dipole,
        order=16,
        amplitudes=amplitudes,
    )
    assert len(calls) == 2 and calls[0]["source_weight"] is None
    np.testing.assert_array_equal(result["current_values"], np.ones((2, 2)))
    np.testing.assert_array_equal(result["lifting_gradients"], np.full((2, 3, 2), 20))


def test_paired_work_retains_both_hall_directions_and_source_rule(tmp_path, monkeypatch):
    """Check cross work against an independently formed matrix."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    calculate = runpy.run_path(str(directory / "interface_balance.py"))["paired_log_work"]
    checks, sources = importlib.import_module("steady_check"), importlib.import_module("sources")
    parts, cache = tmp_path / "sources", tmp_path / "new"
    parts.mkdir()
    cache.mkdir()
    (parts / "inputs.json").write_text(
        json.dumps(dict(options=dict(longitudes=2, source_order=17)))
    )
    rng = np.random.default_rng(487)
    normal = rng.normal(size=(4, 3))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    maps = rng.normal(size=(4, 3, 5))
    maps -= normal[..., None] * np.einsum("pc,pcj->pj", normal, maps)[:, None]
    weights = np.array([0.3, 0.7, 0.8, 0.2])
    for i in range(2):
        rows = slice(2 * i, 2 * i + 2)
        np.savez(
            parts / f"lower-{i:03d}.npz",
            points=INNER * normal[rows],
            labels=np.c_[np.arange(4)[rows], np.full(2, i), np.ones(2)],
            region=np.zeros(2, dtype=int),
            leg=np.zeros(2, dtype=int),
            weights=weights[rows],
            current_gradients=maps[rows, :, 2:4],
            lifting_gradients=np.zeros((2, 3, 1)),
        )

    def free(trial, geometry, table, projection, **kwargs):
        return maps[table["labels"][:, 0].astype(int), :, :2]

    calls = []

    def new_sources(geometry, table, h, *, order, **kwargs):
        calls.append(order)
        return dict(
            current_gradients=maps[table["labels"][:, 0].astype(int), :, 4:],
            lifting_gradients=np.zeros((2, 3, 1)),
        )

    monkeypatch.setattr(
        importlib.import_module("experiments.igrf.boundary_geometry"),
        "potential_boundary_modes",
        free,
    )
    monkeypatch.setattr(
        importlib.import_module("experiments.igrf.boundary_geometry"),
        "lower_surface_jacobian",
        lambda g, t: np.zeros((2, 2, 3)),
    )
    monkeypatch.setattr(checks, "igrf_snapshot", lambda: dipole)
    monkeypatch.setattr(sources, "closed_log_scalar_fields", new_sources)
    h = dict(
        trial_upper_interface_start=np.array(2),
        trial_upper_potential_coordinates=np.zeros((1, 1)),
        trial_projection=None,
        current_amplitudes=np.zeros((3, 2)),
        coordinates=np.zeros((3, 1)),
        closed_log_amplitudes=np.ones((5, 1)),
    )
    _, E, drive = checks.boundary_electric(dipole, INNER * normal, maps, sheet_current=maps)
    full = np.einsum("pci,pcj,p->ij", maps, E, weights)
    for workers in (1, 2):
        cross, reverse, block, rhs = calculate(
            h, {}, parts=parts, checkpoint=cache, workers=workers
        )
        active = [0, 1, 3, 4]
        np.testing.assert_allclose(cross[active], full[:4, 4:], atol=1e-16)
        np.testing.assert_allclose(reverse[:, active], full[4:, :4], atol=1e-16)
        np.testing.assert_allclose(block, full[4:, 4:], atol=1e-16)
        np.testing.assert_array_equal(cross[2], 0)
        np.testing.assert_array_equal(reverse[:, 2], 0)
        np.testing.assert_array_equal(rhs, 0)
        assert np.linalg.norm(cross - reverse.T) > 1e-3
    assert calls == [17, 17]  # Reuse sources, not another quadrature.


def test_paired_log_green_field_cancels_the_leading_faraday_log(monkeypatch):
    """Check the actual Green fields, not only a formal local expansion.

    The dipole geometry is independent of the scalar trial. An isolated
    log FAC need not satisfy the complete boundary problem: its bounded
    curl remainder is supplied by regular potentials in the full solve.
    Here the separately predicted leading logarithm must cancel on
    BOTH legs without changing the transported current or its scale.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    sources, checks = importlib.import_module("sources"), importlib.import_module("steady_check")
    geometry = {
        r: prepare_tube_geometry(dipole, r, degree=20, along_degree=16, longitudes=8)
        for r in ("closed", "cap")
    }
    raw = np.zeros((5, 1))
    raw[0] = 1
    trial = dict(closed_log_amplitudes=raw, closed_log_longitude_degree=0)
    step = 2e-5
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    results = []
    for distance in (0.015, 0.0075, 0.00375):
        labels = np.array([np.pi / 2 - distance, 2.7, 1.0]) + offsets
        x, J = tube_jacobian(geometry["closed"], labels)
        curls = []
        for leg in (0, 1):
            table = dict(
                points=x[:, leg], labels=labels, region=np.zeros(9, dtype=int), leg=np.full(9, leg)
            )
            fields = sources.closed_log_scalar_fields(
                geometry, table, trial, field=dipole, order=32
            )
            cf = fields["current_gradients"]
            pair = cf + np.cross(
                table["points"][..., None] / INNER, fields["lifting_gradients"], axis=1
            )
            current = np.concatenate((cf, pair), axis=-1)
            _, E, _ = checks.boundary_electric(
                dipole, table["points"], current, sheet_current=current
            )
            curls.append(
                [
                    checks.surface_curl_at_probe(x[:, leg], J[:, :, leg], E[..., k], step)
                    for k in (0, 1)
                ]
            )
        results.append(curls)
    change = np.diff(results, axis=0)
    # The unmatched log changes by an asymptotically constant amount
    # for each fourfold reduction in physical distance.
    np.testing.assert_allclose(change[1, :, 0] / change[0, :, 0], 1, rtol=1e-3)
    # The paired remainder is bounded and its increments decrease.
    assert np.all(abs(change[:, :, 1]) < 1e-3 * abs(change[:, :, 0]))
    assert np.all(abs(change[1, :, 1]) < 0.4 * abs(change[0, :, 1]))


def test_weighted_log_source_mean_matches_an_independent_dipole_integral(monkeypatch):
    """Do not assume a weighted closed current has zero mean.

    With kappa=sign(z), the two closed endpoint fluxes ADD. The exact
    spherical mean is log(a/R)/(R*a**2), from integrating alpha dp
    in dipole flux p=1/u. Without this weight the mean is zero.
    """
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    mean = runpy.run_path(str(directory / "source_poisson_check.py"))["source_means"]
    geometry = dict(
        closed=prepare_tube_geometry(dipole, "closed", degree=20, along_degree=12, longitudes=8)
    )
    raw = np.zeros((5, 1))
    raw[0] = 1
    monkeypatch.setitem(
        mean.__globals__, "footprint_transmission_factor", lambda f, x, t: np.sign(x[:, 2])
    )
    values = [
        mean(geometry, raw, field=dipole, degree=0, order=q, longitudes=16) for q in (24, 48)
    ]
    exact = np.log(INNER / OUTER) / (OUTER * INNER**2)
    assert abs(values[-1][0, 0]) < 2e-15
    # Both rules reach the independently traced geometry's accuracy;
    # do not demand a quadrature rate below that fixed geometry error.
    np.testing.assert_allclose([value[1, 0] for value in values], exact, atol=1e-9, rtol=0)


def test_rebuilt_current_trial_preserves_balance_and_constant_alpha(endpoint_geometry):
    """New geometry must retain j=B0, not filter the current trial."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/sources.py"
    )
    functions = runpy.run_path(str(path))
    geometry = endpoint_geometry[2]
    options = dict(
        closed_degree=5, closed_longitude_degree=12, cap_degree=5, cap_longitude_degree=1
    )
    trial = functions["current_trial"](geometry, options)
    np.testing.assert_allclose(trial["balance"] @ trial["coordinates"], 0, atol=1e-13)
    np.testing.assert_allclose(trial["cap_balance"] @ trial["cap_coordinates"], 0, atol=1e-13)
    degree, m = int(trial["current_degree"]), int(trial["current_longitude_degree"])
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    raw = np.zeros(trial["current_amplitudes"].shape[0])
    raw[0] = 1
    raw[[size, size + width, 2 * size, 2 * size + width]] = 0.5
    amplitudes = np.linalg.lstsq(trial["current_amplitudes"], raw, rcond=None)[0]
    np.testing.assert_allclose(trial["current_amplitudes"] @ amplitudes, raw, atol=2e-14)
    labels = np.array([[0.3, 0.7, 0], [0.8, 2.1, 0]])
    x, _ = tube_jacobian(geometry["cap"], labels)
    table = dict(
        points=np.concatenate((x[:, 0], x[:, 1])),
        labels=np.tile(labels, (2, 1)),
        region=np.ones(4, dtype=int),
        leg=np.repeat([0, 1], 2),
    )
    magnetic = functions["upper_current_fields"](
        geometry, table, trial, order=24, cap_longitude_degree=1
    )
    n = table["points"] / OUTER
    np.testing.assert_allclose(
        magnetic @ amplitudes, np.cross([0, 0, 1], n) / OUTER**2, atol=2e-7, rtol=3e-6
    )
    first = trial["coordinates"].shape[1]
    last = magnetic.shape[-1] - 2 * trial["cap_coordinates"].shape[1]
    np.testing.assert_array_equal(magnetic[..., first:last], 0)
    # A field batch need not materialize all current columns. Tiny
    # amplitudes must retain the same adaptive quadrature accuracy.
    random = np.random.default_rng(431).normal(size=magnetic.shape[-1])
    closed_only = np.zeros_like(random)
    closed_only[first:last] = 1
    batch = np.column_stack((amplitudes, random, 1e-12 * random, -random, closed_only))
    fields = functions["upper_current_fields"](
        geometry, table, trial, order=24, cap_longitude_degree=1, amplitudes=batch
    )
    for k, scale in enumerate((1, 1, 1e-12, 1, 1)):
        np.testing.assert_allclose(
            fields[..., k], magnetic @ batch[:, k], atol=3e-12 * scale, rtol=3e-12
        )
    np.testing.assert_array_equal(fields[..., -1], 0)


def test_empty_cap_enrichment_has_no_field_or_quadrature():
    """A zero-column cap enrichment adds no source or integration."""
    from experiments.igrf.boundary_geometry import cap_current_modes

    table = dict(points=np.ones((3, 3)))
    for amplitudes, count in ((None, 0), (np.empty((0, 2)), 2)):
        field = cap_current_modes(
            {},
            table,
            np.empty((28, 0)),
            source_order=16,
            longitude_degree=3,
            lower=False,
            amplitudes=amplitudes,
        )
        np.testing.assert_array_equal(field, np.zeros((3, 3, count)))


def test_direct_lower_sources_recover_dipole_poisson_solution(endpoint_geometry):
    """j=B0 gives psi=cos(theta)/a, independently of interpolation."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/sources.py"
    )
    functions = runpy.run_path(str(path))
    geometry = endpoint_geometry[2]
    trial = functions["current_trial"](
        geometry,
        dict(closed_degree=5, closed_longitude_degree=12, cap_degree=5, cap_longitude_degree=1),
    )
    p, m = int(trial["current_degree"]), int(trial["current_longitude_degree"])
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    raw = np.zeros(trial["current_amplitudes"].shape[0])
    raw[0] = 1
    raw[[size, size + width, 2 * size, 2 * size + width]] = 0.5
    amplitude = np.linalg.lstsq(trial["current_amplitudes"], raw, rcond=None)[0]
    np.testing.assert_allclose(trial["current_amplitudes"] @ amplitude, raw, atol=2e-14)
    blocks = []
    for region in ("closed", "cap"):
        labels = np.array([[0.3, 0.7, 1], [0.8, 2.1, 1]])
        points, _ = tube_jacobian(geometry[region], labels)
        for leg in (0, 1):
            blocks.append(
                dict(
                    points=points[:, leg],
                    labels=labels,
                    region=np.full(2, region == "cap"),
                    leg=np.full(2, leg),
                )
            )
    table = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    fields = functions["lower_scalar_fields"](
        geometry,
        table,
        trial,
        field=dipole,
        order=24,
        amplitudes=amplitude[:, None] * np.array([1.0, -2.0, 1e-12]),
    )
    n = table["points"] / INNER
    expected = (np.array([0, 0, 1]) - n * n[:, 2, None]) / INNER**2
    for i, scale in enumerate((1, -2, 1e-12)):
        # Scalar Green potentials have an arbitrary common gauge.
        values = fields["current_values"][:, i] / scale
        np.testing.assert_allclose(
            values - values[0], (n[:, 2] - n[0, 2]) / INNER, atol=2e-7, rtol=3e-6
        )
        np.testing.assert_allclose(
            fields["current_gradients"][..., i] / scale, expected, atol=2e-7, rtol=3e-6
        )


def test_rebuilt_scalar_maps_differentiate_the_same_values(endpoint_geometry):
    """A manufactured smooth potential survives the scalar boundary."""
    from scripts.tools.check_igrf_boundary_work import (
        evaluate_lower_source_interpolant,
        interpolate_lower_potential_gradient,
    )
    from scripts.tools.check_igrf_source_solve import chart_quadrature

    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/work.py"
    )
    functions = runpy.run_path(str(path))
    geometry = endpoint_geometry[2]
    source = chart_quadrature(geometry, "inner", order=12, longitudes=8, coordinate="dipole_mu")
    n = source["points"] / INNER
    values = n[:, :1]
    gradient = (np.array([1, 0, 0]) - n * n[:, :1])[..., None] / INNER
    source.update(
        current_values=values,
        current_gradients=gradient,
        lifting_values=2 * values,
        lifting_gradients=2 * gradient,
        current_longitude_degree=np.array(1),
        current_amplitudes=np.zeros((12, 1)),
        lifting=np.zeros((250, 1)),
    )
    h = functions["lower_scalar_maps"](source, geometry)
    jacobian = functions["lower_surface_jacobian"](geometry, source)
    for kind, scale in (("current", 1), ("lifting", 2)):
        scalar, grid, interpolation = functions["lower_scalar_source"](h, source, kind=kind)
        actual = evaluate_lower_source_interpolant(
            scalar, grid, source["labels"], source["region"], source["leg"], **interpolation
        )
        actual_gradient = interpolate_lower_potential_gradient(
            scalar, grid, source, jacobian, **interpolation
        )
        np.testing.assert_allclose(actual, scale * values, atol=2e-13, rtol=0)
        np.testing.assert_allclose(actual_gradient, scale * gradient, atol=2e-10, rtol=0)


def test_steady_faraday_and_continuity_diagnostics_on_exact_fields(endpoint_geometry):
    """Differentiate physical fields, not the solved matrix equation."""
    from scripts.tools.check_igrf_boundary_field import endpoint_coordinates

    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/steady_check.py"
    )
    functions = runpy.run_path(str(path))
    curl = functions["surface_curl_at_probe"]
    step = 1e-4
    offsets = np.vstack(
        (np.zeros(3), [k * step * axis for axis in np.eye(3)[:2] for k in (-2, -1, 1, 2)])
    )
    for region in ("closed", "cap"):
        ends = []
        for leg, lower in (
            ((0, True), (1, True)) if region == "closed" else ((0, False), (0, True))
        ):
            labels = np.array([0.8, 0.7, float(lower)]) + offsets
            # Exact dipole endpoints avoid conflating this test
            # with the finite-degree geometry interpolation error.
            angle, longitude = labels[:, :2].T
            u, du = endpoint_coordinates(region, angle)
            radius = INNER if lower else OUTER
            theta = np.arcsin(np.sqrt(radius / u))
            dtheta = -np.tan(theta) * du / (2 * u)
            sign = 1 - 2 * leg
            x = radius * np.column_stack(
                (
                    np.sin(theta) * np.cos(longitude),
                    np.sin(theta) * np.sin(longitude),
                    sign * np.cos(theta),
                )
            )
            ja = (
                radius
                * dtheta[:, None]
                * np.column_stack(
                    (
                        np.cos(theta) * np.cos(longitude),
                        np.cos(theta) * np.sin(longitude),
                        -sign * np.sin(theta),
                    )
                )
            )
            jv = np.column_stack((-x[:, 1], x[:, 0], np.zeros(len(x))))
            J = np.stack((ja, jv, np.zeros_like(ja)), axis=1)
            r = np.linalg.norm(x, axis=1)
            n = x / r[:, None]
            # psi=(x^2+y^2)/r^3 is constant along a dipole line.
            psi = np.sum(x[:, :2] ** 2, axis=1) / r**3
            E = 3 * psi[:, None] * x / r[:, None] ** 2
            E[:, :2] -= 2 * x[:, :2] / r[:, None] ** 3
            np.testing.assert_allclose(curl(x, J, E, step), 0, atol=3e-10)
            np.testing.assert_allclose(np.einsum("pc,pc->p", E, dipole(x)[0]), 0, atol=3e-14)
            K = (np.array([1, 0, 0]) - n[:, :1] * n) / r[:, None]
            divergence = curl(x, J, np.cross(n, K), step)
            np.testing.assert_allclose(divergence, -2 * n[0, 0] / r[0] ** 2, atol=3e-10)
            ends.append(J[0, :2] @ E[0])
        np.testing.assert_allclose(ends[0], ends[1], atol=2e-14, rtol=0)


def test_steady_current_check_uses_all_retained_fac_coordinates(endpoint_geometry):
    """Constant alpha gives j_r=B_r on both boundaries and all legs."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/steady_check.py"
    )
    functions = runpy.run_path(str(path))
    source = runpy.run_path(str(path.with_name("sources.py")))
    geometry = endpoint_geometry[2]
    h = source["current_trial"](
        geometry,
        dict(closed_degree=5, closed_longitude_degree=12, cap_degree=5, cap_longitude_degree=1),
    )
    p, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    width, size = 2 * m + 1, (p + 1) * (2 * m + 1)
    raw = np.zeros(h["current_amplitudes"].shape[0])
    raw[0] = 1
    raw[[size, size + width, 2 * size, 2 * size + width]] = 0.5
    h["steady"] = np.linalg.lstsq(h["current_amplitudes"], raw, rcond=None)[0]
    h["trial_upper_interface_start"] = 0
    h["trial_upper_potential_coordinates"] = np.empty((0, 0))
    for region, lower in (("closed", True), ("cap", True), ("cap", False)):
        labels = np.array([[0.4, 0.7, float(lower)], [1.1, 2.3, float(lower)]])
        points = tube_jacobian(geometry[region], labels)[0].reshape(-1, 3)
        table = dict(
            points=points,
            labels=np.repeat(labels, 2, axis=0),
            region=np.full(4, region == "cap"),
            leg=np.tile([0, 1], 2),
        )
        expected = np.einsum(
            "pc,pc->p", dipole(points)[0], points / np.linalg.norm(points, axis=1)[:, None]
        )
        np.testing.assert_allclose(
            functions["radial_current"](h, dipole, table), expected, atol=4e-14
        )


def test_cap_scalar_uses_chart_angle_not_a_polar_fourier_parity():
    """Nonuniform polar azimuth puts linear terms in even modes too."""
    from scipy.special import roots_legendre
    from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant

    mu = (roots_legendre(24)[0] + 1) / 2
    phi = np.arange(32) * 2 * np.pi / 32
    a, v = np.meshgrid(np.arcsin(mu), phi, indexing="ij")
    labels = np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
    labels = np.tile(labels, (2, 1))
    legs = np.repeat([0, 1], a.size)
    source = dict(labels=labels, region=np.ones(len(labels), int), leg=legs)
    a, v = labels[:, :2].T
    azimuth = v + 0.2 * np.sin(v)
    values = (np.cos(a) * np.cos(azimuth) + 2 * legs)[:, None]
    slopes = (-np.tan(a) * np.cos(azimuth))[:, None]
    endpoints = np.zeros((2, 2, 2, len(phi), 1))
    curvature = np.zeros((2, 2, len(phi), 1))
    for leg in (0, 1):
        endpoints[1, leg, 0, :, 0] = np.cos(phi + 0.2 * np.sin(phi)) + 2 * leg
        endpoints[1, leg, 1, :, 0] = 2 * leg
        curvature[1, leg, :, 0] = -np.cos(phi + 0.2 * np.sin(phi))
    options = dict(
        mu_derivatives=slopes,
        endpoint_values=endpoints,
        footprint_derivatives=curvature,
        cap_coordinate="angle",
    )
    sample, derivative = evaluate_lower_source_interpolant(
        values, source, labels, source["region"], legs, derivatives=True, **options
    )
    np.testing.assert_allclose(sample, values, atol=2e-13, rtol=0)
    np.testing.assert_allclose(derivative[:, 0, 0], -np.sin(a) * np.cos(azimuth), atol=2e-10)
    probes = np.column_stack(
        (np.array([0.2, 0.8, 1.1, 1.4, 1.55]), [0.13, 0.82, 1.4, 2.0, 4.3], np.ones(5))
    )
    regions, probe_legs = np.ones(5, int), np.zeros(5, int)
    actual, gradient = evaluate_lower_source_interpolant(
        values, source, probes, regions, probe_legs, derivatives=True, **options
    )
    a, v = probes[:, :2].T
    azimuth = v + 0.2 * np.sin(v)
    np.testing.assert_allclose(actual[:, 0], np.cos(a) * np.cos(azimuth), atol=2e-10)
    np.testing.assert_allclose(gradient[:, 0, 0], -np.sin(a) * np.cos(azimuth), atol=2e-8)
    np.testing.assert_allclose(
        gradient[:, 1, 0], -np.cos(a) * np.sin(azimuth) * (1 + 0.2 * np.cos(v)), atol=2e-10
    )
    weights = np.arange(1.0, 6.0)
    integral = evaluate_lower_source_interpolant(
        values, source, probes, regions, probe_legs, quadrature_weights=weights, **options
    )
    np.testing.assert_allclose(integral, weights @ actual, atol=2e-13)
    # Scientific axes and a scalar gauge must survive pointwise,
    # differentiated and adjoint energy evaluation identically.
    factors = np.array([[1.0, -2.0], [0.3, 1.7]])
    gauge = np.array([[4.0, -0.2], [1.0, 2.3]])
    multi_options = dict(
        mu_derivatives=slopes[..., None] * factors,
        endpoint_values=endpoints[..., None] * factors + gauge,
        footprint_derivatives=curvature[..., None] * factors,
        cap_coordinate="angle",
    )
    multi_values = values[..., None] * factors + gauge
    value, derivative = evaluate_lower_source_interpolant(
        multi_values, source, probes, regions, probe_legs, derivatives=True, **multi_options
    )
    np.testing.assert_allclose(value, actual[..., None] * factors + gauge, atol=1e-12)
    np.testing.assert_allclose(derivative, gradient[..., None] * factors, atol=2e-10)
    integral = evaluate_lower_source_interpolant(
        multi_values,
        source,
        probes,
        regions,
        probe_legs,
        quadrature_weights=weights,
        **multi_options,
    )
    np.testing.assert_allclose(integral, np.einsum("p,pij->ij", weights, value), atol=1e-12)


@pytest.mark.parametrize(
    ("direct_lower", "saved_direct"), [(False, False), (True, False), (False, True)]
)
def test_steady_loop_uses_one_source_representation_and_obeys_stokes(
    endpoint_geometry, monkeypatch, direct_lower, saved_direct
):
    """A rotational E has known nonzero circulation on dipole charts."""
    from scripts.tools.check_igrf_boundary_field import endpoint_coordinates

    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/steady_check.py"
    )
    functions = runpy.run_path(str(path))
    loop = functions["steady_loop"]
    calls = []

    def fields(h, geometry, field, table, **options):
        calls.append(options["direct_lower"])
        x = table["points"]
        E = np.column_stack((-x[:, 1], x[:, 0], np.zeros(len(x))))
        return np.zeros_like(E), E, E[..., None]

    monkeypatch.setitem(loop.__globals__, "boundary_values", fields)
    h = dict(lower_source_breakpoints=[0.5], trial_lower_interface_intervals=4)
    if saved_direct:
        del h["lower_source_breakpoints"]
        h["lower_source_representation"] = np.array("direct-green")
    geometry = endpoint_geometry[2]
    for region, lower in (("closed", True), ("cap", True), ("cap", False)):
        for leg in (0, 1):
            result = loop(
                h,
                geometry,
                dipole,
                region=region,
                angle=0.8,
                longitude=0.7,
                leg=leg,
                lower=lower,
                order=12,
                source_order=12,
                cap_m=1,
                direct_lower=direct_lower,
            )
            da, dv = result["half_widths"]
            u = endpoint_coordinates(region, np.array([0.8 - da, 0.8 + da]))[0]
            radius = INNER if lower else OUTER
            # Stokes: curl(-y,x,0)=2e_z, with oriented chart area.
            expected = 2 * dv * radius**3 * (1 / u[1] - 1 / u[0])
            np.testing.assert_allclose(result["circulation"], expected, atol=2e-7, rtol=3e-5)
    assert calls == [direct_lower] * 6


@pytest.mark.parametrize("direct_lower", [False, True])
def test_interface_check_uses_the_selected_source_representation(
    endpoint_geometry, monkeypatch, direct_lower
):
    """A direct-source check must not silently use saved gradients."""
    path = (
        Path(__file__).parents[1]
        / "docs/validation/igrf_interface_transmission_2026-10-24/steady_check.py"
    )
    functions = runpy.run_path(str(path))
    check = functions["interface_checks"]
    calls = []

    def fields(h, geometry, field, table, **options):
        calls.append((options["lower"], options["direct_lower"]))
        E = np.ones_like(table["points"])
        return np.zeros_like(E), E, E[..., None]

    monkeypatch.setitem(check.__globals__, "boundary_values", fields)
    h = dict(
        trial_upper_interface_start=0,
        trial_upper_potential_coordinates=np.empty((0, 0)),
        current_amplitudes=np.eye(6),
        steady=np.zeros(6),
        current_longitude_degree=1,
    )
    rows = check(
        h,
        endpoint_geometry[2],
        dipole,
        angles=[0.01, 0.005],
        longitudes=8,
        source_order=12,
        cap_m=1,
        direct_lower=direct_lower,
    )
    assert len(rows) == 3
    assert calls == [(True, direct_lower), (False, direct_lower)]
