"""Independent flux identities for the source-based IGRF observer."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import pytest
from kompe import SHBasis
from scipy.integrate import quad
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def observer(monkeypatch):
    """Load the independent CPU validation observer."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import dynamic_current_flux

    return dynamic_current_flux


@pytest.mark.parametrize("changed", [None, "contents", "full_trial", "geometry", "tied_test"])
def test_sheet_refinement_preserves_fields_and_separates_levels(monkeypatch, tmp_path, changed):
    """Keep verified fields fixed and reset each level's integral."""
    import hashlib
    import json
    import runpy

    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    main = runpy.run_path(str(directory / "sheet_flux_check.py"))["main"]
    fixed, reference, geometry = (
        tmp_path / f"{s}.npz" for s in ("fixed", "reference", "geometry")
    )
    tests = np.array([[1.0, 0], [0, 1], [0, 0]])
    if changed == "tied_test":
        tests[-1, 0] = 1
    current_map = np.array([[1.0, 2], [3, 4], [5, 6]])
    np.savez(fixed, potential_amplitudes=tests, current_amplitudes=current_map)
    np.savez(reference, unused=0)
    reference.with_suffix(".json").write_text("{}")
    np.savez(geometry, unused=0)
    digest = hashlib.sha256(fixed.read_bytes()).hexdigest()
    report = dict(
        sha256="changed" if changed == "contents" else digest,
        full_trial=changed == "full_trial",
        reference_sha256="trial",
        geometry_sha256="changed" if changed == "geometry" else "geometry",
        options=dict(reference=str(reference), potential_order=3, potential_longitudes=2),
    )
    fixed.with_suffix(".json").write_text(json.dumps(report))
    regular = np.arange(15, dtype=float).reshape(5, 3)
    h = dict(trial_upper_interface_start=2, current_degree=0, current_longitude_degree=0)
    monkeypatch.setitem(
        main.__globals__,
        "read_steady",
        lambda path: (
            h,
            {"cap": "sheet-geometry"},
            dict(sha256="trial", geometry=str(geometry), provenance={str(geometry): "geometry"}),
        ),
    )
    monkeypatch.setitem(main.__globals__, "saved_current_coordinates", lambda h: (regular, None))
    charges = np.array([[1.0, 0], [0, 0], [0, 2], [3, 4]])
    points = np.arange(12, dtype=float).reshape(4, 3)

    def sources(trial, geometry, amplitudes, **kwargs):
        np.testing.assert_array_equal(amplitudes, tests[:2])
        assert kwargs == dict(order=3, longitudes=2, degree=1, radial_source="continuous")
        return points, None, charges, None

    calls = []

    def sheet(region, p, c, longitude, amplitudes, *, along_order, rtol, poisson_radius):
        assert region == "sheet-geometry" and poisson_radius == INNER and rtol == 1e-10
        np.testing.assert_array_equal(longitude, [0, 0, np.pi])
        np.testing.assert_array_equal(amplitudes, (regular[3:] @ current_map).reshape(2, 1, 2))
        calls.append(along_order)
        return (c.T @ p[:, :2]) * along_order, dict(evaluations=1)

    monkeypatch.setitem(main.__globals__, "potential_sources", sources)
    monkeypatch.setitem(main.__globals__, "sheet_flux_pairing", sheet)
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "--fixed-pairing",
            str(fixed),
            "--along-orders",
            "4",
            "6",
            "--output",
            str(output),
        ],
    )
    if changed:
        with pytest.raises(SystemExit):
            main()
        assert not output.exists() and not calls
        return
    main()
    result = json.loads(output.read_text())
    assert result["complete"] and not result["full_model_accepted"]
    assert result["provenance"][str(fixed)] == digest
    assert calls == [4, 6]
    for order, level in zip(calls, result["levels"], strict=True):
        assert level["complete"] and level["completed_points"] == 3
        np.testing.assert_array_equal(level["pairing"], (charges.T @ points[:, :2]) * order)


def circle(radius, theta, count=96):
    """Positive north-cap boundary and its weighted line tangent."""
    phi = 2 * np.pi * np.arange(count) / count
    points = radius * np.column_stack(
        (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.full_like(phi, np.cos(theta)),
        )
    )
    tangent = (
        radius
        * np.sin(theta)
        * 2
        * np.pi
        / count
        * np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    )
    return points, tangent


@pytest.mark.parametrize("radius", [0.4, 0.7])
@pytest.mark.parametrize("theta", [0.3, 1.2, 2.0])
def test_current_flux_recovers_uniform_interior_field(observer, radius, theta):
    """j=-sin(theta)*e_phi in a shell gives Bz=-2*(R-a)/3 inside."""
    z, w = roots_legendre(24)
    r, wr = 1.25 + 0.25 * z, 0.25 * w
    mu, phi = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(64) / 64)
    normal = np.stack(
        (np.sqrt(1 - mu * mu) * np.cos(phi), np.sqrt(1 - mu * mu) * np.sin(phi), mu), axis=-1
    )
    current = np.stack((normal[..., 1], -normal[..., 0], np.zeros_like(mu)), axis=-1)
    points = (r[:, None, None, None] * normal).reshape(-1, 3)
    measure = wr[:, None, None] * r[:, None, None] ** 2 * w[None, :, None] * 2 * np.pi / 64
    weights = (measure[..., None] * current).reshape(-1, 3, 1) * np.array([1.0, -0.4])
    x, dl = circle(radius, theta)
    flux = observer.current_flux_edges(x, dl, points, weights).sum(axis=0)
    expected = -2 * (1.5 - 1.0) / 3 * np.pi * (radius * np.sin(theta)) ** 2 * np.array([1.0, -0.4])
    np.testing.assert_allclose(flux, expected, rtol=2e-10, atol=2e-12)
    np.testing.assert_allclose(
        observer.current_flux_edges(x, -dl, points, weights).sum(axis=0),
        -expected,
        rtol=2e-10,
        atol=2e-12,
    )


def test_radial_current_elements_have_zero_spherical_flux(observer):
    """Verify the omitted return contribution also without the gauge."""
    x, dl = circle(1.1, 0.8, 256)
    sources = np.array([[0.2, 0.1, 0.3], [-0.8, 1.2, 1.3], [0.2, -0.5, -0.1]])
    currents = sources[:, :, None] * np.array([1.2, -0.3])
    # Direct unmodified vector potential: no radial subtraction here.
    distance = np.linalg.norm(x[:, None] - sources, axis=-1)
    A = ((1 / (4 * np.pi * distance)) @ currents.reshape(len(sources), -1)).reshape(len(x), 3, -1)
    np.testing.assert_allclose(np.einsum("pc,pcf->f", dl, A), 0, atol=3e-16)
    np.testing.assert_allclose(
        observer.current_flux_edges(x, dl, sources, currents), 0, atol=3e-17
    )


def test_inner_moments_match_independent_biot_savart_projection(observer):
    """Project the Cartesian Biot--Savart field of off-axis elements."""
    from scripts.tools.check_igrf_source_solve import spherical_arrays

    sources = np.array([[0.2, 0.1, 1.2], [-0.8, 1.2, 0.3], [0.2, -1.5, -0.1]])
    currents = np.arange(18, dtype=float).reshape(3, 3, 2) / 7 - 1
    radius, basis = 0.4, SHBasis(5, 5, legendre_method="scipy")
    z, w = roots_legendre(24)
    mu, phi = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(48) / 48)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    delta = radius * n[:, None] - sources
    field = np.cross(currents[None], delta[..., None], axisa=2, axisb=2, axisc=2)
    field = np.sum(
        field / (4 * np.pi * np.linalg.norm(delta, axis=-1)[..., None, None] ** 3), axis=1
    )
    normal = np.einsum("pc,pcf->pf", n, field)
    Y = spherical_arrays(radius * n, basis, include_gradient=False)[2]
    norm = 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    measured = Y.T @ (np.repeat(w * 2 * np.pi / 48, 48)[:, None] * normal) / norm[:, None]
    np.testing.assert_allclose(
        observer.inner_normal_moments(sources, currents, basis, radius=radius),
        measured,
        rtol=2e-10,
        atol=3e-14,
    )
    # The three smooth tests chi=n_x,n_y,n_z check the weak Stokes
    # sign, radius and trailing test/field axes without harmonic data.
    area = np.repeat(w * 2 * np.pi / 48, 48)
    weights = -radius * np.cross(n[:, None], np.eye(3)[None]).transpose(0, 2, 1)
    weights *= area[:, None, None]
    weak = observer.current_flux_edges(radius * n, weights, sources, currents).sum(axis=0)
    np.testing.assert_allclose(weak, radius**2 * n.T @ (area[:, None] * normal), atol=4e-15)


@pytest.mark.parametrize("sparse", [False, True])
def test_continuous_sheet_poisson_pairing_matches_stokes(observer, geometry, sparse):
    """Compare scalar-source and vector-weight surface identities."""
    radius, count = 0.5, 48
    z, w = roots_legendre(24)
    mu, v = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(count) / count)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(v), np.sqrt(1 - mu**2) * np.sin(v), mu), axis=-1
    ).reshape(-1, 3)
    area = np.repeat(w * 2 * np.pi / count, count)
    amplitudes = np.zeros((2, 5, 2))
    amplitudes[0, 1, 0], amplitudes[1, 2, 1] = 1.2, -0.4
    weights = -radius * np.cross(n[:, None], np.eye(3)[None]).transpose(0, 2, 1)
    weights *= area[:, None, None]
    stokes, _ = observer.sheet_flux_pairing(
        geometry["cap"], radius * n, weights, v.ravel(), amplitudes, along_order=24, rtol=1e-9
    )
    from scipy.sparse import csr_array

    charges = 2 * area[:, None] * n
    poisson, _ = observer.sheet_flux_pairing(
        geometry["cap"],
        radius * n,
        csr_array(charges) if sparse else charges,
        v.ravel(),
        amplitudes,
        along_order=24,
        rtol=1e-9,
        poisson_radius=radius,
    )
    np.testing.assert_allclose(poisson, stokes, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("longitude_shift", [0.0, 0.043])
def test_source_measure_recovers_analytic_dipole_volume_and_sheet_currents(
    observer, geometry, longitude_shift
):
    """Check volume/log measures and zero-width sheet strength."""
    degree, m = 1, 2
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    regular = np.zeros((3 * size + 2 * width, 4))
    regular[0, 0] = 1
    # (P0+P1)/(2*t)=1: both caps carry ordinary constant alpha.
    for leg in (0, 1):
        regular[(1 + leg) * size, 1] = 0.5
        regular[(1 + leg) * size + width, 1] = 0.5
        regular[3 * size + leg * width, 2] = 1
    logarithmic = np.zeros((width, 4))
    logarithmic[0, 3] = 1
    total = np.zeros((3, 4))
    for _, _, direction, density in observer.current_source_quadrature(
        geometry,
        regular,
        logarithmic,
        degree=degree,
        longitude_degree=m,
        order=32,
        longitudes=16,
        along_order=24,
        longitude_shift=longitude_shift,
    ):
        total += (direction[..., None] * density[:, None]).sum(axis=0)
    closed = -8 * np.pi / 3 * (1 - INNER / OUTER) ** 1.5
    sheet = -4 * np.pi * INNER / OUTER**2 * np.sqrt(1 - INNER / OUTER)
    logarithm = quad(
        lambda u: (
            -4
            * np.pi
            * INNER
            / u**2
            * np.sqrt(1 - INNER / u)
            * np.log((OUTER - u) / (OUTER - INNER))
        ),
        INNER,
        OUTER,
        epsabs=1e-11,
    )[0]
    np.testing.assert_allclose(total[:2], 0, atol=2e-12)
    np.testing.assert_allclose(
        total[2], [closed, -closed, sheet, logarithm], rtol=1e-7, atol=2e-10
    )


@pytest.mark.parametrize("region", ["closed", "cap"])
@pytest.mark.parametrize("logs", [False, True])
@pytest.mark.parametrize("fields", [2, 5])
def test_relative_volume_pairing_preserves_curved_sources(
    observer, geometry, region, logs, fields
):
    """Continuous longitude agrees with a well-separated direct sum.

    Check both leg signs, logarithmic current terms, normalization of
    the traced geometry, sparse tests and invariance to the arbitrary
    origin used to parameterize each source-longitude integral.
    """
    from potential_current_energy import source_current_pairing
    from scipy.sparse import csr_array
    from volume_current_pairing import volume_flux_pairing

    rng = np.random.default_rng(270)
    degree, m = 1, 2
    regular = rng.normal(size=(40, fields))
    logarithmic = rng.normal(size=(5, fields)) if logs else None
    points = rng.normal(size=(9, 3))
    points *= 0.6 / np.linalg.norm(points, axis=1)[:, None]
    charges = rng.normal(size=(9, 3))
    rule = roots_legendre(3)
    fraction, weight = (rule[0][0] + 1) / 2, rule[1][0] / 2
    for family, sources, direction, density in observer.current_source_quadrature(
        geometry,
        regular,
        logarithmic,
        degree=degree,
        longitude_degree=m,
        order=10,
        longitudes=96,
        along_order=3,
    ):
        if family == region:
            expected = (
                source_current_pairing(points, charges, sources, direction, density, radius=0.6)
                / weight
            )
            break
    for shift in (0.0, 0.47):
        for rule in (
            dict(rtol=1e-10),
            dict(source_longitudes=96, longitude_shift=shift),
            dict(relative_order=48),
        ):
            actual, report = volume_flux_pairing(
                geometry[region],
                points,
                csr_array(charges),
                np.arctan2(points[:, 1], points[:, 0]) + shift,
                regular,
                logarithmic,
                degree=degree,
                longitude_degree=m,
                fraction=fraction,
                order=10,
                radius=0.6,
                **rule,
            )
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=5e-14)
            if "rtol" in rule:
                assert report["evaluations"] > 0
            else:
                assert report["estimated_absolute_error"] is None


@pytest.mark.parametrize("count", [5, 17])
@pytest.mark.parametrize("shift", [0.0, 0.43])
def test_volume_fourier_contraction_keeps_folded_modes(observer, geometry, count, shift):
    """Factor the exact periodic sum, even on an undersampled grid.

    Low counts intentionally alias. The optimization must preserve that
    quadrature, not silently discard high modes or their offset phases.
    """
    from potential_current_energy import source_current_pairing
    from scipy.sparse import csr_array
    from volume_current_pairing import volume_flux_pairing

    rng = np.random.default_rng(190)
    regular = rng.normal(size=(40, 7))
    logarithmic = rng.normal(size=(5, 7))
    points = rng.normal(size=(9, 3))
    points *= 0.6 / np.linalg.norm(points, axis=1)[:, None]
    charges = csr_array(rng.normal(size=(9, 3)))
    for region, x, tangent, density in observer.current_source_quadrature(
        geometry,
        regular,
        logarithmic,
        degree=1,
        longitude_degree=2,
        order=10,
        longitudes=count,
        along_order=1,
        longitude_shift=shift,
    ):
        if region == "sheet":
            break
        expected = source_current_pairing(points, charges, x, tangent, density, radius=0.6)
        actual, _ = volume_flux_pairing(
            geometry[region],
            points,
            charges,
            np.zeros(len(points)),
            regular,
            logarithmic,
            degree=1,
            longitude_degree=2,
            fraction=0.5,
            order=10,
            radius=0.6,
            source_longitudes=count,
            longitude_shift=shift,
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=5e-14)


def test_relative_volume_pairing_resolves_near_boundary_approach(observer, geometry):
    """Near-contact longitude integration is independent of its origin.

    Place the target immediately below one of the sampled source
    curves. No source is shifted off that physical curve or softened;
    the two rules use different integration origins and tolerances.
    """
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from volume_current_pairing import volume_flux_pairing

    rng = np.random.default_rng(571)
    regular = rng.normal(size=(40, 2))
    angle = (roots_legendre(12)[0][3] + 1) * np.pi / 4
    longitude = np.array([0.31, 1.17, 4.08])
    labels = np.column_stack((np.full(3, angle), longitude, np.ones(3)))
    points = tube_jacobian(geometry["cap"], labels)[0].reshape(-1, 3)
    values = []
    for origin, tolerance in [(0.0, 1e-7), (0.37, 1e-9)]:
        value, _ = volume_flux_pairing(
            geometry["cap"],
            points,
            np.eye(6),
            np.repeat(longitude, 2) + origin,
            regular,
            None,
            degree=1,
            longitude_degree=2,
            fraction=0.9999,
            order=12,
            radius=INNER,
            rtol=tolerance,
        )
        values.append(value)
    np.testing.assert_allclose(values[0], values[1], rtol=3e-9, atol=2e-12)


def test_near_endpoint_longitude_quadrature_converges_without_new_current_modes(
    observer, geometry
):
    """Smooth FACs still require resolving the near-source kernel.

    Only the periodic integration count changes. The reference uses
    adaptive relative longitude on the same curved sources; neither
    calculation alters the field-line fraction or the current basis.
    """
    from scripts.tools.check_igrf_tube_field import tube_jacobian
    from volume_current_pairing import volume_flux_pairing

    regular = np.random.default_rng(571).normal(size=(40, 2))
    angle = (roots_legendre(12)[0][3] + 1) * np.pi / 4
    longitude = np.array([0.31, 1.17, 4.08])
    labels = np.column_stack((np.full(3, angle), longitude, np.ones(3)))
    points = tube_jacobian(geometry["cap"], labels)[0].reshape(-1, 3)
    args = (geometry["cap"], points, np.eye(6), np.repeat(longitude, 2), regular, None)
    options = dict(degree=1, longitude_degree=2, fraction=0.999, order=12, radius=INNER)
    reference, _ = volume_flux_pairing(*args, **options, rtol=1e-10)
    errors = []
    for count in (128, 512, 2048, 8192):
        value, _ = volume_flux_pairing(*args, **options, source_longitudes=count)
        errors.append(np.linalg.norm(value - reference) / np.linalg.norm(reference))
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 3e-8
    # Cluster quadrature points, not physical modes. Forty-eight
    # nodes on each half-period resolve what 8192 uniform points do not.
    value, _ = volume_flux_pairing(*args, **options, relative_order=48)
    np.testing.assert_allclose(value, reference, rtol=2e-11, atol=2e-14)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("shared_longitudes", [False, True])
def test_relative_volume_full_form_and_contracted_fields_agree(
    observer, geometry, sparse, shared_longitudes, capsys
):
    """Kernel moments preserve all matrix columns and both test axes."""
    from scipy.sparse import csr_array
    from volume_current_pairing import volume_flux_pairing

    rng = np.random.default_rng(82)
    points = rng.normal(size=(135, 3))
    points *= 0.6 / np.linalg.norm(points, axis=1)[:, None]
    if shared_longitudes:
        longitude = np.repeat([0.0, 0.41, 1.8], 70)
        theta = rng.uniform(0.1, 3.0, len(longitude))
        points = 0.6 * np.column_stack(
            (np.sin(theta) * np.cos(longitude), np.sin(theta) * np.sin(longitude), np.cos(theta))
        )
    else:
        longitude = np.arctan2(points[:, 1], points[:, 0])
    charges = rng.normal(size=(len(points), 6))
    charges[128:] = 0  # Empty and partially supported longitude groups.
    charges[:, 2] = 0
    tests, currents = rng.normal(size=(6, 3)), rng.normal(size=(40, 4))
    currents[:, 0] = 0
    options = dict(
        degree=1, longitude_degree=2, fraction=0.95, order=5, radius=0.6, relative_order=32
    )
    matrix, _ = volume_flux_pairing(
        geometry["cap"],
        points,
        csr_array(charges) if sparse else charges,
        longitude,
        np.eye(40),
        None,
        progress=True,
        **options,
    )
    assert capsys.readouterr().out.count("Integrated volume source angles cap") == 2
    values, _ = volume_flux_pairing(
        geometry["cap"], points, charges @ tests, longitude, currents, None, **options
    )
    np.testing.assert_allclose(values, tests.T @ matrix @ currents, rtol=2e-12, atol=3e-15)
    np.testing.assert_array_equal(values[:, 0], 0)
    np.testing.assert_array_equal(matrix[2], 0)
    periodic_options = {k: v for k, v in options.items() if k != "relative_order"}
    periodic, _ = volume_flux_pairing(
        geometry["cap"],
        points,
        charges @ tests,
        longitude,
        currents,
        None,
        **periodic_options,
        source_longitudes=256,
    )
    np.testing.assert_allclose(values, periodic, rtol=2e-11, atol=3e-14)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("longitudes", [16, 144])
@pytest.mark.parametrize("radial_source", ["continuous", "nodal"])
def test_sparse_source_panels_match_columnwise_preparation(
    observer, geometry, longitudes, radial_source, capsys
):
    """One geometry traversal preserves all weak sources and traces."""
    from weak_potential_energy import potential_sources

    size = len(SHBasis(3, 3).n)
    trial = dict(
        lower_potential_harmonics=np.eye(size),
        lower_potential_harmonic_degree=3,
        lower_interface_intervals=2,
        projection=None,
    )
    amplitudes = np.random.default_rng(181).normal(size=(size, 259))
    options = dict(order=4, longitudes=longitudes, radial_source=radial_source)
    points, tangents, sparse, moments = potential_sources(
        trial, geometry, amplitudes, degree=None, sparse=True, progress=True, **options
    )
    output = capsys.readouterr().out
    assert output.count("Prepared potential-source block") == 8
    assert "Combining potential-source blocks" in output
    assert moments is None
    columns = []
    selected = [0, 128, 258]
    for a in amplitudes[:, selected].T:
        x, t, charges, moments = potential_sources(
            trial, geometry, a[:, None], degree=2, **options
        )
        np.testing.assert_array_equal(points, x)
        np.testing.assert_array_equal(tangents, t)
        assert moments.shape == (len(SHBasis(2, 2).n), 1)
        columns.append(charges)
    np.testing.assert_allclose(
        sparse[:, selected].toarray(), np.hstack(columns), rtol=2e-12, atol=3e-14
    )
    weights = np.random.default_rng(182).normal(size=(259, 2))
    _, _, contracted, _ = potential_sources(
        trial, geometry, amplitudes @ weights, degree=None, **options
    )
    np.testing.assert_allclose(sparse @ weights, contracted, rtol=2e-11, atol=3e-12)
    assert capsys.readouterr().out == ""


def test_parallel_volume_moments_preserve_fields_and_support():
    """Check concurrent products in a fresh, one-BLAS-thread process.

    The local OpenMP BLAS is unsafe under nested parallel products.
    Set its environment before import, independently of pytest's BLAS.
    """
    directory = Path(__file__).parents[1]
    environment = os.environ | dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"
    )
    environment["PYTHONPATH"] = os.pathsep.join(sys.path)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    script = dedent("""
        import sys
        sys.path.insert(0, 'docs/validation/igrf_interface_transmission_2026-10-24')
        import numpy as np
        from scipy.sparse import csr_array
        from tests.test_igrf_source_solve import geometry
        from volume_current_pairing import volume_flux_pairing

        rng = np.random.default_rng(314)
        longitude = np.repeat([0., .41, 1.8, 2.7], 135)
        theta = rng.uniform(.1, 3., len(longitude))
        points = .6 * np.column_stack((np.sin(theta)*np.cos(longitude),
                                      np.sin(theta)*np.sin(longitude), np.cos(theta)))
        charges = rng.normal(size=(len(points), 11))
        charges[:, [0, 2, 6, 7, 10]] = 0
        charges[-135:] = 0
        regular = rng.normal(size=(40, 7))
        logarithmic = rng.normal(size=(5, 7))
        regular[:, 2] = logarithmic[:, 2] = 0
        for a in (points, charges, longitude, regular, logarithmic):
            a.flags.writeable = False
        options = dict(degree=1, longitude_degree=2, fraction=.9993855036262131,
                       order=5, radius=.6, relative_order=32)
        for region, chart in geometry.__wrapped__().items():
            reference, _ = volume_flux_pairing(chart, points, charges, longitude,
                                               regular, logarithmic, **options)
            for weights in (charges, csr_array(charges)):
                for workers in (2, 4):
                    args = (chart, points, weights, longitude, regular, logarithmic)
                    value, _ = volume_flux_pairing(*args, **options, workers=workers)
                    np.testing.assert_allclose(value, reference, rtol=2e-12, atol=3e-15)
                    np.testing.assert_array_equal(value[[0, 2, 6, 7, 10]], 0)
                    np.testing.assert_array_equal(value[:, 2], 0)
                    repeated, _ = volume_flux_pairing(*args, **options, workers=workers)
                    np.testing.assert_array_equal(value, repeated)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=directory,
        env=environment,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("workers,relative_order", [(0, 16), (-1, 16), (2, None)])
def test_volume_workers_require_supported_execution(observer, workers, relative_order):
    """Reject unsupported execution choices at the observer boundary."""
    from volume_current_pairing import volume_flux_pairing

    with pytest.raises(ValueError, match="longitude workers"):
        volume_flux_pairing(
            {},
            np.empty((0, 3)),
            np.empty((0, 0)),
            np.empty(0),
            np.empty((0, 0)),
            None,
            degree=1,
            longitude_degree=2,
            fraction=0.5,
            order=5,
            radius=0.6,
            relative_order=relative_order,
            rtol=1e-8 if relative_order is None else None,
            workers=workers,
        )


@pytest.mark.parametrize("count", [8, 32])
def test_relative_volume_fft_keeps_all_modes_and_offset_phases(observer, count):
    """FFT evaluation is an exact finite sum, even above its Nyquist."""
    from volume_current_pairing import _longitude_values

    rng = np.random.default_rng(614)
    coefficients = rng.normal(size=(3, 17, 2, 5)) + 1j * rng.normal(size=(3, 17, 2, 5))
    orders = np.fft.fftfreq(17, d=1 / 17)
    longitude = 0.37 + np.arange(count) * (2 * np.pi / count)
    for offset in (0.0, 0.19):
        expected = np.einsum(
            "vo,aolc->valc", np.exp(1j * (longitude[:, None] + offset) * orders), coefficients
        ).real
        np.testing.assert_allclose(
            _longitude_values(coefficients, orders, longitude, offset),
            expected,
            rtol=3e-13,
            atol=4e-14,
        )


@pytest.mark.parametrize("longitude_shift", [0.0, 0.41])
def test_continuous_sheet_pairing_matches_independent_source_sum(
    observer, geometry, longitude_shift
):
    """An off-sheet loop checks phases, both curved legs and dt/df."""
    width = 5
    regular = np.zeros((5 * width, 2))
    sheets = regular[3 * width :].reshape(2, width, 2)
    sheets[0, 1, 0], sheets[1, 4, 1] = 1, -0.3
    x, dl = circle(0.5, 0.8, 48)
    # Tilt the loop away from the symmetry axis so both Fourier
    # fields have nonzero flux; a relative tolerance alone cannot
    # certify an integral whose exact value vanishes by symmetry.
    a, b = 0.6, 0.37
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rz = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    rotation = Rz @ Ry
    x, dl = x @ rotation.T, dl @ rotation.T
    expected = np.zeros(2)
    for family, sources, direction, density in observer.current_source_quadrature(
        geometry,
        regular,
        None,
        degree=0,
        longitude_degree=2,
        order=4,
        longitudes=96,
        along_order=24,
    ):
        current = direction[..., None] * density[:, None]
        if family == "sheet":
            expected += observer.current_flux_edges(x, dl, sources, current).sum(axis=0)
    actual, report = observer.sheet_flux_pairing(
        geometry["cap"],
        x,
        dl,
        np.arctan2(x[:, 1], x[:, 0]) + longitude_shift,
        sheets,
        along_order=24,
        rtol=1e-10,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-13)
    assert report["estimated_absolute_error"] < 1e-11


def test_zero_sheet_flux_needs_no_quadrature(observer, geometry, monkeypatch):
    """Exactly absent currents preserve all test and field axes."""

    def unused(*args, **kwargs):
        raise AssertionError("An exactly zero source needs no adaptive solve.")

    monkeypatch.setattr(observer, "quad_vec", unused)
    x, dl = circle(0.5, 0.8, 24)
    value, report = observer.sheet_flux_pairing(
        geometry["cap"],
        x,
        dl[..., None] * np.ones(4),
        np.arange(len(x)),
        np.zeros((2, 5, 3)),
        along_order=24,
        rtol=1e-10,
    )
    np.testing.assert_array_equal(value, np.zeros((4, 3)))
    assert report["evaluations"] == 0


def test_sheet_symmetry_zero_uses_explicit_absolute_tolerance(observer, geometry):
    """Symmetry can make an observation zero for a nonzero source."""
    x, dl = circle(0.5, 0.8, 48)
    amplitudes = np.zeros((2, 3, 1))
    amplitudes[0, 1, 0] = 1  # cos(v) gives zero flux through an axisymmetric cap.
    value, report = observer.sheet_flux_pairing(
        geometry["cap"],
        x,
        dl,
        np.arctan2(x[:, 1], x[:, 0]),
        amplitudes,
        along_order=24,
        rtol=1e-10,
        atol=1e-13,
    )
    np.testing.assert_allclose(value, 0, atol=1e-13)
    assert report["estimated_absolute_error"] < 1e-13
