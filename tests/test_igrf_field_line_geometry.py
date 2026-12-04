"""Exact tilted-dipole geometry and polar-voltage controls."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import tube_radius

from tests.test_igrf_source_solve import geometry as geometry

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def reference(monkeypatch):
    """Import the diagnostic without running its command line."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return importlib.import_module("steady_voltage")


TILT = np.pi / 6
AXIS = np.array([np.sin(TILT), 0, np.cos(TILT)])
EQUATOR_X = np.array([np.cos(TILT), 0, -np.sin(TILT)])


def tilted_dipole(points):
    """Analytic tilted field and its constant-alpha particular field."""
    x = np.asarray(points)
    r = np.linalg.norm(x, axis=-1)[..., None]
    B = 3 * x * (x @ AXIS)[..., None] / r**5 - AXIS / r**3
    return B, np.stack((np.cross(x, B), np.zeros_like(B)), axis=-1), None


def exact_dipole_map(geometry, labels):
    """r=u sin(theta)^2 in a rotated magnetic frame, no tracing."""

    def position(q):
        a, v, f = q.T
        r = tube_radius(geometry["region"], a, f)[0]
        if geometry["region"] == "closed":
            u = INNER + (OUTER - INNER) * np.sin(a) ** 2
            z = np.sqrt((OUTER - INNER) / u) * np.sin(a) * f
        else:
            s, c = np.sin(a), np.cos(a)
            z = s + (1 - INNER / OUTER) * c**2 / (np.sqrt(1 - INNER / OUTER * c**2) + s) * f
        equator = np.column_stack((np.cos(v), np.sin(v), -np.tan(TILT) * np.cos(v)))
        equator /= np.sqrt(np.sum(equator**2, axis=1))[:, None]
        return r[:, None, None] * (
            np.sqrt(1 - z**2)[:, None, None] * equator[:, None]
            + z[:, None, None] * np.array([1, -1])[None, :, None] * AXIS
        )

    values = position(labels)
    # The closed analytic expression is holomorphic in these interior
    # labels. Complex steps differentiate it without subtraction noise.
    J = np.stack([position(labels + 1e-25j * e).imag / 1e-25 for e in np.eye(3)], axis=1)
    return values, J


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_variational_chart_matches_exact_tilted_dipole(reference, region):
    """Compare positions, derivatives, alignment and tube flux."""
    from field_line_geometry import traced_tube_map

    a, v, f = np.meshgrid([0.0, 0.025, 0.7], [0.7], [0, 0.4, 1], indexing="ij")
    labels = np.column_stack((a.ravel(), v.ravel(), f.ravel()))
    actual, J = traced_tube_map(tilted_dipole)(dict(region=region), labels)
    exact, expected_J = exact_dipole_map(dict(region=region), labels)
    np.testing.assert_allclose(actual, exact, atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(J, expected_J, atol=2e-8, rtol=2e-8)
    B = tilted_dipole(actual)[0]
    np.testing.assert_allclose(np.cross(J[:, 2], B), 0, atol=2e-13)
    flux = np.einsum("plc,plc->pl", B, np.cross(J[:, 0], J[:, 1])).reshape(3, 3, 2)
    np.testing.assert_allclose(
        flux[:, 1:], np.broadcast_to(flux[:, :1], (3, 2, 2)), atol=2e-10, rtol=2e-9
    )


def test_near_grazing_chart_does_not_subtract_nearly_equal_radii(reference):
    """Resolve the analytic shrinking-loop limit without offsets."""
    from field_line_geometry import traced_tube_map

    labels = np.array([[a, 0.7, 1] for a in (1e-3, 1e-5, 1e-7)])
    mapping = traced_tube_map(tilted_dipole)
    actual, J = mapping(dict(region="closed"), labels)
    exact, expected = exact_dipole_map(dict(region="closed"), labels)
    np.testing.assert_allclose(actual, exact, atol=3e-11)
    np.testing.assert_allclose(J[:, 0], expected[:, 0], atol=3e-7, rtol=3e-7)


def test_polar_variations_do_not_subtract_large_along_field_displacements(reference):
    """Test the most polar node of the order-14, three-interval rule."""
    from field_line_geometry import traced_tube_map
    from scipy.special import roots_legendre

    last_knot = np.sqrt(1 - (1 - 2 / 3) ** 2)
    edge = 2 / np.pi * np.arcsin(np.sqrt(last_knot))
    s = (edge + 1 + (1 - edge) * roots_legendre(14)[0][-1]) / 2
    angle = np.arcsin(np.sin(np.pi * s / 2) ** 2)
    labels = np.array([[angle, v, f] for v in (0.7, 2.7) for f in (0, 1)])
    exact, expected = exact_dipole_map(dict(region="cap"), labels)
    actual, J = traced_tube_map(tilted_dipole)(dict(region="cap"), labels)
    np.testing.assert_allclose(actual, exact, atol=2e-9)
    relative = np.linalg.norm(J - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
    assert relative.max() < 1e-8


@pytest.mark.parametrize("region", ["closed", "cap"])
def test_igrf_variations_differentiate_the_same_traced_positions(reference, region):
    """Independently difference neighbouring IGRF trajectories."""
    from field_line_geometry import traced_tube_map
    from scripts.tools.check_igrf_mapping import igrf_snapshot

    mapping = traced_tube_map(igrf_snapshot(), rtol=2e-12)
    label = np.array([0.7, 0.9, 0.5])
    _, J = mapping(dict(region=region), label[None])
    step = 5e-4
    for axis in range(3):
        labels = label + step * np.array([-2, -1, 1, 2])[:, None] * np.eye(3)[axis]
        points, _ = mapping(dict(region=region), labels)
        derivative = np.einsum("k,klc->lc", [1, -8, 8, -1], points) / (12 * step)
        np.testing.assert_allclose(derivative, J[0, axis], atol=3e-8, rtol=3e-8)


def test_polar_trial_represents_both_even_and_odd_radial_powers(reference):
    """Do not tie a radial vanishing order to geographic longitude."""
    a, v = np.meshgrid(np.linspace(0.05, 1.52, 12), np.arange(32) * 2 * np.pi / 32, indexing="ij")
    table = dict(
        labels=np.column_stack((a.ravel(), v.ravel(), np.ones(a.size))),
        region=np.ones(a.size, dtype=int),
        leg=np.zeros(a.size, dtype=int),
    )
    space = dict(intervals=1, radial_degree=5, longitude_degree=4)
    values = reference.voltage.potential_traces(table, **space)[0]
    # Each radial polynomial has zero grazing slope and independently
    # supplies polar orders one, two or three after the cosine factor.
    for power in (0, 1, 2):
        prescribed = (
            np.cos(a.ravel()) * (1 - (2 * a.ravel() / np.pi) ** 2) ** power * np.cos(4 * v.ravel())
        )
        state = np.linalg.lstsq(values, prescribed, rcond=None)[0]
        probe = dict(table, labels=table["labels"].copy())
        pole_angle = np.pi / 2 - 1e-5
        probe["labels"][:, 0] = pole_angle
        evaluated = reference.voltage.potential_traces(probe, **space)[0] @ state
        pole = dict(probe, labels=probe["labels"].copy())
        pole["labels"][:, 0] = np.pi / 2
        evaluated -= reference.voltage.potential_traces(pole, **space)[0] @ state
        np.testing.assert_allclose(
            evaluated / 1e-5,
            np.cos(pole_angle)
            / 1e-5
            * (1 - (2 * pole_angle / np.pi) ** 2) ** power
            * np.cos(4 * v.ravel()),
            atol=2e-11,
        )


def test_tilted_smooth_linear_polar_voltage_converges_without_radial_refinement(reference):
    """An exact physical linear jet has many geographic harmonics."""
    v = np.arange(128) * 2 * np.pi / 128
    w = np.arctan2(np.cos(TILT) * np.sin(v), np.cos(v))
    rho = np.array([0.1, 0.3, 0.6, 0.9])
    q, p = np.meshgrid(rho, v, indexing="ij")
    table = dict(
        labels=np.column_stack((np.arccos(q.ravel()), p.ravel(), np.ones(q.size))),
        region=np.ones(q.size, dtype=int),
        leg=np.zeros(q.size, dtype=int),
    )
    errors = []
    for degree in (3, 7, 11):
        space = dict(intervals=1, radial_degree=3, longitude_degree=degree)
        values = reference.voltage.potential_traces(table, **space)[0]
        state = np.linalg.lstsq(values, (q * np.cos(w)).ravel(), rcond=None)[0]
        probe = dict(
            labels=np.column_stack((np.full_like(v, np.arccos(1e-6)), v, np.ones_like(v))),
            region=np.ones(len(v), dtype=int),
            leg=np.zeros(len(v), dtype=int),
        )
        evaluated = reference.voltage.potential_traces(probe, **space)[0] @ state / 1e-6
        errors.append(np.linalg.norm(evaluated - np.cos(w)) / np.linalg.norm(np.cos(w)))
    assert errors[1] < errors[0] / 100
    assert errors[2] < errors[1] / 100
    assert errors[-1] < 1e-7


def test_endpoint_comparison_inverts_the_physical_point(reference):
    """Two label sets must refer to the same Cartesian observation."""
    from field_line_geometry import endpoint_labels

    exact = np.array([0.73, 2.1, 1.0])
    point = exact_dipole_map(dict(region="cap"), exact[None])[0][0, 1]
    labels, error = endpoint_labels(
        exact_dipole_map, dict(region="cap"), point, 1, exact + [0.002, -0.003, 0]
    )
    np.testing.assert_allclose(labels, exact, atol=1e-12)
    assert error < 1e-12


def test_loaded_tilted_dipole_voltage_converges_to_independent_cartesian_solution(
    reference, geometry
):
    """Full boundary solve: analytic Phi, ideal E, FAC and both drives.

    Phi=INNER*((e1.x)^2-(e2.x)^2)/r^3 is constant on exact dipole
    lines. Neither its electric field nor its drive is manufactured
    from the numerical trial or a projected matrix row.
    """
    from scripts.tools.check_igrf_source_solve import boundary_electric

    def fields(points, lower):
        n = points / np.linalg.norm(points, axis=1)[:, None]
        r = np.linalg.norm(points, axis=1)[:, None]
        p, q = points @ EQUATOR_X, points[:, 1]
        E = (
            1e-5
            * INNER
            * (
                3 * (p * p - q * q)[:, None] * points / r**5
                - 2 * (p[:, None] * EQUATOR_X - q[:, None] * np.array([0, 1, 0])) / r**3
            )
        )
        current_magnetic = 1e-4 * np.cross(points, tilted_dipole(points)[0])
        magnetic = current_magnetic + np.array([2e-5, -1e-5, 3e-5])
        K = np.cross(n, current_magnetic) if lower else -np.cross(n, magnetic)
        return E, K, magnetic

    def drive(field, table, geometry, *, lower):
        E, K, b = fields(table["points"], lower)
        load = boundary_electric(
            field, table["points"], b[..., None], sheet_current=K[..., None] if lower else None
        )[1][..., 0]
        return E - load

    errors = []
    for degree in (4, 8, 12):
        space = dict(intervals=1, radial_degree=9, longitude_degree=degree)
        A, rhs = reference.voltage.assemble(
            tilted_dipole,
            geometry,
            **space,
            order=12,
            longitudes=64,
            drive=drive,
            endpoint_map=exact_dipole_map,
        )
        state = np.linalg.solve(A, rhs)
        difference, scale = 0.0, 0.0
        for region in ("closed", "cap"):
            for lower in (True,) if region == "closed" else (False, True):
                a, v = np.meshgrid([0.025, 0.6, 1.4, 1.56], [0.3, 1.1, 4.1], indexing="ij")
                labels = np.column_stack((a.ravel(), v.ravel(), np.full(a.size, lower)))
                for leg in (0, 1):
                    table = reference.endpoint_table(
                        geometry, region, leg, labels, endpoint_map=exact_dipole_map
                    )
                    E = (
                        reference.voltage.electric_modes(
                            tilted_dipole, table, geometry, **space, endpoint_map=exact_dipole_map
                        )
                        @ state
                    )
                    exact = fields(table["points"], lower)[0]
                    np.testing.assert_allclose(
                        np.sum(exact * tilted_dipole(table["points"])[0], axis=1), 0, atol=1e-19
                    )
                    difference += np.sum((E - exact) ** 2)
                    scale += np.sum(exact**2)
        errors.append(np.sqrt(difference / scale))
    assert errors[1] < errors[0] / 20
    assert errors[2] < errors[1] / 20
    assert errors[-1] < 2e-5
