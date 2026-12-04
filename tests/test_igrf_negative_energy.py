"""Negative-energy diagnosis must not repair the underlying form."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def check(monkeypatch):
    """Load the diagnostic without running its real-data calculation."""
    directory = (
        Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24"
    )
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "negative_energy_check.py"))


def test_negative_probe_returns_original_coordinates(check):
    """The source-coordinate change preserves the negative direction."""
    H = np.array([[2.0, 2.2], [2.2, 2.0]])
    original = H.copy()
    fields, report = check["negative_directions"](H, np.array([[3.0]]), 1)
    assert fields.shape == (2, 1)
    np.testing.assert_array_equal(H, original)
    np.testing.assert_allclose(fields.T @ H @ fields, [[-0.1]], atol=2e-15)
    np.testing.assert_allclose(report["eigenvalues"], [-0.1], atol=2e-15)
    assert report["eigensystem_absolute_residual"] < 1e-14


def test_positive_form_has_no_negative_probe(check):
    """Positive energy must not acquire an artificial failing mode."""
    fields, report = check["negative_directions"](
        np.array([[2.0, 0.2], [0.2, 2.0]]), np.array([[3.0]]), 1
    )
    assert fields.shape == (2, 0)
    assert report["eigenvalues"] == []


def test_current_difference_preserves_a_field_lost_in_rounded_energies(check):
    """Two nearly identical currents retain a physical difference."""
    from apex_height_solve import replace_work_columns

    eps = 2.0**-32
    fields = np.array([[1, 1, 0.25], [0, eps, 0.5], [0, 0, 1]])
    gram = fields.T @ fields
    change = np.array([-1.0, 1.0, 0.0])
    assert change @ gram @ change == 0.0
    diff = (fields @ change)[:, None]
    assert (diff.T @ diff).item() == eps**2
    replace_work_columns(gram, [1], diff.T @ fields, diff.T @ diff)
    new_fields = np.column_stack((fields[:, 0], diff, fields[:, 2]))
    np.testing.assert_array_equal(gram, new_fields.T @ new_fields)
    # The physical source amplitudes can be large while the field,
    # its energy and its signed coupling to the third source are not.
    rate = np.array([0.0, 1 / eps, 0.5])
    magnetic_field = fields @ np.array([-1 / eps, 1 / eps, 0.5])
    np.testing.assert_array_equal(new_fields @ rate, magnetic_field)
    assert rate @ gram @ rate == magnetic_field @ magnetic_field


def test_field_work_needs_every_local_current_in_the_solved_parent(check, tmp_path, monkeypatch):
    """An older patch bank can have the right grid but miss returns."""
    import apex_height_energy as energy

    ell = np.array([1, 2])
    tag = dict(geometry_sha256="same", apex_edges=[INNER, OUTER])
    global_rows = np.arange(166.0).reshape(1, 2, 83)
    local = np.arange(6.0).reshape(1, 2, 3)

    def read(path, provenance, *, keys):
        if path.name.startswith("crossed-apex-global"):
            return dict(loads=global_rows, columns=np.arange(83), degrees=ell), dict(
                tag, field_rule=[2, 1, 4]
            )
        loads = local[..., :-1] if path.name == "old" else local
        return dict(loads=loads, active=[0], degrees=ell, radii=[1.3], shells=[0]), dict(
            tag, rule=[2, 1, 4, 6, 10]
        )

    monkeypatch.setattr(energy, "read_arrays", read)
    idx = np.array([0, 82])
    with pytest.raises(ValueError, match="2 local currents; the solved parent needs 3"):
        list(energy.load_columns(tmp_path, {}, [], [tmp_path / "old"], [], idx, 5))
    original, complete = energy.load_columns(tmp_path, {}, [], [tmp_path / "full"], [], idx, 5)
    np.testing.assert_array_equal(original[2], global_rows[..., idx])
    np.testing.assert_array_equal(complete[1], [2, 3, 4])
    np.testing.assert_array_equal(complete[2], local)


def test_volume_component_split_keeps_cross_terms(check):
    """The directly summed field agrees with every component pairing."""
    basis = SHBasis(1, 1, legendre_method="scipy")
    rng = np.random.default_rng(382)
    current = dict(
        basis=basis,
        coefficients=rng.normal(size=(2, 3, 3, 2)),
        source="independent-segments",
        current_field="free",
    )
    chi, U = rng.normal(size=(2, 3, 2))
    split, a, b = check["component_fields"](current, chi, U)
    gram = check["magnetic_volume_gram"](split, a, b, order=40, green_order=48)
    p, j = slice(2, 4), slice(4, 6)
    np.testing.assert_allclose(
        gram[:2, :2], gram[p, p] + gram[j, j] + gram[p, j] + gram[j, p], rtol=3e-15, atol=2e-15
    )
    assert np.all(np.linalg.eigvalsh(gram[:2, :2]) > 0)
    assert np.linalg.norm(gram[p, j] + gram[j, p]) > 0.01


def test_toroidal_volume_energy_has_analytic_normalization(check):
    """Uniform j_z gives B_phi=j_z*r*sin(theta)/2 in audit units."""
    basis = SHBasis(1, 1, legendre_method="scipy")
    index = np.flatnonzero(np.asarray(basis.m) == 0).item()
    amplitudes = np.array([0.7, -0.3])
    coefficients = np.zeros((2, 3, 3, 2))
    coefficients[0, 0, index] = amplitudes
    coefficients[:, 1, index] = np.sqrt(OUTER - INNER) / 2 * amplitudes
    current = dict(
        basis=basis, coefficients=coefficients, source="independent-segments", current_field="free"
    )
    expected = 2 * np.pi / 15 * (OUTER**5 - INNER**5) * np.outer(amplitudes, amplitudes)
    np.testing.assert_allclose(check["toroidal_gram"](current, order=24), expected, rtol=3e-15)
    zeros = np.zeros((3, 2))
    direct = check["magnetic_volume_gram"](current, zeros, zeros, order=24, green_order=24)
    np.testing.assert_allclose(direct, expected, rtol=3e-15)
