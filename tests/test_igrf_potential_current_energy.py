"""Independent identities for the untruncated potential/current form."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from kompe import SHBasis
from scipy.sparse import csc_array, csr_array
from scipy.special import roots_legendre
from scripts.tools.check_igrf_source_solve import spherical_arrays

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.fixture
def energy(monkeypatch):
    """Load the CPU source-integral implementation."""
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "docs/validation/igrf_interface_transmission_2026-10-24")
    )
    import potential_current_energy

    return potential_current_energy


def test_relative_longitude_refinement_can_repeat_the_same_quadrature(energy):
    """A closed current ring exposes a misleading refinement control.

    The axisymmetric pairing depends only on relative longitude.
    With 16 source nodes, 24 and 48 target nodes both give 48 relative
    offsets. Their agreement is NOT independent convergence evidence.
    A half-relative-step shift tests the previously unsampled offsets;
    it moves integration nodes, not the physical ring or scalar field.
    """
    z, w = roots_legendre(12)
    source_z = z[8]
    radius = 1.0006
    source_rho = np.sqrt(1 - source_z**2)

    def pairing(count, shift):
        mu, phi = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(count) / count)
        rho = np.sqrt(1 - mu**2)
        points = np.stack((rho * np.cos(phi), rho * np.sin(phi), mu), axis=-1).reshape(-1, 3)
        charges = (2 * mu * w[:, None] * 2 * np.pi / count).reshape(-1, 1)
        v = 2 * np.pi * np.arange(16) / 16 + shift
        sources = radius * np.column_stack(
            (source_rho * np.cos(v), source_rho * np.sin(v), np.full_like(v, source_z))
        )
        direction = (
            radius * source_rho * np.column_stack((-np.sin(v), np.cos(v), np.zeros_like(v)))
        )
        return energy.source_current_pairing(
            points, charges, sources, direction, np.full((16, 1), 2 * np.pi / 16), radius=1
        ).item()

    coarse, repeated, shifted = pairing(24, 0), pairing(48, 0), pairing(48, np.pi / 48)
    np.testing.assert_allclose(coarse, repeated, rtol=3e-14)
    assert abs(shifted - repeated) > 1e-5 * abs(repeated)


@pytest.mark.parametrize("radius", [0.4, 2.8])
@pytest.mark.parametrize("sparse", [False, True])
def test_poisson_pairing_matches_direct_biot_savart(energy, radius, sparse):
    """Check l<=5, interior/exterior sources, and two current fields.

    The comparator is a Cartesian Biot--Savart surface integral with
    chi=Y, not another inverse-Laplacian or energy implementation.
    """
    sources = np.array([[0.2, 0.1, 1.2], [-0.8, 1.2, 0.3], [0.2, -1.5, -0.1]])
    direction = np.array([[0.1, 1.2, -0.3], [0.5, -1.0, 0.2], [-0.8, 0.4, 1.1]])
    density = np.array([[0.8, -0.2], [-1.1, 0.5], [0.2, 1.7]])
    z, w = roots_legendre(32)
    mu, phi = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(64) / 64)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    x, basis = radius * n, SHBasis(5, 5, legendre_method="scipy")
    _, _, Y, gradient = spherical_arrays(x, basis)
    area = np.repeat(w * 2 * np.pi / 64, 64)
    ell = np.asarray(basis.n)
    charges = area[:, None] * Y * (ell * (ell + 1))
    delta = x[:, None] - sources
    B = np.cross(direction[None], delta) / (
        4 * np.pi * np.linalg.norm(delta, axis=-1)[..., None] ** 3
    )
    Br = np.einsum("pc,psc->ps", n, B) @ density
    expected = radius**2 * Y.T @ (area[:, None] * Br)
    measured = energy.source_current_pairing(
        x, csr_array(charges) if sparse else charges, sources, direction, density, radius=radius
    )
    np.testing.assert_allclose(measured, expected, rtol=4e-10, atol=4e-14)
    weights = (
        -radius * area[:, None, None] * np.cross(n[..., None], gradient, axisa=1, axisb=1, axisc=1)
    )
    stokes = energy.stokes_current_pairing(
        x,
        tuple(csr_array(w) if sparse else w for w in weights.transpose(1, 0, 2)),
        sources,
        direction,
        density,
    )
    np.testing.assert_allclose(stokes, expected, rtol=4e-10, atol=4e-14)


@pytest.mark.parametrize("current_count", [2, 17])
@pytest.mark.parametrize("sparse", [False, True])
def test_stokes_pairing_preserves_each_component_and_sparse_support(energy, current_count, sparse):
    """Both contraction orders equal a direct vector-potential sum."""
    from dynamic_current_flux import current_flux_edges

    rng = np.random.default_rng(24)
    points, sources, direction = (rng.normal(size=(n, 3)) for n in (19, 23, 23))
    points /= np.linalg.norm(points, axis=1)[:, None]
    sources *= 2 / np.linalg.norm(sources, axis=1)[:, None]
    weights = rng.normal(size=(19, 3, 7))
    weights[:, :, 2] = 0
    weights[:8, 0, 3:] = 0
    weights[:, :, 5] *= 1e-30
    density = rng.normal(size=(23, current_count))
    density[:, 1] = 0
    expected = current_flux_edges(
        points, weights, sources, direction[..., None] * density[:, None]
    ).sum(axis=0)
    actual = energy.stokes_current_pairing(
        points,
        tuple(csr_array(w) if sparse else w for w in weights.transpose(1, 0, 2)),
        sources,
        direction,
        density,
        batch_size=5,
    )
    np.testing.assert_allclose(actual, expected, atol=4e-15, rtol=2e-13)
    np.testing.assert_allclose(actual[5], expected[5], atol=1e-45, rtol=2e-13)
    np.testing.assert_array_equal(actual[2], 0)
    np.testing.assert_array_equal(actual[:, 1], 0)


def test_poisson_kernel_respects_rotation_length_and_radial_nullspace(energy):
    """Check rotations, scaling and radial-current nullspace."""
    rng = np.random.default_rng(25)
    x, y, d = (rng.normal(size=(n, 3)) for n in (7, 9, 9))
    x /= np.linalg.norm(x, axis=1)[:, None]
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    first = energy.poisson_current_kernel(x, y, d, radius=1)
    rotated = energy.poisson_current_kernel(x @ rotation, y @ rotation, d @ rotation, radius=1)
    scaled = energy.poisson_current_kernel(3 * x, 3 * y, d, radius=3)
    np.testing.assert_allclose(first, rotated, atol=1e-16)
    np.testing.assert_allclose(first, scaled, atol=1e-16)
    np.testing.assert_allclose(energy.poisson_current_kernel(x, y, y, radius=1), 0, atol=1e-16)
    for sources, directions in (
        (np.broadcast_to(y, (len(x), *y.shape)), np.broadcast_to(d, (len(x), *d.shape))),
        (np.stack([y + i / 11 for i in range(len(x))]), np.broadcast_to(d, (len(x), *d.shape))),
    ):
        expected = np.vstack(
            [
                energy.poisson_current_kernel(x[i : i + 1], sources[i], directions[i], radius=1)
                for i in range(len(x))
            ]
        )
        np.testing.assert_allclose(
            energy.poisson_current_kernel(x, sources, directions, radius=1, paired=True),
            expected,
            atol=1e-16,
        )


@pytest.mark.parametrize("angle", [1e-3, 1e-7, 1e-11])
def test_surface_kernel_retains_bounded_directional_limit(energy, angle):
    """Approach the singular diagonal without a distance floor."""
    x = np.array([[np.sin(angle), 0, np.cos(angle)]])
    y, d = np.array([[0.0, 0, 1]]), np.array([[0.0, 1, 0]])
    # At t=1, D=2*sin(angle/2). This also tests differences below
    # the scale where 1-cos(angle) is representable in float64.
    expected = -np.cos(angle / 2) / (4 * np.pi * (1 + np.sin(angle / 2)))
    np.testing.assert_allclose(
        energy.poisson_current_kernel(x, y, d, radius=1), expected, rtol=2e-15
    )
    with pytest.raises(ValueError, match="Coincident"):
        energy.poisson_current_kernel(y, y, d, radius=1)


def test_zero_source_and_empty_support_keep_axes(energy):
    """Sparse support and zero currents must not drop field axes."""
    x, y, d = np.eye(3), 2 * np.eye(3), np.ones((3, 3))
    for q in (np.zeros((3, 4)), csr_array((3, 4))):
        np.testing.assert_array_equal(
            energy.source_current_pairing(x, q, y, d, np.ones((3, 2)), radius=1), np.zeros((4, 2))
        )
    np.testing.assert_array_equal(
        energy.source_current_pairing(x, np.ones((3, 4)), y, d, np.zeros((3, 2)), radius=1),
        np.zeros((4, 2)),
    )


def test_near_sphere_pairing_has_analytic_dipole_limit(energy):
    """chi=n_y and j=ex at s*ez give integral chi*Br=1/(3*s^2).

    This exposes the sharply peaked vector-potential quadrature,
    independently of IGRF, geometry interpolation or harmonic fitting.
    The bounded inverse-Laplacian kernel converges without softening.
    """
    radius = 1.0006
    source, direction = np.array([[0, 0, radius]]), np.array([[1.0, 0, 0]])
    expected, errors = 1 / (3 * radius**2), []
    for order in (24, 48, 96):
        z, w = roots_legendre(order)
        mu, phi = np.broadcast_arrays(z[:, None], 2 * np.pi * np.arange(16) / 16)
        points = np.stack(
            (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
        ).reshape(-1, 3)
        area = np.repeat(w * 2 * np.pi / 16, 16)
        charges = 2 * area[:, None] * points[:, 1, None]
        measured = energy.source_current_pairing(
            points, charges, source, direction, np.ones((1, 1)), radius=1
        )[0, 0]
        errors.append(abs(measured / expected - 1))
    assert errors[2] < errors[1] / 7 < errors[0] / 49
    assert errors[2] < 7e-7


@pytest.mark.parametrize("current_count", [1, 13])
@pytest.mark.parametrize("format", [np.asarray, csr_array, csc_array])
@pytest.mark.parametrize("batch_size", [3, 8, 64])
def test_pairing_contraction_preserves_support_and_field_axes(
    energy, current_count, format, batch_size
):
    """Both contraction orders equal the full-kernel bilinear form."""
    rng = np.random.default_rng(91)
    points, sources, directions = (rng.normal(size=(n, 3)) for n in (23, 17, 17))
    points /= np.linalg.norm(points, axis=1)[:, None]
    sources *= 2 / np.linalg.norm(sources, axis=1)[:, None]
    charges = rng.normal(size=(23, 11))
    charges[:5] = 0
    charges[:, 4] = 0
    charges[6:11, 5:] = 0
    # Retain tiny entries and keep zero-current columns in place.
    charges[:, 9] *= 1e-30
    density = rng.normal(size=(17, current_count))
    if current_count > 1:
        density[:, 2] = 0
    kernel = energy.poisson_current_kernel(points, sources, directions, radius=1)
    expected = charges.T @ kernel @ density
    actual = energy.source_current_pairing(
        points, format(charges), sources, directions, density, radius=1, batch_size=batch_size
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-15)
    np.testing.assert_allclose(actual[9], expected[9], rtol=2e-13, atol=1e-45)
    np.testing.assert_array_equal(actual[4], 0)


def test_direct_energy_includes_tied_diagonal_and_transpose(energy):
    """Check the energy polynomial, not only matrix symmetry."""
    from magnetic_forms import INNER, OUTER, magnetic_energy

    rng = np.random.default_rng(17)
    indices, first = np.array([0, 1, 3]), 3
    ell = np.array([1, 2, 4])
    jump, lower_cross = np.zeros((3, 5)), np.zeros((5, 2))
    jump[:, indices] = rng.normal(size=(3, 3))
    lower_cross[indices] = rng.normal(size=(3, 2))
    upper, normals = rng.normal(size=(3, 5)), rng.normal(size=(2, 3, 2))
    lower_gram = np.diag([10.0, 11.0, 0.0, 12.0, 13.0])
    lower_gram[0, 1] = 0.03  # Do not repair asymmetry.
    upper_gram, current_gram = np.array([[6.0]]), np.diag([2.0, 3.0])
    kwargs = dict(
        lower_free_space_gram=lower_gram,
        upper_free_space_gram=upper_gram,
        lower_current_pairing=lower_cross,
        upper_start=2,
    )
    H = magnetic_energy(ell, jump, upper, normals, current_gram, **kwargs)
    np.testing.assert_allclose(H - H.T, lower_gram - lower_gram.T, atol=2e-14)
    norm = 4 * np.pi / (2 * ell + 1)
    reflected = INNER * norm * ell * (ell + 1) / (2 * ell + 1) * (INNER / OUTER) ** (2 * ell + 1)
    for x in rng.normal(size=(7, 5)):
        chi, U = jump @ x, upper @ x
        regular = U - (INNER / OUTER) ** (ell + 1) * chi
        expected = x @ lower_gram @ x - reflected @ chi**2
        expected += (OUTER * norm * ell) @ (regular**2 - (upper[:, 2] * x[2]) ** 2)
        expected += x[2:3] @ upper_gram @ x[2:3] + x[first:] @ current_gram @ x[first:]
        expected += 2 * (U * OUTER**2 * norm) @ (normals[1] @ x[first:])
        expected -= 2 * x @ lower_cross @ x[first:]
        np.testing.assert_allclose(x @ H @ x, expected, atol=2e-13)
    without_cross = magnetic_energy(
        ell,
        jump,
        upper,
        normals,
        current_gram,
        **{**kwargs, "lower_current_pairing": np.zeros_like(lower_cross)},
    )
    np.testing.assert_allclose(H[3, 3] - without_cross[3, 3], -2 * lower_cross[3, 0])
    with pytest.raises(ValueError, match="axes"):
        magnetic_energy(
            ell,
            jump,
            upper,
            normals,
            current_gram,
            **{**kwargs, "lower_current_pairing": lower_cross[:-1]},
        )
    wrong_jump = jump.copy()
    wrong_jump[:, 2] = 1
    with pytest.raises(ValueError, match="zero lower"):
        magnetic_energy(ell, wrong_jump, upper, normals, current_gram, **kwargs)


def test_direct_potential_energy_matches_integrated_cartesian_fields(energy):
    """Integrate |grad(psi)|^2 below and above the lower sphere."""
    from magnetic_forms import INNER, OUTER, magnetic_energy

    basis = SHBasis(4, 4, legendre_method="scipy")
    ell = np.asarray(basis.n)
    rng = np.random.default_rng(78)
    chi = np.zeros((len(ell), 5))
    chi[:, :3] = rng.normal(size=(len(ell), 3))
    upper = rng.normal(size=(len(ell), 5))
    norm = 4 * np.pi / (2 * ell + 1)
    lower_gram = chi.T @ ((INNER * norm * ell * (ell + 1) / (2 * ell + 1))[:, None] * chi)
    upper_gram = upper[:, 3:].T @ ((OUTER * norm * ell)[:, None] * upper[:, 3:])
    actual = magnetic_energy(
        ell,
        chi,
        upper,
        np.zeros((2, len(ell), 0)),
        np.zeros((0, 0)),
        lower_free_space_gram=lower_gram,
        upper_free_space_gram=upper_gram,
        lower_current_pairing=np.zeros((5, 0)),
        upper_start=3,
    )

    mu, weights = roots_legendre(10)
    mu, phi = np.broadcast_arrays(mu[:, None], np.arange(20) * 2 * np.pi / 20)
    normal = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(phi), np.sqrt(1 - mu**2) * np.sin(phi), mu), axis=-1
    ).reshape(-1, 3)
    _, _, Y, gradient = spherical_arrays(normal, basis)
    area = np.broadcast_to(weights[:, None] * 2 * np.pi / 20, mu.shape).ravel()
    reflected = upper - (ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1))[:, None] * chi
    z, wz = roots_legendre(48)
    expected = np.zeros((5, 5))
    for left, right in ((0, INNER), (INNER, OUTER)):
        for radius, weight in zip(
            left + (right - left) * (z + 1) / 2, wz * (right - left) / 2, strict=True
        ):
            if left == 0:
                free = -(ell + 1) / (2 * ell + 1) * (radius / INNER) ** ell
                free_derivative = ell / radius * free
            else:
                free = ell / (2 * ell + 1) * (INNER / radius) ** (ell + 1)
                free_derivative = -(ell + 1) / radius * free
            regular = (radius / OUTER) ** ell
            potential = free[:, None] * chi + regular[:, None] * reflected
            derivative = (
                free_derivative[:, None] * chi + (ell * regular / radius)[:, None] * reflected
            )
            B = normal[:, :, None] * (Y @ derivative)[:, None] + gradient @ (potential / radius)
            expected += np.einsum("pcf,pcg,p->fg", B, B, area * weight * radius**2)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_direct_energy_uses_only_explicit_fields_and_component_forms(
    energy, tmp_path, monkeypatch
):
    """No old solution, energy matrix or replacement history is read."""
    import source_completed_energy as driver

    rng = np.random.default_rng(320)
    base, current, new, lower_path, upper_path, geometry, output = (
        tmp_path / (name + ".npz")
        for name in ("fields", "current", "coupling", "lower", "upper", "geometry", "output")
    )

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    np.savez(geometry, labels=np.arange(3))
    common = dict(reference_sha256="original-trial", geometry_sha256=digest(geometry))
    indices = np.array([0, 1, 3])
    P, J = np.eye(5)[:, indices], np.eye(2)
    jump, normal = np.zeros((3, 5)), rng.normal(size=(2, 3, 2))
    jump[:, indices] = rng.normal(size=(3, 3))
    new_values = rng.normal(size=(3, 2))
    np.savez(new, pairing=new_values, potential_amplitudes=P, current_amplitudes=J)
    new.with_suffix(".json").write_text(
        json.dumps(dict(**common, sha256=digest(new), full_trial=True))
    )
    upper = rng.normal(size=(3, 5))
    np.savez(
        base,
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.ones((1, 1)),
        lower_jump=jump,
        upper_trace=upper,
        current_normal=normal,
        energy_degree=1,
    )
    base.with_suffix(".json").write_text(
        json.dumps(
            dict(**common, sha256=digest(base), kind="magnetic-fields", geometry=str(geometry))
        )
    )
    np.savez(current, current_energy=np.diag([2.0, 3.0]))
    current.with_suffix(".json").write_text(json.dumps(dict(**common, sha256=digest(current))))
    lower = dict(
        potential_amplitudes=P[:2],
        current_amplitudes=P[3:],
        gram=np.diag([10.0, 11.0, 12.0]),
        source_moments=np.zeros((3, 2)),
        tied_source_moments=np.zeros((3, 1)),
    )
    upper_form = dict(gram=np.array([[6.0]]), upper_coordinates=np.ones((1, 1)))
    for path, arrays in ((lower_path, lower), (upper_path, upper_form)):
        np.savez(path, **arrays)
        path.with_suffix(".json").write_text(
            json.dumps(
                dict(**common, sha256=digest(path), options=dict(degree=1, all_potentials=True))
            )
        )
    lower_gram = P @ lower["gram"] @ P.T
    monkeypatch.setattr(driver, "quadratic_form_spectrum", lambda x: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energy",
            "--fields",
            str(base),
            "--coupling",
            str(new),
            "--lower-energy",
            str(lower_path),
            "--upper-free-energy",
            str(upper_path),
            "--current-energy",
            str(current),
            "--output",
            str(output),
        ],
    )
    driver.main()
    expected = driver.magnetic_energy(
        np.ones(3),
        jump,
        upper,
        normal,
        np.diag([2.0, 3.0]),
        lower_free_space_gram=lower_gram,
        upper_free_space_gram=upper_form["gram"],
        lower_current_pairing=P @ new_values,
        upper_start=2,
    )
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["H"], expected)
    report = json.loads(output.with_suffix(".json").read_text())
    assert "previous H unused" in report["assembly"]
    assert "base_energy" not in report["options"]
    assert "reference" not in report["options"]


def test_volume_completion_matches_mixed_field_energy_and_rate(energy):
    """Compare cross work with independently summed vector fields."""
    from dynamic_volume_energy import complete_lower_current_energy

    rng = np.random.default_rng(83)
    Bp, Bj = rng.normal(size=(15, 3)), rng.normal(size=(15, 2))
    # The last three columns stand for ODE rates. The scalar fields
    # include a current-tied component; they are not independent of J.
    J = rng.normal(size=(2, 6))
    P = rng.normal(size=(3, 6)) + np.array([[0, 1], [2, 0], [0, 0]]) @ J
    potential, current = Bp @ P, Bj @ J
    source_pairing = -Bp.T @ Bj
    truncated_pairing = -potential[:8].T @ current[:8]
    old = potential.T @ potential + current.T @ current
    old -= truncated_pairing + truncated_pairing.T
    measured = complete_lower_current_energy(old, truncated_pairing, source_pairing, P, J)
    field = potential + current
    np.testing.assert_allclose(measured, field.T @ field, atol=2e-13)
    np.testing.assert_allclose(
        np.diag(measured[:3, 3:]), np.sum(field[:, :3] * field[:, 3:], axis=0)
    )
    # Do not silently repair any pre-existing antisymmetric defect.
    old[0, 1] += 0.1
    changed = complete_lower_current_energy(old, truncated_pairing, source_pairing, P, J)
    np.testing.assert_allclose(changed - changed.T, old - old.T, atol=2e-13)


def test_volume_check_requires_explicit_completed_cross_form(
    energy, tmp_path, monkeypatch, capsys
):
    """Never compare a completed evolution with a truncated observer."""
    from dynamic_volume_energy import main

    history, reference, form = (
        tmp_path / f"{name}.npz" for name in ("history", "trial", "energy")
    )
    history.with_suffix(".json").write_text(
        json.dumps({"options": {"reference": str(reference), "energy": str(form)}})
    )
    reference.with_suffix(".json").write_text("{}")
    form.with_suffix(".json").write_text(
        json.dumps({"options": {"lower_current_pairing": "completed-source-form.npz"}})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamic_volume_energy",
            "--history",
            str(history),
            "--output",
            str(tmp_path / "out.npz"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "Select --lower-current-pairing" in capsys.readouterr().err
    assert not (tmp_path / "out.npz").exists()


@pytest.mark.parametrize(
    "workers,rule,native,message",
    [
        (0, "--relative-order", "1", "Positive longitude workers"),
        (2, "--source-longitudes", "1", "Positive longitude workers"),
        (2, "--relative-order", "2", "before launching longitude workers"),
    ],
)
def test_current_workers_reject_unsafe_launch(
    energy, monkeypatch, tmp_path, capsys, workers, rule, native, message
):
    """Reject invalid worker settings before loading sources."""
    import lower_current_coupling as driver

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(key, native)
    output = tmp_path / "out.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coupling",
            "--reference",
            "unused",
            "--energy",
            "unused",
            "--potential-order",
            "3",
            "--potential-longitudes",
            "4",
            "--tied-order",
            "3",
            "--source-order",
            "3",
            rule,
            "4",
            "--along-order",
            "2",
            "--workers",
            str(workers),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("quadrature", ["periodic", "near-periodic", "relative"])
def test_fixed_field_coupling_combines_free_and_tied_sources(
    energy, tmp_path, monkeypatch, quadrature
):
    """Contract before quadrature without changing the bilinear form."""
    import lower_current_coupling as driver

    reference, form, geometry_path, probes = (
        tmp_path / f"{name}.npz" for name in ("reference", "energy", "geometry", "fields")
    )
    for path in (reference, form, geometry_path):
        np.savez(path, unused=0)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    reference.with_suffix(".json").write_text("{}")
    form.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=digest(form),
                reference_sha256=digest(reference),
                geometry_sha256=digest(geometry_path),
            )
        )
    )
    fields = np.array([[1.0, 2], [0.4, -0.3], [0.8, 1.1]])
    np.savez(probes, state_amplitudes=fields, field_amplitudes=fields[2:])
    probes.with_suffix(".json").write_text(
        json.dumps(dict(sha256=digest(probes), reference_sha256=digest(reference)))
    )
    regular = np.array([[1.0], [0.2], [-0.4], [0.3], [-0.7]])
    h = dict(
        trial_upper_interface_start=2,
        trial_upper_potential_coordinates=np.zeros((1, 0)),
        trial_projection=np.zeros((0, 2)),
        coordinates=np.ones((2, 1)),
        current_amplitudes=regular,
        current_degree=0,
        current_longitude_degree=0,
    )
    monkeypatch.setattr(
        driver,
        "read_steady",
        lambda p: (
            h,
            {"cap": "cap", "closed": "closed"},
            dict(sha256=digest(reference), geometry=str(geometry_path)),
        ),
    )
    monkeypatch.setattr(driver, "igrf_snapshot", lambda: None)
    points = driver.INNER * np.array([[1.0, 0, 0], [0, 1, 0]])
    monkeypatch.setattr(
        driver,
        "potential_sources",
        lambda t, g, amplitudes, **kw: (
            points,
            None,
            np.array([[0.3, 1.0], [-0.7, -0.2]]) @ amplitudes,
            None,
        ),
    )
    monkeypatch.setattr(
        driver,
        "lifting_sources",
        lambda h, g, main, amplitudes, **kw: (
            (-points)[None],
            None,
            np.array([[[0.6], [-0.9]]]) @ amplitudes,
        ),
    )
    positions = np.array([[0.1, 0.2, 2.3], [2.5, -0.2, 0.4]])
    directions = np.array([[0.4, -0.3, 0.1], [0, 0.3, 0.9]])

    rules = []

    def volume_pairing(region, points, charges, longitude, amplitudes, logs, **kw):
        rules.append((kw["source_longitudes"], kw["relative_order"]))
        density = np.array([[0.8], [-0.4]]) @ amplitudes[:1]
        if region == "cap":
            density *= 0
        return (
            energy.source_current_pairing(
                points, charges, positions, directions, density, radius=driver.INNER
            ),
            {},
        )

    monkeypatch.setattr(driver, "volume_flux_pairing", volume_pairing)

    def sheet_pairing(region, points, charges, longitude, amplitudes, **kw):
        return (
            energy.source_current_pairing(
                points, charges, positions, directions, amplitudes[:, 0], radius=driver.INNER
            ),
            dict(rtol=kw["rtol"]),
        )

    monkeypatch.setattr(driver, "sheet_flux_pairing", sheet_pairing)
    results = []
    for selected in (False, True):
        rules.clear()
        output = tmp_path / f"coupling-{selected}.npz"
        argv = [
            "coupling",
            "--reference",
            str(reference),
            "--energy",
            str(form),
            "--potential-order",
            "3",
            "--potential-longitudes",
            "2",
            "--free-potential-form",
            "poisson",
            "--tied-order",
            "3",
            "--source-order",
            "3",
            "--source-longitudes",
            "2",
            "--along-order",
            "2",
            "--output",
            str(output),
        ]
        if selected:
            argv += ["--field-amplitudes", str(probes)]
        if quadrature == "near-periodic":
            argv += ["--near-source-longitudes", "4", "--near-source-fraction", "0.5"]
        elif quadrature == "relative":
            argv[argv.index("--source-longitudes")] = "--relative-order"
        if selected:
            monkeypatch.setattr(sys, "argv", argv + ["--stop-after-volume-slices", "1"])
            driver.main()
            assert not output.exists()
            assert not output.with_suffix(".json").exists()
            with np.load(output.with_suffix(".progress.npz")) as saved:
                assert saved["next_slice"] == 1
            if quadrature == "relative":
                # Workers do not change nodes or completed slices.
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                    monkeypatch.setenv(key, "1")
                argv += ["--workers", "2"]
        monkeypatch.setattr(sys, "argv", argv)
        driver.main()
        assert rules == (
            [(None, 2)] * 4
            if quadrature == "relative"
            else [(2, None), (4, None)] * 2
            if quadrature == "near-periodic"
            else [(2, None)] * 4
        )
        with np.load(output) as saved:
            results.append(saved["pairing"])
            if selected:
                np.testing.assert_array_equal(saved["potential_amplitudes"], fields)
                np.testing.assert_array_equal(saved["current_amplitudes"], fields[2:])
                np.testing.assert_allclose(
                    saved["volume_slices"].sum(axis=0), saved["closed"] + saved["cap"]
                )
                assert saved["volume_slices"].shape == (4, *saved["pairing"].shape)
            else:
                assert "volume_slices" not in saved
        assert json.loads(output.with_suffix(".json").read_text())["full_trial"] is not selected
        # Reusing a sheet does not reuse the changed volume quadrature.
        # Keep this independent component across a volume checkpoint.
        reused = tmp_path / f"reused-{selected}.npz"
        reuse_argv = [str(reused) if x == str(output) else x for x in argv]
        reuse_argv += ["--sheet-pairing", str(output)]
        reuse_argv[reuse_argv.index("--source-order") + 1] = "4"
        with monkeypatch.context() as patch:
            patch.setattr(
                driver,
                "sheet_flux_pairing",
                lambda *a, **k: pytest.fail("The verified sheet must not be reintegrated."),
            )
            patch.setattr(sys, "argv", reuse_argv + ["--stop-after-volume-slices", "1"])
            driver.main()
            with np.load(reused.with_suffix(".progress.npz")) as saved:
                assert saved["next_sheet_point"] > 0
                assert np.linalg.norm(saved["pairings"][2]) > 0
            patch.setattr(sys, "argv", reuse_argv)
            driver.main()
        with np.load(reused) as saved:
            np.testing.assert_array_equal(saved["pairing"], results[-1])
        mismatched = tmp_path / f"mismatched-{selected}.npz"
        mismatch_argv = [str(mismatched) if x == str(reused) else x for x in reuse_argv]
        mismatch_argv[mismatch_argv.index("--potential-order") + 1] = "4"
        monkeypatch.setattr(sys, "argv", mismatch_argv)
        with pytest.raises(SystemExit) as error:
            driver.main()
        assert error.value.code == 2
        assert not mismatched.exists()
    np.testing.assert_allclose(results[1], fields.T @ results[0] @ fields[2:], atol=1e-16)
