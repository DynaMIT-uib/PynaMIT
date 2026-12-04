"""Nested re-solves preserve the magnetic Galerkin problem."""

import hashlib
import json

import numpy as np
import pytest
from kompe import SHBasis
from kompe.math import as_linear_map
from scipy.linalg import cholesky, expm, solve_triangular
from scripts.tools.check_mage_current_sector import evolve_energy_subspace
from scripts.tools.check_mage_subspaces import (
    coordinate_degrees,
    magnetic_energy,
    main,
    replay_subspace,
)

from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.workflows.mage.gap import evolve_gap_history

pytestmark = [
    pytest.mark.parametrize("backend", ["numpy"]),
    pytest.mark.parametrize("data_source", ["fallback"]),
]


def test_energy_difference_is_not_energy_of_the_correction():
    """Retain the cross term in the difference of total energies."""
    H = np.diag([2.0, 4.0])
    values = np.array([[[1, 2], [3, 6]], [[2, 4], [1, 2]]])
    energies = magnetic_energy(H, values)
    np.testing.assert_array_equal(energies, [[9, 36, 27], [11, 44, 33]])
    difference = values[..., 1] - values[..., 0]
    assert not np.array_equal(energies[:, 2], np.sum(difference * (H @ difference), axis=0) / 2)


@pytest.mark.parametrize("family", [None, 0, 1, 2, 3])
def test_lifted_subspaces_allow_joint_and_single_family_refinement(family, tmp_path, monkeypatch):
    """An independent control keeps the other trial spaces fixed."""
    from scripts.tools.check_lifted_subspaces import main as lifted_main

    levels = np.array([[24, 64, 32, 128], [28, 96, 48, 160], [32, 128, 64, 192]])
    if family is not None:
        fixed = np.arange(4) != family
        levels[:, fixed] = levels[-1, fixed]
    argv = [
        "check_lifted_subspaces",
        "unused-system.npz",
        "--output",
        str(tmp_path / "result.json"),
    ]
    for row in levels:
        argv.extend(["--levels", *map(str, row)])
    monkeypatch.setattr("sys.argv", argv)

    def stop_before_native_arrays(*args, **kwargs):
        raise RuntimeError("Reached the native data boundary")

    monkeypatch.setattr("scripts.tools.check_lifted_subspaces.np.load", stop_before_native_arrays)
    with pytest.raises(RuntimeError, match="native data boundary"):
        lifted_main()


@pytest.mark.parametrize(
    "levels",
    [
        [[28, 128, 64, 192], [24, 128, 64, 192], [32, 128, 64, 192]],
        [[24, 128, 64, 192], [24, 128, 64, 192], [32, 128, 64, 192]],
        [[24, 128, 64, 192], [28, 128, 64, 192], [30, 128, 64, 192]],
    ],
)
def test_lifted_refinements_must_be_nested_and_reach_parent(levels, tmp_path, monkeypatch):
    """Reject reversed, repeated and incomplete refinement ladders."""
    from scripts.tools.check_lifted_subspaces import main as lifted_main

    argv = [
        "check_lifted_subspaces",
        "unused-system.npz",
        "--output",
        str(tmp_path / "result.json"),
    ]
    for row in levels:
        argv.extend(["--levels", *map(str, row)])
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as error:
        lifted_main()
    assert error.value.code == 2


def test_subspace_reassembles_physical_work_before_evolving():
    """A principal submatrix of H^-1 W is not the reduced evolution."""
    H = np.array([[2, 0.4, 0.1], [0.4, 1, 0.3], [0.1, 0.3, 3]])
    W = np.array([[-2, 0.7, -0.4], [-0.7, -3, 0.2], [0.4, -0.2, -1]])
    F = np.array([[1, -0.3, 0.4], [2, 1, -1], [-0.5, 0.7, 0.2]])
    A, forcing = np.linalg.solve(H, W), np.linalg.solve(H, F)
    inputs, times = np.array([0, 0.7, 2]), np.array([0, 0.3, 0.7, 1.2, 2])
    active = np.array([0, 2])
    block = np.ix_(active, active)
    generator = np.linalg.solve(H[block], W[block])
    drive = np.linalg.solve(H[block], F[active])
    assert not np.allclose(generator, A[block])
    values, actual_generator, actual_drive = replay_subspace(H, A, forcing, inputs, times, active)
    np.testing.assert_allclose(actual_generator, generator, rtol=2e-14, atol=1e-15)
    np.testing.assert_allclose(actual_drive, drive, rtol=2e-14, atol=1e-15)
    state = np.linalg.solve(W[block], -F[active, 0])
    expected = [state]
    for start, end in zip(times[:-1], times[1:], strict=True):
        interval = np.searchsorted(inputs, start, side="right") - 1
        augmented = np.zeros((3, 3))
        augmented[:2, :2] = generator
        augmented[:2, 2] = drive[:, interval]
        state = (expm((end - start) * augmented) @ np.r_[state, 1])[:2]
        expected.append(state)
    np.testing.assert_allclose(values, np.array(expected).T, rtol=2e-13, atol=1e-14)


def test_sector_replay_preserves_both_loads_and_held_input_clock():
    """Compare energy whitening with an augmented matrix exponential."""
    H = np.array([[2, 0.4], [0.4, 1]])
    W = np.array([[[-2, 0.7], [-0.7, -3]], [[-3, -0.2], [0.2, -1]]])
    F = np.array([[1, -0.3, 0.4], [2, 1, -1]])
    inputs, times = np.array([0, 0.7, 2]), np.array([0, 0.3, 0.7, 1.2, 2])
    L = cholesky(H, lower=True)
    energy_work = np.stack([np.linalg.solve(L, np.linalg.solve(L, w).T).T for w in W])
    energy_forcing = solve_triangular(L, F, lower=True)
    values, A, forcing = evolve_energy_subspace(
        L, energy_work, energy_forcing, np.arange(2), inputs, times
    )
    np.testing.assert_allclose(forcing, np.linalg.solve(H, F), rtol=2e-14)
    for load in range(2):
        expected_A = np.linalg.solve(H, W[load])
        np.testing.assert_allclose(A[load], expected_A, rtol=2e-14)
        state = np.linalg.solve(W[load], -F[:, 0])
        expected = [state]
        for start, end in zip(times[:-1], times[1:], strict=True):
            interval = np.searchsorted(inputs, start, side="right") - 1
            augmented = np.zeros((3, 3))
            augmented[:2, :2] = expected_A
            augmented[:2, 2] = forcing[:, interval]
            state = (expm((end - start) * augmented) @ np.r_[state, 1])[:2]
            expected.append(state)
        np.testing.assert_allclose(values[..., load], np.array(expected).T, rtol=2e-13, atol=1e-14)


def test_energy_subspace_retains_the_metric_projection():
    """An exact QR changes coordinates, not the physical trial space."""
    H = np.array([[2, 0.4, 0.1], [0.4, 1, 0.3], [0.1, 0.3, 3]])
    W = np.array([[-2, 0.7, -0.4], [-0.7, -3, 0.2], [0.4, -0.2, -1]])
    F = np.array([[1, -0.3, 0.4], [2, 1, -1], [-0.5, 0.7, 0.2]])
    L = cholesky(H, lower=True)
    energy_work = np.linalg.solve(L, np.linalg.solve(L, W).T).T
    energy_forcing = solve_triangular(L, F, lower=True)
    inputs, times, active = (
        np.array([0, 0.7, 2]),
        np.array([0, 0.3, 0.7, 1.2, 2]),
        np.array([0, 2]),
    )
    values, A, forcing = evolve_energy_subspace(
        L, [energy_work], energy_forcing, active, inputs, times
    )
    expected = replay_subspace(
        H, np.linalg.solve(H, W), np.linalg.solve(H, F), inputs, times, active
    )
    for actual, wanted in zip((values[..., 0], A[0], forcing), expected, strict=True):
        np.testing.assert_allclose(actual, wanted, rtol=3e-13, atol=2e-14)


def test_coordinate_subspaces_preserve_current_balance_and_singular_tails():
    """The retained coordinates span the complete lower-degree space."""
    geometry = dict(inner_radius=1, outer_radius=2, dipole_moment=-1)
    currents = DipoleCurrentBasis(3, 1, **geometry)
    outer = SHBasis(8, 1)
    grazing = np.array([0, 1, -1])
    labels = coordinate_degrees(currents, 2, 4, outer, grazing)
    nu = 3 * (2 + 1 + 2 * 5) + 5
    nc = currents.coefficient_count + 6
    embedding = currents.embedding.to_matrix()
    for degree in range(4):
        active = labels["current"][nu : nu + currents.coefficient_count] <= degree
        coarse = DipoleCurrentBasis(degree, 1, **geometry)
        assert active.sum() == coarse.coefficient_count
        raw_indices = np.arange(np.prod(currents.raw_shape)).reshape(currents.raw_shape)
        injected = np.zeros((embedding.shape[0], coarse.coefficient_count))
        injected[raw_indices[..., : degree + 1].ravel()] = coarse.embedding.to_matrix()
        # Equal orthogonal projectors establish equality of the spaces,
        # without assuming identical null-space basis vectors.
        np.testing.assert_allclose(
            embedding[:, active] @ embedding[:, active].T,
            injected @ injected.T,
            rtol=2e-14,
            atol=2e-14,
        )
    assert np.count_nonzero(labels["cap"] > 2) == 2 * 2 * len(currents.orders)
    assert np.count_nonzero(labels["closed"] > 1) == len(currents.orders)
    assert np.all(labels["closed"][nu:] == 0)
    np.testing.assert_array_equal(labels["upper"][nu + nc : -6], outer.n)
    assert np.all(labels["upper"][-6:] == 0)
    assert np.all(labels["current"][nu + currents.coefficient_count :] == 0)


def test_native_subspace_driver_preserves_clock_and_projected_equations(tmp_path, monkeypatch):
    """Exercise saved histories, all refinements and both rate sides."""
    geometry = dict(inner_radius=1, outer_radius=2, dipole_moment=-1)
    currents = DipoleCurrentBasis(2, 0, **geometry)
    labels = coordinate_degrees(currents, 2, 2, SHBasis(3, 0), np.array([0]))
    n = labels["current"].size
    rng = np.random.default_rng(2048)
    root = rng.normal(size=(n, n)) / n
    H = np.eye(n) + root @ root.T
    skew = rng.normal(size=(n, n)) / n
    work = -np.diag(np.linspace(1, 2, n)) + skew - skew.T
    forcing = rng.normal(size=(n, 3))
    inputs, times = np.array([0, 0.7, 2]), np.array([0, 0.3, 0.7, 1.2, 2])
    interval = np.minimum(np.searchsorted(inputs, times, side="right") - 1, 1)
    meta = dict(
        settings=dict(
            trace_space="regional",
            outer_trace_space="equatorial",
            conductance_contrast=[0.4, 0],
            inner_degree=2,
            cap_degree=2,
            outer_degree=3,
            grazing_order=0,
        ),
        native=dict(inner_radius_m=1, outer_radius_m=2, dipole_moment_T_m3=-1),
        initialization="own-equilibrium",
        current_degree=2,
        longitude_order=0,
    )
    saved = {
        "times": times,
        "input/time_seconds": inputs,
        "2/H": H,
        "2/forcing": forcing,
        "assembly_metadata_json": json.dumps(meta),
    }
    for load, name in enumerate(("reference", "response")):
        A = np.linalg.solve(H, work - load * np.eye(n))
        initial = np.linalg.solve(A, -forcing[:, 0])
        values = evolve_gap_history(as_linear_map(A), inputs, forcing, initial, times)
        saved[f"2/A{load}"] = A
        saved[f"2/{name}"] = values
        saved[f"2/{name}_rate"] = A @ values + forcing[:, interval]
    checkpoint, output = tmp_path / "parent.npz", tmp_path / "audit.json"
    np.savez(checkpoint, **saved)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "sys.argv",
        [
            "check_mage_subspaces",
            str(checkpoint),
            "--output",
            str(output),
            "--current-degrees",
            "0",
            "1",
            "2",
            "--cap-degrees",
            "0",
            "1",
            "2",
            "--upper-degrees",
            "1",
            "2",
            "3",
        ],
    )
    main()
    report = json.loads(output.read_text())
    assert report["completed"] and not report["full_model_accepted"]
    assert (
        report["checkpoint_sha256"]
        == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        == digest
    )
    assert [s["rate_side"] for s in report["rate_samples"]] == [
        "right",
        "interior",
        "left",
        "right",
        "interior",
        "left",
    ]
    for rows in report["levels"].values():
        assert len(rows) == 3
        assert rows[-1]["state_difference_from_parent_fraction"] == [0, 0, 0]
        for row in rows:
            assert max(row["full_projected_equation_relative_error"]) < 2e-13
    with np.load(output.with_suffix(".npz")) as result:
        for role, rows in report["levels"].items():
            for row in rows:
                degree = row["degree"]
                active = labels[role] <= degree
                states, rates = result[f"{role}/{degree}/state"], result[f"{role}/{degree}/rate"]
                np.testing.assert_array_equal(states[~active], 0)
                np.testing.assert_array_equal(rates[~active], 0)
                for load in range(2):
                    projected_drive = np.linalg.solve(
                        H[np.ix_(active, active)], (H @ forcing)[active]
                    )
                    np.testing.assert_allclose(
                        rates[active, 3, load] - rates[active, 2, load],
                        projected_drive[:, 1] - projected_drive[:, 0],
                        rtol=2e-13,
                        atol=2e-14,
                    )
