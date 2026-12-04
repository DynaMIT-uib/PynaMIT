"""Extend all four coordinate families of the frozen P256 pilot.

Keep every old physical coordinate, its energy/work/drive block and
the fixed degree-192 singular profiles. Add current degree 33..36,
closed degree 129..160, cap degree 65..80 and upper SH 193..256.
Assemble every new coupling from the magnetic energy and boundary laws.
Reusing an old block is not dropping its coupling to the added modes.
The independent energy audit still qualifies the underlying assembly.

Stages save reusable geometry before the two complete dynamic solves.
All array work here is an explicit CPU validation boundary, not a new
Simulation API, regularization, interface condition or input fit.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.basis import BasisSubset
from kompe.constants import MU0
from kompe.math import as_linear_map
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_current_boundary import current_boundary_potential
from scripts.tools.check_gap_reconstruction import (
    boundary_poloidal_coefficients,
    dipole_current_log_coefficients,
    longitude_components,
    poloidal_field_interpolator,
    potential_trace_operators,
)
from scripts.tools.check_grazing_current import (
    grazing_poloidal_coefficients,
    grazing_toroidal_field,
)
from scripts.tools.check_mage_footprints import history_samples
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import (
    _surface_curl_energy,
    equatorial_potential_traces,
    equatorial_quadratic_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import (
    DipoleCurrentBasis,
    _dipole_energy_quadrature,
)
from pynamit.simulation.electrodynamics.dipole_junction import (
    _junction_neumann_coefficients,
    _junction_toroidal_field,
)
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def current_labels(currents):
    """Label physical region, signed phase and polynomial degree."""
    raw = np.array(list(np.ndindex(currents.raw_shape)))
    embedding = np.asarray(currents.embedding.to_matrix())
    labels = raw[np.argmax(abs(embedding), axis=0)].copy()
    labels[:, 1] = currents.orders[labels[:, 1]]
    return labels


def lower_labels(degree, cap):
    """Both m=6 phases, in regional_potential_traces column order."""
    return [
        (kind, phase, k)
        for phase in (6, -6)
        for kind, modes in (
            ("global", range(2)),
            ("closed", range(degree + 1)),
            ("north", range(cap + 1)),
            ("south", range(cap + 1)),
        )
        for k in modes
    ]


def main():
    """Build geometry, then evolve both loads from their equilibrium."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("boundary", "energy", "system"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    root = Path("docs/validation")
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    candidate = root / "mage_panel_green_P256_system_2026-10-11.npz"
    parent_boundary = Path(
        "simulation/validation-gap-2026-10-07/current32-sector6-boundary5120-G192.npz"
    )
    boundary = root / "mage_combined_current36_boundary_2026-10-11.npz"
    green = root / "mage_combined_current36_P256_table_2026-10-11.npz"
    energy = root / "mage_combined_current36_energy_2026-10-11.npz"
    with np.load(geometry) as saved:
        old_data = dict(saved)
    meta = json.loads(str(old_data["metadata_json"]))["source_metadata"]
    settings, native = meta["settings"], meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    currents = DipoleCurrentBasis(36, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    old_currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    labels, old_labels = current_labels(currents), current_labels(old_currents)
    volume_ids = np.flatnonzero(abs(labels[:, 1]) == 6)
    lookup = {tuple(row): i for i, row in enumerate(labels[volume_ids])}
    sources = [geometry, candidate, Path(__file__)]
    report = dict(
        completed=False,
        full_model_accepted=False,
        scope=__doc__,
        stage=args.stage,
        levels=[[32, 128, 64, 192], [36, 160, 80, 256]],
        sources=[],
        checks={},
    )
    arrays = {}

    def save():
        report["elapsed_seconds"] = perf_counter() - started
        report["sources"] = [
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in dict.fromkeys(sources)
        ]
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        if arrays:
            np.savez_compressed(
                args.output.with_suffix(".npz"), **arrays, metadata_json=json.dumps(report)
            )

    save()
    if args.stage == "boundary":
        sources.append(parent_boundary)
        basis = SHBasis(5120, 6)
        with np.load(parent_boundary) as saved:
            old_ids, old_field = saved["current_indices"], saved["tangential"]
        old_positions = np.array([lookup[tuple(row)] for row in old_labels[old_ids]])
        new_positions = np.flatnonzero(labels[volume_ids, 2] > 32)
        coordinates = np.zeros((currents.coefficient_count, len(new_positions)))
        coordinates[volume_ids[new_positions], np.arange(len(new_positions))] = 1
        C = as_linear_map(coordinates)
        calls = 0

        def source(radii):
            nonlocal calls
            calls += len(radii)
            value = (
                currents.projection_operator(
                    basis, radii, component="divergence_free", quadrature_order=256
                )
                @ C
            ).to_array()
            print("New boundary source radii", calls, perf_counter() - started, flush=True)
            return value

        added = boundary_poloidal_coefficients(
            basis,
            source,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=192,
            logarithmic_coefficients=lambda r: dipole_current_log_coefficients(
                currents, basis, r, coefficients=coordinates
            ),
        )
        field = np.empty((2, basis.coefficient_count, len(volume_ids)))
        field[..., old_positions] = old_field
        field[..., new_positions] = added
        np.testing.assert_array_equal(field[..., old_positions], old_field)
        arrays.update(
            tangential=field,
            current_indices=volume_ids,
            degree=5120,
            source_order=256,
            green_order=192,
            current_degree=36,
            old_positions=old_positions,
        )
        report["checks"]["old_boundary_columns_bitwise_preserved"] = True
        report["completed"] = True
        save()
        return

    phases = np.r_[labels[:, 1], currents.orders, currents.orders]
    jids = np.flatnonzero(abs(phases) == 6)
    positive, negative = [np.flatnonzero(phases[jids] == p) for p in (6, -6)]
    if args.stage == "energy":
        sources.append(green)
        with np.load(green) as saved:
            assert json.loads(str(saved["metadata_json"]))["completed"]
            basis = SHBasis(512, 6)
            keep, nodes = saved["harmonic_indices"], saved["radii"]
            np.testing.assert_array_equal(saved["current_indices"], jids[positive[:-2]])
            radial_basis = BasisSubset(basis, keep)
            poloidal = poloidal_field_interpolator(
                radial_basis, nodes, saved["radial"], saved["tangential"], degree=5
            )
        metric = np.zeros((len(positive), len(positive)))
        # Same direct toroidal integral as the existing continuous
        # energy assembly; no SH truncation of this component.
        edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, 33))) / 2
        for radius, dr, grid in _dipole_energy_quadrature(edges, 0, 192, 12):
            th = np.deg2rad(grid.theta)
            B = np.concatenate(
                (
                    currents.toroidal_field_operator(
                        grid, radius, quadrature_order=128
                    ).to_array(),
                    _junction_toroidal_field(
                        currents.orders,
                        th,
                        np.zeros(grid.size),
                        np.full(grid.size, radius / a),
                        R / a,
                    ),
                    grazing_toroidal_field(
                        currents.orders,
                        th,
                        np.zeros(grid.size),
                        np.full(grid.size, radius / a),
                        R / a,
                    ),
                ),
                axis=-1,
            )[..., jids]
            weight = radius**2 * dr / MU0 * np.asarray(grid.area_weights) / 2
            for ids in (positive, negative):
                metric += np.einsum(
                    "cpi,cpj,p->ij", B[..., ids], B[..., ids], weight, optimize=True
                )
        arrays["toroidal_one_phase"] = metric.copy()
        print("Combined toroidal energy", perf_counter() - started, flush=True)
        # Resolve the same quintic radial interpolant with the P256
        # candidate's 512-panel, order-12 positive energy rule.
        edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, 513))) / 2
        z, w = roots_legendre(12)
        radii = (edges[:-1, None] + np.diff(edges)[:, None] * (z + 1) / 2).ravel()
        weights = (np.diff(edges)[:, None] * w / 2).ravel()
        n = radial_basis.n
        for first in range(0, len(radii), 8):
            r, dr = radii[first : first + 8], weights[first : first + 8]
            selected, value, derivative, angular, phase = _junction_neumann_coefficients(
                basis, np.array([6]), r / a, R / a, 128
            )
            rows = np.searchsorted(keep, selected)
            np.testing.assert_array_equal(keep[rows], selected)
            paired = np.zeros((2, len(r), len(keep), 1))
            paired[0, :, rows] = (-derivative[..., None] * phase).transpose(1, 0, 2)
            paired[1, :, rows] = ((angular - a / r[:, None] * value)[..., None] * phase).transpose(
                1, 0, 2
            )
            grazing = np.stack(
                grazing_poloidal_coefficients(
                    basis, np.array([6]), r, inner_radius=a, outer_radius=R, quadrature_order=128
                )
            )[:, :, keep]
            fields = np.concatenate((np.stack(poloidal(r)), paired, grazing), axis=-1)
            weight = (dr * r**2)[:, None] * 4 * np.pi / (2 * n + 1)[None, :] / MU0
            weighted = (
                fields * np.sqrt(np.stack((weight, weight * n * (n + 1))))[..., None]
            ).reshape(-1, len(positive))
            metric += weighted.T @ weighted
            if first % 512 == 0:
                print(
                    "Combined poloidal radii",
                    first + len(r),
                    len(radii),
                    perf_counter() - started,
                    flush=True,
                )
        full = np.zeros((len(jids), len(jids)))
        for ids in (positive, negative):
            full[np.ix_(ids, ids)] = metric
        arrays.update(current_energy=full, current_indices=jids)
        report["completed"] = True
        save()
        return

    sources.extend((boundary, energy))
    sources.extend(
        Path(path)
        for path in (
            "scripts/tools/check_current_boundary.py",
            "scripts/tools/check_gap_reconstruction.py",
            "scripts/tools/check_grazing_current.py",
            "scripts/tools/check_mage_footprints.py",
            "scripts/tools/check_mage_impedance.py",
            "scripts/tools/check_mage_reconstruction.py",
            "scripts/tools/check_regional_traces.py",
            "src/pynamit/simulation/electrodynamics/alfven.py",
            "src/pynamit/simulation/electrodynamics/dipole_currents.py",
            "src/pynamit/simulation/electrodynamics/dipole_junction.py",
            "src/pynamit/simulation/electrodynamics/field_line_induction.py",
            "src/pynamit/simulation/electrodynamics/ionospheric_closure.py",
            "src/pynamit/workflows/mage/gap.py",
        )
    )
    report["geometry_source_archive"] = str(
        root / "mage_combined_geometry_sources_2026-10-11.tar.gz"
    )
    report["active_calculation"] = "coupled magnetic energy"
    save()
    with np.load(energy) as saved:
        assert json.loads(str(saved["metadata_json"]))["completed"]
        np.testing.assert_array_equal(jids, saved["current_indices"])
        Hjj = saved["current_energy"]
    with np.load(candidate) as saved:
        candidate_meta = json.loads(str(saved["metadata_json"]))
        K0, A0, F0 = (saved["D192/energy_" + k] for k in ("factor", "generators", "forcing"))
        baseline = {
            k: np.concatenate((saved["D192/base_" + k], saved["D192/extra_" + k]))
            for k in ("state", "rate")
        }
        times, input_times = saved["times"], saved["input/time_seconds"]
    basis = SHBasis(5120, 6)
    P, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(1024, 6),
        160,
        cap_degree=80,
        inner_radius=a,
        outer_radius=R,
        energy_degree=1024,
        quadrature_order=768,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    all_labels = regional_state_orders(
        currents, 160, 80, SHBasis(192, 6), currents.orders, equatorial=True, signed=True
    )
    nu, nv = P.shape[1], SHBasis(192, 6).coefficient_count + 2 * len(currents.orders)
    uids, vids = (
        np.flatnonzero(abs(all_labels[:nu]) == 6),
        np.flatnonzero(abs(all_labels[-nv:]) == 6),
    )
    Pu = P[:, uids]
    del P
    signed = np.r_[basis.cosine_order.ravel(), -basis.sine_order.ravel()]
    extra = np.flatnonzero((basis.n > 192) & (basis.n <= 256) & (abs(signed) == 6))
    Pv, upper_gradient, _ = equatorial_potential_traces(
        basis, 192, outer_radius=R, energy_degree=5120, columns=vids
    )
    cusp, cusp_gradient = equatorial_quadratic_traces(basis, 192, 6)
    Pv = np.column_stack((Pv, cusp))
    added = np.zeros((basis.coefficient_count, len(extra)))
    added[extra, np.arange(len(extra))] = 1
    Pv = np.column_stack((Pv, added))
    del added
    with np.load(boundary) as saved:
        p = current_boundary_potential(
            currents,
            basis,
            saved["tangential"],
            quadrature_order=256,
            grazing_orders=currents.orders,
        )
        count = len(volume_ids)
        columns = np.r_[np.arange(count), count + jids[count:] - currents.coefficient_count]
        p = p[..., columns]
    U, J, V = Pu.shape[1], len(jids), Pv.shape[1]
    size = U + J + V
    _, potential_energy = potential_trace_operators(basis, inner_radius=a, outer_radius=R)
    image_p = np.asarray(potential_energy(p))
    n, norm = np.asarray(basis.n), 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    small = n <= 1024
    H = np.zeros((size, size))
    cos = np.flatnonzero(all_labels[uids] == 6)
    sin = np.flatnonzero(all_labels[uids] == -6)
    columns = [np.array([], dtype=int) for _ in range(6)] + [uids[cos]]
    free_energy = (
        _surface_curl_energy(
            gradient,
            columns,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=2048,
            closed_coordinates=settings["closed_coordinates"],
        )[6]
        * a**3
        / MU0
    )
    for ids in (cos, sin):
        H[np.ix_(ids, ids)] = free_energy
    lower_image = (
        a**3
        / MU0
        * n[small] ** 2
        / (2 * n[small] + 1)
        * (a / R) ** (2 * n[small] + 1)
        * norm[small]
    )
    H[:U, :U] += Pu.T @ (lower_image[:, None] * Pu)
    cross = -(a**3) / MU0 * n[small] * (a / R) ** (n[small] - 1) * norm[small]
    H[:U, U + J :] = Pu.T @ (cross[:, None] * Pv[small])
    # The near-sheet lower/current product needs the full lift cutoff,
    # not the remote-image continuation at degree 1024. Match the
    # candidate's original order-4096 projection of the actual profiles.
    nn = np.arange(6, 5121)
    legendre_rows = np.asarray(basis.index_pairs)[:, 1] == 6
    lower_coefficients = np.zeros((len(nn), len(sin)))
    projection_grid = dipole_boundary_grid(currents, 4096, 1, closed_coordinate="sine")
    for first in range(0, projection_grid.size, 128):
        part = slice(first, first + 128)
        points = SphericalGrid(theta=projection_grid.theta[part], phi=0)
        th = np.deg2rad(points.theta)
        profiles = gradient(points)[1][:, uids[sin]] * np.sin(th)[:, None] / 6
        legendre = np.asarray(basis.legendre(th))[:, legendre_rows]
        weights = np.asarray(projection_grid.area_weights[part]) / (2 * np.pi)
        lower_coefficients += legendre.T @ (weights[:, None] * profiles)
    lower_coefficients *= ((2 * nn + 1) / 4)[:, None]
    for ids, rows in ((cos, np.flatnonzero(signed == 6)), (sin, np.flatnonzero(signed == -6))):
        H[np.ix_(ids, np.arange(U, U + J))] = lower_coefficients.T @ image_p[0, rows]
    H[U : U + J, U : U + J] = Hjj + np.einsum("cni,cnj->ij", p, image_p)
    H[U : U + J, U + J :] = image_p[1].T @ Pv
    H[U + J :, U + J :] = Pv.T @ ((R**3 / MU0 * n * norm)[:, None] * Pv)
    H[U : U + J, :U] = H[:U, U : U + J].T
    H[U + J :, :U] = H[:U, U + J :].T
    H[U + J :, U : U + J] = H[U : U + J, U + J :].T
    del image_p
    keys = lower_labels(160, 80) + [("current", *row) for row in labels[volume_ids]]
    keys += [(family, int(phase)) for family in ("paired", "grazing") for phase in (6, -6)]
    upper_keys = [("upper", i) for i in range(old_data["Pv"].shape[1] + 2)]
    keys += upper_keys + [("harmonic", int(basis.n[i]), int(signed[i])) for i in extra]
    old_volume = old_data["current_indices"][: 6 * 33]
    old_keys = lower_labels(128, 64) + [("current", *row) for row in old_labels[old_volume]]
    old_keys += [
        (family, int(phase)) for family in ("paired", "grazing") for phase in (6, -6)
    ] + upper_keys
    assert len(keys) == size and len(old_keys) == len(K0)
    key_indices = {key: i for i, key in enumerate(keys)}
    retained = np.array([key_indices[key] for key in old_keys])
    new = np.array([i for i, key in enumerate(keys) if key not in set(old_keys)])
    permutation = np.r_[retained, new]
    old_size = len(K0)
    # Verify the physical embedding independently of the energy Gram.
    probes = SphericalGrid(
        theta=[3, 24, 43, 59, 80, 110, 131, 154, 175], phi=[0, 15, 17, 38, 62, 131, 196, 267, 345]
    )
    _, old_gradient, _, _, _ = regional_potential_traces(
        SHBasis(6, 6),
        128,
        cap_degree=64,
        inner_radius=a,
        outer_radius=R,
        energy_degree=6,
        quadrature_order=8,
        cap_coordinates=settings["cap_coordinates"],
        closed_coordinates=settings["closed_coordinates"],
    )
    np.testing.assert_array_equal(
        gradient(probes)[..., uids[retained[: old_data["Pu"].shape[1]]]],
        old_gradient(probes)[..., old_data["inner_indices"]],
    )
    report["checks"]["lower_gradient_embedding_bitwise_preserved"] = True
    embedded_volume = np.array([volume_ids[lookup[tuple(row)]] for row in old_labels[old_volume]])
    current_errors = []
    for radius in (a, (a + R) / 2, R):
        original = old_currents.toroidal_field_operator(
            probes, radius, quadrature_order=256
        ).to_array()[..., old_volume]
        embedded = currents.toroidal_field_operator(
            probes, radius, quadrature_order=256
        ).to_array()[..., embedded_volume]
        error = abs(embedded - original).max(axis=(0, 1))
        magnitude = abs(original).max(axis=(0, 1))
        assert np.all(error <= 1e-11 * magnitude)
        current_errors.append(float(np.max(error[magnitude > 0] / magnitude[magnitude > 0])))
    report["checks"]["current_embedding_peak_relative_errors"] = current_errors
    scale = np.sqrt(np.diag(H)[new])
    gram = H[np.ix_(permutation, permutation)]
    gram[:old_size] = solve_triangular(K0, gram[:old_size], lower=True)
    gram[old_size:] /= scale[:, None]
    gram[:, :old_size] = solve_triangular(K0, gram[:, :old_size].T, lower=True).T
    gram[:, old_size:] /= scale
    report["checks"]["reassembled_old_energy_relative_norm"] = float(
        np.linalg.norm(gram[:old_size, :old_size] - np.eye(old_size)) / np.sqrt(old_size)
    )
    save()
    gram[:old_size, :old_size] = np.eye(old_size)
    C = cholesky(gram, lower=True)
    anchor_factor = np.zeros_like(H)
    anchor_factor[:old_size, :old_size] = K0
    anchor_factor[old_size:, old_size:] = np.diag(scale)
    factor = anchor_factor @ C
    print(
        "Combined magnetic energy assembled",
        size,
        report["checks"],
        perf_counter() - started,
        flush=True,
    )
    del H, gram, p
    report["active_calculation"] = "boundary work and prescribed drive"
    save()
    work = np.zeros((2, size, size))
    forcing = np.zeros((size, len(input_times)))
    phase = np.r_[all_labels[uids], phases[jids], all_labels[-nv:][vids], 6, -6, signed[extra]][
        permutation
    ]
    reference = dict(
        basis=SHBasis(meta["input_degree"], meta["input_order"]),
        voltage=old_data["input/voltage_coefficients"],
        magnetic={"linear": old_data["input/tangential_magnetic_coefficients/linear"]},
    )
    grid = dipole_boundary_grid(currents, 1024, 1, closed_coordinate="sine")
    for radius in (a, R):
        for first in range(0, grid.size, 128):
            part = slice(first, first + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            th = np.deg2rad(points.theta)
            B = np.concatenate(
                (
                    currents.toroidal_field_operator(
                        points, radius, quadrature_order=256
                    ).to_array(),
                    _junction_toroidal_field(
                        currents.orders,
                        th,
                        np.zeros(points.size),
                        np.full(points.size, radius / a),
                        R / a,
                    ),
                    grazing_toroidal_field(
                        currents.orders,
                        th,
                        np.zeros(points.size),
                        np.full(points.size, radius / a),
                        R / a,
                    ),
                ),
                axis=-1,
            )[..., jids]
            field = np.zeros((2 if radius == a else 3, points.size, size))
            if radius == a:
                G = gradient(points)[..., uids]
                field[..., :U] = np.stack((G[1], -G[0])) / MU0
                field[..., U : U + J] = np.stack((-B[2], B[1])) / MU0
            else:
                G = np.concatenate(
                    (
                        upper_gradient(points),
                        cusp_gradient(points),
                        np.stack(
                            [
                                basis.scalar_evaluation_array(
                                    points, component, persist=False, coefficient_indices=extra
                                )
                                for component in ("theta", "phi")
                            ]
                        ),
                    ),
                    axis=-1,
                )
                field[..., U : U + J] = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
                field[..., U + J :] = np.stack((np.zeros_like(G[0]), -G[1], G[0])) / MU0
            field = field[..., permutation]
            _, cosine, sine = longitude_components(field, phase)
            cosine, sine = cosine[6], sine[6]
            # Fourier components belong to physical coordinates.
            # The energy factor can mix these coordinates; transform
            # the two already separated field arrays, not their labels.
            for value in (cosine, sine):
                value[..., :old_size] = solve_triangular(
                    K0, value[..., :old_size].reshape(-1, old_size).T, lower=True
                ).T.reshape(value.shape[:-1] + (old_size,))
                value[..., old_size:] /= scale
            direction = np.stack((2 * np.cos(th), np.sin(th), np.zeros(points.size)))
            area = radius**2 * np.asarray(grid.area_weights[part])
            if radius == R:
                Z = alfven_impedance_operator(
                    M / R**3 * direction,
                    native["load_mass_density_kg_m3"],
                    np.broadcast_to([[1.0], [0.0], [0.0]], direction.shape),
                    boris_speed=native["boris_speed_m_s"],
                )
            for load, name in enumerate(("reference", "response")):
                if radius == a:
                    h = np.sign(M) * direction / np.linalg.norm(direction, axis=0)
                    eta = np.asarray(
                        perpendicular_resistance_tensor(
                            *conductance_to_resistance(*meta["sheet_conductance_S"][name]), h
                        )
                    )[1:, 1:]
                    if load:
                        eta /= 1 + settings["conductance_contrast"][0] * np.cos(th)
                    Ec, Es = [np.einsum("cdp,dpj->cpj", eta, v) for v in (cosine, sine)]
                else:
                    Ec, Es = Z(cosine), Z(sine)
                work[load] -= 0.5 * (
                    np.einsum("cpi,cpj,p->ij", cosine, Ec, area, optimize=True)
                    + np.einsum("cpi,cpj,p->ij", sine, Es, area, optimize=True)
                )
            if radius == R:
                phi = 2 * np.pi * np.arange(13) / 13
                points_phi = SphericalGrid(
                    theta=np.repeat(points.theta, 13), phi=np.tile(np.rad2deg(phi), points.size)
                )
                e, b = [
                    v.reshape(3, points.size, 13, -1)
                    for v in reference_fields(reference, points_phi, R, "linear")
                ]
                incoming = e - Z(np.stack((np.zeros_like(b[0]), b[2], -b[1])) / MU0)
                for component, trig in ((cosine, np.cos(6 * phi)), (sine, np.sin(6 * phi))):
                    f = np.mean(incoming * trig[None, None, :, None], axis=2)
                    forcing -= np.einsum("cpi,cpt,p->it", component, f, area, optimize=True)
        print("Combined boundary work", radius, perf_counter() - started, flush=True)
    report["checks"]["reassembled_old_work_relative_norm"] = [
        float(np.linalg.norm(w[:old_size, :old_size] - old) / np.linalg.norm(old))
        for w, old in zip(work, A0, strict=True)
    ]
    report["checks"]["reassembled_old_drive_relative_norm"] = float(
        np.linalg.norm(forcing[:old_size] - F0) / np.linalg.norm(F0)
    )
    report["active_calculation"] = "both time histories"
    save()
    work[:, :old_size, :old_size], forcing[:old_size] = A0, F0
    drive = solve_triangular(C, forcing, lower=True)
    generators = []
    physical_forcing = solve_triangular(factor.T, drive, lower=False)
    checkpoint = dict(times=times, **{"input/time_seconds": input_times}, forcing=physical_forcing)
    for load, name in enumerate(("reference", "response")):
        A = solve_triangular(C, work[load], lower=True)
        A = solve_triangular(C, A.T, lower=True).T
        z = evolve_gap_history(as_linear_map(A), input_times, drive, solve(A, -drive[:, 0]), times)
        interval = np.minimum(
            np.searchsorted(input_times, times, side="right") - 1, len(input_times) - 2
        )
        checkpoint[name] = solve_triangular(factor.T, z, lower=False)
        checkpoint[name + "_rate"] = solve_triangular(
            factor.T, A @ z + drive[:, interval], lower=False
        )
        generators.append(A)
    samples, state, rate = history_samples(checkpoint, "")
    assert samples == candidate_meta["samples"]
    for name, field in (("state", state), ("rate", rate)):
        base = np.zeros((size,) + baseline[name].shape[1:])
        base[retained] = baseline[name]
        full = np.empty_like(field)
        full[permutation] = field
        arrays["32_128_64_192/" + name], arrays["36_160_80_256/" + name] = base, full
    arrays.update(
        energy_factor=factor,
        energy_generators=np.stack(generators),
        energy_forcing=drive,
        times=times,
        **{"input/time_seconds": input_times},
        physical_permutation=permutation,
        current_indices=jids,
        inner_indices=uids,
        Pu=Pu,
        Pv=Pv[:, : old_data["Pv"].shape[1]],
        selected=np.flatnonzero(abs(all_labels) == 6),
        jumps=jumps,
    )
    report.update(
        completed=True,
        active_calculation=None,
        samples=samples,
        states=["reference", "response"],
        current_degree=36,
        closed_degree=160,
        cap_degree=80,
        upper_base_degree=192,
        source_metadata=meta,
        upper_harmonic_degrees=np.asarray(basis.n)[extra].tolist(),
        upper_harmonic_orders=signed[extra].tolist(),
        boundary_table=str(boundary),
        geometry=str(args.output.with_suffix(".npz")),
        state_count=size,
        saved_system_convention="H=K K.T; z=K.T x; z_dot=A_energy z+f_energy",
        note="The system factor uses physical_permutation; field histories use the full enlarged regional/current/upper ordering.",
    )
    save()
    print("Combined histories complete", report["checks"], perf_counter() - started, flush=True)


if __name__ == "__main__":
    main()
