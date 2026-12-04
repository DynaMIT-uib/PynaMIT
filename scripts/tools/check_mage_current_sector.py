"""Re-solve a nonaxisymmetric current sector of the native pilot.

Axisymmetric geometry and loads preserve |m|, with both real phases
and their Hall coupling. Reassemble the current magnetic energy and
both boundary works in that invariant sector; retain the parent's
potential energy, input fit and clock. Nested current spaces are
Galerkin restrictions of H, W and F, never principal blocks of A.
With --closed-degrees and --cap-degrees, refine the regional magnetic
potentials together with current degree. Reassemble their physical
energy with the parent's quadrature; keep the upper potential
and inputs fixed.

Green tables are explicitly selected-sector files from
check_gap_reconstruction --fourier-order. This is a CPU convergence
experiment, not a new physical model or ordinary Simulation option.
The baseline must reproduce the parent's sector before a refinement
can be used as evidence. All other sectors remain unqualified here.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from kompe.math import as_linear_map, backend_context, take_linear_map
from scipy.linalg import cholesky, qr, solve, solve_triangular
from scripts.tools.check_current_boundary import prepare_current_boundary_field
from scripts.tools.check_gap_reconstruction import (
    continuous_current_energy,
    longitude_components,
    poloidal_field_interpolator,
    potential_trace_operators,
)
from scripts.tools.check_mage_gap_history import footprint_electric_jumps
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_observables import latitude_moments
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_mage_subspaces import coordinate_degrees
from scripts.tools.check_normal_trace import footprint_test_grid, sheet_electric_field
from scripts.tools.check_regional_traces import (
    _surface_curl_energy,
    equatorial_potential_traces,
    regional_potential_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis
from pynamit.simulation.electrodynamics.field_line_induction import dipole_boundary_grid
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
)
from pynamit.workflows.mage.gap import evolve_gap_history


def evolve_energy_subspace(L, work, forcing, active, input_times, times):
    """Restrict energy forms without ill-scaled intermediate matrices.

    H=L L.T and z=L.T x. The exact physical coordinate injection P
    has energy columns L.T P=Q R. QR retains ALL columns: no cutoff,
    regularization or change to the Galerkin problem. Evolve in Q,
    then return the physical coefficients R^-1 y and their generator.
    """
    Q, R = qr(L.T[:, active], mode="economic")
    drive = Q.T @ forcing
    states, generators = [], []
    for W in work:
        A = Q.T @ W @ Q
        z = evolve_gap_history(as_linear_map(A), input_times, drive, solve(A, -drive[:, 0]), times)
        states.append(solve_triangular(R, z, lower=False))
        generators.append(solve_triangular(R, A @ R, lower=False))
    return np.stack(states, -1), np.stack(generators), solve_triangular(R, drive, lower=False)


def sector_field_history(report, arrays, state, generators, forcing):
    """Embed one Fourier history for independent field diagnostics.

    Unused coordinates and incoming Fourier phases are zero, not copied
    from a differently resolved history. Rates come from A*x+f on the
    saved held-input clock, never from temporal differencing. The output
    is evaluation-only: it contains no invented full-space H or A and
    cannot establish convergence of the other Fourier sectors.
    """
    meta = copy.deepcopy(report["source_metadata"])
    settings, native = meta["settings"], meta["native"]
    if settings["conductance_contrast"][1] != 0:
        raise ValueError("A single Fourier history needs axisymmetric loads.")
    m, mmax = report["fourier_order"], meta["longitude_order"]
    settings["inner_degree"] = max(report["closed_degrees"])
    settings["cap_degree"] = max(report.get("cap_degrees", [settings["cap_degree"]]))
    currents = DipoleCurrentBasis(
        report["current_degree"],
        mmax,
        inner_radius=native["inner_radius_m"],
        outer_radius=native["outer_radius_m"],
        dipole_moment=native["dipole_moment_T_m3"],
    )
    outer = SHBasis(settings["outer_degree"], mmax)
    g = settings["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    labels = regional_state_orders(
        currents, settings["inner_degree"], settings["cap_degree"], outer, grazing, equatorial=True
    )
    selected = np.asarray(arrays["selected"])
    if not np.array_equal(selected, np.flatnonzero(labels == m)):
        raise ValueError("The checkpoint must retain the entire declared Fourier pair.")
    times, inputs = arrays["times"], arrays["input/time_seconds"]
    intervals = np.minimum(np.searchsorted(inputs, times, side="right") - 1, inputs.size - 2)
    rates = np.stack(
        [A @ state[..., j] + forcing[:, intervals] for j, A in enumerate(generators)], -1
    )
    values = np.zeros((labels.size, times.size, 2))
    derivatives = np.zeros_like(values)
    drive = np.zeros((labels.size, inputs.size))
    values[selected], derivatives[selected], drive[selected] = state, rates, forcing
    U, V = arrays["Pu"].shape[1], arrays["Pv"].shape[1]
    nv = outer.coefficient_count + 2 * len(currents.orders)
    nu = labels.size - currents.coefficient_count - len(currents.orders) - len(grazing) - nv
    Pu = np.zeros((arrays["Pu"].shape[0], nu))
    Pv = np.zeros((arrays["Pv"].shape[0], nv))
    Pu[:, selected[:U]], Pv[:, selected[-V:] - (labels.size - nv)] = arrays["Pu"], arrays["Pv"]
    for name in (
        "current_energy_audit",
        "regional_refinement",
        "fourier_off_block_relative_norm",
        "evolution_block_sizes",
        "assembly_and_history_seconds",
        "cases",
    ):
        meta.pop(name, None)
    meta.update(
        evaluation_only=True,
        fourier_sector=m,
        current_degree=currents.degree,
        sector_scope="Both real phases of this invariant Fourier sector only; not the full native solution.",
    )
    key = str(settings["inner_degree"]) + "/"
    result = {
        "assembly_metadata_json": json.dumps(meta),
        "times": times,
        key + "Pu": Pu,
        key + "Pv": Pv,
        key + "forcing": drive,
    }
    for j, name in enumerate(("reference", "response")):
        result[key + name] = values[..., j]
        result[key + name + "_rate"] = derivatives[..., j]
    input_basis = SHBasis(meta["input_degree"], meta["input_order"])
    for name in (
        "input/time_seconds",
        "input/voltage_coefficients",
        "input/tangential_magnetic_coefficients/linear",
    ):
        result[name] = arrays[name].copy()
        if name != "input/time_seconds":
            result[name][..., abs(input_basis.m) != m, :] = 0
    return result


def measure_sector(report, arrays, pilot_path, *, orders=(32, 48, 64), histories=None):
    """Measure both Fourier phases using unchanged finite-area budgets.

    Exact longitude integration needs only phi=0 and pi/(2m).
    Refine latitude quadrature independently, including both footprints
    and all original bands, fields, output times and total solutions.
    This changes neither the evolved fields nor the frozen scales.
    Optional histories have (coordinate,case,time,total) axes in the
    same spatial coordinates. Use them to compare re-solved energy
    assemblies without pretending that the current degree changed.
    """
    pilot = json.loads(pilot_path.read_text())
    if not pilot["completed"] or report["sources"][0] not in pilot["sources"]:
        raise ValueError("Use the original completed observer of this parent.")
    meta = report["source_metadata"]
    s, native = meta["settings"], meta["native"]
    a, R, M = (native[n] for n in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    m, mmax = report["fourier_order"], meta["longitude_order"]
    currents = DipoleCurrentBasis(
        report["current_degree"], mmax, inner_radius=a, outer_radius=R, dipole_moment=M
    )
    g = s["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    Pu, Pv, times = arrays["Pu"], arrays["Pv"], arrays["times"]
    U, V = Pu.shape[1], Pv.shape[1]
    if not np.array_equal(times, pilot["times_seconds"]):
        raise ValueError("Keep every original output time.")
    uids = arrays["inner_indices"]
    if histories is None:
        values = np.zeros((arrays["H"].shape[0], len(report["degrees"]), times.size, 2))
        for i, degree in enumerate(report["degrees"]):
            values[arrays[f"{degree}/indices"], i] = arrays[f"{degree}/state"]
    else:
        values = np.asarray(histories)
        if (
            values.ndim != 4
            or values.shape[0] != arrays["H"].shape[0]
            or values.shape[1] < 2
            or values.shape[2:] != (times.size, 2)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Use finite (coordinate,case,time,total) histories in this space.")
    shape = values.shape[1:]
    values = values.reshape(values.shape[0], -1)
    J = currents.coefficient_count + len(currents.orders) + len(grazing)
    expansion = take_linear_map((J,), arrays["current_indices"]).adjoint()
    with np.load(report["inner_table"]) as table:
        basis = SHBasis(int(table["degree"]), mmax)
        cf = np.zeros((2, basis.coefficient_count, currents.coefficient_count))
        cf[..., table["current_indices"]] = table["tangential"]
        field = prepare_current_boundary_field(
            currents,
            basis,
            cf,
            quadrature_order=int(table["source_order"]),
            grazing_orders=grazing,
            singularities=True,
            current_map=expansion @ as_linear_map(values[U:-V]),
        )
    _, gradient, _, jumps, _ = regional_potential_traces(
        SHBasis(max(1, mmax), mmax),
        max(report["closed_degrees"]),
        cap_degree=max(report.get("cap_degrees", [s["cap_degree"]])),
        inner_radius=a,
        outer_radius=R,
        energy_degree=max(1, mmax),
        quadrature_order=8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    normal_basis = SHBasis(s["continuation"], mmax)
    normal, _ = potential_trace_operators(normal_basis, inner_radius=a, outer_radius=R)
    br = normal(np.stack((Pu @ values[:U], Pv @ values[-V:])))[0]
    etaP, etaH = conductance_to_resistance(
        *np.asarray([meta["sheet_conductance_S"][n] for n in ("reference", "response")]).T
    )
    etaP, etaH = (np.tile(v, values.shape[1] // 2) for v in (etaP, etaH))

    def evaluate(points):
        phases = []
        for phi in (0, 90 / m):
            samples = SphericalGrid(theta=points.theta, phi=phi)
            B = field(samples, a).to_array()
            jump = B[1:] - gradient(samples)[..., uids] @ values[:U]
            K = np.stack((-jump[1], jump[0])) / MU0
            E = sheet_electric_field(samples, K, M, etaP, etaH)
            E[..., 1::2] /= (1 + s["conductance_contrast"][0] * np.cos(np.deg2rad(samples.theta)))[
                :, None
            ]
            phases.append(
                np.concatenate(
                    (
                        K,
                        E,
                        normal_basis.scalar_evaluation_operator(samples, persist=False)(br)[None],
                    )
                )
            )
        return np.stack(phases, axis=2) * np.pi / 4

    # Single-sector, axisymmetric loads: these two longitudes give
    # the exact real Fourier coefficients, not a sampled supremum.
    current_values = expansion(values[U:-V])
    k, phases = currents.coefficient_count, len(currents.orders)
    jump = footprint_electric_jumps(
        (jumps[..., uids] @ values[:U]).reshape(2, phases, -1, 2),
        current_values[k : k + phases].reshape(phases, -1, 2),
        current_values[k + phases :].reshape(len(grazing), -1, 2),
        phases=currents.orders,
        grazing_orders=grazing,
        radius_ratio=a / R,
        dipole_moment=M,
        conductances=[meta["sheet_conductance_S"][n] for n in ("reference", "response")],
        contrast=s["conductance_contrast"],
        phi=[0, 90 / m],
    ).reshape((2, 2) + shape)
    jump = np.concatenate((jump, jump[..., 1:] - jump[..., :1]), axis=-1)
    measurements = dict(footprint_jump_coefficients_V_m=jump)
    report["footprint_jumps"] = dict(
        axes=["hemisphere", "phase", "refinement", "time", "state"],
        hemispheres=["north", "south"],
        phases=[m, -m],
        states=["reference", "response", "correction"],
        maximum_absolute_jump_V_m=np.linalg.norm(jump, axis=1).max(axis=(0, 2)).tolist(),
        meaning="Analytic increasing-theta E_phi jump. Longitude supremum over both real phases, both footprints and all times; no continuity constraint or interface acceptance inferred.",
    )
    for width in (2.0, 5.0):
        original = [row for row in pilot["checks"] if row["half_width_degrees"] == width][-1]
        centres = original["centres_deg"]
        phases = [original["phases"].index(m), original["phases"].index(-m)]
        with np.load(pilot_path.with_suffix(".npz")) as frozen:
            scale = frozen[f"{width}/phase_scale"][:, :, phases]
            parent = frozen[f"{width}/{original['quadrature_order']}"][:, :, phases, 0]
        levels = []
        for order in orders:
            grid = footprint_test_grid(
                inner_radius=a,
                outer_radius=R,
                longitude_order=0,
                quadrature_order=order,
                band_half_width_degrees=width,
                extra_colatitudes=centres[2:],
            )
            measured, _ = latitude_moments(grid, centres, width, 0, evaluate)
            measured = measured[:, :, 0].reshape((5, len(centres), 2) + shape)
            measured = np.concatenate((measured, measured[..., 1:] - measured[..., :1]), -1)
            measurements[f"{width}/{order}"] = measured
            levels.append(measured)
            print("Sector moments width/order", width, order, flush=True)
        uncertainty = (
            np.max(abs(np.diff(np.stack(levels), axis=0)), axis=0) / scale[..., None, None, :]
        )
        final = levels[-1]
        increments = abs(np.diff(final, axis=3)) / scale[..., None, None, :]
        baseline = abs(final[..., 0, :, :] - parent) / scale[..., None, :]
        report["checks"].append(
            dict(
                half_width_degrees=width,
                centres_deg=centres,
                phases=[m, -m],
                orders=list(orders),
                fields=pilot["fields"],
                units=pilot["units"],
                maximum_increments_fraction=increments.max(axis=(0, 1, 2, 4, 5)).tolist(),
                baseline_maximum_difference_fraction=float(baseline.max()),
                maximum_diagnostic_uncertainty_fraction=float(uncertainty.max()),
                baseline_pass=bool(np.all(baseline <= 1e-4)),
                increments_pass=bool(np.all(increments <= 0.0025)),
                diagnostic_pass=bool(np.all(uncertainty <= 1e-4)),
            )
        )
        measurements[f"{width}/phase_scale"] = scale
    for path in (pilot_path, pilot_path.with_suffix(".npz")):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))
    return measurements


def main():
    """Reassemble and evolve one Fourier pair's current spaces."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("field_table", type=Path)
    p.add_argument("inner_table", type=Path)
    p.add_argument("outer_table", type=Path)
    p.add_argument("--degrees", type=int, nargs=3, required=True)
    p.add_argument(
        "--closed-degrees",
        type=int,
        nargs=3,
        help="Joint closed-potential degrees, starting at the parent; otherwise retain its space.",
    )
    p.add_argument(
        "--cap-degrees",
        type=int,
        nargs=3,
        help="Joint cap-potential degrees, starting at the parent; otherwise retain its space.",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--pilot",
        type=Path,
        required=True,
        help="Original finite-area observer with frozen scales.",
    )
    args = p.parse_args()
    started = perf_counter()
    with np.load(args.checkpoint) as parent:
        meta = json.loads(str(parent["assembly_metadata_json"]))
        s, native = meta["settings"], meta["native"]
        if (
            s["conductance_contrast"][1] != 0
            or s["trace_space"] != "regional"
            or s["outer_trace_space"] != "equatorial"
            or meta["initialization"] != "own-equilibrium"
            or any(
                name in parent
                for name in ("state_embedding", "closed_embedding", "current_embedding")
            )
        ):
            raise NotImplementedError(
                "Use the untransformed, axisymmetric, own-equilibrium pilot."
            )
        key = f"{s['inner_degree']}/"
        Pu, Pv = parent[key + "Pu"], parent[key + "Pv"]
        old_H = parent[key + "H"]
        old_states = np.stack([parent[key + name] for name in ("reference", "response")], -1)
        times, input_times = parent["times"], parent["input/time_seconds"]
        inputs = {name: parent[name] for name in parent.files if name.startswith("input/")}
    a, R, M = (native[name] for name in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    mmax = meta["longitude_order"]
    geometry = dict(inner_radius=a, outer_radius=R, dipole_moment=M)
    old_currents = DipoleCurrentBasis(meta["current_degree"], mmax, **geometry)
    with np.load(args.field_table) as table:
        m, degree = int(table["fourier_order"]), int(table["current_degree"])
        currents = DipoleCurrentBasis(degree, mmax, **geometry)
        volume_ids = table["current_indices"]
        field_basis = SHBasis(int(table["degree"]), mmax)
        poloidal = poloidal_field_interpolator(
            field_basis, table["radii"], table["radial"], table["tangential"]
        )
        field_settings = {
            name: table[name].item()
            for name in ("degree", "panels", "green_order", "source_order", "green_quadrature")
        }
    if (
        not 1 <= m <= mmax
        or args.degrees[0] != old_currents.degree
        or args.degrees[-1] != degree
        or np.any(np.diff(args.degrees) <= 0)
    ):
        p.error(
            "Use a nonzero Fourier pair and three increasing current degrees from parent to table."
        )
    closed_degrees = args.closed_degrees or [s["inner_degree"]] * 3
    if closed_degrees[0] != s["inner_degree"] or np.any(np.diff(closed_degrees) < 0):
        p.error("Closed degrees must be nondecreasing and start at the parent degree.")
    D = max(closed_degrees)
    cap_degrees = args.cap_degrees or [s["cap_degree"]] * 3
    if cap_degrees[0] != s["cap_degree"] or np.any(np.diff(cap_degrees) < 0):
        p.error("Cap degrees must be nondecreasing and start at the parent degree.")
    cap_degree = max(cap_degrees)
    potential_energy_order = None
    if D != s["inner_degree"] or cap_degree != s["cap_degree"]:
        potential_energy_order = (
            meta["regional_refinement"]["energy_order"]
            if "regional_refinement" in meta
            else s["trace_energy_order"]
        )
        if potential_energy_order is None:
            p.error("Joint refinement needs a declared physical sheet-energy quadrature.")
    continuation = SHBasis(s["continuation"], mmax)
    projected, grad_u, _, _, _ = regional_potential_traces(
        continuation if potential_energy_order is not None else SHBasis(max(1, mmax), mmax),
        D,
        cap_degree=cap_degree,
        inner_radius=a,
        outer_radius=R,
        energy_degree=s["continuation"] if potential_energy_order is not None else max(1, mmax),
        quadrature_order=s["trace_quadrature"] if potential_energy_order is not None else 8,
        cap_coordinates=s["cap_coordinates"],
        closed_coordinates=s["closed_coordinates"],
    )
    if potential_energy_order is not None:
        Pu = projected
    for name, expected in (
        ("degree", meta["current_field_degree"]),
        ("panels", meta["radial_table_panels"]),
        ("green_order", meta["green_quadrature_order"]),
        ("source_order", meta["current_source_order"]),
    ):
        if field_settings[name] != expected:
            raise ValueError(f"Retain the parent volume-field {name}.")
    g = s["grazing_order"]
    grazing = np.r_[np.arange(g + 1), -np.arange(1, g + 1)]
    outer_basis = SHBasis(s["outer_degree"], mmax)
    labels = regional_state_orders(
        currents, D, cap_degree, outer_basis, grazing, equatorial=True, signed=True
    )
    old_labels = regional_state_orders(
        old_currents,
        s["inner_degree"],
        s["cap_degree"],
        outer_basis,
        grazing,
        equatorial=True,
        signed=True,
    )
    nu, nv = Pu.shape[1], Pv.shape[1]
    selected = np.flatnonzero(abs(labels) == m)
    uids = np.flatnonzero(abs(labels[:nu]) == m)
    vids = np.flatnonzero(abs(labels[-nv:]) == m)
    jids = np.flatnonzero(abs(labels[nu:-nv]) == m)
    nc = labels.size - nu - nv
    if not np.array_equal(volume_ids, jids[jids < currents.coefficient_count]):
        raise ValueError(
            "The table must contain every volume-current coordinate of this Fourier pair."
        )
    for path in (args.field_table, args.inner_table, args.outer_table):
        with np.load(path) as table:
            for name, expected in dict(
                **geometry,
                max_order=mmax,
                current_degree=degree,
                fourier_order=m,
                current_indices=volume_ids,
                current_coordinates=currents.coordinate_convention,
            ).items():
                if not np.array_equal(table[name], expected):
                    raise ValueError(f"Selected Green tables must preserve {name}.")
    # Current-space refinement must not also change the boundary
    # quadrature or SH cutoff. The two spheres may use different
    # parent tables; truncating the finer one is not the same audit.
    boundary_settings = []
    for path, original in (
        (args.inner_table, meta["inner_boundary_refinement"]["table"]),
        (args.outer_table, s["boundary_table"]),
    ):
        with np.load(path) as table, np.load(original) as parent_table:
            settings = {}
            for name in ("degree", "green_order", "source_order", "green_quadrature"):
                if not np.array_equal(table[name], parent_table[name]):
                    raise ValueError(f"Retain the parent boundary {name} for {path}.")
                settings[name] = table[name].item()
            boundary_settings.append(settings)
    U, J, V = len(uids), len(jids), len(vids)
    size = U + J + V
    H = np.zeros((size, size))
    outer_old = old_H.shape[0] - nv + vids
    H[-V:, -V:] = old_H[np.ix_(outer_old, outer_old)]
    if potential_energy_order is None:
        H[:U, :U] = old_H[np.ix_(uids, uids)]
        H[:U, -V:] = old_H[np.ix_(uids, outer_old)]
    else:
        # The free-space Newton energy is diagonal in Fourier phase,
        # but retains every cross term between regional profiles.
        # Only |m| is requested; no other order contributes to this
        # exact invariant sector. Both real phases have the same Gram.
        cosine = np.flatnonzero(labels[uids] == m)
        sine = np.flatnonzero(labels[uids] == -m)
        columns = [np.array([], dtype=int) for _ in range(m)] + [uids[cosine]]
        metric = _surface_curl_energy(
            grad_u,
            columns,
            inner_radius=a,
            outer_radius=R,
            quadrature_order=potential_energy_order,
            closed_coordinates=s["closed_coordinates"],
        )[m] * (a**3 / MU0)
        for phase in (cosine, sine):
            H[np.ix_(phase, phase)] = metric
        n = np.asarray(continuation.n)
        norms = 4 * np.pi / (2 * n + 1)
        image = a**3 / MU0 * n**2 / (2 * n + 1) * (a / R) ** (2 * n + 1) * norms
        cross = -(a**3) / MU0 * n * (a / R) ** (n - 1) * norms
        H[:U, :U] += Pu[:, uids].T @ (image[:, None] * Pu[:, uids])
        H[:U, -V:] = Pu[:, uids].T @ (cross[:, None] * Pv[:, vids])
    H[-V:, :U] = H[:U, -V:].T
    volume_expansion = take_linear_map((currents.coefficient_count,), volume_ids).adjoint()
    current_expansion = take_linear_map((nc,), jids).adjoint()

    def full_poloidal(radii):
        # Only selected columns were integrated. Zero extension here
        # supplies the common energy routine's declared full domain;
        # the exact selection below removes them before inner products.
        return tuple(
            np.moveaxis(volume_expansion(np.moveaxis(v, -1, 0)), 0, -1) for v in poloidal(radii)
        )

    edges = a + (R - a) * (1 - np.cos(np.pi * np.linspace(0, 1, s["energy_panels"] + 1))) / 2
    H[U : U + J, U : U + J] = continuous_current_energy(
        currents,
        field_basis,
        full_poloidal,
        edges,
        source_order=field_settings["source_order"],
        angular_order=s["energy_angular"],
        radial_order=s["energy_radial"],
        grazing_orders=grazing,
        coefficients=current_expansion,
    )
    print("Sector energy assembled", perf_counter() - started, flush=True)
    factor = cholesky(H, lower=True)
    _, grad_v, _ = equatorial_potential_traces(
        SHBasis(s["continuation"], mmax),
        s["outer_degree"],
        outer_radius=R,
        energy_degree=s["energy_degree"],
    )
    reference = dict(
        basis=SHBasis(meta["input_degree"], meta["input_order"]),
        voltage=inputs["input/voltage_coefficients"],
        magnetic={"linear": inputs["input/tangential_magnetic_coefficients/linear"]},
    )
    work = np.zeros((2, size, size))
    forcing = np.zeros((size, input_times.size))
    inner = meta["inner_boundary_refinement"]
    for radius, order, path in (
        (a, inner["boundary_order"], args.inner_table),
        (R, s["boundary_order"], args.outer_table),
    ):
        with np.load(path) as table:
            bb = SHBasis(int(table["degree"]), mmax)
            boundary_order = int(table["source_order"])
            expanded = np.zeros((2, bb.coefficient_count, currents.coefficient_count))
            expanded[..., volume_ids] = table["tangential"]
        field = prepare_current_boundary_field(
            currents,
            bb,
            expanded,
            quadrature_order=boundary_order,
            grazing_orders=grazing,
            singularities=True,
            current_map=current_expansion,
        )
        del expanded
        grid = dipole_boundary_grid(
            currents,
            order,
            1,
            closed_coordinate="sine" if s["closed_coordinates"] == "sine-graded" else "cosine",
        )
        active = np.arange(U + J) if radius == a else np.arange(U, size)
        signed = labels[selected][active]
        for start in range(0, grid.size, 128):
            part = slice(start, start + 128)
            points = SphericalGrid(theta=grid.theta[part], phi=0)
            B = field(points, radius).to_array()
            theta = np.deg2rad(points.theta)
            direction = np.stack((2 * np.cos(theta), np.sin(theta), np.zeros_like(theta)))
            weights = radius**2 * np.asarray(grid.area_weights[part])
            if radius == a:
                G = grad_u(points)[..., uids]
                K = np.concatenate((np.stack((G[1], -G[0])), np.stack((-B[2], B[1]))), -1) / MU0
                direction *= np.sign(M) / np.linalg.norm(direction, axis=0)
                tensors = [
                    np.asarray(
                        perpendicular_resistance_tensor(
                            *conductance_to_resistance(*meta["sheet_conductance_S"][name]),
                            direction,
                        )
                    )[1:, 1:]
                    for name in ("reference", "response")
                ]
                tensors[1] /= 1 + s["conductance_contrast"][0] * np.cos(theta)
            else:
                G = grad_v(points)[..., vids]
                K = (
                    np.concatenate(
                        (
                            np.stack((np.zeros_like(B[0]), B[2], -B[1])),
                            np.stack((np.zeros_like(G[0]), -G[1], G[0])),
                        ),
                        -1,
                    )
                    / MU0
                )
                Z = alfven_impedance_operator(
                    M / R**3 * direction,
                    native["load_mass_density_kg_m3"],
                    np.broadcast_to([[1.0], [0.0], [0.0]], direction.shape),
                    boris_speed=native["boris_speed_m_s"],
                )
            _, C, S = longitude_components(K, signed)
            amplitudes = []
            for values in (C[m], S[m]):
                full = np.zeros(values.shape[:-1] + (size,))
                full[..., active] = values
                # Whiten the fields BEFORE their quadratic work form.
                # Whiten-after-Gram amplifies cancellation in nearly
                # dependent coefficient directions at high degree.
                amplitudes.append(
                    solve_triangular(factor, full.reshape(-1, size).T, lower=True).T.reshape(
                        full.shape
                    )
                )
            C, S = amplitudes
            for load in range(2):
                if radius == a:
                    EC, ES = (np.einsum("cdp,dpj->cpj", tensors[load], v) for v in (C, S))
                else:
                    EC, ES = Z(C), Z(S)
                block = -0.5 * (
                    np.einsum("cpi,cpj,p->ij", C, EC, weights, optimize=True)
                    + np.einsum("cpi,cpj,p->ij", S, ES, weights, optimize=True)
                )
                work[load] += block
            if radius == R:
                # Exact product quadrature of two finite Fourier series.
                phi = (
                    2
                    * np.pi
                    * np.arange(mmax + meta["input_order"] + 1)
                    / (mmax + meta["input_order"] + 1)
                )
                samples = SphericalGrid(
                    theta=np.repeat(points.theta, phi.size),
                    phi=np.tile(np.rad2deg(phi), points.size),
                )
                e, b = reference_fields(reference, samples, R, "linear")
                e, b = (v.reshape(3, points.size, phi.size, -1) for v in (e, b))
                incoming = e - Z(np.stack((np.zeros_like(b[0]), b[2], -b[1])) / MU0)
                cos = np.mean(incoming * np.cos(m * phi)[None, None, :, None], axis=2)
                sin = np.mean(incoming * np.sin(m * phi)[None, None, :, None], axis=2)
                forcing -= np.einsum("cpi,cpt,p->it", C, cos, weights, optimize=True) + np.einsum(
                    "cpi,cpt,p->it", S, sin, weights, optimize=True
                )
            if start == 0 or start + 128 >= grid.size:
                print(
                    "Sector boundary work",
                    radius,
                    start + points.size,
                    grid.size,
                    perf_counter() - started,
                    flush=True,
                )
    degrees = coordinate_degrees(currents, D, cap_degree, outer_basis, grazing)
    arrays = dict(
        H=H,
        energy_factor=factor,
        energy_work=work,
        energy_forcing=forcing,
        selected=selected,
        inner_indices=uids,
        current_indices=jids,
        Pu=Pu[:, uids],
        Pv=Pv[:, vids],
        times=times,
        **inputs,
    )
    report = dict(
        completed=False,
        full_model_accepted=False,
        meaning=__doc__,
        source_metadata=meta,
        fourier_order=m,
        current_degree=degree,
        degrees=args.degrees,
        closed_degrees=closed_degrees,
        cap_degrees=cap_degrees,
        potential_energy_order=potential_energy_order,
        fields_table=str(args.field_table),
        inner_table=str(args.inner_table),
        outer_table=str(args.outer_table),
        boundary_settings=boundary_settings,
        field_settings=field_settings,
        work_coordinates="Fields whitened before integration; exact QR of nested energy-coordinate columns, with no mode removal.",
        checks=[],
        sources=[],
    )
    parent_sector = old_states[abs(old_labels) == m]
    old_metric = old_H[np.ix_(abs(old_labels) == m, abs(old_labels) == m)]
    for cutoff, closed, cap in zip(args.degrees, closed_degrees, cap_degrees, strict=True):
        keep = np.flatnonzero(
            (degrees["current"][selected] <= cutoff)
            & (degrees["closed"][selected] <= closed)
            & (degrees["cap"][selected] <= cap)
        )
        state, A, f = evolve_energy_subspace(factor, work, forcing, keep, input_times, times)
        arrays[f"{cutoff}/indices"], arrays[f"{cutoff}/state"] = keep, state
        arrays[f"{cutoff}/A"], arrays[f"{cutoff}/forcing"] = A, f
        if cutoff == old_currents.degree:
            delta = (state - parent_sector).reshape(keep.size, -1)
            norm = np.sqrt(np.sum(delta * (old_metric @ delta), axis=0))
            original = parent_sector.reshape(keep.size, -1)
            scale = np.sqrt(np.sum(original * (old_metric @ original), axis=0)).max()
            report["baseline_energy_norm_difference_fraction"] = float(norm.max() / scale)
        print(
            "Evolved current/closed/cap degrees",
            cutoff,
            closed,
            cap,
            perf_counter() - started,
            flush=True,
        )
    for path in (
        args.checkpoint,
        args.field_table,
        args.inner_table,
        args.outer_table,
        Path(inner["table"]),
        Path(s["boundary_table"]),
        Path(__file__),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        report["sources"].append(dict(path=str(path.resolve()), sha256=digest))
    # Preserve the actual re-solves even if a later measurement stops.
    arrays["metadata_json"] = json.dumps(report)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    measurements = measure_sector(report, arrays, args.pilot)
    np.savez_compressed(args.output.with_name(args.output.stem + "-moments.npz"), **measurements)
    report.update(
        completed=True,
        elapsed_seconds=perf_counter() - started,
        current_sector_refinement_pass=bool(report["checks"])
        and all(
            row["baseline_pass"] and row["increments_pass"] and row["diagnostic_pass"]
            for row in report["checks"]
        ),
    )
    arrays["metadata_json"] = json.dumps(report)
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with backend_context("numpy"):
        main()
