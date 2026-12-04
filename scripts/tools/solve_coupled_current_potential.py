"""Evolve regular FACs and both potentials in an IGRF load step.

Retain the original FAC, separating-sheet and boundary fields. Each new
smooth closed FAC has a curl-free return at the lower boundary. Vary
their Fourier order independently of the potential space. No measured
voltage, ribbon flux or magnetic field target enters the solve.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scripts.tools.solve_coupled_cross_mass import (
    boundary_power,
    igrf_snapshot,
    load_tube_geometry,
    mean_boundary_sources,
    read_arrays,
    step_coordinates,
)


def magnetic_step(mass, work, forcing, times):
    """Integrate H dx/dt + W x = forcing from zero *displacement*.

    Whiten the magnetic energy to change units, not the equation.
    Keep the raw mass and nonsymmetric (Hall) boundary work in the ODE.
    A nonpositive mass fails: no diagonal shift or discarded directions.
    Return endpoints and exact interval means in the original units.
    """
    diagonal = np.diag(mass)
    if not np.all(diagonal > 0):
        raise ValueError("Every retained magnetic field needs positive self energy.")
    scale = np.sqrt(diagonal)
    norm = np.outer(scale, scale)
    H = mass / norm
    factor = cholesky((H + H.T) / 2, lower=True)
    rotation = solve_triangular(factor.T, np.eye(len(H)), lower=False)
    coordinates = rotation / scale[:, None]
    values = step_coordinates(
        rotation.T @ H @ rotation,
        rotation.T @ (work / norm) @ rotation,
        rotation.T @ (forcing / scale),
        times,
    )
    return tuple(coordinates @ x for x in values)


def equilibrated_load_step(mass, work, drive, times, *, drive_scale):
    """Equilibrate a unit load, then evolve a change in its amplitude.

    The absolute equation is H xdot + W x + a(t) drive = 0. The field
    is continuous at the step; its rate need not be. Return physical
    states, rates, interval-mean states and the actual pre-step rate.
    """
    scale = np.sqrt(np.diag(work))
    steady = solve(work / np.outer(scale, scale), -drive / scale) / scale
    residual = -(work @ steady + drive)
    magnetic_scale = np.sqrt(np.diag(mass))
    pre_rate = (
        solve(mass / np.outer(magnetic_scale, magnetic_scale), residual / magnetic_scale)
        / magnetic_scale
    )
    change, rate, mean, _ = magnetic_step(mass, work, residual - (drive_scale - 1) * drive, times)
    return steady[:, None] + change, rate, steady[:, None] + mean, pre_rate


def main():
    """Save the coupled trajectory and its physical boundary work."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("space", "parent", "normal-field", "current-energy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-toroidal", type=Path)
    parser.add_argument("--parent-size", type=int, choices=(33, 36, 37), required=True)
    parser.add_argument("--longitude-order", type=int, choices=(0, 1, 2), required=True)
    args = parser.parse_args()
    output = args.output
    if output.suffix != ".npz" or output.exists() or output.with_suffix(".json").exists():
        parser.error("Choose a new trajectory NPZ and JSON.")
    provenance = {}

    def report(path):
        raw = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    space, sm = read_arrays(args.space, provenance)
    parent, pm = read_arrays(args.parent, provenance)
    normals, nm = read_arrays(args.normal_field, provenance)
    energy = report(args.current_energy)
    tor = report(args.native_toroidal) if args.native_toroidal else energy
    geometry = Path(pm["geometry"])
    geometry_hash = hashlib.sha256(geometry.read_bytes()).hexdigest()
    provenance[str(geometry)] = geometry_hash
    if not (
        sm["trajectory_sha256"] == pm["sha256"]
        and sm["geometry_sha256"] == pm["provenance"][str(geometry)] == geometry_hash
        and all(
            r["geometry_sha256"] == geometry_hash
            and r["trajectory_sha256"] == sm["parent33_sha256"]
            and r["trial_sha256"] == sm["broad_trial_sha256"]
            for r in (nm, energy, tor)
        )
    ):
        raise ValueError("Use the same current patterns, loaded parent and IGRF geometry.")

    # Cross work of a potential against a current is minus the potential
    # paired with that current's normal B on BOTH spheres. The returned
    # normals include the upper image. Native toroidal and harmonic
    # toroidal self energies are alternatives, never terms to add twice.
    n = args.parent_size
    meridians, phases = 3, 5  # three broad radial profiles; 1,cos1,sin1,cos2,sin2
    current = np.arange(meridians * phases).reshape(meridians, phases)
    current = current[:, : 2 * args.longitude_order + 1].ravel()
    cross = space["parent33_to_parent37"].T @ np.vstack(
        (space["parent33_mass_cross"], normals["mixed_energy"].T)
    )
    cross = cross[:n, current]
    G = np.array(energy["poloidal"]) + np.array(
        tor["gram"] if args.native_toroidal else tor["toroidal"]
    )
    M = np.block([[space["reduced_mass"][:n, :n], cross], [cross.T, G[np.ix_(current, current)]]])
    indices = np.r_[np.arange(n), space["basis"].shape[1] + current]
    W, f = space["work"][np.ix_(indices, indices)], space["rhs"][indices]
    t = space["times"]
    q, dq, qm, dqm = magnetic_step(M, W, f, t)
    np.testing.assert_array_equal(q[:, 0], 0)

    C, V = space["broad_current"][:, current], space["basis"][:, :n]
    nc, x0 = C.shape[0], space["initial"]
    np.testing.assert_array_equal(x0, parent["state"][:, 0])

    def lift(coeff):
        field = V @ coeff[:n]
        field[:nc] += C @ coeff[n:]
        return field

    state, rate = x0[:, None] + lift(q), lift(dq)
    mean, mean_rate = x0[:, None] + lift(qm), lift(dqm)

    # Compare increments in the physical energy norm, not in unlike
    # units or relative to individual coordinates which can cross zero.
    def energy_norm(v):
        return np.sqrt(np.sum(v * (M @ v), axis=0))

    increment = dqm * np.diff(t)
    relative_increment_error = energy_norm(np.diff(q, axis=1) - increment) / energy_norm(increment)
    np.testing.assert_allclose(relative_increment_error, 0, atol=1e-8)
    # The same lower/upper current inversions reconstruct actual fields
    # at endpoints and on interval means. Replay a known column.
    g, field = load_tube_geometry(geometry), igrf_snapshot()
    boundary, replay = mean_boundary_sources(
        parent,
        pm,
        np.column_stack((x0, state, mean)),
        np.column_stack((parent["rate"][:, 0], rate, mean_rate)),
        g,
        field,
        provenance,
    )
    nt = len(t)
    native = {k: v[..., 1 : nt + 1] for k, v in boundary.items()}
    means = {"mean_" + k: v[..., nt + 1 :] for k, v in boundary.items()}
    power = np.stack(
        [
            boundary_power(
                dict(native, times=t),
                pm["options"],
                g,
                field,
                upper=upper,
                order=12,
                longitudes=288,
                drive_scale=pm["controls"]["drive_scale"],
            )
            for upper in (False, True)
        ]
    )
    # First parent pattern is the physical initial steady field (not
    # zero). Retain its mixed energy with every rate and added current.
    steady = np.zeros(len(f))
    scale = space["sc"]
    steady[0] = (scale * x0) @ (scale * V[:, 0])
    if np.linalg.norm(scale * (steady[0] * V[:, 0] - x0)) > 2e-9 * np.linalg.norm(scale * x0):
        raise ValueError("The equilibrium does not lie on the first prepared magnetic pattern.")
    total = steady[:, None] + q
    # The derivative of x.T M x / 2 uses the symmetric bilinear part.
    # Leave skew quadrature error in the ODE and report it separately.
    energy_rate = np.sum(total * (((M + M.T) / 2) @ dq), axis=0)
    evolution_work = np.sum(total * (M @ dq), axis=0)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream,
            times=t,
            state=state,
            rate=rate,
            mean_state=mean,
            mean_rate=mean_rate,
            amplitudes=state[:nc],
            amplitude_rates=rate[:nc],
            boundary_power=power,
            reduced_mass=M,
            reduced_work=W,
            reduced_rhs=f,
            reduced_coordinates=q,
            reduced_rates=dq,
            reduced_mean_coordinates=qm,
            reduced_mean_rates=dqm,
            reduced_steady=steady,
            energy_rate=energy_rate,
            evolution_work=evolution_work,
            **native,
            **means,
        )
    with output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    residual = M @ dq + W @ q - f[:, None]
    metadata = {
        k: pm[k]
        for k in (
            "geometry",
            "current_basis",
            "options",
            "controls",
            "units",
            "source_axes",
            "state_order",
        )
    }
    for fn in (main, mean_boundary_sources, boundary_power, step_coordinates):
        p = Path(fn.__code__.co_filename)
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    metadata.update(
        scope=__doc__,
        parent_trajectory_sha256=pm["sha256"],
        geometry_sha256=geometry_hash,
        parent_directions=n,
        broad_current_longitude_order=args.longitude_order,
        dimension=len(f),
        native_current_columns=current.tolist(),
        sha256=digest,
        toroidal_energy_rule="native" if args.native_toroidal else "harmonic-control",
        broad_poloidal_rule=energy["rule"],
        additional_potential_cross_rule=nm["rules"],
        current_energy_path=str(args.current_energy),
        coupled_space_sha256=sm["sha256"],
        complete_steady_residual_included=True,
        native_packing_replay=replay,
        projected_ode_relative=float(np.linalg.norm(residual) / np.linalg.norm(f)),
        reduced_increment_energy_norm_relative=relative_increment_error.tolist(),
        energy_rate=energy_rate.tolist(),
        evolution_work=evolution_work.tolist(),
        boundary_power=power.tolist(),
        provenance=provenance,
        full_model_accepted=False,
    )
    with output.with_suffix(".json").open("x") as stream:
        json.dump(metadata, stream, indent=1, allow_nan=False)
        stream.write("\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
