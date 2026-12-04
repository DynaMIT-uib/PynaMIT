"""Evolve a step with a response direction from another magnetic mass.

The donor's initial derivative is chosen without measured voltages.
Currents, sheets, potentials and load laws are unchanged in the
receiver. Reciprocity gives the magnetic cross terms from
the saved receiver H V. Only the donor direction's self energy needs the
independent two-resolution magnetic reconstruction.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scripts.tools.check_coupled_flux_change import interval_means, mean_boundary_sources
from scripts.tools.observe_coupled_fields import (
    boundary_power,
    igrf_snapshot,
    load_tube_geometry,
    read_arrays,
)


def extend_trial(V, HV, WV, u, Wu, self_energy, scale):
    """Extend the energy trial without symmetrizing the Hall work."""
    M = V.T @ HV
    hu = HV.T @ u
    c = solve(M, hu)
    e = u - V @ c
    sn = np.linalg.norm(scale * e)
    ee = self_energy - 2 * (c @ hu) + c @ M @ c
    if ee <= 0 or sn == 0:
        raise ValueError("The external direction must add positive independent magnetic energy.")
    U = np.column_stack((V, e / sn))
    mass = np.empty((len(c) + 1, len(c) + 1))
    mass[:-1, :-1] = M
    mass[:-1, -1] = (hu - M @ c) / sn
    mass[-1, :-1] = (hu - c @ M) / sn
    mass[-1, -1] = ee / sn**2
    work = U.T @ np.column_stack((WV, (Wu - WV @ c) / sn))
    return U, mass, work


def step_coordinates(mass, work, rhs, times):
    """Endpoint and interval-mean z, zdot for M zdot + W z = rhs, z(0)=0."""
    # A constant coordinate supplies the load without inverting W.
    G = np.zeros((len(rhs) + 1, len(rhs) + 1))
    G[:-1] = solve(mass, np.column_stack((-work, rhs)))
    initial = np.zeros(len(G))
    initial[-1] = 1
    ends, means = interval_means(G, initial, times)
    return ends[:-1], (G @ ends)[:-1], means[:-1], (G @ means)[:-1]


def main():
    """Save endpoints, rates and interval means of the augmented trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receiver", "donor", "cross-energy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    dst = args.output
    if dst.suffix != ".npz" or dst.exists() or dst.with_suffix(".json").exists():
        parser.error("Choose a new NPZ trajectory.")
    provenance = {}

    def read(path):
        raw = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def directions(path, n):
        cols = [
            read_arrays(path.parent / f"direction-{i:03d}.npz", provenance)[0]
            for i in range(1, n + 1)
        ]
        return (np.column_stack([a[k] for a in cols]) for k in ("V", "HV", "WV"))

    receiver, tr = read_arrays(args.receiver, provenance)
    donor, donor_tr = read_arrays(args.donor, provenance)
    for k in ("geometry", "current_basis", "options", "units"):
        if tr[k] != donor_tr[k]:
            raise ValueError("Response spaces use different " + k)
    seed_path = Path(read(args.receiver.parent / "inputs.json")["solve"]).with_suffix(".npz")
    seed, info = read_arrays(seed_path, provenance)
    if not all(t["provenance"][str(seed_path)] == info["sha256"] for t in (tr, donor_tr)):
        raise ValueError("The donor and receiver must use the same physical steady state.")
    gamma = tr["controls"]["drive_scale"]
    if gamma != donor_tr["controls"]["drive_scale"]:
        raise ValueError("Compare directions for the same step.")
    for k in ("scalar_self", "toroidal"):
        if tr["controls"]["energy"][k] != donor_tr["controls"]["energy"][k]:
            raise ValueError("Only the poloidal mass/projection may change.")
    times, scale = receiver["times"], seed["scale"]
    np.testing.assert_array_equal(times, donor["times"])
    cross = read(args.cross_energy)
    if cross["trajectory_sha256"] != donor_tr["sha256"]:
        raise ValueError("The cross-energy Gram must measure the donor itself.")
    grams = []
    for t in (donor_tr, tr):
        pol = t["controls"]["energy"]["poloidal"]
        angular = t["controls"]["energy"]["scalar_projection"]
        matches = [
            row
            for row in cross["histories"]
            if all(row["orders"][k] == v for k, v in pol.items())
            and row["orders"]["boundary_order"] == angular["order"]
            and row["orders"]["longitudes"] == angular["longitudes"]
        ]
        if len(matches) != 1:
            raise ValueError("No unique independent reconstruction with this mass quadrature.")
        grams.append(np.asarray(matches[0]["complete_gram"]))
    u = donor["rate"][:, 0]
    D, HD, WD = directions(args.donor, donor_tr["dimension"])
    dc = (scale[:, None] * D).T @ (scale * u)
    np.testing.assert_allclose(
        np.linalg.norm(scale * (D @ dc - u)) / np.linalg.norm(scale * u), 0, atol=1e-11
    )
    old = u @ (HD @ dc)
    i = len(times)  # Gram ordering: all states, then all rates.
    self_energy = old + (grams[1][i, i] - grams[0][i, i])
    Wu = WD @ dc
    del D, HD, WD

    V, HV, WV = directions(args.receiver, tr["dimension"])
    U, mass, work = extend_trial(V, HV, WV, u, Wu, self_energy, scale)
    if np.linalg.eigvalsh((mass + mass.T) / 2)[0] <= 0:
        raise ArithmeticError("The extended magnetic energy is not positive.")
    # x=xs+Uz. Include the measured equilibrium residual in the force.
    xs = seed["state"]
    rhs = U.T @ (-seed["residual"] - (gamma - 1) * seed["forcing"])
    z, dz, zm, dzm = step_coordinates(mass, work, rhs, times)
    x, dx = xs[:, None] + U @ z, U @ dz
    xm, dxm = xs[:, None] + U @ zm, U @ dzm
    np.testing.assert_allclose(np.diff(z, axis=1), dzm * np.diff(times), rtol=1e-8, atol=1e-13)
    xs_coordinates = np.zeros(len(rhs))
    xs_coordinates[0] = (scale * U[:, 0]) @ (scale * xs)
    np.testing.assert_allclose(
        np.linalg.norm(scale * (U @ xs_coordinates - xs)) / np.linalg.norm(scale * xs),
        0,
        atol=1e-10,
    )
    energy_rate = np.sum((xs_coordinates[:, None] + z) * (mass @ dz), axis=0)
    gram_rate = np.linalg.norm(mass @ dz + work @ z - rhs[:, None], axis=0) / np.linalg.norm(rhs)
    del V, HV, WV, U

    gp = Path(tr["geometry"])
    with gp.open("rb") as stream:
        provenance[str(gp)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not all(t["provenance"][str(gp)] == provenance[str(gp)] for t in (tr, donor_tr)):
        raise ValueError("Changed field-line geometry.")
    geometry, field = load_tube_geometry(gp), igrf_snapshot()
    # Replay an untouched receiver column to check the source packing.
    native, packing = mean_boundary_sources(
        receiver,
        tr,
        np.column_stack((receiver["state"][:, 0], x, xm)),
        np.column_stack((receiver["rate"][:, 0], dx, dxm)),
        geometry,
        field,
        provenance,
    )
    mean = {"mean_" + k: a[..., 1 + len(times) :] for k, a in native.items()}
    native = {k: a[..., 1 : 1 + len(times)] for k, a in native.items()}
    power = np.stack(
        [
            boundary_power(
                dict(native, times=times),
                tr["options"],
                geometry,
                field,
                upper=side,
                order=12,
                longitudes=288,
                drive_scale=gamma,
            )
            for side in (False, True)
        ]
    )
    nc = receiver["amplitudes"].shape[0]
    np.savez_compressed(
        dst,
        times=times,
        state=x,
        rate=dx,
        amplitudes=x[:nc],
        amplitude_rates=dx[:nc],
        mean_state=xm,
        mean_rate=dxm,
        reduced_mass=mass,
        reduced_work=work,
        reduced_rhs=rhs,
        reduced_coordinates=z,
        reduced_rates=dz,
        boundary_power=power,
        energy_rate=energy_rate,
        **native,
        **mean,
    )
    with dst.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for fn in (main, mean_boundary_sources, boundary_power, interval_means):
        p = Path(fn.__code__.co_filename)
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    report = {
        k: tr[k]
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
    report.update(
        scope=__doc__,
        sha256=digest,
        dimension=len(rhs),
        receiver=tr["sha256"],
        donor=donor_tr["sha256"],
        method="cross-mass affine step",
        external_self_mass=self_energy,
        external_mass_increment=self_energy - old,
        original_gram_minus_assembled=float(grams[0][i, i] - old),
        reduced_step_residual=gram_rate.tolist(),
        native_packing_replay=packing,
        boundary_power=power.tolist(),
        energy_rate=energy_rate.tolist(),
        provenance=provenance,
        full_model_accepted=False,
    )
    with dst.with_suffix(".json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print("Saved crossed-mass step response and independent boundary sources:", dst, flush=True)


if __name__ == "__main__":
    main()
