"""Check the total driven upper electric field's two grazing limits.

This is a boundary-trace check on the unchanged P256 dipole pilot,
not acceptance of the interior separating surface. Keep the imposed
reference in ideality, and compare direct off-equator evaluations with
analytic one-sided limits. Do not evaluate tan(theta) at the equator,
clip B_r, or infer a normal electric field from the grazing load alone.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scripts.tools.check_grazing_current import grazing_toroidal_field
from scripts.tools.check_mage_impedance import reference_fields
from scripts.tools.check_mage_reconstruction import regional_state_orders
from scripts.tools.check_regional_traces import (
    equatorial_potential_traces,
    equatorial_quadratic_traces,
)

from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
from pynamit.simulation.electrodynamics.dipole_currents import DipoleCurrentBasis


def main():
    """Use SH derivatives of the drive and exact sheet traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-offsets", type=float, nargs=3, default=[1e-7, 3e-8, 1e-8])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.final_offsets) <= 0 or not np.all(np.diff(args.final_offsets) < 0):
        parser.error("Use three positive decreasing angular distances, in radians.")
    root = Path("docs/validation")
    history = root / "mage_panel_green_P256_history_2026-10-11.npz"
    geometry = root / "mage_corrected_sector6_2026-10-07.npz"
    pilot = root / "mage_observables_prepared_2026-10-07.json"
    endpoint = root / "mage_panel_green_P256_grazing_2026-10-11.json"
    output = args.output
    if output.exists() or output.with_suffix(".npz").exists():
        raise FileExistsError(output)
    with np.load(geometry) as saved:
        data = dict(saved)
    meta = json.loads(str(data["metadata_json"]))["source_metadata"]
    native = meta["native"]
    a, R, M = (native[k] for k in ("inner_radius_m", "outer_radius_m", "dipole_moment_T_m3"))
    with np.load(history) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
        states = saved["D192/base_state"]
        extra = saved["D192/extra_state"]
    assert metadata["completed"]
    batch = states.shape[1:]
    states, extra = (v.reshape(len(v), -1) for v in (states, extra))
    U, V, J = data["Pu"].shape[1], data["Pv"].shape[1], len(data["current_indices"])
    currents = DipoleCurrentBasis(32, 6, inner_radius=a, outer_radius=R, dipole_moment=M)
    labels = regional_state_orders(
        currents, 128, 64, SHBasis(192, 6), currents.orders, equatorial=True, signed=True
    )
    nv = SHBasis(192, 6).coefficient_count + 2 * len(currents.orders)
    vids = data["selected"][-V:] - (len(labels) - nv)
    _, gradient, _ = equatorial_potential_traces(
        SHBasis(193, 6), 192, outer_radius=R, energy_degree=193, columns=vids
    )
    _, cusp_gradient = equatorial_quadratic_traces(SHBasis(193, 6), 192, 6)
    k, nj = currents.coefficient_count, len(currents.orders)
    coefficients = np.zeros((k + 2 * nj, states.shape[1]))
    coefficients[data["current_indices"]] = states[U : U + J]
    input_basis = SHBasis(meta["input_degree"], meta["input_order"])
    voltage = data["input/voltage_coefficients"].copy()
    magnetic = data["input/tangential_magnetic_coefficients/linear"].copy()
    voltage[input_basis.m != 6] = 0
    magnetic[:, input_basis.m != 6] = 0
    reference = dict(basis=input_basis, voltage=voltage, magnetic={"linear": magnetic})
    intervals = np.array([s["input_interval_index"] for s in metadata["samples"]])
    density, boris = native["load_mass_density_kg_m3"], native["boris_speed_m_s"]
    strength = abs(M) / R**3
    speed = 1 / np.sqrt(MU0 * density / strength**2 + 1 / boris**2)

    # At mu=0, d²Y/dmu² = (m²-l(l+1))*Y by the associated-Legendre
    # equation. The fitted voltage satisfies dPhi/dmu=0 there.
    equator = SphericalGrid(theta=[90, 90], phi=[0, 15])
    Y = np.asarray(input_basis.scalar_evaluation_array(equator))
    curvature = (Y * (input_basis.m**2 - input_basis.n * (input_basis.n + 1))) @ voltage
    Eref, Bref = map(np.asarray, reference_fields(reference, equator, R, "linear"))
    constraint_error = float(np.max(abs(Eref[1])))
    assert constraint_error <= 1e-12 * np.max(abs(Eref[2]))
    Eref, Bref = (v[:, :, intervals, None] for v in (Eref, Bref))
    curv = curvature[:, intervals, None]
    # A grazing half-sheet has Bphi(0+/-)=+/-a/R*phase and
    # Btheta(0)=-a/R*dphase/dphi/(|m|+1). Paired closed sheets
    # vanish at R. Ordinary volume-current B is continuous there.
    phase = np.deg2rad(equator.phi)[:, None] * abs(currents.orders)
    angular = np.where(currents.orders < 0, np.sin(phase), np.cos(phase))
    derivative = abs(currents.orders) * np.where(
        currents.orders < 0, np.cos(phase), -np.sin(phase)
    )
    grazing_theta = -a / R * derivative / (abs(currents.orders) + 1)
    grazing_phi = a / R * angular
    limits = []
    orders = [64, 128, 256]
    for order in orders:
        B = np.asarray(
            currents.toroidal_field_operator(equator, R, quadrature_order=order)(coefficients[:k])
        )
        B[1:] -= gradient(equator) @ states[-V:] + cusp_gradient(equator) @ extra
        B[1] += grazing_theta @ coefficients[k + nj :]
        half_sheet = (grazing_phi @ coefficients[k + nj :]).reshape((2,) + batch)
        B = B.reshape((3, 2) + batch)
        fields = []
        for side in (1, -1):
            bphi = B[2] + side * half_sheet
            # Total affine law: E=Z(g-g_ref)+E_ref. The ideal
            # reference contributes -Phi_mumu/(2R), not zero.
            fields.append(
                np.stack(
                    (
                        -speed * side * (bphi - Bref[2]) - curv / (2 * R),
                        np.zeros_like(bphi),
                        -speed * (B[1] - Bref[1]) + Eref[2],
                    )
                )
            )
        limits.append(np.stack(fields, axis=1))
    limits = np.stack(limits)

    # Distance-to-limit and field-quadrature errors are separate.
    # Retain all earlier approach points, then three finer distances;
    # no equation residual is evaluated with the tiny derivative step.
    original = json.loads(endpoint.read_text())
    assert original["completed"] and original["samples"] == metadata["samples"]
    initial = np.pi / 2 - np.deg2rad(np.asarray(original["theta_deg"])[1, :14:2])
    offsets = np.r_[initial, args.final_offsets]
    angles = np.pi / 2 - np.array([1, -1])[:, None] * offsets
    grid = SphericalGrid(
        theta=np.repeat(np.rad2deg(angles).ravel(), 2), phi=np.tile([0, 15], angles.size)
    )
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    mu, sine = np.cos(theta), np.sin(theta)
    B0 = M / R**3 * np.stack((2 * mu, sine, np.zeros_like(mu)))
    Z = alfven_impedance_operator(
        B0, density, np.broadcast_to([[1.0], [0.0], [0.0]], B0.shape), boris_speed=boris
    )
    electric_reference, magnetic_reference = map(
        np.asarray, reference_fields(reference, grid, R, "linear")
    )
    gref = (
        np.stack(
            (np.zeros_like(magnetic_reference[0]), magnetic_reference[2], -magnetic_reference[1])
        )
        / MU0
    )
    drive = electric_reference - Z(gref)
    sampled = []
    pieces = []
    for order in orders:
        B = np.asarray(
            currents.toroidal_field_operator(grid, R, quadrature_order=order)(coefficients[:k])
        )
        B += (
            grazing_toroidal_field(currents.orders, theta, phi, np.full(grid.size, R / a), R / a)
            @ coefficients[k + nj :]
        )
        B[1:] -= gradient(grid) @ states[-V:] + cusp_gradient(grid) @ extra
        g = np.stack((np.zeros_like(B[0]), B[2], -B[1])) / MU0
        loaded = np.asarray(Z(g)).reshape((3, grid.size) + batch)
        incoming = np.broadcast_to(drive[:, :, intervals, None], loaded.shape).copy()
        for value in (loaded, incoming):
            value[0] = -sine[:, None, None] * value[1] / (2 * mu[:, None, None])
        pieces.append(np.stack((loaded, incoming)).reshape((2, 3, 2, len(offsets), 2) + batch))
        sampled.append((loaded + incoming).reshape((3, 2, len(offsets), 2) + batch))
    sampled, pieces = np.stack(sampled), np.stack(pieces)
    np.testing.assert_allclose(
        sampled[-1, :, :, : len(initial)],
        np.asarray(original["electric_endpoints"]["required_V_m"]).reshape(
            3, 3, len(initial), 2, *batch
        )[:, :2],
        rtol=3e-11,
        atol=1e-17,
    )

    def totals(values):
        return np.concatenate((values, values[..., 1:] - values[..., :1]), axis=-1)

    sampled, pieces, limits = map(totals, (sampled, pieces, limits))
    source_error = abs(np.diff(pieces, axis=0)).max(axis=0).sum(axis=0)
    limit_error = abs(np.diff(limits, axis=0)).max(axis=0)
    approach = abs(np.diff(pieces[-1, :, :, :, -3:], axis=3)).max(axis=3).sum(axis=0)
    residual = sampled[-1, :, :, -1] - limits[-1]
    uncertainty = source_error[:, :, -1] + limit_error + approach
    with np.load(pilot.with_suffix(".npz")) as saved:
        recorded = json.loads(pilot.read_text())
        row = [v for v in recorded["checks"] if v["half_width_degrees"] == 2][-1]
        scale = saved["2.0/phase_scale"][2:4, :2][:, :, [row["phases"].index(m) for m in (6, -6)]]
    scale *= (a / R) ** 1.5
    scale[0] /= 2 * np.sqrt(1 - a / R)
    bound = scale[:, :, :, None, :]
    measured = (abs(residual[[0, 2]]) + uncertainty[[0, 2]]) / bound
    precise = uncertainty[[0, 2]] / bound
    passed = (measured <= 0.001) & (precise <= 0.0001)
    report = dict(
        completed=True,
        full_model_accepted=False,
        scope=__doc__,
        samples=metadata["samples"],
        states=["reference", "response", "difference_of_totals"],
        components=["r", "theta", "phi"],
        sides=["north", "south"],
        phases=[6, -6],
        offsets_radians=offsets.tolist(),
        source_orders=orders,
        analytic_limit_axes=["component", "side", "phase", "sample", "state"],
        analytic_limit_V_m=limits[-1].tolist(),
        residual_V_m=residual.tolist(),
        uncertainty_V_m=uncertainty.tolist(),
        frozen_scale_V_m=scale.tolist(),
        input_equatorial_theta_field_V_m=constraint_error,
        maximum_limit_error_by_offset_V_m=abs(sampled[-1] - limits[-1, :, :, None])
        .max(axis=(1, 3, 4))
        .tolist(),
        maximum_residual_plus_uncertainty_fraction=float(measured.max()),
        maximum_uncertainty_fraction=float(precise.max()),
        passed_count=int(passed.sum()),
        measurement_count=passed.size,
        all_listed_checks_pass=bool(passed.all()),
        tangential_limit_jump_V_m=(limits[-1, 2, 1] - limits[-1, 2, 0]).tolist(),
        qualifications=[
            "Finite one-sided upper traces, including the total affine drive; not an interior ribbon/interface pass.",
            "E_r need not have the same north/south limit: it is normal to the separating surface at the grazing circle.",
            "The analytic E_phi limits coincide; quadrature and approach uncertainties are measured independently.",
        ],
        sources=[
            dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (
                history,
                geometry,
                pilot,
                pilot.with_suffix(".npz"),
                endpoint,
                Path(__file__),
                Path("scripts/tools/check_regional_traces.py"),
                Path("scripts/tools/check_grazing_current.py"),
                Path("scripts/tools/check_mage_impedance.py"),
                Path("src/pynamit/simulation/electrodynamics/alfven.py"),
                Path("src/pynamit/simulation/electrodynamics/dipole_currents.py"),
            )
        ],
    )
    np.savez_compressed(
        output.with_suffix(".npz"),
        sampled_electric=sampled,
        contributions=pieces,
        limits=limits,
        source_uncertainty=source_error,
        limit_quadrature_uncertainty=limit_error,
        approach_uncertainty=approach,
        metadata_json=json.dumps(report),
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        {
            k: report[k]
            for k in (
                "all_listed_checks_pass",
                "passed_count",
                "measurement_count",
                "maximum_residual_plus_uncertainty_fraction",
                "maximum_uncertainty_fraction",
            )
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
