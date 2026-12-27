"""Check a saved transient against separate volume and sheet laws.

Run through guarded with a fresh scratch folder. The uniform
incident ramp, cap voltage and eastward wind excite both magnetic
components and both sets of field lines. Units are SI.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0
from numpy.linalg import norm

from pynamit import InputPreparation, Simulation, SimulationResults
from pynamit.results.input_fields import evaluate_projected_input
from pynamit.simulation.electrodynamics import gap_reconstruction as fields

RI, RM = 6500e3, 9567.15e3


def dipole(folder, degree, load_degree, *, tilted=False):
    """Save and reopen a mixed dipole drive at t = 0.5 s."""
    inputs = InputPreparation(Nmax=degree, Mmax=1, Ncs=12, RI=RI, RM=RM, main_field_B0=3e-5)
    grid = inputs.model_grid
    one = np.ones(grid.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
    inputs.set_neutral_wind(0 * one, 50 * np.sin(np.deg2rad(grid.theta)), grid=grid)
    basis = inputs.geometry.poloidal_basis
    e = np.zeros((3, len(basis.n)))
    g = np.zeros_like(e)
    e[1:, (basis.n == 1) & (basis.m == 0)] = 1e-8
    transverse = np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]
    if tilted:
        e[1:, transverse] = 3e-9
    g[1:, transverse] = 1000
    inputs.set_coefficients(
        "gap_boundary", {"external_Br": e, "incoming_potential": g}, time=[0, 1, 8]
    )
    simulation = Simulation.from_inputs(inputs)
    simulation.evolve_inductive_gap(
        [0, 0.5, 1, 8],
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=3,
        load_degree=load_degree,
        radial_nodes_per_piece=8,
    )
    destination = folder / f"dipole_{degree}_{load_degree}_{tilted}"
    simulation.save(destination, artifact_storage="netcdf")
    # Preserve the harmonic control for the archived comparisons.
    run = SimulationResults.from_directory(destination).reconstruct_gap(potential_degree=None)
    # Under-resolved fits can agree at input points and change
    # between them. Check the actual constitutive data and drive.
    grid = run.system["currents"]["grid"]
    u = evaluate_projected_input(
        run.inputs, "u", 0.0, grid=grid, interpolation=True, include_derived=False
    )
    np.testing.assert_allclose(u["u_theta"], 0.0, atol=1e-9)
    np.testing.assert_allclose(u["u_phi"], 50 * np.sin(np.deg2rad(grid.theta)), atol=1e-9)
    np.testing.assert_allclose(run.system["etaP"], 5.0 / 89.0, rtol=1e-10)
    np.testing.assert_allclose(run.system["etaH"], 8.0 / 89.0, rtol=1e-10)
    return run.at(0.5)


def balances(snapshot):
    """Report harmonic and one-sided current and Faraday checks."""
    result = {}
    for key, surface, Br in (
        ("lower", snapshot.ionosphere, snapshot.inner_Br),
        ("upper", snapshot.upper, snapshot.outer_Br),
    ):
        rim = snapshot.separatrix(float(surface.radius))
        result[key] = dict(
            faraday_relative=norm(surface.faraday_residual) / norm(Br[:, 1]),
            current_A=norm(surface.current_residual),
            rim_relative=norm(rim.current_residual) / norm(rim.line_current),
            electric_projection_relative=norm(surface.potential_residual) / norm(surface.E[1:]),
        )
    result["power_W"] = {name: float(a) for name, a in snapshot.power.data_vars.items()}
    return result


def current_moments(snapshot, radius):
    """Integrate regular and singular current on one shell."""
    run = snapshot.run
    system = run.system
    field = system["field"]
    parts, sheets = fields.shell(system, field, run.RI, run.RM, radius)
    fac = snapshot.amplitudes[: len(system["items"]), 0]
    n = run.basis.n
    norms = system["magnetic"]["norms"]
    moments = np.zeros((3, len(n)))
    for region in (*parts, *sheets):
        if "jr" in region:
            flux = (fac @ region["jr"].reshape(len(fac), -1)) * region["solid_angle"].ravel()
        else:
            flux = (fac @ region["current"]) * region["line_weight"] / radius**2
        main = region["field"].reshape(3, -1)
        tangent = main[1:] / main[0] * flux
        for rows, Y, grad in fields.harmonics(run.basis, region["grid"]):
            moments[0] += Y.T @ flux[rows]
            moments[1] += np.einsum("ipk,ip->k", grad, tangent[:, rows])
            moments[2] -= np.einsum("ipk,ip->k", fields.rotate(grad), tangent[:, rows])
    moments /= norms
    moments[1:] /= n * (n + 1)
    return moments


def modal_ampere(snapshot, r=7e6, h=100.0):
    """Check both horizontal components in the resolved harmonics.

    Project the current directly, independent of the radial Green
    quadrature. Use gradient and minus rotated-gradient harmonics.
    The gradient component tests the continuity equation. The
    rotational component tests the radial poloidal field equation.
    """
    run = snapshot.run
    s = run.system
    n = run.basis.n
    ell = n * (n + 1)
    weight = ell * s["magnetic"]["norms"]
    _, grad, rot = current_moments(snapshot, r)
    P, L = [], []
    for rho in (r - h, r, r + h):
        scalar, slope = fields.poloidal_field(
            s, run.basis, run.RI, run.RM, rho, snapshot.amplitudes, snapshot.incident
        )
        P.append(scalar[:, 0])
        L.append(slope[:, 0])
    radial = (
        (r + h) ** 2 * current_moments(snapshot, r + h)[0]
        - (r - h) ** 2 * current_moments(snapshot, r - h)[0]
    ) / (2 * h)
    expected_grad = radial / (r * ell)
    expected_rot = (ell * P[1] / r - (L[2] - L[0]) / (2 * h)) / (MU0 * r)
    dP = ((r + h) * P[2] - (r - h) * P[0]) / (2 * h)

    def ratio(actual, expect):
        return norm(np.sqrt(weight) * (actual - expect)) / norm(np.sqrt(weight) * expect)

    return dict(
        radius_m=r,
        spacing_m=h,
        gradient_relative=ratio(expected_grad, grad),
        rotation_relative=ratio(expected_rot, rot),
        curl_A_relative=ratio(dP, L[1]),
    )


def probe(snapshot, theta=30.0, phi=35.0, nodes=8):
    """Compare local curls with separately reconstructed fields."""
    r = 7e6
    grid = SphericalGrid(theta=[theta], phi=[phi])
    z = snapshot.check_volume(r, grid, node_count=nodes)
    return dict(
        theta_deg=theta,
        phi_deg=phi,
        radius_m=r,
        nodes=nodes,
        Faraday_relative=norm(z.faraday_residual) / norm(z.dB_dt),
        Ampere_relative=norm(z.ampere_residual) / norm(z.j),
        curl_A_relative=norm(z.curl_A_residual) / norm(z.B),
        div_B_scaled=r * norm(z.div_B) / norm(z.B),
        div_j_scaled=r * norm(z.div_j) / norm(z.j),
        parallel_E_relative=norm(z.parallel_E) / norm(z.E),
        B_T=norm(z.B),
        E_V_m=norm(z.E),
        j_A_m2=norm(z.j),
    )


def report(folder):
    """Separate voltage refinement from magnetic resolution."""
    cases = []
    for tilted in (False, True):
        for n, d in ((4, 8), (4, 16), (8, 16), (16, 16)):
            print("tilted, magnetic and voltage degrees", tilted, n, d, flush=True)
            f = dipole(folder, n, d, tilted=tilted)
            case = dict(tilted=tilted, degree=n, load_degree=d, cap_degree=3, **balances(f))
            if d == 16:
                labels = ([12.0, 22.0, 55.0, -48.0, 72.0], [10.0, 60.0, 27.0, 35.0, 190.0])
                lines = f.line_balance(*labels, node_count=12)
                if n == 16:
                    case["loop_36_nodes_V"] = f.line_balance(
                        *labels, node_count=36
                    ).loop_residual.values.tolist()
                case["loop_V"] = lines.loop_residual.values.tolist()
                case["inductive_V"] = lines.inductive_voltage.values.tolist()
                if tilted:
                    case["shell"] = modal_ampere(f)
                    grid = SphericalGrid(theta=[30.0, 75.0, 120.0], phi=[35.0, 45.0, 55.0])
                    z = f.check_volume(7e6, grid, electric=False)
                    case["current_A_m2"] = z.j.values.T.tolist()
                    case["ampere_error_A_m2"] = z.ampere_residual.values.T.tolist()
                if not tilted or n == 16:
                    case["volume"] = probe(f)
            cases.append(case)
    return cases


def igrf_probe():
    """Exercise tilted geometry with the same native 2020 wind run."""
    from experiments.gap_native.igrf_trajectory import wind_simulation

    sim = wind_simulation()
    print("Rebuilding the IGRF trajectory", flush=True)
    f = sim.results.reconstruct_gap(potential_degree=None).at(0.5)
    result = balances(f)
    r = f.run.RI + 300e3
    print("Checking one IGRF cap point", flush=True)
    grid = SphericalGrid(theta=[26.0], phi=[65.0])
    z = f.volume(r, grid, node_count=3, step_m=1500.0)
    result["volume"] = dict(
        radius_m=r,
        theta_deg=26.0,
        phi_deg=65.0,
        nodes=3,
        step_m=1500.0,
        B_T=norm(z.B),
        E_V_m=norm(z.E),
        j_A_m2=norm(z.j),
        parallel_E_relative=norm(z.parallel_E) / norm(z.E),
    )
    return result


def dipole_tail(snapshot, count):
    """Resolve the angular truncation error directly from j_theta.

    Use the order-one Green function exp(-|s-s'|)/2 on the cylinder
    s = log tan(theta/2). The axisymmetric current is curl-free on
    the sphere. Integrate the sheet as a separate measure.
    """
    from kompe import SHBasis

    from pynamit.geomagnetism.field_lines import separatrix_magnetic_latitude
    from pynamit.simulation.electrodynamics.gap_currents import fac_label_matrix

    theta, phi, radius, N = 120.0, 55.0, 7e6, 96
    run = snapshot.run
    field = run.system["field"]
    items = run.system["items"]
    fac = snapshot.amplitudes[: len(items), 0]
    t = np.deg2rad(theta)
    edge = np.arcsin(np.sqrt(radius / run.RM))
    nodes, w = np.polynomial.legendre.leggauss(count)
    # Split at target and at the two sheets. Quadratic map
    # from the rim handles the inverse square root.
    angles = []
    weights = []
    for a, b in ((edge, 0), (edge, np.pi / 2), (np.pi - edge, np.pi / 2), (np.pi - edge, np.pi)):
        intervals = [(a, t), (t, b)] if min(a, b) < t < max(a, b) else [(a, b)]
        for u, v in intervals:
            z = (1 + nodes) / 2
            angles.append(u + (v - u) * z**2)
            weights.append(w * z * abs(v - u))
    ang = np.concatenate(angles)
    theta_grid, lon = np.broadcast_arrays(np.rad2deg(ang[:, None]), np.arange(4) * 90.0)
    grid = SphericalGrid(theta=theta_grid.ravel(), phi=lon.ravel())
    lat, longitude = fields.footprint_labels(field, grid, radius, run.RI)
    alpha = (
        fac_label_matrix(
            items, lat, longitude, separatrix_magnetic_latitude(field, run.RI, run.RM)
        )
        @ fac
    )
    B = np.asarray(field.evaluate(grid, radius))
    h = alpha * B[1] * np.repeat(np.concatenate(weights), 4) * np.pi / 2
    target = SphericalGrid(theta=[theta], phi=[phi])
    b = SHBasis(N, 1)
    weights = 4 * np.pi / (2 * b.n + 1) * b.n * (b.n + 1)
    at = -fields.rotate(np.asarray(b.surface_gradient_array(target, persist=False)))[:, 0]

    def estimate(grid, F):
        """Subtract the full rotational field from each partial sum."""
        angle = np.deg2rad(grid.theta)
        delta = np.log(np.tan(t / 2) / np.tan(angle / 2))
        dphi = np.deg2rad(phi - grid.phi)
        kernel = (
            np.stack([np.cos(dphi), np.sign(delta) * np.sin(dphi)])
            * np.exp(-abs(delta))
            / (2 * np.pi * np.sin(t))
        )
        exact = kernel @ F
        coeff = np.zeros_like(weights)
        for r, _, g in fields.harmonics(b, grid):
            coeff += g[1].T @ (F[r] * np.sin(angle[r]))
        modal = np.zeros((2, N + 1))
        for i in range(2):
            modal[i] = np.bincount(b.n, at[i] * coeff / weights, minlength=N + 1)
        return np.cumsum(modal, axis=1) - exact[:, None]

    regular = estimate(grid, h)
    _, sheets = fields.shell(run.system, field, run.RI, run.RM, radius)
    rim = 0
    for s in sheets:
        B = s["field"].reshape(3, -1)
        flux = (fac @ s["current"]) * s["line_weight"] / radius**2
        rim += estimate(s["grid"], flux * B[1] / B[0] / np.sin(edge))
    degrees = np.array([4, 8, 16, 24, 32, 48, 64, 80, 96])
    sample = snapshot.check_volume(radius, target, electric=False, spacing_m=500.0, step_m=125.0)
    n = int(max(run.basis.n))
    error = sample.ampere_residual.values[:, 0] * 1e12
    prediction = (regular + rim) * 1e12
    return dict(
        differentiated_pA_m2=error.tolist(),
        current_pA_m2=(1e12 * sample.j.values[:, 0]).tolist(),
        sheet_pA_m2=(1e12 * rim[:, n]).tolist(),
        regular_pA_m2=(1e12 * regular[:, n]).tolist(),
        unexplained_pA_m2=norm(error[1:] - prediction[:, n]),
        degree=degrees.tolist(),
        tail_pA_m2=norm(prediction[:, degrees], axis=0).tolist(),
    )


def regional_dipole(folder):
    """Change voltage recovery at fixed tilted-ramp forcing."""
    values = {}
    labels = ([12.0, 22.0, 55.0, -48.0, 72.0], [10.0, 60.0, 27.0, 35.0, 190.0])
    for n in (4, 8, 16):
        old = dipole(folder, n, 16, tilted=True)
        saved = SimulationResults.from_directory(folder / f"dipole_{n}_16_True")
        f = saved.reconstruct_gap(potential_degree=28).at(0.5)
        for a, b in ((old.ionosphere, f.ionosphere), (old.upper, f.upper)):
            np.testing.assert_allclose(a.E, b.E)
            np.testing.assert_allclose(a.B, b.B)
        record = {}
        for label, snapshot in (("harmonic", old), ("regional", f)):
            check = snapshot.line_balance(*labels, node_count=12)
            record[label + "_V"] = check.loop_residual.values.tolist()
        record["ampere"] = dipole_tail(f, 80)
        if n == 16:
            fine = dipole_tail(f, 128)
            np.testing.assert_allclose(
                record["ampere"]["tail_pA_m2"], fine["tail_pA_m2"], atol=2e-6
            )
            if fine["unexplained_pA_m2"] > 0.001:
                raise ArithmeticError("The current tail does not explain the magnetic curl.")
        values[n] = record
    return values


def regional_igrf():
    """Test richer lower currents on the degree-two wind transient."""
    from experiments.gap_native.igrf_trajectory import wind_inputs
    from pynamit.results.gap_fields import GapFields

    sim = Simulation.from_inputs(wind_inputs())
    sim.evolve_inductive_gap(
        [0, 0.5, 2],
        upper_closure="common",
        alfven_speed=1e6,
        cap_degree=3,
        closed_count=3,
        max_order=1,
        radial_nodes_per_piece=8,
        load_degree=8,
        stream_degree=12,
        stream_order=6,
    )
    print("Recovering regional voltages", flush=True)
    run = sim.results.reconstruct_gap(potential_degree=28)
    z = run.at(0.5)
    # In this example wind and conductance are constant and both
    # external drives vanish. Set all rates to zero in the steady test.
    s = run.system
    y = np.linalg.solve(s["D"], s["forcing"][:, 0])
    x = s["Q"] @ np.column_stack((y, 0 * y))
    zero = np.zeros(len(run.basis.n))
    steady = GapFields(run, 0.0, x, np.zeros_like(z.incident), zero, np.zeros(len(s["offset"])))
    record = {}
    for name, snapshot in (("transient", z), ("steady", steady)):
        record[name] = {}
        for label, a in (("lower", snapshot.ionosphere), ("upper", snapshot.upper)):
            scale = np.sqrt(a.area.values)
            record[name][label] = norm(a.potential_residual.values * scale) / norm(
                a.E.values[1:] * scale
            )
    labels = ([15.0, 21.0, 55.0, -50.0], [36.0, 120.0, 27.0, 45.0])
    record["loop_V"] = z.line_balance(*labels, node_count=4).loop_residual.values.tolist()
    return record


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["igrf"]:
        name, data = "igrf_field_balance", igrf_probe()
    elif sys.argv[2:] == ["dipole"]:
        name, data = "regional_dipole", regional_dipole(folder)
    elif sys.argv[2:] == ["regional"]:
        name, data = "regional_igrf", regional_igrf()
    elif len(sys.argv) == 2:
        name, data = "field_balance", report(folder)
    else:
        raise SystemExit("Supply a folder and optionally dipole, igrf or regional.")
    output = json.dumps(data, indent=2, allow_nan=False)
    (folder / f"{name}.json").write_text(output + "\n")
    print(output)
