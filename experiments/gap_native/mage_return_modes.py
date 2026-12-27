"""Attach a bundle of ideal shear paths to the dipole band ports.

The two crossings have the same northern seed labels (p, phi).
Map modal work voltages to -dV/dp on the sampled paths and use
the transpose to transfer current back to the gap. This imposes
the voltage constraint *before* eliminating reflected waves.
Simply averaging local scattering matrices can discard power.

This is a frozen, axisymmetric mapping test. It uses traced MAGE
admittance and flight times on an interior strip, an ideal dipole
below 1.5 Earth radii and prescribed escaping cap waves. The same
seed labels are assigned to the two dipole ends. Actual southern
geographic coordinates and time-variable MAGE forcing are absent.
Only the untied band sees this response. The gap already stores
the field of the two legs and any tied exterior arcs.

The phasor convention is exp(+i omega t). Powers use peak phasors
without the time-average factor 1/2. All matrices use the CPU.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import eigvalsh, null_space

from experiments.gap_native.mage_return import profile, scattering, sections
from pynamit import InputPreparation
from pynamit.simulation.electrodynamics.gap_band import band_voltage_functions
from pynamit.simulation.electrodynamics.gap_connector import dipole_arc_length
from pynamit.simulation.inductive_gap import assemble_gap, gap_interface_state

PATHS = Path(__file__).resolve().parents[2] / "output/gap-mage-return-2026-12-26/paths.npz"
LATITUDE = np.arange(12.5, 58, 2.5)
SPEED = 1e6


def modal_return(K, gradient, weight, ends, scatter):
    """Map outgoing to incoming gap voltage coefficients.

    K is the actual gap stiffness in S. gradient has axes path,
    end (north, south), mode. weight integrates dp dphi. ends
    contains Y in S per label at each end. scatter acts on the
    two local waves normalized by sqrt(Y). For DC pass None.

    With local waves x launched and z returned, z = S x, the
    total voltage gives x+z = A v with A = sqrt(w Y) gradient.
    Current work gives i = A.T (x-z). On the gap side v = b+a
    and i = K (b-a). Solve for a given b. This allows a mismatch
    between K and the MAGE terminal admittances. The local
    admittance representation requires I+S invertible away from
    DC. At an exact standing-wave pole use a different frequency.
    """
    if not np.all((weight[:, None] > 0) & (ends > 0)):
        raise ValueError("Require positive tube weights and terminal admittances.")
    A = np.sqrt(weight[:, None] * ends)[:, :, None] * gradient
    if np.linalg.matrix_rank(A.reshape(-1, len(K))) != len(K):
        raise ValueError("Resolve every voltage mode across the path bundle.")
    if scatter is None:
        # DC equality of the two voltages on every ideal path.
        # Current work vanishes for all common test voltages.
        U = null_space(gradient[:, 0] - gradient[:, 1])
        return 2 * U @ np.linalg.solve(U.T @ K @ U, U.T @ K) - np.eye(len(K))

    launched = np.linalg.solve(np.eye(2) + scatter, A)
    current = 2 * launched - A
    Y = A.reshape(-1, len(K)).T @ current.reshape(-1, len(K))
    return 2 * np.linalg.solve(K + Y, K) - np.eye(len(K))


def naive_gain(gradient, weight, ends, scatter):
    """Worst power lost by direct projection in the path norm.

    Compare in the native metric of the sampled bundle. No
    gap impedance mismatch enters this projection control.
    """
    A = np.sqrt(weight[:, None] * ends)[:, :, None] * gradient
    B = A.reshape(-1, A.shape[-1])
    K = B.T @ B
    R = np.linalg.solve(K, B.T @ (scatter @ A).reshape(B.shape))
    return eigvalsh(R.conj().T @ K @ R, K)[0]


def dipole(re_m, degree=6):
    """Zonal wind response on a fixed strip of returning lines."""
    rc = 1.5 * re_m
    lower, upper = np.radians([LATITUDE[0] - 1.25, LATITUDE[-1] + 1.25])
    inputs = InputPreparation(
        Nmax=8, Mmax=0, Ncs=9, RI=re_m + 110e3, RM=rc / np.cos(upper) ** 2, main_field_B0=3e-5
    )
    g = inputs.model_grid
    one = np.ones(g.size)
    inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=g)
    theta = np.radians(g.theta)
    inputs.set_neutral_wind(0 * one, 100 * np.cos(theta) * np.sin(theta), grid=g)
    return assemble_gap(
        inputs,
        [0, 1],
        coupling_radius=rc,
        coupling_interval=dipole_arc_length(rc, np.sin(lower)) / SPEED,
        arc_speed=SPEED,
        alfven_speed=SPEED,
        cap_degree=3,
        closed_count=4,
        load_degree=degree,
        max_order=0,
        load_order=0,
        current_basis="flux",
    )


def band_gradients(system, latitude):
    """Evaluate -dV/dp at both ends, p the north latitude in rad."""
    port = system["interface"]
    side = np.repeat([1, -1], len(latitude))
    tau = np.tile(np.sin(latitude), 2)
    _, gradient, labels = band_voltage_functions(
        tau,
        side,
        np.zeros_like(tau),
        port["tau_o"],
        0,
        system["attrs"]["load_degree"],
        tau_tie=port["tau_tie"],
    )
    # South = -side * d/dp in both reflected dipole charts.
    assert labels == port["labels"][: len(labels)]
    return (side[:, None] * gradient[0].T).reshape(2, len(latitude), -1).transpose(1, 0, 2)


def driven_gap(system, omega, R):
    """Solve the coupled harmonic system with all returns included.

    The implicit outgoing load already enters D. For band current
    i = J y and incoming wave a, the added open-circuit voltage
    is 2a. Thus b = a + K^{-1} J y, a = R b. The cap inputs vanish.
    """
    port = system["interface"]
    band = slice(0, len(R))
    K = port["K"][band, band]
    J = port["J"][band] @ system["Q"][: len(system["items"])]
    Z = system["D"] + 1j * omega * system["H"]
    f = system["forcing"][:, 0]
    M = np.block([[Z, 2 * J.T], [-R @ np.linalg.solve(K, J), np.eye(len(K)) - R]])
    z = np.linalg.solve(M, np.r_[f, np.zeros(len(K))])
    y, a = z[: len(Z)], z[len(Z) :]
    waves = gap_interface_state(system, y)
    drop = waves["coefficients"]
    b = a + drop[band]
    np.testing.assert_allclose(a, R @ b, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(K @ (b - a), J @ y, rtol=1e-9, atol=1e-9)
    sent = np.vdot(b, K @ b).real
    received = np.vdot(a, K @ a).real
    band_work = np.vdot(b + a, J @ y).real
    np.testing.assert_allclose(sent - received, band_work, atol=1e-10 * sent)

    # Physical ionospheric integrals, retaining Hall deflection.
    sheet = system["Q"] @ y
    bottom = system["currents"]
    current = bottom["current"].transpose(0, 2, 1) @ sheet
    electric = np.einsum("ijp,jp->ip", system["resistance"], current)
    joule = np.vdot(current, electric * bottom["area"]).real
    wind = np.vdot(sheet, system["wind"][:, 0]).real
    cap = slice(len(K), None)
    escape = np.vdot(drop[cap], port["K"][cap, cap] @ drop[cap]).real
    # Negative Im(omega) probes a past wind proportional to
    # exp(t / window) for t <= 0. The resulting stored energy
    # grows exponentially at twice the amplitude growth rate.
    storage_rate = -np.imag(omega) * np.vdot(y, system["H"] @ y).real
    defect = abs(wind - storage_rate - joule - escape - band_work) / wind
    assert wind > 0 and joule > 0 and defect < 1e-9
    assert received <= sent * (1 + 1e-8)
    if R.any() and not np.imag(omega):
        assert abs(sent - received) < 1e-8 * sent
    return dict(
        joule=joule,
        wind=wind,
        escape=escape,
        sent=sent,
        received=received,
        storage_rate=storage_rate,
        defect=defect,
        current=J @ y,
        amplitudes=y,
        incoming=a,
    )


def _strip_indices(paths, step):
    """Require the same closed bins in each snapshot."""
    lat = paths["lat_deg"]
    i = np.flatnonzero((paths["run"] == "dong") & (paths["step"] == step) & np.isin(lat, LATITUDE))
    expected = {(p, phi) for p in LATITUDE for phi in np.arange(15, 360, 30)}
    if len(i) != len(expected) or set(zip(lat[i], paths["lon_deg"][i], strict=True)) != expected:
        raise ValueError("Require one ray at each sample of the fixed strip.")
    if np.any(paths["open_flags"][i]):
        raise ValueError("Some sampled paths border open flux in the MHD-RCM map.")
    return i


def bundle(paths, step, system, *, speed="boris"):
    """Dipole work coordinates for the sampled Dong returning strip.

    Check both traced closure and the independent MHD-RCM labels.
    Integrate over 12 longitude sectors and 19 equal latitude bins.
    Default to the speed cap in the run log.
    """
    i = _strip_indices(paths, step)
    tau, Y = profile(paths, i, speed=speed)
    gradient = band_gradients(system, np.radians(paths["lat_deg"][i]))
    weight = np.full(len(i), np.radians(2.5) * np.radians(30))
    m = gradient.shape[2]
    K = system["interface"]["K"][:m, :m]
    return tau, Y, gradient, weight, K


def refine(paths, step):
    """Vary band degree and integrate smooth voltages within each cell.

    Hold the measured line fixed throughout each 2.5 degree cell.
    This isolates the effect of integrating products of voltage
    gradients. Refining the magnetic tracing grid is a separate test.
    """
    p = np.radians(paths["lat_deg"][_strip_indices(paths, step)])
    for degree in (6, 8, 10, 12):
        system = dipole(paths["re_m"][0], degree)
        tau, Y, _, weight, K = bundle(paths, step, system)
        dt, y = sections(tau, Y, count=None)
        ends = Y[:, [0, -1]]
        for window in (np.inf, 180):
            for period in (600, 120, 60):
                omega = 2 * np.pi / period - 1j / window
                S = scattering(dt, y, ends, omega)
                row = dict(step=step, degree=degree, window_s=window, period_s=period)
                for n in (1, 2, 3, 5):
                    t, w = np.polynomial.legendre.leggauss(n)
                    latitude = p[:, None] + t * np.radians(1.25)
                    gradient = band_gradients(system, latitude.ravel())
                    R = modal_return(
                        K,
                        gradient,
                        (weight[:, None] * w / 2).ravel(),
                        np.repeat(ends, n, axis=0),
                        np.repeat(S, n, axis=0),
                    )
                    row[f"joule_{n}pt_MW"] = driven_gap(system, omega, R)["joule"] / 1e6
                yield row


def compare(paths, step, system, periods=(600, 300, 180, 120, 60), *, windows=(np.inf, 180)):
    """Yield the harmonic work and current errors in this geometry.

    A finite window means the past drive grows as exp(t/window)
    for negative t. This Laplace probe changes the driving history.
    It adds no attenuation to the line equations.
    """
    tau, Y, gradient, weight, K = bundle(paths, step, system)
    ends = Y[:, [0, -1]]
    delays, admittance = sections(tau, Y, count=None)
    dc = scattering(delays, admittance, ends, 0)
    ideal = modal_return(K, gradient, weight, ends, None)
    dc_gain = eigvalsh(ideal.T @ K @ ideal, K)
    np.testing.assert_allclose(dc_gain, 1, atol=1e-11, rtol=0)
    print(
        "Step, flight range (s), naive DC minimum power gain",
        step,
        tau[:, -1].min(),
        tau[:, -1].max(),
        naive_gain(gradient, weight, ends, dc),
    )

    C = np.sum(delays * admittance, axis=1, keepdims=True)
    L = np.sum(delays / admittance, axis=1, keepdims=True)
    lines = {"fine": (delays, admittance), "one": (np.sqrt(C * L), np.sqrt(C / L))}
    for n in (2, 4, 8, 16, 32, 64):
        lines[str(n)] = sections(tau, Y, count=n)

    def norm(j):
        # Dual power norm on the complex band current moments.
        return np.sqrt(np.vdot(j, np.linalg.solve(K, j)).real)

    for window in windows:
        for period in periods:
            omega = 2 * np.pi / period - 1j / window
            cases = {key: scattering(dt, y, ends, omega) for key, (dt, y) in lines.items()}
            cases["delay"] = dc * np.exp(-1j * omega * tau[:, -1, None, None])
            cases["escape"] = None
            for key, S in cases.items():
                if S is None:
                    R = np.zeros_like(K)
                    gain_error = 0
                    pole_distance = np.nan
                else:
                    R = modal_return(K, gradient, weight, ends, S)
                    gain = eigvalsh(R.conj().T @ K @ R, K)
                    gain_error = (
                        np.max(abs(gain - 1)) if np.isinf(window) else max(0, gain[-1] - 1)
                    )
                    assert gain_error < 1e-8
                    pole_distance = np.linalg.svd(np.eye(2) + S, compute_uv=False).min()
                result = driven_gap(system, omega, R)
                if key == "fine":
                    reference = result
                current = reference["current"]
                yield dict(
                    step=step,
                    period_s=period,
                    window_s=window,
                    sections=key,
                    joule_MW=result["joule"] / 1e6,
                    relative_joule=result["joule"] / reference["joule"] - 1,
                    relative_current=norm(result["current"] - current) / norm(current),
                    work_error=result["defect"],
                    gain_error=gain_error,
                    pole_distance=pole_distance,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help=refine.__doc__)
    options = parser.parse_args()
    with np.load(PATHS) as data:
        if not options.refine:
            gap = dipole(data["re_m"][0])
        times = (600, 300, 180, 120, 60.6, 60, 59.4)
        for snapshot in (1099, 1320, 1458):
            rows = (
                refine(data, snapshot) if options.refine else compare(data, snapshot, gap, times)
            )
            for i, row in enumerate(rows):
                if i == 0:
                    print(*row.keys())
                print(*(a if isinstance(a, str) else f"{a:.8g}" for a in row.values()))
