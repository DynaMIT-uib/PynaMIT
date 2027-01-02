"""Test volume currents below the common upper sheet.

No field equation, trace or travel time uses points above R_M.
The first calculation follows a northern dipole leg with E.B0 = 0.
The second solves the two travelling winds with finite conductivity
in the spherical shell. The minimizing upper sheet terminates
the tangential magnetic field on the gap side. The lower law
includes Pedersen and Hall terms. This is a benchmark.
"""

import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.integrate import simpson, solve_ivp
from scipy.linalg import expm, solve

from experiments.gap.upper_load_dipole import legendre_norm
from experiments.gap_native.igrf_pairing import RI, RM
from experiments.gap_native.magnetic_continuity import MOMENT
from experiments.gap_native.surface_storage import IMPEDANCE
from pynamit.simulation.electrodynamics import gap_inductance as G

SPEED = IMPEDANCE / MU0
LOG_DEPTH = np.log(RM / RI)
WIND_SPEED = 100.0
ARCHIVE = Path(__file__).with_name("results") / "interior_response_2026-12-15.json"


def axial(z, rate, thickness, strength, drag, *, closed=False):
    """Propagate the local load or closed apex to the northern foot.

    z² = |1 - R_M q| and x = cos(theta). The input data at z=0
    keep the two limiting problems distinct. State rows are
    u = V q/a and F = r sin(theta) b_phi/mu0 in amperes.
    The columns use the through and net wind symmetries.
    """
    if not 0 <= z < 1 or not 0 < thickness < RM - RI or min(strength, drag) < 0:
        raise ValueError("Use a passive layer between the spheres and 0 <= z < 1.")
    q = (1 + z * z if closed else 1 - z * z) / RM
    if q * RI >= 1:
        raise ValueError("The apex must lie above the ionosphere.")
    m = np.sqrt(1 - RI * q)
    if closed:
        start = 0
        initial = np.array([[0j, 1], [1, 0]])
    else:
        start = z
        initial = np.array([[1 / np.sqrt(1 + 3 * z * z)] * 2, [1, 1]], complex)
    end = np.sqrt(max(0, 1 - (RM - thickness) * q))
    scale = 1 / (q * SPEED)

    def rhs(x, state):
        u, F = state.reshape(2, 2)
        # Height above the base of the layer divided by its depth.
        fraction = (end**2 - x**2) / (q * thickness)
        chi = strength * fraction**2
        return scale * np.r_[rate * F, (rate + drag) * chi * (1 + 3 * x * x) * u]

    if end > start and strength:
        sol = solve_ivp(
            rhs, (start, end), initial.ravel(), method="DOP853", rtol=2e-13, atol=1e-16
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        u, F = sol.y[:, -1].reshape(2, 2)
    else:
        u, F = initial
        end = start
    u = u + (m - end) * scale * rate * F
    drive = WIND_SPEED * MOMENT / RI * np.array([m, 1])
    voltage = IMPEDANCE / q * u + 0.4 * m / (q * (1 + 3 * m * m)) * F
    return drive * F / voltage, voltage


def axial_pole(rate, thickness, strength, drag):
    """Return lim z j_r at the cap foot in A/m² by differentiation."""
    _, voltage = axial(0, rate, thickness, strength, drag)
    m = np.sqrt(1 - RI / RM)
    drive = WIND_SPEED * MOMENT / RI * np.array([m, 1])
    mismatch = rate - (rate + drag) * strength
    slope = drive * IMPEDANCE * RM**2 * mismatch / (SPEED * voltage**2)
    return -m * RM / RI**3 * slope


def modes(x, n):
    """Evaluate order-one harmonics and horizontal unit modes.

    Use exp(-i phi), with 1/sqrt(4 pi) factored out. On the
    northern half 0 < x = cos(theta) < 1, each Y has unit norm.
    For d = grad_Omega Y / sqrt(lambda), return Y, i d_phi,
    d_theta with degree on the last axis.
    """
    ell = np.arange(1, n + 1)
    root = np.sqrt(ell * (ell + 1))
    sine = np.sqrt(1 - x * x)
    P, dP = legendre_norm(n, 1, x)
    Y = np.sqrt(2) * P.T
    return Y, Y / (sine[:, None] * root), -np.sqrt(2) * sine[:, None] * dP.T / root


def horizontal(g, h):
    """Return theta and i times phi of the combined basis.

    Use d at even degrees and -i n_hat cross d at odd degrees.
    The two component arrays are real in this convention.
    """
    even = np.arange(g.shape[1]) % 2 == 1
    return np.where(even, h, g), np.where(even, g, h)


def lower_sheet(n, rows, *, belt=False):
    """Integrate lower Pedersen work, Hall work and wind voltage."""
    x, w = G._unit_gauss(rows)
    if belt:
        m = np.sqrt(1 - RI / RM)
        x, w = m * x, m * w
    _, g, h = modes(x, n)
    theta, east = horizontal(g, h)
    c = -2 * x / np.sqrt(1 + 3 * x * x)
    loss = 5 / 89 * ((theta.T * (w * c * c)) @ theta + (east.T * w) @ east)
    hall = -8j / 89 * ((theta.T * (w * c)) @ east + (east.T * (w * c)) @ theta)
    # -R_I E_wind = R_I B_r U (-n_hat cross grad_Omega Y_2).
    amplitude = 2j * np.sqrt(6) * MOMENT * WIND_SPEED / RI**2
    wind = amplitude * (theta.T @ (w * x * g[:, 1]) + east.T @ (w * x * h[:, 1]))
    return loss, hall, wind


def upper_sheet(n, rows):
    """Return loss L and magnetic stream M at the common sheet.

    r K_M = -d F + (-i n_hat cross d) M F. Solve the scalar
    upper potential directly. Its Green kernel for m=1 is
    a exp(-|xi-eta|)/2, dxi/dx = |b_r|/(1-x²). The
    potential is odd in x. Split the integral at each target.
    """
    x, w = G._unit_gauss(rows)
    v, dv = G._unit_gauss(n + 12)
    Y, g, h = modes(x, n)
    s = np.sqrt(1 - x * x)
    metric = np.sqrt(1 + 3 * x * x)
    C = 2 * x / metric
    e = 3 * s / (2 + metric)
    even, odd = slice(1, None, 2), slice(0, None, 2)
    ell = np.arange(2, n + 1, 2)
    root = np.sqrt(ell * (ell + 1))
    phi = np.empty((rows, n // 2))
    derivative = np.empty_like(phi)
    for k, t in enumerate(x):
        y = np.r_[t * v, t + (1 - t) * v]
        wave = modes(y, n)[0][:, even]
        decay = 3 * np.sqrt(1 - y**2) / (2 + np.sqrt(1 + 3 * y**2))
        lo, hi = np.split(decay, 2)
        left, right = np.split(wave, 2)
        below = (t * dv * (1 / lo - lo)) @ left
        above = ((1 - t) * dv * hi) @ right
        phi[k] = 0.5 * root * (e[k] * below + (1 / e[k] - e[k]) * above)
        derivative[k] = 0.5 * root * (-e[k] * below + (1 / e[k] + e[k]) * above)
    loss = IMPEDANCE * root[:, None] * ((Y[:, even].T * w) @ phi)
    stream = (g[:, odd].T * (w / s)) @ derivative - (h[:, odd].T * (w * C / s)) @ phi
    return loss, stream


def radial_equations(n, rows, k, parallel, transverse):
    """Build Maxwell's first-order system in log(r/R_I).

    The volume tensor has eigenvalues R_M/r² times the input
    conductances (S). k = p mu0 R_M is an impedance. Expand
    y=(F,U), v=(e_D,P) in alternating even and odd degrees.
    Their definitions and the radial equations are in the note.
    """
    x, w = G._unit_gauss(rows)
    Y, g, h = modes(x, n)
    theta, east = horizontal(g, h)
    ell = np.arange(1, n + 1)
    lam = ell * (ell + 1)
    even = ell % 2 == 0
    b = np.sqrt(1 + 3 * x * x)
    br, bt = -2 * x / b, -np.sqrt(1 - x * x) / b
    # Eliminate E_r using the known radial current r² j_r.
    rr = parallel * br**2 + transverse * bt**2
    tilt = (parallel - transverse) * br * bt / rr
    meridional = parallel * transverse / rr
    normal = Y * np.sqrt(lam) * even
    A = (normal.T * (w / rr)) @ normal
    B = (theta.T * (w * tilt)) @ normal
    C = (theta.T * (w * meridional)) @ theta + transverse * ((east.T * w) @ east)

    identity = np.eye(2 * n)
    y, v = identity[:n], identity[n:]
    F = y * even[:, None]
    E = np.where(even[:, None], v, -k * y)
    j = B @ F + C @ E
    radial = A @ F - B.T @ E
    dy = np.where(even[:, None], j, v - y)
    dv = np.where(even[:, None], radial + k * F - v, lam[:, None] * y - j)
    return np.vstack((dy, dv))


def radial_maps(H, depth):
    """Eliminate interior values by joining identical log intervals.

    At each level v_left = A y_left + B y_right and
    v_right = C y_left + D y_right. Evaluate a matrix exponential
    only over the shortest interval to avoid growing modes.
    """
    step = expm(H * (LOG_DEPTH / 2**depth))
    a, b = np.hsplit(step[: len(H) // 2], 2)
    c, d = np.hsplit(step[len(H) // 2 :], 2)
    A, B = np.hsplit(solve(b, np.hstack((-a, np.eye(len(a))))), 2)
    C, D = c + d @ A, d @ B
    levels = []
    for _ in range(depth):
        left, right = np.hsplit(solve(A - D, np.hstack((C, -B))), 2)
        levels.append((left, right, C, D))
        A, B, C, D = A + B @ left, B @ right, C @ left, D + C @ right
    return np.block([[A, B], [C, D]]), levels


def shell(n, rate, parallel, transverse, *, rows, depth=9, samples=7, lower_storage=True):
    """Solve at fixed frequency and recover both sheets and volume.

    Use n even, with n/2 degrees for each polarization. The lower
    and upper current, electric and stream maps give the complete
    boundary equations before the single dense solve. Retain
    the usual lower magnetic surface energy unless disabled.
    """
    if n < 2 or n % 2 or rows < n + 2 or not 1 <= samples <= depth:
        raise ValueError("Resolve both polarizations, latitude and radial samples.")
    if min(np.real(parallel), np.real(transverse)) <= 0:
        raise ValueError("Both dissipative conductivities must be positive.")
    k = rate * MU0 * RM
    H = radial_equations(n, rows, k, parallel, transverse)
    flux, levels = radial_maps(H, depth)
    y0, y1 = np.vsplit(np.eye(2 * n), 2)
    v0, v1 = np.vsplit(flux, 2)
    ell = np.arange(1, n + 1)[:, None]
    even = ell % 2 == 0
    lower_stream = (ell + 1) * y0 - v0 if lower_storage else -v0
    K0 = np.where(even, y0, lower_stream)
    E0 = RI / RM * np.where(even, v0, -k * y0)
    E1 = np.where(even, v1, -k * y1)
    loss, hall, drive = lower_sheet(n, rows)
    L, M = upper_sheet(n, rows)
    D, T = slice(1, None, 2), slice(0, None, 2)
    # The same minimizing current closes the magnetic circuit
    # and tests the total electric field.
    lower = (loss + hall) @ K0 - E0
    upper = E1[D] + L @ y1[D] - M.T @ E1[T]
    # -n cross H = K_M. No magnetic storage above the sphere.
    stream = v1[T] - M @ y1[D]
    system = np.vstack((lower, upper, stream))
    y = solve(system, np.r_[drive, np.zeros(n)])
    KI, FM = K0 @ y, y1[D] @ y

    # Recover the logarithmic grid before integrating real work.
    state = np.column_stack((y.reshape(2, n), (flux @ y).reshape(2, n)))
    for left, right, C, D1 in levels[-samples:][::-1]:
        before, after = state[:-1, :n], state[1:, :n]
        mid = before @ left.T + after @ right.T
        out = np.empty((2 * len(state) - 1, 2 * n), complex)
        out[::2] = state
        out[1::2] = np.column_stack((mid, before @ C.T + mid @ D1.T))
        state = out
    z, v = np.hsplit(state, 2)
    dz, dv = np.hsplit(state @ H.T, 2)
    # The real part of k vanishes at the test frequencies.
    work = (
        z[:, D].conj() * (dv[:, D] + v[:, D] - k * z[:, D])
        + dz[:, D].conj() * v[:, D]
        + (ell[T].T * z[:, T] - dv[:, T]).conj() * (-k * z[:, T])
    )
    t = np.linspace(0, LOG_DEPTH, len(state))
    bulk = simpson(work.real.sum(axis=1) * np.exp(t) * RI / RM, x=t)
    belt = lower_sheet(n, rows, belt=True)[0]
    powers = [
        np.vdot(KI, drive),
        np.vdot(KI, loss @ KI),
        np.vdot(KI, belt @ KI),
        np.vdot(FM, L @ FM),
        bulk,
    ]
    return 0.5e-6 * np.real(powers), state, H


def section(state, H, r, x, rate, parallel, transverse):
    """Evaluate j_r, j_parallel, b_phi and E_r in nA/m², nT, mV/m.

    At longitude zero take signed x=cos(theta) at fixed radius.
    For the last two columns reconstruct j_parallel and E_r using
    the local conductivity instead of the spectral derivatives.
    """
    n = len(state) // 2
    z, v = np.split(state, 2)
    dz, dv = np.split(H @ state, 2)
    ell = np.arange(1, n + 1)
    even = ell % 2 == 0
    lam = ell * (ell + 1)
    x = np.atleast_1d(x)
    Y, g, h = modes(x, n)
    root = np.sqrt(lam)
    jr = Y @ (root * z * even)
    jt = np.where(even, dz, lam * z - dv)
    meridian = horizontal(g, h)[0]
    theta = meridian @ jt
    br = -2 * x / np.sqrt(1 + 3 * x * x)
    bt = -np.sqrt(1 - x * x) / np.sqrt(1 + 3 * x * x)
    current = br * jr + bt * theta
    azimuth = g @ (v * ~even) - h @ (z * even)
    # Use the electric equation for the radial field. The
    # conductivity may itself be complex.
    er = (Y / root) @ ((dv + v - rate * MU0 * RM * z) * even)
    et = meridian @ np.where(even, v, -rate * MU0 * RM * z)
    rr = parallel * br**2 + transverse * bt**2
    radial = (jr - (parallel - transverse) * br * bt * et) / rr
    field_aligned = parallel * (br * radial + bt * et)
    return np.column_stack(
        (
            1e9 * jr / r**2,
            1e9 * current / r**2,
            1e9 * MU0 * azimuth / r,
            1e3 * er / RM,
            1e9 * field_aligned / r**2,
            1e3 * radial / RM,
        )
    ) / np.sqrt(4 * np.pi)


def check_archive():
    """Compare the radial and angular solves with the data."""
    data = json.loads(ARCHIVE.read_text())
    for case in data["layer"]:
        rate = 2j * np.pi * case["sgn"] / 180
        args = rate, case["h"], case["chi"], case["nu"]
        cap = axial(0, *args)[0]
        belt = axial(0, *args, closed=True)[0]
        for j, key in enumerate(("cap_A", "closed_A", "radial_pole_nA_m2")):
            reference = np.array([row[key] for row in case["cases"]])
            value = (cap, belt, axial_pole(*args) * 1e9)[j]
            np.testing.assert_allclose(
                value, reference[:, 0] + 1j * reference[:, 1], rtol=1e-9, atol=1e-7
            )
    controls = [pair["check"] for pair in data["isotropic"]]
    for case in data["winds"] + data["refinement"] + data["without_lower_storage"] + controls:
        rate = 2j * np.pi * case["sgn"] / 180
        result, states, H = shell(
            case["n"],
            rate,
            case["parallel"],
            complex(*case["perp"]),
            rows=case["order"],
            depth=case["depth"],
            samples=case["sub"],
            lower_storage=case["lower_storage"],
        )
        reference = [case[name] for name in ("drive", "bottom", "belt", "top", "bulk")]
        np.testing.assert_allclose(result, reference, rtol=1e-6)
        for loc, state in zip(case["loc"], states[:: len(states) // 2], strict=True):
            r = loc["r"]
            x = np.sqrt(max(0, 1 - r / RM))
            expected = np.array(loc["center"])
            args = (rate, case["parallel"], complex(*case["perp"]))
            steps = np.array([1e-3, 1e-4, 1e-5])
            fields = section(state, H, r, np.r_[x, x + steps, x - steps], *args)
            observed = fields[0]
            differences = abs(fields[1:4] - fields[4:])
            np.testing.assert_allclose(differences, loc["profiles"], rtol=1e-5, atol=2e-7)
            np.testing.assert_allclose(
                observed, expected[:, 0] + 1j * expected[:, 1], rtol=5e-6, atol=2e-7
            )
        print(case["n"], case["sgn"], case["parallel"], result)


if __name__ == "__main__":
    check_archive()
