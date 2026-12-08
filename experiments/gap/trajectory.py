"""V6 on the dipole reference: trajectories of d/dt(H y + F e) = s - D y.

One azimuthal order m at a time (axisymmetric background and conductances), complex
amplitudes of exp(i m phi). The operators are those of the frozen model:

* H: all-space magnetic energy (``dipole_reference_hp.assemble``).
* F: external-field pairing, (h, phi_i)_H for each external harmonic (external_jump.py).
* D = D_ion + D_A:
  * ionosphere, D_ion,ij = int_{R_I} conj(K_i) . R K_j dS, with the sheet current K of
    each state function (the curl-free closure grad_S chi, -Lap_S chi = j_r(R_I), of a
    field-aligned function, or the divergence-free sheet of an equivalent current) and
    PynaMIT's resistance R = eta_P (I - b b^T) + eta_H (. x b)
    (``ionospheric_closure.perpendicular_resistance_tensor``), whose tangential block on a
    dipole is E_theta = eta_P sin^2 I K_theta + eta_H b_r K_phi,
    E_phi = eta_P K_phi - eta_H b_r K_theta;
  * Alfven load, D_A = J^T a_A^-1 J, with a_A the tensor load on R_M in the footprint
    basis (polynomials in tau per branch, glued at grazing, rim condition) and J the pairing
    of the upper currents with it.
* s: characteristic drive -int conj(j_r,i) g_M dS, and wind drive -int conj(K_i) . E_wind dS.

Energy U = (1/2) y^H H y (complex; the real field has half). Then, exactly,

    dU/dt = Re(y^H s) - y^H D_sym y - Re(y^H F de/dt),
    jump:   Delta U = -Re((1/2)(y+ + y-)^H F Delta e),   H Delta y = -F Delta e,

and the Hall part of D does no work.

Time integration, in energy-orthonormal coordinates z = L^H y (H = L L^H, Jacobi-scaled
Cholesky). The raw-coordinate variants in ``integrators`` form H^-1 and the stage inverse
explicitly, which limits them to about 1e-3 here; in mass-matrix form the raw coordinates
are as accurate as z at production resolution (``production_checks.py``).

* Exact: matrix exponential for the homogeneous part; inputs are sums of sinusoids and
  steps, whose responses are in closed form; shielding jumps are applied explicitly.
* Generic: the 3-stage Radau IIA method (order 5, L-stable), in two forms. The linkage form
  integrates L^-1 p with p = H y + F e (no derivative of e is needed, and p is continuous).
  The direct form integrates H y' = s - D y - F e' and applies the jumps explicitly.

Studies: the energy identities on one trajectory (with and without Hall), linkage against
direct integration, held against continuous inputs, and the same trajectory on nested
spaces for general and for observer-free forcing.

Run from the repository root::

    python -m experiments.gap.trajectory
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as LEG

from experiments.gap import dipole_reference_hp as HP
from experiments.gap import external_jump as EJ
from experiments.gap.upper_load_dipole import legendre01, legendre_norm

MU0, R_E, R_I, R_M, B_E, SIG_I = HP.MU0, HP.R_E, HP.R_I, HP.R_M, HP.B_E, HP.SIG_I


# --- Operators ----------------------------------------------------------------------------


def ionosphere(basis, quad_nodes=None, n_w=40, n_c=48):
    """Sheet currents of all state functions on R_I at quadrature nodes, and the Pedersen
    and Hall forms per unit resistance (complex framework, 2 pi R_I^2 int dx)."""
    m = basis.m
    nodes = basis.tau_nodes if quad_nodes is None else quad_nodes
    s = SIG_I
    parts = HP.shell_parts(R_I, s, nodes, n_w, n_c)
    jr, _ = HP.sheet_weights(basis, R_I, s)
    bscale = B_E * (R_E / R_I) ** 3
    nb = len(basis)
    J = [basis.alpha(p["region"], p["coord"], p["tau_mid"]) * (2 * p["x"] * bscale) for p in parts]
    xd = {"S": -s, "N": s}
    wpd = {k: ((1 + v) / (1 - v)) ** (m / 2.0) for k, v in xd.items()}
    wp = [((1 + p["x"]) / (1 - p["x"])) ** (m / 2.0) for p in parts]
    A, acc = [None] * len(parts), np.zeros(nb)
    for i, p in enumerate(parts):
        if p["delta"]:
            acc = acc + wpd[p["delta"]] * jr[p["delta"]]
        g = J[i] * wp[i]
        A[i] = acc[:, None] + g @ p["C"].T
        acc = acc + g @ p["w"]
    B, acc = [None] * len(parts), np.zeros(nb)
    for i in reversed(range(len(parts))):
        p = parts[i]
        g = J[i] / wp[i]
        tot = g @ p["w"]
        B[i] = acc[:, None] + (tot[:, None] - g @ p["C"].T)
        acc = acc + tot
        if p["delta"]:
            acc = acc + jr[p["delta"]] / wpd[p["delta"]]
    X = np.concatenate([p["x"] for p in parts])
    W = np.concatenate([p["w"] for p in parts])
    chi = np.concatenate([(A[i] / wp[i] + wp[i] * B[i]) / (2 * m) for i in range(len(parts))], axis=1)
    dchi = np.concatenate([(wp[i] * B[i] - A[i] / wp[i]) / (2 * (1 - p["x"] ** 2))
                           for i, p in enumerate(parts)], axis=1)
    sx = np.sqrt(1 - X**2)
    Kt = (-sx * R_I * dchi).astype(complex)  # closure grad_S chi, chi = R_I^2 (-Lap)^-1 J_r
    Kp = 1j * m * R_I * chi / sx
    eq = [(i, l) for i, (kind, l) in enumerate(basis.items) if kind == "eq"]
    if eq:
        l_max = max(l for _, l in eq)
        P, dP = legendre_norm(l_max, m, X)
        for i, l in eq:  # K = -rhat x grad_unit Y_lm for the production normalization
            Kt[i] = 1j * m / sx * P[l - m] / np.sqrt(2 * np.pi)
            Kp[i] = sx * dP[l - m] / np.sqrt(2 * np.pi)
    br = 2 * X / np.sqrt(1 + 3 * X**2)
    sin2I = br**2
    w = 2 * np.pi * R_I**2 * W
    DP = (np.conj(Kt) * (w * sin2I)) @ Kt.T + (np.conj(Kp) * w) @ Kp.T
    DH = (np.conj(Kt) * (w * br)) @ Kp.T - (np.conj(Kp) * (w * br)) @ Kt.T
    return {"DP": 0.5 * (DP + DP.conj().T), "DH": 0.5 * (DH - DH.conj().T), "X": X, "w": w,
            "Kt": Kt, "Kp": Kp, "br": br}


def alfven(basis, vA, N=24, nq=200):
    """D_A = J^H a_A^-1 J for a uniform Alfven speed (complex framework)."""
    m = basis.m
    t, wt = np.polynomial.legendre.leggauss(nq)
    tau, wt = 0.5 * (t + 1), 0.5 * wt
    ell, dell = legendre01(N, tau)
    fac = (1 - tau**2) ** (m / 2)
    dfac = -m * tau * (1 - tau**2) ** (m / 2 - 1) if m else 0 * tau
    Fb, dFb = fac * ell, fac * dell + dfac * ell
    e0, de0 = legendre01(N, np.array([0.0]))
    n1 = N + 1
    rows = [np.r_[e0[:, 0], -e0[:, 0]], np.r_[de0[:, 0], np.zeros(n1)], np.r_[np.zeros(n1), de0[:, 0]]]
    _, _, Vt = np.linalg.svd(np.array(rows))
    Z = Vt[len(rows):].T  # coefficients (north block, south block) of each load function
    w = (1 - tau**2) * np.sqrt(1 + 3 * tau**2) / (2 * tau)
    v = 2 * tau / ((1 - tau**2) * np.sqrt(1 + 3 * tau**2))
    Kb = (dFb * (wt * w)) @ dFb.T + m * m * (Fb * (wt * v)) @ Fb.T
    Kload = 2 * np.pi / (MU0 * vA) * (Z.T @ np.block([[Kb, 0 * Kb], [0 * Kb, Kb]]) @ Z)
    Jload = np.zeros((Z.shape[1], len(basis)), dtype=complex)
    for k in range(Z.shape[1]):
        cN, cS = Z[:n1, k], Z[n1:, k]

        def g(x, cN=cN, cS=cS):
            x = np.atleast_1d(x)
            ax = np.abs(x)
            vals = (1 - ax**2) ** (m / 2) * legendre01(N, ax)[0]
            return np.where(x >= 0, cN @ vals, cS @ vals)

        Jload[k] = -HP.drive(basis, g)  # int j_r,i g_k dS
    DA = Jload.conj().T @ np.linalg.solve(Kload, Jload)
    return 0.5 * (DA + DA.conj().T)


def wind_drive(iono, m, l_pot, l_rot):
    """s for E_wind = -grad_S Phi_w (Phi_w = P_lpot^m / sqrt(2 pi), 1 V) and
    E_wind = rhat x grad_S Psi_w (Psi_w = P_lrot^m / sqrt(2 pi), 1 V)."""
    X, w = iono["X"], iono["w"]
    sx = np.sqrt(1 - X**2)
    out = {}
    for label, l in (("potential", l_pot), ("rotational", l_rot)):
        P, dP = legendre_norm(l, m, X)
        f, df = P[l - m] / np.sqrt(2 * np.pi), dP[l - m] / np.sqrt(2 * np.pi)
        gt, gp = (-sx * df) / R_I, (1j * m * f / sx) / R_I  # grad_S of the potential
        Et, Ep = (-gt, -gp) if label == "potential" else (-gp, gt)  # rhat x (a, b) = (-b, a)
        out[label] = -((np.conj(iono["Kt"]) * w) @ Et + (np.conj(iono["Kp"]) * w) @ Ep)
    return out


class Operators:
    """All operators on one finest space; coarser nested spaces by restriction."""

    def __init__(self, m, K, p=6, l_max=80, vA=1.0e6, ext_degrees=None, char_case="compatible_curved",
                 wind=(None, None), char_pattern=None):
        self.m = m
        self.basis = HP.HPBasis(m, 6, HP.geometric_nodes(K), p, l_eq=l_max)
        self.H, self.P_RM = HP.assemble(self.basis, l_max=l_max)
        io = ionosphere(self.basis)
        self.DP, self.DH = io["DP"], io["DH"]
        self.DA = alfven(self.basis, vA)
        ext_degrees = ext_degrees or [m, m + 1]
        self.F = np.column_stack([EJ.load_vector(self.P_RM, m, {l: 1.0}) for l in ext_degrees])
        self.ext_degrees = ext_degrees
        if char_pattern is None:
            dphi = HP.drives(m)[char_case][0]
            self.s_char = HP.drive(self.basis, lambda x: dphi(x) / HP.V0)  # per volt of the pattern
        else:
            self.s_char = HP.drive(self.basis, lambda x: char_pattern(np.arccos(np.clip(x, -1, 1))))
        wd = wind_drive(io, m, wind[0] or m + 1, wind[1] or m + 2)
        self.s_wpot, self.s_wrot = wd["potential"], wd["rotational"]

    def restricted(self, K, p=6):
        c = HP.HPBasis(self.m, 6, HP.geometric_nodes(K), p, l_eq=self.basis.items[-1][1])
        T = HP.restriction(self.basis, c)
        out = {"H": T.T @ self.H @ T, "DP": T.T @ self.DP @ T, "DH": T.T @ self.DH @ T,
               "DA": T.T @ self.DA @ T, "F": T.T @ self.F, "s_char": T.T @ self.s_char,
               "s_wpot": T.T @ self.s_wpot, "s_wrot": T.T @ self.s_wrot, "T": T}
        return out


# --- Forcing --------------------------------------------------------------------------------


class Forcing:
    """Inputs as sums of complex exponentials plus held steps.

    terms: list of (vector b_k, omega_k) with input b_k exp(i omega_k t) on the right side
    (in drive units, already multiplied by the drive vectors). ext: list of (amplitude vector
    over degrees, omega) for the smooth external field e(t), and jumps: list of (t, de)."""

    def __init__(self, s_terms, e_terms, jumps, n_state=None, n_ext=None):
        self.s_terms, self.e_terms, self.jumps = s_terms, e_terms, sorted(jumps, key=lambda j: j[0])
        self.n_state = n_state if n_state is not None else (s_terms[0][0].size if s_terms else 0)
        self.n_ext = n_ext if n_ext is not None else (
            e_terms[0][0].size if e_terms else (jumps[0][1].size if jumps else 0))

    def s(self, t):
        return sum((b * np.exp(1j * w * t) for b, w in self.s_terms), np.zeros(self.n_state, dtype=complex))

    def e_smooth(self, t):
        return sum((a * np.exp(1j * w * t) for a, w in self.e_terms), np.zeros(self.n_ext, dtype=complex))

    def edot(self, t):
        return sum((1j * w * a * np.exp(1j * w * t) for a, w in self.e_terms), np.zeros(self.n_ext, dtype=complex))

    def e(self, t):
        out = self.e_smooth(t)
        for tj, de in self.jumps:
            if t >= tj:
                out = out + de
        return out

    def e_left(self, t):
        """Left limit: a jump exactly at t is excluded."""
        out = self.e_smooth(t)
        for tj, de in self.jumps:
            if t > tj + 1e-12:
                out = out + de
        return out


# --- Exact propagation ---------------------------------------------------------------------


def expm(A, q=8):
    """Matrix exponential by scaling and squaring with the (q, q) Pade approximant."""
    n = A.shape[0]
    nrm = np.linalg.norm(A, 1)
    sq = max(0, int(np.ceil(np.log2(nrm / 0.5)))) if nrm > 0 else 0
    A = A / 2.0**sq
    I = np.eye(n, dtype=A.dtype)
    X, N, Dm, c = I.copy(), I.copy(), I.copy(), 1.0
    for k in range(1, q + 1):
        c = c * (q - k + 1) / ((2 * q - k + 1) * k)
        X = A @ X
        N = N + c * X
        Dm = Dm + (-1) ** k * c * X
    E = np.linalg.solve(Dm, N)
    for _ in range(sq):
        E = E @ E
    return E


class Exact:
    """Exact solution of H y' = s(t) - D y - F e'(t) for exponential-sum inputs and jumps.

    In z = L^H y (H = L L^H) the system is z' = -M z + L^-1 (s - F e'), M = L^-1 D L^-H,
    and U = |z|^2 / 2. The homogeneous part uses expm(-M t); each input term b exp(i w t)
    has the particular response (M + i w)^-1 L^-1 b exp(i w t)."""

    def __init__(self, H, D, F):
        self.H, self.D, self.F = H, D, F
        d = np.sqrt(np.real(np.diag(H)))
        Ls = np.linalg.cholesky(0.5 * (H + H.conj().T) / np.outer(d, d))  # Jacobi-scaled
        self.L = d[:, None] * Ls  # H = L L^H
        Li = np.linalg.inv(Ls) / d[None, :]
        self.Li = Li
        M = Li @ D @ Li.conj().T
        self.M = M
        self.n = H.shape[0]
        self._cache = {}

    def _E(self, dt):
        key = round(dt, 12)
        if key not in self._cache:
            self._cache[key] = expm(-self.M * dt)
        return self._cache[key]

    def run(self, y0, forcing, t_end, t_out, coords="y"):
        """States y(t) (or z = L^H y with coords="z") at the sorted times t_out <= t_end; a time
        equal to a jump gives the state just before it. Jumps are applied explicitly:
        H dy = -F de."""
        Li, M, I = self.Li, self.M, np.eye(self.n)
        terms = [(np.linalg.solve(M + 1j * w * I, Li @ b), w) for b, w in forcing.s_terms]
        terms += [(np.linalg.solve(M + 1j * w * I, -(Li @ (self.F @ (1j * w * a)))), w)
                  for a, w in forcing.e_terms if w != 0]
        part = lambda t: sum((G * np.exp(1j * w * t) for G, w in terms), np.zeros(self.n, dtype=complex))
        breaks = [0.0] + [tj for tj, _ in forcing.jumps if 0 < tj < t_end] + [t_end]
        z = self.L.conj().T @ y0
        out, k, t_out = [], 0, list(t_out)
        LHinv = self.Li.conj().T if coords == "y" else np.eye(self.n)
        for a, b in zip(breaks[:-1], breaks[1:]):
            c = z - part(a)
            while k < len(t_out) and t_out[k] <= b + 1e-12:
                out.append(LHinv @ (self._E(t_out[k] - a) @ c + part(t_out[k])))
                k += 1
            z = self._E(b - a) @ c + part(b)
            for tj, de in forcing.jumps:
                if abs(tj - b) < 1e-12 and b < t_end:
                    z = z - Li @ (self.F @ de)  # L^H dy = -L^-1 F de
        return np.array(out)


    def run_held(self, y0, s_of_t, e_of_t, t_end, dt):
        """Held inputs: s and e sampled at t_k = k dt and held; e jumps at the samples
        (H dy = -F de). Returns the states at the samples (just after each jump)."""
        Li, M = self.Li, self.M
        n = int(round(t_end / dt))
        z = self.L.conj().T @ y0
        e_prev = e_of_t(0.0)
        E = self._E(dt)
        Mi = np.linalg.inv(M)
        out = [self.Li.conj().T @ z]
        for k in range(n):
            zp = Mi @ (Li @ s_of_t(k * dt))
            z = E @ (z - zp) + zp
            e_new = e_of_t((k + 1) * dt)
            z = z - Li @ (self.F @ (e_new - e_prev))
            e_prev = e_new
            out.append(self.Li.conj().T @ z)
        return np.array(out)


# --- Generic integrator (Radau IIA, 3 stages, order 5, L-stable) -----------------------------

_R6 = np.sqrt(6.0)
RADAU_C = np.array([(4 - _R6) / 10, (4 + _R6) / 10, 1.0])
RADAU_A = np.array([[(88 - 7 * _R6) / 360, (296 - 169 * _R6) / 1800, (-2 + 3 * _R6) / 225],
                    [(296 + 169 * _R6) / 1800, (88 + 7 * _R6) / 360, (-2 - 3 * _R6) / 225],
                    [(16 - _R6) / 36, (16 + _R6) / 36, 1.0 / 9]])


class Radau:
    """y' = A y + f(t) with the 3-stage Radau IIA method. It is L-stable, so the fast,
    low-energy modes next to the separatrix, which every shielding jump excites, are damped
    rather than left oscillating as a Gauss method would leave them."""

    def __init__(self, A_mat, h):
        n = A_mat.shape[0]
        self.A, self.h, self.n = A_mat, h, n
        big = np.eye(3 * n, dtype=complex) - h * np.kron(RADAU_A, A_mat)
        self.inv = np.linalg.inv(big)

    def step(self, y, t, f):
        n, h, A = self.n, self.h, self.A
        rhs = np.concatenate([A @ y + f(t + c * h) for c in RADAU_C])
        k = self.inv @ rhs
        return y + h * (RADAU_A[2, 0] * k[:n] + RADAU_A[2, 1] * k[n:2 * n] + RADAU_A[2, 2] * k[2 * n:])


def stable_inverse(H):
    """H^-1 through the Jacobi-scaled Cholesky factor (H is badly scaled across functions)."""
    d = np.sqrt(np.real(np.diag(H)))
    Ls = np.linalg.cholesky(0.5 * (H + H.conj().T) / np.outer(d, d))
    Li = np.linalg.inv(Ls) / d[None, :]
    return Li.conj().T @ Li


def cholesky_factor(H):
    """H = L L^H through the Jacobi-scaled Cholesky factor; returns L and L^-1."""
    d = np.sqrt(np.real(np.diag(H)))
    Ls = np.linalg.cholesky(0.5 * (H + H.conj().T) / np.outer(d, d))
    return d[:, None] * Ls, np.linalg.inv(Ls) / d[None, :]


def integrate_linkage(ops, forcing, y0, t_end, h, coords="z"):
    """p = H y + F e, p' = s - D y, y = H^-1 (p - F e): jumps in e leave p continuous.

    coords="y" integrates p itself; coords="z" integrates L^-1 p in the energy-orthonormal
    coordinates z = L^H y (H = L L^H), the same equations after a fixed change of variables."""
    H, D, F = ops
    if coords == "y":
        Hinv = stable_inverse(H)
        rad = Radau(-D @ Hinv, h)
        p = H @ y0 + F @ forcing.e(0.0)
        t = 0.0
        for _ in range(int(round(t_end / h))):
            # inside a step e takes its left value: a jump at t + h belongs to the next step
            p = rad.step(p, t, lambda tt: forcing.s(tt) + D @ (Hinv @ (F @ forcing.e_left(tt))))
            t += h
        return Hinv @ (p - F @ forcing.e(t))
    L, Li = cholesky_factor(H)
    M = Li @ D @ Li.conj().T
    G = Li @ F
    rad = Radau(-M, h)
    q = L.conj().T @ y0 + G @ forcing.e(0.0)  # q = L^-1 p
    t = 0.0
    for _ in range(int(round(t_end / h))):
        q = rad.step(q, t, lambda tt: Li @ forcing.s(tt) + M @ (G @ forcing.e_left(tt)))
        t += h
    return Li.conj().T @ (q - G @ forcing.e(t))


def integrate_direct(ops, forcing, y0, t_end, h, coords="z"):
    """H y' = s - D y - F e', with the shielding jumps H dy = -F de applied explicitly."""
    H, D, F = ops
    if coords == "y":
        Hinv = stable_inverse(H)
        rad = Radau(-Hinv @ D, h)
        y = y0.copy()
        t = 0.0
        for _ in range(int(round(t_end / h))):
            y = rad.step(y, t, lambda tt: Hinv @ (forcing.s(tt) - F @ forcing.edot(tt)))
            t += h
            for tj, de in forcing.jumps:
                if abs(tj - t) < 1e-9:
                    y = y - Hinv @ (F @ de)
        return y
    L, Li = cholesky_factor(H)
    M = Li @ D @ Li.conj().T
    G = Li @ F
    rad = Radau(-M, h)
    z = L.conj().T @ y0
    t = 0.0
    for _ in range(int(round(t_end / h))):
        z = rad.step(z, t, lambda tt: Li @ forcing.s(tt) - G @ forcing.edot(tt))
        t += h
        for tj, de in forcing.jumps:
            if abs(tj - t) < 1e-9:
                z = z - G @ de
    return Li.conj().T @ z


# --- Energy -------------------------------------------------------------------------------------


def energy(H, y):
    return 0.5 * float(np.real(np.vdot(y, H @ y)))


def power_terms(H, D, F, forcing, y, t):
    Dsym = 0.5 * (D + D.conj().T)
    return (float(np.real(np.vdot(y, forcing.s(t)))), float(np.real(np.vdot(y, Dsym @ y))),
            float(np.real(np.vdot(y, F @ forcing.edot(t)))))


# --- Study -----------------------------------------------------------------------------------

PHI0, EW0, E0 = 1.0e3, 300.0, 1.0e-8  # characteristic pattern (V), wind potential (V), external (T)
SIGMA_P, SIGMA_H, V_A = 5.0, 8.0, 1.0e6
W1, W2, W3 = 2 * np.pi / 60, 2 * np.pi / 45, 2 * np.pi / 80
JUMPS = [(10.0, np.array([1.0, 0.0])), (25.0, np.array([0.0, -0.7])), (40.0, np.array([-0.5, 0.3]))]
T_END = 60.0


def resistances(hall=True):
    den = SIGMA_P**2 + SIGMA_H**2
    return SIGMA_P / den, (SIGMA_H / den if hall else 0.0)


def dissipation(od, hall=True):
    etaP, etaH = resistances(hall)
    if not hall:  # without Hall conductance the Pedersen resistance is 1/Sigma_P
        etaP = 1.0 / SIGMA_P
    return etaP * od["DP"] + etaH * od["DH"] + od["DA"]


def make_forcing(od, winds=True):
    """Mixed driving: characteristic (constant plus 60 s oscillation), potential and
    rotational winds, smooth external field (80 s) in two degrees, and three jumps."""
    s_terms = [(PHI0 * 0.5 * od["s_char"], 0.0), (PHI0 * 0.25 * od["s_char"], W1),
               (PHI0 * 0.25 * od["s_char"], -W1), (EW0 * 0.5j * od["s_wpot"], W2),
               (-EW0 * 0.5j * od["s_wpot"], -W2), (0.3 * EW0 * od["s_wrot"], 0.0)]
    if not winds:
        s_terms = s_terms[:3]
    ne = od["F"].shape[1]
    amp = (np.array([1.0, 0.5]) if ne == 2 else np.ones(ne)) * E0
    e_terms = [(0.5 * amp, W3), (0.5 * amp, -W3)]
    jumps = [(t, (de if ne == 2 else de[:1]) * E0) for t, de in JUMPS]
    return Forcing(s_terms, e_terms, jumps)


def initial_state(od, D):
    return np.linalg.solve(D, 0.3 * PHI0 * od["s_char"]).astype(complex)


def identities(od, hall=True, n_gl=24):
    """Energy identity on every smooth interval, jump identity and linkage continuity at every
    jump, and the Hall term's zero work, on one exact trajectory. Evaluated in the
    energy-orthonormal coordinates z = L^H y, where U = |z|^2/2, y^H D y = z^H M z with
    M = L^-1 D L^-H, y^H s = z^H L^-1 s and y^H F e' = z^H L^-1 F e'."""
    H, F = od["H"], od["F"]
    D = dissipation(od, hall)
    fo = make_forcing(od)
    ex = Exact(H, D, F)
    Li = ex.Li
    G = Li @ F
    M = ex.M
    Msym = 0.5 * (M + M.conj().T)
    MH = Li @ (resistances(hall)[1] * od["DH"]) @ Li.conj().T
    y0 = initial_state(od, D)
    breaks = [0.0] + [t for t, _ in fo.jumps] + [T_END]
    g, gw = LEG.leggauss(n_gl)
    times, weights, seg = [], [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        for c0, c1 in zip(np.linspace(a, b, 6)[:-1], np.linspace(a, b, 6)[1:]):  # 5 sub-pieces
            times += list(0.5 * (c1 - c0) * g + 0.5 * (c0 + c1))
            weights += list(0.5 * (c1 - c0) * gw)
            seg += [(a, b)] * n_gl
    t_all = sorted(set(times) | set(breaks))
    Z = ex.run(y0, fo, T_END, t_all, coords="z")
    zmap = {t: z for t, z in zip(t_all, Z)}
    U = lambda z: 0.5 * float(np.real(np.vdot(z, z)))
    out = {"energy_identity": [], "jumps": [], "hall_work_max": 0.0}
    for a, b in zip(breaks[:-1], breaks[1:]):
        za = zmap[a]
        if a > 0:  # state just after the jump at a
            de = [d for t, d in fo.jumps if abs(t - a) < 1e-12][0]
            za = za - G @ de
        dU = U(zmap[b]) - U(za)
        P_in = P_diss = P_ext = 0.0
        for t, w, sg in zip(times, weights, seg):
            if sg != (a, b):
                continue
            z = zmap[t]
            pd = float(np.real(np.vdot(z, Msym @ z)))
            P_in += w * float(np.real(np.vdot(z, Li @ fo.s(t))))
            P_diss += w * pd
            P_ext += w * float(np.real(np.vdot(z, G @ fo.edot(t))))
            hw = abs(float(np.real(np.vdot(z, MH @ z)))) / max(pd, 1e-300)
            out["hall_work_max"] = max(out["hall_work_max"], hw)
        bal = P_in - P_diss - P_ext
        scale = abs(P_in) + abs(P_diss) + abs(P_ext)
        out["energy_identity"].append({"interval": [a, b], "dU": dU, "work_in": P_in, "dissipated": P_diss,
                                       "external": P_ext, "rel_residual": abs(dU - bal) / scale})
    for tj, de in fo.jumps:
        zm = zmap[tj]
        zp = zm - G @ de
        dU = U(zp) - U(zm)
        formula = -float(np.real(0.5 * np.vdot(zp + zm, G @ de)))  # = -Re(1/2 (y+ + y-)^H F de)
        q_m = zm + G @ fo.e_left(tj)  # q = L^-1 p, p = H y + F e
        q_p = zp + G @ fo.e(tj)
        out["jumps"].append({"t": tj, "dU": dU, "formula": formula,
                             "rel_residual": abs(dU - formula) / max(abs(dU), 1e-300),
                             "linkage_jump_rel": float(np.linalg.norm(q_p - q_m) / np.linalg.norm(q_m))})
    return out


def integrators(od, hall=True, hs=(2.5, 1.25, 0.625, 0.3125)):
    """Radau IIA (order 5) in linkage and direct form against the exact solution, in the raw
    coordinates y and in the energy-orthonormal coordinates z, with continuous inputs (the
    direct form needs e') and with held inputs."""
    H, F = od["H"], od["F"]
    D = dissipation(od, hall)
    fo = make_forcing(od)
    ex = Exact(H, D, F)
    y0 = initial_state(od, D)
    y_ex = ex.run(y0, fo, T_END, [T_END])[0]
    nrm = lambda v: np.sqrt(abs(np.real(np.vdot(v, H @ v))))
    rows = []
    for h in hs:
        row = {"h": h}
        for coords in ("z", "y"):
            yl = integrate_linkage((H, D, F), fo, y0, T_END, h, coords)
            yd = integrate_direct((H, D, F), fo, y0, T_END, h, coords)
            row[f"{coords}: err_linkage"] = nrm(yl - y_ex) / nrm(y_ex)
            row[f"{coords}: err_direct"] = nrm(yd - y_ex) / nrm(y_ex)
            row[f"{coords}: linkage_minus_direct"] = nrm(yl - yd) / nrm(y_ex)
        rows.append(row)
    # held inputs (0.5 s samples): the two forms are the same affine map step by step
    hstep = 0.5
    held = Forcing([], [], [], fo.n_state, fo.n_ext)
    held.s = lambda t: fo.s(np.floor(t / hstep + 1e-9) * hstep)
    held.e = lambda t: fo.e(np.floor(t / hstep + 1e-9) * hstep)
    held.e_left = lambda t: fo.e(np.ceil(t / hstep - 1e-9) * hstep - hstep)
    held.edot = lambda t: np.zeros(fo.n_ext, dtype=complex)
    held.jumps = [(k * hstep, fo.e(k * hstep) - fo.e((k - 1) * hstep)) for k in range(1, int(T_END / hstep) + 1)]
    yl = integrate_linkage((H, D, F), held, y0, T_END, hstep)
    yd = integrate_direct((H, D, F), held, y0, T_END, hstep)
    return {"continuous": rows, "held_linkage_minus_direct_z": nrm(yl - yd) / nrm(yl)}


def held_vs_continuous(od, hall=True, dts=(4.0, 2.0, 1.0, 0.5, 0.25)):
    """Exact propagation with held (sampled) inputs against the exact continuous solution."""
    H, F = od["H"], od["F"]
    D = dissipation(od, hall)
    fo = make_forcing(od)
    ex = Exact(H, D, F)
    y0 = initial_state(od, D)
    y_ex = ex.run(y0, fo, T_END, [T_END])[0]
    # the jumps of the continuous run sit on every sample grid used here
    yj = y_ex
    nrm = lambda v: np.sqrt(abs(np.real(np.vdot(v, H @ v))))
    rows = []
    for dt in dts:
        Y = ex.run_held(y0, fo.s, fo.e, T_END, dt)
        rows.append({"dt": dt, "rel_err": nrm(Y[-1] - yj) / nrm(yj)})
    return rows


def spatial(Ks=(4, 6, 8), K_fine=8, hall=True, t_obs=(5.0, 10.0, 12.0, 30.0, 59.0)):
    """The same exact trajectory on nested spaces: energy and dissipation at observation times
    (10.0 is just before the first jump, 12.0 two seconds after it).

    * "general": the mixed forcing of make_forcing (degrees m and m+1, winds).
    * "observer-free": a characteristic pattern even in cos(theta) and the external degree
      m+1 only, no winds. Neither loads the grazing observer (B.5, B.7), so the slow mode
      should be absent and the levels should agree closely."""
    out = {"t": list(t_obs)}
    variants = {
        "general": dict(kw={}, winds=True),
        "observer-free": dict(kw={"ext_degrees": [2], "char_pattern": lambda th: np.cos(th) ** 2 * np.sin(th)},
                              winds=False),
    }
    for name, v in variants.items():
        ops = Operators(1, K_fine, p=6, l_max=80, **v["kw"])
        rows = {}
        for K in Ks:
            od = ops.restricted(K)
            H, F = od["H"], od["F"]
            D = dissipation(od, hall)
            fo = make_forcing(od, winds=v["winds"])
            ex = Exact(H, D, F)
            y0 = initial_state(od, D)
            Z = ex.run(y0, fo, T_END, list(t_obs), coords="z")
            Msym = 0.5 * (ex.M + ex.M.conj().T)
            rows[K] = {"U": [0.5 * float(np.real(np.vdot(z, z))) for z in Z],
                       "P_diss": [float(np.real(np.vdot(z, Msym @ z))) for z in Z]}
        Kf = max(Ks)
        rel = {K: [abs(a - b) / abs(b) for a, b in zip(rows[K]["U"], rows[Kf]["U"])] for K in Ks if K != Kf}
        out[name] = {"levels": rows, "rel_diff_U_vs_finest": rel}
    return out


def main():
    ops = Operators(1, 6, p=6, l_max=80)
    od = ops.restricted(6)
    res = {"parameters": {"m": 1, "K": 6, "p": 6, "l_max": 80, "Sigma_P": SIGMA_P, "Sigma_H": SIGMA_H,
                          "v_A": V_A, "Phi0": PHI0, "E_wind_pot": EW0, "e0": E0, "jumps": [t for t, _ in JUMPS]}}
    for hall in (True, False):
        res[f"identities_hall_{hall}"] = identities(od, hall)
    res["integrators"] = integrators(od)
    res["held_vs_continuous"] = held_vs_continuous(od)
    res["spatial"] = spatial()
    path = Path("experiments/gap/results/trajectory_2026-12-08.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=float))
    for hall in (True, False):
        r = res[f"identities_hall_{hall}"]
        print(f"Hall={hall}: energy identity rel residual max {max(e['rel_residual'] for e in r['energy_identity']):.1e}; "
              f"jump identity max {max(j['rel_residual'] for j in r['jumps']):.1e}; linkage jump max "
              f"{max(j['linkage_jump_rel'] for j in r['jumps']):.1e}; Hall work/dissipation max {r['hall_work_max']:.1e}")
    for row in res["integrators"]["continuous"]:
        print("Radau", {k: (f"{v:.1e}" if k != "h" else v) for k, v in row.items()})
    print("held: linkage - direct (z)", res["integrators"]["held_linkage_minus_direct_z"])
    for row in res["held_vs_continuous"]:
        print("held vs continuous", row)
    sp = res["spatial"]
    for name in ("general", "observer-free"):
        for K, v in sp[name]["levels"].items():
            print(name, "K", K, "U", [f"{u:.6e}" for u in v["U"]])
        print(name, "rel diff vs finest", {K: [f"{x:.1e}" for x in v] for K, v in sp[name]["rel_diff_U_vs_finest"].items()})


if __name__ == "__main__":
    main()
