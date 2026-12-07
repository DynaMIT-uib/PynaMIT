"""Explicit finite-energy electric lift for a non-axisymmetric switch on a dipole.

A pure characteristic switch at fixed magnetic state changes only the
incoming datum by delta Phi on R_M; the ionospheric field does not change.
Any electric field E with

* E . B0 = 0 in the gap,
* E_t = 0 on R_I,
* surface-gradient part of E_t on R_M equal to -grad_S delta Phi,

gives a dual magnetic rate d = -curl E. It is continued below R_I by zero
and above R_M by the decaying potential field with normal component
-curl_S E_t. Every such d satisfies (v, d)_H = l(v) for every admissible
magnetic test field v. Hence the exact switch-rate energy, and every
Galerkin primal energy, is at most (1/2)||d||_H^2.

Construction (review of 7 December 2026), for a smooth Phi whose
theta-derivative at grazing has zero azimuthal mean:

* choose Psi with d_phi Psi = -d_theta Phi on the equator;
* E_M = -grad_S Phi + n x grad_S Psi on R_M, which is grazing compatible;
* E_r = -(sin(theta)/(2 cos(theta))) E_theta from ideality, regular because
  E_theta vanishes on the equator;
* E(r, theta, phi) = f(r) E_M(theta, phi) componentwise, with f(R_I) = 0
  and f(R_M) = 1. This is ideal at every radius, because the dipole field
  direction does not depend on r.

Two drives, with Psi = V0 sin(theta) sin(phi) for both (x = cos(theta),
s = sin(theta)):

* "symmetric": Phi = V0 x s cos(phi), the review's example;
* "asymmetric": Phi = V0 x (1 + x) s cos(phi), the stage A drive.

Run from the repository root::

    python -m experiments.gap.explicit_lift
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as LEG

MU0 = 4e-7 * np.pi
R_I = 6500e3
R_M = 9567.15e3
V0 = 1.0e3


def _gauss_cap(th):
    return np.exp(-(((th - np.radians(30)) / np.radians(8)) ** 2))


# Drives Phi = V0 F(theta) cos(phi); the stage A drives have the same F.
DRIVES = {
    "symmetric": lambda th: np.cos(th) * np.sin(th),
    "asymmetric": lambda th: np.cos(th) * (1 + np.cos(th)) * np.sin(th),
    "compatible_curved": lambda th: np.cos(th) ** 2 * (1 + np.cos(th)) * np.sin(th),
    "cap_away": lambda th: np.sin(th) * _gauss_cap(th),
}


def _dF(case, th, h=1e-6):
    F = DRIVES[case]
    return (F(th + h) - F(th - h)) / (2 * h)


def psi_amplitude(case):
    """c in Psi = V0 c sin(theta) sin(phi), cancelling d_theta Phi on the equator."""
    return -float(_dF(case, np.array([np.pi / 2]))[0])


def upper_field(case, th, ph):
    """(e_r, e_theta, e_phi) of E_M on R_M, in units of V0/R_M.

    E_theta = -(F' + c) cos(phi), E_phi = (F/sin(theta) + c cos(theta)) sin(phi),
    E_r = -(sin(theta)/(2 cos(theta))) E_theta.
    """
    if case == "symmetric":  # closed form, used to check the general route
        x, s = np.cos(th), np.sin(th)
        return x * s * np.cos(ph), -2 * x**2 * np.cos(ph), 2 * x * np.sin(ph)
    c = psi_amplitude(case)
    x, s = np.cos(th), np.sin(th)
    g = _dF(case, th) + c  # vanishes on the equator
    et = -g * np.cos(ph)
    ep = (DRIVES[case](th) / s + c * x) * np.sin(ph)
    er = (s / (2 * x)) * g * np.cos(ph)
    return er, et, ep


def potentials(case, th, ph):
    phi = DRIVES[case](th) * np.cos(ph)
    psi = (1.0 if case == "symmetric" else psi_amplitude(case)) * np.sin(th) * np.sin(ph)
    return V0 * phi, V0 * psi


def dipole_direction(th):
    """(B_r, B_theta) of the dipole up to a radial factor."""
    return 2 * np.cos(th), np.sin(th)


# --- Checks of admissibility --------------------------------------------------------


def surface_ops(fun, th, ph, h=1e-5):
    """Surface divergence and curl (unit sphere) of a tangential field (a_theta, a_phi)."""
    def comp(t, p):
        return fun(t, p)

    at_p, ap_p = comp(th + h, ph)
    at_m, ap_m = comp(th - h, ph)
    sp, sm = np.sin(th + h), np.sin(th - h)
    s = np.sin(th)
    d_th_sin_at = (sp * at_p - sm * at_m) / (2 * h)
    d_th_sin_ap = (sp * ap_p - sm * ap_m) / (2 * h)
    at_q, ap_q = comp(th, ph + h)
    at_n, ap_n = comp(th, ph - h)
    d_ph_ap = (ap_q - ap_n) / (2 * h)
    d_ph_at = (at_q - at_n) / (2 * h)
    div = (d_th_sin_at + d_ph_ap) / s
    curl = (d_th_sin_ap - d_ph_at) / s
    return div, curl


def admissibility(case, n=2000, seed=5):
    rng = np.random.default_rng(seed)
    th = np.arccos(rng.uniform(-0.999, 0.999, n))
    ph = rng.uniform(0, 2 * np.pi, n)
    er, et, ep = upper_field(case, th, ph)
    Br, Bt = dipole_direction(th)
    ideal = np.max(np.abs(er * Br + et * Bt) / np.sqrt(er**2 + et**2 + ep**2 + 1e-30) / np.hypot(Br, Bt))
    # Surface Helmholtz parts of E_t (unit sphere, V0 units): div E_t = -Lap Phi, curl E_t = Lap Psi.
    div, curl = surface_ops(lambda t, p: upper_field(case, t, p)[1:], th, ph)
    lap = lambda f: surface_ops(lambda t, p: _grad(f, t, p), th, ph)[0]
    lap_phi = lap(lambda t, p: potentials(case, t, p)[0] / V0)
    lap_psi = lap(lambda t, p: potentials(case, t, p)[1] / V0)
    grad_part = np.max(np.abs(div + lap_phi)) / np.max(np.abs(lap_phi))
    rot_part = np.max(np.abs(curl - lap_psi)) / max(np.max(np.abs(lap_psi)), np.max(np.abs(lap_phi)))
    # Grazing: E_theta and the total trace on the equator.
    phs = np.linspace(0, 2 * np.pi, 33)
    graz = np.max(np.abs(upper_field(case, np.full_like(phs, np.pi / 2), phs)[1]))
    # Regularity at the poles: Cartesian tangential components independent of phi.
    pole = []
    for th0 in (1e-7, np.pi - 1e-7):
        er0, et0, ep0 = upper_field(case, np.full_like(phs, th0), phs)
        cx = et0 * np.cos(th0) * np.cos(phs) - ep0 * np.sin(phs)
        cy = et0 * np.cos(th0) * np.sin(phs) + ep0 * np.cos(phs)
        pole.append(float(np.ptp(cx) + np.ptp(cy)))
    return {
        "max |E.B0|/(|E||B0|)": float(ideal),
        "gradient part of E_t vs -grad Phi (rel)": float(grad_part),
        "rotational part of E_t vs n x grad Psi (rel)": float(rot_part),
        "max |E_theta| on the equator": float(graz),
        "pole single-valuedness (spread of Cartesian components)": pole,
    }


def _grad(f, t, p, h=1e-5):
    """Surface gradient (unit sphere) of a scalar: (d_theta f, d_phi f / sin theta)."""
    return ((f(t + h, p) - f(t - h, p)) / (2 * h), (f(t, p + h) - f(t, p - h)) / (2 * h * np.sin(t)))


# --- Dual energy -------------------------------------------------------------------------


def angular_forms(case, n_x=80, n_ph=96, h=1e-6):
    """Angular inner products for curl(f(r) E_M) = (f A + (r f)' B) / r."""
    xg, wx = LEG.leggauss(n_x)
    th = np.arccos(xg)
    ph = 2 * np.pi * np.arange(n_ph) / n_ph
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    W = (wx[:, None] * np.full(n_ph, 2 * np.pi / n_ph)[None, :])
    er, et, ep = upper_field(case, TH, PH)
    s = np.sin(TH)
    d = lambda F, dt, dp: (F(TH + dt, PH + dp) - F(TH - dt, PH - dp)) / (2 * (dt + dp))
    e = lambda i: (lambda t, p: upper_field(case, t, p)[i])
    A_r = (d(lambda t, p: np.sin(t) * e(2)(t, p), h, 0) - d(e(1), 0, h)) / s
    A_t = d(e(0), 0, h) / s
    A_p = -d(e(0), h, 0)
    B = (np.zeros_like(er), -ep, et)
    A = (A_r, A_t, A_p)
    ip = lambda U, Vv: float(np.sum(W * sum(u * v for u, v in zip(U, Vv))))
    return ip(A, A), ip(A, B), ip(B, B)


def gap_energy(forms, f, df, n_r=400):
    """(1/2 mu0) int |curl E|^2 dV for E = f(r) E_M, E_M in units of V0/R_M (real field)."""
    aa, ab, bb = forms
    r, wr = LEG.leggauss(n_r)
    r = 0.5 * (R_M - R_I) * r + 0.5 * (R_M + R_I)
    wr = 0.5 * (R_M - R_I) * wr
    F, a = f(r), f(r) + r * df(r)  # a = (r f)'
    integrand = aa * F**2 + 2 * ab * F * a + bb * a**2
    return (V0 / R_M) ** 2 / (2 * MU0) * np.sum(wr * integrand)


def exterior_energy(c=1.0):
    """Decaying field with normal trace -Lap_S Psi = 2 V0 c sin(theta) sin(phi) / R_M^2 (l = 1)."""
    return 4 * np.pi * (c * V0) ** 2 / (3 * MU0 * R_M)


def closed_form_symmetric(n_r=400):
    """Hand-derived gap energy for the symmetric drive and linear f."""
    r, wr = LEG.leggauss(n_r)
    r = 0.5 * (R_M - R_I) * r + 0.5 * (R_M + R_I)
    wr = 0.5 * (R_M - R_I) * wr
    f = (r - R_I) / (R_M - R_I)
    a = (2 * r - R_I) / (R_M - R_I)
    G = 16 / 3 * f**2 + 2 / 3 * (f + 2 * a) ** 2 + 8 / 5 * (a + f) ** 2 - 8 / 3 * f * (a + f) + 2 * f**2
    return np.pi * V0**2 / (2 * MU0 * R_M**2) * np.sum(wr * G)


def optimal_profile(forms, degree=12, n_r=400):
    """Minimize the gap energy over polynomial f with f(R_I) = 0, f(R_M) = 1."""
    aa, ab, bb = forms
    r, wr = LEG.leggauss(n_r)
    y = r
    r = 0.5 * (R_M - R_I) * y + 0.5 * (R_M + R_I)
    wr = 0.5 * (R_M - R_I) * wr
    dy = 2.0 / (R_M - R_I)
    lin, dlin = 0.5 * (1 + y), 0.5 * dy * np.ones_like(y)
    bub = [(1 - y**2) * LEG.legval(y, np.eye(degree)[k]) for k in range(degree)]
    dbub = [dy * (-2 * y * LEG.legval(y, np.eye(degree)[k]) + (1 - y**2) * LEG.legval(y, LEG.legder(np.eye(degree)[k])))
            for k in range(degree)]
    def form(f1, d1, f2, d2):
        a1, a2 = f1 + r * d1, f2 + r * d2
        return np.sum(wr * (aa * f1 * f2 + ab * (f1 * a2 + a1 * f2) + bb * a1 * a2))
    K = np.array([[form(bub[i], dbub[i], bub[j], dbub[j]) for j in range(degree)] for i in range(degree)])
    b = np.array([form(bub[i], dbub[i], lin, dlin) for i in range(degree)])
    c = np.linalg.solve(K, -b)
    best = form(lin, dlin, lin, dlin) + 2 * b @ c + c @ K @ c
    return (V0 / R_M) ** 2 / (2 * MU0) * best


def optimized_dual(case, L=8, n_rad=8, n_x=96, n_ph=64, n_r=200):
    """Optimized separable dual: E = sum_j g_j(r) E_a(theta, phi), minimized over coefficients.

    Angular fields come from potential pairs Phi = sum alpha_l P_l^1 cos(phi) and
    Psi = sum beta_l P_l^1 sin(phi), l = 1..L, constrained so that E_theta vanishes
    on the equator (E_r is then regular). Radial functions g_j = ((r-R_I)/(R_M-R_I))
    times Legendre polynomials, so E vanishes on R_I. The gradient part of the
    upper trace is constrained to equal -grad delta Phi (delta Phi projected on
    degrees <= L); the rotational part is free. Returns the minimum of
    (1/2)||d||_H^2 (gap plus decaying exterior), an upper bound on the exact
    switch-rate energy for the projected drive.
    """
    from experiments.gap.upper_load_dipole import legendre_norm

    xg, wx = LEG.leggauss(n_x)
    th = np.arccos(xg)
    P0, dP0 = legendre_norm(L, 1, np.array([0.0]))
    # Constraint on (alpha, beta): d_theta Phi + Psi/sin(theta) = 0 on the equator, i.e.
    # sum alpha_l (-dP_l/dx)(0) + beta_l P_l(0) = 0.
    crow = np.r_[-dP0[:, 0], P0[:, 0]]
    _, _, Vt = np.linalg.svd(crow[None, :])
    Zang = Vt[1:].T  # (2L, 2L-1)
    na = Zang.shape[1]

    def profiles(t):
        """theta-profiles of every angular field: (er, et, ep) amplitudes of cos, cos, sin."""
        P, dP = legendre_norm(L, 1, np.cos(t))
        dth = -np.sin(t)[None, :] * dP
        s_, x_ = np.sin(t), np.cos(t)
        al, be = Zang[:L, :], Zang[L:, :]
        Fp, dFp = al.T @ P, al.T @ dth
        Gp, dGp = be.T @ P, be.T @ dth
        et = -(dFp + Gp / s_)  # times cos(phi)
        ep = Fp / s_ + dGp  # times sin(phi)
        er = -(s_ / (2 * x_)) * et  # times cos(phi)
        return er, et, ep

    h = 1e-6
    er, et, ep = profiles(th)
    erp, etp, epp = profiles(th + h)
    erm, etm, epm = profiles(th - h)
    s = np.sin(th)
    d_s_ep = (np.sin(th + h) * epp - np.sin(th - h) * epm) / (2 * h)  # d_theta(sin * ep)
    d_er = (erp - erm) / (2 * h)
    # With er, et ~ cos(phi), ep ~ sin(phi): d_phi et = -et sin(phi), d_phi er = -er sin(phi).
    # A = ((d_th(s ep) + et)/s) sin(phi) r-hat + (-er/s) sin(phi) theta-hat + (-d_th er) cos(phi) phi-hat
    # B = (0, -ep sin(phi), et cos(phi)).
    A_r = (d_s_ep + et) / s  # x sin(phi)
    A_t = -er / s  # x sin(phi)
    A_p = -d_er  # x cos(phi)
    B_t = -ep  # x sin(phi)
    B_p = et  # x cos(phi)
    wq = wx * np.pi  # integral of sin^2 or cos^2 over phi is pi
    AA = (A_r * wq) @ A_r.T + (A_t * wq) @ A_t.T + (A_p * wq) @ A_p.T
    ABm = (A_t * wq) @ B_t.T + (A_p * wq) @ B_p.T
    BB = (B_t * wq) @ B_t.T + (B_p * wq) @ B_p.T
    P = legendre_norm(L, 1, xg)[0]
    # Radial basis and integrals.
    y, wy = LEG.leggauss(n_r)
    r = 0.5 * (R_M - R_I) * y + 0.5 * (R_M + R_I)
    wr = 0.5 * (R_M - R_I) * wy
    u = (r - R_I) / (R_M - R_I)
    du = 1.0 / (R_M - R_I)
    g = np.array([u * LEG.legval(2 * u - 1, np.eye(n_rad)[j]) for j in range(n_rad)])
    dg = np.array([du * LEG.legval(2 * u - 1, np.eye(n_rad)[j])
                   + u * 2 * du * LEG.legval(2 * u - 1, LEG.legder(np.eye(n_rad)[j])) for j in range(n_rad)])
    a_ = g + r * dg  # (r g)'
    Rgg = (g * wr) @ g.T
    Rga = (g * wr) @ a_.T
    Raa = (a_ * wr) @ a_.T
    K = (np.kron(Rgg, AA) + np.kron(Rga, ABm) + np.kron(Rga.T, ABm.T) + np.kron(Raa, BB))
    K *= (V0 / R_M) ** 2 / (2 * MU0)
    # Upper values: g_j(R_M) = P_j(1) = 1.
    gM = np.ones(n_rad)
    # Exterior energy: Psi_M = sum_j gM_j sum_a c_ja Psi_a; q_l = l(l+1) Psi_l / R_M^2 (orthonormal P_l^1 sin).
    ell = np.arange(1, L + 1)
    Bpsi = Zang[L:, :]  # beta coefficients of each angular field
    # Real field Psi(theta) sin(phi): orthonormal sphere functions are P_l^1 sin(phi)/sqrt(pi).
    Mext = (R_M**3 / (2 * MU0)) * np.diag((ell * (ell + 1) / R_M**2) ** 2 / (ell + 1) * np.pi) * (V0**2)
    Ka = Bpsi.T @ Mext @ Bpsi  # (na, na)
    K += np.kron(np.outer(gM, gM), Ka)
    # Trace constraint: sum_j gM_j sum_a c_ja alpha_a,l = delta Phi_l / V0.
    Fdrive = DRIVES[case](th)
    Fl = (P * wx) @ Fdrive  # projection on orthonormal P_l^1 in x
    Calpha = Zang[:L, :]  # (L, na)
    C = np.kron(gM[None, :], Calpha)  # (L, n_rad*na)
    # Minimize c^T K c subject to C c = Fl: particular solution plus null space of C,
    # then a symmetric pseudo-inverse (K may be singular on combinations with no curl).
    c_p = np.linalg.lstsq(C, Fl, rcond=None)[0]
    _, sv, Vt = np.linalg.svd(C)
    N = Vt[np.sum(sv > 1e-12 * sv.max()):].T
    Kr = N.T @ K @ N
    ev, U = np.linalg.eigh(0.5 * (Kr + Kr.T))
    keep = ev > 1e-12 * ev.max()
    rhs = N.T @ K @ c_p
    z = -U[:, keep] @ ((U[:, keep].T @ rhs) / ev[keep])
    c = c_p + N @ z
    resid = float(np.linalg.norm(C @ c - Fl) / max(np.linalg.norm(Fl), 1e-30))
    proj_err = float(np.sqrt(max(np.sum(wx * Fdrive**2) - np.sum(Fl**2), 0.0) / np.sum(wx * Fdrive**2)))
    return float(c @ K @ c), resid, proj_err


def _dphi(F, PH):
    """d/dphi of a field that is A(theta) cos(phi) or A(theta) sin(phi) on the grid."""
    c, s = np.cos(PH), np.sin(PH)
    # Recover amplitudes by projection onto cos and sin (fields here are single-harmonic in phi).
    n = PH.shape[1]
    ac = 2.0 / n * np.sum(F * c, axis=1, keepdims=True)
    as_ = 2.0 / n * np.sum(F * s, axis=1, keepdims=True)
    return -ac * s + as_ * c


def primal_comparison(cases=("symmetric", "asymmetric", "compatible_curved"), sizes=(16, 32, 64)):
    """Stage A primal (tau cap basis) for the same drives: real-field energy and the total
    tangential trace d_theta Phi + d_phi Psi_M / sin(theta) near the grazing circle."""
    from experiments.gap import dipole_reference as D

    xs = np.array([-0.3, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.3])
    out = {"x": xs.tolist()}
    for case in cases:
        F = DRIVES[case]
        dphi = lambda x, F=F: V0 * F(np.arccos(np.clip(x, -1, 1)))  # complex amplitude of exp(i phi)
        rows = []
        for n in sizes:
            res = D.solve_switch(D.Basis(1, 4, n, l_eq=80, cap_variable="tau"), dphi, n_r=80, n_x=64, l_max=80)
            _, dpsi = D.observer(res, xs)
            th = np.arccos(xs)
            dth_phi = V0 * _dF(case, th)
            total = dth_phi + dpsi.real / np.sin(th)
            rows.append({"n": n, "U_real": float(res["U"] / 2), "total_trace": total.tolist(),
                         "cond_scaled": float(res["cond_scaled"])})
        out[case] = rows
    return out


def main():
    out = {}
    lin = lambda r: (r - R_I) / (R_M - R_I)
    dlin = lambda r: np.full_like(r, 1.0 / (R_M - R_I))
    for case in DRIVES:
        forms = angular_forms(case)
        gap_lin = gap_energy(forms, lin, dlin)
        gap_opt = optimal_profile(forms)
        ext = exterior_energy(1.0 if case == "symmetric" else psi_amplitude(case))
        row = {
            "admissibility": admissibility(case),
            "gap_energy_linear_profile": gap_lin,
            "gap_energy_optimal_profile": gap_opt,
            "exterior_energy": ext,
            "dual_bound_linear": gap_lin + ext,
            "dual_bound_optimal_profile": gap_opt + ext,
        }
        if case == "symmetric":
            cf = closed_form_symmetric()
            row["gap_energy_closed_form"] = cf
            row["closed_form_vs_quadrature"] = abs(cf - gap_lin) / cf
        if case != "cap_away":  # polynomial drives are represented exactly by degree <= 4
            row["separable_dual_bound"] = {
                f"L={L}": optimized_dual(case, L=L, n_rad=min(L, 16))[0] for L in (8, 16, 24)
            }
        out[case] = row
    out["primal"] = primal_comparison()
    path = Path("experiments/gap/results/explicit_lift_2026-12-07.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
