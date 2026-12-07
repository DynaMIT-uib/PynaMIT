"""Dipole upper load: constrained spherical harmonics versus footprint bases.

For a dipole the Alfvén load on the upper sphere separates by azimuthal
order m. With x = cos(theta) on R_M (taken as 1) and uniform Sigma_A = 1,

    a_A(f, g) = N_m int_{-1}^{1} [ w(x) f' g' + m^2 v(x) f g ] dx,
    w(x) = (1 - x^2) sqrt(1 + 3 x^2) / (2 |x|),
    v(x) = 2 |x| / ((1 - x^2) sqrt(1 + 3 x^2)),

with N_0 = 2 pi and N_m = pi for m >= 1. The 1/|x| in w is the along-field
term (a.grad phi)^2/|c| of the tensor load; the grazing circle is x = 0.
The load problem is a_A(f, g) = <j, g> = N_m int j g dx for all g, and the
load energy is E = <j, R_A j> = a_A(f, f).

The upper current comes from field-aligned currents, j = |c| alpha with
|c| = 2|x|/sqrt(1+3x^2). The amplitude alpha is smooth in the footprint
coordinate of each branch. In the signed label s = x|x|, which is a smooth
function of the footprint colatitude on each branch,
alpha = (1-|s|)^(m/2) beta(s).

Bases for the load potential f:

* ``sh``: orthonormal associated Legendre functions P_l^m(x), l <= L. This
  is inadmissible: for l - m odd, f'(0) != 0 and the stiffness diverges.
* ``sh_constrained``: the same span restricted to f'(0) = 0, the dipole form
  of a.grad_S f = 0 on the grazing circle (orthonormal null-space basis).
* ``sh_constrained_kink1``: the constrained span plus one label-smooth kink
  function x|x| (1-x^2)^(m/2), which carries load flux across the grazing
  circle. More kink functions improve accuracy little and ruin conditioning.
* ``footprint``: on each branch, (1-|s|)^(m/2) times Legendre polynomials in
  |s|, continuous across the grazing circle (smooth functions on the two
  footprint caps, glued at the separatrix footprint).
* ``footprint_p1``: piecewise linear in footprint colatitude on each cap,
  glued at the rim.

Sources (beta): ``symmetric`` (even in s: no load flux across the
grazing circle), ``antisymmetric`` (odd in s: load flux across it) and
``generic`` (a branch jump in amplitude and an offset).

"Load flux across the grazing circle" is surface current of the reduced
exterior load, redistributing current between the northern and southern
branches of the upper sphere. For m = 0 it equals the north-south imbalance
of the upper-connected currents. It is not plasma current crossing the
separatrix: inside the gap the current stays field-aligned.

Reference: for m = 0 the closed form E = N_0 int I(s)^2 / W(s) ds, where
W = (1-|s|) sqrt(1+3|s|) and I is the cumulative upper current. For m >= 1,
the footprint basis at the highest degree, checked by self-convergence.

Run from the repository root::

    python -m experiments.gap.upper_load_dipole
"""

import json
import time
from math import lgamma
from pathlib import Path

import numpy as np

RHO = 6500e3 / 9567.15e3  # R_I / R_M, sets the footprint map
THETA_SEP = np.arcsin(np.sqrt(RHO))  # separatrix footprint colatitude


def gauss01(n):
    t, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (t + 1.0), 0.5 * w


def norm_factor(m):
    return 2 * np.pi if m == 0 else np.pi


# --- Sources ---------------------------------------------------------------


def beta(kind, s):
    if kind == "symmetric":
        return np.exp(-6 * s**2) * np.cos(2 * s)
    if kind == "antisymmetric":
        return s * np.exp(-6 * s**2)
    if kind == "generic":
        return (1 + 0.5 * np.sign(s)) * np.exp(-6 * (np.abs(s) - 0.2) ** 2)
    raise ValueError(kind)


def make_alpha(kind, m):
    """Amplitude alpha(s); for m = 0 a smooth even term enforces zero net current."""
    base = lambda s: (1 - np.abs(s)) ** (m / 2) * beta(kind, s)
    if m > 0:
        return base
    t, w = gauss01(400)
    num = sum(np.sum(w * base(sg * t) / np.sqrt(1 + 3 * t)) for sg in (1, -1))
    den = sum(np.sum(w * (1 - t**2) / np.sqrt(1 + 3 * t)) for _ in (1, -1))
    kappa = num / den
    return lambda s: base(s) - kappa * (1 - s**2)


def reference_m0(alpha, n=400, n_inner=200):
    """Exact load energy for m = 0: N_0 int I(s)^2 / W(s) ds."""
    t, wt = gauss01(n)
    s_nodes = np.concatenate([-t[::-1], t])
    s_w = np.concatenate([wt[::-1], wt])
    g = lambda s: alpha(s) / np.sqrt(1 + 3 * np.abs(s))
    ti, wi = np.polynomial.legendre.leggauss(n_inner)
    I = np.empty_like(s_nodes)
    for q, sq in enumerate(s_nodes):
        a, b = -1.0, min(sq, 0.0)
        total = 0.5 * (b - a) * np.sum(wi * g(0.5 * (b - a) * ti + 0.5 * (a + b)))
        if sq > 0:
            total += 0.5 * sq * np.sum(wi * g(0.5 * sq * (ti + 1)))
        I[q] = total
    W = (1 - np.abs(s_nodes)) * np.sqrt(1 + 3 * np.abs(s_nodes))
    return float(norm_factor(0) * np.sum(s_w * I**2 / W))


# --- Spherical harmonic bases ------------------------------------------------


def legendre_norm(L, m, x):
    """Orthonormal associated Legendre functions on [-1, 1], l = m..L, and d/dx."""
    n = L - m + 1
    P = np.zeros((n, x.size))
    logc = 0.5 * (np.log(2 * m + 1) - np.log(2.0) - lgamma(2 * m + 1)) + sum(
        np.log(2 * k - 1.0) for k in range(1, m + 1)
    )
    P[0] = np.exp(logc) * (1 - x**2) ** (m / 2)
    if n > 1:
        P[1] = np.sqrt(2 * m + 3) * x * P[0]
    for i in range(2, n):
        l = m + i
        a = np.sqrt((4 * l * l - 1) / (l * l - m * m))
        a_prev = np.sqrt((4 * (l - 1) ** 2 - 1) / ((l - 1) ** 2 - m * m))
        P[i] = a * (x * P[i - 1] - P[i - 2] / a_prev)
    dP = np.zeros_like(P)
    for i in range(n):
        l = m + i
        b = np.sqrt((2 * l + 1) * (l * l - m * m) / (2 * l - 1)) if l > m else 0.0
        prev = P[i - 1] if i > 0 else 0.0
        dP[i] = (-l * x * P[i] + b * prev) / (1 - x**2)
    return P, dP


def x_nodes(n):
    t, w = gauss01(n)
    return np.concatenate([-t[::-1], t]), np.concatenate([w[::-1], w])


def kink_functions(K, m, x):
    """Label-smooth kink functions x|x| x^(2k) (1-x^2)^(m/2), k < K, and d/dx."""
    sg, ax, om = np.sign(x), np.abs(x), 1 - x**2
    E = np.array([sg * ax ** (2 * k + 2) * om ** (m / 2) for k in range(K)])
    dE = np.array(
        [ax ** (2 * k + 1) * om ** (m / 2 - 1) * ((2 * k + 2) * om - m * x**2) for k in range(K)]
    )
    return E.reshape(K, x.size), dE.reshape(K, x.size)


def solve_sh(m, alpha, L, constrained=True, nq=800, cutoff=0.0, enrich=0):
    """Galerkin load energy in (constrained) spherical harmonics.

    ``enrich`` adds that many label-smooth kink functions at the grazing circle.
    """
    x, wq = x_nodes(nq)
    if cutoff > 0:
        keep = np.abs(x) > cutoff
        x, wq = x[keep], wq[keep]
    P, dP = legendre_norm(L, m, x)
    if m == 0:
        P, dP = P[1:], dP[1:]  # gauge: drop the constant
    if constrained:
        P0, dP0 = legendre_norm(L, m, np.array([0.0]))
        d = dP0[1:, 0] if m == 0 else dP0[:, 0]
        _, _, Vt = np.linalg.svd(d[None, :])
        Q = Vt[1:].T  # orthonormal basis of {c : d.c = 0}
        P, dP = Q.T @ P, Q.T @ dP
    if enrich:
        E, dE = kink_functions(enrich, m, x)
        P, dP = np.vstack([P, E]), np.vstack([dP, dE])
    ax = np.abs(x)
    w = (1 - x**2) * np.sqrt(1 + 3 * x**2) / (2 * ax)
    v = 2 * ax / ((1 - x**2) * np.sqrt(1 + 3 * x**2))
    N = norm_factor(m)
    K = N * ((dP * (wq * w)) @ dP.T + m * m * (P * (wq * v)) @ P.T)
    j = 2 * ax / np.sqrt(1 + 3 * x**2) * alpha(x * ax)
    r = N * (P * wq) @ j
    c = np.linalg.solve(K, r)
    ev = np.linalg.eigvalsh(K)
    return float(r @ c), float(ev[-1] / ev[0]), K.shape[0]


# --- Footprint bases ------------------------------------------------------------


def legendre01(N, t):
    """Orthonormal Legendre polynomials on [0, 1] and their derivatives."""
    y = 2 * t - 1
    Pl = np.zeros((N + 1, t.size))
    dPl = np.zeros_like(Pl)
    Pl[0] = 1.0
    if N >= 1:
        Pl[1] = y
        dPl[1] = 1.0
    for k in range(2, N + 1):
        Pl[k] = ((2 * k - 1) * y * Pl[k - 1] - (k - 1) * Pl[k - 2]) / k
        dPl[k] = dPl[k - 2] + (2 * k - 1) * Pl[k - 1]
    scale = np.sqrt(2 * np.arange(N + 1) + 1.0)[:, None]
    return scale * Pl, 2 * scale * dPl  # d/dt = 2 d/dy


def solve_footprint(m, alpha, N, nq=400):
    """Galerkin load energy with branch-wise polynomials in t = |s|."""
    t, wq = gauss01(nq)
    ell, dell = legendre01(N, t)
    sq = np.sqrt(1 + 3 * t)
    if m == 0:
        Kb = (dell * (wq * (1 - t) * sq)) @ dell.T
    else:
        g = -(m / 2) * ell + (1 - t) * dell  # (1-t)^(1-m/2) d/dt[(1-t)^(m/2) ell]
        Kb = (g * (wq * sq * (1 - t) ** (m - 1))) @ g.T + m * m * (
            ell * (wq * (1 - t) ** (m - 1) / sq)
        ) @ ell.T
    Nf = norm_factor(m)
    n1 = N + 1
    K = Nf * np.block([[Kb, np.zeros_like(Kb)], [np.zeros_like(Kb), Kb]])
    phi = (1 - t) ** (m / 2) * ell
    r = Nf * np.concatenate(
        [(phi * wq) @ (alpha(t) / sq), (phi * wq) @ (alpha(-t) / sq)]
    )
    e0, _ = legendre01(N, np.array([0.0]))
    rows = [np.concatenate([e0[:, 0], -e0[:, 0]])]  # continuity at the grazing circle
    if m == 0:
        e1, _ = legendre01(N, np.array([1.0]))
        rows.append(np.concatenate([e1[:, 0], np.zeros(n1)]))  # gauge at the north pole
    _, _, Vt = np.linalg.svd(np.array(rows))
    Z = Vt[len(rows):].T
    Kc, rc = Z.T @ K @ Z, Z.T @ r
    c = np.linalg.solve(Kc, rc)
    ev = np.linalg.eigvalsh(Kc)
    return float(rc @ c), float(ev[-1] / ev[0]), Kc.shape[0]


def solve_footprint_p1(m, alpha, n, ng=4):
    """Piecewise linear in footprint colatitude on each cap, glued at the rim."""
    nodes = np.linspace(0.0, THETA_SEP, n + 1)  # pole .. rim
    gx, gw = np.polynomial.legendre.leggauss(ng)
    Nf = norm_factor(m)
    # DOF layout: N cap nodes 0..n (n = rim, shared), S cap nodes 0..n-1, rim shared.
    ndof = 2 * n + 1
    K = np.zeros((ndof, ndof))
    r = np.zeros(ndof)

    def dof(branch, i):
        return i if branch == 0 else (n if i == n else n + 1 + i)

    for branch, sign in ((0, 1.0), (1, -1.0)):
        for e in range(n):
            a, b = nodes[e], nodes[e + 1]
            th = 0.5 * (b - a) * gx + 0.5 * (a + b)
            wt = 0.5 * (b - a) * gw
            t = 1 - np.sin(th) ** 2 / RHO
            jac = np.sin(2 * th) / RHO  # |dt/dtheta|
            W = (1 - t) * np.sqrt(1 + 3 * t)
            V = 1 / ((1 - t) * np.sqrt(1 + 3 * t))
            hat = np.array([(b - th) / (b - a), (th - a) / (b - a)])
            dhat = np.array([-1.0, 1.0])[:, None] / (b - a) * np.ones_like(th)
            Ke = (dhat * (wt * W / jac)) @ dhat.T + m * m * (hat * (wt * V * jac)) @ hat.T
            re = (hat * (wt * jac / np.sqrt(1 + 3 * t))) @ alpha(sign * t)
            idx = [dof(branch, e), dof(branch, e + 1)]
            for p in range(2):
                r[idx[p]] += Nf * re[p]
                for q in range(2):
                    K[idx[p], idx[q]] += Nf * Ke[p, q]
    fixed = [dof(0, 0)] if m == 0 else [dof(0, 0), dof(1, 0)]  # gauge, or pole zeros
    free = np.setdiff1d(np.arange(ndof), fixed)
    Kc, rc = K[np.ix_(free, free)], r[free]
    c = np.linalg.solve(Kc, rc)
    ev = np.linalg.eigvalsh(Kc)
    return float(rc @ c), float(ev[-1] / ev[0]), Kc.shape[0]


# --- Study --------------------------------------------------------------------------


def timed(fn, *args, repeat=3, **kw):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(*args, **kw)
        best = min(best, time.perf_counter() - t0)
    return out, best


def unconstrained_divergence():
    """Unconstrained SH: the l = 1, m = 0 stiffness entry grows like log(1/cutoff)."""
    rows = []
    for cut in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        # integrate w P1'^2 on cut < |x| < 1 with a graded rule per side (P1' is constant)
        t = np.geomspace(cut, 1.0 - 1e-12, 200001)
        w = (1 - t**2) * np.sqrt(1 + 3 * t**2) / (2 * t)
        entry = 2 * norm_factor(0) * 1.5 * np.trapezoid(w, t)  # P1 = sqrt(3/2) x
        rows.append({"cutoff": cut, "K_11": float(entry)})
    # and the Galerkin energy does not settle as the x-quadrature is refined
    alpha = make_alpha("antisymmetric", 0)
    energies = [solve_sh(0, alpha, 16, constrained=False, nq=nq)[0] for nq in (50, 200, 800, 3200)]
    return {"stiffness_entry": rows, "energy_vs_quadrature_nq_50_200_800_3200": energies}


def main():
    out = {"unconstrained_sh": unconstrained_divergence(), "cases": {}}
    for m in (0, 1, 2):
        for kind in ("symmetric", "antisymmetric", "generic"):
            alpha = make_alpha(kind, m)
            if m == 0:
                E = reference_m0(alpha)
                ref_note = "closed form"
            else:
                E = solve_footprint(m, alpha, 96, nq=600)[0]
                E80 = solve_footprint(m, alpha, 80, nq=600)[0]
                ref_note = f"footprint N=96; N=80 differs by {abs(E - E80) / E:.1e}"
            rows = []
            for L in (8, 16, 32, 64, 128):
                (Eh, cond, ndof), dt = timed(solve_sh, m, alpha, L + m)
                rows.append({"basis": "sh_constrained", "size": L, "dof": ndof,
                             "rel_err": abs(E - Eh) / E, "cond": cond, "seconds": dt})
            for L in (8, 16, 32, 64):
                (Eh, cond, ndof), dt = timed(solve_sh, m, alpha, L + m, enrich=1)
                rows.append({"basis": "sh_constrained_kink1", "size": L, "dof": ndof,
                             "rel_err": abs(E - Eh) / E, "cond": cond, "seconds": dt})
            for Nb in (2, 4, 8, 16, 32):
                (Eh, cond, ndof), dt = timed(solve_footprint, m, alpha, Nb)
                rows.append({"basis": "footprint", "size": Nb, "dof": ndof,
                             "rel_err": abs(E - Eh) / E, "cond": cond, "seconds": dt})
            for n in (16, 32, 64, 128, 256, 512):
                (Eh, cond, ndof), dt = timed(solve_footprint_p1, m, alpha, n, repeat=1)
                rows.append({"basis": "footprint_p1", "size": n, "dof": ndof,
                             "rel_err": abs(E - Eh) / E, "cond": cond, "seconds": dt})
            out["cases"][f"m={m} {kind}"] = {"E_ref": E, "reference": ref_note, "rows": rows}
    out["finite_grazing_sources"] = study_finite_grazing()
    path = Path("experiments/gap/results/upper_load_dipole_2026-12-07.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["unconstrained_sh"], indent=1))
    for key, case in out["cases"].items():
        print(f"\n{key}: E_ref = {case['E_ref']:.10e} ({case['reference']})")
        for row in case["rows"]:
            print(f"  {row['basis']:15s} size {row['size']:4d} dof {row['dof']:4d} "
                  f"rel_err {row['rel_err']:.2e} cond {row['cond']:.1e} t {row['seconds']*1e3:.1f} ms")



# --- Upper currents that stay finite at grazing ---------------------------------------
#
# The exact switch rate (experiments/gap/dipole_reference.py) has FAC amplitudes
# alpha ~ 1/tau next to the separatrix, tau = |x| being the crossing cosine, so the
# upper current j = |c| alpha stays finite at the grazing circle. For such sources the
# natural load basis is polynomial in tau on each branch (one-sided), glued at grazing,
# with dF/dtau = 0 at the rim for finite load energy. Polynomials in t = tau^2 converge
# only algebraically for them.


def finite_grazing_source(m):
    """Upper current smooth in x on each branch and nonzero at grazing (zero mean for m = 0)."""
    raw = lambda x: (1 - x**2) ** (m / 2) * np.exp(-(((x - 0.2) / 0.35) ** 2))
    if m:
        return raw
    xs, ws = x_nodes(400)
    c = np.sum(ws * raw(xs)) / np.sum(ws * (1 - xs**2))
    return lambda x: raw(x) - c * (1 - x**2)


def reference_m0_x(j):
    """Exact m = 0 load energy N_0 int I(x)^2 / w(x) dx for a source given in x."""
    xs, ws = x_nodes(400)
    ti, wi = np.polynomial.legendre.leggauss(200)
    I = np.empty_like(xs)
    for q, xq in enumerate(xs):
        a, b = -1.0, min(xq, 0.0)
        tot = 0.5 * (b - a) * np.sum(wi * j(0.5 * (b - a) * ti + 0.5 * (a + b)))
        if xq > 0:
            tot += 0.5 * xq * np.sum(wi * j(0.5 * xq * (ti + 1)))
        I[q] = tot
    w = (1 - xs**2) * np.sqrt(1 + 3 * xs**2) / (2 * np.abs(xs))
    return float(norm_factor(0) * np.sum(ws * I**2 / w))


def solve_sh_source(m, j, L, enrich=0, nq=800):
    """Constrained harmonics (optionally with kink functions) for a source given in x."""
    x, wq = x_nodes(nq)
    P, dP = legendre_norm(L, m, x)
    if m == 0:
        P, dP = P[1:], dP[1:]
    P0, dP0 = legendre_norm(L, m, np.array([0.0]))
    d = dP0[1:, 0] if m == 0 else dP0[:, 0]
    _, _, Vt = np.linalg.svd(d[None, :])
    Q = Vt[1:].T
    P, dP = Q.T @ P, Q.T @ dP
    if enrich:
        E, dE = kink_functions(enrich, m, x)
        P, dP = np.vstack([P, E]), np.vstack([dP, dE])
    ax = np.abs(x)
    w = (1 - x**2) * np.sqrt(1 + 3 * x**2) / (2 * ax)
    v = 2 * ax / ((1 - x**2) * np.sqrt(1 + 3 * x**2))
    N = norm_factor(m)
    K = N * ((dP * (wq * w)) @ dP.T + m * m * (P * (wq * v)) @ P.T)
    r = N * (P * wq) @ j(x)
    return float(r @ np.linalg.solve(K, r))


def solve_branch_source(m, j, N, variable, nq=400):
    """Per-branch polynomials in t = tau^2 or in tau = |x|, glued at grazing.

    For ``variable="tau"`` the rim condition dF/dtau = 0 is imposed on each branch.
    """
    tau, wt = gauss01(nq)
    if variable == "t":
        ell, dell = legendre01(N, tau**2)
        dell = dell * 2 * tau
        e0, de0 = legendre01(N, np.array([0.0]))
    else:
        ell, dell = legendre01(N, tau)
        e0, de0 = legendre01(N, np.array([0.0]))
    fac = (1 - tau**2) ** (m / 2)
    dfac = -m * tau * (1 - tau**2) ** (m / 2 - 1) if m else 0 * tau
    F, dF = fac * ell, fac * dell + dfac * ell
    n1 = N + 1
    rows = [np.r_[e0[:, 0], -e0[:, 0]]]
    if variable == "tau":
        rows += [np.r_[de0[:, 0], np.zeros(n1)], np.r_[np.zeros(n1), de0[:, 0]]]
    if m == 0:
        e1, _ = legendre01(N, np.array([1.0]))
        rows.append(np.r_[e1[:, 0], np.zeros(n1)])
    _, _, Vt = np.linalg.svd(np.array(rows))
    Z = Vt[len(rows):].T
    zero = np.zeros_like(F)
    Fz = Z.T @ np.block([[F, zero], [zero, F]])
    dFz = Z.T @ np.block([[dF, zero], [zero, dF]])
    W, tt = np.r_[wt, wt], np.r_[tau, tau]
    w = (1 - tt**2) * np.sqrt(1 + 3 * tt**2) / (2 * tt)
    v = 2 * tt / ((1 - tt**2) * np.sqrt(1 + 3 * tt**2))
    Nf = norm_factor(m)
    K = Nf * ((dFz * (W * w)) @ dFz.T + m * m * (Fz * (W * v)) @ Fz.T)
    r = Nf * (Fz * W) @ np.r_[j(tau), j(-tau)]
    ev = np.linalg.eigvalsh(K)
    return float(r @ np.linalg.solve(K, r)), float(ev[-1] / ev[0])


def study_finite_grazing():
    out = {}
    for m in (0, 1, 2):
        j = finite_grazing_source(m)
        E = reference_m0_x(j) if m == 0 else solve_branch_source(m, j, 60, "tau")[0]
        rows = []
        for L in (16, 32, 64, 128):
            for K in (0, 1):
                Eh = solve_sh_source(m, j, L + m, enrich=K)
                rows.append({"basis": "sh_constrained" + ("_kink1" if K else ""), "size": L,
                             "rel_err": abs(E - Eh) / E})
        for Nb in (4, 8, 16, 24, 32):
            for var in ("t", "tau"):
                Eh, cond = solve_branch_source(m, j, Nb, var)
                rows.append({"basis": f"footprint_{var}", "size": Nb, "rel_err": abs(E - Eh) / E,
                             "cond": cond})
        out[f"m={m}"] = {"E_ref": E, "rows": rows}
    return out



if __name__ == "__main__":
    main()
