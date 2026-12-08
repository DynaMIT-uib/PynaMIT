"""Independent dipole reference for the frozen inductive-gap model.

Stage A: the instantaneous switch rate, H delta_y' = delta_s, one azimuthal
order m at a time (fields proportional to exp(i m phi)). The representation
is the frozen hybrid one (docs/source/inductive_gap_model.rst,
"Representation").

* FAC amplitudes on footprint domains. A field-aligned current
  J = alpha(L) exp(i m phi) B0 is constant along each dipole field line
  r = L sin^2(theta).

  * Closed band: polynomials in u = (L - R_I)/(R_M - R_I).
  * Caps: t = 1 - R_M/L, and tau = sqrt(t) is the cosine of the line's
    crossing of R_M. With ``cap_variable="tau"`` the current per unit tau
    is a polynomial: alpha = (1-t)^(m/2) P_k(2 tau - 1) / tau. With
    ``cap_variable="t"``, alpha = (1-t)^(m/2) P_k(2t - 1), which cannot
    represent the 1/tau behaviour of the exact switch rate next to the
    separatrix.

* Separatrix half-sheets J = A delta(L - R_M) exp(i m phi) B0 on the
  northern and southern halves of the separatrix. A half-sheet carries its
  current through R_M at the grazing circle.
* Ionospheric equivalent currents (m >= 1): divergence-free sheets on R_I,
  one per harmonic degree.
* Closure by curl-free sheets on R_I and R_M. These add no poloidal field
  and terminate the toroidal field, so they need no explicit basis.

H is the free-space magnetic energy of these currents, which is the model's
energy with the decaying continuation above R_M. Write the field as
b = curl(T r) + curl curl(P r) (Mie representation).

* Toroidal part. mu0 J_r = l(l+1) T / r on each shell, so the energy is
  mu0 int r^4 <J_r, (-Lap)^-1 J_r> dr. The inverse surface Laplacian is
  applied exactly with the Green function of the Legendre operator (m >= 1),
  or as 2 pi int F^2/(1-x^2) dx with F the cumulative current (m = 0).
  Sheets and branch discontinuities are exact; no harmonic truncation.
* Poloidal part (m >= 1). The toroidal current scalar is
  Q_l = r [rhat.curl J]_l / (l(l+1)), projected on orthonormal associated
  Legendre functions. The energy is
  sum_l l(l+1) mu0/(2l+1) int int r^2 r'^2 r_<^l r_>^(-l-1) Q_l(r) Q_l(r').

Quadrature. Radially, sigma = sqrt(1 - r/R_M) is the separatrix crossing
cosine on each shell; Gauss nodes in z with sigma = sigma_I z^2 cluster the
shells near R_M. On a shell, the upper-connected intervals use
x = +-sigma cosh(w), which makes the cap integrands smooth in w.

The switch drive is delta_s_i = -int_{R_M} conj(j_r,i) delta_Phi dS,
evaluated by footprint pull-back. The grazing observer is dPsi_M/dphi at
the equator, with Psi_M = R_M dP/dt on R_M.

Superseded for m >= 1 by ``dipole_reference_hp.py``. There the inner radial
integral of rho^l f over r' < r is a right-cumulative integral on pieces
where rho^l varies by at most e^3. Here it is the total minus a
cumulative integral, which loses precision for large l. Up to l_max = 80
the two agree to 3e-9 on this module's bases.

Run from the repository root::

    python -m experiments.gap.dipole_reference
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as LEG

from experiments.gap.axisymmetric_switch import energy_line_integral, separatrix_sheet_rate
from experiments.gap.upper_load_dipole import legendre_norm

MU0 = 4e-7 * np.pi
R_E = 6371.2e3
R_I = 6500e3
R_M = 9567.15e3
B_E = 3.0e-5  # dipole field at the surface equator (sign: outward in the north)
SIG_I = np.sqrt(1.0 - R_I / R_M)  # separatrix crossing cosine on R_I


# --- Quadrature -----------------------------------------------------------------


def cumulative_matrix(n):
    """(S @ f)[k] = int_{-1}^{x_k} f for f sampled at n Gauss nodes on [-1, 1]."""
    x, w = LEG.leggauss(n)
    V = LEG.legvander(x, n - 1)
    to_coef = (V * w[:, None]).T * ((2 * np.arange(n) + 1) / 2.0)[:, None]
    A = np.zeros((n, n))
    for j in range(n):
        c = np.zeros(n)
        c[j] = 1.0
        A[:, j] = LEG.legval(x, LEG.legint(c, lbnd=-1))
    return A @ to_coef


class Rule:
    """Gauss rule on [-1, 1] with its cumulative matrix."""

    def __init__(self, n):
        self.y, self.w = LEG.leggauss(n)
        self.S = cumulative_matrix(n)


def part(rule, x_of, dxdp, p0, p1):
    """Nodes, weights and left-cumulative operator for x = x_of(p), p in [p0, p1]."""
    p = 0.5 * (p1 - p0) * rule.y + 0.5 * (p0 + p1)
    jac = dxdp(p)
    w = 0.5 * (p1 - p0) * rule.w * jac
    C = 0.5 * (p1 - p0) * rule.S * jac[None, :]
    return x_of(p), w, C


def shell_sigma(r):
    """Separatrix crossing cosine on the shell of radius r."""
    return np.sqrt(max(1.0 - r / R_M, 0.0))


def shell_parts(r, rule, s=None):
    """Four x-intervals of a shell: S upper, closed S, closed N, N upper (x increasing).

    Each part is (x, w, C, region, coordinate): region is "S", "C" or "N", and
    coordinate is t on the caps (computed without cancellation as
    sigma^2 sinh^2(w)/(1 - sigma^2)) or u on the closed band. Pass the
    crossing cosine s when it is known more accurately than 1 - r/R_M.
    """
    if s is None:
        s = shell_sigma(r)
    U = np.arccosh(1.0 / s)
    v = 0.5 * U * (rule.y + 1)
    t_cap = (s * np.sinh(v)) ** 2 / (1 - s**2)
    out = []
    xS, wS, CS = part(rule, lambda q: -s * np.cosh(U - q), lambda q: s * np.sinh(U - q), 0.0, U)
    out.append((xS, wS, CS, "S", t_cap[::-1]))
    for a, b in ((-s, 0.0), (0.0, s)):
        x, w, C = part(rule, lambda q: q, np.ones_like, a, b)
        u = (r / (1.0 - x**2) - R_I) / (R_M - R_I)
        out.append((x, w, C, "C", np.clip(u, 0.0, 1.0)))
    xN, wN, CN = part(rule, lambda q: s * np.cosh(q), lambda q: s * np.sinh(q), 0.0, U)
    out.append((xN, wN, CN, "N", t_cap))
    return s, out


def unit(k):
    c = np.zeros(k + 1)
    c[k] = 1.0
    return c


# --- Basis -------------------------------------------------------------------------


class Basis:
    """FAC and equivalent-current basis for one azimuthal order."""

    def __init__(self, m, n_closed, n_cap, sheets=True, l_eq=0, cap_variable="split", n_sing=1):
        self.m = m
        self.cap_variable = cap_variable
        items = [("closed", k) for k in range(n_closed)]
        items += [("north", k) for k in range(n_cap)]
        items += [("south", k) for k in range(n_cap)]
        if cap_variable == "split":
            # Rim-singular family: alpha = (1-t)^(m/2) P_k(2t-1) / sqrt(t).
            items += [("north_s", k) for k in range(n_sing)]
            items += [("south_s", k) for k in range(n_sing)]
        if sheets:
            items += [("sheet_north", 0), ("sheet_south", 0)]
        if m >= 1:
            items += [("eq", l) for l in range(max(1, m), l_eq + 1)]
        self.items = items
        self.fac = np.array([k != "eq" for k, _ in items])

    def __len__(self):
        return len(self.items)

    def cap_profile(self, k, t, singular=False):
        """Cap amplitude alpha(t) of polynomial k (singular: divided by sqrt(t))."""
        m = self.m
        if self.cap_variable == "tau":
            tau = np.sqrt(t)
            return (1.0 - t) ** (m / 2.0) * LEG.legval(2 * tau - 1, unit(k)) / tau
        prof = (1.0 - t) ** (m / 2.0) * LEG.legval(2 * t - 1, unit(k))
        return prof / np.sqrt(t) if singular else prof

    def alpha(self, region, coord):
        """Smooth FAC amplitudes on one shell part (sheets and eq give zero).

        region is "C" (closed band, coord = u), "N" or "S" (caps, coord = t).
        """
        out = np.zeros((len(self), coord.size))
        for i, (kind, k) in enumerate(self.items):
            if kind == "closed" and region == "C":
                out[i] = LEG.legval(2 * coord - 1, unit(k))
            elif kind in ("north", "north_s") and region == "N":
                out[i] = self.cap_profile(k, coord, kind.endswith("_s"))
            elif kind in ("south", "south_s") and region == "S":
                out[i] = self.cap_profile(k, coord, kind.endswith("_s"))
        return out


# --- Shell assembly ------------------------------------------------------------------


def sheet_weights(basis, r, s):
    """Delta weights at x = -s (south) and +s (north): for J_r and for alpha."""
    bscale = B_E * (R_E / r) ** 3
    jr_S, jr_N, al_S, al_N = (np.zeros(len(basis)) for _ in range(4))
    for i, (kind, _) in enumerate(basis.items):
        if kind == "sheet_north":
            jr_N[i] = bscale * r / R_M**2
            al_N[i] = r / (2 * R_M**2 * s)
        elif kind == "sheet_south":
            jr_S[i] = -bscale * r / R_M**2
            al_S[i] = r / (2 * R_M**2 * s)
    return jr_S, jr_N, al_S, al_N


def shell_toroidal(basis, r, rule, s=None):
    """2 pi <J_r, (-Lap)^-1 J_r> on one shell (unit sphere), for all basis pairs."""
    m = basis.m
    s, parts = shell_parts(r, rule, s)
    bscale = B_E * (R_E / r) ** 3
    jr_S, jr_N, _, _ = sheet_weights(basis, r, s)
    J = [basis.alpha(region, coord) * (2 * x * bscale) for x, _, _, region, coord in parts]
    parts = [p[:3] for p in parts]
    nb = len(basis)
    if m == 0:
        # Cumulative current from the south pole on x < 0, from the north pole on x > 0.
        (x1, w1, C1), (x2, w2, C2), (x3, w3, C3), (x4, w4, C4) = parts
        t1, t3, t4 = J[0] @ w1, J[2] @ w3, J[3] @ w4
        F = [
            J[0] @ C1.T,
            (t1 + jr_S)[:, None] + J[1] @ C2.T,
            -((t3 + jr_N + t4)[:, None] - J[2] @ C3.T),
            -(t4[:, None] - J[3] @ C4.T),
        ]
        E = np.zeros((nb, nb))
        for Fk, (x, w, _) in zip(F, parts):
            E += (Fk * (w / (1 - x**2))) @ Fk.T
        return 2 * np.pi * E
    # m >= 1: Green function G(x, x') = w+(x<) w-(x>) / (2m), w+ = ((1+x)/(1-x))^(m/2).
    wp = [((1 + x) / (1 - x)) ** (m / 2.0) for x, _, _ in parts]
    wm = [1.0 / v for v in wp]
    wps = (((1 - s) / (1 + s)) ** (m / 2.0), ((1 + s) / (1 - s)) ** (m / 2.0))  # w+ at -s, +s
    deltas = {1: (wps[0], jr_S), 3: (wps[1], jr_N)}  # delta before part index
    A, A_at, acc = [], {}, np.zeros(nb)
    for idx, (x, w, C) in enumerate(parts):
        if idx in deltas:
            A_at[idx] = acc.copy()
            acc = acc + deltas[idx][0] * deltas[idx][1]
        g = J[idx] * wp[idx]
        A.append(acc[:, None] + g @ C.T)
        acc = acc + g @ w
    B, B_at, acc = [None] * 4, {}, np.zeros(nb)
    for idx in (3, 2, 1, 0):
        x, w, C = parts[idx]
        g = J[idx] * wm[idx]
        tot = g @ w
        B[idx] = acc[:, None] + (tot[:, None] - g @ C.T)
        acc = acc + tot
        if idx in deltas:
            B_at[idx] = acc.copy()
            acc = acc + deltas[idx][1] / deltas[idx][0]
    E = np.zeros((nb, nb))
    for idx, (x, w, _) in enumerate(parts):
        Gg = (wm[idx] * A[idx] + wp[idx] * B[idx]) / (2 * m)
        E += (J[idx] * w) @ Gg.T
    for idx, (wpd, a) in deltas.items():
        Gd = (A_at[idx] / wpd + wpd * B_at[idx] + a) / (2 * m)
        E += np.outer(a, Gd)
    return 2 * np.pi * 0.5 * (E + E.T)


def shell_poloidal_source(basis, r, rule, l_max, s=None):
    """Q_l(r) for every basis function, l = m..l_max (complex, shape (nb, nl))."""
    m = basis.m
    s, parts = shell_parts(r, rule, s)
    _, _, al_S, al_N = sheet_weights(basis, r, s)
    proj = np.zeros((len(basis), l_max - m + 1))
    for x, w, _, region, coord in parts:
        al = basis.alpha(region, coord)
        P, _ = legendre_norm(l_max, m, x)
        proj += (al * w) @ P.T
    Ps, _ = legendre_norm(l_max, m, np.array([-s, s]))
    proj += np.outer(al_S, Ps[:, 0]) + np.outer(al_N, Ps[:, 1])
    ell = np.arange(m, l_max + 1)
    pref = -1j * m * B_E * (R_E / r) ** 3 * np.sqrt(2 * np.pi) / (ell * (ell + 1))
    return proj * pref[None, :]


# --- Global assembly -------------------------------------------------------------------


def radial_nodes(n_r):
    """Gauss nodes in z, sigma = SIG_I z^2, r = R_M (1 - sigma^2); returns r, sigma, w_z, dr/dz."""
    rule = Rule(n_r)
    z = 0.5 * (rule.y + 1)
    wz = 0.5 * rule.w
    sig = SIG_I * z**2
    r = R_M * (1 - sig**2)
    drdz = 2 * R_M * sig * 2 * SIG_I * z
    Sz = 0.5 * rule.S
    return r, sig, wz, drdz, Sz


def assemble(basis, n_r=48, n_x=32, l_max=40):
    """Energy matrix H, and the poloidal scalar of each basis function on R_M."""
    m = basis.m
    nb = len(basis)
    r, sig, wz, drdz, Sz = radial_nodes(n_r)
    rule = Rule(n_x)
    H = np.zeros((nb, nb), dtype=complex)
    fac = basis.fac
    for k in range(n_r):
        E = shell_toroidal(basis, r[k], rule, sig[k])
        H[np.ix_(fac, fac)] += MU0 * wz[k] * drdz[k] * r[k] ** 4 * E[np.ix_(fac, fac)]
    P_RM = None
    if m >= 1:
        ell = np.arange(m, l_max + 1)
        Q = np.array([shell_poloidal_source(basis, r[k], rule, l_max, sig[k]) for k in range(n_r)])
        qt = Q * (r**2 * drdz)[:, None, None]  # so that int r^2 Q dr = int qt dz
        rho = r / R_M
        rho_I = R_I / R_M
        P_RM = np.zeros((nb, ell.size), dtype=complex)
        eq_index = {l: i for i, (kind, l) in enumerate(basis.items) if kind == "eq"}
        for il, l in enumerate(ell):
            c = l * (l + 1) * MU0 / (2 * l + 1)
            f = qt[:, :, il].T  # (nb, n_r); z increasing means r decreasing
            fl = f * rho**l
            fh = f * rho ** (-l - 1.0)
            # r' < r  <=>  z' > z: inner_lo(z) = int_z^1 rho'^l f; r' > r <=> z' < z.
            inner_lo = (fl @ wz)[:, None] - fl @ Sz.T
            inner_hi = fh @ Sz.T
            K = (np.conj(f) * wz) @ (rho ** (-l - 1.0) * inner_lo + rho**l * inner_hi).T
            H += c / R_M * 0.5 * (K + K.conj().T)
            P_RM[:, il] = MU0 / (2 * l + 1) / R_M * (fl @ wz)
            if l in eq_index:
                j = eq_index[l]
                col = c / R_M * R_I**2 * rho_I**l * ((np.conj(f) * rho ** (-l - 1.0)) @ wz)
                col[j] = 0.0
                H[:, j] += col
                H[j, :] += np.conj(col)
                H[j, j] += c * R_I**3
                P_RM[j, il] = MU0 / (2 * l + 1) / R_M * R_I**2 * rho_I**l
    return H, P_RM


def drive(basis, dphi_func, n_tau=96):
    """Switch drive delta_s_i = -int conj(j_r,i) delta_Phi dS on R_M, by footprint pull-back.

    For a cap function, int_{R_M} j_r dPhi dS = (2 pi B_E R_E^3/R_M) int alpha(t) dPhi(+-sqrt t) dt.
    """
    tau, wt = LEG.leggauss(n_tau)
    tau, wt = 0.5 * (tau + 1), 0.5 * wt
    t = tau**2
    pref = 2 * np.pi * B_E * R_E**3 / R_M
    I_sheet = B_E * R_E**3 / R_M**2
    s = np.zeros(len(basis), dtype=complex)
    for i, (kind, k) in enumerate(basis.items):
        if kind in ("north", "south", "north_s", "south_s"):
            sign = 1.0 if kind.startswith("north") else -1.0
            prof = basis.cap_profile(k, t, kind.endswith("_s")) * 2 * tau  # alpha dt = alpha 2 tau dtau
            s[i] = -sign * pref * np.sum(wt * prof * dphi_func(sign * tau))
        elif kind == "sheet_north":
            s[i] = -2 * np.pi * I_sheet * dphi_func(np.array([0.0]))[0]
        elif kind == "sheet_south":
            s[i] = 2 * np.pi * I_sheet * dphi_func(np.array([0.0]))[0]
    return s


def solve_switch(basis, dphi_func, **kw):
    H, P_RM = assemble(basis, **kw)
    ds = drive(basis, dphi_func)
    if basis.m == 0:
        c = -drive(basis, lambda x: np.ones_like(x))  # net current through R_M
        _, _, Vt = np.linalg.svd(c[None, :])
        Z = Vt[1:].conj().T
    else:
        Z = np.eye(len(basis))
    Hc = Z.conj().T @ H @ Z
    d = np.sqrt(np.real(np.diag(Hc)))
    Hs = Hc / np.outer(d, d)
    sc = Z.conj().T @ ds
    yc = np.linalg.solve(Hs, sc / d) / d
    y = Z @ yc
    U = 0.5 * np.real(np.vdot(yc, sc))
    ev = np.linalg.eigvalsh(0.5 * (Hs + Hs.conj().T))
    return {"U": U, "rate": y, "P_RM": P_RM, "cond_scaled": ev[-1] / ev[0], "basis": basis, "H": H}


def observer(result, xs):
    """Psi_M = R_M dP/dt on R_M at cosines xs, and dPsi_M/dphi (both per exp(i m phi))."""
    basis, y, P_RM = result["basis"], result["rate"], result["P_RM"]
    m = basis.m
    l_max = m + P_RM.shape[1] - 1
    Pdot = y @ P_RM
    P, _ = legendre_norm(l_max, m, np.asarray(xs, dtype=float))
    psi = R_M * (Pdot @ P) / np.sqrt(2 * np.pi)
    return psi, 1j * m * psi


def sheet_rate(result, which="sheet_north"):
    """Rate of total current (per unit exp(i m phi), integrated over longitude) in a half-sheet."""
    i = [k for k, (kind, _) in enumerate(result["basis"].items) if kind == which][0]
    return 2 * np.pi * B_E * R_E**3 / R_M**2 * result["rate"][i]


# --- Study ---------------------------------------------------------------------------------

PHI0 = 1.0e3


def dphi_cap(x):
    th = np.arccos(np.clip(x, -1, 1))
    return PHI0 * np.exp(-(((th - np.radians(30)) / np.radians(8)) ** 2))


def dphi_cos2(x):
    return PHI0 * x**2


def study_m0(sizes=(2, 4, 6, 8, 12, 16), variables=("t", "tau")):
    """V3: primal switch energy against the exact axisymmetric references."""
    ref_cap = energy_line_integral(
        lambda t: PHI0
        * np.exp(-(((t - np.radians(30)) / np.radians(8)) ** 2))
        * (-2.0 * (t - np.radians(30)) / np.radians(8) ** 2)
    )
    ref_cos2 = 2 * energy_line_integral(lambda t: -2.0 * PHI0 * np.cos(t) * np.sin(t))
    sheet_ref = abs(separatrix_sheet_rate(lambda t: -2.0 * PHI0 * np.cos(t) * np.sin(t)))
    rows = []
    for var in variables:
        for n in sizes:
            for name, func, ref in (("cap", dphi_cap, ref_cap), ("cos2", dphi_cos2, ref_cos2)):
                res = solve_switch(Basis(0, n, n, cap_variable=var), func, n_r=64, n_x=64)
                sr = abs(np.real(sheet_rate(res)))
                rows.append(
                    {
                        "cap_variable": var,
                        "drive": name,
                        "n": n,
                        "dof": len(res["basis"]) - 1,
                        "U": float(res["U"]),
                        "U_ref": float(ref),
                        "rel_err": float((ref - res["U"]) / ref),
                        "sheet_rate_A_per_s": float(sr),
                        "cond_scaled": float(res["cond_scaled"]),
                    }
                )
    return {"rows": rows, "sheet_rate_ref_A_per_s": float(sheet_ref)}


def drives_m(m):
    """Switch drives for m >= 1: (function, dPhi/dx at the grazing circle)."""
    g = lambda x: (1 - x**2) ** (m / 2)
    th = lambda x: np.arccos(np.clip(x, -1, 1))
    return {
        "cap_away": (lambda x: PHI0 * g(x) * np.exp(-(((th(x) - np.radians(30)) / np.radians(8)) ** 2)), 0.0),
        "compatible_curved": (lambda x: PHI0 * g(x) * x**2 * (1 + x), 0.0),
        "incompatible_zero_mean": (lambda x: PHI0 * g(x) * x * (1 + x), PHI0),
    }


def study_m(m, sizes=(16, 24, 32, 48, 64), l_max=80):
    """m >= 1 switch: energy and the total tangential trace along B0 at the grazing circle.

    The total trace is d_theta Phi_M + d_phi Psi_M at the equator; ideality with finite
    energy predicts zero. For the incompatible drive, d_theta Phi_M = -dPhi/dx != 0.
    """
    out = {}
    for name, (func, dx0) in drives_m(m).items():
        rows = []
        for n in sizes:
            res = solve_switch(Basis(m, 4, n, l_eq=l_max, cap_variable="tau"), func, n_r=80, n_x=64, l_max=l_max)
            xs = np.linspace(-0.98, 0.98, 99)
            _, dpsi = observer(res, np.r_[0.0, xs])
            total = -dx0 + dpsi[0].real
            scale = max(np.abs(dpsi[1:]).max(), abs(dx0))
            rows.append({"n": n, "U": float(res["U"]), "total_trace": float(total),
                         "total_over_scale": float(abs(total) / scale), "cond_scaled": float(res["cond_scaled"])})
        out[name] = rows
    return out


def main():
    out = {"m0": study_m0(sizes=(4, 8, 12, 16, 20), variables=("t", "tau", "split")),
           "m1": study_m(1), "m2": study_m(2)}
    path = Path("experiments/gap/results/dipole_reference_2026-12-07.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for row in out["m0"]["rows"]:
        print(f"m=0 {row['cap_variable']:5s} {row['drive']:5s} n={row['n']:3d} rel_err={row['rel_err']:+.2e} "
              f"sheet={row['sheet_rate_A_per_s']:9.2f} cond={row['cond_scaled']:.1e}")
    print("m=0 sheet reference", out["m0"]["sheet_rate_ref_A_per_s"])
    for m in ("m1", "m2"):
        for name, rows in out[m].items():
            for r in rows:
                print(f"{m} {name:22s} n={r['n']:3d} U={r['U']:.8e} total/scale={r['total_over_scale']:.3e} "
                      f"cond={r['cond_scaled']:.1e}")


if __name__ == "__main__":
    main()
