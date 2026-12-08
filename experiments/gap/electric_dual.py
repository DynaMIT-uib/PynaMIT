"""Electric dual for the m = 1 switch, with separatrix-jump functions.

Every ideal electric field in the gap has the form

    E = A grad(L) + B grad(phi),

because grad(L) and grad(phi) span the plane normal to the dipole field
(L = r / sin^2(theta) and phi are constant along field lines). There is no
parallel nullspace in this form. With A, B proportional to exp(i m phi) and
written in the coordinates (L, x = cos(theta)),

    curl E = A_x (grad x  x grad L) + (i m A - B_L) (grad phi x grad L)
             + B_x (grad x x grad phi),

so only A_x, A, B_L and B_x enter (r = L (1 - x^2), s = sin(theta)):

    (curl E)_r     = (i m A - B_L) 2 x / (r s^4) - B_x / r^2,
    (curl E)_theta = (i m A - B_L) / (r s^3),
    (curl E)_phi   = A_x / (r s).

Hence E is in H(curl) when A is continuous along field lines and B is
continuous in the meridional plane. A may jump across any surface L = const,
in particular the separatrix L = R_M: the jump of E is then normal to the
separatrix, tangential E stays continuous, and curl E has no sheet. A jump
in B across the separatrix would make tangential E jump, so B stays
continuous.

The dual space here is the sum of three families.

* The separable family of ``explicit_lift.optimized_dual``: E = g_j(r) E_a(theta, phi),
  with the gradient part of the upper trace equal to -grad delta Phi
  (projected on degrees <= L), a free rotational part Psi, and E_theta = 0 on
  the equator. It carries all boundary data.
* Jump functions E = h grad(L) with h vanishing on R_I and R_M (``Jumps``). On each cap
  h = phi_kj(tau) psi_n(xi) (1 - tau^2)^2, with tau the crossing cosine on
  R_M and xi in (0, 1) the position along the line from R_M to R_I; in the
  closed region h = phi_kj(kappa) psi_n(eta), with L = R_M (1 - kappa^2) and
  eta = x / x_I(L). The label factors phi_kj are Legendre polynomials on
  geometric meshes refined towards the separatrix, independent between
  elements and between the three regions. These functions leave every trace
  unchanged, so admissibility is preserved for any coefficients.

* Bubbles E = b grad(phi) with b zero on R_I, R_M and the separatrix (``BBubbles``),
  polynomial in tau^2 (caps) or kappa^2 (closed region) times a polynomial along the
  line. They are continuous across the separatrix because they vanish there, and they let
  b kink at the separatrix. For the compatible drives they lower the bound to within
  1e-5 of the primal extrapolation. (Smooth b grad(phi) functions that do not vanish on
  the separatrix lie in the span of the separable family and lower no bound.)

Every member is admissible, so the minimum of (1/2)||curl E||^2 plus the
decaying exterior energy is an upper bound on the exact switch-rate energy.
The spaces are nested in the jump mesh, the jump degrees and the separable
degrees, so the bounds decrease monotonically. All integrals use one rule in
(L, x) per region.

Run from the repository root::

    python -m experiments.gap.electric_dual
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as LEG

from experiments.gap.dipole_reference_hp import DRIVES_BY_M
from experiments.gap.explicit_lift import MU0, R_I, R_M, V0
from experiments.gap.upper_load_dipole import legendre_norm

SIG_I = np.sqrt(1.0 - R_I / R_M)


def composite(breaks, n):
    y, w = LEG.leggauss(n)
    xs, ws = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        xs.append(0.5 * (b - a) * y + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


def geometric(K, ratio=0.35, top=1.0):
    """0 < top ratio^(K-1) < ... < top ratio < top, preceded by 0 (K elements)."""
    return np.r_[0.0, top * ratio ** np.arange(K - 1, -1, -1.0)]


# --- Quadrature in the gap ----------------------------------------------------------------


def gap_rule(tau_mesh, kappa_mesh, along_breaks, n_lab=8, n_al=8):
    """Nodes and weights (in dL dx) over the north cap, the closed region and the south cap.

    Returns a list of region dicts with L, x, w, the label (tau or kappa), the along-line
    coordinate (xi or eta) and its x-derivative at fixed L."""
    out = []
    tq, tw = composite(tau_mesh, n_lab)
    xq, xw = composite(along_breaks, n_al)
    T, XI = np.meshgrid(tq, xq, indexing="ij")
    W = np.outer(tw, xw)
    L = R_M / (1 - T**2)
    xI = np.sqrt(1 - R_I / L)
    x = T + (xI - T) * XI
    jac = 2 * R_M * T / (1 - T**2) ** 2 * (xI - T)
    for name, sign in (("north", 1.0), ("south", -1.0)):
        out.append(dict(region=name, L=L.ravel(), x=sign * x.ravel(), w=(W * jac).ravel(), lab=T.ravel(),
                        al=XI.ravel(), dal_dx=(sign / (xI - T)).ravel()))
    kq, kw = composite(kappa_mesh, n_lab)
    eb = np.r_[-along_breaks[::-1], along_breaks[1:]]
    eq, ew = composite(eb, n_al)
    Kp, E = np.meshgrid(kq, eq, indexing="ij")
    W = np.outer(kw, ew)
    L = R_M * (1 - Kp**2)
    xI = np.sqrt(np.maximum(1 - R_I / L, 0.0))
    out.append(dict(region="closed", L=L.ravel(), x=(E * xI).ravel(), w=(W * 2 * R_M * Kp * xI).ravel(),
                    lab=Kp.ravel(), al=E.ravel(), dal_dx=(1.0 / xI).ravel()))
    return out


# --- Separable family ---------------------------------------------------------------------


class Separable:
    """E = sum_j g_j(r) E_a(theta, phi): potential pairs Phi = F(theta) cos(m phi),
    Psi = G(theta) sin(m phi) of degrees m..L with E_theta = -(F' + m G/sin) = 0 on the
    equator; radial g_j = u P_j(2u - 1), u = (r - R_I)/(R_M - R_I)."""

    def __init__(self, L=16, n_rad=12, m=1):
        self.L, self.n_rad, self.m = L, n_rad, m
        self.nl = L - m + 1
        P0, dP0 = legendre_norm(L, m, np.array([0.0]))
        crow = np.r_[-dP0[:, 0], m * P0[:, 0]]
        _, _, Vt = np.linalg.svd(crow[None, :])
        self.Z = Vt[1:].T  # (2 nl, na): columns are (alpha, beta) of each angular field
        self.na = self.Z.shape[1]
        self.n = n_rad * self.na

    def angular(self, x):
        """A~, A~', B~, B~' of every angular field at x (A = (V0/R_M) g A~, B = (V0/R_M) r g B~)."""
        L, m, nl = self.L, self.m, self.nl
        P, dP = legendre_norm(L, m, x)
        ell = np.arange(m, L + 1)[:, None]
        s2 = 1 - x**2
        d2P = (2 * x * dP - (ell * (ell + 1) - m**2 / s2) * P) / s2
        al, be = self.Z[:nl], self.Z[nl:]
        f, df, d2f = al.T @ P, al.T @ dP, al.T @ d2P
        g, dg, d2g = be.T @ P, be.T @ dP, be.T @ d2P
        N = s2**2 * df - m * s2 * g  # A~ = -N / (2x); N(0) = 0 by the equatorial constraint
        dN = -4 * x * s2 * df + s2**2 * d2f + m * (2 * x * g - s2 * dg)
        At = -N / (2 * x)
        dAt = -(dN * x - N) / (2 * x**2)
        Bt = -1j * (m * f - s2 * dg)
        dBt = -1j * (m * df + 2 * x * dg - s2 * d2g)
        return At, dAt, Bt, dBt

    def radial(self, r):
        u = (r - R_I) / (R_M - R_I)
        du = 1.0 / (R_M - R_I)
        I = np.eye(self.n_rad)
        g = np.array([u * LEG.legval(2 * u - 1, I[j]) for j in range(self.n_rad)])
        dg = np.array([du * LEG.legval(2 * u - 1, I[j]) + u * 2 * du * LEG.legval(2 * u - 1, LEG.legder(I[j]))
                       for j in range(self.n_rad)])
        return g, dg

    def fields(self, reg):
        """A, A_x, B, B_L, B_x of every function at the nodes (units V0/R_M)."""
        Lq, x = reg["L"], reg["x"]
        r = Lq * (1 - x**2)
        s2 = 1 - x**2
        At, dAt, Bt, dBt = self.angular(x)
        g, dg = self.radial(r)
        rg_d = g + r * dg  # (r g)'
        r_x, r_L = -2 * Lq * x, s2
        sh = (self.n, x.size)
        A = (g[:, None] * At[None]).reshape(sh)
        Ax = ((dg * r_x)[:, None] * At[None] + g[:, None] * dAt[None]).reshape(sh)
        B = ((r * g)[:, None] * Bt[None]).reshape(sh)
        BL = ((rg_d * r_L)[:, None] * Bt[None]).reshape(sh)
        Bx = ((rg_d * r_x)[:, None] * Bt[None] + (r * g)[:, None] * dBt[None]).reshape(sh)
        f = V0 / R_M
        return dict(A=A * f, Ax=Ax * f, B=B * f, BL=BL * f, Bx=Bx * f)

    def exterior(self):
        """Exterior energy matrix of the separable coefficients (all radial g_j(R_M) = 1)."""
        ell = np.arange(self.m, self.L + 1)
        Bpsi = self.Z[self.nl:, :]
        Mext = (R_M**3 / (2 * MU0)) * np.diag((ell * (ell + 1) / R_M**2) ** 2 / (ell + 1) * np.pi) * V0**2
        Ka = Bpsi.T @ Mext @ Bpsi
        return np.kron(np.ones((self.n_rad, self.n_rad)), Ka)

    def constraint(self, case, n_x=200):
        """C c = F_l: gradient part of the upper trace equal to -grad delta Phi (degrees <= L)."""
        xg, wx = LEG.leggauss(n_x)
        P = legendre_norm(self.L, self.m, xg)[0]
        Fl = (P * wx) @ DRIVES_BY_M[self.m][case](np.arccos(xg))
        C = np.kron(np.ones((1, self.n_rad)), self.Z[: self.nl, :])
        return C, Fl

    def psi(self, c, x):
        """Psi on R_M (real form Psi = G(theta) sin(m phi), G in volts) for coefficients c."""
        cc = c.reshape(self.n_rad, self.na).sum(axis=0)  # g_j(R_M) = 1
        beta = self.Z[self.nl:, :] @ cc
        return V0 * beta @ legendre_norm(self.L, self.m, np.asarray(x, dtype=float))[0]


# --- Jump family ----------------------------------------------------------------------------


class Jumps:
    """E = h grad(L), h vanishing on R_I and R_M, discontinuous across label elements."""

    def __init__(self, tau_mesh, kappa_mesh, p_lab, n_al, closed=True):
        self.tau_mesh, self.kappa_mesh = np.asarray(tau_mesh), np.asarray(kappa_mesh)
        self.p_lab, self.n_al, self.closed = p_lab, n_al, closed
        self.items = []
        for region, mesh in (("north", self.tau_mesh), ("south", self.tau_mesh), ("closed", self.kappa_mesh)):
            if region == "closed" and not closed:
                continue
            for k in range(len(mesh) - 1):
                for j in range(p_lab + 1):
                    for n in range(n_al):
                        self.items.append((region, k, j, n))
        self.n = len(self.items)

    @staticmethod
    def _label(mesh, k, j, v):
        a, b = mesh[k], mesh[k + 1]
        inside = (v >= a) & (v < b) if k < len(mesh) - 2 else (v >= a) & (v <= b)
        y = 2 * (v - a) / (b - a) - 1
        return np.where(inside, LEG.legval(y, np.eye(j + 1)[j]) * np.sqrt((2 * j + 1) / (b - a)), 0.0)

    def fields(self, reg):
        """A, A_x (B = 0) on one region; zero for the functions of other regions."""
        x = reg["x"]
        A = np.zeros((self.n, x.size))
        Ax = np.zeros((self.n, x.size))
        al, lab, dal = reg["al"], reg["lab"], reg["dal_dx"]
        if reg["region"] == "closed":
            mesh = self.kappa_mesh
            base, dbase = 1 - al**2, -2 * al
            Pn = [LEG.legval(al, np.eye(n + 1)[n]) for n in range(self.n_al)]
            dPn = [LEG.legval(al, LEG.legder(np.eye(n + 1)[n])) for n in range(self.n_al)]
            labfac = np.ones_like(lab)
        else:
            mesh = self.tau_mesh
            y = 2 * al - 1
            base, dbase = al * (1 - al), 1 - 2 * al
            Pn = [LEG.legval(y, np.eye(n + 1)[n]) for n in range(self.n_al)]
            dPn = [2 * LEG.legval(y, LEG.legder(np.eye(n + 1)[n])) for n in range(self.n_al)]
            labfac = (1 - lab**2) ** 2  # h ~ sin^4 at the pole: (curl E)_r stays bounded there
        for i, (region, k, j, n) in enumerate(self.items):
            if region != reg["region"]:
                continue
            phi = self._label(mesh, k, j, lab) * labfac
            A[i] = phi * base * Pn[n]
            Ax[i] = phi * (dbase * Pn[n] + base * dPn[n]) * dal
        f = V0 / R_M
        z = np.zeros_like(A)
        return dict(A=A * f, Ax=Ax * f, B=z, BL=z, Bx=z)


class BBubbles:
    """E = b grad(phi), b continuous, zero on R_I, R_M and the separatrix (one family per region).

    On each cap b = t (1 - t) P_k(2t - 1) psi_n(xi) with t = tau^2, linear in L near the
    separatrix, so b_L stays bounded; in the closed region b = k P_j(2k/k_I - 1) psi_n(eta)
    with k = kappa^2 = 1 - L/R_M. Being zero on the separatrix, b is continuous across it."""

    def __init__(self, n_lab, n_al):
        self.n_lab, self.n_al = n_lab, n_al
        self.items = [(region, k, n) for region in ("north", "south", "closed")
                      for k in range(n_lab) for n in range(n_al)]
        self.n = len(self.items)

    def fields(self, reg):
        x, Lq = reg["x"], reg["L"]
        al = reg["al"]
        z = np.zeros((self.n, x.size))
        B, BL, Bx = z.copy(), z.copy(), z.copy()
        xI = np.sqrt(np.maximum(1 - R_I / Lq, 1e-300))
        dxI = R_I / (2 * Lq**2 * xI)
        if reg["region"] == "closed":
            kI = SIG_I**2
            k = 1 - Lq / R_M
            kL = -1.0 / R_M
            base, dbase = 1 - al**2, -2 * al
            Pn = [LEG.legval(al, np.eye(n + 1)[n]) for n in range(self.n_al)]
            dPn = [LEG.legval(al, LEG.legder(np.eye(n + 1)[n])) for n in range(self.n_al)]
            psi = [base * P for P in Pn]
            dpsi = [dbase * P + base * dP for P, dP in zip(Pn, dPn)]
            al_L = -al * dxI / xI  # d eta / dL at fixed x
            al_x = 1.0 / xI
            lab = [k * LEG.legval(2 * k / kI - 1, np.eye(j + 1)[j]) for j in range(self.n_lab)]
            dlab = [kL * (LEG.legval(2 * k / kI - 1, np.eye(j + 1)[j])
                          + k * (2 / kI) * LEG.legval(2 * k / kI - 1, LEG.legder(np.eye(j + 1)[j])))
                    for j in range(self.n_lab)]
        else:
            sign = 1.0 if reg["region"] == "north" else -1.0
            tau = reg["lab"]
            t = tau**2
            tL = (1 - t) ** 2 / R_M
            tauL = (1 - t) ** 2 / (2 * R_M * tau)
            y = 2 * al - 1
            base, dbase = al * (1 - al), 1 - 2 * al
            Pn = [LEG.legval(y, np.eye(n + 1)[n]) for n in range(self.n_al)]
            dPn = [2 * LEG.legval(y, LEG.legder(np.eye(n + 1)[n])) for n in range(self.n_al)]
            psi = [base * P for P in Pn]
            dpsi = [dbase * P + base * dP for P, dP in zip(Pn, dPn)]
            al_L = (-tauL * (1 - al) - al * dxI) / (xI - tau)  # d xi / dL at fixed x
            al_x = sign / (xI - tau)
            lab, dlab = [], []
            for j in range(self.n_lab):
                c = np.eye(j + 1)[j]
                q, dq = LEG.legval(2 * t - 1, c), 2 * LEG.legval(2 * t - 1, LEG.legder(c))
                lab.append(t * (1 - t) * q)
                dlab.append(tL * ((1 - 2 * t) * q + t * (1 - t) * dq))
        for i, (region, j, n) in enumerate(self.items):
            if region != reg["region"]:
                continue
            B[i] = lab[j] * psi[n]
            BL[i] = dlab[j] * psi[n] + lab[j] * dpsi[n] * al_L
            Bx[i] = lab[j] * dpsi[n] * al_x
        f = V0  # b has units of volts
        return dict(A=z, Ax=z, B=-1j * B * f, BL=-1j * BL * f, Bx=-1j * Bx * f)


def curl_and_e(F, reg, m):
    """(3, n, npts) curl E and E amplitudes from the fields A, A_x, B, B_L, B_x."""
    Lq, x = reg["L"], reg["x"]
    s2 = 1 - x**2
    s = np.sqrt(s2)
    r = Lq * s2
    X = 1j * m * F["A"] - F["BL"]
    curl = np.array([X * (2 * x / (r * s2**2)) - F["Bx"] / r**2, X / (r * s2 * s), F["Ax"] / (r * s)])
    E = np.array([F["A"] / s2, -2 * x * F["A"] / (s2 * s), F["B"] / (r * s)])
    return curl, E


# --- Assembly and solve --------------------------------------------------------------------


def assemble(families, regions, chunk=1500):
    """Real-field Gram matrices of curl E (energy, J/s^2) and of E (int |E|^2 dV) for the
    concatenated families; the first family must be the separable one."""
    n = sum(f.n for f in families)
    K = np.zeros((n, n), dtype=complex)
    G = np.zeros((n, n), dtype=complex)
    for reg in regions:
        npts = reg["x"].size
        for a in range(0, npts, chunk):
            sl = slice(a, min(a + chunk, npts))
            sub = {k: (v[sl] if isinstance(v, np.ndarray) else v) for k, v in reg.items()}
            x, Lq = sub["x"], sub["L"]
            r = Lq * (1 - x**2)
            vol = np.pi * r**2 * (1 - x**2) * sub["w"]  # real field: int cos^2 dphi = pi
            Fs = [f.fields(sub) for f in families]
            F = {k: np.concatenate([Fi[k] for Fi in Fs], axis=0) for k in Fs[0]}
            C, E = curl_and_e(F, sub, families[0].m)
            for comp in range(3):
                K += (C[comp] * vol / (2 * MU0)).conj() @ C[comp].T
                G += (E[comp] * vol).conj() @ E[comp].T
    return 0.5 * (K + K.conj().T).real, 0.5 * (G + G.conj().T).real


def solve_dual(K, sep, case, ext=None):
    """Minimum of c^H K c + exterior over the admissible coefficients; returns the bound and c."""
    n1 = sep.n
    Kt = K.copy()
    Kt[:n1, :n1] += sep.exterior() if ext is None else ext
    C, Fl = sep.constraint(case)
    C = np.hstack([C, np.zeros((C.shape[0], K.shape[0] - n1))])
    c_p = np.linalg.lstsq(C, Fl, rcond=None)[0]
    _, sv, Vt = np.linalg.svd(C)
    N = Vt[np.sum(sv > 1e-12 * sv.max()):].T
    Kr = N.T @ Kt @ N
    Kr = 0.5 * (Kr + Kr.conj().T)
    d = np.sqrt(np.maximum(np.real(np.diag(Kr)), 1e-300))
    ev, U = np.linalg.eigh(Kr / np.outer(d, d))
    keep = ev > 1e-13 * ev.max()
    rhs = (N.T @ Kt @ c_p) / d
    z = -(U[:, keep] @ ((U[:, keep].conj().T @ rhs) / ev[keep])) / d
    c = c_p + N @ z
    bound = float(np.real(np.vdot(c, Kt @ c)))
    return bound, c, {"min_eig_scaled": float(ev[0]), "dropped": int(np.sum(~keep)),
                      "resid": float(np.linalg.norm(C @ c - Fl) / np.linalg.norm(Fl))}


# --- Study -----------------------------------------------------------------------------------

CASES = ("symmetric", "asymmetric", "compatible_curved")
QUAD = dict(K=8, n_lab=14, n_al=14)
# (L, n_rad, jump elements, jump label degree, jump along-line functions, (bubble label, along))
CONFIGS = {
    1: [(8, 8, 0, 0, 0, (0, 0)), (8, 8, 4, 2, 4, (0, 0)), (16, 12, 0, 0, 0, (0, 0)), (16, 12, 2, 2, 4, (0, 0)),
        (16, 12, 4, 2, 4, (0, 0)), (16, 12, 4, 3, 6, (0, 0)), (24, 12, 0, 0, 0, (0, 0)), (24, 16, 4, 3, 6, (0, 0)),
        (24, 16, 4, 3, 6, (4, 4)), (24, 16, 4, 3, 6, (6, 6))],
    2: [(16, 12, 0, 0, 0, (0, 0)), (16, 12, 4, 2, 4, (0, 0)), (24, 16, 0, 0, 0, (0, 0)), (24, 16, 4, 3, 6, (0, 0)),
        (24, 16, 4, 3, 6, (4, 4)), (24, 16, 4, 3, 6, (6, 6))],
}
BEST = (24, 16, 4, 3, 6, (6, 6))


def regions(K=8, n_lab=14, n_al=14, n_pole=8, n_inner=6):
    """Composite rule: label breaks geometric towards the separatrix (tau, kappa -> 0), towards
    the pole (tau -> 1, where L -> infinity) and towards the innermost closed line
    (kappa -> SIG_I, where lines shrink to a point on R_I); along-line breaks geometric towards
    R_M. With 14 nodes per piece the separable family of degree 24 (radial degree 16) is
    integrated to 3e-8 against the (r, theta) quadrature of ``explicit_lift.optimized_dual``,
    and the best bounds change by less than 1e-9 from 14 to 18 nodes."""
    tb = np.unique(np.r_[geometric(K), 1 - 0.65 * 0.3 ** np.arange(1, n_pole + 1)])
    kb = np.unique(np.r_[geometric(K, top=SIG_I), SIG_I * (1 - 0.65 * 0.3 ** np.arange(1, n_inner + 1))])
    return gap_rule(tb, kb, geometric(K), n_lab=n_lab, n_al=n_al)


def dual_bounds(m, L, n_rad, Kj, p, nal, bubbles=(0, 0), quad=QUAD):
    """Optimized dual for the three drives of order m; returns the separable family and, per
    drive, the bound (real-field J/s^2), the electric L2 norm, the coefficients and checks."""
    sep = Separable(L=L, n_rad=n_rad, m=m)
    fam = [sep]
    if Kj:
        fam.append(Jumps(geometric(Kj), geometric(Kj, top=SIG_I), p, nal))
    if bubbles[0]:
        fam.append(BBubbles(*bubbles))
    K, G = assemble(fam, regions(**quad))
    out = {}
    for case in CASES:
        b, c, info = solve_dual(K, sep, case)
        out[case] = dict(bound=b, E_L2=float(np.sqrt(c @ G @ c)), coef=c, **info)
    return sep, out


def dual_trace(sep, coef, case, xs):
    """Total tangential trace d_theta Phi + d_phi Psi / sin(theta) at phi = 0 (volts)."""
    from experiments.gap.dipole_reference_hp import dF_dtheta

    th = np.arccos(xs)
    return V0 * dF_dtheta(sep.m, case, th) + sep.m * sep.psi(coef[: sep.n], xs) / np.sin(th)


def main(ms=(1, 2)):
    path = Path("experiments/gap/results/electric_dual_2026-12-07.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    for m in ms:
        rows = []
        for cfg in CONFIGS[m]:
            sep, res = dual_bounds(m, *cfg)
            L, n_rad, Kj, p, nal, bub = cfg
            rows.append({"L": L, "n_rad": n_rad, "jump_elements": Kj, "jump_degree": p, "jump_along": nal,
                         "bubbles": list(bub),
                         **{c: {k: v for k, v in res[c].items() if k != "coef"} for c in CASES}})
            print(f"m={m} {cfg}: " + " | ".join(f"{c[:4]} {res[c]['bound']:.7e} E={res[c]['E_L2']:.3e} "
                                               f"drop={res[c]['dropped']}" for c in CASES), flush=True)
        _, q = dual_bounds(m, *BEST, quad=dict(K=10, n_lab=18, n_al=18))
        out[f"m{m}"] = {"configs": rows, "quadrature_check_best_K10_n18": {c: q[c]["bound"] for c in CASES}}
        print(f"m={m} quadrature check of the best space (K=10, 18 nodes):",
              out[f"m{m}"]["quadrature_check_best_K10_n18"], flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys

    main(tuple(int(a) for a in sys.argv[1:]) or (1, 2))
