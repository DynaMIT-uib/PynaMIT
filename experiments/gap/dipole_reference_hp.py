"""Dipole reference, stage A, with a geometrically graded cap basis.

Same model and operators as ``dipole_reference.py``. Only the FAC cap
amplitudes change: piecewise polynomials in tau, the crossing cosine on
R_M, on a geometric mesh refined towards the separatrix footprint (tau = 0).

On each cap the current per unit tau is a polynomial on every interval:
alpha = (1 - tau^2)^(m/2) beta(tau) / tau. The innermost interval then
contains the 1/tau behaviour of the exact switch rate. The intervals are
independent, since alpha may jump between flux shells.

* Nesting. Each finer mesh adds a node towards tau = 0, and the degrees are
  nested too. A ladder assembles the energy matrix once, on its finest
  space, and obtains every coarser space by exact restriction
  (``restriction``). All members are then integrated by the same rule, so
  the primal energies rise exactly monotonically.
* Quadrature. Shells are split at the crossings of every mesh node, so the
  shell integrands are smooth on each sub-part, and the radial rule is
  broken at the same crossing cosines. The toroidal energy uses the exact
  per-shell inverse surface Laplacian, the poloidal energy the radial Green
  function, as in ``dipole_reference.py``.
* Conditioning. Thin bands next to the separatrix carry almost the field of
  the half-sheet, so the smallest Jacobi-scaled eigenvalue falls like
  tau_min^2. Each ladder row carries a roundoff probe.

``study_m`` also fits the convergence laws in ell = log(1/tau_min): the
energy U* - D/(ell + c0) and the total grazing trace C/(ell + c0), against a
power law.

Run from the repository root::

    python -m experiments.gap.dipole_reference_hp
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial import legendre as LEG

from experiments.gap import dipole_reference as D
from experiments.gap.upper_load_dipole import legendre_norm

MU0, R_E, R_I, R_M, B_E, SIG_I = D.MU0, D.R_E, D.R_I, D.R_M, D.B_E, D.SIG_I


def geometric_nodes(K, ratio=0.35):
    """tau nodes 0 < ratio^(K-1) < ... < ratio < 1, preceded by 0 (K intervals)."""
    return np.r_[0.0, ratio ** np.arange(K - 1, -1, -1.0)]


class HPBasis:
    """Closed band (Legendre in u), graded caps, separatrix half-sheets, equivalent currents."""

    def __init__(self, m, n_closed, tau_nodes, degree, sheets=True, l_eq=0):
        self.m = m
        self.tau_nodes = np.asarray(tau_nodes, dtype=float)
        self.K = len(self.tau_nodes) - 1
        self.degs = list(degree) if np.iterable(degree) else [int(degree)] * self.K
        items = [("closed", k) for k in range(n_closed)]
        for side in ("north", "south"):
            for iv in range(self.K):
                items += [(side, (iv, j)) for j in range(self.degs[iv] + 1)]
        if sheets:
            items += [("sheet_north", 0), ("sheet_south", 0)]
        if m >= 1:
            items += [("eq", l) for l in range(max(1, m), l_eq + 1)]
        self.items = items
        self.fac = np.array([k != "eq" for k, _ in items])

    def __len__(self):
        return len(self.items)

    def beta(self, iv, j, tau):
        a, b = self.tau_nodes[iv], self.tau_nodes[iv + 1]
        y = 2 * (tau - a) / (b - a) - 1
        # Scale for stability: orthonormal on the interval in the measure d tau.
        return LEG.legval(y, D.unit(j)) * np.sqrt((2 * j + 1) / (b - a))

    def interval_of(self, tau_mid):
        return int(np.clip(np.searchsorted(self.tau_nodes, tau_mid) - 1, 0, self.K - 1))

    def alpha(self, region, coord, tau_mid=None):
        """Amplitudes at the nodes of one shell part; tau_mid locates the part's basis interval."""
        out = np.zeros((len(self), coord.size))
        if region == "C":
            for i, (kind, k) in enumerate(self.items):
                if kind == "closed":
                    out[i] = LEG.legval(2 * coord - 1, D.unit(k))
            return out
        tau = np.sqrt(coord)
        fac = (1 - coord) ** (self.m / 2) / tau
        side = "north" if region == "N" else "south"
        iv = self.interval_of(tau_mid)
        for i, (kind, k) in enumerate(self.items):
            if kind == side and k[0] == iv:
                out[i] = fac * self.beta(iv, k[1], tau)
        return out


def shell_parts(r, s, tau_nodes, n_w, n_c):
    """Shell parts in increasing x, each a dict with nodes, weights, cumulative operator,
    region ("S", "C", "N"), coordinate (t on caps, u on the band), the tau midpoint of the
    quadrature interval (caps), and the sheet delta ("S" at -s, "N" at +s) at its left end.

    tau_nodes is the quadrature mesh. It must contain the basis mesh, so that every basis
    function is a polynomial in tau on every part."""
    U = np.arccosh(1.0 / s)
    wn = np.arcsinh(np.asarray(tau_nodes) * np.sqrt(1 - s**2) / s)
    wn[0], wn[-1] = 0.0, U
    rw, rc = D.Rule(n_w), D.Rule(n_c)
    parts = []
    K = len(tau_nodes) - 1
    for iv in reversed(range(K)):  # southern cap, from the pole to the rim
        w0, w1 = wn[iv], wn[iv + 1]
        x, wq, C = D.part(rw, lambda v: -s * np.cosh(w1 - v), lambda v: s * np.sinh(w1 - v), 0.0, w1 - w0)
        v = 0.5 * (w1 - w0) * (rw.y + 1)
        t = (s * np.sinh(w1 - v)) ** 2 / (1 - s**2)
        tm = 0.5 * (tau_nodes[iv] + tau_nodes[iv + 1])
        parts.append(dict(x=x, w=wq, C=C, region="S", coord=t, tau_mid=tm, delta=None))
    for a, b, first in ((-s, 0.0, True), (0.0, s, False)):
        x, wq, C = D.part(rc, lambda q: q, np.ones_like, a, b)
        u = np.clip((r / (1.0 - x**2) - R_I) / (R_M - R_I), 0.0, 1.0)
        parts.append(dict(x=x, w=wq, C=C, region="C", coord=u, tau_mid=None, delta="S" if first else None))
    for iv in range(K):  # northern cap, from the rim to the pole
        w0, w1 = wn[iv], wn[iv + 1]
        x, wq, C = D.part(rw, lambda q: s * np.cosh(q), lambda q: s * np.sinh(q), w0, w1)
        q = 0.5 * (w1 - w0) * rw.y + 0.5 * (w0 + w1)
        t = (s * np.sinh(q)) ** 2 / (1 - s**2)
        tm = 0.5 * (tau_nodes[iv] + tau_nodes[iv + 1])
        parts.append(dict(x=x, w=wq, C=C, region="N", coord=t, tau_mid=tm, delta="N" if iv == 0 else None))
    return parts


def sheet_weights(basis, r, s):
    jr = {"S": np.zeros(len(basis)), "N": np.zeros(len(basis))}
    al = {"S": np.zeros(len(basis)), "N": np.zeros(len(basis))}
    bscale = B_E * (R_E / r) ** 3
    for i, (kind, _) in enumerate(basis.items):
        if kind == "sheet_north":
            jr["N"][i] = bscale * r / R_M**2
            al["N"][i] = r / (2 * R_M**2 * s)
        elif kind == "sheet_south":
            jr["S"][i] = -bscale * r / R_M**2
            al["S"][i] = r / (2 * R_M**2 * s)
    return jr, al


def shell_toroidal(basis, r, s, parts):
    m, nb = basis.m, len(basis)
    jr, _ = sheet_weights(basis, r, s)
    bscale = B_E * (R_E / r) ** 3
    J = [basis.alpha(p["region"], p["coord"], p["tau_mid"]) * (2 * p["x"] * bscale) for p in parts]
    if m == 0:
        nleft = sum(1 for p in parts if p["x"].max() <= 0)
        F = [None] * len(parts)
        acc = np.zeros(nb)
        for i in range(nleft):
            p = parts[i]
            if p["delta"]:
                acc = acc + jr[p["delta"]]
            F[i] = acc[:, None] + J[i] @ p["C"].T
            acc = acc + J[i] @ p["w"]
        acc = np.zeros(nb)
        for i in reversed(range(nleft, len(parts))):
            p = parts[i]
            tot = J[i] @ p["w"]
            F[i] = -(acc[:, None] + tot[:, None] - J[i] @ p["C"].T)
            acc = acc + tot
            if p["delta"]:
                acc = acc + jr[p["delta"]]
        E = sum((F[i] * (p["w"] / (1 - p["x"] ** 2))) @ F[i].T for i, p in enumerate(parts))
        return 2 * np.pi * E
    xd = {"S": -s, "N": s}
    wpd = {k: ((1 + v) / (1 - v)) ** (m / 2.0) for k, v in xd.items()}
    wp = [((1 + p["x"]) / (1 - p["x"])) ** (m / 2.0) for p in parts]
    A, A_at, acc = [None] * len(parts), {}, np.zeros(nb)
    for i, p in enumerate(parts):
        if p["delta"]:
            A_at[p["delta"]] = acc.copy()
            acc = acc + wpd[p["delta"]] * jr[p["delta"]]
        g = J[i] * wp[i]
        A[i] = acc[:, None] + g @ p["C"].T
        acc = acc + g @ p["w"]
    B, B_at, acc = [None] * len(parts), {}, np.zeros(nb)
    for i in reversed(range(len(parts))):
        p = parts[i]
        g = J[i] / wp[i]
        tot = g @ p["w"]
        B[i] = acc[:, None] + (tot[:, None] - g @ p["C"].T)
        acc = acc + tot
        if p["delta"]:
            B_at[p["delta"]] = acc.copy()
            acc = acc + jr[p["delta"]] / wpd[p["delta"]]
    E = np.zeros((nb, nb))
    for i, p in enumerate(parts):
        Gg = (A[i] / wp[i] + wp[i] * B[i]) / (2 * m)
        E += (J[i] * p["w"]) @ Gg.T
    for k in ("S", "N"):
        Gd = (A_at[k] / wpd[k] + wpd[k] * B_at[k] + jr[k]) / (2 * m)
        E += np.outer(jr[k], Gd)
    return 2 * np.pi * 0.5 * (E + E.T)


def shell_poloidal_source(basis, r, s, parts, l_max):
    m = basis.m
    _, al = sheet_weights(basis, r, s)
    proj = np.zeros((len(basis), l_max - m + 1))
    for p in parts:
        a = basis.alpha(p["region"], p["coord"], p["tau_mid"])
        P, _ = legendre_norm(l_max, m, p["x"])
        proj += (a * p["w"]) @ P.T
    Ps, _ = legendre_norm(l_max, m, np.array([-s, s]))
    proj += np.outer(al["S"], Ps[:, 0]) + np.outer(al["N"], Ps[:, 1])
    ell = np.arange(m, l_max + 1)
    pref = -1j * m * B_E * (R_E / r) ** 3 * np.sqrt(2 * np.pi) / (ell * (ell + 1))
    return proj * pref[None, :]


def radial_rule(tau_nodes, n_per, l_max=0, c_split=3.0):
    """Composite radial rule in sigma = sqrt(1 - r/R_M) on [0, SIG_I], broken at the tau nodes.

    A shell's cap integrands have complex singularities at sigma = +-i tau_k/sqrt(1 - tau_k^2),
    so the pieces follow the tau mesh. The innermost piece uses sigma = b z^2 (clustered at
    R_M). For the poloidal kernel r_<^l / r_>^(l+1), each piece is further split until
    l_max (Delta r)/r <= c_split, so that rho^l varies by at most exp(c_split) across a
    piece. Returns r, sigma, the weights W in d sigma, |dr/d sigma|, and the left- and
    right-cumulative matrices in sigma (from R_M downwards, and from R_I upwards).

    The right-cumulative matrix carries the inner integral of rho^l f over r' < r. Forming it
    as the total minus the left-cumulative integral loses all precision for large l, because
    the total is dominated by rho' near 1 while the wanted integral is of order rho^l."""
    br = [0.0] + sorted(t for t in tau_nodes if 0.0 < t < SIG_I * (1 - 1e-12)) + [SIG_I]
    fine = [0.0]
    for a, b in zip(br[:-1], br[1:]):
        ra, rb = R_M * (1 - a**2), R_M * (1 - b**2)
        n_sub = max(1, int(np.ceil(l_max * (ra - rb) / (c_split * rb))))
        rs = np.linspace(ra, rb, n_sub + 1)[1:]
        fine += list(np.sqrt(np.maximum(1 - rs / R_M, 0.0)))
    fine[-1] = SIG_I
    rule = D.Rule(n_per)
    sig, W, Cs = [], [], []
    for j, (a, b) in enumerate(zip(fine[:-1], fine[1:])):
        if j == 0:
            x, w, C = D.part(rule, lambda z: b * z**2, lambda z: 2 * b * z, 0.0, 1.0)
        else:
            x, w, C = D.part(rule, lambda q: q, np.ones_like, a, b)
        sig.append(x)
        W.append(w)
        Cs.append(C)
    Wall = np.concatenate(W)
    N = Wall.size
    Cg = np.zeros((N, N))  # int from sigma = 0 (R_M) to sigma_k
    Cr = np.zeros((N, N))  # int from sigma_k to SIG_I (R_I), built without a global subtraction
    off = 0
    for x, w, C in zip(sig, W, Cs):
        n = x.size
        Cg[off:off + n, :off] = Wall[None, :off]
        Cg[off:off + n, off:off + n] = C
        Cr[off:off + n, off:off + n] = w[None, :] - C
        Cr[off:off + n, off + n:] = Wall[None, off + n:]
        off += n
    sig = np.concatenate(sig)
    return R_M * (1 - sig**2), sig, Wall, 2 * R_M * sig, Cg, Cr


def assemble(basis, n_per=16, n_w=None, n_c=None, l_max=80, quad_nodes=None, return_RI=False):
    """Energy matrix H and the poloidal scalar on R_M of every basis function.

    The quadrature follows ``quad_nodes`` (default: the basis mesh; it must contain it):
    shells are split at the crossings of every node, and the radial rule is broken at the
    same nodes and refined for the poloidal kernel up to l_max. The node counts per shell
    part grow with l_max so that the projections onto degree l_max are resolved. Coarser
    nested spaces are obtained by restriction (``restriction``), so that every member of a
    ladder is integrated with the same rule and the energies are exactly monotone.

    With return_RI, also return the poloidal scalar of every function on R_I (for the
    frozen-flux check of external jumps)."""
    m, nb = basis.m, len(basis)
    nodes = basis.tau_nodes if quad_nodes is None else np.asarray(quad_nodes, dtype=float)
    n_w = n_w or max(40, int(np.ceil(0.6 * l_max)) + 8)
    n_c = n_c or max(48, int(np.ceil(0.3 * l_max)) + 16)
    r, sig, W, drds, Cg, Cr = radial_rule(nodes, n_per, l_max if m >= 1 else 0)
    H = np.zeros((nb, nb), dtype=complex)
    fac = basis.fac
    ifac = np.flatnonzero(fac)
    Q = []  # poloidal sources of the current functions only (zero for equivalent currents)
    for k in range(r.size):
        parts = shell_parts(r[k], sig[k], nodes, n_w, n_c)
        E = shell_toroidal(basis, r[k], sig[k], parts)
        H[np.ix_(fac, fac)] += MU0 * W[k] * drds[k] * r[k] ** 4 * E[np.ix_(fac, fac)]
        if m >= 1:
            Q.append(shell_poloidal_source(basis, r[k], sig[k], parts, l_max)[fac])
    P_RM = P_RI = None
    if m >= 1:
        Q = np.array(Q)
        ell = np.arange(m, l_max + 1)
        qt = Q * (r**2 * drds)[:, None, None]
        del Q
        rho, rho_I = r / R_M, R_I / R_M
        P_RM = np.zeros((nb, ell.size), dtype=complex)
        P_RI = np.zeros((nb, ell.size), dtype=complex)
        eq_index = {l: i for i, (kind, l) in enumerate(basis.items) if kind == "eq"}
        for il, l in enumerate(ell):
            c = l * (l + 1) * MU0 / (2 * l + 1)
            f = qt[:, :, il].T
            fl, fh = f * rho**l, f * rho ** (-l - 1.0)
            inner_lo = fl @ Cr.T  # r' < r
            inner_hi = fh @ Cg.T  # r' > r
            Kl = (np.conj(f) * W) @ (rho ** (-l - 1.0) * inner_lo + rho**l * inner_hi).T
            H[np.ix_(ifac, ifac)] += c / R_M * 0.5 * (Kl + Kl.conj().T)
            P_RM[ifac, il] = MU0 / (2 * l + 1) / R_M * (fl @ W)
            P_RI[ifac, il] = MU0 / (2 * l + 1) / R_M * rho_I**l * (fh @ W)
            if l in eq_index:
                j = eq_index[l]
                col = c / R_M * R_I**2 * rho_I**l * ((np.conj(f) * rho ** (-l - 1.0)) @ W)
                H[ifac, j] += col
                H[j, ifac] += np.conj(col)
                H[j, j] += c * R_I**3
                P_RM[j, il] = MU0 / (2 * l + 1) / R_M * R_I**2 * rho_I**l
                P_RI[j, il] = MU0 * R_I / (2 * l + 1)
    if return_RI:
        return H, P_RM, P_RI
    return H, P_RM


def drive(basis, dphi_func, n_tau=64):
    """delta_s_i = -int conj(j_r,i) delta_Phi dS on R_M (footprint pull-back), per cap interval."""
    pref = 2 * np.pi * B_E * R_E**3 / R_M
    I_sheet = B_E * R_E**3 / R_M**2
    y, wy = LEG.leggauss(n_tau)
    s = np.zeros(len(basis), dtype=complex)
    for i, (kind, k) in enumerate(basis.items):
        if kind in ("north", "south"):
            iv, j = k
            a, b = basis.tau_nodes[iv], basis.tau_nodes[iv + 1]
            tau = 0.5 * (b - a) * y + 0.5 * (a + b)
            wt = 0.5 * (b - a) * wy
            sign = 1.0 if kind == "north" else -1.0
            prof = 2 * (1 - tau**2) ** (basis.m / 2) * basis.beta(iv, j, tau)  # alpha dt
            s[i] = -sign * pref * np.sum(wt * prof * dphi_func(sign * tau))
        elif kind == "sheet_north":
            s[i] = -2 * np.pi * I_sheet * dphi_func(np.array([0.0]))[0]
        elif kind == "sheet_south":
            s[i] = 2 * np.pi * I_sheet * dphi_func(np.array([0.0]))[0]
    return s


def restriction(fine, coarse, n_q=48):
    """Matrix T with coarse functions = fine functions @ T (exact for nested spaces)."""
    for t in coarse.tau_nodes:
        if not np.any(np.isclose(fine.tau_nodes, t, rtol=1e-12, atol=1e-15)):
            raise ValueError("coarse mesh is not contained in the fine mesh")
    index = {item: i for i, item in enumerate(fine.items)}
    y, wy = LEG.leggauss(n_q)
    T = np.zeros((len(fine), len(coarse)))
    for jc, (kind, k) in enumerate(coarse.items):
        if kind not in ("north", "south"):
            T[index[(kind, k)], jc] = 1.0
            continue
        ivc, dc = k
        a, b = coarse.tau_nodes[ivc], coarse.tau_nodes[ivc + 1]
        for ivf in range(fine.K):
            af, bf = fine.tau_nodes[ivf], fine.tau_nodes[ivf + 1]
            if af < a - 1e-15 or bf > b + 1e-15:
                continue
            if fine.degs[ivf] < dc:
                raise ValueError("coarse degree exceeds the fine degree")
            tau = 0.5 * (bf - af) * y + 0.5 * (af + bf)
            wt = 0.5 * (bf - af) * wy
            bc = coarse.beta(ivc, dc, tau)
            for jf in range(fine.degs[ivf] + 1):
                T[index[(kind, (ivf, jf))], jc] = np.sum(wt * bc * fine.beta(ivf, jf, tau))
    return T


def solve(H, ds, cons=None):
    """Minimize (1/2) y^H H y - Re(y^H ds), optionally with cons @ y = 0 (m = 0 net current).

    Jacobi-scaled; returns U = (1/2) ds^H y, the rate y, and the extreme eigenvalues of the
    scaled matrix (its smallest eigenvalue measures how close the basis is to dependent)."""
    if cons is not None:
        _, _, Vt = np.linalg.svd(np.atleast_2d(cons))
        Z = Vt[np.atleast_2d(cons).shape[0]:].conj().T
    else:
        Z = np.eye(H.shape[0])
    Hc = Z.conj().T @ H @ Z
    d = np.sqrt(np.real(np.diag(Hc)))
    Hs = 0.5 * (Hc + Hc.conj().T) / np.outer(d, d)
    sc = Z.conj().T @ ds
    ev = np.linalg.eigvalsh(Hs)
    L = np.linalg.cholesky(Hs)
    yc = np.linalg.solve(L.conj().T, np.linalg.solve(L, sc / d)) / d
    U = 0.5 * np.real(np.vdot(yc, sc))
    return {"U": U, "rate": Z @ yc, "min_eig": ev[0], "cond_scaled": ev[-1] / ev[0]}


def solve_switch(basis, dphi_func, **kw):
    H, P_RM = assemble(basis, **kw)
    ds = drive(basis, dphi_func)
    cons = -drive(basis, lambda x: np.ones_like(x)) if basis.m == 0 else None
    res = solve(H, ds, cons)
    res.update(P_RM=P_RM, basis=basis)
    return res


def observer(rate, P_RM, m, xs):
    """Psi_M = R_M dP/dt on R_M at cosines xs, and dPsi_M/dphi (per exp(i m phi))."""
    l_max = m + P_RM.shape[1] - 1
    P, _ = legendre_norm(l_max, m, np.asarray(xs, dtype=float))
    psi = R_M * ((rate @ P_RM) @ P) / np.sqrt(2 * np.pi)
    return psi, 1j * m * psi


def sheet_rate(rate, basis, which="sheet_north"):
    i = [k for k, (kind, _) in enumerate(basis.items) if kind == which][0]
    return 2 * np.pi * B_E * R_E**3 / R_M**2 * rate[i]


# --- Study ---------------------------------------------------------------------------------

V0 = 1.0e3
RATIO = 0.35
TRACE_X = np.array([-0.3, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.3])


# Drives Phi = V0 F(theta) cos(m phi). For m = 1 they are those of explicit_lift.py; for
# m = 2 the same polynomials in cos(theta) times sin^2(theta). "symmetric" and "asymmetric"
# have dF/dtheta = -1 on the equator (zero-mean incompatible); "compatible_curved" has
# dF/dtheta = 0 there and is curved.
DRIVES_BY_M = {
    1: {"symmetric": lambda th: np.cos(th) * np.sin(th),
        "asymmetric": lambda th: np.cos(th) * (1 + np.cos(th)) * np.sin(th),
        "compatible_curved": lambda th: np.cos(th) ** 2 * (1 + np.cos(th)) * np.sin(th)},
    2: {"symmetric": lambda th: np.cos(th) * np.sin(th) ** 2,
        "asymmetric": lambda th: np.cos(th) * (1 + np.cos(th)) * np.sin(th) ** 2,
        "compatible_curved": lambda th: np.cos(th) ** 2 * (1 + np.cos(th)) * np.sin(th) ** 2},
}


def dF_dtheta(m, name, th, h=1e-6):
    F = DRIVES_BY_M[m][name]
    return (F(th + h) - F(th - h)) / (2 * h)


def drives(m):
    """{name: (dPhi(x), dPhi/dtheta(x))} for the drives of order m (complex amplitude, real)."""
    out = {}
    for name, F in DRIVES_BY_M[m].items():
        out[name] = (lambda x, F=F: V0 * F(np.arccos(np.clip(x, -1, 1))),
                     lambda x, name=name: V0 * dF_dtheta(m, name, np.arccos(np.clip(x, -1, 1))))
    return out


def drives_m1():
    return drives(1)


def ell_of(K, ratio=RATIO):
    """log(1/tau_min) of the mesh geometric_nodes(K)."""
    return (K - 1) * np.log(1.0 / ratio)


def ladder(m, drives, K_max=8, p_max=8, ratio=RATIO, n_closed=6, l_max=80, Ks=None, ps=None,
           trace_x=None, quad=None, sheet_options=(True, False), seed=1):
    """Nested hp ladder: one assembly on the finest space, every coarser space by restriction.

    Each row also carries a roundoff probe: the relative change of U when the Jacobi-scaled
    matrix is perturbed by a symmetric random matrix of size 1e-15."""
    quad = quad or {}
    rng = np.random.default_rng(seed)
    fine = HPBasis(m, n_closed, geometric_nodes(K_max, ratio), p_max, l_eq=l_max if m else 0)
    H, P_RM = assemble(fine, l_max=l_max, **quad)
    s_f = {name: drive(fine, f) for name, (f, _) in drives.items()}
    cons_f = -drive(fine, lambda x: np.ones_like(x)) if m == 0 else None
    rows = []
    for K in Ks or range(1, K_max + 1):
        for p in ps or (2, 4, 6, p_max):
            for sheets in sheet_options:
                coarse = HPBasis(m, n_closed, geometric_nodes(K, ratio), p, sheets=sheets,
                                 l_eq=l_max if m else 0)
                T = restriction(fine, coarse)
                Hc = T.T @ H @ T
                cons = None if cons_f is None else T.T @ cons_f
                dsc = np.sqrt(np.real(np.diag(Hc)))
                N = rng.standard_normal(Hc.shape)
                N = 0.5 * (N + N.T) * 1e-15 * np.outer(dsc, dsc)
                for name, (_, dF) in drives.items():
                    sc = T.T @ s_f[name]
                    res = solve(Hc, sc, cons)
                    probe = solve(Hc + N, sc, cons)
                    y = T @ res["rate"]
                    row = {"drive": name, "K": K, "p": p, "sheets": sheets, "dof": len(coarse),
                           "ell": float(ell_of(K, ratio)),
                           "U_real": float(res["U"] / (2 if m else 1)), "min_eig": float(res["min_eig"]),
                           "roundoff_probe": float(abs(probe["U"] - res["U"]) / res["U"])}
                    if m >= 1 and trace_x is not None:
                        _, dpsi = observer(y, P_RM, m, trace_x)
                        th = np.arccos(trace_x)
                        row["total_trace"] = (dF(trace_x) + dpsi.real / np.sin(th)).tolist()
                    if sheets:
                        row["sheet_rate"] = float(abs(sheet_rate(y, fine)))
                    rows.append(row)
    return rows


def _scan(columns, y, grid):
    best = None
    for g in grid:
        A = np.column_stack(columns(g))
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = float(np.max(np.abs(A @ c - y)))
        if best is None or res < best[0]:
            best = (res, float(g), c)
    return best


def fit_laws(ell, U, t0):
    """Fit U = U* - D/(ell + c0), t0 = C/(ell + c0), and the power law U = U* - A exp(-q ell)."""
    rU, c0, (Us, mD) = _scan(lambda c: [np.ones_like(ell), 1 / (ell + c)], U, np.linspace(1, 40, 3901))
    rt, c0t, (C,) = _scan(lambda c: [1 / (ell + c)], t0, np.linspace(1, 40, 3901))
    rP, q, (UsP, _) = _scan(lambda q: [np.ones_like(ell), np.exp(-q * ell)], U, np.linspace(0.005, 1.0, 1991))
    return {"log_law": {"U_star": float(Us), "D": float(-mD), "c0": c0, "max_residual": rU},
            "trace_law": {"C": float(C), "c0": c0t, "max_residual": rt},
            "D_over_C2": float(-mD / C**2),
            "power_law": {"U_star": float(UsP), "q": q, "max_residual": rP}}


def study_m0():
    """V3 with graded caps: exact axisymmetric references, with and without the half-sheets."""
    from experiments.gap import dipole_reference as D
    from experiments.gap.axisymmetric_switch import energy_line_integral, separatrix_sheet_rate

    phi0 = D.PHI0
    ref = {
        "cos2": 2 * energy_line_integral(lambda t: -2.0 * phi0 * np.cos(t) * np.sin(t)),
        "cap": energy_line_integral(lambda t: phi0 * np.exp(-(((t - np.radians(30)) / np.radians(8)) ** 2))
                                    * (-2.0 * (t - np.radians(30)) / np.radians(8) ** 2)),
    }
    sheet_ref = abs(separatrix_sheet_rate(lambda t: -2.0 * phi0 * np.cos(t) * np.sin(t)))
    drives = {"cos2": (D.dphi_cos2, None), "cap": (D.dphi_cap, None)}
    rows = ladder(0, drives, K_max=8, p_max=12, n_closed=8, Ks=(1, 2, 4, 6, 8), ps=(4, 8, 12))
    for r in rows:
        r["rel_err"] = float((ref[r["drive"]] - r["U_real"]) / ref[r["drive"]])
    # The cap drive sits in the bulk (theta = 30 deg): raise the outer degree only.
    bulk = []
    for p_out in (12, 20, 28):  # n_tau = 64 integrates the drive for these degrees
        res = solve_switch(HPBasis(0, 8, geometric_nodes(4), [4, 4, 4, p_out]), D.dphi_cap)
        bulk.append({"outer_degree": p_out, "rel_err": float((ref["cap"] - res["U"]) / ref["cap"])})
    return {"rows": rows, "U_ref": ref, "sheet_rate_ref_A_per_s": float(sheet_ref), "cap_outer_degree": bulk}


def study_m(m, K_max=12, p_max=6, fit_K=(3, 10), l_max=160):
    """Ladders of order m for the three drives, with fits of the convergence laws.

    The fits use K = 3..10. At K = 11-12 the smallest scaled eigenvalue (1e-12 to 1e-13)
    makes the incompatible energies sensitive at the 5e-4 level to quadrature-level changes
    of H; ``truncation_study`` shows it."""
    drv = drives(m)
    rows = ladder(m, drv, K_max=K_max, p_max=p_max, ps=(4, p_max), trace_x=TRACE_X, l_max=l_max,
                  sheet_options=(True, False) if m == 1 else (True,))
    fits = {}
    i0 = int(np.flatnonzero(TRACE_X == 0.0)[0])
    for name in drv:
        for p in (4, p_max):
            sel = [r for r in rows if r["drive"] == name and r["sheets"] and r["p"] == p
                   and fit_K[0] <= r["K"] <= fit_K[1]]
            ell = np.array([r["ell"] for r in sel])
            fits[f"{name}/p={p}"] = fit_laws(ell, np.array([r["U_real"] for r in sel]),
                                             np.array([r["total_trace"][i0] for r in sel]))
    return {"rows": rows, "fits": fits, "trace_x": TRACE_X.tolist(), "l_max": l_max}


def quadrature_check(m=1):
    """The K = 8, p = 8 space with the default and a finer rule (l_max = 80)."""
    drv = drives(m)
    out = {}
    for label, q in (("default", {}), ("fine", dict(n_per=28, n_w=96, n_c=72))):
        b = HPBasis(m, 6, geometric_nodes(8), 8, l_eq=80)
        H, _ = assemble(b, **q)
        out[label] = {name: float(solve(H, drive(b, f))["U"] / 2) for name, (f, _) in drv.items()}
    return out


def truncation_study(m=1, Ks=(4, 8, 10, 12), l_maxs=(80, 120, 160, 200)):
    """Energies and grazing traces against the harmonic truncation l_max (equivalent currents
    and poloidal energy both to l_max), on the K = 12, p = 6 space and its restrictions."""
    drv = drives(m)
    out = {}
    for lm in l_maxs:
        fine = HPBasis(m, 6, geometric_nodes(12), 6, l_eq=lm)
        H, P_RM = assemble(fine, l_max=lm)
        s_f = {name: drive(fine, f) for name, (f, _) in drv.items()}
        rows = []
        for K in Ks:
            c = HPBasis(m, 6, geometric_nodes(K), 6, l_eq=lm)
            T = restriction(fine, c)
            Hc = T.T @ H @ T
            for name, (_, dF) in drv.items():
                res = solve(Hc, T.T @ s_f[name])
                _, dpsi = observer(T @ res["rate"], P_RM, m, np.array([0.0]))
                rows.append({"K": K, "drive": name, "U_real": float(res["U"] / 2),
                             "t0": float(dF(np.array([0.0]))[0] + dpsi.real[0])})
        out[str(lm)] = rows
        del H, P_RM
    return out


def main():
    out = {"m0": study_m0()}
    for m in (1, 2):
        out[f"m{m}"] = study_m(m)
    out["m1"]["quadrature"] = quadrature_check(1)
    out["m1"]["truncation"] = truncation_study(1)
    path = Path("experiments/gap/results/dipole_reference_hp_2026-12-07.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    for r in out["m0"]["rows"]:
        if r["p"] == 12:
            print(f"m=0 {r['drive']:4s} K={r['K']} sheets={r['sheets']!s:5} rel_err={r['rel_err']:+.2e} "
                  f"sheet={r.get('sheet_rate', 0.0):8.2f} min_eig={r['min_eig']:.1e}")
    print("m=0 cap, outer degree:", out["m0"]["cap_outer_degree"])
    i0 = int(np.flatnonzero(TRACE_X == 0.0)[0])
    for m in (1, 2):
        for r in out[f"m{m}"]["rows"]:
            if r["sheets"] and r["p"] == 6:
                print(f"m={m} {r['drive']:17s} K={r['K']:2d} U={r['U_real']:.6e} "
                      f"trace0={r['total_trace'][i0]:8.2f} min_eig={r['min_eig']:.1e} probe={r['roundoff_probe']:.1e}")
        for k, f in out[f"m{m}"]["fits"].items():
            print(f"m={m}", k, json.dumps(f))
    print("quadrature", out["m1"]["quadrature"])
    for lm, rows in out["m1"]["truncation"].items():
        print("l_max", lm, [(r["K"], r["drive"][:4], round(r["U_real"], 1), round(r["t0"], 3)) for r in rows])


if __name__ == "__main__":
    main()
