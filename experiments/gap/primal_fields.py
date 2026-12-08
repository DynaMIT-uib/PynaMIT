"""Field and vector potential of the dipole reference's basis functions at arbitrary points.

Independent of the energy assembly, for the direct checks: the energy matrix recomputed
from the fields, the dual's orthogonality to the field-aligned basis fields, line voltages
along field lines (V5) and the extended-domain reference. m >= 1. Module constants
(HP.R_M, HP.SIG_I) are read at call time, so ``separatrix_layer.upper_radius`` applies.

Mie representation, complex amplitude of exp(i m phi), x = cos(theta), s = sin(theta):

    b = curl(T r) + curl curl(P r),        A = T r + curl(P r),

* toroidal: on each shell -Lap_S T = mu0 r j_r, so T = mu0 r G_m[j_r(r, .)], with G_m the
  Green function of the m-mode surface Laplacian (the accumulation of HP.shell_toroidal);
* poloidal: P = sum_l P_l(r) S_l(x), S_l = Pbar_l^m / sqrt(2 pi), and
  P_l(r) = mu0/((2l+1) R_M) [rho^(-l-1) int_{r'<r} f rho'^l + rho^l int_{r'>r} f rho'^(-l-1)]
  with f the poloidal source of HP.shell_poloidal_source times r'^2 |dr/dsigma| (d sigma
  measure), as in HP.assemble; equivalent currents: P_l = mu0 R_I/(2l+1) (R_I/r)^(l+1).

Components:

    b_r = sum_l l(l+1) P_l S_l / r
    b_theta = i m T / s - (s / r) sum_l d_r(r P_l) S_l'
    b_phi = s T_x + (i m / (r s)) sum_l d_r(r P_l) S_l
    A_r = r T,  A_theta = i m P / s,  A_phi = s P_x.
"""

import numpy as np

from experiments.gap import dipole_reference as D
from experiments.gap import dipole_reference_hp as HP
from experiments.gap.upper_load_dipole import legendre_norm


def radial_pieces(tau_nodes, n_per, l_max, c_split=3.0):
    """The piece boundaries in sigma of HP.radial_rule (same construction)."""
    R_M, SIG_I = HP.R_M, HP.SIG_I
    br = [0.0] + sorted(t for t in tau_nodes if 0.0 < t < SIG_I * (1 - 1e-12)) + [SIG_I]
    fine = [0.0]
    for a, b in zip(br[:-1], br[1:]):
        ra, rb = R_M * (1 - a**2), R_M * (1 - b**2)
        n_sub = max(1, int(np.ceil(l_max * (ra - rb) / (c_split * rb))))
        rs = np.linspace(ra, rb, n_sub + 1)[1:]
        fine += list(np.sqrt(np.maximum(1 - rs / R_M, 0.0)))
    fine[-1] = SIG_I
    return np.array(fine)


def _lagrange(nodes, targets):
    """Matrix M with M @ values(nodes) = interpolant(targets)."""
    M = np.ones((targets.size, nodes.size))
    for j in range(nodes.size):
        for k in range(nodes.size):
            if k != j:
                M[:, j] *= (targets - nodes[k]) / (nodes[j] - nodes[k])
    return M


class PrimalFields:
    """Fields of every basis function of ``basis`` (rows: basis functions)."""

    def __init__(self, basis, l_max, n_per=16, n_w=None, n_c=None):
        if basis.m < 1:
            raise ValueError("m >= 1 only")
        self.basis, self.m, self.l_max, self.n_per = basis, basis.m, l_max, n_per
        self.n_w = n_w or max(40, int(np.ceil(0.6 * l_max)) + 8)
        self.n_c = n_c or max(48, int(np.ceil(0.3 * l_max)) + 16)
        self.ell = np.arange(self.m, l_max + 1)
        nodes = basis.tau_nodes
        r, sig, W, drds, Cg, Cr = HP.radial_rule(nodes, n_per, l_max)
        self.r, self.sig, self.W, self.drds = r, sig, W, drds
        self.fac = np.flatnonzero(basis.fac)
        f = []
        for k in range(r.size):
            s = sig[k]  # exact; 1 - r/R_M loses all digits on the shells next to R_M
            parts = HP.shell_parts(r[k], s, nodes, self.n_w, self.n_c)
            f.append(HP.shell_poloidal_source(basis, r[k], s, parts, l_max)[self.fac] * (r[k] ** 2 * drds[k]))
        self.f = np.array(f)  # (n_r, n_fac, n_l), integrated in d sigma with weights W
        self.pieces = radial_pieces(nodes, n_per, l_max)
        self.rule = D.Rule(n_per)
        self.eq = [(i, l) for i, (kind, l) in enumerate(basis.items) if kind == "eq"]
        # poloidal scalars at the radial nodes (for the gap quadrature)
        rho = r / HP.R_M
        c = HP.MU0 / ((2 * self.ell + 1) * HP.R_M)
        fl = self.f * rho[:, None, None] ** self.ell
        fh = self.f * rho[:, None, None] ** (-self.ell - 1.0)
        I_lo = np.einsum("kj,jil->kil", Cr, fl)  # r' < r_k
        I_hi = np.einsum("kj,jil->kil", Cg, fh)  # r' > r_k
        self.P_nodes = c * (rho[:, None, None] ** (-self.ell - 1.0) * I_lo + rho[:, None, None] ** self.ell * I_hi)
        self.dP_nodes = c * (-self.ell * rho[:, None, None] ** (-self.ell - 1.0) * I_lo
                             + (self.ell + 1) * rho[:, None, None] ** self.ell * I_hi)

    # --- poloidal scalars ---------------------------------------------------------------

    def _partial(self, sig_t):
        """Weights w_k (over radial nodes) of int_{sigma' < sigma_t} (r' > r) and of the
        complement, for integrands sampled at the radial nodes (interpolated in the piece)."""
        n, rule = self.n_per, self.rule
        j = int(np.clip(np.searchsorted(self.pieces, sig_t) - 1, 0, self.pieces.size - 2))
        a, b = self.pieces[j], self.pieces[j + 1]
        idx = np.arange(j * n, (j + 1) * n)
        w_hi = np.zeros(self.r.size)  # sigma' < sigma_t
        w_hi[: j * n] = self.W[: j * n]
        if j == 0:  # sigma = b z^2, z in [0, 1]
            z_nodes = np.sqrt(self.sig[idx] / b)
            zt = np.sqrt(max(sig_t, 0.0) / b)
            zq = 0.5 * zt * (rule.y + 1)
            wq = 0.5 * zt * rule.w * 2 * b * zq
            M = _lagrange(z_nodes, zq)
        else:
            sq = a + 0.5 * (sig_t - a) * (rule.y + 1)
            wq = 0.5 * (sig_t - a) * rule.w
            M = _lagrange(self.sig[idx], sq)
        w_hi[idx] += wq @ M
        w_lo = self.W - w_hi
        return w_hi, w_lo

    def poloidal(self, r):
        """P_l(r) and d_r(r P_l)(r) of every basis function at radius r (R_I <= r <= R_M)."""
        P, dP = self.poloidal_many(np.array([r]))
        return P[0], dP[0]

    def poloidal_many(self, rs):
        """P_l and d_r(r P_l) at several radii: arrays (n_r, nb, n_l)."""
        rs = np.asarray(rs, dtype=float)
        if not hasattr(self, "_fl"):
            rr = self.r / HP.R_M
            self._fl = self.f * rr[:, None, None] ** self.ell
            self._fh = self.f * rr[:, None, None] ** (-self.ell - 1.0)
        Whi = np.array([self._partial(np.sqrt(max(1.0 - r / HP.R_M, 0.0)))[0] for r in rs])
        Wlo = self.W[None, :] - Whi
        I_lo = np.einsum("pk,kil->pil", Wlo, self._fl)
        I_hi = np.einsum("pk,kil->pil", Whi, self._fh)
        rho = (rs / HP.R_M)[:, None, None]
        c = HP.MU0 / ((2 * self.ell + 1) * HP.R_M)
        nb = len(self.basis)
        P = np.zeros((rs.size, nb, self.ell.size), dtype=complex)
        dP = np.zeros_like(P)
        P[:, self.fac] = c * (rho ** (-self.ell - 1.0) * I_lo + rho**self.ell * I_hi)
        dP[:, self.fac] = c * (-self.ell * rho ** (-self.ell - 1.0) * I_lo + (self.ell + 1) * rho**self.ell * I_hi)
        for i, l in self.eq:
            il = l - self.m
            P[:, i, il] = HP.MU0 * HP.R_I / (2 * l + 1) * (HP.R_I / rs) ** (l + 1)
            dP[:, i, il] = -l * P[:, i, il]
        return P, dP

    # --- toroidal scalar ----------------------------------------------------------------

    def _sub(self, p, s, x_end, from_start=True):
        """Nodes, weights, coordinates of part p between its start and x_end (or x_end and its end)."""
        rule = self.rule if p["region"] == "C" else D.Rule(self.n_w)
        y, wy = rule.y, rule.w
        if p["region"] == "C":
            a, b = p["lo"], p["hi"]
            lo, hi = (a, x_end) if from_start else (x_end, b)
            x = 0.5 * (hi - lo) * (y + 1) + lo
            w = 0.5 * (hi - lo) * wy
            u = np.clip((p["r"] / (1.0 - x**2) - HP.R_I) / (HP.R_M - HP.R_I), 0.0, 1.0)
            return x, w, u
        if p["region"] == "N":  # x = s cosh(q), q in [w0, w1]
            qx = np.arccosh(np.clip(x_end / s, 1.0, None))
            lo, hi = (p["w0"], qx) if from_start else (qx, p["w1"])
            q = 0.5 * (hi - lo) * (y + 1) + lo
            return s * np.cosh(q), 0.5 * (hi - lo) * wy * s * np.sinh(q), (s * np.sinh(q)) ** 2 / (1 - s**2)
        # south: x = -s cosh(q), q decreasing from w1 (start, near the pole) to w0 (end)
        qx = np.arccosh(np.clip(-x_end / s, 1.0, None))
        lo, hi = (qx, p["w1"]) if from_start else (p["w0"], qx)
        q = 0.5 * (hi - lo) * (y + 1) + lo
        return -s * np.cosh(q), 0.5 * (hi - lo) * wy * s * np.sinh(q), (s * np.sinh(q)) ** 2 / (1 - s**2)

    def toroidal(self, r, xs):
        """G = T/(mu0 r) and dG/dx of every basis function at the cosines xs on the shell r."""
        basis, m, nodes = self.basis, self.m, self.basis.tau_nodes
        s = np.sqrt(max(1.0 - r / HP.R_M, 0.0))
        parts = HP.shell_parts(r, s, nodes, self.n_w, self.n_c)
        # part extents (in x) and parameter ranges
        wn = np.arcsinh(np.asarray(nodes) * np.sqrt(1 - s**2) / s)
        wn[0], wn[-1] = 0.0, np.arccosh(1.0 / s)
        K = len(nodes) - 1
        meta = [dict(region="S", w0=wn[iv], w1=wn[iv + 1]) for iv in reversed(range(K))]
        meta += [dict(region="C", lo=-s, hi=0.0), dict(region="C", lo=0.0, hi=s)]
        meta += [dict(region="N", w0=wn[iv], w1=wn[iv + 1]) for iv in range(K)]
        for p, mt in zip(parts, meta):
            p.update(mt)
            p["r"] = r
            if p["region"] == "S":
                p["lo"], p["hi"] = -s * np.cosh(mt["w1"]), -s * np.cosh(mt["w0"])
            elif p["region"] == "N":
                p["lo"], p["hi"] = s * np.cosh(mt["w0"]), s * np.cosh(mt["w1"])
        jr, _ = HP.sheet_weights(basis, r, s)
        bscale = HP.B_E * (HP.R_E / r) ** 3
        wpd = {k: ((1 + v) / (1 - v)) ** (m / 2.0) for k, v in (("S", -s), ("N", s))}
        nb = len(basis)
        A_start, acc = [], np.zeros(nb)
        tot_A = []
        for p in parts:
            if p["delta"]:
                acc = acc + wpd[p["delta"]] * jr[p["delta"]]
            A_start.append(acc.copy())
            J = basis.alpha(p["region"], p["coord"], p["tau_mid"]) * (2 * p["x"] * bscale)
            wp = ((1 + p["x"]) / (1 - p["x"])) ** (m / 2.0)
            acc = acc + (J * wp) @ p["w"]
            tot_A.append((J, wp))
        B_end, acc = [None] * len(parts), np.zeros(nb)
        for i in reversed(range(len(parts))):
            B_end[i] = acc.copy()
            J, wp = tot_A[i]
            acc = acc + (J / wp) @ parts[i]["w"]
            if parts[i]["delta"]:
                acc = acc + jr[parts[i]["delta"]] / wpd[parts[i]["delta"]]
        G = np.zeros((nb, len(xs)))
        dG = np.zeros((nb, len(xs)))
        for k, x in enumerate(xs):
            i = next(j for j, p in enumerate(parts) if p["lo"] - 1e-14 <= x <= p["hi"] + 1e-14)
            p = parts[i]
            xa, wa, ca = self._sub(p, s, x, True)
            xb, wb, cb = self._sub(p, s, x, False)
            Ja = basis.alpha(p["region"], ca, p["tau_mid"]) * (2 * xa * bscale)
            Jb = basis.alpha(p["region"], cb, p["tau_mid"]) * (2 * xb * bscale)
            A = A_start[i] + (Ja * ((1 + xa) / (1 - xa)) ** (m / 2.0)) @ wa
            B = B_end[i] + (Jb / ((1 + xb) / (1 - xb)) ** (m / 2.0)) @ wb
            wpx = ((1 + x) / (1 - x)) ** (m / 2.0)
            G[:, k] = (A / wpx + wpx * B) / (2 * m)
            dG[:, k] = (wpx * B - A / wpx) / (2 * (1 - x**2))
        return G, dG

    # --- fields at points ---------------------------------------------------------------

    def at(self, rs, xs):
        """b (3, nb, npts) and A (3, nb, npts) at the points (rs[j], xs[j])."""
        m = self.m
        nb, npt = len(self.basis), len(rs)
        b = np.zeros((3, nb, npt), dtype=complex)
        A = np.zeros((3, nb, npt), dtype=complex)
        for j, (r, x) in enumerate(zip(rs, xs)):
            G, dG = self.toroidal(r, [x])
            T, Tx = HP.MU0 * r * G[:, 0], HP.MU0 * r * dG[:, 0]
            P, dP = self.poloidal(r)
            S, Sx = legendre_norm(self.l_max, m, np.array([x]))
            S, Sx = S[:, 0] / np.sqrt(2 * np.pi), Sx[:, 0] / np.sqrt(2 * np.pi)
            s = np.sqrt(1 - x**2)
            Pp, Ppx = P @ S, P @ Sx
            dPS, dPSx = dP @ S, dP @ Sx
            b[0, :, j] = (P * (self.ell * (self.ell + 1))) @ S / r
            b[1, :, j] = 1j * m * T / s - (s / r) * dPSx
            b[2, :, j] = s * Tx + 1j * m / (r * s) * dPS
            A[0, :, j] = r * T
            A[1, :, j] = 1j * m * Pp / s
            A[2, :, j] = s * Ppx
        return b, A

    def line_integral(self, L, x0, x1, n=24):
        """int b_hat . A ds along the dipole line of apex L from cosine x0 to x1 (vector over
        basis functions). ds = L sqrt(1 + 3x^2) |dx| and b_hat = (2x, s)/sqrt(1 + 3x^2), so
        the integrand is L (2 x r T + i m P) dx."""
        y, w = np.polynomial.legendre.leggauss(n)
        x = 0.5 * (x1 - x0) * (y + 1) + x0
        wq = 0.5 * (x1 - x0) * w
        r = L * (1 - x**2)
        # b_hat . A ds = (2 x A_r + s A_theta) L dx = (2 x r T + i m P) L dx
        T = np.column_stack([HP.MU0 * rj * self.toroidal(rj, [xj])[0][:, 0] for rj, xj in zip(r, x)])
        P, _ = self.poloidal_many(r)
        S, _ = legendre_norm(self.l_max, self.m, x)
        Pp = np.einsum("pil,lp->ip", P, S / np.sqrt(2 * np.pi))
        return ((2 * x * r * T + 1j * self.m * Pp) * L) @ wq

    def grid_fields(self):
        """b at the gap quadrature of HP.assemble (radial nodes x shell nodes), with weights,
        for the energy check and volume pairings: list over radial nodes of
        (x, weights in dx, b (3, nb, nx))."""
        m, out = self.m, []
        for k, r in enumerate(self.r):
            s = self.sig[k]
            parts = HP.shell_parts(r, s, self.basis.tau_nodes, self.n_w, self.n_c)
            x = np.concatenate([p["x"] for p in parts])
            wx = np.concatenate([p["w"] for p in parts])
            G, dG = self._grid_toroidal(r, s, parts)
            T, Tx = HP.MU0 * r * G, HP.MU0 * r * dG
            S, Sx = legendre_norm(self.l_max, m, x)
            S, Sx = S / np.sqrt(2 * np.pi), Sx / np.sqrt(2 * np.pi)
            P = np.zeros((len(self.basis), self.ell.size), dtype=complex)
            dP = np.zeros_like(P)
            P[self.fac], dP[self.fac] = self.P_nodes[k], self.dP_nodes[k]
            for i, l in self.eq:
                il = l - m
                P[i, il] = HP.MU0 * HP.R_I / (2 * l + 1) * (HP.R_I / r) ** (l + 1)
                dP[i, il] = -l * P[i, il]
            sx = np.sqrt(1 - x**2)
            b = np.array([(P * (self.ell * (self.ell + 1))) @ S / r,
                          1j * m * T / sx - (sx / r) * (dP @ Sx),
                          sx * Tx + 1j * m / (r * sx) * (dP @ S)])
            out.append((x, wx, b))
        return out

    def _grid_toroidal(self, r, s, parts):
        basis, m, nb = self.basis, self.m, len(self.basis)
        jr, _ = HP.sheet_weights(basis, r, s)
        bscale = HP.B_E * (HP.R_E / r) ** 3
        wpd = {k: ((1 + v) / (1 - v)) ** (m / 2.0) for k, v in (("S", -s), ("N", s))}
        J = [basis.alpha(p["region"], p["coord"], p["tau_mid"]) * (2 * p["x"] * bscale) for p in parts]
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
        G = np.concatenate([(A[i] / wp[i] + wp[i] * B[i]) / (2 * m) for i in range(len(parts))], axis=1)
        dG = np.concatenate([(wp[i] * B[i] - A[i] / wp[i]) / (2 * (1 - p["x"] ** 2)) for i, p in enumerate(parts)],
                            axis=1)
        return G, dG

    def energy_matrix(self, P_RM, P_RI):
        """All-space energy from the fields: gap quadrature, plus the potential fields above
        R_M (P_l ~ r^(-l-1)) and below R_I (P_l ~ r^l), complex framework (2 pi)."""
        nb = len(self.basis)
        Hg = np.zeros((nb, nb), dtype=complex)
        for k, (x, wx, b) in enumerate(self.grid_fields()):
            wk = self.W[k] * self.drds[k] * self.r[k] ** 2 * 2 * np.pi / HP.MU0
            Hg += wk * np.einsum("cip,p,cjp->ij", b, wx, np.conj(b))
        l = self.ell
        ext = (P_RM * (l**2 * (l + 1) * HP.R_M)) @ P_RM.conj().T / HP.MU0
        inn = (P_RI * (l * (l + 1) ** 2 * HP.R_I)) @ P_RI.conj().T / HP.MU0
        return Hg.conj(), ext.conj(), inn.conj()
