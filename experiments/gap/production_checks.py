"""Production-relevance checks on the dipole reference.

1. Conditioning of H with resolution: size, raw and Jacobi-scaled condition numbers for the
   graded cap levels K = 1..10 (K = 1 is a single polynomial interval per cap, the
   production-like case).
2. Time integration without orthonormalization. Radau IIA and backward Euler in mass-matrix
   form (raw coefficients y, one linear solve with I(x)H + h A(x)D per step, no inverse formed),
   against the exact solution; and the V6 raw-coordinate variant, which forms H^-1 and the
   Radau stage inverse explicitly. Input sampling: zero-order against first-order hold.
3. Residual Gram diagnostic. Instantaneous responses H r = s to switch drives, winds and
   external jumps on level K against the finest level R. Gram matrix of the H-normalized
   increments, and the fraction of each increment along z = (I - P_K) g_R, g_R the Galerkin
   representer of the grazing observer on level R. That fraction is exactly what enrichment
   with g_R removes.
4. Representer enrichment V_K + span{g_G}, G < R: one function per azimuthal order, a finite
   combination of level-G basis functions, so it is conforming in the energy space and in
   the dissipation-form domain. It uses only the observer, never the forcing. Judged against
   level R for instantaneous responses and for the V6 trajectory, and compared with ordinary
   refinement. For the trajectory a second function is tested: the slowest-decaying mode of
   D v = lambda H v on level G, whose decay rate falls with every refinement level.

Run from the repository root::

    python -m experiments.gap.production_checks
"""

import json
import time
from pathlib import Path

import numpy as np

from experiments.gap import dipole_reference_hp as HP
from experiments.gap import external_jump as EJ
from experiments.gap import grazing_observer_bound as GOB
from experiments.gap import trajectory as TJ

K_REF, P_DEG, L_MAX = 10, 6, 80


class Reference:
    """All operators on the finest level R; coarser spaces as basis matrices B (fine coords)."""

    def __init__(self, m, K=K_REF, p=P_DEG, l_max=L_MAX, extra_nodes=(), n_closed=6):
        t0 = time.time()
        self.m, self.K, self.p, self.extra, self.n_closed = m, K, p, tuple(extra_nodes), n_closed
        self.basis = HP.HPBasis(m, n_closed, self.nodes(K), p, l_eq=l_max)
        self.H, self.P_RM, self.P_RI = HP.assemble(self.basis, l_max=l_max, return_RI=True)
        io = TJ.ionosphere(self.basis)
        self.io = io
        self.DP, self.DH = io["DP"], io["DH"]
        self.DA = TJ.alfven(self.basis, TJ.V_A)
        self.F = np.column_stack([EJ.load_vector(self.P_RM, m, {l: 1.0}) for l in range(m, m + 4)])
        self.Gv = GOB.observer_vector(self.P_RM, m)
        f = {}
        for name, (dphi, _) in HP.drives(m).items():
            f[f"switch {name}"] = HP.drive(self.basis, dphi)
        for l in range(m + 1, m + 4):
            wd = TJ.wind_drive(io, m, l, l)
            f[f"wind potential l={l}"] = wd["potential"]
            f[f"wind rotational l={l}"] = wd["rotational"]
        for k, l in enumerate(range(m, m + 4)):
            f[f"external jump l={l}"] = -self.F[:, k]
        self.forcings = f
        wd = TJ.wind_drive(io, m, m + 1, m + 2)
        self.s_char = HP.drive(self.basis, lambda x: HP.drives(m)["compatible_curved"][0](x) / HP.V0)
        self.s_wpot, self.s_wrot = wd["potential"], wd["rotational"]
        self.seconds = time.time() - t0

    def nodes(self, K):
        """Geometric cap mesh of level K, plus any extra nodes (kept on every level)."""
        return np.unique(np.r_[HP.geometric_nodes(K), self.extra])

    def level(self, K, p=None):
        c = HP.HPBasis(self.m, self.n_closed, self.nodes(K), p or self.p, l_eq=self.basis.items[-1][1])
        return HP.restriction(self.basis, c)

    def galerkin(self, B, s):
        res = HP.solve(B.conj().T @ self.H @ B, B.conj().T @ s)
        return B @ res["rate"]

    def representer(self, B):
        """g_B in fine coordinates: (g_B, v)_H = G(v) for every v in span(B)."""
        return self.galerkin(B, np.conj(self.Gv))

    def hnorm(self, v):
        return float(np.sqrt(abs(np.real(np.vdot(v, self.H @ v)))))

    def project(self, B):
        """Operators of the V6 trajectory on span(B)."""
        P = lambda A: B.conj().T @ A @ B  # noqa: E731
        return {"H": P(self.H), "DP": P(self.DP), "DH": P(self.DH), "DA": P(self.DA),
                "F": B.conj().T @ self.F[:, :2], "s_char": B.conj().T @ self.s_char,
                "s_wpot": B.conj().T @ self.s_wpot, "s_wrot": B.conj().T @ self.s_wrot}

    def decay_modes(self, B):
        """Decay rates and modes (fine coords) of D_sym v = lambda H v on span(B), ascending."""
        od = self.project(B)
        H, D = od["H"], TJ.dissipation(od)
        L, Li = TJ.cholesky_factor(H)
        M = Li @ (0.5 * (D + D.conj().T)) @ Li.conj().T
        ev, V = np.linalg.eigh(0.5 * (M + M.conj().T))
        return ev, B @ (Li.conj().T @ V)

    def enriched(self, K, G, dynamic=False):
        """V_K + g_G (+ the slowest decay mode of level G), H-orthonormalized additions."""
        cols = [self.level(K).astype(complex)]
        TG = self.level(G).astype(complex)
        extra = [self.representer(TG)] + ([self.decay_modes(TG)[1][:, 0]] if dynamic else [])
        for v in extra:
            B = np.column_stack(cols)
            z = v - self.galerkin(B, self.H @ v)  # H-orthogonal to the current space
            cols.append((z / self.hnorm(z))[:, None])
        return np.column_stack(cols)


# --- 1. Conditioning ------------------------------------------------------------------------


def conditioning(ref, Ks=range(1, K_REF + 1), ps=(4, 6)):
    rows = []
    for p in ps:
        for K in Ks:
            Hk = (lambda T: T.T @ ref.H @ T)(ref.level(K, p))
            d = np.sqrt(np.diag(Hk))
            ev_raw = np.linalg.eigvalsh(0.5 * (Hk + Hk.T))
            ev_s = np.linalg.eigvalsh(0.5 * (Hk + Hk.T) / np.outer(d, d))
            rows.append({"p": p, "K": K, "n": Hk.shape[0], "n_fac": int(Hk.shape[0] - (L_MAX - ref.m + 1)),
                         "cond_raw": float(ev_raw[-1] / ev_raw[0]), "cond_scaled": float(ev_s[-1] / ev_s[0])})
    return rows


# --- 2. Time integration in raw coordinates without inverses ---------------------------------


def radau_mass(H, D, F, forcing, y0, t_end, h):
    """Linkage form, raw y: (I(x)H + h A(x)D) Y = 1(x)p_n - F e(stages) + h (A(x)I) S."""
    n, A, c = H.shape[0], TJ.RADAU_A, TJ.RADAU_C
    big = np.kron(np.eye(3), H) + h * np.kron(A, D)
    p, t = H @ y0 + F @ forcing.e(0.0), 0.0
    for _ in range(int(round(t_end / h))):
        S = np.concatenate([forcing.s(t + ci * h) for ci in c])
        Fe = np.concatenate([F @ forcing.e_left(t + ci * h) for ci in c])
        rhs = np.tile(p, 3) - Fe + h * (np.kron(A, np.eye(n)) @ S)
        Y = np.linalg.solve(big, rhs)
        p = H @ Y[2 * n:] + F @ forcing.e_left(t + h)
        t += h
    return np.linalg.solve(H, p - F @ forcing.e(t))


def euler_mass(H, D, F, forcing, y0, t_end, h):
    """Backward Euler, linkage form, raw y: (H + h D) y = p_n - F e + h s."""
    big = H + h * D
    p, t = H @ y0 + F @ forcing.e(0.0), 0.0
    for _ in range(int(round(t_end / h))):
        y = np.linalg.solve(big, p - F @ forcing.e_left(t + h) + h * forcing.s(t + h))
        p = H @ y + F @ forcing.e_left(t + h)
        t += h
    return np.linalg.solve(H, p - F @ forcing.e(t))


def integration(ref, Ks=(1, 2, 8), hs=(2.5, 1.25, 0.625, 0.3125), hs_be=(0.25, 0.125, 0.0625)):
    out = {}
    for K in Ks:
        od = ref.project(ref.level(K).astype(complex))
        H, F = od["H"], od["F"]
        D = TJ.dissipation(od)
        fo = TJ.make_forcing(od)
        y0 = TJ.initial_state(od, D)
        y_ex = TJ.Exact(H, D, F).run(y0, fo, TJ.T_END, [TJ.T_END])[0]
        nrm = lambda v: np.sqrt(abs(np.real(np.vdot(v, H @ v))))  # noqa: E731
        rows = []
        for h in hs:
            row = {"h": h}
            for label, fn in (("radau_z", lambda: TJ.integrate_linkage((H, D, F), fo, y0, TJ.T_END, h, "z")),
                              ("radau_raw_explicit_inverse", lambda: TJ.integrate_linkage((H, D, F), fo, y0,
                                                                                          TJ.T_END, h, "y")),
                              ("radau_raw_mass_matrix", lambda: radau_mass(H, D, F, fo, y0, TJ.T_END, h))):
                row[label] = float(nrm(fn() - y_ex) / nrm(y_ex))
            rows.append(row)
        be = [{"h": h, "euler_raw_mass_matrix": float(nrm(euler_mass(H, D, F, fo, y0, TJ.T_END, h) - y_ex)
                                                       / nrm(y_ex))} for h in hs_be]
        out[K] = {"n": H.shape[0], "radau": rows, "backward_euler": be}
    return out


def sampling(ref, K=2, dts=(4.0, 2.0, 1.0, 0.5)):
    """Sampled inputs, smooth forcing (no jumps): zero-order hold (held s, e stepping at the
    samples) against first-order hold (s and e linear between samples), both propagated
    exactly; error against the exact continuous solution at T_END."""
    od = ref.project(ref.level(K).astype(complex))
    H, F = od["H"], od["F"]
    D = TJ.dissipation(od)
    fo = TJ.make_forcing(od)
    fo.jumps = []
    y0 = TJ.initial_state(od, D)
    ex = TJ.Exact(H, D, F)
    y_ex = ex.run(y0, fo, TJ.T_END, [TJ.T_END])[0]
    nrm = lambda v: np.sqrt(abs(np.real(np.vdot(v, H @ v))))  # noqa: E731
    n, rows = H.shape[0], []
    for dt in dts:
        held = ex.run_held(y0, fo.s, fo.e, TJ.T_END, dt)[-1]
        X = np.zeros((3 * n, 3 * n), dtype=complex)
        X[:n, :n], X[:n, n:2 * n], X[n:2 * n, 2 * n:] = -ex.M * dt, np.eye(n), np.eye(n)
        E = TJ.expm(X)
        E0, P1, P2 = E[:n, :n], dt * E[:n, n:2 * n], dt * E[:n, 2 * n:]
        z = ex.L.conj().T @ y0
        for k in range(int(round(TJ.T_END / dt))):
            t0, t1 = k * dt, (k + 1) * dt
            edot = (fo.e(t1) - fo.e(t0)) / dt
            b0 = ex.Li @ (fo.s(t0) - F @ edot)
            b1 = ex.Li @ (fo.s(t1) - F @ edot)
            z = E0 @ z + P1 @ b0 + P2 @ (b1 - b0)
        lin = ex.Li.conj().T @ z
        rows.append({"dt": dt, "zero_order_hold": float(nrm(held - y_ex) / nrm(y_ex)),
                     "first_order_hold": float(nrm(lin - y_ex) / nrm(y_ex))})
    return rows


# --- 3. Gram diagnostic and 4. enrichment -----------------------------------------------------


def responses(ref, B):
    return {name: ref.galerkin(B, s) for name, s in ref.forcings.items()}


def gram(ref, Ks=(1, 2, 4, 6)):
    """Increments against level R, the Gram spectrum and the rank-one fraction along z."""
    y_R = responses(ref, np.eye(len(ref.basis)))
    names = list(y_R)
    g_R = ref.representer(np.eye(len(ref.basis)))
    out = {"forcings": names}
    for K in Ks:
        T = ref.level(K)
        y_K = responses(ref, T)
        Dm = np.column_stack([(y_R[k] - y_K[k]) / ref.hnorm(y_R[k]) for k in names])
        rel = [ref.hnorm(Dm[:, i]) for i in range(len(names))]
        z = g_R - ref.galerkin(T, ref.H @ g_R)
        zn = ref.hnorm(z)
        N = Dm.conj().T @ ref.H @ Dm
        ev, V = np.linalg.eigh(0.5 * (N + N.conj().T))
        ev, V = ev[::-1], V[:, ::-1]
        u1 = Dm @ V[:, 0]
        rho = [abs(np.vdot(z, ref.H @ Dm[:, i])) ** 2 / (zn**2 * max(rel[i], 1e-300) ** 2) for i in range(len(names))]
        out[K] = {"rel_err": rel, "observer_rank_one_fraction": rho,
                  "gram_eigenvalue_fractions": (ev / ev.sum()).tolist(),
                  "dominant_alignment_with_z": abs(np.vdot(z, ref.H @ u1)) ** 2 / (zn**2 * ref.hnorm(u1) ** 2),
                  "observer_load": [abs(ref.Gv @ Dm[:, i]) for i in range(len(names))]}
    return out


def enrichment(ref, Ks=(1, 2, 4), Gs=(6, 8), refine=(1, 2, 3, 4, 6, 8)):
    """Relative energy-norm error against level R of the instantaneous responses."""
    y_R = responses(ref, np.eye(len(ref.basis)))
    names = list(y_R)

    def errs(B):
        y = responses(ref, B)
        return [ref.hnorm(y_R[k] - y[k]) / ref.hnorm(y_R[k]) for k in names]

    out = {"forcings": names, "refined": {}, "enriched": {}}
    for K in refine:
        T = ref.level(K)
        out["refined"][K] = {"n": T.shape[1], "rel_err": errs(T)}
    for G in Gs:
        for K in Ks:
            B = ref.enriched(K, G)
            out["enriched"][f"K={K}+g{G}"] = {"n": B.shape[1], "rel_err": errs(B)}
    return out


def slow_modes(ref, Ks=(1, 2, 4, 6, 8, K_REF)):
    """The three slowest decay rates (1/s) of D_sym v = lambda H v per level."""
    n = len(ref.basis)
    return {K: ref.decay_modes((np.eye(n) if K == K_REF else ref.level(K)).astype(complex))[0][:3].tolist()
            for K in Ks}


def trajectories(ref, spaces, t_obs=(5.0, 12.0, 30.0, 59.0), band=3.0):
    """V6 general forcing (characteristic, winds, external field with jumps) on each space.

    Besides the energy, the ionospheric sheet current K on R_I is compared with level R in
    L2 over three latitude bands: equatorward of the separatrix footprint, within +-band
    degrees of it, and poleward of it."""
    io = ref.io
    lat = np.degrees(np.arcsin(io["X"]))
    lat_sep = np.degrees(np.arcsin(HP.SIG_I))
    masks = {"equatorward": np.abs(lat) < lat_sep - band,
             "separatrix": np.abs(np.abs(lat) - lat_sep) <= band,
             "poleward": np.abs(lat) > lat_sep + band}
    out, states = {}, {}
    for label, B in spaces.items():
        od = ref.project(B)
        H, F = od["H"], od["F"]
        D = TJ.dissipation(od)
        fo = TJ.make_forcing(od)
        y0 = TJ.initial_state(od, D)
        ex = TJ.Exact(H, D, F)
        Y = ex.run(y0, fo, TJ.T_END, list(t_obs))
        states[label] = [(B @ y) @ io["Kt"] for y in Y], [(B @ y) @ io["Kp"] for y in Y]
        out[label] = {"n": H.shape[0], "U": [energy(H, y) for y in Y],
                      "P_diss": [float(np.real(np.vdot(y, 0.5 * (D + D.conj().T) @ y))) for y in Y]}
    ref_U, (Rt, Rp) = out["R"]["U"], states["R"]
    for label, v in out.items():
        v["rel_diff_U"] = [abs(a - b) / abs(b) for a, b in zip(v["U"], ref_U)]
        Kt, Kp = states[label]
        v["rel_err_K"] = {}
        for name, mk in masks.items():
            w = io["w"][mk]
            v["rel_err_K"][name] = [float(np.sqrt(np.sum(w * (abs(a[mk] - c[mk]) ** 2 + abs(b[mk] - d[mk]) ** 2))
                                                  / np.sum(w * (abs(c[mk]) ** 2 + abs(d[mk]) ** 2))))
                                    for a, b, c, d in zip(Kt, Kp, Rt, Rp)]
    share = [float(np.sum(io["w"][masks["separatrix"]] * (abs(a[masks["separatrix"]]) ** 2
                                                          + abs(b[masks["separatrix"]]) ** 2))
                   / np.sum(io["w"] * (abs(a) ** 2 + abs(b) ** 2))) for a, b in zip(Rt, Rp)]
    return {"t": list(t_obs), "separatrix_band_deg": band, "separatrix_share_of_K2_level_R": share,
            "spaces": out}


def energy(H, y):
    return 0.5 * float(np.real(np.vdot(y, H @ y)))


def main(ms=(1, 2)):
    res = {"parameters": {"K_ref": K_REF, "p": P_DEG, "l_max": L_MAX}}
    for m in ms:
        ref = Reference(m)
        print(f"m={m}: reference assembled in {ref.seconds:.0f} s, n = {len(ref.basis)}", flush=True)
        r = {"conditioning": conditioning(ref)}
        print("  conditioning done", flush=True)
        r["gram"] = gram(ref)
        print("  gram done", flush=True)
        r["enrichment"] = enrichment(ref)
        print("  enrichment done", flush=True)
        r["slow_decay_rates"] = slow_modes(ref)
        n = len(ref.basis)
        spaces = {"R": np.eye(n, dtype=complex)}
        for K in (1, 2, 4, 6, 8):
            spaces[f"K={K}"] = ref.level(K).astype(complex)
        spaces["K=1+g8"] = ref.enriched(1, 8)
        spaces["K=1+g8+v8"] = ref.enriched(1, 8, dynamic=True)
        spaces["K=2+g8+v8"] = ref.enriched(2, 8, dynamic=True)
        r["trajectories"] = trajectories(ref, spaces)
        print("  trajectories done", flush=True)
        if m == 1:
            r["integration"] = integration(ref)
            r["input_sampling_K2"] = sampling(ref)
            print("  integration and sampling done", flush=True)
        res[f"m={m}"] = r
        path = Path(__file__).parent / "results" / "production_checks_2026-12-08.json"
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
    return res


if __name__ == "__main__":
    main()
