"""Certified bounds on the grazing observer, one azimuthal order at a time (dipole).

The observer. For a fixed azimuthal order m, expand the radial magnetic rate on R_M in
orthonormal complex harmonics, q = sum_l q_l Y_lm. The grazing observer is

    G q = d_phi (-Lap_S)^(-1) q at theta = pi/2
        = i m R_M^2 sum_l q_l Y_lm(pi/2, phi) / (l (l + 1)).

It equals d_phi Psi_M on the equator, with -Lap_S Psi_M = q, which is the rotational part
of the total trace t = d_theta Phi + d_phi Psi_M / sin(theta).

The bound (review of 8 December 2026). The decaying continuation above R_M contributes

    ||r||^2_ext = (R_M^3 / mu0) sum_l |q_l|^2 / (l + 1)

to the squared all-space norm (u, v)_H = mu0^-1 int u . conj(v) dV. Cauchy-Schwarz gives

    |G q| <= C_m ||r||_ext <= C_m ||r||_H,
    C_m^2 = mu0 R_M m^2 sum_l |Y_lm(pi/2, phi)|^2 / (l^2 (l + 1)),

and C_m is the norm of the Riesz representer g of G: zero below R_M, a decaying potential
field above it. Only l - m even contributes, and |Y_lm(pi/2)|^2 -> 1/pi^2, so the series
converges like sum l^-3.

Normalization. The constants above are for complex amplitudes of exp(i m phi), whose energy
is twice the energy of the real field Re(v exp(i m phi)). The switch energies here are
real-field energies U (J s^-2) with ||.||_real^2 = 2 U, and the real observer at phi = 0 is
Re(G v). Hence |Re G v| <= C_m ||v||_complex = sqrt(2) C_m ||v||_real: use
C_real = sqrt(2) C_m with real-field energies.

Error bounds. Let r be the exact rate, r_h a Galerkin primal in A_h and d an admissible dual
(r - d is orthogonal to the closure of A). With g_h the projection of g onto A_h and
delta_h = ||g - g_h|| = sqrt(C^2 - ||g_h||^2) <= C,

    |G(r - r_h)| = |(r - r_h, g - g_h)| <= delta_h ||r - r_h||    (Galerkin orthogonality),
    |G(r - d)|   = |(r - d, g - P g)|  <= delta_h ||r - d||        (P: projection onto A),
    ||r - r_h||^2 + ||r - d||^2 = ||d - r_h||^2 = 2 (U_D - U_P)    (hypercircle).

So t* (the exact total trace) obeys (t* - t_h)^2 + (t* - t_d)^2 <= 2 delta^2 (U_D - U_P), an
interval of half-width sqrt(delta^2 dU - (t_h - t_d)^2 / 4) about the midpoint, and
|t_h - t_d| <= 2 delta sqrt(dU) must hold. delta = C_real gives the review's bound; delta_h
needs one extra Galerkin solve on the primal space, with the observer as the load.

Run from the repository root::

    python -m experiments.gap.grazing_observer_bound
"""

import json
from pathlib import Path

import numpy as np

from experiments.gap import dipole_reference_hp as HP
from experiments.gap import electric_dual as ED
from experiments.gap.upper_load_dipole import legendre_norm

MU0, R_M, V0 = HP.MU0, HP.R_M, HP.V0
CASES = ED.CASES
K_MAX, P_DEG, L_MAX = 12, 6, 160
# Certified values use K = 10: there every numerical control (quadrature, harmonic truncation,
# roundoff) is clean. At K = 11-12 the smallest scaled eigenvalue (1e-12 to 1e-13) makes the
# incompatible energies sensitive at the 5e-4 level, so those levels are reported, not certified.
K_CERT = 10


def observer_constant(m, l_max=40000):
    """C_m (complex amplitudes) from the series, the real-field constant, and two checks."""
    P, _ = legendre_norm(l_max, m, np.array([0.0]))
    ell = np.arange(m, l_max + 1)
    Y2 = P[:, 0] ** 2 / (2 * np.pi)
    S = float(np.sum(Y2 / (ell**2 * (ell + 1.0))))
    tail = 1.0 / (4 * np.pi**2 * l_max**2)  # |Y|^2 -> 1/pi^2 on every second degree
    S_add = float(np.sum((2 * ell + 1) / (4 * np.pi) / (ell**2 * (ell + 1.0))))  # addition theorem
    C = m * np.sqrt(MU0 * R_M * S)
    # Representer: g_l = conj(i m mu0 Y_lm(pi/2) / (R_M l)); its exterior norm must equal C.
    g = m * MU0 * np.sqrt(Y2) / (R_M * ell)
    norm_g = np.sqrt(R_M**3 / MU0 * np.sum(g**2 / (ell + 1.0)))
    return {"m": m, "S": S, "tail_estimate": tail, "C_complex": float(C), "C_real": float(np.sqrt(2) * C),
            "C_addition_theorem_bound": float(m * np.sqrt(MU0 * R_M * S_add)),
            "representer_norm_minus_C": float(norm_g - C)}


def observer_vector(P_RM, m):
    """G(phi_i) for every primal basis function (complex, linear in the coefficients)."""
    l_max = m + P_RM.shape[1] - 1
    P0 = legendre_norm(l_max, m, np.array([0.0]))[0][:, 0]
    return 1j * m * R_M * (P_RM @ P0) / np.sqrt(2 * np.pi)


def primal_ladder(m, drives, Ks=range(1, K_MAX + 1), p=P_DEG, l_max=L_MAX):
    """Graded primal ladder with the observer and the distance of its representer."""
    fine = HP.HPBasis(m, 6, HP.geometric_nodes(K_MAX), P_DEG, l_eq=l_max)
    H, P_RM = HP.assemble(fine, l_max=l_max)
    Gv = observer_vector(P_RM, m)
    C = observer_constant(m)["C_complex"]
    s_f = {name: HP.drive(fine, f) for name, (f, _) in drives.items()}
    rows = []
    for K in Ks:
        c = HP.HPBasis(m, 6, HP.geometric_nodes(K), p, l_eq=l_max)
        T = HP.restriction(fine, c)
        Hc = T.T @ H @ T
        a = np.conj(T.T @ Gv)
        adj = HP.solve(Hc, a)  # U = (1/2) a^H H^-1 a, so ||g_h||^2 = 2 U
        g_h2 = 2 * adj["U"]
        row = {"K": K, "ell": float(HP.ell_of(K)), "delta_complex": float(np.sqrt(max(C**2 - g_h2, 0.0))),
               "g_h_over_C": float(np.sqrt(g_h2) / C), "min_eig": float(adj["min_eig"]), "drives": {}}
        for name, (_, dF) in drives.items():
            res = HP.solve(Hc, T.T @ s_f[name])
            y = T @ res["rate"]
            Gr = complex(Gv @ y)
            row["drives"][name] = {"U": float(res["U"] / 2), "G_r_h": [Gr.real, Gr.imag],
                                   "t0": float(dF(np.array([0.0]))[0] + Gr.real), "rate": y}
        rows.append(row)
    return fine, H, P_RM, rows


def certified(UP, UD, t_h, t_d, delta_real):
    """Observer bounds from one primal-dual pair (real-field energies)."""
    dU = UD - UP
    half = delta_real * np.sqrt(2 * dU)
    dt = t_h - t_d
    w2 = delta_real**2 * dU - dt**2 / 4
    return {"dU": dU, "primal_bound": half, "dual_bound": half,
            "consistency": {"|t_h - t_d|": abs(dt), "limit": 2 * delta_real * np.sqrt(dU),
                            "ok": bool(abs(dt) <= 2 * delta_real * np.sqrt(dU))},
            "interval": [(t_h + t_d) / 2 - np.sqrt(max(w2, 0)), (t_h + t_d) / 2 + np.sqrt(max(w2, 0))]}


def fit_law(ell, y, with_const=True):
    best = None
    for c0 in np.linspace(1, 40, 3901):
        cols = [np.ones_like(ell), 1 / (ell + c0)] if with_const else [1 / (ell + c0)]
        A = np.column_stack(cols)
        cf, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = float(np.max(np.abs(A @ cf - y)))
        if best is None or r < best[0]:
            best = (r, float(c0), cf)
    return best


def study(m, xs):
    drives = HP.drives(m)
    fine, H, P_RM, rows = primal_ladder(m, drives)
    const = observer_constant(m)
    sep, dual = ED.dual_bounds(m, *ED.BEST)
    out = {"constant": const, "cases": {}}
    th = np.arccos(xs)
    cert = [r for r in rows if r["K"] == K_CERT][0]
    for name in CASES:
        last = cert["drives"][name]
        UP, UD = last["U"], dual[name]["bound"]
        t_d_prof = ED.dual_trace(sep, dual[name]["coef"], name, xs)
        t_d = float(ED.dual_trace(sep, dual[name]["coef"], name, np.array([0.0]))[0])
        crude = certified(UP, UD, last["t0"], t_d, const["C_real"])
        sharp = certified(UP, UD, last["t0"], t_d, np.sqrt(2) * cert["delta_complex"])
        # Traces near grazing: primal ladder against the dual's ideal trace.
        prof = []
        for r in rows:
            _, dpsi = HP.observer(r["drives"][name]["rate"], P_RM, m, xs)
            prof.append(drives[name][1](xs) + dpsi.real / np.sin(th))
        prof = np.array(prof)
        sel = [i for i, r in enumerate(rows) if r["K"] >= 4]
        ell = np.array([rows[i]["ell"] for i in sel])
        r_fit, c0, coef = fit_law(ell, prof[sel])
        nb = {}
        for x0 in (0.05, 0.1, 0.3):
            msk = np.abs(xs) <= x0 + 1e-12
            rms = lambda v: float(np.sqrt(np.mean(v[msk] ** 2)))
            nb[f"|x|<={x0}"] = {"rms(t_P(K=10) - t_D)": rms(prof[K_CERT - 1] - t_d_prof),
                                "rms(t_P(K=12) - t_D)": rms(prof[-1] - t_d_prof),
                                "rms(t_P(K=4) - t_D)": rms(prof[3] - t_d_prof),
                                "rms(t_extrapolated - t_D)": rms(coef[0] - t_d_prof),
                                "rms(t_D)": rms(t_d_prof)}
        # Energy and trace laws over K = 3..10 (extrapolation, not certified).
        sel = [r for r in rows if 3 <= r["K"] <= 10]
        ell = np.array([r["ell"] for r in sel])
        U = np.array([r["drives"][name]["U"] for r in sel])
        t0 = np.array([r["drives"][name]["t0"] for r in sel])
        rU, c0U, (Us, mD) = fit_law(ell, U)
        rt, c0t, (C,) = fit_law(ell, t0, with_const=False)
        out["cases"][name] = {
            "K_certified": K_CERT, "U_primal": UP, "U_dual": UD, "bracket": (UD - UP) / UP,
            "U_primal_K12_conditioning_limited": rows[-1]["drives"][name]["U"],
            "rate_norm_bound": float(np.sqrt((UD - UP) / UP)),
            "t_primal": last["t0"], "t_dual": t_d, "Im_G_primal": last["G_r_h"][1],
            "observer_bounds_crude": crude, "observer_bounds_sharpened": sharp,
            "dual_E_L2": dual[name]["E_L2"],
            "ladder": [{"K": r["K"], "U": r["drives"][name]["U"], "t0": r["drives"][name]["t0"]} for r in rows],
            "extrapolated": {"U_star": float(Us), "D": float(-mD), "c0_energy": c0U, "max_residual_U": rU,
                             "C": float(C), "c0_trace": c0t, "max_residual_t": rt,
                             "D_over_C2": float(-mD / C**2) if abs(C) > 1e-9 else None,
                             "trace_profile_fit": {"c0": c0, "max_residual_V": r_fit},
                             "trace_extrapolated_at_0": float(coef[0][np.argmin(np.abs(xs))])},
            "neighbourhoods": nb,
        }
    out["delta_ladder"] = [{"K": r["K"], "ell": r["ell"], "delta_complex": r["delta_complex"],
                            "delta_real": float(np.sqrt(2) * r["delta_complex"]), "g_h_over_C": r["g_h_over_C"]}
                           for r in rows]
    return out, rows, H


def mixtures(rows, lambdas):
    """Drives compatible + lambda * symmetric (m = 1): the energy deficit is quadratic in the
    drive and the trace linear, so a universal deficit-trace relation must hold for every
    mixture, including the one whose trace amplitude C vanishes."""
    out = []
    sel = [r for r in rows if 3 <= r["K"] <= 10]
    ell = np.array([r["ell"] for r in sel])
    for lam in lambdas:
        U, t0 = [], []
        for r in sel:
            a, b = r["drives"]["compatible_curved"], r["drives"]["symmetric"]
            # U(lambda) from the bilinear energy: U = (1/2)||y_a + lambda y_b||^2 in real units,
            # recovered from U_a, U_b and U_{a+b} computed by linearity of the rates.
            U.append((a["U"], b["U"], r["cross"]))
            t0.append(a["t0"] + lam * b["t0"])
        Uv = np.array([ua + 2 * lam * uc + lam**2 * ub for ua, ub, uc in U])
        t0 = np.array(t0)
        rU, c0U, (Us, mD) = fit_law(ell, Uv)
        rt, c0t, (C,) = fit_law(ell, t0, with_const=False)
        out.append({"lambda": float(lam), "U_star": float(Us), "D": float(-mD), "C": float(C),
                    "D_over_C2": float(-mD / C**2) if abs(C) > 1e-6 else None,
                    "c0_energy": c0U, "c0_trace": c0t, "max_residual_U": rU,
                    "U_K3": float(Uv[0]), "U_K10": float(Uv[-1])})
    return out


def main():
    xs = np.r_[-np.linspace(0.3, 0.005, 60), 0.0, np.linspace(0.005, 0.3, 60)]
    out = {"constants": {f"m{m}": observer_constant(m) for m in range(1, 9)}}
    for m in (1, 2):
        res, rows, H = study(m, xs)
        if m == 1:
            # Cross energies for the mixture test: rates are linear in the drive.
            for r in rows:
                ya = r["drives"]["compatible_curved"]["rate"]
                yb = r["drives"]["symmetric"]["rate"]
                r["cross"] = float(np.real(np.vdot(ya, H @ yb)) / 4)  # real-field cross energy
            lam_star = -res["cases"]["compatible_curved"]["extrapolated"]["C"] / \
                res["cases"]["symmetric"]["extrapolated"]["C"]
            res["mixtures"] = mixtures(rows, [-1.0, -0.1, 0.0, lam_star, 0.1, 1.0])
            res["mixtures_lambda_star"] = float(lam_star)
        for r in rows:
            for d in r["drives"].values():
                d.pop("rate", None)
        out[f"m{m}"] = res
        for name, o in res["cases"].items():
            cb, sb = o["observer_bounds_crude"], o["observer_bounds_sharpened"]
            print(f"m={m} {name:17s} U_P={o['U_primal']:.6e} U_D={o['U_dual']:.6e} bracket={o['bracket']:.3e} "
                  f"t_h={o['t_primal']:8.2f} t_d={o['t_dual']:.1e} | crude +-{cb['primal_bound']:.1f} "
                  f"interval [{cb['interval'][0]:.1f}, {cb['interval'][1]:.1f}] | sharpened +-{sb['primal_bound']:.1f} "
                  f"interval [{sb['interval'][0]:.1f}, {sb['interval'][1]:.1f}] ok={sb['consistency']['ok']}",
                  flush=True)
    path = Path("experiments/gap/results/grazing_observer_bound_2026-12-08.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
