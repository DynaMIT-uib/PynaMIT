"""Extended-domain reference for the upper boundary (dipole, external jump).

Is the two-channel boundary consistent, and how sensitive is it to its exterior data at the
tangency? The jump is the perfect-conductor limit of a rapid external ramp (B.7).

* Extended model: the frozen model with its upper boundary at R_M2 = 2.5 R_E, driven by a far
  external field (sources outside R_M2) that jumps. Between R_X and R_M2 its exterior is
  ideal and inertia-free like the gap, and nothing marks the lines that touch R_X.
* Reduced model: the frozen model with its upper boundary at R_X = 1.5 R_E, driven by exterior
  data constructed jointly from the extended solution:
  - the external field at R_X: the far field plus the field of the extended currents above
    R_X (Gauss split at R_X, from the poloidal sources of ``primal_fields``);
  - the potential impulse on R_X: by ideality, Psi(R_X) = -int b_hat . dA ds from the
    footprint, where Psi = 0 and the tangential A vanishes (frozen flux), to the crossing.

Variants of the reduced data:

* consistent: both, as above;
* magnetic only: Psi = 0 (a bounded exterior potential carries no impulse, so a reduced model
  fed only MAGE's magnetic field change sees this);
* naive: the far field only (the isolated external harmonic of B.7 and B.10);
* rule 4: consistent, with the part of Psi linear along the field removed near the grazing
  circle (the production compatibility rule of upper_boundary.rst applied to this potential);
* rule 4 + regularity: the same, plus a potential localized at the grazing circle whose
  amplitude makes the discrete electric impulse along B0 vanish at the grazing point.

The reduced responses are compared with the extended one at R_I (ionospheric electric field
and field-aligned current), in latitude bands away from both separatrix footprints.

Run from the repository root::

    python -m experiments.gap.extended_reference
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.polynomial import legendre as LEG

from experiments.gap import dipole_reference as D
from experiments.gap import dipole_reference_hp as HP
from experiments.gap import external_jump as EJ
from experiments.gap import primal_fields as PF
from experiments.gap import production_checks as PC
from experiments.gap import trajectory as TJ
from experiments.gap.separatrix_layer import Observer, tied, upper_radius
from experiments.gap.upper_load_dipole import legendre_norm

R_X = D.R_M
R_M2 = 2.5 * D.R_E
K2, P2, LMAX = 6, 6, 80
N_CLOSED2 = 16  # closed-band functions of the extended model (its closed region includes the band between the footprints)
# The reference is not converged between the footprints (minimal specification, B.12): with
# K2, N_CLOSED2 = 8, 6 the E error there reads 7.5-10 % instead of 2-3 %, and the field-aligned
# current below R_X's footprint 0.3 % instead of 12 %, while the reduced model is unchanged.
N_TAU = 48
RESULTS = Path(__file__).parent / "results" / "extended_reference_2026-12-08.json"


def far_P(eh, m, r, x, R_out):
    """Poloidal scalar of the far field of degree m (interior potential inside R_out)."""
    S, _ = legendre_norm(m, m, x)
    return -eh * r * (r / R_out) ** (m - 1) / (m + 1) * S[0] / np.sqrt(2 * np.pi)


def extended(m):
    """Extended jump response, its exterior data at R_X, and its observables at R_I."""
    with upper_radius(R_M2):
        # no separatrix half-sheets in the extended model: the reduced model has no sheet
        # function on the line through tau_2 and could not represent one
        basis = HP.HPBasis(m, N_CLOSED2, HP.geometric_nodes(K2), P2, sheets=False, l_eq=LMAX)
        H, P_RM, P_RI = HP.assemble(basis, l_max=LMAX, return_RI=True)
        pf = PF.PrimalFields(basis, LMAX)
        F = EJ.load_vector(P_RM, m, {m: 1.0})
        # Regular extended exterior: beta(0) = 0 on the innermost cap intervals, so the current
        # amplitude stays finite at R_M2's own separatrix (no 1/tau' layer there). The reduced
        # cap basis cannot represent that layer, which lies on lines crossing R_X at tau_2.
        cons = np.zeros((2, len(basis)))
        for k, side in enumerate(("north", "south")):
            for j in range(basis.degs[0] + 1):
                cons[k, basis.items.index((side, (0, j)))] = basis.beta(0, j, np.array([0.0]))[0]
        dy = -HP.solve(H, F, cons)["rate"]
        eh = EJ.complex_coeff({m: 1.0}, m)[m]
        ell = pf.ell
        # Gauss split at R_X: field of the currents above R_X, plus the far field
        w_hi, _ = pf._partial(np.sqrt(1 - R_X / HP.R_M))
        rr = pf.r / HP.R_M
        I_ext = np.einsum("k,kil->il", w_hi, pf.f * rr[:, None, None] ** (-ell - 1.0))
        P_ext = HP.MU0 / ((2 * ell + 1) * HP.R_M) * (R_X / HP.R_M) ** ell * I_ext
        br = (dy[pf.fac] @ P_ext) * ell * (ell + 1) / R_X
        br_far = np.zeros(ell.size, dtype=complex)
        br_far[0] = -m * eh * (R_X / HP.R_M) ** (m - 1)

        def total_line(L, x0, x1, n=40):
            y, w = LEG.leggauss(n)
            x = 0.5 * (x1 - x0) * (y + 1) + x0
            wq = 0.5 * (x1 - x0) * w
            r = L * (1 - x**2)
            return pf.line_integral(L, x0, x1, n) @ dy + (1j * m * far_P(eh, m, r, x, HP.R_M) * L) @ wq

        # samples on both sides of tau_2, where the line through R_X touches R_M2 (the extended
        # model's own separatrix, at which its solution is singular)
        tau2 = np.sqrt(1 - R_X / HP.R_M)
        tq, _ = LEG.leggauss(N_TAU // 2)
        taus = np.r_[0.5 * tau2 * (tq + 1), tau2 + 0.5 * (1 - tau2) * (tq + 1)]
        psi = {"N": [], "S": []}
        for t in taus:
            L = R_X / (1 - t**2)
            xI = np.sqrt(1 - HP.R_I / L)
            psi["N"].append(-total_line(L, t, xI))
            psi["S"].append(total_line(L, -xI, -t))
        # ideality on the closed lines of the extended model below R_X (a check of its solution)
        closed_check = []
        for fr in (0.8, 0.95):
            L = fr * R_X
            xI = np.sqrt(1 - HP.R_I / L)
            closed_check.append(abs(total_line(L, -xI, xI)) / max(abs(np.array(psi["N"]))))
        io = TJ.ionosphere(basis)
        obs = Observer(SimpleNamespace(io=io, basis=basis, m=m, P_RI=P_RI))
        f = obs.fields(dy)
        # the extended cap mesh mapped to crossing cosines on R_X (reduced mesh nodes)
        tp = HP.geometric_nodes(K2)[1:-1]
        mapped = np.sqrt(1 - R_X * (1 - tp**2) / HP.R_M)
        out = dict(taus=taus, tau2=tau2, psi={k: np.array(v) for k, v in psi.items()}, br=br + br_far,
                   br_far=br_far, ell=ell, X=obs.X, E=f["E"], jr=dy @ obs.Jr, lat_sep=obs.lat_sep,
                   closed_check=closed_check, mapped_nodes=mapped)
    return out


def fit_potential(ext, deg=None):
    """Callable Psi(x) on R_X from the hemispheric samples: Legendre interpolation in tau on
    [0, tau_2] and [tau_2, 1] separately. Also the one-sided values and x-derivatives at the
    grazing point, which must agree between the hemispheres."""
    taus, t2 = ext["taus"], ext["tau2"]
    n = taus.size // 2
    deg = deg or n - 1
    pieces = [(0.0, t2, slice(0, n)), (t2, 1.0, slice(n, None))]
    coef = {}
    for h in ("N", "S"):
        coef[h] = []
        for a, b, sl in pieces:
            y = 2 * (taus[sl] - a) / (b - a) - 1
            coef[h].append(np.linalg.lstsq(LEG.legvander(y, deg), ext["psi"][h][sl], rcond=None)[0])

    def ev(h, tau, der=False):
        out = np.zeros(tau.shape, dtype=complex)
        for (a, b, _), c in zip(pieces, coef[h]):
            sel = (tau >= a) & (tau <= b) if b == 1.0 else (tau >= a) & (tau < b)
            y = 2 * (tau[sel] - a) / (b - a) - 1
            out[sel] = LEG.legval(y, LEG.legder(c)) * 2 / (b - a) if der else LEG.legval(y, c)
        return out

    def psi(x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.where(x >= 0, ev("N", np.abs(x)), ev("S", np.abs(x)))
        v0 = 0.5 * (ev("N", np.array([0.0]))[0] + ev("S", np.array([0.0]))[0])
        return np.where(x == 0, v0, out)

    vN, vS = ev("N", np.array([0.0]))[0], ev("S", np.array([0.0]))[0]
    dN, dS = ev("N", np.array([0.0]), True)[0], -ev("S", np.array([0.0]), True)[0]  # d/dx at 0+ and 0-
    scale = np.abs(ext["psi"]["N"]).max()
    info = {"grazing_value_mismatch_rel": float(abs(vN - vS) / scale),
            "grazing_slope_mismatch_rel": float(abs(dN - dS) / max(abs(dN), abs(dS))),
            "abs_d_dx_at_grazing": [float(abs(dN)), float(abs(dS))]}
    return psi, 0.5 * (dN + dS), info


def grazing_trace(ref, y, e_complex, dpsi_dx):
    """Electric impulse along B0 at the grazing point of R_X, i.e. E_theta at x = 0:
    -i m P_total(R_X, 0) + (1/R_X) dPsi/dx(0), with P_total the response plus the external
    field (complex amplitudes)."""
    m, ell = ref.m, np.arange(ref.m, ref.m + ref.P_RM.shape[1])
    S0 = legendre_norm(ell[-1], m, np.array([0.0]))[0][:, 0] / np.sqrt(2 * np.pi)
    P_resp = (y @ ref.P_RM) @ S0
    P_ext = sum(-e * R_X / (l + 1) * S0[l - m] for l, e in e_complex.items())
    return -1j * m * (P_resp + P_ext) + dpsi_dx / R_X


def study(m, Ks=(1, 4, PC.K_REF), band=3.0, cache_dir=Path("/tmp"), n_closed=6):
    cache = cache_dir / f"extended_reference_m{m}.pkl"
    if cache.exists():
        import pickle

        ext = pickle.loads(cache.read_bytes())
    else:
        import pickle

        ext = extended(m)
        try:
            cache.write_bytes(pickle.dumps(ext))
        except OSError:
            pass
    psi_c, d0, fit = fit_potential(ext)
    # tau_2 (the extended model's own separatrix) and the extended cap mesh as reduced cap
    # nodes on every level, so that the reduced spaces can represent the extended solution
    ref = PC.Reference(m, extra_nodes=(ext["tau2"], *ext["mapped_nodes"]), n_closed=n_closed)
    obs = Observer(ref)
    ell = ext["ell"]
    e_cons = {int(l): -b / l for l, b in zip(ell, ext["br"])}  # complex coefficients
    e_naive = {int(l): -b / l for l, b in zip(ell, ext["br_far"]) if abs(b) > 0}
    real = lambda e: {l: v / (-1j * np.sqrt(2)) for l, v in e.items()}  # noqa: E731  (EJ convention)
    F_cons = EJ.load_vector(ref.P_RM, m, real(e_cons))
    F_naive = EJ.load_vector(ref.P_RM, m, real(e_naive))
    s_psi = HP.drive(ref.basis, psi_c)
    # rule 4 applied to the potential: remove its part linear along the field near grazing
    w4 = 0.15

    def psi_rule4(x):
        x = np.asarray(x, dtype=float)
        return psi_c(x) - d0 * x * np.exp(-((x / w4) ** 2))

    s_rule4 = HP.drive(ref.basis, psi_rule4)
    wc = 0.05
    corr = lambda x: np.asarray(x, dtype=float) * np.exp(-((np.asarray(x, dtype=float) / wc) ** 2))  # noqa: E731
    s_corr = HP.drive(ref.basis, corr)
    variants = {"consistent": (-F_cons + s_psi, e_cons, d0), "magnetic only": (-F_cons, e_cons, 0.0),
                "naive": (-F_naive, e_naive, 0.0), "rule 4": (-F_cons + s_rule4, e_cons, 0.0)}
    # observables on a common grid
    xc = np.linspace(-0.995, 0.995, 3999)
    latc = np.degrees(np.arcsin(xc))
    l1, l2 = obs.lat_sep, ext["lat_sep"]
    masks = {"below R_X footprint": np.abs(latc) < l1 - band,
             "between footprints": (np.abs(latc) > l1 + band) & (np.abs(latc) < l2 - band),
             "above R_M2 footprint": np.abs(latc) > l2 + band}

    def on_grid(X, comps):
        o = np.argsort(X)
        return [np.interp(xc, X[o], c[o].real) + 1j * np.interp(xc, X[o], c[o].imag) for c in comps]

    ref_E, ref_j = on_grid(ext["X"], ext["E"]), on_grid(ext["X"], [ext["jr"]])
    away = masks["below R_X footprint"] | masks["between footprints"] | masks["above R_M2 footprint"]
    glob = {"E": np.sqrt(sum(np.mean(np.abs(c[away]) ** 2) for c in ref_E)),
            "j_r": np.sqrt(np.mean(np.abs(ref_j[0][away]) ** 2))}  # RMS away from both footprints

    def compare(y):
        f = obs.fields(y, ew=0.0)
        E, j = on_grid(obs.X, f["E"]), on_grid(obs.X, [y @ obs.Jr])
        res = {}
        for q, a, b in (("E", E, ref_E), ("j_r", j, ref_j)):
            res[q] = {name: float(np.sqrt(sum(np.mean(np.abs(u[mk] - v[mk]) ** 2) for u, v in zip(a, b))) / glob[q])
                      for name, mk in masks.items()}
        return res

    out = {"extended": {"R_M2_over_RE": R_M2 / D.R_E, "lat_sep_R_X": l1, "lat_sep_R_M2": l2, "fit": fit,
                        "closed_line_ideality": [float(v) for v in ext["closed_check"]]},
           "variants": {}}
    for K in Ks:
        B = tied(ref, K, 0.0)
        for name, (s, e, slope) in variants.items():
            y = ref.galerkin(B, s)
            out["variants"].setdefault(name, {})[K] = {"vs_extended": compare(y),
                                                       "grazing_trace": abs(grazing_trace(ref, y, e, slope))}
        # rule 4 + regularity correction: lambda from zero discrete grazing trace
        y0 = ref.galerkin(B, -F_cons + s_rule4)
        y1 = ref.galerkin(B, s_corr)
        t0 = grazing_trace(ref, y0, e_cons, 0.0)
        t1 = grazing_trace(ref, y1, {}, 1.0)
        lam = -t0 / t1
        y = y0 + lam * y1
        out["variants"].setdefault("rule 4 + regularity", {})[K] = {
            "vs_extended": compare(y), "grazing_trace": abs(t0 + lam * t1), "lambda_over_d0": abs(lam / d0)}
    # the reduced model's own resolution sensitivity per variant (K = 1 against the finest)
    yK = {name: {K: ref.galerkin(tied(ref, K, 0.0), s) for K in (1, PC.K_REF)} for name, (s, _, _) in variants.items()}
    out["resolution_K1_vs_K10"] = {name: float(ref.hnorm(v[1] - v[PC.K_REF]) / ref.hnorm(v[PC.K_REF]))
                                   for name, v in yK.items()}
    out["scale"] = {"grazing_trace_naive_K1": out["variants"]["naive"][1]["grazing_trace"],
                    "psi_max": float(np.abs(ext["psi"]["N"]).max()), "d0": float(abs(d0))}
    return out


def main(ms=(1, 2)):
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for m in ms:
        res[f"m{m}"] = study(m)
        RESULTS.write_text(json.dumps(res, indent=1, default=lambda o: abs(o) if isinstance(o, complex) else float(o)))
        print("m", m, "done", flush=True)
    return res


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (1, 2))
