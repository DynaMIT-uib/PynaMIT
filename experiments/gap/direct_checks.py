"""Direct checks on the dipole reference with independently evaluated primal fields.

``primal_fields.PrimalFields`` evaluates the field and vector potential of every basis
function at arbitrary points, independently of the energy assembly. Three checks:

1. Energy: the all-space energy recomputed from the fields (gap quadrature plus the
   potential fields above R_M and below R_I) against HP.assemble.
2. FAC orthogonality (B.7): the jump dual's total increment d is orthogonal to the field of
   every primal basis function, (d, v_i)_H = 0, by volume quadrature of d . conj(b_i) on the
   primal's gap rule plus the decaying exterior field. The dual is evaluated at the primal
   nodes; neither representation is used to evaluate the other.
3. Line voltages (V5). Along a dipole field line E . B0 = 0 gives
   dPhi/ds = -b_hat . dA/dt. In the gauge A = T r + curl(P r) the tangential A vanishes on
   R_I whenever the normal field there does not change, which holds for the switch rate
   and the external jump (frozen flux). Hence, for the switch rate,

       int b_hat . A_rate ds = 0                        (closed lines, footprint to footprint)
       Phi(R_M crossing) = -int_footprint^crossing b_hat . A_rate ds = dg_M(crossing),

   and for the external jump (impulse, with the potential bounded at R_M) both integrals
   vanish, with A the total (response plus external) potential. Loop voltages follow as
   differences of line voltages. The residual relative to the boundary potential is the
   check; it should converge with resolution away from the separatrix.

Run from the repository root::

    python -m experiments.gap.direct_checks
"""

import json
from pathlib import Path

import numpy as np

from experiments.gap import dipole_reference_hp as HP
from experiments.gap import electric_dual as ED
from experiments.gap import external_jump as EJ
from experiments.gap import primal_fields as PF
from experiments.gap.upper_load_dipole import legendre_norm

RESULTS = Path(__file__).parent / "results" / "direct_checks_2026-12-08.json"


def dual_regions_at(r, x):
    """Region dicts of the dual families at the points (r, x) of one primal shell."""
    L = r / (1 - x**2)
    xI = np.sqrt(np.maximum(1 - ED.R_I / L, 0.0))
    out = []
    closed = L < ED.R_M
    if closed.any():
        xc, Lc, xIc = x[closed], L[closed], xI[closed]
        out.append((closed, dict(region="closed", L=Lc, x=xc, lab=np.sqrt(1 - Lc / ED.R_M),
                                 al=xc / xIc, dal_dx=1.0 / xIc)))
    for name, sign in (("north", 1.0), ("south", -1.0)):
        sel = (~closed) & (np.sign(x) == sign)
        if sel.any():
            xs, Ls, xIs = x[sel], L[sel], xI[sel]
            tau = np.sqrt(np.maximum(1 - ED.R_M / Ls, 1e-18))  # nodes within 1e-9 of the separatrix
            out.append((sel, dict(region=name, L=Ls, x=xs, lab=tau, al=(sign * xs - tau) / (xIs - tau),
                                  dal_dx=sign / (xIs - tau))))
    return out


def dual_field_at(setup, coefs, r, x):
    """Total increments d (3, npts, ncols) of the dual for the coefficient columns at the points."""
    m = setup["sep"].m
    coefs = coefs.reshape(coefs.shape[0], -1)
    d = np.zeros((3, x.size, coefs.shape[1]), dtype=complex)
    for sel, reg in dual_regions_at(r, x):
        Fs = [f.fields(reg) for f in setup["fam"]]
        F = {k: np.concatenate([Fi[k] for Fi in Fs], axis=0) for k in Fs[0]}
        Cc, _ = ED.curl_and_e(F, reg, m)
        d[:, sel, :] = -np.einsum("cnp,nf->cpf", Cc, coefs)
    return d


def orthogonality(m=1, K=6, p=6, l_max=80, degrees=None):
    """(d, v_i)_H / (|d| |v_i|) for every primal basis function and each external degree."""
    degrees = degrees or [m, m + 1]
    basis = HP.HPBasis(m, 6, HP.geometric_nodes(K), p, l_eq=l_max)
    H, P_RM, P_RI = HP.assemble(basis, l_max=l_max, return_RI=True)
    pf = PF.PrimalFields(basis, l_max)
    Hg, ext, inn = pf.energy_matrix(P_RM, P_RI)
    d = np.sqrt(np.real(np.diag(H)))
    energy_check = float(np.abs((Hg + ext + inn - H) / np.outer(d, d)).max())
    setup = EJ.dual_setup(m)
    sols = {l: EJ.dual_solve(setup, {l: 1.0}, m) for l in degrees}
    nb = len(basis)
    C = np.column_stack([sols[l]["c"] for l in degrees])
    pair = np.zeros((nb, len(degrees)), dtype=complex)
    dnorm2 = np.zeros(len(degrees))
    for k, (x, wx, b) in enumerate(pf.grid_fields()):
        wk = pf.W[k] * pf.drds[k] * pf.r[k] ** 2 * 2 * np.pi / HP.MU0
        dk = dual_field_at(setup, C, np.full_like(x, pf.r[k]), x)
        pair += wk * np.einsum("cip,p,cpf->if", np.conj(b), wx, dk)
        dnorm2 += wk * np.real(np.einsum("cpf,p,cpf->f", np.conj(dk), wx, dk))
    pair = {l: pair[:, i] for i, l in enumerate(degrees)}
    dnorm2 = {l: float(dnorm2[i]) for i, l in enumerate(degrees)}
    # exterior: decaying potential fields above R_M, from the normal components on R_M
    xg, wg = np.polynomial.legendre.leggauss(400)
    S, _ = legendre_norm(l_max, m, xg)
    S = S / np.sqrt(2 * np.pi)
    ell = pf.ell
    beta_v = P_RM * (ell * (ell + 1)) / HP.R_M
    out = {"energy_check_max_scaled": energy_check, "K": K, "n_basis": nb, "degrees": {}}
    kinds = np.array([kind for kind, _ in basis.items])
    for l in degrees:
        rM = np.full_like(xg, HP.R_M * (1 - 1e-13))
        dM = dual_field_at(setup, sols[l]["c"], rM, xg)[:, :, 0]
        beta_d = (S * (2 * np.pi * wg)) @ dM[0]  # coefficients of d_r on the orthonormal harmonics
        ext_pair = (HP.R_M**3 / HP.MU0) * (np.conj(beta_v) * beta_d[None, :] / (ell + 1)).sum(axis=1)
        ext_norm = (HP.R_M**3 / HP.MU0) * float(np.sum(np.abs(beta_d) ** 2 / (ell + 1)))
        tot = pair[l] + ext_pair
        dn = np.sqrt(dnorm2[l] + ext_norm)
        rel = np.abs(tot) / (dn * d)
        out["degrees"][l] = {"max_rel": {kd: float(rel[kinds == kd].max()) for kd in np.unique(kinds)},
                             "median_rel_fac": float(np.median(rel[basis.fac])),
                             "d_norm_complex": dn, "dual_U_D": sols[l]["U_D"]}
    return out


# --- V5 line voltages ---------------------------------------------------------------------


def line_voltages(m=1, Ks=(1, 4, 8), p=6, l_max=80, case="compatible_curved", K_fine=8):
    """Residuals of the line-voltage identities for the switch rate and the external jump."""
    fine = HP.HPBasis(m, 6, HP.geometric_nodes(K_fine), p, l_eq=l_max)
    H, P_RM, P_RI = HP.assemble(fine, l_max=l_max, return_RI=True)
    pf = PF.PrimalFields(fine, l_max)
    dphi, _ = HP.drives(m)[case]
    s_sw = HP.drive(fine, dphi)
    F1 = EJ.load_vector(P_RM, m, {m: 1.0})
    eh = EJ.complex_coeff({m: 1.0}, m)[m]
    # lines: closed (apex below R_M) and upper-connected (tau on R_M)
    closed_L = HP.R_M * np.array([0.75, 0.85, 0.93, 0.98])
    upper_tau = np.array([0.02, 0.1, 0.3, 0.6, 0.85])
    upper_L = HP.R_M / (1 - upper_tau**2)

    def li(L, x0, x1):
        return pf.line_integral(L, x0, x1, n=40)

    def ext_li(L, x0, x1, n=40):
        """Line integral of the external field's A (interior potential, P_m(r) ~ r^m)."""
        y, w = np.polynomial.legendre.leggauss(n)
        x = 0.5 * (x1 - x0) * (y + 1) + x0
        wq = 0.5 * (x1 - x0) * w
        r = L * (1 - x**2)
        S, _ = legendre_norm(m, m, x)
        Pext = -eh * r * (r / HP.R_M) ** (m - 1) / (m + 1) * S[0] / np.sqrt(2 * np.pi)
        return float(np.real(0)) + (1j * m * Pext * L) @ wq

    rows = {"closed_L_over_RM": (closed_L / HP.R_M).tolist(), "upper_tau": upper_tau.tolist(), "levels": {}}
    # line integrals of every basis function (fine coordinates) once
    LC = {L: li(L, -np.sqrt(1 - HP.R_I / L), np.sqrt(1 - HP.R_I / L)) for L in closed_L}
    LN = {L: li(L, np.sqrt(1 - HP.R_M / L), np.sqrt(1 - HP.R_I / L)) for L in upper_L}
    LS = {L: li(L, -np.sqrt(1 - HP.R_I / L), -np.sqrt(1 - HP.R_M / L)) for L in upper_L}
    EC = {L: ext_li(L, -np.sqrt(1 - HP.R_I / L), np.sqrt(1 - HP.R_I / L)) for L in closed_L}
    EN = {L: ext_li(L, np.sqrt(1 - HP.R_M / L), np.sqrt(1 - HP.R_I / L)) for L in upper_L}
    ES = {L: ext_li(L, -np.sqrt(1 - HP.R_I / L), -np.sqrt(1 - HP.R_M / L)) for L in upper_L}
    for K in Ks:
        c = HP.HPBasis(m, 6, HP.geometric_nodes(K), p, l_eq=l_max)
        T = HP.restriction(fine, c)
        Hc = T.T @ H @ T
        y_sw = T @ HP.solve(Hc, T.T @ s_sw)["rate"]
        y_j = -(T @ HP.solve(Hc, T.T @ F1)["rate"])
        g_scale = float(np.max(np.abs(dphi(np.linspace(-1, 1, 201)))))
        row = {"switch": {}, "jump": {}}
        # switch: closed lines -> 0; upper lines: -int = dg_M(crossing) (north), +int (south)
        row["switch"]["closed_rel"] = [float(abs(LC[L] @ y_sw) / g_scale) for L in closed_L]
        row["switch"]["upper_north_rel"] = [float(abs(-(LN[L] @ y_sw) - dphi(np.array([t]))[0]) / g_scale)
                                           for L, t in zip(upper_L, upper_tau)]
        row["switch"]["upper_south_rel"] = [float(abs((LS[L] @ y_sw) - dphi(np.array([-t]))[0]) / g_scale)
                                           for L, t in zip(upper_L, upper_tau)]
        # jump: all line integrals of the total potential vanish; scale: the external field's own
        jscale = max(abs(EN[L]) for L in upper_L)
        row["jump"]["closed_rel"] = [float(abs(LC[L] @ y_j + EC[L]) / jscale) for L in closed_L]
        row["jump"]["upper_north_rel"] = [float(abs(LN[L] @ y_j + EN[L]) / jscale) for L in upper_L]
        row["jump"]["upper_south_rel"] = [float(abs(LS[L] @ y_j + ES[L]) / jscale) for L in upper_L]
        rows["levels"][K] = row
    return rows


def main(parts=("o1", "o2", "v1", "v2")):
    """Parts: o<m> orthogonality, v<m> line voltages; results accumulate in one file."""
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for part in parts:
        m = int(part[1])
        if part[0] == "o":
            res[f"orthogonality_m{m}"] = orthogonality(m)
        else:
            res[f"line_voltages_m{m}"] = line_voltages(m)
        RESULTS.write_text(json.dumps(res, indent=1, default=float))
        print(part, "done", flush=True)
    return res


if __name__ == "__main__":
    import sys

    main(tuple(sys.argv[1:]) or ("o1", "o2", "v1", "v2"))
