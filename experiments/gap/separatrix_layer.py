"""Is the separatrix current layer physical? Mechanism, consequences, sensitivity (dipole).

The slowly converging component found in B.9 sits on the field line whose apex is on R_M.

1. Short-connector diagnostic (``tied``). For upper-connected lines that cross R_M with
   tau < tau_c, the northern and southern segments get one current (alpha_N = alpha_S), and
   the two separatrix half-sheets are joined. Such a line then carries its current through
   its short part above R_M, as a closed line does. The tied space is a subspace of the
   adopted one, so every operator is a restriction; tau_c = 0 is the adopted model. This
   is a diagnostic of the mechanism, not a proposed closure. It removes the change of
   connectivity at the grazing line and moves it to lines that cross R_M at a finite angle.
2. Observables away from the separatrix footprint: the ground radial field b_r(R_I) (the
   field below the ionosphere is fixed by it), and the ionospheric electric field
   R K + E_wind. Steady states D y = s, the V6 trajectory, and trajectories driven by one
   forcing component at a time. Errors are sup-in-time over 0-30 s and 30-60 s, relative to
   the sup of the reference in the same window (1 s sampling), so that zero crossings of
   oscillating signals do not inflate them. For external driving the ground field is the
   total (external plus response).
3. Position of the upper boundary, R_M = 1.3, 1.5, 2.0 R_E, with physically identical
   forcing (winds on R_I and a uniform external field, l = m = 1).

The field-aligned current is not used as a band observable: with amplitude ~ 1/tau at the
separatrix footprint (B.3) its L2 norm is dominated by the footprint even where the
integrated current is small.

Run from the repository root::

    python -m experiments.gap.separatrix_layer [m1] [m2] [rm]
"""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.gap import dipole_reference as D
from experiments.gap import dipole_reference_hp as HP
from experiments.gap import external_jump as EJ
from experiments.gap import grazing_observer_bound as GOB
from experiments.gap import production_checks as PC
from experiments.gap import trajectory as TJ
from experiments.gap.upper_load_dipole import legendre_norm

R_I = D.R_I
TIMES = np.arange(1.0, 60.5, 1.0)
WINDOWS = {"0-30 s": (0.0, 30.0), "30-60 s": (30.0, 60.0)}
BAND = 5.0  # degrees on either side of the separatrix footprint
TAU_C = (0.35**3, 0.35**2, 0.35)  # tie lines crossing R_M closer to grazing than this
RESULTS = Path(__file__).parent / "results" / "separatrix_layer_2026-12-08.json"


@contextlib.contextmanager
def upper_radius(R_M):
    """Temporarily move the upper boundary in every module of the reference."""
    new = {"R_M": R_M, "SIG_I": np.sqrt(1.0 - D.R_I / R_M), "RHO_I": D.R_I / R_M}
    saved = [(mod, k, getattr(mod, k)) for mod in (D, HP, TJ, EJ, GOB) for k in new if hasattr(mod, k)]
    try:
        for mod, k, _ in saved:
            setattr(mod, k, new[k])
        yield
    finally:
        for mod, k, v in saved:
            setattr(mod, k, v)


def tied(ref, K, tau_c):
    """Basis matrix (fine coordinates) of level K with the short-connector tie below tau_c."""
    nodes = ref.nodes(K) if hasattr(ref, "nodes") else HP.geometric_nodes(K)
    c = HP.HPBasis(ref.m, 6, nodes, ref.p, l_eq=ref.basis.items[-1][1])
    T = HP.restriction(ref.basis, c).astype(complex)
    if tau_c <= 0:
        return T
    index = {item: i for i, item in enumerate(c.items)}
    used, cols = set(), []
    for i, (kind, k) in enumerate(c.items):
        if kind == "north" and c.tau_nodes[k[0] + 1] <= tau_c * (1 + 1e-9):
            j = index[("south", k)]
        elif kind == "sheet_north":
            j = index[("sheet_south", 0)]
        else:
            continue
        cols.append(T[:, i] + T[:, j])  # same alpha on both segments: one current through R_M
        used |= {i, j}
    return np.column_stack([T[:, i] for i in range(T.shape[1]) if i not in used] + cols)


class Observer:
    """Linear maps from fine coefficients to fields on the ionospheric quadrature nodes."""

    def __init__(self, ref, fixed_bands=False):
        io, basis, m = ref.io, ref.basis, ref.m
        self.X, self.w = io["X"], io["w"]
        lat = np.degrees(np.arcsin(self.X))
        self.lat_sep = float(np.degrees(np.arcsin(HP.SIG_I)))
        parts = HP.shell_parts(R_I, HP.SIG_I, basis.tau_nodes, 40, 48)
        bscale = HP.B_E * (HP.R_E / R_I) ** 3
        self.Jr = np.concatenate([basis.alpha(p["region"], p["coord"], p["tau_mid"]) * (2 * p["x"] * bscale)
                                  for p in parts], axis=1)
        assert self.Jr.shape[1] == self.X.size
        ell = np.arange(m, m + ref.P_RI.shape[1])
        P, _ = legendre_norm(ell[-1], m, self.X)
        self.Br = (ref.P_RI * (ell * (ell + 1) / R_I)[None, :]) @ P / np.sqrt(2 * np.pi)
        br = io["br"]
        etaP, etaH = TJ.resistances(True)
        self.Et = etaP * br**2 * io["Kt"] + etaH * br * io["Kp"]
        self.Ep = etaP * io["Kp"] - etaH * br * io["Kt"]
        sx = np.sqrt(1 - self.X**2)
        self.wind = {}
        for label, lw in (("potential", m + 1), ("rotational", m + 2)):
            Pw, dPw = legendre_norm(lw, m, self.X)
            f, df = Pw[lw - m] / np.sqrt(2 * np.pi), dPw[lw - m] / np.sqrt(2 * np.pi)
            gt, gp = (-sx * df) / R_I, (1j * m * f / sx) / R_I
            self.wind[label] = np.array((-gt, -gp) if label == "potential" else (-gp, gt))
        if fixed_bands:
            self.masks = {"low (|lat| < 20)": np.abs(lat) < 20.0, "high (|lat| > 55)": np.abs(lat) > 55.0}
        else:
            self.masks = {"equatorward": np.abs(lat) < self.lat_sep - BAND,
                          "separatrix": np.abs(np.abs(lat) - self.lat_sep) <= BAND,
                          "poleward": np.abs(lat) > self.lat_sep + BAND}

    def pot_wind(self, t):
        return TJ.EW0 * (0.5j * np.exp(1j * TJ.W2 * t) - 0.5j * np.exp(-1j * TJ.W2 * t)) * self.wind["potential"]

    def fields(self, y, ew=0.0, br_ext=0.0):
        """Ground b_r (response plus br_ext) and the electric field (plus the wind field ew)."""
        ew = np.broadcast_to(ew, (2, self.X.size))
        return {"ground b_r": [y @ self.Br + br_ext], "E": [y @ self.Et + ew[0], y @ self.Ep + ew[1]]}

    def norms(self, f, mk):
        return {q: float(np.sqrt(sum(np.sum(self.w[mk] * np.abs(a[mk]) ** 2) for a in comps)))
                for q, comps in f.items()}

    def errors(self, f, g):
        """Relative L2 errors of f against g, per quantity and band (one instant)."""
        diff = {q: [a - b for a, b in zip(f[q], g[q])] for q in g}
        return {q: {band: self.norms(diff, mk)[q] / self.norms(g, mk)[q] for band, mk in self.masks.items()}
                for q in g}

    def sup_errors(self, fs, gs, scale="band"):
        """sup_t |f - g| / sup_t |g| per quantity, band and time window (TIMES sampling).

        scale="band" normalizes by the reference in the same band; scale="global" by the
        reference over all latitudes (area-weighted RMS), so that a weak signal in one band
        does not inflate the error."""
        out = {}
        everywhere = np.ones(self.X.size, dtype=bool)
        for q in gs[0]:
            out[q] = {}
            for band, mk in self.masks.items():
                num = np.array([self.norms({q: [a - b for a, b in zip(f[q], g[q])]}, mk)[q] / np.sqrt(self.w[mk].sum())
                                for f, g in zip(fs, gs)])
                ref_mask = mk if scale == "band" else everywhere
                den = np.array([self.norms({q: g[q]}, ref_mask)[q] / np.sqrt(self.w[ref_mask].sum()) for g in gs])
                out[q][band] = {w: float(num[(TIMES > a) & (TIMES <= b)].max() / den[(TIMES > a) & (TIMES <= b)].max())
                                for w, (a, b) in WINDOWS.items()}
        return out


def uniform_forcing(od):
    """Winds on R_I and a uniform external field (l = m = 1) with the V6 time dependence."""
    s_terms = [(TJ.EW0 * 0.5j * od["s_wpot"], TJ.W2), (-TJ.EW0 * 0.5j * od["s_wpot"], -TJ.W2),
               (0.3 * TJ.EW0 * od["s_wrot"], 0.0)]
    amp = np.array([TJ.E0])
    jumps = [(t, de[:1] * TJ.E0) for t, de in TJ.JUMPS if abs(de[0]) > 0]
    return TJ.Forcing(s_terms, [(0.5 * amp, TJ.W3), (0.5 * amp, -TJ.W3)], jumps, n_state=od["H"].shape[0], n_ext=1)


def run(ref, B, fo, y0, F):
    od = ref.project(B)
    Y = TJ.Exact(od["H"], TJ.dissipation(od), F).run(y0, fo, TJ.T_END, list(TIMES))
    return [B @ y for y in Y]


def v6_fields(ref, obs, B, forcing="v6"):
    """Observables of the V6 trajectory (or the uniform-field variant) at TIMES."""
    od = ref.project(B)
    D_ = TJ.dissipation(od)
    if forcing == "v6":
        F, fo, y0 = od["F"], TJ.make_forcing(od), TJ.initial_state(od, D_)
        wind = lambda t: obs.pot_wind(t) + 0.3 * TJ.EW0 * obs.wind["rotational"]  # noqa: E731
    else:
        F, fo = od["F"][:, :1], uniform_forcing(od)
        y0 = np.linalg.solve(D_, 0.3 * TJ.EW0 * od["s_wrot"])
        wind = lambda t: obs.pot_wind(t) + 0.3 * TJ.EW0 * obs.wind["rotational"]  # noqa: E731
    return [obs.fields(y, ew=wind(t)) for y, t in zip(run(ref, B, fo, y0, F), TIMES)]


def ladder(ref, tau_c, Ks, K_ref=PC.K_REF):
    """Instantaneous responses on the tied ladder against the tied finest level: relative
    energy-norm errors, Gram spectrum, alignment with the observer representer, and the
    slowest decay rate."""
    B_ref = tied(ref, K_ref, tau_c)
    y_R = PC.responses(ref, B_ref)
    names = list(y_R)
    g_R = ref.representer(B_ref)
    out = {"tau_c": tau_c, "forcings": names, "levels": {}}
    for K in Ks:
        B = tied(ref, K, tau_c)
        y_K = PC.responses(ref, B)
        Dm = np.column_stack([(y_R[k] - y_K[k]) / ref.hnorm(y_R[k]) for k in names])
        rel = [ref.hnorm(Dm[:, i]) for i in range(len(names))]
        z = g_R - ref.galerkin(B, ref.H @ g_R)
        N = Dm.conj().T @ ref.H @ Dm
        ev = np.sort(np.linalg.eigvalsh(0.5 * (N + N.conj().T)))[::-1]
        rho = [abs(np.vdot(z, ref.H @ Dm[:, i])) ** 2 / (ref.hnorm(z) ** 2 * max(r, 1e-300) ** 2)
               for i, r in enumerate(rel)]
        out["levels"][K] = {"n": B.shape[1], "rel_err": rel, "observer_rank_one_fraction": rho,
                            "gram_eigenvalue_fractions": (ev[:3] / ev.sum()).tolist(),
                            "slowest_decay_rates": ref.decay_modes(B)[0][:2].tolist()}
    out["slowest_decay_rates_ref"] = ref.decay_modes(B_ref)[0][:2].tolist()
    return out


def components(ref, obs, spaces):
    """Steady states and one-component trajectories on each space, as observables."""
    zero = np.zeros((2, obs.X.size))
    od_R = ref.project(spaces["R"])
    # external b_r at R_I per unit coefficient of each V6 degree: minus the jump response (B.7)
    beta = [-(spaces["R"] @ np.linalg.solve(od_R["H"], -od_R["F"][:, k])) @ obs.Br for k in range(2)]
    amp = np.array([1.0, 0.5]) * TJ.E0
    steady, traj = {}, {}
    for label, B in spaces.items():
        od = ref.project(B)
        D_ = TJ.dissipation(od)
        cases = {"characteristic (compatible)": (TJ.PHI0 * od["s_char"], zero),
                 "potential wind": (TJ.EW0 * od["s_wpot"], TJ.EW0 * obs.wind["potential"]),
                 "rotational wind": (0.3 * TJ.EW0 * od["s_wrot"], 0.3 * TJ.EW0 * obs.wind["rotational"])}
        steady[label] = {k: obs.fields(B @ np.linalg.solve(D_, s), ew=ew) for k, (s, ew) in cases.items()}
        n = od["H"].shape[0]
        y00 = np.zeros(n, dtype=complex)
        runs = {
            "characteristic": (TJ.Forcing([(TJ.PHI0 * 0.25 * od["s_char"], TJ.W1),
                                           (TJ.PHI0 * 0.25 * od["s_char"], -TJ.W1)], [], [], n, 2),
                               np.linalg.solve(D_, 0.5 * TJ.PHI0 * od["s_char"]), lambda t: zero, False),
            "winds": (TJ.Forcing([(TJ.EW0 * 0.5j * od["s_wpot"], TJ.W2), (-TJ.EW0 * 0.5j * od["s_wpot"], -TJ.W2)],
                                 [], [], n, 2), y00, obs.pot_wind, False),
            "external, smooth": (TJ.Forcing([], [(0.5 * amp, TJ.W3), (0.5 * amp, -TJ.W3)], [], n, 2),
                                 y00, lambda t: zero, True),
            "external, jumps": (TJ.Forcing([], [], [(t, de * TJ.E0) for t, de in TJ.JUMPS], n, 2),
                                y00, lambda t: zero, True),
        }
        traj[label] = {}
        for k, (fo, y0, wind, ext) in runs.items():
            Y = run(ref, B, fo, y0, od["F"])
            traj[label][k] = [obs.fields(y, ew=wind(t),
                                         br_ext=sum(e * b for e, b in zip(fo.e_left(t), beta)) if ext else 0.0)
                              for y, t in zip(Y, TIMES)]
    out = {"steady": {}, "trajectories": {}, "trajectories_global_scale": {}}
    for label in spaces:
        if label != "R":
            out["steady"][label] = {k: obs.errors(f, steady["R"][k]) for k, f in steady[label].items()}
            out["trajectories"][label] = {k: obs.sup_errors(fs, traj["R"][k]) for k, fs in traj[label].items()}
            out["trajectories_global_scale"][label] = {k: obs.sup_errors(fs, traj["R"][k], "global")
                                                       for k, fs in traj[label].items()}
    return out


def consistent_exterior(ref, obs, Ks=(1, 4, 8)):
    """External field of degree m with and without an exterior potential that balances its
    electric field along B0 at the grazing circle.

    An ideal exterior cannot carry E along B0 where its field line touches R_M, so a
    self-consistent MAGE state accompanies a changing external field by a potential with
    a.grad(Phi) = -G(h) there. The balancing potential is the "symmetric" switch pattern
    (dPhi/dtheta = -V0 on the equator), scaled to cancel G(h) (EJ.observer_h). Isolated
    external fields, as in the tests above, violate this."""
    m = ref.m
    dphi, dphi_dth = HP.drives(m)["symmetric"]
    s_sym = HP.drive(ref.basis, dphi)
    c = -EJ.observer_h({m: 1.0}, m) / float(dphi_dth(np.array([0.0]))[0])  # per unit de/dt
    drives = {"external alone": -ref.F[:, 0], "external + balancing potential": -ref.F[:, 0] + c * s_sym}
    spaces = {"R": tied(ref, PC.K_REF, 0.0), **{f"K={K}": tied(ref, K, 0.0) for K in Ks}}
    out = {"balancing_coefficient": c, "instantaneous": {}, "trajectory": {}}
    for name, s in drives.items():
        y_R = ref.galerkin(spaces["R"], s)
        out["instantaneous"][name] = {k: ref.hnorm(y_R - ref.galerkin(B, s)) / ref.hnorm(y_R)
                                      for k, B in spaces.items() if k != "R"}
    # trajectory: smooth external oscillation (degree m, 10 nT, 80 s), from rest
    od_R = ref.project(spaces["R"])
    beta = -(spaces["R"] @ np.linalg.solve(od_R["H"], -od_R["F"][:, 0])) @ obs.Br
    a = TJ.E0
    zero = np.zeros((2, obs.X.size))
    for name, with_pot in (("external alone", False), ("external + balancing potential", True)):
        fs = {}
        for k, B in spaces.items():
            od = ref.project(B)
            n = od["H"].shape[0]
            s_terms = []
            if with_pot:  # c * de/dt * s_sym, de/dt = (0.5 i W3 a) e^{i W3 t} + c.c.
                ssym = B.conj().T @ s_sym
                s_terms = [(c * 0.5j * TJ.W3 * a * ssym, TJ.W3), (-c * 0.5j * TJ.W3 * a * ssym, -TJ.W3)]
            fo = TJ.Forcing(s_terms, [(np.array([0.5 * a]), TJ.W3), (np.array([0.5 * a]), -TJ.W3)], [], n, 1)
            Y = run(ref, B, fo, np.zeros(n, dtype=complex), od["F"][:, :1])
            fs[k] = [obs.fields(y, ew=zero, br_ext=fo.e_left(t)[0] * beta) for y, t in zip(Y, TIMES)]
        out["trajectory"][name] = {k: obs.sup_errors(fs[k], fs["R"], "global") for k in spaces if k != "R"}
    return out


PERIODS = (10.0, 30.0, 120.0, 600.0, 3600.0, 21600.0)


def frequency_response(ref, obs, Ks=(1, 4, 8)):
    """Periodic steady response (i w H + D) y = rhs(w) for each driver and period, as
    observables; errors against level R relative to the global RMS of the reference, per
    band. No time integration is involved."""
    m = ref.m
    dphi, dphi_dth = HP.drives(m)["symmetric"]
    s_sym = HP.drive(ref.basis, dphi)
    c = -EJ.observer_h({m: 1.0}, m) / float(dphi_dth(np.array([0.0]))[0])
    spaces = {"R": tied(ref, PC.K_REF, 0.0), **{f"K={K}": tied(ref, K, 0.0) for K in Ks}}
    od_R = ref.project(spaces["R"])
    beta = -(spaces["R"] @ np.linalg.solve(od_R["H"], -od_R["F"][:, 0])) @ obs.Br
    zero = np.zeros((2, obs.X.size))
    drivers = {  # (rhs(B, w), wind field, external b_r factor)
        "characteristic (compatible)": (lambda B, w: B.conj().T @ (TJ.PHI0 * ref.s_char), zero, 0.0),
        "potential wind": (lambda B, w: B.conj().T @ (TJ.EW0 * ref.s_wpot), TJ.EW0 * obs.wind["potential"], 0.0),
        "external, alone": (lambda B, w: -1j * w * TJ.E0 * (B.conj().T @ ref.F[:, 0]), zero, TJ.E0),
        "external + balancing potential": (
            lambda B, w: 1j * w * TJ.E0 * (B.conj().T @ (-ref.F[:, 0] + c * s_sym)), zero, TJ.E0),
    }
    out = {}
    for name, (rhs, ew, ext) in drivers.items():
        out[name] = {}
        for T in PERIODS:
            w = 2 * np.pi / T
            f = {}
            for k, B in spaces.items():
                od = ref.project(B)
                y = np.linalg.solve(1j * w * od["H"] + TJ.dissipation(od), rhs(B, w))
                f[k] = obs.fields(B @ y, ew=ew, br_ext=ext * beta)
            glob = {q: obs.norms(f["R"], np.ones(obs.X.size, dtype=bool))[q] / np.sqrt(obs.w.sum()) for q in f["R"]}
            out[name][T] = {
                k: {q: {band: obs.norms({q: [a - b for a, b in zip(f[k][q], f["R"][q])]}, mk)[q]
                        / np.sqrt(obs.w[mk].sum()) / glob[q] for band, mk in obs.masks.items()} for q in f["R"]}
                for k in spaces if k != "R"}
    return out


def inductive_share(ref, obs, Ks=(1, 4, 8), periods=PERIODS[:5]):
    """Resolution sensitivity against the total response and against its inductive part.

    Periodic steady responses as in frequency_response. The inductive part is the response
    minus its quasi-static limit for the same forcing amplitude: the steady state for the
    characteristic and wind drivers; for the external field, the external b_r alone (the
    response and E vanish as w -> 0). Band RMS of the level-K difference, divided by the
    global RMS of the level-R total and inductive parts; "inductive/total" is the global
    ratio of the two at level R."""
    m = ref.m
    dphi, dphi_dth = HP.drives(m)["symmetric"]
    s_sym = HP.drive(ref.basis, dphi)
    c = -EJ.observer_h({m: 1.0}, m) / float(dphi_dth(np.array([0.0]))[0])
    spaces = {"R": tied(ref, PC.K_REF, 0.0), **{f"K={K}": tied(ref, K, 0.0) for K in Ks}}
    ods = {k: ref.project(B) for k, B in spaces.items()}
    beta = -(spaces["R"] @ np.linalg.solve(ods["R"]["H"], -ods["R"]["F"][:, 0])) @ obs.Br
    zero = np.zeros((2, obs.X.size))
    every = np.ones(obs.X.size, dtype=bool)
    drivers = {  # (rhs(B, w), wind field, external b_r factor, quasi-static fields)
        "characteristic (compatible)": (lambda B, w: B.conj().T @ (TJ.PHI0 * ref.s_char), zero, 0.0, None),
        "potential wind": (lambda B, w: B.conj().T @ (TJ.EW0 * ref.s_wpot), TJ.EW0 * obs.wind["potential"], 0.0, None),
        "external, alone": (lambda B, w: -1j * w * TJ.E0 * (B.conj().T @ ref.F[:, 0]), zero, TJ.E0,
                            obs.fields(np.zeros(ref.H.shape[0]), ew=zero, br_ext=TJ.E0 * beta)),
        "external + balancing potential": (
            lambda B, w: 1j * w * TJ.E0 * (B.conj().T @ (-ref.F[:, 0] + c * s_sym)), zero, TJ.E0,
            obs.fields(np.zeros(ref.H.shape[0]), ew=zero, br_ext=TJ.E0 * beta)),
    }

    def rms(f, mk):
        return {q: v / np.sqrt(obs.w[mk].sum()) for q, v in obs.norms(f, mk).items()}

    def sub(f, g):
        return {q: [a - b for a, b in zip(f[q], g[q])] for q in g}

    out = {}
    for name, (rhs, ew, ext, qs) in drivers.items():
        if qs is None:
            BR = spaces["R"]
            qs = obs.fields(BR @ np.linalg.solve(TJ.dissipation(ods["R"]), rhs(BR, 0.0)), ew=ew)
        out[name] = {}
        for T in periods:
            w = 2 * np.pi / T
            f = {k: obs.fields(B @ np.linalg.solve(1j * w * ods[k]["H"] + TJ.dissipation(ods[k]), rhs(B, w)),
                               ew=ew, br_ext=ext * beta) for k, B in spaces.items()}
            tot, ind = rms(f["R"], every), rms(sub(f["R"], qs), every)
            row = {"inductive/total": {q: ind[q] / tot[q] for q in tot}}
            for k in spaces:
                if k == "R":
                    continue
                d = {band: rms(sub(f[k], f["R"]), mk) for band, mk in obs.masks.items()}
                row[k] = {q: {band: {"vs total": d[band][q] / tot[q], "vs inductive": d[band][q] / max(ind[q], 1e-300)}
                              for band in d} for q in tot}
            out[name][T] = row
    return out


def study_mechanism_and_observables(m):
    ref = PC.Reference(m)
    obs = Observer(ref)
    res = {"lat_sep": obs.lat_sep, "ladders": {}}
    res["ladders"]["adopted"] = ladder(ref, 0.0, (1, 2, 3, 4, 6, 8))
    for tau_c in TAU_C:
        j = int(round(np.log(tau_c) / np.log(0.35)))
        res["ladders"][f"tied tau_c=0.35^{j}"] = ladder(ref, tau_c, tuple(K for K in (2, 3, 4, 6, 8) if K > j))
    y_ad = PC.responses(ref, tied(ref, PC.K_REF, 0.0))
    res["tied_vs_adopted_instantaneous"] = {}
    for tau_c in TAU_C:
        y_t = PC.responses(ref, tied(ref, PC.K_REF, tau_c))
        res["tied_vs_adopted_instantaneous"][f"{tau_c:.4f}"] = {
            k: ref.hnorm(y_t[k] - y_ad[k]) / ref.hnorm(y_ad[k]) for k in y_ad}
    spaces = {"R": tied(ref, PC.K_REF, 0.0), **{f"K={K}": tied(ref, K, 0.0) for K in (1, 2, 4, 8)}}
    for tau_c in TAU_C:
        j = int(round(np.log(tau_c) / np.log(0.35)))
        spaces[f"tied 0.35^{j}"] = tied(ref, PC.K_REF, tau_c)
    f6 = {k: v6_fields(ref, obs, B) for k, B in spaces.items()}
    res["v6"] = {k: {"n": spaces[k].shape[1], "errors": obs.sup_errors(f6[k], f6["R"]),
                     "errors_global_scale": obs.sup_errors(f6[k], f6["R"], "global")} for k in spaces if k != "R"}
    mk = obs.masks["separatrix"]
    res["separatrix_band_share_level_R"] = {
        q: max(obs.norms(f, mk)[q] ** 2 / obs.norms(f, np.ones_like(mk))[q] ** 2 for f in f6["R"]) for q in f6["R"][0]}
    jr = [np.abs(y_ @ obs.Jr) for y_ in run(ref, spaces["R"], TJ.make_forcing(ref.project(spaces["R"])),
                                            TJ.initial_state(ref.project(spaces["R"]),
                                                             TJ.dissipation(ref.project(spaces["R"]))),
                                            ref.project(spaces["R"])["F"])]
    res["separatrix_band_share_level_R"]["|j_r| (L1, excluding the sheet)"] = max(
        float(np.sum(obs.w[mk] * a[mk]) / np.sum(obs.w * a)) for a in jr)
    res["components"] = components(ref, obs, {k: spaces[k] for k in ("R", "K=1", "K=4", "K=8")})
    res["consistent_exterior"] = consistent_exterior(ref, obs)
    res["frequency_response"] = frequency_response(ref, obs)
    return res


def study_upper_radius(R_Ms=(1.3, 1.5, 2.0)):
    """m = 1: layer signatures and far-field responses against the position of R_M."""
    out, fields = {}, {}
    for rm in R_Ms:
        with upper_radius(rm * D.R_E):
            ref = PC.Reference(1)
            obs = Observer(ref, fixed_bands=True)
            lad = ladder(ref, 0.0, (1, 4, 8))
            spaces = {"R": tied(ref, PC.K_REF, 0.0), "K=1": tied(ref, 1, 0.0), "K=4": tied(ref, 4, 0.0),
                      "tied 0.35^2": tied(ref, PC.K_REF, 0.35**2)}
            fs = {k: v6_fields(ref, obs, B, forcing="uniform") for k, B in spaces.items()}
            out[rm] = {"lat_sep": obs.lat_sep,
                       "slowest_decay_rates": {**{K: v["slowest_decay_rates"][0] for K, v in lad["levels"].items()},
                                               PC.K_REF: lad["slowest_decay_rates_ref"][0]},
                       "rel_err_K1_instantaneous": dict(zip(lad["forcings"], lad["levels"][1]["rel_err"])),
                       "uniform_forcing": {k: obs.sup_errors(fs[k], fs["R"]) for k in spaces if k != "R"},
                       "uniform_forcing_global_scale": {k: obs.sup_errors(fs[k], fs["R"], "global")
                                                        for k in spaces if k != "R"}}
            fields[rm] = (fs["R"], obs)
    # the finest adopted level against R_M = 1.5 R_E, on a common grid in fixed bands (the
    # quadrature nodes move with the footprint; the fields are smooth inside these bands)
    xc = np.linspace(-0.995, 0.995, 3999)
    latc = np.degrees(np.arcsin(xc))
    masks = {"low (|lat| < 20)": np.abs(latc) < 20.0, "high (|lat| > 55)": np.abs(latc) > 55.0}

    def common(fs, obs):
        o = np.argsort(obs.X)
        return [{q: [np.interp(xc, obs.X[o], a[o].real) + 1j * np.interp(xc, obs.X[o], a[o].imag) for a in comps]
                 for q, comps in f.items()} for f in fs]

    def nrm(comps, mk):
        return np.sqrt(sum(np.sum(np.abs(a[mk]) ** 2) for a in comps))

    base = common(*fields[1.5])
    for rm in R_Ms:
        cur = common(*fields[rm])
        out[rm]["finest_vs_RM1.5"] = {
            q: {band: {w: float(max(nrm([a - b for a, b in zip(f[q], g[q])], mk)
                                    for f, g, t in zip(cur, base, TIMES) if lo < t <= hi)
                                / max(nrm(g[q], mk) for g, t in zip(base, TIMES) if lo < t <= hi))
                       for w, (lo, hi) in WINDOWS.items()} for band, mk in masks.items()}
            for q in base[0]}
    return out


def main(parts=("m1", "m2", "rm")):
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for part in parts:
        if part in ("m1", "m2"):
            res[part] = study_mechanism_and_observables(int(part[1]))
        elif part == "rm":
            res["upper_radius"] = study_upper_radius()
        elif part in ("ind1", "ind2"):
            ref = PC.Reference(int(part[3]))
            res[f"inductive_share_m{part[3]}"] = inductive_share(ref, Observer(ref))
        RESULTS.write_text(json.dumps(res, indent=1, default=float))
        print(part, "done", flush=True)
    return res


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("m1", "m2", "rm"))
