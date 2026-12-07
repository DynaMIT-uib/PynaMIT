"""Grazing-admissibility checks for the inductive gap.

Independent of the production code, this module reproduces:

1. The dipole grazing observer unit tests,
   G q = [d/dphi (-Delta_S)^{-1} q] at theta = pi/2, in three
   spherical-harmonic conventions (orthonormal real, Schmidt semi-normalized
   real, complex with Condon-Shortley phase) and a randomly rescaled basis,
   on spheres of radius 1 and R_M. Physical fields and observer values are
   compared, never raw coefficients. The equatorial derivative is computed
   twice: from the coefficients, and by spectral differentiation of an
   independently evaluated equatorial trace.
2. The local grazing controls of the specification (Appendix A), for the
   elementary and the current-free background: invariants, ideality, branch
   matching, the exact strip norms and their logarithmic growth, and the
   weighted Alfvén surface energies. Gradients come from finite differences
   of the potentials, not from the closed-form fields.
3. The discrete admissibility test. In a basis that is piecewise linear in
   the signed field-line label, the incompatible trace has a projection
   energy that grows like log(1/h); the compatible trace is represented
   exactly with a mesh-independent energy.

Run from the repository root::

    python -m experiments.gap.grazing_checks
"""

import json
from math import factorial
from pathlib import Path

import numpy as np

R_M = 9567.15e3

# --- 1. Grazing observer -------------------------------------------------------


def legendre_table(lmax, x):
    """Associated Legendre functions P_l^m(x) without Condon-Shortley phase."""
    x = np.asarray(x, dtype=float)
    s = np.sqrt(np.clip(1.0 - x * x, 0.0, None))
    P = np.zeros((lmax + 1, lmax + 1) + x.shape)
    for m in range(lmax + 1):
        pmm = np.ones_like(x)
        for k in range(1, m + 1):
            pmm = pmm * (2 * k - 1) * s
        P[m, m] = pmm
        if m + 1 <= lmax:
            P[m + 1, m] = x * (2 * m + 1) * pmm
        for l in range(m + 2, lmax + 1):
            P[l, m] = ((2 * l - 1) * x * P[l - 1, m] - (l + m - 1) * P[l - 2, m]) / (l - m)
    return P


def basis_labels(lmax, convention):
    if convention == "complex":
        return [(l, m, None) for l in range(lmax + 1) for m in range(-l, l + 1)]
    labels = []
    for l in range(lmax + 1):
        labels.append((l, 0, "c"))
        for m in range(1, l + 1):
            labels += [(l, m, "c"), (l, m, "s")]
    return labels


def basis_values(lmax, convention, theta, phi, scale=None):
    """Basis values and phi-derivatives, shape (n_basis, n_points)."""
    labels = basis_labels(lmax, convention)
    P = legendre_table(lmax, np.cos(theta))
    vals, dphi = [], []
    for i, (l, m, part) in enumerate(labels):
        am = abs(m)
        ratio = factorial(l - am) / factorial(l + am)
        if convention == "complex":
            norm = np.sqrt((2 * l + 1) / (4 * np.pi) * ratio)
            phase = (-1) ** am if m >= 0 else 1.0
            y = phase * norm * P[l, am] * np.exp(1j * m * phi)
            vals.append(y)
            dphi.append(1j * m * y)
            continue
        if convention in ("orthonormal", "rescaled"):
            norm = np.sqrt((2 * l + 1) / (4 * np.pi) * ratio) * (np.sqrt(2.0) if m > 0 else 1.0)
        elif convention == "schmidt":
            norm = np.sqrt((2.0 if m > 0 else 1.0) * ratio)
        else:
            raise ValueError(convention)
        if scale is not None:
            norm = norm * scale[i]
        if part == "c":
            vals.append(norm * P[l, m] * np.cos(m * phi))
            dphi.append(-m * norm * P[l, m] * np.sin(m * phi))
        else:
            vals.append(norm * P[l, m] * np.sin(m * phi))
            dphi.append(m * norm * P[l, m] * np.cos(m * phi))
    return labels, np.array(vals), np.array(dphi)


def observer(q_func, R, convention, lmax=8, n_lat=24, n_lon=48, n_eq=64, seed=1):
    """Apply G to q: project with the Gram matrix, invert -Delta_S, evaluate at the equator."""
    mu, wmu = np.polynomial.legendre.leggauss(n_lat)
    phi = 2 * np.pi * np.arange(n_lon) / n_lon
    TH, PH = np.meshgrid(np.arccos(mu), phi, indexing="ij")
    W = (wmu[:, None] * np.full(n_lon, 2 * np.pi / n_lon)[None, :]).ravel()
    scale = None
    if convention == "rescaled":
        n_b = len(basis_labels(lmax, "rescaled"))
        scale = np.random.default_rng(seed).uniform(0.3, 3.0, n_b)
    labels, Y, _ = basis_values(lmax, convention, TH.ravel(), PH.ravel(), scale)
    q = q_func(TH.ravel(), PH.ravel(), R)
    gram = (Y.conj() * W) @ Y.T  # unit-sphere Gram matrix; radius factors cancel
    coef = np.linalg.solve(gram, (Y.conj() * W) @ q)
    ell = np.array([l for l, _, _ in labels])
    mean_coefficient = float(np.max(np.abs(coef[ell == 0]))) if np.any(ell == 0) else 0.0
    psi_coef = np.where(ell > 0, coef * R**2 / np.maximum(ell * (ell + 1), 1), 0.0)  # mean-free gauge
    # Observer from coefficients.
    phi_eq = 2 * np.pi * np.arange(n_eq) / n_eq
    _, Yeq, dYeq = basis_values(lmax, convention, np.full(n_eq, np.pi / 2), phi_eq, scale)
    g_coef = np.real(psi_coef @ dYeq)
    # Independent route: equatorial trace, then spectral phi-derivative.
    psi_eq = np.real(psi_coef @ Yeq)
    k = np.fft.fftfreq(n_eq, d=1.0 / n_eq)
    g_fft = np.real(np.fft.ifft(1j * k * np.fft.fft(psi_eq)))
    # Physical surface derivative along phi at the equator (arc length R dphi).
    d = 1e-4
    _, Yp, _ = basis_values(lmax, convention, np.full(n_eq, np.pi / 2), phi_eq + d, scale)
    _, Ym, _ = basis_values(lmax, convention, np.full(n_eq, np.pi / 2), phi_eq - d, scale)
    phys = np.real(psi_coef @ (Yp - Ym)) / (2 * R * d)
    # Reconstructed field at random points.
    rng = np.random.default_rng(seed + 7)
    th_r, ph_r = np.arccos(rng.uniform(-1, 1, 200)), rng.uniform(0, 2 * np.pi, 200)
    _, Yr, _ = basis_values(lmax, convention, th_r, ph_r, scale)
    psi_r = np.real(psi_coef @ Yr)
    return {
        "phi_eq": phi_eq,
        "G_coefficients": g_coef,
        "G_spectral": g_fft,
        "physical_dpsi_ds": phys,
        "psi_random": psi_r,
        "points": (th_r, ph_r),
        "mean_coefficient": mean_coefficient,
    }


def _u(th, ph):
    return np.sin(th) * np.cos(ph)


OBSERVER_CASES = {
    # name: (q(theta, phi, R), Psi(theta, phi), expected G(phi))
    "2u/R^2": (lambda t, p, R: 2 * _u(t, p) / R**2, lambda t, p: _u(t, p), lambda p: -np.sin(p)),
    "6 mu u/R^2": (
        lambda t, p, R: 6 * np.cos(t) * _u(t, p) / R**2,
        lambda t, p: np.cos(t) * _u(t, p),
        lambda p: 0 * p,
    ),
    "12 w/R^2": (
        lambda t, p, R: 12 * (5 * np.cos(t) ** 2 - 1) * _u(t, p) / R**2,
        lambda t, p: (5 * np.cos(t) ** 2 - 1) * _u(t, p),
        lambda p: np.sin(p),
    ),
    "(2u+12w)/R^2": (
        lambda t, p, R: (2 * _u(t, p) + 12 * (5 * np.cos(t) ** 2 - 1) * _u(t, p)) / R**2,
        lambda t, p: 5 * np.cos(t) ** 2 * _u(t, p),
        lambda p: 0 * p,
    ),
}


def run_observer_tests():
    out = {}
    for convention in ("orthonormal", "schmidt", "complex", "rescaled"):
        for R in (1.0, R_M):
            for name, (qf, psif, gf) in OBSERVER_CASES.items():
                res = observer(qf, R, convention)
                expected = gf(res["phi_eq"])
                th_r, ph_r = res["points"]
                key = f"{convention} R={'1' if R == 1.0 else 'R_M'} {name}"
                out[key] = {
                    "max_err_G_coefficients": float(np.max(np.abs(res["G_coefficients"] - expected))),
                    "max_err_G_spectral": float(np.max(np.abs(res["G_spectral"] - expected))),
                    "max_err_physical_times_R": float(np.max(np.abs(res["physical_dpsi_ds"] * R - expected))),
                    "max_err_field": float(np.max(np.abs(res["psi_random"] - psif(th_r, ph_r)))),
                    "mean_coefficient": res["mean_coefficient"],
                }
    worst = {k: max(v[k] for v in out.values()) for k in next(iter(out.values()))}
    return {"cases": out, "worst": worst}


# --- 2. Local grazing controls (Appendix A) -----------------------------------------

CONTROLS = {
    "A1": {
        "B0": lambda x, y, z: np.array([np.ones_like(x), np.ones_like(x), -x]),
        "q": lambda x, y, z: z + x**2 / 2,
        "eta": lambda x, y, z: y - x,
        "branch": lambda q: np.sqrt(2 * q),
        "top_bad": lambda x, y: y,
        "top_good": lambda x, y: y - x + x**2 / 2,
        "z_of_q": lambda q, x: q - x**2 / 2,
        "dz_dq": lambda q, x: np.ones_like(q),
    },
    "A2": {
        "B0": lambda x, y, z: np.array([1 - z, np.ones_like(x), -x]),
        "q": lambda x, y, z: z - z**2 / 2 + x**2 / 2,
        "eta": lambda x, y, z: y - np.arctanh(x / (1 - z)),
        "branch": lambda q: np.arctanh(np.sqrt(2 * q)),
        "top_bad": lambda x, y: y,
        "top_good": lambda x, y: y - np.arctanh(x) + x**2 / 2,
        "z_of_q": lambda q, x: 1 - np.sqrt(1 - 2 * (q - x**2 / 2)),
        "dz_dq": lambda q, x: 1 / np.sqrt(1 - 2 * (q - x**2 / 2)),
    },
}


def potential(ctrl, which, sign, x, y, z):
    c = CONTROLS[ctrl]
    q = c["q"](x, y, z)
    if which == "good":
        return c["eta"](x, y, z) + q
    return c["eta"](x, y, z) + sign * c["branch"](np.clip(q, 0, None))


def grad_fd(f, x, y, z, h):
    return np.array(
        [
            (f(x + h, y, z) - f(x - h, y, z)) / (2 * h),
            (f(x, y + h, z) - f(x, y - h, z)) / (2 * h),
            (f(x, y, z + h) - f(x, y, z - h)) / (2 * h),
        ]
    )


def local_identities(ctrl, n=400, seed=3):
    """Invariants, div/curl of B0, ideality and branch matching at random gap points."""
    c = CONTROLS[ctrl]
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.2, 0.45, n)
    y = rng.uniform(-0.5, 0.5, n)
    z = rng.uniform(-0.09, -0.01, n)  # gap points on the x > 0 upper-connected branch
    h = 1e-5
    B = c["B0"](x, y, z)
    out = {}
    for name in ("q", "eta"):
        g = grad_fd(lambda a, b, cc: c[name](a, b, cc), x, y, z, h)
        out[f"max |B0.grad {name}|"] = float(np.max(np.abs(np.sum(B * g, axis=0))))
    # div and curl of B0 by central differences
    J = np.array(
        [grad_fd(lambda a, b, cc, i=i: c["B0"](a, b, cc)[i], x, y, z, h) for i in range(3)]
    )  # J[i, j] = d B_i / d x_j
    out["max |div B0|"] = float(np.max(np.abs(J[0, 0] + J[1, 1] + J[2, 2])))
    curl = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]])
    out["curl B0 (mean over points)"] = [float(v) for v in curl.mean(axis=1)]
    q = c["q"](x, y, z)
    ok = q > 1e-4
    for which in ("bad", "good"):
        E = -grad_fd(lambda a, b, cc: potential(ctrl, which, +1, a, b, cc), x[ok], y[ok], z[ok], 1e-7)
        Bk = B[:, ok]
        out[f"max |E.B0|/|E||B0| ({which})"] = float(
            np.max(np.abs(np.sum(E * Bk, axis=0)) / (np.linalg.norm(E, axis=0) * np.linalg.norm(Bk, axis=0)))
        )
    # Top traces: each branch reproduces the prescribed top potential.
    xt = np.linspace(-0.45, 0.45, 91)
    xt = xt[np.abs(xt) > 1e-9]
    yt = np.full_like(xt, 0.37)
    zt = np.zeros_like(xt)
    sgn = np.sign(xt)
    out["max top trace error (bad)"] = float(
        np.max(np.abs(potential(ctrl, "bad", sgn, xt, yt, zt) - c["top_bad"](xt, yt)))
    )
    out["max top trace error (good)"] = float(
        np.max(np.abs(potential(ctrl, "good", 1, xt, yt, zt) - c["top_good"](xt, yt)))
    )
    # Branch matching at the separatrix q -> 0.
    qs = np.array([1e-2, 1e-4, 1e-6, 1e-8])
    out["bad branch difference at q = 1e-2,1e-4,1e-6,1e-8"] = [
        float(2 * c["branch"](qq)) for qq in qs
    ]
    return out


def strip_norm(ctrl, which, delta, Q=0.01, n_x=32, n_panels=None, n_gauss=10):
    """Squared electric L2 norm on 1/4<=x<=1/2, 0<=eta<=1, delta<=q<=Q (positive branch)."""
    c = CONTROLS[ctrl]
    xg, xw = np.polynomial.legendre.leggauss(n_x)
    xg = 0.375 + 0.125 * xg
    xw = 0.125 * xw
    if n_panels is None:
        n_panels = int(np.ceil(4 * np.log10(Q / delta))) + 4
    edges = np.geomspace(delta, Q, n_panels + 1)
    tg, tw = np.polynomial.legendre.leggauss(n_gauss)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        qq = 0.5 * (a + b) + 0.5 * (b - a) * tg
        wq = 0.5 * (b - a) * tw
        X, QQ = np.meshgrid(xg, qq, indexing="ij")
        Z = c["z_of_q"](QQ, X)
        Y = np.full_like(X, 0.123)
        h = 1e-3 * QQ
        f = lambda a_, b_, c_: potential(ctrl, which, +1, a_, b_, c_)
        E = -grad_fd(f, X, Y, Z, h)
        integrand = np.sum(E**2, axis=0) * c["dz_dq"](QQ, X)
        total += np.sum(xw[:, None] * wq[None, :] * integrand)
    return float(total)


def exact_A1(delta, Q=0.01):
    xs, ws = np.polynomial.legendre.leggauss(40)
    xs, ws = 0.375 + 0.125 * xs, 0.125 * ws
    A = np.sum(ws)
    B = np.sum(ws * xs)
    C = np.sum(ws * (1 + xs**2))
    G = np.sum(ws * ((xs - 1) ** 2 + 2))
    bad = 2 * A * (Q - delta) - 2 * B * (np.sqrt(2 * Q) - np.sqrt(2 * delta)) + C / 2 * np.log(Q / delta)
    return float(bad), float(G * (Q - delta)), float(C * np.log(10) / 2)


def predicted_rate_A2():
    """Predicted growth of the A.2 bad norm per decade: (ln10/2) int (1+2x^2)/sqrt(1+x^2) dx."""
    xs, ws = np.polynomial.legendre.leggauss(40)
    xs, ws = 0.375 + 0.125 * xs, 0.125 * ws
    return float(np.log(10) / 2 * np.sum(ws * (1 + 2 * xs**2) / np.sqrt(1 + xs**2)))


def surface_energy(ctrl, which, x0, X=0.5, n=20000):
    """int_{x0<|x|<X} (a.grad phi_top)^2/|c| dx with the exact top weight 1/(|B0| |x|)."""
    c = CONTROLS[ctrl]
    top = c["top_bad"] if which == "bad" else c["top_good"]
    total = 0.0
    for side in (+1, -1):
        s = np.geomspace(x0, X, n)
        xs = side * s
        h = 1e-6
        dd = (top(xs + h, 0.2) - top(xs - h, 0.2)) / (2 * h) + (top(xs, 0.2 + h) - top(xs, 0.2 - h)) / (2 * h)
        weight = 1.0 / (np.sqrt(2 + xs**2) * np.abs(xs))  # |B0| at z=0 is sqrt(2 + x^2)
        total += np.trapezoid(dd**2 * weight, s)
    return float(total)


def run_local_controls():
    out = {}
    deltas = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    for ctrl in ("A1", "A2"):
        r = {"identities": local_identities(ctrl)}
        bad = [strip_norm(ctrl, "bad", d) for d in deltas]
        good = [strip_norm(ctrl, "good", d) for d in deltas]
        r["strip_bad"] = dict(zip([f"{d:g}" for d in deltas], bad))
        r["strip_good"] = dict(zip([f"{d:g}" for d in deltas], good))
        r["bad_growth_per_decade"] = [float(b - a) for a, b in zip(bad[:-1], bad[1:])]
        if ctrl == "A1":
            ex = [exact_A1(d) for d in deltas]
            r["exact_bad"] = [e[0] for e in ex]
            r["exact_good"] = [e[1] for e in ex]
            r["max_rel_err_bad"] = float(max(abs(b - e[0]) / e[0] for b, e in zip(bad, ex)))
            r["max_rel_err_good"] = float(max(abs(g - e[1]) / e[1] for g, e in zip(good, ex)))
            r["predicted_growth_per_decade"] = ex[0][2]
        else:
            r["predicted_growth_per_decade"] = predicted_rate_A2()
        x0s = [1e-2, 1e-3, 1e-4, 1e-5]
        r["surface_energy_bad"] = dict(zip([f"{v:g}" for v in x0s], [surface_energy(ctrl, "bad", v) for v in x0s]))
        r["surface_energy_good"] = dict(
            zip([f"{v:g}" for v in x0s], [surface_energy(ctrl, "good", v) for v in x0s])
        )
        out[ctrl] = r
    return out


# --- 3. Discrete admissibility in the signed label -------------------------------------


def label_space_energies(X=0.5, levels=range(4, 17)):
    """P1 interpolation in lambda = sgn(x) x^2/2 of the top traces of control A.1.

    The singular part of the Alfvén form becomes int P_lambda^2 / |B0| dlambda.
    For a weight that is constant on each cell, the P1 interpolant is also the
    energy projection. Returns the energies against mesh size.
    """
    Lam = X**2 / 2
    rows = []
    for k in levels:
        n = 2**k
        lam = np.linspace(-Lam, Lam, 2 * n + 1)  # node at lambda = 0
        x_of = np.sign(lam) * np.sqrt(2 * np.abs(lam))
        P_bad = x_of  # phi_top = y = eta + x on the matching branch
        P_good = np.abs(lam)  # phi_top = eta + x^2/2
        mid = 0.5 * (lam[1:] + lam[:-1])
        w = 1.0 / np.sqrt(2 + 2 * np.abs(mid))  # 1/|B0| at the cell midpoint (x^2 = 2|lambda|)
        dl = np.diff(lam)
        e_bad = float(np.sum(w * np.diff(P_bad) ** 2 / dl))
        e_good = float(np.sum(w * np.diff(P_good) ** 2 / dl))
        rows.append({"h": float(Lam / n), "energy_bad": e_bad, "energy_good": e_good})
    growth = [rows[i + 1]["energy_bad"] - rows[i]["energy_bad"] for i in range(len(rows) - 1)]
    return {
        "rows": rows,
        "bad_growth_per_halving": growth,
        "predicted_growth_per_halving": float(np.log(2) / np.sqrt(2)),
    }


def main():
    results = {
        "observer": run_observer_tests(),
        "local_controls": run_local_controls(),
        "label_space": label_space_energies(),
    }
    path = Path("experiments/gap/results/grazing_checks_2026-12-07.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results["observer"]["worst"], indent=1))
    for ctrl, r in results["local_controls"].items():
        print(ctrl, json.dumps(r["identities"], indent=1))
        print(ctrl, "bad growth/decade", r["bad_growth_per_decade"], "predicted", r["predicted_growth_per_decade"])
        print(ctrl, "good", r["strip_good"])
        if ctrl == "A1":
            print(ctrl, "max rel err vs exact: bad", r["max_rel_err_bad"], "good", r["max_rel_err_good"])
        print(ctrl, "surface bad", r["surface_energy_bad"])
        print(ctrl, "surface good", r["surface_energy_good"])
    ls = results["label_space"]
    print("label space: bad growth per halving", ls["bad_growth_per_halving"][-4:], "predicted", ls["predicted_growth_per_halving"])
    print("label space: good energies", [r["energy_good"] for r in ls["rows"]][:3], "...")


if __name__ == "__main__":
    main()
