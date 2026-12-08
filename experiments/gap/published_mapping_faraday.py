"""Faraday consistency of the published interhemispheric E mapping (Laundal et al. 2025).

Independent of the gap model. Dipole field, ionosphere at R_I, numpy only.

Statement tested. Take a loop of two closed field lines joined by arcs on the two
ionospheres. With E . B0 = 0 along the lines, Faraday's law gives

    V_N - V_S = -dPhi/dt,

V the arc voltages and Phi the magnetic flux through the field-line ribbon. Mapping the
full E with the apex relations sets V_N = V_S on every loop, so it is Faraday-consistent
only if dPhi/dt = 0 for every closed-field-line ribbon.

On a dipole the conjugate map is the reflection z -> -z. At a common radius the mapping is
E_theta antisymmetric and E_phi symmetric, so it forces d(b_r)/dt antisymmetric in the
coupled band. Three checks, all on the published model's own induced field (the potential
field of a divergence-free sheet current, decaying above R_I):

1. Quadrature: div b = 0 on a closed volume (L-shell segment, two meridional walls and the
   ionospheric patch).
2. Fields antisymmetric under the reflection (all that the mapping allows in the band) have
   zero flux through every closed ribbon, so the potential field alone shows no
   inconsistency for reflection-symmetric configurations, nor for m = 0 (Gauss).
3. Counterexample: an induced field changing only in the northern cap (poleward of the
   published coupling latitude, 50 deg), m = 1. With zero field-aligned current everywhere
   and a suitable wind, E can vanish in the whole coupled band, so the mapping holds and
   every closed loop has zero EMF. The gap field is then exactly the potential field of the
   cap change, and its flux through closed ribbons changes.
"""

import json
from pathlib import Path

import numpy as np

R_E = 6371.2e3
R_I = R_E + 110e3
LAT_COUPLING = 50.0
RATE = 10e-9 / 60.0  # 10 nT/min peak d(b_r)/dt in the cap


def legendre(m, l_max, x):
    """Orthonormal P_l^m on [-1, 1] and d/dtheta, l = m..l_max; shape (n_l, *x.shape)."""
    x = np.asarray(x, float)
    s = np.sqrt(1.0 - x**2)
    p = np.zeros((l_max - m + 1,) + x.shape)
    pmm = np.sqrt(0.5) * np.ones_like(x)
    for k in range(1, m + 1):
        pmm = -pmm * np.sqrt((2 * k + 1) / (2 * k)) * s
    p[0] = pmm
    if l_max > m:
        p[1] = x * np.sqrt(2 * m + 3) * pmm
    for i, l in enumerate(range(m + 2, l_max + 1), start=2):
        a = np.sqrt((4 * l**2 - 1) / (l**2 - m**2))
        b = np.sqrt(((l - 1) ** 2 - m**2) / (4 * (l - 1) ** 2 - 1))
        p[i] = a * (x * p[i - 1] - b * p[i - 2])
    dp = np.zeros_like(p)
    for i, l in enumerate(range(m, l_max + 1)):
        c = np.sqrt((2 * l + 1) * (l**2 - m**2) / (2 * l - 1)) if l > m else 0.0
        dp[i] = (l * x * p[i] - (c * p[i - 1] if l > m else 0.0)) / s
    return p, dp


class PotentialField:
    """b = -grad V above R_I with b_r(R_I) = sum_l beta_l P_l^m(cos theta) cos(m phi)."""

    def __init__(self, beta, m):
        self.beta, self.m = np.asarray(beta, float), m
        self.l = np.arange(m, m + len(beta))

    @classmethod
    def from_pattern(cls, f, m, l_max, nq=4000):
        x, w = np.polynomial.legendre.leggauss(nq)
        p, _ = legendre(m, l_max, x)
        return cls(p @ (w * f(x)), m)

    def b(self, r, th, ph):
        x, s = np.cos(th), np.sin(th)
        p, dp = legendre(self.m, self.l[-1], x)
        shape = (-1,) + (1,) * np.ndim(r)
        bl, ll = self.beta.reshape(shape), self.l.reshape(shape)
        q = (R_I / np.asarray(r))[None] ** (ll + 2)
        br = np.sum(bl * q * p, 0) * np.cos(self.m * ph)
        bt = -np.sum(bl / (ll + 1) * q * dp, 0) * np.cos(self.m * ph)
        bp = np.sum(self.m * bl / (ll + 1) * q * p, 0) / s * np.sin(self.m * ph)
        return br, bt, bp


def theta_n(L):
    return np.arcsin(1.0 / np.sqrt(L))


def lat_to_L(lat):
    return 1.0 / np.cos(np.radians(lat)) ** 2


def nodes(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def meridional_flux(field, phi0, La, Lb, nL=64, nt=160):
    """Flux of b_phi through the meridional ribbon between field lines La < Lb (normal +phi)."""
    Ls, wL = nodes(La, Lb, nL)
    total = 0.0
    for L, wl in zip(Ls, wL):
        t, wt = nodes(theta_n(L), np.pi - theta_n(L), nt)
        r = L * R_I * np.sin(t) ** 2
        _, _, bp = field.b(r, t, np.full_like(t, phi0))
        total += wl * np.sum(wt * bp * L * R_I**2 * np.sin(t) ** 4)
    return total


def lshell_flux(field, L, phi1, phi2, nt=160, nphi=48):
    """Flux through the L-shell segment phi1..phi2 (normal outward, s r_hat - 2 x theta_hat)."""
    t, wt = nodes(theta_n(L), np.pi - theta_n(L), nt)
    ph, wp = nodes(phi1, phi2, nphi)
    T, P = np.meshgrid(t, ph, indexing="ij")
    r = L * R_I * np.sin(T) ** 2
    br, bt, _ = field.b(r, T, P)
    s, x = np.sin(T), np.cos(T)
    return np.sum(np.outer(wt, wp) * L**2 * R_I**2 * s**4 * (s * br - 2 * x * bt))


def patch_flux(field, L, phi1, phi2, nt=160, nphi=48):
    """Flux of b_r through the ionospheric patch under the L-shell segment (normal +r)."""
    t, wt = nodes(theta_n(L), np.pi - theta_n(L), nt)
    ph, wp = nodes(phi1, phi2, nphi)
    T, P = np.meshgrid(t, ph, indexing="ij")
    br, _, _ = field.b(np.full_like(T, R_I), T, P)
    return np.sum(np.outer(wt, wp) * R_I**2 * np.sin(T) * br)


def cap_bump(lat0=LAT_COUPLING, north=True, south=False):
    """m = 1 radial-rate profile, smooth, zero equatorward of lat0 and at the pole."""

    def f(x):
        lat = np.degrees(np.arcsin(x))
        out = np.zeros_like(x)
        for sign, on in ((1, north), (-1, south)):
            if on:
                a = sign * lat
                k = a > lat0
                out[k] += np.cos(np.radians(a[k])) * np.sin(np.pi * (a[k] - lat0) / (90 - lat0)) ** 2
        return out

    return f


def main():
    out = {}
    rng = np.random.default_rng(1)

    # 1. Closed-volume check for random smooth fields, m = 0, 1, 2.
    gauss = {}
    for m in (0, 1, 2):
        beta = rng.standard_normal(16) / np.arange(1, 17) ** 2
        if m == 0:
            beta[0] = 0.0  # no monopole
        fld = PotentialField(beta, m)
        L, p1, p2 = lat_to_L(35.0), -0.4, 1.1
        parts = [lshell_flux(fld, L, p1, p2), -patch_flux(fld, L, p1, p2),
                 meridional_flux(fld, p2, 1.0, L), -meridional_flux(fld, p1, 1.0, L)]
        gauss[m] = abs(sum(parts)) / max(abs(v) for v in parts)
    out["closed_volume_relative_residual"] = gauss

    # 2. Reflection-antisymmetric fields (l - m odd) give zero ribbon flux.
    odd = {}
    for m in (1, 2, 3):
        beta_all = rng.standard_normal(20) / np.arange(1, 21)
        ref = PotentialField(beta_all, m)
        fld = PotentialField(np.where(np.arange(20) % 2 == 1, beta_all, 0.0), m)  # l - m odd
        phi0 = np.pi / (2 * m)
        odd[m] = {
            "meridional": abs(meridional_flux(fld, phi0, lat_to_L(15), lat_to_L(45)))
            / abs(meridional_flux(ref, phi0, lat_to_L(15), lat_to_L(45))),
            "lshell": abs(lshell_flux(fld, lat_to_L(40), -0.3, 0.9))
            / abs(lshell_flux(ref, lat_to_L(40), -0.3, 0.9)),
        }
    out["antisymmetric_relative_flux"] = odd

    # 3. Counterexample: northern-cap change, m = 1, peak RATE.
    f = cap_bump()
    ribbons = [(0.5, 20.0), (20.0, 40.0), (30.0, 49.0), (40.0, 49.0)]
    conv, rows = {}, []
    for l_max in (60, 120, 240):
        fld = PotentialField.from_pattern(lambda x: RATE * f(x), 1, l_max)
        conv[l_max] = [meridional_flux(fld, np.pi / 2, lat_to_L(a), lat_to_L(b)) for a, b in ribbons]
    fld = PotentialField.from_pattern(lambda x: RATE * f(x), 1, 240)
    even = PotentialField(np.where((fld.l - 1) % 2 == 0, fld.beta, 0.0), 1)
    oddp = PotentialField(np.where((fld.l - 1) % 2 == 1, fld.beta, 0.0), 1)
    x, w = np.polynomial.legendre.leggauss(4000)
    cap_emf = 2 * R_I**2 * np.sum(w * RATE * f(x))  # d/dt flux through the half cap cos(phi) > 0
    for (a, b), v in zip(ribbons, conv[240]):
        La, Lb = lat_to_L(a), lat_to_L(b)
        arc = R_I * np.radians(b - a)
        rows.append({
            "footprints_deg": [a, b],
            "dPhi_dt_V": v,
            "symmetric_part_V": meridional_flux(even, np.pi / 2, La, Lb),
            "antisymmetric_part_V": meridional_flux(oddp, np.pi / 2, La, Lb),
            "relative_change_l120_to_240": abs(conv[120][ribbons.index((a, b))] - v) / abs(v),
            "equivalent_E_mV_per_m": 1e3 * abs(v) / arc,
        })
    lsh = []
    for lat in (20.0, 35.0, 49.0):
        L = lat_to_L(lat)
        lsh.append({"footprint_deg": lat,
                    "dPhi_dt_V": lshell_flux(fld, L, -np.pi / 2, np.pi / 2),
                    "patch_V": patch_flux(fld, L, -np.pi / 2, np.pi / 2)})
    out["counterexample"] = {
        "rate_T_per_s": RATE,
        "coupling_latitude_deg": LAT_COUPLING,
        "half_cap_emf_V": cap_emf,
        "meridional_ribbons_phi_90": rows,
        "lshell_segments_phi_-90_90": lsh,
        "band_rate_max_T_per_s": float(np.max(np.abs(
            fld.b(np.full(200, R_I), np.radians(90 - np.linspace(-49.5, 49.5, 200)),
                  np.zeros(200))[0]))),
    }

    # m = 0: a cap change with zero net flux in the cap (no monopole) is consistent.
    g = cap_bump(lat0=LAT_COUPLING)
    xx, ww = np.polynomial.legendre.leggauss(4000)
    lat = np.degrees(np.arcsin(xx))
    h = np.where(lat > 70, 1.0, 0.0) * np.cos(np.radians(lat)) * np.sin(np.pi * (lat - 70) / 20) ** 2
    c = np.sum(ww * g(xx)) / np.sum(ww * h)
    f0 = lambda x: RATE * (g(x) - c * np.interp(x, xx, h))  # noqa: E731
    fld0 = PotentialField.from_pattern(f0, 0, 240)
    fld0.beta[0] = 0.0
    L = lat_to_L(35.0)
    out["m0_cap_change"] = {
        "lshell_dPhi_dt_V": lshell_flux(fld0, L, 0.0, 2 * np.pi),
        "band_dPhi_dt_V": patch_flux(fld0, L, 0.0, 2 * np.pi),
        "meridional_dPhi_dt_V": meridional_flux(fld0, 0.3, lat_to_L(10), lat_to_L(45)),
    }

    path = Path(__file__).parent / "results" / "published_mapping_faraday_2026-12-08.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
