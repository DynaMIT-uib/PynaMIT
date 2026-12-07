"""One-dimensional field-line comparison for the inductive gap.

A magnetic flux tube in the gap carries field-aligned current between its
two ends. The shear-Alfvén (field-aligned current) response of the tube is a
transmission line with series inductance mu0 per unit length and shunt
capacitance C(s) = 1/(mu0 v_A(s)^2) per unit length. The line is driven by
an EMF behind a source impedance Z_a at one end and terminated by Z_b at the
other. This module compares three descriptions of the line, all with the
same geometry and terminations:

* electrostatic mapping (the paper's Eq. 29 limit): a perfect connector;
* the inertia-free inductive gap (the adopted model): a series inductance
  mu0 * ell, with no capacitance;
* cold-plasma MHD with an Alfvén-speed profile v_A(s) (the reference):
  dE/ds = -p mu0 H and dH/ds = -p C E.

Two currents are compared, because the neglected capacitance acts on them
with opposite signs:

* the current at the driven end. To first order in p the line impedance is
  Z_b + p (mu0 ell - Z_b^2 int C ds), so the inductive model beats
  electrostatic mapping only if eps_drive = Z_b^2 int C ds / (mu0 ell) < 1/2;
* the current at the far end. The circuit impedance is
  Z_a + Z_b + p (mu0 ell + Z_a Z_b int C ds), so the inductive model always
  improves on electrostatic mapping to first order, and is accurate when
  eps_far = Z_a Z_b int C ds / (mu0 ell) << 1. By reciprocity this is also
  the ionospheric current when the same line is driven from the other end.

Cases:

* closed field lines, both ends on the ionosphere (Z_a = Z_b = 1/Sigma_P):
  the driven hemisphere and the conjugate hemisphere;
* upper-connected field lines, ionosphere (1/Sigma_P) to MAGE's inner
  boundary (Alfvén load mu0 v_A): the driven-end current is the ionospheric
  current for a drive in the ionosphere (winds); the far-end current is, by
  reciprocity, the ionospheric current for a wave arriving from MAGE.

Approximations, stated explicitly: uniform tube cross-section (flux-tube
convergence omitted), dipole field-line length and field strength, and a
simple day/night ionosphere-plasmasphere density model. The study estimates
when the inductive correction is meaningful; it is not a MAGE or IGRF result.

Run from the repository root::

    python -m experiments.gap.transmission_line

It writes ``docs/source/figures/transmission_line_validity.svg`` and
``experiments/gap/results/transmission_line_2026-12-04.json``.
"""

import json
from pathlib import Path

import numpy as np

MU0 = 4e-7 * np.pi
R_E = 6371.2e3
R_I = 6500e3
R_M = 9567.15e3
PROTON_MASS = 1.67262192e-27
B_EQUATOR_SURFACE = 3.0e-5  # T, dipole field at the surface equator


# --- Field line and plasma -------------------------------------------------


def dipole_line(L, lat_start, lat_end, n=6001):
    """Sample a dipole field line r = L R_E cos^2(lat) between two latitudes.

    Returns latitude (rad), radius (m), arc length from the start (m) and
    field strength (T). The start is the driven (ionospheric) end.
    """
    lat = np.linspace(lat_start, lat_end, n)
    r = L * R_E * np.cos(lat) ** 2
    ds_dlat = L * R_E * np.cos(lat) * np.sqrt(1.0 + 3.0 * np.sin(lat) ** 2)
    s = np.concatenate(
        ([0.0], np.cumsum(0.5 * (ds_dlat[1:] + ds_dlat[:-1]) * np.abs(np.diff(lat))))
    )
    B = B_EQUATOR_SURFACE * (R_E / r) ** 3 * np.sqrt(1.0 + 3.0 * np.sin(lat) ** 2)
    return lat, r, s, B


def mass_density(r, case):
    """Ion mass density (kg/m^3): O+ Chapman layer plus a plasmaspheric H+ part."""
    h = r - R_E
    if case == "day":
        n_peak, h_peak = 1.0e12, 300e3
    elif case == "night":
        n_peak, h_peak = 2.0e11, 350e3
    else:
        raise ValueError(f"unknown case {case!r}")
    z = (h - h_peak) / 70e3
    n_oxygen = n_peak * np.exp(0.5 * (1.0 - z - np.exp(-z)))
    n_hydrogen = 1.6e10 * (R_E / r) ** 3
    return PROTON_MASS * (16.0 * n_oxygen + n_hydrogen)


def alfven_speed(B, rho):
    return B / np.sqrt(MU0 * rho)


# --- Line responses ---------------------------------------------------------


def mhd_line_ends(s, v_A, load, p):
    """Voltage and current at the driven end of the inertial line.

    s and v_A are sampled from the driven end (s=0) to the far end. The
    linear system dE/ds = -p mu0 H, dH/ds = -p C E with C = 1/(mu0 v_A^2) is
    integrated backwards from (E, H) = (load, 1) at the far end with
    classical RK4, using linear interpolation of C between samples.
    Vectorized over p. Returns (E, H) at s=0 per unit far-end current.
    """
    p = np.asarray(p, dtype=complex)
    C = 1.0 / (MU0 * v_A**2)
    E = np.full(p.shape, load, dtype=complex)
    H = np.ones(p.shape, dtype=complex)
    for j in range(len(s) - 1, 0, -1):
        h = s[j - 1] - s[j]  # negative step towards the driven end
        c0, c1 = C[j], C[j - 1]
        cm = 0.5 * (c0 + c1)

        def rhs(E_, H_, c):
            return -p * MU0 * H_, -p * c * E_

        k1E, k1H = rhs(E, H, c0)
        k2E, k2H = rhs(E + 0.5 * h * k1E, H + 0.5 * h * k1H, cm)
        k3E, k3H = rhs(E + 0.5 * h * k2E, H + 0.5 * h * k2H, cm)
        k4E, k4H = rhs(E + h * k3E, H + h * k3H, c1)
        E = E + h / 6.0 * (k1E + 2 * k2E + 2 * k3E + k4E)
        H = H + h / 6.0 * (k1H + 2 * k2H + 2 * k3H + k4H)
    return E, H


def uniform_line_ends(length, v_A, load, p):
    """Analytic (E, H) at the driven end of a uniform lossless line."""
    Zc = MU0 * v_A
    g = np.asarray(p, dtype=complex) * length / v_A
    return load * np.cosh(g) + Zc * np.sinh(g), np.cosh(g) + load / Zc * np.sinh(g)


def fdtd_step_current(s, v_A, source_resistance, load, t_end, cells=4000):
    """Current into the line after a unit step EMF behind the source resistance.

    Explicit staggered (Yee) scheme on a uniform grid; resistive terminations
    are treated semi-implicitly on half cells. Returns times and currents.
    """
    su = np.linspace(0.0, s[-1], cells + 1)
    vu = np.interp(su, s, v_A)
    C = 1.0 / (MU0 * vu**2)
    ds = su[1] - su[0]
    dt = 0.9 * ds / vu.max()
    steps = int(np.ceil(t_end / dt))
    E = np.zeros(cells + 1)
    H = np.zeros(cells)
    times = np.empty(steps)
    current = np.empty(steps)
    a0 = 2.0 * dt / (C[0] * ds)
    aN = 2.0 * dt / (C[-1] * ds)
    for n in range(steps):
        H -= dt / (MU0 * ds) * (E[1:] - E[:-1])
        E[1:-1] -= dt / (C[1:-1] * ds) * (H[1:] - H[:-1])
        E0 = E[0]
        E[0] = (E0 * (1 - a0 / (2 * source_resistance)) + a0 * (1.0 / source_resistance - H[0])) / (
            1 + a0 / (2 * source_resistance)
        )
        EN = E[-1]
        E[-1] = (EN * (1 - aN / (2 * load)) + aN * H[-1]) / (1 + aN / (2 * load))
        times[n] = (n + 1) * dt
        current[n] = (1.0 - 0.5 * (E0 + E[0])) / source_resistance
    return times, current


def lattice_step_current(length, v_A, source_resistance, load, times):
    """Exact step response of a uniform line by summing reflections (verification)."""
    Zc = MU0 * v_A
    transit = length / v_A
    gL = (load - Zc) / (load + Zc)
    gS = (source_resistance - Zc) / (source_resistance + Zc)
    V_plus = Zc / (source_resistance + Zc)
    k = np.floor(times / (2 * transit)).astype(int)
    forward = np.array([np.sum((gL * gS) ** np.arange(m + 1)) for m in k])
    backward = np.array([gL * np.sum((gL * gS) ** np.arange(m)) for m in k])
    return V_plus / Zc * (forward - backward)


# --- Study ------------------------------------------------------------------


def line_case(kind, L, density, sigma_p, upper_speed=None):
    """Geometry, Alfvén speed and terminations for one field line.

    The driven end is always the ionosphere (source impedance 1/Sigma_P).
    """
    lat_i = np.arccos(np.sqrt(R_I / (L * R_E)))
    if kind == "closed":
        lat, r, s, B = dipole_line(L, lat_i, -lat_i)
        load = 1.0 / sigma_p
    else:
        lat_m = np.arccos(np.sqrt(R_M / (L * R_E)))
        lat, r, s, B = dipole_line(L, lat_i, lat_m)
        v_end = alfven_speed(B[-1], mass_density(r[-1], density))
        load = MU0 * (v_end if upper_speed is None else upper_speed)
    v_A = alfven_speed(B, mass_density(r, density))
    return {"s": s, "v_A": v_A, "load": load, "source_resistance": 1.0 / sigma_p}


def compare(case, periods):
    """Relative current errors of the electrostatic and inductive models.

    Driven end: |I_model - I_ref| / |I_ref| = |Z_ref - Z_model| / |Z_a + Z_model|.
    Far end: the same measure for the current through the far termination.
    """
    s, v_A, Zb, Za = case["s"], case["v_A"], case["load"], case["source_resistance"]
    length = s[-1]
    p = 2j * np.pi / periods
    E, H = mhd_line_ends(s, v_A, Zb, p)
    Z_ref = E / H
    Z_es = np.full_like(Z_ref, Zb)
    Z_ind = Zb + p * MU0 * length
    T_ref = 1.0 / (E + Za * H)  # far-end current per unit EMF
    T_es = 1.0 / (Za + Z_es)
    T_ind = 1.0 / (Za + Z_ind)
    C_integral = np.trapezoid(1.0 / (MU0 * v_A**2), s)
    return {
        "length_km": length / 1e3,
        "transit_s": float(np.trapezoid(1.0 / v_A, s)),
        "inductive_time_s": MU0 * length / (Za + Zb),
        "eps_drive": float(Zb**2 * C_integral / (MU0 * length)),
        "eps_far": float(Za * Zb * C_integral / (MU0 * length)),
        "v_A_min_km_s": float(v_A.min() / 1e3),
        "v_A_max_km_s": float(v_A.max() / 1e3),
        "drive_es": np.abs(Z_ref - Z_es) / np.abs(Za + Z_es),
        "drive_ind": np.abs(Z_ref - Z_ind) / np.abs(Za + Z_ind),
        "far_es": np.abs(T_es - T_ref) / np.abs(T_ref),
        "far_ind": np.abs(T_ind - T_ref) / np.abs(T_ref),
    }


def first_period_below(periods, err, level):
    """Shortest period above which the error stays below ``level``."""
    above = np.nonzero(err >= level)[0]
    if above.size == 0:
        return float(periods[0])
    if above[-1] == len(periods) - 1:
        return float("inf")
    return float(periods[above[-1] + 1])


def crossover_period(periods, err_es, err_ind):
    """Shortest period above which the inductive model beats electrostatics."""
    worse = np.nonzero(err_ind >= err_es)[0]
    if worse.size == 0:
        return float(periods[0])
    if worse[-1] == len(periods) - 1:
        return float("inf")
    return float(periods[worse[-1] + 1])


def verify():
    """Check the line solvers against analytic uniform-line results."""
    length, v, load = 8.0e6, 1.0e6, 0.2
    s = np.linspace(0.0, length, 4001)
    p = 2j * np.pi / np.logspace(0, 3, 30)
    E_num, H_num = mhd_line_ends(s, np.full_like(s, v), load, p)
    E_ex, H_ex = uniform_line_ends(length, v, load, p)
    end_error = float(
        max(np.max(np.abs(E_num - E_ex) / np.abs(E_ex)), np.max(np.abs(H_num - H_ex) / np.abs(H_ex)))
    )
    t, I = fdtd_step_current(s, np.full_like(s, v), 0.5, load, t_end=100.0, cells=2000)
    I_exact = lattice_step_current(length, v, 0.5, load, t)
    # Compare at the middle of each plateau between reflections; the jumps
    # themselves are smeared over a few cells by the explicit scheme.
    round_trip = 2.0 * length / v
    mids = (np.arange(6) + 0.5) * round_trip
    idx = [int(np.argmin(np.abs(t - m))) for m in mids]
    step_error = float(np.max(np.abs(I[idx] - I_exact[idx])) / (1.0 / (0.5 + load)))
    return {
        "uniform_line_end_state_max_rel_error": end_error,
        "uniform_step_plateau_rel_error": step_error,
    }


def study_cases():
    cases = []
    for L in (1.15, 1.30, 1.45):
        for density, sigma_p in (("night", 1.0), ("day", 5.0), ("day", 10.0)):
            cases.append(("closed", L, density, sigma_p, None))
    for L in (2.0, 3.0, 5.0):
        for density, sigma_p in (("night", 1.0), ("day", 10.0)):
            cases.append(("upper", L, density, sigma_p, 1.0e6))  # load speed 1000 km/s
            cases.append(("upper", L, density, sigma_p, None))  # local Alfvén speed
    return cases


def main():
    periods = np.logspace(0, 3, 121)  # 1 s to 1000 s
    results = []
    for kind, L, density, sigma_p, upper_speed in study_cases():
        c = compare(line_case(kind, L, density, sigma_p, upper_speed), periods)
        row = {
            "kind": kind,
            "L": L,
            "density": density,
            "sigma_p_S": sigma_p,
            "upper_load_speed": None
            if kind == "closed"
            else ("1000 km/s" if upper_speed else "local v_A"),
            "length_km": round(c["length_km"], 1),
            "transit_s": round(c["transit_s"], 2),
            "inductive_time_s": round(c["inductive_time_s"], 2),
            "eps_drive": round(c["eps_drive"], 3),
            "eps_far": round(c["eps_far"], 3),
            "v_A_range_km_s": [round(c["v_A_min_km_s"]), round(c["v_A_max_km_s"])],
        }
        for end in ("drive", "far"):
            es, ind = c[f"{end}_es"], c[f"{end}_ind"]
            row[f"{end}_es_10pct_period_s"] = first_period_below(periods, es, 0.10)
            row[f"{end}_ind_10pct_period_s"] = first_period_below(periods, ind, 0.10)
            row[f"{end}_ind_beats_es_above_s"] = crossover_period(periods, es, ind)
            row[f"{end}_err_es_at_60s"] = round(float(np.interp(60.0, periods, es)), 4)
            row[f"{end}_err_ind_at_60s"] = round(float(np.interp(60.0, periods, ind)), 4)
        results.append(row)
    checks = verify()
    out = Path("experiments/gap/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / "transmission_line_2026-12-04.json").write_text(
        json.dumps({"verification": checks, "results": results}, indent=1)
    )
    plot(periods)
    print(json.dumps(checks, indent=1))
    for row in results:
        print(row)


def plot(periods):
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["svg.fonttype"] = "none"  # keep text as text in the SVG
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = [
        (
            ("closed", 1.30, "day", 5.0, None),
            "Closed, L=1.3, day, $\\Sigma_P$=5 S",
            ("driven hemisphere", "conjugate hemisphere"),
        ),
        (
            ("upper", 3.0, "day", 10.0, 1.0e6),
            "Upper-connected, L=3, day, $\\Sigma_P$=10 S",
            ("drive in ionosphere", "drive from MAGE"),
        ),
    ]
    for ax, (args, title, labels) in zip(axes[:2], panels):
        c = compare(line_case(*args), periods)
        ax.loglog(periods, c["drive_es"], color="C0", label=f"electrostatic, {labels[0]}")
        ax.loglog(periods, c["drive_ind"], color="C1", label=f"inductive gap, {labels[0]}")
        ax.loglog(periods, c["far_es"], color="C0", ls="--", label=f"electrostatic, {labels[1]}")
        ax.loglog(periods, c["far_ind"], color="C1", ls="--", label=f"inductive gap, {labels[1]}")
        ax.axhline(0.1, color="0.6", lw=0.8, ls=":")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("period (s)")
        ax.set_ylabel("relative error of ionospheric current")
        ax.legend(fontsize=7, loc="lower left")
    case = line_case(*panels[0][0])
    Rs, load, length = case["source_resistance"], case["load"], case["s"][-1]
    t, I = fdtd_step_current(case["s"], case["v_A"], Rs, load, t_end=120.0)
    keep = slice(None, None, max(1, len(t) // 4000))  # plotted points only
    t, I = t[keep], I[keep]
    I_inf = 1.0 / (Rs + load)
    tau = MU0 * length / (Rs + load)
    ax = axes[2]
    ax.plot(t, I / I_inf, lw=0.8, label="cold-plasma MHD (reference)")
    ax.plot(t, 1 - np.exp(-t / tau), lw=1.5, label="inductive gap (adopted)")
    ax.plot(t, np.ones_like(t), lw=1.0, ls="--", label="electrostatic mapping")
    ax.set_xlim(0, 120)
    ax.set_title("Step response, driven hemisphere,\nclosed L=1.3, day, $\\Sigma_P$=5 S", fontsize=10)
    ax.set_xlabel("time after step (s)")
    ax.set_ylabel("current / steady current")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = Path("docs/source/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "transmission_line_validity.svg")


if __name__ == "__main__":
    main()
