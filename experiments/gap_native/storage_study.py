"""Measure the traces and energy of trial dipole loads."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.linalg import block_diag

from experiments.gap_native import lower_reference as L
from experiments.gap_native import magnetic_continuity as M
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import surface_storage as S
from experiments.gap_native.igrf_pairing import RI, RM

WIDTHS_KM = M.WIDTHS_KM[3:]


def rim_fields(z, traces, edge):
    """Extrapolate the order-one fields at longitude zero.

    Use the cosine phase for meridional E and zonal B. The
    orthogonal phase supplies the other tangential components.
    On the north z E_r = -sqrt(1-z²) E_theta / 2. The south
    reverses only the through contribution to z E_r. Physical
    units follow after dividing the sheet amplitudes by R_M.
    """
    et, bp = traces[True, 0]
    en, bn = traces[False, 0]
    ep, bt = traces[True, 1]
    scale = -np.sqrt(1 - z * z)[:, None] / (2 * RM)
    # Odd meridional E and odd zonal B use the net symmetry.
    # Odd zonal E and odd meridional B use the through symmetry.
    electric = np.stack((en, ep)) / RM
    magnetic = np.stack((bn, bt)) * MU0 / RM
    fits = []
    for start in (0, 1):
        take = slice(start, np.searchsorted(z, edge))
        x = 2 * z[take] / edge - 1
        # Fit the complete first interval, including both
        # the constant and the linear term in z E_r.
        pol = np.polynomial.legendre
        modes = np.eye(len(x))
        at_edge = np.array([pol.legval(-1, pol.legder(modes, m=k)) for k in range(3)])
        rows = np.linalg.solve(pol.legvander(x, len(x) - 1).T, at_edge.T).T
        rows *= np.array([1, 2 / edge, 2 / edge**2])[:, None]
        through = rows @ (scale[take] * et[take])
        net = rows @ (scale[take] * en[take])
        fits.append((through, net))
        if start == 0:
            Ej = 2 * np.linalg.norm(rows[0] @ electric[:, take], axis=0)
            Bj = 2 * np.linalg.norm(rows[0] @ magnetic[:, take], axis=0)
            Bphi = MU0 * (rows[0] @ bp[take]) / RM
    through, net = fits[0]
    expected = -1j * R.OMEGA * RM * Bphi
    return dict(
        first_z=float(z[0]),
        tangent_jump_mVm=(1e3 * Ej).tolist(),
        magnetic_jump_nT=(1e9 * Bj).tolist(),
        azimuthal_nT=M.parts(1e9 * Bphi),
        through_pole_uVm=M.parts(1e6 * through[0]),
        radial_pole_uVm=M.parts(1e6 * net[0]),
        radial_finite_mVm=M.parts(1e3 * net[1]),
        radial_fit_change_mVm=(1e3 * abs(net[1] - fits[1][1][1])).tolist(),
        through_finite_mVm=M.parts(1e3 * through[1]),
        through_slope_mVm=M.parts(1e3 * through[2]),
        expected_slope_mVm=M.parts(1e3 * expected),
        slope_change_mVm=(1e3 * abs(through[2] - fits[1][0][2])).tolist(),
    )


def boundary_check(model, Y, storage, potential, *, local=False):
    """Reconstruct both electric components on the top sphere.

    Use the unconstrained circulating currents for surface
    Faraday. Test their solution against spherical harmonics
    and integrate the complex Poynting flux directly.
    """
    load, basis = model["load"], model["basis"]
    z, w = load["z"], load["w"]
    s = np.sqrt(1 - z**2)
    through, net, east, inductance = load["coefficients"]
    A, B = S.magnetic_shapes(z, basis.max_degree)
    ell = np.arange(1, basis.max_degree + 1)
    Ylm = s[:, None] * A
    nf = len(model["items"])
    h = nf // 2
    iw = 1j * R.OMEGA
    flux = 0j
    returned = 0.0
    stored = np.zeros_like(R.OMEGA)
    scattered = 0.0
    errors = []
    traces = {}
    cosine, sine = np.split(np.flatnonzero(basis.m == 1), 2)
    for transfer, (base, f, g) in zip((True, False), load["profiles"], strict=True):
        # The two phases give orthogonal fields on the sphere.
        active = ell % 2 == int(transfer)
        resistance = through if transfer else net
        u, v = S.circulation(z, model["size"], transfer, load["stream"])
        operator = (u.T * (w * resistance)) @ u + (v.T * (w * east)) @ v
        scale = np.sqrt(operator.diagonal())
        for i, modes, sign in ((0, sine, 1), (1, cosine, -1)):
            cap = base @ Y[i * h : (i + 1) * h]
            k = f @ cap
            j = g @ cap
            # beta/mu0 in amperes. br is R² B_r / mu0.
            n = ell[:, None]
            p = sign * (model["P"][:, modes].T @ Y) / MU0 * active[:, None]
            a = sign * (potential[:, modes].T @ Y) * active[:, None]
            beta = n * p + a
            br = RM * Ylm @ (n * ((n + 1) * p - a))
            bphi = k - A @ beta
            btheta = B @ beta - j
            reactive = 0.0
            if transfer and storage != "none":
                current = bphi if storage == "field" else k
                reactive = inductance[:, None] * current
                stored += np.sum(w[:, None] * current.conj() * reactive, axis=0).real
            # Electric components multiplied by R. Use the full
            # pair of fields, including the curl of L dF/dt.
            rhs = -iw * (
                (u.T * (w * s)) @ (MU0 * br) + (u.T * w) @ np.broadcast_to(reactive, k.shape)
            )
            rhs -= (u.T * (w * resistance)) @ k + (v.T * (w * east)) @ j
            solution = (
                np.linalg.solve(operator / np.outer(scale, scale), rhs / scale[:, None])
                / scale[:, None]
            )
            Etheta = resistance[:, None] * (k + u @ solution) + iw * reactive
            Ephi = east[:, None] * (j + v @ solution)
            if local:
                traces[transfer, i] = (Etheta, bphi) if i == 0 else (Ephi, btheta)
            flux += w @ (Etheta * bphi.conj() - Ephi * btheta.conj())
            returned += MU0 * RM * np.sum(2 * (n + 1) / (2 * n + 1) * abs(beta) ** 2, axis=0)
            scattered += MU0 * RM * np.sum(2 * abs(a) ** 2, axis=0)
            # Test curl E + dB_n/dt with each order-one Ylm.
            residual = (A.T * w) @ Etheta + (B.T * w) @ Ephi + iw * MU0 * ((Ylm.T * w) @ br)
            errors.append(np.linalg.norm(residual[active], axis=0))
    loss = np.sum(Y[:nf].conj() * (load["D"] @ Y[:nf]), axis=0).real
    expected = loss + iw * 2 * np.pi * (returned + stored)
    scale = np.linalg.norm((model["P"].T @ Y) * basis.n[:, None] ** 2, axis=0) * abs(iw) * RM
    result = dict(
        poynting_error=(abs(2 * np.pi * flux - expected) / abs(expected)).tolist(),
        faraday_error=(np.max(errors, axis=0) / scale).tolist(),
        reactive_MJ=(0.5e-6 * np.pi * stored).tolist(),
        field_adjustment_MJ=(0.5e-6 * np.pi * scattered).tolist(),
    )
    if local:
        result["upper_trace"] = rim_fields(z, traces, model["layout"][0, 0])
    return result


def rim_prediction(model, Y, storage, potential):
    """Predict J_r at grazing for continuous transfer solutions."""
    basis = model["basis"]
    K = model["load"]["rim"] @ Y[: len(model["items"]) // 2]
    sine = np.split(np.flatnonzero(basis.m == 1), 2)[1]
    ell = np.arange(1, basis.max_degree + 1)
    derivative = S.magnetic_shapes(np.zeros(1), basis.max_degree)[0][0]
    beta = ell[:, None] * (model["P"][:, sine].T @ Y) + MU0 * (potential[:, sine].T @ Y)
    b = MU0 * K - derivative @ beta / RM
    m = np.sqrt(1 - RI / RM)
    impedance = 0.4 * m * RM / (1 + 3 * m**2) + 1j * R.OMEGA * MU0 * m * RM**2
    source = {"none": 0.0, "current": MU0 * K, "field": b}[storage]
    j = -1j * R.OMEGA * RM * (b - source) / impedance
    return b, MU0 * K, j


def regular_numerator(p):
    """Multiply normalized shifted Legendre modes by cap cosine."""
    k = np.arange(p)
    product = np.eye(p + 1, p) / 2
    coupling = (k + 1) / (2 * np.sqrt((2 * k + 1) * (2 * k + 3)))
    product[k + 1, k] = coupling
    product[k[:-1], k[1:]] = coupling[:-1]
    return product


def bounded_caps(p, c, count):
    """Expand regular currents in the unrestricted coordinates.

    Multiply each normalized cap polynomial by z to remove
    the pole of alpha. Drop all separate line coefficients.
    Closed tubes and lower streams are left unchanged.
    """
    product = regular_numerator(p)
    phase = np.zeros((count // 2, c + 2 * p))
    phase[:c, :c] = np.eye(c)
    phase[c : c + p + 1, c : c + p] = product
    phase[c + p + 1 : c + 2 * p + 2, c + p :] = product
    return block_diag(phase, phase)


def regular_comparison(nodes, K, Q, H, D, Y, p, c, items):
    """Test how much explicit continuity and bounded FAC cost."""
    U = bounded_caps(p, c, len(D))
    V = block_diag(U, np.eye(K.shape[2] - len(D)))
    y, result = L.response(nodes, K @ V, Q @ V, H, U.T @ D @ U)
    X = Q @ (V @ y)
    error = X - Y
    relative = (
        np.sum(error.conj() * (H @ error), axis=0).real / np.sum(Y.conj() * (H @ Y), axis=0).real
    )
    _, cap, _ = M.line_currents(items, X, RM, 1000 * WIDTHS_KM)
    # Evaluate signed j_parallel at the common northern foot.
    k = np.arange(p + 1)
    field = M.MOMENT / RI**3 * np.sqrt(1 + 3 * (1 - RI / RM))
    derivative = -((-1.0) ** k) * k * (k + 1) * np.sqrt(2 * k + 1)
    north = derivative @ X[c : c + p + 1]
    closed = np.sum(X[:c], axis=0)
    return dict(
        relative_energy_norm=np.sqrt(relative).tolist(),
        closed_MW=result["closed_MW"],
        cap_A=M.parts(cap[1]),
        north_nA_m2=M.parts(1e9 * field * north),
        closed_nA_m2=M.parts(1e9 * field * closed),
        balance=result["balance"],
    )


def observe(model, level, degree, storage, *, compare=False):
    """Measure magnetic and current traces at longitude zero."""
    nodes, K, Q, H, D, potential = S.system_at(model, level, degree, storage)
    y, result = L.response(nodes, K, Q, H, D)
    Y = Q @ y
    line, cap, closed = M.line_currents(model["items"], Y, RM, 1000 * WIDTHS_KM)
    jump = 1e9 * M.magnetic_jump(line, M.SAMPLE, RM)
    # Evaluate the cap polynomial at z=0 and differentiate.
    p, c = level[1:3]
    if compare:
        result["bounded"] = regular_comparison(nodes, K, Q, H, D, Y, p, c, model["items"])
    order = np.arange(p + 1)
    radial = -1e9 * 2 * M.MOMENT / RM**3
    amplitude = radial * Y[c : c + p + 1] * np.sqrt(2 * order + 1)[:, None]
    end = (-1.0) ** order
    j = end @ amplitude
    slope = -(end * order * (order + 1)) @ amplitude
    result.update(boundary_check(model, Y, storage, potential))
    if degree == 2 and model["width"] > 0:
        b, source, estimate = rim_prediction(model, Y, storage, potential)
        result.update(
            b_phi_nT=M.parts(1e9 * b),
            mu0_K_theta_nT=M.parts(1e9 * source),
            predicted_nA_m2=M.parts(1e9 * estimate),
        )
    extra = 0.25e-6 * np.sum(Y.conj() * ((H - model["H"]) @ Y), axis=0).real
    result.update(
        line_A=M.parts(line[1]),
        jump_nT=M.parts(jump[1]),
        cap_A=M.parts(cap[1]),
        closed_A=M.parts(closed[1]),
        radial_rim_nA_m2=M.parts(j),
        radial_slope_nA_m2=M.parts(slope),
        extra_MJ=extra.tolist(),
        level=list(level),
        width=model["width"],
        degree=degree,
        storage=storage,
    )
    print(
        level,
        storage,
        degree,
        "jump",
        abs(jump[1]),
        "j",
        abs(j),
        "slope",
        abs(slope),
        "P",
        max(result["poynting_error"]),
        "F",
        max(result["faraday_error"]),
        flush=True,
    )
    return result


BASE = (48, 36, 24, 64, 92, 88, 64)
HIGH = (64, 48, 32, 66, 100, 92, 76)
BATCHES = {
    "joint": (*M.LEVELS[:4], HIGH),
    "magnetic": ((24, 36, *BASE[2:]), (36, 36, *BASE[2:]), BASE, (64, 36, *BASE[2:])),
    "cap": tuple((48, p, *BASE[2:]) for p in (20, 28, 32, 40, 44, 48)),
    "closed": ((48, 36, 16, *BASE[3:]), (48, 36, 32, *BASE[3:])),
    "load": (
        (*BASE[:3], 46, 92, 88, 64),
        (*BASE[:3], 80, 92, 88, 64),
        (*BASE[:4], 80, 88, 64),
        (*BASE[:4], 116, 88, 64),
    ),
    "lower": ((*BASE[:5], 78, 64), (*BASE[:5], 100, 64), (*BASE[:6], 48), (*BASE[:6], 78)),
    "quadrature": (BASE, M.LEVELS[3], HIGH),
    "wind": (BASE, HIGH),
    "width": (BASE, HIGH),
    "reference": (BASE,),
    "bounded": (M.LEVELS[1], BASE, HIGH),
    "narrow": tuple((48, p, 24, 86, 104, 88, 72) for p in (48, 56, 64, 68)),
}


def evaluate(path, study):
    """Keep unsuccessful resolutions beside the finer checks."""
    for level in BATCHES[study]:
        widths = {"width": (0.5, 0.25, 0.1), "reference": (0.0,)}.get(study, (1.0,))
        if study == "narrow":
            model = S.model_at(path, level, 0.1)
            yield observe(model, level, 2, "field", compare=True)
            continue
        if study == "bounded":
            for width in (0.0, 1.0, 0.1):
                model = S.model_at(path, level, width)
                yield observe(model, level, 2, "field" if width else "none", compare=True)
            continue
        for width in widths:
            model = S.model_at(path, level, width)
            if study == "wind":
                for name in ("none", "current"):
                    yield observe(model, level, 2, name)
            if study in ("wind", "reference"):
                yield observe(model, level, 1, "field" if width else "none")
            yield observe(model, level, 2, "field" if width else "none")


def archive(folder):
    """Keep complex amplitudes in eastward and westward order."""
    result = dict(
        period_s=180,
        halfwidth_m=(WIDTHS_KM * 1000).tolist(),
        level=["magnetic", "cap", "closed", "upper", "upper_rows", "lower_rows", "lower_stream"],
        phases=["eastward", "westward"],
        complex_pair=["real", "imaginary"],
        radius_m=RM,
        sample_m=M.SAMPLE,
        meridians={},
        studies={},
    )
    for name in ("fine", "finer", "wide"):
        with np.load(folder / (name + ".npz")) as data:
            result["meridians"][name] = data["parameters"].tolist()
    for study in BATCHES:
        result["studies"][study] = json.loads((folder / (study + ".json")).read_text())
    return result


def plot(data, output):
    """Compare integrated charge flow with the local FAC."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.common_report import save_figure

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    ink, red, blue, green = "#273847", "#bc552f", "#286495", "#087b69"
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9dabb5")
        ax.grid(axis="y", color="#e5eaef")
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, labelsize=9)
        ax.set_yscale("log")
    a.set_title("A   Current in shrinking bands", loc="left", weight="bold", color=ink)
    a.set(
        xscale="log",
        xlim=(0.005, 1.6e4),
        ylim=(5e-4, 6e5),
        xlabel="Apex radius above the last closed tube (m)",
        ylabel="Cap and sheet current (A/rad)",
    )
    records = data["studies"]
    base = [r for r in records["wind"] if r["level"] == list(BASE) and r["degree"] == 2]
    for r, color, label, marker in zip(
        [records["reference"][-1], base[1], base[2]],
        (red, blue, green),
        ("Original", "Store in $K$", "Store in $B$"),
        ("s", "^", "o"),
        strict=True,
    ):
        total = np.array(r["cap_A"])[:, 0] + np.array(r["line_A"])[0]
        current = np.linalg.norm(total, axis=-1)
        a.plot(data["halfwidth_m"], current, marker + "-", lw=2, ms=5, color=color)
        a.text(165, current[0], label, color=color, va="center", size=9)
    a.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    b.set_title("B   Imposing bounded current", loc="left", weight="bold", color=ink)
    b.set(
        xlim=(26, 63),
        ylim=(5, 1.3e6),
        xticks=[28, 36, 48],
        xlabel="Cap polynomial degree",
        ylabel="Footprint current density (nA/m²)",
    )
    for width, side, color, label, marker in (
        (0, "north", red, "Original, cap", "s-"),
        (0, "closed", red, "Original, closed", "s--"),
        (1, "north", green, "Field, cap", "o-"),
        (1, "closed", green, "Field, closed", "o--"),
    ):
        values = [r for r in records["bounded"] if r["width"] == width]
        degrees = [r["level"][1] for r in values]
        current = [np.linalg.norm(r["bounded"][side + "_nA_m2"][0]) for r in values]
        b.plot(degrees, current, marker, lw=2, ms=5, color=color)
        b.text(49.5, current[-1], label, color=color, va="center", size=9)
    save_figure(fig, output)


if __name__ == "__main__":
    root, study = sys.argv[1:]
    folder = Path(root)
    magnetic = {"quadrature": "fine.npz", "narrow": "wide.npz"}.get(study, "finer.npz")
    data = archive(folder) if study == "archive" else list(evaluate(folder / magnetic, study))
    if study == "archive":
        plot(data, folder / "storage.svg")
        plot(data, folder / "storage.png")
    with (folder / (study + ".json")).open("x") as file:
        json.dump(data, file, allow_nan=False)
        file.write("\n")
