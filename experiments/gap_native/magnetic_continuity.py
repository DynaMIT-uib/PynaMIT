"""Test magnetic continuity across the field-line separatrix.

Use two exact axial winds and both real phases of m=1 for the
travelling winds. The trial laws are confined to this study.
Measure outward current per radian in shrinking tubes, including
any line term, before converting to magnetic jump in the gap.
"""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss, legvander

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import lower_reference as L
from experiments.gap_native import operators as O
from experiments.gap_native import order_evolution as E
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

MOMENT = O.BE * O.RE**3
WIDTHS_KM = np.array([100, 10, 1, 0.1, 0.01, 0.001, 0.00001])
SAMPLE = RI + 200e3
# Magnetic degree, cap degree, closed count, load degree,
# upper rows, lower rows and lower stream degree.
LEVELS = (
    (16, 20, 12, 44, 64, 72, 44),
    (24, 28, 16, 44, 72, 84, 48),
    (36, 36, 20, 54, 84, 92, 56),
    (48, 48, 24, 66, 96, 96, 64),
    (64, 60, 32, 82, 108, 108, 80),
    (80, 76, 36, 96, 128, 122, 96),
)


def axial_current(apex, cap, transfer, law, *, time=None):
    """Return northern F = r sin(theta) B_phi / mu0 in amperes.

    Use a 100 m/s zonal wind proportional to sin(theta), with
    a further cos(theta) for the through current. Evaluate the
    180 s phasor, or switch on that wind at t=0 from rest.
    At the grazing tube specify the side explicitly with cap.
    """
    q = 1 / np.asarray(apex)
    m = np.sqrt(1 - RI * q)
    z = np.where(cap, np.sqrt(np.maximum(1 - RM * q, 0)), 0.0)
    length = np.sqrt(1 + 3 * z**2)
    cosine = 2 * z / length
    source = 100 * MOMENT / RI * (m if transfer else np.asarray(cap, dtype=float))
    resistance = 0.4 * m / (q * (1 + 3 * m**2))
    inductance = MU0 * (m - z) / q**2
    upper = np.where(cap, MU0 * 1e6 / (q * length), 0.0)
    if law == "area" or (law == "paired" and transfer):
        upper *= cosine
    elif law == "paired":
        # Net leakage sees r_M / C. Scale the entire equation
        # by C on cap tubes, including the one-sided limit.
        scale = np.where(cap, cosine, 1.0)
        source = source * scale
        resistance *= scale
        inductance *= scale
    elif law != "original":
        raise ValueError(law)
    resistance += upper
    if time is None:
        return source / (resistance + 1j * (2 * np.pi / 180) * inductance)
    relaxation = inductance / resistance
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(np.asarray(time) == 0, 0, -np.expm1(-np.asarray(time) / relaxation))
    return source * fraction / resistance


def strip_integrals(outer, cap, closed, widths_m, count):
    """Return two regular north-leg current integrals per mode.

    Use apex radii L within width of the last closed line. In
    the north the outward radial flux per radian is -M dL/L²
    with M in T m³. On the cap use tau² = 1 - R_M/L before
    multiplying by alpha. The alpha pole cancels analytically.
    """
    v, w = leggauss(count)
    v = (1 + v) / 2
    w = w / 2
    width = np.asarray(widths_m)[:, None]
    limit = np.sqrt(width / (outer + width))
    tau = limit * v
    profile = legvander(2 * tau - 1, cap) * np.sqrt(2 * np.arange(cap + 1) + 1)
    cap_flux = -2 * MOMENT / outer * limit * w * np.sqrt(1 - tau**2)
    height = outer - width * v
    modes = legvander(1 - 2 * width * v / (outer - RI), closed - 1)
    closed_flux = -MOMENT * width * w / height**2
    return (cap_flux[..., None] * profile).sum(axis=1), (closed_flux[..., None] * modes).sum(
        axis=1
    )


def line_currents(items, y, outer, widths_m, count=96):
    """Return line, cap and closed currents (A/rad) at longitude 0."""

    def columns(part):
        return y[
            [i for i, (kind, _, _, phase) in enumerate(items) if kind == part and phase == "cos"]
        ]

    closed = columns("closed")
    cap, belt = strip_integrals(outer, len(columns("north")) - 1, len(closed), widths_m, count)
    line = np.stack([columns("sheet_" + side)[0] for side in ("south", "north")])
    legs = np.stack((-cap @ columns("south"), cap @ columns("north")))
    return line, legs, np.stack((-belt @ closed, belt @ closed))


def magnetic_jump(line, radius, outer):
    """Give cap minus belt eastward magnetic field in tesla.

    The outward unit tangent of each leg crossed into the
    cap-pointing normal gives east in the south, west in the
    north. Azimuthal length per radian is r sqrt(r/R_M).
    """
    return MU0 * np.stack((line[0], -line[1])) / (radius * np.sqrt(radius / outer))


def parts(z):
    """Retain both parts of each complex amplitude."""
    return np.stack((z.real, z.imag), axis=-1).tolist()


def measure(items, y, outer):
    """Test the line coefficient against integrated currents."""
    line, cap, belt = line_currents(items, y, outer, 1000 * WIDTHS_KM)
    finer = line_currents(items, y, outer, 1000 * WIDTHS_KM, 128)
    total = line[:, None] + cap + belt
    check = np.max(abs(total - (finer[0][:, None] + finer[1] + finer[2])))
    cos, sin = np.split(y[: len(items)], 2)
    # A coefficient norm mixes A/rad with A/(T m²). Check
    # the travelling phase in the physical line and strips.
    residual = sin + 1j * cos
    ell, a, b = line_currents(items, residual, outer, 1000 * WIDTHS_KM)
    err = 1e9 * np.max(abs(magnetic_jump(ell[:, None] + a + b, SAMPLE, outer)), axis=(0, 1))
    line_error = 1e9 * np.max(abs(magnetic_jump(ell, SAMPLE, outer)), axis=0)
    jump = 1e9 * magnetic_jump(line, SAMPLE, outer)
    result = dict(
        line_A=parts(line),
        jump_nT=parts(jump),
        magnitude_nT=abs(jump).tolist(),
        strip_A=parts(total),
        cap_A=parts(cap),
        closed_A=parts(belt),
        strip_change_A=check,
        phase_strip_nT=err.tolist(),
        phase_line_nT=line_error.tolist(),
    )
    print(
        "jump nT",
        np.round(abs(jump[1]), 5),
        "north strips A",
        np.round(abs(total[1, :, 0]), 1),
        "phase",
        err,
        flush=True,
    )
    return result


def upper_work(top, density, *, load_degree, sheet_basis, fraction, paired, items):
    """Test two passive conductance laws on the axial dipole.

    Scale the usual conductance by w/C. The density argument
    enters only as its square root. This is a constitutive
    sensitivity, not an inferred plasma density.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("Use a surface fraction from zero to one.")
    cosine = abs(top["field"][0]) / np.linalg.norm(top["field"], axis=0)
    ratio = ((1 - fraction) * cosine + fraction) / cosine
    direct = gap_alfven_load(
        top, density * ratio**2, load_degree=load_degree, sheet_basis=sheet_basis
    )
    direct = {key: direct[key] for key in ("D", "sheet_moments")}
    if not paired:
        return direct
    # Reflection reverses Br. Equal alpha and opposite line
    # currents therefore transfer current across the fold.
    # In the other subspace both legs feed the upper sheet.
    mirror = np.arange(len(items))
    sign = np.ones(len(items))
    for i, (part, j, m, phase) in enumerate(items):
        if part.endswith("north"):
            k = items.index((part.replace("north", "south"), j, m, phase))
            mirror[i], mirror[k] = k, i
            if part.startswith("sheet"):
                sign[[i, k]] = -1
    net = gap_alfven_load(
        top, density / ratio**2, load_degree=load_degree, sheet_basis=sheet_basis
    )
    # P = (I ± reflection)/2. Project the work on both sides,
    # but only the current axis of the upper magnetic moments.
    work = np.zeros_like(direct["D"])
    moments = np.zeros_like(direct["sheet_moments"])
    for load, parity in ((direct, 1), (net, -1)):
        D = load["D"]
        W = load["sheet_moments"]
        a = parity * sign[:, None]
        PD = (D + a * D[mirror]) / 2
        work += (PD + PD[:, mirror] * a.T) / 2
        moments += (W + a * W[mirror]) / 2
    return dict(D=work, sheet_moments=moments)


def external_steps(model, outer, nodes, K, Q):
    """Apply a 10 nT magnetic step and a 1 kV voltage switch.

    A free lower stream spans all retained m=1 sheet harmonics.
    The instantaneous magnetic increment and change of current
    rate therefore require only the magnetic matrix. Combine
    sine and cosine to get the maximum over longitude.
    """
    top = model["top"]
    items, basis, H = model["items"], model["basis"], model["H"]
    x = top["branch"] * top["tau"]
    voltage = 1000 * O.compatible_pattern(x, top["longitude"])
    force = np.zeros((len(H), 2))
    j = np.flatnonzero((basis.m == 1) & (basis.n == 1))[0]
    force[:, 0] = -(4 * np.pi * outer**2 / MU0) * model["P"][:, j] * 1e-8
    force[: len(items), 1] = -top["jr"] @ (top["area"] * voltage)
    scale = np.sqrt(H.diagonal())
    scaled = H / np.outer(scale, scale)
    y = np.linalg.solve(scaled, force / scale[:, None]) / scale[:, None]
    a, b = np.split(y[: len(items)], 2)
    line, cap, belt = line_currents(items, a + 1j * b, outer, WIDTHS_KM * 1000)
    change = 1e9 * abs(magnetic_jump(line, SAMPLE, outer))
    bands = 1e9 * abs(magnetic_jump(line[:, None] + cap + belt, SAMPLE, outer))
    nf = len(items)
    # Eliminate the massless lower stream modes and evolve
    # the retained magnetic coordinates without a time step.
    active = np.r_[np.ones(nf, dtype=bool), basis.m == 1]
    projection = Q[active][nf:]
    _, D, wind = L.sheet_work(nodes, K, model["load"]["D"])
    _, _, work, _, singular = E.eliminate((projection[:, :nf], projection[:, nf:]), D, wind)
    times = np.array([1e-5, 0.001, 0.01, 0.1, 1.0, 10.0])
    v = force[active, 1]
    trajectory = E.gap_linkage_evolution(
        H[np.ix_(active, active)],
        np.zeros((len(v), 1)),
        work,
        [0.0, times[-1]],
        np.zeros((1, 2)),
        np.stack((v, v), axis=1),
        times,
        initial_amplitudes=np.zeros(len(v)),
    )
    cosine, sine = np.split(trajectory["amplitudes"][:nf], 2)
    amplitudes = cosine + 1j * sine
    ell, a, b = line_currents(items, amplitudes, outer, WIDTHS_KM * 1000)
    response = 1e9 * abs(magnetic_jump(ell, SAMPLE, outer))
    strips = 1e9 * abs(magnetic_jump(ell[:, None] + a + b, SAMPLE, outer))
    return dict(
        time_s=times.tolist(),
        switch_nT=response.tolist(),
        switch_strip_nT=strips.tolist(),
        projection_ratio=singular[-1] / singular[0],
        jump_nT=change[:, 0].tolist(),
        rate_nT_s=change[:, 1].tolist(),
        strip_nT=bands[:, :, 0].tolist(),
        strip_nT_s=bands[:, :, 1].tolist(),
        relative=(np.linalg.norm(H @ y - force, axis=0) / np.linalg.norm(force, axis=0)).tolist(),
    )


def winds(path, outer, resolution, fraction, *, omit=False, wind_degree=2, paired=False):
    """Solve with a free lower stream and test the magnetic trace."""
    n, p, c, size, upper, rows, d = resolution
    items = [i for i in gap_current_items(1, c, p) if i[2]]
    load_law = partial(upper_work, fraction=fraction, paired=paired, items=items)
    model = L.dipole_magnetic(path, n, p, c, size, upper, outer_radius=outer, upper_load=load_law)
    items, basis = model["items"], model["basis"]
    nodes = L.dipole_nodes(items, basis, rows, 4, outer_radius=outer, wind_degree=wind_degree)
    K, Q = L.currents(nodes, basis, "free", d)
    H, load = model["H"], model["load"]["D"]
    if omit:
        # Retain all cap and closed modes, omitting only the two
        # explicit line terms in each phase. Re-solve the equations.
        keep = np.array([not i[0].startswith("sheet") for i in items])
        cols = np.r_[keep, np.ones(K.shape[2] - len(items), bool)]
        K, Q = K[:, :, cols], Q[:, cols]
        load = load[np.ix_(keep, keep)]
    y, result = L.response(nodes, K, Q, H, load)
    # Fixed geographic weight, independent of the moving footprint.
    current = K @ y
    heating = (
        0.5e-6 * np.einsum("apj,abp,bpj->pj", current.conj(), nodes["resistance"], current).real
    )
    weighted = (nodes["area"] * (1 - nodes["x"] ** 2) ** 4) @ heating
    if paired and wind_degree == 2:
        result["events"] = external_steps(model, outer, nodes, K, Q)
    magnetic = Q @ y
    energy = 0.25e-6 * np.sum(magnetic.conj() * (H @ magnetic), axis=0).real
    result.update(
        energy_MJ=energy.tolist(),
        radius_m=outer,
        weighted_MW=weighted.tolist(),
        wind_degree=wind_degree,
        footprint_deg=np.rad2deg(np.arccos(np.sqrt(RI / outer))),
        fraction=fraction,
        paired=paired,
        omit=omit,
        resolution=list(resolution),
        **measure(items, magnetic, outer),
    )
    if max(result["balance"], result["residual"]) > 1e-8:
        raise ArithmeticError("Power or harmonic equation failed.")
    return result


def sweep(root, factor, fraction, omit, wind_degree, study):
    """Keep all degrees and both signs of the frequency."""
    outer = factor * O.RE
    path = root / f"r{factor}.npz"
    data = []
    levels = LEVELS if fraction == 0 and wind_degree == 2 else LEVELS[:-1]
    if study == "load":
        levels = [
            (48, 48, 24, k, b, 104, 68)
            for k, b in ((54, 112), (66, 112), (88, 112), (88, 168), (128, 168), (168, 210))
        ]
    if study in {"refine", "paired"}:
        levels = [
            (n, p, c, 2 * p + 32, 2 * p + 60, rows, d) for n, p, c, _, _, rows, d in LEVELS[:-1]
        ]
    if study == "paired":
        levels = levels[:4]
    for level in levels:
        print(factor, fraction, omit, level, flush=True)
        data.append(
            winds(
                path,
                outer,
                level,
                fraction,
                omit=omit,
                wind_degree=wind_degree,
                paired=study == "paired",
            )
        )
    key = f"{study}-{factor}-{fraction}-{int(omit)}-{wind_degree}.json"
    (root / key).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def longitude_rms(values):
    """Average phasor magnitudes over label longitude."""
    return np.sqrt(np.mean(abs(values) ** 2, axis=0)).tolist()


def igrf_jumps(root, columns):
    """Measure the IGRF jump on a shell inside the gap.

    The tangent along the fold must be projected perpendicular
    to the outward field line before converting A/rad to A/m.
    The two voltage columns give rates, not jumps.
    """
    field, _ = fields(fixed_igrf=True)
    phi = np.arange(columns) * 360.0 / columns
    apex, flux = A.apex_surface(field, np.full(columns, RM), phi)
    grids = next(A.descending_crossings(field, apex, [SAMPLE]))
    factor = flux / (MOMENT / RM**2)
    with np.load(root / "batch/driven/igrf/magnetic.npz") as data:
        impulses = data["rate"][: len(F.ITEMS), 2:]
    observations = {}
    for side, grid in zip(("south", "north"), grids, strict=True):
        unit = np.asarray(field.evaluate(grid, SAMPLE))
        unit = unit / np.linalg.norm(unit, axis=0)
        ds = B.tangent(grid, columns, SAMPLE)
        span = np.sqrt(np.sum(ds**2, axis=0) - np.sum(ds * unit[1:], axis=0) ** 2)
        line = G.sheet_current_matrix(F.ITEMS, phi, "sheet_" + side)
        jump = 1e9 * MU0 * (factor / span)[:, None] * line
        rows = {}
        for tag in (
            "g80s23/c23b32k16",
            "g112s23/c23b32k16",
            "g128w20/c23b32k16",
            "g128w20/c23b32k18",
            "g128w20/c23b32k20",
        ):
            with np.load(root / tag / "currents.npz") as data:
                b = jump @ data["field"][: len(F.ITEMS)]
            rows[tag] = dict(rms_nT=longitude_rms(b), max_nT=np.max(abs(b), axis=0).tolist())
        induced = jump @ impulses
        observations[side] = dict(
            winds=rows,
            magnetic_step_nT=longitude_rms(induced[:, :2]),
            voltage_step_nT_per_s=longitude_rms(induced[:, 2:]),
        )
    return observations


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    folder = Path(directory)
    if stage in {"sweep", "load", "refine", "paired"}:
        factor, fraction, omit, degree = args
        sweep(folder, float(factor), float(fraction), bool(int(omit)), int(degree), stage)
    elif stage == "igrf":
        measurements = {count: igrf_jumps(Path(args[0]), count) for count in (96, 128)}
        print(measurements[128], flush=True)
        (folder / "rim.json").write_text(
            json.dumps(measurements, allow_nan=False, indent=2) + "\n"
        )
    else:
        raise ValueError(stage)
