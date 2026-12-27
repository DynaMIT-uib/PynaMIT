"""Resolve the 180 s degree-two wind and its frozen IGRF controls.

Reuse the degree-80 refinement matrices. Solve in independent
coordinates. Compare the mean over a cycle with the mean over
frozen wind orientations, and retain the full static range.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy.linalg import lu_factor

from experiments.gap_native import boundary_convergence as B
from experiments.gap_native import linkage as L
from experiments.gap_native import refinement as R
from experiments.gap_native import response_convergence as C
from experiments.gap_native import sheet_work
from experiments.gap_native.igrf_pairing import RI, RM
from experiments.gap_native.production import DEGREE

PERIOD = 180
OMEGA = 2 * np.pi / PERIOD
JOINT = [(m, 18, 24) for m in (4, 6, 8)]
LEVELS = {
    "main": range(7),
    "fine": (2, 4, 6),
    "inner": (0, 4, 6),
    "joint": range(len(JOINT)),
    "polar": (2,),
    "upper": (2,),
    "degree": (24, 48),
    "sheet": (24, 48),
}


def dipole_control(degree):
    """Solve a centred dipole at the same two radii and wind speed."""
    from experiments.gap_native import operators as O
    from experiments.gap_native.grazing_linkage import magnetic_blocks

    model = O.build(
        order=1,
        inner_radius=RI,
        outer_radius=RM,
        degree=degree,
        cap_degree=18,
        closed_count=24,
        load_degree=24,
    )
    H = magnetic_blocks(model["H"], model["F"], model["basis"], model["norms"], RM)["H"]
    ion = O.ionospheric_load(model, (5, 8), (5, 8))
    upper = O.alfven_load(model, 1e6)["D"]
    _, wind = O.neutral_wind(model, 100)
    D = ion["D"] + upper
    currents = model["currents"]
    band = currents["closed"]
    np.testing.assert_array_equal(band, abs(model["latitude"]) < model["separatrix"])
    result = {}
    for name, omega in (("frozen", 0), ("travelling", OMEGA), ("westward", -OMEGA)):
        y = np.linalg.solve(D + 1j * omega * H, wind)
        K = currents["current"].transpose(0, 2, 1) @ (model["Q"] @ y)
        E = np.einsum("akp,k->ap", ion["E"], y)
        work = 0.5 * np.sum(K.conj() * E, axis=0).real * currents["area"]
        load = 0.5 * np.vdot(y, upper @ y).real
        power = 0.5 * np.vdot(y, wind).real
        error = abs(work.sum() + load - power) / power
        if error >= 1e-8:
            raise ArithmeticError("Dipole heating plus load must equal wind work.")
        if omega > 0:
            east, east_work = K, power
        elif omega < 0:
            contrast = hall_contrast(currents["field"], east, K, currents["area"])
            np.testing.assert_allclose(contrast, east_work - power, rtol=1e-9)
            result["hall_contrast_MW"] = float(contrast * 1e-6)
        result[name] = dict(
            global_MW=work.sum() * 1e-6,
            closed_MW=work[band].sum() * 1e-6,
            load_MW=load * 1e-6,
            work_error=error,
        )
    return result


def load_conditioning(main, refined):
    """Measure the effect of coordinates at fixed order and degree."""
    result = {}
    for label, path in (
        ("original", main / "upper-8.npz"),
        ("polar", refined / "upper-8.npz"),
        ("upper", refined / "upper-10-32.npz"),
    ):
        with np.load(path) as data:
            spectrum = data["spectrum"]
            result[label] = dict(
                scaled_eigenvalues=spectrum[[0, -1]].tolist(), condition=spectrum[-1] / spectrum[0]
            )
            D = data["D"]
        if label == "original":
            baseline = D
        else:
            active = np.diag(D) > 0
            scale = np.sqrt(np.diag(D)[active])
            change = (D - baseline)[np.ix_(active, active)]
            result[label]["max_scaled_change"] = np.max(abs(change) / np.outer(scale, scale))
    return result


def refine_upper(folder, load_path):
    """Replace only the passive load in the largest joint system."""
    with np.load(folder.parent / "model-8-2.npz") as model:
        refined = dict(model)
    with np.load(load_path) as load:
        Q = refined["Q"]
        upper = Q.T @ load["D"] @ Q
        residual = np.linalg.norm(load["net"] @ Q) / np.linalg.norm(load["net"])
        if residual > 1e-11:
            raise ValueError("Inconsistent rim currents.")
    refined["ff"] += upper - refined["upper"]
    refined["upper"] = upper
    np.savez(folder / "model-8-2.npz", **refined)


def restrict_degree(main, lower, folder, degree, *, magnetic):
    """Reduce the sheet bandwidth, optionally also the FAC field.

    Use exactly the same toroidal work, Hall load and geometry.
    The stored Green sums include all orders at each degree.
    """
    basis = SHBasis(DEGREE, DEGREE)
    keep = np.flatnonzero(basis.n <= degree)
    with np.load(folder.parent / "model-8-2.npz") as model:
        fac, Q = model["fac"], model["Q"]
        if magnetic:
            with (
                np.load(main / "poloidal-0.npz") as full,
                np.load(main / f"truncation-{degree}.npz") as partial,
            ):
                fac -= Q.T @ (full["H"] - partial["H"]) @ Q
        selected = np.r_[np.arange(len(fac)), len(fac) + keep]
        np.savez(
            folder / f"model-8-{degree}.npz",
            Q=Q,
            fac=fac,
            mutual=model["mutual"][:, keep],
            sheet=model["sheet"][keep],
            upper=model["upper"],
            ff=model["ff"],
            fe=model["fe"][:, keep],
            ef=model["ef"][keep],
            wind=model["wind"][selected],
        )
    source = lower / "load-transpose.npy"
    ids = keep + np.load(source, mmap_mode="r").shape[0] - len(basis.n)
    target = np.lib.format.open_memmap(
        folder / "load-transpose.npy", "w+", float, shape=(len(ids), len(ids))
    )
    for j in range(0, len(ids), 96):
        target[j : j + 96] = np.load(source, mmap_mode="r")[np.ix_(ids[j : j + 96], ids)]


def solve(folder, lower, index, omega):
    """Keep exp(-i phi) and vary the signed temporal frequency."""
    with np.load(folder / f"model-8-{index}.npz") as model:
        wind = model["wind"]
        n = len(model["fac"])
    with np.load(folder / f"scaled-8-{index}.npz") as scaled:
        transform = scaled["transform"]
        wind[:n] = transform.T @ wind[:n]
        D = C.matrix(lower, scaled, len(wind) - n)
        if omega == 0:
            scale = np.sqrt(np.diag(D))
            D /= scale[:, None]
            D /= scale
            stage = lu_factor(D, overwrite_a=True, check_finite=False), scale
            if not np.shares_memory(stage[0][0], D):
                raise RuntimeError("Factor the static load in place.")
            y = L.stage_solve(stage, wind[:, None])[:, 0]
        else:
            H = {key: scaled[key] for key in ("fac", "mutual", "sheet")}
            weight = 20.0
            stage = L.stage_factor(H, D, weight)
            y = L.harmonic_response(H, stage, weight, omega, wind)
    y[:n] = transform @ y[:n]
    return y


def sheet_power(field, current, area):
    """Compute the quadratic work on two real phases, in W.

    Shape the current as (south/east, point, case). Its real
    and imaginary parts are the two quadratures of the wind.
    Use the perpendicular metric, with zero Hall work.
    """
    unit = field / np.linalg.norm(field, axis=0)
    along = np.sum(current * unit[1:, :, None], axis=0)
    K = np.concatenate((np.zeros_like(current[:1]), current)) - unit[:, :, None] * along
    real, imag = K.real, K.imag
    gram = np.array([[real * real, real * imag], [real * imag, imag * imag]])
    return (5 / 89) * np.einsum("ijapc,p->cij", gram, area)


def hall_contrast(field, east, west, area):
    """Return east minus west input power from the Hall term (W).

    For real D, symmetric H and one complex spatial forcing f,
    (D ± i omega H)y_± = f. Subtract y_-^* f from f^* y_+.
    Half the real part equals -Re(y_-^* D_H y_+), where D_H is
    the skew part of D. Integrate directly on the sheet in the
    south, east frame. The Hall resistance is 8/89 ohm.
    """
    b = field[0] / np.linalg.norm(field, axis=0)
    cross = west[0].conj() * east[1] - west[1].conj() * east[0]
    return -(8 / 89) * np.sum(b * area * cross.real)


def residuals(model, lower, y, frequencies, *, drive=None):
    """Check the full unscaled voltage for each signed frequency."""
    H = {key: model[key] for key in ("fac", "mutual", "sheet")}
    n = len(H["fac"])
    u, v = y[:n], y[n:]
    loss = np.vstack((model["ff"] @ u + model["fe"] @ v, model["ef"] @ u))
    path = lower / "load-transpose.npy"
    m = np.load(path, mmap_mode="r").shape[0] - len(v)
    for j in range(0, len(v), 96):
        D = np.load(path, mmap_mode="r")[m + j : m + j + 96, m:].T
        z = v[j : j + 96]
        loss[n:] += D @ z.real.copy() + 1j * (D @ z.imag.copy())
        del D
    flux = L.magnetic_flux(H, y.real) + 1j * L.magnetic_flux(H, y.imag)
    rate = flux * (1j * frequencies)
    if drive is None:
        drive = model["wind"][:, None]

    def norm(a):
        return np.sqrt(np.sum(a.conj() * L.magnetic_solve(H, a), axis=0).real)

    error = norm(loss + rate - drive) / norm(drive)
    if not np.all(error < 1e-7):
        raise ValueError(f"Unresolved voltage in the magnetic dual norm {error}")
    return error, np.sum(y.conj() * flux, axis=0).real / 4


def regional_work(lower, closure, fac, sheet):
    """Integrate actual traced cap and closed footprints."""
    with np.load(lower / "nodes-0.npz") as d:
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
        area, field = d["area"], d["field"]
    # Compute the wind emf again directly from the analytic
    # geographic harmonic, independently of the assembled drive.
    theta, phi = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    amplitude = 100 * np.sqrt(15 / (8 * np.pi)) * np.exp(-1j * phi)
    emf = amplitude * field[0] * np.stack((1j * np.cos(theta), np.cos(2 * theta)))
    wind_work = np.zeros(sheet.shape[1])
    contrast = 0.0
    parts = B.geometry(lower)[:4]
    labels = np.repeat(np.arange(4), [p["grid"].size for p in parts])
    if len(labels) != len(area):
        raise ValueError("The four regions must cover the observation grid.")
    # xi = sin(apex latitude) / sin(last closed latitude).
    # On the closed band the quadrature is Gauss in xi.
    rows, columns = parts[1]["solid_angle"].shape
    xi = (np.polynomial.legendre.leggauss(rows)[0] + 1) / 2
    x2 = (1 - RI / RM) * xi**2
    weight = (1 - x2 / (1 - x2) / (RM / RI - 1)) ** 3
    interior = np.zeros_like(area)
    interior[labels == 1] = np.repeat(weight[::-1], columns)
    interior[labels == 2] = np.repeat(weight, columns)
    weights = np.vstack([labels == k for k in range(4)] + [interior]) * area
    power = np.zeros((5, sheet.shape[1], 2, 2))
    basis = SHBasis(DEGREE, DEGREE)
    for points, harmonics in sheet_work.sheet_blocks(basis, grid, batch=64):
        K = harmonics @ sheet.real.copy() + 1j * (harmonics @ sheet.imag.copy())
        block = np.load(closure / "closure.npy", mmap_mode="r")[:, points]
        K += block @ fac.real.copy() + 1j * (block @ fac.imag.copy())
        del block
        wind_work -= 0.5 * np.einsum("apc,ap,p->c", K.conj(), emf[:, points], area[points]).real
        if sheet.shape[1] == 3:
            contrast += hall_contrast(field[:, points], K[:, :, 1], K[:, :, 2], area[points])
        for k, w in enumerate(weights):
            if np.any(w[points]):
                power[k] += sheet_power(field[:, points], K, w[points])
    return power, wind_work, contrast


def compare(folder, lower, closure, index, states, rule):
    """Balance wind, Joule and load work before quoting a ratio."""
    both = states.shape[1] == 3
    frequencies = np.array([0, OMEGA, -OMEGA] if both else [0, OMEGA])
    with np.load(folder / f"model-8-{index}.npz") as model:
        restricted = rule in ("degree", "sheet")
        error, energy = residuals(model, folder if restricted else lower, states, frequencies)
        Q = model["Q"]
        u, v = states[: Q.shape[1]], states[Q.shape[1] :]
        work = np.sum(states.conj() * model["wind"][:, None], axis=0).real / 2
        load = np.sum(u.conj() * (model["upper"] @ u), axis=0).real / 2
    if restricted:
        basis = SHBasis(DEGREE, DEGREE)
        padded = np.zeros((len(basis.n), states.shape[1]), complex)
        padded[basis.n <= index] = v
        v = padded
    power, direct, contrast = regional_work(lower, closure, Q @ u, v)
    np.testing.assert_allclose(direct, work, rtol=1e-9)
    total = power[:4].sum(axis=0)
    balance = abs(total.trace(axis1=-2, axis2=-1) / 2 + load - work) / work
    if not (np.all(work > 0) and np.all(load >= 0) and np.all(balance < 1e-7)):
        raise ValueError(f"Check passive power balance {balance}")
    summary = dict(
        space=R.SPACES[index]
        if rule in ("main", "fine", "inner")
        else JOINT[-1 if restricted else index],
        load_order_degree=[10, 32] if rule == "upper" else [8, 24],
        wind_error=(abs(direct - work) / work).tolist(),
        sheet_degree=index if restricted else DEGREE,
        magnetic_degree=index if rule == "degree" else DEGREE,
        residual=error.tolist(),
        work_error=balance.tolist(),
        self_GJ=(energy * 1e-9).tolist(),
        wind_MW=(work * 1e-6).tolist(),
        load_MW=(load * 1e-6).tolist(),
    )
    for name, pair in (
        ("global", total),
        ("caps", power[0] + power[3]),
        ("closed", power[1] + power[2]),
        ("south_closed", power[1]),
        ("north_closed", power[2]),
        ("interior", power[4]),
    ):
        dc, ac = pair[:2] * 1e-6
        summary[name] = dict(
            frozen_MW=float(dc.trace() / 2),
            frozen_at_zero_MW=float(dc[0, 0]),
            range_MW=np.linalg.eigvalsh(dc).tolist(),
            travelling_MW=float(ac.trace() / 2),
            ratio=float(ac.trace() / dc.trace()),
        )
        if both:
            summary[name]["westward_MW"] = float(pair[2].trace() * 0.5e-6)
    if both:
        np.testing.assert_allclose(contrast, work[1] - work[2], rtol=1e-8)
        summary["hall_contrast_MW"] = float(contrast * 1e-6)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refinement", type=Path)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "scale",
            "frozen",
            "wind",
            "westward",
            "compare",
            "directions",
            "dipole",
            "collect",
        ),
    )
    parser.add_argument("rule", nargs="?", choices=LEVELS)
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args()
    out = args.output
    if args.stage == "dipole":
        result = {str(n): dipole_control(n) for n in (24, 48, 80)}
        print(result)
        (out / "dipole.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    elif args.stage == "collect":
        levels = {}
        for rule, indices in LEVELS.items():
            for i in indices:
                name = f"{rule}-{i}"
                levels[name] = json.loads((out / f"{name}.json").read_text())
                row = levels[name]
                if not (
                    row["global"]["travelling_MW"] < row["global"]["range_MW"][0]
                    and row["caps"]["travelling_MW"] < row["caps"]["range_MW"][0]
                    and all(
                        row[key]["travelling_MW"] > row[key]["range_MW"][1]
                        for key in ("closed", "south_closed", "north_closed", "interior")
                    )
                ):
                    raise ValueError(f"Redistribution failed for {name}")
        dipole = json.loads((out / "dipole.json").read_text())
        stiffness = load_conditioning(args.refinement / "main", out / "upper-2")
        result = dict(
            RI_m=RI, RM_m=RM, period_s=PERIOD, levels=levels, dipole=dipole, stiffness=stiffness
        )
        (out / "heating.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    else:
        if args.rule is None or args.index not in LEVELS[args.rule]:
            parser.error("Select a prepared refinement level.")
        folder = args.refinement / args.rule
        lower = folder if args.rule == "inner" else args.coarse
        closure = folder if args.rule == "inner" else args.refinement / "main"
        name = f"{args.rule}-{args.index}"
        restricted = args.rule in ("degree", "sheet")
        if args.rule == "joint":
            folder = out
        if restricted or args.rule in ("polar", "upper"):
            folder = out / name
            folder.mkdir(exist_ok=True)
        if args.stage == "prepare":
            if restricted:
                restrict_degree(closure, lower, folder, args.index, magnetic=args.rule == "degree")
            elif args.rule in ("polar", "upper"):
                load_file = "upper-10-32.npz" if args.rule == "upper" else "upper-8.npz"
                refine_upper(folder, out / "upper-2" / load_file)
            elif args.rule == "joint":
                C.prepare(
                    folder,
                    lower,
                    args.index,
                    8,
                    items=R.ITEMS,
                    spaces=JOINT,
                    upper_boundary=closure,
                    lower_boundary=closure,
                    magnetic=closure,
                )
            else:
                parser.error("Use refinement for the original spaces.")
        elif args.stage == "scale":
            C.equilibrate(folder, args.index, 8)
        elif args.stage in ("compare", "directions"):
            stages = ["frozen", "wind"]
            if args.stage == "directions":
                stages.append("westward")
            states = np.column_stack([np.load(out / f"{name}-{stage}.npy") for stage in stages])
            result = compare(folder, lower, closure, args.index, states, args.rule)
            if args.stage == "directions":
                name += "-directions"
            print(name, result["global"], result["closed"], flush=True)
            (out / f"{name}.json").write_text(json.dumps(result, allow_nan=False, indent=2))
        else:
            omega = {"frozen": 0, "wind": OMEGA, "westward": -OMEGA}[args.stage]
            y = solve(folder, folder if restricted else lower, args.index, omega)
            np.save(out / f"{name}-{args.stage}.npy", y)
