"""Compare free cap currents, bounded solutions and band integrals."""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cho_factor, cho_solve, null_space

from experiments.gap_native import apex_shells as A
from experiments.gap_native import order_study as S
from experiments.gap_native import paired_igrf as I
from experiments.gap_native import paired_traces as T
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.geomagnetism.field_lines import apex_surface
from pynamit.simulation.electrodynamics.gap_currents import fac_rule_matrix, gap_current_items


def limits(items, longitude, slope):
    """Resolve the pole and constant terms of alpha in physical z.

    For z = a t + b t² and alpha = P(t)/t, the coefficients
    of 1/z and unity are a P(0) and P'(0) + b P(0)/a. Each
    angular mode has zero polar-factor derivative at t = 0.
    """
    pole = np.zeros((2, len(longitude), len(items)))
    regular = np.zeros_like(pole)
    for i, (side, k, m, phase) in enumerate(items):
        if side not in ("south", "north"):
            continue
        angle = np.cos if phase == "cos" else np.sin
        value = (-1) ** k * np.sqrt(2 * k + 1) * angle(m * longitude)
        leg = int(side == "north")
        pole[leg, :, i] = slope * value
        regular[leg, :, i] = ((1 - slope) / slope - k * (k + 1)) * value
    return pole, regular


def bands(field, items, phi, slope, scale, height, rows=16, *, start=0):
    """Integrate outward A/rad between two apex heights in metres."""
    if not 0 <= start < height:
        raise ValueError("Use increasing nonnegative apex heights.")
    t, w = leggauss(rows)
    first = np.sqrt(start / (scale + start))
    end = np.sqrt(height / (scale + height))
    z = first + (1 + t) * (end - first) / 2
    dh = scale * z * (end - first) * w / (1 - z**2) ** 2
    h = scale * z**2 / (1 - z**2)
    _, flux = apex_surface(field, np.repeat(RM + h, len(phi)), np.tile(np.rad2deg(phi), rows))
    measure = dh[:, None] * flux.reshape(rows, -1)
    nodes = 2 * z / (slope + np.sqrt(slope**2 + 4 * (1 - slope) * z))
    rule = dict(tau=nodes, longitude=np.rad2deg(phi))
    return np.stack(
        [
            sign
            * np.einsum(
                "ij,ijk->jk",
                measure,
                fac_rule_matrix(items, rule, side, None).reshape(rows, len(phi), -1),
            )
            for sign, side in ((1, "south"), (-1, "north"))
        ]
    )


def by_leg(values):
    """Report longitude rms in each hemisphere for both winds."""
    return [T.rms(leg).tolist() for leg in values]


def current_metric(system):
    """Minimize P + 2 |omega| U over the lower circulation.

    P and U denote cycle means in W and J for peak phasors.
    This positive comparison measures the size of trial
    currents. It is not an additional physical dissipation.
    """
    p = system["free"].shape[1]
    Q = system["Q"]
    work = system["ion"] + abs(OMEGA[0]) * (Q.T @ system["H"] @ Q)
    work[:p, :p] += system["load"]
    work = (work + work.T) / 4
    lower = cho_factor(work[p:, p:])
    return work[:p, :p] - work[:p, p:] @ cho_solve(lower, work[p:, :p])


def minimum_work(metric, observations):
    """Return minimum watts for unit rms in each observed quantity.

    For x with work x^T W x and output L x in N samples, the
    largest squared rms per watt is the largest eigenvalue
    of L W^{-1} L^T / N. Scale currents before factoring.
    """
    scale = np.sqrt(metric.diagonal())
    factor = cho_factor(metric / scale / scale[:, None])
    values = {}
    for name, L in observations.items():
        rows = L.reshape(-1, len(scale)) / scale
        gram = rows @ cho_solve(factor, rows.T)
        values[name] = len(rows) / np.linalg.eigvalsh((gram + gram.T) / 2)[-1]
    return values


def compare(base, folder, degrees):
    """Compare nested currents while holding surface spaces fixed."""
    spec = json.loads((folder / "upper.json").read_text())
    wind = json.loads((folder / "winds.json").read_text())
    lower = wind["lower"]
    system = I.circuits(base, folder, lower, wind.get("lower_cap_degree", S.SLOPE))
    free = system["free"]
    items = gap_current_items(spec["aligned"], S.CLOSED, spec["cap"])
    top, (ids, t, _, phi) = I.native_grid(base, items, spec["nodes"])
    a = spec["rim_slope"]
    z, _ = A.cap_map(t, a)
    pole, regular = limits(items, phi, a)
    B = top["field"][:, ids].reshape(3, 2, len(t), len(phi))
    gradient = T.edge(B[0] / z[None, :, None], z)
    magnitude = T.edge(np.linalg.norm(B, axis=0), z)
    line = top["sheet_current"].T.reshape(2, len(phi), -1)
    field, _ = fields(fixed_igrf=True)
    scale = RM + spec["apex_offset_m"]
    volume = {str(h): bands(field, items, phi, a, scale, h, rows=24) for h in (1, 10, 100, 1000)}
    check = bands(field, items, phi, a, scale, 1000, rows=40)
    rows = [i for i, (side, *_) in enumerate(items) if side.startswith("sheet_")]
    del top
    metric = current_metric(system)
    result = {}
    for k in degrees:
        if k > spec["cap"]:
            raise ValueError("Degree exceeds the magnetic archive.")
        omitted = [
            i for i, (side, j, _, _) in enumerate(items) if side in ("north", "south") and j > k
        ]
        active = np.eye(free.shape[1])[:, ~np.any(free[omitted], axis=0)]
        power, solution = I.wind_response(system, active)
        projection = free @ active
        observations = dict(
            line_kA_rad=(line @ projection) / 1e3,
            intercept_nAm2=1e9 * gradient[..., None] * (pole @ projection),
            band_1m_kA_rad=((volume["1"] + line) @ projection) / 1e3,
            band_1km_kA_rad=((volume["1000"] + line) @ projection) / 1e3,
        )
        x = solution["field"]
        # Drop the sheets first. Then remove only the cap pole
        # in each phase. Compare the resulting complex fields.
        regular_space = active[:, ~np.any(free[rows] @ active, axis=0)]
        conditions = pole.reshape(-1, len(items)) @ free @ regular_space
        bounded = regular_space @ null_space(conditions, rcond=1e-12)
        control, other = I.wind_response(system, bounded)
        ref = other["field"]
        j = 1e6 * magnitude[..., None] * (regular @ x)
        j_ref = 1e6 * magnitude[..., None] * (regular @ ref)
        data = dict(
            power=power,
            minimum_W=minimum_work(active.T @ metric @ active, observations),
            bounded_closed_MW=control["closed_MW"],
            line_A_rad=by_leg(line @ x),
            intercept_nAm2=by_leg(1e9 * gradient[..., None] * (pole @ x)),
            regular_uAm2=by_leg(j),
            bounded_uAm2=by_leg(j_ref),
            difference_uAm2=by_leg(j - j_ref),
            volume_A_rad={h: by_leg(v @ x) for h, v in volume.items()},
            total_A_rad={h: by_leg((v + line) @ x) for h, v in volume.items()},
            bounded_A_rad={h: by_leg(v @ ref) for h, v in volume.items()},
            difference_A_rad={h: by_leg((v + line) @ x - v @ ref) for h, v in volume.items()},
            integral_check_A_rad=by_leg((check - volume["1000"]) @ x),
        )
        result[str(k)] = data
        print(
            k,
            *[
                np.round(data[name][0], 5)
                for name in (
                    "line_A_rad",
                    "intercept_nAm2",
                    "regular_uAm2",
                    "bounded_uAm2",
                    "difference_uAm2",
                )
            ],
        )
    (folder / "current.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def plot(result, output):
    """Compare line and band currents under refinement."""
    import matplotlib.pyplot as plt

    from experiments.gap_native.common_report import save_figure

    cases = result["runs"]["split/m6"]["current"]
    degrees = np.array(sorted(map(int, cases)))
    data = [cases[str(k)] for k in degrees]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.3, 4.05), layout="constrained")
    ink, blue, red = "#273847", "#286495", "#bc552f"
    for ax in (a, b):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9dabb5")
        ax.grid(axis="y", color="#e5eaef")
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, labelsize=9)
    a.set_title("A   Sheet current at fixed width", loc="left", weight="bold", color=ink)
    b.set_title("B   Integrated current near grazing", loc="left", weight="bold", color=ink)
    a.set(xlabel="Cap degree", ylabel="Line current (kA/rad)", xticks=degrees)
    b.set(
        xlabel="Band width in apex height (m)",
        ylabel="Difference between solutions (%)",
        xscale="log",
        yscale="log",
    )
    heights = [1, 10, 100, 1000]
    b.set_xticks(heights, list(map(str, heights)))
    for i, color, fmt, label in ((0, blue, "o-", "Eastward"), (1, red, "s-", "Westward")):
        line = np.array([d["line_A_rad"][0][i] for d in data])
        a.plot(degrees, line / 1e3, fmt, color=color, lw=2, ms=6, label=label)
        last = data[-1]
        relative = [
            100 * last["difference_A_rad"][str(h)][0][i] / last["total_A_rad"][str(h)][0][i]
            for h in heights
        ]
        b.plot(heights, relative, fmt, color=color, lw=2, ms=6, label=label)
    a.legend(frameon=False, fontsize=9)
    save_figure(fig, output)


def archive(root, names):
    """Write the physical observables and independent controls."""
    result = dict(winds=["eastward", "westward"], legs=["south", "north"], runs={})
    for name in names:
        folder = root / name
        result["runs"][name] = {
            k: json.loads((folder / f"{k}.json").read_text())
            for k in ("upper", "winds", "fields", "current")
        }
        comparison = folder.parent / "comparison.json"
        if comparison.exists():
            result["runs"][name]["magnetic_check"] = json.loads(comparison.read_text())
        for key in ("fit", "voltage"):
            path = folder / f"{key}.json"
            if path.exists():
                result["runs"][name][key] = json.loads(path.read_text())
        with np.load(folder / "upper.npz") as data:
            if "iteration_residual" in data:
                result["runs"][name]["iteration_residual"] = float(data["iteration_residual"])
        result["runs"][name]["lower_chart"] = np.load(folder.parent / "chart.npy").tolist()
    (root / "graded_igrf.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    root, name, *levels = sys.argv[1:]
    if name == "archive":
        archive(Path(root), levels)
    elif name == "figure":
        plot(json.loads(Path(root).read_text()), Path(levels[0]))
    else:
        compare(Path(root), Path(root) / name, list(map(int, levels)))
