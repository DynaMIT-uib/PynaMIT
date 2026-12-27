"""Compare complex wind currents before taking longitude norms."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M

from experiments.gap_native import lower_igrf, order_study, parallel_drop
from experiments.gap_native.igrf_pairing import RI
from experiments.gap_native.rim_identity import longitude_modes, longitude_rms
from experiments.gap_native.switch_report import RESULTS, read


def changes(first, second):
    """Report maximum relative rms change over legs and winds."""
    difference = {}
    for key in ("free", "constrained", "line", "bands"):
        currents = []
        for run in (first, second):
            pair = np.array([case[key]["complex"] for case in run["cases"]])
            currents.append(pair[..., 0] + 1j * pair[..., 1])
        x, y = currents
        relative = longitude_rms(y - x) / longitude_rms(y)
        difference[key] = relative.max(axis=(0, -1)).tolist()
    return difference


def regional(output, common, base, names, *, order=20):
    """Reconstruct both sheets and the magnetic field at the ground."""
    states = []
    for name in names:
        with np.load(output / f"cases-{name}.npz") as data:
            states.append(np.vstack((data["free"], data["magnetic"]))[:, 1:3])
    x = np.hstack(states)
    nf = len(parallel_drop.ITEMS)
    _, net, _, inner, _, _ = lower_igrf.closed_magnetic_terms(
        common, 16, np.arange(nf), common / "load-12-48.npz"
    )
    y = np.vstack((order_study.balanced(net) @ x[: nf - 1], x[nf - 1 :]))
    ell = SHBasis(16, 16).n
    ground = (ell * (ell + 1) / RI * (EARTH_RADIUS_M / RI) ** (ell - 1))[:, None] * (inner.T @ y)
    rms = 1e9 * np.sqrt(0.5 * np.sum(abs(ground) ** 2 / ell[:, None], axis=0))
    # The ideal gap has no field-aligned voltage drop.
    power = [
        dict(run=name, access_MW=[0, 0], ground_nT=g.tolist())
        for name, g in zip(names, rms.reshape(-1, 2), strict=True)
    ]
    path = output / "wind_power"
    np.save(path, x)
    path.with_suffix(".json").write_text(json.dumps(power, allow_nan=False) + "\n")
    del inner, ground, x, states, y
    parallel_drop.heat(path, common, base / "lower", order=order)


def projected_errors(direct, predicted, br, longitude, order):
    """Split the voltage discrepancy using physical radial density.

    At a simple fold the radial trace is b1 times a trigonometric
    polynomial, where b1 varies with longitude. Project in the
    physical density norm on each leg, retaining complex phase.
    """
    modes = longitude_modes(longitude, order)
    Q, _ = np.linalg.qr(br[..., None] * modes.T)
    best = Q @ (Q.transpose(0, 2, 1) @ predicted)

    def rms(values):
        return 1e9 * np.sqrt(np.mean(abs(values) ** 2, axis=(0, 1)))

    outside, inside = rms(predicted - best), rms(direct - best)
    np.testing.assert_allclose(
        np.hypot(inside, outside), rms(direct - predicted), rtol=1e-10, atol=1e-13
    )
    return inside, outside


def harmonic_errors(paths, common):
    """Test the represented and omitted parts of each trace equation."""
    with np.load(common / "trace.npz") as trace:
        br = trace["br"]
        longitude = trace["longitude"]
    result = {}
    for path in paths:
        with np.load(path) as data:
            inside, outside = projected_errors(data["direct"], data["voltage"], br, longitude, 6)
        result[path.stem] = dict(in_span_nA_m2=inside.tolist(), outside_nA_m2=outside.tolist())
    return result


def surface_report(root, common):
    """Compare currents from independent surface solves."""
    static = {}
    for folder in ("", "s12", "q144", "polar112", "polar144"):
        paths = sorted((root / folder).glob("steady-*.json"))
        if not paths:
            raise ValueError("Missing steady control.")
        for path in paths:
            static[str(path.relative_to(root).with_suffix(""))] = read(path)
    with np.load(root / "steady-36-32-36-12-48.npz") as data:
        independent = data["direct"]
    checks = []
    for j, p in enumerate(static["steady-36-32-36-12-48"]["cap"]):
        with np.load(root / f"cases-72-2-{p}.npz") as data:
            direct = data["direct"][..., 0]
            checks.append(1e9 * np.sqrt(np.mean(abs(direct - independent[..., j]) ** 2)))
    runs = {}
    controls = {}
    for tag, levels in (
        ("ordinary112", [28]),
        ("polar112", [12, 16, 20, 24, 26, 28]),
        ("polar144", [20, 28]),
    ):
        folder = root / tag / "o16"
        paths = [folder / f"cases-72-2-{p}.npz" for p in levels]
        runs[tag] = dict(
            levels=levels,
            unrestricted=[read(path.with_suffix(".json")) for path in paths],
            power=read(folder / "wind_power.json"),
            modal=harmonic_errors(paths, common),
        )
        controls[tag] = [read(folder / f"wind-72-2-{p}.json") for p in (26, 28)]
        runs[tag]["change_26_28"] = changes(*controls[tag])
        runs[tag]["control_28"] = [
            dict(
                voltage_residual=c["work_residual"],
                bounded_residual=c["bounded_residual"],
                voltage_nA_m2=c["constrained"]["direct_nA_m2"],
                bounded_prediction_nA_m2=c["bounded_predicted_nA_m2"],
                band_change=c["bands"]["change"],
            )
            for c in controls[tag][1]["cases"]
        ]
    return dict(
        control="First group uses no magnetic variables. Dynamic groups use magnetic degree and lower order 16.",
        rms_steady_difference_nA_m2=checks,
        steady=static,
        groups=runs,
        change_112_144=changes(controls["polar112"][1], controls["polar144"][1]),
    )


def report(output, names, common):
    """Retain relative errors and both winds."""
    levels = (12, 16, 20, 24, 26, 28)
    cases = {name: read(output / f"cases-{name}.json") for name in names}
    pairs = []
    for sampling in (1, 2):
        for a, b in ((48, 60), (60, 72)):
            pairs.append((f"{a}-{sampling}-28", f"{b}-{sampling}-28"))
    pairs.extend((f"72-{i}-28", f"72-{i + 1}-28") for i in (1, 2))
    pairs.append(("48-2-28", "48-fresh-28"))
    pairs.extend((f"72-2-{a}", f"72-2-{b}") for a, b in zip(levels[:-1], levels[1:], strict=True))
    runs = {name: read(output / f"wind-{name}.json") for name in names + ["48-1-28", "60-1-28"]}
    relative = [dict(previous=a, next=b, **changes(runs[a], runs[b])) for a, b in pairs]
    residuals = {}
    for name, wind in runs.items():
        residuals[name] = [
            {
                key: c[key]
                for key in (
                    "work_residual",
                    "bounded_residual",
                    "change",
                    "bounded_predicted_nA_m2",
                    "restriction",
                    "balance",
                )
            }
            for c in wind["cases"]
        ]
    rows = dict(
        field="IGRF 2020, upper radius 1.5 Earth radii",
        axes="shells-samples per longitude step-cap degree. Fresh denotes independent two-sample assembly.",
        winds=["east", "west"],
        period_s=180,
        wind_m_s=100,
        legs=["south", "north"],
        band_heights_m=[0.01, 1, 100, 1000],
        forced_difference="Fractions relative to finer rms, max over winds and legs. Only free uses unrestricted currents.",
        split_units="edge nA/m2, line and first kilometre band A/rad. Rms over both legs.",
        split_columns=["unrestricted signal", "change", "toroidal", "poloidal", "identity error"],
        split=[read(output / f"response-{n}-{p}.json") for n, p in ((60, 28), (72, 28), (72, 16))],
        times=["steady", "east", "west", "1s", "30s", "3000s"],
        surfaces=surface_report(output, common),
        production_local=read(output / "local6.json"),
        verification=read(output / "check-48.json"),
        relative=relative,
        wind_restriction=residuals,
        unrestricted=cases,
        modal=harmonic_errors((output / f"cases-{name}.npz" for name in names), common),
        power=read(output / "wind_power.json"),
    )
    return rows


def figure(data, output, preview):
    """Separate the steady quadrature effect from the dynamic error."""
    import matplotlib.pyplot as plt

    surface = data["surfaces"]
    group = surface["groups"]["polar112"]
    p = group["levels"]
    palette = ["#116a68", "#bb481f", "#46498e"]
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "polar"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", which="major", color="#dde3e6")
        ax.set_axisbelow(True)
        ax.set_xticks(p)
        ax.set_xlabel("Cap current degree")
        ax.set_yscale("log")
    for prefix, color, label, marker in (
        ("s12", palette[1], "112 rows", "o"),
        ("q144", palette[2], "144 rows", "s"),
        ("polar112", palette[0], "112 rows, polar weight", "D"),
        ("polar144", "#22313e", "144 rows, polar weight", "+"),
    ):
        entry = surface["steady"][f"{prefix}/steady-36-32-36-12-48"]
        left.plot(
            p,
            entry["current_error_nA_m2"],
            color=color,
            marker=marker,
            label=label,
            ls="none" if marker == "+" else "-",
            ms=9 if marker == "+" else 5,
            markerfacecolor="white" if marker == "D" else color,
        )
    left.set_ylabel("Radial current discrepancy (nA/m²)")
    left.set_title("A   Steady wind", loc="left", weight="bold")
    left.set_ylim(0.002, 0.06)
    ticks = [0.002, 0.005, 0.01, 0.02, 0.05]
    left.set_yticks(ticks, [str(v) for v in ticks])
    left.legend(frameon=False, fontsize=9, loc="upper left")
    for j, label in enumerate(("Steady", "Eastward", "Westward")):
        values = [group["modal"][f"cases-72-2-{k}"]["in_span_nA_m2"][j] for k in p]
        right.plot(p, values, color=palette[j], marker=["D", "o", "s"][j], label=label, ms=5)
    right.set_ylim(2e-4, 0.075)
    ticks = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    right.set_yticks(ticks, [str(v) for v in ticks])
    right.set_title("B   Resolved longitude modes", loc="left", weight="bold")
    right.set_ylabel("Radial current discrepancy (nA/m²)")
    right.legend(frameon=False, loc="lower left", fontsize=9)
    fig.savefig(output, metadata={"Date": None})
    output.write_text("".join(line.rstrip() + "\n" for line in output.read_text().splitlines()))
    fig.savefig(preview)
    plt.close(fig)


if __name__ == "__main__":
    mode, root, source, old = sys.argv[1:]
    dest = Path(root)
    names = ["72-2-" + str(p) for p in (12, 16, 20, 24, 26, 28)]
    names += ["72-1-28", "48-2-28", "60-2-28", "72-3-28", "48-fresh-28"]
    if mode == "power":
        regional(dest, Path(source), Path(old), names)
    elif mode == "polar_power":
        levels = {"ordinary112": [28], "polar112": [12, 16, 20, 24, 26, 28], "polar144": [20, 28]}
        ids = [f"72-2-{p}" for p in levels[dest.parent.name]]
        regional(dest, Path(source), Path(old), ids, order=16)
    elif mode == "archive":
        data = report(dest, names, Path(source))
        figure(
            data, Path("docs/source/figures/inductive_gap_polar_current.svg"), dest / "polar.png"
        )
        (RESULTS / "radial_response_2026-12-16.json").write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n"
        )
    else:
        raise ValueError(mode)
