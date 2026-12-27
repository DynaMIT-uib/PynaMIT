"""Move the IGRF exchange sphere at fixed physical inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular

from experiments.gap_native.lower_coupling import (
    RE,
    load_matrix,
    paths,
    plasma,
    sheet_port,
    solve,
    wind_system,
)
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.lower_lines import lower_fractions

ROOT = Path(__file__).resolve().parents[2] / "output/gap-lower-inertia-2026-12-27"
PERIODS = (10, 30, 60, 120, 600)
CASES = dict(
    base={},
    fine=dict(n=4, order=3, degree=12, cap=4, closed=5, columns=48),
    higher=dict(n=5, order=4, degree=14, cap=5, closed=6, columns=48),
    thin=dict(height=1.0),
    wide=dict(height=1000.0),
    small_fold=dict(tie=0.5),
    quarter_fold=dict(tie=0.25),
    eighth_fold=dict(tie=0.125),
    fine_eighth=dict(n=4, order=3, degree=12, cap=4, closed=5, columns=48, tie=0.125),
    large_fold=dict(tie=2.0),
    voltage=dict(degree=14),
    longitude=dict(columns=48),
)


def observables(result, system, port):
    """Whiten weak terminal current, form sheet and magnetic state."""
    area = system["currents"]["area"]
    i = solve_triangular(port["root"], result["current"], lower=True)
    n = system["load"]["band_count"]
    return dict(
        closed=i[:n],
        caps=i[n:],
        sheet=result["sheet"] * np.sqrt(area),
        magnetic=np.linalg.cholesky(system["H"]).T @ result["y"],
        voltage=port["root"].T @ result["voltage"],
    )


def difference(test, ref):
    """Relative norms after complex vector subtraction."""
    return {
        key: np.linalg.norm(v - ref[key]) / np.linalg.norm(ref[key]) for key, v in test.items()
    }


def sweep(system, ray, legs, port, med, *, full=False):
    """Compare physical recutting with removing lower plasma mass."""
    cuts = [1.5] if not full else [1.05, 1.1, 1.25, 1.5, 2.0, 2.5, 2.98]
    out = {}
    scales = []
    for T in PERIODS:
        s = (1 + 2j * np.pi) / T
        t = perf_counter()
        Y, _ = load_matrix(system, ray, legs, med, s)
        amp = solve(system, port, Y, s)
        elapsed = perf_counter() - t
        ref = observables(amp, system, port)
        scales.append(ref)
        info = dict(
            MW=amp["joule"] / 1e6,
            seconds=elapsed,
            magnitudes={k: np.linalg.norm(v) for k, v in ref.items()},
            checks=[amp["error"], amp["defect"]],
            cuts={},
        )
        for radius in cuts:
            entry = {}
            for omit in [False, True]:
                y, _ = load_matrix(system, ray, legs, med, s, radius * RE, vacuum_below=omit)
                x = solve(system, port, y, s)
                err = difference(observables(x, system, port), ref)
                err["joule"] = x["joule"] / amp["joule"] - 1
                err["load"] = np.linalg.norm(y - Y) / np.linalg.norm(Y)
                entry["vacuum" if omit else "split"] = err
                info["checks"] = np.maximum(info["checks"], [x["error"], x["defect"]]).tolist()
            info["cuts"][radius] = entry
        out[T] = info
    return out, scales


def study(case):
    """Check one geometry with prescribed plasma profiles."""
    t = perf_counter()
    system = wind_system(**CASES[case])
    port = sheet_port(system)
    result = dict(assembly_s=perf_counter() - t, circuits=len(system["H"]), settings=CASES[case])
    controls = dict(dong=dict(snapshot=tie_snapshot()))
    if case == "base":
        controls.update(
            day={},
            night=dict(case="night"),
            late=dict(snapshot=tie_snapshot(index=359)),
            short_top=dict(snapshot=controls["dong"]["snapshot"], scale_m=70e3),
            long_top=dict(snapshot=controls["dong"]["snapshot"], scale_m=280e3),
            light=dict(snapshot=tie_snapshot(residual_amu=16)),
            cold=dict(snapshot=controls["dong"]["snapshot"], pressure_pa=0),
            slow_cap=dict(snapshot=controls["dong"]["snapshot"], terminal_speed=5e5),
            fast_cap=dict(snapshot=controls["dong"]["snapshot"], terminal_speed=2e6),
        )
    ray, legs = paths(system, 64)
    result["geometry"] = dict(
        rays=len(ray["tau"]),
        modes=len(system["interface"]["K"]),
        tilt=ray["diagnostics"]["max_tilt"],
        gram_error=max(leg["gram_error"] for leg in legs),
        flux_error=max(leg["drift"] for leg in legs),
        min_apex=(system["crossing_chart"]["tie"] * system["attrs"]["RI_m"] / RE).min(),
        max_apex=(system["crossing_chart"]["tie"] * system["attrs"]["RI_m"] / RE).max(),
    )
    for name, kw in controls.items():
        med = plasma(ray, legs, **kw)
        table, vec = sweep(
            system, ray, legs, port, med, full=name == "dong" and case in ("base", "fine")
        )
        result[name] = dict(
            periods=table,
            lower_flight_s=[
                np.percentile(
                    (w["dt"] * lower_fractions(w, 1.5 * RE)).sum(axis=1), [5, 50, 95]
                ).tolist()
                for w in med[0]
            ],
        )
        if name == "dong":
            ref = vec
        else:
            result[name]["change_vs_dong"] = [
                difference(x, y) for x, y in zip(vec, ref, strict=True)
            ]
        print(
            case,
            name,
            [
                (round(x["MW"], 3), round(x["cuts"][1.5]["vacuum"]["sheet"], 3))
                for x in table.values()
            ],
            flush=True,
        )
    if case == "base":
        for cells in [12, 24, 48, 96, 128]:
            ray, legs = paths(system, cells)
            med = plasma(ray, legs, **controls["dong"])
            table, vec = sweep(system, ray, legs, port, med)
            result[f"cells{cells}"] = dict(
                change_vs_64=[difference(x, y) for x, y in zip(vec, ref, strict=True)],
                periods=table,
            )
            print(
                case,
                cells,
                [round(v["sheet"], 5) for v in result[f"cells{cells}"]["change_vs_64"]],
                flush=True,
            )
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / f"wind-{case}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    for case in parser.parse_args().cases or CASES:
        study(case)
