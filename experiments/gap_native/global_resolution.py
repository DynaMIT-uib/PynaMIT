"""Enrich the global field at fixed traced current resolution."""

import json
from time import perf_counter

import numpy as np

from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RI, background, interior_coefficients
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.global_pulse import ROOT
from experiments.gap_native.lower_density import tie_snapshot


def study(chart, snap, orders=(4, 6, 8, 10, 12), periods=(10, 60, 120, 600), **drive):
    """Test power, local currents and the regular interior field."""
    report = {}
    states = {}
    for degree in orders:
        t = perf_counter()
        model = assemble(
            chart, degree=degree, radial=6, cells=32, rows=16, order=6, snapshot=snap, **drive
        )
        space = model["space"]
        k, m = space["low"].shape
        sh = space.get("interior_basis", space["basis"])
        inner = np.asarray(space["inner"])
        indices = [
            (n, i, phase)
            for phase, pairs in enumerate((sh.cosine_index_pairs, sh.sine_index_pairs))
            for n, i in pairs
        ]
        report[degree] = dict(setup=perf_counter() - t, unknowns=k + m, periods={})
        states[degree] = {}
        for T in periods:
            t = perf_counter()
            s = (1 + 2j * np.pi) / T
            state = solve(model, s)
            elapsed = perf_counter() - t
            check = diagnose(model, state, s)
            K = check.pop("sheet")
            sheet = np.concatenate(
                [
                    v * np.sqrt(leg["w"] * leg["foot"]["area"])[:, None] * RI
                    for v, leg in zip(K, model["legs"], strict=True)
                ]
            )
            z = state["z"]
            interior = np.sqrt(inner) * interior_coefficients(space, z)
            states[degree][T] = (sheet, dict(zip(indices, interior, strict=True)))
            report[degree]["periods"][T] = dict(**check, seconds=elapsed)
            print(degree, T, round(elapsed, 3), round(check["joule"] / 1e6, 3), flush=True)
        del model
    for degree, row in report.items():
        for T, values in row["periods"].items():
            K, field = states[degree][T]
            ref, B = states[orders[-1]][T]
            values["sheet_error"] = np.linalg.norm(K - ref) / np.linalg.norm(ref)
            values["interior_error"] = np.linalg.norm(
                [field.get(i, 0.0) - v for i, v in B.items()]
            ) / np.linalg.norm(list(B.values()))
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incident", action="store_true")
    args = parser.parse_args()
    driver = dict(speed=0.0, incoming=cap_signal) if args.incident else {}
    name = "cap-resolution.json" if args.incident else "resolution.json"
    values = study(background(columns=32), tie_snapshot(), **driver)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
