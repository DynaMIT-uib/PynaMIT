"""Compare physical observables at fixed material and driver."""

import argparse
import json
from time import perf_counter

import numpy as np

from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import RE, RI, background, interior_coefficients
from experiments.gap_native.global_induction import assemble, diagnose, exchange, solve
from experiments.gap_native.lower_density import tie_snapshot
from experiments.gap_native.spatial_pulse import FINE, ROOT


def asymmetric_cap(side, q, phi):
    """North 10 kV sin²(a) cos²(a) exp(-3 cos²(a)) sin(2 phi) wave."""
    a = q * np.pi / 2
    u = np.cos(a) ** 2
    f = u * (1 - u)
    dq = -np.pi * np.sin(a) * np.cos(a) * (1 - 2 * u - 3 * f)
    return (
        (side == 1)
        * 1e4
        * np.exp(-3 * u[:, None])
        * np.column_stack((dq * np.sin(2 * phi), 2 * f * np.cos(2 * phi)))
    )


def evaluate(model, T):
    """Measure currents and magnetic energy at s=(1+2πi)/T."""
    s = (1 + 2j * np.pi) / T
    start = perf_counter()
    x = solve(model, s)
    seconds = perf_counter() - start
    values = diagnose(model, x, s)
    K = values.pop("sheet")
    sheet = np.vstack(
        [
            RI * k * np.sqrt(g["w"] * g["foot"]["area"])[:, None]
            for g, k in zip(model["legs"], K, strict=True)
        ]
    )
    space = model["space"]
    field = interior_coefficients(space, x["z"]) * np.sqrt(space["inner"])
    basis = space.get("interior_basis", space["basis"])
    labels = [
        (phase, n, m)
        for phase, pairs in enumerate((basis.cosine_index_pairs, basis.sine_index_pairs))
        for n, m in pairs
    ]
    interior = dict(zip(labels, field, strict=True))
    if model["cut"] is not None:
        spans = exchange(model, x, s)
        values["trace"] = np.max([j["error"] for j in spans], axis=0).tolist()
        values["pairs"] = len(spans[0]["ix"])
    incident = 0.0
    for g in model["legs"][2:]:
        if g["source"] is not None:
            v = -0.5 * g["source"]
            incident += np.vdot(
                v, g["w"][:, None] * np.linalg.solve(g["terminal"], v[..., None])[..., 0]
            )
    values.update(seconds=seconds, incident=incident)
    return values, sheet, interior


def study(chart, snapshot, driver, cases, periods):
    """Use the first angular space as a common finite reference."""
    results = {}
    reference = {}
    for key, settings in cases.items():
        start = perf_counter()
        model = assemble(chart, snapshot=snapshot, **(FINE | settings), **driver)
        data = dict(
            settings=FINE | settings,
            setup=perf_counter() - start,
            unknowns=len(model["H"]),
            periods={},
        )
        for T in periods:
            row, K, B = evaluate(model, T)
            ref, field = reference.setdefault(T, (K, B))
            row["sheet_error"] = np.linalg.norm(K - ref) / np.linalg.norm(ref)
            row["interior_error"] = np.linalg.norm(
                [B.get(i, 0.0) - field.get(i, 0.0) for i in B.keys() | field.keys()]
            ) / np.linalg.norm(list(field.values()))
            data["periods"][T] = row
            print(
                key,
                T,
                "MW {:.5g} K {:.4g} B {:.4g} time {:.2g}".format(
                    row["joule"] / 1e6, row["sheet_error"], row["interior_error"], row["seconds"]
                ),
                flush=True,
            )
        results[key] = data
        del model
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "study",
        choices=("wave", "other", "wind", "cut", "quadrature", "dipole", "latitude", "northern"),
    )
    name = p.parse_args().study
    columns = 32
    driver = dict(incoming=cap_signal, speed=0.0)
    periods = (10, 60, 120, 600)
    cases = {"reference": dict(degree=12, cap_modes=2)}
    if name == "dipole":
        periods = (10, 60)
        columns = 4
        cases = {
            f"n{n}p{p}": dict(degree=n, cap_modes=p, max_order=1, rows=56, vacuum_degree=48)
            for n, p in (
                (80, 0),
                (56, 0),
                (40, 0),
                (24, 0),
                (16, 0),
                (8, 0),
                (4, 0),
                (4, 1),
                (8, 1),
                (16, 1),
                (24, 1),
            )
        }
    elif name == "latitude":
        periods = (10, 60)
        cases = {"reference": dict(degree=14, cap_modes=2)}
        cases.update(
            {
                f"n{n}m{m}": dict(degree=n, max_order=m, cap_modes=2)
                for n, m in (
                    (4, 4),
                    (6, 6),
                    (8, 8),
                    (10, 10),
                    (12, 12),
                    (8, 3),
                    (12, 3),
                    (16, 3),
                    (12, 5),
                    (16, 5),
                    (18, 7),
                )
            }
        )
    elif name == "northern":
        periods = (10, 60)
        driver = dict(incoming=asymmetric_cap, speed=0.0)
        cases = {"reference": dict(degree=10, cap_modes=4, vacuum_degree=48)}
        cases.update(
            {
                f"n{n}p{p}": dict(degree=n, cap_modes=p, vacuum_degree=48)
                for n, p in ((4, 2), (4, 3), (4, 4), (6, 3), (8, 3), (10, 3))
            }
        )
    elif name == "wave":
        cases.update(
            {
                f"n{n}p{p}": dict(degree=n, cap_modes=p)
                for n, p in (
                    (4, 0),
                    (6, 0),
                    (8, 0),
                    (10, 0),
                    (12, 0),
                    (3, 1),
                    (4, 1),
                    (4, 2),
                    (4, 3),
                    (6, 2),
                    (8, 2),
                    (10, 2),
                    (10, 3),
                )
            }
        )
    elif name in ("other", "wind"):
        driver = dict(incoming=asymmetric_cap, speed=0.0) if name == "other" else {}
        periods = (10, 60)
        cases = {"reference": dict(degree=10, cap_modes=3)}
        cases.update(
            {
                f"n{n}p{p}": dict(degree=n, cap_modes=p)
                for n, p in ((4, 0), (4, 1), (4, 2), (4, 3), (6, 2), (8, 2), (10, 0))
            }
        )
    elif name == "cut":
        columns = 24
        cases = {
            str(c): dict(degree=4, cap_modes=2, cut=c * RE if c else None)
            for c in (None, 1.05, 1.1, 1.25, 1.5, 2.0, 2.5, 2.98)
        }
    else:
        columns = 24
        periods = (10, 60)
        variants = {
            "fine": dict(vacuum_degree=56),
            "v16": dict(vacuum_degree=16),
            "v24": dict(vacuum_degree=24),
            "v32": {},
            "v44": dict(vacuum_degree=44),
            "r8": dict(radial=8),
            "o10": dict(order=10),
            "c64": dict(cells=64),
            "dense": dict(radial=8, order=10, cells=48),
        }
        cases = {k: dict(degree=4, cap_modes=2, **x) for k, x in variants.items()}
    chart = background("dipole" if name == "dipole" else "igrf", columns=columns)
    snapshot = None if name == "dipole" else tie_snapshot()
    results = study(chart, snapshot, driver, cases, periods)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / f"{name}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
