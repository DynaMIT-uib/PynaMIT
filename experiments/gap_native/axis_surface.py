"""Independent axisymmetric control for the weak-field angular tail.

Run from the project root with src, Kompe and the root on PYTHONPATH.
Only the scalar magnetic trial space changes. The quadrature, source,
sheet stream and line equations stay fixed within each comparison.
"""

import json
from pathlib import Path

import numpy as np

from experiments.gap_native.angular_maps import map_values, probes
from experiments.gap_native.angular_study import grid_options
from experiments.gap_native.global_fields import RI, background
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover
from experiments.gap_native.matched_study import delays
from experiments.gap_native.surface_modes import radial_green
from experiments.gap_native.weak_static import axis_wave
from experiments.gap_native.weak_study import FINE, closed_moments, degree_mask


def trial(model, degree, kind):
    """Embed retained potentials and currents in the parent solve."""
    space = model["space"]
    keep = degree_mask(space, degree, len(model["f"]))
    T = np.eye(len(keep))[:, keep]
    if kind == "raw":
        return T

    high = np.flatnonzero(~keep)
    H = model["H"]
    G = H[np.ix_(high, high)]
    if kind == "sheet":
        # Lift each χ basis function to the minimum-energy response
        # in omitted degrees. No extra solved coefficients.
        width = len(model["f"])
        T[high, -width:] = -np.linalg.solve(G, H[high, -width:])
        return T

    # Keep the independent radial responses of the physical shell.
    # This time evaluate their projection against the parent solve,
    # separate from the direct assembly with surface_modes.
    n = np.asarray(space["basis"].n)
    omitted = n[n > degree]
    columns = radial_green(omitted, space["arc_top"] / RI, space["radial"], kind)
    lift = np.zeros((len(keep), kind * len(omitted)))
    rows = high.reshape(-1, len(omitted)).T
    cols = np.arange(lift.shape[1]).reshape(len(omitted), kind)
    lift[rows[:, :, None], cols[:, None, :]] = columns
    return np.column_stack((T, lift))


def projected(system, T):
    """Apply the same congruence to the trial and test spaces."""
    A, rhs, rays, apex, top = system
    G = T.T @ A @ T
    scale = np.sqrt(abs(G.diagonal()))
    z = T @ (np.linalg.solve(G / np.outer(scale, scale), (T.T @ rhs) / scale) / scale)
    c = np.r_[-z, 1.0]
    return dict(
        z=z, current=[X @ c for X in rays], apex=apex @ c, return_voltage=[V @ c for V in top]
    )


def calculate(n, rows, cells, order, vacuum):
    """Separate the spatial and temporal response in a fixed dipole."""
    options = dict(
        grid_options("budget"),
        degree=n,
        radial=6,
        max_order=0,
        flux_modes=(2, 0),
        rows=rows,
        cells=cells,
        order=order,
        vacuum_degree=vacuum,
        sheet_panels=FINE,
    )
    model = assemble(
        background("dipole", 4), **options, speed=0, incoming=axis_wave, sample_apex=probes()
    )
    bases = {
        f"{kind}{degree}": trial(model, degree, kind)
        for degree in (10, 16)
        for kind in ("raw", "sheet")
    }
    for degree in (10, 16):
        for count in (2, 3, 4):
            bases[f"green{degree}x{count}"] = trial(model, degree, count)
    values = {k: [] for k in ["full", *bases]}
    max_work = 0.0
    for period in (60, 10, 5):
        s = (1 + 2j * np.pi) / period
        system = condense(model, s, return_time=delays(model))
        for name, items in values.items():
            state = recover(*system) if name == "full" else projected(system, bases[name])
            diagnostic = diagnose(model, state, s)
            max_work = max(max_work, diagnostic["error"])
            fac = map_values(model, state, s, longitude_bins=4, sample_rim=False)
            weak = closed_moments(model, state, s, diagnostic["sheet"])["weak"]
            items.append(np.r_[fac["fac"][8:29, 0], weak[:, 0]])
        del system
    unknowns = dict(full=len(model["H"]), **{k: T.shape[1] for k, T in bases.items()})
    del model
    if n == 60:
        # Direct assembly and independent projection should agree.
        options.update(degree=16, surface_modes=(n, 3))
        check = assemble(
            background("dipole", 4), **options, speed=0, incoming=axis_wave, sample_apex=probes()
        )
        direct = []
        for period in (60, 10, 5):
            s = (1 + 2j * np.pi) / period
            state = recover(*condense(check, s, return_time=delays(check)))
            fac = map_values(check, state, s, longitude_bins=4, sample_rim=False)
            d = diagnose(check, state, s)
            w = closed_moments(check, state, s, d["sheet"])["weak"]
            direct.append(np.r_[fac["fac"][8:29, 0], w[:, 0]])
        direct_error = errors(np.stack(direct), np.stack(values["green16x3"]))
    else:
        direct_error = None
    return dict(
        values={k: np.stack(v) for k, v in values.items()},
        unknowns=unknowns,
        work=max_work,
        direct_error=direct_error,
    )


def errors(x, y):
    """Relative changes in closed cell FAC and in broad moments."""
    edges = np.linspace(-np.pi / 2, np.pi / 2, 38)[8:30]
    weight = np.diff(np.sign(edges) * (np.sqrt(1 + 3 * np.sin(edges) ** 2) - 1))

    def rel(a, b, w):
        return np.sqrt(
            np.sum(w * abs(a - b) ** 2, axis=1) / np.sum(w * abs(b) ** 2, axis=1)
        ).tolist()

    return dict(cells=rel(x[:, :21], y[:, :21], weight), moments=rel(x[:, 21:], y[:, 21:], 1))


if __name__ == "__main__":
    controls = {}
    result = {}
    for config in [(48, 87, 80, 12, 64), (60, 111, 112, 16, 68)]:
        d = calculate(*config)
        values = d.pop("values")
        result[config[0]] = dict(
            **d, comparison={key: errors(x, values["full"]) for key, x in values.items()}
        )
        controls[config[0]] = values
    result["refinement"] = {k: errors(v, controls[60][k]) for k, v in controls[48].items()}
    root = Path(__file__).resolve().parents[2] / "output/gap-convergence-2026-12-27"
    root.mkdir(exist_ok=True, parents=True)
    (root / "axis_surface.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
