"""Separate cap and closed-field resolution in the degree-80 IGRF run.

Use one set of 104 radial shells and one degree-24 upper load.
The closed profiles are polynomials in apex height, which varies
nonlinearly with crossing latitude. Raise the number of Gauss rows
before extending the closed space. Compare two angular quadratures
using exactly the same functions.
"""

import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np

from experiments.gap_native import current_convergence as C
from experiments.gap_native.production import DEGREE, PERIODS, _save
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

ITEMS = gap_current_items(8, 24, 18)
SPACES = [(8, p, 10) for p in (12, 15, 18)] + [(8, 12, c) for c in (12, 16, 20, 24)]
ROWS = {"main": (28, 48), "fine": (56, 64)}


def equivalent_load(folder):
    """Redo all equivalent-sheet work on the refined closed band."""
    import time

    from kompe import SHBasis, SphericalGrid

    from experiments.gap_native import boundary_convergence as B
    from experiments.gap_native import production_boundary as P

    start = time.perf_counter()
    parts = B.geometry(folder)[:4]
    grid = SphericalGrid(
        theta=np.concatenate([p["grid"].theta for p in parts]),
        phi=np.concatenate([p["grid"].phi for p in parts]),
    )
    field = np.hstack([p["field"].reshape(3, -1) for p in parts])
    area = C.RI**2 * np.concatenate([p["solid_angle"].ravel() for p in parts])
    del parts
    # Only the equivalent sheets here. The FAC work and both Hall
    # cross terms are assembled separately from the new closures.
    Q = np.empty((0, 0))
    currents = dict(field=field, grid=grid, area=area, current=np.empty((2, 0, len(area))))
    system = dict(
        currents=currents, order=1, Q=Q, latitude=90.0 - grid.theta, longitude=np.deg2rad(grid.phi)
    )
    wind, _ = C.O.neutral_wind(system, 100.0)
    _save(
        folder,
        "nodes",
        0,
        start,
        field=field,
        area=area,
        theta=grid.theta,
        phi=grid.phi,
        wind=wind,
    )
    basis = SHBasis(DEGREE, DEGREE)
    D, source = P.ionospheric_blocks(currents, Q, basis, wind, batch=32)
    np.save(folder / "load-transpose.npy", D.T)
    _save(folder, "wind", 0, start, source=source)


def compare(root, old, indices, rule):
    """Compare fields on identical ionospheric and ground grids."""
    from experiments.gap_native import observables_convergence as U

    main = root / "main"
    inner = rule == "inner"
    levels = [(8, i) for i in indices]
    assemblies = [main] * len(indices)
    if rule != "main":
        levels *= 2
        assemblies.extend([root / rule] * len(indices))
        pairs = [(i, i + len(indices)) for i in range(len(indices))]
    else:
        pairs = [(j, j + 1) for j in range(len(indices) - 1)]
    result = U.observe(
        root / "inner" if inner else main,
        old,
        levels,
        pairs,
        items=ITEMS,
        spaces=SPACES,
        assemblies=assemblies,
        magnetic=main if inner else None,
        lower_rules=assemblies if inner else None,
        trace=True,
    )
    result["assembly"] = [a.name for a in assemblies]
    # Preserve the sign of the change in cycle mean dissipation.
    # This is different from the RMS change of the heating map.
    power = np.array(result["global_joule_W"])
    power = np.column_stack((power, power[:, :1] - power[:, 1:]))
    left, right = np.transpose(pairs)
    change = power[right] - power[left]
    result["joule_change_W"] = change.tolist()
    result["joule_relative_change"] = (abs(change) / abs(power[right])).tolist()
    return result


def closed_balance(D, H, rhs, current, omega):
    """Solve the closed rows directly with the other currents fixed.

    Use the original coordinates, scaled by dissipative work.
    M1 sets omega to zero in just these equations. Report the
    condition and change of the unscaled alpha coefficients.
    """
    scale = np.sqrt(np.diag(D))
    errors, conditions = [], []
    for w, b, expected in zip(omega, rhs.T, current.T, strict=True):
        matrix = (D + 1j * w * H) / scale[:, None] / scale
        trial = np.linalg.solve(matrix, b / scale) / scale
        errors.append(np.linalg.norm(trial - expected) / np.linalg.norm(expected))
        conditions.append(np.linalg.cond(matrix))
    return dict(condition=conditions, relative_change=errors)


def power_balance(folder, index):
    """Isolate the nonreciprocal work in the mapped equations.

    Under exp(i omega t), the sheet sees the changing flux of the
    FACs in both models. In M1, the FAC rows omit the reciprocal
    voltage, leaving a real power term of indefinite sign. Split
    that term into closed and upper-connected contributions.
    """
    omega = 2 * np.pi / np.array(PERIODS * 2)
    m, _, c = SPACES[index]
    n_closed = (2 * m + 1) * c
    with np.load(folder / f"model-8-{index}.npz") as d:
        Q, mutual = d["Q"], d["mutual"]
        wind, flux = d["wind"], d["flux"]
        D, H = d["ff"][:n_closed].copy(), d["fac"][:n_closed].copy()
        coupling = d["fe"][:n_closed].copy()
        low, high = float(d["low"]), float(d["high"])
    n = Q.shape[1]
    closed = [i for i, item in enumerate(ITEMS) if item[0] == "closed"]
    if np.any(Q[closed, n_closed:]) or np.count_nonzero(Q[closed]) != n_closed:
        raise ValueError("The closed circuits must have their own coordinates.")
    result = dict(space=SPACES[index], scaled_condition=high / low)
    for name in ("response", "mapped"):
        with np.load(folder / f"{name}-8-{index}.npz") as d:
            fac, sheet = Q.T @ d["fac"], d["sheet"]
            total = d["joule_W"] + d["upper_W"]
        current = np.vstack((fac, sheet))
        work = 0.5 * (current.conj().T @ wind).real
        first = n if name == "mapped" else 0
        external = -0.5j * omega * (current[first:].conj().T @ flux[first:])
        work[len(PERIODS) :] = external[len(PERIODS) :].real
        # -Re(i omega v^* H_ef u) / 2, grouped by FAC contribution.
        # Keep the 6560-column operators real throughout.
        v_re, v_im = sheet.real.copy(), sheet.imag.copy()
        linked = mutual @ v_re + 1j * (mutual @ v_im)
        transfer = (-0.5j * omega * fac * linked.conj()).real
        closed_W = transfer[:n_closed].sum(axis=0)
        cap_W = transfer[n_closed:].sum(axis=0)
        input_W = work + closed_W + cap_W if name == "mapped" else work
        relative = abs(input_W - total) / total
        if not np.isfinite(relative).all() or relative.max() > 1e-6:
            raise ValueError("Unbalanced harmonic work.")
        # Solve (D_cc + i omega H_cc) u_c from the imposed work
        # and the cap, rim and equivalent currents alone.
        w = np.zeros_like(omega) if name == "mapped" else omega
        rhs = np.where(
            np.arange(len(w)) < len(PERIODS),
            wind[:n_closed, None],
            -1j * w * flux[:n_closed, None],
        )
        u = fac[n_closed:]
        rhs -= D[:, n_closed:] @ u + coupling @ v_re + 1j * (coupling @ v_im)
        if name != "mapped":
            rhs -= 1j * w * (H[:, n_closed:] @ u + linked[:n_closed])
        check = closed_balance(D[:, :n_closed], H[:, :n_closed], rhs, fac[:n_closed], w)
        result[name] = dict(
            closed_solve=check,
            drive_W=work.tolist(),
            sheet_from_closed_W=closed_W.tolist(),
            sheet_from_caps_and_rim_W=cap_W.tolist(),
            loss_W=total.tolist(),
            relative_error=relative.tolist(),
        )
    return result


def report(root):
    """Collect the matched refinement comparisons and work checks."""
    data = dict(
        date=date.today().isoformat(),
        native=sys.platform == "darwin",
        field="IGRF 2020, R_I = R_E + 110 km, R_M = 1.5 R_E",
        magnetic_degree=80,
        shells=104,
        longitudes_poloidal_toroidal=[C.COLUMNS, C.AZIMUTH],
        magnetic_cap_closed_rows=ROWS,
        lower_cap_closed_rows=dict(main=[64, 48], inner=[64, 72]),
        upper="degree 24, order 8, 1000 km/s",
        conductance_P_H_S=[5, 8],
        cases="100 m/s divergent wind then 10 nT external, each at 30, 120, 600 s",
        spaces="order, cap degree, closed count, load order",
        pairs="zero based, first to second, divided by magnitude of second",
        fields="sqrt(2) times complex area RMS, cycle means for heat and energy",
        model_axis="inductive, M1, then inductive minus M1 for changes in global Joule power",
        maps="common grids within pairs, inner uses refined lower nodes for both states",
        regions="away excludes both 5 degree rims, inner_equator within 2 degrees",
        energy="extrema of (H_main-H_fine) relative to H_fine, jump norms for cosine and sine",
        indices=SPACES,
        voltage=line_residuals(root / "main"),
    )
    groups = ["cap", "closed1", "closed2", "fine2", "fine4", "fine6", "inner0", "inner4", "inner6"]
    for key in [*groups, "power", "finepower", "innerpower", "energy2", "energy4", "energy6"]:
        result = json.loads(
            (root / f"{key}.json").read_text(), parse_float=lambda x: float(f"{float(x):.10g}")
        )
        if key in groups:
            for region in result["regional_joule_W"]:
                if region != "away":
                    result[region] = {k: result[region][k] for k in ("E_mV_m", "j_parallel_nA_m2")}
        data[key] = result
    return data


def line_residuals(folder):
    """Measure jump and switch errors on the same IGRF lines."""
    from experiments.gap_native import voltage_convergence as V

    with np.load(folder / "drives-0.npz") as d:
        spaces, residual = d["spaces"], d["residual"]
        trace = d["trace"].reshape(-1, len(spaces), 2)
    with np.load(folder / "leg-16-1-0-9.npz") as d:
        scale = np.max(abs(d["imposed"]), axis=(0, 1))
    rings = []
    for ring in (0, 5, 9, 12, 13, 15, 21):
        kind, label = V.RINGS[ring]
        with np.load(folder / f"leg-16-1-0-{ring}.npz") as d:
            voltage = d["residual"] / scale
        rings.append(
            dict(
                kind=kind,
                label=label,
                maximum=np.max(abs(voltage), axis=0).tolist(),
                rms=np.sqrt(np.mean(voltage**2, axis=0)).tolist(),
            )
        )
    return dict(
        cases=["model-x 1 T jump", "1 kV switch"],
        spaces=spaces.tolist(),
        scales_Wb_V=scale.tolist(),
        relative_solve=residual.tolist(),
        normalized_trace_max=np.max(abs(trace), axis=0).tolist(),
        rings=rings,
    )


if __name__ == "__main__":
    root, rule, stage = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    folder = root / rule
    if rule not in (*ROWS, "inner"):
        raise ValueError("Choose main, fine or inner.")
    folder.mkdir(exist_ok=True)
    if stage in ("sources", "toroidal"):
        cap, band = ROWS[rule]
        C.shells(folder, stage, ITEMS, cap=cap, band=band)
    elif stage == "layout":
        C.degree_blocks(folder, C.radial_rule(), ITEMS)
    elif stage == "poloidal":
        C.poloidal(folder, C.radial_rule(), ITEMS)
    elif stage == "top":
        C.upper_nodes(folder, ITEMS)
    elif stage == "upper":
        C.upper(folder, 8)
    elif stage in ("impulses", "project", "path") and rule == "main":
        from experiments.gap_native import voltage_convergence as V

        if stage == "impulses":
            V.impulses(folder, DEGREE, items=ITEMS, spaces=SPACES)
        elif stage == "project":
            V.project_sources(folder, [DEGREE])
        else:
            V.path(folder, int(sys.argv[4]), 16, items=ITEMS, rows=ROWS[rule])
    elif stage == "footprints" and rule == "inner":
        from experiments.gap_native import production_boundary as P

        field, _ = C.fields(fixed_igrf=True)
        P.footprints(folder, field, ITEMS[:1], C.COLUMNS, closed_count=72)
    elif stage == "equivalent" and rule == "inner":
        equivalent_load(folder)
    elif stage in ("correction", "closure", "lower"):
        from experiments.gap_native import boundary_convergence as B

        old = Path(sys.argv[4])
        if stage == "correction":
            B.correction(folder, old, int(sys.argv[5]), ITEMS)
        elif stage == "closure":
            B.closure(folder, old, ITEMS)
        else:
            B.lower_blocks(folder, old, ITEMS)
    elif stage == "prepare":
        from experiments.gap_native import response_convergence as R

        R.prepare(
            folder,
            Path(sys.argv[4]),
            int(sys.argv[5]),
            8,
            items=ITEMS,
            spaces=SPACES,
            upper_boundary=root / "main",
            lower_boundary=folder if rule == "inner" else root / "main",
            magnetic=root / "main" if rule == "inner" else folder,
        )
    elif stage == "compare":
        result = compare(root, Path(sys.argv[4]), list(map(int, sys.argv[5:])), rule)
        print(json.dumps(result, allow_nan=False))
    elif stage == "power":
        print(json.dumps([power_balance(folder, int(i)) for i in sys.argv[4:]], allow_nan=False))
    elif stage == "voltage":
        print(json.dumps(line_residuals(folder), allow_nan=False))
    elif stage == "report":
        # Keep related numbers on one line, in drive order.
        output = json.dumps(report(root), allow_nan=False, indent=2)
        print(re.sub(r"\[([\s\de.,+-]+)\]", lambda m: "[" + " ".join(m[1].split()) + "]", output))
    else:
        raise ValueError("Unknown refinement stage.")
