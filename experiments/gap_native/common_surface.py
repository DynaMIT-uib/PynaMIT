"""Close upper FACs with the surface current of the passive load.

The old curl-free sheet already closes exactly the prescribed
radial current, including both rim measures. Only the rotational
part of the conductance current changes its magnetic field.
The load potential solves K u = J y and is auxiliary in induction.
Use the existing load basis and no extra wave travel model.
"""

import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import cho_factor

from experiments.gap_native import apex_shells, sheet_work
from experiments.gap_native.grazing_overlap import potential_derivative
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics.gap_inductance import _rotated_harmonic_blocks


def igrf_load(replay, folder, order, size):
    """Locate the matched polar basis and FAC moments."""
    if (order, size) in ((8, 24), (10, 32)):
        folder = replay / "upper-2"
    suffix = str(order) if size == 24 else f"{order}-{size}"
    return folder / f"upper-{suffix}.npz"


def current_density(top, rows, order, degree):
    """Return S (-grad Phi) per volt in south and east, A/m/V."""
    metric = top["gradient_map"][:, :, rows]
    electric = np.stack(
        [
            potential_derivative(
                top["tau"][rows],
                top["branch"][rows],
                top["longitude"][rows],
                direction,
                order,
                degree,
            )
            for direction in metric
        ]
    )
    B = top["field"][:, rows]
    unit = B / np.linalg.norm(B, axis=0)
    c = abs(unit[0])
    t = unit[1:, :, None]
    # The metric and potential have finite load energy. Work on
    # open cap quadratures, never divide at an exact tangency.
    if np.any(c == 0):
        raise ValueError("Use a quadrature interior to each cap.")
    along = (t * electric).sum(axis=0)
    current = (c[:, None] * electric + t * (along / c[:, None])) / (MU0 * 1e6)
    return electric, current


def surface_moments(top, basis, order, degree):
    """Integrate the load current against -r x grad_Omega Y_lm.

    Return one angular integral per volt and the work in siemens.
    Keep only blocks of sampled test functions at a time.
    """
    if top["radius"] != RM:
        raise ValueError("This experiment uses the paper coupling radius.")
    if basis.max_degree == basis.max_order:
        sheets = sheet_work.sheet_blocks(basis, top["grid"], batch=80)
    else:
        sheets = ((rows, -values) for rows, values in _rotated_harmonic_blocks(basis, top["grid"]))
    size = 2 * (degree - 1) * (2 * order + 1) + 2 * order
    moments = np.zeros((size, len(basis.n)))
    work = np.zeros((size, size))
    for rows, modes in sheets:
        E, K = current_density(top, rows, order, degree)
        K *= top["area"][rows, None]
        work += E.reshape(-1, size).T @ K.reshape(-1, size)
        # A dense temporary of all degrees can be larger than the
        # quadrature blocks. Accumulate a few columns at a time.
        angular = modes.reshape(-1, len(basis.n))
        for j in range(0, len(basis.n), 768):
            columns = slice(j, j + 768)
            moments[:, columns] += K.reshape(-1, size).T @ angular[:, columns]
    moments /= RM**2
    return moments, work


def sheet_work_change(n, outer, moment):
    """Return added magnetic work and change in P at the top.

    Outer holds the old poloidal scalar P(R_M) for the circuits,
    moment is the angular work of their new current with each
    unit rotational harmonic. Both arrays use circuits by mode.
    """
    delta = moment * (MU0 * RM / (4 * np.pi * n * (n + 1)))
    mutual = outer @ moment.T
    return RM**2 * (mutual + mutual.T + delta @ moment.T), delta


def igrf_moments(folder, degree, order, size, cap, columns):
    """Integrate on the actual two IGRF branches without FAC grids."""
    field, _ = fields(fixed_igrf=True)
    top = apex_shells.upper_crossings(field, [("south", 1, 0, "cos")], RI, RM, cap, columns)
    moments, work = surface_moments(top, SHBasis(degree, degree), order, size)
    np.savez(folder, moments=moments, work=work, order=order, size=size, degree=degree)
    print("norm", np.linalg.norm(moments), np.linalg.norm(work))


def extended_load(folder, order, size):
    """Test extra longitude modes on the original 64 by 64 rule.

    Project the cap sources in longitude before latitude. Retain
    the separate line terms and the single mean gauge. Assemble
    the stiffness in blocks with the same S as for the magnetic
    moments, independently of the finer magnetic quadrature.
    """
    from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles

    with np.load(folder / "top-0.npz") as data:
        top = {k: data[k] for k in ("area", "field", "tau", "branch", "longitude", "gradient_map")}
        net = data["net"]
        rim = data["sheet_current"] * data["sheet_weight"]
        angle = data["sheet_longitude"]
        source = data["jr"]
    area = top["area"]
    source -= net[:, None] / area.sum()
    source *= area
    columns = len(angle) // 2
    tau = top["tau"][::columns]
    phase = top["longitude"][:columns]
    rhs = []
    for m in range(order + 1):
        profile, _ = _load_profiles(m, size, tau, top["branch"][::columns])
        profile *= (1 - tau**2) ** (m / 2)
        for trig in (np.cos, np.sin) if m else (np.cos,):
            moments = source.reshape(len(net), len(tau), columns) @ trig(m * phase)
            block = profile @ moments.T
            if m:
                block[0] += rim @ trig(m * angle)
            rhs.append(block)
    del source
    coefficients = np.vstack(rhs)
    del rhs
    work = np.zeros((len(coefficients), len(coefficients)))
    for start in range(0, len(area), 96):
        rows = slice(start, start + 96)
        E, K = current_density(top, rows, order, size)
        K *= area[rows, None]
        work += E.reshape(-1, len(work)).T @ K.reshape(-1, len(work))
    work = (work + work.T) * 0.5
    cho_factor(work)
    name = str(order) if size == 24 else f"{order}-{size}"
    np.savez(folder / f"upper-{name}.npz", net=net, J=coefficients, K=work)


if __name__ == "__main__":
    if sys.argv[1] == "load":
        extended_load(Path(sys.argv[2]), *map(int, sys.argv[3:]))
    else:
        igrf_moments(Path(sys.argv[1]), *map(int, sys.argv[2:]))
