"""Recover the total ideal field with a second scalar load solve.

Use exp(i omega t), with signed omega, n radial outward, south and
east components. The auxiliary potential fixes div(S E). A stream
function fixes curl(E) from the changed radial field by Faraday.
Only S times the auxiliary gradient closes the physical circuit.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import apex_shells, refinement, sheet_work
from experiments.gap_native.common_surface import igrf_load
from experiments.gap_native.grazing_fields import passive_field
from experiments.gap_native.igrf_heating import OMEGA
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics.gap_alfven import (
    _load_profiles,
    gap_alfven_load,
    gap_upper_boundary,
)
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items, sheet_current_matrix

IMPEDANCE = MU0 * 1e6


def magnetic_moments(top, basis, P, order, size, *, spline=None):
    """Integrate f B_r dS in webers for each glued potential f."""
    if basis.max_order == basis.max_degree:
        radial = np.empty((len(top["area"]), P.shape[1]), complex)
        n = basis.n
        modes = (n * (n + 1) / RM)[:, None] * P
        for rows, values in sheet_work.sheet_blocks(basis, top["grid"], batch=96, scalar=True):
            radial[rows] = values[2] @ modes.real + 1j * (values[2] @ modes.imag)
    else:
        n = basis.n
        Y = np.asarray(basis.scalar_evaluation_array(top["grid"], persist=False))
        radial = Y @ ((n * (n + 1) / RM)[:, None] * P)
    area = top["area"]
    mean = area @ radial / area.sum()
    monopole = abs(mean) / np.sqrt(area @ abs(radial) ** 2 / area.sum())
    flux = area[:, None] * (radial - mean)
    columns = len(top["sheet_longitude"]) // 2
    tau = top["tau"][::columns]
    phi = top["longitude"][:columns]
    blocks = []
    for m in range(order + 1):
        f, _ = _load_profiles(m, size, tau, top["branch"][::columns], spline=spline)
        f *= (1 - tau**2) ** (m / 2)
        for phase in (np.cos, np.sin) if m else (np.cos,):
            block = np.einsum("j,ijk->ik", phase(m * phi), flux.reshape(len(tau), columns, -1))
            blocks.append(f @ block)
    return np.vstack(blocks), monopole


def rotate(v):
    """Apply n cross in the orthonormal south, east frame."""
    return np.stack((-v[1], v[0]))


def total_field(unit, gradient, stream):
    """Return E_t, E_r, closing K and the discarded circulation.

    Gradient is -grad(phi), stream is -grad(psi). The circulation
    is present in S E_t, so it is needed to recover the field.
    """
    c, t = unit[0], unit[1:]
    C = abs(c)
    if np.any(C == 0):
        raise ValueError("Use open cap samples.")

    def admittance(v):
        return (C * v + t * (t * v).sum(axis=0) / C) / IMPEDANCE

    K = admittance(gradient)
    loop = rotate(stream)
    E = gradient + IMPEDANCE**2 * rotate(admittance(stream))
    radial = -IMPEDANCE * np.sign(c) * (t * (K + loop)).sum(axis=0)
    return E, radial, K, loop


def collar(top, radial, current, line):
    """Compare the two one-sided traces and the normal flux jump.

    Return RMS over label longitude of complex amplitudes. Track
    the extrapolation against a shifted subset of rings.
    """
    columns = len(line)
    tau = top["tau"][::columns]
    mid = len(tau) // 2
    g = top["gradient_map"]
    sine = np.sqrt(1 - top["tau"] ** 2)
    # Flux per radian towards increasing signed crossing cosine.
    jac = RM**2 / abs(g[0, 0] * g[1, 1] - g[1, 0] * g[0, 1])
    normal = -jac * sine / RM * (g[:, 0] * current).sum(axis=0)
    pair = np.stack((radial * 1e3, normal)).reshape(2, -1, columns)
    rings = np.stack((pair[:, mid - 1 :: -1], pair[:, mid:]), axis=1)

    def extrapolate(start):
        nodes = tau[mid + start : mid + start + 5]
        powers = np.vander(nodes / nodes[-1], increasing=True)
        weights = np.linalg.solve(powers.T, [1.0, 0.0, 0.0, 0.0, 0.0])
        return np.einsum("i,abic->abc", weights, rings[:, :, start : start + 5])

    def rms(x):
        return np.sqrt(np.mean(abs(x) ** 2, axis=-1))

    trace, flux = extrapolate(0)
    alternative = extrapolate(1)[0]
    return dict(
        tau=tau[mid : mid + 4].tolist(),
        rings_mVm=rms(rings[0, :, :4]).tolist(),
        limit_mVm=rms(trace).tolist(),
        difference_mVm=float(rms(trace[1] - trace[0])),
        fit_change_mVm=rms(trace - alternative).tolist(),
        line_A=float(rms(line)),
        jump_error_A=float(rms(flux[1] - flux[0] - line)),
        relative_jump_error=float(rms(flux[1] - flux[0] - line) / np.linalg.norm(rms(flux))),
    )


def inspect(top, basis, P, phi, K, items, fac, order, size):
    """Test Faraday, the ideal constraint, the load and the rim."""
    moments, mean = magnetic_moments(top, basis, P, order, size)
    rhs = -1j * np.array([OMEGA, -OMEGA]) * moments
    psi = cho_solve(cho_factor(K), rhs) / IMPEDANCE**2
    unit = top["field"] / np.linalg.norm(top["field"], axis=0)
    area = top["area"]
    columns = len(top["sheet_longitude"]) // 2
    longitude = np.rad2deg(top["longitude"][:columns])
    line = (
        sum(sheet_current_matrix(items, longitude, "sheet_" + h) for h in ("north", "south")) @ fac
    )
    result = {}
    for k, key in enumerate(("east", "west")):
        gradient = passive_field(top, phi[:, k], order, size)
        stream = passive_field(top, psi[:, k], order, size)
        E, radial, load, loop = total_field(unit, gradient, stream)
        ideal = (unit[1:] * E).sum(axis=0) + unit[0] * radial
        work = np.sum(E.conj() * load * area)
        extra = np.sum(E.conj() * loop * area)
        expected = np.vdot(phi[:, k], K @ phi[:, k])
        faraday = np.vdot(psi[:, k], rhs[:, k])
        report = collar(top, radial, load + loop, line[:, k])
        report.update(
            monopole_relative=float(mean[k]),
            faraday_work_error=float(abs(extra - faraday) / abs(faraday)),
            load_work_error=float(abs(work - expected) / abs(expected)),
            load_MW=float(0.5e-6 * work.real),
            discarded_MW=float(0.5e-6 * extra.real),
            ideal_relative=float(abs(ideal).max() / abs(E).max()),
        )
        result[key] = report
        print(
            key, report["limit_mVm"], report["relative_jump_error"], report["faraday_work_error"]
        )
    return result


def dipole(path, rows):
    """Use the same order-one load as the axial wind solution."""
    info = json.loads(path.with_suffix(".json").read_text())
    items = gap_current_items(1, info["closed"], info["cap"])
    size = info["load_degree"]
    basis = SHBasis(info["degree"], 1)
    field = MainField(kind="dipole", epoch=2020)
    top = gap_upper_boundary(field, items, RI, RM, cap_count=rows, longitude_count=8)
    density = (np.linalg.norm(top["field"], axis=0) / 1e6) ** 2 / MU0
    K = gap_alfven_load(top, density, load_degree=size)["K"]
    with np.load(path.with_suffix(".npz")) as d:
        return inspect(
            top, basis, d["P"][1:].T, d["phi"][:, 1:], K, items, d["J"][: len(items), 1:], 1, size
        )


def igrf(path, replay, rows, columns):
    """Reconstruct using the same corrected P that enters H."""
    info = json.loads((path / "report.json").read_text())
    degree = info["magnetic_degree"]
    basis = SHBasis(degree, degree)
    n = basis.n
    index = degree if degree < 80 else 2
    order, size = info["load_order_degree"]
    y = np.column_stack((np.load(path / "wind.npy"), np.load(path / "westward.npy")))
    with np.load(path / f"model-8-{index}.npz") as model:
        Q = model["Q"]
        current = y[: Q.shape[1]]
        fac = Q @ current
    with np.load(igrf_load(replay, path.parent, order, size)) as load:
        K = load["K"]
        phi = cho_solve(cho_factor(K), load["J"] @ fac)
    outer = np.load(path / "outer.npy")
    lower = MU0 * RM * (RI / RM) ** (n + 2) / (2 * n + 1)
    P = outer.T @ current.real + 1j * (outer.T @ current.imag) + lower[:, None] * y[Q.shape[1] :]
    del outer
    field, _ = fields(fixed_igrf=True)
    top = apex_shells.upper_crossings(field, [("south", 1, 0, "cos")], RI, RM, rows, columns)
    return inspect(top, basis, P, phi, K, refinement.ITEMS, fac, order, size)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    count = int(sys.argv[2])
    if target.is_dir():
        data = igrf(target, Path(sys.argv[3]), count, int(sys.argv[4]))
    else:
        data = dipole(target, count)
    target.with_suffix(f".trace-{count}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
