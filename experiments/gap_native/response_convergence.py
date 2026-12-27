"""Harmonic responses and their conventional mapping controls.

Share geometry, conductances, the upper load, degree-80 test
functions, wind and external data across every FAC space. Keep
the in-place factorization separate from the magnetic projection.
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from experiments.gap_native import linkage as L
from experiments.gap_native.production import DEGREE, PERIODS, _save, peak_mib

SPACES = ((1, 6, 6), (3, 9, 6), (6, 12, 6), (8, 9, 6), (8, 12, 6), (8, 12, 8), (8, 12, 10))


def prepare(
    folder,
    old,
    index,
    load_order,
    *,
    items=None,
    spaces=SPACES,
    upper_boundary=None,
    lower_boundary=None,
    magnetic=None,
):
    """Restrict both ends of the full Hall load and the linkage."""
    from kompe import SHBasis

    from experiments.gap_native import current_convergence as C
    from experiments.gap_native import operators as O
    from experiments.gap_native import production_magnetic as M
    from experiments.gap_native.igrf_pairing import RI, RM

    start = time.perf_counter()
    if items is None:
        items = C.ITEMS
    if upper_boundary is None:
        upper_boundary = folder
    if lower_boundary is None:
        lower_boundary = folder
    if magnetic is None:
        magnetic = folder
    with np.load(upper_boundary / f"upper-{load_order}.npz") as d:
        ids, free = C.subspace(d["net"], *spaces[index], available=items)
        upper = free.T @ d["D"][np.ix_(ids, ids)] @ free
    Q = np.zeros((len(items), free.shape[1]))
    Q[ids] = free
    basis = SHBasis(DEGREE, DEGREE)
    raw = M.magnetic_operators(magnetic, C.radial_rule())
    H = L.magnetic_blocks(raw, Q, basis, RI, RM)
    system = dict(order=1, basis=basis, norms=raw["norms"])
    external = O.external_field(system, 1e-8)
    del raw
    flux = L.imposed_flux(H, external[:, None])[:, 0]
    del H["external"], H["incident"]
    low, high = L.magnetic_spectrum(H)
    if low <= 0:
        raise ValueError("Nonpositive magnetic energy.")
    count = len(basis.n)
    with np.load(old / "wind-0.npz") as d:
        sheet_wind = d["source"][-count:]
    with np.load(lower_boundary / "lower-0.npz") as d:
        ff = Q.T @ d["ff"] @ Q + upper
        fe = Q.T @ d["fe"]
        ef = d["ef"] @ Q
        wind = np.r_[Q.T @ d["wind"], sheet_wind]
    _save(
        folder,
        f"model-{load_order}",
        index,
        start,
        **H,
        Q=Q,
        low=low,
        high=high,
        ff=ff,
        fe=fe,
        ef=ef,
        upper=upper,
        wind=wind,
        flux=flux,
        external=external,
    )


def equilibrate(folder, index, order):
    """Use the Cholesky factor to whiten FAC self energy only.

    Keep every column. Near-dependence at high order impeded the
    iterative solve in diagonal scaling. Isolate this projection
    from the much larger real factor buffer.
    """
    from scipy.linalg import solve_triangular

    from pynamit.simulation.electrodynamics.gap_evolution import gap_energy_factor

    start = time.perf_counter()
    with np.load(folder / f"model-{order}-{index}.npz") as d:
        fac = d["fac"]
        factor = gap_energy_factor(fac)
        transform = solve_triangular(factor.T, np.eye(len(factor)))
        _save(
            folder,
            f"scaled-{order}",
            index,
            start,
            transform=transform,
            fac=transform.T @ fac @ transform,
            mutual=transform.T @ d["mutual"],
            sheet=d["sheet"],
            ff=transform.T @ d["ff"] @ transform,
            ef=d["ef"] @ transform,
            fe=transform.T @ d["fe"],
        )


def matrix(old, model, count):
    """Stream equivalent-current columns into the factor buffer."""
    n = len(model["fac"])
    D = np.empty((n + count, n + count), order="F")
    D[:n, :n] = model["ff"]
    D[n:, :n] = model["ef"]
    D[:n, n:] = model["fe"]
    path = old / "load-transpose.npy"
    m = np.load(path, mmap_mode="r").shape[0] - count
    for j in range(0, count, 96):
        block = np.load(path, mmap_mode="r")[m + j : m + j + 96, m:]
        D[n:, n + j : n + j + 96] = block.T
        del block
    return D


def harmonic_forcing(model, n, mapped):
    """Apply the wind work and minus i omega F e in current units."""
    flux, wind = model["flux"], model["wind"]
    if mapped:
        flux[:n] = 0
    omega = 2 * np.pi / np.array(PERIODS * 2)
    rhs = np.stack([wind] * len(PERIODS) + [-1j * w * flux for w in omega[len(PERIODS) :]], axis=1)
    return omega, rhs


def solve(folder, old, index, order, mapped):
    """Solve the wind and external cases in magnetic coordinates."""
    start = time.perf_counter()
    with np.load(folder / f"scaled-{order}-{index}.npz") as d:
        H = {k: d[k] for k in ("fac", "mutual", "sheet")}
        n, count = len(H["fac"]), len(H["sheet"])
        with np.load(folder / f"model-{order}-{index}.npz") as model:
            omega, rhs = harmonic_forcing(model, n, mapped)
        transform = d["transform"]
        drive = rhs.copy()
        drive[:n] = transform.T @ rhs[:n]
        D = matrix(old, d, count)
    weight = 20.0
    stage = L.stage_factor(H, D, weight, mapped=mapped)
    print("factored", time.perf_counter() - start, peak_mib(), flush=True)
    states = np.empty_like(rhs)
    for j, w in enumerate(omega):
        states[:, j] = L.harmonic_response(H, stage, weight, w, drive[:, j], mapped=mapped)
        gc.collect()
        print(j, time.perf_counter() - start, peak_mib(), flush=True)
    del stage, D, H
    gc.collect()
    states[:n] = transform @ states[:n]
    tag = "mapped" if mapped else "response"
    _save(folder, f"trial-{tag}-{order}", index, start, states=states)


def verify(folder, old, index, order, mapped):
    """Check the original unscaled equation in a fresh worker."""
    tag = "mapped" if mapped else "response"
    start = time.perf_counter()
    with np.load(folder / f"trial-{tag}-{order}-{index}.npz") as d:
        states, cost, maximum = d["states"], d["seconds"], d["peak"]
    # Re-evaluate D y for both real and imaginary components.
    with np.load(folder / f"model-{order}-{index}.npz") as d:
        H = {k: d[k] for k in ("fac", "mutual", "sheet")}
        Q, upper = d["Q"], d["upper"]
        n, count = len(H["fac"]), len(H["sheet"])
        omega, rhs = harmonic_forcing(d, n, mapped)
        u, v = states[:n], states[n:]
        work = np.vstack((d["ff"] @ u + d["fe"] @ v, d["ef"] @ u))
    path = old / "load-transpose.npy"
    m = np.load(path, mmap_mode="r").shape[0] - count
    for j in range(0, count, 128):
        block = np.load(path, mmap_mode="r")[m + j : m + j + 128, m:].T
        z = v[j : j + 128]
        work[n:] += block @ z.real.copy() + 1j * (block @ z.imag.copy())
        del block
    rate = L.magnetic_flux(H, states) * (1j * omega)
    magnetic = 0.25 * np.sum(states.conj() * rate / (1j * omega), axis=0).real
    upper_W = 0.5 * np.sum(u.conj() * (upper @ u), axis=0).real
    joule_W = 0.5 * np.sum(states.conj() * work, axis=0).real - upper_W
    if mapped:
        rate[:n] = 0

    def norm(b):
        return np.sqrt(np.sum(b.conj() * L.magnetic_solve(H, b), axis=0).real)

    error = norm(work + rate - rhs) / (norm(work) + norm(rate))
    if not np.isfinite(error).all() or error.max() > 1e-7:
        raise ValueError(f"Unresolved harmonic solution {error}")
    _save(
        folder,
        f"{tag}-{order}",
        index,
        start,
        solve_peak=maximum,
        solve_seconds=cost,
        fac=Q @ u,
        sheet=v,
        magnetic_J=magnetic,
        upper_W=upper_W,
        joule_W=joule_W,
        error=error,
    )


def magnetic_change(fine, main, index, order):
    """Test all magnetic energies and the two external jump phases."""
    models, jumps = [], []
    for folder in (fine, main):
        with np.load(folder / f"model-{order}-{index}.npz") as d:
            H = {k: d[k] for k in ("fac", "mutual", "sheet")}
            if folder == fine:
                Q = d["Q"]
            elif not np.array_equal(Q, d["Q"]):
                raise ValueError("Cannot compare energies on different current spaces.")
            flux = d["flux"]
        models.append(H)
        jumps.append(L.magnetic_solve(H, -np.column_stack([flux.real, flux.imag])))
    H, trial = models
    change = jumps[1] - jumps[0]
    numerator = np.sum(change * L.magnetic_flux(H, change), axis=0)
    denominator = np.sum(jumps[0] * L.magnetic_flux(H, jumps[0]), axis=0)
    return dict(
        energy_extrema=L.magnetic_spectrum(H, trial),
        jump_relative=np.sqrt(numerator / denominator).tolist(),
    )


if __name__ == "__main__":
    folder, old = Path(sys.argv[1]), Path(sys.argv[2])
    stage, index = sys.argv[3], int(sys.argv[4])
    order = sys.argv[5] if len(sys.argv) > 5 else "8"
    if stage == "prepare":
        prepare(folder, old, index, order)
    elif stage == "scaled":
        equilibrate(folder, index, order)
    elif stage in ("trial-response", "trial-mapped"):
        solve(folder, old, index, order, stage == "trial-mapped")
    elif stage in ("response", "mapped"):
        verify(folder, old, index, order, stage == "mapped")
    elif stage == "energy":
        print(json.dumps(magnetic_change(folder, old, index, order), allow_nan=False))
    else:
        raise ValueError("Unknown response stage.")
