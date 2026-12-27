"""Fixed-current-space sensitivity of the degree-80 IGRF run.

Use production_response DIR coarse to assemble batches of the
coarser quadrature. Combine them with DIR reduce. Both levels keep
the production FAC functions, 6560 equivalent modes and common
boundary operators. DIR fine-response and DIR coarse-response
use one real factor each. DIR check measures residuals against
the original mass and load matrices.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.sparse.linalg import LinearOperator, eigs

from experiments.gap_native import apex_shells as A
from experiments.gap_native import linkage as L
from experiments.gap_native import operators as O
from experiments.gap_native import production_magnetic as M
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import DEGREE, PERIODS, _save, peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G


def coarse_shells(folder, items, rule, basis):
    """Halve radial, latitude and poloidal counts at fixed T order."""
    start = time.perf_counter()
    folder.mkdir(exist_ok=True)
    radii = rule["radius"]
    ids = [i for i in range(len(radii)) if not (folder / f"toroidal-{i}.npz").exists()][:6]
    if not ids:
        print("coarse complete")
        return
    field, ref = fields(fixed_igrf=True)
    caps = G.gap_cap_footprints(ref, items[:1], RI, RM, 28, 32)
    low = A.quadratures(field, items, RI, RM, radii[ids], 28, 24, 32)
    high = A.quadratures(field, items, RI, RM, radii[ids], 28, 24, 164)
    norms = 4 * np.pi / (2 * basis.n + 1)
    for i, (p, s), (parts, sheets) in zip(ids, low, high, strict=True):
        r = radii[i]
        source = W.poloidal_source(parts, sheets, basis, r, norms)
        if not np.isfinite(source).all():
            raise ValueError("Invalid harmonic source.")
        _save(folder, "sources", i, start, radius=r, source=source)
        start = time.perf_counter()
        base = G.gap_shell_quadrature(ref, items[:1], RI, RM, r, caps, 24)
        T = M.toroidal_pairing(p, s, base, r) * MU0 * rule["weight"][i]
        if not np.isfinite(T).all():
            raise ValueError("Invalid toroidal energy.")
        _save(folder, "toroidal", i, start, radius=r, T=T)
        if peak_mib() > 480:
            break
        start = time.perf_counter()


def slow_modes(H, stage, weight, count=12):
    """Find the slow end of D y = lambda H y by shifted iteration.

    Eigenvalues of the iterated operator are 1/(1+weight lambda).
    Largest modulus selects the nearest rates to -1/weight. Check
    the returned complex eigenpairs in the original equations.
    """
    scale = np.sqrt(np.r_[np.diag(H["fac"]), H["sheet"]])

    def apply(z):
        flux = L.magnetic_flux(H, (z / scale)[:, None])
        return scale * L.stage_solve(stage, flux)[:, 0]

    size = len(scale)
    operator = LinearOperator((size, size), matvec=apply, dtype=float)
    values, vectors = eigs(operator, k=count, which="LM", v0=np.cos(np.arange(size)), tol=1e-11)
    rates = (1 / values - 1) / weight
    return rates, vectors / scale[:, None]


def magnetic(folder, basis, coarse):
    """Use exactly the same current coordinates at both resolutions."""
    with np.load(folder / "upper-0.npz") as d:
        Q = d["Q"]
    rule = G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=8 if coarse else 16)
    raw = M.magnetic_operators(folder / "coarse" if coarse else folder, rule)
    if coarse:
        # The sensitivity run also uses this assembly. Embed the
        # original 66 items and retain the same net-current constraint.
        items = O.gap_current_items(3, 6, 9)
        keep = [items.index(a) for a in O.gap_current_items(1, 6, 6)]
        full = np.zeros((len(items), Q.shape[1]))
        full[keep] = Q
        Q = full
    return L.magnetic_blocks(raw, Q, basis, RI, RM), Q


def forcing(folder, basis, H, *, embed=None, mapped=False):
    """Use the two travelling drivers from traced_verification."""
    system = dict(order=1, basis=basis, norms=4 * np.pi / (2 * basis.n + 1))
    external = O.external_field(system, 1e-8)
    flux = L.imposed_flux(H, external[:, None])[:, 0]
    with np.load(folder / "wind-0.npz") as d:
        wind = d["source"]
    if embed is not None:
        m = embed.shape[0]
        wind = np.r_[embed.T @ wind[:m], wind[m:]]
    if mapped:
        flux[: len(H["fac"])] = 0
    omega = 2 * np.pi / np.array(PERIODS * 2)
    rhs = np.stack([wind] * len(PERIODS) + [-1j * w * flux for w in omega[len(PERIODS) :]], axis=1)
    return rhs, omega, external


def response(folder, basis, coarse):
    """Compute both driven responses and the slow decay rates."""
    start = time.perf_counter()
    H, _ = magnetic(folder, basis, coarse)
    rhs, omega, _ = forcing(folder, basis, H)
    weight = 20.0
    stage = L.stage_factor(H, np.load(folder / "load-transpose.npy").T, weight)
    print("factor", time.perf_counter() - start, peak_mib(), flush=True)
    rates, vectors = slow_modes(H, stage, weight)
    states = np.empty_like(rhs)
    for j, w in enumerate(omega):
        states[:, j] = L.harmonic_response(H, stage, weight, w, rhs[:, j])
        print(j, time.perf_counter() - start, peak_mib(), flush=True)
    _save(folder, "rates", int(coarse), start, rates=rates, vectors=vectors, states=states)


def load_action(folder, states):
    """Test complex states against D without mapping all its pages."""
    work = np.zeros_like(states)
    for j in range(0, len(states), 128):
        cols = slice(j, j + 128)
        block = np.load(folder / "load-transpose.npy", mmap_mode="r")[cols].T
        work += block @ states[cols].real.copy() + 1j * (block @ states[cols].imag.copy())
        del block
    return work


def residuals(folder, basis, coarse):
    """Check decay modes and frequency responses in the mass form."""
    H, Q = magnetic(folder, basis, coarse)
    rhs, omega, external = forcing(folder, basis, H)
    with np.load(folder / f"rates-{int(coarse)}.npz") as d:
        states, rates, vectors = d["states"], d["rates"], d["vectors"]
    y = np.hstack((states, vectors))
    work = load_action(folder, y)
    n = len(omega)
    transient = L.magnetic_flux(H, y) * np.r_[1j * omega, -rates]
    residual = work + transient
    residual[:, :n] -= rhs

    def norm(a):
        return np.sqrt(np.sum(a.conj() * L.magnetic_solve(H, a), axis=0).real)

    relative = norm(residual) / (norm(work) + norm(transient))
    report = {
        "max response residual": float(max(relative[:n])),
        "max mode residual": float(max(relative[n:])),
        "rates per s": [[z.real, z.imag] for z in rates],
        "slow time s": float(1 / min(rates.real)),
    }
    jump = L.magnetic_solve(H, -L.imposed_flux(H, external.real[:, None]))
    return H, Q, states, jump, report


def band_fields(folder, basis, levels, external):
    """Measure changed E and radial field five degrees off the rim.

    Evaluate both solutions on identical nodes. Combine total
    fields before normalization, including the incident field
    and the wind. Process point fields in blocks.
    """
    from kompe import SphericalGrid

    from experiments.gap_native.production import CLOSED
    from experiments.gap_native.production_boundary import CAP

    with np.load(folder / "nodes-0.npz") as d:
        grid = SphericalGrid(theta=d["theta"], phi=d["phi"])
        wind, B, area = d["wind"], d["field"], d["area"]
    unit = B / np.linalg.norm(B, axis=0)
    resistance = np.asarray(
        O.perpendicular_resistance_tensor(*O.conductance_to_resistance(5.0, 8.0), unit)
    )[1:, 1:]
    sep = G.separatrix_magnetic_latitude(fields(fixed_igrf=True)[0], RI, RM)
    cap = (np.polynomial.legendre.leggauss(CAP)[0] + 1) / 2
    band = (np.polynomial.legendre.leggauss(CLOSED)[0] + 1) / 2
    lat = np.degrees(np.arccos(np.cos(np.deg2rad(sep)) * np.sqrt(1 - cap**2)))
    closed = np.degrees(np.arcsin(np.sin(np.deg2rad(sep)) * band))
    columns = len(area) // (2 * (CAP + CLOSED))
    latitude = np.repeat(np.r_[-lat[::-1], -closed[::-1], closed, lat], columns)
    weight = area * (abs(abs(latitude) - sep) > O.BAND)
    count = 2 * len(PERIODS)
    n = basis.n
    normals = []
    amplitudes = []
    for H, Q, y, _, _ in levels:
        split = Q.shape[1]
        # H_mutual = R_I^2 norm n(n+1) P_I per circuit.
        br = (H["mutual"].T @ y[:split]) / (RI**3 * 4 * np.pi / (2 * n[:, None] + 1))
        br += (n * (n + 1) * MU0 / (2 * n + 1))[:, None] * y[split:]
        br[:, len(PERIODS) :] += ((RI / RM) ** (n - 1) * external)[:, None]
        normals.append(br)
        amplitudes.append(y)
    current = np.hstack(amplitudes)
    radials = np.hstack(normals)
    rad_r, rad_i = radials.real.copy(), radials.imag.copy()
    y_r, y_i = current.real.copy(), current.imag.copy()
    integrals = np.zeros((2, len(levels), count))
    for rows, harmonics in W.sheet_blocks(basis, grid, batch=64, scalar=True):
        K, values = harmonics[:2], harmonics[2]
        closure = np.load(folder / "closure-free.npy", mmap_mode="r")[:, rows]
        radial = values @ rad_r + 1j * (values @ rad_i)
        sheet = K @ y_r[split:] + 1j * (K @ y_i[split:])
        sheet += closure @ y_r[:split] + 1j * (closure @ y_i[:split])
        del closure
        if rows.start % 4096 == 0:
            print("band", rows.start, peak_mib(), file=sys.stderr)
            if peak_mib() > 560:
                raise MemoryError("Reduce the field evaluation block.")
        E = np.einsum("abp,bpj->apj", resistance[:, :, rows], sheet)
        for offset in range(0, current.shape[1], count):
            E[:, :, offset : offset + len(PERIODS)] += wind[:, rows, None]
        for i, samples in enumerate((E, radial[None])):
            fine, *others = np.split(samples, len(levels), axis=-1)
            integrals[i, 0] += weight[rows] @ np.sum(abs(fine) ** 2, axis=0)
            for j, v in enumerate(others, start=1):
                integrals[i, j] += weight[rows] @ np.sum(abs(v - fine) ** 2, axis=0)
    if len(levels) > 2:
        # The second solution is the M1 baseline in the same space.
        return {
            name: dict(
                correction_rms=np.sqrt(2 * a[1] / weight.sum()).tolist(),
                relative_to_correction=np.sqrt(a[2:] / a[1]).tolist(),
                relative_to_total=np.sqrt(a[2:] / a[0]).tolist(),
            )
            for name, a in zip(("E", "br"), integrals, strict=True)
        }
    return dict(
        E=np.sqrt(integrals[0, 1] / integrals[0, 0]).tolist(),
        br=np.sqrt(integrals[1, 1] / integrals[1, 0]).tolist(),
        E_rms_V_per_m=np.sqrt(2 * integrals[0, 0] / weight.sum()).tolist(),
        br_rms_T=np.sqrt(2 * integrals[1, 0] / weight.sum()).tolist(),
    )


def compare(folder, basis):
    """Report quadrature differences relative to the fine system."""
    levels = [residuals(folder, basis, flag) for flag in (False, True)]
    H, _, _, jump, fine = levels[0]
    trial, _, _, changed, coarse = levels[1]
    difference = changed - jump
    relative = (difference.T @ L.magnetic_flux(H, difference)) / (
        jump.T @ L.magnetic_flux(H, jump)
    )
    _, _, external = forcing(folder, basis, H)
    return dict(
        fine=fine,
        coarse=coarse,
        energy=L.magnetic_spectrum(H, trial),
        jump=float(np.sqrt(relative.item())),
        slow_time_relative=coarse["slow time s"] / fine["slow time s"] - 1,
        drivers=["wind", "external"],
        periods=PERIODS,
        fields=band_fields(folder, basis, levels, external),
    )


def pedersen_check(folder):
    """Test positivity of all scaled symmetric work, including D_A.

    Average transposed block pairs in place, then factor the
    symmetric work by Cholesky. The pivot range is a diagnostic
    of that factorization, not a bound on the eigenvalues.
    """
    from scipy.linalg.lapack import dpotrf

    D = np.load(folder / "load-transpose.npy").T
    d = np.sqrt(np.diag(D))
    D /= d[:, None]
    D /= d
    if not np.all(np.isfinite(D)):
        raise ValueError("Nonfinite load.")
    for i in range(0, len(D), 256):
        r = slice(i, i + 256)
        for j in range(i, len(D), 256):
            s = slice(j, j + 256)
            avg = 0.5 * (D[r, s] + D[s, r].T)
            D[r, s] = avg
            D[s, r] = avg.T
    triangle, info = dpotrf(D, lower=1, clean=0, overwrite_a=1)
    if info or not np.shares_memory(triangle, D):
        raise ValueError(f"Symmetric load factorization failed with info={info}")
    return float(np.min(np.diag(triangle)) ** 2)


if __name__ == "__main__":
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    basis = SHBasis(DEGREE, DEGREE)
    items = O.gap_current_items(3, 6, 9)
    if stage in ("coarse", "reduce"):
        rule = G.gap_radial_rule(RI, RM, DEGREE, nodes_per_piece=8)
        if stage == "coarse":
            coarse_shells(folder / "coarse", items, rule, basis)
        else:
            M.poloidal(folder / "coarse", items, rule, basis)
    elif stage in ("fine-response", "coarse-response"):
        response(folder, basis, stage == "coarse-response")
    elif stage == "passivity":
        print(pedersen_check(folder))
    elif stage == "check":
        print(json.dumps(compare(folder, basis), allow_nan=False))
    else:
        raise ValueError("Choose coarse, reduce, fine-response, coarse-response or check.")
