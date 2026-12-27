"""Check magnetic work using surface charge for the gradient part."""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_pole as pole
from experiments.gap_native import common_trace as trace
from experiments.gap_native import local_voltage as V
from experiments.gap_native import sheet_work
from experiments.gap_native import upper_geometry as U
from experiments.gap_native.grazing_overlap import potential_derivative
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.static_rim import ITEMS


def gradients(top, order, extra):
    """Evaluate g and grad_Omega g with unit slope per mode."""
    z, branch, phi = (top[k][:, None] for k in ("tau", "branch", "longitude"))
    m = np.arange(1, order + 1)
    angle = m * phi
    trig = np.column_stack((np.ones(len(z)), np.cos(angle), np.sin(angle)))
    derivative = np.column_stack((np.zeros(len(z)), -m * np.sin(angle), m * np.cos(angle)))
    p = np.r_[0, m, m] + 2 * extra
    s = np.sqrt(1 - z * z)
    factor = s ** (p - 1)
    value = -branch * z * s * factor * trig
    south = (1 - (p + 1) * z * z) * factor * trig
    east = -branch * z * factor * derivative
    physical = np.einsum("abp,bpj->apj", top["gradient_map"], np.stack((south, east)))
    return value, physical


def slopes(top, order, basis):
    """Project the tangent of the magnetic test on U at grazing."""
    field, _ = fields(fixed_igrf=True)
    grid = paired_grid(top, len(top["sheet_weight"]) // 2)
    d = pole.rim_coefficients(top, grid, 1)["d"].mean(axis=0)
    longitude = grid[-1]
    apex, _ = A.apex_surface(field, RM, np.rad2deg(longitude))
    sky = A._grid(apex)
    B = field.evaluate(sky, RM)[1:]
    U = -d * B / np.linalg.norm(B, axis=0)
    _, rotated = next(sheet_work.sheet_blocks(basis, sky, batch=len(longitude)))
    projected = np.einsum("ap,apj->pj", U, rotated)
    phase = np.arange(1, order + 1) * longitude[:, None]
    fourier = np.column_stack((np.ones(len(longitude)), np.cos(phase), np.sin(phase)))
    return np.linalg.lstsq(fourier, projected, rcond=None)[0]


def charge_moments(top, jr, net, phi, order, degree, piece, basis, extra, *, moment=None):
    """Compare charge with a direct integral of S grad g.

    Use the true apex field at each meridian for the direction
    of the signed tangent. The production calculation instead
    extrapolates the surface tangents. Reuse a previous direct
    integral if the harmonic work was already accumulated.
    """
    spline = V.voltage_space(degree, piece, "uniform")
    value, grad = gradients(top, order, extra)
    area = top["area"]
    weighted = area[:, None] * value
    if isinstance(jr, Path):
        # Release each group of upper radial current samples after
        # contraction. A full cap map can exceed 300 MB.
        charge = np.zeros((len(net), weighted.shape[1]))
        for start in range(0, len(area), 1024):
            block = slice(start, start + 1024)
            charge += np.load(jr, mmap_mode="r")[block].T @ weighted[block]
    else:
        charge = jr.T @ weighted
    exact = (np.outer(net, weighted.sum(axis=0) / area.sum()) - charge) / RM
    # K dot grad_Omega g = (-grad_M phi) dot S grad_Omega g
    field = top["field"]
    unit = field / np.linalg.norm(field, axis=0)
    c, t = abs(unit[0, :, None]), unit[1:, :, None]
    current = (c * grad + t * np.sum(t * grad, axis=0) / c) / trace.IMPEDANCE
    work = current * (area / RM**2)[:, None]
    weak = np.zeros((len(phi), value.shape[1]))
    if moment is None:
        lifted = np.zeros((len(phi), len(basis.n)))
        blocks = sheet_work.sheet_blocks(basis, top["grid"], batch=128)
    else:
        blocks = ((slice(j, j + 128), None) for j in range(0, len(area), 128))
    for take, rotated in blocks:
        if rotated is not None:
            normal = abs(unit[0, take, None])
            horizontal = unit[1:, take, None]
            weight = area[take, None] / (RM**2 * trace.IMPEDANCE)
            vector = (
                normal * rotated + horizontal * np.sum(horizontal * rotated, axis=0) / normal
            ) * weight
        for axis, direction in enumerate(top["gradient_map"]):
            G = potential_derivative(
                top["tau"][take],
                top["branch"][take],
                top["longitude"][take],
                direction[:, take],
                order,
                degree,
                spline=spline,
            )
            weak += G.T @ work[axis, take]
            if rotated is not None:
                lifted += G.T @ vector[axis]
    if moment is None:
        moment = phi.T @ lifted
    error = exact - phi.T @ weak
    delta = error @ slopes(top, order, basis)
    return moment + delta, delta


def correction(root, rows, piece, extra):
    """Recompute the rotational moments with the charge identity."""
    with np.load(root / f"signed-{rows}-64.npz") as raw:
        top = dict(raw)
    jr = np.load(root / f"radial-{rows}.npy", mmap_mode="r")
    with np.load(root / f"sum-{rows}-{piece}.npz") as load:
        data = dict(load)
    order, degree = int(data["order"]), int(data["degree"])
    moment, delta = charge_moments(
        top,
        jr,
        data["net"],
        data["phi"],
        order,
        degree,
        piece,
        SHBasis(16, 16),
        extra,
        moment=data["moment"],
    )
    print(
        "Relative change of magnetic moment",
        np.linalg.norm(delta) / np.linalg.norm(data["moment"]),
    )
    data["moment"] = moment
    np.savez(root / f"gauge-{rows}-{piece}-{extra}", delta=delta, **data)


def return_field(root, rows, degree):
    """Check the magnetic return against the sampled spline current."""
    field, _ = fields(fixed_igrf=True)
    with np.load(root / f"signed-{rows}-64.npz") as data:
        top = dict(data)
    top["grid"] = SphericalGrid(theta=top["theta"], phi=top["phi"])
    apex, _ = A.apex_surface(field, RM, np.rad2deg(top["sheet_longitude"]))
    top["sheet_grid"] = A._grid(apex)
    # Use the same physical current as in the upper geometry audit.
    selected = [
        ("north", 1, 1, "cos"),
        ("south", 2, 2, "sin"),
        ("sheet_south", 0, 1, "sin"),
        ("south", 0, 0, "cos"),
    ]
    take = [ITEMS.index(item) for item in selected]
    top["sheet_current"] = top["sheet_current"][take]
    top["jr"] = np.load(root / f"radial-{rows}.npy", mmap_mode="r")[:, take].T
    net = top["jr"] @ top["area"] + top["sheet_current"] @ top["sheet_weight"]
    y = np.array([1e-4, 0.6e-4, 1e4, 0.0])
    y[-1] = -net @ y / net[-1]
    basis = SHBasis(20, 20)
    report, K, radial, moments = U.sheet_test(top, y, 6, degree, basis, local=True)
    report["biot_savart"] = U.radial_field(top, K, 20, moments)
    report.update(U.ampere(top, y, K, radial, moments[:, basis.n <= 6], SHBasis(6, 6)))
    print(report)
    (root / f"return-{rows}-{degree}.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "return":
        return_field(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        sys.exit()
    if sys.argv[1] == "phasor":
        V.phasors(Path(sys.argv[2]), "uniform")
        sys.exit()
    mode, folder, r, p, a, *args = sys.argv[1:]
    root = Path(folder)
    key = f"{r}-{p}-{a}"
    if mode == "change":
        correction(root, int(r), int(p), int(a))
    elif mode == "couple":
        V.couple(
            root / "interior.npz",
            root,
            root / f"gauge-{key}.npz",
            root / f"test-{key}",
            items=ITEMS,
        )
    elif mode == "solve":
        cap = int(args[0])
        prefix = root / f"wind-{key}-{cap}"
        V.solve(
            root / f"test-{key}.npz",
            prefix.with_suffix(".npz"),
            prefix.with_suffix(".json"),
            cap,
            items=ITEMS,
        )
    else:
        raise ValueError(mode)
