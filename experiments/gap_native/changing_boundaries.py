"""Add magnetic work to the two surfaces of the longitude study.

The steady calculation stores the lower resistance and wind but
omits all magnetic coordinates. Reuse the same fields to integrate
the projection of the total ionospheric sheet. On the upper sphere
include the common sheet's current moment and the potential for
the solenoidal part of the electric field.
"""

import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dgemm

from experiments.gap_native import common_trace as T
from experiments.gap_native import local_voltage as V
from experiments.gap_native import lower_igrf as I
from experiments.gap_native import lower_reference as L
from experiments.gap_native import order_study as O
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import sheet_work as W
from experiments.gap_native import steady_longitude as S
from experiments.gap_native import upper_gauge as U
from experiments.gap_native.igrf_pairing import RI
from pynamit.simulation.electrodynamics.gap_alfven import _load_profiles, load_spline

REGIONS = (("south", 36), ("belt", 32), ("north", 36))


def flux_balance(rows, *, items=S.ITEMS):
    """Integrate the net current directly in the apex coordinate.

    Map z=t(2-t) to make the polar factor smooth at t=1 for odd
    longitude orders. One apex carries flux of opposite signs
    into the two caps. Closed tubes have no upper endpoint.
    """
    from kompe.constants import EARTH_RADIUS_M

    from experiments.gap_native.igrf_pairing import RM, fields
    from experiments.gap_native.rim_igrf import sheet_factor
    from pynamit.geomagnetism.field_lines import apex_surface
    from pynamit.simulation.electrodynamics import gap_inductance as G

    field, _ = fields(fixed_igrf=True)
    items = S.profiles(True, items)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    t, w = G._unit_gauss(rows)
    z = t * (2 - t)
    dz = 2 * (1 - t) * w
    longitude = np.arange(S.COLUMNS) * 360.0 / S.COLUMNS
    height = (RM + offset) * z**2 / (1 - z**2)
    dh = 2 * (RM + offset) * z * dz / (1 - z**2) ** 2
    _, flux = apex_surface(field, np.repeat(RM + height, S.COLUMNS), np.tile(longitude, rows))
    measure = flux.reshape(rows, -1) * dh[:, None]
    line = sheet_factor(field, S.COLUMNS)
    net = np.zeros(len(items))
    for side, sign in (("south", 1), ("north", -1)):
        net += line @ G.sheet_current_matrix(items, longitude, "sheet_" + side)
        for first in range(0, rows, 16):
            part = slice(first, first + 16)
            rule = dict(tau=z[part], longitude=longitude)
            net += sign * (measure[part].ravel() @ G.fac_rule_matrix(items, rule, side, None))
    return net * (2 * np.pi / S.COLUMNS)


def balance(root, steady):
    """Resolve the flux constraint before projecting either surface."""
    net = flux_balance(128)
    with np.load(steady / "s128-48" / "balance.npz") as data:
        measured = data["measured"]
        original = data["net"]
    errors = np.array(
        [
            np.linalg.norm(v - net) / np.linalg.norm(net)
            for v in (original, measured, flux_balance(96))
        ]
    )
    print("Relative net changes, uniform 64, 128 and polar 96", errors)
    if not max(errors[1:]) < 1e-9:
        raise ArithmeticError("Resolve the current constraint.")
    np.savez(root / "balance", net=net, jacobi=True, errors=errors, local=True, rows=128)


def lower_chart(source, region, degree, i):
    """Recover one of the four charts on the lower sphere."""
    with np.load(source / f"sheet-{i}.npz") as part:
        grid = SphericalGrid(theta=part["theta"], phi=part["phi"])
        x = part["x"]
        modes = I.stream_modes(x, np.full(len(x), region == "belt"), degree)
        area = RI**2 * part["solid_angle"].ravel()
        current = source / f"part-{i}.npy"
        chart = current, modes, part["piola"], part["longitude"], part["error"]
        return grid, area, part["field"], chart


def lower_projection(root, region, magnetic_degree=16):
    """Project both belt halves onto the same rotated harmonics."""
    basis = SHBasis(magnetic_degree, magnetic_degree)
    n = basis.n
    norm = RI**2 * 4 * np.pi * n * (n + 1) / (2 * n + 1)
    source = root / "lower"
    with np.load(source / f"{region}.npz") as sheet:
        degree, order = int(sheet["degree"]), int(sheet["order"])
        count = len(sheet["wind"])
    P = np.zeros((len(n), count))
    for i in {"south": (0,), "belt": (1, 2), "north": (3,)}[region]:
        grid, area, _, chart = lower_chart(source, region, degree, i)
        blocks = W.sheet_blocks(basis, grid, batch=96)
        for rows, smooth, K in I.surface_samples(
            grid, chart, order, F.profiles(region, degree), blocks
        ):
            P += L.projection(smooth, K, area[rows], norm)
        del chart
    with np.load(source / f"{region}.npz") as sheet:
        if sheet["P"].size:
            np.testing.assert_allclose(P, sheet["P"], atol=1e-15, rtol=1e-11)
        np.savez(
            root / f"{region}.npz",
            D=sheet["D"],
            P=P,
            wind=sheet["wind"],
            degree=degree,
            order=order,
        )


def eliminate(base, root, region, degree, order):
    """Keep the shared rim values and the magnetic multiplier."""
    D, f, X, offset = F.region_work(base, region, degree, order, items=S.ITEMS)
    np.savez(root / f"mixed-{region}", D=D, f=f, X=X, offset=offset)


def lower_work(root, magnetic_degree=16, *, items=S.ITEMS):
    """Eliminate regions while retaining the common multiplier."""
    n = len(items) - 1
    mixed = 0
    wind = 0
    for region, _ in REGIONS:
        with np.load(root / f"mixed-{region}.npz") as form:
            mixed = mixed + form["D"]
            wind = wind + form["f"]
    D, f, X, offset = F.lower_equations(mixed, wind, n, magnetic_degree * (magnetic_degree + 2))
    np.savez(root / "reduced", D=D, f=f, X=X, offset=offset)


def restrict_lower(base, root):
    """Replace only the lower work at fixed magnetic coordinates."""
    lower_work(root)
    with np.load(root / "reduced.npz") as reduced:
        replace_lower_work(base, root, reduced["D"], reduced["f"])


def replace_lower_work(base, root, D, f):
    """Use a new ionospheric work and the same magnetic coupling."""
    with np.load(base / "system.npz") as full:
        loss = full["loss"]
        n = len(loss)
        D[:n, :n] += loss
        del loss
        np.savez(
            root / "system",
            D=D,
            f=f,
            **{name: full[name] for name in full.files if name not in ("D", "f")},
        )


def voltage_tests(top, take, order, degree, spline):
    """Return the voltage profiles times physical area in m²."""
    z = top["tau"][take]
    phase = top["longitude"][take]
    f, _ = _load_profiles(1, degree, z, top["branch"][take], spline=spline)
    values = [f[1:]]
    for m in range(1, order + 1):
        meridian = f * (1 - z**2) ** (m / 2)
        values.extend((meridian * np.cos(m * phase), meridian * np.sin(m * phase)))
    area = top["area"][take]
    return np.vstack(values) * area


def voltage_flux(top, basis, order, degree):
    """Pair the mean-free voltage basis with angular harmonics."""
    spline = load_spline(degree)
    size = (2 * order + 1) * (2 * degree - 1) - 1
    flux = np.zeros((size, len(basis.n)), order="F")
    means = np.zeros(size)
    monopole = np.zeros(len(basis.n))
    for take, block in W.sheet_blocks(basis, top["grid"], batch=128, scalar=True):
        area = top["area"][take]
        weighted = voltage_tests(top, take, order, degree, spline)
        flux = dgemm(1.0, weighted, block[2].T, trans_b=1, beta=1.0, c=flux, overwrite_c=1)
        means += weighted.sum(axis=1)
        monopole += area @ block[2]
    return flux - np.outer(means / top["area"].sum(), monopole)


def upper_potentials(K, J, flux):
    """Solve both scaled upper equations with the same factor."""
    scale = np.sqrt(K.diagonal())
    K /= scale[:, None]
    K /= scale
    factor = cho_factor(K.T, overwrite_a=True)
    rhs = np.empty(J.shape, order="F")
    np.divide(J, scale[:, None], out=rhs)
    solution = cho_solve(factor, rhs, overwrite_b=True)
    np.divide(solution, scale[:, None], out=rhs)
    phi = rhs
    psi = -cho_solve(factor, flux / scale[:, None]) / scale[:, None] / T.IMPEDANCE**2
    return phi, psi


def upper_work(root, steady, magnetic_degree=16, voltage_degree=48):
    """Recover both potentials and check the steady resistance."""
    folder = steady / f"s128-{voltage_degree}"
    with np.load(folder / "signed-128-64.npz") as data:
        top = dict(data)
    top["grid"] = SphericalGrid(theta=top["theta"], phi=top["phi"])
    with np.load(folder / "balance.npz") as cfg:
        if not (cfg["jacobi"] and cfg["local"] and cfg["rows"] == 128):
            raise ValueError("Use the signed Jacobi calculation with 128 rows.")
        net = cfg["measured"]
        flux_constraint = cfg["net"]
    with np.load(folder / "surface.npz") as data:
        order, degree = int(data["order"]), int(data["degree"])
        flux = voltage_flux(top, SHBasis(magnetic_degree, magnetic_degree), order, degree)
        K = data["K"]
        J = data["J"]
    phi, psi = upper_potentials(K, J, flux)
    del K, flux, top
    loss = J.T @ phi
    del J
    free = sparse.csr_matrix(O.balanced(flux_constraint))
    with np.load(folder / f"upper-{order}-{degree}.npz") as data:
        expected = data["D"]
        residual = free.T @ loss
        reference = np.linalg.norm(expected)
        for start in range(0, len(expected), 256):
            rows = slice(start, start + 256)
            expected[rows] -= residual[rows] @ free
        error = np.linalg.norm(expected) / reference
        del residual, expected, free
        print("Relative resistance error", error)
        if not error < 1e-11:
            raise ArithmeticError("The upper electric work changed.")
    loss += loss.T
    loss *= 0.5
    np.savez(
        root / "voltage",
        phi=phi,
        psi=psi,
        rows=128,
        order=order,
        degree=degree,
        piece=12,
        net=net,
        loss=loss,
    )


def magnetic_moments(root, steady, magnetic_degree=16, voltage_degree=48):
    """Use the surface divergence for the longitudinal magnetic test."""
    folder = steady / f"s128-{voltage_degree}"
    with np.load(folder / "signed-128-64.npz") as raw:
        top = dict(raw)
    top["grid"] = SphericalGrid(theta=top["theta"], phi=top["phi"])
    with np.load(root / "voltage.npz") as data:
        order, degree = int(data["order"]), int(data["degree"])
        phi, net = data["phi"], data["net"]
    basis = SHBasis(magnetic_degree, magnetic_degree)
    moment, delta = U.charge_moments(
        top, folder / "radial.npy", net, phi, order, degree, 12, basis, 0
    )
    del phi
    print("Relative change of magnetic work", np.linalg.norm(delta) / np.linalg.norm(moment))
    with np.load(root / "voltage.npz") as data:
        np.savez(root / "surface", moment=moment, **data)


def interior(root, magnetic_degree=16):
    """Assemble the volume and lower boundary before adding the load."""
    _, H, inner, outer = I.open_magnetic_terms(root, magnetic_degree, np.arange(len(S.ITEMS)))
    with np.load(root / "balance.npz") as cfg:
        net = cfg["net"]
    with np.load(root / "reduced.npz") as data:
        np.savez(
            root / "interior",
            H=H,
            inner=inner,
            outer=outer,
            free=O.balanced(net),
            net=net,
            D=data["D"],
            f=data["f"],
        )


if __name__ == "__main__":
    mode, target, original, *args = sys.argv[1:]
    root, steady = Path(target), Path(original)
    if mode == "flux":
        balance(root, steady)
    elif mode == "project":
        lower_projection(root, args[0], *map(int, args[1:]))
    elif mode == "eliminate":
        region = args[0]
        eliminate(root, root, region, dict(REGIONS)[region], 20)
    elif mode == "slopes":
        name, degree, order = args
        eliminate(steady, root, name, int(degree), int(order))
    elif mode == "restrict":
        restrict_lower(steady, root)
    elif mode == "work":
        lower_work(root, *map(int, args))
    elif mode == "voltage":
        upper_work(root, steady, *map(int, args))
    elif mode == "moments":
        magnetic_moments(root, steady, *map(int, args))
    elif mode == "interior":
        interior(root, *map(int, args))
    elif mode == "couple":
        V.couple(
            root / "interior.npz",
            steady / "s128-48",
            root / "surface.npz",
            root / "system",
            items=S.ITEMS,
            magnetic_degree=int(args[0]) if args else 16,
        )
    else:
        raise ValueError(mode)
