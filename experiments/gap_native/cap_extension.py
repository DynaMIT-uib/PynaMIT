"""Enrich both open caps of the IGRF wind problem independently of B.

Use the same closed tubes, line currents, flux constraint, lower
stream and upper voltage space as in the order-12 calculation.
The cap profiles through degree 28 span a nested control problem.
Only the additional profiles need new upper source projections.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from scipy import sparse

from experiments.gap_native import cap_product, common_flux, local_voltage, lower_igrf, order_study
from experiments.gap_native import changing_boundaries as B
from experiments.gap_native import rim_igrf as U
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.igrf_pairing import RI, RM
from experiments.gap_native.magnetic_resolution import unlinked
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import load_spline
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items

CAP = 40
ITEMS = gap_current_items(S.ALIGNED, 8, CAP)
OLD = np.array([i for i, (_, k, _, _) in enumerate(ITEMS) if k <= S.CAP])
EXTRA = np.setdiff1d(np.arange(len(ITEMS)), OLD)
MAGNETIC = 20
COUNT = len(ITEMS) - 1


def toroidal(reference, root):
    """Integrate the cusp and test the common 1,700-current block."""
    if [ITEMS[i] for i in OLD] != S.ITEMS:
        raise ValueError("Incompatible order of retained currents.")
    with np.load(root / "tor-80-48.npz") as data:
        if int(data["done"]) != 48:
            raise ValueError("Complete the magnetic shells first.")
        H = data["work"]
    H += cap_product.integrate(80, 48, items=ITEMS)
    prior = np.load(reference / "l48" / "tor.npy")
    scale = np.sqrt(prior.diagonal())
    error = np.max(abs(H[np.ix_(OLD, OLD)] - prior) / scale[:, None] / scale)
    print("Toroidal work change", error)
    if not error < 1e-10:
        raise ArithmeticError("The toroidal work of the previous currents changed.")
    np.save(root / "tor", H)
    return float(error)


def sources(base, root):
    """Project the extended currents on all 144 poloidal shells."""
    shells = common_flux.sources(root / "chart", 48, 224, 0, cap_profile=S.jacobi_profile, cap=CAP)
    degree = SHBasis(MAGNETIC, MAGNETIC).n
    keep = np.flatnonzero(degree <= 16)
    errors = []
    for i, source in enumerate(shells):
        previous = np.load(base / f"source-{i}.npy")
        error = np.linalg.norm(source[np.ix_(OLD, keep)] - previous) / np.linalg.norm(previous)
        errors.append(error)
        # The Green solve reads a few harmonic columns per shell.
        np.save(root / f"source-{i}", np.asfortranarray(source))
    if len(errors) != 144 or not max(errors) < 1e-11:
        raise ArithmeticError("Check the retained field-aligned currents.")
    print("Largest change of shared volume moments", max(errors))
    return float(max(errors))


def balance(base, root):
    """Check the signed net flux before reducing either sheet."""
    net = B.flux_balance(128, items=ITEMS)
    previous = B.flux_balance(96, items=ITEMS)
    with np.load(base / "balance.npz") as data:
        old = data["net"]
    errors = dict(
        rows=float(np.linalg.norm(net - previous) / np.linalg.norm(net)),
        nested=float(np.linalg.norm(net[OLD] - old) / np.linalg.norm(old)),
    )
    print("Net current", errors)
    if max(errors.values()) > 1e-9:
        raise ArithmeticError("Resolve the polar net flux.")
    np.savez(root / "balance", net=net, jacobi=True)
    return errors


def upper_sources(steady, root):
    """Add the new cap currents to the voltage tests on the sphere."""
    folder = root / "s128-48"
    with np.load(folder / "signed-128-64.npz") as load:
        top = dict(load)
    with np.load(folder / "balance.npz") as config:
        net = config["measured"]
    with np.load(steady / "s128-48" / "surface.npz") as old:
        order, degree = int(old["order"]), int(old["degree"])
        J = np.empty((len(old["J"]), len(ITEMS)))
        J[:, OLD] = old["J"]
    spline = load_spline(degree)
    area = top["area"]
    if np.any(top["sheet_current"][EXTRA]):
        raise ArithmeticError("New cap profiles must have no line current.")
    jr = np.load(folder / "radial.npy", mmap_mode="r")
    added = np.zeros((len(J), len(EXTRA)))
    for start in range(0, len(area), 128):
        take = slice(start, start + 128)
        test = B.voltage_tests(top, take, order, degree, spline)
        added += test @ (jr[take][:, EXTRA] - net[EXTRA] / area.sum())
    J[:, EXTRA] = added
    del jr, added
    np.save(root / "upper-sources", J)


def upper_work(base, root, steady):
    """Retain both the upper self field and the induced circulation."""
    with np.load(root / "s128-48" / "signed-128-64.npz") as load:
        top = dict(load)
    top["grid"] = SphericalGrid(theta=top["theta"], phi=top["phi"])
    with np.load(root / "s128-48" / "balance.npz") as load:
        net = load["measured"]
    with np.load(steady / "s128-48" / "surface.npz") as old:
        order, degree = int(old["order"]), int(old["degree"])
        flux = B.voltage_flux(top, SHBasis(MAGNETIC, MAGNETIC), order, degree)
        K = old["K"]
    J = np.load(root / "upper-sources.npy")
    phi, psi = B.upper_potentials(K, J, flux)
    del K, flux
    loss = J.T @ phi
    del J
    with np.load(base / "surface.npz") as old:
        error = np.linalg.norm(phi[:, OLD] - old["phi"]) / np.linalg.norm(old["phi"])
    print("Retained voltages", error)
    if not error < 1e-10:
        raise ArithmeticError("Resolve the shared upper resistance.")
    np.savez(
        root / "voltage",
        phi=phi,
        psi=psi,
        loss=(loss + loss.T) / 2,
        order=order,
        degree=degree,
        rows=128,
        piece=12,
        net=net,
    )
    return float(error)


def interior(root, n):
    """Assemble the common lower work at magnetic degree n."""
    folder = root / f"n{n}"
    folder.mkdir(exist_ok=True)
    keep, H, inner, outer = lower_igrf.open_magnetic_terms(root, n, np.arange(len(ITEMS)))
    with np.load(root / "balance.npz") as load:
        net = load["net"]
    with np.load(root / "reduced.npz") as load:
        D, f = load["D"], load["f"]
    if n < MAGNETIC:
        linked = np.r_[:COUNT, COUNT + keep]
        D, f, lift = unlinked(D, f, linked)
        np.savez(folder / "lift", keep=keep, **lift)
    np.savez(
        folder / "interior",
        H=H,
        inner=inner,
        outer=outer,
        D=D,
        f=f,
        net=net,
        free=order_study.balanced(net),
    )


def replace_upper(root, n):
    """Remove the old upper sheet on the balanced degree-n space.

    The degree-20 archive retains both interior field traces. At
    degree 16 the old balanced inductance includes the return.
    Subtract its mutual and self work before changing the voltage
    space. Check that adding it back recovers the inner field.
    """
    folder = root / "upper60" / f"n{n}"
    prior = root / "fine" / f"n{n}"
    basis = SHBasis(n, n)
    ell = basis.n
    full = SHBasis(MAGNETIC, MAGNETIC)
    keep = np.flatnonzero(full.n <= n)
    if not (np.array_equal(full.n[keep], ell) and np.array_equal(full.m[keep], basis.m)):
        raise ValueError("Incompatible harmonic order.")
    indices = np.r_[: len(ITEMS), len(ITEMS) + keep]
    interior_file = root / f"n{MAGNETIC}" / "interior.npz"
    with np.load(interior_file) as data:
        free, net = data["free"], data["net"]
        inner = data["inner"][np.ix_(indices, keep)]
        outer = data["outer"][np.ix_(indices, keep)]
    Q = sparse.block_diag((sparse.csr_matrix(free), sparse.eye(len(ell))), format="csr")
    moments = np.zeros_like(outer)
    with np.load(root / "surface.npz") as old:
        moments[: len(ITEMS)] = old["moment"][:, keep]
    work, delta = G.gap_upper_sheet_work(ell, 4 * np.pi / (2 * ell + 1), outer, moments, RM)
    with np.load(prior / "system.npz") as system:
        reconstructed = Q.T @ (inner + delta * (RI / RM) ** ell)
        expected = system["inner"]
        error = np.linalg.norm(reconstructed - expected) / np.linalg.norm(expected)
        if not error < 1e-13:
            raise ArithmeticError("The old upper current does not recover the interior field.")
        H = system["H"]
    H -= (Q.T @ work) @ Q
    del work
    if n == MAGNETIC:
        with np.load(interior_file) as data:
            reference = (Q.T @ data["H"]) @ Q
        change = np.linalg.norm(H - reference) / np.linalg.norm(reference)
        print("Relative interior work error", change)
        if not change < 1e-13:
            raise ArithmeticError("Removing the old upper sheet changed the interior work.")
        return dict(inner=float(error), work=float(change))
    with np.load(root / "fine" / "reduced.npz") as data:
        linked = np.r_[:COUNT, COUNT + keep]
        D, f, lift = unlinked(data["D"], data["f"], linked)
    np.savez(folder / "lift", keep=keep, **lift)
    np.savez(
        folder / "interior", balanced_H=H, inner=inner, outer=outer, net=net, free=free, D=D, f=f
    )
    return dict(inner=float(error))


if __name__ == "__main__":
    stage, original, output, *args = sys.argv[1:]
    base, root = Path(original), Path(output)
    if stage == "toroidal":
        report = toroidal(Path(args[0]), root)
    elif stage == "sources":
        report = sources(base, root)
    elif stage == "integrate":
        first, last = map(int, args)
        rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
        U.integrate_sources(
            root, MAGNETIC, len(ITEMS), rule, first, last, toroidal=root / "tor.npy"
        )
    elif stage == "balance":
        report = balance(base, root)
    elif stage == "lower":
        F.geometry(
            root,
            root / "lower",
            112,
            56,
            items=S.profiles(True, ITEMS),
            polar=True,
            balance="balance.npz",
        )
    elif stage == "sheet":
        i = int(args[0])
        cap = int(args[1]) if len(args) > 1 else 36
        F.integrate(
            root,
            root / "lower",
            32 if i in (1, 2) else cap,
            i,
            maximum_order=20,
            magnetic_degree=MAGNETIC,
            balance="balance.npz",
            piece=int(args[2]) if len(args) > 2 else 0,
            pieces=4 if len(args) > 2 else 1,
        )
    elif stage == "slopes":
        region = args[0]
        degree = int(args[1]) if len(args) > 1 else dict(B.REGIONS)[region]
        D, f, X, offset = F.region_work(root / "lower", region, degree, 20, items=ITEMS)
        np.savez(root / f"mixed-{region}", D=D, f=f, X=X, offset=offset)
    elif stage == "reduce":
        B.lower_work(root, MAGNETIC, items=ITEMS)
    elif stage == "top":
        S.local_grid(root / "s128-48", 128, currents=ITEMS)
    elif stage == "load":
        upper_sources(Path(args[0]), root)
    elif stage == "voltage":
        report = upper_work(base, root, Path(args[0]))
    elif stage == "moments":
        B.magnetic_moments(root, root, MAGNETIC)
    elif stage == "interior":
        interior(root, int(args[0]))
    elif stage == "replace":
        n = int(args[0])
        errors = replace_upper(root, n)
        (root / f"replace-{n}.json").write_text(json.dumps(errors, allow_nan=False) + "\n")
    elif stage == "couple":
        n = int(args[0])
        folder = root / f"n{n}"
        upper_degree = int(args[1]) if len(args) > 1 else 48
        local_voltage.couple(
            folder / "interior.npz",
            root / f"s128-{upper_degree}",
            root / "surface.npz",
            folder / "system",
            items=ITEMS,
            magnetic_degree=n,
            lower_file=root / "reduced.npz" if n == 20 else None,
        )
    else:
        raise ValueError(stage)
    if stage in ("toroidal", "sources", "balance", "voltage"):
        (root / f"{stage}.json").write_text(json.dumps(report, allow_nan=False) + "\n")
