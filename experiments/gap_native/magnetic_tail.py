"""Extend the IGRF winds above degree 20 at fixed current spaces.

The toroidal energy is independent of poloidal truncation. Keep
the balanced inductance through degree 20, reconstruct the two
traces on every shell and add only the missing poloidal work.
Reintegrate both boundary projections through degree 28.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy import sparse

from experiments.gap_native import common_flux, local_voltage, lower_igrf, order_study, rim_igrf
from experiments.gap_native import separatrix_refinement as F
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.cap_extension import CAP, COUNT, ITEMS, MAGNETIC
from experiments.gap_native.igrf_pairing import RI, RM
from pynamit.simulation.electrodynamics import gap_inductance as G

MAXIMUM = 28


def surface_weights(rule, degree, ri, rm):
    """Evaluate the two radial Green functions at the boundaries.

    The input moments are volume currents in A/m². Include r²
    in both weights so the result is a poloidal scalar in T m.
    """
    r = rule["radius"][:, None]
    weight = rule["weight"][:, None] * r**2 * MU0 / (2 * degree + 1)
    inner = weight / r * (ri / r) ** degree
    outer = weight / rm * (r / rm) ** degree
    return inner, outer


def shell_sources(root):
    """Store only the high-degree source columns for the pairing."""
    degree = SHBasis(MAXIMUM, MAXIMUM).n
    keep = degree <= MAGNETIC
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    low, high = surface_weights(rule, degree[keep], RI, RM)
    inner = np.zeros((len(ITEMS), len(degree)))
    outer = np.zeros_like(inner)
    shells = common_flux.sources(root / "chart", 48, 224, 0, cap_profile=S.jacobi_profile, cap=CAP)
    for i, (a, b, source) in enumerate(zip(low, high, shells, strict=True)):
        inner[:, keep] += source[:, keep] * a
        outer[:, keep] += source[:, keep] * b
        np.save(root / f"source-{i}", np.asfortranarray(source[:, ~keep]))
        if i % 16 == 15:
            print(i + 1, "shells")
    np.savez(root / f"traces-{MAGNETIC}", inner=inner, outer=outer)
    # The retained energy is restored on the balanced space.
    np.save(root / f"magnetic-{MAGNETIC}", np.zeros((len(ITEMS), len(ITEMS))))


def retained_energy(reference, outer, free):
    """Remove the degree-20 return before adding the full return.

    Only the FAC-FAC block needs the old energy. Every mutual
    with a lower harmonic follows directly from its inner trace.
    """
    ell = SHBasis(MAGNETIC, MAGNETIC).n
    with np.load(reference / "surface.npz") as old:
        moment = free.T @ old["moment"]
    work, _ = G.gap_upper_sheet_work(ell, 4 * np.pi / (2 * ell + 1), free.T @ outer, moment, RM)
    with np.load(reference / "n20" / "system.npz") as old:
        return old["H"][:COUNT, :COUNT] - work


def interior(root, reference, n, *, original=None):
    """Include new harmonic pairs and keep both Hall couplings."""
    folder = root / f"n{n}"
    folder.mkdir(exist_ok=True)
    with np.load(root / "balance.npz") as data:
        net = data["net"]
    free = order_study.balanced(net)
    balanced = sparse.csr_matrix(free)
    # Remove the original upper return with the very same FAC
    # trace that was used to form it, even on a refined grid.
    with np.load((root if original is None else original) / "traces.npz") as traces:
        low = SHBasis(MAXIMUM, MAXIMUM).n <= MAGNETIC
        base = retained_energy(reference, traces["outer"][:, low], balanced)
    keep, H, inner, outer = lower_igrf.open_magnetic_terms(root, n, np.arange(len(ITEMS)))
    Q = sparse.block_diag((balanced, sparse.eye(len(keep))), format="csr")
    work = np.empty((Q.shape[1], Q.shape[1]))
    tests = Q.T.tocsr()
    for start in range(0, len(work), 128):
        rows = slice(start, start + 128)
        work[rows] = (tests[rows] @ H) @ Q
    del H
    work[:COUNT, :COUNT] += base
    np.savez(folder / "interior", balanced_H=work, inner=inner, outer=outer, net=net, free=free)


def lower(root, n):
    """Set the missing harmonic voltages to zero before inversion.

    Forming all 840 voltage multipliers first and eliminating
    their higher current moments afterwards amplifies roundoff.
    Retain every current slope and select only the test voltages.
    """
    folder = root / f"n{n}"
    keep = np.flatnonzero(SHBasis(MAXIMUM, MAXIMUM).n <= n)
    for region in ("south", "belt", "north"):
        with np.load(root / f"mixed-{region}.npz") as part:
            if region == "south":
                f = part["f"]
                mixed = part["D"]
            else:
                f += part["f"]
                mixed += part["D"]
    shared = len(f) - MAXIMUM * (MAXIMUM + 2)
    linked = np.r_[:shared, shared + keep]
    mixed = mixed[np.ix_(linked, linked)]
    voltage = mixed[COUNT:, COUNT:]
    scale = np.sqrt(voltage.diagonal())
    condition = np.linalg.cond(voltage / np.outer(scale, scale))
    print("Scaled edge and voltage condition", condition)
    D, f, X, offset = F.lower_equations(mixed, f[linked], COUNT, len(keep))
    np.savez(
        folder / "reduced",
        D=D,
        f=f,
        X=X,
        offset=offset,
        keep=keep,
        linked=linked,
        full_size=shared + MAXIMUM * (MAXIMUM + 2),
        condition=condition,
    )


def measure(root, n, p, reference, *, order=S.ALIGNED):
    """Reconstruct currents, work and the two voltage diagnostics."""
    from experiments.gap_native import changing_report as R
    from experiments.gap_native.cap_bands import restore_currents

    folder = root / f"n{n}"
    with np.load(root / "balance.npz") as data:
        net = data["net"]
    with (
        np.load(folder / "system.npz") as system,
        np.load(folder / f"wind-{order}-{p}.npz") as wind,
    ):
        with np.load(reference / "check/wind-20-16-48-12.npz") as ref:
            report = R.upper_laws(wind, ref, order)
        report["initial"] = json.loads((folder / f"initial-{p}.json").read_text())
        amplitude = restore_currents(net, int(system["pivot"]), wind["free"])
        x = np.vstack((wind["free"], wind["magnetic"]))
        sheets, power = R.recover(
            root / "lower",
            folder,
            x,
            wind["rate"],
            system,
            regions=(("south", 48), ("belt", 32), ("north", 48)),
            order=MAXIMUM,
        )
        report["power"] = power
        potential_rate = system["inner"].T @ wind["rate"]
        np.savez(
            folder / f"sheets-{p}", amplitude=amplitude, potential_rate=potential_rate, **sheets
        )
    print("relative", report["relative"], "power", power["cap_MW"])
    with np.load(folder / "reduced.npz") as load:
        report["lower_condition"] = float(load["condition"])
    (folder / f"laws-{p}.json").write_text(json.dumps(report, allow_nan=False) + "\n")


def compare_control(root, reference):
    """Check magnetic work and upper maps at their original degree.

    D and f include the revised lower sheet. Record their changes
    separately since the lower longitude order increases from 20 to 28.
    """
    target = Path("n20/system.npz")
    errors = {}
    with np.load(root / target) as new, np.load(reference / target) as old:
        for key in old.files:
            a, b = old[key], new[key]
            if key == "mismatch":
                continue
            if not a.ndim or np.linalg.norm(a) == 0:
                np.testing.assert_array_equal(a, b)
                continue
            difference = np.linalg.norm(b - a) / np.linalg.norm(a)
            print(key, difference)
            errors[key] = float(difference)
    if max(v for k, v in errors.items() if k not in ("D", "f")) > 1e-8:
        raise ArithmeticError("The shared degree-20 magnetic or upper operators changed.")
    (root / "upper-control.json").write_text(json.dumps(errors, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, directory, *args = sys.argv[1:]
    root = Path(directory)
    if stage == "sources":
        shell_sources(root)
    elif stage == "pair":
        rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
        first, last = map(int, args)
        rim_igrf.integrate_sources(
            root, MAXIMUM, len(ITEMS), rule, first, last, source_min=MAGNETIC + 1
        )
    elif stage == "geometry":
        F.geometry(
            root,
            root / args[0],
            112,
            80,
            items=S.profiles(True, ITEMS),
            polar=True,
            balance="balance.npz",
            store_parts=tuple(map(int, args[1:])),
        )
    elif stage == "integrate":
        region, i, part = args
        F.integrate(
            root,
            root / region,
            32 if region == "belt" else 48,
            int(i),
            maximum_order=MAXIMUM,
            magnetic_degree=MAXIMUM,
            balance="balance.npz",
            piece=int(part),
            pieces=8,
        )
    elif stage == "closed":
        from experiments.gap_native import wind_modes

        wind_modes.wind(root / f"n{MAXIMUM}", CAP, CAP, closed_count=int(args[0]))
    elif stage == "initial":
        from experiments.gap_native import longitude_response

        n, p = map(int, args[:2])
        count = int(args[2]) if len(args) >= 3 else 8
        order = int(args[3]) if len(args) == 4 else S.ALIGNED
        folder = root / f"n{n}"
        with np.load(folder / "system.npz") as system:
            initial = longitude_response.initial(
                system, p, maximum=CAP, closed_count=count, order=order
            )
        (folder / f"initial-{p}.json").write_text(json.dumps(initial, allow_nan=False) + "\n")
    elif stage == "measure":
        order = int(args[3]) if len(args) == 4 else S.ALIGNED
        measure(root, int(args[0]), int(args[1]), Path(args[2]), order=order)
    elif stage == "slopes":
        region = args[0]
        degree = 32 if region == "belt" else 48
        D, f, X, offset = F.region_work(root / region, region, degree, MAXIMUM, items=ITEMS)
        np.savez(root / f"mixed-{region}", D=D, f=f, X=X, offset=offset)
    elif stage == "interior":
        interior(root, Path(args[0]), int(args[1]))
    elif stage == "lower":
        lower(root, int(args[0]))
    elif stage == "couple":
        n = int(args[0])
        folder = root / f"n{n}"
        local_voltage.couple(
            folder / "interior.npz",
            root / "s128-60",
            root / "surface.npz",
            folder / "system",
            items=ITEMS,
            magnetic_degree=n,
            lower_file=folder / "reduced.npz",
        )
    elif stage == "check":
        compare_control(root, Path(args[0]))
    else:
        raise ValueError(stage)
