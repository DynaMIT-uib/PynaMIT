"""Measure missing work on five original, bounded IGRF current pairs.

The central pair is the 250 km control. Its four neighbours were defined
before this solve by displacing the apex height or longitude. Free the
neighbours without fitting the central, 100 km or 500 km circuits.
Adding the centre separately measures its remaining work; its equation
then ceases to be an independent test.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_footprint_work import toroidal_test_load
from current_krylov import physical_directions
from extend_longitude_potentials import write_packet
from green_switch_iteration import (
    _green_work,
    _signed_work,
    green_perimeter_work,
    magnetic_span_step,
)
from kompe import SHBasis
from localized_cap_currents import cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_magnetic_work import bundle_loads
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import read_arrays
from shared_fac_coverage import trial_coordinates
from shared_switch_work import shell_work
from shell_current import shell_current_source


def original_pairs(solution, pr):
    """Locate the five bounded currents in the original equations."""
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"]
    first = native["regular"].shape[1]
    indices = [s["old_indices"].tolist().index(i) for i in range(first, first + 5)]
    return geo, native, tubes[:5], indices, sm


def magnetic_observer_norm(work, rows):
    """Largest voltage on a trial field of unit magnetic norm.

    For a row w and positive physical magnetic form H this is
    sqrt(w H^-1 w.T). Rescale coordinates, not the physical work.
    Leading axes label independent circuits or field components.
    """
    scale = np.sqrt(work.diagonal())
    L = np.linalg.cholesky(work / np.outer(scale, scale))
    dual = solve_triangular(L, (rows / scale).reshape(-1, len(scale)).T, lower=True)
    return np.linalg.norm(dual, axis=0).reshape(rows.shape[:-1])


def projected_pair_work(field, parts, ids, pr):
    """Pair each compact current with the field on its source nodes."""
    b, bm = read_arrays(field, pr, keys=["source_radii", "source_dual"])
    dual = b["source_dual"]  # already includes the radial Green weights
    work = np.zeros((len(ids), dual.shape[-1]))
    seen = []
    for part in parts:
        s, sm = read_arrays(part, pr, keys=["nodes", "radii", "current_indices", "current_df"])
        assert sm["grid_sha256"] == bm["candidate_sha256"]
        assert sm["geometry_sha256"] == bm["geometry_sha256"]
        nodes = s["nodes"]
        np.testing.assert_array_equal(ids, s["current_indices"])
        np.testing.assert_array_equal(b["source_radii"][nodes], s["radii"])
        work += np.einsum("qmi,qmj->ij", s["current_df"], dual[nodes], optimize=True)
        seen.extend(nodes)
    np.testing.assert_array_equal(sorted(seen), np.arange(len(dual)))
    return work, bm


def pair_work_on_trial(k, km, equations, ids, pr, extension):
    """Keep the retained work; integrate only genuinely new fields."""
    direction = extension[0] if extension is not None else None
    C, grid = trial_coordinates(km, equations, pr, direction)
    e, em = read_arrays(
        equations, pr, keys=["poloidal_current_action", "applied", "current_equation_residual"]
    )
    np.testing.assert_array_equal(e["applied"][ids], 0)
    P = e["poloidal_current_action"][ids]
    if extension is not None:
        _, field, folder = extension
        new, bm = projected_pair_work(field, sorted(folder.glob("s*.npz")), ids, pr)
        assert bm["candidate_sha256"] == grid and bm["search_sha256"] == km["response_sha256"]
        assert bm["sha256"] in km["provenance"].values()
        P = np.column_stack((P, new))
    # Check the signed rows on the exact state already audited in full.
    x = k["span_coefficients"][0 if extension is not None else -1]
    replay = (P + k["old_toroidal_action"][ids]) @ x - e["current_equation_residual"][-1, ids]
    return C, P, replay, em


def observer_identity(output, solution, step, equations, observer, *, extension=None):
    """Compare circuit and current work on the whole trial space."""
    pr = {}
    _, _, _, ids, sm = original_pairs(solution, pr)
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "paths",
            "poloidal_work",
            "toroidal_work",
            "old_toroidal_action",
            "basis_poloidal_V",
            "basis_toroidal_V",
            "span_coefficients",
        ],
    )
    C, pair_P, replay, em = pair_work_on_trial(k, km, equations, ids, pr, extension)
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    c, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
    )
    o, om = read_arrays(observer, pr, keys=["cases", "old_source_V", "fine_source_V"])
    assert km["sources_sha256"] == om["sources_sha256"]
    assert sm["sha256"] == om["solution_sha256"] == km["solution_sha256"]
    assert cm["geometry_sha256"] == km["geometry_sha256"] == sm["geometry_sha256"]
    assert pm["sha256"] == sm["baseline_sha256"]
    assert pm["provenance"][pm["difference_work"]["coordinates"]] == cm["sha256"]
    i = ids[0]
    assert i not in c["replaced"]
    physical = sm["voltage_unit"] * np.stack([pair_P[0], k["old_toroidal_action"][i]])
    n = em["original_current_count"]
    patches = physical_directions(C[:n], c)
    geographic = (
        np.stack([_signed_work(row, patches) for row in o["old_source_V"]])
        + o["fine_source_V"] @ C[n:]
    )
    paths = [k["paths"].tolist().index(p) for p in o["cases"][:, 0]]
    native = np.stack((k["basis_poloidal_V"][paths], k["basis_toroidal_V"][paths]), axis=1)
    centre = np.flatnonzero(o["cases"][:, 0] == 0).item()
    H = k["poloidal_work"] + k["toroidal_work"]

    # Sum before taking the norm: both fields share the same current.
    def norms(rows):
        return magnetic_observer_norm(
            H, np.concatenate((rows, rows.sum(axis=-2, keepdims=True)), axis=-2)
        )

    write_packet(
        output,
        dict(
            cases=o["cases"],
            work_V=physical,
            native_V=native,
            geographic_V=geographic,
            work_norm=norms(physical),
            native_norm=norms(native),
            native_minus_work_norm=norms(native[centre] - physical),
            geographic_minus_work_norm=norms(geographic[centre] - physical),
            geographic_minus_native_norm=norms(geographic - native),
            original_current_replay_V=sm["voltage_unit"] * replay,
        ),
        dict(
            scope=observer_identity.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            observer_sha256=om["sha256"],
            norm_components=["poloidal", "toroidal", "signed total"],
            norm="absolute dual of the complete physical magnetic work on the retained trial; not a pointwise relative error",
            provenance=pr,
        ),
        source=__file__,
    )


def spectra(output, solution, grid, interval):
    """Project five traced pairs on the actual Green source nodes."""
    pr = {}
    geo, _, tubes, indices, sm = original_pairs(solution, pr)
    k, km = read_arrays(grid, pr, keys=["source_radii", "degree", "order"])
    assert km["solution_sha256"] == sm["sha256"]
    ell = k["degree"]
    sh = SHBasis(int(max(ell)), int(max(ell)), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, ell)
    np.testing.assert_array_equal(sh.m, k["order"])
    lo, hi = interval
    if not 0 <= lo < hi <= len(k["source_radii"]):
        raise ValueError("Select a nonempty range of Green source nodes.")
    radii = k["source_radii"][lo:hi]
    J = np.zeros((len(radii), len(ell), len(tubes)))
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    for j, r in enumerate(radii):
        for i, tube in enumerate(tubes):
            for x, line, _ in tube.shell_crossings(geo, r, 96):
                moment = source_pairings(x, sh, line[..., None], vector=True, method="ducc")
                J[j, :, i] += moment[1, :, 0] / (r**2 * norm)
    write_packet(
        output,
        dict(nodes=np.arange(lo, hi), radii=radii, current_df=J, current_indices=indices),
        dict(grid_sha256=km["sha256"], geometry_sha256=sm["geometry_sha256"], provenance=pr),
        source=__file__,
    )


def perimeter_geometry(solution, step, pr):
    """Use the same physical footprints and ordering as the parent."""
    k, km = read_arrays(step, pr, keys=["paths"])
    a, am = read_arrays(
        solution.parent / "bisected-apex-poloidal-traces-20261126.npz",
        pr,
        keys=["paths", "endpoints"],
    )
    assert am["geometry_sha256"] == km["geometry_sha256"]
    ends = a["endpoints"][[a["paths"].tolist().index(j) for j in k["paths"]]]
    return k["paths"], ends, km


def poloidal(output, solution, grid, step, parts):
    """Measure poloidal work independently by source and by volume."""
    pr = {}
    geo, _, _, indices, sm = original_pairs(solution, pr)
    paths, ends, km = perimeter_geometry(solution, step, pr)
    x, xm = read_arrays(
        grid, pr, keys=["degree", "order", "offsets", "source_radii", "radial_edges"]
    )
    assert km["solution_sha256"] == xm["solution_sha256"] == sm["sha256"]
    rr = x["source_radii"]
    J = np.empty((len(rr), len(x["degree"]), len(indices)))
    nodes = []
    for part in parts:
        f, fm = read_arrays(part, pr)
        assert fm["grid_sha256"] == xm["sha256"]
        np.testing.assert_array_equal(indices, f["current_indices"])
        np.testing.assert_array_equal(rr[f["nodes"]], f["radii"])
        nodes.extend(f["nodes"])
        J[f["nodes"]] = f["current_df"]
    np.testing.assert_array_equal(sorted(nodes), np.arange(len(rr)))
    sources = np.split(J, x["offsets"][1:-1])
    P, V, _ = _green_work(x["radial_edges"], x["degree"], sources, keep_dual=False)
    L = int(max(x["degree"]))
    sh = SHBasis(L, L, legendre_method="scipy")
    perimeter = green_perimeter_work(geo, sh, ends, x["radial_edges"], rr, sources)
    write_packet(
        output,
        dict(
            work=P.sum(0),
            volume_work=V.sum(0),
            work_by_degree=P,
            perimeter_work=perimeter,
            current_indices=indices,
            paths=paths,
        ),
        dict(
            component="poloidal",
            grid_sha256=xm["sha256"],
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(output, solution, reference, step, interval):
    """Integrate shell source, volume and unfitted perimeter work."""
    pr = {}
    geo, native, tubes, indices, sm = original_pairs(solution, pr)
    paths, ends, km = perimeter_geometry(solution, step, pr)
    a, am = read_arrays(reference, pr, keys=["radii", "weights"])
    assert km["radial_sha256"] == am["sha256"] and km["solution_sha256"] == sm["sha256"]
    rule = km["rule"]
    lo, hi = interval
    if not 0 <= lo < hi <= len(a["radii"]):
        raise ValueError("Select a nonempty range of radial shells.")
    ends = ends.reshape(-1, 4)
    phase = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in ends]
    )
    T = np.zeros((len(tubes), len(tubes)))
    V = np.zeros_like(T)
    L = np.zeros((len(paths), len(tubes)))
    top = max(b.apex + b.du for b in tubes)
    for i in range(lo, hi):
        r, weight = a["radii"][i], a["weights"][i]
        if r >= top:  # No pair crosses this sphere.
            continue
        form = shell_current_source(geo, native, r, rule).form
        loads = bundle_loads(form, r, tubes)
        tests = toroidal_test_load(form, r, ends, phase, rule[-1])
        _, work, volume, perimeter = shell_work(form, loads, tests)
        T += weight * work
        V += weight * volume
        L += weight * perimeter
    write_packet(
        output,
        dict(
            work=T,
            volume_work=V,
            perimeter_work=L,
            shells=np.arange(lo, hi),
            current_indices=indices,
            paths=paths,
        ),
        dict(
            component="toroidal",
            rule=rule,
            radial_sha256=am["sha256"],
            total_shells=len(a["radii"]),
            solution_sha256=sm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(output, solution, step, equations, poloidal_form, toroidal_parts, *, extension=None):
    """Free the four neighbours, then also free the central control."""
    pr = {}
    k, km = read_arrays(step, pr)
    _, sm = read_arrays(solution, pr, keys=[])
    _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert sm["sha256"] == km["solution_sha256"]
    assert parent["sha256"] == sm["baseline_sha256"]
    c, _ = read_arrays(
        Path(parent["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
    )
    p, pm = read_arrays(poloidal_form, pr)
    ids = p["current_indices"]
    C, Pcross, replay, em = pair_work_on_trial(k, km, equations, ids, pr, extension)
    assert pm["grid_sha256"] == em["candidate_sha256"] and pm["solution_sha256"] == sm["sha256"]
    np.testing.assert_array_equal(p["paths"], k["paths"])
    assert not np.intersect1d(ids, c["replaced"]).size  # These are the physical unit currents.
    seen = []
    T = np.zeros_like(p["work"])
    V = np.zeros_like(T)
    L = np.zeros_like(p["perimeter_work"])
    for part in toroidal_parts:
        t, tm = read_arrays(part, pr)
        assert tm["rule"] == km["rule"] and tm["radial_sha256"] == km["radial_sha256"]
        assert tm["solution_sha256"] == sm["sha256"]
        np.testing.assert_array_equal(t["current_indices"], ids)
        np.testing.assert_array_equal(t["paths"], k["paths"])
        T += t["work"]
        V += t["volume_work"]
        L += t["perimeter_work"]
        seen.extend(t["shells"])
    if not seen or sorted(seen) != list(range(tm["total_shells"])):
        raise ValueError("Cover every physical radial shell exactly once.")

    # Work with every retained field, including sheets and free FACs.
    # No geographic voltage enters the equations.
    Tcross = k["old_toroidal_action"][ids]
    P = np.block([[k["poloidal_work"], Pcross.T], [Pcross, p["work"]]])
    H = P + np.block([[k["toroidal_work"], Tcross.T], [Tcross, T]])
    n = len(k["upper_work"])
    upper = np.pad(k["upper_work"], ((0, len(ids)), (0, 0)))
    previous = np.pad(k["span_coefficients"][-1], ((0, len(ids)), (0, 0)))
    states = [previous]
    for included in (np.r_[:n, n + 1 : len(H)], np.arange(len(H))):
        X = np.zeros_like(previous)
        X[included] = magnetic_span_step(H[np.ix_(included, included)], upper[included])
        states.append(X)
    states = np.stack(states)
    changes = states - previous
    nold = em["original_current_count"]
    old = []
    for change in changes:
        delta = physical_directions(C[:nold] @ change[:n], c)
        delta[ids] += change[n:]
        old.append(k["old_physical_currents"][-1] + delta)
    fine = k["fine_coefficients"][-1] + C[nold:] @ changes[:, :n]
    rows = upper + H @ states
    unit = sm["voltage_unit"]
    native_p = np.column_stack((k["basis_poloidal_V"], unit * p["perimeter_work"]))
    native_t = np.column_stack((k["basis_toroidal_V"], unit * L))
    # Conditional work after the old currents equilibrate. The gain
    # bounds the missing squared rate norm from below in a larger
    # compatible Galerkin space; it does not bound any loop voltage.
    self_work = H[n:, n:] + H[n:, :n] @ magnetic_span_step(H[:n, :n], H[:n, n:])
    write_packet(
        output,
        dict(
            drives=k["drives"],
            paths=k["paths"],
            current_indices=ids,
            span_coefficients=states,
            old_physical_currents=np.stack(old),
            fine_coefficients=fine,
            residual_V=unit * rows[:, n:],
            projected_current_equations=rows,
            parent_current_replay_V=unit * replay,
            native_poloidal_V=native_p @ states,
            native_toroidal_V=native_t @ states,
            source_self_work=p["work"] + T,
            volume_self_work=p["volume_work"] + V,
            conditional_self_work=self_work,
            magnetic_work=states.swapaxes(1, 2) @ H @ states,
            missing_magnetic_work=changes.swapaxes(1, 2) @ H @ changes,
        ),
        dict(
            scope=compare.__doc__,
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            sources_sha256=km["sources_sha256"],
            geometry_sha256=km["geometry_sha256"],
            trial_order=["parent", "four displaced pairs", "central and displaced pairs"],
            full_equations_replay_step_sha256=em["step_sha256"],
            rule=km["rule"],
            radial_sha256=km["radial_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(required=True)
    for fn, names in (
        (observer_identity, "output solution step equations observer"),
        (spectra, "output solution grid"),
        (poloidal, "output solution grid step"),
        (toroidal, "output solution reference step"),
        (compare, "output solution step equations poloidal_form"),
    ):
        a = actions.add_parser(fn.__name__, help=fn.__doc__)
        for name in names.split():
            a.add_argument(name, type=Path)
        if fn is poloidal:
            a.add_argument("parts", type=Path, nargs="+")
        elif fn is compare:
            a.add_argument("toroidal_parts", type=Path, nargs="+")
        elif fn in (spectra, toroidal):
            a.add_argument("--interval", type=int, nargs=2, required=True)
        if fn in (compare, observer_identity):
            a.add_argument(
                "--extension",
                nargs=3,
                type=Path,
                metavar=("DIRECTIONS", "GREEN_FIELD", "PAIR_SPECTRA"),
                help="With parent equations, integrate the new directions on the stored compact-current sources.",
            )
        a.set_defaults(function=fn)
    args = vars(p.parse_args())
    args.pop("function")(**args)
