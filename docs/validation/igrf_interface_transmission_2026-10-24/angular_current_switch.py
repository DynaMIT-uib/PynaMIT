"""Magnetic work of a matched longitude extension of the IGRF switch.

A new balanced FAC has no upper-boundary drive, but it tests *both*
magnetic fields. Evaluate its self energy and mutual work on the
unchanged radial trial. The toroidal field must include the new phases:
work on an old rate is a residual of a new equation, not a re-solve.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from apex_height_energy import load_columns
from apex_height_work import (
    angular_band_factors,
    current_work_rows,
    height_profiles,
    phase_indices,
)
from apex_patch_work import combined_parent_load, local_shell_loads, parent_shell_loads
from closed_footprint_work import toroidal_test_load
from common_poloidal_field import field_work
from experiments.igrf.closed_tube_currents import _meridian_source_integrals
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources
from scipy.linalg.blas import dsyrk
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source
from solved_circuit_work import difference_coordinates


def poloidal_field_work(loads, degrees, radial_stiffness, radial_mass):
    """Replace the weak loads by work-dual fields and return their Gram.

    The radial operator for harmonic l is K = K_r + l(l+1) M_r.
    With K = L L.T the energy is a squared field norm, not a
    difference between two nearly equal mutuals.
    """
    count = loads.shape[-1]
    gram = np.zeros((count, count))
    for ell in np.unique(degrees):
        take = degrees == ell
        N = ell * (ell + 1)
        weight = 4 * np.pi * N / (2 * ell + 1)
        block = loads[:, take]
        field, norm = field_work(radial_stiffness + N * radial_mass, block.reshape(len(block), -1))
        norm = norm.reshape(-1, count)
        gram += weight * (norm.T @ norm)
        loads[:, take] = weight * field.reshape(block.shape)
    return gram


def poloidal(folder, solution, output, inherited, patches, heights, band_parts):
    """Measure self work and mutuals with every old current."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "fine_profiles", "bands", "paths"])
    c, cm = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
    p, pm = read_arrays(inherited[0], pr, keys=["degrees", "values", "derivative", "radii", "dr"])
    tests, tm = read_arrays(
        folder / "crossed-apex-circuit-native-poloidal-20261125.npz",
        pr,
        keys=["paths", "poloidal_test_field"],
    )
    gh = sm["geometry_sha256"]
    assert gh == pm["geometry_sha256"] == cm["geometry_sha256"] == tm["geometry_sha256"]
    np.testing.assert_array_equal(s["paths"], tests["paths"])
    idx, R = s["old_indices"], c["change"]
    np.testing.assert_array_equal(idx, c["old_indices"])
    ell, V, D, r, dr = (p[k] for k in ("degrees", "values", "derivative", "radii", "dr"))
    assert np.max(ell) == s["bands"][-1]
    first = sm["order"] + 1
    seen = []
    for j, name in enumerate(band_parts):
        a, m = read_arrays(name, pr)
        assert (
            m["geometry_sha256"] == gh
            and m["rule"] == pm["rule"]
            and m["apex_edges"] == sm["apex_edges"]
            and m["first_order"] == first
            and m["fine_radii"]
        )
        np.testing.assert_array_equal(a["degrees"], ell)
        if j == 0:
            last = m["order"]
            orders = np.arange(first, last + 1)
            phases = np.column_stack((orders, -orders)).ravel()
            nprofile = len(sm["apex_edges"]) - 3
            profile = np.repeat(np.arange(nprofile), len(phases))
            signed = np.tile(phases, nprofile)
            samples, rule = a["radii"], m["source_rule"]
            field = np.zeros((V.shape[1], len(ell), len(profile)))
        assert m["order"] == last and m["source_rule"] == rule
        np.testing.assert_array_equal(a["profile"], profile)
        np.testing.assert_array_equal(a["signed_order"], signed)
        np.testing.assert_array_equal(a["radii"], samples)
        field[a["active"]] += a["loads"]
        seen.extend(a["shells"])
        del a
    np.testing.assert_array_equal(sorted(seen), np.arange(len(samples)))
    test_cross = tests["poloidal_test_field"].reshape(-1, len(s["paths"])).T @ field.reshape(
        -1, len(profile)
    )
    energy = poloidal_field_work(
        field, ell, D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
    )
    nold = len(R) + len(s["fine_profiles"]) * (2 * sm["order"] + 1)
    mutual = np.zeros((len(profile), nold))
    # Sum the 15 near-cancelling physical currents before pairing their
    # fields; never form their energy by subtracting large work entries.
    difference_load = np.zeros((*field.shape[:2], R.shape[1]))
    for active, cols, loads in load_columns(folder, pr, inherited, patches, heights, idx, len(R)):
        for i, load in zip(active, loads, strict=True):
            mutual[:, cols] += field[i].T @ load
            if cols[-1] < len(R):
                difference_load[i] += load @ R[cols]
    mutual[:, c["replaced"]] = field.reshape(-1, len(profile)).T @ difference_load.reshape(
        -1, R.shape[1]
    )
    write_packet(
        output,
        dict(
            self_work=energy,
            mutual=mutual,
            test_cross=test_cross,
            paths=s["paths"],
            profile=profile,
            signed_order=signed,
            replaced=c["replaced"],
        ),
        dict(
            scope=poloidal.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            coordinates_sha256=cm["sha256"],
            degree=int(max(ell)),
            order=last,
            first_order=first,
            source_rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def residual(solution, poloidal, toroidal, output):
    """Test the new undriven current equations on the old rates."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "difference_rate"])
    c, cm = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
    p, pm = read_arrays(poloidal, pr, keys=["mutual", "profile", "signed_order"])
    t, tm = read_arrays(
        toroidal, pr, keys=["drive", "drive_paths", "new_toroidal_work", "radii", "shells"]
    )
    assert sm["sha256"] == pm["solution_sha256"] == tm["solution_sha256"]
    assert cm["sha256"] == pm["coordinates_sha256"]
    np.testing.assert_array_equal(sorted(t["shells"]), np.arange(len(t["radii"])))
    np.testing.assert_array_equal(
        p["signed_order"].reshape(p["profile"][-1] + 1, -1),
        np.tile(tm["new_signed_orders"], (p["profile"][-1] + 1, 1)),
    )
    x = difference_coordinates(
        s["rate"][-1, -1] @ t["drive"],
        s["difference_rate"][-1, -1] @ t["drive"],
        c["change"],
        c["replaced"],
    )
    P = sm["voltage_unit"] * (p["mutual"] @ x)
    T = sm["voltage_unit"] * t["new_toroidal_work"]
    write_packet(
        output,
        dict(
            poloidal_V=P,
            toroidal_V=T,
            total_V=P + T,
            profile=p["profile"],
            signed_order=p["signed_order"],
            drive=t["drive"],
            drive_paths=t["drive_paths"],
        ),
        dict(
            scope=residual.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(folder, solution, output, first_shell, stop_shell, order, drives):
    """Pair all currents in the joined magnetic field on each sphere.

    Include the old–old block: increasing the angular field changes
    the work of the original currents too. Held-out circuits use this
    field but are not columns of the system solved for the rates.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "rate", "difference_rate"])
    c, cm = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
    d, dm = read_arrays(drives, pr, keys=["drive"])
    shell, im = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii", "weights"]
    )
    obs, om = read_arrays(
        folder / "crossed-apex-circuit-native-toroidal-20261125.npz", pr, keys=["paths"]
    )
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == cm["geometry_sha256"] == im["geometry_sha256"]
    assert dm["solution_sha256"] == sm["sha256"] and om["geometry_sha256"] == gh
    rule = list(im["rule"])
    first = sm["order"] + 1
    if not first <= order < rule[2] / 2 or not 0 <= first_shell < stop_shell <= len(
        shell["radii"]
    ):
        raise ValueError("Use a resolvable added angular band and a nonempty subset of spheres.")
    rule[1] = order
    old = s["old_indices"]
    R, changed = c["change"], c["replaced"]
    np.testing.assert_array_equal(old, c["old_indices"])
    keep = np.full(max(old) + 1, -1, dtype=int)
    keep[old] = np.arange(len(old))
    difference = np.zeros((len(keep), len(changed)))
    difference[old] = R[: len(old)]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, sm["order"])
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    coarse = np.asarray(sm["coarse_edges"])
    fine, added, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    paths, ends = list(obs["paths"]), list(om["endpoints"])
    for name in ("14_15", "16_17", "18_19"):
        _, meta = read_arrays(
            folder / f"bisected-apex-geographic-poloidal-{name}-20261125.npz", pr, keys=[]
        )
        assert meta["geometry_sha256"] == gh
        paths.extend(meta["paths"])
        ends.extend(meta["endpoints"])
    ends = np.asarray(ends).reshape(-1, 4)
    count = sm["longitude_count"]
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, order, 0)[..., 0]
    mu = np.stack(
        [cell_fourier_moments(np.array([v]), w, order, 0)[0, :, 0] for _, v, _, w in ends]
    )
    nold = len(R) + len(added) * (2 * sm["order"] + 1)
    ncurrent = nold + (len(fine) - 3) * 2 * (order - first + 1)
    total = ncurrent + len(paths)
    check = np.zeros((total, d["drive"].shape[1] + 2))
    check[:nold, :-2] = difference_coordinates(
        s["rate"][-1, -1] @ d["drive"], s["difference_rate"][-1, -1] @ d["drive"], R, changed
    )
    # Independently include two signed currents from the added band.
    check[nold::2, -2] = 1
    check[nold + 1 :: 2, -1] = -1
    check[ncurrent:] = 0
    gram = np.zeros((total, total))
    inverse_error = []
    shells = np.arange(first_shell, stop_shell)
    for i in shells:
        r, dw = shell["radii"][i], shell["weights"][i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        ns = np.prod(form.shape)
        with TemporaryFile(dir=output.parent) as scratch:
            loads = np.memmap(scratch, dtype=float, mode="w+", shape=(ns, total))
            loads[:] = 0
            for cols, F in parent_shell_loads(
                src, r, rule[-1], training, cap, coarse, sm["order"]
            ):
                at = keep[cols]
                take = at >= 0
                loads[:, at[take]] = F.reshape(ns, -1)[:, take]
            summed = combined_parent_load(
                src, r, rule[-1], training, cap, coarse, sm["order"], difference
            )
            for cols, F in local_shell_loads(
                form, r, coarse, angular, rule[-1], sm["column_cell"]
            ):
                loads[:, len(old) + cols] = F.reshape(ns, -1)
                summed += F @ R[len(old) + cols]
            loads[:, changed] = summed.reshape(ns, -1)
            del summed, F
            height = _meridian_source_integrals(form, r, density, rule[-1], fine[1:-1])
            phase, norm = phase_indices(sm["order"], order)
            added_radial, added_phase = angular_band_factors(form, r, fine, first, order, rule[-1])
            for start, radial, modes, weights in (
                (len(R), height, phase, norm),
                (nold, added_radial, added_phase, np.pi),
            ):
                for k, column in enumerate(radial.T):
                    ix = start + k * len(modes) + np.arange(len(modes))
                    load = loads.reshape(*form.shape, total)
                    load[:, modes, ix] = column[:, None] * weights
            loads[:, ncurrent:] = toroidal_test_load(form, r, ends, mu, rule[-1]).reshape(ns, -1)
            rhs = (loads @ check).reshape(*form.shape, -1)
            direct = loads.T @ form.solve(rhs).reshape(ns, -1)
            # Skip exact zeros on this sphere. Currents supported on
            # other radii remain in the global Gram.
            active = np.flatnonzero(np.any(loads, axis=0))
            for j in range(0, ns, 512):
                row = loads[j : j + 512]
                row[:, : len(active)] = row[:, active]
            Z = form.poisson_work_factor(loads[:, : len(active)], overwrite_loads=True)
            G = np.zeros((len(active), len(active)), order="F")
            for j in range(0, ns, 1024):
                G = dsyrk(
                    1.0,
                    np.asfortranarray(Z[j : j + 1024].T),
                    beta=1.0,
                    c=G,
                    lower=1,
                    overwrite_c=1,
                )
            for j in range(len(G)):
                G[j, j + 1 :] = G[j + 1 :, j]
            delta = G @ check[active] - direct[active]
            scale = np.sqrt(G.diagonal()[:, None] * np.sum(check * direct, axis=0))
            nonzero = scale > 0
            np.testing.assert_allclose(delta[~nonzero], 0, atol=1e-15)
            inverse_error.append(float(np.max(abs(delta[nonzero]) / scale[nonzero])))
            if inverse_error[-1] > 2e-7:
                raise ArithmeticError(
                    "Squared-field work disagrees with a separate Poisson solve."
                )
            gram[np.ix_(active, active)] += dw * G
            del G, Z, load, loads, row
        print(
            f"Joined current work: shell {i}, {len(active)} nonzero loads; "
            f"independent inverse error {inverse_error[-1]:.3g}",
            flush=True,
        )
    write_packet(
        output,
        dict(
            work=gram[:ncurrent, :ncurrent],
            test_cross=gram[ncurrent:, :ncurrent],
            test_gram=gram[ncurrent:, ncurrent:],
            paths=paths,
            shells=shells,
            radii=shell["radii"],
            weights=shell["weights"],
            inverse_error=inverse_error,
            replaced=changed,
        ),
        dict(
            scope=toroidal.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            coordinates_sha256=cm["sha256"],
            order=order,
            first_order=first,
            rule=rule,
            old_count=nold,
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal_ribbons(folder, solution, output, paths, field_rule, radial_order, shells):
    """Measure held-out toroidal voltage on fixed current rates.

    Solve the surface Poisson problem for each finite test footprint.
    Pair that field with every FAC and sheet by reciprocity. Retain
    each shell's voltage to distinguish radial integration error from
    angular field error. With radial_order, use the geographic
    observer's radii and weights, including these footprints' edges.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "current_orders"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    original, om = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii", "weights"]
    )
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert parent["sha256"] == sm["baseline_sha256"] == tm["solution_sha256"]
    assert all(m["geometry_sha256"] == gh for m in (parent, sm, tm, om))
    ends = trace["endpoints"][[trace["paths"].tolist().index(i) for i in paths]].reshape(-1, 4)
    coarse = np.asarray(parent["coarse_edges"])
    fine, _, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    order, last = parent["order"], int(max(s["current_orders"]))
    _, M, nv, q = field_rule
    if M < last or nv <= 2 * M:
        raise ValueError("The field and its metric quadrature must resolve the current phases.")
    if radial_order is None:
        rr, dw = original["radii"], original["weights"]
    else:
        supports = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges = np.r_[fine, supports, ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]]
        rr, dw = gap_shell_quadrature(96, apex_edges=edges, min_panel_order=radial_order)
    active = np.flatnonzero(rr < max(ends[:, 0] + ends[:, 2]))
    if shells is not None:
        first, stop = shells
        if not 0 <= first < stop <= len(active):
            raise ValueError(f"Select a nonempty range of the {len(active)} contributing shells.")
        active = active[first:stop]

    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, order)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    count, cell = parent["longitude_count"], parent["column_cell"]
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, M, 0)[..., 0]
    mu = np.stack([cell_fourier_moments(np.array([v]), w, M, 0)[0, :, 0] for _, v, _, w in ends])
    rows = np.zeros((len(paths), s["rate"].shape[1]))
    voltages = []
    for j, i in enumerate(active):
        r = rr[i]
        src = shell_current_source(geo, full, r, field_rule)
        form = src.form
        form.factor()
        psi = form.solve(toroidal_test_load(form, r, ends, mu, q))
        work = (
            dw[i]
            * current_work_rows(
                src,
                psi,
                r,
                q,
                training,
                cap,
                coarse,
                fine,
                density,
                angular,
                cell,
                s["old_indices"],
                added_orders=(order + 1, last),
            ).T
        )
        rows += work
        voltages.append(sm["voltage_unit"] * (work @ s["rate"]))
        if j % 16 == 0:
            print("Toroidal ribbon sphere", j + 1, "of", len(active), flush=True)
    write_packet(
        output,
        dict(
            paths=paths,
            shells=active,
            radii=rr,
            weights=dw,
            work=rows,
            toroidal_V_per_shell=voltages,
            current_orders=s["current_orders"],
        ),
        dict(
            scope=toroidal_ribbons.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            field_rule=field_rule,
            radial_order=radial_order,
            endpoints=ends.reshape(-1, 2, 4).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="component", required=True)
    p = sub.add_parser("poloidal")
    p.add_argument("folder", type=Path)
    p.add_argument("solution", type=Path)
    p.add_argument("output", type=Path)
    for part in ("inherited", "patches", "heights", "band"):
        p.add_argument("--" + part, type=Path, nargs="+", required=True)
    t = sub.add_parser("residual")
    for name in ("solution", "poloidal", "toroidal", "output"):
        t.add_argument(name, type=Path)
    t = sub.add_parser("toroidal")
    for name in ("folder", "solution", "output", "drives"):
        t.add_argument(name, type=Path)
    t.add_argument("--shells", type=int, nargs=2, required=True, metavar=("START", "STOP"))
    t.add_argument("--order", type=int, default=80)
    t = sub.add_parser("ribbons", description=toroidal_ribbons.__doc__)
    for name in ("folder", "solution", "output"):
        t.add_argument(name, type=Path)
    t.add_argument("--paths", nargs="+", type=int, required=True)
    t.add_argument(
        "--field-rule",
        nargs=4,
        type=int,
        metavar=("PANELS", "ORDER", "METRIC", "GAUSS"),
        required=True,
    )
    t.add_argument(
        "--radial-order", type=int, help="Use the observer's radial rule; default: the solve's."
    )
    t.add_argument("--shells", nargs=2, type=int, metavar=("FIRST", "STOP"))
    a = parser.parse_args()
    if a.component == "poloidal":
        poloidal(a.folder, a.solution, a.output, a.inherited, a.patches, a.heights, a.band)
    elif a.component == "residual":
        residual(a.solution, a.poloidal, a.toroidal, a.output)
    elif a.component == "ribbons":
        toroidal_ribbons(
            a.folder, a.solution, a.output, a.paths, a.field_rule, a.radial_order, a.shells
        )
    else:
        toroidal(a.folder, a.solution, a.output, *a.shells, a.order, a.drives)
