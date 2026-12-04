"""Measure closed circuits in the magnetic field of each IGRF solve.

A fixed, finer observer is useful, but it is not the magnetic work in a
lower-degree Galerkin equation. Keep these two questions separate. The
circuits are observations, never extra equations or fitted source data.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_energy import load_columns
from apex_height_work import current_work_rows, height_profiles
from apex_patch_work import combined_parent_load, local_shell_loads
from closed_footprint_voltage import poloidal_perimeters
from closed_footprint_work import poloidal_test_loads, toroidal_test_load
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from periodic_radial_reconstruction import perimeter_test_load, radial_test_field
from regular_cap_enrichment import parent_cap_sources
from scipy.linalg import cholesky
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def difference_coordinates(rates, amplitudes, change, replaced):
    """Express FAC rates on the solved current-difference basis."""
    x = rates.copy()
    x[..., : len(change), :] -= change @ amplitudes
    x[..., replaced, :] = amplitudes
    return x


def field_rate_steps(crossed):
    """Separate a voltage step into field, rate and interaction terms.

    crossed[h,k] measures the field at degree h on rates solved at k.
    Both one-at-a-time changes use the old point; the mixed term is
    retained, not arbitrarily assigned to the field or to the rate.
    All remaining axes, including the upper drive, stay unchanged.
    """
    k = np.arange(len(crossed) - 1)
    old = crossed[k, k]
    field = crossed[k + 1, k] - old
    rate = crossed[k, k + 1] - old
    mixed = crossed[k + 1, k + 1] - old - field - rate
    return np.stack((field, rate, mixed))


def measure(
    folder, solution, output, component, inherited=(), patches=(), heights=(), perimeters=()
):
    """Pair the rates and the circuits on the same magnetic trial."""
    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["bands", "orders", "paths", "old_indices", "rate", "difference_rate"]
    )
    gh = sm["geometry_sha256"]

    def packet(stem, keys):
        a, m = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    c, cm = read_arrays(Path(sm["difference_work"]["coordinates"]), pr)
    assert cm["geometry_sha256"] == gh
    R, changed, idx = c["change"], c["replaced"], s["old_indices"]
    np.testing.assert_array_equal(c["old_indices"], idx)
    bands = s["bands"]
    n = s["rate"].shape[-2]
    geo, native, training, geometry_hash = physical_current_sources(folder, pr)
    assert geometry_hash == gh
    old, om = packet(
        "crossed-apex-circuit-native-" + component,
        ["paths", "poloidal_test_field"] if component == "poloidal" else ["paths"],
    )
    np.testing.assert_array_equal(s["paths"], old["paths"])
    paths = list(old["paths"])
    pairs = list(om["endpoints"])
    for name in ("14_15", "16_17", "18_19"):
        # Only the geometry of the six reserved circuits enters here.
        # Their measured voltages do not enter the work.
        _, m = packet("bisected-apex-geographic-poloidal-" + name, [])
        paths.extend(m["paths"])
        pairs.extend(m["endpoints"])
    assert len(set(paths)) == len(paths)
    pairs = np.asarray(pairs)
    coarse = np.asarray(sm["coarse_edges"])
    extra_measurements = {}

    if component == "poloidal":
        a, m = read_arrays(
            inherited[0], pr, keys=["radii", "dr", "values", "derivative", "degrees"]
        )
        assert m["geometry_sha256"] == gh
        degree, panels, q = m["rule"][:3]
        assert degree == bands[-1]
        h = SHBasis(degree, degree, legendre_method="scipy")
        ell, r, dr, V, D = (a[k] for k in ("degrees", "radii", "dr", "values", "derivative"))
        np.testing.assert_array_equal(ell, h.n)
        cuts = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        cuts.extend(coarse[1:-1])
        b, rr, w = radial_trial(panels, cuts, q)
        np.testing.assert_array_equal(rr, r)
        np.testing.assert_array_equal(w, dr)
        extra = poloidal_test_loads(geo, h, b, pairs[len(old["paths"]) :], panels, cuts, q)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
        F = radial_test_field(ell, K0, K1, extra)
        norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        F = np.concatenate((old["poloidal_test_field"], F * norm[None, :, None]), axis=-1)
        if perimeters:
            # Observe Br of the SAME radial field on independently
            # integrated perimeters. Do not resample the source FACs.
            take = [paths.index(i) for i in perimeters]
            legs = pairs[take].reshape(-1, 4)
            levels, moments = poloidal_perimeters(geo, h, legs, 96, 48)
            boundary = perimeter_test_load(b, ell, levels, moments)
            sampled = radial_test_field(ell, K0, K1, boundary)
            F = np.concatenate((F, sampled * norm[None, :, None]), axis=-1)
        rows = np.zeros((len(bands), F.shape[-1], n))
        joined = np.zeros((*F.shape[:2], len(changed)))
        masks = [
            (ell > lo) & (ell <= hi) for lo, hi in zip(np.r_[0, bands[:-1]], bands, strict=True)
        ]
        for active, cols, loads in load_columns(
            folder, pr, inherited, patches, heights, idx, len(R)
        ):
            if cols.max() < len(R):
                joined[active] += loads @ R[cols]
            for j, radial in enumerate(active):
                for k, at in enumerate(masks):
                    rows[k][:, cols] += F[radial, at].T @ loads[j, at]
        # Sum near-cancelling currents before measuring their field.
        differences = np.stack(
            [
                F[:, at].reshape(-1, F.shape[-1]).T @ joined[:, at].reshape(-1, len(changed))
                for at in masks
            ]
        ).cumsum(0)
        rows = rows.cumsum(0)
    else:
        if perimeters:
            raise ValueError("Br perimeters measure the poloidal field.")
        a, m = packet("bisected-apex-toroidal-work", ["radii", "weights"])
        rule = m["rule"]
        np.testing.assert_array_equal(coarse, m["coarse_edges"])
        assert rule[1] == sm["order"] == 64
        full, _ = parent_cap_sources(folder, geo, native, pr)
        cap, cfg = full_trial(folder, rule[1])
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        count, cell = sm["longitude_count"], sm["column_cell"]
        fine, _, _, density = height_profiles(coarse)
        dv = 2 * np.pi / count
        angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[..., 0]
        ends = pairs.reshape(-1, 4)
        mu = np.stack(
            [cell_fourier_moments(np.array([v]), w, rule[1], 0)[0, :, 0] for _, v, _, w in ends]
        )
        rows = np.zeros((len(paths), n))
        differences = np.zeros((len(paths), len(changed)))
        raw = np.zeros((idx.max() + 1, len(changed)))
        raw[idx] = R[: len(idx)]
        for i, (r, w) in enumerate(zip(a["radii"], a["weights"], strict=True)):
            if r >= max(ends[:, 0] + ends[:, 2]):
                continue
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            form.factor()
            test = toroidal_test_load(form, r, ends, mu, rule[-1])
            psi = form.solve(test)
            rows += (
                w
                * current_work_rows(
                    src, psi, r, rule[-1], training, cap, coarse, fine, density, angular, cell, idx
                ).T
            )
            joined = combined_parent_load(src, r, rule[-1], training, cap, coarse, rule[1], raw)
            for cols, load in local_shell_loads(form, r, coarse, angular, rule[-1], cell):
                joined += load @ R[len(idx) + cols]
            differences += w * (psi.reshape(-1, len(paths)).T @ joined.reshape(-1, len(changed)))
            if i % 24 == 0:
                print("Joined-shell circuit work:", i + 1, "of", len(a["radii"]), flush=True)
        rows, differences = rows[None], differences[None]

    # P changes with solved geographic degree; T uses the same joined
    # shell field at every degree. Preserve the sign between components.
    physical = rows[:, None] @ s["rate"]
    rows[..., changed] = differences
    x = difference_coordinates(s["rate"], s["difference_rate"], R, changed)
    voltage = sm["voltage_unit"] * (rows[:, None] @ x)
    if perimeters:
        extra_measurements.update(
            perimeter_paths=perimeters,
            perimeter_rule=[96, 48],
            perimeter_voltage_V=voltage[:, :, len(paths) :],
        )
    write_packet(
        output,
        dict(
            paths=paths,
            endpoints=pairs,
            bands=bands,
            orders=s["orders"],
            test_work=rows[:, : len(paths)],
            voltage_V=voltage[:, :, : len(paths)],
            coordinate_replay_step_V=(voltage - sm["voltage_unit"] * physical)[:, :, : len(paths)],
            **extra_measurements,
        ),
        dict(
            component=component,
            scope=measure.__doc__,
            test_work_coordinates="Stable current differences used by the solve, before voltage-unit scaling.",
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, solution, output, components, geographic=None, controls=None):
    """Separate solved and reconstructed work on the same drive."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["bands", "orders", "paths", "native_V"])
    p, pm = read_arrays(components[0], pr)
    t, tm = read_arrays(components[1], pr)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert (pm["component"], tm["component"]) == ("poloidal", "toroidal")
    assert pm["solution_sha256"] == tm["solution_sha256"] == sm["sha256"]
    assert (
        pm["geometry_sha256"]
        == tm["geometry_sha256"]
        == sm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    for key in ("paths", "endpoints", "bands", "orders"):
        np.testing.assert_array_equal(p[key], t[key])
    for key in ("bands", "orders"):
        np.testing.assert_array_equal(p[key], s[key])
    np.testing.assert_array_equal(p["paths"][: len(s["paths"])], s["paths"])
    V = p["voltage_V"] + t["voltage_V"]
    L = cholesky(g["physical_drive_gram"], lower=True)

    def norm(v):
        return np.linalg.norm(unit_drive_operator(v, L), axis=-1)

    fixed = s["native_V"]
    observations = {}
    if "test_work" in p:
        a, _ = read_arrays(solution, pr, keys=["rate", "difference_rate"])
        c, cm = read_arrays(
            Path(sm["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
        )
        assert cm["geometry_sha256"] == sm["geometry_sha256"]
        x = difference_coordinates(a["rate"], a["difference_rate"], c["change"], c["replaced"])
        # Observe every actual rate with every poloidal field degree;
        # the toroidal map is unchanged across these five degrees.
        crossed = sm["voltage_unit"] * (p["test_work"][:, None, None] @ x) + t["voltage_V"][None]
        k = np.arange(len(s["bands"]))
        matched_replay = norm(crossed[k, k] - V)
        fixed_replay = norm(crossed[-1, :, :, : len(s["paths"])] - fixed)
        np.testing.assert_array_less(matched_replay, 1e-6)
        np.testing.assert_array_less(fixed_replay, 1e-6)
        steps = field_rate_steps(crossed)
        observations.update(
            work_by_field_and_solved_degree_V=crossed,
            field_rate_mixed_step_max_V=norm(steps),
            crossed_matched_replay_max_V=matched_replay,
            crossed_fixed_replay_max_V=fixed_replay,
        )
        if "perimeter_voltage_V" in p:
            at = [list(p["paths"]).index(i) for i in p["perimeter_paths"]]
            observations.update(
                perimeter_paths=p["perimeter_paths"],
                perimeter_minus_native_poloidal_max_V=norm(
                    p["perimeter_voltage_V"] - p["voltage_V"][:, :, at]
                ),
            )
    if geographic is not None:
        a, m = read_arrays(
            geographic, pr, keys=["bands", "orders", "paths", "cutoffs", "closed_V"]
        )
        assert m["geometry_sha256"] == sm["geometry_sha256"]
        assert sm["sha256"] in m["provenance"].values()
        for key in ("bands", "orders"):
            np.testing.assert_array_equal(a[key], s[key])
        by_path = list(a["paths"])
        order = [by_path.index(i) for i in p["paths"]]
        G = a["closed_V"][:, :, -1, order, :]
        # The two separate maxima generally occur on different drivers.
        # Use the geographic maximizing drive for both signed voltages.
        gu = unit_drive_operator(G, L)
        peak = np.linalg.norm(gu, axis=-1)
        solved = np.sum(unit_drive_operator(V, L) * (gu / peak[..., None]), axis=-1)
        if "test_work" in p:
            # Keep one physical drive per circuit across both axes.
            driver = gu[-1, -1] / peak[-1, -1, :, None]
            observations["field_rate_mixed_on_finest_geographic_drive_V"] = np.einsum(
                "fkjcd,cd->fkjc", unit_drive_operator(steps, L), driver
            )
        observations.update(
            geographic_degree=a["cutoffs"][-1],
            geographic_max_V=peak,
            solved_on_geographic_worst_V=solved,
            reconstruction_on_geographic_worst_V=peak - solved,
            reconstruction_max_V=norm(G - V),
        )
    if controls is not None:
        a, m = read_arrays(controls, pr, keys=["paths", "bands", "orders", "solved_work_V"])
        assert m["solution_sha256"] == sm["sha256"]
        for key in ("paths", "bands", "orders"):
            np.testing.assert_array_equal(a[key], s[key])
        observations["original_control_replay_max_V"] = norm(
            V[:, :, : len(s["paths"])] - a["solved_work_V"]
        )
    write_packet(
        output,
        dict(
            paths=p["paths"],
            endpoints=p["endpoints"],
            bands=s["bands"],
            orders=s["orders"],
            solved_work_V=V,
            solved_max_V=norm(V),
            fixed_observer_paths=s["paths"],
            fixed_observer_max_V=norm(fixed),
            fixed_minus_solved_max_V=norm(fixed - V[:, :, : len(s["paths"])]),
            coordinate_replay_max_V=norm(
                p["coordinate_replay_step_V"] + t["coordinate_replay_step_V"]
            ),
            **observations,
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            fixed_observer_degree=sm["native_observation_degree"],
            solution_sha256=sm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def angular_perimeters(folder, solution, output, inherited, parts, poloidal):
    """Measure Br of the added currents on every circuit footprint."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    trial, tm = read_arrays(poloidal, pr, keys=["paths", "profile", "signed_order", "test_cross"])
    tests, om = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    p, pm = read_arrays(inherited[0], pr, keys=["radii", "dr", "values", "derivative", "degrees"])
    geo, _, training, gh = physical_current_sources(folder, pr)
    assert sm["sha256"] == tm["solution_sha256"] == om["solution_sha256"]
    assert pm["geometry_sha256"] == tm["geometry_sha256"] == gh
    r, dr, V, D, ell = (p[k] for k in ("radii", "dr", "values", "derivative", "degrees"))
    degree, panels, q = pm["rule"][:3]
    cuts = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    b, rr, w = radial_trial(panels, np.r_[cuts, sm["coarse_edges"][1:-1]], q)
    np.testing.assert_array_equal(rr, r)
    np.testing.assert_array_equal(w, dr)
    h = SHBasis(degree, degree, legendre_method="scipy")
    np.testing.assert_array_equal(h.n, ell)
    ends = tests["endpoints"].reshape(-1, 4)
    radii, trace = poloidal_perimeters(geo, h, ends, 96, 48)
    load = perimeter_test_load(b, ell, radii, trace)
    field = radial_test_field(ell, D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V), load)
    field *= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[None, :, None]
    work = np.zeros((len(tests["paths"]), len(trial["profile"])))
    seen = []
    for name in parts:
        a, m = read_arrays(
            name,
            pr,
            keys=["loads", "active", "degrees", "radii", "shells", "profile", "signed_order"],
        )
        assert m["geometry_sha256"] == gh and m["rule"] == pm["rule"]
        assert m["sha256"] in tm["provenance"].values()
        np.testing.assert_array_equal(a["degrees"], ell)
        for key in ("profile", "signed_order"):
            np.testing.assert_array_equal(a[key], trial[key])
        for i, y in zip(a["active"], a["loads"], strict=True):
            work += field[i].T @ y
        seen.extend(a["shells"])
    np.testing.assert_array_equal(sorted(seen), np.arange(len(a["radii"])))
    at = [list(tests["paths"]).index(i) for i in trial["paths"]]
    write_packet(
        output,
        dict(
            test_cross=work,
            paths=tests["paths"],
            endpoints=tests["endpoints"],
            weak_paths=trial["paths"],
            perimeter_minus_weak=work[at] - trial["test_cross"],
            profile=trial["profile"],
            signed_order=trial["signed_order"],
        ),
        dict(
            scope=angular_perimeters.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            perimeter_rule=[96, 48],
            poloidal_sha256=tm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "component", choices=["poloidal", "toroidal", "compare", "angular-perimeters"]
    )
    for name in ("folder", "solution", "output"):
        parser.add_argument(name, type=Path)
    for name in ("inherited", "patches", "heights", "components"):
        parser.add_argument("--" + name, nargs="+", type=Path)
    parser.add_argument("--geographic", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--band", nargs="+", type=Path)
    parser.add_argument("--poloidal", type=Path)
    parser.add_argument("--perimeters", nargs="+", type=int, default=())
    args = parser.parse_args()
    if args.component == "compare":
        compare(
            args.folder,
            args.solution,
            args.output,
            args.components,
            args.geographic,
            args.controls,
        )
    elif args.component == "angular-perimeters":
        angular_perimeters(
            args.folder, args.solution, args.output, args.inherited, args.band, args.poloidal
        )
    else:
        measure(
            args.folder,
            args.solution,
            args.output,
            args.component,
            args.inherited,
            args.patches,
            args.heights,
            args.perimeters,
        )
