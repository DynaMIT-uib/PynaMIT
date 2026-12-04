"""Resolve the closed voltage by physical apex-longitude order.

On unchanged worst physical drives, pair each solved field with a
longitude-resolved, finite current footprint. Keep its exact radial
profile and optionally compare unit-current projections onto nested
apex splines. Neither operation changes the solved field.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_energy import load_columns
from apex_height_work import height_profiles, height_shell_load
from apex_patch_work import combined_parent_load, local_shell_loads
from closed_exchange_currents import closed_test_density
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from experiments.igrf.closed_tube_currents import (
    _apex_cubics,
    _longitude_density,
    _meridian_source_integrals,
    apex_cell_edges,
)
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from periodic_radial_reconstruction import radial_test_field
from regular_cap_enrichment import parent_cap_sources
from regular_cap_weak_faraday import closed_meridian_rule
from scipy.linalg import cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.closed_ribbon_bundle import INNER, OUTER, _density
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def angular_moments(pairs, order):
    """Integrate exp(imv) on the difference of two unit footprints."""
    result = []
    for ends in pairs:
        np.testing.assert_array_equal(ends[0, [0, 2, 3]], ends[1, [0, 2, 3]])
        cos_sin = cell_fourier_moments(ends[:, 1], ends[0, 3], order, 0)[..., 0]
        d = cos_sin[0] - cos_sin[1]
        result.append(d[: order + 1] + 1j * np.r_[0.0, d[order + 1 :]])
    return np.column_stack(result)


def radial_tests(pairs, edges, subdivisions=()):
    """Compare unit lobes with charge-preserving spline projections.

    The represented radial profiles are w and the zero-integral
    spline redistributions U_i-w. Fix the coefficient of w to one.
    Project only the test FAC, never the physical field or its drive.
    """
    centers, widths = pairs[:, 0, 0], pairs[:, 0, 2]
    support = np.r_[centers - widths, centers + widths]

    def exact(u):
        return _density((u[:, None] - centers) / widths) / widths

    fits = []
    cuts = np.unique(np.r_[INNER, support, OUTER])
    errors = []
    for split in subdivisions:
        grid = apex_cell_edges(edges, subdivisions=split)
        knots = np.unique(np.r_[grid, support])
        z, w = roots_legendre(9)
        u = ((knots[1:] + knots[:-1])[:, None] + np.diff(knots)[:, None] * z).ravel() / 2
        du = (np.diff(knots)[:, None] * w / 2).ravel()
        spline = _apex_cubics(tuple(grid))[0]
        base = _longitude_density(u)[:, None]
        B = spline(u) - base
        U = exact(u)
        A = np.linalg.solve(B.T @ (du[:, None] * B), B.T @ (du[:, None] * (U - base)))
        fitted = base + B @ A
        np.testing.assert_allclose(du @ fitted, 1, atol=2e-13, rtol=0)
        errors.append((du @ (fitted - U) ** 2) / (du @ U**2))
        fits.append((spline, A))
        cuts = np.union1d(cuts, knots)

    def profiles(u):
        values = [exact(u)]
        if fits:
            w = _longitude_density(u)[:, None]
            values.extend(w + (spline(u) - w) @ A for spline, A in fits)
        return np.stack(values, axis=-1)

    return profiles, cuts, np.asarray(errors)


def poloidal_modes(geo, fields, pairs, rule, edges, radial_order, turn_order, nv, profiles, knots):
    """Observe a radial-spline field on periodic traced meridians."""
    assert nv % 2 == 1
    degree, panels = rule[:2]
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    b, r, dr = radial_trial(panels, np.r_[edges, knots], radial_order)
    v = 2 * np.pi * np.arange(nv) / nv
    mu = angular_moments(pairs, nv // 2)
    work = np.zeros((*mu.shape, profiles(np.array([INNER])).shape[-1]))
    for j, (rr, dw) in enumerate(zip(r, dr, strict=True)):
        beta, bw = closed_meridian_rule(rr, turn_order, apex_edges=knots)
        u = rr + (OUTER - rr) * np.sin(beta) ** 2
        U = profiles(u) * bw[:, None, None]
        active = np.flatnonzero(np.any(U != 0, axis=(1, 2)))
        if not len(active):
            continue
        s = np.einsum("i,ihd->hd", b(rr), fields)
        P = (-dw * rr * norm)[:, None] * s
        f = np.zeros((nv, *U.shape[1:]))
        for batch in np.array_split(active, (len(active) + 47) // 48):
            F = closed_test_density(
                geo, h, rr, np.repeat(beta[batch], nv), np.tile(v, len(batch)), None, P
            )
            f += np.einsum("bpj,bvp->vpj", U[batch], F.reshape(len(batch), nv, -1), optimize=True)
        modes = np.fft.rfft(f, axis=0) / nv
        modes[1:] *= 2
        work += (modes * mu[..., None]).real
        if j % 48 == 0:
            print("Poloidal longitude spectrum: shell", j + 1, "of", len(r), flush=True)
    return work


def measure(
    folder,
    output,
    component,
    parent,
    patches,
    path_ids,
    radial_order,
    turn_order,
    nv,
    subdivisions=(),
    shell_part=(0, 1),
    *,
    solution=None,
    observation=None,
    heights=(),
):
    """Reconstruct the native magnetic work on fixed physical drives."""
    pr = {}
    s, sm = read_arrays(
        solution or folder / "complete-apex-switch-20261125.npz",
        pr,
        keys=["old_indices", "rate", "paths", "native_V"],
    )
    geo, native, training, gh = physical_current_sources(folder, pr)
    assert sm["geometry_sha256"] == gh

    def data(stem, keys, day=25):
        a, m = read_arrays(folder / f"{stem}-202611{day}.npz", pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    obs, om = read_arrays(
        observation or folder / "complete-apex-independent-switch-20261125.npz",
        pr,
        keys=["closed_V", "paths"],
    )
    assert om["geometry_sha256"] == gh and sm["sha256"] in om["provenance"].values()
    g, _ = data("smooth-upper-gradient-current-coverage-k64-m80", ["physical_drive_gram"], 19)
    L = cholesky(g["physical_drive_gram"], lower=True)
    local = [list(obs["paths"]).index(i) for i in path_ids]
    target = [list(s["paths"]).index(i) for i in path_ids]
    voltage = unit_drive_operator(obs["closed_V"][-1, -1, -1, local], L)
    drive = solve_triangular(
        L.T, (voltage / np.linalg.norm(voltage, axis=1)[:, None]).T, lower=False
    )
    x = sm["voltage_unit"] * (s["rate"][-1, -1] @ drive)
    idx = s["old_indices"]
    raw = np.zeros((max(idx) + 1, len(path_ids)))
    raw[idx] = x[: len(idx)]
    edges = np.asarray(sm.get("coarse_edges", sm["apex_edges"]))
    parent_count = len(idx) + (len(edges) - 1) * sm["longitude_count"] - 1
    patches_rate, height_rate = x[len(idx) : parent_count], x[parent_count:]
    old, wm = data("crossed-apex-circuit-native-" + component, ["mutual", "paths"])
    new, _ = data("complete-apex-" + component + "-work", ["test_cross", "paths"])
    for a in (old, new):
        np.testing.assert_array_equal(s["paths"], a["paths"])
    pairs = np.array(wm["endpoints"])[target]
    profiles, profile_knots, profile_errors = radial_tests(pairs, edges, subdivisions)
    mutual = new["test_cross"][-1] if component == "poloidal" else new["test_cross"]
    expected = np.einsum("ij,ji->i", old["mutual"][target], raw) + np.einsum(
        "ij,ji->i", mutual[target], patches_rate
    )
    if len(height_rate):
        height_work, hm = data("bisected-apex-" + component + "-work", ["test_cross", "paths"])
        np.testing.assert_array_equal(height_work["paths"], s["paths"])
        assert hm["coarse_edges"] == edges.tolist() and hm["apex_edges"] == sm["apex_edges"]
        mutual = height_work["test_cross"]
        if component == "poloidal":
            mutual = mutual[-1]
        expected += np.einsum("ij,ji->i", mutual[target], height_rate)

    def part(path, keys):
        a, m = read_arrays(path, pr, keys=keys)
        assert m["geometry_sha256"] == gh
        np.testing.assert_array_equal(m.get("coarse_edges", m["apex_edges"]), edges)
        return a, m

    split = {}
    if component == "poloidal":
        p, m = part(parent[0], ["values", "derivative", "radii", "dr", "degrees"])
        V, D, r, dr, ell = (p[k] for k in ("values", "derivative", "radii", "dr", "degrees"))
        load = np.zeros((V.shape[1], len(ell), len(path_ids)))
        if bool(heights) != bool(len(height_rate)):
            raise ValueError("Supply the poloidal source parts for every added height current.")
        # Read each physical source once. The finer height quadrature
        # loads the same radial field and need not use the old radii.
        for active, cols, source in load_columns(
            folder, pr, parent, patches, heights, idx, parent_count
        ):
            load[active] += source @ x[cols]
        # Reciprocity uses the archived physical test fields, not the
        # longitude synthesis below. It checks the full source order.
        test, _ = data("crossed-apex-circuit-native-poloidal", ["poloidal_test_field"])
        replay = np.einsum("ilp,ilp->p", test["poloidal_test_field"][:, :, target], load)
        np.testing.assert_allclose(replay, expected, rtol=2e-8, atol=2e-6)
        field = radial_test_field(
            ell, D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V), load
        )
        knots = np.r_[
            edges[1:-1], [u for t in training[:5] for u in (t.apex - t.du, t.apex + t.du)]
        ]
        modes = poloidal_modes(
            geo,
            field,
            pairs,
            m["rule"],
            knots,
            radial_order,
            turn_order,
            nv,
            profiles,
            profile_knots,
        )
    else:
        p, m = part(parent[0], ["radii", "weights"])
        rule = m["rule"]
        full, _ = parent_cap_sources(folder, geo, native, pr)
        if len(height_rate):
            fine, _, _, density = height_profiles(edges)
            np.testing.assert_array_equal(fine, sm["apex_edges"])
        cap, cfg = full_trial(folder, 64)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        degree = rule[1]
        count = sm["longitude_count"]
        dv = 2 * np.pi / count
        angular = cell_fourier_moments(dv * np.arange(count), dv, degree, 0)[..., 0]
        mu = angular_moments(pairs, degree)
        modes = np.zeros((*mu.shape, 1 + len(subdivisions)))
        center, width = pairs[:, 0, 0], pairs[:, 0, 2]
        shells = np.arange(shell_part[0], len(p["radii"]), shell_part[1])
        split = dict(shells=shells, radii=p["radii"])
        for j in shells:
            rr, dw = p["radii"][j], p["weights"][j]
            if not subdivisions and rr >= max(center + width):
                continue
            src = shell_current_source(geo, full, rr, rule)
            form = src.form
            form.factor()
            load = sum(
                F @ patches_rate[k]
                for k, F in local_shell_loads(
                    form, rr, edges, angular, rule[-1], sm["column_cell"]
                )
            )
            load += combined_parent_load(src, rr, rule[-1], training, cap, edges, 64, raw)
            if len(height_rate):
                load += height_shell_load(
                    form, rr, fine, density, sm["order"], rule[-1], height_rate
                )
            psi = form.solve(load)
            test = _meridian_source_integrals(
                form, rr, lambda u: profiles(u).reshape(len(u), -1), rule[-1], profile_knots
            )
            phase = dw * np.einsum("qdj,qvd->vdj", test.reshape(len(test), len(center), -1), psi)
            modes += phase[: degree + 1] * mu.real[..., None]
            modes[1:] += phase[degree + 1 :] * mu[1:].imag[..., None]
            if j // shell_part[1] % 16 == 0:
                print(
                    "Toroidal longitude spectrum: shell", j + 1, "of", len(p["radii"]), flush=True
                )
    write_packet(
        output,
        dict(
            paths=path_ids,
            drive=drive,
            order=np.arange(len(modes)),
            signed_V=modes[..., 0],
            projected_radial_V=modes[..., 1:],
            subdivisions=subdivisions,
            missing_radial_density_fraction=profile_errors,
            native_V=expected,
            replay_V=modes[..., 0].sum(axis=0),
            endpoints=pairs,
            **split,
        ),
        dict(
            scope=__doc__,
            component=component,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            observation_sha256=om["sha256"],
            paths=path_ids,
            native_V=expected.tolist(),
            replay_difference_V=(modes[..., 0].sum(axis=0) - expected).tolist()
            if shell_part[1] == 1
            else None,
            poloidal_rule=[radial_order, turn_order, nv] if component == "poloidal" else None,
            provenance=pr,
        ),
        source=__file__,
    )


def compare(
    folder,
    output,
    shell_parts=(),
    *,
    solution=None,
    observation=None,
    poloidal=None,
    poloidal_check=None,
):
    """Separate magnetic, angular and apex errors on the same drives."""
    pr = {}

    def packet(stem, keys=None):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    if solution is None:
        obs, sm = packet(
            "complete-apex-independent-switch", ["paths", "closed_V", "native_closed_V"]
        )
        native_paths, native_work = obs["paths"], obs["native_closed_V"][-1]
        p, pm = packet("complete-apex-spline-voltage-Pfine")
    else:
        s, meta = read_arrays(solution, pr, keys=["paths", "native_V"])
        obs, sm = read_arrays(observation, pr, keys=["paths", "closed_V"])
        p, pm = read_arrays(poloidal, pr)
        assert meta["sha256"] == pm["solution_sha256"] and sm["sha256"] == pm["observation_sha256"]
        assert meta["sha256"] in sm["provenance"].values()
        native_paths, native_work = (
            s["paths"],
            s["native_V"].reshape(-1, len(s["paths"]), s["native_V"].shape[-1])[-1],
        )
    if shell_parts:
        seen = []
        for i, name in enumerate(shell_parts):
            a, m = read_arrays(name, pr)
            assert m["geometry_sha256"] == sm["geometry_sha256"] and m["component"] == "toroidal"
            if solution is not None:
                assert (
                    m["solution_sha256"] == pm["solution_sha256"]
                    and m["observation_sha256"] == sm["sha256"]
                )
            if i == 0:
                t, tm = a, m
            else:
                for key in (
                    "paths",
                    "drive",
                    "endpoints",
                    "radii",
                    "order",
                    "subdivisions",
                    "native_V",
                ):
                    np.testing.assert_array_equal(t[key], a[key])
                for key in ("signed_V", "projected_radial_V"):
                    t[key] += a[key]
            seen.extend(a["shells"])
        np.testing.assert_array_equal(sorted(seen), np.arange(len(t["radii"])))
    else:
        t, tm = packet("complete-apex-spline-voltage-T")
    controls = (
        []
        if solution is not None
        else [
            packet("complete-apex-spline-voltage-P"),
            packet("complete-apex-voltage-spectrum-Pfine"),
        ]
    )
    if poloidal_check is not None:
        coarse, m = read_arrays(poloidal_check, pr)
        assert (
            m["solution_sha256"] == pm["solution_sha256"]
            and m["observation_sha256"] == sm["sha256"]
        )
        controls.append((coarse, m))
    for a, m in ((t, tm), (p, pm), *controls):
        assert m["geometry_sha256"] == sm["geometry_sha256"]
        for key in ("paths", "endpoints", "drive"):
            np.testing.assert_array_equal(a[key], p[key])
    np.testing.assert_array_equal(p["subdivisions"], t["subdivisions"])
    ids = [list(obs["paths"]).index(i) for i in p["paths"]]
    v = obs["closed_V"][-1, -1, -1, ids]
    take = [list(native_paths).index(i) for i in p["paths"]]
    native = np.einsum("pd,dp->p", native_work[take], p["drive"])
    actual = np.einsum("pd,dp->p", v, p["drive"])
    np.testing.assert_allclose(t["native_V"] + p["native_V"], native, rtol=1e-7, atol=1e-6)
    limit = int(t["order"][-1])
    assert limit == 64
    signed = p["signed_V"].copy()
    signed[: limit + 1] += t["signed_V"]
    cuts = [4, 8, 16, 24, 32, 48, 64, 96, len(signed) - 1]
    cdf = signed.cumsum(axis=0)
    projected = t["projected_radial_V"] + p["projected_radial_V"][: limit + 1]
    extra, checks = {}, {}
    if controls:
        coarse, p0 = controls[0][0], controls[-1][0]
        np.testing.assert_array_equal(p["subdivisions"], coarse["subdivisions"])
        last = min(len(p0["signed_V"]), len(p["signed_V"]))
        extra["exact_p_rule_step_V"] = (p["signed_V"][:last] - p0["signed_V"][:last]).cumsum(
            axis=0
        )
        rule_step = (
            p["projected_radial_V"][: limit + 1] - coarse["projected_radial_V"][: limit + 1]
        ).cumsum(axis=0)
        extra["projected_rule_step_V"] = rule_step
        checks["max_cumulative_projected_rule_change_V"] = np.max(abs(rule_step), axis=0).tolist()
    write_packet(
        output,
        dict(
            paths=p["paths"],
            drive=p["drive"],
            modes=signed,
            modes_on_radial_projections=projected,
            max_partial_sum_on_radial_projections_V=np.max(abs(projected.cumsum(axis=0)), axis=0),
            cutoffs=cuts,
            cumulative_V=cdf[cuts],
            native_V=native,
            geographic_V=actual,
            exact_within_order_V=cdf[limit],
            above_order_V=signed[limit + 1 :].sum(axis=0),
            projected_within_order_V=projected.sum(axis=0),
            subdivisions=p["subdivisions"],
            missing_radial_density_fraction=p["missing_radial_density_fraction"],
            **extra,
            exact_t_vs_native_V=t["signed_V"].sum(axis=0) - t["native_V"],
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            paths=p["paths"].tolist(),
            native_V=native.tolist(),
            geographic_V=actual.tolist(),
            finest_native_replay_V=(cdf[-1] - native).tolist(),
            exact_within_order_V=cdf[limit].tolist(),
            above_order_V=signed[limit + 1 :].sum(axis=0).tolist(),
            projected_within_order_V=projected.sum(axis=0).tolist(),
            **checks,
            max_cumulative_coarse_space_V=np.max(
                abs(projected[:, :, 0].cumsum(axis=0)), axis=0
            ).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("component", choices=["poloidal", "toroidal", "compare"])
    ap.add_argument("--parent", nargs="+", type=Path)
    ap.add_argument("--patches", nargs="+", type=Path)
    ap.add_argument("--heights", nargs="+", type=Path, default=[])
    ap.add_argument("--solution", type=Path)
    ap.add_argument("--observation", type=Path)
    ap.add_argument(
        "--poloidal-check", type=Path, help="Independent sampling of the same solved field."
    )
    ap.add_argument(
        "--spectra", nargs="+", type=Path, help="Poloidal spectrum and all toroidal shell parts."
    )
    ap.add_argument("--paths", type=int, nargs="+", default=[0, 2, 3, 11])
    ap.add_argument("--rule", type=int, nargs=3, default=[6, 14, 257])
    ap.add_argument("--apex-subdivisions", type=int, nargs="+", default=[])
    ap.add_argument("--shell-part", type=int, nargs=2, default=[0, 1], metavar=("INDEX", "COUNT"))
    a = ap.parse_args()
    if (a.solution is None) != (a.observation is None):
        ap.error("Give both the solved rate and its independent observation.")
    if a.component == "compare":
        if a.solution is not None and (not a.spectra or len(a.spectra) < 2):
            ap.error("Give the poloidal spectrum and all toroidal parts for this solution.")
        if a.solution is None:
            compare(a.folder, a.output, a.parent)
        else:
            compare(
                a.folder,
                a.output,
                a.spectra[1:],
                solution=a.solution,
                observation=a.observation,
                poloidal=a.spectra[0],
                poloidal_check=a.poloidal_check,
            )
    else:
        if not a.parent or (a.component == "poloidal" and not a.patches):
            ap.error("Supply the physical source parts for this magnetic component.")
        measure(
            a.folder,
            a.output,
            a.component,
            a.parent,
            a.patches,
            a.paths,
            *a.rule,
            a.apex_subdivisions,
            a.shell_part,
            solution=a.solution,
            observation=a.observation,
            heights=a.heights,
        )
