"""Magnetic work for nested periodic FACs on the closed IGRF tubes.

The prescribed upper step does not directly drive any new current.
The apex redistributions have both longitude phases and a mean;
the unit-integral transfer has only nonzero phases. All magnetic
components use these same sources and keep their work with the open
FACs and separating sheets. No measured voltage defines a column.
"""

import argparse
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from closed_current_completion import trial_modes
from closed_footprint_voltage import path_endpoints
from closed_footprint_work import toroidal_test_load
from common_poloidal_field import global_source_df, radial_trial
from experiments.igrf.closed_tube_currents import (
    apex_cell_edges,
    closed_shell_source_moments,
    longitude_shell_load,
    longitude_transport,
    meridional_shell_load,
    meridional_transport,
    spline_meridional_shell_load,
    spline_meridional_transport,
)
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
from regular_cap_magnetic_work import closed_shell_loads
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, perimeter_harmonics
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from scripts.tools.observe_native_ribbon_flux import ribbon_edges
from shell_current import shell_current_source


def periodic_apex_edges(refine_ends, *, subdivisions=1):
    """Use the eight-cell or end-refined grid, preserving its knots."""
    fine = apex_cell_edges(16)
    edges = fine[[0, 1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 15, 16]] if refine_ends else fine[::2]
    return apex_cell_edges(edges, subdivisions=subdivisions)


def periodic_labels(order, radial_cells=8):
    """Apex profile and real phase: 0, cos(v), sin(v), ... ."""
    phase = np.arange(2 * order + 1)
    profiles = len(apex_cell_edges(radial_cells)) - 3
    return np.array([(p, j) for p in range(profiles) for j in phase if p or j])


def control_endpoints(geo, training, folder, pr):
    """Locate the represented footprint and three unfitted pairs."""
    _, m = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, u = read_arrays(folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[])
    assert m["geometry_sha256"] == u["geometry_sha256"]
    pairs = path_endpoints(
        geo, ClosedRibbonBundle(**m["paths"][-1]), u["units"]["reference_radius_m"] / 1e3
    )
    b = training[0]
    control = [[b.apex, b.longitude + s * b.span, b.du, b.dv] for s in (-0.5, 0.5)]
    return np.concatenate(([control], pairs))


def check_source_quadrature(folder, output, *, subdivisions=1):
    """Cross angle and longitude quadrature of the new physical FACs."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    h = SHBasis(96, 96, legendre_method="scipy")
    ell = np.asarray(h.n)
    apex = periodic_apex_edges(True, subdivisions=subdivisions)
    # Profile zero transfers current; the other indices redistribute
    # it. Positive m is cosine, negative m is sine; include the mean.
    last = len(apex) - 4
    profiles = np.array([0, 0, 1, (last + 1) // 2, last, last, last])
    modes = np.array([64, -48, 48, -64, 64, -64, 0])

    def density(u, v):
        w = longitude_transport(u, 0, 1)[1][:, :1]
        U = spline_meridional_transport(u, 0, apex, 0)[1]
        phase = np.abs(modes) * v[:, None]
        return None, np.column_stack((w, U))[:, profiles] * np.where(
            modes < 0, np.sin(phase), np.cos(phase)
        )

    rules = [(14, 288), (22, 288), (14, 384), (22, 384), (30, 448)]
    radii = apex[0] + (apex[-1] - apex[0]) * np.array([1 / 8, 1 / 2, 7 / 8])
    fields = []
    for r in radii:
        samples = []
        for order, nv in rules:
            b, w = closed_meridian_rule(r, order, turn_panels=2, apex_edges=apex)
            v = np.tile(2 * np.pi * np.arange(nv) / nv, len(b))
            d = np.sqrt(OUTER - r)
            jr, jdf = closed_shell_source_moments(
                geo, h, density, d, np.repeat(b, nv), v, np.repeat(w, nv) * (2 * np.pi / nv)
            )
            samples.append([jr, jdf / d])
        fields.append(samples)
    fields = np.array(fields)
    # Angular L² norms of the radial scalar and DF vector parts.
    norm = 4 * np.pi / (2 * ell + 1)
    weight = np.sqrt(np.stack((norm, norm * ell * (ell + 1))))[..., None]
    error = np.linalg.norm(weight * (fields - fields[:, -1:]), axis=-2) / np.linalg.norm(
        weight * fields[:, -1:], axis=-2
    )
    write_packet(
        output,
        dict(source=fields, degrees=ell, relative_difference=error),
        dict(
            scope=check_source_quadrature.__doc__,
            geometry_sha256=gh,
            radii=radii.tolist(),
            rules=rules,
            profiles=profiles.tolist(),
            signed_orders=modes.tolist(),
            components=["radial current", "tangential DF current"],
            apex_edges=apex.tolist(),
            max_over_radii_and_currents=error.max(axis=(0, 3)).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(
    folder,
    output,
    *,
    order,
    part,
    parts,
    probe=None,
    radial_rule=None,
    shell_rule=None,
    refine_ends=False,
):
    """Integrate the full Poisson energy, with all signed mutuals.

    The source's own support edges and apex spline knots, not the
    locations of observing circuits, determine the new radial rule.
    With no radial rule, replay the archived integration nodes.
    """
    from scipy.linalg.blas import dsyrk

    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, spec = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(spec["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    _, model = read_arrays(folder / "cap-trace-T-refined-20261125.npz", pr, keys=[])
    assert model["geometry_sha256"] == gh
    rule = model["rule"] if shell_rule is None else shell_rule
    if order > rule[1]:
        raise ValueError("The shell field must resolve the periodic current order.")
    q = rule[-1]
    apex = periodic_apex_edges(refine_ends)
    if refine_ends and radial_rule is None:
        raise ValueError("Split radial work at the refined apex knots.")
    if radial_rule is None:
        old, m = read_arrays(
            folder / "regular-open-cap-p3m5-toroidal-fine-20261125.npz",
            pr,
            keys=["radii", "weights"],
        )
        assert gh == m["geometry_sha256"]
        rr, dr = old["radii"], old["weights"]
    else:
        edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges.extend(apex[1:-1])
        rr, dr = gap_shell_quadrature(
            radial_rule[0], apex_edges=edges, min_panel_order=radial_rule[1]
        )
    pairs = control_endpoints(geo, training, folder, pr)
    ends = pairs.reshape(-1, 4)
    angular = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in ends]
    )
    modes, _, ctrl = trial_modes()
    ext = modes[len(ctrl) :]
    labels = periodic_labels(order, apex)
    old_count = full["count"] + 90 + cap.count + len(ext)
    count = old_count + len(labels)
    G = np.zeros((count + len(pairs), count + len(pairs)), order="F")
    ix = np.arange(part, len(rr), parts) if probe is None else np.array([probe])
    for j, i in enumerate(ix):
        r = rr[i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        form.factor()
        # On one physical shell, columns of W are square-root magnetic
        # fields. Their inner products include every interaction.
        W = np.empty((np.prod(form.shape), len(G)), order="F")
        eye = np.eye(src.count)
        for k in range(0, src.count, 8):
            indices = np.arange(k, min(k + 8, src.count))
            radial = src.source_load(eye[:, indices])[..., 0, :]
            # The 90 additional closed returns follow the native 83.
            W[:, indices + 90 * (indices >= 83)] = form.poisson_work_factor(radial)
        start = 83
        for load in closed_shell_loads(form, r, q, training):
            stop = start + load.shape[-1]
            W[:, start:stop] = form.poisson_work_factor(load)
            start = stop
        assert start == 83 + 90
        start = src.count + 90
        load = cap.shell_load(form, r)
        for k in range(0, cap.count, 96):
            part_load = load[..., k : k + 96]
            W[:, start + k : start + k + part_load.shape[-1]] = form.poisson_work_factor(part_load)
        del load, part_load
        start += cap.count
        for load in (
            meridional_shell_load(form, r, 5, 5, quadrature_order=q)[..., ext],
            longitude_shell_load(form, r, order, quadrature_order=q),
            spline_meridional_shell_load(form, r, apex, order, quadrature_order=q),
            toroidal_test_load(form, r, ends, angular, q),
        ):
            stop = start + load.shape[-1]
            W[:, start:stop] = form.poisson_work_factor(load)
            start = stop
        assert start == len(G)
        G = dsyrk(dr[i], W, beta=1, c=G, trans=1, lower=1, overwrite_c=1)
        if j % 4 == 0:
            print("Full toroidal work: shell", j + 1, "of", len(ix), "in part", part, flush=True)
    upper = np.triu_indices(len(G), 1)
    G[upper] = G.T[upper]
    write_packet(
        output,
        dict(
            labels=labels,
            work=G[:count, :count],
            test_cross=G[count:, :count],
            test_self=G[count:, count:],
            shells=ix,
            radii=rr,
            weights=dr,
        ),
        dict(
            scope=toroidal.__doc__,
            component="toroidal",
            order=order,
            old_count=old_count,
            shell_count=len(rr),
            rule=rule,
            apex_edges=apex.tolist(),
            radial_rule=radial_rule,
            geometry_sha256=gh,
            endpoints=pairs.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal(
    folder,
    output,
    *,
    order,
    part,
    parts,
    probe=None,
    refine_ends=False,
    degree=None,
    longitudes=None,
):
    """Integrate the poloidal source on the original radial splines.

    Store the radial loads, not separate magnetic energies per radial
    panel: the Green solve couples those panels. Reconstruct the old
    fields as well, so all pairings use one field integration and its
    harmonic degrees can subsequently be varied without retracing.
    """
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    regular, modes, _ = regular_cap_modes(folder, geo, pr)
    sources = regular.coordinates(modes)
    _, pm = read_arrays(folder / "cap-trace-P-fine-q64-L49-72-20261125.npz", pr, keys=[])
    _, ref = read_arrays(folder / "closed-exchange-refined-source-work-20261125.npz", pr, keys=[])
    assert gh == pm["geometry_sha256"] == ref["geometry_sha256"]
    cap, cm = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cm["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    old_degree, panels, q, ang, old_nv = pm["rule"]
    degree = old_degree if degree is None else degree
    nv = old_nv if longitudes is None else longitudes
    if 2 * order >= nv:
        raise ValueError("Use enough quadrature longitudes to distinguish every current phase.")
    apex = periodic_apex_edges(refine_ends)
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    edges.extend(apex[1:-1])
    b, rr, dr = radial_trial(panels, edges, q)
    indices = (
        np.array_split(np.arange(len(rr)), parts)[part] if probe is None else np.array([probe])
    )
    V = b(rr[indices])
    active = np.flatnonzero(np.any(V, axis=0))
    old, _, ctrl = trial_modes()
    ext = old[len(ctrl) :]
    labels = periodic_labels(order, apex)
    total = native["count"] + 90 + sources["count"] + cap.count + len(ext) + len(labels)
    loads = np.zeros((len(active), len(ell), total))

    def density(u, v):
        closed = distributed_closed_fac(u, v)
        smooth = meridional_transport(u, v, 5, 5)[1][:, ext]
        transfer = longitude_transport(u, v, order)[1]
        redistributed = spline_meridional_transport(u, v, apex, order)[1]
        return None, np.column_stack((closed, smooth, transfer, redistributed))

    for j, i in enumerate(indices):
        r = rr[i]
        d = np.sqrt(OUTER - r)
        beta, bw = closed_meridian_rule(
            r, ref["fine_apex_degree"], turn_panels=ref["fine_turn_panels"], apex_edges=apex
        )
        angle = np.repeat(beta, nv)
        v = np.tile(2 * np.pi * np.arange(nv) / nv, len(beta))
        _, closed = closed_shell_source_moments(
            geo, h, density, d, angle, v, np.repeat(bw, nv) * (2 * np.pi / nv), components=("df",)
        )
        closed /= d
        small = np.zeros((len(ell), 5))
        for k, path in enumerate(training[:5]):
            for x, dl, _ in path.shell_crossings(geo, r, ang):
                small[:, k] += perimeter_harmonics(x, dl, None, h)[0][2]
        small /= (r * r * norm)[:, None]
        df = np.column_stack(
            (
                global_source_df(geo, h, r, native, 128, nv),
                small,
                closed[:, :85],
                global_source_df(geo, h, r, sources, ang, nv),
                cap.shell_harmonics(h, r, radial=False)[1],
                closed[:, 85:],
            )
        )
        for k in np.flatnonzero(V[j, active]):
            loads[k] -= (r * dr[i] * V[j, active[k]]) * df
        if j % 3 == 0:
            print("Poloidal work: shell", j + 1, "of", len(indices), "in part", part, flush=True)
    write_packet(
        output,
        dict(
            labels=labels,
            loads=loads,
            active=active,
            shells=indices,
            radii=rr,
            dr=dr,
            values=b(rr),
            derivative=b(rr, nu=1),
            degrees=ell,
        ),
        dict(
            scope=poloidal.__doc__,
            component="poloidal",
            order=order,
            shell_count=len(rr),
            geometry_sha256=gh,
            rule=[degree, panels, q, ang, nv],
            apex_edges=apex.tolist(),
            source_apex_rule=[ref["fine_apex_degree"], ref["fine_turn_panels"]],
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal_circuit_work(
    geo, full, training, cap, pairs, rr, dr, shell_rule, *, order=48, radial_cells=8
):
    """Magnetic work of virtual closed currents in the shell field.

    Solve Poisson for each test and pair it with every physical source.
    This needs no square current-current matrix or new evolution solve.
    """
    ends = pairs.reshape(-1, 4)
    angular = np.stack(
        [
            cell_fourier_moments(np.array([v]), dv, shell_rule[1], 0)[0, :, 0]
            for _, v, _, dv in ends
        ]
    )
    ext, _, ctrl = trial_modes()
    ext = ext[len(ctrl) :]
    count = full["count"] + 90 + cap.count + len(ext) + len(periodic_labels(order, radial_cells))
    W, K = np.zeros((len(pairs), count)), np.zeros((len(pairs), len(pairs)))
    q = shell_rule[-1]
    for j, (r, dw) in enumerate(zip(rr, dr, strict=True)):
        if r >= max(ends[:, 0] + ends[:, 2]):
            continue
        src = shell_current_source(geo, full, r, shell_rule)
        form = src.form
        form.factor()
        test = toroidal_test_load(form, r, ends, angular, q)
        psi = form.solve(test)
        first = physical_current_pairings(
            src, psi, closed_shell_loads(form, r, q, training), cap.shell_load(form, r)
        )
        extra = (
            meridional_shell_load(form, r, 5, 5, quadrature_order=q)[..., ext],
            longitude_shell_load(form, r, order, quadrature_order=q),
            spline_meridional_shell_load(form, r, radial_cells, order, quadrature_order=q),
        )
        flat = psi.reshape(-1, len(pairs))
        K += dw * (flat.T @ test.reshape(flat.shape))
        W += dw * np.column_stack((first, *[flat.T @ a.reshape(len(flat), -1) for a in extra]))
        if j % 20 == 0:
            print("Native footprint test shell", j + 1, "of", len(rr), flush=True)
    return W, K


def check_shells(folder, output, radial_rule, shell_rule):
    """Measure frozen-rate shell work across actual footprint edges."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    geo, native, training, gh = physical_current_sources(folder, pr)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, settings = full_trial(folder, 64)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(settings["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    s, sm = packet("periodic-current-switch", ["rate"])
    obs, om = packet(
        "periodic-current-independent-circuits", ["toroidal_V", "probe_maximizing_physical_drives"]
    )
    old, tm = packet("periodic-current-T", ["test_cross"])
    original, rm = packet("regular-open-cap-p3m5-toroidal-fine", ["radii", "weights"])
    assert all(m["geometry_sha256"] == gh for m in (sm, om, tm, rm))
    pairs = control_endpoints(geo, training, folder, pr)
    ends = pairs.reshape(-1, 4)
    edges, _ = ribbon_edges(
        [
            dict(region=reg, leg=leg, apex_bounds=u, longitude_bounds=v)
            for reg, leg, _, _, u, v in rm["paths"]
        ]
    )
    original_cuts = [u for reg, _, u, _ in edges if reg == "closed"]
    for b in list(training[:5]) + [ClosedRibbonBundle(**v) for v in rm["bundles"]]:
        original_cuts.extend((b.apex - b.du, b.apex + b.du))
    original_rr, original_dr = gap_shell_quadrature(
        rm["radial_rule"][0], apex_edges=original_cuts, min_panel_order=rm["radial_rule"][1]
    )
    np.testing.assert_array_equal(original_rr, original["radii"])
    np.testing.assert_array_equal(original_dr, original["weights"])
    cuts = np.r_[original_cuts, ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]]
    rr, dr = gap_shell_quadrature(radial_rule[0], apex_edges=cuts, min_panel_order=radial_rule[1])
    W, _ = toroidal_circuit_work(geo, full, training, cap, pairs, rr, dr, shell_rule)
    rates = s["rate"][-1, -1]
    unit = sm["voltage_unit"]
    drives = obs["probe_maximizing_physical_drives"][-1, -1]
    direct = np.take(obs["toroidal_V"][-1, -1, -1, -1], [0, 7, 8, 9], axis=0)
    native = unit * (old["test_cross"] @ rates)
    refined = unit * (W @ rates)
    write_packet(
        output,
        dict(
            test_cross=W,
            radii=rr,
            weights=dr,
            voltage_V=refined,
            native_V=native,
            geographic_V=direct,
            drives=drives,
        ),
        dict(
            scope=check_shells.__doc__,
            geometry_sha256=gh,
            radial_rule=radial_rule,
            shell_rule=shell_rule,
            signed_refined_minus_original_V=np.sum((refined - native) * drives, axis=1).tolist(),
            signed_geographic_minus_refined_V=np.sum((direct - refined) * drives, axis=1).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("component", choices=("toroidal", "poloidal", "test-shells", "check-source"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--order", type=int, default=48)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--probe", type=int)
    p.add_argument("--radial-rule", type=int, nargs=2, default=None)
    p.add_argument("--shell-rule", type=int, nargs=4, default=None)
    p.add_argument(
        "--refine-ends", action="store_true", help="Bisect the two apex cells at each end."
    )
    p.add_argument(
        "--apex-subdivisions", type=int, default=1, help="Subdivide each cell in check-source."
    )
    p.add_argument("--degree", type=int, help="Poloidal field degree.")
    p.add_argument("--longitudes", type=int, help="Poloidal source quadrature in apex longitude.")
    a = p.parse_args()
    if a.component == "check-source":
        check_source_quadrature(a.folder, a.output, subdivisions=a.apex_subdivisions)
        p.exit()
    if a.apex_subdivisions != 1:
        p.error("--apex-subdivisions selects the physical sources for check-source.")
    if a.component == "test-shells":
        check_shells(
            a.folder, a.output, a.radial_rule or (64, 4), a.shell_rule or (48, 48, 224, 10)
        )
        p.exit()
    if not 0 <= a.part < a.parts:
        p.error("Use part 0, ..., parts-1.")
    integrate = toroidal if a.component == "toroidal" else poloidal
    options = (
        dict(radial_rule=a.radial_rule, shell_rule=a.shell_rule)
        if a.component == "toroidal"
        else dict(degree=a.degree, longitudes=a.longitudes)
    )
    integrate(
        a.folder,
        a.output,
        order=a.order,
        part=a.part,
        parts=a.parts,
        probe=a.probe,
        refine_ends=a.refine_ends,
        **options,
    )
