"""Test IGRF induction on a geometry-selected ring of finite ribbons."""

import argparse
from pathlib import Path

import numpy as np
from closed_switch_work import unit_drive_operator
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import read_arrays


def footprints(output, solution, *, longitude_offset_deg=0.0, longitude_count=8, width_km=250.0):
    """Define equal-width test footprints without reading a field."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    _, um = read_arrays(
        solution.parent / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    geo, _, tubes, gh = physical_current_sources(solution.parent, pr)
    assert gh == um["geometry_sha256"] == sm["geometry_sha256"]
    control = tubes[0]
    re_km = um["units"]["reference_radius_m"] / 1000
    # Only the first entry is the known 250 km control. Select every
    # other centre by geometry, without reading a current or voltage.
    if longitude_count < 1 or width_km <= 0:
        raise ValueError("Use at least one longitude and a positive physical footprint width.")
    ring = [
        ClosedRibbonBundle.at_footprint(
            geo, control.apex, lon, control.span, fwhm_km=width_km, earth_radius_km=re_km
        )
        for lon in np.deg2rad(
            longitude_offset_deg + (360 / longitude_count) * np.arange(longitude_count)
        )
    ]
    bundles = [control, *ring]
    ends = [
        [[b.apex, b.longitude + sign * b.span / 2, b.du, b.dv] for sign in (-1, 1)]
        for b in bundles
    ]
    write_packet(
        output,
        dict(endpoints=ends, apex_longitude_rad=[b.longitude for b in bundles]),
        dict(
            scope=footprints.__doc__,
            longitude_offset_deg=longitude_offset_deg,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            voltage_unit=sm["voltage_unit"],
            fwhm_km_at_leg_zero=width_km,
            index_order="existing 250 km control, then uniformly spaced traced apex longitudes",
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_fac_flux(output, trials, grid, field):
    """Observe each closed FAC field on the same physical ribbons."""
    from green_switch_iteration import green_perimeter_work
    from kompe import SHBasis

    pr = {}
    f, fm = read_arrays(trials, pr, keys=["endpoints"])
    g, gm = read_arrays(
        grid, pr, keys=["source_radii", "degree", "order", "radial_edges", "offsets"]
    )
    b, bm = read_arrays(field, pr, keys=["current_df", "source_radii"])
    geo, _, _, gh = physical_current_sources(grid.parent, pr)
    assert gh == fm["geometry_sha256"] == gm["geometry_sha256"] == bm["geometry_sha256"]
    assert bm["candidate_sha256"] == gm["sha256"] and bm["component"] == "poloidal"
    assert fm["solution_sha256"] == gm["solution_sha256"] == bm["solution_sha256"]
    np.testing.assert_array_equal(g["source_radii"], b["source_radii"])
    L = int(g["degree"].max())
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, g["degree"])
    np.testing.assert_array_equal(sh.m, g["order"])
    flux = green_perimeter_work(
        geo,
        sh,
        f["endpoints"],
        g["radial_edges"],
        g["source_radii"],
        np.split(b["current_df"], g["offsets"][1:-1]),
    )
    write_packet(
        output,
        dict(poloidal_V=fm["voltage_unit"] * flux),
        dict(
            scope=poloidal_fac_flux.__doc__,
            geometry_sha256=gh,
            footprints_sha256=fm["sha256"],
            sources_sha256=bm["directions_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def longitude_band_ring_check(
    output, step, parent_observers, sources, green, grid, shells, footprints, *, test_order
):
    """Observe the new free solution on the two physical rings.

    Reuse the measured flux rows of the retained currents at their
    *new* amplitudes. For the added FACs integrate the curved poloidal
    perimeter and solve the reciprocal toroidal problem: put the
    compact observer on the shell and test its field with the FAC.
    The three named circuits also have a forward (FAC-first) check.
    """
    from apex_height_work import angular_band_factors
    from closed_footprint_work import toroidal_test_load
    from green_switch_iteration import green_perimeter_work
    from kompe import SHBasis
    from localized_cap_currents import cell_fourier_moments
    from ribbon_source_observer import unreachable_voltage
    from shell_current import shell_current_source
    from surface_form import poisson_inverse

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "span_coefficients",
            "paths",
            "native_poloidal_V",
            "native_toroidal_V",
            "poloidal_work",
            "toroidal_work",
        ],
    )
    o, om = read_arrays(
        parent_observers,
        pr,
        keys=[
            "poloidal_V",
            "native_toroidal_V",
            "physical_ring_V",
            "fixed_drive",
            "apex_longitude_rad",
            "paths",
        ],
    )
    a, am = read_arrays(
        sources, pr, keys=["signed_order", "meridional_return", "longitude_return", "apex_edges"]
    )
    g, gm = read_arrays(green, pr, keys=["current_df", "source_radii"])
    c, cm = read_arrays(
        grid, pr, keys=["source_radii", "offsets", "radial_edges", "degree", "order"]
    )
    b, bm = read_arrays(shells, pr, keys=["radii", "weights"])
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    trace, tm = read_arrays(
        grid.parent / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["endpoints", "paths"]
    )
    geo, native, _, gh = physical_current_sources(grid.parent, pr)
    assert gh == am["geometry_sha256"] == fm["geometry_sha256"] == tm["geometry_sha256"]
    assert om["step_sha256"] == am["step_sha256"] == km["step_sha256"]
    assert km["sources_sha256"] == gm["directions_sha256"] == am["sha256"]
    assert km["solution_sha256"] == fm["solution_sha256"] == cm["solution_sha256"]
    assert km["candidate_sha256"] == gm["candidate_sha256"] == cm["sha256"]
    assert (
        bm["sha256"] == om["radial_sha256"] == km["radial_sha256"]
        and om["native_rule"] == km["rule"]
    )
    assert fm["sha256"] in om["provenance"].values()
    np.testing.assert_array_equal(k["paths"], o["paths"])
    np.testing.assert_array_equal(f["apex_longitude_rad"], o["apex_longitude_rad"])
    np.testing.assert_array_equal(c["source_radii"], g["source_radii"])
    check = trace["endpoints"][[trace["paths"].tolist().index(i) for i in k["paths"]]]
    ends = np.concatenate((f["endpoints"], check)).reshape(-1, 4)
    L = int(max(c["degree"]))
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, c["degree"])
    np.testing.assert_array_equal(sh.m, c["order"])
    P = green_perimeter_work(
        geo,
        sh,
        ends,
        c["radial_edges"],
        c["source_radii"],
        np.split(g["current_df"], c["offsets"][1:-1]),
    )
    first, last = int(a["signed_order"][0]), int(-a["signed_order"][-1])
    band = np.vstack((a["longitude_return"][None], a["meridional_return"]))
    rule = km["rule"]
    moments = np.stack(
        [
            cell_fourier_moments(np.array([v]), width, rule[1], 0)[0, :, 0]
            for _, v, _, width in ends
        ]
    )
    T = np.zeros_like(P)
    for r, dr in zip(b["radii"], b["weights"], strict=True):
        form = shell_current_source(geo, native, r, rule).form
        observer = toroidal_test_load(form, r, ends, moments, test_order)
        psi = poisson_inverse(form, rtol=1e-11)[0](observer)
        radial, phase = angular_band_factors(form, r, a["apex_edges"], first, last, rule[-1])
        T += dr * np.pi * np.einsum("qi,qmo,imk->ok", radial, psi[:, phase], band, optimize=True)

    X = k["span_coefficients"]
    nr = len(f["endpoints"])
    n = o["poloidal_V"].shape[1]
    P *= am["voltage_unit"]
    T *= am["voltage_unit"]
    RP = np.column_stack((o["poloidal_V"], P)) @ X
    RT = np.column_stack((o["native_toroidal_V"], T)) @ X
    H = k["poloidal_work"] + k["toroidal_work"]
    # Keep the old equations satisfied while giving the new FACs every
    # possible amplitude. This range bound is not used in the solve.
    retained = o["poloidal_V"] + o["native_toroidal_V"]
    response, missing, singular = unreachable_voltage(
        H[:n, :n], H[:n, n:], retained[:nr], (P + T)[:nr], (RP + RT)[0, :nr]
    )
    write_packet(
        output,
        dict(
            apex_longitude_rad=f["apex_longitude_rad"],
            fixed_drive=o["fixed_drive"],
            poloidal_V=RP[:, :nr],
            toroidal_V=RT[:, :nr],
            added_fac_V=(P + T) @ X[:, n:],
            retained_change_V=retained @ (X[-1, :n] - X[0, :n]),
            voltage_per_new_fac=response,
            unreachable_ring_V=missing,
            response_singular_values=singular,
            parent_physical_replay_V=(RP + RT)[0, :nr] - o["physical_ring_V"][0, :, -1],
            named_poloidal_replay_V=RP[:, nr:] - k["native_poloidal_V"],
            named_reciprocity_V=RT[:, nr:] - k["native_toroidal_V"],
        ),
        dict(
            scope=longitude_band_ring_check.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=gh,
            rule=rule,
            footprint_test_order=test_order,
            footprints_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def physical_poloidal_flux(
    output,
    trials,
    solution,
    step,
    grid,
    sources,
    fine_field,
    *,
    degree,
    interval,
    source_refinement=1,
):
    """Reproject the physical currents beyond the solved degree.

    Keep the same rates, traced FACs, sheets and radial source nodes.
    Record signed voltages by source family and harmonic degree so
    the native field is an independent overlap check, not an input.
    """
    from green_apex_fields import closed_apex_spectrum
    from green_switch_iteration import flux_by_degree, green_perimeter_weights
    from kompe import SHBasis
    from poloidal_current_spectrum import current_spectrum

    pr = {}
    f, fm = read_arrays(trials, pr, keys=["endpoints"])
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    k, km = read_arrays(step, pr, keys=["old_physical_currents", "fine_coefficients"])
    g, gm = read_arrays(grid, pr, keys=["radial_edges", "source_radii", "offsets", "degree"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    _, bm = read_arrays(fine_field, pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (fm, sm, km, gm, ym, bm, parent))
    assert all(m["solution_sha256"] == sm["sha256"] for m in (fm, km, gm, ym, bm))
    assert ym["sha256"] == km["sources_sha256"] == bm["directions_sha256"]
    assert sm["baseline_sha256"] == parent["sha256"] and bm["candidate_sha256"] == gm["sha256"]
    lo, hi = interval
    edges, rr, off = g["radial_edges"], g["source_radii"], g["offsets"]
    if not 0 <= lo < hi < len(edges) or degree < int(max(g["degree"])):
        raise ValueError(
            "Cover physical source intervals and at least the solved harmonic degree."
        )
    basis = SHBasis(degree, degree, legendre_method="scipy")
    old = np.concatenate(k["old_physical_currents"][[0, -1]], axis=1)
    fac = y["fine_currents"] @ np.concatenate(k["fine_coefficients"][[0, -1]], axis=1)
    original = current_spectrum(
        solution.parent,
        geo,
        native,
        tubes,
        s,
        sm,
        parent,
        pr,
        old,
        source_refinement=source_refinement,
    )
    source_rule = np.ceil(np.asarray(bm["source_quadrature"]) * source_refinement).astype(int)
    ends = f["endpoints"]
    flux = np.zeros((hi - lo, degree + 1, len(ends), 2, old.shape[1]))
    weights = green_perimeter_weights(geo, basis, ends, edges, rr, off, range(lo, hi))
    for i, W in weights:
        df = []
        for r in rr[off[i] : off[i + 1]]:
            added = closed_apex_spectrum(geo, basis, r, y["apex_edges"], fac, *source_rule)[1]
            df.append(np.stack((original(basis, r), added), axis=1))
        flux[i - lo] = flux_by_degree(basis.n, W, np.stack(df))
        print("Physical ribbon source interval", i, flush=True)
    write_packet(
        output,
        dict(
            intervals=np.arange(lo, hi),
            poloidal_by_degree_V=fm["voltage_unit"] * flux.reshape(*flux.shape[:-1], 2, -1),
        ),
        dict(
            scope=physical_poloidal_flux.__doc__,
            geometry_sha256=gh,
            footprints_sha256=fm["sha256"],
            step_sha256=km["sha256"],
            grid_sha256=gm["sha256"],
            sources_sha256=ym["sha256"],
            source_quadrature=source_rule.tolist(),
            source_refinement=source_refinement,
            count=len(edges) - 1,
            axes="source interval, geographic degree, ribbon, original/released FAC, previous/new rates, drive",
            provenance=pr,
        ),
        source=__file__,
    )


def radial_current(
    output, solution, step, shells, sources, *, degree, interval, source_rule, source_refinement=1
):
    """Project the total crossing current on geographic shells.

    Retain the parent and new free rates. These harmonics can be
    observed on any finite footprint without a shell Poisson solve.
    """
    from hashlib import sha256

    import poloidal_current_spectrum
    from green_apex_fields import closed_apex_spectrum
    from kompe import SHBasis

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", "fine_coefficients"])
    g, gm = read_arrays(shells, pr, keys=["radii", "weights"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, km, gm, ym))
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert km["radial_sha256"] == gm["sha256"] and km["sources_sha256"] == ym["sha256"]
    assert sm["baseline_sha256"] == pm["sha256"]
    code = Path(poloidal_current_spectrum.__file__)
    pr[str(code)] = sha256(code.read_bytes()).hexdigest()
    lo, hi = interval
    if not 0 <= lo < hi <= len(g["radii"]):
        raise ValueError("Choose a nonempty subset of the physical shells.")
    # Observe the constant before using the mean-free Poisson inverse.
    # Charge balance is a source property, not a choice of gauge.
    basis = SHBasis(degree, degree, mean_free=False, legendre_method="scipy")
    old = np.concatenate(k["old_physical_currents"][[0, -1]], axis=1)
    fac = y["fine_currents"] @ np.concatenate(k["fine_coefficients"][[0, -1]], axis=1)
    original = poloidal_current_spectrum.current_spectrum(
        solution.parent,
        geo,
        native,
        tubes,
        s,
        sm,
        pm,
        pr,
        old,
        source_refinement=source_refinement,
    )
    base_rule = list(source_rule)
    source_rule = np.ceil(np.asarray(base_rule) * source_refinement).astype(int).tolist()
    jr = []
    for i in range(lo, hi):
        r = g["radii"][i]
        added, _ = closed_apex_spectrum(
            geo, basis, r, y["apex_edges"], fac, *source_rule, components=("radial",)
        )
        jr.append(original(basis, r, component="radial") + added)
        print(f"Geographic crossing current: shell {i}, r={r:.6f}", flush=True)
    radii = g["radii"][lo:hi]
    jr = np.stack(jr).reshape(hi - lo, len(basis.n), 2, -1)
    ell, order = np.asarray(basis.n), np.asarray(basis.m)
    positive = ell > 0
    write_packet(
        output,
        dict(
            indices=np.arange(lo, hi),
            radii=radii,
            weights=g["weights"][lo:hi],
            degree=ell[positive],
            order=order[positive],
            drives=k["drives"],
            jr=jr[:, positive],
            net_current=4 * np.pi * radii[:, None, None] ** 2 * jr[:, ~positive][:, 0],
        ),
        dict(
            scope=radial_current.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            radial_sha256=gm["sha256"],
            sources_sha256=ym["sha256"],
            base_released_fac_quadrature=base_rule,
            released_fac_quadrature=source_rule,
            source_refinement=source_refinement,
            shell_count=len(g["radii"]),
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal_harmonic_work(degrees, radius, jr, moments):
    """Pair the radial vector potential with footprint and source.

    In audit units, -Delta_Omega A_r = r² j_r. In real Schmidt
    harmonics, A_lm = r² j_lm / [l(l+1)]. A test supplies the actual
    integral of g Y_lm, whereas each current coefficient multiplies
    Y_lm. The latter pairing therefore carries its angular norm.
    """
    count = int(max(degrees)) + 1
    flux = np.zeros((count, moments.shape[1], jr.shape[1]))
    energy = np.zeros((count, jr.shape[1], jr.shape[1]))
    test_power = np.zeros((count, moments.shape[1]))
    for ell in np.unique(degrees):
        take = degrees == ell
        charge = radius**2 * jr[take]
        potential = charge / (ell * (ell + 1))
        g = moments[take]
        norm = 4 * np.pi / (2 * ell + 1)
        flux[ell] = g.T @ potential
        energy[ell] = norm * (charge.T @ potential)
        test_power[ell] = np.sum(g * g, axis=0) / norm
    return flux, energy, test_power


def poloidal_perimeter_geometry(
    output, footprints, *, degree, radial_order, path_order, min_degree=1
):
    """Integrate traced perimeter moments without reading a solution."""
    from closed_footprint_voltage import poloidal_perimeters
    from kompe import SHBasis

    pr = {}
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    geo, _, _, gh = physical_current_sources(footprints.parent, pr)
    assert fm["geometry_sha256"] == gh
    sh = SHBasis(degree, degree, min_degree=min_degree, legendre_method="scipy")
    ends, index = np.unique(f["endpoints"].reshape(-1, 4), axis=0, return_inverse=True)
    rr, moments = poloidal_perimeters(geo, sh, ends, radial_order, path_order)
    write_packet(
        output,
        dict(
            radius=np.concatenate(rr),
            moments=np.concatenate(moments),
            offsets=np.r_[0, np.cumsum([len(r) for r in rr])],
            pair_indices=index.reshape(-1, 2),
            endpoints=f["endpoints"],
            apex_longitude_rad=f["apex_longitude_rad"],
            degree=sh.n,
            order=sh.m,
        ),
        dict(
            scope=poloidal_perimeter_geometry.__doc__,
            geometry_sha256=gh,
            solution_sha256=fm["solution_sha256"],
            footprints_sha256=fm["sha256"],
            voltage_unit=fm["voltage_unit"],
            radial_order=radial_order,
            path_order=path_order,
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_ribbon_flux(output, grid, mixtures, footprints, parts, *, rule=None, bounds=None):
    """Observe Br on traced perimeters without the work matrix."""
    from grazing_closed_flux import radial_current_to_br
    from poloidal_current_spectrum import switch_radial_nodes

    pr = {}
    _, km = read_arrays(mixtures, pr, keys=[])
    nodes, off, edges, rule_hash = switch_radial_nodes(grid, rule, km, pr)
    if bounds is None:
        bounds = (edges[0], edges[-1])
    if not (bounds[0] < bounds[1] and all(r in edges for r in bounds)):
        raise ValueError("Select a nonempty source region bounded by actual panel edges.")
    selected = np.flatnonzero((edges[:-1] >= bounds[0]) & (edges[1:] <= bounds[1]))
    banks, hashes = [], []
    for path in footprints:
        b, bm = read_arrays(path, pr)
        assert bm["geometry_sha256"] == km["geometry_sha256"]
        assert bm["solution_sha256"] == km["solution_sha256"]
        if banks:
            np.testing.assert_array_equal(banks[0][0]["degree"], b["degree"])
            np.testing.assert_array_equal(banks[0][0]["order"], b["order"])
        banks.append((b, bm["voltage_unit"]))
        hashes.append(bm["footprints_sha256"])

    # Evaluate B only once at each distinct radius. No interpolation of
    # B between observing radii or fitted circuit voltages is involved.
    rr = np.unique(np.concatenate([b["radius"] for b, _ in banks]))
    degree = banks[0][0]["degree"]
    degrees = np.unique(degree)
    modes = [np.flatnonzero(degree == ell) for ell in degrees]
    seen, spectra = [], {}
    for path in parts:
        p, pm = read_arrays(path, pr, keys=["indices", "radii", "degree", "order", "df"])
        assert pm["mixtures_sha256"] == km["sha256"] and pm["radial_sha256"] == rule_hash
        np.testing.assert_array_equal(p["degree"], degree)
        np.testing.assert_array_equal(p["order"], banks[0][0]["order"])
        ix = p["indices"]
        panels = np.flatnonzero((ix[0] <= off[:-1]) & (off[1:] <= ix[-1] + 1))
        np.testing.assert_array_equal(ix, np.arange(off[panels[0]], off[panels[-1] + 1]))
        np.testing.assert_array_equal(p["radii"], nodes[ix])
        for i in np.intersect1d(panels, selected):
            a, b = off[i : i + 2]
            spectra[i] = p["df"][a - ix[0] : b - ix[0]]
            seen.append(i)
    if sorted(seen) != list(selected):
        raise ValueError("Measure every poloidal source interval exactly once.")

    # Compare the same physical source regions on different rules.
    # Sum signed fields, never RMS voltages, across those regions.
    original, _ = read_arrays(grid, pr, keys=["radial_edges"])
    parent = original["radial_edges"]
    region = np.searchsorted(parent, edges[selected], side="right") - 1
    if np.any(edges[selected + 1] > parent[region + 1]):
        raise ValueError("The source mesh must preserve the original Green panel edges.")
    pieces, support = [], []
    radii_in_bank = [np.searchsorted(rr, b["radius"]) for b, _ in banks]
    for group in np.unique(region):
        panels = selected[region == group]
        support.append([edges[panels[0]], edges[panels[-1] + 1]])
        # The radial Green map depends on degree, not on longitude
        # order or current. Integrate each degree's field directly:
        # no radius x all harmonics x all currents volume is needed.
        J = np.concatenate([spectra[i] for i in panels])
        green = np.empty((len(rr), len(degrees), len(J)))
        start = 0
        for i in panels:
            a, b = off[i : i + 2]
            for j in range(0, len(rr), 64):
                rows = slice(j, j + 64)
                ri, G = radial_current_to_br(degrees, rr[rows], *edges[i : i + 2], b - a)
                np.testing.assert_allclose(ri, nodes[a:b], atol=3e-16, rtol=0)
                green[rows, :, start : start + b - a] = G
            start += b - a
        by_degree = []
        for h, at in enumerate(modes):
            Br = (green[:, h] @ J[:, at].reshape(len(J), -1)).reshape(len(rr), len(at), -1)
            values = []
            for (bank, unit), rows in zip(banks, radii_in_bank, strict=True):
                # Moments include the radial weights on each traced leg.
                paired = np.einsum("rm,rmf->rf", bank["moments"][:, at], Br[rows])
                legs = np.add.reduceat(paired, bank["offsets"][:-1], axis=0)
                first, second = bank["pair_indices"].T
                values.append(unit * (legs[first] - legs[second]))
            by_degree.append(np.concatenate(values))
        pieces.append(by_degree)
    pieces = np.stack(pieces)  # source region, harmonic degree, circuit, field
    write_packet(
        output,
        dict(
            poloidal_V=pieces.sum(axis=(0, 1)),
            poloidal_V_by_source_region=pieces.sum(axis=1),
            poloidal_V_by_degree=pieces.sum(axis=0),
            poloidal_V_by_source_region_and_degree=pieces,
            degree=degrees,
            source_regions=support,
            footprint_offsets=np.r_[0, np.cumsum([len(b["pair_indices"]) for b, _ in banks])],
            apex_longitude_rad=np.concatenate([b["apex_longitude_rad"] for b, _ in banks]),
        ),
        dict(
            scope=poloidal_ribbon_flux.__doc__,
            step_sha256=km["step_sha256"],
            geometry_sha256=km["geometry_sha256"],
            radial_sha256=rule_hash,
            mixtures_sha256=km["sha256"],
            source_radius_bounds=list(bounds),
            full_radial_support=len(selected) == len(edges) - 1,
            footprints_sha256=hashes,
            fields=km["fields"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_witness_dual(output, field, witness, footprints):
    """Pull signed ribbon voltages back to the physical source nodes."""
    from grazing_closed_flux import radial_current_to_br

    pr = {}
    f, fm = read_arrays(
        field, pr, keys=["radial_edges", "source_radii", "offsets", "degree", "order"]
    )
    w, wm = read_arrays(witness, pr, keys=["circuit_weights"])
    assert (
        fm["step_sha256"] == wm["step_sha256"] and fm["geometry_sha256"] == wm["geometry_sha256"]
    )
    W = w["circuit_weights"]
    radii = [read_arrays(path, pr, keys=["radius"])[0]["radius"] for path in footprints]
    rr = np.unique(np.concatenate(radii))
    # Sum the oriented perimeter moments before applying the Green
    # kernel; no separate magnetic solve per physical current or site.
    ell = f["degree"]
    M = np.zeros((len(rr), len(ell), W.shape[1]))
    start = 0
    for path, r, expected in zip(footprints, radii, wm["footprints_sha256"], strict=True):
        b, bm = read_arrays(
            path, pr, keys=["moments", "offsets", "pair_indices", "degree", "order"]
        )
        assert (
            bm["footprints_sha256"] == expected and bm["geometry_sha256"] == fm["geometry_sha256"]
        )
        assert (
            bm["solution_sha256"] == fm["solution_sha256"]
            and bm["voltage_unit"] == wm["voltage_unit"]
        )
        np.testing.assert_array_equal(b["degree"], ell)
        np.testing.assert_array_equal(b["order"], f["order"])
        pairs = b["pair_indices"][1:]  # omit each bank's control
        weights = W[start : start + len(pairs)]
        start += len(pairs)
        coeff = np.zeros((len(b["offsets"]) - 1, W.shape[1]))
        np.add.at(coeff, pairs[:, 0], weights)
        np.add.at(coeff, pairs[:, 1], -weights)
        for a, z, v in zip(b["offsets"][:-1], b["offsets"][1:], coeff, strict=True):
            dest = np.searchsorted(rr, r[a:z])
            np.add.at(M, dest, b["moments"][a:z, :, None] * (bm["voltage_unit"] * v))
    assert start == len(W)
    dual = np.zeros((len(f["source_radii"]), len(ell), W.shape[1]))
    degrees = np.unique(ell)
    modes = [np.flatnonzero(ell == degree) for degree in degrees]
    for i, (a, z) in enumerate(zip(f["offsets"][:-1], f["offsets"][1:], strict=True)):
        for j in range(0, len(rr), 64):
            at = slice(j, j + 64)
            nodes, G = radial_current_to_br(degrees, rr[at], *f["radial_edges"][i : i + 2], z - a)
            np.testing.assert_allclose(nodes, f["source_radii"][a:z], rtol=0, atol=3e-16)
            for h, ids in enumerate(modes):
                T = G[:, h].T @ M[at][:, ids].reshape(len(G), -1)
                dual[a:z, ids] += T.reshape(z - a, len(ids), -1)
    write_packet(
        output,
        dict(perimeter_dual_V=dual),
        dict(
            scope=poloidal_witness_dual.__doc__,
            field_sha256=fm["sha256"],
            witness_sha256=wm["sha256"],
            radial_sha256=fm["radial_sha256"],
            step_sha256=fm["step_sha256"],
            geometry_sha256=fm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_region_balance(output, coarse_field, mixed_field, mixed_rule, local_work, voltages):
    """Separate local and mutual work after a regional refinement."""
    pr = {}
    local, lm = read_arrays(
        local_work, pr, keys=["source_work", "volume_work", "source_bounds", "orders"]
    )
    _, rm = read_arrays(mixed_rule, pr, keys=[])
    np.testing.assert_array_equal(rm["source_radius_bounds"], local["source_bounds"])
    energies, rules = [], []
    for path, orders in zip((coarse_field, mixed_field), local["orders"][[0, -1]], strict=True):
        f, fm = read_arrays(
            path, pr, keys=["source_work", "volume_work", "offsets", "radial_edges"]
        )
        assert fm["mixtures_sha256"] == lm["mixtures_sha256"]
        assert fm["fields"] == ["parent", "new minus parent"]
        use = (f["radial_edges"][:-1] >= local["source_bounds"][0]) & (
            f["radial_edges"][1:] <= local["source_bounds"][1]
        )
        np.testing.assert_array_equal(np.diff(f["offsets"])[use], orders)
        # Sum both rate components before taking the 304-current work.
        energies.append([f[k].sum() for k in ("source_work", "volume_work")])
        rules.append(fm["radial_sha256"])
    assert rules == [rm["original_rule_sha256"], rm["sha256"]]
    W = np.stack([local[k].sum(axis=0) for k in ("source_work", "volume_work")])
    # The first local fields are fine and coarse-minus-fine.
    # Subtracting their self energies alone omits all outside sources.
    local_change = -2 * W[:, 0, 1] - W[:, 1, 1]
    full_change = np.subtract(energies[1], energies[0])
    values, hashes = [], []
    expected = [*rules, rm["original_rule_sha256"], rm["refined_rule_sha256"]]
    for i, (path, radial_hash) in enumerate(zip(voltages, expected, strict=True)):
        f, fm = read_arrays(path, pr, keys=["poloidal_V", "footprint_offsets"])
        assert fm["mixtures_sha256"] == lm["mixtures_sha256"]
        assert fm["full_radial_support"] == (i < 2)
        assert fm["radial_sha256"] == radial_hash
        if i >= 2:
            np.testing.assert_array_equal(fm["source_radius_bounds"], local["source_bounds"])
            assert radial_hash in lm["provenance"].values()
        hashes.append(fm["footprints_sha256"])
        rows = np.delete(np.arange(len(f["poloidal_V"])), f["footprint_offsets"][:-1])
        values.append(f["poloidal_V"][rows])
    assert all(h == hashes[0] for h in hashes)
    coarse, mixed, old_region, new_region = values
    write_packet(
        output,
        dict(
            whole_work=energies,
            whole_work_change=full_change,
            local_self_work_change=local_change,
            cross_work_with_other_regions=full_change - local_change,
            difference_field_work=W[:, 1, 1],
            solved_rate_voltage_change_V=np.cumsum(mixed - coarse, axis=1),
            voltage_additivity_defect_V=(mixed - coarse) - (new_region - old_region),
        ),
        dict(
            scope=poloidal_region_balance.__doc__,
            step_sha256=lm["step_sha256"],
            mixtures_sha256=lm["mixtures_sha256"],
            work_axes=["source pairing", "volume integral"],
            footprints_sha256=hashes[0],
            provenance=pr,
        ),
        source=__file__,
    )


def geographic_toroidal(output, fields, footprints, *, quadrature, shell=None):
    """Observe geographic shell fields on traced, finite footprints.

    Store work by degree; do not assume an extrapolated tail.
    Source and observation rules are independent. Energy includes all
    source cross terms, including volume FACs and separating sheets.
    """
    from kompe import SHBasis
    from ribbon_field_projection import footprint_moments

    pr = {}
    b, bm = read_arrays(fields, pr)
    geo, _, _, gh = physical_current_sources(footprints[0].parent, pr)
    assert bm["geometry_sha256"] == gh
    ends, lons, hashes = [], [], []
    unit = None
    for path in footprints:
        f, fm = read_arrays(path, pr, keys=["endpoints", "apex_longitude_rad"])
        assert fm["geometry_sha256"] == gh and fm["solution_sha256"] == bm["solution_sha256"]
        if unit is not None and fm["voltage_unit"] != unit:
            raise ValueError("All footprints must use the same physical voltage unit.")
        unit = fm["voltage_unit"]
        ends.append(f["endpoints"])
        lons.append(f["apex_longitude_rad"])
        hashes.append(fm["sha256"])
    # Integrate identical control footprints only once. Do not
    # identify distinct circuits merely because their sites are close.
    packed, restore = np.unique(np.vstack(ends).reshape(-1, 8), axis=0, return_inverse=True)
    pairs = packed.reshape(-1, 2, 4)
    degree = b["degree"]
    L = int(max(degree))
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, degree)
    np.testing.assert_array_equal(sh.m, b["order"])
    ns, nd = b["jr"].shape[2:]
    flux = np.zeros((L + 1, len(pairs), ns * nd))
    energy = np.zeros((L + 1, ns * nd, ns * nd))
    test_power = np.zeros((L + 1, len(pairs)))
    density_norm = np.zeros(len(pairs))
    take = np.arange(len(b["indices"]))
    if shell is not None:
        take = np.flatnonzero(b["indices"] == shell)
        if len(take) != 1:
            raise ValueError("The requested physical shell must occur once in this field packet.")
    for i in take:
        r, dr, jr = b["radii"][i], b["weights"][i], b["jr"][i]
        M = np.zeros((len(degree), len(pairs)))
        for j in np.flatnonzero(r < (pairs[..., 0] + pairs[..., 2]).max(axis=1)):
            M[:, j], norm2 = footprint_moments(geo, r, pairs[j], sh, quadrature)
            density_norm[j] += dr * norm2
        F, E, G = toroidal_harmonic_work(degree, r, jr.reshape(len(degree), -1), M)
        flux += dr * F
        energy += dr * E
        test_power += dr * G
    write_packet(
        output,
        dict(
            indices=b["indices"][take],
            drives=b["drives"],
            ring_offsets=np.r_[0, np.cumsum([len(t) for t in ends])],
            longitude_rad=np.concatenate(lons),
            toroidal_by_degree_V=unit * flux[:, restore].reshape(L + 1, len(restore), ns, nd),
            energy_by_degree=energy,
            footprint_power_by_degree=test_power[:, restore],
            footprint_density_norm=density_norm[restore],
        ),
        dict(
            scope=geographic_toroidal.__doc__,
            step_sha256=bm["step_sha256"],
            geometry_sha256=gh,
            radial_sha256=bm["radial_sha256"],
            footprints_sha256=hashes,
            quadrature=quadrature,
            released_fac_quadrature=bm["released_fac_quadrature"],
            # The first native packets predate variable source rules.
            source_refinement=bm.get("source_refinement", 1),
            voltage_unit=unit,
            shell_count=bm["shell_count"],
            provenance=pr,
        ),
        source=__file__,
    )


def geographic_shell_integrals(parts, step, drives, footprints, counts, pr):
    """Integrate flux and work on one complete radial rule."""
    sums = dict.fromkeys(
        (
            "toroidal_by_degree_V",
            "energy_by_degree",
            "footprint_power_by_degree",
            "footprint_density_norm",
        ),
        0,
    )
    seen, rules = [], set()
    for path in parts:
        a, am = read_arrays(path, pr)
        assert step["sha256"] == am["step_sha256"] and step["radial_sha256"] == am["radial_sha256"]
        assert am["footprints_sha256"] == footprints
        np.testing.assert_array_equal(drives, a["drives"])
        off = a["ring_offsets"]
        np.testing.assert_array_equal(np.diff(off), counts)
        rules.add(
            (
                am["shell_count"],
                am["quadrature"],
                tuple(am["released_fac_quadrature"]),
                am.get("source_refinement", 1),
                am["voltage_unit"],
                len(a["energy_by_degree"]),
            )
        )
        seen.extend(a["indices"])
        for key in sums:
            sums[key] += a[key]
    if len(rules) != 1 or sorted(seen) != list(range(next(iter(rules))[0])):
        raise ValueError("Use one field and observation rule on every radial shell exactly once.")
    return sums, off, a["longitude_rad"], am


def geographic_balance(output, step, native_ring, staggered_poloidal, control, parts):
    """Compare both shell reconstructions on the same switch rates.

    The first ring has an independent native measurement. The other
    was reserved before observing these fields. Keep its measured
    poloidal voltage fixed while varying the geographic toroidal
    degree. Neither comparison uses a current-equation residual.
    """
    pr = {}
    k, km = read_arrays(step, pr, keys=["span_coefficients", "toroidal_work", "drives"])
    native, nm = read_arrays(native_ring, pr, keys=["fixed_drive", "poloidal_V", "toroidal_V"])
    other, om = read_arrays(staggered_poloidal, pr, keys=["poloidal_V"])
    ref, rm = read_arrays(control, pr, keys=["cases", "drives", "components_V"])
    assert all(m["step_sha256"] == km["sha256"] for m in (nm, om, rm))
    np.testing.assert_array_equal(k["drives"], ref["drives"])
    sums, off, longitude, am = geographic_shell_integrals(
        parts,
        km,
        k["drives"],
        [nm["footprints_sha256"], om["footprints_sha256"]],
        [len(native["poloidal_V"]), len(other["poloidal_V"])],
        pr,
    )
    T = sums["toroidal_by_degree_V"].cumsum(axis=0)
    P = np.concatenate((native["poloidal_V"][:, [0, -1]], other["poloidal_V"][:, [0, -1]]))
    X = np.concatenate(k["span_coefficients"][[0, -1]], axis=1)
    # For a finite footprint, Parseval bounds its omitted Poisson
    # energy by omitted angular power divided by the next eigenvalue.
    # A voltage bound additionally needs the missing field energy.
    degrees = np.arange(len(T))
    test_tail = (
        sums["footprint_density_norm"] - sums["footprint_power_by_degree"].cumsum(axis=0)
    ) / ((degrees + 1) * (degrees + 2))[:, None]
    saved_control = ref["cases"].tolist().index([0, 208, 208])
    write_packet(
        output,
        dict(
            drives=k["drives"],
            fixed_drive=native["fixed_drive"],
            degree=degrees,
            ring_offsets=off,
            longitude_rad=longitude,
            poloidal_V=P,
            toroidal_V=T,
            total_V=T + P,
            fixed_drive_V=(T + P) @ native["fixed_drive"],
            primary_minus_native_toroidal_V=T[:, : off[1]] - native["toroidal_V"][:, [0, -1]],
            control_toroidal_208_V=ref["components_V"][[0, -1], saved_control, 1],
            geographic_toroidal_energy=sums["energy_by_degree"].cumsum(axis=0),
            native_toroidal_energy=X.T @ k["toroidal_work"] @ X,
            test_energy_tail_upper=test_tail,
        ),
        dict(
            scope=geographic_balance.__doc__,
            geometry_sha256=km["geometry_sha256"],
            step_sha256=km["sha256"],
            footprints_sha256=am["footprints_sha256"],
            radial_sha256=km["radial_sha256"],
            quadrature=am["quadrature"],
            source_refinement=am.get("source_refinement", 1),
            released_fac_quadrature=am["released_fac_quadrature"],
            voltage_unit=am["voltage_unit"],
            states=["parent free", "new free"],
            provenance=pr,
        ),
        source=__file__,
    )


def current_increment_energy(output, step, shells, parts, *, refined=None):
    """Measure toroidal work on the parent and its current change.

    Difference spectra before forming any energy. Optionally include
    the change in the same fields from refining the source quadrature.
    All signed mutual terms are retained; no circuit data enter.
    """
    pr = {}
    k, km = read_arrays(step, pr, keys=["span_coefficients", "toroidal_work", "drives"])
    grid, gm = read_arrays(shells, pr, keys=["radii", "weights"])
    assert gm["sha256"] == km["radial_sha256"]
    X0, X1 = k["span_coefficients"][[0, -1]]
    X = np.column_stack((X0, X1 - X0))
    seen, rules = [], set()
    H = None
    for coarse, fine in zip(parts, refined or [None] * len(parts), strict=True):
        fields, net, pair_rules = [], [], []
        for path in (coarse, fine) if fine is not None else (coarse,):
            a, am = read_arrays(path, pr)
            assert am["step_sha256"] == km["sha256"] and am["radial_sha256"] == gm["sha256"]
            ids, ell = a["indices"], a["degree"]
            np.testing.assert_array_equal(k["drives"], a["drives"])
            np.testing.assert_array_equal(grid["radii"][ids], a["radii"])
            np.testing.assert_array_equal(grid["weights"][ids], a["weights"])
            if not fields:
                indices, degrees, orders = ids, ell, a["order"]
            else:
                for base, other in ((indices, ids), (degrees, ell), (orders, a["order"])):
                    np.testing.assert_array_equal(base, other)
            jr0, jr1 = np.moveaxis(a["jr"], 2, 0)
            fields.append(np.concatenate((jr0, jr1 - jr0), axis=-1))
            q0, q1 = np.moveaxis(a["net_current"], 1, 0)
            net.append(np.column_stack((q0, q1 - q0)))
            pair_rules.append(
                (am.get("source_refinement", 1), tuple(am["released_fac_quadrature"]))
            )
        seen.extend(indices)
        rules.add(tuple(pair_rules))
        J = (
            fields[0]
            if len(fields) == 1
            else np.concatenate((fields[0], fields[1] - fields[0]), axis=-1)
        )
        if H is None:
            degree, order = degrees, orders
            H = np.zeros((max(ell) + 1, J.shape[-1], J.shape[-1]))
            shell_work = np.zeros((len(grid["radii"]), *H.shape[1:]))
            net_current = np.empty(shell_work.shape[:2])
            charge_gram = np.empty_like(shell_work)
        net_current[indices] = (
            net[0] if len(net) == 1 else np.column_stack((net[0], net[1] - net[0]))
        )
        np.testing.assert_array_equal(degree, degrees)
        np.testing.assert_array_equal(order, orders)
        # In real Schmidt harmonics the energy measure for j_r is
        # dr r^4 [4 pi/(2l+1)] / [l(l+1)]. Sum the positive form
        # by degree; a tiny increment never subtracts two energies.
        for shell, r, dr, fields_r in zip(indices, a["radii"], a["weights"], J, strict=True):
            # Audit the monopole before the mean-free inverse. Scale by
            # 4 pi times the resolved angular norm of r² j_r (no dr).
            charge_gram[shell] = fields_r.T @ (
                ((4 * np.pi) ** 2 * r**4 / (2 * ell + 1))[:, None] * fields_r
            )
            weight = 4 * np.pi * dr * r**4 / ((2 * ell + 1) * ell * (ell + 1))
            for i, row in enumerate(fields_r.T):
                for j in range(i + 1):
                    band = np.bincount(ell, weight * row * fields_r[:, j], minlength=len(H))
                    H[:, i, j] += band
                    shell_work[shell, i, j] = band.sum()
    if sorted(seen) != list(range(len(grid["radii"]))) or len(rules) != 1:
        raise ValueError("Use each physical shell exactly once with uniform source rules.")
    H += np.tril(H, -1).swapaxes(1, 2)
    shell_work += np.tril(shell_work, -1).swapaxes(1, 2)
    write_packet(
        output,
        dict(
            drives=k["drives"],
            radii=grid["radii"],
            energy_by_shell=shell_work,
            energy_by_degree=H,
            net_current_by_shell=net_current,
            resolved_charge_scale_gram=charge_gram,
            native_energy=X.T @ k["toroidal_work"] @ X,
        ),
        dict(
            scope=current_increment_energy.__doc__,
            step_sha256=km["sha256"],
            radial_sha256=gm["sha256"],
            source_rules=list(next(iter(rules))),
            axes="parent drives, current-change drives; optionally their source-quadrature corrections",
            provenance=pr,
        ),
        source=__file__,
    )


def rate_span_source_work(output, step, energy, circuits, *, degrees):
    """Change toroidal work, not the imposed voltage or observing field.

    Use the parent rates and the changes when the FACs are released.
    Their span contains the original free solution for every drive;
    after changing the work this is a restricted solve, not a full one.
    """
    from green_switch_iteration import magnetic_span_step

    pr = {}
    k, km = read_arrays(
        step, pr, keys=["span_coefficients", "poloidal_work", "upper_work", "drives"]
    )
    e, em = read_arrays(energy, pr)
    f, fm = read_arrays(
        circuits, pr, keys=["total_V", "degree", "ring_offsets", "fixed_drive", "drives"]
    )
    assert km["sha256"] == em["step_sha256"] == fm["step_sha256"]
    assert km["radial_sha256"] == em["radial_sha256"] == fm["radial_sha256"]
    np.testing.assert_array_equal(k["drives"], e["drives"])
    np.testing.assert_array_equal(k["drives"], f["drives"])
    observer_rule = [fm["source_refinement"], fm["released_fac_quadrature"]]
    if len(em["source_rules"]) != 2 or em["source_rules"][1] != observer_rule:
        raise ValueError("Use paired source rules and one fixed refined circuit measurement.")
    x0, x1 = k["span_coefficients"][[0, -1]]
    X = np.column_stack((x0, x1 - x0))
    m = x0.shape[1]
    P, U = X.T @ k["poloidal_work"] @ X, X.T @ k["upper_work"]
    native = magnetic_span_step(P + e["native_energy"], U)
    v0, v1 = f["total_V"][-1].swapaxes(0, 1)
    R = np.column_stack((v0, v1 - v0))

    # Source columns: original fields, then their quadrature changes.
    H = e["energy_by_degree"].cumsum(axis=0)
    corrected = np.tile(np.eye(2 * m), (2, 1))
    rates, source_effects, native_effects = [], [], []
    for ell in degrees:
        if not 0 <= ell < len(H):
            raise ValueError("The requested degree is outside the measured field.")
        T0 = H[ell, : 2 * m, : 2 * m]
        T1 = corrected.T @ H[ell] @ corrected
        a0 = magnetic_span_step(P + T0, U)
        # Exact resolvent identity from either starting field:
        # (P+T1)(a1-a) = -(T1-T)a. Keep both mutual orientations.
        rhs = [U]
        for T, a in ((T0, a0), (e["native_energy"], native)):
            B = T1 - T
            zero = np.zeros_like(a[:m])
            rhs.extend(
                (
                    np.vstack((B[:m, :m] @ a[:m], zero)),
                    np.vstack((B[:m, m:] @ a[m:], B[m:, :m] @ a[:m])),
                    np.vstack((zero, B[m:, m:] @ a[m:])),
                )
            )
        a1, *terms = np.split(magnetic_span_step(P + T1, np.hstack(rhs)), len(rhs), axis=1)
        rates.append([a0, a1])
        source_effects.append(R @ np.stack(terms[:3]))
        native_effects.append(R @ np.stack(terms[3:]))
    # Locate the same signed change in radius, using all degrees.
    shells = e["energy_by_shell"]
    original_rule = shells[:, : 2 * m, : 2 * m]
    refined_rule = corrected.T @ shells @ corrected
    first = magnetic_span_step(P + original_rule.sum(axis=0), U)
    rhs = (refined_rule - original_rule) @ first
    radial = magnetic_span_step(P + refined_rule.sum(axis=0), np.hstack(rhs))
    write_packet(
        output,
        dict(
            degree=degrees,
            drives=k["drives"],
            fixed_drive=f["fixed_drive"],
            ring_offsets=f["ring_offsets"],
            rate_coefficients=rates,
            circuit_V=R @ np.asarray(rates),
            native_circuit_V=R @ native,
            native_replay_V=R @ native - v1,
            source_block_change_V=source_effects,
            native_block_change_V=native_effects,
            radii=e["radii"],
            source_shell_change_V=R @ np.stack(np.split(radial, len(shells), axis=1)),
        ),
        dict(
            scope=rate_span_source_work.__doc__,
            step_sha256=km["sha256"],
            energy_sha256=em["sha256"],
            circuits_sha256=fm["sha256"],
            observer_degree=int(f["degree"][-1]),
            source_rules=em["source_rules"],
            block_axis=["parent self", "parent/change mutual", "change self"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_refinement(output, survey, native, parts, *, native_grid=False):
    """Separate agreement in shared harmonics from genuinely new modes.

    Hold the currents and toroidal flux fixed at the parent and free
    rates. Native source spectra additionally give a panel-by-panel
    check. With a native grid, compare only to the independent ring.
    """
    pr = {}
    s, sm = read_arrays(survey, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    # Matched directions omit the control and compare the two actual
    # rates. Ordinary rings also include the held-FAC diagnostic.
    if "directions" in sm:
        shape = s["poloidal_V"].shape
        native_P = s["poloidal_V"].reshape(-1, *shape[-2:])
        T = s["toroidal_V"][-1].reshape(native_P.shape)
        sites = slice(1, None)
        layout = dict(
            site_shape=shape[:2],
            directions=sm["directions"],
            toroidal_observer_degree=len(s["toroidal_V"]) - 1,
        )
    else:
        native_P = s["poloidal_V"][:, [0, -1]]
        T = s["toroidal_V"][:, [0, -1]]
        sites = slice(None)
        layout = {}
    panel_audit = {}
    if native_grid:
        g, gm = read_arrays(native, pr, keys=["degree", "offsets"])
        assert gm["geometry_sha256"] == sm["geometry_sha256"]
        count, common_degree_count = len(g["offsets"]) - 1, int(max(g["degree"])) + 1
    else:
        a, am = read_arrays(native, pr, keys=["source_interval_V"])
        for key in ("geometry_sha256", "footprints_sha256", "step_sha256"):
            assert sm[key] == am[key]
        old = a["source_interval_V"][:, :, sites]
        count, common_degree_count = old.shape[:2]
        shared_by_panel = np.zeros((count, *old.shape[2:]))
        peak_by_panel = np.zeros((count, old.shape[3]))
        panel_audit = dict(
            shared_change_by_interval_V=shared_by_panel,
            max_shared_mode_change_by_interval_and_source_V=peak_by_panel,
            native_source_replay_V=old.sum(axis=(0, 1, 3)) - native_P,
        )
    by_degree, seen, rules = None, [], set()
    for part in parts:
        b, bm = read_arrays(part, pr, keys=["intervals", "poloidal_by_degree_V"])
        for key in ("geometry_sha256", "footprints_sha256", "step_sha256"):
            assert bm[key] == sm[key]
        bands, ids = b["poloidal_by_degree_V"][:, :, sites], b["intervals"]
        rules.add(
            (
                bm["grid_sha256"],
                bm["sources_sha256"],
                tuple(bm["source_quadrature"]),
                bm.get("source_refinement", 1),
            )
        )
        if bm["count"] != count or bands.shape[1] <= common_degree_count:
            raise ValueError("Use the same radial intervals and a higher poloidal degree.")
        if native_grid:
            assert bm["grid_sha256"] == gm["sha256"]
        else:
            delta = bands[:, :common_degree_count] - old[ids]
            peak_by_panel[ids] = np.max(abs(delta), axis=(1, 2, 4, 5))
            shared_by_panel[ids] = delta.sum(axis=1)
        if by_degree is None:
            by_degree = np.zeros_like(bands[0])
        by_degree += bands.sum(axis=0)
        seen.extend(ids)
    if len(rules) != 1 or sorted(seen) != list(range(count)):
        raise ValueError("Cover every radial interval exactly once on one physical source rule.")
    new_P = by_degree.sum(axis=(0, 2))
    total = new_P + T
    write_packet(
        output,
        dict(
            fixed_drive=s["fixed_drive"],
            poloidal_by_degree_and_source_V=by_degree,
            shared_field_difference_V=by_degree[:common_degree_count].sum(axis=(0, 2)) - native_P,
            new_band_V=by_degree[common_degree_count:].sum(axis=0),
            poloidal_V=new_P,
            total_V=total,
            fixed_drive_V=total @ s["fixed_drive"],
            **panel_audit,
        ),
        dict(
            scope=poloidal_refinement.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            footprints_sha256=sm["footprints_sha256"],
            step_sha256=sm["step_sha256"],
            native_degree=common_degree_count - 1,
            refined_degree=len(by_degree) - 1,
            source_axis=["original currents and sheets", "released FACs"],
            **layout,
            provenance=pr,
        ),
        source=__file__,
    )


def balance(
    output,
    trials,
    step,
    circuits,
    poloidal,
    toroidal,
    *,
    field_panels=None,
    geographic_control=None,
):
    """Add fluxes on the same rates, optionally refining the T field."""
    pr = {}
    native = geographic_control is None
    k, km = read_arrays(
        step,
        pr,
        keys=["drives"] + (["paths", "native_poloidal_V", "native_toroidal_V"] if native else []),
    )
    a, am = read_arrays(trials, pr, keys=["endpoints", "apex_longitude_rad"])
    p, pm = read_arrays(poloidal, pr, keys=["poloidal_V"])
    c, cm = read_arrays(
        circuits,
        pr,
        keys=["drives", "fixed_drive"] + ([] if native else ["cases", "components_V"]),
    )
    g, gm = read_arrays(
        step.parent / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert km["sha256"] == cm["step_sha256"] == pm["step_sha256"]
    assert (
        km["geometry_sha256"]
        == am["geometry_sha256"]
        == pm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    assert pm["footprints_sha256"] == am["sha256"]
    np.testing.assert_array_equal(k["drives"], c["drives"])
    P = p["poloidal_V"]
    T = np.zeros_like(P)
    by_order = None
    seen, rules = [], set()
    shell_rule = list(km["rule"])
    if field_panels is not None:
        shell_rule[0] = field_panels
    for part in toroidal:
        t, tm = read_arrays(part, pr)
        assert tm["step_sha256"] == km["sha256"] and tm["footprints_sha256"] == am["sha256"]
        assert (
            tm["geometry_sha256"] == am["geometry_sha256"]
            and tm["radial_sha256"] == km["radial_sha256"]
        )
        assert tm["rule"] == shell_rule
        rules.add((tm["count"], tuple(tm["test_quadrature"]), "toroidal_by_order_V" in t))
        seen.extend(t["indices"])
        T += t["toroidal_V"]
        if "toroidal_by_order_V" in t:
            if by_order is None:
                by_order = np.zeros_like(t["toroidal_by_order_V"])
            by_order += t["toroidal_by_order_V"]
    if len(rules) != 1 or sorted(seen) != list(range(next(iter(rules))[0])):
        raise ValueError("Cover each physical shell exactly once with the same measurement rule.")
    if native:
        i = k["paths"].tolist().index(0)
        control = np.stack(
            [k[key][[0, -1], i] for key in ("native_poloidal_V", "native_toroidal_V")]
        )
        key = "native_control_replay_V"
    else:
        # This uses a different field reconstruction. The difference
        # is not an error in replaying the native field.
        i = c["cases"].tolist().index([0, *geographic_control])
        control = c["components_V"][[0, -1], i].swapaxes(0, 1)
        key = "geographic_control_difference_V"
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ k["drives"], mode="r")
    write_packet(
        output,
        dict(
            apex_longitude_rad=a["apex_longitude_rad"],
            fixed_drive=c["fixed_drive"],
            poloidal_V=P,
            toroidal_V=T,
            **({} if by_order is None else {"toroidal_by_order_V": by_order}),
            **{key: np.stack((P[0], T[0])) - control},
            fixed_drive_V=(P + T) @ c["fixed_drive"],
            normalized_drive_span_max_V=np.linalg.norm(unit_drive_operator(P + T, R.T), axis=-1),
        ),
        dict(
            scope=balance.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=am["geometry_sha256"],
            footprints_sha256=am["sha256"],
            shell_rule=shell_rule,
            radial_sha256=km["radial_sha256"],
            toroidal_test_order=next(iter(rules))[1][0],
            geographic_control_degrees=geographic_control,
            axes="circuit in footprint order (control first); parent/new rate; drive",
            provenance=pr,
        ),
        source=__file__,
    )


def source_contributions(output, trials, step, represented, measured, survey, poloidal, toroidal):
    """Separate trial FAC fields from the total measured ribbon voltage.

    This splits the *sources* of B, not the smooth and fine parts of
    the test footprint. The original currents include other FACs and
    separating sheets. Their contribution is inferred by subtraction.
    """
    pr = {}
    _, fm = read_arrays(trials, pr, keys=[])
    k, km = read_arrays(step, pr, keys=["fine_coefficients"])
    old, om = read_arrays(represented, pr, keys=["apex_edges", "fine_currents"])
    new, nm = read_arrays(measured, pr, keys=["apex_edges", "fine_currents"])
    s, sm = read_arrays(survey, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    p, pm = read_arrays(poloidal, pr, keys=["poloidal_V"])
    assert om["sha256"] == km["sources_sha256"] and nm["sha256"] == pm["sources_sha256"]
    assert sm["step_sha256"] == km["sha256"] and sm["shell_rule"] == km["rule"]
    assert km["geometry_sha256"] == nm["geometry_sha256"] == pm["geometry_sha256"]
    assert nm["solution_sha256"] == om["solution_sha256"] == fm["solution_sha256"]
    assert sm["footprints_sha256"] == pm["footprints_sha256"] == fm["sha256"]
    # Reuse rows only for identical physical source columns.
    np.testing.assert_array_equal(new["apex_edges"], old["apex_edges"])
    coeff = k["fine_coefficients"][[0, -1]]
    n = coeff.shape[1]
    np.testing.assert_array_equal(new["fine_currents"][..., :n], old["fine_currents"])
    T = np.zeros_like(p["poloidal_V"])
    seen, counts = [], set()
    for part in toroidal:
        t, tm = read_arrays(part, pr, keys=["shells", "fac_work"])
        assert tm["sources_sha256"] == nm["sha256"] and tm["footprints_sha256"] == fm["sha256"]
        assert tm["rule"] == km["rule"] and tm["radial_sha256"] == sm["radial_sha256"]
        T += t["fac_work"]
        seen.extend(t["shells"])
        counts.add(tm["count"])
    if len(counts) != 1 or sorted(seen) != list(range(counts.pop())):
        raise ValueError("Cover every physical shell once for the FAC source response.")
    rows = np.stack((p["poloidal_V"], fm["voltage_unit"] * T))
    fac = np.einsum("cri,sid->rcsd", rows[..., :n], coeff)
    original = np.stack((s["poloidal_V"], s["toroidal_V"]), axis=1) - fac
    write_packet(
        output,
        dict(
            fac_basis_V=rows,
            fac_coefficients=coeff,
            fac_V=fac,
            original_V=original,
            fixed_drive=s["fixed_drive"],
        ),
        dict(
            scope=source_contributions.__doc__,
            step_sha256=km["sha256"],
            footprints_sha256=fm["sha256"],
            sources_sha256=om["sha256"],
            measured_sources_sha256=nm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            axes="ribbon, poloidal/toroidal, previous/new rates, drive",
            provenance=pr,
        ),
        source=__file__,
    )


def smooth_projection(output, trials, solution, spectrum):
    """Test the same ribbons within the measured smooth FAC family."""
    from apex_height_work import height_profiles
    from closed_fac_coverage import longitude_pair_projection, panel_rule
    from experiments.igrf.closed_tube_currents import (
        longitude_transport,
        spline_meridional_transport,
    )

    pr = {}
    a, am = read_arrays(trials, pr, keys=["endpoints", "apex_longitude_rad"])
    _, sm = read_arrays(solution, pr, keys=[])
    s, meta = read_arrays(
        spectrum, pr, keys=["riesz", "apex_edges", "fixed_drive", "physical_drive_factor"]
    )
    assert sm["geometry_sha256"] == meta["geometry_sha256"] == am["geometry_sha256"]
    assert am["solution_sha256"] == sm["sha256"]
    coarse = np.asarray(sm["apex_edges"])
    fine, _, _, contrasts = height_profiles(coarse)
    np.testing.assert_array_equal(fine, s["apex_edges"])
    u, du = panel_rule(fine, 12)
    w = longitude_transport(u, 0, 1)[1][:, 0]
    U = spline_meridional_transport(u, 0, fine, 0)[1]
    coarse_basis = np.column_stack((w, spline_meridional_transport(u, 0, coarse, 0)[1]))
    weight = np.sqrt(du)
    basis = weight[:, None] * np.column_stack((coarse_basis, contrasts(u)))
    Q = np.linalg.qr(weight[:, None] * coarse_basis, mode="reduced")[0]
    # The Riesz field represents work per unit physical density.
    # Preserve the integrated current of each lobe in its projection.
    riesz = s["riesz"]
    order = (riesz.shape[1] - 1) // 2
    components, periodic = [], []
    for ends in a["endpoints"]:
        coeff, phase, _, _ = longitude_pair_projection(ends, fine, order, 12)
        # A longitude pair has zero mean. Every admitted nonzero phase
        # allows the unit-integral return w as well as coarse splines.
        assert phase[0] == 0
        test = weight * (w + U @ coeff)
        resolved = Q @ (Q.T @ test)
        radial = np.stack((resolved, test - resolved)) @ basis
        components.append(
            np.einsum("ci,m,imd->cd", radial, np.pi * phase, riesz).reshape(2, 2, -1)
        )
        # Project the physical lobe onto the original periodic space
        # with its integrated return fixed, not by projecting the
        # already approximated fine test onto an unconstrained space.
        c, _, _, _ = longitude_pair_projection(ends, coarse, order, 12)
        lobe = weight * (coarse_basis @ np.r_[1.0, c])
        periodic.append(np.einsum("i,m,imd->d", lobe @ basis, np.pi * phase, riesz).reshape(2, -1))
    by_space = np.stack(components)
    work = by_space.sum(axis=1)
    write_packet(
        output,
        dict(
            apex_longitude_rad=a["apex_longitude_rad"],
            projected_V=work,
            projected_by_space_V=by_space,
            charge_preserving_periodic_V=periodic,
            fixed_drive=s["fixed_drive"],
            fixed_drive_V=work @ s["fixed_drive"],
            normalized_drive_span_max_V=np.linalg.norm(
                unit_drive_operator(work, s["physical_drive_factor"]), axis=-1
            ),
        ),
        dict(
            scope=smooth_projection.__doc__,
            step_sha256=meta["step_sha256"],
            geometry_sha256=am["geometry_sha256"],
            footprints_sha256=am["sha256"],
            order=order,
            space_axis=["coarse FAC family", "orthogonal fine part"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    for fn, args in (
        (footprints, "output solution"),
        (poloidal_fac_flux, "output trials grid field"),
        (
            longitude_band_ring_check,
            "output step parent_observers sources green grid shells footprints",
        ),
        (physical_poloidal_flux, "output trials solution step grid sources fine_field"),
        (radial_current, "output solution step shells sources"),
        (poloidal_perimeter_geometry, "output footprints"),
        (poloidal_ribbon_flux, "output grid mixtures"),
        (poloidal_witness_dual, "output field witness"),
        (poloidal_region_balance, "output coarse_field mixed_field mixed_rule local_work"),
        (geographic_toroidal, "output fields"),
        (geographic_balance, "output step native_ring staggered_poloidal control"),
        (current_increment_energy, "output step shells"),
        (rate_span_source_work, "output step energy circuits"),
        (poloidal_refinement, "output survey native"),
        (source_contributions, "output trials step represented measured survey poloidal"),
        (smooth_projection, "output trials solution spectrum"),
        (balance, "output trials step circuits poloidal"),
    ):
        sub = modes.add_parser(fn.__name__, help=fn.__doc__)
        for key in args.split():
            sub.add_argument(key, type=Path)
        if fn is longitude_band_ring_check:
            sub.add_argument("--test-order", type=int, required=True)
        if fn is footprints:
            sub.add_argument("--longitude-count", type=int, default=8)
            sub.add_argument("--width-km", type=float, default=250.0)
            sub.add_argument("--longitude-offset-deg", type=float, default=0.0)
        if fn in (balance, source_contributions):
            sub.add_argument("toroidal", type=Path, nargs="+")
        if fn in (poloidal_refinement, geographic_balance, current_increment_energy):
            sub.add_argument("parts", type=Path, nargs="+")
        if fn is current_increment_energy:
            sub.add_argument(
                "--refined", nargs="+", type=Path, help="Matching refined source shells."
            )
        if fn is rate_span_source_work:
            sub.add_argument("--degrees", type=int, nargs="+", required=True)
        if fn is poloidal_refinement:
            sub.add_argument(
                "--native-grid",
                action="store_true",
                help="Use grid nodes and the measured ring, without native per-degree source spectra.",
            )
        if fn in (physical_poloidal_flux, radial_current):
            sub.add_argument("--degree", type=int, required=True)
            sub.add_argument("--interval", type=int, nargs=2, required=True)
            sub.add_argument(
                "--source-refinement",
                type=float,
                default=1,
                help="Scale source quadrature only; keep the current amplitudes, angular field and radial nodes fixed.",
            )
        if fn is radial_current:
            sub.add_argument(
                "--source-rule",
                type=int,
                nargs=2,
                required=True,
                metavar=("APEX", "LONGITUDE"),
                help="Base released-FAC quadrature, before multiplying by --source-refinement.",
            )
        if fn is geographic_toroidal:
            sub.add_argument("footprints", type=Path, nargs="+")
            sub.add_argument("--quadrature", type=int, required=True)
            sub.add_argument(
                "--shell", type=int, help="Observe only this physical quadrature shell."
            )
        if fn is poloidal_perimeter_geometry:
            sub.add_argument("--degree", type=int, required=True)
            sub.add_argument(
                "--min-degree", type=int, default=1, help="First degree of this field band."
            )
            sub.add_argument("--radial-order", type=int, required=True)
            sub.add_argument("--path-order", type=int, required=True)
        if fn is poloidal_ribbon_flux:
            sub.add_argument(
                "--rule", type=Path, help="Common radial rule; omit for the native Green grid."
            )
            sub.add_argument(
                "--bounds",
                type=float,
                nargs=2,
                help="Measure only this source interval's contribution to the full field.",
            )
            sub.add_argument("--footprints", type=Path, nargs="+", required=True)
            sub.add_argument("--parts", type=Path, nargs="+", required=True)
        if fn is poloidal_region_balance:
            sub.add_argument(
                "voltages",
                type=Path,
                nargs=4,
                help="Coarse and refined whole-gap voltages, then coarse and refined local voltages.",
            )
        if fn is poloidal_witness_dual:
            sub.add_argument("footprints", type=Path, nargs="+")
        if fn is balance:
            sub.add_argument("--field-panels", type=int, help="Fixed-rate shell measurement mesh.")
            sub.add_argument(
                "--geographic-control",
                type=int,
                nargs=2,
                metavar=("P", "T"),
                help="Compare the central ribbon to geographic fields at these degrees.",
            )
        sub.set_defaults(fn=fn)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
