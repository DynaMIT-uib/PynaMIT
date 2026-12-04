"""Geographic source spectra of the actual IGRF currents.

Sum current amplitudes on their traced lines before projecting onto SH:
one physical source mixture gives every harmonic in one transform. The
transpose used for ribbon observations instead synthesizes a test field
first. Both integrate the same sources, including separating sheets.
The radial crossing current generates the toroidal magnetic field;
the DF component of the tilted current generates the poloidal field.
"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from apex_height_work import height_profiles
from closed_current_completion import trial_modes
from experiments.igrf.closed_tube_currents import (
    apex_patch_longitudes,
    apex_patch_profiles,
    apex_prolongation,
    closed_shell_source_moments,
    longitude_transport,
    meridional_transport,
    spline_meridional_transport,
)
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from periodic_radial_reconstruction import matched_poloidal_sources
from regular_cap_enrichment import regular_cap_modes
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.special import roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def periodic_source_amplitudes(knot, added, nearby, coarse, height, high, order, last):
    """Express nested FACs on one fine apex grid (mean, cos, sin).

    A height contrast supplies a fine lobe minus its coarse neighbour.
    The independent longitude return w has no mean. Knot insertion
    and subtraction act on the sources, not their computed energies.
    """
    phases = 2 * order + 1
    count = coarse.shape[1]
    low = coarse[phases - 1 :].reshape(knot.shape[1], phases, count).copy()
    extra = height.reshape(len(added), phases, count)
    np.add.at(low, nearby, -extra)
    amplitudes = np.zeros((1 + len(knot), 2 * last + 1, count))
    amplitudes[0, 1:phases] = coarse[: phases - 1]
    amplitudes[1:, :phases] = np.einsum("ij,jmf->imf", knot, low, optimize=True)
    amplitudes[1 + added, :phases] += extra
    amplitudes[:, phases:] = high.reshape(len(amplitudes), 2 * (last - order), count)
    return amplitudes


def combined_cap_patches(geo, patches, transfers, amplitudes):
    """Restore the reference return and add fluxes at shared nodes."""
    if len(transfers):
        ref, others = transfers[0], transfers[1:]
        raw = np.insert(amplitudes, ref, 0, axis=0)
        raw[ref] = -raw[others].sum(axis=0)
    else:
        raw = amplitudes
    nodes = {}
    offset = 0
    for leg, a, v, w in patches:
        n = w.shape[1]
        flux = w @ raw[offset : offset + n]
        key = (leg, len(a), a[0], a[-1], v[0], v[-1])
        if key in nodes:
            _, aa, vv, total = nodes[key]
            np.testing.assert_array_equal(a, aa)
            np.testing.assert_array_equal(v, vv)
            total += flux
        else:
            nodes[key] = (leg, a, v, flux)
        offset += n
    if offset != len(raw):
        raise ValueError("Cap currents must cover exactly the trial patches.")
    return CapFootprints(geo, list(nodes.values()))


def current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, rates, *, source_refinement=1):
    """Evaluate the physical current mixtures on interior spheres."""
    if source_refinement < 1:
        raise ValueError("Source refinement must not reduce the native integration rule.")

    def points(native_count):
        return int(np.ceil(source_refinement * native_count))

    coarse = np.asarray(pm["coarse_edges"])
    fine, added, nearby, _ = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    knot = apex_prolongation(coarse, fine)
    order, last = pm["order"], int(max(abs(s["signed_order"])))
    nlon, cell = pm["longitude_count"], pm["column_cell"]
    regular, coords, _ = regular_cap_modes(folder, geo, pr)
    other = regular.coordinates(coords)
    cap, config = full_trial(folder, points(96))
    patches = cap.patches[: -len(config["held_out_paths"])]
    ncap = sum(w.shape[1] for _, _, _, w in patches) - (len(cap.transfers) > 0)
    modes, _, controls = trial_modes()
    modes = modes[len(controls) :]
    sizes = [native["regular"].shape[1], 5, 85, other["regular"].shape[1], ncap, len(modes)]
    parent = np.zeros((sum(sizes) + (1 + knot.shape[1]) * (2 * order + 1) - 1, rates.shape[1]))
    idx = s["old_indices"]
    parent[idx] = rates[: len(idx)]
    main, compact, smooth, reg, local, extra, periodic = np.split(parent, np.cumsum(sizes))
    # Exactly absent current families generate no magnetic field. The
    # same physical quadrature is retained for every active family.
    broad_sources = [(b, x, q) for b, x, q in ((native, main, 192), (other, reg, 96)) if x.any()]
    bundles = [(tube, amp) for tube, amp in zip(tubes[:5], compact, strict=True) if amp.any()]
    cap_source = combined_cap_patches(geo, patches, cap.transfers, local) if local.any() else None
    n = [len(idx), (len(coarse) - 2) * nlon, nlon - 1, len(added) * (2 * order + 1)]
    _, meridian, zonal, height, high = np.split(rates, np.cumsum(n))
    amplitudes = periodic_source_amplitudes(
        knot, added, nearby, periodic, height, high, order, last
    )
    meridian = meridian.reshape(len(coarse) - 2, nlon, -1)

    # One density per physical lobe: both adjacent-height and adjacent-
    # longitude pairs use it. Each pair has exactly zero net charge.
    lobes = np.zeros((len(coarse) - 1, nlon, rates.shape[1]))
    lobes[:-1] += meridian
    lobes[1:] -= meridian
    lobes[cell, :-1] += zonal
    lobes[cell, 1:] -= zonal

    v_dist = 2 * np.pi * np.arange(points(512)) / points(512)
    v_periodic = 2 * np.pi * np.arange(points(384)) / points(384)
    mv = v_periodic[:, None] * np.arange(1, last + 1)
    phase = np.ones((len(v_periodic), 2 * last + 1))
    phase[:, 1::2], phase[:, 2::2] = np.cos(mv), np.sin(mv)
    z, w = roots_legendre(points(18))
    dv = 2 * np.pi / nlon
    v_patch = (dv * (np.arange(nlon)[:, None] + (1 + z) / 2)).ravel()
    patch_density = apex_patch_longitudes(v_patch, nlon)

    def evaluate(h, r, *, component="df"):
        """Project j_r or j_DF from the same physical sources."""
        if component not in ("radial", "df"):
            raise ValueError("Choose the radial or DF shell current.")
        radial = component == "radial"
        ell = np.asarray(h.n)
        norm = (
            r**2 * 4 * np.pi / (2 * ell + 1)
            if radial
            else r**2 * 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
        )
        result = np.zeros((len(ell), rates.shape[1]))
        for sources, mix, q in broad_sources:
            op, _ = shell_current_operator(
                geo,
                h,
                r,
                sources,
                order=points(q),
                longitudes=points(512),
                method="ducc",
                radial_only=radial,
            )
            moments = op(mix)
            result += moments if radial else moments[2]
        for tube, amp in bundles:
            for x, dl, _ in tube.shell_crossings(geo, r, points(96)):
                if radial:
                    normal = x / np.linalg.norm(x, axis=1)[:, None]
                    crossing = np.einsum("pi,pi->p", normal, dl)
                    moment = source_pairings(x, h, crossing[:, None], method="ducc")[:, 0]
                else:
                    moment = source_pairings(x, h, dl[..., None], vector=True, method="ducc")[
                        1, :, 0
                    ]
                result += (moment / norm)[:, None] * amp
        # The cap currents use their original physical cell quadrature,
        # not an interpolated ring or a lower harmonic projection.
        for x, tangent, flux in cap_source.shell_elements(r) if cap_source is not None else ():
            if radial:
                moment = source_pairings(x, h, flux, method="ducc")
            else:
                moment = source_pairings(
                    x, h, tangent[..., None] * flux[:, None], vector=True, method="ducc"
                )[1]
            result += moment / norm[:, None]

        d = np.sqrt(OUTER - r)

        def closed_moment(beta, v, weights, density):
            density = density.reshape(len(beta) * len(v), -1)
            jr, dj = closed_shell_source_moments(
                geo,
                h,
                lambda u, v: (None, density),
                d,
                np.repeat(beta, len(v)),
                np.tile(v, len(beta)),
                weights.ravel(),
                components=(component,),
            )
            return jr if radial else dj / d

        if smooth.any() or extra.any():
            beta, bw = closed_meridian_rule(r, points(20), turn_panels=2)
            u, v = np.broadcast_arrays((r + (d * np.sin(beta)) ** 2)[:, None], v_dist)
            fac = distributed_closed_fac(u.ravel(), v.ravel()) @ smooth
            fac += meridional_transport(u.ravel(), v.ravel(), 5, 5)[1][:, modes] @ extra
            result += closed_moment(
                beta, v_dist, np.repeat(bw * (2 * np.pi / len(v_dist)), len(v_dist)), fac
            )

        beta, bw = closed_meridian_rule(r, points(16), turn_panels=2, apex_edges=fine)
        u = r + (d * np.sin(beta)) ** 2
        profiles = np.column_stack(
            (longitude_transport(u, 0, 1)[1][:, 0], spline_meridional_transport(u, 0, fine, 0)[1])
        )
        fac = np.einsum("bi,vm,imf->bvf", profiles, phase, amplitudes, optimize=True)
        result += closed_moment(
            beta, v_periodic, np.repeat(bw * (2 * np.pi / len(v_periodic)), len(v_periodic)), fac
        )

        if lobes.any():
            beta, bw = closed_meridian_rule(r, points(20), turn_panels=2, apex_edges=coarse)
            u = r + (d * np.sin(beta)) ** 2
            fac = np.einsum(
                "bi,vj,ijf->bvf",
                apex_patch_profiles(u, coarse)[0],
                patch_density,
                lobes,
                optimize=True,
            )
            result += closed_moment(beta, v_patch, np.outer(bw, np.tile(dv * w / 2, nlon)), fac)
        return result

    return evaluate


def integrated_green_work(grid, degrees, spectrum, workers, *, keep_dual=False):
    """Integrate source and volume work on the same physical spectra."""
    from concurrent.futures import ThreadPoolExecutor

    from green_switch_iteration import _green_work

    currents = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (lo, hi) in enumerate(zip(grid["offsets"][:-1], grid["offsets"][1:], strict=True)):
            currents.append(np.stack(list(pool.map(spectrum, grid["source_radii"][lo:hi]))))
            print("Physical current interval", i + 1, "/", len(grid["offsets"]) - 1, flush=True)
    return _green_work(grid["radial_edges"], degrees, currents, keep_dual=keep_dual)


def switch_radial_nodes(grid, rule, mixture, provenance):
    """Identify the original Green nodes or the common P/T rule."""
    g, gm = read_arrays(grid, provenance, keys=["source_radii", "offsets", "radial_edges"])
    assert gm["solution_sha256"] == mixture["solution_sha256"]
    assert gm["geometry_sha256"] == mixture["geometry_sha256"]
    if rule is None:
        return g["source_radii"], g["offsets"], g["radial_edges"], gm["sha256"]
    a, am = read_arrays(rule, provenance, keys=["radii", "offsets", "radial_edges"])
    assert (
        am["step_sha256"] == mixture["step_sha256"]
        and am["native_sha256"] == mixture["radial_sha256"]
    )
    assert (
        am["geometry_sha256"] == gm["geometry_sha256"]
        and gm["sha256"] in am["provenance"].values()
    )
    return a["radii"], a["offsets"], a["radial_edges"], am["sha256"]


def switch_sources(
    output,
    solution,
    grid,
    facs,
    mixtures,
    *,
    degree,
    interval,
    min_degree=1,
    rule=None,
    source_refinement=1,
):
    """Sample the full horizontal DF current, including sheets."""
    from green_apex_fields import closed_apex_spectrum

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    y, ym = read_arrays(facs, pr, keys=["apex_edges", "fine_currents"])
    k, km = read_arrays(mixtures, pr, keys=["old_physical_currents", "fine_coefficients"])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, km, ym))
    assert (
        sm["baseline_sha256"] == pm["sha256"]
        and sm["sha256"] == km["solution_sha256"] == ym["solution_sha256"]
    )
    assert ym["sha256"] == km["sources_sha256"]
    rr, off, _, radial_hash = switch_radial_nodes(grid, rule, km, pr)
    assert ym["candidate_sha256"] in pr.values()
    first, last = interval
    if not 0 <= first < last < len(off):
        raise ValueError("Choose complete intervals inside this radial grid.")
    indices = np.arange(off[first], off[last])
    sh = SHBasis(degree, degree, min_degree=min_degree, legendre_method="scipy")
    original = current_spectrum(
        solution.parent,
        geo,
        native,
        tubes,
        s,
        sm,
        pm,
        pr,
        k["old_physical_currents"],
        source_refinement=source_refinement,
    )
    fine = y["fine_currents"] @ k["fine_coefficients"]
    meridian, longitude = np.ceil(source_refinement * np.array([10, 384])).astype(int)
    current = []
    for i in indices:
        released = closed_apex_spectrum(
            geo, sh, rr[i], y["apex_edges"], fine, meridian, longitude
        )[1]
        current.append(original(sh, rr[i]) + released)
    write_packet(
        output,
        dict(indices=indices, radii=rr[indices], degree=sh.n, order=sh.m, df=current),
        dict(
            scope=switch_sources.__doc__,
            step_sha256=km["step_sha256"],
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            radial_sha256=radial_hash,
            mixtures_sha256=km["sha256"],
            sources_sha256=ym["sha256"],
            source_refinement=source_refinement,
            released_source_quadrature=[int(meridian), int(longitude)],
            provenance=pr,
        ),
        source=__file__,
    )


def ordered_switch_samples(parts, rr, indices, rule_hash, mixture, pr):
    """Join measured current spectra in physical radial-node order."""
    seen, currents = [], []
    for path in parts:
        p, pm = read_arrays(path, pr, keys=["indices", "radii", "degree", "order", "df"])
        assert (
            pm["radial_sha256"] == rule_hash
            and pm["mixtures_sha256"] == mixture["sha256"]
            and pm["sources_sha256"] == mixture["sources_sha256"]
        )
        ix = p["indices"]
        np.testing.assert_array_equal(p["radii"], rr[ix])
        # Packets predating angular source refinement use the native rule.
        factor = pm.get("source_refinement", 1)
        if not currents:
            degree, order, source_refinement = p["degree"], p["order"], factor
        else:
            np.testing.assert_array_equal(degree, p["degree"])
            np.testing.assert_array_equal(order, p["order"])
            if source_refinement != factor:
                raise ValueError(
                    "A single angular source rule is required for these field actions."
                )
        seen.extend(ix)
        currents.append(p["df"])
    if sorted(seen) != list(indices):
        raise ValueError(
            "Reconstruct the poloidal field only after every source shell appears once."
        )
    return degree, order, np.concatenate(currents)[np.argsort(seen)], source_refinement


def refine_switch_samples(output, grid, mixtures, rule, fine_rule, fine_sources, parts, *, bounds):
    """Replace complete source panels; retain every other sample."""
    pr = {}
    _, km = read_arrays(mixtures, pr, keys=[])
    rr, off, edges, rh = switch_radial_nodes(grid, rule, km, pr)
    rf, of, ef, fh = switch_radial_nodes(grid, fine_rule, km, pr)
    np.testing.assert_array_equal(edges, ef)
    lo, hi = bounds
    if not (lo < hi and lo in edges and hi in edges):
        raise ValueError("Use exact source panel edges for local refinement.")
    left, right = np.searchsorted(edges, bounds)
    i, j = off[left], off[right]
    a, b = of[left], of[right]
    ell, m, J, factor = ordered_switch_samples(parts, rr, range(len(rr)), rh, km, pr)
    ell_f, m_f, Jf, factor_f = ordered_switch_samples([fine_sources], rf, range(a, b), fh, km, pr)
    if factor_f != factor:
        raise ValueError("Keep the angular source rule fixed when refining the radial panels.")
    np.testing.assert_array_equal(ell, ell_f)
    np.testing.assert_array_equal(m, m_f)
    if np.any(np.diff(of)[left:right] <= np.diff(off)[left:right]):
        raise ValueError("Increase the physical sampling order on each selected panel.")
    base, _ = read_arrays(rule, pr, keys=["weights"])
    fine, _ = read_arrays(fine_rule, pr, keys=["weights"])
    radii = np.r_[rr[:i], rf[a:b], rr[j:]]
    weights = np.r_[base["weights"][:i], fine["weights"][a:b], base["weights"][j:]]
    orders = np.diff(off).copy()
    orders[left:right] = np.diff(of)[left:right]
    offsets = np.r_[0, orders.cumsum()]
    np.testing.assert_allclose(
        np.add.reduceat(weights, offsets[:-1]), np.diff(edges), rtol=2e-13, atol=0
    )
    mixed_rule = output.with_name(output.name + "-rule")
    meta = dict(
        step_sha256=km["step_sha256"],
        geometry_sha256=km["geometry_sha256"],
        source_radius_bounds=bounds,
        original_rule_sha256=rh,
        refined_rule_sha256=fh,
    )
    write_packet(
        mixed_rule,
        dict(radii=radii, weights=weights, offsets=offsets, radial_edges=edges),
        dict(
            scope=refine_switch_samples.__doc__,
            native_sha256=km["radial_sha256"],
            provenance=pr,
            **meta,
        ),
        source=__file__,
    )
    _, rm = read_arrays(mixed_rule.with_suffix(".npz"), pr, keys=[])
    write_packet(
        output,
        dict(
            indices=np.arange(len(radii)),
            radii=radii,
            degree=ell,
            order=m,
            df=np.concatenate((J[:i], Jf, J[j:])),
        ),
        dict(
            scope=refine_switch_samples.__doc__,
            solution_sha256=km["solution_sha256"],
            sources_sha256=km["sources_sha256"],
            mixtures_sha256=km["sha256"],
            radial_sha256=rm["sha256"],
            source_refinement=factor,
            provenance=pr,
            **meta,
        ),
        source=__file__,
    )


def switch_field(output, grid, facs, mixtures, parts, *, rule=None):
    """Reconstruct the Green field before observing any circuits."""
    from green_switch_iteration import _green_work

    pr = {}
    y, ym = read_arrays(facs, pr, keys=["fine_currents", "apex_edges"])
    _, km = read_arrays(mixtures, pr, keys=[])
    assert km["sources_sha256"] == ym["sha256"]
    rr, off, edges, rh = switch_radial_nodes(grid, rule, km, pr)
    degree, order, J, factor = ordered_switch_samples(parts, rr, range(len(rr)), rh, km, pr)
    P, V, dual = _green_work(edges, degree, np.split(J, off[1:-1]))
    write_packet(
        output,
        dict(
            source_work=P,
            volume_work=V,
            source_dual=dual,
            source_radii=rr,
            offsets=off,
            radial_edges=edges,
            degree=degree,
            order=order,
            apex_edges=y["apex_edges"],
            current_order=(y["fine_currents"].shape[1] - 1) // 2,
        ),
        dict(
            scope=switch_field.__doc__,
            step_sha256=km["step_sha256"],
            solution_sha256=km["solution_sha256"],
            geometry_sha256=km["geometry_sha256"],
            mixtures_sha256=km["sha256"],
            sources_sha256=ym["sha256"],
            radial_sha256=rh,
            fields=km["fields"],
            source_refinement=factor,
            source_quadrature=np.ceil(factor * np.array([10, 384])).astype(int).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def region_order_work(output, grid, mixtures, bounds, levels):
    """Compare the magnetic fields of a fixed source region by order."""
    from green_switch_iteration import _green_work
    from radial_green_response import source_interpolation

    pr = {}
    _, km = read_arrays(mixtures, pr, keys=[])
    assert km["fields"] == ["parent", "new minus parent"]
    samples, orders = [], []
    for rule, path in levels:
        r, off, edges, rh = switch_radial_nodes(grid, rule, km, pr)
        lo, hi = bounds
        if not (lo < hi and lo in edges and hi in edges):
            raise ValueError("Compare complete physical source intervals.")
        panels = np.flatnonzero((edges[:-1] >= lo) & (edges[1:] <= hi))
        p, pm = read_arrays(path, pr, keys=["radii", "indices", "degree", "order", "df"])
        assert pm["radial_sha256"] == rh and pm["mixtures_sha256"] == km["sha256"]
        ix = p["indices"]
        np.testing.assert_array_equal(ix, np.arange(ix[0], ix[-1] + 1))
        np.testing.assert_array_equal(r[ix], p["radii"])
        if ix[0] > off[panels[0]] or ix[-1] + 1 < off[panels[-1] + 1]:
            raise ValueError("Every order must sample the whole selected region.")
        if not samples:
            physical_edges, degree, order = edges, p["degree"], p["order"]
        else:
            np.testing.assert_array_equal(edges, physical_edges)
            np.testing.assert_array_equal(degree, p["degree"])
            np.testing.assert_array_equal(order, p["order"])
        total = p["df"].sum(axis=-1)  # the physical 304-current rate
        samples.append([total[off[i] - ix[0] : off[i + 1] - ix[0]] for i in panels])
        orders.append(np.diff(off)[panels])
    if len(samples) < 2 or np.any(np.diff(orders, axis=0) < 0):
        raise ValueError("Supply increasing orders on identical physical panels.")

    # Lift x*j in its own polynomial space, then subtract currents
    # before squaring the fields. The exterior of the chosen source
    # region is empty, not a new magnetic boundary.
    vacuum = np.zeros((max(orders[-1]), len(degree), len(samples)))
    current = [vacuum] * (len(physical_edges) - 1)
    for j, i in enumerate(panels):
        ref = samples[-1][j]
        differences = [
            source_interpolation(len(s[j]), len(ref)) @ s[j] - ref for s in samples[:-1]
        ]
        current[i] = np.stack((ref, *differences), axis=-1)
    P, V, _ = _green_work(physical_edges, degree, current, keep_dual=False)
    write_packet(
        output,
        dict(orders=orders, source_work=P, volume_work=V, source_bounds=bounds),
        dict(
            scope=region_order_work.__doc__,
            step_sha256=km["step_sha256"],
            mixtures_sha256=km["sha256"],
            fields="finest field, then each lower order minus finest",
            provenance=pr,
        ),
        source=__file__,
    )


def mixture_work(
    output,
    solution,
    grid,
    facs,
    native_green,
    mixtures,
    *,
    degree,
    workers=1,
    switch_band=None,
    fixed_tail=False,
):
    """Sum FACs and sheets before measuring their magnetic energy."""
    from green_apex_fields import closed_apex_spectrum, longitude_band_densities

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    g, gm = read_arrays(grid, pr, keys=["source_radii", "offsets", "radial_edges", "degree"])
    y, ym = read_arrays(facs, pr, keys=["fine_currents", "apex_edges"])
    _, fm = read_arrays(native_green, pr, keys=[])
    keys = (
        ["fine_coefficients"]
        if switch_band is None
        else [
            "retained_fac_coefficients",
            "longitude_band_coefficients",
            "span_coefficients",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "drives",
        ]
    )
    m, mm = read_arrays(mixtures, pr, keys=["old_physical_currents", *keys])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert all(metadata["geometry_sha256"] == gh for metadata in (sm, pm, gm, ym, fm, mm))
    assert (
        sm["baseline_sha256"] == pm["sha256"]
        and sm["sha256"] == gm["solution_sha256"] == mm["solution_sha256"]
    )
    retained = "sources_sha256" if switch_band is None else "retained_sources_sha256"
    assert ym["sha256"] == mm[retained] == fm["directions_sha256"]
    assert gm["sha256"] == fm["candidate_sha256"] == ym["candidate_sha256"]
    native_degree = int(max(g["degree"]))
    if degree < native_degree:
        raise ValueError("Retain the native harmonics for an overlap check.")
    if fixed_tail and (switch_band is None or degree <= native_degree):
        raise ValueError("The fixed-drive tail needs a switch and degrees above the native field.")
    sh = SHBasis(
        degree, degree, min_degree=native_degree + 1 if fixed_tail else 1, legendre_method="scipy"
    )
    rule = fm["source_quadrature"]
    longitude = None
    reduced = {}
    if switch_band is None:
        old = m["old_physical_currents"]
        density = y["fine_currents"] @ m["fine_coefficients"]
    else:
        sources, green, circuits = switch_band
        b, bm = read_arrays(sources, pr)
        _, bg = read_arrays(green, pr, keys=[])
        obs, om = read_arrays(circuits, pr, keys=["cases", "components_V", "fixed_drive"])
        assert bm["sha256"] == mm["sources_sha256"] == bg["directions_sha256"]
        assert bg["candidate_sha256"] == gm["sha256"] and om["step_sha256"] == mm["sha256"]
        np.testing.assert_array_equal(b["apex_edges"], y["apex_edges"])

        # The parent fields and their physical changes contain both
        # native solutions, without any circuit entering the trial.
        def parent_and_change(values):
            if fixed_tail:
                d = obs["fixed_drive"]
                return np.stack((values[0] @ d, (values[-1] - values[0]) @ d), axis=-1)
            return np.concatenate((values[0], values[-1] - values[0]), axis=-1)

        old = parent_and_change(m["old_physical_currents"])
        extra = parent_and_change(m["longitude_band_coefficients"])
        meridian, w = longitude_band_densities(b)
        density = meridian @ extra
        density[:, : y["fine_currents"].shape[1]] += y["fine_currents"] @ parent_and_change(
            m["retained_fac_coefficients"]
        )
        longitude = w @ extra
        rule = bg["source_quadrature"]
        X = parent_and_change(m["span_coefficients"])
        reduced = dict(
            trial=X,
            solved_poloidal=X.T @ m["poloidal_work"] @ X,
            solved_toroidal=X.T @ m["toroidal_work"] @ X,
            upper_work=X.T @ m["upper_work"],
            geographic_cases=obs["cases"],
            geographic_components_V=parent_and_change(obs["components_V"]),
            fixed_drive=obs["fixed_drive"],
        )
    original = current_spectrum(solution.parent, geo, native, tubes, s, sm, pm, pr, old)

    def spectrum(r):
        added = closed_apex_spectrum(
            geo, sh, r, y["apex_edges"], density, *rule, longitude_return=longitude
        )[1]
        return original(sh, r) + added

    work, volume, dual = integrated_green_work(g, sh.n, spectrum, workers, keep_dual=fixed_tail)
    if fixed_tail:
        # The Green dual acts on *any* physical current at these
        # nodes. Keep it so the other equations can be checked without
        # reconstructing a separate field for every trial coefficient.
        d = obs["fixed_drive"]
        reduced.update(
            source_dual=dual,
            source_radii=g["source_radii"],
            offsets=g["offsets"],
            degree=sh.n,
            order=sh.m,
            apex_edges=y["apex_edges"],
            current_order=int(max(abs(b["signed_order"]))),
            physical_drive=d,
            upper_work=(reduced["upper_work"] @ d)[:, None],
            fixed_drive=[1.0],
        )
    write_packet(
        output,
        dict(source_work=work, volume_work=volume, **reduced),
        dict(
            scope=mixture_work.__doc__,
            degree=degree,
            native_degree=native_degree,
            geometry_sha256=gh,
            mixtures_sha256=mm["sha256"],
            source_quadrature=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def tail_actions(output, solution, field, *, interval, perimeter_dual=None):
    """Test Green fields and optional ribbon rows on all currents."""
    from periodic_current_observation import periodic_flux_work

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    a, am = read_arrays(
        field,
        pr,
        keys=[
            "offsets",
            "source_radii",
            "source_dual",
            "degree",
            "order",
            "apex_edges",
            "current_order",
        ],
    )
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert gh == pm["geometry_sha256"] == sm["geometry_sha256"] == am["geometry_sha256"]
    if "solution_sha256" in am:
        assert sm["sha256"] == am["solution_sha256"]
    else:
        assert sm["sha256"] in am["provenance"].values()
    assert sm["baseline_sha256"] == pm["sha256"]
    lo, hi = interval
    off = a["offsets"]
    if not 0 <= lo < hi < len(off):
        raise ValueError("Use a nonempty range of Green source intervals.")
    L, first = int(a["degree"].max()), int(a["degree"].min())
    sh = SHBasis(L, L, min_degree=first, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, a["degree"])
    np.testing.assert_array_equal(sh.m, a["order"])
    original = matched_poloidal_sources(
        solution.parent,
        geo,
        native,
        tubes,
        s,
        sm,
        pm,
        pr,
        source_refinement=am.get("source_refinement", 1),
    )
    # Evaluate work on the actual FAC and sheet measures. Keep the
    # raw periodic rows: the longitude return has no mean, while an
    # apex redistribution can have a nonzero longitude mean.
    extra, meta = {}, {}
    if perimeter_dual is not None:
        obs, om = read_arrays(perimeter_dual, pr, keys=["perimeter_dual_V"])
        assert om["field_sha256"] == am["sha256"]
        meta["perimeter_dual_sha256"] = om["sha256"]
    nwork = a["source_dual"].shape[-1]
    old, periodic = 0, 0
    for i in range(off[lo], off[hi]):
        r, W = a["source_radii"][i], a["source_dual"][i]
        if perimeter_dual is not None:
            W = np.column_stack((W, obs["perimeter_dual_V"][i]))
        old += original(sh, r, W)
        periodic += periodic_flux_work(
            geo,
            sh,
            r,
            None,
            W,
            int(a["current_order"]),
            *am["source_quadrature"],
            2,
            apex_edges=a["apex_edges"],
        )
    if perimeter_dual is not None:
        extra.update(perimeter_original_V=old[nwork:], perimeter_periodic_V=periodic[nwork:])
    write_packet(
        output,
        dict(
            indices=np.arange(lo, hi),
            original_work=old[:nwork],
            periodic_work=periodic[:nwork],
            **extra,
        ),
        dict(
            scope=tail_actions.__doc__,
            field_sha256=am["sha256"],
            subdomains=len(off) - 1,
            **meta,
            provenance=pr,
        ),
        source=__file__,
    )


def measure_sources(
    folder,
    output,
    solution,
    radial,
    *,
    shell=None,
    intervals=None,
    source_order=None,
    direction=None,
    switch=None,
):
    """Expand the switch currents, or check one shell by adjunction.

    The volume run uses the actual signed rates for three saved
    drives. The shell check adds a random all-current mixture and
    four disjoint geographic test bands independent of the ribbons.
    """
    pr = {}
    s, sm = read_arrays(
        solution, pr, keys=["rate", "old_indices", "profile", "signed_order", "diagnostic_drives"]
    )
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    a, am = read_arrays(radial, pr, keys=["source_radii", "degrees", "radial_edges"])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert gh == am["geometry_sha256"] == sm["geometry_sha256"] == pm["geometry_sha256"]
    assert am["solution_sha256"] == sm["sha256"] and sm["baseline_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    L = int(max(a["degrees"]))
    h = SHBasis(L, L, legendre_method="scipy")
    rng = np.random.default_rng(1736)
    ell = np.asarray(h.n)
    rates = s["rate"][-1] @ s["diagnostic_drives"]
    meta = dict(
        scope=measure_sources.__doc__,
        solution_sha256=sm["sha256"],
        radial_sha256=am["sha256"],
        geometry_sha256=gh,
        provenance=pr,
    )
    if intervals is not None:
        if switch is not None:
            step, km = read_arrays(switch, pr, keys=["drives", "old_physical_currents"])
            assert km["solution_sha256"] == sm["sha256"] and km["geometry_sha256"] == gh
            np.testing.assert_array_equal(step["drives"], s["diagnostic_drives"])
            # Previous and re-equilibrated solutions, all three drives.
            # Finer FAC spectra are separate, on the same radial nodes.
            rates = np.concatenate(step["old_physical_currents"][[0, -1]], axis=1)
            meta["switch_sha256"] = km["sha256"]
        elif direction is not None:
            change, cm = read_arrays(direction, pr, keys=["physical_direction", "drives"])
            assert cm["solution_sha256"] == sm["sha256"] and cm["geometry_sha256"] == gh
            np.testing.assert_array_equal(change["drives"], s["diagnostic_drives"])
            rates = change["physical_direction"]
            meta["direction_sha256"] = cm["sha256"]
        first, last = intervals
        if not 0 <= first < last < len(a["radial_edges"]):
            raise ValueError("Select a nonempty range of physical source intervals.")
        q = am["source_order"] if source_order is None else source_order
        z, _ = roots_legendre(q)
        edges = a["radial_edges"]
        x = np.sqrt(np.diff(edges))[:, None] * (1 + z) / 2
        radii = (edges[1:, None] - x * x).ravel()
        if q == am["source_order"]:
            np.testing.assert_array_equal(radii, a["source_radii"])
        meta["source_order"] = q
        source = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, rates)
        ids = np.arange(first * q, last * q)
        spectra = np.empty((len(ids), len(ell), rates.shape[1]))
        for j, i in enumerate(ids):
            spectra[j] = source(h, radii[i])
            if (i + 1) % q == 0:
                print("All-degree current spectrum: interval", (i + 1) // q, flush=True)
        write_packet(
            output,
            dict(
                indices=ids,
                radii=radii[ids],
                intervals=np.arange(first, last),
                degree=ell,
                order=h.m,
                **({"df": spectra} if direction is None else {"direction_df": spectra}),
                drives=s["diagnostic_drives"],
            ),
            meta,
            source=__file__,
        )
        return
    r = a["source_radii"][shell]
    rates = np.column_stack((rng.normal(size=len(rates)), rates))
    bands = [(1, 16), (17, 48), (49, 72), (73, L)]
    tests = np.column_stack(
        [rng.normal(size=len(ell)) * ((ell >= lo) & (ell <= hi)) for lo, hi in bands]
    )
    start = perf_counter()
    source = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, rates)
    df = source(h, r)
    elapsed = perf_counter() - start
    forward = tests.T @ df
    start = perf_counter()
    rows = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)(h, r, tests)
    adjoint = rows @ rates
    scale = np.linalg.norm(rows, axis=1)[:, None] * np.linalg.norm(rates, axis=0)
    write_packet(
        output,
        dict(
            radius=r,
            degree=ell,
            order=h.m,
            bands=bands,
            df=df,
            test=tests,
            forward=forward,
            adjoint=adjoint,
            discrepancy=forward - adjoint,
            relative_by_mixture=np.linalg.norm(forward - adjoint, axis=0)
            / np.linalg.norm(adjoint, axis=0),
            relative_to_product_norm=(forward - adjoint) / scale,
        ),
        dict(**meta, shell=shell, forward_seconds=elapsed, adjoint_seconds=perf_counter() - start),
        source=__file__,
    )


if __name__ == "__main__":
    if sys.argv[1:2] in (["switch-sources"], ["switch-field"]):
        samples = sys.argv[1] == "switch-sources"
        action = switch_sources if samples else switch_field
        p = argparse.ArgumentParser(description=action.__doc__)
        for name in (
            ("output", "solution", "grid", "facs", "mixtures")
            if samples
            else ("output", "grid", "facs", "mixtures")
        ):
            p.add_argument(name, type=Path)
        p.add_argument(
            "--rule",
            type=Path,
            help="Common P/T radial rule; omit to replay the original Green nodes.",
        )
        if samples:
            p.add_argument("--interval", type=int, nargs=2, required=True)
            p.add_argument("--degree", type=int, required=True)
            p.add_argument(
                "--min-degree", type=int, default=1, help="First degree of this field band."
            )
            p.add_argument(
                "--source-refinement",
                type=float,
                default=1,
                help="Scale the physical source quadrature; keep the geographic field degree fixed.",
            )
        else:
            p.add_argument("parts", nargs="+", type=Path)
        action(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["region-order-work"]:
        p = argparse.ArgumentParser(description=region_order_work.__doc__)
        for key in ("output", "grid", "mixtures"):
            p.add_argument(key, type=Path)
        p.add_argument("--bounds", required=True, nargs=2, type=float)
        p.add_argument(
            "--level",
            dest="levels",
            type=Path,
            nargs=2,
            action="append",
            required=True,
            metavar=("RULE", "SOURCES"),
        )
        region_order_work(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["refine-switch-samples"]:
        p = argparse.ArgumentParser(description=refine_switch_samples.__doc__)
        for key in ("output", "grid", "mixtures", "rule", "fine_rule", "fine_sources"):
            p.add_argument(key, type=Path)
        p.add_argument("parts", nargs="+", type=Path)
        p.add_argument("--bounds", required=True, nargs=2, type=float)
        refine_switch_samples(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["tail-actions"]:
        p = argparse.ArgumentParser(description=tail_actions.__doc__)
        for key in ("output", "solution", "field"):
            p.add_argument(key, type=Path)
        p.add_argument("--interval", type=int, nargs=2, required=True)
        p.add_argument(
            "--perimeter-dual",
            type=Path,
            help="Evaluate reciprocal ribbon voltages with the same physical source quadrature.",
        )
        tail_actions(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["work"]:
        p = argparse.ArgumentParser(description=mixture_work.__doc__)
        for key in ("output", "solution", "grid", "facs", "native_green", "mixtures"):
            p.add_argument(key, type=Path)
        p.add_argument("--degree", type=int, required=True)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument(
            "--fixed-tail",
            action="store_true",
            help="Save the higher-degree field at its source nodes for the fixed drive.",
        )
        p.add_argument(
            "--switch-band",
            nargs=3,
            type=Path,
            metavar=("CURRENTS", "GREEN", "GEOGRAPHIC"),
            help="Use parent and increment fields of a free high-longitude switch.",
        )
        mixture_work(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("solution", type=Path)
    p.add_argument("radial", type=Path)
    p.add_argument("output", type=Path)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--shell", type=int)
    task.add_argument("--intervals", type=int, nargs=2, metavar=("FIRST", "STOP"))
    p.add_argument("--source-order", type=int, help="Resample the physical sources per interval.")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--direction",
        type=Path,
        help="Project this signed current correction instead of the switch itself.",
    )
    source.add_argument(
        "--switch", type=Path, help="Project original currents on the previous and new free rates."
    )
    args = p.parse_args()
    if args.source_order is not None and args.intervals is None:
        p.error("--source-order refines a volume interval, not a saved --shell")
    if (args.direction or args.switch) and args.intervals is None:
        p.error("A source direction or saved switch requires a volume interval.")
    measure_sources(
        args.folder,
        args.output,
        args.solution,
        args.radial,
        shell=args.shell,
        intervals=args.intervals,
        source_order=args.source_order,
        direction=args.direction,
        switch=args.switch,
    )
