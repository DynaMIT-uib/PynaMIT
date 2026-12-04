"""Independent geographic Faraday observation of finer closed FACs.

The currents are prescribed, not fitted. Reconstruct the poloidal
field from the curved FAC source and the toroidal field from the
radial *crossing current* on each sphere. Crossings are of the
actual traced IGRF lines, not currents flowing along radial lines.
Both measurements use the same predeclared circuit as the old
response. Neither uses a magnetic work row of the reduced solve.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from closed_footprint_voltage import poloidal_perimeters
from extend_longitude_potentials import write_packet
from grazing_closed_flux import panel_poloidal_weights
from green_apex_fields import closed_apex_spectrum
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from ribbon_field_projection import footprint_moments
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def observe(
    output,
    solution,
    directions,
    reference,
    component,
    interval,
    source_rule,
    path=3,
    max_degree=None,
):
    """Observe a predeclared finite circuit on a radial subdomain."""
    folder, pr = solution.parent, {}
    _, sm = read_arrays(solution, pr, keys=[])
    y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges", "drives"])
    s, rm = read_arrays(reference, pr, keys=["radii", "weights", "paths", "shells"])
    geo, _, tubes, gh = physical_current_sources(folder, pr)
    assert gh == ym["geometry_sha256"] == rm["geometry_sha256"] == sm["geometry_sha256"]
    assert ym["solution_sha256"] == sm["sha256"]
    assert rm["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
    ends = np.asarray(rm["endpoints"])[s["paths"].tolist().index(path)]
    A, fine = y["fine_currents"], y["apex_edges"]
    cutoffs = [96, 144, 176, 208] if component == "poloidal" else [144, 176, 208, 256, 320, 384]
    if max_degree is not None:
        cutoffs = cutoffs[: cutoffs.index(max_degree) + 1]
    sh = SHBasis(cutoffs[-1], cutoffs[-1], legendre_method="scipy")
    ell = np.asarray(sh.n)
    volts = []
    if component == "poloidal":
        # Match the archived geographic observer's source *integration*
        # panels even though the new FAC itself uses finer apex knots.
        cuts = [u for b in tubes[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges = np.unique(np.r_[INNER, cuts, sm["apex_edges"], OUTER])
        count = len(edges) - 1
        radial_order = rm["radial_order"]
        rlegs, legs = poloidal_perimeters(geo, sh, ends, 96, 48)
    else:
        count = len(s["shells"])
    lo, hi = interval or (0, count)
    if not 0 <= lo < hi <= count:
        raise ValueError("Use a nonempty subdomain of the archived radial rule.")
    for i in range(lo, hi):
        work = np.zeros((len(cutoffs), A.shape[-1]))
        if component == "poloidal":
            nodes, w = panel_poloidal_weights(ell, rlegs, legs, edges, radial_order, intervals=[i])
            for r, weights in zip(nodes, w, strict=True):
                _, df = closed_apex_spectrum(geo, sh, r, fine, A, *source_rule)
                signed = (weights[:, 0] - weights[:, 1])[:, None] * df
                work += np.stack([signed[ell <= k].sum(0) for k in cutoffs])
        else:
            j = s["shells"][i]
            r, dw = s["radii"][j], s["weights"][j]
            if r < max(ends[:, 0] + ends[:, 2]):
                moment = footprint_moments(geo, r, ends, sh, 72)[0]
                jr, _ = closed_apex_spectrum(
                    geo, sh, r, fine, A, *source_rule, components=("radial",)
                )
                signed = (dw * r**2 * moment / (ell * (ell + 1)))[:, None] * jr
                work = np.stack([signed[ell <= k].sum(0) for k in cutoffs])
        volts.append(sm["voltage_unit"] * work)
        print("Geographic", component, "subdomain", i + 1, "/", count, flush=True)
    write_packet(
        output,
        dict(
            path=path,
            drives=y["drives"],
            cutoffs=cutoffs,
            indices=np.arange(lo, hi),
            voltage_V=volts,
        ),
        dict(
            scope=__doc__,
            component=component,
            subdomains=count,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            directions_sha256=ym["sha256"],
            source_quadrature=source_rule,
            radial_order=rm["radial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def measure_pair_rows(
    output,
    solution,
    reference,
    component,
    degree,
    paths,
    interval,
    source_rule,
    longitude_order=None,
):
    """Measure a geographic ribbon on periodic, charge-balanced FACs.

    Apply the signed perimeter field to the traced sources, rather
    than constructing a magnetic field for each source. The result
    depends on the circuit and the source space, not on any solution
    rates, driving fields or selected FAC combinations.
    """
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from periodic_current_observation import periodic_flux_work

    folder, pr = solution.parent, {}
    state, sm = read_arrays(solution, pr, keys=["current_orders"])
    ref, rm = read_arrays(reference, pr, keys=["radii", "weights", "paths", "shells"])
    geo, _, tubes, gh = physical_current_sources(folder, pr)
    assert gh == sm["geometry_sha256"] == rm["geometry_sha256"]
    assert rm["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
    ends = np.asarray(rm["endpoints"])[[ref["paths"].tolist().index(j) for j in paths]]
    coarse = np.asarray(sm["apex_edges"])
    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    order = int(max(state["current_orders"])) if longitude_order is None else longitude_order
    sh = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(sh.n)
    forms = np.zeros((len(paths), 2 * order + len(knot) * (2 * order + 1)))
    if component == "poloidal":
        cuts = [u for b in tubes[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges = np.unique(np.r_[INNER, cuts, coarse, OUTER])
        rlegs, legs = poloidal_perimeters(geo, sh, ends.reshape(-1, 4), 96, 48)
        count = len(edges) - 1
    else:
        count = len(ref["shells"])
    lo, hi = interval or (0, count)
    if not 0 <= lo < hi <= count:
        raise ValueError("Choose a nonempty part of the physical radial rule.")
    for i in range(lo, hi):
        if component == "poloidal":
            rr, w = panel_poloidal_weights(
                ell, rlegs, legs, edges, rm["radial_order"], intervals=[i]
            )
            for r, weights in zip(rr, w, strict=True):
                P = weights[:, ::2] - weights[:, 1::2]
                forms += periodic_flux_work(
                    geo, sh, r, None, P, order, *source_rule, 2, apex_edges=fine
                )
        else:
            j = ref["shells"][i]
            r, dr = ref["radii"][j], ref["weights"][j]
            active = np.flatnonzero(r < (ends[..., 0] + ends[..., 2]).max(axis=1))
            if not len(active):
                continue
            T = np.zeros((len(ell), len(paths)))
            for k in active:
                T[:, k] = footprint_moments(geo, r, ends[k], sh, 72)[0]
            T *= (dr * r**2 / (ell * (ell + 1)))[:, None]
            forms += periodic_flux_work(
                geo, sh, r, T, None, order, *source_rule, 2, apex_edges=fine
            )
    if longitude_order is None:
        _, contrasts = nested_flux_rows(forms, knot, added, nearby, order)
        voltages = dict(contrast_V=sm["voltage_unit"] * contrasts)
    else:
        # The first 2m modes return current between longitudes.
        # A row on meridional pairs alone would omit their work.
        voltages = dict(periodic_work_V=sm["voltage_unit"] * forms)
    write_packet(
        output,
        dict(
            **voltages,
            paths=paths,
            indices=np.arange(lo, hi),
            apex_edges=fine,
            fine_profiles=added,
            coarse_profiles=nearby,
        ),
        dict(
            scope=measure_pair_rows.__doc__,
            component=component,
            degree=degree,
            current_order=order,
            subdomains=count,
            source_quadrature=source_rule,
            radial_order=rm["radial_order"],
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            reference_sha256=rm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def geographic_current_rows(parts, pr, *, cases, edges, order, solution_sha, field):
    """Sum radial work once per component, degree and path."""
    rows, covered, counts = {}, {}, {}
    definition = None
    for part in parts:
        a, m = read_arrays(part, pr)
        assert m["solution_sha256"] == solution_sha and m["current_order"] == order
        np.testing.assert_array_equal(a["apex_edges"], edges)
        key = (
            m["reference_sha256"],
            tuple(a["fine_profiles"]),
            tuple(a["coarse_profiles"]),
            tuple(m["source_quadrature"]),
            m["radial_order"],
        )
        if definition is not None and key != definition:
            raise ValueError("Use the same reference geometry, FACs and integration rule.")
        definition = key
        for path, part_work in zip(a["paths"], a[field], strict=True):
            row = (int(path), m["component"], m["degree"])
            if row not in rows:
                rows[row] = np.zeros_like(part_work)
                covered[row], counts[row] = [], m["subdomains"]
            if m["subdomains"] != counts[row]:
                raise ValueError("Each component needs a single radial rule.")
            rows[row] += part_work
            covered[row].extend(a["indices"])
    components = ("poloidal", "toroidal")
    if not rows:
        raise ValueError("Supply integrated current rows for both field components.")
    if cases is None:
        degrees = {degree for _, _, degree in rows}
        if len(degrees) != 1:
            raise ValueError(
                "Specify the poloidal and toroidal cutoffs of each mixed-degree circuit."
            )
        degree = degrees.pop()
        cases = [[p, degree, degree] for p in dict.fromkeys(p for p, _, _ in rows)]
    required = [
        (p, component, degree)
        for p, P, T in cases
        for component, degree in zip(components, (P, T), strict=True)
    ]
    for row in required:
        if row not in rows or sorted(covered[row]) != list(range(counts[row])):
            raise ValueError(
                f"Cover the full {row[1]} radial rule once for path {row[0]} at degree {row[2]}."
            )
    if set(rows) != set(required):
        raise ValueError("The supplied rows must correspond to the declared circuits.")
    physical = np.stack([rows[row] for row in required]).reshape(len(cases), 2, -1)
    return cases, physical, definition


def pair_observer(output, sources, observer, parts, cases=None):
    """Compare geographic work rows with independent FAC fields."""
    pr = {}
    y, ym = read_arrays(sources, pr, keys=["contrast_currents", "apex_edges"])
    direct, om = read_arrays(observer, pr, keys=["cases", "fine_source_V"])
    assert om["sources_sha256"] == ym["sha256"]
    currents = y["contrast_currents"]
    cases, physical, (reference, fine, coarse, _, _) = geographic_current_rows(
        parts,
        pr,
        cases=cases,
        edges=y["apex_edges"],
        order=(currents.shape[1] - 1) // 2,
        solution_sha=om["solution_sha256"],
        field="contrast_V",
    )
    use = [direct["cases"].tolist().index(list(case)) for case in cases]
    selected = physical @ currents.reshape(-1, currents.shape[-1])
    write_packet(
        output,
        dict(
            cases=cases,
            fine_profiles=fine,
            coarse_profiles=coarse,
            contrast_V=physical,
            selected_V=selected,
            forward_V=direct["fine_source_V"][use],
        ),
        dict(
            scope=pair_observer.__doc__,
            reference_sha256=reference,
            components=["poloidal", "toroidal"],
            geometry_sha256=om["geometry_sha256"],
            solution_sha256=om["solution_sha256"],
            sources_sha256=ym["sha256"],
            observer_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def band_observer(output, retained, sources, observer, parts):
    """Observe FACs returning both meridionally and between longitudes.

    Use geographic flux alone, with no trial coefficients. Re-observe
    retained FACs on the same quadrature. Keep both magnetic components
    and both returns separate until their signed work is added.
    """
    pr = {}
    old, om = read_arrays(retained, pr, keys=["fine_currents", "apex_edges"])
    y, ym = read_arrays(sources, pr)
    a, am = read_arrays(observer, pr)
    assert om["sha256"] == am["sources_sha256"]
    for key in ("geometry_sha256", "solution_sha256"):
        assert am[key] == ym[key] == om[key]
    np.testing.assert_array_equal(y["apex_edges"], old["apex_edges"])
    np.testing.assert_array_equal(y["drives"], a["drives"])
    m = int(max(abs(y["signed_order"])))
    cases, row, (reference, _, _, source_rule, radial_order) = geographic_current_rows(
        parts,
        pr,
        cases=a["cases"].tolist(),
        edges=y["apex_edges"],
        order=m,
        solution_sha=am["solution_sha256"],
        field="periodic_work_V",
    )
    if radial_order != am["support_order"]:
        raise ValueError("Use the retained observer's radial quadrature.")
    # For w(u), the density transferring current in longitude, the
    # constant phase is forbidden. Each meridional U_i(u)-w(u) has zero
    # apex integral. Its constant phase is physical (index zero).
    phase = 2 * abs(y["signed_order"]) - (y["signed_order"] > 0)
    meridian = row[..., 2 * m :].reshape(*row.shape[:2], -1, 2 * m + 1)
    between_longitudes = row[..., phase - 1] @ y["longitude_return"]
    within_meridian = np.einsum("ckim,imf->ckf", meridian[..., phase], y["meridional_return"])
    previous = old["fine_currents"]
    replay = np.einsum("ckim,imf->ckf", meridian[..., : previous.shape[1]], previous)
    write_packet(
        output,
        dict(
            cases=cases,
            old_source_V=a["old_source_V"],
            fine_source_V=np.concatenate(
                (a["fine_source_V"], within_meridian + between_longitudes), axis=-1
            ),
            retained_replay_error_V=replay - a["fine_source_V"],
            meridional_return_V=within_meridian,
            longitude_return_V=between_longitudes,
            drives=a["drives"],
            fixed_drive=a["fixed_drive"],
            frozen_check_drive=a["frozen_check_drive"],
        ),
        dict(
            scope=band_observer.__doc__,
            geometry_sha256=am["geometry_sha256"],
            solution_sha256=am["solution_sha256"],
            sources_sha256=ym["sha256"],
            retained_sources_sha256=om["sha256"],
            retained_observer_sha256=am["sha256"],
            reference_sha256=reference,
            source_quadrature=source_rule,
            support_order=radial_order,
            components=am["components"],
            columns=am["columns"],
            provenance=pr,
        ),
        source=__file__,
    )


def extend_pair_observer(output, retained, sources, observer, pair_rows):
    """Apply the measured geographic circuit rows to new FACs.

    Each circuit is a linear functional of the current density.
    Keep the original-current voltage rows. Apply each component's
    geographic row to the new charge-balanced FAC coordinates.
    Do not copy voltages measured at a different harmonic cutoff.
    """
    pr = {}
    keys = ["fine_currents", "contrast_currents", "apex_edges"]
    old, om = read_arrays(retained, pr, keys=keys)
    y, ym = read_arrays(sources, pr, keys=keys)
    # Physical circuit rows act on densities, not on a particular
    # sequence of solves. An exact prefix can span several extensions.
    for key in ("geometry_sha256", "solution_sha256", "candidate_sha256"):
        assert ym[key] == om[key]
    np.testing.assert_array_equal(y["apex_edges"], old["apex_edges"])
    n = old["fine_currents"].shape[-1]
    if y["fine_currents"].shape[-1] <= n:
        raise ValueError("Supply additional FACs on the same physical source coordinates.")
    for key in ("fine_currents", "contrast_currents"):
        np.testing.assert_array_equal(y[key][..., :n], old[key])
    a, am = read_arrays(observer, pr)
    r, rm = read_arrays(pair_rows, pr)
    assert rm["observer_sha256"] == am["sha256"]
    assert rm["sources_sha256"] == am["sources_sha256"] == om["sha256"]
    assert rm["components"] == am["components"] == ["poloidal", "toroidal"]
    # The original single-cutoff archive predates component-wise cases.
    cases = (
        r["cases"].tolist()
        if "cases" in r
        else [[int(j), rm["degree"], rm["degree"]] for j in r["paths"]]
    )
    use = [a["cases"].tolist().index(case) for case in cases]
    new = y["contrast_currents"][..., n:]
    new_volts = r["contrast_V"] @ new.reshape(-1, new.shape[-1])
    write_packet(
        output,
        dict(
            cases=cases,
            old_source_V=a["old_source_V"][use],
            fine_source_V=np.concatenate((a["fine_source_V"][use], new_volts), axis=-1),
            drives=a["drives"],
            fixed_drive=a["fixed_drive"],
            frozen_check_drive=a["frozen_check_drive"],
        ),
        dict(
            scope=extend_pair_observer.__doc__,
            geometry_sha256=ym["geometry_sha256"],
            solution_sha256=ym["solution_sha256"],
            sources_sha256=ym["sha256"],
            components=am["components"],
            columns=am["columns"],
            support_order=am["support_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(output, solution, step, old_observation, old_drive, poloidal, toroidal):
    """Compare geographic Faraday voltages on the same three drives."""
    from closed_switch_work import unit_drive_operator

    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(
        step, pr, keys=["span_coefficients", "drives", "poloidal_V", "toroidal_V", "paths"]
    )
    a, am = read_arrays(
        old_observation,
        pr,
        keys=[
            "paths",
            "drives",
            "toroidal_cutoffs",
            "fixed_drive_V",
            "poloidal_cutoff",
            "span_operator_norm_V",
        ],
    )
    b, bm = read_arrays(
        old_drive, pr, keys=["paths", "drives", "toroidal_cutoffs", "maximizing_coefficients"]
    )
    g, gm = read_arrays(
        solution.parent / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    p, pm = read_arrays(poloidal, pr)
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (xm, am, bm, pm, gm))
    assert am["candidate_sha256"] == bm["candidate_sha256"] == xm["candidate_sha256"]
    assert am["solution_sha256"] == xm["solution_sha256"] == pm["solution_sha256"] == sm["sha256"]
    assert xm["directions_sha256"] == pm["directions_sha256"] and pm["component"] == "poloidal"
    np.testing.assert_array_equal(p["indices"], np.arange(pm["subdomains"]))
    for data in (a, b, p):
        np.testing.assert_array_equal(data["drives"], x["drives"])
    np.testing.assert_array_equal(a["paths"], b["paths"])
    np.testing.assert_array_equal(b["toroidal_cutoffs"], a["toroidal_cutoffs"])
    path = p["path"].item()
    j = a["paths"].tolist().index(path)
    jp = x["paths"].tolist().index(path)
    obs = a["toroidal_cutoffs"]
    P = p["voltage_V"].sum(0)[p["cutoffs"].tolist().index(a["poloidal_cutoff"].item())]
    T = np.zeros((len(obs), len(P)))
    seen = []
    count, rule = None, None
    for part in toroidal:
        t, tm = read_arrays(part, pr)
        assert tm["component"] == "toroidal" and tm["directions_sha256"] == pm["directions_sha256"]
        assert t["path"].item() == path and tm["radial_order"] == pm["radial_order"]
        np.testing.assert_array_equal(t["drives"], p["drives"])
        if rule is not None and (tm["source_quadrature"] != rule or tm["subdomains"] != count):
            raise ValueError("Do not mix different source or radial rules in one observation.")
        count, rule = tm["subdomains"], tm["source_quadrature"]
        select = [t["cutoffs"].tolist().index(k) for k in obs]
        T += t["voltage_V"].sum(0)[select]
        seen.extend(t["indices"])
    np.testing.assert_array_equal(seen, np.arange(count))
    # The old and new fields are linear responses to exactly the same
    # three applied drives. The old T angular check holds P at 208.
    mixed = np.column_stack((a["fixed_drive_V"][1, :, j], P + T))
    values = x["span_coefficients"].transpose(0, 2, 1) @ mixed.T
    values = values.swapaxes(1, 2)
    np.testing.assert_allclose(values[0], a["fixed_drive_V"][1, :, j], atol=1e-14, rtol=1e-14)
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ x["drives"], mode="r")
    maxima = np.linalg.norm(unit_drive_operator(values, R.T), axis=-1)
    np.testing.assert_allclose(maxima[0], a["span_operator_norm_V"][1, :, j], atol=5e-15)
    # Keep the old degree-384 maximizing direction fixed across trials.
    fixed = b["maximizing_coefficients"][-1, j]
    native = x["poloidal_V"][:, jp] + x["toroidal_V"][:, jp]
    write_packet(
        output,
        dict(
            path=path,
            drives=x["drives"],
            toroidal_cutoffs=obs,
            poloidal_cutoff=a["poloidal_cutoff"],
            geographic_V=values,
            span_operator_norm_V=maxima,
            degree384_drive=fixed,
            fixed_drive_V=values @ fixed,
            native_fixed_drive_V=native @ fixed,
            geographic_minus_native_V=values - native[:, None, :],
            fine_poloidal_V=P,
            fine_toroidal_V=T,
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            trial_order=xm["trial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def readjusted_circuits(output, solution, step, anchor, high, earlier, new_fields):
    """Measure old and new FAC flux separately on the same circuits."""
    from closed_switch_work import unit_drive_operator

    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(
        step,
        pr,
        keys=[
            "old_physical_currents",
            "fine_coefficients",
            "native_poloidal_V",
            "native_toroidal_V",
            "drives",
            "paths",
        ],
    )
    a, am = read_arrays(anchor, pr, keys=["geographic_work", "cutoffs", "paths"])
    h, hm = read_arrays(
        high,
        pr,
        keys=[
            "toroidal_band_work",
            "poloidal_cutoff",
            "toroidal_cutoffs",
            "paths",
            "drives",
            "fixed_drive_V",
        ],
    )
    b, bm = read_arrays(
        earlier,
        pr,
        keys=[
            "path",
            "degree384_drive",
            "drives",
            "fixed_drive_V",
            "fine_poloidal_V",
            "fine_toroidal_V",
        ],
    )
    g, gm = read_arrays(
        solution.parent / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (xm, am, hm, bm, gm))
    assert all(m["solution_sha256"] == sm["sha256"] for m in (xm, am, hm, bm))
    assert hm["candidate_sha256"] == xm["candidate_sha256"]
    assert hm["sha256"] in bm["provenance"].values()
    for k in (h, b):
        np.testing.assert_array_equal(k["drives"], x["drives"])
    np.testing.assert_array_equal(a["paths"], x["paths"])
    np.testing.assert_array_equal(h["paths"], [b["path"].item()])
    assert h["poloidal_cutoff"] == h["toroidal_cutoffs"][0] == a["cutoffs"][-1]

    # Sum only disjoint radial pieces, retaining the P and T spectra.
    fields, seen, shape = {}, {}, {}
    for file in new_fields:
        k, m = read_arrays(file, pr)
        assert m["directions_sha256"] == xm["directions_sha256"]
        assert m["solution_sha256"] == sm["sha256"] and m["radial_order"] == am["support_order"]
        np.testing.assert_array_equal(k["drives"], x["drives"])
        key = (m["component"], k["path"].item())
        rule = (m["subdomains"], tuple(k["cutoffs"]), tuple(m["source_quadrature"]))
        if key in shape and shape[key] != rule:
            raise ValueError("Different field or source rules for the same circuit.")
        shape[key] = rule
        seen.setdefault(key, []).extend(k["indices"])
        for degree, voltage in zip(k["cutoffs"], k["voltage_V"].sum(0), strict=True):
            band = (*key, degree)
            fields[band] = fields.get(band, 0) + voltage
    for key, ids in seen.items():
        np.testing.assert_array_equal(sorted(ids), np.arange(shape[key][0]))

    old, fine, unit = x["old_physical_currents"], x["fine_coefficients"], sm["voltage_unit"]
    base = a["geographic_work"]
    components = ["poloidal", "toroidal"]
    additions = np.array(
        [[[fields[k, j, ell] for j in a["paths"]] for ell in a["cutoffs"]] for k in components]
    )
    low_old = unit * np.einsum("clpi,tij->ctlpj", base, old, optimize=True)
    low_fine = np.einsum("clpi,tij->ctlpj", additions, fine, optimize=True)
    low = (low_old + low_fine).sum(0)
    path = b["path"].item()
    j = a["paths"].tolist().index(path)
    extra = h["toroidal_band_work"][:, 0].copy()
    extra[0] = 0  # The first measured band overlaps the anchor.
    old_rows = base[:, -1, j].sum(0) + extra.cumsum(0)
    p = fields["poloidal", path, h["poloidal_cutoff"].item()]
    t = np.stack([fields["toroidal", path, k] for k in h["toroidal_cutoffs"]])
    np.testing.assert_allclose(p, b["fine_poloidal_V"], atol=2e-14)
    np.testing.assert_allclose(t, b["fine_toroidal_V"], atol=2e-14)
    high_old = unit * (old_rows @ old)
    high_fine = (p + t) @ fine
    high_total = high_old + high_fine
    fixed = b["degree384_drive"]
    native = x["native_poloidal_V"] + x["native_toroidal_V"]
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ x["drives"], mode="r")
    other = a["paths"] != path
    p_old = np.diff(base[0, :, j], axis=0)
    p_fine = np.diff(additions[0, :, j], axis=0) / unit
    # Subtract the common low-degree field before contracting with
    # the signed physical currents. Subtracting two completed voltage
    # readings carries roundoff from both much larger fields.
    p_band_V = unit * (p_old @ old[-1] + p_fine @ fine[-1])
    # Keep both wider loops and the independent *poloidal* increments
    # on the narrow loop. Their physical work rows, not just voltages
    # on these rates, are needed to test them at current equilibrium.
    controls = [
        *(f"C{k} P{a['cutoffs'][-1]}/T{a['cutoffs'][-1]}" for k in a["paths"][other]),
        *(
            f"C{path} P{hi} minus P{lo}"
            for lo, hi in zip(a["cutoffs"][:-1], a["cutoffs"][1:], strict=True)
        ),
    ]
    write_packet(
        output,
        dict(
            paths=x["paths"],
            cutoffs=a["cutoffs"],
            drives=x["drives"],
            fixed_drive=fixed,
            geographic_old_components_V=low_old,
            geographic_fine_components_V=low_fine,
            geographic_fixed_drive_V=low @ fixed,
            geographic_span_max_V=np.linalg.norm(unit_drive_operator(low, R.T), axis=-1),
            native_fixed_drive_V=native @ fixed,
            native_span_max_V=np.linalg.norm(unit_drive_operator(native, R.T), axis=-1),
            high_path=path,
            poloidal_cutoff=h["poloidal_cutoff"],
            toroidal_cutoffs=h["toroidal_cutoffs"],
            high_old_V=high_old,
            high_fine_V=high_fine,
            # Keep the observer itself, not only its action on the
            # approximate rates. Rows here use physical FAC coordinates.
            geographic_old_work=old_rows,
            geographic_fine_work=(p + t) / unit,
            control_labels=controls,
            control_old_work=np.vstack((base[:, -1].sum(0)[other], p_old)),
            control_fine_work=np.vstack((additions[:, -1].sum(0)[other] / unit, p_fine)),
            control_V=np.vstack((low[-1, -1, other], p_band_V)),
            poloidal_band_replay_V=p_band_V
            - np.diff(low_old[0, -1, :, j] + low_fine[0, -1, :, j], axis=0),
            high_fixed_drive_V=high_total @ fixed,
            high_span_max_V=np.linalg.norm(unit_drive_operator(high_total, R.T), axis=-1),
            original_replay_V=high_total[0] - h["fixed_drive_V"][1, :, 0],
            anchor_replay_V=high_total[:, 0] - low[:, -1, j],
        ),
        dict(
            scope=readjusted_circuits.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            step_sha256=xm["sha256"],
            directions_sha256=xm["directions_sha256"],
            trial_order=xm["trial_order"],
            components=components,
            provenance=pr,
        ),
        source=__file__,
    )


def physical_circuits(output, solution, sources, anchor, high, diagnostic, parts):
    """Build independent physical voltage rows; use no solved rates."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    y, ym = read_arrays(sources, pr, keys=["fine_currents"])
    a, am = read_arrays(anchor, pr, keys=["geographic_work", "cutoffs", "paths"])
    h, hm = read_arrays(
        high, pr, keys=["toroidal_band_work", "toroidal_cutoffs", "poloidal_cutoff", "paths"]
    )
    c, cm = read_arrays(diagnostic, pr, keys=["drives", "degree384_drive"])
    assert all(m["solution_sha256"] == sm["sha256"] for m in (ym, am, hm, cm))
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (ym, am, hm))
    path = h["paths"].item()
    cut = a["cutoffs"].tolist()
    T = h["toroidal_cutoffs"].tolist()
    assert T[0] == cut[-1] == h["poloidal_cutoff"]
    # Store physical functionals, independently of which equilibrium
    # will be measured. Only disjoint radial pieces may be added.
    sets = {}
    fine = {}
    covered = {}
    for part in parts:
        d, dm = read_arrays(part, pr)
        assert dm["solution_sha256"] == sm["sha256"] and dm["directions_sha256"] == ym["sha256"]
        assert dm["radial_order"] == am["support_order"]
        k = (d["path"].item(), dm["component"])
        rule = (tuple(d["cutoffs"]), dm["subdomains"], tuple(dm["source_quadrature"]))
        if k in sets and rule != sets[k]:
            raise ValueError("Do not mix cutoffs or source rules for one field.")
        sets[k] = rule
        covered.setdefault(k, []).extend(d["indices"])
        for ell, V in zip(d["cutoffs"], d["voltage_V"].sum(0), strict=True):
            key = (*k, ell)
            fine[key] = fine.get(key, 0) + V
    for k, ix in covered.items():
        np.testing.assert_array_equal(sorted(ix), np.arange(sets[k][1]))
    cases = [(j, k, k) for j in a["paths"].tolist() for k in cut]
    cases += [(path, p, t) for p in cut for t in T if (path, p, t) not in cases]
    old_rows = []
    new_rows = []
    extra = h["toroidal_band_work"][:, 0].copy()
    extra[0] = 0
    extra = np.cumsum(extra, axis=0)
    for j, p, t in cases:
        i = a["paths"].tolist().index(j)
        pol = a["geographic_work"][0, cut.index(p), i]
        tor = a["geographic_work"][1, cut.index(min(t, cut[-1])), i].copy()
        if t > cut[-1]:
            assert j == path
            tor += extra[T.index(t)]
        old_rows.append((pol, tor))
        new_rows.append((fine[j, "poloidal", p], fine[j, "toroidal", t]))
    new_rows = np.array(new_rows)
    assert new_rows.shape[-1] == y["fine_currents"].shape[-1]
    write_packet(
        output,
        dict(
            cases=cases,
            old_source_V=sm["voltage_unit"] * np.array(old_rows),
            fine_source_V=new_rows,
            drives=c["drives"],
            fixed_drive=c["degree384_drive"],
            frozen_check_drive=[-1, -0.66, -0.56],
        ),
        dict(
            scope=physical_circuits.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            sources_sha256=ym["sha256"],
            components=["poloidal", "toroidal"],
            columns=["path", "poloidal degree", "toroidal degree"],
            support_order=am["support_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def observe_shared_rates(output, step, observer):
    """Apply the fixed geographic observer to every re-solved trial."""
    from closed_switch_work import unit_drive_operator
    from green_switch_iteration import _signed_work

    pr = {}
    a, am = read_arrays(observer, pr)
    band = "retained_sources_sha256" in am
    fac_keys = (
        ["retained_fac_coefficients", "longitude_band_coefficients"]
        if band
        else ["fine_coefficients"]
    )
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", *fac_keys])
    assert (
        km["solution_sha256"] == am["solution_sha256"]
        and km["sources_sha256"] == am["sources_sha256"]
    )
    if band:
        assert km["retained_sources_sha256"] == am["retained_sources_sha256"]
    amplitudes = np.concatenate([k[key] for key in fac_keys], axis=1)
    folder = step.parent
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == am["geometry_sha256"]
    np.testing.assert_array_equal(a["drives"], k["drives"])
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ k["drives"], mode="r")
    n = len(a["cases"])
    old = a["old_source_V"].reshape(2 * n, -1)
    fine = a["fine_source_V"].reshape(2 * n, -1)
    volts = np.stack(
        [
            (_signed_work(old, x) + fine @ y).reshape(n, 2, -1)
            for x, y in zip(k["old_physical_currents"], amplitudes, strict=True)
        ]
    )
    added = {}
    if band:
        nold = k["retained_fac_coefficients"].shape[1]
        added["band_components_V"] = (
            a["fine_source_V"][..., nold:] @ k["longitude_band_coefficients"][:, None, ...]
        )
        added["retained_components_V"] = volts - added["band_components_V"]
        added["retained_replay_error_V"] = (
            a["retained_replay_error_V"] @ k["retained_fac_coefficients"][:, None, ...]
        )
    total = volts.sum(2)
    write_packet(
        output,
        dict(
            cases=a["cases"],
            drives=k["drives"],
            components_V=volts,
            **added,
            total_V=total,
            fixed_drive=a["fixed_drive"],
            fixed_drive_V=total @ a["fixed_drive"],
            frozen_check_drive=a["frozen_check_drive"],
            frozen_check_drive_V=total @ a["frozen_check_drive"],
            normalized_drive_span_max_V=np.linalg.norm(unit_drive_operator(total, R.T), axis=-1),
        ),
        dict(
            scope=observe_shared_rates.__doc__,
            geometry_sha256=am["geometry_sha256"],
            step_sha256=km["sha256"],
            observer_sha256=am["sha256"],
            trial_order=km["trial_order"],
            components=am["components"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["band-observer"]:
        parser = argparse.ArgumentParser(description=band_observer.__doc__)
        for name in ("output", "retained", "sources", "observer"):
            parser.add_argument(name, type=Path)
        parser.add_argument("parts", nargs="+", type=Path)
        band_observer(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["extend-pair-observer"]:
        parser = argparse.ArgumentParser(description=extend_pair_observer.__doc__)
        for name in ("output", "retained", "sources", "observer", "pair_rows"):
            parser.add_argument(name, type=Path)
        extend_pair_observer(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["pair-observer"]:
        parser = argparse.ArgumentParser(description=pair_observer.__doc__)
        for name in ("output", "sources", "observer"):
            parser.add_argument(name, type=Path)
        parser.add_argument("parts", nargs="+", type=Path)
        parser.add_argument(
            "--case",
            dest="cases",
            action="append",
            type=int,
            nargs=3,
            metavar=("PATH", "POLOIDAL_DEGREE", "TOROIDAL_DEGREE"),
        )
        pair_observer(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["pair-rows"]:
        parser = argparse.ArgumentParser(description=measure_pair_rows.__doc__)
        for name in ("output", "solution", "reference"):
            parser.add_argument(name, type=Path)
        parser.add_argument("component", choices=["poloidal", "toroidal"])
        parser.add_argument("degree", type=int)
        parser.add_argument("--paths", type=int, nargs="+", required=True)
        parser.add_argument("--interval", type=int, nargs=2)
        parser.add_argument("--source-rule", type=int, nargs=2, default=[16, 512])
        parser.add_argument(
            "--longitude-order", type=int, help="Keep the full periodic FAC row at this order."
        )
        measure_pair_rows(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] in (["physical-circuits"], ["shared-rates"]):
        physical = sys.argv[1] == "physical-circuits"
        parser = argparse.ArgumentParser(
            description=physical_circuits.__doc__ if physical else observe_shared_rates.__doc__
        )
        for name in (
            ("output", "solution", "sources", "anchor", "high", "diagnostic")
            if physical
            else ("output", "step", "observer")
        ):
            parser.add_argument(name, type=Path)
        if physical:
            parser.add_argument("parts", nargs="+", type=Path)
        (physical_circuits if physical else observe_shared_rates)(
            **vars(parser.parse_args(sys.argv[2:]))
        )
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution"):
        parser.add_argument(name, type=Path)
    if sys.argv[1:2] == ["response"]:
        for name in ("step", "anchor", "high", "earlier"):
            parser.add_argument(name, type=Path)
        parser.add_argument("new_fields", nargs="+", type=Path)
        readjusted_circuits(**vars(parser.parse_args(sys.argv[2:])))
    elif sys.argv[1:2] == ["compare"]:
        for name in ("step", "old_observation", "old_drive", "poloidal"):
            parser.add_argument(name, type=Path)
        parser.add_argument("toroidal", nargs="+", type=Path)
        compare(**vars(parser.parse_args(sys.argv[2:])))
    else:
        for name in ("directions", "reference"):
            parser.add_argument(name, type=Path)
        parser.add_argument("component", choices=("poloidal", "toroidal"))
        parser.add_argument("--interval", type=int, nargs=2)
        parser.add_argument("--source-rule", type=int, nargs=2, default=[16, 512])
        parser.add_argument("--path", type=int, default=3)
        parser.add_argument("--max-degree", type=int)
        observe(**vars(parser.parse_args()))
