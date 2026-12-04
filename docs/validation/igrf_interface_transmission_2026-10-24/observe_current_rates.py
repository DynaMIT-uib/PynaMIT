"""Independent Faraday and Ampère checks on two sets of current rates.

Contract previously measured physical field rows, not rows of the
evolution operator. Hold each of the three imposed drives fixed.
Keep signed voltages and enclosed volume and sheet currents separate;
a change in a maximum can otherwise just be a change of drive.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_switch_work import unit_drive_operator
from extend_longitude_potentials import write_packet
from scripts.tools.observe_coupled_fields import read_arrays


def observe(output, solution, candidate, circuits, enclosures):
    """Measure both rates with identical geographic and contour rows."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "profile", "signed_order"])
    c, cm = read_arrays(candidate, pr, keys=["drives", "physical_candidate"])
    assert cm["solution_sha256"] == sm["sha256"] and cm["geometry_sha256"] == sm["geometry_sha256"]
    base = s["rate"][-1] @ c["drives"]
    rates = np.stack((base, c["physical_candidate"]))

    faraday, replay_error, paths, support, cutoffs = [], [], [], [], None
    for filename in circuits:
        p, pm = read_arrays(
            filename, pr, keys=["paths", "cutoffs", "geographic_work", "geographic_components_V"]
        )
        assert (
            pm["solution_sha256"] == sm["sha256"]
            and pm["geometry_sha256"] == cm["geometry_sha256"]
        )
        if cutoffs is not None:
            np.testing.assert_array_equal(p["cutoffs"], cutoffs)
        cutoffs = p["cutoffs"]
        # [P/T, geographic cutoff, circuit, physical current]. These
        # raw rows contain no choice of drive or solved rate.
        volts = sm["voltage_unit"] * np.einsum(
            "hbpi,tij->thbpj", p["geographic_work"], rates, optimize=True
        )
        replay = p["geographic_components_V"][:, -1] @ c["drives"]
        # Reversing the contraction order changes roundoff when large
        # physical currents cancel. Record it in volts on each circuit.
        replay_error.append(volts[0] - replay)
        faraday.append(volts)
        paths.extend(p["paths"])
        support.extend([pm["support_order"]] * len(p["paths"]))

    circulation, rules, models, source, contours = [], [], [], None, None
    for filename in enclosures:
        p, pm = read_arrays(filename, pr)
        assert (
            pm["geometry_sha256"] == cm["geometry_sha256"]
            and pm["baseline_sha256"] == sm["baseline_sha256"]
        )
        for key in ("profile", "signed_order"):
            np.testing.assert_array_equal(p[key], s[key])
        currents = np.stack([p[key] @ rates for key in ("volume_current", "sheet_current")])
        if source is not None:
            # Field refinement must not change the contours or sources.
            np.testing.assert_array_equal(contours, pm["paths"])
            np.testing.assert_allclose(currents, source, rtol=0, atol=0)
        source, contours = currents, pm["paths"]
        circulation.append(np.einsum("rpc,tcd->rtpd", p["circulation"], rates, optimize=True))
        rules.extend(pm["rules"])
        # The original single-space contour packets contain full
        # fields. Mixed compact-field enrichments label each rule.
        models.extend(pm.get("field_models", ["full trial"] * len(pm["rules"])))

    write_packet(
        output,
        dict(
            drives=c["drives"],
            paths=paths,
            support_order=support,
            cutoffs=cutoffs,
            geographic_components_V=np.concatenate(faraday, axis=3),
            baseline_replay_difference_V=np.concatenate(replay_error, axis=2),
            rules=rules,
            volume_current=source[0],
            sheet_current=source[1],
            circulation=np.concatenate(circulation),
        ),
        dict(
            scope=__doc__,
            rate_axis=["baseline", "candidate"],
            components=["poloidal", "toroidal"],
            enclosure_fields=models,
            contours=contours,
            geometry_sha256=cm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=cm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def extend_toroidal(output, solution, candidate, anchor, parts):
    """Extend the same circuit, holding its poloidal field fixed.

    The first band independently repeats the last band in the anchor.
    Save the physical rows, not just their values on particular rates.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "profile", "signed_order"])
    c, cm = read_arrays(candidate, pr, keys=["drives", "physical_candidate"])
    a, am = read_arrays(anchor, pr, keys=["paths", "cutoffs", "geographic_work"])
    gram, gm = read_arrays(
        solution.parent / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["sha256"] == cm["solution_sha256"] == am["solution_sha256"]
    assert (
        sm["geometry_sha256"]
        == am["geometry_sha256"]
        == cm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    common, rows, shells = None, None, []
    for part in parts:
        k, m = read_arrays(part, pr)
        assert (
            m["solution_sha256"] == sm["sha256"] and m["geometry_sha256"] == sm["geometry_sha256"]
        )
        assert m["radial_order"] == am["support_order"]
        for key in ("old_indices", "profile", "signed_order"):
            np.testing.assert_array_equal(k[key], s[key])
        if common is None:
            common = {key: k[key] for key in ("paths", "cutoffs", "radii", "weights")}
            rules, ends = m["source_rules"], m["endpoints"]
            rows = np.zeros_like(k["work_per_current"])
        for key in common:
            np.testing.assert_array_equal(k[key], common[key])
        assert (m["source_rules"], m["endpoints"]) == (rules, ends)
        shells.extend(k["shells"])
        rows += k["work_per_current"]
    np.testing.assert_array_equal(sorted(shells), np.arange(len(common["radii"])))
    np.testing.assert_array_equal(common["cutoffs"][:2], a["cutoffs"][-2:])
    trace, tm = read_arrays(
        solution.parent / "bisected-apex-poloidal-traces-20261126.npz",
        pr,
        keys=["paths", "endpoints"],
    )
    assert tm["geometry_sha256"] == cm["geometry_sha256"]
    np.testing.assert_array_equal(
        ends, trace["endpoints"][[trace["paths"].tolist().index(path) for path in common["paths"]]]
    )
    ids = [a["paths"].tolist().index(path) for path in common["paths"]]
    low = np.take(a["geographic_work"], ids, axis=2)
    # Rows already include the radial quadrature. Do not add the
    # overlap twice or truncate the poloidal field with the toroidal.
    delta = rows[0] - (low[1, -1] - low[1, -2])
    extra = np.concatenate((np.zeros_like(rows[:1]), rows[1:])).cumsum(0)
    unit = sm["voltage_unit"]
    total = unit * (low[:, -1].sum(0) + extra)
    full = total @ s["rate"][-1]
    factor = np.linalg.cholesky(gram["physical_drive_gram"])
    rates = np.stack((s["rate"][-1] @ c["drives"], c["physical_candidate"]))
    fixed = np.einsum("bpi,tij->tbpj", total, rates, optimize=True)
    # The prescribed unit drives are not mutually orthogonal. A
    # maximum on their span is not the largest of the three readings.
    Q, R = np.linalg.qr(factor.T @ c["drives"])
    on_span = unit_drive_operator(fixed, R.T)
    white = unit_drive_operator(full, factor)
    write_packet(
        output,
        dict(
            paths=common["paths"],
            toroidal_cutoffs=common["cutoffs"][1:],
            toroidal_band_work=rows,
            poloidal_cutoff=a["cutoffs"][-1],
            baseline_all_drives_V=full,
            baseline_operator_norm_V=np.linalg.norm(white, axis=-1),
            fixed_drive_V=fixed,
            span_operator_norm_V=np.linalg.norm(on_span, axis=-1),
            baseline_span_replay_V=np.linalg.norm(white @ Q, axis=-1),
            overlap_V=unit * (delta @ rates),
            drives=c["drives"],
        ),
        dict(
            scope=extend_toroidal.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=cm["sha256"],
            source_rules=rules,
            provenance=pr,
        ),
        source=__file__,
    )


def field_budget(output, solution, candidate, factor, radial, anchor=None, extended=None):
    """Separate the solved voltage from both field changes.

    All terms act on the same rates and footprint. Evaluate them on the
    same maximizing drive before adding: separate norms do not add.
    """
    from closed_footprint_voltage import poloidal_perimeters
    from grazing_closed_flux import panel_poloidal_weights
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from periodic_radial_reconstruction import matched_poloidal_sources
    from poloidal_current_spectrum import current_spectrum

    pr = {}
    folder = solution.parent
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    c, cm = read_arrays(
        candidate,
        pr,
        keys=[
            "degree",
            "order",
            "offsets",
            "source_radii",
            "radial_edges",
            "drives",
            "physical_candidate",
            "equation_candidate",
        ],
    )
    f, fm = read_arrays(factor, pr, keys=["toroidal_perimeter", "paths"])
    r, rm = read_arrays(radial, pr, keys=["work_per_interval", "radial_edges", "paths"])
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, cm, fm, rm, pm, tm))
    assert cm["solution_sha256"] == sm["sha256"]
    assert (
        pm["sha256"] == sm["baseline_sha256"]
        and rm["solution_sha256"] in sm["provenance"].values()
    )
    assert cm["factor_sha256"] == fm["sha256"]
    np.testing.assert_array_equal(c["radial_edges"], r["radial_edges"])
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    paths, rates, unit = r["paths"], c["physical_candidate"], sm["voltage_unit"]
    if extended is not None:
        h, hm = read_arrays(
            extended,
            pr,
            keys=[
                "paths",
                "poloidal_cutoff",
                "toroidal_cutoffs",
                "fixed_drive_V",
                "drives",
                "span_operator_norm_V",
            ],
        )
        a, am = read_arrays(anchor, pr, keys=["paths", "cutoffs", "geographic_work"])
        g, gm = read_arrays(
            folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
            pr,
            keys=["physical_drive_gram"],
        )
        assert all(m["geometry_sha256"] == gh for m in (am, hm, gm))
        assert am["solution_sha256"] == hm["solution_sha256"] == sm["sha256"]
        assert hm["candidate_sha256"] == cm["sha256"] and am["sha256"] in hm["provenance"].values()
        np.testing.assert_array_equal(c["drives"], h["drives"])
        assert h["poloidal_cutoff"] == a["cutoffs"][-1]
        paths = h["paths"]
    ids = [r["paths"].tolist().index(k) for k in paths]
    green = r["work_per_interval"][:, rm["work_methods"].index("analytic Dirichlet Green")][:, ids]
    orders = np.diff(c["offsets"])
    np.testing.assert_array_equal(orders[1:], np.full(len(orders) - 1, rm["source_order"]))
    sh = SHBasis(rm["degree"], rm["degree"], legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, c["degree"])
    np.testing.assert_array_equal(sh.m, c["order"])
    ends = trace["endpoints"][[trace["paths"].tolist().index(k) for k in paths]]
    rr, moments = poloidal_perimeters(geo, sh, ends.reshape(-1, 4), *rm["perimeter_rule"])
    # Only the lowest interval uses a different source rule from the
    # stored Green rows. Reintegrate the actual combined currents there.
    nodes, weights = panel_poloidal_weights(
        c["degree"], rr, moments, c["radial_edges"], int(orders[0]), intervals=[0]
    )
    np.testing.assert_allclose(nodes, c["source_radii"][: orders[0]], rtol=0, atol=3e-16)
    source = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, rates)
    lower = sum(
        (w[:, ::2] - w[:, 1::2]).T @ source(sh, rad) for rad, w in zip(nodes, weights, strict=True)
    )
    P = unit * (green[1:].sum(0) @ rates + lower)
    t_row = f["toroidal_perimeter"][[f["paths"].tolist().index(k) for k in paths]]
    T = unit * t_row @ c["equation_candidate"]
    if extended is None:
        write_packet(
            output,
            dict(
                paths=paths,
                native_poloidal_V=P,
                native_toroidal_V=T,
                lower_source_change_V=unit * (lower - green[0] @ rates),
                drives=c["drives"],
            ),
            dict(
                scope="Curved perimeters on the unchanged solved magnetic field.",
                geometry_sha256=gh,
                candidate_sha256=cm["sha256"],
                solution_sha256=sm["sha256"],
                provenance=pr,
            ),
            source=__file__,
        )
        return
    # Pull the same footprint back onto all current equations. Apply
    # signed differences before summing radii, especially in the lower
    # layer. This is the adjoint test, not a new source in the solve.
    coord, gm_coord = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["old_indices", "replaced", "change"]
    )
    assert gm_coord["sha256"] == fm["coordinates_sha256"]
    np.testing.assert_array_equal(coord["old_indices"], s["old_indices"])
    at, change = coord["replaced"], coord["change"]
    p_row = green[1:].sum(0)
    differences = (green[1:, :, : len(change)] @ change).sum(0)
    physical_tests = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)
    for rad, w in zip(nodes, weights, strict=True):
        row = physical_tests(sh, rad, w[:, ::2] - w[:, 1::2])
        p_row += row
        differences += row[:, : len(change)] @ change
    p_row[:, at] = differences
    independent_P = (
        unit * a["geographic_work"][0, -1][[a["paths"].tolist().index(k) for k in paths]] @ rates
    )
    total = h["fixed_drive_V"][1]
    terms = np.stack(
        (
            np.broadcast_to(P + T, total.shape),
            np.broadcast_to(independent_P - P, total.shape),
            total - independent_P - T,
        ),
        axis=2,
    )

    # The prescribed drives are correlated in the surface-RMS norm.
    R = np.linalg.qr(np.linalg.cholesky(g["physical_drive_gram"]).T @ c["drives"], mode="r")
    white = unit_drive_operator(total, R.T)
    peak = np.linalg.norm(white, axis=-1)
    np.testing.assert_allclose(peak, h["span_operator_norm_V"][1], rtol=2e-13, atol=1e-15)
    # The zero functional needs no distinguished maximizing drive.
    unit_white = np.divide(
        white, peak[..., None], out=np.zeros_like(white), where=peak[..., None] != 0
    )
    coeff = np.linalg.solve(R, unit_white[..., None])[..., 0]
    write_packet(
        output,
        dict(
            paths=paths,
            toroidal_cutoffs=h["toroidal_cutoffs"],
            native_poloidal_V=P,
            native_toroidal_V=T,
            solved_field_row=p_row + t_row,
            poloidal_equation_replay_V=unit * (p_row @ c["equation_candidate"]) - P,
            lower_source_change_V=unit * (lower - green[0] @ rates),
            independent_poloidal_V=independent_P,
            fixed_terms_V=terms,
            maximizing_coefficients=coeff,
            maximizing_terms_V=np.einsum("lpki,lpi->lpk", terms, coeff),
            span_voltage_V=peak,
            drives=c["drives"],
        ),
        dict(
            scope=field_budget.__doc__,
            terms=["solved P+T", "observed minus solved P", "observed minus solved T"],
            native_poloidal_degree=rm["degree"],
            observed_poloidal_degree=int(h["poloidal_cutoff"]),
            source_orders=orders.tolist(),
            observer_support_order=am["support_order"],
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=cm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_footprint_bands(geo, sh, radius, field, bundle, moments, cutoffs, q, nv):
    """Test one radial source node on the exact apex lobe.

    The full and band-limited longitude tests follow the same traced
    legs. Measure the full lobe directly in its compact support, not
    by summing a Fourier series. Return two longitude sampling rules.
    """
    from closed_exchange_currents import closed_test_density
    from scipy.special import roots_legendre
    from scripts.tools.closed_ribbon_bundle import OUTER, _density

    lo, hi = max(radius, bundle.apex - bundle.du), bundle.apex + bundle.du
    columns = field.shape[1:]
    if radius >= hi:
        return np.zeros(columns), np.zeros((2, len(cutoffs), *columns))
    beta0, beta1 = np.arcsin(np.sqrt((np.array([lo, hi]) - radius) / (OUTER - radius)))
    z, w = roots_legendre(q)
    beta = (beta1 + beta0 + (beta1 - beta0) * z) / 2
    u = radius + (OUTER - radius) * np.sin(beta) ** 2
    weights = w * ((beta1 - beta0) / 2) * _density((u - bundle.apex) / bundle.du) / bundle.du
    _, (v, dv, _) = bundle.longitude_rule(q)
    v_grid = 2 * np.pi * np.arange(nv) / nv
    vs = np.r_[v, v_grid]
    values = closed_test_density(
        geo,
        sh,
        radius,
        np.repeat(beta, len(vs)),
        np.tile(vs, q),
        None,
        field.reshape(len(field), -1),
    )
    angular = np.einsum("i,ivf->vf", weights, values.reshape(q, len(vs), -1))
    direct = dv @ angular[: len(v)]
    bands = []
    for stride in (2, 1):
        wave = np.fft.rfft(angular[len(v) :: stride], axis=0)[1 : cutoffs[-1] + 1] / (nv // stride)
        terms = 2 * (wave.real * moments[:, 0, None] - wave.imag * moments[:, 1, None])
        bands.append(np.cumsum(terms, axis=0)[cutoffs - 1])
    return direct.reshape(columns), np.stack(bands).reshape(2, len(cutoffs), *columns)


def footprint_band_work(geo, sh, radii, dual, bundle, moments, cutoffs, nv):
    """Pair a Green field with a footprint and its longitude bands.

    The Green dual already contains the radial quadrature. Keep separate
    values at each physical node so intervals can be summed without
    integrating those weights a second time.
    """
    orders = (8, 16)
    direct = np.zeros((len(orders), len(radii), *dual.shape[2:]))
    bands = np.zeros((len(orders), len(radii), 2, len(cutoffs), *dual.shape[2:]))
    for j, (r, field) in enumerate(zip(radii, dual, strict=True)):
        for k, q in enumerate(orders):
            direct[k, j], bands[k, j] = poloidal_footprint_bands(
                geo, sh, r, field, bundle, moments, cutoffs, q, nv
            )
    return orders, direct, bands


def summed_poloidal_bands(output, solution, field, footprint, path, intervals, *, rates=None):
    """Separate apex and longitude errors on the re-solved rates."""
    from kompe import SHBasis
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle

    pr = {}
    b, bm = read_arrays(
        field, pr, keys=["source_dual", "source_radii", "degree", "order", "offsets"]
    )
    keys = ["native_V", "projected_V"] if rates is None else []
    h, hm = read_arrays(footprint, pr, keys=["cases", "fixed_drive", "drives", *keys])
    _, sm = read_arrays(solution, pr, keys=[])
    ends, em = read_arrays(
        solution.parent / "bisected-apex-poloidal-traces-20261126.npz",
        pr,
        keys=["paths", "endpoints"],
    )
    geo, _, _, gh = physical_current_sources(solution.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (bm, hm, em, sm))
    assert bm["solution_sha256"] == sm["sha256"] and bm["step_sha256"] == hm["step_sha256"]
    assert bm["states"] == ["previous", "new"] and em["solution_sha256"] == sm["baseline_sha256"]
    i = h["cases"][:, 0].tolist().index(path)
    (a, left, hu, hv), (b_apex, right, ku, kv) = ends["endpoints"][
        ends["paths"].tolist().index(path)
    ]
    if (a, hu, hv) != (b_apex, ku, kv):
        raise ValueError("Use a longitude pair with one common apex lobe.")
    bundle = ClosedRibbonBundle(a, (left + right) / 2, right - left, hu, hv)
    cutoffs = np.array([32, 64, 80, 96, 112, 140, 160])
    nv = 768  # The half grid must also resolve the largest tested order.
    mu = cell_fourier_moments(np.array([left, right]), hv, cutoffs[-1], 0)[:, :, 0]
    moments = np.column_stack(np.split((mu[0] - mu[1])[1:], 2))
    off = b["offsets"]
    first, stop = (0, len(off) - 1) if intervals is None else intervals
    if not 0 <= first < stop < len(off):
        raise ValueError("Select a nonempty range of Green source intervals.")
    nodes = np.arange(off[first], off[stop])
    u = h["fixed_drive"]
    dual = b["source_dual"][nodes]
    if rates is None:
        assert hm["levels"][-1] == "smooth fine"
        reference = dict(
            perimeter_V=h["native_V"][i, -1, 0] @ u, projected_V=h["projected_V"][i, -1, -1, 0] @ u
        )
        fields = np.split(dual, 2, axis=-1)[1] @ u
        states = ["new"]
    else:
        # Geometry is shared. Pass both physical rates through the same
        # line integral rather than subtracting two separate samples.
        k, km = read_arrays(rates, pr, keys=["native_poloidal_V", "drives", "paths"])
        assert km["sha256"] == bm["step_sha256"]
        np.testing.assert_array_equal(k["drives"], h["drives"])
        j = k["paths"].tolist().index(path)
        reference = dict(perimeter_V=k["native_poloidal_V"][[0, -1], j] @ u)
        fields = dual.reshape(*dual.shape[:2], 2, len(u)) @ u
        states = bm["states"]
    sh = SHBasis(int(max(b["degree"])), int(max(b["degree"])), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, b["degree"])
    np.testing.assert_array_equal(sh.m, b["order"])
    orders, direct, bands = footprint_band_work(
        geo, sh, b["source_radii"][nodes], fields, bundle, moments, cutoffs, nv
    )
    write_packet(
        output,
        dict(
            node_indices=nodes,
            source_radii=b["source_radii"][nodes],
            exact_source_V=sm["voltage_unit"] * direct,
            longitude_bands_V=sm["voltage_unit"] * bands,
            support_orders=orders,
            longitude_samples=[nv // 2, nv],
            cutoffs=cutoffs,
            fixed_drive=u,
            **reference,
        ),
        dict(
            scope=summed_poloidal_bands.__doc__,
            geometry_sha256=gh,
            step_sha256=bm["step_sha256"],
            field_sha256=bm["sha256"],
            path=path,
            states=states,
            nodes=len(b["source_radii"]),
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_source_bands(
    output, solution, candidate, previous, directions, footprint, intervals, *, apex_profiles=False
):
    """Separate apex and longitude errors in a fixed poloidal field."""
    from green_switch_iteration import corrected_source_dual
    from kompe import SHBasis
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle

    pr = {}
    folder = solution.parent
    _, sm = read_arrays(solution, pr, keys=[])
    c, cm = read_arrays(
        candidate,
        pr,
        keys=[
            "source_dual",
            "source_radii",
            "offsets",
            "degree",
            "order",
            "coefficient_step",
            "drives",
            "equation_candidate",
        ],
    )
    a, am = read_arrays(
        previous, pr, keys=["source_dual", "source_radii", "equation_basis", "drives"]
    )
    v, vm = read_arrays(directions, pr, keys=["coefficient_step", "equation_direction", "drives"])
    h, hm = read_arrays(
        footprint,
        pr,
        keys=[
            "paths",
            "maximizing_coefficients",
            "toroidal_cutoffs",
            "native_poloidal_V",
            "drives",
        ],
    )
    t, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, _, _, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, cm, am, vm, hm, tm))
    assert cm["solution_sha256"] == sm["sha256"] and hm["candidate_sha256"] == cm["sha256"]
    assert cm["direction_sha256"] == vm["sha256"] and vm["candidate_sha256"] == am["sha256"]
    np.testing.assert_array_equal(c["source_radii"], a["source_radii"])
    for saved in (a, v, h):
        np.testing.assert_array_equal(c["drives"], saved["drives"])
    if len(h["paths"]) != 1:
        raise ValueError("Select a single held-out circuit and its maximizing drive.")
    path = h["paths"].item()
    coeff = h["maximizing_coefficients"][-1, 0]
    dual = corrected_source_dual(a, v, c, coeff)
    (u, left, hu, hv), (right_u, right, ru, rv) = t["endpoints"][t["paths"].tolist().index(path)]
    assert (u, hu, hv) == (right_u, ru, rv)
    bundle = ClosedRibbonBundle(u, (left + right) / 2, right - left, hu, hv)
    cutoffs = np.array([16, 32, 48, 64, 72, 80, 96, 112, 140, 160])
    nv = 768
    mu = cell_fourier_moments(np.array([left, right]), hv, cutoffs[-1], degree=0)[:, :, 0]
    moments = np.column_stack(np.split((mu[0] - mu[1])[1:], 2))
    sh = SHBasis(int(max(c["degree"])), int(max(c["degree"])), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, c["degree"])
    np.testing.assert_array_equal(sh.m, c["order"])
    starts = c["offsets"]
    first, stop = (0, len(starts) - 1) if intervals is None else intervals
    if not 0 <= first < stop < len(starts):
        raise ValueError("Select a nonempty range of source intervals.")
    nodes = np.arange(starts[first], starts[stop])
    if apex_profiles:
        from closed_exchange_currents import closed_test_density
        from closed_fac_coverage import longitude_pair_projection
        from experiments.igrf.closed_tube_currents import (
            apex_cell_edges,
            longitude_transport,
            spline_meridional_transport,
        )
        from regular_cap_weak_faraday import closed_meridian_rule
        from scripts.tools.closed_ribbon_bundle import OUTER, _density

        # Apply each smooth source as an actual tube current. Do not
        # use the integrated current equation in this comparison.
        edges = [apex_cell_edges(sm["coarse_edges"], subdivisions=k) for k in (1, 2, 4)]
        profiles = [
            longitude_pair_projection(
                t["endpoints"][t["paths"].tolist().index(path)], edge, 80, 16
            )[0]
            for edge in edges
        ]
        knots = np.unique(np.r_[edges[-1], u - hu, u + hu])
        nv_apex = 384
        mv = (2 * np.pi * np.arange(nv_apex) / nv_apex)[:, None] * np.arange(1, 81)
        angles = mv[:, 0]
        angular = (np.cos(mv) @ moments[:80, 0] + np.sin(mv) @ moments[:80, 1]) / np.pi
        qs = (4, 8)
        by_node = np.zeros((len(nodes), len(qs), 2, len(edges) + 1))
        for j, i in enumerate(nodes):
            rad = c["source_radii"][i]
            for k, q in enumerate(qs):
                beta, bw = closed_meridian_rule(rad, q, apex_edges=knots)
                apex = rad + (OUTER - rad) * np.sin(beta) ** 2
                w = longitude_transport(apex, 0, 1)[1][:, 0]
                density = np.column_stack(
                    [
                        w + spline_meridional_transport(apex, 0, edge, 0)[1] @ a
                        for edge, a in zip(edges, profiles, strict=True)
                    ]
                    + [_density((apex - u) / hu) / hu]
                )
                for start in range(0, len(beta), 32):
                    block = slice(start, start + 32)
                    b = beta[block]
                    test = closed_test_density(
                        geo,
                        sh,
                        rad,
                        np.repeat(b, nv_apex),
                        np.tile(angles, len(b)),
                        None,
                        dual[i, :, None],
                    ).reshape(len(b), nv_apex)
                    factor = (bw[block, None] * density[block]).T
                    for rule, stride in enumerate((2, 1)):
                        by_node[j, k, rule] += (2 * np.pi * stride / nv_apex) * (
                            factor @ (test[:, ::stride] @ angular[::stride])
                        )
            if i + 1 in starts:
                print(
                    "Independent apex-profile interval",
                    starts.tolist().index(i + 1),
                    "/",
                    len(starts) - 1,
                    flush=True,
                )
        write_packet(
            output,
            dict(
                node_indices=nodes,
                source_radii=c["source_radii"][nodes],
                support_orders=qs,
                longitude_samples=[nv_apex // 2, nv_apex],
                apex_cells=[len(edge) - 1 for edge in edges],
                smooth_and_physical_V=sm["voltage_unit"] * by_node,
                drive_coefficients=coeff,
            ),
            dict(
                scope="Independent poloidal work of smooth and physical apex lobes at fixed longitude order 80.",
                geometry_sha256=gh,
                candidate_sha256=cm["sha256"],
                path=path,
                provenance=pr,
            ),
            source=__file__,
        )
        return
    support_orders, direct, bands = footprint_band_work(
        geo, sh, c["source_radii"][nodes], dual[nodes], bundle, moments, cutoffs, nv
    )
    write_packet(
        output,
        dict(
            node_indices=nodes,
            source_radii=c["source_radii"][nodes],
            support_orders=support_orders,
            longitude_samples=[nv // 2, nv],
            cutoffs=cutoffs,
            exact_source_V=sm["voltage_unit"] * direct,
            longitude_bands_V=sm["voltage_unit"] * bands,
            perimeter_V=h["native_poloidal_V"][0] @ coeff,
            drive_coefficients=coeff,
        ),
        dict(
            scope=poloidal_source_bands.__doc__,
            geometry_sha256=gh,
            candidate_sha256=cm["sha256"],
            path=path,
            toroidal_observer_degree_for_drive=int(h["toroidal_cutoffs"][-1]),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution", "candidate"):
        p.add_argument(name, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--circuits", type=Path, nargs="+")
    group.add_argument(
        "--summed-poloidal-bands",
        type=Path,
        metavar="FOOTPRINT",
        help=summed_poloidal_bands.__doc__,
    )
    p.add_argument(
        "--path", type=int, default=3, help="Physical circuit index for the summed-field check."
    )
    p.add_argument(
        "--both-rates",
        type=Path,
        metavar="STEP",
        help="Measure the previous and new switch rates on the same exact apex lobe.",
    )
    group.add_argument("--anchor", type=Path)
    group.add_argument(
        "--poloidal-source-bands",
        type=Path,
        nargs=3,
        metavar=("FIRST_RATES", "SECOND_DIRECTIONS", "FOOTPRINT"),
    )
    p.add_argument("--intervals", type=int, nargs=2)
    p.add_argument(
        "--apex-profiles",
        action="store_true",
        help="Also compare nested apex profiles at fixed longitude order.",
    )
    group.add_argument(
        "--field-budget", type=Path, nargs=4, metavar=("FACTOR", "RADIAL", "ANCHOR", "EXTENDED")
    )
    group.add_argument("--native-perimeters", type=Path, nargs=2, metavar=("FACTOR", "RADIAL"))
    p.add_argument("--enclosures", type=Path, nargs="+")
    p.add_argument("--bands", type=Path, nargs="+")
    a = p.parse_args()
    if a.summed_poloidal_bands:
        summed_poloidal_bands(
            a.output,
            a.solution,
            a.candidate,
            a.summed_poloidal_bands,
            a.path,
            a.intervals,
            rates=a.both_rates,
        )
    elif a.poloidal_source_bands:
        poloidal_source_bands(
            a.output,
            a.solution,
            a.candidate,
            *a.poloidal_source_bands,
            a.intervals,
            apex_profiles=a.apex_profiles,
        )
    elif a.circuits and a.enclosures and not a.bands:
        observe(a.output, a.solution, a.candidate, a.circuits, a.enclosures)
    elif a.anchor and a.bands and not a.enclosures:
        extend_toroidal(a.output, a.solution, a.candidate, a.anchor, a.bands)
    elif (a.field_budget or a.native_perimeters) and not (a.enclosures or a.bands):
        field_budget(a.output, a.solution, a.candidate, *(a.field_budget or a.native_perimeters))
    else:
        p.error(
            "Supply circuits and enclosures, an anchor and bands, or the four field-budget packets."
        )
