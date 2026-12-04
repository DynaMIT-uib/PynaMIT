"""Measure the magnetic coverage of the complete closed-FAC basis.

The driven magnetic solve uses only a subspace of the available
current coordinates. Project the bounded footprint *current density*
on the full knots and Fourier phases instead. Compare the magnetic
fields it generates with the fields of the physical FAC legs. No
voltage is fitted, and these tests never enter the switch equations.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from scripts.tools.observe_coupled_fields import read_arrays


def closed_test_balance(
    projected, provenance, footprint_hash, applied, replaced, work, coefficients, measured
):
    """Compare two smooth FAC tests per site to actual circuit flux.

    A test is projected in source density, never in voltage. Its
    upper-boundary work is zero because both legs end at the lower
    sphere. Preserve the signed poloidal and toroidal contributions
    on exactly the same solved rates as the physical measurements.
    """
    from green_switch_iteration import _signed_work

    p, pm = read_arrays(projected, provenance, keys=["original_currents", "levels"])
    if pm["footprints_sha256"] != footprint_hash:
        raise ValueError("Current and voltage tests must use the same ordered footprints.")
    Y = p["original_currents"].transpose(0, 2, 1)
    _, sites, currents = Y.shape
    # These densities are in physical source coordinates. Only their
    # unchanged rows can be paired directly with the natural work.
    if np.any(Y[..., replaced] != 0):
        raise ValueError(
            "Express a current using replaced rows in the signed equation coordinates."
        )
    np.testing.assert_array_equal(Y @ applied[:currents], 0)
    physical = np.stack([v[:sites] for v in measured], axis=-1)
    voltage = pm["voltage_unit"] * np.stack(
        [np.stack([_signed_work(y, w[:currents]) @ coefficients for y in Y]) for w in work],
        axis=-1,
    )
    return dict(
        closed_test_levels=p["levels"],
        projected_closed_test_V=voltage,
        matched_physical_V=physical,
        physical_minus_projected_V=physical - voltage,
    )


def prepare(output, footprints, solution, previous_tests):
    """Embed both source resolutions in the native FAC coordinates."""
    from apex_current_split import periodic_source_rates
    from closed_fac_coverage import axis_pair_projection
    from experiments.igrf.closed_tube_currents import apex_prolongation

    pr = {}
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "centres"])
    s, sm = read_arrays(solution, pr, keys=["old_indices", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    t, tm = read_arrays(previous_tests, pr, keys=["periodic_tests"])
    assert fm["sha256"] == tm["footprints_sha256"] and fm["solution_sha256"] == sm["sha256"]
    assert pm["sha256"] == sm["baseline_sha256"] and tm["solution_sha256"] == sm["sha256"]
    ends = f["endpoints"][1:]  # The first row is a repeat control.
    coarse, fine = np.array(pm["coarse_edges"]), np.array(sm["apex_edges"])
    lo, hi = pm["order"], int(max(abs(s["signed_order"])))
    nphase = 2 * hi + 1
    meridian, longitude, rates = [], [], []
    for edges, order in ((coarse, lo), (fine, hi)):
        lift = apex_prolongation(edges, fine)
        A = np.zeros((len(lift), nphase, len(ends)))
        w = np.zeros((nphase, len(ends)))
        for i, pair in enumerate(ends):
            rad, phase, area, _, _ = axis_pair_projection(pair, edges, order, tm["quadrature"])
            A[:, : len(phase), i] = np.outer(lift @ rad, phase)
            w[: len(phase), i] = area * phase
        meridian.append(A)
        longitude.append(w[1:])
        rates.append(periodic_source_rates(coarse, lo, s["old_indices"], sm["old_count"], A, w))
    # The finest candidate already belongs to the original current
    # family. It does not require a new FAC coordinate in the model.
    np.testing.assert_allclose(rates[-1], t["periodic_tests"][:, 1:], rtol=1e-12, atol=2e-15)
    write_packet(
        output,
        dict(
            endpoints=ends,
            apex_edges=fine,
            meridional_facs=np.concatenate(meridian, axis=-1),
            longitude_return=np.column_stack(longitude),
            original_currents=rates,
            levels=[[len(coarse) - 1, lo], [len(fine) - 1, hi]],
        ),
        dict(
            scope=prepare.__doc__,
            footprints_sha256=fm["sha256"],
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            voltage_unit=sm["voltage_unit"],
            directions=fm["directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def refined_tests(output, projected, field, *, longitude_order, quadrature):
    """Refine the apex and Fourier representation of fixed FAC pairs."""
    from closed_fac_coverage import axis_pair_projection
    from experiments.igrf.closed_tube_currents import apex_prolongation

    pr = {}
    a, am = read_arrays(
        projected,
        pr,
        keys=["endpoints", "apex_edges", "levels", "meridional_facs", "longitude_return"],
    )
    f, fm = read_arrays(field, pr, keys=["apex_edges"])
    assert (
        am["geometry_sha256"] == fm["geometry_sha256"]
        and am["solution_sha256"] == fm["solution_sha256"]
    )
    coarse, fine, ends = a["apex_edges"], f["apex_edges"], a["endpoints"]
    old_order = a["levels"][-1, 1]
    if longitude_order <= old_order:
        raise ValueError("Choose a finer Fourier order than the native footprint projection.")
    spaces = ((coarse, old_order), (fine, old_order), (fine, longitude_order))
    A = np.zeros((len(fine) - 4, 2 * longitude_order + 1, len(spaces), len(ends)))
    w = np.zeros(A.shape[1:])
    for level, (edges, order) in enumerate(spaces):
        lift = apex_prolongation(edges, fine)
        for site, pair in enumerate(ends):
            rad, phase, area, _, _ = axis_pair_projection(pair, edges, order, quadrature)
            A[:, : len(phase), level, site] = np.outer(lift @ rad, phase)
            w[: len(phase), level, site] = area * phase
    np.testing.assert_array_equal(w[0], 0)  # Each closed pair carries zero net current.
    # Exact knot insertion embeds the old densities without refitting.
    carry = apex_prolongation(coarse, fine)
    old_A = a["meridional_facs"][:, :, -len(ends) :]
    expected = np.einsum("ij,jms->ims", carry, old_A)
    np.testing.assert_allclose(A[:, : 2 * old_order + 1, 0], expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(
        w[1 : 2 * old_order + 1, 0], a["longitude_return"][:, -len(ends) :], atol=1e-13
    )
    write_packet(
        output,
        dict(
            endpoints=ends,
            apex_edges=fine,
            meridional_facs=A,
            longitude_return=w[1:],
            levels=[[len(edges) - 1, order] for edges, order in spaces],
        ),
        dict(
            scope=refined_tests.__doc__,
            field_sha256=fm["sha256"],
            geometry_sha256=am["geometry_sha256"],
            footprints_sha256=am["footprints_sha256"],
            solution_sha256=am["solution_sha256"],
            voltage_unit=am["voltage_unit"],
            quadrature=quadrature,
            provenance=pr,
        ),
        source=__file__,
    )


def refined_poloidal_work(output, projected, field, solved, *, interval):
    """Test the solved Green field on the fixed source densities."""
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from periodic_current_observation import periodic_flux_work

    pr = {}
    a, am = read_arrays(projected, pr)
    f, fm = read_arrays(
        field, pr, keys=["offsets", "source_radii", "source_dual", "degree", "order"]
    )
    s, sm = read_arrays(solved, pr, keys=["coefficients"])
    assert fm["sha256"] == am["field_sha256"] and fm["sha256"] in sm["provenance"].values()
    geo, _, _, gh = physical_current_sources(field.parent, pr)
    assert gh == am["geometry_sha256"]
    h = SHBasis(max(f["degree"]), max(f["degree"]), legendre_method="scipy")
    np.testing.assert_array_equal(h.n, f["degree"])
    np.testing.assert_array_equal(h.m, f["order"])
    A, w = a["meridional_facs"], a["longitude_return"]
    # Rows: longitude-return phases without their mean, then all FACs.
    weights = np.concatenate((w.reshape(len(w), -1), A.reshape(-1, A.shape[-2] * A.shape[-1])))
    off = f["offsets"]
    start, stop = interval
    if not 0 <= start < stop < len(off):
        raise ValueError("Use a nonempty range of physical source panels.")
    rate = s["coefficients"][:, -1:]
    work = np.zeros((stop - start, weights.shape[-1]))
    for panel in range(start, stop):
        for i in range(off[panel], off[panel + 1]):
            field_test = f["source_dual"][i] @ rate
            rows = periodic_flux_work(
                geo,
                h,
                f["source_radii"][i],
                None,
                field_test,
                len(w) // 2,
                *fm["source_quadrature"],
                2,
                apex_edges=a["apex_edges"],
            )
            work[panel - start] += rows[0] @ weights
    write_packet(
        output,
        dict(
            indices=np.arange(start, stop),
            projected_V=am["voltage_unit"] * work.reshape(-1, *A.shape[-2:]),
        ),
        dict(
            scope=refined_poloidal_work.__doc__,
            projected_sha256=am["sha256"],
            solved_sha256=sm["sha256"],
            panel_count=len(off) - 1,
            component="poloidal",
            provenance=pr,
        ),
        source=__file__,
    )


def refined_switch_balance(
    output, projected, solved, equations, poloidal, toroidal, *, radial_support=None
):
    """Compare projected currents and traced loops at a fixed rate."""
    pr = {}
    a, am = read_arrays(projected, pr, keys=["levels"])
    s, sm = read_arrays(solved, pr, keys=["toroidal_V", "toroidal_work", "coefficients"])
    e, em = read_arrays(
        equations, pr, keys=["matched_physical_V", "projected_closed_test_V", "closed_test_levels"]
    )
    assert (
        em["solved_sha256"] == sm["sha256"]
        and sm["footprints_sha256"][0] == am["footprints_sha256"]
    )
    np.testing.assert_array_equal(e["closed_test_levels"][-1], a["levels"][0])
    angular_split = {}
    if radial_support is not None:
        field, fm = read_arrays(radial_support[0], pr, keys=["radial_edges"])
        shell, hm = read_arrays(radial_support[1], pr, keys=["radial_edges", "offsets"])
        assert fm["sha256"] == am["field_sha256"]
        np.testing.assert_array_equal(field["radial_edges"], shell["radial_edges"])
        # An order increment is a separate set of current equations
        # only if it leaves the entire shared density unchanged.
        test, _ = read_arrays(projected, pr, keys=["meridional_facs", "longitude_return"])
        (n0, m0), (n1, m1), (n2, m2) = a["levels"]
        if not (n0 < n1 == n2 and m0 == m1 < m2):
            raise ValueError("Separate height and longitude refinements in that order.")
        for density, shared in (
            (test["meridional_facs"].swapaxes(0, 1), 2 * m1 + 1),
            (test["longitude_return"][:, None], 2 * m1),
        ):
            np.testing.assert_array_equal(density[:shared, :, 1], density[:shared, :, 2])
            np.testing.assert_array_equal(density[shared:, :, :2], 0)
    panels = []
    traces = np.zeros_like(s["toroidal_V"][:, -1])
    work = np.zeros(2)
    for component, paths in (("poloidal", poloidal), ("toroidal", toroidal)):
        measured, covered = [], []
        count = None
        for path in paths:
            t, tm = read_arrays(path, pr)
            assert tm["component"] == component and tm["projected_sha256"] == am["sha256"]
            assert tm["solved_sha256"] == sm["sha256"]
            if count is None:
                count = tm["panel_count"]
            assert tm["panel_count"] == count
            covered.extend(t["indices"])
            measured.append(t["projected_V"])
            if component == "toroidal":
                if radial_support is not None:
                    assert tm["radial_sha256"] == hm["sha256"]
                traces += t["physical_V"]
                work += [float(t["work"].item()), float(t["volume_work"].item())]
        if count is None or sorted(covered) != list(range(count)):
            raise ValueError(f"Cover every {component} integration interval exactly once.")
        panels.append(np.concatenate(measured)[np.argsort(covered)])
    smooth = np.stack([rows.sum(axis=0) for rows in panels], axis=-1)
    if radial_support is not None:
        edges, offsets = field["radial_edges"], shell["offsets"]
        if len(panels[0]) != len(edges) - 1 or offsets[-1] != len(panels[1]):
            raise ValueError("Use the radial rules of the measured fields.")
        by_panel = np.stack((panels[0], np.add.reduceat(panels[1], offsets[:-1], axis=0)), axis=-1)
        angular_split = dict(
            test_source_radial_edges=edges,
            # Axes: test-source radius, base/height increment/longitude
            # increment, site, poloidal/toroidal. Each sum is signed.
            nested_test_work_V=np.concatenate(
                (by_panel[:, :1], np.diff(by_panel, axis=1)), axis=1
            ),
        )
    physical = e["matched_physical_V"][:, -1, :]
    rate = s["coefficients"][:, -1]
    write_packet(
        output,
        dict(
            levels=a["levels"],
            physical_V=physical,
            projected_V=smooth,
            physical_minus_projected_V=physical - smooth,
            old_projected_replay_V=smooth[0] - e["projected_closed_test_V"][-1, :, -1],
            toroidal_trace_replay_V=traces - s["toroidal_V"][:, -1],
            toroidal_work_replay=work - rate @ s["toroidal_work"] @ rate,
            **angular_split,
        ),
        dict(
            scope=refined_switch_balance.__doc__,
            solved_sha256=sm["sha256"],
            projected_sha256=am["sha256"],
            axes="test space (projected only), matched site, poloidal/toroidal voltage",
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal(output, projected, grid, reference, *, source_rule, workers=1):
    """Measure both poloidal fields on the same physical nodes.

    The archived physical Green dual gives all mutual work. At one
    site in both orientations also solve for the *difference* of the
    two source spectra. This independently tests small differences
    of energies without subtracting large magnetic norms.
    """
    from concurrent.futures import ThreadPoolExecutor

    from green_apex_fields import closed_apex_spectrum
    from green_switch_iteration import _green_work
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from ribbon_current_work import ribbon_current_df

    pr = {}
    a, am = read_arrays(
        projected,
        pr,
        keys=["endpoints", "apex_edges", "levels", "meridional_facs", "longitude_return"],
    )
    g, gm = read_arrays(
        grid, pr, keys=["source_radii", "offsets", "radial_edges", "degree", "order"]
    )
    b, bm = read_arrays(reference, pr, keys=["source_work", "source_dual", "volume_work"])
    geo, _, _, gh = physical_current_sources(grid.parent, pr)
    assert gh == am["geometry_sha256"] == bm["geometry_sha256"] == gm["geometry_sha256"]
    assert bm["footprints_sha256"] == am["footprints_sha256"] and bm["grid_sha256"] == gm["sha256"]
    L = int(max(g["degree"]))
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, g["degree"])
    np.testing.assert_array_equal(sh.m, g["order"])
    ends, A, w = a["endpoints"], a["meridional_facs"], a["longitude_return"]
    n = len(ends)
    site = np.tile(np.arange(n), len(a["levels"]))
    controls = np.arange(A.shape[-1] - n, A.shape[-1] - n + 2)

    def spectrum(r):
        _, smooth = closed_apex_spectrum(
            geo, sh, r, a["apex_edges"], A, *source_rule, longitude_return=w
        )
        physical = ribbon_current_df(geo, sh, ends[site[controls]], [r], bm["quadrature"])[0]
        return np.column_stack((smooth, physical - smooth[:, controls]))

    fields, cross = [], 0
    off, D = g["offsets"], b.pop("source_dual")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (lo, hi) in enumerate(zip(off[:-1], off[1:], strict=True)):
            df = np.stack(list(pool.map(spectrum, g["source_radii"][lo:hi])))
            fields.append(df)
            cross += D[lo:hi].reshape(-1, D.shape[-1]).T @ df.reshape(-1, df.shape[-1])
            print("Matched FAC source interval", i + 1, "/", len(off) - 1, flush=True)
    del D
    source, volume, _ = _green_work(g["radial_edges"], sh.n, fields, keep_dual=False)
    G, V = source.sum(0), volume.sum(0)
    q = A.shape[-1]
    physical = b["source_work"][1:, 1:]
    # reference row zero is the repeat control omitted from the test.
    W = cross[1:, :q]
    error = physical[np.ix_(site, site)] + G[:q, :q] - W[site] - W[site].T
    write_packet(
        output,
        dict(
            error_work=error,
            smooth_work=G[:q, :q],
            smooth_volume_work=V[:q, :q],
            physical_smooth_cross=W,
            physical_work=physical,
            physical_volume_work=b["volume_work"][1:, 1:],
            direct_controls=controls,
            direct_error_work=G[q:, q:],
            direct_error_volume_work=V[q:, q:],
        ),
        dict(
            scope=poloidal.__doc__,
            projection_sha256=am["sha256"],
            grid_sha256=gm["sha256"],
            source_rule=source_rule,
            physical_source_order=bm["quadrature"],
            degree=L,
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(output, projected, step, radial, *, interval):
    """Solve directly for the field of physical minus projected FACs."""
    from apex_height_work import height_shell_load, unit_apex_lobes
    from closed_footprint_work import toroidal_test_load
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from shared_switch_work import shell_work
    from shell_current import shell_current_source

    pr = {}
    a, am = read_arrays(
        projected, pr, keys=["endpoints", "apex_edges", "meridional_facs", "longitude_return"]
    )
    _, km = read_arrays(step, pr, keys=[])
    s, sm = read_arrays(radial, pr, keys=["radii", "weights"])
    geo, native, _, gh = physical_current_sources(step.parent, pr)
    assert gh == am["geometry_sha256"] == km["geometry_sha256"]
    assert sm["sha256"] == km["radial_sha256"] and km["solution_sha256"] == am["solution_sha256"]
    rule, edges = km["rule"], a["apex_edges"]
    A, w = a["meridional_facs"], a["longitude_return"]
    coeff = np.concatenate((-A.sum(axis=0, keepdims=True), A))
    coeff[0, 1:] += w
    ends = a["endpoints"].reshape(-1, 4)
    moments = np.stack(
        [
            cell_fourier_moments(np.array([v]), width, rule[1], 0)[0, :, 0]
            for _, v, _, width in ends
        ]
    )
    lo, hi = interval
    if not 0 <= lo < hi <= len(s["radii"]):
        raise ValueError("Use a nonempty physical shell range.")
    work, volume, mutual = 0, 0, 0
    for r, dr in zip(s["radii"][lo:hi], s["weights"][lo:hi], strict=True):
        form = shell_current_source(geo, native, r, rule).form
        J = toroidal_test_load(form, r, ends, moments, rule[-1])
        smooth = height_shell_load(
            form, r, edges, lambda u: unit_apex_lobes(u, edges), len(w) // 2, rule[-1], coeff
        )
        # The projected density can extend above the physical lobe.
        # Its field there belongs in the error.
        delta = np.tile(J, (1, 1, smooth.shape[-1] // J.shape[-1])) - smooth
        _, err, vol, test = shell_work(form, delta, J)
        work += dr * err
        volume += dr * vol
        mutual += dr * test
    write_packet(
        output,
        dict(
            indices=np.arange(lo, hi),
            error_work=work,
            error_volume_work=volume,
            physical_error_cross=mutual,
        ),
        dict(
            scope=toroidal.__doc__,
            projection_sha256=am["sha256"],
            radial_sha256=sm["sha256"],
            total_shells=len(s["radii"]),
            rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def switch_work(output, projected, solution, equations, periodic, coverage):
    """Separate smooth current work from the compact-circuit voltage."""
    from apex_height_work import height_profiles
    from footprint_current_work import projected_circuit_work

    pr = {}
    a, am = read_arrays(projected, pr)
    _, sm = read_arrays(solution, pr, keys=[])
    e, em = read_arrays(
        equations, pr, keys=["applied", "poloidal_rate_work", "toroidal_rate_work", "drives"]
    )
    k, km = read_arrays(
        periodic, pr, keys=["apex_edges", "drives", "poloidal_work_V", "toroidal_work_V"]
    )
    r, rm = read_arrays(
        coverage, pr, keys=["fixed_drive", "drives", "poloidal_work_V", "toroidal_work_V"]
    )
    assert sm["sha256"] == am["solution_sha256"] == km["solution_sha256"]
    assert (
        em["step_sha256"] == km["step_sha256"]
        and rm["footprints_sha256"] == am["footprints_sha256"]
    )
    # The comparison packet names the joint solve, whose first state
    # is this exact 202-current parent. Check its saved provenance.
    if km["step_sha256"] not in rm["provenance"].values():
        raise ValueError("The reference rate must be the parent of the measured switch.")
    np.testing.assert_array_equal(k["drives"], e["drives"])
    np.testing.assert_array_equal(k["drives"], r["drives"])
    edges = k["apex_edges"]
    grids = [np.array(sm["coarse_edges"]), edges, height_profiles(edges)[0]]
    np.testing.assert_array_equal(edges, a["apex_edges"])
    nd = len(r["fixed_drive"])
    W = np.stack((k["poloidal_work_V"], k["toroidal_work_V"]))[..., -nd:]
    work = projected_circuit_work(a["endpoints"], edges, grids, W, 24)
    Y = a["original_currents"]
    y = Y.transpose(0, 2, 1)
    applied = y @ e["applied"][: Y.shape[1]]
    np.testing.assert_array_equal(applied, 0)
    native = am["voltage_unit"] * np.stack(
        [y @ e[key][: Y.shape[1]] for key in ("poloidal_rate_work", "toroidal_rate_work")], axis=-1
    )
    physical = np.stack([r[key][0, 1:] for key in ("poloidal_work_V", "toroidal_work_V")], axis=-1)
    write_packet(
        output,
        dict(
            work_by_order_V=work,
            physical_V=physical,
            original_equation_V=native,
            applied_work=applied,
            apex_cells=[len(g) - 1 for g in grids],
            native_levels=a["levels"],
            fixed_drive=r["fixed_drive"],
            drives=e["drives"],
        ),
        dict(
            scope=switch_work.__doc__,
            projection_sha256=am["sha256"],
            step_sha256=km["step_sha256"],
            footprints_sha256=am["footprints_sha256"],
            axes="site and direction, apex grid, Fourier order, drive, poloidal/toroidal",
            provenance=pr,
        ),
        source=__file__,
    )


def broad_work(output, solution, equations, periodic):
    """Test the switch with broad currents of longitude order 0 or 1."""
    from apex_current_split import periodic_source_rates
    from experiments.igrf.closed_tube_currents import apex_prolongation

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    e, em = read_arrays(
        equations, pr, keys=["applied", "poloidal_rate_work", "toroidal_rate_work", "drives"]
    )
    k, km = read_arrays(
        periodic, pr, keys=["apex_edges", "drives", "poloidal_work_V", "toroidal_work_V"]
    )
    assert em["step_sha256"] == km["step_sha256"] and sm["sha256"] == km["solution_sha256"]
    assert sm["baseline_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(k["drives"], e["drives"])
    coarse = np.asarray(sm["coarse_edges"])
    W = np.stack((k["poloidal_work_V"], k["toroidal_work_V"]))[..., -e["drives"].shape[1] :]
    # Three separate, broad one-ampere tests. Choose the shapes by
    # geometry alone, with no compact footprints in their definition.
    # The two disjoint cubics have unit integral; the cosine's
    # positive and negative parts each integrate to two in longitude.
    lift = apex_prolongation(coarse, k["apex_edges"])
    nphase = 2 * int(max(abs(s["signed_order"]))) + 1
    smooth = np.zeros((lift.shape[1], nphase, 3))
    returns = np.zeros((nphase, 3))
    smooth[1, 0, 0], smooth[-2, 0, 0] = 1 / (2 * np.pi), -1 / (2 * np.pi)
    smooth[1, 1, 1], smooth[-2, 1, 1] = 0.25, -0.25
    smooth[len(smooth) // 2, 1, 2] = returns[1, 2] = 0.5
    radial = np.einsum("ij,jmf->imf", lift, smooth)
    source = periodic_source_rates(
        coarse, pm["order"], s["old_indices"], sm["old_count"], radial, returns
    )
    np.testing.assert_array_equal(source.T @ e["applied"][: len(source)], 0)
    broad_native = sm["voltage_unit"] * np.stack(
        [source.T @ e[key][: len(source)] for key in ("poloidal_rate_work", "toroidal_rate_work")],
        axis=-1,
    )
    density = np.concatenate((returns[None], radial))
    broad_measured = np.einsum("cqmd,qmt->tdc", W[:, : len(density), :nphase], density)
    write_packet(
        output,
        dict(
            coarse_edges=coarse,
            test_currents=smooth[:, :2],
            longitude_return=returns[:2],
            broad_original_equation_V=broad_native,
            broad_measured_V=broad_measured,
            drives=e["drives"],
        ),
        dict(
            scope=broad_work.__doc__,
            step_sha256=km["step_sha256"],
            axes="test, drive, poloidal/toroidal",
            broad_tests=[
                "axisymmetric height pair",
                "cosine height pair",
                "cosine longitude return",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def magnetic_coverage(output, projected, poloidal, reference, step, shells):
    """Compare test-field coverage before and after rate compression."""
    pr = {}
    a, am = read_arrays(projected, pr, keys=["levels", "endpoints"])
    p, pm = read_arrays(poloidal, pr)
    _, km = read_arrays(step, pr, keys=[])
    ref, rm = read_arrays(
        reference, pr, keys=["poloidal_test_gram", "toroidal_test_gram", "missing_test_gram"]
    )
    assert (
        pm["projection_sha256"] == am["sha256"]
        and rm["footprints_sha256"] == am["footprints_sha256"]
        and km["solution_sha256"] == am["solution_sha256"]
        and km["sha256"] in rm["provenance"].values()
    )
    np.testing.assert_allclose(
        p["physical_work"], ref["poloidal_test_gram"][1:, 1:], rtol=1e-14, atol=1e-15
    )
    seen, sources, work, volume, cross = [], set(), 0, 0, 0
    for path in shells:
        s, sm = read_arrays(path, pr)
        assert sm["projection_sha256"] == am["sha256"]
        assert km["sha256"] in sm["provenance"].values()
        assert sm["radial_sha256"] == km["radial_sha256"] and sm["rule"] == km["rule"]
        sources.add((sm["radial_sha256"], sm["total_shells"], tuple(sm["rule"])))
        seen.extend(s["indices"])
        work += s["error_work"]
        volume += s["error_volume_work"]
        cross += s["physical_error_cross"]
    if len(sources) != 1 or sorted(seen) != list(range(next(iter(sources))[1])):
        raise ValueError("Cover every physical shell once at a common field resolution.")
    G = ref["poloidal_test_gram"][1:, 1:] + ref["toroidal_test_gram"][1:, 1:]
    write_packet(
        output,
        dict(
            levels=a["levels"],
            physical_gram=G,
            missing_after_compression=ref["missing_test_gram"],
            poloidal_error_work=p["error_work"],
            toroidal_error_work=work,
            toroidal_error_volume_work=volume,
            toroidal_physical_error_cross=cross,
            direct_controls=p["direct_controls"],
            direct_poloidal_error_work=p["direct_error_work"],
            direct_poloidal_error_volume=p["direct_error_volume_work"],
        ),
        dict(
            scope=magnetic_coverage.__doc__,
            projection_sha256=am["sha256"],
            footprints_sha256=am["footprints_sha256"],
            radial_sha256=next(iter(sources))[0],
            step_sha256=km["sha256"],
            field_rule=next(iter(sources))[2],
            direction_order=am["directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def passive_sector_ball(H, T, added_P, cross_P, cross_T, parent_rates, rows, spaces):
    """Enclose circuit voltages before the new toroidal work is known.

    New currents have zero applied work. Eliminate the old equations,
    but retain all their mutual work B. The unknown toroidal Gram
    dominates its projection onto the measured old toroidal fields.
    Completing the square with this lower energy bounds every rate
    obeying the loaded magnetic equations, not just a fitted voltage.
    """
    from green_switch_iteration import magnetic_span_step
    from ribbon_current_work import projected_error_gram

    B = (cross_P + cross_T).T
    lower = added_P + projected_error_gram(T, cross_T.T) - projected_error_gram(H, B)
    n = len(H)
    baseline = rows[:, :n] @ parent_rates
    response = rows[:, n:] + rows[:, :n] @ magnetic_span_step(H, B)
    residual = B.T @ parent_rates
    centres, sites, drives = [], [], []
    for keep in spaces:
        pairs = np.column_stack((response[:, keep].T, residual[keep]))
        gram = projected_error_gram(lower[np.ix_(keep, keep)], pairs)
        m = len(rows)
        centres.append(baseline - gram[:m, m:] / 2)
        sites.append(gram[:m, :m])
        drives.append(gram[m:, m:] / 4)
    return np.stack(centres), np.stack(sites), np.stack(drives)


def sector_energy_bounds(output, step, directions, green, ring_rows, coordinates, geographic):
    """Bound ribbon work using positivity of magnetic energy."""
    from green_switch_iteration import _signed_work
    from ribbon_current_work import trial_flux_rows

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "current_coordinates",
            "old_toroidal_action",
            "span_coefficients",
            "drives",
        ],
    )
    w, wm = read_arrays(
        directions, pr, keys=["equation_direction", "signed_order", "upper_work", "drives"]
    )
    p, pm = read_arrays(green, pr, keys=["parent_work", "source_work"])
    r, rm = read_arrays(
        ring_rows,
        pr,
        keys=[
            "poloidal_V",
            "native_toroidal_V",
            "refined_toroidal_V",
            "fixed_drive",
            "physical_ring_V",
            "drives",
        ],
    )
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    g, gm = read_arrays(
        geographic, pr, keys=["old_source_V", "fine_source_V", "cases", "fixed_drive"]
    )
    assert wm["sha256"] == rm["directions_sha256"] == pm["directions_sha256"]
    assert km["sha256"] == wm["step_sha256"] == rm["step_sha256"] == pm["parent_sha256"]
    assert km["geometry_sha256"] == cm["geometry_sha256"] == gm["geometry_sha256"]
    assert gm["retained_sources_sha256"] == km["sources_sha256"]
    np.testing.assert_array_equal(w["upper_work"], 0)
    np.testing.assert_array_equal(w["drives"], k["drives"])
    np.testing.assert_array_equal(r["drives"], k["drives"])
    np.testing.assert_array_equal(g["fixed_drive"], r["fixed_drive"])
    W, C = w["equation_direction"], k["current_coordinates"]
    C = np.column_stack((C, np.pad(W, ((0, len(C) - len(W)), (0, 0)))))
    geo = trial_flux_rows(C, c, g["old_source_V"], g["fine_source_V"][..., : len(C) - len(W)]).sum(
        0
    )
    rings = r["poloidal_V"] + np.stack((r["native_toroidal_V"], r["refined_toroidal_V"]))
    R = np.vstack((*rings, geo))
    order = abs(w["signed_order"])
    cuts = np.unique(order)
    H = k["poloidal_work"] + k["toroidal_work"]
    X = k["span_coefficients"][-1]
    centre, site, drive = passive_sector_ball(
        H,
        k["toroidal_work"],
        p["source_work"].sum(0),
        p["parent_work"],
        _signed_work(W.T, k["old_toroidal_action"]),
        X,
        R,
        [np.flatnonzero(order <= limit) for limit in cuts],
    )
    u = r["fixed_drive"]
    mu = centre @ u
    power = u @ drive @ u
    # Project all ring voltages onto their enclosure centre. Cauchy's
    # inequality gives a lower bound on RMS; no circuit is fitted.
    floors = []
    nr = rings.shape[1]
    for j in (0, nr):
        select = slice(j, j + nr)
        witness = mu[:, select]
        norm = np.linalg.norm(witness, axis=1, keepdims=True)
        witness = np.divide(witness, norm, where=norm != 0, out=np.zeros_like(witness))
        width = np.sqrt(
            power * np.einsum("si,sij,sj->s", witness, site[:, select, select], witness)
        )
        floors.append(np.maximum(0, norm[:, 0] - width) / np.sqrt(nr))
    write_packet(
        output,
        dict(
            cutoffs=cuts,
            sizes=len(H) + np.cumsum([np.sum(order == m) for m in cuts]),
            centre_V=centre,
            site_gram=site,
            drive_gram=drive,
            ring_rms_floor_V=floors,
            parent_ring_V=r["physical_ring_V"][:, :, 0],
            parent_row_replay_V=rings[:, :, : len(H)] @ X - r["physical_ring_V"][:, :, 0],
            cases=g["cases"],
            fixed_drive=u,
            drives=k["drives"],
        ),
        dict(
            scope=sector_energy_bounds.__doc__,
            parent_sha256=km["sha256"],
            green_sha256=pm["sha256"],
            directions_sha256=wm["sha256"],
            ring_rules=[rm["native_rule"], rm["rule"]],
            observation_order="native rings, refined rings, geographic cases",
            provenance=pr,
        ),
        source=__file__,
    )


def sector_limits(output, step, circuits, rings, coverage, coordinates, native, refined):
    """Bound what a current release can change on held-out circuits.

    Keep the parent equations satisfied. Compare every possible set
    of added amplitudes with the actual, independently observed rates.
    Repeat on a finer toroidal observing mesh without changing a rate.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work
    from ribbon_current_work import unresolved_circuit_energy
    from ribbon_source_observer import unreachable_voltage

    pr = {}
    s, sm = read_arrays(step, pr)
    o, om = read_arrays(circuits, pr)
    r, rm = read_arrays(rings, pr)
    g, gm = read_arrays(coverage, pr, keys=["physical_gram"])
    c, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    a, am = read_arrays(native, pr, keys=["original_V", "fine_V", "drives"])
    b, bm = read_arrays(refined, pr, keys=["original_V", "fine_V", "drives"])
    assert sm["sha256"] == om["step_sha256"] == rm["step_sha256"]
    assert sm["parent_sha256"] == gm["step_sha256"] == am["step_sha256"] == bm["step_sha256"]
    assert (
        gm["footprints_sha256"]
        == am["footprints_sha256"]
        == bm["footprints_sha256"]
        == om["footprints_sha256"]
    )
    assert (
        cm["geometry_sha256"] == sm["geometry_sha256"]
        and am["sources_sha256"] == bm["sources_sha256"]
    )
    assert am["rule"] == rm["native_rule"] == gm["field_rule"] and bm["rule"] == rm["rule"]
    assert gm["radial_sha256"] == rm["radial_sha256"]
    for measured in (o, r, a, b):
        np.testing.assert_array_equal(measured["drives"], s["drives"])
    np.testing.assert_array_equal(r["fixed_drive"], o["fixed_drive"])
    H = s["poloidal_work"] + s["toroidal_work"]
    C, X, n = s["current_coordinates"], s["span_coefficients"], s["sizes"][0]
    W, G = o["circuit_work"][1:], g["physical_gram"]
    count = a["original_V"].shape[1]
    # Change only the observing field; exclude the repeated control.
    dT = _signed_work((b["original_V"] - a["original_V"])[1:], physical_directions(C[:count], c))
    dT += (b["fine_V"] - a["fine_V"])[1:] @ C[count:]
    matched = (o["poloidal_V"] + o["toroidal_V"])[:, 1:]
    base = om["voltage_unit"] * W
    order = abs(s["added_signed_order"])
    added = [n + np.flatnonzero(order <= cut) for cut in s["cutoffs"]]
    remaining, required = [], []
    for x, jj in zip(X, [np.empty(0, dtype=int), *added], strict=True):
        keep = np.r_[np.arange(n), jj]
        err, bound = unresolved_circuit_energy(H[np.ix_(keep, keep)], W[:, keep], G, x[keep])
        remaining.append(err)
        required.append(bound)

    actual, missing, replay = [], [[], []], [[], []]
    step_missing, step_replay = [[], []], [[], []]
    for i, (R, change, key) in enumerate(
        ((base, 0, "native_toroidal_V"), (base + dT, dT @ X, "refined_toroidal_V"))
    ):
        R = np.vstack((R, r["poloidal_V"] + r[key]))
        v = np.concatenate((matched + change, r["physical_ring_V"][i].swapaxes(0, 1)), axis=1)
        actual.append(v)
        previous = np.arange(n)
        for k, jj in enumerate(added, 1):
            D, outside, _ = unreachable_voltage(H[:n, :n], H[:n, jj], R[:, :n], R[:, jj], v[0])
            missing[i].append(outside)
            replay[i].append(v[k] - v[0] - D @ X[k, jj])
            # A release with more amplitudes than circuits can have a
            # trivial zero floor. What could this *one order* correct
            # while preserving all earlier, already solved equations?
            new = jj[order[jj - n] == s["cutoffs"][k - 1]]
            D, outside, _ = unreachable_voltage(
                H[np.ix_(previous, previous)],
                H[np.ix_(previous, new)],
                R[:, previous],
                R[:, new],
                v[k - 1],
            )
            step_missing[i].append(outside)
            step_replay[i].append(v[k] - v[k - 1] - D @ X[k, new])
            previous = np.r_[np.arange(n), jj]
    write_packet(
        output,
        dict(
            sizes=s["sizes"],
            drives=s["drives"],
            fixed_drive=o["fixed_drive"],
            physical_gram=G,
            missing_test_gram=remaining,
            required_rate_gram=required,
            observed_V=actual,
            unreachable_V=missing,
            change_minus_response_V=replay,
            single_order_unreachable_V=step_missing,
            single_order_replay_V=step_replay,
        ),
        dict(
            scope=sector_limits.__doc__,
            step_sha256=sm["sha256"],
            sites="matched sites in both directions, then the two original rings; no controls",
            voltage_axes="toroidal observing mesh, rate or release, circuit, drive",
            provenance=pr,
        ),
        source=__file__,
    )


def sector_work_audit(output, step, bounds, limits, circuits, source_check):
    """Check the energy bound and refined sources on the same rates."""
    from ribbon_current_work import projected_error_gram
    from scipy.linalg import eigvalsh

    pr = {}
    s, sm = read_arrays(
        step,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "source_minus_volume",
            "span_coefficients",
            "sizes",
            "cutoffs",
            "drives",
        ],
    )
    b, bm = read_arrays(
        bounds,
        pr,
        keys=[
            "cutoffs",
            "sizes",
            "centre_V",
            "site_gram",
            "drive_gram",
            "ring_rms_floor_V",
            "fixed_drive",
            "drives",
            "parent_ring_V",
        ],
    )
    v, vm = read_arrays(limits, pr, keys=["observed_V", "fixed_drive", "sizes"])
    c, cm = read_arrays(circuits, pr, keys=["geographic_V"])
    a, am = read_arrays(
        source_check,
        pr,
        keys=[
            "physical_parent_work",
            "parent_toroidal_work",
            "assembled_parent_work",
            "parent_equation_work",
            "parent_work_change",
            "circuit_work",
            "circuit_work_change",
            "drives",
        ],
    )
    assert sm["sha256"] == vm["step_sha256"] == cm["step_sha256"]
    assert sm["parent_sha256"] == bm["parent_sha256"] == am["parent_sha256"]
    assert sm["green_sha256"] == bm["green_sha256"] == am["green_sha256"]
    assert sm["sources_sha256"] == bm["directions_sha256"] == am["directions_sha256"]
    assert cm["footprints_sha256"] == am["footprints_sha256"]
    for bank in (a, b):
        np.testing.assert_array_equal(bank["drives"], s["drives"])
    np.testing.assert_array_equal(b["fixed_drive"], v["fixed_drive"])
    np.testing.assert_array_equal(s["cutoffs"], b["cutoffs"])
    np.testing.assert_array_equal(s["sizes"][1:], b["sizes"])
    np.testing.assert_array_equal(s["sizes"], v["sizes"])
    n, nr = s["sizes"][0], b["parent_ring_V"].shape[1]
    # A positive *sum* H is insufficient. Test each magnetic Gram
    # after subtracting the field projected onto the old currents.
    schur, source_volume = [], []
    for i, key in enumerate(("poloidal_work", "toroidal_work")):
        G = s[key]
        A = G[n:, n:]
        leftover = A - projected_error_gram(G[:n, :n], G[:n, n:])
        schur.append(eigvalsh((leftover + leftover.T) / 2, (A + A.T) / 2)[[0, -1]])
        diff = s["source_minus_volume"][i]
        source_volume.append(eigvalsh((diff + diff.T) / 2, (A + A.T) / 2)[[0, -1]])
    # Direct observations include the physical currents on both ring
    # meshes and the separate geographic reconstruction.
    rings = v["observed_V"][:, 1:, -nr:]
    actual = np.concatenate((*rings, c["geographic_V"][1:].sum(axis=2)), axis=1)
    u = b["fixed_drive"]
    off = (actual - b["centre_V"]) @ u
    radius2 = (u @ b["drive_gram"] @ u)[:, None, None] * b["site_gram"]
    width = np.sqrt(np.diagonal(radius2, axis1=1, axis2=2))
    # The support inequality must hold for any mixture of sites on
    # this drive, not only the coordinate axes. Near-zero eigenvalues
    # are expected when there are fewer added modes than test sites.
    margin = radius2 - off[:, :, None] * off[:, None, :]
    support_margin = np.linalg.eigvalsh(margin)[:, 0] / np.linalg.eigvalsh(radius2)[:, -1]
    X = s["span_coefficients"]
    increment = X - X[0]
    P = s["poloidal_work"][n:, n:]

    write_packet(
        output,
        dict(
            sizes=s["sizes"],
            drives=s["drives"],
            fixed_drive=u,
            schur_fraction_range=schur,
            source_minus_volume_fraction_range=source_volume,
            ring_rms_V=np.sqrt(np.mean((rings @ u) ** 2, axis=2)),
            ring_rms_floor_V=b["ring_rms_floor_V"],
            single_circuit_excess_V=abs(off) - width,
            normalized_support_margin=support_margin,
            added_poloidal_circuit_V=am["voltage_unit"] * a["circuit_work"] @ increment[:, n:],
            refined_source_circuit_change_V=am["voltage_unit"]
            * a["circuit_work_change"]
            @ increment[:, n:],
            parent_forcing_power=projected_error_gram(
                P, a["physical_parent_work"] + a["parent_toroidal_work"]
            ),
            parent_assembly_error_power=projected_error_gram(
                P, a["assembled_parent_work"] - a["physical_parent_work"]
            ),
            parent_equation_error_power=projected_error_gram(
                P, a["parent_equation_work"] - a["physical_parent_work"]
            ),
            refined_source_parent_change_power=projected_error_gram(P, a["parent_work_change"]),
        ),
        dict(
            scope=sector_work_audit.__doc__,
            step_sha256=sm["sha256"],
            source_rules=am["rules"],
            component_order=["poloidal", "toroidal"],
            ring_rules=bm["ring_rules"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("refined-tests", help=refined_tests.__doc__)
    for key in ("output", "projected", "field"):
        p.add_argument(key, type=Path)
    p.add_argument("--longitude-order", type=int, required=True)
    p.add_argument("--quadrature", type=int, required=True)
    p.set_defaults(fn=refined_tests)
    p = modes.add_parser("refined-poloidal-work", help=refined_poloidal_work.__doc__)
    for key in ("output", "projected", "field", "solved"):
        p.add_argument(key, type=Path)
    p.add_argument("--interval", type=int, nargs=2, required=True)
    p.set_defaults(fn=refined_poloidal_work)
    p = modes.add_parser("refined-switch-balance", help=refined_switch_balance.__doc__)
    for key in ("output", "projected", "solved", "equations"):
        p.add_argument(key, type=Path)
    for key in ("poloidal", "toroidal"):
        p.add_argument("--" + key, type=Path, nargs="+", required=True)
    p.add_argument(
        "--radial-support", type=Path, nargs=2, metavar=("POLOIDAL_FIELD", "TOROIDAL_RULE")
    )
    p.set_defaults(fn=refined_switch_balance)
    p = modes.add_parser("prepare", help=prepare.__doc__)
    for key in ("output", "footprints", "solution", "previous_tests"):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=prepare)
    p = modes.add_parser("poloidal", help=poloidal.__doc__)
    for key in ("output", "projected", "grid", "reference"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--source-rule", type=int, nargs=2, required=True, metavar=("APEX_QUAD", "LONGITUDES")
    )
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=poloidal)
    p = modes.add_parser("toroidal", help=toroidal.__doc__)
    for key in ("output", "projected", "step", "radial"):
        p.add_argument(key, type=Path)
    p.add_argument("--interval", type=int, nargs=2, required=True)
    p.set_defaults(fn=toroidal)
    p = modes.add_parser("switch-work", help=switch_work.__doc__)
    for key in ("output", "projected", "solution", "equations", "periodic", "coverage"):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=switch_work)
    p = modes.add_parser("broad-work", help=broad_work.__doc__)
    for key in ("output", "solution", "equations", "periodic"):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=broad_work)
    p = modes.add_parser("compare", help=magnetic_coverage.__doc__)
    for key in ("output", "projected", "poloidal", "reference", "step"):
        p.add_argument(key, type=Path)
    p.add_argument("shells", type=Path, nargs="+")
    p.set_defaults(fn=magnetic_coverage)
    p = modes.add_parser("sector-limits", help=sector_limits.__doc__)
    for key in (
        "output",
        "step",
        "circuits",
        "rings",
        "coverage",
        "coordinates",
        "native",
        "refined",
    ):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=sector_limits)
    p = modes.add_parser("sector-energy-bounds", help=sector_energy_bounds.__doc__)
    for key in ("output", "step", "directions", "green", "ring_rows", "coordinates", "geographic"):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=sector_energy_bounds)
    p = modes.add_parser("sector-work-audit", help=sector_work_audit.__doc__)
    for key in ("output", "step", "bounds", "limits", "circuits", "source_check"):
        p.add_argument(key, type=Path)
    p.set_defaults(fn=sector_work_audit)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
