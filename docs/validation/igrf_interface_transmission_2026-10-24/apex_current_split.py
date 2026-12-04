"""Separate a fine FAC density from its broad, balanced component.

The raw fine-minus-coarse lobe pairs determine new directions *modulo*
coarse currents. In a truncated magnetic solve their representatives
are not interchangeable. Measure the broad companion as a real current
on the same lines, so that the raw pair, the balanced difference and
both parts free can be compared in a single magnetic form.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_work import height_profiles
from closed_fac_coverage import panel_rule
from experiments.igrf.closed_tube_currents import (
    apex_prolongation,
    longitude_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from scipy.linalg import solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def split_balanced_density(coarse, fine, amplitudes):
    """Subtract the L²(du) projection onto balanced coarse splines.

    Each Fourier phase retains zero integrated FAC as a function of
    apex radius. An independent longitude return is admissible for a
    nonzero phase but is not needed to remove this broad component.
    """
    u, du = panel_rule(fine, 5)  # cubic lobes, quartic return: products through degree eight
    C = spline_meridional_transport(u, 0, coarse, 0)[1]
    U = spline_meridional_transport(u, 0, fine, 0)[1]
    weight = np.sqrt(du)
    Q, R = np.linalg.qr(weight[:, None] * C, mode="reduced")
    raw = weight[:, None] * (U @ amplitudes.reshape(U.shape[1], -1))
    coeff = solve_triangular(R, Q.T @ raw)
    on_fine = apex_prolongation(coarse, fine) @ coeff
    return coeff.reshape(C.shape[1], *amplitudes.shape[1:]), on_fine.reshape(amplitudes.shape)


def periodic_current_indices(parent_edges, order, old_indices, old_count, total):
    """Locate the smooth closed FACs, longitude returns first."""
    edges, added, _, _ = height_profiles(parent_edges)
    parents = apex_prolongation(parent_edges, edges).shape[1]
    phases = 2 * order + 1
    first = old_indices[-1] + 2 - (parents + 1) * phases
    # The first sixteen Fourier pairs predate the periodic source bank.
    shared = np.r_[103:119, 157:173][: phases - 1]
    original = np.r_[shared, np.arange(first + len(shared), first + (parents + 1) * phases - 1)]
    selected = np.searchsorted(old_indices, original)
    np.testing.assert_array_equal(old_indices[selected], original)
    return np.r_[selected, old_count - len(added) * phases : total]


def meridional_current_rates(parent_edges, low_order, old_indices, old_count, coefficients):
    """Place a balanced meridional FAC in the original current order.

    Low Fourier orders use parent splines and local height differences;
    high orders already use the refined splines directly. The longitude
    return, unrelated original currents and all sheets stay zero.
    """
    edges, added, nearby, _ = height_profiles(parent_edges)
    K = apex_prolongation(parent_edges, edges)
    D = np.eye(len(K))[:, added] - K[:, nearby]
    phases = 2 * low_order + 1
    n, total_phases, fields = coefficients.shape
    low = np.linalg.solve(np.column_stack((K, D)), coefficients[:, :phases].reshape(n, -1))
    parent, height = np.split(low.reshape(n, phases, fields), [K.shape[1]])
    inherited = np.zeros((old_indices[-1] + 1, fields))
    inherited[-parent.shape[0] * phases :] = parent.reshape(-1, fields)
    selected = inherited[old_indices]
    if np.count_nonzero(selected) != np.count_nonzero(inherited):
        raise ValueError("The original trial omits a required parent FAC.")
    high = np.zeros((1 + n, total_phases - phases, fields))
    high[1:] = coefficients[:, phases:]
    rates = np.zeros((old_count + high.shape[0] * high.shape[1], fields))
    rates[: len(selected)] = selected
    rates[old_count - len(added) * phases : old_count] = height.reshape(-1, fields)
    rates[old_count:] = high.reshape(-1, fields)
    return rates


def periodic_source_rates(parent, low, idx, stop, meridional, longitude):
    """Place the meridional redistributions and longitude returns."""
    if longitude[0].any():
        raise ValueError("A closed longitude return has no mean source.")
    rates = meridional_current_rates(parent, low, idx, stop, meridional)
    nc = 2 * low + 1
    originals = periodic_current_indices(parent, low, idx, stop, len(rates))
    rates[originals[: nc - 1]] += longitude[1:nc]
    rates[stop : stop + len(longitude) - nc] += longitude[nc:]
    return rates


def periodic_work_rows(work, coarse, order):
    """Return work and Fourier order in the archived FAC coordinates.

    This is the dual of periodic_source_rates: low orders have parent
    splines and height contrasts, high orders use fine splines directly.
    Neither the longitude mean return nor a net charge is admissible.
    """
    from apex_height_observation import nested_flux_rows

    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    n, phases, fields = work.shape
    low = 2 * order + 1
    low_rows = work[:, :low].reshape(-1, fields)[1:]
    parent, extra = nested_flux_rows(low_rows.T, knot, added, nearby, order)
    high = work[:, low:].reshape(-1, fields)
    m = (np.arange(phases) + 1) // 2
    orders = np.r_[np.tile(m[:low], n)[1:], np.tile(m[low:], n)]
    return np.vstack((parent.T, extra.T, high)), orders


def band_responses(output, solution, step, measurement, factor, coordinates, *, cuts):
    """Free the longitude bands of a driven response independently.

    First form the entire closed-current response in the prior metric.
    Then split it without changing any spatial profile. Summing the
    bands gives the original response, not a separately fitted field.
    """
    from current_krylov import restricted_current_directions

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "signed_order"])
    _, bm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    k, km = read_arrays(step, pr, keys=["drives"])
    a, am = read_arrays(measurement, pr, keys=["poloidal", "toroidal", "test_rules"])
    f, fm = read_arrays(factor, pr, keys=["factor", "scale", "replaced"])
    _, cm = read_arrays(coordinates, pr, keys=[])
    assert sm["baseline_sha256"] == bm["sha256"] and km["sha256"] == am["step_sha256"]
    assert km["solution_sha256"] == sm["sha256"] == fm["solution_sha256"]
    assert fm["coordinates_sha256"] == cm["sha256"]
    coarse, order = np.asarray(bm["coarse_edges"]), bm["order"]
    idx = periodic_current_indices(
        coarse, order, s["old_indices"], sm["old_count"], len(f["scale"])
    )
    assert not np.intersect1d(f["replaced"], idx).size
    # The lower-to-lower tests have no applied work at this switch.
    # Test fields are ordered [previous drives, current drives].
    nd = k["drives"].shape[1]
    work = a["poloidal"][0] + a["toroidal"]
    assert work.shape[-1] == 2 * nd
    rows, m = periodic_work_rows(work[..., nd:], coarse, order)
    last = int(max(abs(s["signed_order"])))
    if max(m) != last or not np.all(np.diff([-1, *cuts, last]) > 0):
        raise ValueError("Use increasing band ends below the last source order.")
    W = restricted_current_directions(f["factor"], f["scale"], rows, idx)
    band = np.searchsorted(cuts, m)
    split = np.zeros((len(W), len(cuts) + 1, nd))
    split[idx, band] = W[idx]
    np.testing.assert_array_equal(split.sum(axis=1), W)
    patterns = split.reshape(len(W), -1)
    write_packet(
        output,
        dict(
            drives=k["drives"],
            equation_direction=patterns,
            physical_direction=patterns,
            band_ends=[*cuts, last],
            unit_load_work=patterns[idx].T @ rows,
        ),
        dict(
            scope=band_responses.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            sources_sha256=km["sources_sha256"],
            candidate_sha256=km["candidate_sha256"],
            step_sha256=km["sha256"],
            preparation_sha256=km["preparation_sha256"],
            measurement_sha256=am["sha256"],
            test_rule=a["test_rules"][0].tolist(),
            source_columns="band, imposed drive",
            provenance=pr,
        ),
        source=__file__,
    )


def complete_periodic(
    output, solution, step, equations, coordinates, *, cell_stride, order, refine_from=None
):
    """Add every balanced source in a nested spline/Fourier space.

    Only the knots and maximum order select the currents. The saved
    residual measures their work; it does not determine their shapes.
    """
    from current_krylov import physical_directions

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "signed_order"])
    _, km = read_arrays(step, pr, keys=[])
    e, em = read_arrays(equations, pr, keys=["drives", "applied", "current_equation_residual"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    _, bm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert bm["sha256"] == sm["baseline_sha256"] and km["solution_sha256"] == sm["sha256"]
    assert km["sha256"] == em["step_sha256"] and cm["geometry_sha256"] == km["geometry_sha256"]
    current_edges = np.asarray(sm["apex_edges"])
    high = int(np.max(abs(s["signed_order"])))
    if cell_stride < 1 or (len(current_edges) - 1) % cell_stride or not 0 <= order <= high:
        raise ValueError("Use nested apex knots and orders supported by the original currents.")
    edges = current_edges[::cell_stride]
    K = apex_prolongation(edges, current_edges)
    phases = 2 * order + 1
    profiles = np.repeat(np.arange(K.shape[1] + 1), phases)[1:]
    phase = np.tile(np.arange(phases), K.shape[1] + 1)[1:]  # omit only w times the longitude mean
    refinements = {}
    if refine_from is not None:
        # The longitude returns and every coarse redistribution are
        # already free. Add only the interior cubics that complete
        # their exact knot insertion; no residual selects a current.
        from shared_fac_coverage import source_pattern_map

        old, om = read_arrays(
            refine_from, pr, keys=["apex_edges", "equation_direction", "signed_order"]
        )
        k, _ = read_arrays(step, pr, keys=["current_coordinates"])
        assert (
            om["solution_sha256"] == sm["sha256"]
            and om["geometry_sha256"] == km["geometry_sha256"]
        )
        np.testing.assert_array_equal(old["apex_edges"], edges[::2])
        _, added, _, _ = height_profiles(old["apex_edges"], fine=edges)
        coarse = old["equation_direction"][:, abs(old["signed_order"]) <= order]
        if len(coarse.T) != (len(old["apex_edges"]) - 3) * phases - 1:
            raise ValueError("The parent must already contain the complete lower-order family.")
        rates = k["current_coordinates"]
        source_pattern_map(np.pad(coarse, ((0, len(rates) - len(coarse)), (0, 0))), rates)
        keep = np.isin(profiles, added + 1)
        profiles, phase = profiles[keep], phase[keep]
        A = np.zeros((K.shape[1], phases, len(phase)))
        A[profiles - 1, phase, np.arange(len(phase))] = 1
        refinements = dict(fine_currents=A)
    column = np.arange(len(phase))
    redistributes = profiles > 0
    meridional = np.zeros((len(K), 2 * high + 1, len(phase)))
    meridional[:, phase[redistributes], column[redistributes]] = K[:, profiles[redistributes] - 1]
    longitude = np.zeros_like(meridional[0])
    longitude[phase[~redistributes], column[~redistributes]] = 1
    W = periodic_source_rates(
        np.asarray(bm["coarse_edges"]),
        bm["order"],
        s["old_indices"],
        sm["old_count"],
        meridional,
        longitude,
    )
    np.testing.assert_array_equal(W, physical_directions(W, c))
    n = em["original_current_count"]
    upper = W.T @ e["applied"][:n]
    np.testing.assert_array_equal(upper, 0)
    u, du = panel_rule(edges, 8)
    B = np.column_stack(
        (longitude_transport(u, 0, 1)[1][:, 0], spline_meridional_transport(u, 0, edges, 0)[1])
    )
    radial = B.T @ (du[:, None] * B)
    measure = (
        radial[np.ix_(profiles, profiles)]
        * (phase[:, None] == phase)
        * (np.pi * (1 + (phase == 0).astype(int)))
    )
    write_packet(
        output,
        dict(
            equation_direction=W,
            physical_direction=W,
            drives=e["drives"],
            profiles=profiles,
            signed_order=((phase + 1) // 2) * np.where(phase % 2, 1, -1),
            apex_edges=edges,
            density_gram=measure,
            selection_residual=W.T @ e["current_equation_residual"][-1, :n],
            upper_work=upper,
            **refinements,
        ),
        dict(
            scope=complete_periodic.__doc__,
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            equations_sha256=em["sha256"],
            preparation_sha256=km["preparation_sha256"],
            sources_sha256=km["sources_sha256"],
            candidate_sha256=em["candidate_sha256"],
            cell_stride=cell_stride,
            order=order,
            voltage_unit=sm["voltage_unit"],
            provenance=pr,
        ),
        source=__file__,
    )


def sector_switch(output, step, equations, sources, green, shells, *, parent_sources=None):
    """Free a complete low-order FAC sector under the original load."""
    from green_switch_iteration import _signed_work, magnetic_span_step
    from shared_fac_coverage import retained_poloidal_work

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "drives",
            "upper_work",
            "span_coefficients",
            "current_coordinates",
            "poloidal_work",
            "toroidal_work",
            "old_toroidal_action",
        ],
    )
    e, em = read_arrays(equations, pr, keys=["drives", "poloidal_rate_work", "toroidal_rate_work"])
    w, wm = read_arrays(sources, pr, keys=["equation_direction", "signed_order", "upper_work"])
    cross = ["parent_work"] if parent_sources is None else ["source_radii", "source_dual"]
    p, pm = read_arrays(green, pr, keys=["source_work", "volume_work", *cross])
    assert km["sha256"] == wm["step_sha256"] == em["step_sha256"]
    assert (
        wm["sha256"] == pm["directions_sha256"]
        and wm["candidate_sha256"] == pm["candidate_sha256"]
    )
    np.testing.assert_array_equal(e["drives"], k["drives"])
    W = w["equation_direction"]
    if parent_sources is None:
        assert pm["parent_sha256"] == km["sha256"]
        pc = p["parent_work"]
    else:
        _, pc = retained_poloidal_work(k, km, W, p, pm["candidate_sha256"], parent_sources, pr)
        del p["source_dual"]
    tc = _signed_work(W.T, k["old_toroidal_action"])
    seen, nshell, T, volume = [], set(), 0, 0
    for file in shells:
        s, sm = read_arrays(file, pr, keys=["indices", "work", "volume_work"])
        assert sm["sources_sha256"] == wm["sha256"]
        assert sm["radial_sha256"] == km["radial_sha256"] and sm["rule"] == km["rule"]
        nshell.add(sm["total_shells"])
        seen.extend(s["indices"])
        T += s["work"]
        volume += s["volume_work"]
    if len(nshell) != 1 or sorted(seen) != list(range(nshell.pop())):
        raise ValueError("Integrate every shell once on the same field.")
    P = np.block([[k["poloidal_work"], pc.T], [pc, p["source_work"].sum(0)]])
    T = np.block([[k["toroidal_work"], tc.T], [tc, T]])
    H, upper = P + T, np.vstack((k["upper_work"], w["upper_work"]))
    n = len(k["upper_work"])
    C = np.column_stack(
        (
            k["current_coordinates"],
            np.pad(W, ((0, len(k["current_coordinates"]) - len(W)), (0, 0))),
        )
    )
    x0 = k["span_coefficients"][-1]
    rates = [np.pad(x0, ((0, len(W.T)), (0, 0)))]
    active_counts = [n]
    for cutoff in np.unique(abs(w["signed_order"])):
        idx = np.r_[np.arange(n), n + np.flatnonzero(abs(w["signed_order"]) <= cutoff)]
        x = np.zeros_like(rates[0])
        x[idx] = magnetic_span_step(H[np.ix_(idx, idx)], upper[idx])
        rates.append(x)
        active_counts.append(len(idx))
    X = np.stack(rates)
    write_packet(
        output,
        dict(
            current_coordinates=C,
            span_coefficients=X,
            drives=k["drives"],
            sizes=active_counts,
            cutoffs=np.unique(abs(w["signed_order"])),
            added_signed_order=w["signed_order"],
            poloidal_work=P,
            toroidal_work=T,
            upper_work=upper,
            all_sector_equations=(H @ X + upper)[:, n:],
            component_work_on_parent=np.stack((pc @ x0, tc @ x0)),
            independent_work_on_parent=np.stack(
                [W.T @ e[key][: len(W)] for key in ("poloidal_rate_work", "toroidal_rate_work")]
            ),
            source_minus_volume=np.stack(
                (p["source_work"].sum(0) - p["volume_work"].sum(0), T[n:, n:] - volume)
            ),
            magnetic_work=X.swapaxes(1, 2) @ H @ X,
            applied_work=-X.swapaxes(1, 2) @ upper,
        ),
        dict(
            scope=sector_switch.__doc__,
            parent_sha256=km["sha256"],
            sources_sha256=wm["sha256"],
            green_sha256=pm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def sector_rate_sources(x, parent, coordinates, drive):
    """Express the parent and the change as physical FACs and sheets.

    Unpack the compensated currents before evaluating fields. Keep the
    change as its own column: subtracting two large energies to obtain
    its magnetic norm would lose precision.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work

    X, C = x["span_coefficients"], x["current_coordinates"]
    held = parent["span_coefficients"][-1]
    np.testing.assert_array_equal(X[0, : len(held)], held)
    np.testing.assert_array_equal(X[0, len(held) :], 0)
    delta = (X[-1] - X[0]) @ drive[:, None]
    old0 = parent["old_physical_currents"][-1] @ drive
    old = np.column_stack(
        (old0, physical_directions(_signed_work(C[: len(old0)], delta), coordinates))
    )
    fine = np.column_stack((parent["fine_coefficients"][-1] @ drive, C[len(old0) :] @ delta))
    return old, fine, np.column_stack((X[0] @ drive, delta))


def sector_mixtures(
    output, step, parent, coordinates, circuits, *, sensitivity=None, include_solved=False
):
    """Fix two solved sources for independent magnetic-work tests."""
    pr = {}
    x, xm = read_arrays(step, pr, keys=["span_coefficients", "current_coordinates", "drives"])
    k, km = read_arrays(
        parent, pr, keys=["span_coefficients", "old_physical_currents", "fine_coefficients"]
    )
    co, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    a, am = read_arrays(circuits, pr, keys=["drives", "fixed_drive"])
    assert xm["sha256"] == am["step_sha256"] and xm["parent_sha256"] == km["sha256"]
    assert xm["geometry_sha256"] == km["geometry_sha256"] == cm["geometry_sha256"]
    assert cm["sha256"] in am["provenance"].values()
    np.testing.assert_array_equal(x["drives"], a["drives"])
    if include_solved and sensitivity is None:
        raise ValueError("Choose a correction to measure alongside the solved rates.")
    if sensitivity is None:
        old, fine, Y = sector_rate_sources(x, k, co, a["fixed_drive"])
        labels = ["parent", "new minus parent"]
    else:
        from current_krylov import physical_directions
        from green_switch_iteration import _signed_work

        candidate, cmix = read_arrays(sensitivity, pr, keys=["rate_derivative"])
        assert (
            cmix["step_sha256"] == xm["sha256"]
            and cmix["geometry_sha256"] == km["geometry_sha256"]
        )
        Y = candidate["rate_derivative"]
        # A panel-order sequence stores a leading refinement axis.
        if Y.ndim == 3:
            Y = Y[-1]
        C, n = x["current_coordinates"], len(k["old_physical_currents"][-1])
        if Y.shape != (C.shape[1], 2):
            raise ValueError("Supply parent and final derivatives on the retained currents.")
        old = physical_directions(_signed_work(C[:n], Y), co)
        fine = _signed_work(C[n:], Y)
        labels = ["parent sensitivity", "new sensitivity"]
        if include_solved:
            solved = sector_rate_sources(x, k, co, a["fixed_drive"])
            old, fine, Y = (
                np.column_stack(pair) for pair in zip(solved, (old, fine, Y), strict=True)
            )
            labels = ["parent", "new minus parent", *labels]
    write_packet(
        output,
        dict(
            old_physical_currents=old,
            fine_coefficients=fine,
            actual_fields=Y,
            fixed_drive=a["fixed_drive"],
        ),
        dict(
            scope=sector_mixtures.__doc__,
            fields=labels,
            step_sha256=xm["sha256"],
            **{
                key: km[key]
                for key in (
                    "geometry_sha256",
                    "preparation_sha256",
                    "radial_sha256",
                    "solution_sha256",
                    "sources_sha256",
                    "rule",
                )
            },
            provenance=pr,
        ),
        source=__file__,
    )


def sector_radial_work(output, step, mixtures, radial, circuits, rings, parts):
    """Test whole-gap work on two fixed physical current rates."""
    from green_switch_iteration import _signed_work, magnetic_span_step
    from shared_switch_work import integrated_shells
    from switch_panel_currents import enclose_panel_rate

    pr = {}
    x, xm = read_arrays(
        step,
        pr,
        keys=["sizes", "current_coordinates", "poloidal_work", "toroidal_work", "upper_work"],
    )
    k, km = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    _, rm = read_arrays(radial, pr, keys=[])
    a, am = read_arrays(circuits, pr, keys=["circuit_work"])
    g, gm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V"])
    assert all(m["step_sha256"] == xm["sha256"] for m in (km, rm, am, gm))
    assert (
        km["fields"] == ["parent", "new minus parent"]
        and km["radial_sha256"] == rm["native_sha256"]
    )
    t, (angular, rule_hash, _) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    assert angular == km["rule"] and rule_hash == rm["sha256"]
    H = x["poloidal_work"] + x["toroidal_work"]
    X = k["actual_fields"]
    natural = np.vstack((t["old_current_action"], t["fine_current_action"]))
    new = _signed_work(x["current_coordinates"].T, natural)
    original = _signed_work(x["toroidal_work"], X)
    change = new - original
    R = np.vstack(
        (am["voltage_unit"] * a["circuit_work"][1:], g["poloidal_V"] + g["native_toroidal_V"])
    )
    upper = x["upper_work"] @ k["fixed_drive"]
    dx, force = np.zeros_like(X), np.zeros_like(X)
    ritz, bounds, stationarity = np.zeros_like(X), [], np.zeros_like(X)
    for i, n in enumerate(x["sizes"][[0, -1]]):
        K = X[:n, : i + 1]
        rate = K.sum(axis=1)
        force[:n, i] = (
            _signed_work(H[:n, :n], rate[:, None])[:, 0]
            + upper[:n]
            + change[:n, : i + 1].sum(axis=1)
        )
        dx[:n, [i]] = magnetic_span_step(H[:n, :n], change[:n, : i + 1].sum(axis=1, keepdims=True))
        # The unchanged P is a lower bound for P + T_new. Every
        # unmeasured current may readjust within this energy bound.
        P = x["poloidal_work"][:n, :n]
        action = _signed_work(P, K) + new[:n, : i + 1]
        trial, residual, _, _, interval, _, _ = enclose_panel_rate(
            P, np.sqrt(H.diagonal()[:n]), rate, force[:n, i], K, action, R[:, :n]
        )
        ritz[:n, i], stationarity[:n, i] = trial, residual
        bounds.append(interval)
    write_packet(
        output,
        dict(
            sizes=x["sizes"][[0, -1]],
            fixed_drive=k["fixed_drive"],
            native_toroidal_action=original,
            observed_natural_action=natural,
            observed_trial_action=new,
            new_loaded_residual=force,
            source_work=t["work"],
            volume_work=t["volume_work"],
            tested_minus_source_work=_signed_work(X.T, new) - t["work"],
            old_toroidal_work=_signed_work(X.T, original),
            rate_derivative=dx,
            native_voltage_derivative_V=R @ dx,
            baseline_native_V=R @ np.cumsum(X, axis=1),
            ritz_rate=ritz,
            ritz_loaded_residual=stationarity,
            ritz_native_V=R @ ritz,
            exact_toroidal_only_rms_bounds_V=bounds,
            measured_perimeter_V=am["voltage_unit"] * t["perimeter_work"],
        ),
        dict(
            scope=sector_radial_work.__doc__,
            step_sha256=xm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            mixtures_sha256=km["sha256"],
            radial_sha256=rm["sha256"],
            rule=angular,
            fields=km["fields"],
            sensitivity_columns=["parent", "new"],
            note="Toroidal radial work alone changes. Sensitivity is not a re-solved trajectory or a new voltage observation.",
            provenance=pr,
        ),
        source=__file__,
    )


def sector_toroidal_correction(
    output, step, mixtures, first, circuits, rings, native_tests, parts
):
    """Re-equilibrate measured rate changes and observe their fields."""
    from green_switch_iteration import _signed_work, magnetic_span_step
    from shared_switch_work import integrated_shells
    from switch_panel_currents import enclose_panel_rate, voltage_lower_witness

    pr = {}
    x, xm = read_arrays(
        step,
        pr,
        keys=["sizes", "current_coordinates", "poloidal_work", "toroidal_work", "upper_work"],
    )
    k, km = read_arrays(
        mixtures,
        pr,
        keys=["actual_fields", "old_physical_currents", "fine_coefficients", "fixed_drive"],
    )
    w, wm = read_arrays(first, pr, keys=["observed_trial_action", "rate_derivative"])
    f, fm = read_arrays(circuits, pr, keys=["circuit_work", "fixed_drive"])
    g, gm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V", "fixed_drive"])
    t, tm = read_arrays(native_tests, pr, keys=["original_V", "fine_V"])
    assert all(m["step_sha256"] == xm["sha256"] for m in (km, wm, gm, fm))
    assert (
        tm["sha256"] in fm["provenance"].values()
        and tm["footprints_sha256"] == fm["footprints_sha256"]
    )
    assert km["fields"] == ["parent", "new minus parent", "parent sensitivity", "new sensitivity"]
    drive, X = k["fixed_drive"], k["actual_fields"]
    np.testing.assert_array_equal(drive, f["fixed_drive"])
    np.testing.assert_array_equal(drive, g["fixed_drive"])
    np.testing.assert_array_equal(X[:, 2:], w["rate_derivative"])
    b, (angular, radial, _) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    assert radial == wm["radial_sha256"] and angular == wm["rule"]
    _, bm = read_arrays(parts[0], pr, keys=[])
    matched, *other = bm["footprints_sha256"]
    assert matched == fm["footprints_sha256"] and all(
        h in gm["provenance"].values() for h in other
    )
    assert bm["voltage_unit"] == fm["voltage_unit"]
    P = x["poloidal_work"]
    H = P + x["toroidal_work"]
    upper = x["upper_work"] @ drive
    T = _signed_work(
        x["current_coordinates"].T, np.vstack((b["old_current_action"], b["fine_current_action"]))
    )
    R = np.vstack(
        (fm["voltage_unit"] * f["circuit_work"][1:], g["poloidal_V"] + g["native_toroidal_V"])
    )
    # Replace only the toroidal observation on these physical rates.
    native_T = np.vstack(
        (
            _signed_work(t["original_V"][1:], k["old_physical_currents"])
            + t["fine_V"][1:] @ k["fine_coefficients"],
            g["native_toroidal_V"] @ X,
        )
    )
    new_T = bm["voltage_unit"] * b["perimeter_work"]
    observed = R @ X - native_T + new_T
    # On each disjoint group of shells, project an arbitrary field
    # onto the four measured fields. Its projected energy is a lower
    # bound. No unmeasured toroidal energy is set to zero in the solve.
    blocks = []
    for path in parts:
        piece, _ = read_arrays(
            path, pr, keys=["work", "old_current_action", "fine_current_action"]
        )
        G = piece["work"]
        B = _signed_work(
            x["current_coordinates"].T,
            np.vstack((piece["old_current_action"], piece["fine_current_action"])),
        )
        d = np.sqrt(G.diagonal())
        L = np.linalg.cholesky(G / np.outer(d, d))
        blocks.append(solve_triangular(L, (B / d).T, lower=True))
    projected = np.vstack(blocks)
    floor = projected.T @ projected
    bounds, rates, voltage, residuals = [], [], [], []
    shell_bounds, witnesses, centres, shapes = [], [], [], []
    for n, keep in zip(x["sizes"][[0, -1]], ([0, 2], [0, 1, 2, 3]), strict=True):
        K = X[:n, keep]
        A = _signed_work(P[:n, :n], K) + T[:n, keep]
        y = magnetic_span_step(_signed_work(K.T, A), _signed_work(K.T, upper[:n, None]))
        z, residual, _, _, interval, _, _ = enclose_panel_rate(
            P[:n, :n], np.sqrt(H.diagonal()[:n]), np.zeros(n), upper[:n], K, A, R[:, :n]
        )
        bounds.append(interval)
        _, _, centre, _, bound, sites, load = enclose_panel_rate(
            (P + floor)[:n, :n], np.sqrt(H.diagonal()[:n]), np.zeros(n), upper[:n], K, A, R[:, :n]
        )
        shape = sites * load
        q = voltage_lower_witness(centre, shape)
        support = q @ centre - np.sqrt(q @ shape @ q)
        bound[0] = max(bound[0], support / np.sqrt(len(q)))
        shell_bounds.append(bound)
        witnesses.append(q)
        centres.append(centre)
        shapes.append(shape)
        rates.append(np.pad(z, (0, len(P) - n)))
        residuals.append(np.pad(residual, (0, len(P) - n)))
        voltage.append(observed[:, keep] @ y)
    write_packet(
        output,
        dict(
            sizes=x["sizes"][[0, -1]],
            ritz_rate=np.column_stack(rates),
            loaded_residual=np.column_stack(residuals),
            native_rms_bounds_V=bounds,
            shell_rms_bounds_V=shell_bounds,
            shell_toroidal_work_floor=floor,
            shell_witness=witnesses,
            shell_voltage_centre_V=centres,
            shell_voltage_shape_V2=shapes,
            native_observer_ritz_V=R @ np.column_stack(rates),
            measured_ritz_V=np.column_stack(voltage),
            native_toroidal_V=native_T,
            common_toroidal_V=new_T,
            initial_action_replay=T[:, :2] - w["observed_trial_action"],
            observed_trial_action=T,
            source_work=b["work"],
            volume_work=b["volume_work"],
            tested_minus_source_work=_signed_work(X.T, T) - b["work"],
        ),
        dict(
            scope=sector_toroidal_correction.__doc__,
            step_sha256=xm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            mixtures_sha256=km["sha256"],
            radial_sha256=radial,
            footprints_sha256=bm["footprints_sha256"],
            perimeter_quadrature=bm["perimeter_quadrature"],
            note="Finite toroidal work change, with native poloidal work. The bound applies to the fixed native observer only. The new perimeter trace is evaluated on the measured Ritz rate.",
            provenance=pr,
        ),
        source=__file__,
    )


def sector_poloidal_work(
    output, step, mixtures, coordinates, facs, field, parts, *, perimeter_dual=None
):
    """Test poloidal work against every physical FAC and sheet."""
    from green_switch_iteration import _signed_work

    pr = {}
    x, xm = read_arrays(step, pr, keys=["current_coordinates", "poloidal_work"])
    k, km = read_arrays(mixtures, pr)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    y, ym = read_arrays(facs, pr, keys=["fine_currents", "apex_edges"])
    f, fm = read_arrays(
        field, pr, keys=["offsets", "current_order", "apex_edges", "source_work", "volume_work"]
    )
    assert km["step_sha256"] == fm["step_sha256"] == xm["sha256"]
    assert fm["mixtures_sha256"] == km["sha256"] and cm["sha256"] in km["provenance"].values()
    assert fm["sources_sha256"] == km["sources_sha256"] == ym["sha256"]
    np.testing.assert_array_equal(f["apex_edges"], y["apex_edges"])
    count = len(f["offsets"]) - 1
    seen, old, periodic = [], 0, 0
    extra, meta = {}, {}
    keys = ["indices", "original_work", "periodic_work"]
    if perimeter_dual is not None:
        _, dm = read_arrays(perimeter_dual, pr, keys=[])
        assert dm["field_sha256"] == fm["sha256"]
        keys += ["perimeter_original_V", "perimeter_periodic_V"]
        meta["witness_sha256"] = dm["witness_sha256"]
    for path in parts:
        p, pm = read_arrays(path, pr, keys=keys)
        assert pm["field_sha256"] == fm["sha256"] and pm["subdomains"] == count
        seen.extend(p["indices"])
        raw, band = p["original_work"], p["periodic_work"]
        if perimeter_dual is not None:
            assert pm["perimeter_dual_sha256"] == dm["sha256"]
            raw = np.vstack((raw, p["perimeter_original_V"]))
            band = np.vstack((band, p["perimeter_periodic_V"]))
        old += raw
        periodic += band
    if sorted(seen) != list(range(count)):
        raise ValueError("Test every poloidal source interval exactly once.")

    # The released currents redistribute flux between apex bands. Their
    # tests include the longitude mean, but no pure longitude return.
    m = int(f["current_order"])
    meridian = periodic[:, 2 * m :].reshape(len(old), -1, 2 * m + 1)
    fine = np.einsum("qim,imf->qf", meridian, y["fine_currents"])
    natural = np.column_stack((old, fine)).T.copy()
    # Retained coordinates include compensated differences of FACs.
    natural[c["replaced"]] = _signed_work(c["change"].T, old[:, : len(c["change"])].T)
    tested = _signed_work(x["current_coordinates"].T, natural)
    nfield = k["old_physical_currents"].shape[1]
    if perimeter_dual is not None:
        extra["witness_poloidal_V"] = tested[:, nfield:].T
        extra["natural_witness_poloidal_V"] = natural[:, nfield:].T
        natural, tested = natural[:, :nfield], tested[:, :nfield]
    source = f["source_work"].sum(axis=0)
    physical = (
        _signed_work(old[:nfield], k["old_physical_currents"])
        + fine[:nfield] @ k["fine_coefficients"]
    )
    # Current changes outside the retained space have no action under
    # its native matrix. Pair them with the measured natural rows.
    if "natural_field_rates" in k:
        paired = _signed_work(k["natural_field_rates"].T, natural)
    else:
        X = k["actual_fields"]
        native = _signed_work(x["poloidal_work"], X)
        extra.update(native_poloidal_action=native, old_poloidal_work=_signed_work(X.T, native))
        paired = _signed_work(X.T, tested)
    write_packet(
        output,
        dict(
            observed_natural_action=natural,
            observed_trial_action=tested,
            source_work=source,
            volume_work=f["volume_work"].sum(axis=0),
            tested_minus_source_work=paired - source,
            raw_test_minus_source_work=physical.T - source,
            **extra,
        ),
        dict(
            scope=sector_poloidal_work.__doc__,
            step_sha256=xm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            mixtures_sha256=km["sha256"],
            radial_sha256=fm["radial_sha256"],
            fields=km["fields"],
            **meta,
            provenance=pr,
        ),
        source=__file__,
    )


def sector_radial_balance(
    output,
    step,
    mixtures,
    toroidal,
    native,
    poloidal,
    circuits,
    rings,
    native_flux,
    common_flux,
    *,
    poloidal_rule=None,
    toroidal_trace=None,
    closed_tests=None,
):
    """Separate the original assembly, radial work and observed flux."""
    from green_switch_iteration import _signed_work, magnetic_span_step

    pr = {}
    s, sm = read_arrays(step, pr, keys=["poloidal_work", "toroidal_work", "upper_work", "sizes"])
    k, km = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    acts, reports = [], []
    for path in (toroidal, native, poloidal):
        w, wm = read_arrays(path, pr, keys=["observed_trial_action"])
        assert wm["mixtures_sha256"] == km["sha256"] and wm["step_sha256"] == sm["sha256"]
        acts.append(w["observed_trial_action"])
        reports.append(wm)
    T, P0, P1 = acts
    if poloidal_rule is None:
        assert reports[0]["radial_sha256"] == reports[2]["radial_sha256"]
    else:
        # A locally refined Green source rule still represents the
        # same physical currents as the independently integrated T.
        _, pm = read_arrays(poloidal_rule, pr, keys=[])
        assert (
            pm["sha256"] == reports[2]["radial_sha256"]
            and pm["original_rule_sha256"] == reports[0]["radial_sha256"]
        )
    assert reports[1]["radial_sha256"] != reports[2]["radial_sha256"]
    a, am = read_arrays(circuits, pr, keys=["poloidal_V", "circuit_work", "fixed_drive"])
    g, gm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V", "fixed_drive"])
    assert am["step_sha256"] == gm["step_sha256"] == km["step_sha256"] == sm["sha256"]
    drive, X = k["fixed_drive"], k["actual_fields"]
    np.testing.assert_array_equal(a["fixed_drive"], drive)
    np.testing.assert_array_equal(g["fixed_drive"], drive)
    R = np.vstack(
        (am["voltage_unit"] * a["circuit_work"][1:], g["poloidal_V"] + g["native_toroidal_V"])
    )
    native_p = np.vstack(
        ((a["poloidal_V"][[0, -1], 1:] @ drive).T, g["poloidal_V"] @ np.cumsum(X, axis=1))
    )
    traced, by_region, region_edges, footprint_lists = [], [], [], []
    for path, wm in zip((native_flux, common_flux), reports[1:], strict=True):
        f, fm = read_arrays(
            path,
            pr,
            keys=[
                "poloidal_V",
                "footprint_offsets",
                "poloidal_V_by_source_region",
                "source_regions",
            ],
        )
        assert fm["mixtures_sha256"] == km["sha256"] and fm["radial_sha256"] == wm["radial_sha256"]
        if not fm["full_radial_support"]:
            raise ValueError("Compare only whole-gap fields on the held-out ribbons.")
        first, *others = fm["footprints_sha256"]
        assert first == am["footprints_sha256"] and all(
            h in gm["provenance"].values() for h in others
        )
        footprint_lists.append(fm["footprints_sha256"])
        # Drop the repeated control from each independently traced bank.
        held = np.delete(np.arange(len(f["poloidal_V"])), f["footprint_offsets"][:-1])
        traced.append(f["poloidal_V"][held])
        by_region.append(f["poloidal_V_by_source_region"][:, held])
        region_edges.append(f["source_regions"])
    assert footprint_lists[0] == footprint_lists[1]
    np.testing.assert_array_equal(*region_edges)
    native_p_rates = np.column_stack((native_p[:, 0], native_p[:, 1] - native_p[:, 0]))
    correction = traced[1] - native_p_rates
    extra = {}
    if toroidal_trace is not None:
        obs, om = read_arrays(toroidal_trace, pr, keys=["native_toroidal_V", "common_toroidal_V"])
        assert (
            om["step_sha256"] == sm["sha256"] and reports[0]["sha256"] in om["provenance"].values()
        )
        assert om["footprints_sha256"] == footprint_lists[0]
        # Both fields have now been measured on the same paths. Add
        # them directly; do not carry roundoff or replay error from an
        # old combined observer into the new Faraday measurement.
        direct = traced[1] + obs["common_toroidal_V"][:, : X.shape[1]]
        extra["fixed_rate_V"] = np.cumsum(direct, axis=1)
        extra["native_sum_replay_V"] = (
            R @ np.cumsum(X, axis=1)
            - native_p
            - np.cumsum(obs["native_toroidal_V"][:, : X.shape[1]], axis=1)
        )
    H = s["poloidal_work"] + s["toroidal_work"]
    upper = s["upper_work"] @ drive
    changes = np.stack(
        (
            P0 - _signed_work(s["poloidal_work"], X),
            P1 - P0,
            T - _signed_work(s["toroidal_work"], X),
        )
    )
    residual = np.zeros_like(X)
    ritz = np.zeros_like(X)
    tangent_voltage, ritz_voltage, grams = [], [], []
    coefficients = np.zeros((X.shape[1], 2))
    for i, n in enumerate(s["sizes"][[0, -1]]):
        K, A = X[:n, : i + 1], (P1 + T)[:n, : i + 1]
        gram = _signed_work(K.T, A)
        y = magnetic_span_step(gram, _signed_work(K.T, upper[:n, None]))
        coefficients[: i + 1, i] = y[:, 0]
        ritz[:n, [i]] = K @ y
        residual[:n, [i]] = A @ y + upper[:n, None]
        # Only P is independently retraced here. T uses the unchanged
        # voltage observer: this is not yet a corrected Faraday gate.
        ritz_voltage.append((R[:, :n] @ K + correction[:, : i + 1]) @ y)
        rhs = changes[:, :n, : i + 1].sum(axis=2).T
        tangent_voltage.append(R[:, :n] @ magnetic_span_step(H[:n, :n], rhs))
        grams.append(np.pad(gram, ((0, X.shape[1] - len(gram)),) * 2))
    if toroidal_trace is not None:
        extra["ritz_remeasured_V"] = direct @ coefficients
        extra["ritz_poloidal_V"] = traced[1] @ coefficients
        extra["ritz_toroidal_V"] = obs["common_toroidal_V"][:, : X.shape[1]] @ coefficients
        extra["held_out_bank_sizes"] = np.diff(f["footprint_offsets"]) - 1
    if closed_tests is not None:
        from footprint_field_resolution import closed_test_balance

        if toroidal_trace is None:
            raise ValueError("Testing closed FAC equations requires both measured fields.")
        projected, prior = closed_tests
        orig, meta = read_arrays(prior, pr, keys=["upper_work", "replaced"])
        step_drives, _ = read_arrays(step, pr, keys=["drives"])
        assert meta["solution_sha256"] == km["solution_sha256"]
        u = (orig["upper_work"] @ step_drives["drives"]) @ drive
        natural = [
            read_arrays(path, pr, keys=["observed_natural_action"])[0]["observed_natural_action"]
            for path in (poloidal, toroidal)
        ]
        extra.update(
            closed_test_balance(
                projected,
                pr,
                footprint_lists[1][0],
                u,
                orig["replaced"],
                natural,
                coefficients,
                (extra["ritz_poloidal_V"], extra["ritz_toroidal_V"]),
            )
        )
    write_packet(
        output,
        dict(
            work_changes=changes,
            native_voltage_derivatives_V=tangent_voltage,
            native_observer_V=R @ np.cumsum(X, axis=1),
            original_poloidal_V=native_p,
            native_poloidal_replay_V=np.cumsum(traced[0], axis=1),
            common_poloidal_V=np.cumsum(traced[1], axis=1),
            source_regions=region_edges[0],
            poloidal_voltage_change_by_region_V=np.cumsum(by_region[1] - by_region[0], axis=2),
            measured_ritz_grams=grams,
            ritz_rate=ritz,
            ritz_loaded_residual=residual,
            ritz_voltage_common_P_native_T_V=np.column_stack(ritz_voltage),
            **extra,
        ),
        dict(
            scope=sector_radial_balance.__doc__,
            step_sha256=sm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            mixtures_sha256=km["sha256"],
            terms=[
                "native P replay minus assembled P",
                "common P minus native replay",
                "common T minus native T",
            ],
            fields=km["fields"],
            note="Ritz re-solve only in the measured rate columns; the full residual is retained. No positive bound from the old P is assumed.",
            provenance=pr,
        ),
        source=__file__,
    )


def observe_sector(
    output,
    solved,
    parent,
    coordinates,
    green,
    geographic,
    circuits,
    parent_poloidal,
    parent_toroidal,
    circuit_field,
    *,
    spectra=None,
):
    """Observe the solved rates without using any fitted circuit."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work
    from ribbon_current_work import trial_flux_rows
    from shared_fac_coverage import radial_spectra, source_pattern_map, source_work_rows

    pr = {}
    s, sm = read_arrays(
        solved, pr, keys=["current_coordinates", "span_coefficients", "drives", "sizes"]
    )
    k, km = read_arrays(parent, pr, keys=["current_coordinates"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    j, jm = read_arrays(green, pr, keys=["current_df" if spectra is None else "source_radii"])
    g, gm = read_arrays(
        geographic, pr, keys=["cases", "fixed_drive", "old_source_V", "fine_source_V"]
    )
    f, fm = read_arrays(circuits, pr, keys=["endpoints"])
    p, pm = read_arrays(
        parent_poloidal, pr, keys=["original_patterns", "original_work", "fac_work"]
    )
    t, tm = read_arrays(parent_toroidal, pr, keys=["original_V", "fine_V", "drives"])
    d, dm = read_arrays(circuit_field, pr, keys=["source_dual"])
    assert km["sha256"] == sm["parent_sha256"] == tm["step_sha256"]
    assert sm["green_sha256"] == jm["sha256"] and tm["rule"] == km["rule"]
    assert (
        km["sources_sha256"]
        == pm["sources_sha256"]
        == tm["sources_sha256"]
        == gm["retained_sources_sha256"]
    )
    assert (
        fm["sha256"]
        == pm["footprints_sha256"]
        == tm["footprints_sha256"]
        == dm["footprints_sha256"]
    )
    assert jm["candidate_sha256"] == dm["grid_sha256"] == pm["grid_sha256"]
    assert cm["geometry_sha256"] == gm["geometry_sha256"] == km["geometry_sha256"]
    np.testing.assert_array_equal(t["drives"], s["drives"])
    C, C0, X = s["current_coordinates"], k["current_coordinates"], s["span_coefficients"]
    n = len(p["original_patterns"])
    np.testing.assert_array_equal(C[:, : C0.shape[1]], C0)
    np.testing.assert_array_equal(C[n:, C0.shape[1] :], 0)
    # Observers for the 205-pattern longitude experiment also contain
    # three extra FAC rows; only the unchanged parent FACs are used.
    Rgeo = trial_flux_rows(C, c, g["old_source_V"], g["fine_source_V"][..., : len(C) - n])
    old_p = (
        p["original_work"] @ source_pattern_map(C0[:n], p["original_patterns"])
        + p["fac_work"] @ C0[n:]
    )
    # The shared Green-grid hash above identifies the radial nodes and
    # harmonic order. The weighted dual does not store a second grid.
    if spectra is None:
        new_p = np.einsum("qmi,qmj->ij", d["source_dual"], j["current_df"], optimize=True)
    else:
        expected = dict(
            direction_sha256=sm["sources_sha256"],
            candidate_sha256=dm["grid_sha256"],
            radial_sha256=jm["radial_sha256"],
            source_quadrature=jm["source_quadrature"],
        )
        samples = radial_spectra(spectra, "direction_df", j["source_radii"], expected, pr)
        new_p = source_work_rows(d["source_dual"], samples, C.shape[1] - C0.shape[1])
    RP = fm["voltage_unit"] * np.column_stack((old_p, new_p))
    RT = _signed_work(t["original_V"], physical_directions(C[:n], c)) + t["fine_V"] @ C[n:]
    write_packet(
        output,
        dict(
            sizes=s["sizes"],
            fixed_drive=g["fixed_drive"],
            drives=s["drives"],
            endpoints=f["endpoints"],
            cases=g["cases"],
            poloidal_V=RP @ X,
            toroidal_V=RT @ X,
            # Retain the observation functional itself. Its projection
            # into a trial and its value on a particular rate are
            # different, independently useful physical diagnostics.
            circuit_work=(RP + RT) / fm["voltage_unit"],
            geographic_V=np.einsum("cpi,sid->spcd", Rgeo, X),
        ),
        dict(
            scope=observe_sector.__doc__,
            step_sha256=sm["sha256"],
            footprints_sha256=fm["sha256"],
            geographic_axes="state, case, poloidal/toroidal, drive",
            voltage_unit=fm["voltage_unit"],
            provenance=pr,
        ),
        source=__file__,
    )


def periodic_refinement_rates(work, upper, profiles, orders):
    """Re-solve the same magnetic equations with nested closed currents.

    First allow longitude returns alone; then, at each order, also
    allow every meridional redistribution. All earlier currents and
    their mutual work remain free at every resolution.
    """
    from green_switch_iteration import magnetic_span_step

    n = len(work) - len(profiles)
    limits = np.unique(np.abs(orders))
    trials = []
    for meridional in (False, True):
        for limit in limits:
            selected = (np.abs(orders) <= limit) & (meridional | (profiles == 0))
            keep = np.r_[np.arange(n), n + np.flatnonzero(selected)]
            rates = np.zeros_like(upper)
            rates[keep] = magnetic_span_step(work[np.ix_(keep, keep)], upper[keep])
            trials.append(rates)
    return limits, np.stack(trials).reshape(2, len(limits), *upper.shape)


def refinement_voltages(k, C, c, X, old_rows, fine_rows):
    """Observe re-solved physical currents on the supplied circuits."""
    from current_krylov import physical_directions
    from ribbon_source_observer import current_voltage

    # Anchor the small increments on the actual parent currents; some
    # original coordinates have large, mutually cancelling sheet fields.
    nold = old_rows.shape[-1]
    dx = X - k["span_coefficients"][0]
    old = k["old_physical_currents"][0] + np.stack(
        [physical_directions(C[:nold] @ v, c) for v in dx]
    )
    fine = k["fine_coefficients"][0] + C[nold:] @ dx
    measured = current_voltage(old_rows, old) + current_voltage(fine_rows, fine)
    direct = current_voltage(old_rows, k["old_physical_currents"][[0, -1]]) + current_voltage(
        fine_rows, k["fine_coefficients"][[0, -1]]
    )
    np.testing.assert_allclose(measured[:, :, [0, -1]], direct, rtol=1e-10, atol=5e-8)
    return measured, measured[:, :, [0, -1]] - direct


def band_spaces(size, drives, bands):
    """Tie unreleased longitude bands to one amplitude per drive."""
    from scipy.linalg import block_diag

    parent = size - bands * drives
    for count in range(bands + 1):
        # All unreleased bands share one amplitude per drive. Count
        # zero is the parent space, count one the unsplit response.
        groups = np.zeros((bands, count))
        if count:
            groups[np.arange(bands), np.minimum(np.arange(bands), count - 1)] = 1
        yield block_diag(np.eye(parent), np.kron(groups, np.eye(drives)))


def band_refinement_rates(work, upper, bands):
    """Release one band at a time without dropping higher orders."""
    from green_switch_iteration import magnetic_span_step

    return np.stack(
        [
            A @ magnetic_span_step(A.T @ work @ A, A.T @ upper)
            for A in band_spaces(len(work), upper.shape[1], bands)
        ]
    )


def band_field_response(work, upper, bands, S, refined_action):
    """Resolve the condensed problem and test the full equations.

    S contains the driven parent solutions and each new current with
    its compensating parent response. Only the original field has been
    eliminated exactly. The refined action H' S is measured on *all*
    rows, so the full derivative and the residual outside S are known.
    """
    from green_switch_iteration import magnetic_span_step

    load = S.T @ upper
    base = band_refinement_rates(S.T @ work @ S, load, bands)
    refined = band_refinement_rates(S.T @ refined_action, load, bands)
    derivative, residual_step = [], []
    change = refined_action - work @ S
    for A, x, y in zip(band_spaces(len(work), upper.shape[1], bands), base, refined, strict=True):
        # H dx = -(H' - H)x. Separately return the refined residual
        # through the original inverse; neither is a full H' solve.
        rhs = np.column_stack((change @ x, refined_action @ y + upper))
        dx, residual = np.hsplit(A @ magnetic_span_step(A.T @ work @ A, A.T @ rhs), 2)
        derivative.append(dx)
        residual_step.append(residual)
    return S @ base, S @ refined, np.stack(derivative), np.stack(residual_step)


def unresolved_voltage_ball(poloidal, action, residual, observer, *, tested_residual=None):
    """Enclose the voltage correction outside a tested current space.

    For H = P + T, T positive semidefinite, we know B = H S and
    r = H S y + U, where S.T r = 0. The exact correction z obeys
    B.T z = 0 and z.T P z <= -z.T r. Complete the square in the
    P metric restricted to that null space, then apply the observer.
    The returned centre is in volts. The other two Grams give the
    squared support radius in any site direction q on any drive d:
    (q.T site q) (d.T drive d). No toroidal tail is extrapolated.
    If the tested residual is nonzero, retain the affine condition
    B.T z = -S.T r rather than assuming exact trial stationarity.
    """
    from scipy.linalg import cholesky, qr

    L = cholesky(poloidal, lower=True)
    B = solve_triangular(L, action, lower=True)
    Q, triangular = qr(B, mode="full")
    tests = B.shape[1]
    null = Q[:, tests:]
    R = observer @ solve_triangular(L.T, null)
    load = solve_triangular(L, residual, lower=True)
    g = null.T @ load
    shift, radius = -0.5 * R @ g, 0.25 * g.T @ g
    if tested_residual is not None:
        fixed = Q[:, :tests] @ solve_triangular(triangular[:tests].T, -tested_residual, lower=True)
        shift += observer @ solve_triangular(L.T, fixed)
        mixed = fixed.T @ load
        radius -= fixed.T @ fixed + (mixed + mixed.T) / 2
    return shift, R @ R.T, radius


def family_refinement_rates(work, upper):
    """Test current families alone, together, or tied per drive."""
    from itertools import combinations

    from green_switch_iteration import magnetic_span_step
    from scipy.linalg import block_diag

    drives = upper.shape[1]
    parent = len(work) - 3 * drives
    groups = np.eye(3)
    names = ("smooth", "cell increment", "other increment")
    trials = [("parent", groups[:, :0]), ("tied original response", np.ones((3, 1)))]
    for size in (1, 2, 3):
        for active in combinations(range(3), size):
            trials.append((" + ".join(names[i] for i in active), groups[:, active]))
    rates, counts = [], []
    for _, group in trials:
        basis = block_diag(np.eye(parent), np.kron(group, np.eye(drives)))
        counts.append(basis.shape[1])
        rates.append(basis @ magnetic_span_step(basis.T @ work @ basis, basis.T @ upper))
    return [name for name, _ in trials], counts, np.stack(rates)


def probe_limits(output, step, comparison):
    """Bound the ring error at a prescribed independent probe voltage.

    This diagnostic relaxes only the newly released work equations.
    Its hypothetical minima never set a simulation rate.
    """
    from green_switch_iteration import magnetic_span_step
    from scipy.linalg import solve

    pr = {}
    k, km = read_arrays(step, pr, keys=["poloidal_work", "toroidal_work"])
    a, am = read_arrays(comparison, pr)
    assert am["step_sha256"] == km["sha256"]
    H = k["poloidal_work"] + k["toroidal_work"]
    X, drive = a["span_coefficients"], a["fixed_drive"]
    # Each single-family solve readjusted every parent current. Its
    # drive columns span that family with the parent equations intact.
    single = [
        list(a["groups"]).index(name) for name in ("smooth", "cell increment", "other increment")
    ]
    Z = np.column_stack([X[i] - X[0] for i in single])
    n = Z.shape[1]
    y = solve(Z[-n:], (X[-1, -n:] - X[0, -n:]) @ drive)
    ring, probe = a["field_V"].sum(axis=1), a["geographic_V"].sum(axis=1)
    D, G = [np.column_stack([v[:, i] - v[:, 0] for i in single]) for v in (ring, probe)]
    q, p = ring[:, 0] @ drive, probe[:, 0] @ drive
    target = np.column_stack((p, np.zeros_like(p)))

    # Minimize ||q + D b|| at fixed probe voltage p + g b.
    # In the right singular coordinates the ring norm is Euclidean.
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    if len(s) != n or s[-1] <= max(D.shape) * np.finfo(s.dtype).eps * s[0]:
        raise ValueError("This bound requires the rings to distinguish the released responses.")
    inv = Vt.T / s
    b = -inv @ (U.T @ q)
    gain = np.linalg.norm(G @ inv, axis=1)
    if np.any(gain == 0):
        raise ValueError("A probe is insensitive to all the released currents.")
    ring_min = np.hypot(np.linalg.norm(q + D @ b), (target - (p + G @ b)[:, None]) / gain[:, None])
    # Separately minimize ||delta b||_M from the actual equilibrium y.
    # For a scalar constraint its dual norm is sqrt(g M^-1 g.T).
    M = Z.T @ H @ Z
    dual = -magnetic_span_step(M, G.T)
    gain_M = np.sqrt(np.einsum("ij,ji->i", G, dual))
    rate_change = np.abs(target - (p + G @ y)[:, None]) / gain_M[:, None]
    write_packet(
        output,
        dict(
            cases=a["geographic_cases"],
            fixed_drive=drive,
            target_V=target,
            actual_ring_V=ring[:, -1] @ drive,
            actual_probe_V=probe[:, -1] @ drive,
            minimum_ring_rms_V=ring_min / np.sqrt(len(q)),
            minimum_relative_work_norm=rate_change / np.sqrt(y @ M @ y),
            ring_replay_error_V=q + D @ y - ring[:, -1] @ drive,
            probe_replay_error_V=p + G @ y - probe[:, -1] @ drive,
            parent_work_replay_relative=np.linalg.norm(H[:-n] @ Z) / np.linalg.norm(H @ Z),
            ring_response_singular_values=s,
        ),
        dict(
            scope=probe_limits.__doc__,
            targets=["unchanged parent probe", "zero probe"],
            norm_reference="work norm of the physical parent-to-free rate increment",
            step_sha256=km["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def response_refinement(
    output, step, response, coordinates, observers, *, families=False, geographic=None
):
    """Measure tied and free responses on independent circuits."""
    from ribbon_source_observer import ring_field_rows

    pr = {}
    k, km = read_arrays(step, pr)
    key = "prior_work" if families else "band_ends"
    w, wm = read_arrays(response, pr, keys=[key, "drives", "equation_direction"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert wm["sha256"] == km["response_sha256"] and cm["sha256"] in wm["provenance"].values()
    np.testing.assert_array_equal(k["drives"], w["drives"])
    C, W = k["current_coordinates"], w["equation_direction"]
    H, U = k["poloidal_work"] + k["toroidal_work"], k["upper_work"]
    np.testing.assert_array_equal(C[: len(W), -W.shape[1] :], W)
    if families:
        assert W.shape[1] == 3 * U.shape[1]
        # The last family includes upper-boundary currents: retain U.
        labels, counts, X = family_refinement_rates(H, U)
        selection = dict(current_counts=counts, groups=labels)
    else:
        bands = len(w["band_ends"])
        assert W.shape[1] == bands * U.shape[1]
        np.testing.assert_array_equal(U[-W.shape[1] :], 0)
        X = band_refinement_rates(H, U, bands)
        selection = dict(
            band_ends=w["band_ends"], current_counts=len(H) - np.arange(bands, -1, -1) * U.shape[1]
        )
    fields, replay, longitude = [], [], []
    for path in observers:
        a, am = read_arrays(path, pr)
        np.testing.assert_array_equal(k["drives"], a["drives"])
        if not fields:
            drive = a["fixed_drive"]
        np.testing.assert_array_equal(drive, a["fixed_drive"])
        old, fine = ring_field_rows(km, a, am)
        field, difference = refinement_voltages(k, C, c, X, old[1:], fine[1:])
        fields.append(field)
        replay.append(difference)
        longitude.append(a["apex_longitude_rad"][1:])
    probes = {}
    if geographic is not None:
        g, gm = read_arrays(geographic, pr)
        for key in ("solution_sha256", "sources_sha256", "geometry_sha256"):
            assert gm[key] == km[key]
        np.testing.assert_array_equal(g["drives"], k["drives"])
        np.testing.assert_array_equal(g["fixed_drive"], drive)
        # Unlike each ring's first row, geographic row zero is a
        # named physical probe. Retain every case and its field cutoff.
        V, ref = refinement_voltages(k, C, c, X, g["old_source_V"], g["fine_source_V"])
        probes = dict(
            geographic_cases=g["cases"], geographic_V=V, geographic_parent_and_full_replay_V=ref
        )
    delta = X - X[-1]
    write_packet(
        output,
        dict(
            **selection,
            apex_longitude_rad=np.concatenate(longitude),
            ring_offsets=np.cumsum([0, *map(len, longitude)]),
            fixed_drive=drive,
            drives=k["drives"],
            span_coefficients=X,
            field_V=np.vstack(fields),
            energy_gap_gram=delta.swapaxes(-1, -2) @ H @ delta,
            parent_and_full_replay_V=np.vstack(replay),
            **probes,
        ),
        dict(
            scope=response_refinement.__doc__,
            step_sha256=km["sha256"],
            response_sha256=wm["sha256"],
            components=["poloidal", "toroidal"],
            provenance=pr,
        ),
        source=__file__,
    )


def periodic_refinement(output, step, equations, response, coordinates, observer):
    """Measure the same physical fluxes on nested current spaces."""
    from ribbon_source_observer import ring_field_rows
    from shared_fac_coverage import trial_coordinates

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "drives",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "span_coefficients",
            "old_physical_currents",
            "fine_coefficients",
        ],
    )
    w, wm = read_arrays(response, pr, keys=["profiles", "signed_order", "density_gram"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert wm["geometry_sha256"] == cm["geometry_sha256"] == km["geometry_sha256"]
    assert cm["sha256"] in wm["provenance"].values()
    C, _ = trial_coordinates(km, equations, pr, response)
    a, am = read_arrays(observer, pr)
    np.testing.assert_array_equal(k["drives"], a["drives"])
    old_rows, fine_rows = ring_field_rows(km, a, am)
    H, U = k["poloidal_work"] + k["toroidal_work"], k["upper_work"]
    limits, rates = periodic_refinement_rates(H, U, w["profiles"], w["signed_order"])
    X = rates.reshape(-1, *U.shape)
    measured, replay = refinement_voltages(k, C, c, X, old_rows[1:], fine_rows[1:])
    # This norm includes omitted coarse equations. It vanishes when
    # all are solved; there is no such guarantee for the measured flux.
    r = wm["voltage_unit"] * (U + H @ rates)[..., -len(w["profiles"]) :, :]
    flat = np.moveaxis(r, -2, 0).reshape(len(w["profiles"]), -1)
    dual = solve_triangular(np.linalg.cholesky(w["density_gram"]), flat, lower=True)
    dual = np.moveaxis(dual.reshape(len(flat), *r.shape[:2], r.shape[-1]), 0, -2)
    error = rates - k["span_coefficients"][-1]
    write_packet(
        output,
        dict(
            max_order=limits,
            apex_longitude_rad=a["apex_longitude_rad"][1:],
            drives=k["drives"],
            fixed_drive=a["fixed_drive"],
            span_coefficients=rates,
            field_V=measured.reshape(*measured.shape[:2], *rates.shape[:2], U.shape[-1]),
            density_work_gram=dual.swapaxes(-1, -2) @ dual,
            energy_gap_gram=error.swapaxes(-1, -2) @ H @ error,
            parent_and_full_replay_V=replay,
        ),
        dict(
            scope=periodic_refinement.__doc__,
            step_sha256=km["sha256"],
            response_sha256=wm["sha256"],
            observer_sha256=am["sha256"],
            families=["longitude returns only", "returns and all meridional profiles"],
            components=["poloidal", "toroidal"],
            provenance=pr,
        ),
        source=__file__,
    )


def sources(output, solution, step, pairs):
    """Record the raw FACs and their balanced coarse companions."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    k, km = read_arrays(step, pr, keys=["drives"])
    y, ym = read_arrays(pairs, pr, keys=["fine_currents", "apex_edges", "drives"])
    coords, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["replaced", "old_indices"]
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (pm, km, ym, cm))
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert km["sha256"] == ym["step_sha256"] and km["sources_sha256"] == ym["retained_FACs_sha256"]
    assert pm["sha256"] == sm["baseline_sha256"]
    np.testing.assert_array_equal(k["drives"], y["drives"])
    np.testing.assert_array_equal(coords["old_indices"], s["old_indices"])
    raw = y["fine_currents"][..., ym["retained_FAC_count"] :]
    coarse, fine = np.asarray(sm["apex_edges"]), y["apex_edges"]
    coeff, companion = split_balanced_density(coarse, fine, raw)
    rates = meridional_current_rates(
        np.asarray(pm["coarse_edges"]), pm["order"], s["old_indices"], sm["old_count"], coeff
    )
    # The compensated sheet coordinates do not participate: these
    # rates have the same values in physical and equation coordinates.
    np.testing.assert_array_equal(rates[coords["replaced"]], 0.0)
    # Audit the complete coarse family (including its longitude
    # return), not merely the subspace used in the subtraction.
    u, du = panel_rule(fine, 12)
    weight = np.sqrt(du)
    U = spline_meridional_transport(u, 0, fine, 0)[1]
    C = spline_meridional_transport(u, 0, coarse, 0)[1]
    w = longitude_transport(u, 0, 1)[1][:, 0]
    modes = raw.shape[1]
    phase_norm = np.sqrt(np.r_[2 * np.pi, np.full(modes - 1, np.pi)])[None, :, None]
    grams = []
    coarse_grams = []
    for A in (raw, raw - companion):
        val = (weight[:, None] * (U @ A.reshape(len(A), -1))).reshape(len(u), *A.shape[1:])
        projection = np.zeros_like(val)
        for phase, M in ((slice(0, 1), C), (slice(1, None), np.column_stack((w, C)))):
            Q = np.linalg.qr(weight[:, None] * M, mode="reduced")[0]
            projection[:, phase] = (Q @ (Q.T @ val[:, phase].reshape(len(u), -1))).reshape(
                val[:, phase].shape
            )
        full = (val * phase_norm).reshape(-1, A.shape[-1])
        broad = (projection * phase_norm).reshape(full.shape)
        grams.append(full.T @ full)
        coarse_grams.append(broad.T @ broad)
    write_packet(
        output,
        dict(
            drives=k["drives"],
            apex_edges=fine,
            fine_currents=np.concatenate((raw, companion), axis=-1),
            equation_direction=rates,
            physical_direction=rates,
            coarse_meridional_coefficients=coeff,
            density_gram=grams,
            coarse_density_gram=coarse_grams,
        ),
        dict(
            scope=sources.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=ym["candidate_sha256"],
            pairs_sha256=ym["sha256"],
            step_sha256=km["sha256"],
            units="FAC density per du dv",
            columns="raw added patterns, then their balanced coarse projections",
            gram_order=["raw", "raw minus coarse companion"],
            provenance=pr,
        ),
        source=__file__,
    )


def shell_fields(output, sources, step, radial, *, interval, field_panels=None):
    """Integrate raw and companion fields on the solved shell mesh."""
    from apex_height_work import height_shell_load
    from closed_footprint_work import toroidal_test_load
    from localized_cap_currents import cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from shared_switch_work import shell_work
    from shell_current import shell_current_source

    pr = {}
    a, am = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    k, km = read_arrays(step, pr, keys=["paths"])
    b, bm = read_arrays(radial, pr, keys=["radii", "weights"])
    traces, tm = read_arrays(
        step.parent / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, _, gh = physical_current_sources(step.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (am, km, bm, tm))
    assert am["step_sha256"] == km["sha256"] and km["radial_sha256"] == bm["sha256"]
    rule = list(km["rule"])
    if field_panels is not None:
        rule[0] = field_panels
    A = a["fine_currents"]
    edges = a["apex_edges"]
    ends = traces["endpoints"][[traces["paths"].tolist().index(i) for i in k["paths"]]].reshape(
        -1, 4
    )
    moments = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in ends]
    )
    lo, hi = interval
    if not 0 <= lo < hi <= len(b["radii"]):
        raise ValueError("Choose a nonempty range of physical shells.")
    n = A.shape[-1]
    work = np.zeros((n, n))
    volume = np.zeros_like(work)
    flux = np.zeros((len(ends) // 2, n))
    for i in range(lo, hi):
        r, dw = b["radii"][i], b["weights"][i]
        form = shell_current_source(geo, native, r, rule).form
        J = height_shell_load(
            form,
            r,
            edges,
            lambda u: spline_meridional_transport(u, 0, edges, 0)[1],
            (A.shape[1] - 1) // 2,
            rule[-1],
            A,
        )
        _, T, V, L = shell_work(form, J, toroidal_test_load(form, r, ends, moments, rule[-1]))
        work += dw * T
        volume += dw * V
        flux += dw * L
    write_packet(
        output,
        dict(indices=np.arange(lo, hi), work=work, volume_work=volume, perimeter_work=flux),
        dict(
            scope=shell_fields.__doc__,
            sources_sha256=am["sha256"],
            radial_sha256=bm["sha256"],
            total_shells=len(b["radii"]),
            rule=rule,
            geometry_sha256=gh,
            provenance=pr,
        ),
        source=__file__,
    )


def source_replay(output, solution, step, sources, grid, green, *, radii):
    """Measure the same current through both source representations.

    The old equations use original FAC and sheet coordinates. The new
    self-work uses splines on the finer knots. Both must generate the
    same poloidal source moments and toroidal shell loads, not just the
    same density at the boundary.
    """
    from apex_height_work import height_shell_load, nested_switch_load
    from grazing_current_trials import full_trial
    from kompe import SHBasis
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from poloidal_current_spectrum import current_spectrum
    from regular_cap_enrichment import parent_cap_sources
    from shell_current import shell_current_source

    folder, pr = solution.parent, {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    _, km = read_arrays(step, pr, keys=[])
    w, wm = read_arrays(sources, pr, keys=["physical_direction", "fine_currents", "apex_edges"])
    g, gm = read_arrays(green, pr, keys=["source_radii", "current_df"])
    harmonics, hm = read_arrays(grid, pr, keys=["degree", "order", "source_radii"])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, km, wm, gm))
    assert sm["sha256"] == km["solution_sha256"] == wm["solution_sha256"] == gm["solution_sha256"]
    assert pm["sha256"] == sm["baseline_sha256"] and wm["step_sha256"] == km["sha256"]
    assert wm["sha256"] == gm["directions_sha256"] and hm["sha256"] == gm["candidate_sha256"]
    np.testing.assert_array_equal(harmonics["source_radii"], g["source_radii"])
    L = int(max(harmonics["degree"]))
    basis = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(basis.n, harmonics["degree"])
    np.testing.assert_array_equal(basis.m, harmonics["order"])
    W = w["physical_direction"]
    A = w["fine_currents"][..., W.shape[1] :]
    original_df = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, W)
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, pm["order"])
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    ids = s["old_indices"]
    inherited = np.zeros((ids[-1] + 1, W.shape[1]))
    inherited[ids] = W[: len(ids)]
    parent = np.asarray(pm["coarse_edges"])
    coarse, _, _, density = height_profiles(parent)
    rule, fine = km["rule"], w["apex_edges"]
    count = pm["longitude_count"]
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, rule[1], 0)[:, :, 0]
    order = (A.shape[1] - 1) // 2
    nodes = g["source_radii"]
    take = [int(np.argmin(abs(nodes - r))) for r in radii]
    relative = []
    for i in take:
        r = nodes[i]
        src = shell_current_source(geo, full, r, rule)
        old_T = nested_switch_load(
            src,
            r,
            rule[-1],
            tubes,
            cap,
            parent,
            coarse,
            density,
            angular,
            pm["column_cell"],
            ids,
            inherited,
            W,
            sm["old_count"],
            pm["order"],
            order,
        )
        new_T = height_shell_load(
            src.form,
            r,
            fine,
            lambda u: spline_meridional_transport(u, 0, fine, 0)[1],
            order,
            rule[-1],
            A,
        )
        errors = []
        for old, new in (
            (original_df(basis, r), g["current_df"][i, :, W.shape[1] :]),
            (old_T, new_T),
        ):
            old, new = (v.reshape(-1, W.shape[1]) for v in (old, new))
            errors.append(np.linalg.norm(old - new, axis=0) / np.linalg.norm(new, axis=0))
        relative.append(errors)
    write_packet(
        output,
        dict(radii=nodes[take], relative_source_difference=relative),
        dict(
            scope=source_replay.__doc__,
            geometry_sha256=gh,
            step_sha256=km["sha256"],
            sources_sha256=wm["sha256"],
            axes="physical radius, poloidal/toroidal, companion",
            rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def work_balance(output, step, equations, sources, circuits):
    """Test the broad and fine parts of a raw FAC independently.

    The whole raw test is broad + fine. Zero work on their sum is
    not zero work on either part. Pair both residuals with the newly
    solved FAC rates. The magnetic norm squared of the actual change
    gives the same positive work scale for every signed comparison.
    """
    from green_switch_iteration import _signed_work
    from scipy.linalg import eigvalsh

    pr = {}
    k, km = read_arrays(
        step, pr, keys=["fine_coefficients", "span_coefficients", "poloidal_work", "toroidal_work"]
    )
    a, am = read_arrays(equations, pr, keys=["current_equation_residual"])
    w, wm = read_arrays(sources, pr, keys=["equation_direction"])
    c, cm = read_arrays(circuits, pr, keys=["fixed_drive"])
    assert am["step_sha256"] == km["sha256"] == cm["step_sha256"]
    assert wm["step_sha256"] == km["step_sha256"] and wm["pairs_sha256"] == km["sources_sha256"]
    W = w["equation_direction"]
    n = W.shape[1]
    X = k["span_coefficients"][[0, -1]]
    dx = X[1] - X[0]
    z = k["fine_coefficients"][-1, -n:]
    np.testing.assert_array_equal(k["fine_coefficients"][0, -n:], 0)
    change = dx.T @ (k["poloidal_work"] + k["toroidal_work"]) @ dx
    residual = a["current_equation_residual"][[0, -1]]
    raw = residual[:, -n:]
    coarse = np.stack([_signed_work(W.T, r[: len(W)]) for r in residual])
    by_part = np.stack((raw, coarse, raw - coarse), axis=1)
    work = z.T @ by_part
    drive = c["fixed_drive"]
    ranges = [
        [eigvalsh((B + B.T) / 2, (change + change.T) / 2)[[0, -1]] for B in state]
        for state in work
    ]
    write_packet(
        output,
        dict(
            fixed_drive=drive,
            separate_residual=by_part,
            signed_work=work,
            magnetic_change=change,
            previous_raw_work_plus_change=work[0, 0] + change,
            signed_work_fraction=(drive @ work @ drive) / (drive @ change @ drive),
            span_signed_work_fraction_range=ranges,
        ),
        dict(
            scope=work_balance.__doc__,
            step_sha256=km["sha256"],
            equations_sha256=am["sha256"],
            sources_sha256=wm["sha256"],
            states=["previous free solution", "raw finer FACs free"],
            source_groups=["raw", "balanced coarse companion", "fine remainder"],
            provenance=pr,
        ),
        source=__file__,
    )


def attribution(output, step, observer, sources, green, *, split_states=None):
    """Split the observed raw FAC field at its actual solved rate."""
    from green_switch_iteration import _signed_work

    pr = {}
    k, km = read_arrays(step, pr, keys=["fine_coefficients", "drives"])
    a, am = read_arrays(
        observer, pr, keys=["old_source_V", "fine_source_V", "cases", "drives", "fixed_drive"]
    )
    w, wm = read_arrays(sources, pr, keys=["physical_direction"])
    g, gm = read_arrays(green, pr, keys=["source_work", "volume_work"])
    assert km["sources_sha256"] == am["sources_sha256"] == wm["pairs_sha256"]
    assert km["step_sha256"] == wm["step_sha256"] and gm["directions_sha256"] == wm["sha256"]
    np.testing.assert_array_equal(k["drives"], a["drives"])
    W = w["physical_direction"]
    n = W.shape[1]
    z = (k["fine_coefficients"][-1] - k["fine_coefficients"][0])[-n:]
    raw = a["fine_source_V"][..., -n:]
    broad = _signed_work(a["old_source_V"].reshape(-1, len(W)), W).reshape(raw.shape)
    volts = np.stack((raw, broad, raw - broad)) @ z

    # Integral of B_i · B_j on the same physical Green field; include
    # the signed mutual work, not just the two positive self terms.
    zero = np.zeros_like(z)
    rates = np.stack((np.vstack((z, zero)), np.vstack((zero, z)), np.vstack((z, -z))))
    G = g["source_work"].sum(axis=0)
    changes = {}
    if split_states is not None:
        # Observe the change from each solve's own common parent, not
        # the new fields at amplitudes taken from a different solve.
        roles = []
        for i, path in enumerate((step, *split_states)):
            v, vm = read_arrays(
                path, pr, keys=["old_physical_currents", "fine_coefficients", "span_coefficients"]
            )
            assert (
                vm["step_sha256"] == km["step_sha256"]
                and vm["sources_sha256"] == km["sources_sha256"]
            )
            dz = v["fine_coefficients"][-1] - v["fine_coefficients"][0]
            rate = dz[-n:]
            companion = (np.zeros_like(rate), -rate, v["span_coefficients"][-1, -n:])[i]
            dx = v["old_physical_currents"][-1] - v["old_physical_currents"][0] - W @ companion
            # The old-current block already includes an explicitly
            # released companion. Count it once, in the broad term.
            role = [
                _signed_work(a["old_source_V"].reshape(-1, len(W)), dx).reshape(
                    *raw.shape[:2], -1
                ),
                a["fine_source_V"][..., :-n] @ dz[:-n],
                broad @ (rate + companion),
                (raw - broad) @ rate,
            ]
            roles.append(role)
        changes["change_by_source_V"] = np.stack(roles)
    write_packet(
        output,
        dict(
            cases=a["cases"],
            fixed_drive=a["fixed_drive"],
            selected_rates=z,
            components_V=volts,
            fixed_drive_V=volts.sum(axis=2) @ a["fixed_drive"],
            poloidal_work=np.einsum("iad,ab,jbf->ijdf", rates, G, rates, optimize=True),
            poloidal_volume_difference=g["volume_work"].sum(axis=0) - G,
            **changes,
        ),
        dict(
            scope=attribution.__doc__,
            step_sha256=km["sha256"],
            observer_sha256=am["sha256"],
            sources_sha256=wm["sha256"],
            source_groups=["raw added FACs", "coarse companions", "balanced difference"],
            voltage_axes="source group, circuit, poloidal/toroidal, drive",
            change_axes="raw/balanced/joint solve, old response/retained FAC/net broad/fine, circuit, poloidal/toroidal, drive",
            provenance=pr,
        ),
        source=__file__,
    )


def solve(
    balanced_output, joint_output, solution, step, equations, raw_solve, sources, green, shells
):
    """Free the balanced FAC alone, then its broad companion too."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work, magnetic_span_step

    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    coord, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
    )
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "drives",
            "upper_work",
            "poloidal_work",
            "toroidal_work",
            "old_toroidal_action",
            "paths",
            "basis_poloidal_V",
            "basis_toroidal_V",
            "span_coefficients",
            "old_physical_currents",
        ],
    )
    a, am = read_arrays(
        equations, pr, keys=["current_coordinates", "poloidal_current_action", "applied"]
    )
    z, zm = read_arrays(
        raw_solve, pr, keys=["poloidal_cross_work", "toroidal_cross_work", "span_coefficients"]
    )
    w, wm = read_arrays(sources, pr, keys=["equation_direction", "drives"])
    g, gm = read_arrays(green, pr, keys=["source_work", "volume_work", "perimeter_work", "paths"])
    assert km["sha256"] == am["step_sha256"] == wm["step_sha256"] == zm["step_sha256"]
    assert wm["pairs_sha256"] == zm["sources_sha256"] and wm["sha256"] == gm["directions_sha256"]
    assert gm["candidate_sha256"] == wm["candidate_sha256"] == am["candidate_sha256"]
    assert km["solution_sha256"] == sm["sha256"] == wm["solution_sha256"] == gm["solution_sha256"]
    assert sm["geometry_sha256"] == cm["geometry_sha256"] == wm["geometry_sha256"]
    np.testing.assert_array_equal(g["paths"], k["paths"])
    np.testing.assert_array_equal(k["drives"], w["drives"])
    T = 0
    volume = 0
    perimeter = 0
    indices = []
    counts = set()
    for part in shells:
        t, tm = read_arrays(part, pr, keys=["indices", "work", "volume_work", "perimeter_work"])
        assert tm["sources_sha256"] == wm["sha256"] and tm["radial_sha256"] == km["radial_sha256"]
        assert tm["rule"] == km["rule"]
        indices.extend(t["indices"])
        counts.add(tm["total_shells"])
        T += t["work"]
        volume += t["volume_work"]
        perimeter += t["perimeter_work"]
    if len(counts) != 1 or sorted(indices) != list(range(counts.pop())):
        raise ValueError("Cover every physical shell exactly once.")
    W = w["equation_direction"]
    nold, n = W.shape
    C0 = a["current_coordinates"]
    nret = C0.shape[1]
    x0 = k["span_coefficients"][-1]
    # Raw FAC cross work was integrated in both components. Its broad
    # companion is an actual original current, so all its cross terms
    # with the retained fields are already in the individual equations.
    Pcross = np.column_stack(
        (z["poloidal_cross_work"], _signed_work(W.T, a["poloidal_current_action"][:nold]).T)
    )
    Tcross = np.column_stack(
        (z["toroidal_cross_work"], _signed_work(W.T, k["old_toroidal_action"]).T)
    )
    gp = g["source_work"].sum(0)
    P = np.block([[k["poloidal_work"], Pcross], [Pcross.T, gp]])
    Ht = np.block([[k["toroidal_work"], Tcross], [Tcross.T, T]])
    upper = np.vstack(
        (k["upper_work"], np.zeros((n, x0.shape[1])), _signed_work(W.T, a["applied"][:nold]))
    )
    C = np.pad(C0, ((0, n), (0, 2 * n)))
    C[-n:, nret : nret + n] = np.eye(n)
    C[:nold, nret + n :] = W
    unit = sm["voltage_unit"]
    lp = np.column_stack((k["basis_poloidal_V"], unit * g["perimeter_work"]))
    lt = np.column_stack((k["basis_toroidal_V"], unit * perimeter))
    axes = np.eye(nret + 2 * n)
    raw = axes[:, : nret + n]
    raw_x = magnetic_span_step(raw.T @ (P + Ht) @ raw, raw.T @ upper)
    replay = raw_x - z["span_coefficients"][-1]
    # Only the trial columns change. All mutual work, boundary driving
    # and independently measured perimeter rows transform with them.
    balanced = np.column_stack((axes[:, :nret], axes[:, nret : nret + n] - axes[:, nret + n :]))
    for out, Z, label in (
        (balanced_output, balanced, "balanced fine FAC"),
        (joint_output, axes, "raw FAC and broad companion free"),
    ):
        p, t, load = Z.T @ P @ Z, Z.T @ Ht @ Z, Z.T @ upper
        cc = C @ Z
        previous = np.pad(x0, ((0, Z.shape[1] - nret), (0, 0)))
        X = np.stack((previous, magnetic_span_step(p + t, load)))
        original = np.stack(
            [
                k["old_physical_currents"][-1]
                + physical_directions(cc[:nold] @ (v - previous), coord)
                for v in X
            ]
        )
        write_packet(
            out,
            dict(
                drives=k["drives"],
                paths=k["paths"],
                current_coordinates=cc,
                span_coefficients=X,
                old_physical_currents=original,
                fine_coefficients=cc[nold:] @ X,
                poloidal_work=p,
                toroidal_work=t,
                upper_work=load,
                basis_poloidal_V=lp @ Z,
                basis_toroidal_V=lt @ Z,
                native_poloidal_V=(lp @ Z) @ X,
                native_toroidal_V=(lt @ Z) @ X,
                magnetic_work=X.swapaxes(1, 2) @ (p + t) @ X,
                projected_equations=load + (p + t) @ X,
                raw_amplitude_replay=replay,
                new_poloidal_volume_difference=g["volume_work"].sum(0) - gp,
                new_toroidal_volume_difference=volume - T,
                companion_upper_work=upper[-n:],
            ),
            dict(
                scope=solve.__doc__,
                geometry_sha256=sm["geometry_sha256"],
                solution_sha256=sm["sha256"],
                step_sha256=km["sha256"],
                candidate_sha256=am["candidate_sha256"],
                sources_sha256=zm["sources_sha256"],
                preparation_sha256=km["preparation_sha256"],
                radial_sha256=km["radial_sha256"],
                rule=km["rule"],
                trial_order=["previous free solution", label],
                provenance=pr.copy(),
            ),
            source=__file__,
        )


def joint_check(output, raw, equations, sources, balanced, joint):
    """Predict the split solutions from the original current equations.

    Use the physically integrated companion self-work from the joint
    solve, but measure every other companion row from the old tests.
    Eliminating the 90 raw amplitudes leaves just three unknowns.
    """
    from green_switch_iteration import _signed_work, magnetic_span_step

    pr = {}
    k, km = read_arrays(
        raw,
        pr,
        keys=[
            "span_coefficients",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "old_toroidal_action",
        ],
    )
    a, am = read_arrays(
        equations, pr, keys=["poloidal_current_action", "current_equation_residual", "applied"]
    )
    w, wm = read_arrays(sources, pr, keys=["equation_direction"])
    b, bm = read_arrays(balanced, pr, keys=["span_coefficients"])
    j, jm = read_arrays(joint, pr, keys=["poloidal_work", "toroidal_work", "span_coefficients"])
    assert am["step_sha256"] == km["sha256"]
    assert km["step_sha256"] == bm["step_sha256"] == jm["step_sha256"] == wm["step_sha256"]
    assert (
        km["sources_sha256"] == bm["sources_sha256"] == jm["sources_sha256"] == wm["pairs_sha256"]
    )
    W = w["equation_direction"]
    n = W.shape[1]
    xp = k["span_coefficients"][-1]
    m = len(xp)
    P, T = k["poloidal_work"], k["toroidal_work"]
    Bp = _signed_work(W.T, a["poloidal_current_action"][: len(W)]).T
    Bt = _signed_work(W.T, k["old_toroidal_action"]).T
    B = Bp + Bt
    H = P + T
    C = (j["poloidal_work"] + j["toroidal_work"])[m:, m:]
    response = -magnetic_span_step(H, B)  # H @ response = B in energy-scaled coordinates
    S = C - B.T @ response
    r = _signed_work(W.T, a["current_equation_residual"][-1, : len(W)])
    v = magnetic_span_step(S, r)
    predicted = np.vstack((xp - response @ v, v))

    # In the balanced trial the companion amplitude is minus the raw
    # amplitude. In the joint trial it is an independent unknown.
    xb = b["span_coefficients"][-1]
    xj = j["span_coefficients"][-1]
    full_gram = np.block([[H, B], [B.T, C]])
    f = np.vstack((k["upper_work"], _signed_work(W.T, a["applied"][: len(W)])))
    residuals = []
    for x in (np.pad(xp, ((0, n), (0, 0))), np.vstack((xb, -xb[-n:])), xj):
        residual = f + full_gram @ x
        raw_work, broad_work = residual[m - n : m], residual[m:]
        residuals.append([raw_work, broad_work, raw_work - broad_work])
    dx = xj - np.pad(xp, ((0, n), (0, 0)))
    # Compare the force and magnetic work at the same fine amplitude,
    # after the retained currents have equilibrated. This is not the
    # nearly-zero residual of either of the new free solutions.
    start = m - n
    old = full_gram[:start, :start]
    cross = full_gram[:start, start:]
    self_work = full_gram[start:, start:]
    relaxed = self_work + cross.T @ magnetic_span_step(old, cross)
    force = f[start:] + cross.T @ b["span_coefficients"][0, :start]
    raw_columns = np.vstack((np.eye(n), np.zeros((n, n))))
    fine_columns = np.vstack((np.eye(n), -np.eye(n)))
    trial = (raw_columns, fine_columns)
    write_packet(
        output,
        dict(
            separate_residual=residuals,
            schur=S,
            independent_companion_work=r,
            predicted_joint_rates=predicted,
            joint_rate_difference=predicted - xj,
            poloidal_mutual_difference=Bp - j["poloidal_work"][:m, m:],
            toroidal_mutual_difference=Bt - j["toroidal_work"][:m, m:],
            independent_equation_replay=r - (f[m:] + B.T @ xp),
            released_companion_work=v.T @ S @ v,
            full_rate_change_work=dx.T @ full_gram @ dx,
            raw_fine_force=np.stack([Z.T @ force for Z in trial]),
            raw_fine_self_work=np.stack([Z.T @ self_work @ Z for Z in trial]),
            raw_fine_relaxed_work=np.stack([Z.T @ relaxed @ Z for Z in trial]),
            new_raw_amplitudes=np.stack((xp[-n:], xb[-n:], xj[start:m])),
        ),
        dict(
            scope=joint_check.__doc__,
            step_sha256=km["sha256"],
            sources_sha256=wm["sha256"],
            equations_sha256=am["sha256"],
            joint_sha256=jm["sha256"],
            balanced_sha256=bm["sha256"],
            states=["raw free", "balanced fine free", "raw and companion free"],
            test_currents=["raw FAC", "broad companion", "fine remainder"],
            provenance=pr,
        ),
        source=__file__,
    )


def field_energy(
    output, sources, balanced, circuits, native_green, refined_green, native_shells, refined_shells
):
    """Measure the field-resolution error in fine-FAC inductance.

    Integrate the raw and broad fields first; subtract them bilinearly
    to retain mutual work. This measures the fine self block only, not
    its mutual work with the rest of the solved currents.
    """
    from scipy.linalg import eigvalsh

    pr = {}
    w, wm = read_arrays(sources, pr, keys=["physical_direction"])
    b, bm = read_arrays(balanced, pr, keys=["fine_coefficients", "poloidal_work", "toroidal_work"])
    d, dm = read_arrays(circuits, pr, keys=["fixed_drive"])
    p, pm = read_arrays(native_green, pr, keys=["source_work", "volume_work"])
    h, hm = read_arrays(refined_green, pr, keys=["source_work", "volume_work"])
    assert wm["pairs_sha256"] == bm["sources_sha256"] and dm["step_sha256"] == bm["sha256"]
    assert wm["step_sha256"] == bm["step_sha256"]
    assert wm["sha256"] == pm["directions_sha256"] == hm["directions_sha256"]
    assert pm["candidate_sha256"] == hm["candidate_sha256"] == wm["candidate_sha256"]
    assert pm["source_quadrature"] == hm["source_quadrature"]
    n = w["physical_direction"].shape[1]
    U = np.vstack((np.eye(n), -np.eye(n)))  # fine FAC = raw minus broad
    Z = b["fine_coefficients"][-1, -n:] @ d["fixed_drive"]
    native, high = len(p["source_work"]), len(h["source_work"])
    if high <= native or hm["native_degree"] != native:
        raise ValueError("Compare a higher geographic degree to the solved degree.")
    degrees = [native, (native + high) // 2, high]
    pair_P = np.stack([h["source_work"][:ell].sum(0) for ell in degrees])
    P = U.T @ pair_P @ U
    P0 = U.T @ p["source_work"].sum(0) @ U
    toroidal, volume, meshes, shell_counts = [], [], [], []
    for directory in (native_shells, refined_shells):
        seen, rule, total = [], set(), set()
        work = np.zeros((2 * n, 2 * n))
        field = np.zeros_like(work)
        for part in sorted(directory.glob("s*.npz")):
            a, am = read_arrays(part, pr, keys=["indices", "work", "volume_work"])
            assert (
                am["sources_sha256"] == wm["sha256"] and am["radial_sha256"] == bm["radial_sha256"]
            )
            seen.extend(a["indices"])
            rule.add(tuple(am["rule"]))
            total.add(am["total_shells"])
            work += a["work"]
            field += a["volume_work"]
        if len(total) != 1 or sorted(seen) != list(range(total.pop())) or len(rule) != 1:
            raise ValueError("Cover every shell exactly once at one field resolution.")
        shell_counts.append(len(seen))
        meshes.append(rule.pop())
        toroidal.append(work)
        volume.append(U.T @ field @ U)
    if (
        shell_counts[0] != shell_counts[1]
        or list(meshes[0]) != bm["rule"]
        or meshes[0][1:] != meshes[1][1:]
        or meshes[1][0] <= meshes[0][0]
    ):
        raise ValueError("Refine only the meridional field mesh.")
    pair_T = np.stack(toroidal)
    T = U.T @ pair_T @ U
    total = P[:, None] + T
    old = P0 + T[0]
    ratios = np.stack([[eigvalsh((v + v.T) / 2, (old + old.T) / 2) for v in row] for row in total])
    write_packet(
        output,
        dict(
            degree=degrees,
            shell_intervals=[rule[0] for rule in meshes],
            fixed_rates=Z,
            pair_poloidal_work=pair_P,
            pair_toroidal_work=pair_T,
            fine_poloidal_work=P,
            fine_toroidal_work=T,
            span_total_work_ratio=ratios,
            fixed_total_work_ratio=(Z @ total @ Z) / (Z @ old @ Z),
            native_poloidal_by_degree_replay=U.T
            @ (h["source_work"][:native] - p["source_work"])
            @ U,
            solved_fine_block_replay=np.stack(
                (P0 - b["poloidal_work"][-n:, -n:], T[0] - b["toroidal_work"][-n:, -n:])
            ),
            poloidal_volume_difference=U.T @ (h["volume_work"] - h["source_work"]).sum(0) @ U,
            toroidal_volume_difference=volume - T,
        ),
        dict(
            scope=field_energy.__doc__,
            sources_sha256=wm["sha256"],
            balanced_sha256=bm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def fac_block_sensitivity(output, joint, refinement, observer, coordinates, circuits):
    """Vary just the measured FAC block; allow all rates to readjust.

    The magnetic work against the parent field remains fixed. This
    separates the effect of FAC self and mutual work; it is not a
    physical re-solve at the higher field resolution.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work, magnetic_span_step
    from scipy.linalg import eigvalsh

    pr = {}
    k, km = read_arrays(
        joint,
        pr,
        keys=[
            "current_coordinates",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "span_coefficients",
        ],
    )
    g, gm = read_arrays(refinement, pr, keys=["pair_poloidal_work", "pair_toroidal_work"])
    c, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    o, om = read_arrays(
        observer, pr, keys=["cases", "fixed_drive", "old_source_V", "fine_source_V"]
    )
    v, vm = read_arrays(circuits, pr, keys=["cases", "fixed_drive", "total_V"])
    assert vm["observer_sha256"] == om["sha256"] and vm["step_sha256"] == km["sha256"]
    assert km["geometry_sha256"] == cm["geometry_sha256"] == om["geometry_sha256"]
    assert km["sources_sha256"] == om["sources_sha256"]
    assert (
        cm["sha256"] in km["provenance"].values()
        and gm["sources_sha256"] in km["provenance"].values()
    )
    np.testing.assert_array_equal(o["cases"], v["cases"])
    np.testing.assert_array_equal(o["fixed_drive"], v["fixed_drive"])

    P, T, U = (k[key] for key in ("poloidal_work", "toroidal_work", "upper_work"))
    H = P + T
    p, t = g["pair_poloidal_work"], g["pair_toroidal_work"]
    width = len(t[0])  # raw currents followed by their broad companions
    np.testing.assert_allclose(p[0], P[-width:, -width:], rtol=2e-11, atol=0)
    np.testing.assert_allclose(t[0], T[-width:, -width:], rtol=2e-11, atol=0)
    changes = np.stack(
        (np.zeros_like(t[0]), p[-1] - p[0], t[-1] - t[0], p[-1] - p[0] + t[-1] - t[0])
    )
    old, new = slice(None, -width), slice(-width, None)
    parent_rate = k["span_coefficients"][0, old]
    response = magnetic_span_step(H[old, old], H[old, new])
    S = H[new, new] + H[new, old] @ response
    force = U[new] + H[new, old] @ parent_rate
    C = k["current_coordinates"]
    nold = o["old_source_V"].shape[-1]
    L = (
        _signed_work(o["old_source_V"].sum(1), physical_directions(C[:nold], c))
        + o["fine_source_V"].sum(1) @ C[nold:]
    )
    readout = L[:, new] + L[:, old] @ response
    eye = np.eye(width // 2)
    voltage, stiffness = [], []
    for Z in (np.vstack((eye, np.zeros_like(eye))), np.vstack((eye, -eye)), np.eye(width)):
        H0 = Z.T @ S @ Z
        values, bounds = [], []
        for change in changes:
            delta = Z.T @ change @ Z
            z = magnetic_span_step(H0 + delta, Z.T @ force)
            values.append(v["total_V"][0] + readout @ Z @ z)
            bounds.append(eigvalsh((delta + delta.T) / 2, (H0 + H0.T) / 2)[[0, -1]])
        voltage.append(values)
        stiffness.append(bounds)
    voltage = np.array(voltage)
    write_packet(
        output,
        dict(
            cases=o["cases"],
            fixed_drive=o["fixed_drive"],
            voltage_V=voltage,
            fixed_drive_V=voltage @ o["fixed_drive"],
            relative_stiffness_change=stiffness,
            joint_native_replay_V=voltage[-1, 0] - v["total_V"][-1],
        ),
        dict(
            scope=fac_block_sensitivity.__doc__,
            trial=["raw", "balanced", "joint"],
            changed=["none", "poloidal", "toroidal", "both"],
            provenance=pr,
        ),
        source=__file__,
    )


def solved_field_mixtures(balanced, joint, drive, n):
    """Return the parent, two changes and fine tests on one drive.

    Preserve physical current rates before adding their signed
    contributions; the common joint coordinates provide independent
    work values for the very same fields.
    """
    mixtures = []
    for key in ("old_physical_currents", "fine_coefficients"):
        x0, xb = balanced[key][[0, -1]] @ drive
        np.testing.assert_array_equal(joint[key][0], balanced[key][0])
        mixtures.append(np.column_stack((x0, xb - x0, joint[key][-1] @ drive - x0)))
    x0, xj = joint["span_coefficients"][[0, -1]] @ drive
    xb = balanced["span_coefficients"][-1] @ drive
    # The balanced trial ties the companion to minus the raw rate.
    F = np.vstack((np.zeros((len(xj) - 2 * n, n)), np.eye(n), -np.eye(n)))
    Y = np.column_stack((x0, np.r_[xb, -xb[-n:]] - x0, xj - x0, F))
    return *mixtures, Y


def shell_mixtures(output, sources, balanced, joint, circuits):
    """Prepare physical sources for full toroidal field refinement."""
    pr = {}
    w, wm = read_arrays(sources, pr, keys=["physical_direction"])
    keys = ["old_physical_currents", "fine_coefficients", "span_coefficients"]
    b, bm = read_arrays(balanced, pr, keys=keys)
    j, jm = read_arrays(joint, pr, keys=keys + ["poloidal_work", "toroidal_work", "upper_work"])
    d, dm = read_arrays(circuits, pr, keys=["fixed_drive"])
    assert dm["step_sha256"] == bm["sha256"] and wm["pairs_sha256"] == bm["sources_sha256"]
    assert wm["step_sha256"] == bm["step_sha256"] == jm["step_sha256"]
    for key in (
        "sources_sha256",
        "solution_sha256",
        "geometry_sha256",
        "preparation_sha256",
        "radial_sha256",
    ):
        assert jm[key] == bm[key]
    W = w["physical_direction"]
    n = W.shape[1]
    drive = d["fixed_drive"]
    old, fac, Y = solved_field_mixtures(b, j, drive, n)
    # Use the original FAC coordinates for the broad part. The
    # poloidal reconstruction uses the same density on the fine knots.
    raw = np.vstack((np.zeros((len(fac) - n, n)), np.eye(n)))
    p0, t0 = (Y.T @ j[key] @ Y for key in ("poloidal_work", "toroidal_work"))
    meta = {
        key: jm[key]
        for key in (
            "sources_sha256",
            "solution_sha256",
            "geometry_sha256",
            "preparation_sha256",
            "radial_sha256",
            "rule",
        )
    }
    write_packet(
        output,
        dict(
            old_physical_currents=np.column_stack((old, -W)),
            fine_coefficients=np.column_stack((fac, raw)),
            actual_fields=Y,
            fixed_drive=drive,
            solved_poloidal=p0,
            solved_toroidal=t0,
            parent_fine_force=Y[:, 3:].T @ j["upper_work"] @ drive + (p0 + t0)[3:, 0],
        ),
        dict(
            **meta,
            scope=shell_mixtures.__doc__,
            balanced_sha256=bm["sha256"],
            joint_sha256=jm["sha256"],
            fields=[
                "parent rate",
                "balanced minus parent",
                "joint minus parent",
                "balanced fine tests",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def coupled_poloidal_work(
    output, solution, grid, pairs, sources, balanced, joint, circuits, *, degree, workers=1
):
    """Measure work on fine FACs from the solved poloidal fields.

    Reconstruct the parent rate and both changes from physical sources,
    including sheets. Integrate them together with the three fine test
    fields. Adding only the fine fields' high-degree self-work would
    omit their interaction with the much larger parent field.
    """
    from green_apex_fields import closed_apex_spectrum
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from poloidal_current_spectrum import current_spectrum, integrated_green_work

    pr = {}
    folder = solution.parent
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    g, gm = read_arrays(grid, pr, keys=["source_radii", "offsets", "radial_edges", "degree"])
    a, am = read_arrays(pairs, pr, keys=["fine_currents", "apex_edges"])
    w, wm = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    keys = ["span_coefficients", "old_physical_currents", "fine_coefficients"]
    b, bm = read_arrays(balanced, pr, keys=keys)
    j, jm = read_arrays(joint, pr, keys=keys + ["poloidal_work", "toroidal_work", "upper_work"])
    d, dm = read_arrays(circuits, pr, keys=["fixed_drive"])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, gm, am, wm, bm, jm))
    assert sm["baseline_sha256"] == parent["sha256"] and sm["sha256"] == gm["solution_sha256"]
    assert wm["pairs_sha256"] == am["sha256"] == bm["sources_sha256"] == jm["sources_sha256"]
    assert (
        wm["candidate_sha256"] == gm["sha256"]
        and wm["step_sha256"] == bm["step_sha256"] == jm["step_sha256"]
    )
    assert dm["step_sha256"] == bm["sha256"]
    np.testing.assert_array_equal(w["apex_edges"], a["apex_edges"])
    raw, broad = np.split(w["fine_currents"], 2, axis=-1)
    n = raw.shape[-1]
    np.testing.assert_array_equal(raw, a["fine_currents"][..., -n:])
    drive = d["fixed_drive"]
    old, fac, Y = solved_field_mixtures(b, j, drive, n)
    original = current_spectrum(folder, geo, native, tubes, s, sm, parent, pr, old)
    fac = np.concatenate((a["fine_currents"] @ fac, raw - broad), axis=-1)
    p0, t0 = (Y.T @ j[k] @ Y for k in ("poloidal_work", "toroidal_work"))
    parent_force = Y[:, 3:].T @ (j["upper_work"] @ drive) + (p0 + t0)[3:, 0]
    native_degree = int(max(g["degree"]))
    if degree < native_degree:
        raise ValueError("Retain the native field for an overlap check.")
    sh = SHBasis(degree, degree, legendre_method="scipy")

    def sample(r):
        df = closed_apex_spectrum(geo, sh, r, w["apex_edges"], fac, 10, 384)[1]
        df[:, :3] += original(sh, r)
        return df

    P, volume, _ = integrated_green_work(g, sh.n, sample, workers)
    write_packet(
        output,
        dict(
            source_work=P,
            volume_work=volume,
            solved_poloidal=p0,
            solved_toroidal=t0,
            parent_fine_force=parent_force,
            fixed_drive=drive,
            actual_fields=Y,
        ),
        dict(
            scope=coupled_poloidal_work.__doc__,
            degree=degree,
            native_degree=native_degree,
            geometry_sha256=gh,
            source_quadrature=[10, 384],
            balanced_sha256=bm["sha256"],
            joint_sha256=jm["sha256"],
            fields=[
                "parent rate",
                "balanced minus parent",
                "joint minus parent",
                "balanced fine tests",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def coupled_field_balance(output, mixtures, green, original_tests, native_shells, refined_shells):
    """Measure the signed current equations on two field meshes.

    Hold the drive, FACs, sheets and solved rates fixed. Compare the
    work on the fine FACs (including their mutual work with the parent)
    and on five separate original currents. This is not a re-solve.
    """
    from shared_switch_work import integrated_shells

    pr = {}
    m, mm = read_arrays(mixtures, pr)
    g, gm = read_arrays(green, pr)
    a, am = read_arrays(original_tests, pr)
    assert am["field_mixtures_sha256"] == mm["sha256"]
    assert gm["geometry_sha256"] == mm["geometry_sha256"] == am["geometry_sha256"]
    for key in ("joint_sha256", "balanced_sha256"):
        assert gm[key] == mm[key]
    for key in (
        "actual_fields",
        "fixed_drive",
        "solved_poloidal",
        "solved_toroidal",
        "parent_fine_force",
    ):
        np.testing.assert_allclose(g[key], m[key], rtol=5e-13, atol=0)
    np.testing.assert_array_equal(a["fixed_drive"], m["fixed_drive"])

    L0, L1 = gm["native_degree"], gm["degree"]
    if len(g["source_work"]) != L1 or L1 <= L0:
        raise ValueError("The field must include the native modes and a higher degree.")
    degree = np.unique([L0, (L0 + L1) // 2, L1])
    P = g["source_work"].cumsum(axis=0)[degree - 1]
    PV = g["volume_work"].cumsum(axis=0)[degree - 1]
    fields, rules, counts = [], [], []
    for directory in (native_shells, refined_shells):
        t, (rule, radial, count) = integrated_shells(
            sorted(directory.glob("s*.npz")),
            mm["preparation_sha256"],
            pr,
            response_hash=mm["sha256"],
        )
        if radial != mm["radial_sha256"]:
            raise ValueError("Both fields must use the solved radial rule.")
        fields.append(t)
        rules.append(rule)
        counts.append(count)
    if counts[0] != counts[1]:
        raise ValueError("Both fields must cover the same radial shells.")
    if rules[0] != mm["rule"] or rules[1][1:] != rules[0][1:] or rules[1][0] <= rules[0][0]:
        raise ValueError("Change only the meridional field resolution.")
    T = np.stack([t["work"] for t in fields])
    TV = np.stack([t["volume_work"] for t in fields])

    # Field columns are the parent, the two *changes*, then the fine
    # test fields. Recover each *total* rate before reporting its work.
    states = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    H0 = m["solved_poloidal"] + m["solved_toroidal"]
    applied = m["parent_fine_force"] - H0[3:, 0]
    H = P[:, None] + T
    fine_work = applied[:, None] + H[..., 3:, :3] @ states
    n = len(applied)
    fine_rates = m["actual_fields"][-2 * n : -n, 1:3]
    # The five original closed currents have no applied upper voltage.
    # Keep their poloidal degree fixed; vary only the toroidal mesh.
    old_T = np.stack([t["old_current_action"][a["original_indices"]] for t in fields])
    unit = am["voltage_unit"]
    write_packet(
        output,
        dict(
            degree=degree,
            total_shells=counts[0],
            shell_intervals=[r[0] for r in rules],
            fixed_drive=m["fixed_drive"],
            parent_fine_force=m["parent_fine_force"],
            poloidal_work=P,
            toroidal_work=T,
            fine_test_work=fine_work,
            fine_work_on_released_rates=fine_rates.T @ fine_work,
            native_fine_test_work=applied[:, None] + H0[3:, :3] @ states,
            native_poloidal_replay=P[0] - m["solved_poloidal"],
            native_toroidal_replay=T[0] - m["solved_toroidal"],
            poloidal_source_minus_volume=P - PV,
            toroidal_source_minus_volume=T - TV,
            toroidal_source_replay=np.stack([t["physical_source_replay"] for t in fields]),
            original_poloidal_V=unit * a["poloidal_test_work"][:, :3] @ states,
            original_toroidal_V=unit * old_T[..., :3] @ states,
            original_total_V=unit * (a["poloidal_test_work"] + old_T)[..., :3] @ states,
            perimeter_toroidal_V=unit
            * np.stack([t["perimeter_work"][:, :3] for t in fields])
            @ states,
            endpoints=a["endpoints"],
            original_indices=a["original_indices"],
        ),
        dict(
            scope=coupled_field_balance.__doc__,
            states=["parent", "balanced", "joint"],
            geometry_sha256=mm["geometry_sha256"],
            field_mixtures_sha256=mm["sha256"],
            original_poloidal_degree=L0,
            original_source_quadrature=am["quadrature"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("band-responses", help=band_responses.__doc__)
    for key in ("output", "solution", "step", "measurement", "factor", "coordinates"):
        p.add_argument(key, type=Path)
    p.add_argument("--cuts", required=True, type=int, nargs="+")
    p.set_defaults(function=band_responses)
    p = modes.add_parser("probe-limits", help=probe_limits.__doc__)
    for key in ("output", "step", "comparison"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=probe_limits)
    for name in ("band-refinement", "family-refinement"):
        p = modes.add_parser(name, help=response_refinement.__doc__)
        for key in ("output", "step", "response", "coordinates"):
            p.add_argument(key, type=Path)
        p.add_argument("observers", nargs="+", type=Path)
        p.add_argument(
            "--geographic", type=Path, help="Also measure these independent geographic probes."
        )
        p.set_defaults(function=response_refinement, families=name == "family-refinement")
    p = modes.add_parser("complete-periodic", help=complete_periodic.__doc__)
    for key in ("output", "solution", "step", "equations", "coordinates"):
        p.add_argument(key, type=Path)
    p.add_argument("--cell-stride", required=True, type=int)
    p.add_argument("--order", required=True, type=int)
    p.add_argument(
        "--refine-from",
        type=Path,
        help="Complete the next knot level of this already-free family.",
    )
    p.set_defaults(function=complete_periodic)
    p = modes.add_parser("sector-switch", help=sector_switch.__doc__)
    for key in ("output", "step", "equations", "sources", "green"):
        p.add_argument(key, type=Path)
    p.add_argument("shells", nargs="+", type=Path)
    p.add_argument(
        "--parent-sources",
        nargs="+",
        type=Path,
        help="Compute parent work from a full Green dual; omit for an assembled work packet.",
    )
    p.set_defaults(function=sector_switch)
    p = modes.add_parser("sector-mixtures", help=sector_mixtures.__doc__)
    for key in ("output", "step", "parent", "coordinates", "circuits"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--sensitivity",
        type=Path,
        help="Use the panel-work correction as the two physical source columns.",
    )
    p.add_argument(
        "--include-solved",
        action="store_true",
        help="Measure the solved rates and their corrections together.",
    )
    p.set_defaults(function=sector_mixtures)
    p = modes.add_parser("sector-radial-work", help=sector_radial_work.__doc__)
    for key in ("output", "step", "mixtures", "radial", "circuits", "rings"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", type=Path, nargs="+")
    p.set_defaults(function=sector_radial_work)
    p = modes.add_parser("sector-toroidal-correction", help=sector_toroidal_correction.__doc__)
    for key in ("output", "step", "mixtures", "first", "circuits", "rings", "native_tests"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", type=Path, nargs="+")
    p.set_defaults(function=sector_toroidal_correction)
    p = modes.add_parser("sector-poloidal-work", help=sector_poloidal_work.__doc__)
    for key in ("output", "step", "mixtures", "coordinates", "facs", "field"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", type=Path, nargs="+")
    p.add_argument(
        "--perimeter-dual",
        type=Path,
        help="Retain reciprocal circuit rows alongside the magnetic work.",
    )
    p.set_defaults(function=sector_poloidal_work)
    p = modes.add_parser("sector-radial-balance", help=sector_radial_balance.__doc__)
    p.add_argument(
        "--closed-tests",
        type=Path,
        nargs=2,
        metavar=("DENSITIES", "ORIGINAL_LOAD"),
        help="Compare smooth closed FAC equations to the matched circuit voltages.",
    )
    for key in (
        "output",
        "step",
        "mixtures",
        "toroidal",
        "native",
        "poloidal",
        "circuits",
        "rings",
        "native_flux",
        "common_flux",
    ):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--poloidal-rule", type=Path, help="A measured local refinement of the common source rule."
    )
    p.add_argument(
        "--toroidal-trace",
        type=Path,
        help="Direct toroidal flux on the same rate columns and circuits.",
    )
    p.set_defaults(function=sector_radial_balance)
    p = modes.add_parser("observe-sector", help=observe_sector.__doc__)
    for key in (
        "output",
        "solved",
        "parent",
        "coordinates",
        "green",
        "geographic",
        "circuits",
        "parent_poloidal",
        "parent_toroidal",
        "circuit_field",
    ):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--spectra", type=Path, help="Observe the physical source nodes of a compact work packet."
    )
    p.set_defaults(function=observe_sector)
    p = modes.add_parser("periodic-refinement", help=periodic_refinement.__doc__)
    for key in ("output", "step", "equations", "response", "coordinates", "observer"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=periodic_refinement)
    p = modes.add_parser("sources", help=sources.__doc__)
    for key in ("output", "solution", "step", "pairs"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=sources)
    p = modes.add_parser("shell-fields", help=shell_fields.__doc__)
    for key in ("output", "sources", "step", "radial"):
        p.add_argument(key, type=Path)
    p.add_argument("--interval", nargs=2, type=int, required=True)
    p.add_argument("--field-panels", type=int, help="Refine the shell field at unchanged sources.")
    p.set_defaults(function=shell_fields)
    p = modes.add_parser("source-replay", help=source_replay.__doc__)
    for key in ("output", "solution", "step", "sources", "grid", "green"):
        p.add_argument(key, type=Path)
    p.add_argument("--radii", type=float, nargs="+", required=True, help="Radii in Earth radii.")
    p.set_defaults(function=source_replay)
    p = modes.add_parser("attribution", help=attribution.__doc__)
    for key in ("output", "step", "observer", "sources", "green"):
        p.add_argument(key, type=Path)
    p.add_argument("--split-states", type=Path, nargs=2, metavar=("BALANCED", "JOINT"))
    p.set_defaults(function=attribution)
    p = modes.add_parser("work-balance", help=work_balance.__doc__)
    for key in ("output", "step", "equations", "sources", "circuits"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=work_balance)
    p = modes.add_parser("solve", help=solve.__doc__)
    for key in (
        "balanced_output",
        "joint_output",
        "solution",
        "step",
        "equations",
        "raw_solve",
        "sources",
        "green",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("shells", nargs="+", type=Path)
    p.set_defaults(function=solve)
    p = modes.add_parser("joint-check", help=joint_check.__doc__)
    for key in ("output", "raw", "equations", "sources", "balanced", "joint"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=joint_check)
    p = modes.add_parser("field-energy", help=field_energy.__doc__)
    for key in (
        "output",
        "sources",
        "balanced",
        "circuits",
        "native_green",
        "refined_green",
        "native_shells",
        "refined_shells",
    ):
        p.add_argument(key, type=Path)
    p.set_defaults(function=field_energy)
    p = modes.add_parser("fac-block-sensitivity", help=fac_block_sensitivity.__doc__)
    for key in ("output", "joint", "refinement", "observer", "coordinates", "circuits"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=fac_block_sensitivity)
    p = modes.add_parser("shell-mixtures", help=shell_mixtures.__doc__)
    for key in ("output", "sources", "balanced", "joint", "circuits"):
        p.add_argument(key, type=Path)
    p.set_defaults(function=shell_mixtures)
    p = modes.add_parser("coupled-poloidal-work", help=coupled_poloidal_work.__doc__)
    for key in ("output", "solution", "grid", "pairs", "sources", "balanced", "joint", "circuits"):
        p.add_argument(key, type=Path)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(function=coupled_poloidal_work)
    p = modes.add_parser("coupled-field-balance", help=coupled_field_balance.__doc__)
    for key in (
        "output",
        "mixtures",
        "green",
        "original_tests",
        "native_shells",
        "refined_shells",
    ):
        p.add_argument(key, type=Path)
    p.set_defaults(function=coupled_field_balance)
    args = vars(parser.parse_args())
    args.pop("function")(**args)
