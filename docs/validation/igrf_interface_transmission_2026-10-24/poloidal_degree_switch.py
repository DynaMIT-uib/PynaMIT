"""Cross the current trial with the poloidal *solve-field* degree.

At each degree include every order and every self and mutual magnetic
term. The toroidal field, applied work and physical sources stay fixed.
Observe the re-solved currents afterwards with the same held-out
circuits. A cutoff used for this test is not physical smoothing.
"""

import argparse
from pathlib import Path

import numpy as np
from current_krylov import physical_directions
from extend_longitude_potentials import write_packet
from green_switch_iteration import _green_work, magnetic_span_step
from scripts.tools.observe_coupled_fields import read_arrays
from shared_fac_coverage import (
    original_spectra,
    radial_spectra,
    source_pattern_map,
    trial_coordinates,
)


def measure(output, rates, response, initial, fine_green, searches):
    """Measure work separately in each orthogonal harmonic degree."""
    pr = {}
    x, xm = read_arrays(
        rates, pr, keys=["equation_candidate", "source_radii", "degree", "radial_edges", "offsets"]
    )
    g, gm = read_arrays(fine_green, pr, keys=["source_radii", "current_df"])
    assert gm["candidate_sha256"] == xm["sha256"]
    r = x["source_radii"]
    np.testing.assert_array_equal(g["source_radii"], r)
    banks = original_spectra(x, xm, response, initial, searches, pr)
    original = np.column_stack([bank[0] for bank in banks])
    fine = g.pop("current_df")
    count = original.shape[1]
    currents = np.empty((*fine.shape[:2], count + fine.shape[2]))
    currents[..., count:] = fine
    del fine
    start = 0
    for patterns, directory, key, expected in banks:
        stop = start + patterns.shape[1]
        for rows, spectrum in radial_spectra(directory, key, r, expected, pr):
            currents[rows, :, start:stop] = spectrum
        start = stop
    source, volume, _ = _green_work(
        x["radial_edges"], x["degree"], np.split(currents, x["offsets"][1:-1]), keep_dual=False
    )
    write_packet(
        output,
        dict(
            original_currents=original,
            degrees=np.unique(x["degree"]),
            source_work=source,
            volume_work=volume,
        ),
        dict(
            scope=measure.__doc__,
            candidate_sha256=xm["sha256"],
            sources_sha256=gm["directions_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def solve(
    output,
    field,
    step,
    equations,
    coordinates,
    cutoffs,
    sizes=None,
    added_response=None,
    band_response=None,
):
    """Re-solve the unchanged boundary load for each pair of spaces."""
    pr = {}
    g, gm = read_arrays(field, pr)
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "drives",
            "old_physical_currents",
            "span_coefficients",
        ],
    )
    C, candidate = trial_coordinates(km, equations, pr, added_response)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert cm["geometry_sha256"] == km["geometry_sha256"]
    assert gm["candidate_sha256"] == candidate
    assert gm["sources_sha256"] == km["sources_sha256"]
    n = len(g["original_currents"])
    F = C[n:]
    # A mixed trial pattern has both an original and a fine FAC part.
    M = np.vstack((source_pattern_map(C[:n], g["original_currents"]), F))
    P = M.T @ g["source_work"] @ M
    V = M.T @ g["volume_work"] @ M
    L = g["degrees"]
    upper = k["upper_work"]
    if not set(cutoffs) <= set(L):
        raise ValueError("Choose resolved harmonic degrees.")
    if band_response is not None:
        from apex_current_split import band_refinement_rates

        w, wm = read_arrays(band_response, pr, keys=["equation_direction", "band_ends", "drives"])
        assert wm["sha256"] == km["response_sha256"]
        np.testing.assert_array_equal(w["drives"], k["drives"])
        bands = len(w["band_ends"])
        count = bands * upper.shape[1]
        np.testing.assert_array_equal(C[:n, -count:], w["equation_direction"])
        np.testing.assert_array_equal(C[n:, -count:], 0)
        sizes = len(upper) - np.arange(bands, -1, -1) * upper.shape[1]
    elif not all(0 < size <= len(upper) for size in sizes):
        raise ValueError("Choose nested trial dimensions.")
    X, labels = [], []
    for degree in cutoffs:
        H = k["toroidal_work"] + P[L <= degree].sum(axis=0)
        if band_response is not None:
            # The first few columns of a split response are not the
            # unsplit response: keep all high orders tied together.
            X.extend(band_refinement_rates(H, upper, bands))
            labels.extend([degree, size] for size in sizes)
            continue
        for size in sizes:
            trial = np.zeros_like(upper)
            trial[:size] = magnetic_span_step(H[:size, :size], upper[:size])
            X.append(trial)
            labels.append([degree, size])
    X = np.stack(X)
    old = np.stack(
        [
            k["old_physical_currents"][-1]
            + physical_directions(C[:n] @ (u - k["span_coefficients"][-1]), c)
            for u in X
        ]
    )
    write_packet(
        output,
        dict(
            cases=labels,
            drives=k["drives"],
            span_coefficients=X,
            source_coefficients=M @ X,
            old_physical_currents=old,
            fine_coefficients=F @ X,
            degrees=L,
            poloidal_work_by_degree=P,
            volume_work_by_degree=V,
            complete_poloidal_replay=P.sum(axis=0) - k["poloidal_work"],
        ),
        dict(
            scope=solve.__doc__,
            field_sha256=gm["sha256"],
            radial_sha256=km["radial_sha256"],
            rule=km["rule"],
            sources_sha256=km["sources_sha256"],
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=km["solution_sha256"],
            reference_step_sha256=km["sha256"],
            case_axes=["poloidal solve degree", "free current dimension"],
            trial_order=[f"P{degree}, {size} free currents" for degree, size in labels],
            provenance=pr,
        ),
        source=__file__,
    )


def rate_space_solve(output, fields, *, cutoffs):
    """Re-solve in the same parent and increment fields at each degree.

    Both native switch rates lie in this small space. At higher degree
    it is a restriction, not a re-equilibration of every old current.
    The observer is held fixed and never enters the magnetic solve.
    """
    pr = {}
    a, m = read_arrays(fields, pr)
    G = np.cumsum(a["source_work"], axis=0)
    if not all(1 <= L <= len(G) for L in cutoffs):
        raise ValueError("Choose measured angular degrees.")
    U, T = a["upper_work"], a["solved_toroidal"]
    nd = U.shape[1]
    if U.shape != (2 * nd, nd):
        raise ValueError("Supply the parent fields and the change on each drive.")
    expected = np.stack(
        (np.vstack((np.eye(nd), np.zeros((nd, nd)))), np.vstack((np.eye(nd), np.eye(nd))))
    )
    rates, defects = [], []
    for P in [a["solved_poloidal"], *(G[L - 1] for L in cutoffs)]:
        H = P + T
        parent = magnetic_span_step(H[:nd, :nd], U[:nd])
        coupled = magnetic_span_step(H, U)
        rates.append(np.stack((np.vstack((parent, np.zeros_like(parent))), coupled)))
        defects.append(U + H @ expected[-1])
    rates = np.asarray(rates)
    # Native replay tests the choice of fields separately from the
    # independent remeasurement of the low-degree poloidal work.
    volts = np.einsum("pcf,lsfd->lspcd", a["geographic_components_V"], rates)
    degrees = np.array([m["native_degree"], *cutoffs])
    # At a solved rate, -UᵀX equals the magnetic work Xᵀ(P+T)X.
    # Use the independently integrated poloidal volume field here,
    # not the source pairing that determined X. Keep all drive pairs.
    volume = T + np.cumsum(a["volume_work"], axis=0)[degrees - 1]
    write_packet(
        output,
        dict(
            degrees=degrees,
            rates=rates,
            native_replay=rates[0] - expected,
            native_work_replay=G[m["native_degree"] - 1] - a["solved_poloidal"],
            equation_at_native_coupled_rate=defects,
            boundary_rate_work=-U.T @ rates,
            volume_rate_work=rates.swapaxes(-2, -1) @ volume[:, None] @ rates,
            geographic_cases=a["geographic_cases"],
            geographic_components_V=volts,
            fixed_drive=a["fixed_drive"],
            fixed_drive_V=volts.sum(axis=-2) @ a["fixed_drive"],
        ),
        dict(
            scope=rate_space_solve.__doc__,
            fields_sha256=m["sha256"],
            step_sha256=m["mixtures_sha256"],
            degrees="Original work first, followed by independent geographic Green work.",
            trials=["parent drive fields", "parent and increment fields"],
            provenance=pr,
        ),
        source=__file__,
    )


def sampled_tail_factor(work, action):
    """Factor the known lower bound on positive magnetic tail work."""
    from scipy.linalg import cholesky, solve_triangular

    scale = np.sqrt(work.diagonal())
    unit = cholesky(work / np.outer(scale, scale), lower=True)
    return solve_triangular(unit, (action / scale).T, lower=True)


def tail_equations(output, step, field, coordinates, facs, band, observer, parts):
    """Bound a full re-solve from higher-degree work on every current.

    The target adds the measured positive poloidal tail to the native
    magnetic operator. It does not replace unmeasured low-degree work.
    The new work acts on the parent and the increment of one fixed
    drive. No circuit enters the trial, the load or the correction.
    """
    from apex_current_split import unresolved_voltage_ball
    from green_apex_fields import longitude_band_densities
    from green_switch_iteration import _signed_work

    pr = {}
    k, km = read_arrays(
        step, pr, keys=["poloidal_work", "toroidal_work", "upper_work", "current_coordinates"]
    )
    f, fm = read_arrays(
        field,
        pr,
        keys=[
            "trial",
            "source_work",
            "volume_work",
            "degree",
            "offsets",
            "physical_drive",
            "apex_edges",
            "current_order",
            "geographic_components_V",
            "geographic_cases",
        ],
    )
    y, ym = read_arrays(facs, pr, keys=["fine_currents", "apex_edges"])
    b, bm = read_arrays(band, pr)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    o, om = read_arrays(
        observer, pr, keys=["cases", "fixed_drive", "old_source_V", "fine_source_V"]
    )
    assert (
        fm["mixtures_sha256"] == km["sha256"]
        and cm["geometry_sha256"] == fm["geometry_sha256"] == km["geometry_sha256"]
    )
    assert ym["sha256"] == om["retained_sources_sha256"] == km["retained_sources_sha256"]
    assert bm["sha256"] == om["sources_sha256"] == km["sources_sha256"]
    np.testing.assert_array_equal(o["cases"], f["geographic_cases"])
    np.testing.assert_array_equal(o["fixed_drive"], f["physical_drive"])
    for edges in (y["apex_edges"], b["apex_edges"]):
        np.testing.assert_array_equal(edges, f["apex_edges"])
    if int(np.min(f["degree"])) != fm["native_degree"] + 1:
        raise ValueError("Measure the tail strictly above the native work.")
    seen, old, raw = [], 0, 0
    for path in parts:
        v, vm = read_arrays(path, pr)
        assert vm["field_sha256"] == fm["sha256"] and vm["subdomains"] == len(f["offsets"]) - 1
        seen.extend(v["indices"])
        old += v["original_work"]
        raw += v["periodic_work"]
    if sorted(seen) != list(range(len(f["offsets"]) - 1)):
        raise ValueError("Test every radial Green source interval exactly once.")
    m = int(f["current_order"])
    meridian = raw[:, 2 * m :].reshape(len(raw), -1, 2 * m + 1)
    low = y["fine_currents"]
    high, longitude = longitude_band_densities(b)
    low_work = np.einsum("qim,imf->qf", meridian[:, :, : low.shape[1]], low)
    high_work = np.einsum("qim,imf->qf", meridian, high) + raw[:, : 2 * m] @ longitude
    C = k["current_coordinates"]
    physical = np.vstack((physical_directions(C[: old.shape[1]], c), C[old.shape[1] :]))
    A = _signed_work(np.column_stack((old, low_work, high_work)), physical).T
    # Observe the physical currents, keeping both components to avoid
    # subtracting large cancelling rows before the coordinate change.
    rows = np.concatenate((o["old_source_V"], o["fine_source_V"]), axis=-1)
    perimeter = (
        _signed_work(rows.reshape(-1, len(physical)), physical).reshape(len(rows), 2, -1).sum(1)
    )
    H = k["poloidal_work"] + k["toroidal_work"]
    u = k["upper_work"] @ f["physical_drive"]
    trial = f["trial"]
    # W is the added positive field energy and A = W S. For any
    # current, its field projected onto these measured fields already
    # has energy A (S.T W S)^-1 A.T. The orthogonal remainder is
    # nonnegative. This bound uses both fields even in the parent
    # space; it does not set the unmeasured magnetic field to zero.
    gram = f["source_work"].sum(0)
    lift = sampled_tail_factor(gram, A)
    lower = H + lift.T @ lift
    sizes = [len(H) - high.shape[-1], len(H)]
    rates, residuals, corrections, centres, halfwidths = [], [], [], [], []
    for n in sizes:
        inside = np.all(trial[n:] == 0, axis=0)
        S = trial[:n, inside]
        B = H[:n, :n] @ S + A[:n, inside]
        x = magnetic_span_step(S.T @ B, (S.T @ u[:n])[:, None])
        residual = B @ x + u[:n, None]
        # Merely rescale current units for the Cholesky bound.
        scale = np.sqrt(lower.diagonal()[:n])
        centre, obs, drive = unresolved_voltage_ball(
            lower[:n, :n] / np.outer(scale, scale),
            B / scale[:, None],
            residual / scale[:, None],
            perimeter[:, :n] / scale,
        )
        centres.append((perimeter[:, :n] @ (S @ x) + centre)[:, 0])
        halfwidths.append(np.sqrt(obs.diagonal() * drive[0, 0]))
        rates.append(np.pad((S @ x)[:, 0], (0, len(H) - n)))
        residuals.append(np.pad(residual[:, 0], (0, len(H) - n)))
        dz = magnetic_span_step(H[:n, :n], residual)[:, 0]
        corrections.append(np.pad(dz, (0, len(H) - n)))
    write_packet(
        output,
        dict(
            sizes=sizes,
            cases=o["cases"],
            physical_drive=f["physical_drive"],
            trial=trial,
            higher_degree_action=A,
            degrees=np.unique(f["degree"]),
            source_work_by_degree=f["source_work"],
            volume_work_by_degree=f["volume_work"],
            field_work=gram,
            tested_work=trial.T @ A,
            volume_work=f["volume_work"].sum(0),
            restricted_rates=rates,
            equation_residual=residuals,
            preconditioned_correction=corrections,
            centre_V=centres,
            halfwidth_V=halfwidths,
            restricted_V=np.asarray(rates) @ perimeter.T,
            observer_replay_V=perimeter @ trial - f["geographic_components_V"].sum(1),
        ),
        dict(
            scope=tail_equations.__doc__,
            step_sha256=km["sha256"],
            field_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def dual_voltage_gap(known, extra):
    """Bound the missing inverse response for two physical loads.

    In normalized residual coordinates, the known inverse has Gram
    D; the Ritz inverse on both residual fields has Gram
    D (D+E)^-1 D. Their difference bounds the missing response in
    positive matrix order. No observation enters the forward drive.
    """
    from scipy.linalg import eigh

    values, modes = eigh(extra, known)
    base = known @ modes
    return (base * (values / (1 + values))) @ base.T


def tail_voltage(
    output,
    solution,
    grid,
    step,
    field,
    check,
    coordinates,
    facs,
    band,
    observer,
    *,
    case,
    workers=1,
):
    """Certify a fixed circuit with primal and dual magnetic energy."""
    from green_apex_fields import closed_apex_spectrum, longitude_band_densities
    from green_switch_iteration import _signed_work
    from kompe import SHBasis
    from longitude_current_shell_work import physical_current_sources
    from poloidal_current_spectrum import current_spectrum, integrated_green_work

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    g, gm = read_arrays(grid, pr, keys=["source_radii", "radial_edges", "offsets"])
    k, km = read_arrays(
        step, pr, keys=["current_coordinates", "poloidal_work", "toroidal_work", "upper_work"]
    )
    _, fm = read_arrays(field, pr, keys=[])
    a, am = read_arrays(
        check,
        pr,
        keys=[
            "sizes",
            "trial",
            "field_work",
            "higher_degree_action",
            "physical_drive",
            "cases",
            "degrees",
        ],
    )
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    y, ym = read_arrays(facs, pr, keys=["apex_edges", "fine_currents"])
    b, bm = read_arrays(band, pr)
    o, om = read_arrays(observer, pr, keys=["cases", "old_source_V", "fine_source_V"])
    assert am["step_sha256"] == fm["mixtures_sha256"] == km["sha256"]
    assert am["field_sha256"] == fm["sha256"] and om["sha256"] in am["provenance"].values()
    assert km["solution_sha256"] == gm["solution_sha256"] == sm["sha256"]
    assert gm["sha256"] in fm["provenance"].values() and sm["baseline_sha256"] == pm["sha256"]
    assert km["retained_sources_sha256"] == ym["sha256"] and km["sources_sha256"] == bm["sha256"]
    assert cm["sha256"] in am["provenance"].values()
    np.testing.assert_array_equal(o["cases"], a["cases"])
    (idx,) = np.flatnonzero(np.all(o["cases"] == case, axis=1))
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert gh == km["geometry_sha256"] == fm["geometry_sha256"]
    C = k["current_coordinates"]
    old = o["old_source_V"].shape[-1]
    physical = np.vstack((physical_directions(C[:old], c), C[old:]))
    rows = np.concatenate((o["old_source_V"][idx], o["fine_source_V"][idx]), axis=-1)
    R = _signed_work(rows, physical).sum(0)
    F = np.column_stack((-k["upper_work"] @ a["physical_drive"], R))
    S, G, A = a["trial"], a["field_work"], a["higher_degree_action"]
    lift = sampled_tail_factor(G, A)
    L = k["poloidal_work"] + k["toroidal_work"] + lift.T @ lift
    x0, residual, D, fields = [], [], [], []
    for n in a["sizes"]:
        T = S[:n, np.all(S[n:] == 0, axis=0)]
        base = -T @ magnetic_span_step(T.T @ L[:n, :n] @ T, T.T @ F[:n])
        z = -magnetic_span_step(L[:n, :n], F[:n]) - base
        d = z.T @ L[:n, :n] @ z
        Z = np.pad(z, ((0, len(L) - n), (0, 0)))
        # Q = W - A G^-1 A.T. Measure Q directly: subtract the
        # known field projection from each source before integrating.
        fields.append((Z + S @ magnetic_span_step(G, A.T @ Z)) / np.sqrt(d.diagonal()))
        x0.append(np.pad(base, ((0, len(L) - n), (0, 0))))
        residual.append(Z)
        D.append(d)
    weights = _signed_work(physical, np.column_stack(fields))
    old_field = current_spectrum(solution.parent, geo, native, tubes, s, sm, pm, pr, weights[:old])
    low = y["fine_currents"]
    high, longitude = longitude_band_densities(b)
    common, added = np.split(weights[old:], [low.shape[-1]])
    meridian = high @ added
    meridian[:, : low.shape[1]] += low @ common
    longitude = longitude @ added
    degrees = a["degrees"]
    sh = SHBasis(
        int(degrees[-1]), int(degrees[-1]), min_degree=int(degrees[0]), legendre_method="scipy"
    )

    def spectrum(r):
        _, fac = closed_apex_spectrum(
            geo,
            sh,
            r,
            y["apex_edges"],
            meridian,
            *fm["source_quadrature"],
            longitude_return=longitude,
        )
        return old_field(sh, r) + fac

    source, volume, _ = integrated_green_work(g, sh.n, spectrum, workers)
    centres, widths, forward = [], [], []
    for i, d in enumerate(D):
        scale = np.sqrt(np.outer(d.diagonal(), d.diagonal()))
        pair = slice(2 * i, 2 * i + 2)
        for measured in (source, volume):
            e = measured[:, pair, pair].sum(0)
            gap = scale * dual_voltage_gap(d / scale, e)
            upper = R @ x0[i][:, 0] + d[0, 1]
            centres.append(upper - gap[0, 1] / 2)
            widths.append(np.sqrt(gap[0, 0] * gap[1, 1]) / 2)
        # This re-solve uses the forcing residual alone, not the
        # observing field. Keep the rates for independent tests.
        forward.append(x0[i][:, 0] + residual[i][:, 0] / (1 + source[:, 2 * i, 2 * i].sum()))
    write_packet(
        output,
        dict(
            sizes=a["sizes"],
            case=case,
            degrees=degrees,
            physical_drive=a["physical_drive"],
            trial_source_coordinates=np.column_stack(fields),
            represented_rates=x0,
            load_residual_fields=residual,
            known_residual_work=D,
            source_work_by_degree=source,
            volume_work_by_degree=volume,
            forward_rates=forward,
            forward_V=np.asarray(forward) @ R,
            centre_V=np.reshape(centres, (-1, 2)),
            halfwidth_V=np.reshape(widths, (-1, 2)),
        ),
        dict(
            scope=tail_voltage.__doc__,
            step_sha256=km["sha256"],
            check_sha256=am["sha256"],
            bound_axes="current space, source / volume evaluation",
            provenance=pr,
        ),
        source=__file__,
    )


def cross_shell_work(output, step, poloidal, measured, observer, *, cutoffs, sizes):
    """Cross current space and both magnetic work resolutions.

    Use one fixed physical perimeter. The complete native toroidal
    matrix is known; the finer mesh supplies only measured actions
    and a volume-energy lower bound on the unmeasured directions.
    """
    from apex_current_split import unresolved_voltage_ball

    pr = {}
    k, km = read_arrays(step, pr, keys=["toroidal_work", "upper_work", "drives"])
    p, pm = read_arrays(poloidal, pr, keys=["degrees", "poloidal_work_by_degree"])
    f, fm = read_arrays(
        measured,
        pr,
        keys=[
            "field_coordinates",
            "refined_toroidal_action",
            "toroidal_work_lower_bound",
            "apex_longitude_rad",
            "fixed_drive",
            "drives",
        ],
    )
    o, om = read_arrays(
        observer, pr, keys=["poloidal_V", "refined_toroidal_V", "apex_longitude_rad", "drives"]
    )
    assert pm["reference_step_sha256"] == fm["step_sha256"] == om["step_sha256"] == km["sha256"]
    assert (
        fm["rule"] == fm["observer_rule"] == om["rule"]
        and om["sha256"] in fm["provenance"].values()
    )
    for key in ("apex_longitude_rad", "drives"):
        np.testing.assert_array_equal(f[key], o[key])
    np.testing.assert_array_equal(k["drives"], o["drives"])
    if not set(cutoffs) <= set(p["degrees"]) or not all(
        0 < n <= len(k["upper_work"]) for n in sizes
    ):
        raise ValueError("Choose measured poloidal degrees and nested current spaces.")

    sites = len(o["apex_longitude_rad"])
    R = (o["poloidal_V"] + o["refined_toroidal_V"])[:sites]
    cases, rates, centres, site_grams, drive_grams = [], [], [], [], []
    for ell in cutoffs:
        P = p["poloidal_work_by_degree"][p["degrees"] <= ell].sum(axis=0)
        for n in sizes:
            # A measured field belongs to this smaller space only if
            # it has no current in any of the excluded coordinates.
            take = np.all(f["field_coordinates"][n:] == 0, axis=0)
            S = f["field_coordinates"][:n, take]
            if not S.shape[1]:
                raise ValueError("No independently measured field lies in this current space.")
            U = k["upper_work"][:n]
            H = P[:n, :n] + k["toroidal_work"][:n, :n]
            B = P[:n, :n] @ S + f["refined_toroidal_action"][:n, take]
            x = magnetic_span_step(H, U)
            y0 = magnetic_span_step(S.T @ H @ S, S.T @ U)
            y1 = magnetic_span_step(S.T @ B, S.T @ U)
            lower = P[:n, :n] + f["toroidal_work_lower_bound"][:n, :n]
            centre, W, D = unresolved_voltage_ball(lower, B, B @ y1 + U, R[:, :n])
            cases.append((ell, n, S.shape[1]))
            rates.append(
                np.pad(np.stack((x, S @ y0, S @ y1)), ((0, 0), (0, P.shape[0] - n), (0, 0)))
            )
            centres.append(R[:, :n] @ S @ y1 + centre)
            site_grams.append(W)
            drive_grams.append(D)
    write_packet(
        output,
        dict(
            cases=cases,
            current_rates=rates,
            circuit_V=R @ np.array(rates),
            full_voltage_centre_V=centres,
            site_gram=site_grams,
            drive_gram=drive_grams,
            fixed_drive=f["fixed_drive"],
            drives=k["drives"],
            apex_longitude_rad=f["apex_longitude_rad"],
        ),
        dict(
            scope=cross_shell_work.__doc__,
            step_sha256=km["sha256"],
            cases=["poloidal degree", "free currents", "measured fields"],
            solves=[
                "complete native work",
                "native work on measured fields",
                "refined work on measured fields",
            ],
            rule=fm["rule"],
            observer_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def circuit_spectrum(original, rows, rates, voltage_unit):
    """Cumulative poloidal flux from all physical source families.

    The current coefficients refer to the archived original patterns,
    followed by the released FACs. Keep the signed site and drive
    axes: subtract fields at each site before taking a norm.
    """
    from ribbon_source_observer import current_voltage

    np.testing.assert_array_equal(rows["original_patterns"], original)
    source = np.concatenate((rows["original_by_degree"], rows["fac_by_degree"]), axis=-1)
    return voltage_unit * current_voltage(source, rates).cumsum(axis=0)


def observe(output, step, field, rows, footprints, rings):
    """Compare fixed perimeters and degree-matched curved FAC tests."""
    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "source_coefficients",
            "cases",
            "drives",
            "complete_poloidal_replay",
            "poloidal_work_by_degree",
            "volume_work_by_degree",
        ],
    )
    g, gm = read_arrays(field, pr, keys=["original_currents"])
    b, bm = read_arrays(
        rows, pr, keys=["original_patterns", "original_by_degree", "fac_by_degree"]
    )
    f, fm = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
    assert km["field_sha256"] == gm["sha256"] and gm["candidate_sha256"] == bm["grid_sha256"]
    assert bm["sources_sha256"] == km["sources_sha256"] == gm["sources_sha256"]
    assert bm["footprints_sha256"] == fm["sha256"]

    P, T, ends, sites = [], [], [], []
    for observer, geometry in rings:
        o, om = read_arrays(
            observer, pr, keys=["poloidal_V", "toroidal_V", "apex_longitude_rad", "fixed_drive"]
        )
        h, hm = read_arrays(geometry, pr, keys=["endpoints"])
        assert om["step_sha256"] == km["sha256"] and om["footprints_sha256"] == hm["sha256"]
        assert hm["solution_sha256"] == km["solution_sha256"] == bm["solution_sha256"]
        if not P:
            unit, drive = hm["voltage_unit"], o["fixed_drive"]
        else:
            assert hm["voltage_unit"] == unit
            np.testing.assert_array_equal(o["fixed_drive"], drive)
        # Entry zero is the represented control, not held out.
        ends.extend(h["endpoints"][1:])
        sites.extend(o["apex_longitude_rad"][1:])
        P.extend(o["poloidal_V"][1:])
        T.extend(o["toroidal_V"][1:])
    np.testing.assert_array_equal(ends, f["endpoints"])
    np.testing.assert_array_equal(sites, f["apex_longitude_rad"])
    P, T = np.asarray(P), np.asarray(T)
    test = circuit_spectrum(g["original_currents"], b, k["source_coefficients"], unit)
    cutoffs = k["cases"][:, 0]
    matched = test[cutoffs, :, np.arange(len(cutoffs))].swapaxes(0, 1) + T
    write_packet(
        output,
        dict(
            cases=k["cases"],
            drives=k["drives"],
            fixed_drive=drive,
            apex_longitude_rad=sites,
            perimeter_poloidal_V=P,
            toroidal_V=T,
            matched_current_test_V=matched,
            full_current_test_minus_perimeter_V=test[-1] - P,
            poloidal_work_replay=k["complete_poloidal_replay"],
            source_minus_volume_work=(
                k["poloidal_work_by_degree"] - k["volume_work_by_degree"]
            ).sum(0),
        ),
        dict(
            scope=observe.__doc__,
            step_sha256=km["sha256"],
            reference_step_sha256=km["reference_step_sha256"],
            provenance=pr,
            case_axes=km["case_axes"],
            observer_degree=len(test) - 1,
            voltage_axes=["site", "case", "drive"],
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("rate-space", help=rate_space_solve.__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("fields", type=Path)
    p.add_argument("--cutoffs", type=int, nargs="+", required=True)
    p.set_defaults(fn=rate_space_solve)
    p = modes.add_parser("tail-equations", help=tail_equations.__doc__)
    for key in ("output", "step", "field", "coordinates", "facs", "band", "observer"):
        p.add_argument(key, type=Path)
    p.add_argument("parts", type=Path, nargs="+")
    p.set_defaults(fn=tail_equations)
    p = modes.add_parser("tail-voltage", help=tail_voltage.__doc__)
    for key in (
        "output",
        "solution",
        "grid",
        "step",
        "field",
        "check",
        "coordinates",
        "facs",
        "band",
        "observer",
    ):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--case", type=int, nargs=3, required=True, metavar=("CIRCUIT", "POLOIDAL", "TOROIDAL")
    )
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=tail_voltage)
    p = modes.add_parser("measure", help=measure.__doc__)
    for key in ("output", "rates", "response", "initial", "fine_green"):
        p.add_argument(key, type=Path)
    p.add_argument("--search", dest="searches", action="append", type=Path, nargs=2, default=[])
    p.set_defaults(fn=measure)
    p = modes.add_parser("solve", help=solve.__doc__)
    for key in ("output", "field", "step", "equations", "coordinates"):
        p.add_argument(key, type=Path)
    p.add_argument("--cutoffs", type=int, nargs="+", required=True)
    trial = p.add_mutually_exclusive_group(required=True)
    trial.add_argument("--sizes", type=int, nargs="+")
    trial.add_argument(
        "--band-response", type=Path, help="Release successive bands of this current block."
    )
    p.add_argument(
        "--added-response", type=Path, help="Append these patterns to their parent trial."
    )
    p.set_defaults(fn=solve)
    p = modes.add_parser("cross-shell-work", help=cross_shell_work.__doc__)
    for key in ("output", "step", "poloidal", "measured", "observer"):
        p.add_argument(key, type=Path)
    for key in ("--cutoffs", "--sizes"):
        p.add_argument(key, type=int, nargs="+", required=True)
    p.set_defaults(fn=cross_shell_work)
    p = modes.add_parser("observe", help=observe.__doc__)
    for key in ("output", "step", "field", "rows", "footprints"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--ring",
        dest="rings",
        action="append",
        nargs=2,
        type=Path,
        required=True,
        metavar=("OBSERVER", "GEOMETRY"),
    )
    p.set_defaults(fn=observe)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
