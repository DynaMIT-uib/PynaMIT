"""Check a finer magnetic field within an unchanged current space.

Reuse all measured fine-field actions. Generate one new field per
physical drive from the remaining current-equation residual, without
reading any circuit measurement. Re-solve, observe, and bound the
still unmeasured part using the positive magnetic work.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_current_split import unresolved_voltage_ball
from current_krylov import physical_directions
from extend_longitude_potentials import write_packet
from green_switch_iteration import _signed_work, magnetic_span_step
from ribbon_current_work import trial_flux_rows
from ribbon_source_observer import ring_field_rows
from scipy.linalg import eigh, solve, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays
from shared_switch_work import integrated_shells


def correction_fields(native, upper, trial, action):
    """Precondition the refined residual, then remove known fields."""
    gram = trial.T @ action
    y = magnetic_span_step(gram, trial.T @ upper)
    residual = action @ y + upper
    Z = magnetic_span_step(native, residual)
    Z += trial @ magnetic_span_step(gram, action.T @ Z)
    # Unit native work avoids dependence on the choice of drive units.
    L = np.linalg.cholesky(Z.T @ native @ Z)
    return solve_triangular(L, Z.T, lower=True).T


def measured_work_floor(action, volume):
    """Bound magnetic work from below by projection on measured fields.

    If F maps currents into the energy space and W contains measured
    fields, action = F.T W and volume = W.T W. The result is
    F.T proj(W) F. Apply it to either magnetic component, to disjoint
    shell energies, or to the positive work left after a known bound.
    """
    scale = np.sqrt(volume.diagonal())
    L = np.linalg.cholesky(volume / np.outer(scale, scale))
    field = solve_triangular(L, action.T / scale[:, None], lower=True)
    return field.T @ field


def dual_voltage_bound(floor, action, residual, tested_residual, observer, trial_voltage):
    """Bound signed voltages by the primal and adjoint residuals.

    Let r = H x + u, B = H S and K <= H be positive. For any dual
    trial S Y, the exact voltage O x* differs from O x - Y.T S.T r
    by -(O - Y.T B.T) H^-1 r. Bound that term with the K^-1 norm.
    Choosing Y by least squares tightens the bound, not the solution.
    The returned shape gives squared uncertainty q.T shape q in any
    signed combination q of the observations, for this physical drive.
    """
    L = np.linalg.cholesky(floor)
    B = solve_triangular(L, action, lower=True)
    goal = solve_triangular(L, observer.T, lower=True)
    scale = np.linalg.norm(B, axis=0)
    Y = np.linalg.lstsq(B / scale, goal, rcond=None)[0] / scale[:, None]
    dual = goal - B @ Y
    primal = solve_triangular(L, residual, lower=True)
    return trial_voltage - Y.T @ tested_residual, (dual.T @ dual) * np.vdot(primal, primal), Y


def retained_response_fields(
    output, step, normalized, mixtures, equations, poloidal_rows, toroidal_rows, bound, coordinates
):
    """Prepare one physical correction and two independent adjoints.

    The native energy is the identity in these coordinates. It chooses
    fields, not their magnetic work. Only the first new field may enter
    the forward solve. The other two test the error in fixed, signed
    circuit observations of the unrestricted retained solution.
    """
    pr = {}
    s, sm = read_arrays(step, pr, keys=["current_coordinates"])
    f, fm = read_arrays(
        normalized, pr, keys=["native_scale", "native_factor", "fine_coefficients"]
    )
    k, km = read_arrays(mixtures, pr, keys=["natural_field_rates", "fixed_drive"])
    e, em = read_arrays(equations, pr, keys=["natural_action", "applied_work"])
    p, pm = read_arrays(poloidal_rows, pr, keys=["natural_witness_poloidal_V"])
    t, tm = read_arrays(
        toroidal_rows, pr, keys=["natural_witness_toroidal_V", "original_witness_weights"]
    )
    b, bm = read_arrays(bound, pr, keys=["poloidal_work_floor", "toroidal_work_floor"])
    co, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert km["sha256"] == em["mixtures_sha256"] and cm["sha256"] in km["provenance"].values()
    assert bm["step_sha256"] == fm["step_sha256"] == sm["sha256"] == km["step_sha256"]
    assert (
        pm["witness_sha256"] == tm["witnesses_sha256"]
        and fm["base_mixtures_sha256"] == km["base_mixtures_sha256"]
    )
    assert all(m["sha256"] in bm["provenance"].values() for m in (fm, km, em, pm, tm))
    C, D, L = s["current_coordinates"], f["native_scale"], f["native_factor"]

    def dual_rows(rows):
        return solve_triangular(L, _signed_work(C.T, rows) / D[:, None], lower=True)

    # Only the first three previously measured fields belong to this
    # retained trial. Solve their work equations without observations.
    S, A = k["natural_field_rates"][:, :3], e["natural_action"][:, :3]
    G = _signed_work(S.T, A)
    u = e["applied_work"][:, None]
    x = magnetic_span_step(G, _signed_work(S.T, u))
    B = dual_rows(A)
    r = dual_rows(u) + B @ x
    W = t["original_witness_weights"]
    triangle = np.linalg.qr(W, mode="reduced")[1]
    natural_observer = solve_triangular(
        triangle.T, p["natural_witness_poloidal_V"] + t["natural_witness_toroidal_V"], lower=True
    )
    obs, VS = dual_rows(natural_observer.T).T, _signed_work(natural_observer, S)
    adjoint_residual = obs.T + B @ magnetic_span_step(G, VS.T)
    rhs = np.column_stack((-r, adjoint_residual))
    directions = rhs / np.linalg.norm(rhs, axis=0)
    coordinates_new = solve_triangular(L.T, directions, lower=False) / D[:, None]
    natural = _signed_work(C, coordinates_new)
    # The lower block is the released, localized FACs; the upper block
    # is in compensated equation coordinates and must be unpacked.
    nold = len(C) - len(f["fine_coefficients"])
    old = physical_directions(natural[:nold], co)
    cross = B.T @ directions
    remove = magnetic_span_step(G, cross)
    # Schur complement after allowing all three previous fields to
    # readjust. Subtract their *measured* work from the new energy
    # lower bound. No observer is used to set the physical amplitude.
    Hfloor = b["poloidal_work_floor"] + b["toroidal_work_floor"]
    curvature = (directions[:, 0] @ Hfloor @ directions[:, 0] + cross[:, 0] @ remove[:, 0]).item()
    descent = -(directions[:, :1].T @ r).item()
    centre = (VS @ x)[:, 0]
    change = (obs @ directions + VS @ remove)[:, 0]
    if curvature <= 0 or descent <= 0:
        raise ValueError("The measured work must bound the physical descent step.")
    maximum = descent / curvature
    closest = np.clip(-(change @ centre) / (change @ change), 0, maximum)
    write_packet(
        output,
        dict(
            old_physical_currents=old,
            fine_coefficients=natural[nold:],
            natural_field_rates=natural,
            normalized_directions=directions,
            fixed_drive=k["fixed_drive"],
            base_natural_rates=S,
            base_natural_action=A,
            base_gram=G,
            base_coefficients=x[:, 0],
            normalized_base_action=B,
            normalized_upper_work=dual_rows(u)[:, 0],
            normalized_observer_V=obs,
            base_observer_V=VS,
            natural_observer_V=natural_observer,
            circuit_count=len(W),
            current_work_against_base=cross,
            forward_curvature_lower=curvature,
            forward_descent=descent,
            forward_amplitude_upper=maximum,
            forward_witness_reference_V=centre,
            forward_witness_change_V=change,
            forward_ray_rms_lower_V=np.linalg.norm(centre + closest * change) / np.sqrt(len(W)),
        ),
        dict(
            scope=retained_response_fields.__doc__,
            fields=["physical work residual", "first circuit adjoint", "second circuit adjoint"],
            base_mixtures_sha256=km["sha256"],
            equations_sha256=em["sha256"],
            bound_sha256=bm["sha256"],
            **{
                key: km[key]
                for key in (
                    "step_sha256",
                    "solution_sha256",
                    "sources_sha256",
                    "geometry_sha256",
                    "radial_sha256",
                    "preparation_sha256",
                    "toroidal_rule_sha256",
                    "poloidal_rule_sha256",
                    "rule",
                )
            },
            provenance=pr,
        ),
        source=__file__,
    )


def retained_switch_check(
    output,
    step,
    normalized,
    fields,
    equations,
    bound,
    previous,
    witnesses,
    poloidal,
    perimeters,
    parts,
    *,
    dual_metric_shell=None,
    freeze_field_pair=None,
):
    """Solve the physical correction; bound voltages with adjoints."""
    from switch_panel_currents import voltage_lower_witness

    pr = {}
    s, sm = read_arrays(step, pr, keys=["current_coordinates"])
    f, fm = read_arrays(normalized, pr, keys=["native_factor", "native_scale"])
    k, km = read_arrays(fields, pr)
    e, em = read_arrays(equations, pr, keys=["applied_work"])
    h, hm = read_arrays(bound, pr, keys=["poloidal_work_floor", "toroidal_work_floor"])
    v, vm = read_arrays(
        previous,
        pr,
        keys=["basis_poloidal_V", "basis_toroidal_V", "poloidal_work", "toroidal_work"],
    )
    w, wm = read_arrays(witnesses, pr, keys=["circuit_weights"])
    p, pm = read_arrays(
        poloidal, pr, keys=["observed_natural_action", "source_work", "volume_work"]
    )
    b, bm = read_arrays(perimeters, pr, keys=["poloidal_V", "footprint_offsets"])
    assert sm["sha256"] == fm["step_sha256"] == km["step_sha256"]
    assert fm["sha256"] in km["provenance"].values() and hm["sha256"] == km["bound_sha256"]
    assert vm["sha256"] == em["solved_sha256"] and em["sha256"] == km["equations_sha256"]
    assert vm["mixtures_sha256"] == wm["mixtures_sha256"] == km["base_mixtures_sha256"]
    assert pm["mixtures_sha256"] == bm["mixtures_sha256"] == km["sha256"]
    assert pm["radial_sha256"] == bm["radial_sha256"] == km["poloidal_rule_sha256"]
    if not bm["full_radial_support"]:
        raise ValueError("The Faraday check requires the whole-gap poloidal field.")
    t, (angular, radial, ns) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    _, tm = read_arrays(parts[0], pr, keys=[])
    assert radial == km["toroidal_rule_sha256"] and angular == km["rule"]
    assert vm["footprints_sha256"] == tm["footprints_sha256"] == bm["footprints_sha256"]

    # Same physical fields, measured two ways: volume/source energy
    # for their own work, natural current tests for all equation rows.
    S = np.column_stack((k["base_natural_rates"], k["natural_field_rates"]))
    new_action = p["observed_natural_action"] + np.vstack(
        (t["old_current_action"], t["fine_current_action"])
    )
    A = np.column_stack((k["base_natural_action"], new_action))
    original = v["poloidal_work"][:3, :3] + v["toroidal_work"][:3, :3]
    cross = k["current_work_against_base"]
    G = np.block([[original, cross], [cross.T, p["source_work"] + t["work"]]])
    load = e["applied_work"][:, None]
    work_replay = _signed_work(S.T, A) - G
    norm = np.sqrt(G.diagonal())
    L, D, C = f["native_factor"], f["native_scale"], s["current_coordinates"]
    B = np.column_stack(
        (
            k["normalized_base_action"],
            solve_triangular(L, _signed_work(C.T, new_action) / D[:, None], lower=True),
        )
    )

    # Drop the repeated control in each bank; neither these traces
    # nor their adjoints are used in the physical work equations.
    keep = np.delete(np.arange(len(b["poloidal_V"])), b["footprint_offsets"][:-1])
    P = np.column_stack((v["basis_poloidal_V"][:, :3], b["poloidal_V"][keep]))
    T = np.column_stack((v["basis_toroidal_V"][:, :3], tm["voltage_unit"] * t["perimeter_work"]))
    Q = np.linalg.qr(w["circuit_weights"], mode="reduced")[0]
    observer = k["normalized_observer_V"]
    observed = _signed_work(k["natural_observer_V"], S)
    floor = h["poloidal_work_floor"] + h["toroidal_work_floor"]
    # Only add work not already in the lower bound K. If H >= K
    # and D contains measured directions, project the positive form
    # H-K onto D. This exhausts its measured work on those fields,
    # without assuming anything about the unresolved complement.
    directions = k["normalized_directions"]
    known = floor @ directions
    remaining = G[3:, 3:] - directions.T @ known
    floor = floor + measured_work_floor(B[:, 3:] - known, remaining)
    upper = k["normalized_upper_work"][:, None]
    rates, residuals, replays, centres, shapes, limits = [], [], [], [], [], []
    for nf in (3, 4):
        y = magnetic_span_step(G[:nf, :nf], _signed_work(S[:, :nf].T, load))
        r = load + _signed_work(A[:, :nf], y)
        rates.append(np.pad(y[:, 0], (0, 4 - nf)))
        residual = solve_triangular(L, _signed_work(C.T, r) / D[:, None], lower=True)
        replays.append(np.linalg.norm(residual - (upper + B[:, :nf] @ y)) / np.linalg.norm(upper))
        residuals.append(np.linalg.norm(residual) / np.linalg.norm(upper))
        # An unrestricted solution must also satisfy the measured
        # test equations outside this trial: B.T dx = -S.T r. In
        # particular the adjoint right-hand sides need not vanish.
        for ntest in (nf, S.shape[1]):
            shift, site, radius = unresolved_voltage_ball(
                floor,
                B[:, :ntest],
                residual,
                observer,
                tested_residual=_signed_work(S[:, :ntest].T, r),
            )
            if radius.item() < 0:
                raise ValueError(
                    "Measured work and residual are incompatible with the energy floor."
                )
            centre = (observed[:, :nf] @ y + shift)[:, 0]
            shape = site * radius.item()
            q = voltage_lower_witness(centre, shape)
            centres.append(centre)
            shapes.append(shape)
            limits.append(max(0, q @ centre - np.sqrt(q @ shape @ q)) / np.sqrt(len(Q)))
    X = np.stack(rates, axis=1)
    # Keep the three base work equations and let only the fourth
    # amplitude vary. The closest possible voltage on this line is
    # a diagnostic of its span; it never sets the physical amplitude.
    R = (P + T)[:, :4]
    voltage = R @ X
    reequilibrate = magnetic_span_step(G[:3, :3], G[:3, 3:4])[:, 0]
    ray = R[:, 3] + R[:, :3] @ reequilibrate
    closest = np.linalg.lstsq(ray[:, None], -voltage[:, 0], rcond=None)[0].item()
    allowed = np.clip(closest, 0, k["forward_amplitude_upper"])
    # Independent check using *only* the original toroidal energy
    # floor. No projected remainder, affine voltage ball or fitted
    # circuit amplitude enters this inequality.
    dual_floor = h["toroidal_work_floor"]
    floor_source = hm["sha256"]
    if dual_metric_shell is not None:
        block, meta = read_arrays(dual_metric_shell, pr, keys=["toroidal_work_floor"])
        assert meta["response_sha256"] == fm["sha256"] and meta["rule"] == km["rule"]
        assert meta["radial_sha256"] == km["toroidal_rule_sha256"]
        assert meta["sha256"] in hm["provenance"].values()
        dual_floor, floor_source = block["toroidal_work_floor"], meta["sha256"]
    centre, shape, weights = dual_voltage_bound(
        dual_floor, B, residual, _signed_work(S.T, r), observer, observed[:, :4] @ X[:, 1:2]
    )
    max_radius = np.sqrt(np.linalg.eigvalsh(shape)[-1])
    if freeze_field_pair is not None:
        # A finer poloidal band adds a positive form to H. For one
        # signed circuit row we need its action on just two fixed
        # currents: the physical trial and its diagnostic adjoint.
        target, coordinates = freeze_field_pair
        co, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
        assert cm["sha256"] in km["provenance"].values()
        band, _ = read_arrays(perimeters, pr, keys=["degree"])
        np.testing.assert_array_equal(band["degree"], np.arange(1, 1 + max(band["degree"])))
        span = np.column_stack((np.pad(X[:, 1], (0, S.shape[1] - 4)), weights[:, 0]))
        pair = _signed_work(S, span)
        nold = len(k["old_physical_currents"])
        write_packet(
            target,
            dict(
                natural_field_rates=pair,
                old_physical_currents=physical_directions(pair[:nold], co),
                fine_coefficients=pair[nold:],
                base_natural_action=_signed_work(A, span),
                base_natural_observer_V=k["natural_observer_V"][:1],
                applied_work=load,
                work_floor=floor,
                base_degree=max(band["degree"]),
                circuit_weights=Q[:, :1],
            ),
            dict(
                scope="Frozen physical trial and first signed-circuit adjoint for a nested field check.",
                fields=["physical forward trial", "signed-circuit adjoint"],
                normalized_sha256=fm["sha256"],
                footprints_sha256=bm["footprints_sha256"],
                voltage_unit=tm["voltage_unit"],
                **{
                    key: km[key]
                    for key in (
                        "step_sha256",
                        "solution_sha256",
                        "sources_sha256",
                        "geometry_sha256",
                        "radial_sha256",
                        "poloidal_rule_sha256",
                    )
                },
                provenance=pr.copy(),
            ),
            source=__file__,
        )
    write_packet(
        output,
        dict(
            forward_coefficients=X,
            poloidal_V=P[:, :4] @ X,
            toroidal_V=T[:, :4] @ X,
            faraday_V=voltage,
            forward_ray_slope_V=ray,
            voltage_only_amplitude=closest,
            voltage_only_minimum_V=voltage[:, 0] + closest * ray,
            allowed_ray_minimum_V=voltage[:, 0] + allowed * ray,
            dual_centre_V=centre[:, 0],
            dual_shape_V2=shape,
            dual_bank_rms_lower_V=max(0, np.linalg.norm(centre) - max_radius) / np.sqrt(len(Q)),
            relative_work_residual=residuals,
            relative_residual_replay=replays,
            remaining_measured_work=remaining,
            forward_witness_replay_V=(Q.T @ (P + T) - observed)[:, :4] @ X,
            field_witness_replay_V=Q.T @ (P + T) - observed,
            normalized_mutual_work_replay=work_replay / np.outer(norm, norm),
            poloidal_source_minus_volume=p["source_work"] - p["volume_work"],
            toroidal_source_minus_volume=t["work"] - t["volume_work"],
            new_work=p["source_work"] + t["work"],
            forward_and_test_counts=[[3, 3], [3, S.shape[1]], [4, 4], [4, S.shape[1]]],
            voltage_centre_V=centres,
            voltage_shape_V2=shapes,
            bank_rms_lower_bound_V=limits,
        ),
        dict(
            scope=retained_switch_check.__doc__,
            forward_trials=["three base fields", "plus physical work residual only"],
            qualification="Bounds concern the retained discrete currents and measured field rules only.",
            shell_count=ns,
            fields_sha256=km["sha256"],
            bound_sha256=hm["sha256"],
            dual_floor_sha256=floor_source,
            footprints_sha256=bm["footprints_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def field_band_voltage(output, pair, step, normalized, field, work, perimeters):
    """Bound one circuit observable at two magnetic field resolutions.

    Orthogonal geographic degrees add magnetic work, not amplitudes of
    an energy norm. H_new = H_old + G with G positive, so the old
    energy floor still holds. Measure G on the fixed forward trial and
    diagnostic adjoint against *all* current equations. Neither current
    needs to be the exact finer-field solution for the bound to hold.
    """
    pr = {}
    k, km = read_arrays(pair, pr)
    s, sm = read_arrays(step, pr, keys=["current_coordinates"])
    n, nm = read_arrays(normalized, pr, keys=["native_factor", "native_scale"])
    g, gm = read_arrays(field, pr, keys=["degree"])
    p, pm = read_arrays(
        work,
        pr,
        keys=[
            "observed_natural_action",
            "natural_witness_poloidal_V",
            "source_work",
            "volume_work",
        ],
    )
    b, bm = read_arrays(perimeters, pr, keys=["poloidal_V", "degree", "footprint_offsets"])
    assert sm["sha256"] == km["step_sha256"] and nm["sha256"] == km["normalized_sha256"]
    assert all(m["mixtures_sha256"] == km["sha256"] for m in (gm, pm, bm))
    assert all(m["radial_sha256"] == km["poloidal_rule_sha256"] for m in (gm, pm, bm))
    assert gm["sha256"] in pm["provenance"].values() and pm["witness_sha256"] == km["sha256"]
    assert bm["footprints_sha256"] == km["footprints_sha256"] and bm["full_radial_support"]
    degrees = b["degree"]
    np.testing.assert_array_equal(degrees, np.unique(g["degree"]))
    np.testing.assert_array_equal(degrees, np.arange(int(k["base_degree"]) + 1, degrees[-1] + 1))
    S = k["natural_field_rates"]
    u = k["applied_work"]

    def normalized_rows(a):
        return solve_triangular(
            n["native_factor"],
            _signed_work(s["current_coordinates"].T, a) / n["native_scale"][:, None],
            lower=True,
        )

    # Cross the work cutoff with the observer cutoff on identical
    # currents, drive and sites. Only the diagonal is self-consistent.
    A, base_row = k["base_natural_action"], k["base_natural_observer_V"]
    G = p["observed_natural_action"]
    old_floor = k["work_floor"]
    new_floor = old_floor + measured_work_floor(normalized_rows(G), p["volume_work"])
    centres, radii = np.empty((2, 2)), np.empty((2, 2))
    for i, (action, floor) in enumerate(((A, old_floor), (A + G, new_floor))):
        r = u + action[:, :1]
        for j, obs in enumerate((base_row, base_row + p["natural_witness_poloidal_V"])):
            centre, shape, _ = dual_voltage_bound(
                floor,
                normalized_rows(action),
                normalized_rows(r),
                _signed_work(S.T, r),
                normalized_rows(obs.T).T,
                _signed_work(obs, S[:, :1]),
            )
            centres[i, j], radii[i, j] = centre.item(), np.sqrt(shape.item())
    lower = np.maximum(0, abs(centres) - radii) / np.sqrt(len(k["circuit_weights"]))

    keep = np.delete(np.arange(len(b["poloidal_V"])), b["footprint_offsets"][:-1])
    direct = _signed_work(k["circuit_weights"].T, b["poloidal_V"][keep])
    write_packet(
        output,
        dict(
            field_cutoffs=[k["base_degree"], degrees[-1]],
            centre_V=centres,
            uncertainty_V=radii,
            all_site_rms_lower_V=lower,
            high_band_direct_V=direct,
            high_band_reciprocal_V=_signed_work(p["natural_witness_poloidal_V"], S),
            high_band_source_work=p["source_work"],
            high_band_volume_work=p["volume_work"],
            high_band_tested_work=_signed_work(S.T, p["observed_natural_action"]),
        ),
        dict(scope=field_band_voltage.__doc__, frozen_pair_sha256=km["sha256"], provenance=pr),
        source=__file__,
    )


def separating_drive(centre, site, drive, physical_factor):
    """Maximize the normalized distance to zero over physical drives.

    The site and drive Grams refer to independent directions. A
    radius below the distance to zero gives a separating site sum.
    """
    weights = solve(site, centre, assume_a="pos")
    ratios, axes = eigh(centre.T @ weights, drive)
    d = axes[:, -1] / np.linalg.norm(physical_factor.T @ axes[:, -1])
    q = weights @ d
    return ratios, d, q / np.linalg.norm(q)


def check_zero_voltage(output, selection, observer, checks):
    """Freeze one physical drive and site combination across checks."""
    pr = {}
    s, sm = read_arrays(selection, pr)
    o, om = read_arrays(observer, pr, keys=["physical_drive_factor", "drives", "fixed_drive"])
    assert om["sha256"] in sm["provenance"].values()
    np.testing.assert_array_equal(o["drives"], s["drives"])
    np.testing.assert_array_equal(o["fixed_drive"], s["fixed_drive"])
    keys = ("full_voltage_centre_V", "site_gram", "drive_gram")
    ratios, d, q = separating_drive(*(s[key] for key in keys), o["physical_drive_factor"])
    bounds, distances = [], []
    for path in checks:
        a, am = read_arrays(path, pr, keys=[*keys, "apex_longitude_rad", "drives"])
        assert am["step_sha256"] == sm["step_sha256"]
        assert om["sha256"] in am["provenance"].values()
        np.testing.assert_array_equal(a["apex_longitude_rad"], s["apex_longitude_rad"])
        np.testing.assert_array_equal(a["drives"], s["drives"])
        C, W, D = (a[key] for key in keys)
        if C.ndim == 3:
            # A nested comparison stores the full current space last.
            C, W, D = C[-1], W[-1], D[-1]
        radius = np.sqrt((q @ W @ q) * (d @ D @ d))
        bounds.append(q @ C @ d + np.array([-radius, radius]))
        G = C.T @ solve(W, C, assume_a="pos")
        distances.append([v @ G @ v / (v @ D @ v) for v in (s["fixed_drive"], d)])
    write_packet(
        output,
        dict(
            selected_drive=d,
            site_weights=q,
            fixed_drive=s["fixed_drive"],
            drives=s["drives"],
            apex_longitude_rad=s["apex_longitude_rad"],
            selection_squared_distances=ratios,
            squared_distance_to_zero=distances,
            signed_bounds_V=bounds,
        ),
        dict(
            scope=check_zero_voltage.__doc__,
            step_sha256=sm["step_sha256"],
            selection_sha256=sm["sha256"],
            checks=[path.name for path in checks],
            distance_drives=["original fixed", "same selected drive"],
            provenance=pr,
        ),
        source=__file__,
    )


def shell_observations(
    output,
    solution,
    step,
    comparison,
    coordinates,
    rings,
    fields,
    *,
    refined_perimeters=None,
    extensions=(),
    geographic_observer=None,
):
    """Separate mesh effects on rates, circuit flux, and energy."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    k, km = read_arrays(step, pr)
    t, tm = read_arrays(comparison, pr, keys=["fixed_drive", "native_V", "apex_longitude_rad"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert tm["step_sha256"] == km["sha256"] and km["solution_sha256"] == sm["sha256"]
    assert cm["sha256"] in tm["provenance"].values()
    parent = km["sha256"]
    native_V = t["native_V"][-1]
    widths = {parent: k["current_coordinates"].shape[1]}
    increments = {}
    for child, check in extensions:
        # Shell actions are stored on physical FACs and sheets, not
        # truncated to the trial space that originally requested them.
        k1, km1 = read_arrays(child, pr)
        o, om = read_arrays(check, pr, keys=["observed_V", "apex_longitude_rad", "fixed_drive"])
        assert km1["step_sha256"] == km["sha256"] and om["step_sha256"] == km1["sha256"]
        n = k["current_coordinates"].shape[1]
        for key in (
            "geometry_sha256",
            "preparation_sha256",
            "solution_sha256",
            "radial_sha256",
            "sources_sha256",
            "rule",
        ):
            assert km1[key] == km[key]
        np.testing.assert_array_equal(k["current_coordinates"], k1["current_coordinates"][:, :n])
        np.testing.assert_array_equal(k["drives"], k1["drives"])
        np.testing.assert_array_equal(k["span_coefficients"][-1], k1["span_coefficients"][0, :n])
        np.testing.assert_array_equal(k1["span_coefficients"][0, n:], 0)
        np.testing.assert_array_equal(o["apex_longitude_rad"], t["apex_longitude_rad"])
        np.testing.assert_array_equal(o["fixed_drive"], t["fixed_drive"])
        widths[km1["sha256"]] = k1["current_coordinates"].shape[1]
        increments[km1["sha256"]] = (
            km["sha256"],
            k1["span_coefficients"][-1] - k1["span_coefficients"][0],
        )
        k, km, native_V = k1, km1, o["observed_V"]
    C, P, U = k["current_coordinates"], k["poloidal_work"], k["upper_work"]
    bases, actions, perimeters = [], [], []
    floor = np.zeros_like(P)
    replay, min_eigenvalue = [], []
    for i, (mixtures, shells) in enumerate(fields):
        m, mm = read_arrays(mixtures, pr, keys=["coordinates"])
        S = m["coordinates"]
        owner = parent if i == 0 else mm["step_sha256"]
        if i == 0:
            assert mm["sha256"] in tm["provenance"].values()
        elif owner == parent:
            assert mm["comparison_sha256"] == tm["sha256"]
        elif "parent_sha256" in mm:
            previous, delta = increments[owner]
            assert mm["parent_sha256"] == previous
            np.testing.assert_array_equal(S, delta)
        else:
            assert mm["rule"] == tm["refined_rule"]
            assert mm["comparison_sha256"] in mm["provenance"].values()
        if S.shape[0] != widths[owner]:
            raise ValueError("The field must use the coordinates of its measured current space.")
        S = np.pad(S, ((0, C.shape[1] - widths[owner]), (0, 0)))
        parts = sorted(shells.glob("s*.npz"))
        a, (rule, radial, ns) = integrated_shells(
            parts, km["preparation_sha256"], pr, response_hash=mm["sha256"]
        )
        assert (
            rule == tm["refined_rule"]
            and radial == km["radial_sha256"]
            and ns == tm["shell_count"]
        )
        actions.append(
            _signed_work(C.T, np.vstack((a["old_current_action"], a["fine_current_action"])))
        )
        perimeters.append(sm["voltage_unit"] * a["perimeter_work"])
        bases.append(S)
        if i == 0:
            # Use the same energy floor before and after adding residual
            # responses. No inferred mutual work is needed.
            for part in parts:
                b, _ = read_arrays(
                    part, pr, keys=["volume_work", "old_current_action", "fine_current_action"]
                )
                J = _signed_work(
                    C.T, np.vstack((b["old_current_action"], b["fine_current_action"]))
                )
                G = b["volume_work"]
                norm = np.sqrt(np.outer(G.diagonal(), G.diagonal()))
                replay.append(np.linalg.norm((S.T @ J - G) / norm, 2))
                min_eigenvalue.append(np.linalg.eigvalsh(G / norm)[0])
                floor += measured_work_floor(J, G)

    S = np.column_stack(bases)
    T = np.column_stack(actions)
    B = P @ S + T
    H = P + k["toroidal_work"]
    y0 = magnetic_span_step(S.T @ H @ S, S.T @ U)
    y1 = magnetic_span_step(S.T @ B, S.T @ U)
    # Observe each rate with each field mesh. Only T changes; P and
    # the physical footprint are the same in all four comparisons.
    R0 = (k["basis_poloidal_V"] + k["basis_toroidal_V"]) @ S
    R1 = k["basis_poloidal_V"] @ S + np.column_stack(perimeters)
    geographic = np.array([[R @ y for y in (y0, y1)] for R in (R0, R1)])
    R, longitude = [], []
    for path in rings:
        o, om = read_arrays(path, pr)
        np.testing.assert_array_equal(o["fixed_drive"], t["fixed_drive"])
        R.append(trial_flux_rows(C, c, *ring_field_rows(km, o, om)).sum(0)[1:])
        longitude.extend(o["apex_longitude_rad"][1:])
    R = np.vstack(R)
    np.testing.assert_array_equal(longitude, t["apex_longitude_rad"])
    native_R, extra = R, {}
    observer_rule = km["rule"]
    if refined_perimeters is not None:
        a, am = read_arrays(refined_perimeters, pr)
        assert am["step_sha256"] == km["sha256"] and am["rule"] == rule
        np.testing.assert_array_equal(a["paths"], k["paths"])
        np.testing.assert_array_equal(a["apex_longitude_rad"], longitude)
        n = len(longitude)
        np.testing.assert_array_equal(R, (a["poloidal_V"] + a["native_toroidal_V"])[:n])
        R = (a["poloidal_V"] + a["refined_toroidal_V"])[:n]
        observer_rule = rule
        # The control fields were also solved in the opposite direction:
        # put the current on the shell, then integrate its flux.
        control_replay = a["refined_toroidal_V"][n:] @ S - np.column_stack(perimeters)
        extra = dict(
            crossed_ring_V=np.array([[A @ S @ y for y in (y0, y1)] for A in (native_R, R)]),
            reciprocal_control_work_difference_V=control_replay,
            reciprocal_control_rate_difference_V=np.stack(
                (control_replay @ y0, control_replay @ y1)
            ),
        )
    # The rings and optional geographic probes bound a *single*
    # correction to the same free rates. Only the observer changes.
    nr = len(R)
    if geographic_observer is not None:
        g, gm = read_arrays(geographic_observer, pr)
        for key in ("geometry_sha256", "solution_sha256", "sources_sha256"):
            assert gm[key] == km[key]
        np.testing.assert_array_equal(g["drives"], k["drives"])
        np.testing.assert_array_equal(g["fixed_drive"], t["fixed_drive"])
        G = trial_flux_rows(C, c, g["old_source_V"], g["fine_source_V"]).sum(axis=0)
        R = np.vstack((R, G))
    centre, sites, drives = unresolved_voltage_ball(P + floor, B, B @ y1 + U, R)
    centre += R @ S @ y1
    if geographic_observer is not None:
        extra.update(
            probe_cases=g["cases"],
            probe_centre_V=centre[nr:],
            probe_site_gram=sites[nr:, nr:],
            ring_probe_gram=sites[:nr, nr:],
        )
    write_packet(
        output,
        dict(
            paths=k["paths"],
            field_coordinates=S,
            refined_toroidal_action=T,
            toroidal_work_lower_bound=floor,
            field_amplitudes=np.stack((y0, y1)),
            geographic_V=geographic,
            native_geographic_replay_V=geographic[0, 0]
            - (k["native_poloidal_V"] + k["native_toroidal_V"])[-1],
            apex_longitude_rad=longitude,
            fixed_drive=t["fixed_drive"],
            drives=k["drives"],
            refined_V=R[:nr] @ S @ y1,
            native_ring_replay_V=native_R @ S @ y0 - native_V,
            full_voltage_centre_V=centre[:nr],
            site_gram=sites[:nr, :nr],
            drive_gram=drives,
            block_normalized_gram_error=replay,
            block_minimum_normalized_energy=min_eigenvalue,
            **extra,
        ),
        dict(
            scope=shell_observations.__doc__,
            step_sha256=km["sha256"],
            shell_count=ns,
            rule=rule,
            observer_rule=observer_rule,
            radial_sha256=radial,
            field_counts=[s.shape[1] for s in bases],
            field_amplitude_axes=["native or refined work", "measured field", "drive"],
            geographic_axes=[
                "observer mesh: native, refined",
                "rate mesh: native, refined",
                "path",
                "drive",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def prepare(output, step, mixtures, comparison, coordinates):
    """Generate three current mixtures without changing the model."""
    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "drives",
            "current_coordinates",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "old_physical_currents",
        ],
    )
    if mixtures is None:
        t, tm = read_arrays(comparison, pr, keys=["field_coordinates", "refined_toroidal_action"])
        S, T, rule = t["field_coordinates"], t["refined_toroidal_action"], tm["rule"]
    else:
        m, mm = read_arrays(mixtures, pr, keys=["coordinates"])
        t, tm = read_arrays(comparison, pr, keys=["refined_action"])
        assert mm["sha256"] in tm["provenance"].values()
        S, T, rule = m["coordinates"], t["refined_action"], tm["refined_rule"]
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert tm["step_sha256"] == km["sha256"]
    assert cm["sha256"] in tm["provenance"].values()
    P = k["poloidal_work"]
    Z = correction_fields(P + k["toroidal_work"], k["upper_work"], S, P @ S + T)
    write_current_fields(
        output, Z, k, km, c, pr, scope=prepare.__doc__, comparison_sha256=tm["sha256"], rule=rule
    )


def source_increment(output, step, coordinates):
    """Measure the change field, not two nearly equal total fields."""
    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=["current_coordinates", "old_physical_currents", "span_coefficients", "drives"],
    )
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert cm["geometry_sha256"] == km["geometry_sha256"]
    X = k["span_coefficients"]
    write_current_fields(
        output,
        X[-1] - X[0],
        k,
        km,
        c,
        pr,
        scope=source_increment.__doc__,
        parent_sha256=km["step_sha256"],
    )


def write_current_fields(output, Z, k, km, c, pr, **definition):
    """Pass each field's physical FACs and sheets to the shell solve."""
    J = k["current_coordinates"] @ Z
    n = k["old_physical_currents"].shape[1]
    write_packet(
        output,
        dict(
            coordinates=Z,
            old_physical_currents=physical_directions(J[:n], c),
            fine_coefficients=J[n:],
            drives=k["drives"],
        ),
        dict(
            **definition,
            step_sha256=km["sha256"],
            geometry_sha256=km["geometry_sha256"],
            preparation_sha256=km["preparation_sha256"],
            solution_sha256=km["solution_sha256"],
            sources_sha256=km["sources_sha256"],
            radial_sha256=km["radial_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(output, step, mixtures, comparison, corrections, shells, coordinates, rings):
    """Re-solve and enclose changes on the fixed physical circuits."""
    pr = {}
    k, km = read_arrays(step, pr)
    m, mm = read_arrays(mixtures, pr, keys=["coordinates"])
    t, tm = read_arrays(
        comparison, pr, keys=["refined_action", "native_V", "fixed_drive", "apex_longitude_rad"]
    )
    z, zm = read_arrays(corrections, pr, keys=["coordinates"])
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert (
        zm["step_sha256"] == tm["step_sha256"] == km["sha256"]
        and zm["comparison_sha256"] == tm["sha256"]
    )
    assert mm["sha256"] in tm["provenance"].values() and cm["sha256"] in tm["provenance"].values()
    a, (rule, radial, ns) = integrated_shells(
        sorted(shells.glob("s*.npz")), km["preparation_sha256"], pr, response_hash=zm["sha256"]
    )
    assert rule == tm["refined_rule"] and radial == km["radial_sha256"] and ns == tm["shell_count"]
    S, Z, C = m["coordinates"], z["coordinates"], k["current_coordinates"]
    T = t["refined_action"]
    Tz = _signed_work(C.T, np.vstack((a["old_current_action"], a["fine_current_action"])))
    R, lon = [], []
    for path in rings:
        r, rm = read_arrays(path, pr)
        np.testing.assert_array_equal(r["fixed_drive"], t["fixed_drive"])
        R.append(trial_flux_rows(C, c, *ring_field_rows(km, r, rm)).sum(0)[1:])
        lon.extend(r["apex_longitude_rad"][1:])
    np.testing.assert_array_equal(lon, t["apex_longitude_rad"])
    R = np.vstack(R)
    P, U = k["poloidal_work"], k["upper_work"]
    native = k["span_coefficients"][-1]
    measured = t["native_V"][-1]
    states, defects, volts, centres, sites, drives = [], [], [], [], [], []
    for Y, magnetic in ((S, T), (np.column_stack((S, Z)), np.column_stack((T, Tz)))):
        B = P @ Y + magnetic
        x = magnetic_span_step(Y.T @ B, Y.T @ U)
        residual = B @ x + U
        V = measured + R @ (Y @ x - native)
        centre, site, drive = unresolved_voltage_ball(P, B, residual, R)
        states.append(Y @ x)
        defects.append(residual)
        volts.append(V)
        centres.append(V + centre)
        sites.append(site)
        drives.append(drive)
    write_packet(
        output,
        dict(
            drives=k["drives"],
            fixed_drive=t["fixed_drive"],
            apex_longitude_rad=lon,
            span_coefficients=states,
            retained_residual=defects,
            native_V=measured,
            refined_V=volts,
            full_voltage_centre_V=centres,
            site_gram=sites,
            drive_gram=drives,
            old_to_new_work=S.T @ Tz,
            new_to_old_work=Z.T @ T,
            new_work=Z.T @ Tz,
            source_work=a["work"],
            volume_work=a["volume_work"],
        ),
        dict(
            scope=compare.__doc__,
            step_sha256=km["sha256"],
            corrections_sha256=zm["sha256"],
            geometry_sha256=km["geometry_sha256"],
            rule=rule,
            radial_sha256=radial,
            shell_count=ns,
            solves=[
                "previously tested fields",
                "plus residual responses; all inside the same retained space",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for fn, args in (
        (
            retained_response_fields,
            "output step normalized mixtures equations poloidal_rows toroidal_rows bound coordinates",
        ),
        (
            retained_switch_check,
            "output step normalized fields equations bound previous witnesses poloidal perimeters",
        ),
        (prepare, "output step mixtures comparison coordinates"),
        (source_increment, "output step coordinates"),
        (field_band_voltage, "output pair step normalized field work perimeters"),
        (compare, "output step mixtures comparison corrections shells coordinates"),
        (shell_observations, "output solution step comparison coordinates"),
        (check_zero_voltage, "output selection observer"),
    ):
        p = modes.add_parser(fn.__name__, help=fn.__doc__)
        for name in args.split():
            if fn is prepare and name == "mixtures":
                p.add_argument(
                    name, type=Path, nargs="?", help="Separate basis for older work packets."
                )
            else:
                p.add_argument(name, type=Path)
        if fn in (compare, shell_observations):
            p.add_argument("rings", nargs="+", type=Path)
        if fn is check_zero_voltage:
            p.add_argument("checks", nargs="+", type=Path)
        if fn is retained_switch_check:
            p.add_argument("parts", nargs="+", type=Path)
            p.add_argument(
                "--dual-metric-shell",
                type=Path,
                help="Use only this certified shell bound in the independent dual-residual check.",
            )
            p.add_argument(
                "--freeze-field-pair",
                type=Path,
                nargs=2,
                metavar=("OUTPUT", "CURRENT_COORDINATES"),
                help="Keep a forward trial and adjoint to test a finer positive field band.",
            )
        if fn is shell_observations:
            p.add_argument(
                "--extension",
                dest="extensions",
                action="append",
                default=[],
                type=Path,
                nargs=2,
                metavar=("STEP", "NATIVE_RING_CHECK"),
            )
            p.add_argument("--refined-perimeters", type=Path)
            p.add_argument(
                "--geographic-observer",
                type=Path,
                help="Bound the same full rates on these fixed geographic circuits.",
            )
            p.add_argument(
                "--fields",
                type=Path,
                nargs=2,
                action="append",
                required=True,
                metavar=("MIXTURES", "SHELLS"),
            )
        p.set_defaults(fn=fn)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
