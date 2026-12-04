"""Advance the magnetic-current solve from its complete work residual.

The added FAC shapes stay fixed and their amplitudes remain free.
Improve the response of the original currents and sheets outside
the measured span. Use the old inverse only as a preconditioner.
Reuse the mutual work with every previous field. On the common
field mesh, integrate both components of each new magnetic field.
There is no footprint, angular filter or change of boundary drive.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from green_switch_iteration import (
    _direction_sources,
    _green_work,
    _signed_work,
    green_perimeter_work,
    magnetic_span_step,
)
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.blas import dtrmm
from scripts.tools.observe_coupled_fields import read_arrays


def old_current_directions(factor, scale, residual, old_basis, old_action, old_gram):
    """Precondition the residual and omit already measured fields."""
    raw = -cho_solve((factor, True), residual / scale[:, None]) / scale[:, None]
    return raw + old_basis @ magnetic_span_step(old_gram, _signed_work(old_action.T, raw))


def restricted_current_directions(factor, scale, selected_work, selected):
    """Relax the selected currents in the prior metric, in row order."""
    # H0 = diag(scale) L L.T diag(scale). Restrict H0 before solving;
    # restricting the unrestricted response is not the same problem.
    rows = factor[selected]
    metric = cho_factor(rows @ rows.T, lower=True)
    W = np.zeros((len(scale), selected_work.shape[1]), dtype=selected_work.dtype)
    W[selected] = -cho_solve(metric, selected_work / scale[selected, None]) / scale[selected, None]
    return W


def family_current_directions(factor, scale, residual, periodic, cells):
    """Separate smooth, additional cell and remaining responses.

    Relax the earlier currents again each time a family is added.
    Differences between nested solves are orthogonal in the original
    work metric. The actual field of each difference must be measured.
    """
    joint = np.concatenate((periodic, cells))
    smooth = restricted_current_directions(factor, scale, residual[periodic], periodic)
    closed = restricted_current_directions(factor, scale, residual[joint], joint)
    full = -cho_solve((factor, True), residual / scale[:, None]) / scale[:, None]
    return np.column_stack((smooth, closed - smooth, full - closed))


def upper_work_by_drive(load, drives, currents, recorded):
    """Check each independent upper load before combining drives."""
    upper = load @ drives
    np.testing.assert_allclose(
        _signed_work(currents[: len(upper)].T, upper), recorded, rtol=2e-13, atol=1e-15
    )
    return upper


def physical_directions(equation, coordinates):
    """Unpack signed coordinates into physical FACs and sheets."""
    physical = equation.copy()
    at, change = coordinates["replaced"], coordinates["change"]
    physical[at] = 0
    physical[: len(change)] += change @ equation[at]
    return physical


def retained_switch_sources(output, step, mixtures, coordinates):
    """Express every retained current in original magnetic energy units.

    If H0=D L L.T D, use current amplitudes D^-1 L^-T z. This
    changes coordinates, not physical sources or the new energy.
    """
    pr = {}
    s, sm = read_arrays(step, pr, keys=["current_coordinates", "poloidal_work", "toroidal_work"])
    k, km = read_arrays(
        mixtures, pr, keys=["actual_fields", "old_physical_currents", "fine_coefficients"]
    )
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert sm["sha256"] == km["step_sha256"] and cm["sha256"] in km["provenance"].values()
    C, nold = s["current_coordinates"], len(k["old_physical_currents"])
    old = physical_directions(C[:nold], c)
    fine = C[nold:]
    H0 = s["poloidal_work"] + s["toroidal_work"]
    D = np.sqrt(H0.diagonal())
    L = np.linalg.cholesky(H0 / np.outer(D, D))
    current = np.vstack((old, fine))
    normalized = solve_triangular(L, (current / D).T, lower=True).T
    base = L.T @ (D[:, None] * k["actual_fields"])
    write_packet(
        output,
        dict(
            old_physical_currents=normalized[:nold],
            fine_coefficients=normalized[nold:],
            native_scale=D,
            native_factor=L,
            base_fields=base,
            physical_replay=_signed_work(normalized, base)
            - np.vstack((k["old_physical_currents"], k["fine_coefficients"])),
        ),
        dict(
            scope=retained_switch_sources.__doc__,
            base_mixtures_sha256=km["sha256"],
            **{
                key: km[key]
                for key in (
                    "step_sha256",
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


def joint_switch_directions(base, action, upper, retained, retained_metric, factor, scale, closed):
    """Separate same-trial readjustment from original-current release.

    The reference inverses choose search directions only. Remove their
    measured magnetic projections onto the base fields. Actual new
    fields must be integrated before any of their amplitudes are set.
    """
    G = _signed_work(base.T, action)
    y = magnetic_span_step(G, _signed_work(base.T, upper[:, None]))
    residual = upper[:, None] + action @ y
    nold = len(scale)
    within = retained @ magnetic_span_step(retained_metric, _signed_work(retained.T, residual))
    smooth = restricted_current_directions(factor, scale, residual[closed], closed)
    full = -cho_solve((factor, True), residual[:nold] / scale[:, None]) / scale[:, None]
    raw = np.column_stack(
        (
            within,
            np.pad(np.column_stack((smooth, full - smooth)), ((0, len(upper) - nold), (0, 0))),
        )
    )
    remove = magnetic_span_step(G, _signed_work(action.T, raw))
    Z = raw + base @ remove
    return y[:, 0], residual[:, 0], Z, raw, remove


def prepare_joint_switch(
    output, solution, step, mixtures, prior, coordinates, poloidal, toroidal, rule
):
    """Choose three current corrections from the complete joint work."""
    from apex_current_split import periodic_current_indices

    pr = {}
    s, sm = read_arrays(
        step,
        pr,
        keys=["current_coordinates", "poloidal_work", "toroidal_work", "upper_work", "drives"],
    )
    k, km = read_arrays(
        mixtures,
        pr,
        keys=["actual_fields", "fixed_drive", "old_physical_currents", "fine_coefficients"],
    )
    f, fm = read_arrays(prior, pr, keys=["factor", "scale", "upper_work", "replaced"])
    co, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    sol, mm = read_arrays(solution, pr, keys=["old_indices"])
    _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert (
        parent["sha256"] == mm["baseline_sha256"]
        and mm["sha256"] == fm["solution_sha256"] == km["solution_sha256"]
    )
    assert fm["coordinates_sha256"] == cm["sha256"] and cm["sha256"] in km["provenance"].values()
    p, pm = read_arrays(poloidal, pr, keys=["observed_natural_action", "source_work"])
    t, tm = read_arrays(toroidal, pr, keys=["observed_natural_action", "source_work"])
    _, rm = read_arrays(rule, pr, keys=[])
    assert sm["sha256"] == km["step_sha256"] == pm["step_sha256"] == tm["step_sha256"]
    assert tm["mixtures_sha256"] == pm["mixtures_sha256"] == km["sha256"]
    assert (
        pm["radial_sha256"] == rm["sha256"] and tm["radial_sha256"] == rm["original_rule_sha256"]
    )
    C = s["current_coordinates"]
    nold = len(f["scale"])
    closed = periodic_current_indices(
        parent["coarse_edges"], parent["order"], sol["old_indices"], mm["old_count"], nold
    )
    # Only open original currents receive upper work; the 15 added
    # FACs and the full smooth lower-to-lower family receive none.
    old_upper = upper_work_by_drive(f["upper_work"], s["drives"], C, s["upper_work"])
    np.testing.assert_array_equal(old_upper[closed], 0)
    upper = np.r_[old_upper @ k["fixed_drive"], np.zeros(len(C) - nold)]
    B = _signed_work(C, k["actual_fields"])
    A = p["observed_natural_action"] + t["observed_natural_action"]
    H = s["poloidal_work"] + s["toroidal_work"]
    field_work = p["source_work"] + t["source_work"]
    check = _signed_work(B.T, A) - field_work
    normalization = np.sqrt(np.outer(field_work.diagonal(), field_work.diagonal()))
    np.testing.assert_allclose(check / normalization, 0.0, atol=1e-7)
    y, r, Z, raw, shift = joint_switch_directions(
        B, A, upper, C, H, f["factor"], f["scale"], closed
    )
    derivative = _signed_work(Z.T, r[:, None])[:, 0]
    if not np.all(derivative < 0):
        raise ValueError(
            "A proposed current change is not a descent direction for the measured work."
        )
    # Unpack small signed physical currents before adding the change
    # in the base fields; do not subtract already integrated energies.
    old = physical_directions(raw[:nold], co) + _signed_work(k["old_physical_currents"], shift)
    fine = raw[nold:] + _signed_work(k["fine_coefficients"], shift)
    natural = np.column_stack((B, Z))
    write_packet(
        output,
        dict(
            old_physical_currents=np.column_stack((k["old_physical_currents"], old)),
            fine_coefficients=np.column_stack((k["fine_coefficients"], fine)),
            natural_field_rates=natural,
            fixed_drive=k["fixed_drive"],
            base_coefficients=y,
            base_residual=r,
            first_variation=derivative,
            work_against_base=_signed_work(Z.T, A),
            base_test_minus_field_work=check,
            applied_work=_signed_work(natural.T, upper[:, None])[:, 0],
        ),
        dict(
            scope=prepare_joint_switch.__doc__,
            base_mixtures_sha256=km["sha256"],
            poloidal_rule_sha256=rm["sha256"],
            toroidal_rule_sha256=tm["radial_sha256"],
            fields=[
                *km["fields"],
                "within retained currents",
                "smooth closed currents",
                "remaining original currents",
            ],
            **{
                key: km[key]
                for key in (
                    "step_sha256",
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


def current_trial_rates(work, applied_work, active_sets):
    """Solve the work equations in each named current space."""
    rates = np.zeros((len(work), len(active_sets)))
    for i, active in enumerate(active_sets):
        H = work[np.ix_(active, active)]
        rates[active, i] = magnetic_span_step(H, applied_work[active, None])[:, 0]
    return rates


def solve_joint_switch(output, mixtures, poloidal, flux, parts):
    """Re-solve measured magnetic work; test held-out circuits."""
    from shared_switch_work import integrated_shells

    pr = {}
    k, km = read_arrays(
        mixtures,
        pr,
        keys=["natural_field_rates", "applied_work", "base_coefficients", "first_variation"],
    )
    p, pm = read_arrays(poloidal, pr, keys=["source_work", "volume_work"])
    v, vm = read_arrays(flux, pr, keys=["poloidal_V", "footprint_offsets"])
    assert km["sha256"] == pm["mixtures_sha256"] == vm["mixtures_sha256"]
    assert (
        pm["radial_sha256"] == vm["radial_sha256"] == km["poloidal_rule_sha256"]
        and vm["full_radial_support"]
    )
    t, (angular, radial, _) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    _, tm = read_arrays(parts[0], pr, keys=[])
    assert radial == km["toroidal_rule_sha256"] and angular == km["rule"]
    assert vm["footprints_sha256"] == tm["footprints_sha256"]
    rows = np.delete(np.arange(len(v["poloidal_V"])), v["footprint_offsets"][:-1])
    vp = v["poloidal_V"][rows]
    vt = tm["voltage_unit"] * t["perimeter_work"]
    P = p["source_work"].sum(axis=0)
    H = P + t["work"]
    u = k["applied_work"]
    # Only the named physical currents change between nested solves.
    sets = ([0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 3, 4])
    rates = current_trial_rates(H, u, sets)

    # Observation only: keep the parent work equation, drop all the
    # others. Any attainable voltage is b plus a mixture of changes.
    # Its orthogonal component cannot be removed by tuning amplitudes.
    R = vp + vt
    b = -R[:, 0] * (u[0] / H[0, 0])
    invariant = []
    for _, *free in sets:
        changes = R[:, free] - np.outer(R[:, 0], H[0, free] / H[0, 0])
        # Distinct currents need not have independent circuit traces.
        invariant.append(b - changes @ np.linalg.lstsq(changes, b, rcond=None)[0])
    base = rates[:, 0]
    work_scale = np.sqrt(H.diagonal())
    write_packet(
        output,
        dict(
            coefficients=rates,
            residual_on_tested_currents=H @ rates + u[:, None],
            scaled_work_eigenvalues=np.linalg.eigvalsh(H / np.outer(work_scale, work_scale)),
            poloidal_work=P,
            toroidal_work=t["work"],
            poloidal_source_minus_volume=P - p["volume_work"].sum(axis=0),
            toroidal_source_minus_volume=t["work"] - t["volume_work"],
            basis_poloidal_V=vp,
            basis_toroidal_V=vt,
            poloidal_V=vp @ rates,
            toroidal_V=vt @ rates,
            faraday_V=R @ rates,
            parent_work_invariant_V=np.column_stack(invariant),
            base_rate_replay=base[:2] - k["base_coefficients"],
            first_variation_replay=(H @ base + u)[2:] - k["first_variation"],
            toroidal_test_replay=_signed_work(
                k["natural_field_rates"].T,
                np.vstack((t["old_current_action"], t["fine_current_action"])),
            )
            - t["work"],
        ),
        dict(
            scope=solve_joint_switch.__doc__,
            mixtures_sha256=km["sha256"],
            step_sha256=km["step_sha256"],
            footprints_sha256=tm["footprints_sha256"],
            active_field_indices=[list(i) for i in sets],
            fields=km["fields"],
            parent_work_invariant="Its RMS bounds the bank RMS, not the voltage at any individual site.",
            note="Measured search spaces, not the unrestricted current solve or a time trajectory.",
            provenance=pr,
        ),
        source=__file__,
    )


def original_current_mixtures(fields, nold):
    """Remove the base fields to recover the two original currents."""
    fine = fields[nold:]
    base = fine[:, :2]
    norm = np.linalg.norm(base, axis=0)
    subtract, _, rank, _ = np.linalg.lstsq(base / norm, fine[:, 3:], rcond=None)
    if rank != 2:
        raise ValueError("The added FAC rows do not distinguish the two base fields.")
    pure = np.vstack((-subtract / norm[:, None], np.zeros((1, 2)), np.eye(2)))
    if np.any(
        np.linalg.norm(_signed_work(fine, pure), axis=0)
        > 1e-11 * np.linalg.norm(fine[:, 3:], axis=0)
    ):
        raise ValueError("The supposedly original current still includes a new FAC.")
    return pure


def switch_radial_work(
    output,
    mixtures,
    prior,
    native_work,
    field,
    solved,
    parts,
    *,
    refinements,
    signed_circuits=None,
):
    """Separate source and radial-field errors on the same FACs.

    Re-solve the five measured amplitudes at each field resolution with
    fixed currents, boundary work and toroidal energy. Observe all rates
    with the same independent Green-field circuits, never the work rows.
    """
    from periodic_radial_reconstruction import spline_poloidal_work
    from poloidal_current_spectrum import ordered_switch_samples

    pr = {}
    k, km = read_arrays(mixtures, pr, keys=["natural_field_rates", "applied_work"])
    f, fm = read_arrays(prior, pr, keys=["factor", "scale", "toroidal_work"])
    _, nm = read_arrays(native_work, pr, keys=[])
    p, pm = read_arrays(
        field,
        pr,
        keys=["degree", "order", "source_radii", "radial_edges", "offsets", "source_work"],
    )
    a, am = read_arrays(
        solved,
        pr,
        keys=[
            "toroidal_work",
            "poloidal_work",
            "basis_poloidal_V",
            "basis_toroidal_V",
            "coefficients",
        ],
    )
    assert pm["mixtures_sha256"] == am["mixtures_sha256"] == km["sha256"]
    assert pm["sha256"] in am["provenance"].values() and fm["sha256"] in km["provenance"].values()
    assert (
        nm["sha256"] in fm["provenance"].values()
        and nm["geometry_sha256"] == pm["geometry_sha256"]
    )
    rr = p["source_radii"]
    ell, m, J, _ = ordered_switch_samples(parts, rr, range(len(rr)), pm["radial_sha256"], km, pr)
    np.testing.assert_array_equal(ell, p["degree"])
    np.testing.assert_array_equal(m, p["order"])
    degree, native_panels = nm["rule"][:2]
    np.testing.assert_array_equal(np.unique(ell), np.arange(1, degree + 1))
    np.testing.assert_allclose(p["source_work"].sum(0), a["poloidal_work"], rtol=1e-12)
    panels = native_panels * np.asarray(refinements)
    spline = np.stack(
        [
            spline_poloidal_work(ell, rr, p["radial_edges"], p["offsets"], J, count)
            for count in panels
        ]
    )
    nold = len(f["scale"])
    pure = original_current_mixtures(k["natural_field_rates"], nold)
    X = _signed_work(k["natural_field_rates"][:nold], pure)
    B = dtrmm(1.0, f["factor"], f["scale"][:, None] * X, lower=1, trans_a=1)
    old_T = X.T @ (f["toroidal_work"] @ X)
    R = a["basis_poloidal_V"] + a["basis_toroidal_V"]
    rates, invariants = [], []
    for P in [*spline.sum(axis=1), a["poloidal_work"]]:
        H = P + a["toroidal_work"]
        rates.append(magnetic_span_step(H, k["applied_work"][:, None])[:, 0])
        # Keep both base equations, release all three other amplitudes.
        # The component outside their circuit span is irreducible.
        base = H[:2, :2]
        v = R[:, :2] @ magnetic_span_step(base, k["applied_work"][:2, None])
        dv = R[:, 2:] + R[:, :2] @ magnetic_span_step(base, H[:2, 2:])
        invariants.append((v - dv @ np.linalg.lstsq(dv, v, rcond=None)[0])[:, 0])
    rates = np.column_stack(rates)
    np.testing.assert_allclose(rates[:, -1], a["coefficients"][:, -1], atol=1e-12, rtol=1e-10)
    angular = {}
    if signed_circuits is not None:
        # Match the cutoff in the independent traced flux and the work.
        # All radial trials are observed with the Green radial field.
        d, dm = read_arrays(signed_circuits[0], pr, keys=["perimeter_dual_V"])
        w, wm = read_arrays(signed_circuits[1], pr, keys=["circuit_weights"])
        assert dm["radial_sha256"] == pm["radial_sha256"] and dm["witness_sha256"] == wm["sha256"]
        assert wm["footprints_sha256"] == am["footprints_sha256"]
        W = w["circuit_weights"]
        Q, triangle = np.linalg.qr(W, mode="reduced")
        dual = d["perimeter_dual_V"]
        response = []
        for harmonic_degree in np.unique(ell):
            at = ell == harmonic_degree
            trace = dual[:, at].reshape(-1, W.shape[1]).T @ J[:, at].reshape(-1, J.shape[-1])
            response.append(solve_triangular(triangle.T, trace, lower=True))
        poloidal_trace = np.cumsum(response, axis=0)
        np.testing.assert_allclose(
            poloidal_trace[-1], Q.T @ a["basis_poloidal_V"], rtol=1e-10, atol=1e-12
        )
        trace = poloidal_trace + Q.T @ a["basis_toroidal_V"]
        energies = np.concatenate((spline, p["source_work"][None]))
        coefficients = np.array(
            [
                [
                    magnetic_span_step(H, k["applied_work"][:, None])[:, 0]
                    for H in P.cumsum(axis=0) + a["toroidal_work"]
                ]
                for P in energies
            ]
        )
        np.testing.assert_allclose(coefficients[:, -1], rates.T, rtol=1e-10, atol=1e-11)
        angular.update(
            circuit_combinations=Q,
            poloidal_trace_by_degree_V=response,
            angular_coefficients=coefficients,
            matched_angular_witness_V=np.einsum("lkf,hlf->hlk", trace, coefficients),
            fixed_rate_angular_witness_V=trace @ rates[:, -1],
            fixed_observer_angular_V=coefficients @ R.T,
        )
    write_packet(
        output,
        dict(
            spline_panels=panels,
            degree=np.unique(ell),
            original_only_mixtures=pure,
            reference_original_poloidal_work=B.T @ B - old_T,
            reference_original_toroidal_work=old_T,
            spline_work_by_degree=spline,
            green_work_by_degree=p["source_work"],
            toroidal_work=a["toroidal_work"],
            coefficients=rates,
            faraday_V=R @ rates,
            two_base_equation_invariant_V=np.column_stack(invariants),
            **angular,
        ),
        dict(
            scope=switch_radial_work.__doc__,
            mixtures_sha256=km["sha256"],
            solution_sha256=am["sha256"],
            footprints_sha256=am["footprints_sha256"],
            fields=km["fields"],
            rate_order="Spline panel counts, followed by the analytic radial Green field.",
            provenance=pr,
        ),
        source=__file__,
    )


def switch_angular_work(
    output,
    mixtures,
    reference_field,
    solved,
    field,
    perimeters,
    *,
    cutoffs,
    reference_perimeters=None,
):
    """Re-solve and observe the same fields at each SH cutoff."""
    pr = {}
    k, km = read_arrays(mixtures, pr, keys=["applied_work"])
    field_keys = ["degree", "source_work", "volume_work"]
    f0, fm0 = read_arrays(
        reference_field, pr, keys=field_keys if reference_perimeters else ["degree"]
    )
    s, sm = read_arrays(
        solved,
        pr,
        keys=[
            "coefficients",
            "poloidal_work",
            "toroidal_work",
            "basis_poloidal_V",
            "basis_toroidal_V",
        ],
    )
    f, fm = read_arrays(field, pr, keys=field_keys)
    trace_keys = ["degree", "poloidal_V_by_degree", "footprint_offsets"]
    v, vm = read_arrays(perimeters, pr, keys=trace_keys)
    assert (
        sm["mixtures_sha256"]
        == fm0["mixtures_sha256"]
        == fm["mixtures_sha256"]
        == vm["mixtures_sha256"]
        == km["sha256"]
    )
    assert fm0["sha256"] in sm["provenance"].values()
    assert (
        fm0["radial_sha256"]
        == fm["radial_sha256"]
        == vm["radial_sha256"]
        == km["poloidal_rule_sha256"]
    )
    assert sm["footprints_sha256"] == vm["footprints_sha256"] and vm["full_radial_support"]
    degrees = np.unique(f["degree"])
    np.testing.assert_array_equal(degrees, v["degree"])
    ref = int(max(f0["degree"]))
    if ref not in cutoffs or not set(cutoffs) <= set(degrees):
        raise ValueError("Include the reference degree and use only computed harmonics.")

    # Every physical source and its mutual terms are retained. Only
    # the geographic poloidal field is truncated; the toroidal work,
    # toroidal observation, FAC patterns and applied load stay fixed.
    levels = np.searchsorted(degrees, cutoffs)
    anchor = np.searchsorted(degrees, ref)
    P = f["source_work"].cumsum(axis=0)
    V = f["volume_work"].cumsum(axis=0)
    keep = np.delete(np.arange(v["footprint_offsets"][-1]), v["footprint_offsets"][:-1])
    trace = v["poloidal_V_by_degree"][:, keep].cumsum(axis=0)
    u = k["applied_work"][:, None]
    base = s["coefficients"][:, -1]
    rows = s["basis_toroidal_V"] + s["basis_poloidal_V"]
    active = sm["active_field_indices"]
    np.testing.assert_array_equal(active[-1], np.arange(len(base)))
    # Replay the raw shared harmonics before imposing exact nesting.
    replay = dict(
        reference_work_replay=P[anchor] - s["poloidal_work"],
        reference_trace_replay_V=trace[anchor] - s["basis_poloidal_V"],
        reference_rate_replay=magnetic_span_step(P[anchor] + s["toroidal_work"], u)[:, 0] - base,
    )
    if reference_perimeters is not None:
        v0, vm0 = read_arrays(reference_perimeters, pr, keys=trace_keys)
        assert vm0["mixtures_sha256"] == km["sha256"] and vm0["full_radial_support"]
        assert vm0["radial_sha256"] == fm0["radial_sha256"]
        assert vm0["footprints_sha256"] == vm["footprints_sha256"]
        np.testing.assert_array_equal(v0["footprint_offsets"], v["footprint_offsets"])
        np.testing.assert_array_equal(np.unique(f0["degree"]), degrees[: anchor + 1])
        np.testing.assert_array_equal(v0["degree"], degrees[: anchor + 1])
        replay["fresh_matched_V"] = [
            (
                (trace[i] + s["basis_toroidal_V"])
                @ magnetic_span_step(P[i] + s["toroidal_work"], u)
            )[:, 0]
            for i in levels
        ]

        # Different geographic degrees are orthogonal in magnetic
        # energy, and their perimeter fluxes add linearly. Change only
        # the added degrees; measure the separately recomputed lower
        # sources through the same re-solve and physical circuits above.
        def joined_bands(lower, finer):
            return np.concatenate((lower, finer[anchor + 1 :])).cumsum(axis=0)

        P = joined_bands(f0["source_work"], f["source_work"])
        V = joined_bands(f0["volume_work"], f["volume_work"])
        trace = joined_bands(
            v0["poloidal_V_by_degree"][:, keep], v["poloidal_V_by_degree"][:, keep]
        )
    rates, matched, unchanged_rate, unchanged_observer, invariant = [], [], [], [], []
    for i in levels:
        H = P[i] + s["toroidal_work"]
        R = trace[i] + s["basis_toroidal_V"]
        x = current_trial_rates(H, u[:, 0], active)
        rates.append(x)
        matched.append(R @ x)
        unchanged_rate.append(R @ base)
        unchanged_observer.append(rows @ x[:, -1])
        # Observation only: the smallest possible voltage if just
        # the two base equations hold and other amplitudes are free.
        v0 = R[:, :2] @ magnetic_span_step(H[:2, :2], u[:2])
        dv = R[:, 2:] + R[:, :2] @ magnetic_span_step(H[:2, :2], H[:2, 2:])
        invariant.append((v0 - dv @ np.linalg.lstsq(dv, v0, rcond=None)[0])[:, 0])
    write_packet(
        output,
        dict(
            cutoffs=cutoffs,
            reference_degree=ref,
            coefficients=np.array(rates)[:, :, -1],
            matched_V=np.array(matched)[:, :, -1],
            trial_coefficients=rates,
            matched_by_trial_V=matched,
            fixed_rate_V=unchanged_rate,
            fixed_observer_V=unchanged_observer,
            two_base_equation_invariant_V=invariant,
            source_minus_volume=P[levels] - V[levels],
            poloidal_work=P[levels],
            **replay,
        ),
        dict(
            scope=switch_angular_work.__doc__,
            solved_sha256=sm["sha256"],
            fields=km["fields"],
            active_field_indices=active,
            footprints_sha256=sm["footprints_sha256"],
            preserved_reference_degrees=reference_perimeters is not None,
            qualification="Finite current span and unchanged toroidal field; not a whole-model bound.",
            provenance=pr,
        ),
        source=__file__,
    )


def joint_switch_equations(
    output, step, mixtures, prior, poloidal, solved, witnesses, parts, *, closed_tests=None
):
    """Test every current equation and both fluxes on each rate."""
    from shared_switch_work import integrated_shells

    pr = {}
    s, sm = read_arrays(
        step,
        pr,
        keys=["current_coordinates", "poloidal_work", "toroidal_work", "drives", "upper_work"],
    )
    k, km = read_arrays(mixtures, pr)
    f, fm = read_arrays(prior, pr, keys=["factor", "scale", "upper_work", "replaced"])
    p, pm = read_arrays(
        poloidal, pr, keys=["observed_natural_action", "source_work", "tested_minus_source_work"]
    )
    a, am = read_arrays(solved, pr)
    w, wm = read_arrays(
        witnesses, pr, keys=["circuit_weights", "poloidal_witness_V", "toroidal_witness_V"]
    )
    assert sm["sha256"] == km["step_sha256"] == am["step_sha256"] == wm["step_sha256"]
    assert am["mixtures_sha256"] == pm["mixtures_sha256"] == wm["mixtures_sha256"] == km["sha256"]
    assert (
        pm["radial_sha256"] == km["poloidal_rule_sha256"]
        and fm["sha256"] in km["provenance"].values()
    )
    t, (angular, radial, _) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    assert angular == km["rule"] and radial == km["toroidal_rule_sha256"]
    for path in parts:
        assert pr[str(path)] in am["provenance"].values()
    C, n = s["current_coordinates"], len(f["scale"])
    by_drive = upper_work_by_drive(f["upper_work"], s["drives"], C, s["upper_work"])
    u = np.r_[by_drive @ k["fixed_drive"], np.zeros(len(C) - n)]
    # Measure the actual source columns, including work against
    # currents outside each solved space. No old work replaces them.
    ta = np.vstack((t["old_current_action"], t["fine_current_action"]))
    action = p["observed_natural_action"] + ta
    coeff = a["coefficients"]
    residual = u[:, None] + _signed_work(action, coeff)
    retained = _signed_work(C.T, residual)
    H0 = s["poloidal_work"] + s["toroidal_work"]
    scale = np.sqrt(H0.diagonal())
    L = np.linalg.cholesky(H0 / np.outer(scale, scale))
    rel = np.linalg.norm(solve_triangular(L, retained / scale[:, None], lower=True), axis=0)
    rel /= np.linalg.norm(
        solve_triangular(L, (s["upper_work"] @ k["fixed_drive"]) / scale, lower=True)
    )
    old = np.linalg.norm(
        solve_triangular(f["factor"], residual[:n] / f["scale"][:, None], lower=True), axis=0
    )
    old /= np.linalg.norm(solve_triangular(f["factor"], u[:n] / f["scale"], lower=True))
    W = w["circuit_weights"]
    dp = W.T @ a["basis_poloidal_V"] - w["poloidal_witness_V"]
    dt = W.T @ a["basis_toroidal_V"] - w["toroidal_witness_V"]
    # Undo just the base-field admixture in the two original-current
    # releases. Their raw FAC/sheet sources contain no added FAC and
    # belong to both work operators. This is a coordinate identity,
    # independent of any circuit voltage.
    fields = k["natural_field_rates"]
    pure = original_current_mixtures(fields, n)
    natural = _signed_work(fields, pure)
    old_field = dtrmm(1.0, f["factor"], f["scale"][:, None] * natural[:n], lower=1, trans_a=1)
    reference_rate = cho_solve((f["factor"], True), -u[:n] / f["scale"]) / f["scale"]
    pure_applied = _signed_work(natural[:n].T, u[:n, None])
    # Reciprocity measures the corrected original equations on the
    # old full solve without reconstructing that entire field again.
    reference_defect = pure_applied + _signed_work(
        _signed_work(action[:n], pure).T, reference_rate[:, None]
    )
    extra = {}
    if closed_tests is not None:
        from footprint_field_resolution import closed_test_balance

        extra = closed_test_balance(
            closed_tests,
            pr,
            am["footprints_sha256"][0],
            u,
            f["replaced"],
            (p["observed_natural_action"], ta),
            coeff,
            (a["poloidal_V"], a["toroidal_V"]),
        )
    write_packet(
        output,
        dict(
            natural_action=action,
            applied_work=u,
            natural_residual=residual,
            original_only_mixtures=pure,
            reference_original_only_work=old_field.T @ old_field,
            corrected_original_only_work=pure.T @ (a["poloidal_work"] + a["toroidal_work"]) @ pure,
            original_only_applied=pure_applied[:, 0],
            corrected_equations_on_original_solve=reference_defect[:, 0],
            retained_residual=retained,
            retained_relative_residual=rel,
            original_relative_residual=old,
            added_fac_residual=residual[n:],
            base_residual_replay=residual[:, 0] - k["base_residual"],
            tested_residual_replay=_signed_work(k["natural_field_rates"].T, residual)
            - a["residual_on_tested_currents"],
            poloidal_test_minus_field=p["tested_minus_source_work"],
            poloidal_witness_replay_V=dp,
            toroidal_witness_replay_V=dt,
            solved_witness_replay_V=(dp + dt) @ coeff,
            faraday_rms_V=np.sqrt(np.mean(a["faraday_V"] ** 2, axis=0)),
            **extra,
            parent_equation_rms_bound_V=np.sqrt(
                np.mean(a["parent_work_invariant_V"] ** 2, axis=0)
            ),
        ),
        dict(
            scope=joint_switch_equations.__doc__,
            mixtures_sha256=km["sha256"],
            solved_sha256=am["sha256"],
            active_field_indices=am["active_field_indices"],
            note="Relative work norms use the respective original metric only as a norm. The 15 extra FAC rows are also stored in work units.",
            provenance=pr,
        ),
        source=__file__,
    )


def driven_load_steps(work, upper, fac, previous):
    """Re-solve using the actual load mixtures of the imposed drives.

    The last columns respond to unit upper drives and unit FAC loads.
    First use their mixture at the previous equilibrium. Then let all
    amplitudes relax and use the *change* in FAC loading. Neither step
    uses a circuit measurement or the final full-block amplitudes.
    """
    n, drives = upper.shape
    old = n - drives - len(fac)
    states = [previous]
    amplitudes = fac @ previous
    mixture = np.vstack((np.eye(drives), amplitudes))
    for stage in range(2):
        trial = np.zeros((n, old + mixture.shape[1]))
        trial[:old, :old] = np.eye(old)
        trial[old:, old:] = mixture
        x = trial @ magnetic_span_step(trial.T @ work @ trial, trial.T @ upper)
        states.append(x)
        if stage == 0:
            change = np.vstack((np.zeros((drives, drives)), fac @ x - amplitudes))
            mixture = np.column_stack((mixture, change))
    return np.stack([*states, magnetic_span_step(work, upper)])


def fac_response_coverage(work, extended, fac, amplitudes, residual_gram):
    """Compare missing unit-FAC responses with actual magnetic relief.

    Normalize FAC loads by their physical magnetic work after the
    original currents relax. Only the residual survey uses the old
    inverse metric. No circuit or residual norm enters a re-solve.
    """
    from shared_switch_work import relaxed_fac_fields

    extra = len(extended) - len(work)
    np.testing.assert_array_equal(extended[: len(work), : len(work)], work)
    Z = relaxed_fac_fields(work, fac)
    S = Z.T @ work @ Z
    scale = np.sqrt(S.diagonal())
    L = np.linalg.cholesky(S / np.outer(scale, scale))
    unit = solve_triangular(L, np.diag(1 / scale), lower=True).T

    # Driven work r0 + ry y is a mixture of the conditional loads.
    # Remove its span before asking what *other* FACs would excite.
    drives = amplitudes.shape[1]
    mixture = np.vstack((np.eye(drives), amplitudes))
    full = unit.T @ residual_gram[drives:, drives:] @ unit
    A = mixture.T @ residual_gram @ mixture
    cross = mixture.T @ residual_gram[:, drives:] @ unit
    outside = full - cross.T @ np.linalg.solve(A, cross)

    # Fixed FAC amplitudes, before and after the new currents relax.
    # Galerkin orthogonality gives S_old - S_new = dZ.T H_new dZ.
    pad = ((0, extra), (0, 0))
    Znew = relaxed_fac_fields(extended, np.pad(fac, ((0, 0), (0, extra))))
    change = np.pad(Z, pad) - Znew
    dB = change @ unit
    relief = dB.T @ extended @ dB
    eig, directions = np.linalg.eigh(full)
    released, actual = np.linalg.eigh(relief)
    leading = directions[:, -drives:]
    return dict(
        residual_eigenvalues=eig,
        outside_driven_eigenvalues=np.linalg.eigvalsh(outside),
        outside_driven_fraction=np.trace(outside) / np.trace(full),
        physical_relief_eigenvalues=released,
        physical_relief_in_leading_modes=np.trace(leading.T @ relief @ leading) / np.trace(relief),
        principal_cosines=np.linalg.svd(leading.T @ actual[:, -drives:], compute_uv=False),
        physical_work_replay=S - Znew.T @ extended @ Znew - change.T @ extended @ change,
        physical_work_released=change.T @ extended @ change,
    )


def load_coverage(output, parent, equations, step):
    """Audit a nested response step with no circuit-based selection."""
    pr = {}
    keys = ["poloidal_work", "toroidal_work", "drives", "fine_coefficients"]
    a, am = read_arrays(parent, pr, keys=keys)
    b, bm = read_arrays(step, pr, keys=keys)
    r, rm = read_arrays(equations, pr, keys=["current_coordinates", "old_dual_unit_load_gram"])
    assert am["sha256"] == rm["step_sha256"] == bm["step_sha256"]
    assert am["sources_sha256"] == bm["sources_sha256"]
    assert am["rule"] == bm["rule"] and am["radial_sha256"] == bm["radial_sha256"]
    np.testing.assert_array_equal(a["drives"], b["drives"])
    np.testing.assert_array_equal(a["fine_coefficients"][-1], b["fine_coefficients"][0])
    F = r["current_coordinates"][rm["original_current_count"] :]
    result = fac_response_coverage(
        a["poloidal_work"] + a["toroidal_work"],
        b["poloidal_work"] + b["toroidal_work"],
        F,
        a["fine_coefficients"][-1],
        r["old_dual_unit_load_gram"],
    )
    write_packet(
        output,
        result,
        dict(
            scope=fac_response_coverage.__doc__,
            parent_sha256=am["sha256"],
            step_sha256=bm["sha256"],
            geometry_sha256=bm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare_mixtures(output, step, parent_equations, direction, coordinates):
    """Compare combined and separate loads on measured magnetic work."""
    from shared_fac_coverage import trial_coordinates

    pr = {}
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
            "fine_coefficients",
        ],
    )
    C, _ = trial_coordinates(km, parent_equations, pr, direction)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert cm["geometry_sha256"] == km["geometry_sha256"]
    assert km["response_selection_step_sha256"] == km["step_sha256"]
    nf, nd = k["fine_coefficients"][0].shape
    F = C[-nf:]
    np.testing.assert_array_equal(F[:, -(nf + nd) :], 0)
    H = k["poloidal_work"] + k["toroidal_work"]
    reference = k["span_coefficients"][-1]
    X = driven_load_steps(H, k["upper_work"], F, k["span_coefficients"][0])
    delta = X - reference
    old = np.stack(
        [k["old_physical_currents"][-1] + physical_directions(C[:-nf] @ dx, c) for dx in delta]
    )
    write_packet(
        output,
        dict(
            drives=k["drives"],
            span_coefficients=X,
            old_physical_currents=old,
            fine_coefficients=F @ X,
            new_pattern_counts=[0, nd, 2 * nd, nf + nd],
            work_distance_to_full=delta.swapaxes(1, 2) @ H @ delta,
        ),
        dict(
            scope=compare_mixtures.__doc__,
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=km["solution_sha256"],
            sources_sha256=km["sources_sha256"],
            reference_step_sha256=km["sha256"],
            provenance=pr,
            trial_order=[
                "previous equilibrium",
                "actual driven loads",
                "driven loads and their first FAC readjustment",
                "all unit loads independently",
            ],
            distance="squared magnetic norm relative to this measured full block, not the continuum error",
        ),
        source=__file__,
    )


def retained_sources(original, responses, additions):
    """Original-current part of X, U, V, Z=V+Y and later fields."""
    return np.column_stack((original, responses, responses[:, -original.shape[1] :], *additions))


def read_search_history(paths, step_meta, keys, provenance):
    """Check the ordering of currents already measured on this step."""
    blocks = [read_arrays(path, provenance, keys=keys) for path in paths]
    expected = step_meta.get(
        "retained_search_sha256",
        [step_meta["search_sha256"]] if "search_sha256" in step_meta else [],
    )
    if [meta["sha256"] for _, meta in blocks] != expected:
        raise ValueError("Supply the retained search fields in their original order.")
    return [arrays for arrays, _ in blocks], expected


def prepare(
    output,
    solution,
    rates,
    response,
    step,
    equations,
    factor,
    *,
    previous=(),
    separate_loads=False,
):
    """Prepare physical FAC/sheet sources for the next block iterate."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate"])
    v, vm = read_arrays(response, pr, keys=["equation_direction"])
    k, km = read_arrays(step, pr, keys=["drives", "poloidal_work", "toroidal_work"])
    residual_keys = (
        ["driven_old_defect", "finer_FAC_old_defect_per_amplitude"]
        if separate_loads
        else ["defect"]
    )
    a, am = read_arrays(equations, pr, keys=["signed_current_action", "drives", *residual_keys])
    f, fm = read_arrays(factor, pr, keys=["factor", "scale", "replaced"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    c, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
    )
    assert km["solution_sha256"] == sm["sha256"] and km["candidate_sha256"] == xm["sha256"]
    assert am["step_sha256"] == km["sha256"] and km["response_sha256"] == vm["sha256"]
    assert xm["factor_sha256"] == fm["sha256"] and fm["coordinates_sha256"] == cm["sha256"]
    np.testing.assert_array_equal(k["drives"], a["drives"])
    np.testing.assert_array_equal(f["replaced"], c["replaced"])
    blocks, hashes = read_search_history(previous, km, ["equation_direction"], pr)
    old = retained_sources(
        x["equation_candidate"], v["equation_direction"], [b["equation_direction"] for b in blocks]
    )
    count, size = old.shape
    n = k["drives"].shape[1]
    # Z contains a finer source; do not remove it as a pure old field.
    oi = np.r_[: 3 * n, 4 * n : size]
    residual = (
        np.column_stack([a[key] for key in residual_keys])
        if separate_loads
        else a["defect"][-1, :count]
    )
    action = a["signed_current_action"][:count]
    H = k["poloidal_work"] + k["toroidal_work"]
    W = old_current_directions(
        f["factor"], f["scale"], residual, old[:, oi], action[:, oi], H[np.ix_(oi, oi)]
    )
    physical = physical_directions(W, c)
    write_packet(
        output,
        dict(
            drives=k["drives"],
            equation_direction=W,
            physical_direction=physical,
            mutual_with_previous=_signed_work(W.T, action),
            forcing_on_directions=_signed_work(W.T, residual),
        ),
        dict(
            scope=__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            factor_sha256=fm["sha256"],
            step_sha256=km["sha256"],
            equations_sha256=am["sha256"],
            previously_retained_sha256=hashes,
            source_columns=(
                "one per imposed drive, then one per unit finer FAC (no upper forcing)"
                if separate_loads
                else "complete old-equation residual per imposed drive"
            ),
            provenance=pr,
        ),
        source=__file__,
    )


def fac_feedback(output, mode_fields, step, parent_equations, response, coordinates, sources):
    """Separate FAC readjustment and its magnetic fields."""
    from scipy.linalg import eigh
    from shared_fac_coverage import trial_coordinates
    from shared_switch_work import relaxed_fac_fields

    pr = {}
    k, km = read_arrays(step, pr)
    coord, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    w, wm = read_arrays(response, pr, keys=["equation_direction"])
    _, sm = read_arrays(sources, pr, keys=[])
    C, _ = trial_coordinates(km, parent_equations, pr, response)
    assert sm["sha256"] == km["sources_sha256"] and cm["sha256"] in wm["provenance"].values()
    nold, extra = w["equation_direction"].shape
    H = k["poloidal_work"] + k["toroidal_work"]
    n = len(H) - extra
    F = C[nold:]
    np.testing.assert_array_equal(F[:, n:], 0)  # Only original currents were added.
    split = sm["retained_FAC_count"]
    if not 0 < split < len(F):
        raise ValueError("Separate a retained and a newly released FAC family.")

    # Z gives the minimum-work field for each physical FAC amplitude
    # while every original current is free. S is its magnetic work.
    Z0 = np.pad(relaxed_fac_fields(H[:n, :n], F[:, :n]), ((0, extra), (0, 0)))
    Z = relaxed_fac_fields(H, F)
    S0, S = Z0.T @ H @ Z0, Z.T @ H @ Z
    held = k["span_coefficients"][-2]
    residual = Z.T @ (H @ held + k["upper_work"])
    states = [held]
    for ids in (np.arange(split), np.arange(split, len(F)), np.arange(len(F))):
        dy = magnetic_span_step(S[np.ix_(ids, ids)], residual[ids])
        states.append(held + Z[:, ids] @ dy)
    X = np.stack(states)
    old = np.stack(
        [
            k["old_physical_currents"][-2]
            + physical_directions(_signed_work(C[:nold], x - held), coord)
            for x in X
        ]
    )
    tags = {
        key: km[key]
        for key in (
            "solution_sha256",
            "geometry_sha256",
            "sources_sha256",
            "rule",
            "radial_sha256",
            "preparation_sha256",
        )
    }
    ratios, vectors = eigh((S + S.T) / 2, (S0 + S0.T) / 2)
    modes = vectors[:, :extra]
    dy = k["fine_coefficients"][-1] - k["fine_coefficients"][0]
    weights = modes.T @ S0 @ dy
    write_packet(
        output,
        dict(
            drives=k["drives"],
            span_coefficients=X,
            old_physical_currents=old,
            fine_coefficients=F @ X,
            full_replay=X[-1] - k["span_coefficients"][-1],
            relative_fac_work=ratios,
            fac_amplitude_change=dy,
            change_in_modes=weights,
            change_outside_modes=dy - modes @ weights,
            parent_fac_work=S0,
            fac_work=S,
            modes=modes,
        ),
        dict(
            **tags,
            scope=fac_feedback.__doc__,
            step_sha256=km["sha256"],
            trial_order=["all FACs held", "earlier FACs free", "new FACs free", "all FACs free"],
            split=split,
            provenance=pr,
        ),
        source=__file__,
    )
    # At most 'extra' generalized eigenvalues can change: eliminating
    # that many additional original currents is a rank-'extra' update.
    # Send both fields at the *same physical FAC amplitudes* to the
    # independent source integrator, including all mutual terms.
    Y = np.column_stack((Z0 @ modes, Z @ modes))
    write_packet(
        mode_fields,
        dict(
            old_physical_currents=physical_directions(_signed_work(C[:nold], Y), coord),
            fine_coefficients=F @ Y,
            solved_poloidal=Y.T @ k["poloidal_work"] @ Y,
            solved_toroidal=Y.T @ k["toroidal_work"] @ Y,
            relative_fac_work=ratios[:extra],
        ),
        dict(
            **tags,
            scope="FAC mode fields before and after original-current readjustment.",
            step_sha256=km["sha256"],
            field_order="all parent modes, then the same modes after readjustment",
            provenance=pr,
        ),
        source=__file__,
    )


def screen(
    output,
    step,
    equations,
    factor,
    coordinates,
    *,
    by_drive=False,
    fac_loads=None,
    periodic_solution=None,
    split_families=False,
):
    """Prepare induced currents for the unit loads or actual drives.

    The old inverse selects trial currents only. Their magnetic work
    must be integrated on the common field before any re-solve.
    No circuit measurements enter this calculation.
    """
    if split_families and (periodic_solution is None or not by_drive):
        raise ValueError("Supply the periodic solution and actual drive loads to split families.")
    pr = {}
    work = ["poloidal_work", "toroidal_work"] if periodic_solution is None else []
    k, km = read_arrays(step, pr, keys=["drives", *work])
    key = "current_equation_residual" if by_drive else "old_residual_for_unit_loads"
    # A restricted closed FAC responds to measured work on that
    # current. It does not need a field column for every trial pattern.
    keys = (
        ["current_coordinates", "signed_current_action"]
        if periodic_solution is None
        else ["applied"]
    )
    a, am = read_arrays(equations, pr, keys=[key, *keys])
    f, fm = read_arrays(factor, pr, keys=["factor", "scale", "replaced"])
    c, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    assert am["step_sha256"] == km["sha256"] and fm["solution_sha256"] == km["solution_sha256"]
    assert fm["coordinates_sha256"] == cm["sha256"]
    np.testing.assert_array_equal(f["replaced"], c["replaced"])
    nold = len(f["scale"])
    r = a[key][-1, :nold] if by_drive else a[key]
    if by_drive:
        source_columns = "complete measured residual per imposed drive"
    else:
        source_columns = am["unit_load_order"]
    if fac_loads is not None:
        lo, hi = fac_loads
        nf = (
            len(a["applied"] if periodic_solution is not None else a["current_coordinates"]) - nold
        )
        if by_drive or not 0 <= lo < hi <= nf:
            raise ValueError(
                "Select a nonempty range of physical unit FAC loads, not mixed drives."
            )
        # Unit upper loads precede the individual physical FAC loads.
        nd = r.shape[1] - nf
        r = r[:, nd + lo : nd + hi]
        source_columns = f"individual physical FAC amplitudes [{lo}:{hi}]"
    retained = {}
    if periodic_solution is None:
        C = a["current_coordinates"]
        keep = np.flatnonzero(~C[nold:].any(axis=0))
        H = k["poloidal_work"] + k["toroidal_work"]
        old = a["signed_current_action"][:nold, keep]
        W = old_current_directions(
            f["factor"], f["scale"], r, C[:nold, keep], old, H[np.ix_(keep, keep)]
        )
        retained["work_against_retained"] = _signed_work(W.T, a["signed_current_action"][:nold])
        family = "all original currents"
    else:
        from apex_current_split import periodic_current_indices

        s, sm = read_arrays(periodic_solution, pr, keys=["old_indices"])
        _, bm = read_arrays(
            periodic_solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[]
        )
        assert sm["sha256"] == km["solution_sha256"] and sm["baseline_sha256"] == bm["sha256"]
        idx = periodic_current_indices(
            bm["coarse_edges"], bm["order"], s["old_indices"], sm["old_count"], nold
        )
        assert not np.intersect1d(c["replaced"], idx).size
        np.testing.assert_array_equal(a["applied"][idx], 0)
        if split_families:
            # Adjacent apex pairs followed by longitude transfers:
            # N lobes have N-1 independent charge-balanced contrasts.
            lobes = (len(bm["coarse_edges"]) - 1) * bm["longitude_count"]
            cells = len(s["old_indices"]) + np.arange(lobes - 1)
            np.testing.assert_array_equal(a["applied"][cells], 0)
            assert not np.intersect1d(cells, np.r_[idx, c["replaced"]]).size
            W = family_current_directions(f["factor"], f["scale"], r, idx, cells)
            fields = f["factor"].T @ (f["scale"][:, None] * W)
            retained["prior_work"] = fields.T @ fields
            family = "periodic FACs, additional balanced cells, remaining original currents"
        else:
            W = restricted_current_directions(f["factor"], f["scale"], r[idx], idx)
            family = f"{len(idx)} original periodic closed FACs"
    write_packet(
        output,
        dict(
            drives=k["drives"],
            equation_direction=W,
            physical_direction=physical_directions(W, c),
            unit_load_work=_signed_work(W.T, r),
            **retained,
        ),
        dict(
            scope=screen.__doc__,
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=km["solution_sha256"],
            sources_sha256=km["sources_sha256"],
            candidate_sha256=am["candidate_sha256"],
            step_sha256=km["sha256"],
            equations_sha256=am["sha256"],
            factor_sha256=fm["sha256"],
            by_drive=by_drive,
            search_family=family,
            source_columns=source_columns,
            field_rule=km["rule"],
            preparation_sha256=km["preparation_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def field(output, solution, rates, step, direction, parts, *, work_only=False, at_rates=()):
    """Integrate poloidal work and optionally retain its source dual."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(
        rates, pr, keys=["degree", "order", "drives", "offsets", "source_radii", "radial_edges"]
    )
    k, km = read_arrays(step, pr, keys=["paths"])
    w, wm = read_arrays(direction, pr, keys=["equation_direction"] if at_rates else [])
    trace, tm = read_arrays(
        solution.parent / "bisected-apex-poloidal-traces-20261126.npz",
        pr,
        keys=["paths", "endpoints"],
    )
    geo, _, _, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"] == tm["geometry_sha256"] == wm["geometry_sha256"]
    assert km["solution_sha256"] == sm["sha256"]
    if "preparation_sha256" in wm:  # one common field for all sources
        assert wm["preparation_sha256"] == km["preparation_sha256"]
        assert (
            wm["candidate_sha256"] == xm["sha256"] and wm["sources_sha256"] == km["sources_sha256"]
        )
        sources_sha = km["sources_sha256"]
    else:  # archived compact-field experiment
        assert km["candidate_sha256"] == xm["sha256"]
        sources_sha = km["directions_sha256"]
    assert wm["step_sha256"] == km["sha256"] and tm["solution_sha256"] == sm["baseline_sha256"]
    coefficients, hashes = None, []
    if at_rates:
        # The Green field is linear in current. Only the solved
        # mixtures, not every individual field, are needed to test
        # the physical rate against thousands of other currents.
        columns = w["equation_direction"].shape[1]
        mixtures = []
        for case in at_rates:
            v, vm = read_arrays(case, pr, keys=["span_coefficients", "drives"])
            assert vm["response_sha256"] == wm["sha256"] and vm["solution_sha256"] == sm["sha256"]
            np.testing.assert_array_equal(v["drives"], x["drives"])
            mixtures.append(v["span_coefficients"][-1, -columns:])
            hashes.append(vm["sha256"])
        coefficients = np.column_stack(mixtures)
    J = _direction_sources(
        sorted(parts.glob("p*.npz")),
        x,
        xm["radial_sha256"],
        wm["sha256"],
        pr,
        coefficients=coefficients,
    )
    P, volume, dual = _green_work(x["radial_edges"], x["degree"], J, keep_dual=not work_only)
    ends = trace["endpoints"][[trace["paths"].tolist().index(i) for i in k["paths"]]]
    degree = int(max(x["degree"]))
    sh = SHBasis(degree, degree, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, x["degree"])
    np.testing.assert_array_equal(sh.m, x["order"])
    write_packet(
        output,
        dict(
            drives=x["drives"],
            paths=k["paths"],
            source_radii=x["source_radii"],
            **({} if work_only else {"source_dual": dual}),
            **({"direction_coefficients": coefficients} if at_rates else {}),
            work=P.sum(0),
            volume_work=volume.sum(0),
            perimeter_work=green_perimeter_work(
                geo, sh, ends, x["radial_edges"], x["source_radii"], J
            ),
        ),
        dict(
            scope=field.__doc__,
            component="poloidal",
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            directions_sha256=sources_sha,
            step_sha256=km["sha256"],
            search_sha256=wm["sha256"],
            **({"free_rate_steps_sha256": hashes} if at_rates else {}),
            provenance=pr,
        ),
        source=__file__,
    )


def extend_magnetic_work(P, T, old, fine, W, TW, fine_toroidal, mutual_work, poloidal_self):
    """Add original-current directions W to the physical field Gram."""
    tcross = _signed_work(TW.T, old) + _signed_work(W.T, fine_toroidal) @ fine
    pcross = mutual_work - tcross
    return (
        np.block([[P, pcross.T], [pcross, poloidal_self]]),
        np.block([[T, tcross.T], [tcross, _signed_work(W.T, TW)]]),
    )


def solve(output, solution, rates, response, step, direction, factor, poloidal, *, previous=()):
    """Let the original and finer currents readjust together."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "physical_candidate", "drives"])
    v, vm = read_arrays(
        response, pr, keys=["equation_direction", "physical_direction", "mutual_toroidal"]
    )
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "drives",
            "paths",
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "basis_poloidal_V",
            "basis_toroidal_V",
            "span_coefficients",
        ],
    )
    w, wm = read_arrays(
        direction, pr, keys=["equation_direction", "physical_direction", "mutual_with_previous"]
    )
    f, fm = read_arrays(
        factor, pr, keys=["toroidal_work", "upper_work", "toroidal_perimeter", "paths"]
    )
    p, pm = read_arrays(
        poloidal, pr, keys=["work", "volume_work", "perimeter_work", "drives", "paths"]
    )
    assert km["solution_sha256"] == sm["sha256"] and km["candidate_sha256"] == xm["sha256"]
    assert km["response_sha256"] == vm["sha256"] and wm["factor_sha256"] == fm["sha256"]
    assert (
        wm["step_sha256"] == pm["step_sha256"] == km["sha256"]
        and pm["search_sha256"] == wm["sha256"]
    )
    np.testing.assert_array_equal(k["paths"], p["paths"])
    np.testing.assert_array_equal(k["drives"], p["drives"])
    np.testing.assert_array_equal(k["drives"], x["drives"])
    n = k["drives"].shape[1]
    blocks, hashes = read_search_history(
        previous, km, ["equation_direction", "physical_direction"], pr
    )
    E = retained_sources(
        x["equation_candidate"], v["equation_direction"], [b["equation_direction"] for b in blocks]
    )
    Y = np.zeros((n, E.shape[1]))
    Y[:, 3 * n : 4 * n] = np.eye(n)
    W = w["equation_direction"]
    size, added = E.shape[1], W.shape[1]
    TW = _signed_work(f["toroidal_work"], W)
    P, T = extend_magnetic_work(
        k["poloidal_work"],
        k["toroidal_work"],
        E,
        Y,
        W,
        TW,
        v["mutual_toroidal"],
        w["mutual_with_previous"],
        p["work"],
    )
    H = T + P
    upper = np.vstack((k["upper_work"], _signed_work(W.T, f["upper_work"] @ k["drives"])))
    start = np.pad(k["span_coefficients"][[0, -1]], ((0, 0), (0, added), (0, 0)))
    trials = np.concatenate((start, magnetic_span_step(H, upper)[None]))
    unit = sm["voltage_unit"]
    paths = [f["paths"].tolist().index(i) for i in k["paths"]]
    pv = np.column_stack((k["basis_poloidal_V"], unit * p["perimeter_work"]))
    tv = np.column_stack(
        (k["basis_toroidal_V"], unit * _signed_work(f["toroidal_perimeter"][paths], W))
    )
    # Isolate the new field's volume integral; retain all mutual work.
    HV = H.copy()
    HV[-added:, -added:] += p["volume_work"] - p["work"]
    physical = retained_sources(
        x["physical_candidate"], v["physical_direction"], [b["physical_direction"] for b in blocks]
    )
    write_packet(
        output,
        dict(
            drives=k["drives"],
            paths=k["paths"],
            span_coefficients=trials,
            fine_coefficients=Y @ trials[:, :size],
            old_equation_currents=E @ trials[:, :size] + W @ trials[:, size:],
            old_physical_currents=physical @ trials[:, :size]
            + w["physical_direction"] @ trials[:, size:],
            upper_work=upper,
            poloidal_work=P,
            toroidal_work=T,
            basis_poloidal_V=pv,
            basis_toroidal_V=tv,
            native_poloidal_V=pv @ trials,
            native_toroidal_V=tv @ trials,
            magnetic_work=trials.swapaxes(-1, -2) @ H @ trials,
            applied_work=-trials.swapaxes(-1, -2) @ upper,
            projected_equations=H @ trials + upper,
            new_volume_self_voltage_change_V=(pv + tv)
            @ (magnetic_span_step(HV, upper) - trials[-1]),
            scaled_gram_eigenvalues=np.linalg.eigvalsh(
                H / np.sqrt(np.outer(H.diagonal(), H.diagonal()))
            ),
        ),
        dict(
            scope=solve.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            candidate_sha256=xm["sha256"],
            response_sha256=vm["sha256"],
            directions_sha256=km["directions_sha256"],
            previous_sha256=km["sha256"],
            search_sha256=wm["sha256"],
            retained_search_sha256=[*hashes, wm["sha256"]],
            poloidal_sha256=pm["sha256"],
            trial_order=[
                "original rates",
                f"previous {size}-pattern equilibrium",
                f"{size + added}-pattern current equilibrium",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for function, names in (
        (
            prepare_joint_switch,
            "output solution step mixtures prior coordinates poloidal toroidal rule",
        ),
        (solve_joint_switch, "output mixtures poloidal flux"),
        (switch_radial_work, "output mixtures prior native_work field solved"),
        (switch_angular_work, "output mixtures reference_field solved field perimeters"),
        (joint_switch_equations, "output step mixtures prior poloidal solved witnesses"),
        (retained_switch_sources, "output step mixtures coordinates"),
        (prepare, "output solution rates response step equations factor"),
        (screen, "output step equations factor coordinates"),
        (fac_feedback, "output mode_fields step parent_equations response coordinates sources"),
        (compare_mixtures, "output step parent_equations direction coordinates"),
        (load_coverage, "output parent equations step"),
        (field, "output solution rates step direction parts"),
        (solve, "output solution rates response step direction factor poloidal"),
    ):
        sub = modes.add_parser(function.__name__, help=function.__doc__)
        for name in names.split():
            sub.add_argument(name, type=Path)
        if function in (solve_joint_switch, joint_switch_equations, switch_radial_work):
            sub.add_argument("parts", type=Path, nargs="+")
        if function is switch_angular_work:
            sub.add_argument("--cutoffs", type=int, nargs="+", required=True)
            sub.add_argument("--reference-perimeters", type=Path)
        if function is switch_radial_work:
            sub.add_argument(
                "--signed-circuits",
                type=Path,
                nargs=2,
                metavar=("DUAL", "WEIGHTS"),
                help="Check a matched angular cutoff in poloidal work and held-out circuit combinations.",
            )
            sub.add_argument(
                "--refinements",
                type=int,
                nargs="+",
                required=True,
                help="Multiples of the original radial spline panel count.",
            )
        if function is joint_switch_equations:
            sub.add_argument(
                "--closed-tests", type=Path, help="Independent smooth closed FAC tests."
            )
        if function in (prepare, solve):
            sub.add_argument(
                "--previous",
                type=Path,
                nargs="+",
                default=(),
                help="Previously integrated current directions, in solve order.",
            )
        if function is prepare:
            sub.add_argument(
                "--separate-loads",
                action="store_true",
                help="Prepare the separate responses to the upper drive and the unit finer FACs.",
            )
        if function is field:
            selection = sub.add_mutually_exclusive_group()
            selection.add_argument(
                "--work-only",
                action="store_true",
                help="Keep source/volume and perimeter work without storing all dual fields.",
            )
            selection.add_argument(
                "--at-rates",
                nargs="+",
                type=Path,
                default=(),
                help="Reconstruct the added field at each free switch rate, before testing its work.",
            )
        if function is screen:
            sub.add_argument(
                "--periodic-solution",
                type=Path,
                help="Select the complete original periodic closed-FAC family.",
            )
            sub.add_argument(
                "--split-families",
                action="store_true",
                help="Also measure the incremental cell response and the remaining currents.",
            )
            loads = sub.add_mutually_exclusive_group()
            loads.add_argument(
                "--by-drive",
                action="store_true",
                help="Integrate only the actual load mixture of each physical drive.",
            )
            loads.add_argument(
                "--fac-loads",
                nargs=2,
                type=int,
                metavar=("FIRST", "STOP"),
                help="Respond to these unit physical FAC amplitudes separately.",
            )
        sub.set_defaults(function=function)
    args = vars(parser.parse_args())
    args.pop("function")(**args)
