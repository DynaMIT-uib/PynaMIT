"""Isolate current representation from independent flux reconstruction.

A physical closed test j has zero electric work at the upper switch.
With native magnetic inner product H, the projection of j onto the
solved currents is c=H^{-1}W, where W is its mutual work against them.
Thus W.T @ rate = -c.T @ applied. The right side tests the upper work
acquired by the projected closed current. Neither side fits a ribbon.
Compare with the direct line integrals on the same saved rate.
"""

import argparse
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from closed_current_completion import trial_modes
from closed_exchange_currents import ClosedExchangeCurrents, closed_test_density
from closed_footprint_voltage import path_endpoints
from closed_source_energy_control import refined_magnetic_gram
from closed_switch_work import unit_drive_operator
from common_poloidal_field import field_work, radial_trial
from experiments.igrf.closed_tube_currents import (
    _meridian_source_integrals,
    meridional_shell_load,
    meridional_transport,
)
from extend_longitude_potentials import write_packet
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_solve import resolved_current_energy
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints, cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
from regular_cap_magnetic_work import closed_shell_loads
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scripts.tools.closed_circuit_work import footprint_legs
from scripts.tools.closed_ribbon_bundle import (
    OUTER,
    ClosedRibbonBundle,
    _density,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_fields import read_arrays
from shell_current import shell_current_source


def toroidal_test_load(form, r, ends, angular, q):
    """Pair each physical footprint with the joined-shell tests."""
    radial = _meridian_source_integrals(
        form,
        r,
        lambda u: _density((u[:, None] - ends[:, 0]) / ends[:, 2]) / ends[:, 2],
        q,
        np.r_[ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]],
    )
    loads = radial[:, None, :] * angular.T[None, :, :]
    return loads[..., ::2] - loads[..., 1::2]


def footprint_work_by_order(load, field):
    """Pair physical footprints with shell fields by apex longitude.

    Fourier columns are the mean, all cosines, then all sines.
    Axes after the radial and phase axes of the load label footprints.
    The load already includes the angular integration measure.
    """
    phase = np.einsum("qm...,qmd->m...d", load, field, optimize=True)
    m = (len(phase) - 1) // 2
    return np.concatenate((phase[:1], phase[1 : m + 1] + phase[m + 1 :]))


def poloidal_test_loads(geo, h, b, pairs, panels, edges, q):
    """Integrate the physical currents on their actual footprints."""
    ell = np.asarray(h.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    ends = pairs.reshape(-1, 4)
    # Split only the new physical test integral at its actual edges.
    # The solved fields still use their own original radial nodes.
    _, tr, dt = radial_trial(
        panels, np.r_[edges, ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]], q
    )
    loads = np.zeros((b.c.shape[1], len(ell), len(pairs)))
    for r, dw in zip(tr, dt, strict=True):
        df = np.zeros((len(ell), len(ends)))
        for j, end in enumerate(ends):
            for x, dl in footprint_legs(geo, r, end, 36):
                df[:, j] += perimeter_harmonics(x, dl, None, h)[0][2]
        # The DF radial Green load is -r j_DF = -moment/(r N omega).
        loads -= (
            b(r)[:, None, None]
            * ((dw / (r * norm))[:, None] * (df[:, ::2] - df[:, 1::2]))[None, :, :]
        )
    return loads


def assemble(folder, output, part):
    """Native magnetic self and mutual work of unfitted footprints."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    geo, native, training, gh = physical_current_sources(folder, pr)
    _, m = packet("closed-exchange-closed-check", [])
    _, units = packet("cap-band1-tensor5-original-higher-q80", [])
    assert gh == m["geometry_sha256"] == units["geometry_sha256"]
    pairs = path_endpoints(
        geo, ClosedRibbonBundle(**m["paths"][-1]), units["units"]["reference_radius_m"] / 1e3
    )
    # Include one actually represented lower circuit as control zero.
    b = training[0]
    represented = [[b.apex, b.longitude + s * b.span, b.du, b.dv] for s in (-0.5, 0.5)]
    pairs = np.concatenate(([represented], pairs))
    ends = pairs.reshape(-1, 4)
    idx, _, controls = trial_modes()
    ext = idx[len(controls) :]
    exchange = ClosedExchangeCurrents()
    cap, settings = full_trial(folder, 64)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(settings["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    n = len(pairs)
    K = np.zeros((n, n))
    seed, sm = packet("closed-exchange-switch", ["labels"])
    assert sm["geometry_sha256"] == gh and len(seed["labels"]) == len(ext) + len(exchange.labels)
    parent, _ = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work", "rate"])
    nraw = parent["rate"].shape[1]
    W = np.zeros((n, nraw + len(seed["labels"])))
    cols = np.r_[88:173, nraw : W.shape[1]]
    change = np.zeros((n, len(cols)))
    if part == "toroidal":
        full, _ = parent_cap_sources(folder, geo, native, pr)
        quadrature, rm = packet("regular-open-cap-p3m5-toroidal-fine", ["radii", "weights"])
        _, tm = packet("cap-trace-T-refined", [])
        assert rm["geometry_sha256"] == tm["geometry_sha256"] == gh
        rr, dr = quadrature["radii"], quadrature["weights"]
        angular = np.stack(
            [
                cell_fourier_moments(np.array([v]), dv, tm["rule"][1], 0)[0, :, 0]
                for _, v, _, dv in ends
            ]
        )
        for i, (r, dw) in enumerate(zip(rr, dr, strict=True)):
            src = shell_current_source(geo, full, r, tm["rule"])
            form = src.form
            form.factor()
            loads = toroidal_test_load(form, r, ends, angular, tm["rule"][-1])
            psi = form.solve(loads)
            flat = psi.reshape(-1, n)
            K += dw * (flat.T @ loads.reshape(-1, n))
            first = physical_current_pairings(
                src,
                psi,
                closed_shell_loads(form, r, tm["rule"][-1], training),
                cap.shell_load(form, r),
            )
            global_load = meridional_shell_load(form, r, 5, 5, quadrature_order=tm["rule"][-1])[
                ..., ext
            ]
            new = np.concatenate(
                (global_load, exchange.shell_load(form, r, tm["rule"][-1])), axis=-1
            )
            W += dw * np.column_stack((first, flat.T @ new.reshape(len(flat), -1)))
            if i % 32 == 0:
                print("Closed-test toroidal work", i + 1, "/", len(rr), flush=True)
    else:
        _, pm = packet("cap-trace-P-fine-q64-L49-72", [])
        assert pm["geometry_sha256"] == gh
        degree, panels, q, angular, nv = pm["rule"]
        h = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(h.n)
        N = ell * (ell + 1)
        norm = 4 * np.pi * N / (2 * ell + 1)
        edges = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
        edges.extend(exchange.radial_knots[1:-1])
        b, rr, dr = radial_trial(panels, edges, q)
        V, D = b(rr), b(rr, nu=1)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / rr**2)[:, None] * V)
        loads = poloidal_test_loads(geo, h, b, pairs, panels, edges, q)
        fields = np.empty_like(loads)
        for lev in np.unique(ell):
            at = ell == lev
            s, wh = field_work(K0 + lev * (lev + 1) * K1, loads[:, at].reshape(len(K0), -1))
            fields[:, at] = s.reshape(len(K0), -1, n)
            wh = wh.reshape(-1, n)
            K += norm[at][0] * (wh.T @ wh)
        regular, modes, _ = regular_cap_modes(folder, geo, pr)
        src = ((native, 128), (regular.coordinates(modes), angular))
        local = grouped_flux(cap)
        for i, (r, dw) in enumerate(zip(rr, dr, strict=True)):
            s = (V[i] @ fields.reshape(len(K0), -1)).reshape(len(ell), n)
            P = (-r * dw * norm)[:, None] * s
            first = physical_flux_rows(
                geo, h, r, None, P, src, training, local, shell_rule=(angular, nv, q + 2)
            )
            closed = []
            for order, panels, sector_order in ((q + 2, 1, 24), (14, 2, 40)):
                beta, bw = closed_meridian_rule(r, order, turn_panels=panels)
                angle = np.repeat(beta, nv)
                v = np.tile(2 * np.pi * np.arange(nv) / nv, len(beta))
                u = r + (OUTER - r) * np.sin(angle) ** 2
                f = np.column_stack(
                    (distributed_closed_fac(u, v), meridional_transport(u, v, 5, 5)[1][:, ext])
                )
                test = closed_test_density(geo, h, r, angle, v, None, P)
                distributed = test.T @ ((np.repeat(bw, nv) * (2 * np.pi / nv))[:, None] * f)
                closed.append(
                    np.column_stack(
                        (
                            distributed,
                            exchange.flux_work(
                                geo, h, r, None, P, order, sector_order, turn_panels=panels
                            ),
                        )
                    )
                )
            np.testing.assert_allclose(first[:, 88:173], closed[0][:, :85], atol=3e-13, rtol=2e-7)
            W += np.column_stack((first, closed[0][:, 85:]))
            change += closed[1] - closed[0]
            if i % 32 == 0:
                print("Closed-test poloidal work", i + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(cross=W, self_work=K, refined_minus_nominal=change, changed=cols),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            component=part,
            endpoints=pairs.tolist(),
            paths=[
                "represented lower circuit",
                "previous remote longitude control",
                "held-out apex height",
                "held-out longitude",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def dyadic(a):
    """Express stored doubles as integers times one power of two."""
    mantissa, exponent = np.frexp(a)
    base = int(exponent.min(initial=0))
    integer = np.ldexp(mantissa, 53).astype(np.int64).astype(object)
    return integer << (exponent - base).astype(object), base - 53


def dyadic_sum(a, b, sign=1):
    """Add dyadic arrays without rounding their cancellation."""
    base = min(a[1], b[1])
    return (a[0] << (a[1] - base)) + sign * (b[0] << (b[1] - base)), base


def dyadic_float(a):
    """Round an exact dyadic result back to double precision."""
    return np.ldexp(a[0].astype(float), a[1])


def projection_work(h, chol, d, right, rate, electric, unit, L):
    """Separate the two residuals of magnetic/electric reciprocity.

    This is an arithmetic audit, not a simulation solver. C has only
    four test columns. Exact integer products of the *stored* doubles
    retain the cancellations in (W-H.T C).T r and C.T (H r + e).
    The latter is evaluated as (H.T C).T r + C.T e: no need for a
    full higher-precision re-solve of 81 drives. No modes are removed.
    """
    hh, rr, ee = dyadic(h.T), dyadic(rate), dyadic(electric)
    missing = original = dyadic(right)
    c = dyadic(np.zeros_like(right))
    steps = 0
    for _ in range(8):
        corr = cho_solve((chol, True), dyadic_float(missing) / d[:, None]) / d[:, None]
        dq = dyadic(corr)
        c = dyadic_sum(c, dq)
        missing = dyadic_sum(missing, (hh[0] @ dq[0], hh[1] + dq[1]), -1)
        fit = (missing[0].T @ rr[0], missing[1] + rr[1])
        fit_V = unit_drive_operator(unit * dyadic_float(fit), L)
        steps += 1
        if np.max(np.linalg.norm(fit_V, axis=-1)) < 1e-8:
            break
    else:
        raise ArithmeticError("Projected-test coefficient refinement did not settle its work.")
    hc = dyadic_sum(original, missing, -1)
    applied = (c[0].T @ ee[0], c[1] + ee[1])
    defect = dyadic_sum((hc[0].T @ rr[0], hc[1] + rr[1]), applied)
    upper = unit_drive_operator(-unit * dyadic_float(applied), L)
    state = unit_drive_operator(unit * dyadic_float(defect), L)
    return dyadic_float(c), upper, fit_V, state, steps


def project(folder, output, *, refined=False):
    """Compare direct Faraday with work on the projected closed test."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    pp, m = packet(
        "closed-footprint-native-poloidal",
        ["cross", "self_work", "refined_minus_nominal", "changed"],
    )
    tt, tm = packet("closed-footprint-native-toroidal", ["cross", "self_work"])
    p, pm = packet("closed-exchange-P", ["cross", "self_work", "controls"])
    t, up = packet("closed-exchange-T", ["cross", "self_work"])
    old, sm = packet("closed-exchange-switch", ["rate", "active_additions"])
    seed, bm = packet("cap-trace-switch-fine-refined-q64-i128-L72", ["work"])
    direct, dm = packet("closed-exchange-closed-check", ["observer_flux"])
    ep, em = packet("closed-footprint-voltage-poloidal", ["flux"])
    et, fm = packet("closed-footprint-voltage-toroidal", ["flux"])
    drive, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    gh = m["geometry_sha256"]
    assert all(a["geometry_sha256"] == gh for a in (tm, pm, up, sm, bm, dm, em, fm, gm))
    assert (
        m["endpoints"] == tm["endpoints"]
        and m["endpoints"][1:] == em["endpoints"] == fm["endpoints"]
    )
    b = ClosedRibbonBundle(**dm["paths"][0])
    np.testing.assert_allclose(
        m["endpoints"][0], [[b.apex, b.longitude + s * b.span, b.du, b.dv] for s in (-0.5, 0.5)]
    )
    F = np.vstack((direct["observer_flux"][0], ep["flux"][-1] + et["flux"][-1]))
    # Retrieve the two independently observed components of the
    # represented circuit; their sum is already in the checked packet.
    component_fields = []
    for part, endpoint in (("poloidal", ep), ("toroidal", et)):
        core, _ = packet(f"cap-trace-closed-{part}-L144-r80", ["flux"])
        ext, _ = packet("closed-global-5x5-closed-L144", [part, "controls"])
        older, _ = packet("closed-exchange-old-observer-" + part, ["flux", "labels"])
        local, _ = packet("closed-exchange-observer-" + part, ["flux"])
        row = np.r_[
            core["flux"][0], ext[part][0, len(ext["controls"]) :], local["flux"][-1, -1, 0]
        ]
        row[older["labels"]] = older["flux"][-1, -1, 0]
        component_fields.append(np.vstack((row, endpoint["flux"][-1])))
    np.testing.assert_allclose(sum(component_fields), F, atol=2e-14, rtol=2e-13)
    W, K = pp["cross"] + tt["cross"], pp["self_work"] + tt["self_work"]
    ix, H = resolved_current_energy(folder, pr)
    parent = len(ix)
    nc = len(p["controls"])
    B = (p["cross"] + t["cross"])[ix, nc:]
    A = (p["self_work"] + t["self_work"])[nc:, nc:]
    H = np.block([[H, B], [B.T, A]])
    electric = np.vstack((seed["work"][ix], np.zeros((len(A), seed["work"].shape[1]))))
    nraw = len(p["cross"])
    ix = np.r_[ix, nraw : nraw + len(A)]
    rates = old["rate"]
    if refined:
        a, am = packet(
            "closed-exchange-refined-source-work",
            ["raw_columns", "nominal_mutual_delta", "delta_field_gram"],
        )
        s, rm = packet("closed-exchange-refined-source-switch", ["rate"])
        assert gh == am["geometry_sha256"] == rm["geometry_sha256"]
        np.testing.assert_array_equal(pp["changed"], a["raw_columns"])
        raw = pp["changed"]
        H = refined_magnetic_gram(H, ix, a)
        W[:, raw] += pp["refined_minus_nominal"]
        rates = s["rate"]
    L = cholesky(drive["physical_drive_gram"], lower=True)
    unit = sm["voltage_unit"]
    independent = unit_drive_operator(unit * (F @ rates), L)
    native = unit_drive_operator(unit * (W @ rates), L)
    scale = np.sqrt(H.diagonal())
    coefficients = np.zeros((len(rates), W.shape[1], len(K)))
    power, closed_power, projected, normal = [], [], [], []
    fit_error, rate_error, iterations = [], [], []
    for i, mask in enumerate(old["active_additions"]):
        take = np.r_[np.arange(parent), parent + np.flatnonzero(mask)]
        j = ix[take]
        right = W[:, j].T
        h = H[np.ix_(take, take)]
        d = scale[take]
        chol = cholesky(h / np.outer(d, d), lower=True)
        c, upper, fit, state, steps = projection_work(
            h, chol, d, right, rates[i, j], electric[take], unit, L
        )
        coefficients[i, j] = c
        normal.append(float(np.linalg.norm(h @ c - right) / np.linalg.norm(right)))
        power.append(1 - np.sum(right * c, axis=0) / K.diagonal())
        # Explicitly closed returns only: five lower circuits, their
        # distributed companions and the new closed currents. Older
        # mixed coordinates are not presumed to be purely closed.
        closed = ((j >= 83) & (j < 173)) | (j >= nraw)
        np.testing.assert_array_equal(electric[take[closed]], 0)
        hc = h[np.ix_(closed, closed)]
        dc = d[closed]
        gram = cholesky(hc / np.outer(dc, dc), lower=True)
        pair = solve_triangular(gram, right[closed] / dc[:, None], lower=True)
        closed_power.append(1 - np.sum(pair**2, axis=0) / K.diagonal())
        projected.append(upper)
        fit_error.append(fit)
        rate_error.append(state)
        iterations.append(steps)
        print("Projected closed-test work", i + 1, "/", len(rates), flush=True)
    projected = np.array(projected)
    algebra = np.linalg.norm(native - projected, axis=-1)
    # W.T r + C.T e = (W-H.T C).T r + C.T (H r+e).
    # The saved rate need not solve its equations to zero microvolts.
    np.testing.assert_allclose(
        native - projected, np.array(fit_error) + np.array(rate_error), atol=1e-6, rtol=0
    )
    observed_norm = np.linalg.norm(independent, axis=-1)
    native_on_worst = np.sum(independent * native, axis=-1) / observed_norm
    # The source reintegration changes only the poloidal magnetic work.
    differences = np.array(
        [
            unit_drive_operator(unit * ((f - w) @ rates), L)
            for f, w in zip(component_fields, (W - tt["cross"], tt["cross"]), strict=True)
        ]
    )
    np.testing.assert_allclose(differences.sum(axis=0), independent - native, atol=2e-8, rtol=1e-8)
    # Independently integrate the upper gradient against the surface
    # current. The new closed FACs have no upper end. Change only
    # this electric load, then measure the change in physical voltage.
    assert np.all(old["active_additions"][-1])
    combined = cholesky(H / np.outer(scale, scale), lower=True)
    test = coefficients[-1, ix]
    load_work, load_voltage = [], []
    for stage in ("coarse", "refined"):
        gradient, gradient_meta = packet(
            "cap-trace-boundary-work-upper-" + stage, ["gradient_work", "endpoint_work"]
        )
        assert gradient_meta["geometry_sha256"] == gh and gradient_meta["side"] == "upper"
        np.testing.assert_array_equal(gradient["endpoint_work"], seed["work"])
        de = np.zeros_like(electric)
        de[:parent] = (gradient["gradient_work"] - gradient["endpoint_work"])[ix[:parent]]
        dr = cho_solve((combined, True), -de / scale[:, None]) / scale[:, None]
        load_work.append(unit_drive_operator(-unit * (test.T @ de), L))
        load_voltage.append(unit_drive_operator(unit * (F[:, ix] @ dr), L))
    # Poorly separated coordinates can spoil individual coefficients.
    # Directly re-solve the complete system in both column orders and
    # compare physical, signed line voltages, not the raw amplitudes.
    reordered = []
    for reverse in (False, True):
        order = np.arange(len(H))[::-1] if reverse else np.arange(len(H))
        d = scale[order]
        chol = (
            cholesky(H[np.ix_(order, order)] / np.outer(d, d), lower=True) if reverse else combined
        )
        r = cho_solve((chol, True), -electric[order] / d[:, None]) / d[:, None]
        change = F[:, ix[order]] @ (r - rates[-1, ix[order]])
        reordered.append(np.linalg.norm(unit_drive_operator(unit * change, L), axis=-1).tolist())
    write_packet(
        output,
        dict(
            test_projection=coefficients,
            observed_V_per_unit_drive=independent,
            native_V_per_unit_drive=native,
            minus_projected_upper_work_V_per_unit_drive=projected,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            refined_source_solve=refined,
            spaces=dm["spaces"],
            paths=m["paths"],
            outside_squared_field_fraction=np.array(power).tolist(),
            outside_explicit_closed_squared_field_fraction=np.array(closed_power).tolist(),
            physical_observer_per_loop_max_V=observed_norm.tolist(),
            native_per_loop_max_V=np.linalg.norm(native, axis=-1).tolist(),
            signed_observer_minus_native_max_V=np.linalg.norm(
                independent - native, axis=-1
            ).tolist(),
            native_V_on_worst_observed_drive=native_on_worst.tolist(),
            remainder_V_on_worst_observed_drive=(observed_norm - native_on_worst).tolist(),
            poloidal_toroidal_observer_minus_native_max_V=np.linalg.norm(
                differences, axis=-1
            ).tolist(),
            poloidal_toroidal_remainder_on_worst_drive_V=(
                np.sum(differences * independent, axis=-1) / observed_norm
            ).tolist(),
            projection_equation_relative=normal,
            projection_refinement_steps=iterations,
            projection_residual_work_max_V=np.linalg.norm(fit_error, axis=-1).tolist(),
            saved_rate_residual_work_max_V=np.linalg.norm(rate_error, axis=-1).tolist(),
            gram_relative_asymmetry=float(np.linalg.norm(H - H.T) / np.linalg.norm(H)),
            forward_reverse_direct_resolve_change_V=reordered,
            upper_gradient_rules=["coarse", "refined"],
            projected_upper_gradient_minus_endpoint_max_V=np.linalg.norm(
                load_work, axis=-1
            ).tolist(),
            upper_gradient_resolve_change_max_V=np.linalg.norm(load_voltage, axis=-1).tolist(),
            signed_native_minus_projected_work_max_V=algebra.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def figure(folder, output):
    """Show both signed terms on the same worst observed drive."""
    import matplotlib.pyplot as plt

    _, m = read_arrays(folder / "closed-footprint-refined-projection-20261125.npz", {}, keys=[])
    assert m["refined_source_solve"] and m["spaces"][-1] == "combined"
    measured = np.array(m["physical_observer_per_loop_max_V"][-1])
    work = np.array(m["native_V_on_worst_observed_drive"][-1])
    remainder = np.array(m["remainder_V_on_worst_observed_drive"][-1])
    np.testing.assert_allclose(work + remainder, measured)
    rows = np.arange(len(work))[::-1]
    labels = [
        "Represented lower circuit (250 km)",
        "Remote longitude (500 km)",
        "New apex-height pair (500 km)",
        "New longitude pair (500 km)",
    ]
    fig, ax = plt.subplots(figsize=(9.4, 4.2), layout="constrained")
    ax.axvline(0, color="0.45", lw=0.8)
    ax.barh(rows + 0.13, work, height=0.23, color="#12675b", label="Native magnetic work")
    ax.barh(rows - 0.13, remainder, height=0.23, color="#b35b25", label="Measured minus native")
    ax.set_yticks(
        rows, [f"{label}\nmeasured {v:.2f} V" for label, v in zip(labels, measured, strict=True)]
    )
    ax.set_xlabel("Signed Faraday defect contribution (V)")
    ax.set_title("Two sources of closed-circuit error", loc="left")
    ax.legend(loc="upper right", frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "part", choices=("toroidal", "poloidal", "project", "project-refined", "figure")
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.part == "figure":
        figure(a.folder, a.output)
    elif a.part.startswith("project"):
        project(a.folder, a.output, refined=a.part == "project-refined")
    else:
        assemble(a.folder, a.output, a.part)
