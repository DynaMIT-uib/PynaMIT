"""Bound a held-out voltage at convergence of the current solve.

The footprint is a diagnostic, never a current equation or a fitted
drive. Approximate its magnetic projection using the old inverse,
then independently apply the actual Green field to that projection.
The toroidal magnetic norm bounds what its remaining residual can do.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from green_switch_iteration import _green_work, _signed_work
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_radial_reconstruction import matched_poloidal_sources
from poloidal_current_spectrum import current_spectrum
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def measured_field_bound(toroidal_factor, scale, poloidal_work, field_gram):
    """Whiten with T plus the projection onto measured poloidal fields.

    J pairs every current with the fields; G is their energy Gram.
    Bessel's inequality gives P >= J G^-1 J.T. In T-whitened current
    coordinates the stronger lower bound is I + U U.T. Keep all
    singular values; no physical field or source is truncated.
    """
    s = np.sqrt(field_gram.diagonal())
    lp = cholesky(field_gram / np.outer(s, s), lower=True)
    j = solve_triangular(toroidal_factor, poloidal_work / scale[:, None] / s, lower=True)
    u = solve_triangular(lp, j.T, lower=True).T
    q, sigma, _ = np.linalg.svd(u, full_matrices=False)
    return q, 1 / np.hypot(1, sigma)


def inverse_energy_coordinates(toroidal_factor, scale, columns, fields):
    """Return coordinates for the bounding inverse-energy norm."""
    w = solve_triangular(toroidal_factor, columns / scale[:, None], lower=True)
    if fields is not None:
        q, factor = fields
        along = q.T @ w
        # Orthogonal pieces keep small inverse norms out of the
        # subtraction of two large quadratic forms.
        w = np.vstack((w - q @ along, factor[:, None] * along))
    return w


def voltage_error_form(toroidal_factor, scale, z, dual_defect, residual, voltage, *, fields=None):
    """Give c and E with |V_exact u - c u| <= ||E u|| for every u.

    H=T+P, P>=0, T>0. For r=Hx+f and d=w-Hz, the signed error
    w'(x-x*) is z'r+d'H^-1 r. In whitened coordinates H^-1 lies
    between 0 and I, so its distance from I/2 is at most 1/2.
    voltage is w'x; convert to physical volts after this calculation.
    """
    w = inverse_energy_coordinates(
        toroidal_factor, scale, np.column_stack((dual_defect, residual)), fields
    )
    d, r = w[:, 0], w[:, 1:]
    centre = voltage - z @ residual - 0.5 * (d @ r)
    return centre, 0.5 * np.linalg.norm(d) * r


def voltage_bounds(centre, error, drives=None):
    """Evaluate the joint error form on given drive combinations."""
    if drives is not None:
        centre, error = centre @ drives, error @ drives
    radius = np.linalg.norm(error, axis=0)
    return np.stack((centre - radius, centre + radius))


def converged_voltage_interval(
    toroidal_factor, scale, z, dual_defect, residual, voltage, *, fields=None
):
    """Enclose the fully solved voltages for the supplied drives."""
    return voltage_bounds(
        *voltage_error_form(
            toroidal_factor, scale, z, dual_defect, residual, voltage, fields=fields
        )
    )


def minimum_work_residual(factor, scale, fields, action, rhs):
    """Test fixed physical fields against every work equation."""
    test = inverse_energy_coordinates(factor, scale, action, fields)
    norms = np.linalg.norm(test, axis=0)
    Q, R = np.linalg.qr(test / norms)
    load = inverse_energy_coordinates(factor, scale, rhs, fields)
    return solve_triangular(R, Q.T @ load) / norms[:, None]


def minimum_width_error_form(factor, scale, fields, basis, action, footprint, z, d, r, voltage):
    """Minimize voltage uncertainty without changing measured rates.

    For any primal and adjoint representatives the interval bounds the
    same exact finite voltage. Its width is the product of their two
    inverse-energy residual norms. Minimize each in the known field
    span. The primal step uses the applied load only, not the loop.
    """
    coeff = minimum_work_residual(factor, scale, fields, action, np.column_stack((-r, d)))
    primal, dual = coeff[:, :-1], coeff[:, -1]
    return voltage_error_form(
        factor,
        scale,
        z + basis @ dual,
        d - action @ dual,
        r + action @ primal,
        voltage + (footprint @ basis) @ primal,
        fields=fields,
    )


def minimum_width_interval(factor, scale, fields, basis, action, footprint, z, d, r, voltage):
    """Enclose the equilibrium after minimizing its error form."""
    return voltage_bounds(
        *minimum_width_error_form(
            factor, scale, fields, basis, action, footprint, z, d, r, voltage
        )
    )


def measure(output, solution, rates, factor, measurement, check, *, row_workers=3, previous=None):
    """Reconstruct the test field or check its independent work."""
    folder, pr = solution.parent, {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    c, cm = read_arrays(
        rates, pr, keys=["source_radii", "offsets", "radial_edges", "degree", "order", "drives"]
    )
    f, fm = read_arrays(
        factor,
        pr,
        keys=["factor", "scale", "replaced"]
        if not check
        else ["toroidal_work", "scale", "replaced"],
    )
    m, mm = read_arrays(
        measurement,
        pr,
        keys=[
            "solved_field_row",
            "paths",
            "drives",
            "maximizing_coefficients",
            "maximizing_terms_V",
            "toroidal_cutoffs",
        ],
    )
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    gc, gcm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["old_indices", "change", "replaced"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert (
        gh
        == mm["geometry_sha256"]
        == cm["geometry_sha256"]
        == fm["geometry_sha256"]
        == gcm["geometry_sha256"]
    )
    assert mm["candidate_sha256"] == cm["sha256"] and cm["factor_sha256"] == fm["sha256"]
    assert (
        cm["solution_sha256"] == mm["solution_sha256"] == sm["sha256"]
        and pm["sha256"] == sm["baseline_sha256"]
    )
    assert fm["coordinates_sha256"] == gcm["sha256"]
    np.testing.assert_array_equal(m["drives"], c["drives"])
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    np.testing.assert_array_equal(s["old_indices"], gc["old_indices"])
    np.testing.assert_array_equal(f["replaced"], gc["replaced"])
    at, change, scale = gc["replaced"], gc["change"], f["scale"]
    sh = SHBasis(int(max(c["degree"])), int(max(c["degree"])), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, c["degree"])
    np.testing.assert_array_equal(sh.m, c["order"])
    offsets, radii = c["offsets"], c["source_radii"]
    meta = dict(
        scope=__doc__,
        geometry_sha256=gh,
        candidate_sha256=cm["sha256"],
        factor_sha256=fm["sha256"],
        measurement_sha256=mm["sha256"],
        provenance=pr,
    )

    target = m["solved_field_row"].T
    base = np.zeros_like(target)
    if previous:
        old, om = read_arrays(previous[0], pr, keys=["equation_test", "paths"])
        verified, vm = read_arrays(previous[1], pr, keys=["adjoint_residual", "paths"])
        assert all(
            p["measurement_sha256"] == mm["sha256"] and p["candidate_sha256"] == cm["sha256"]
            for p in (om, vm)
        )
        assert om["sha256"] in vm["provenance"].values()
        np.testing.assert_array_equal(old["paths"], m["paths"])
        np.testing.assert_array_equal(verified["paths"], m["paths"])
        base, target = old["equation_test"], verified["adjoint_residual"]
        meta["previous_bound_sha256"] = vm["sha256"]

    if not check:
        # The adjoint is driven by the independent footprint, not by an
        # upper electric drive. Each column is one physical test path.
        step = cho_solve((f["factor"], True), target / scale[:, None]) / scale[:, None]
        physical = step.copy()
        physical[at] = 0
        physical[: len(change)] += change @ step[at]
        source = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, physical)
        currents = []

        def source_at_node(r):
            return source(sh, r)

        with ThreadPoolExecutor(max_workers=row_workers) as pool:
            for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                samples = np.array(list(pool.map(source_at_node, radii[lo:hi])))
                # Check shared geometry against serial evaluations in
                # the lower, middle and upper gap; preserve node order.
                if row_workers > 1 and i in (0, (len(offsets) - 1) // 2, len(offsets) - 2):
                    np.testing.assert_array_equal(samples[0], source_at_node(radii[lo]))
                currents.append(samples)
                print("Adjoint source interval", i + 1, "/", len(offsets) - 1, flush=True)
        P, volume, dual = _green_work(c["radial_edges"], c["degree"], currents)
        write_packet(
            output,
            dict(
                paths=m["paths"],
                equation_test=base + step,
                equation_increment=step,
                source_dual=dual,
                source_radii=radii,
                source_work=P,
                volume_work=volume,
            ),
            meta,
            source=__file__,
        )
        return

    a, am = read_arrays(check[0], pr)
    residual, rm = read_arrays(check[1], pr, keys=["residual", "drives"])
    assert am["measurement_sha256"] == mm["sha256"] and am["factor_sha256"] == fm["sha256"]
    assert rm["candidate_sha256"] == am["candidate_sha256"] == cm["sha256"]
    assert am.get("previous_bound_sha256") == meta.get("previous_bound_sha256")
    np.testing.assert_array_equal(a["paths"], m["paths"])
    np.testing.assert_array_equal(a["source_radii"], radii)
    np.testing.assert_array_equal(residual["drives"], m["drives"])
    Z = a["equation_test"]
    # Original field packets store the first test alone. Later
    # packets integrate only the incremental source to avoid
    # subtracting two nearly equal magnetic fields.
    step = a["equation_increment"] if previous else Z
    np.testing.assert_allclose(base + step, Z, atol=0, rtol=0)
    rows = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)
    PZ, contrasts = np.zeros_like(Z), np.zeros_like(Z[at])

    def test_at_node(i):
        return rows(sh, radii[i], a["source_dual"][i])

    # Independent shell calculations; sum in radial order as before.
    with ThreadPoolExecutor(max_workers=row_workers) as pool:
        for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            for tests in pool.map(test_at_node, range(lo, hi)):
                PZ += tests.T
                contrasts += (tests[:, : len(change)] @ change).T
            print("Adjoint test interval", i + 1, "/", len(offsets) - 1, flush=True)
    PZ[at] = contrasts
    defect = target - (_signed_work(f["toroidal_work"], step) + PZ)
    T = f["toroidal_work"]
    T /= scale[:, None]
    T /= scale[None, :]
    unit = sm["voltage_unit"]
    # Use identical drives for both factorizations. Reversing the
    # ordering also selects the opposite triangle of the stored Gram.
    r = np.einsum(
        "id,lpd->pil", residual["residual"][-1], m["maximizing_coefficients"], optimize=True
    )
    v = m["maximizing_terms_V"][:, :, 0].T / unit
    intervals = []
    for order in (slice(None), slice(None, None, -1)):
        L = cholesky(T[order, order], lower=True)
        intervals.append(
            unit
            * np.array(
                [
                    converged_voltage_interval(
                        L, scale[order], z[order], d[order], rhs[order], volts
                    )
                    for z, d, rhs, volts in zip(Z.T, defect.T, r, v, strict=True)
                ]
            )
        )
    write_packet(
        output,
        dict(
            paths=m["paths"],
            toroidal_cutoffs=m["toroidal_cutoffs"],
            adjoint_residual=defect,
            estimate_of_iteration_error_V=unit * np.einsum("ip,pil->pl", Z, r),
            fully_solved_native_voltage_interval_V=intervals[0],
            reversed_order_interval_V=intervals[1],
            source_work_from_rows=step.T @ PZ,
            source_work_from_field=a["volume_work"].sum(0),
        ),
        meta,
        source=__file__,
    )


def geographic_current_residual(output, observer, voltages, step, equations, factor, coordinates):
    """Separate a held-out voltage by the frozen old-current adjoint.

    Project no circuit into the solve. At the final free rates split
    the adjoint term into one upper-drive contribution and one from
    each added FAC load. The remainder is not an error enclosure.
    """
    from green_switch_iteration import magnetic_span_step
    from shared_switch_work import relaxed_fac_fields

    pr = {}
    o, om = read_arrays(
        observer, pr, keys=["old_source_V", "fine_source_V", "cases", "fixed_drive"]
    )
    v, vm = read_arrays(voltages, pr, keys=["total_V", "cases", "fixed_drive"])
    k, km = read_arrays(
        step, pr, keys=["fine_coefficients", "poloidal_work", "toroidal_work", "upper_work"]
    )
    r, rm = read_arrays(
        equations,
        pr,
        keys=["current_equation_residual", "old_residual_for_unit_loads", "current_coordinates"],
    )
    f, fm = read_arrays(factor, pr, keys=["scale", "factor", "replaced"])
    x, xm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert fm["solution_sha256"] == om["solution_sha256"] == km["solution_sha256"]
    assert fm["coordinates_sha256"] == xm["sha256"] and om["sha256"] == vm["observer_sha256"]
    assert rm["step_sha256"] == vm["step_sha256"] == km["sha256"]
    np.testing.assert_array_equal(f["replaced"], x["replaced"])
    np.testing.assert_array_equal(o["cases"], v["cases"])
    np.testing.assert_array_equal(o["fixed_drive"], v["fixed_drive"])
    unit = fm["voltage_unit"]
    h = o["old_source_V"].sum(1) / unit
    # The observed flux is a covector. Use the transpose of the change
    # of physical currents, not the inverse change for coefficients.
    C = x["change"]
    h[:, x["replaced"]] = _signed_work(h[:, : len(C)], C)
    scale = f["scale"][:, None]
    z = cho_solve((f["factor"], True), h.T / scale) / scale
    assert len(z) == rm["original_current_count"]
    work = np.stack(
        [unit * _signed_work(z.T, row[: len(z)]) for row in r["current_equation_residual"]]
    )
    loads = unit * _signed_work(z.T, r["old_residual_for_unit_loads"])
    n = work.shape[-1]
    upper = loads[:, :n]
    fac = loads[:, n:, None] * k["fine_coefficients"][-1]
    # In the trial itself, separate the original currents' response
    # to the upper drive from their induced response to each unit FAC.
    # This is exact block elimination, not the frozen-adjoint estimate.
    C = r["current_coordinates"]
    F = C[len(z) :]
    H = k["poloidal_work"] + k["toroidal_work"]
    rows = unit * _signed_work(h, C[: len(z)]) + o["fine_source_V"].sum(1) @ F
    pure = np.flatnonzero(~F.any(axis=0))
    drive_V = rows[:, pure] @ magnetic_span_step(H[np.ix_(pure, pure)], k["upper_work"][pure])
    fac_V = rows @ relaxed_fac_fields(H, F)
    write_packet(
        output,
        dict(
            cases=o["cases"],
            fixed_drive=o["fixed_drive"],
            observed_V=v["total_V"],
            old_current_V=work,
            remainder_V=v["total_V"] - work,
            upper_drive_V=upper,
            fac_load_V=fac,
            conditioned_replay_V=upper + fac.sum(1) - work[-1],
            trial_upper_drive_V=drive_V,
            trial_unit_fac_V=fac_V,
            trial_fac_coefficients=k["fine_coefficients"],
            trial_unrelaxed_V=v["total_V"] - drive_V - fac_V @ k["fine_coefficients"],
        ),
        dict(
            scope=geographic_current_residual.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=km["geometry_sha256"],
            observer_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def predict_screening(output, step, equations, direction, factor, observer, voltages, coordinates):
    """Predict how the original currents readjust before re-solving.

    Only the self/mutual work among the new response patterns is
    estimated from the old factor. The retained field, cross work,
    driving work and footprint rows have all been measured. This is
    a falsifiable prediction, not a physical equilibrium or bound.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import magnetic_span_step
    from scipy.linalg import eigvalsh

    pr = {}
    k, km = read_arrays(step, pr, keys=["poloidal_work", "toroidal_work", "span_coefficients"])
    a, am = read_arrays(
        equations, pr, keys=["current_coordinates", "signed_current_action", "applied"]
    )
    w, wm = read_arrays(direction, pr, keys=["equation_direction", "physical_direction"])
    f, fm = read_arrays(factor, pr, keys=["factor", "scale"])
    coords, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    assert fm["coordinates_sha256"] == cm["sha256"]
    o, om = read_arrays(
        observer, pr, keys=["old_source_V", "fine_source_V", "cases", "fixed_drive"]
    )
    v, vm = read_arrays(voltages, pr, keys=["total_V", "cases", "fixed_drive"])
    assert km["sha256"] == am["step_sha256"] == wm["step_sha256"] == vm["step_sha256"]
    assert wm["equations_sha256"] == am["sha256"] and wm["factor_sha256"] == fm["sha256"]
    assert om["sha256"] == vm["observer_sha256"] and om["sources_sha256"] == km["sources_sha256"]
    np.testing.assert_array_equal(o["cases"], v["cases"])
    np.testing.assert_array_equal(o["fixed_drive"], v["fixed_drive"])
    W = w["equation_direction"]
    F = a["current_coordinates"][len(W) :]
    H = k["poloidal_work"] + k["toroidal_work"]
    B = _signed_work(W.T, a["signed_current_action"][: len(W)])
    D = _signed_work(W.T, a["applied"][: len(W)]) + B @ k["span_coefficients"][-1]
    old = o["old_source_V"].sum(1)
    retained = physical_directions(a["current_coordinates"][: len(W)], coords)
    h = _signed_work(old, retained) + o["fine_source_V"].sum(1) @ F
    hw = _signed_work(old, w["physical_direction"])
    # M = diag(s) L L.T diag(s). Do not substitute M for the
    # already measured magnetic field or for its signed cross terms.
    projected = f["factor"].T @ (f["scale"][:, None] * W)
    G = projected.T @ projected
    prediction, effective, amplitude, stiffness = [], [], [], []
    for free in (np.flatnonzero(~F.any(axis=0)), np.arange(len(H))):
        A = magnetic_span_step(H[np.ix_(free, free)], B[:, free].T)
        S = G + B[:, free] @ A
        Z = magnetic_span_step(S, D)
        row = hw + h[:, free] @ A
        prediction.append(v["total_V"][-1] + row @ Z)
        effective.append(row)
        amplitude.append(Z)
        stiffness.append(S)
    scale = np.sqrt(np.outer(G.diagonal(), G.diagonal()))
    write_packet(
        output,
        dict(
            cases=o["cases"],
            fixed_drive=o["fixed_drive"],
            before_V=v["total_V"][-1],
            predicted_V=prediction,
            effective_circuit_row_V=effective,
            predicted_amplitudes=amplitude,
            new_load_work=D,
            estimated_new_work=G,
            estimated_relaxed_work=stiffness,
            relative_free_work=eigvalsh((S + S.T) / (2 * scale), G / scale),
        ),
        dict(
            scope=predict_screening.__doc__,
            step_sha256=km["sha256"],
            direction_sha256=wm["sha256"],
            observer_sha256=om["sha256"],
            states=["FAC amplitudes held", "all FAC amplitudes free"],
            provenance=pr,
        ),
        source=__file__,
    )


def check_screening_work(output, prediction, step, voltages, direction, factor):
    """Separate the poloidal and toroidal errors in a work prediction.

    Change only the estimated work among the new response patterns.
    Using both measured components must recover the independently
    observed re-solve. The two mixed cases are diagnostics, not models.
    """
    from green_switch_iteration import magnetic_span_step
    from scipy.linalg import eigvalsh

    pr = {}
    a, am = read_arrays(prediction, pr)
    k, km = read_arrays(step, pr, keys=["poloidal_work", "toroidal_work"])
    v, vm = read_arrays(voltages, pr, keys=["total_V", "cases", "fixed_drive"])
    w, wm = read_arrays(direction, pr, keys=["equation_direction"])
    f, fm = read_arrays(factor, pr, keys=["toroidal_work"])
    assert km["step_sha256"] == am["step_sha256"] == wm["step_sha256"]
    assert km["response_sha256"] == am["direction_sha256"] == wm["sha256"]
    assert vm["step_sha256"] == km["sha256"] and vm["observer_sha256"] == am["observer_sha256"]
    assert wm["factor_sha256"] == fm["sha256"]
    np.testing.assert_array_equal(v["cases"], a["cases"])
    np.testing.assert_array_equal(v["fixed_drive"], a["fixed_drive"])
    W = w["equation_direction"]
    n = W.shape[1]
    G = a["estimated_new_work"]
    T0 = W.T @ (f["toroidal_work"] @ W)
    P0 = G - T0
    P, T = (k[name][-n:, -n:] for name in ("poloidal_work", "toroidal_work"))
    measured = v["total_V"][
        [km["trial_order"].index("all original responses, FAC amplitudes held (diagnostic)"), -1]
    ]
    estimates = []
    for p, t in ((P0, T0), (P, T0), (P0, T), (P, T)):
        change = (p - P0) + (t - T0)
        estimates.append(
            np.stack(
                [
                    a["before_V"] + row @ magnetic_span_step(S + change, a["new_load_work"])
                    for S, row in zip(
                        a["estimated_relaxed_work"], a["effective_circuit_row_V"], strict=True
                    )
                ]
            )
        )
    scale = np.sqrt(np.outer(G.diagonal(), G.diagonal()))
    write_packet(
        output,
        dict(
            cases=a["cases"],
            fixed_drive=a["fixed_drive"],
            conditional_V=estimates,
            observed_V=measured,
            replay_V=estimates[-1] - measured,
            estimated_poloidal_work=P0,
            measured_poloidal_work=P,
            estimated_toroidal_work=T0,
            measured_toroidal_work=T,
            relative_response_work=eigvalsh((P + P.T + T + T.T) / (2 * scale), G / scale),
        ),
        dict(
            scope=check_screening_work.__doc__,
            step_sha256=km["sha256"],
            prediction_sha256=am["sha256"],
            states=am["states"],
            work=["estimated P and T", "measured P only", "measured T only", "measured P and T"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__" and sys.argv[1:2] == ["check-screening-work"]:
    p = argparse.ArgumentParser(description=check_screening_work.__doc__)
    for name in ("output", "prediction", "step", "voltages", "direction", "factor"):
        p.add_argument(name, type=Path)
    check_screening_work(**vars(p.parse_args(sys.argv[2:])))
elif __name__ == "__main__" and sys.argv[1:2] == ["predict-screening"]:
    p = argparse.ArgumentParser(description=predict_screening.__doc__)
    for name in (
        "output",
        "step",
        "equations",
        "direction",
        "factor",
        "observer",
        "voltages",
        "coordinates",
    ):
        p.add_argument(name, type=Path)
    predict_screening(**vars(p.parse_args(sys.argv[2:])))
elif __name__ == "__main__" and sys.argv[1:2] == ["geographic"]:
    p = argparse.ArgumentParser(description=geographic_current_residual.__doc__)
    for name in ("output", "observer", "voltages", "step", "equations", "factor", "coordinates"):
        p.add_argument(name, type=Path)
    geographic_current_residual(**vars(p.parse_args(sys.argv[2:])))
elif __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution", "rates", "factor", "measurement"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", type=Path, nargs=2, metavar=("ADJOINT_FIELD", "FULL_RESIDUAL"))
    p.add_argument(
        "--refine",
        type=Path,
        nargs=2,
        metavar=("PREVIOUS_FIELD", "PREVIOUS_BOUND"),
        help="Correct the independently measured adjoint residual, not the current rates.",
    )
    p.add_argument(
        "--row-workers", type=int, default=3, help="Concurrent independent shell tests."
    )
    a = p.parse_args()
    measure(
        a.output,
        a.solution,
        a.rates,
        a.factor,
        a.measurement,
        a.check,
        row_workers=a.row_workers,
        previous=a.refine,
    )
