"""Equilibrate finer closed FACs together with the original currents.

There are four groups of physical fields, one column per boundary
drive in each: X (old solution), U (response to its work defect),
V (all old FACs/sheets responding to a new FAC) and Z=V+Y (that
response together with the finer FAC itself). Form Z in the source
before integrating energy. This is a change of coordinates, not a
constraint on V or Y: both V and Z are independently adjustable.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from apex_height_work import height_profiles, height_shell_load, nested_switch_load
from closed_footprint_work import toroidal_test_load
from extend_longitude_potentials import write_packet
from green_switch_iteration import (
    _green_work,
    _signed_work,
    green_perimeter_work,
    magnetic_span_step,
)
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scripts.tools.observe_coupled_fields import read_arrays


def compensated_fields(original, fine):
    """Append V+Y to [X,U,V] in the same physical field coordinates."""
    n = fine.shape[-1]
    return np.concatenate((original, original[..., -n:] + fine), axis=-1)


def field_work(
    output,
    solution,
    rates,
    response,
    directions,
    *,
    spectra=None,
    poloidal=None,
    toroidal=None,
    interval=None,
    workers=1,
):
    """Integrate self and mutual work independently of each circuit."""
    folder, pr = solution.parent, {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    c, cm = read_arrays(
        rates,
        pr,
        keys=[
            "source_radii",
            "offsets",
            "radial_edges",
            "degree",
            "order",
            "drives",
            "equation_candidate",
            "physical_candidate",
        ],
    )
    y, ym = read_arrays(directions, pr, keys=["apex_edges", "fine_currents", "drives"])
    v, vm = read_arrays(response, pr, keys=["equation_direction", "physical_direction", "drives"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, cm, ym, vm, pm, tm))
    assert cm["solution_sha256"] == ym["solution_sha256"] == vm["solution_sha256"] == sm["sha256"]
    assert vm["candidate_sha256"] == ym["candidate_sha256"] == cm["sha256"]
    assert (
        vm["directions_sha256"] == ym["sha256"]
        and tm["solution_sha256"] == pm["sha256"] == sm["baseline_sha256"]
    )
    for a in (v, y):
        np.testing.assert_array_equal(a["drives"], c["drives"])
    n = c["drives"].shape[1]
    physical = np.column_stack((c["physical_candidate"], v["physical_direction"]))
    equation = np.column_stack((c["equation_candidate"], v["equation_direction"]))
    if physical.shape != equation.shape or physical.shape[-1] != 3 * n:
        raise ValueError("Expected the original rates and both sets of old-current responses.")
    paths = [0, 3, 7]
    ends = trace["endpoints"][[trace["paths"].tolist().index(k) for k in paths]].reshape(-1, 4)
    meta = dict(
        scope=__doc__,
        geometry_sha256=gh,
        solution_sha256=sm["sha256"],
        candidate_sha256=cm["sha256"],
        response_sha256=vm["sha256"],
        directions_sha256=ym["sha256"],
        provenance=pr,
    )
    data = dict(drives=c["drives"], paths=paths)
    if toroidal is None:
        sh = SHBasis(int(max(c["degree"])), int(max(c["degree"])), legendre_method="scipy")
        np.testing.assert_array_equal(sh.n, c["degree"])
        np.testing.assert_array_equal(sh.m, c["order"])
        offsets, rr = c["offsets"], c["source_radii"]
        if spectra is not None:
            from poloidal_current_spectrum import current_spectrum

            first, last = interval or (0, len(offsets) - 1)
            if not 0 <= first < last < len(offsets):
                raise ValueError("Use a nonempty range of physical Green source intervals.")
            source = current_spectrum(folder, geo, native, tubes, s, sm, pm, pr, physical)
            values = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i in range(first, last):
                    lo, hi = offsets[i : i + 2]
                    values.append(np.stack(list(pool.map(lambda r: source(sh, r), rr[lo:hi]))))
                    print(
                        "Compensating FACs/sheets: source interval",
                        i + 1,
                        "/",
                        len(offsets) - 1,
                        flush=True,
                    )
            data.update(
                old_df=np.concatenate(values),
                indices=np.arange(first, last),
                radii=rr[offsets[first] : offsets[last]],
            )
            meta.update(component="old poloidal sources")
        else:
            directory, fine_field = poloidal
            p, fm = read_arrays(fine_field, pr, keys=["source_radii", "current_df"])
            assert fm["directions_sha256"] == ym["sha256"] and fm["component"] == "poloidal"
            np.testing.assert_array_equal(p["source_radii"], rr)
            seen, J = [], []
            for part in sorted(directory.glob("p*.npz")):
                a, am = read_arrays(part, pr)
                assert (
                    am["component"] == "old poloidal sources"
                    and am["response_sha256"] == vm["sha256"]
                )
                idx = a["indices"]
                start, stop = offsets[idx[0]], offsets[idx[-1] + 1]
                np.testing.assert_array_equal(a["radii"], rr[start:stop])
                np.testing.assert_array_equal(idx, np.arange(idx[0], idx[-1] + 1))
                mix = compensated_fields(a["old_df"], p["current_df"][start:stop])
                J.extend(np.split(mix, offsets[idx[1:]] - start))
                seen.extend(idx)
            np.testing.assert_array_equal(seen, np.arange(len(offsets) - 1))
            work, volume, dual = _green_work(c["radial_edges"], c["degree"], J)
            data.update(
                work=work.sum(0),
                volume_work=volume.sum(0),
                source_dual=dual[:, :, n : 3 * n].copy(),
                source_radii=rr,
                perimeter_work=green_perimeter_work(geo, sh, ends, c["radial_edges"], rr, J),
            )
            meta.update(
                component="poloidal", dual_columns="U, V only; X and Y fields saved independently"
            )
    else:
        from experiments.igrf.closed_tube_currents import spline_meridional_transport
        from grazing_current_trials import full_trial
        from localized_cap_currents import CapFootprints, cell_fourier_moments
        from regular_cap_enrichment import parent_cap_sources
        from shell_current import shell_current_source
        from surface_form import poisson_inverse

        measured, compact = toroidal
        a, am = read_arrays(compact, pr)
        p, fm = read_arrays(measured, pr, keys=["shells", "compact_field_coordinates"])
        assert (
            am["sha256"] in sm["provenance"].values() and am["sha256"] in fm["provenance"].values()
        )
        assert fm["directions_sha256"] == ym["sha256"] and fm["component"] == "toroidal"
        np.testing.assert_array_equal(a["shells"], p["shells"])
        coarse = np.asarray(pm["coarse_edges"])
        old, _, _, density = height_profiles(coarse)
        np.testing.assert_array_equal(old, sm["apex_edges"])
        fine, A = y["apex_edges"], y["fine_currents"]
        rule, low = am["old_rule"], pm["order"]
        m, q = rule[1], rule[-1]
        count, cell = pm["longitude_count"], pm["column_cell"]
        dv = 2 * np.pi / count
        angle = cell_fourier_moments(dv * np.arange(count), dv, m, 0)[:, :, 0]
        mu = np.stack(
            [cell_fourier_moments(np.array([v]), dv, m, 0)[0, :, 0] for _, v, _, dv in ends]
        )
        src0, _ = parent_cap_sources(folder, geo, native, pr)
        cap, cfg = full_trial(folder, low)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        idx = s["old_indices"]
        inherited = np.zeros((idx[-1] + 1, physical.shape[-1]))
        inherited[idx] = physical[: len(idx)]
        obs = [a["paths"].tolist().index(k) for k in paths]
        work, volume, perimeter = [], [], []
        for j, i in enumerate(a["shells"]):
            r, dw = a["radii"][i], a["weights"][i]
            src = shell_current_source(geo, src0, r, rule)
            J = nested_switch_load(
                src,
                r,
                q,
                tubes,
                cap,
                coarse,
                old,
                density,
                angle,
                cell,
                idx,
                inherited,
                physical,
                sm["old_count"],
                low,
                m,
            )
            Y = height_shell_load(
                src.form, r, fine, lambda u: spline_meridional_transport(u, 0, fine, 0)[1], m, q, A
            )
            load = compensated_fields(J, Y)
            F = a["current_factor"][j].copy()
            F[:, a["replaced"]] = a["difference_factor"][j]
            current = compensated_fields(F @ equation, p["compact_field_coordinates"][j])
            psi = poisson_inverse(src.form, rtol=1e-11)[0](load)
            count_fields = load.shape[-1]
            grad = src.form.gradient(psi) * np.sqrt(dw * src.form.weights)[..., None, None]
            grad = grad.reshape(-1, count_fields)
            extra = current.T @ current
            work.append(
                dw * load.reshape(-1, count_fields).T @ psi.reshape(-1, count_fields) + extra
            )
            volume.append(grad.T @ grad + extra)
            test = toroidal_test_load(src.form, r, ends, mu, q)
            line = dw * test.reshape(-1, len(paths)).T @ psi.reshape(-1, count_fields)
            perimeter.append(line + a["circuit_factor"][j][:, obs].T @ current)
            print("Old currents plus finer FAC: toroidal shell", i, flush=True)
        data.update(
            indices=a["shells"],
            work=np.sum(work, axis=0),
            volume_work=np.sum(volume, axis=0),
            perimeter_work=np.sum(perimeter, axis=0),
        )
        meta.update(component="toroidal")
    write_packet(output, data, meta, source=__file__)


def equilibrium_in_spans(gram, upper):
    """Keep the original rates, then equilibrate X, XUV and XUVZ."""
    n = upper.shape[1]
    raw = np.zeros_like(upper)
    raw[:n] = np.eye(n)
    trials = [raw]
    for count in (n, 3 * n, 4 * n):
        rates = np.zeros_like(upper)
        rates[:count] = magnetic_span_step(gram[:count, :count], upper[:count])
        trials.append(rates)
    return np.stack(trials)


def solve(output, solution, rates, response, directions, inputs):
    """Re-solve the unchanged drive before observing the perimeters."""
    factor, restricted, poloidal, shell_directory = inputs
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "physical_candidate", "drives"])
    v, vm = read_arrays(response, pr, keys=["equation_direction", "physical_direction", "drives"])
    _, ym = read_arrays(directions, pr, keys=[])
    f, fm = read_arrays(factor, pr, keys=["upper_work"])
    k, km = read_arrays(restricted, pr, keys=["gram", "cross_poloidal", "cross_toroidal"])
    p, pm = read_arrays(
        poloidal, pr, keys=["work", "volume_work", "perimeter_work", "drives", "paths"]
    )
    native, nm = read_arrays(
        solution.parent / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"]
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (xm, vm, ym, fm, km, pm, nm))
    assert sm["sha256"] == xm["solution_sha256"] == vm["solution_sha256"] == ym["solution_sha256"]
    assert pm["response_sha256"] == vm["sha256"] and vm["factor_sha256"] == fm["sha256"]
    assert all(m["candidate_sha256"] == xm["sha256"] for m in (ym, km, vm, pm))
    assert all(m["directions_sha256"] == ym["sha256"] for m in (vm, km, pm))
    for a in (v, p):
        np.testing.assert_array_equal(a["drives"], x["drives"])
    T, TV = np.zeros_like(p["work"]), np.zeros_like(p["volume_work"])
    perimeter, seen = np.zeros_like(p["perimeter_work"]), []
    for name in sorted(shell_directory.glob("s*.npz")):
        a, am = read_arrays(name, pr)
        assert am["component"] == "toroidal" and am["response_sha256"] == vm["sha256"]
        for key in ("drives", "paths"):
            np.testing.assert_array_equal(a[key], p[key])
        T += a["work"]
        TV += a["volume_work"]
        perimeter += a["perimeter_work"]
        seen.extend(a["indices"])
    np.testing.assert_array_equal(seen, np.arange(len(native["radii"])))
    n = x["drives"].shape[1]
    E = np.column_stack((x["equation_candidate"], v["equation_direction"]))
    old_upper = _signed_work(E.T, f["upper_work"] @ x["drives"])
    # Y is closed: the applied upper work on Z=V+Y equals that on V.
    upper = np.vstack((old_upper, old_upper[-n:]))
    H, HV = p["work"] + T, p["volume_work"] + TV
    trials = equilibrium_in_spans(H, upper)
    volume_trials = equilibrium_in_spans(HV, upper)
    old = trials[:, : 3 * n].copy()
    fine = trials[:, 3 * n :]
    old[:, -n:] += fine
    xy = np.zeros((4 * n, 2 * n))
    xy[:n, :n] = xy[3 * n :, n:] = np.eye(n)
    xy[2 * n : 3 * n, n:] = -np.eye(n)
    unit = sm["voltage_unit"]
    unit_gram = H / np.sqrt(np.outer(H.diagonal(), H.diagonal()))
    write_packet(
        output,
        dict(
            drives=x["drives"],
            paths=p["paths"],
            span_coefficients=trials,
            old_equation_currents=E @ old,
            old_physical_currents=np.column_stack(
                (x["physical_candidate"], v["physical_direction"])
            )
            @ old,
            fine_coefficients=fine,
            upper_work=upper,
            poloidal_work=p["work"],
            toroidal_work=T,
            volume_poloidal_work=p["volume_work"],
            volume_toroidal_work=TV,
            scaled_gram_eigenvalues=np.linalg.eigvalsh(unit_gram),
            applied_work=-trials.swapaxes(-1, -2) @ upper,
            magnetic_work=trials.swapaxes(-1, -2) @ H @ trials,
            projected_equations=upper + H @ trials,
            restricted_gram_replay=xy.T @ H @ xy - k["gram"],
            cross_poloidal_replay=p["work"][:n] @ xy[:, n:] - k["cross_poloidal"].T,
            cross_toroidal_replay=T[:n] @ xy[:, n:] - k["cross_toroidal"].T,
            native_poloidal_V=unit * p["perimeter_work"] @ trials,
            native_toroidal_V=unit * perimeter @ trials,
            basis_poloidal_V=unit * p["perimeter_work"],
            basis_toroidal_V=unit * perimeter,
            volume_solve_voltage_change_V=unit
            * (p["perimeter_work"] + perimeter)
            @ (volume_trials - trials),
        ),
        dict(
            scope=solve.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            directions_sha256=ym["sha256"],
            response_sha256=vm["sha256"],
            trial_order=[
                "original rates",
                "equilibrate X",
                "old currents in XUV",
                "old and finer currents in XUVZ",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_test_work(parts, field_hash, replaced, drives, intervals, shape, pr):
    """Sum every source interval, keeping the signed FAC/sheet rows."""
    work, seen = np.zeros(shape), []
    for part in sorted(parts.glob("p*.npz")):
        p, m = read_arrays(part, pr)
        assert m["component"] == "poloidal" and m["field_sha256"] == field_hash
        np.testing.assert_array_equal(p["replaced"], replaced)
        np.testing.assert_array_equal(p["drives"], drives)
        work += p["work"]
        seen.extend(p["indices"])
    np.testing.assert_array_equal(seen, np.arange(intervals))
    return work


def old_current_load_defects(gram, upper, fine_work, tests, applied, mutual):
    """Separate the drive and unit-FAC defects on every old current."""
    coeff = magnetic_span_step(gram, np.column_stack((upper, fine_work)))
    ndrive = upper.shape[1]
    return tests @ coeff[:, :ndrive] + applied, tests @ coeff[:, ndrive:] + mutual


def current_equations(
    output, solution, rates, response, directions, inputs, increment=None, geographic=None
):
    """Independently test all old currents plus the three added FACs.

    Use the positive toroidal energy to bound what unfinished current
    iteration can do to the held-out voltage in this finite model.
    The footprint adjoint changes the error estimate, not the rates.
    """
    from green_footprint_adjoint import (
        converged_voltage_interval,
        measured_field_bound,
        minimum_width_error_form,
        minimum_width_interval,
        minimum_work_residual,
        voltage_bounds,
    )
    from scipy.linalg import cholesky, eigvalsh, solve_triangular

    step, factor, residual, fine_work, poloidal, parts, measurement, adjoint, bound = inputs
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "offsets", "drives"])
    _, ym = read_arrays(directions, pr, keys=[])
    v, vm = read_arrays(
        response,
        pr,
        keys=[
            "mutual_poloidal",
            "mutual_toroidal",
            "equation_direction",
            "restricted_all_old_residual",
        ],
    )
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "span_coefficients",
            "old_equation_currents",
            "fine_coefficients",
            "upper_work",
            "drives",
            "paths",
            "poloidal_work",
            "toroidal_work",
            "native_poloidal_V",
            "native_toroidal_V",
            "basis_poloidal_V",
            "basis_toroidal_V",
        ],
    )
    f, fm = read_arrays(
        factor, pr, keys=["toroidal_work", "upper_work", "replaced", "factor", "scale"]
    )
    r, rm = read_arrays(residual, pr, keys=["residual", "drives"])
    y, ywm = read_arrays(
        fine_work, pr, keys=["poloidal_work", "toroidal_work", "poloidal_V", "toroidal_V", "paths"]
    )
    _, pm = read_arrays(poloidal, pr, keys=[])
    h, hm = read_arrays(
        measurement, pr, keys=["solved_field_row", "paths", "maximizing_coefficients", "drives"]
    )
    a, am = read_arrays(adjoint, pr, keys=["equation_test", "paths"])
    b, bm = read_arrays(bound, pr, keys=["adjoint_residual", "paths"])
    assert all(
        m["geometry_sha256"] == sm["geometry_sha256"]
        for m in (xm, vm, ym, km, fm, rm, ywm, pm, hm, am, bm)
    )
    assert all(
        m["candidate_sha256"] == xm["sha256"] for m in (vm, ym, km, rm, ywm, pm, hm, am, bm)
    )
    assert all(m["directions_sha256"] == ym["sha256"] for m in (vm, km, ywm, pm))
    assert pm["response_sha256"] == km["response_sha256"] == vm["sha256"]
    assert (
        fm["sha256"]
        == xm["factor_sha256"]
        == rm["factor_sha256"]
        == am["factor_sha256"]
        == bm["factor_sha256"]
    )
    assert (
        bm["measurement_sha256"] == am["measurement_sha256"] == hm["sha256"]
        and am["sha256"] in bm["provenance"].values()
    )
    for packet in (k, r, h):
        np.testing.assert_array_equal(packet["drives"], x["drives"])
    for packet in (a, b):
        np.testing.assert_array_equal(packet["paths"], h["paths"])
    U = v["equation_direction"]
    intervals = len(x["offsets"]) - 1
    PU = poloidal_test_work(
        parts, pm["sha256"], f["replaced"], x["drives"], intervals, U.shape, pr
    )
    n = x["drives"].shape[1]
    E = np.column_stack((x["equation_candidate"], U))
    unit = sm["voltage_unit"]
    f0 = f["upper_work"] @ x["drives"]
    HU = _signed_work(f["toroidal_work"], U) + PU
    B = v["mutual_toroidal"] + v["mutual_poloidal"]
    D = y["poloidal_work"] + y["toroidal_work"]
    old_action = compensated_fields(np.column_stack((r["residual"][-1] - f0, HU)), B)
    new_action = compensated_fields(_signed_work(B.T, E), D)
    action = np.vstack((old_action, new_action))
    # The same measured poloidal fields bound the energy of currents
    # outside our trial. Their inner products must include the sheets.
    PX = r["residual"][-1] - f0 - _signed_work(f["toroidal_work"], x["equation_candidate"])
    BP = v["mutual_poloidal"]
    pa = np.vstack(
        (
            compensated_fields(np.column_stack((PX, PU)), BP),
            compensated_fields(_signed_work(BP.T, E), y["poloidal_work"]),
        )
    )
    applied = np.vstack((f0, np.zeros((n, n))))
    current_columns = compensated_fields(
        np.vstack((E, np.zeros((n, 3 * n)))), np.vstack((np.zeros_like(B), np.eye(n)))
    )
    hashes = []
    for search, field, new_parts in increment or ():
        add, wd = read_arrays(search, pr, keys=["equation_direction", "drives"])
        _, wf = read_arrays(field, pr, keys=[])
        assert wf["search_sha256"] == wd["sha256"] and wf["step_sha256"] == wd["step_sha256"]
        hashes.append(wd["sha256"])
        np.testing.assert_array_equal(add["drives"], x["drives"])
        W = add["equation_direction"]
        PW = poloidal_test_work(
            new_parts, wf["sha256"], f["replaced"], x["drives"], intervals, W.shape, pr
        )
        action = np.column_stack(
            (action, np.vstack((PW + _signed_work(f["toroidal_work"], W), _signed_work(B.T, W))))
        )
        pa = np.column_stack((pa, np.vstack((PW, _signed_work(BP.T, W)))))
        current_columns = np.column_stack(
            (current_columns, np.vstack((W, np.zeros((n, W.shape[1])))))
        )
    expected = km.get(
        "retained_search_sha256", [km["search_sha256"]] if "search_sha256" in km else []
    )
    if hashes != expected:
        raise ValueError("Test all retained current fields, in solve order.")
    rates_in_span = k["span_coefficients"]
    defect = action @ rates_in_span + applied
    H = k["poloidal_work"] + k["toroidal_work"]
    # Test a represented compact FAC independently of its perimeter.
    _, native, _, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"]
    compact = s["old_indices"].tolist().index(native["regular"].shape[1])
    volt = k["native_poloidal_V"] + k["native_toroidal_V"]
    norm0 = np.linalg.norm(
        solve_triangular(f["factor"], f0 / f["scale"][:, None], lower=True), axis=0
    )
    relative = [
        np.linalg.norm(
            solve_triangular(f["factor"], z[: len(f0)] / f["scale"][:, None], lower=True), axis=0
        )
        / norm0
        for z in defect
    ]
    j, p = k["paths"].tolist().index(3), h["paths"].tolist().index(3)
    fixed = h["maximizing_coefficients"][-1, p]
    # A pure finer current is Z minus V. The original footprint row
    # is available independently on every old FAC and sheet.
    row = (k["basis_poloidal_V"][j] + k["basis_toroidal_V"][j]) / unit
    zi = np.arange(3 * n, 4 * n)
    hy = row[zi] - row[2 * n : 3 * n]
    held = np.r_[h["solved_field_row"][p], hy]
    z0 = np.r_[a["equation_test"][:, p], np.zeros(n)]
    d0 = np.r_[
        b["adjoint_residual"][:, p], hy - _signed_work(B.T, a["equation_test"][:, p : p + 1])[:, 0]
    ]
    # Exact signed change relative to the original rates. H z = h-d
    # lets us measure the old-equation term in either pairing order.
    dx = k["old_equation_currents"] - k["old_equation_currents"][0]
    fine = k["fine_coefficients"]
    old_test = a["equation_test"][:, p : p + 1].T
    old_defect = b["adjoint_residual"][:, p : p + 1].T
    mutual = _signed_work(old_test, B)
    old_term = (
        np.stack([_signed_work(h["solved_field_row"][p : p + 1] - old_defect, t)[0] for t in dx])
        + (mutual @ fine)[:, 0]
    )
    dual_term = np.stack([_signed_work(old_defect, t)[0] for t in dx])
    fine_term = ((hy - mutual) @ fine)[:, 0]
    terms = unit * np.stack((old_term, dual_term, fine_term), axis=1)
    reversed_old_term = unit * np.stack(
        [_signed_work(old_test, (t - defect[0])[: len(f0)])[0] for t in defect]
    )
    correction = magnetic_span_step(H, -_signed_work(current_columns.T, d0[:, None]))
    z = z0 + current_columns @ correction[:, 0]
    dz = d0 - action @ correction[:, 0]
    tr = np.concatenate((k["old_equation_currents"], k["fine_coefficients"]), axis=1)
    w = held @ tr[-1]
    # H=T+P, P>=0. Elimination in T also measures the least possible
    # independent magnetic energy of the three added currents.
    T = np.block(
        [[f["toroidal_work"], v["mutual_toroidal"]], [v["mutual_toroidal"].T, y["toroidal_work"]]]
    )
    scale = T.diagonal() ** 0.5
    T /= scale[:, None]
    T /= scale[None, :]
    Schur, intervals, fixed_fine = [], [], []
    projected_intervals, projected_fixed = [], []
    lower_schur = []
    # Minimizing over only the measured old response patterns
    # gives an upper bound to the true minimum over all old currents.
    oi = np.setdiff1d(np.arange(len(H)), zi)
    cross = H[np.ix_(oi, zi)]
    trial_schur = H[np.ix_(zi, zi)] + cross.T @ magnetic_span_step(H[np.ix_(oi, oi)], cross)
    # Separate the old-current response to the external drive from
    # the old-current response to the magnetic field of the finer FACs.
    # Z minus V is a pure finer source with no imposed upper work.
    drive_defect, screening_defect = old_current_load_defects(
        H[np.ix_(oi, oi)],
        k["upper_work"][oi],
        cross - H[np.ix_(oi, zi - n)],
        action[: len(f0), oi],
        f0,
        B,
    )
    load_terms = np.stack((drive_defect, screening_defect @ fine[-1]))
    # Test both loads with the same footprint adjoint, without fitting
    # either the old currents or the finer amplitudes to the footprint.
    load_voltages = unit * np.stack([_signed_work(old_test, t)[0] for t in load_terms])
    inverse_estimate = D + _signed_work(B.T, U[:, -n:])
    minimum_intervals = []
    observer_intervals, observer_centres, observer_factors, observer_info = [], [], [], {}
    if geographic:
        c, cm = read_arrays(geographic, pr)
        assert cm["step_sha256"] == km["sha256"] and c["high_path"] == k["paths"][j]
        np.testing.assert_array_equal(c["fixed_drive"], fixed)
        _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
        coord, coord_meta = read_arrays(
            Path(parent["difference_work"]["coordinates"]), pr, keys=["replaced", "change"]
        )
        assert fm["coordinates_sha256"] == coord_meta["sha256"]
        np.testing.assert_array_equal(f["replaced"], coord["replaced"])
        # The circuit acts on physical currents; the solve uses a
        # compensated source basis. Transform the linear functional,
        # never the field or the measured voltage.
        physical_row, fine_row = c["geographic_old_work"], c["geographic_fine_work"]
        recorded = c["high_old_V"][-1] + c["high_fine_V"][-1]
        nhigh = len(physical_row)
        # Earlier packets kept complete observation rows only for C3.
        # Never infer an observation row from a single measured voltage.
        control_labels = []
        if "control_old_work" in c:
            physical_row = np.vstack((physical_row, c["control_old_work"]))
            fine_row = np.vstack((fine_row, c["control_fine_work"]))
            recorded = np.vstack((recorded, c["control_V"]))
            control_labels = (
                c["control_labels"].tolist()
                if "control_labels" in c
                else [
                    f"C{path} P{c['poloidal_cutoff']}/T{c['toroidal_cutoffs'][0]}"
                    for path in c["control_paths"]
                ]
            )
        old_row = physical_row.copy()
        old_row[:, coord["replaced"]] = _signed_work(
            old_row[:, : len(coord["change"])], coord["change"]
        )
        all_rows = np.column_stack((old_row, fine_row))
        observed, controls = all_rows[:nhigh], all_rows[nhigh:]
        replay = unit * _signed_work(all_rows, tr[-1]) - recorded
        # The published observer contracted signed physical rates.
        # Expanding the compensated rates and applying the row first
        # are mathematically equivalent, not bitwise equivalent.
        ph, _ = read_arrays(step, pr, keys=["old_physical_currents"])
        actual = ph["old_physical_currents"][-1]
        xe = k["old_equation_currents"][-1]
        C, at = coord["change"], coord["replaced"]
        expanded = xe.copy()
        expanded[at] = 0
        absolute = abs(expanded)
        expanded[: len(C)] += _signed_work(C, xe[at])
        absolute[: len(C)] += abs(C) @ abs(xe[at])
        state_replay = unit * _signed_work(physical_row, expanded - actual)
        # Standard n-term dot-product roundoff bound. Scale using the
        # unsigned contractions, not the nearly cancelled voltage.
        neps = (len(xe) + len(C) + len(at) + n + 4) * np.finfo(float).eps
        rounding = (
            unit
            * neps
            / (1 - neps)
            * (abs(physical_row) @ (absolute + abs(actual)) + 2 * abs(fine_row) @ abs(fine[-1]))
        )
        assert np.all(abs(replay - state_replay) <= rounding)
        observer_info = dict(
            geographic_poloidal_cutoff=c["poloidal_cutoff"],
            geographic_toroidal_cutoffs=c["toroidal_cutoffs"],
            geographic_voltage_replay_V=replay,
            geographic_state_expansion_replay_V=state_replay,
            geographic_contraction_roundoff_bound_V=rounding,
        )
    original_span_intervals = []
    residual_trials = []
    xy = np.zeros((len(H), 2 * n))
    xy[:n, :n] = xy[zi, n:] = np.eye(n)
    xy[2 * n : 3 * n, n:] = -np.eye(n)
    used = np.column_stack((np.eye(n), fixed))
    # Conditional question: if these particular fine amplitudes are
    # frozen, how much voltage survives exact old-current equilibrium?
    # Include the earlier restricted step, not just the new trials.
    earlier_path = y["paths"].tolist().index(3)
    earlier_V = (y["poloidal_V"] + y["toroidal_V"])[-1, earlier_path]
    conditional_V = np.vstack((earlier_V[None, :], volt[:, j]))
    conditional_r = np.concatenate((v["restricted_all_old_residual"][None], defect[:, : len(f0)]))
    for order in (np.arange(len(T)), np.r_[np.arange(len(f0))[::-1], len(f0) + np.arange(n)]):
        L = cholesky(T[np.ix_(order, order)], lower=True)
        # The bottom Cholesky block factors the exact toroidal Schur.
        ls = scale[-n:, None] * L[-n:, -n:]
        Schur.append(eigvalsh(ls @ ls.T, y["toroidal_work"]))
        lower_schur.append(eigvalsh(ls @ ls.T, D))
        old = order[:-n]
        measured = measured_field_bound(L, scale[order], pa[order], k["poloidal_work"])
        if geographic:
            rows = [
                *observed,
                observed[-1] - held,
                observed[-1] - observed[0],
                *np.diff(observed, axis=0),
                *controls,
            ]
            bounds, centres, factors = [], [], []
            for i, obs in enumerate(rows):
                # Reuse the native adjoint on the high-band circuit.
                # For differences and other loops start from zero:
                # H z is known in both cases.
                absolute = i < len(observed)
                test = z if absolute else np.zeros_like(z)
                mismatch = dz + (obs - held) if absolute else obs
                value = _signed_work(obs[None], tr[-1])[0]
                centre, error = minimum_width_error_form(
                    L,
                    scale[order],
                    measured,
                    current_columns[order],
                    action[order],
                    obs[order],
                    test[order],
                    mismatch[order],
                    defect[-1, order],
                    value,
                )
                # QR preserves all inter-drive correlations in three
                # rows. Do not add separate, worst-case error bars.
                R = np.linalg.qr(error, mode="r")
                centres.append(unit * centre)
                factors.append(unit * R)
                bounds.append(unit * voltage_bounds(centre, R, used))
            observer_intervals.append(bounds)
            observer_centres.append(centres)
            observer_factors.append(factors)
        residual_trials.append(
            rates_in_span[-1]
            + minimum_work_residual(L, scale[order], measured, action[order], -defect[-1, order])
        )
        measured_old = measured_field_bound(L[:-n, :-n], scale[old], pa[old], k["poloidal_work"])
        first_fields = measured_field_bound(
            L, scale[order], pa[order] @ xy, xy.T @ k["poloidal_work"] @ xy
        )
        original_span_intervals.append(
            unit
            * minimum_width_interval(
                L,
                scale[order],
                first_fields,
                current_columns[order] @ xy,
                action[order] @ xy,
                held[order],
                z0[order],
                d0[order],
                defect[0, order] @ used,
                (volt[0, j] / unit) @ used,
            )
        )
        fixed_fine.append(
            [
                unit
                * converged_voltage_interval(
                    L[:-n, :-n], scale[old], z0[old], d0[old], r[old] @ used, (w0 / unit) @ used
                )
                for r, w0 in zip(conditional_r, conditional_V, strict=True)
            ]
        )
        intervals.append(
            unit
            * converged_voltage_interval(
                L, scale[order], z[order], dz[order], defect[-1, order] @ used, w @ used
            )
        )
        projected_intervals.append(
            unit
            * converged_voltage_interval(
                L,
                scale[order],
                z[order],
                dz[order],
                defect[-1, order] @ used,
                w @ used,
                fields=measured,
            )
        )
        minimum_intervals.append(
            unit
            * minimum_width_interval(
                L,
                scale[order],
                measured,
                current_columns[order],
                action[order],
                held[order],
                z[order],
                dz[order],
                defect[-1, order] @ used,
                w @ used,
            )
        )
        projected_fixed.append(
            [
                unit
                * converged_voltage_interval(
                    L[:-n, :-n],
                    scale[old],
                    z0[old],
                    d0[old],
                    r[old] @ used,
                    (w0 / unit) @ used,
                    fields=measured_old,
                )
                for r, w0 in zip(conditional_r, conditional_V, strict=True)
            ]
        )
    write_packet(
        output,
        dict(
            drives=x["drives"],
            fixed_drive=fixed,
            defect=defect,
            relative_old_dual_norm=relative,
            work_replay=_signed_work(current_columns.T, action) - H,
            represented_equation_V=unit * defect[:, compact],
            represented_perimeter_V=volt[:, k["paths"].tolist().index(0)],
            signed_footprint_replay_V=unit * (held @ tr) - volt[:, j],
            signed_change_terms_V=terms,
            old_term_tested_from_equations_V=reversed_old_term,
            signed_change_replay_V=terms.sum(1) - (volt[:, j] - volt[0, j]),
            toroidal_independent_fractions=Schur,
            independent_total_energy_fraction_lower=lower_schur,
            independent_total_energy_fraction_upper=eigvalsh(trial_schur, D),
            approximate_inverse_energy_fractions=eigvalsh(
                (inverse_estimate + inverse_estimate.T) / 2, D
            ),
            exact_finite_voltage_interval_V=intervals,
            measured_field_voltage_interval_V=projected_intervals,
            minimum_width_voltage_interval_V=minimum_intervals,
            **(
                dict(
                    geographic_voltage_intervals_V=observer_intervals,
                    geographic_voltage_centres_V=observer_centres,
                    geographic_voltage_error_factors_V=observer_factors,
                    **observer_info,
                )
                if geographic
                else {}
            ),
            minimum_residual_coefficients=residual_trials,
            six_direction_voltage_interval_V=original_span_intervals,
            fixed_fine_measured_field_interval_V=projected_fixed,
            poloidal_projection_replay=_signed_work(current_columns.T, pa) - k["poloidal_work"],
            poloidal_current_action=pa,
            current_coordinates=current_columns,
            fixed_fine_old_equilibrium_interval_V=fixed_fine,
            fixed_fine_raw_V=conditional_V @ used,
            adjoint_defect=dz,
            signed_current_action=action,
            applied=applied,
            driven_old_defect=drive_defect,
            finer_FAC_old_defect_per_amplitude=screening_defect,
            old_defect_load_replay=load_terms.sum(0) - defect[-1, : len(f0)],
            old_load_adjoint_V=load_voltages,
        ),
        dict(
            scope=current_equations.__doc__,
            **(
                dict(
                    geographic_interval_rows=[
                        *(f"T{t}" for t in c["toroidal_cutoffs"]),
                        "finest minus native",
                        "finest minus first",
                        *(
                            f"T{b} minus T{a}"
                            for a, b in zip(
                                c["toroidal_cutoffs"][:-1], c["toroidal_cutoffs"][1:], strict=True
                            )
                        ),
                        *control_labels,
                    ]
                )
                if geographic
                else {}
            ),
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            trial_order=km["trial_order"],
            bound_drives="three prescribed drives then the fixed degree-384 combination",
            signed_change_terms=[
                "old equation change tested by footprint adjoint",
                "old adjoint defect on changed old rates",
                "effective finer FAC sensitivity using that adjoint",
            ],
            fixed_fine_trial_order=["earlier restricted six-coordinate step", *km["trial_order"]],
            bounds="original then reversed old-current factorization order; finite model and measured quadrature only",
            provenance=pr,
        ),
        source=__file__,
    )


def residual_trial(output, solution, rates, response, directions, step, equations):
    """Re-solve in the same span, testing every current equation."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    _, ym = read_arrays(directions, pr, keys=[])
    x, xm = read_arrays(rates, pr, keys=["physical_candidate", "equation_candidate"])
    v, vm = read_arrays(response, pr, keys=["physical_direction", "equation_direction"])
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
    a, am = read_arrays(
        equations,
        pr,
        keys=["minimum_residual_coefficients", "signed_current_action", "applied", "drives"],
    )
    assert am["step_sha256"] == km["sha256"] and km["solution_sha256"] == sm["sha256"]
    assert km["response_sha256"] == vm["sha256"] and km["candidate_sha256"] == xm["sha256"]
    assert km["directions_sha256"] == ym["sha256"]
    np.testing.assert_array_equal(a["drives"], k["drives"])
    n = k["drives"].shape[1]
    trials = np.stack(
        (
            k["span_coefficients"][0],
            k["span_coefficients"][-1],
            a["minimum_residual_coefficients"][0],
        )
    )
    old = trials[:, : 3 * n].copy()
    fine = trials[:, 3 * n :]
    old[:, -n:] += fine
    H = k["poloidal_work"] + k["toroidal_work"]
    write_packet(
        output,
        dict(
            drives=k["drives"],
            paths=k["paths"],
            span_coefficients=trials,
            fine_coefficients=fine,
            old_physical_currents=np.column_stack(
                (x["physical_candidate"], v["physical_direction"])
            )
            @ old,
            old_equation_currents=np.column_stack(
                (x["equation_candidate"], v["equation_direction"])
            )
            @ old,
            native_poloidal_V=k["basis_poloidal_V"] @ trials,
            native_toroidal_V=k["basis_toroidal_V"] @ trials,
            projected_equations=H @ trials + k["upper_work"],
            equations=a["signed_current_action"] @ trials + a["applied"],
            magnetic_work=trials.swapaxes(1, 2) @ H @ trials,
            applied_work=-trials.swapaxes(1, 2) @ k["upper_work"],
            factor_order_native_replay_V=(k["basis_poloidal_V"] + k["basis_toroidal_V"])
            @ (a["minimum_residual_coefficients"][1] - trials[-1]),
        ),
        dict(
            scope=residual_trial.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            response_sha256=vm["sha256"],
            directions_sha256=ym["sha256"],
            trial_order=[
                "original rates",
                "twelve-pattern Galerkin",
                "twelve-pattern all-equation minimum residual",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution", "rates", "response", "directions"):
        p.add_argument(name, type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--sources", dest="spectra", action="store_const", const=True)
    modes.add_argument(
        "--poloidal", nargs=2, type=Path, metavar=("SOURCE_DIRECTORY", "FINE_FIELD")
    )
    modes.add_argument(
        "--toroidal", nargs=2, type=Path, metavar=("FINE_FIELD_PACKET", "COMPACT_PACKET")
    )
    p.add_argument("--interval", nargs=2, type=int)
    p.add_argument("--workers", type=int, default=1)
    modes.add_argument(
        "--solve",
        nargs=4,
        type=Path,
        metavar=("FACTOR", "RESTRICTED", "POLOIDAL", "SHELL_DIRECTORY"),
    )
    modes.add_argument(
        "--check-equations",
        nargs=9,
        type=Path,
        metavar=(
            "STEP",
            "FACTOR",
            "RESIDUAL",
            "FINE_WORK",
            "P_FIELD",
            "P_ACTIONS",
            "FOOTPRINT",
            "ADJOINT",
            "BOUND",
        ),
    )
    modes.add_argument("--residual-trial", nargs=2, type=Path, metavar=("STEP", "ALL_EQUATIONS"))
    p.add_argument(
        "--geographic-circuit",
        type=Path,
        help="Also bound independent observation rows on the same finite equilibrium.",
    )
    p.add_argument(
        "--current-increment",
        nargs=3,
        type=Path,
        action="append",
        metavar=("SEARCH", "P_FIELD", "P_ACTIONS"),
    )
    a = p.parse_args()
    if a.geographic_circuit and not a.check_equations:
        p.error("--geographic-circuit needs --check-equations.")
    if a.solve:
        solve(a.output, a.solution, a.rates, a.response, a.directions, a.solve)
    elif a.check_equations:
        current_equations(
            a.output,
            a.solution,
            a.rates,
            a.response,
            a.directions,
            a.check_equations,
            a.current_increment,
            a.geographic_circuit,
        )
    elif a.residual_trial:
        residual_trial(a.output, a.solution, a.rates, a.response, a.directions, *a.residual_trial)
    else:
        del a.solve, a.check_equations, a.residual_trial, a.current_increment, a.geographic_circuit
        field_work(**vars(a))
