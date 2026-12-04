"""Measure finite lower-to-lower ribbon voltages as linear functionals.

The geometry, not a re-solved current, fixes these rows. The poloidal
functional applies the radial Green perimeter weights to every physical
source. The toroidal functional solves once for each test ribbon and
uses Poisson reciprocity. Both use the actual curved IGRF legs. No row
enters the magnetic evolution or the selection of current patterns.
"""

import argparse
from pathlib import Path

import numpy as np
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from scripts.tools.observe_coupled_fields import read_arrays


def poloidal(output, trials, solution, grid, *, interval):
    """Integrate the Green flux row on all original FACs and sheets."""
    from green_switch_iteration import green_perimeter_weights
    from kompe import SHBasis
    from periodic_radial_reconstruction import matched_poloidal_sources

    pr = {}
    f, fm = read_arrays(trials, pr, keys=["endpoints"])
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    g, gm = read_arrays(
        grid, pr, keys=["radial_edges", "source_radii", "offsets", "degree", "order"]
    )
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert fm["solution_sha256"] == gm["solution_sha256"] == sm["sha256"]
    assert pm["sha256"] == sm["baseline_sha256"] and sm["geometry_sha256"] == gh
    L = int(max(g["degree"]))
    h = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(h.n, g["degree"])
    np.testing.assert_array_equal(h.m, g["order"])
    tests = matched_poloidal_sources(solution.parent, geo, native, tubes, s, sm, pm, pr)
    edges, rr, off = g["radial_edges"], g["source_radii"], g["offsets"]
    lo, hi = interval
    if not 0 <= lo < hi < len(edges):
        raise ValueError("Choose a nonempty range of radial source intervals.")
    n = sm["old_count"] + len(s["profile"])
    rows = np.zeros((hi - lo, len(f["endpoints"]), n))
    for i, weight in green_perimeter_weights(
        geo, h, f["endpoints"], edges, rr, off, range(lo, hi)
    ):
        for r, w in zip(rr[off[i] : off[i + 1]], weight, strict=True):
            rows[i - lo] += tests(h, r, w)
    write_packet(
        output,
        dict(indices=np.arange(lo, hi), original_V=fm["voltage_unit"] * rows),
        dict(
            scope=poloidal.__doc__,
            footprints_sha256=fm["sha256"],
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            grid_sha256=gm["sha256"],
            count=len(edges) - 1,
            component="poloidal",
            degree=L,
            provenance=pr,
        ),
        source=__file__,
    )


def witness_footprints(output, enclosure, footprints):
    """Keep the bounded circuit combinations on their original paths."""
    pr = {}
    w, wm = read_arrays(enclosure, pr, keys=["shell_witness", "sizes"])
    ends, hashes, units, solutions = [], [], [], []
    for path in footprints:
        f, fm = read_arrays(path, pr, keys=["endpoints"])
        assert fm["geometry_sha256"] == wm["geometry_sha256"]
        ends.append(f["endpoints"][1:])  # first circuit is a repeated control
        hashes.append(fm["sha256"])
        units.append(fm["voltage_unit"])
        solutions.append(fm["solution_sha256"])
    ends = np.concatenate(ends)
    weights = w["shell_witness"].T
    assert hashes == wm["footprints_sha256"] and len(ends) == len(weights)
    if len(set(units)) != 1 or len(set(solutions)) != 1:
        raise ValueError("All circuit banks must use the same geometry and voltage unit.")
    write_packet(
        output,
        dict(endpoints=ends, circuit_weights=weights, sizes=w["sizes"]),
        dict(
            scope=witness_footprints.__doc__,
            enclosure_sha256=wm["sha256"],
            radial_sha256=wm["radial_sha256"],
            mixtures_sha256=wm["mixtures_sha256"],
            geometry_sha256=wm["geometry_sha256"],
            step_sha256=wm["step_sha256"],
            solution_sha256=solutions[0],
            voltage_unit=units[0],
            footprints_sha256=hashes,
            perimeter_quadrature=wm["perimeter_quadrature"],
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(
    output,
    trials,
    solution,
    step,
    radial,
    *,
    interval,
    field_panels=None,
    fac_sources=None,
    control_traces=None,
):
    """Pair all requested currents with the same ribbon fields."""
    from apex_height_work import current_work_rows, height_profiles, height_shell_load
    from closed_footprint_work import toroidal_test_load
    from experiments.igrf.closed_tube_currents import spline_meridional_transport
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from regular_cap_enrichment import parent_cap_sources
    from shell_current import shell_current_source
    from surface_form import poisson_inverse

    pr = {}
    f, fm = read_arrays(trials, pr)
    weights = f.get("circuit_weights")
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    b, bm = read_arrays(radial, pr, keys=["radii", "weights"])
    k, km = read_arrays(step, pr, keys=["paths"] if control_traces is not None else [])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert fm["solution_sha256"] == km["solution_sha256"] == sm["sha256"]
    assert pm["sha256"] == sm["baseline_sha256"] and sm["geometry_sha256"] == gh
    if weights is None:
        assert bm["sha256"] == km["radial_sha256"]
    else:
        assert bm["sha256"] == fm["radial_sha256"] and km["sha256"] == fm["mixtures_sha256"]
        if control_traces is not None or field_panels is not None or fac_sources is None:
            raise ValueError(
                "Observe the stored circuit combination with all FACs on its specified mesh."
            )
    rule = list(km["rule"])
    if field_panels is not None:
        rule[0] = field_panels
    parent, low = np.asarray(pm["coarse_edges"]), pm["order"]
    edges, _, _, density = height_profiles(parent)
    full, _ = parent_cap_sources(solution.parent, geo, native, pr)
    cap, cfg = full_trial(solution.parent, low)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    last = int(max(abs(s["signed_order"])))
    nv = pm["longitude_count"]
    dv = 2 * np.pi / nv
    angular = cell_fourier_moments(dv * np.arange(nv), dv, rule[1], 0)[:, :, 0]
    endpoints = f["endpoints"]
    meta = {}
    if control_traces is not None:
        t, tm = read_arrays(control_traces, pr, keys=["paths", "endpoints"])
        assert tm["geometry_sha256"] == fm["geometry_sha256"] == gh
        i = [t["paths"].tolist().index(path) for path in k["paths"]]
        endpoints = np.concatenate((endpoints, t["endpoints"][i]))
        meta.update(control_traces_sha256=tm["sha256"], control_paths=k["paths"].tolist())
    ends = endpoints.reshape(-1, 4)
    moments = np.stack(
        [cell_fourier_moments(np.array([v]), w, rule[1], 0)[0, :, 0] for _, v, _, w in ends]
    )
    lo, hi = interval
    if not 0 <= lo < hi <= len(b["radii"]):
        raise ValueError("Choose a nonempty range of physical shells.")
    n = sm["old_count"] + len(s["profile"])
    ntest = len(ends) // 2 if weights is None else weights.shape[1]
    test_order = rule[-1] if weights is None else fm["perimeter_quadrature"]
    rows = np.zeros((ntest, n))
    data = {}
    if weights is not None:
        from apex_patch_work import parent_and_cell_load

        co, cm = read_arrays(
            Path(pm["difference_work"]["coordinates"]),
            pr,
            keys=["old_indices", "change", "replaced"],
        )
        idx = s["old_indices"]
        np.testing.assert_array_equal(idx, co["old_indices"])
        R = co["change"]
        mixed = np.zeros((idx[-1] + 1, len(co["replaced"])))
        mixed[idx] = R[: len(idx)]
        stable = np.zeros((ntest, len(co["replaced"])))
        meta.update(coordinates_sha256=cm["sha256"], enclosure_sha256=fm["enclosure_sha256"])
    if fac_sources is not None:
        y, ym = read_arrays(fac_sources, pr, keys=["fine_currents", "apex_edges"])
        assert ym["sha256"] == km["sources_sha256"] and ym["solution_sha256"] == sm["sha256"]
        fac, knots = y["fine_currents"], y["apex_edges"]
        order = (fac.shape[1] - 1) // 2
        fine = np.zeros((ntest, fac.shape[-1]))
        meta["sources_sha256"] = ym["sha256"]
    if weights is not None:
        # Keep one measured test field per shell for a magnetic energy
        # lower bound. This does not add a current to the evolution.
        shell_rows = np.zeros((hi - lo, n + len(fine.T)))
        shell_energy = np.zeros(hi - lo)
    for i, (r, dr) in enumerate(zip(b["radii"][lo:hi], b["weights"][lo:hi], strict=True)):
        if r >= max(ends[:, 0] + ends[:, 2]):
            continue
        src = shell_current_source(geo, full, r, rule)
        J = toroidal_test_load(src.form, r, ends, moments, test_order)
        if weights is not None:
            J = J @ weights
        potential = poisson_inverse(src.form, rtol=1e-11)[0](J)
        flat = potential.reshape(-1, ntest)
        if fac_sources is not None:
            load = height_shell_load(
                src.form,
                r,
                knots,
                lambda u: spline_meridional_transport(u, 0, knots, 0)[1],
                order,
                rule[-1],
                fac,
            )
            fine_rows = flat.T @ load.reshape(-1, fac.shape[-1])
            fine += dr * fine_rows
        raw_rows = current_work_rows(
            src,
            potential,
            r,
            rule[-1],
            tubes,
            cap,
            parent,
            edges,
            density,
            angular,
            pm["column_cell"],
            s["old_indices"],
            added_orders=(low + 1, last),
        ).T
        rows += dr * raw_rows
        if weights is not None:
            # Pair a compensated FAC with its combined physical load.
            # Differencing two already integrated raw rows loses digits.
            load = parent_and_cell_load(
                src,
                r,
                rule[-1],
                tubes,
                cap,
                parent,
                low,
                mixed,
                angular,
                pm["column_cell"],
                R[len(idx) :],
            )
            compensated = flat.T @ load.reshape(-1, len(co["replaced"]))
            stable += dr * compensated
            shell_rows[i] = dr * np.r_[raw_rows[-1], fine_rows[-1]]
            shell_rows[i, co["replaced"]] = dr * compensated[-1]
            shell_energy[i] = dr * (J[..., -1].ravel() @ flat[:, -1])
    if weights is not None:
        data.update(
            compensated_V=sm["voltage_unit"] * stable,
            replaced=co["replaced"],
            witness_source_work_by_shell=shell_rows,
            witness_field_energy_by_shell=shell_energy,
        )
    if fac_sources is not None:
        data["fine_V"] = sm["voltage_unit"] * fine
    write_packet(
        output,
        dict(indices=np.arange(lo, hi), original_V=sm["voltage_unit"] * rows, **data),
        dict(
            scope=toroidal.__doc__,
            footprints_sha256=fm["sha256"],
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            radial_sha256=bm["sha256"],
            count=len(b["radii"]),
            component="toroidal",
            rule=rule,
            perimeter_quadrature=test_order,
            **meta,
            provenance=pr,
        ),
        source=__file__,
    )


def witness_current_bound(
    output,
    step,
    mixtures,
    enclosure,
    footprints,
    circuits,
    rings,
    native_toroidal,
    coordinates,
    parts,
    *,
    poloidal=None,
):
    """Bound the unfitted Faraday error on remeasured observers."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work
    from scipy.linalg import solve_triangular
    from switch_panel_currents import enclose_panel_rate, voltage_lower_witness

    pr = {}
    s, sm = read_arrays(
        step, pr, keys=["current_coordinates", "poloidal_work", "toroidal_work", "upper_work"]
    )
    k, km = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    w, wm = read_arrays(
        enclosure,
        pr,
        keys=[
            "sizes",
            "shell_toroidal_work_floor",
            "observed_trial_action",
            "native_toroidal_V",
            "common_toroidal_V",
            "ritz_rate",
        ],
    )
    f, fm = read_arrays(footprints, pr, keys=["circuit_weights"])
    a, am = read_arrays(circuits, pr, keys=["circuit_work", "fixed_drive"])
    g, gm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V", "fixed_drive"])
    t, tm = read_arrays(native_toroidal, pr, keys=["original_V", "fine_V"])
    co, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    assert fm["enclosure_sha256"] == wm["sha256"] and wm["mixtures_sha256"] == km["sha256"]
    assert all(m["step_sha256"] == sm["sha256"] for m in (km, wm, am, gm))
    assert am["footprints_sha256"] == tm["footprints_sha256"] == fm["footprints_sha256"][0]
    assert tm["sha256"] in am["provenance"].values() and all(
        h in gm["provenance"].values() for h in fm["footprints_sha256"][1:]
    )
    for drive in (a["fixed_drive"], g["fixed_drive"]):
        np.testing.assert_array_equal(drive, k["fixed_drive"])
    C, X, W = s["current_coordinates"], k["actual_fields"], f["circuit_weights"]
    new = np.zeros((W.shape[1], len(C)))
    seen = []
    for path in parts:
        p, pm = read_arrays(
            path, pr, keys=["indices", "original_V", "fine_V", "compensated_V", "replaced"]
        )
        assert pm["footprints_sha256"] == fm["sha256"] and pm["enclosure_sha256"] == wm["sha256"]
        assert (
            pm["coordinates_sha256"] == cm["sha256"]
            and pm["sources_sha256"] == km["sources_sha256"]
        )
        assert pm["radial_sha256"] == fm["radial_sha256"] and pm["rule"] == km["rule"]
        assert pm["perimeter_quadrature"] == fm["perimeter_quadrature"]
        np.testing.assert_array_equal(p["replaced"], co["replaced"])
        seen.extend(p["indices"])
        original = p["original_V"]
        original[:, co["replaced"]] = p["compensated_V"]
        new += np.column_stack((original, p["fine_V"]))
    if not seen or sorted(seen) != list(range(pm["count"])):
        raise ValueError("Include every shell exactly once in the reciprocal circuit observation.")
    natural_T = new
    new = _signed_work(natural_T, C)
    nold = t["original_V"].shape[1]
    native = np.vstack(
        (am["voltage_unit"] * a["circuit_work"][1:], g["poloidal_V"] + g["native_toroidal_V"])
    )
    native_T = np.vstack(
        (
            _signed_work(t["original_V"][1:], physical_directions(C[:nold], co))
            + t["fine_V"][1:] @ C[nold:],
            g["native_toroidal_V"],
        )
    )
    error = _signed_work(new, X) - W.T @ w["common_toroidal_V"]
    # This checks voltages only; it never adjusts a magnetic field.
    if np.max(abs(error)) / np.sqrt(len(W)) > 1e-6:
        raise ValueError(
            "Direct and reciprocal circuit work differ by more than 1 microvolt per RMS site."
        )
    P = s["poloidal_work"]
    floor = P + w["shell_toroidal_work_floor"]
    scale = np.sqrt(P.diagonal() + s["toroidal_work"].diagonal())
    upper = s["upper_work"] @ k["fixed_drive"]
    Q, triangle = np.linalg.qr(W, mode="reduced")
    bounds, signed, rows, witnesses, projections = [], [], [], [], []
    observers = [W.T @ native, W.T @ (native - native_T) + new]
    labels = ["original P and T", "original P and independently measured T"]
    extra = {}
    if poloidal is not None:
        physical, traced = poloidal
        p, pm = read_arrays(physical, pr, keys=["witness_poloidal_V"])
        v, vm = read_arrays(traced, pr, keys=["poloidal_V", "footprint_offsets"])
        assert (
            pm["step_sha256"] == vm["step_sha256"] == sm["sha256"]
            and pm["witness_sha256"] == fm["sha256"]
        )
        assert (
            pm["mixtures_sha256"] == vm["mixtures_sha256"]
            and pm["radial_sha256"] == vm["radial_sha256"]
        )
        assert vm["footprints_sha256"] == fm["footprints_sha256"] and vm["full_radial_support"]
        keep = np.delete(np.arange(len(v["poloidal_V"])), v["footprint_offsets"][:-1])
        perr = _signed_work(p["witness_poloidal_V"], X[:, :2]) - W.T @ v["poloidal_V"][keep]
        if np.max(abs(perr)) / np.sqrt(len(W)) > 1e-6:
            raise ValueError(
                "Poloidal direct and reciprocal observations differ by more than 1 microvolt per RMS site."
            )
        extra["poloidal_direct_reciprocal_error_V"] = perr
        observers.append(p["witness_poloidal_V"] + new)
        labels.append("independently measured P and T")
    for observer in observers:
        # Orthonormal circuit combinations: their squared voltages
        # sum to no more than the squared voltage on all sites.
        R = solve_triangular(triangle.T, observer, lower=True)
        rows.append(observer)
        case_bounds, ranges, proof, voltages = [], [], [], []
        for i, (n, keep) in enumerate(zip(w["sizes"], ([0, 2], [0, 1, 2, 3]), strict=True)):
            K = X[:n, keep]
            A = _signed_work(P[:n, :n], K) + w["observed_trial_action"][:n, keep]
            _, _, centre, _, _, sites, load = enclose_panel_rate(
                floor[:n, :n], scale[:n], np.zeros(n), upper[:n], K, A, R[:, :n]
            )
            shape = sites * load
            direction = voltage_lower_witness(centre, shape)
            margin = direction @ centre - np.sqrt(direction @ shape @ direction)
            case_bounds.append(max(0.0, margin) / np.sqrt(len(W)))
            mid = triangle.T @ centre
            radius = np.sqrt(np.diag(triangle.T @ shape @ triangle))
            ranges.append(np.column_stack((mid - radius, mid + radius)))
            proof.append(Q @ direction)
            voltages.append(observer @ w["ritz_rate"][:, i])
        bounds.append(case_bounds)
        signed.append(ranges)
        witnesses.append(proof)
        projections.append(voltages)
    write_packet(
        output,
        dict(
            sizes=w["sizes"],
            rms_lower_bound_V=bounds,
            signed_witness_interval_V=signed,
            original_witness_weights=W,
            natural_witness_toroidal_V=natural_T,
            proving_directions=witnesses,
            witness_observer_V=rows,
            finite_witness_voltage_V=projections,
            direct_reciprocal_error_V=error,
            native_toroidal_replay_V=_signed_work(W.T @ native_T, X)
            - W.T @ w["native_toroidal_V"],
            **extra,
        ),
        dict(
            scope=witness_current_bound.__doc__,
            witnesses_sha256=fm["sha256"],
            toroidal_rule_sha256=fm["radial_sha256"],
            step_sha256=sm["sha256"],
            enclosure_sha256=wm["sha256"],
            observers=labels,
            note="All current amplitudes are allowed. The poloidal WORK remains original in every case.",
            provenance=pr,
        ),
        source=__file__,
    )


def joint_switch_witnesses(
    output, mixtures, poloidal, toroidal, base_toroidal, *, original_work=None
):
    """Predict two held-out circuit sums from the physical currents.

    Keep both base work equations. Each new direction separately has
    negative first variation and positive magnetic energy, so its
    re-solved amplitude must be positive. Its possible voltages lie
    on a ray. This is an observation, never a choice of current.
    """
    from green_switch_iteration import _signed_work, magnetic_span_step
    from scipy.linalg import cho_solve, solve_triangular

    pr = {}
    k, km = read_arrays(mixtures, pr)
    p, pm = read_arrays(poloidal, pr, keys=["natural_witness_poloidal_V", "source_work"])
    t, tm = read_arrays(
        toroidal, pr, keys=["natural_witness_toroidal_V", "original_witness_weights"]
    )
    base, bm = read_arrays(base_toroidal, pr, keys=["source_work"])
    assert pm["mixtures_sha256"] == bm["mixtures_sha256"] == km["base_mixtures_sha256"]
    assert pm["witness_sha256"] == tm["witnesses_sha256"]
    assert pm["radial_sha256"] == km["poloidal_rule_sha256"]
    assert tm["toroidal_rule_sha256"] == km["toroidal_rule_sha256"] == bm["radial_sha256"]
    assert tm["step_sha256"] == km["step_sha256"]
    F = k["natural_field_rates"]
    W = t["original_witness_weights"]
    P = _signed_work(p["natural_witness_poloidal_V"], F)
    T = _signed_work(t["natural_witness_toroidal_V"], F)
    # Orthonormal site combinations give a lower bound on the
    # Euclidean norm of the voltages on the entire circuit bank.
    triangle = np.linalg.qr(W, mode="reduced")[1]
    R = solve_triangular(triangle.T, P + T, lower=True)
    y = k["base_coefficients"]
    H = p["source_work"] + base["source_work"]
    adjust = magnetic_span_step(H, k["work_against_base"].T)
    b = R[:, : len(y)] @ y
    changes = R[:, len(y) :] + R[:, : len(y)] @ adjust
    if not np.all(k["first_variation"] < 0):
        raise ValueError("The positive-amplitude bound requires descent directions.")
    norm2 = np.sum(changes**2, axis=0)
    nz = norm2 != 0
    free = np.zeros_like(norm2)
    free[nz] = -(b @ changes[:, nz]) / norm2[nz]
    extra = {}
    if original_work is not None:
        # Release the original currents on their *own* work. Observe
        # that rate with the corrected flux; do not call it a re-solve
        # on corrected work, and do not introduce the 15 newer FACs.
        step, prior = original_work
        s, sm = read_arrays(step, pr, keys=["drives"])
        f, fm = read_arrays(prior, pr, keys=["factor", "scale", "upper_work"])
        assert sm["sha256"] == km["step_sha256"] and fm["sha256"] in km["provenance"].values()
        D = f["scale"]
        u = f["upper_work"] @ s["drives"]
        x = cho_solve((f["factor"], True), -u / D[:, None]) / D[:, None]
        vp = _signed_work(p["natural_witness_poloidal_V"][:, : len(D)], x)
        vt = _signed_work(t["natural_witness_toroidal_V"][:, : len(D)], x)
        projection = solve_triangular(triangle.T, vp + vt, lower=True)
        extra.update(
            original_current_rate=x,
            original_poloidal_witness_V=vp,
            original_toroidal_witness_V=vt,
            original_projection_V=projection,
            original_fixed_drive_rms_lower_bound_V=np.linalg.norm(projection @ k["fixed_drive"])
            / np.sqrt(len(W)),
        )
    write_packet(
        output,
        dict(
            circuit_weights=W,
            poloidal_witness_V=P,
            toroidal_witness_V=T,
            base_projection_V=b,
            single_direction_changes_V=changes,
            unrestricted_closest_amplitude=free,
            unrestricted_single_rms_bound_V=np.linalg.norm(b[:, None] + changes * free, axis=0)
            / np.sqrt(len(W)),
            passive_single_rms_bound_V=np.linalg.norm(
                b[:, None] + changes * np.maximum(free, 0), axis=0
            )
            / np.sqrt(len(W)),
            **extra,
        ),
        dict(
            scope=joint_switch_witnesses.__doc__,
            mixtures_sha256=km["sha256"],
            step_sha256=km["step_sha256"],
            fields=km["fields"],
            note="Each bound applies to one added response, not to their joint solve.",
            provenance=pr,
        ),
        source=__file__,
    )


def repaired_current_bound(
    output,
    step,
    normalized,
    mixtures,
    equations,
    poloidal,
    poloidal_rows,
    toroidal_rows,
    floors,
    *,
    shells=(),
):
    """Bound the circuit voltage with all retained amplitudes free.

    Use only positive parts of the *new* work. A sampled shell gives
    a bound for every combination of sources by metric ordering. On
    other disjoint blocks project onto all measured magnetic fields.
    Nothing here sets an amplitude or replaces the physical operator.
    """
    from apex_current_split import unresolved_voltage_ball
    from green_switch_iteration import _signed_work, magnetic_span_step
    from refined_field_residual import measured_work_floor
    from scipy.linalg import solve_triangular
    from switch_panel_currents import voltage_lower_witness

    pr = {}
    s, sm = read_arrays(step, pr, keys=["current_coordinates"])
    f, fm = read_arrays(normalized, pr, keys=["native_scale", "native_factor"])
    k, km = read_arrays(mixtures, pr, keys=["natural_field_rates"])
    eq, em = read_arrays(equations, pr, keys=["natural_action", "applied_work"])
    p, pm = read_arrays(poloidal, pr, keys=["observed_natural_action", "volume_work"])
    a, am = read_arrays(poloidal_rows, pr, keys=["natural_witness_poloidal_V"])
    b, bm = read_arrays(
        toroidal_rows, pr, keys=["natural_witness_toroidal_V", "original_witness_weights"]
    )
    assert sm["sha256"] == km["step_sha256"] == fm["step_sha256"] == bm["step_sha256"]
    assert km["sha256"] == pm["mixtures_sha256"] == em["mixtures_sha256"]
    assert fm["base_mixtures_sha256"] == am["mixtures_sha256"] == km["base_mixtures_sha256"]
    assert am["witness_sha256"] == bm["witnesses_sha256"]
    assert pm["radial_sha256"] == am["radial_sha256"] == km["poloidal_rule_sha256"]
    assert bm["toroidal_rule_sha256"] == km["toroidal_rule_sha256"]
    assert pm["sha256"] in em["provenance"].values()
    C, D, L = s["current_coordinates"], f["native_scale"], f["native_factor"]

    def retained_work(natural):
        return solve_triangular(L, _signed_work(C.T, natural) / D[:, None], lower=True)

    P = measured_work_floor(retained_work(p["observed_natural_action"]), p["volume_work"])
    T = np.zeros_like(P)
    seen, projected = set(), set()
    for path in floors:
        a_floor, m = read_arrays(path, pr, keys=["indices", "toroidal_work_floor"])
        assert m["response_sha256"] == fm["sha256"] and m["rule"] == km["rule"]
        assert m["radial_sha256"] == km["toroidal_rule_sha256"]
        indices = a_floor["indices"].tolist()
        if len(set(indices)) != len(indices) or seen.intersection(indices):
            raise ValueError("A physical shell cannot be counted twice in a work bound.")
        seen.update(indices)
        T += a_floor["toroidal_work_floor"]
    for path in shells:
        t, m = read_arrays(
            path, pr, keys=["indices", "old_current_action", "fine_current_action", "volume_work"]
        )
        assert m["response_sha256"] == km["sha256"] and m["rule"] == km["rule"]
        assert m["radial_sha256"] == km["toroidal_rule_sha256"]
        indices = t["indices"].tolist()
        if seen.intersection(indices):
            continue  # Never add the same shell through two different lower bounds.
        if len(set(indices)) != len(indices) or projected.intersection(indices):
            raise ValueError("Use disjoint toroidal field projections.")
        projected.update(indices)
        # Test fields need not lie in the 304-current source space.
        # Projection in magnetic field energy still gives a lower bound.
        A = np.vstack((t["old_current_action"], t["fine_current_action"]))
        T += measured_work_floor(retained_work(A), t["volume_work"])
    W = b["original_witness_weights"]
    triangle = np.linalg.qr(W, mode="reduced")[1]
    obs = solve_triangular(
        triangle.T, a["natural_witness_poloidal_V"] + b["natural_witness_toroidal_V"], lower=True
    )
    V = retained_work(obs.T).T
    action, u = eq["natural_action"], eq["applied_work"]
    refs, centres, shapes, bounds = [], [], [], []
    # Only the base pair and their retained-space correction belong
    # to this space. The two further physical currents do not.
    for count in (2, 3):
        S, A = k["natural_field_rates"][:, :count], action[:, :count]
        y = magnetic_span_step(_signed_work(S.T, A), _signed_work(S.T, u[:, None]))
        r = u[:, None] + _signed_work(A, y)
        ref = _signed_work(obs, S) @ y
        shift, shape, radius = unresolved_voltage_ball(
            P + T, retained_work(A), retained_work(r), V, tested_residual=_signed_work(S.T, r)
        )
        centre, shape = (ref + shift)[:, 0], shape * radius.item()
        q = voltage_lower_witness(centre, shape)
        lower = max(0.0, q @ centre - np.sqrt(q @ shape @ q)) / np.sqrt(len(W))
        refs.append(ref[:, 0])
        centres.append(centre)
        shapes.append(shape)
        bounds.append(lower)
    write_packet(
        output,
        dict(
            metric_shells=sorted(seen),
            projected_shells=sorted(projected),
            poloidal_work_floor=P,
            toroidal_work_floor=T,
            projected_reference_V=refs,
            voltage_centre_V=centres,
            voltage_shape_V2=shapes,
            bank_rms_lower_bound_V=bounds,
        ),
        dict(
            scope=repaired_current_bound.__doc__,
            step_sha256=sm["sha256"],
            tested_current_counts=[2, 3],
            retained_current_count=len(D),
            note="Zero lower bound is inconclusive. The solved target is the full retained space, not every original current.",
            provenance=pr,
        ),
        source=__file__,
    )


def current_voltage(rows, rates):
    """Apply signed current rows, keeping each circuit and drive."""
    from green_switch_iteration import _signed_work

    states, currents, drives = rates.shape
    v = _signed_work(rows.reshape(-1, currents), np.concatenate(rates, axis=1))
    return v.reshape(*rows.shape[:-1], states, drives)


def refined_perimeters(
    output, trials, step, coordinates, shells, rings, *, released=None, directions=None
):
    """Observe the same currents on two field meshes without a fit."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work
    from ribbon_current_work import trial_flux_rows

    pr = {}
    f, fm = read_arrays(trials, pr, keys=["endpoints", "apex_longitude_rad"])
    k, km = read_arrays(step, pr)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert cm["geometry_sha256"] == fm["geometry_sha256"] == km["geometry_sha256"]
    C = k["current_coordinates"]
    X = k["span_coefficients"][[0, -1]]
    old_rates = k["old_physical_currents"][[0, -1]]
    fine_rates = k["fine_coefficients"][[0, -1]]
    paths, step_hash = k["paths"], km["sha256"]
    source_trial = {}
    rate_axis = "rate: parent, new"
    if released is not None and directions is not None:
        raise ValueError("Choose solved rates or unsolved source directions, not both.")
    if released is not None:
        s, sm = read_arrays(
            released, pr, keys=["current_coordinates", "span_coefficients", "drives"]
        )
        assert sm["parent_sha256"] == step_hash
        np.testing.assert_array_equal(s["drives"], k["drives"])
        n = C.shape[1]
        C, X = s["current_coordinates"], s["span_coefficients"]
        np.testing.assert_array_equal(C[:, :n], k["current_coordinates"])
        np.testing.assert_array_equal(X[0, :n], k["span_coefficients"][-1])
        np.testing.assert_array_equal(X[0, n:], 0)
        # Add signed increments to the saved physical FACs and sheets.
        nold = old_rates.shape[1]
        dx = X - X[0]
        old_rates = old_rates[-1] + np.stack([physical_directions(C[:nold] @ v, c) for v in dx])
        fine_rates = fine_rates[-1] + C[nold:] @ dx
        # Only the two rings have raw rows for the added currents.
        paths, step_hash = paths[:0], sm["sha256"]
        rate_axis = "rate: parent, then nested releases"
    elif directions is not None:
        # The observing rows need only the physical sources. The only
        # available rate is the actual parent, with no added current.
        w, wm = read_arrays(directions, pr, keys=["equation_direction", "drives"])
        assert wm["step_sha256"] == km["sha256"]
        np.testing.assert_array_equal(w["drives"], k["drives"])
        W = w["equation_direction"]
        C = np.column_stack((C, np.pad(W, ((0, len(C) - len(W)), (0, 0)))))
        X = np.pad(X[-1:], ((0, 0), (0, W.shape[1]), (0, 0)))
        old_rates, fine_rates, paths = old_rates[-1:], fine_rates[-1:], paths[:0]
        source_trial = dict(directions_sha256=wm["sha256"])
        rate_axis = "rate: solved parent only; added directions are observation columns"
    native, physical, endpoints, longitudes = [], [], [], []
    fixed_drive = None
    for path in rings:
        r, rm = read_arrays(path, pr)
        footprint = next(
            Path(p) for p, sha in rm["provenance"].items() if sha == rm["footprints_sha256"]
        )
        b, bm = read_arrays(footprint, pr, keys=["endpoints"])
        assert bm["sha256"] == rm["footprints_sha256"]
        np.testing.assert_array_equal(r["drives"], k["drives"])
        endpoints.extend(b["endpoints"][1:])
        longitudes.extend(r["apex_longitude_rad"][1:])
        original, fac = ring_field_rows(km, r, rm)
        native.append(trial_flux_rows(C, c, original, fac)[:, 1:])
        if fixed_drive is None:
            fixed_drive = r["fixed_drive"]
        else:
            np.testing.assert_array_equal(r["fixed_drive"], fixed_drive)
        physical.append(
            current_voltage(original[1:], old_rates) + current_voltage(fac[1:], fine_rates)
        )
    np.testing.assert_array_equal(endpoints, f["endpoints"])
    np.testing.assert_array_equal(longitudes, f["apex_longitude_rad"])
    if len(paths):
        native.append(np.stack((k["basis_poloidal_V"], k["basis_toroidal_V"])))
    P, T = np.concatenate(native, axis=1)
    # Each test field is solved once per shell, then paired with all
    # original and separately represented FACs before summing the rates.
    old, fine = None, None
    seen, definitions = [], set()
    for part in sorted(shells.glob("s*.npz")):
        a, am = read_arrays(part, pr, keys=["indices", "original_V", "fine_V"])
        assert (
            am["footprints_sha256"] == fm["sha256"]
            and am["sources_sha256"] == km["sources_sha256"]
        )
        assert (
            am["solution_sha256"] == km["solution_sha256"]
            and am["radial_sha256"] == km["radial_sha256"]
        )
        np.testing.assert_array_equal(am["control_paths"], k["paths"])
        definitions.add((tuple(am["rule"]), am["count"], am["control_traces_sha256"]))
        seen.extend(a["indices"])
        if old is None:
            old, fine = a["original_V"], a["fine_V"]
        else:
            old += a["original_V"]
            fine += a["fine_V"]
    if len(definitions) != 1:
        raise ValueError("All observer blocks must use the same field, controls, and radial rule.")
    rule, count, _ = definitions.pop()
    if sorted(seen) != list(range(count)) or list(rule[1:]) != km["rule"][1:]:
        raise ValueError("Refine the meridional mesh on every physical shell exactly once.")
    assert len(old) == len(fine) == len(longitudes) + len(k["paths"])
    old, fine = old[: len(P)], fine[: len(P)]
    n = old.shape[1]
    refined = _signed_work(old, physical_directions(C[:n], c)) + fine @ C[n:]
    direct = current_voltage(old, old_rates) + current_voltage(fine, fine_rates)
    native_field = np.concatenate(physical)
    # Subtract observations on the actual physical currents; converting
    # through signed trial coordinates can exceed this tiny difference.
    physical_ring = np.stack(
        (native_field.sum(axis=1), native_field[:, 0] + direct[: len(longitudes)])
    )
    write_packet(
        output,
        dict(
            paths=paths,
            apex_longitude_rad=longitudes,
            drives=k["drives"],
            fixed_drive=fixed_drive,
            physical_ring_V=physical_ring,
            poloidal_V=P,
            native_toroidal_V=T,
            refined_toroidal_V=refined,
            native_rate_V=(P + T) @ X,
            refined_observation_at_native_rate_V=(P + refined) @ X,
            toroidal_trial_minus_physical_V=(refined @ X).swapaxes(0, 1) - direct,
        ),
        dict(
            scope=refined_perimeters.__doc__,
            step_sha256=step_hash,
            rule=rule,
            native_rule=km["rule"],
            physical_ring_axes=[
                "observer: native, refined",
                "held-out circuit",
                rate_axis,
                "drive",
            ],
            radial_sha256=km["radial_sha256"],
            shell_count=count,
            site_order="held-out rings followed by the named control paths",
            **source_trial,
            provenance=pr,
        ),
        source=__file__,
    )


def assemble(output, trials, step, survey, fac_fields, sources, parts):
    """Join the rows and replay two independently observed rates."""
    pr = {}
    f, fm = read_arrays(trials, pr, keys=["apex_longitude_rad"])
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", "fine_coefficients"])
    s, sm = read_arrays(survey, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    a, am = read_arrays(fac_fields, pr, keys=["fac_basis_V", "original_V"])
    _, ym = read_arrays(sources, pr, keys=[])
    drive, dm = read_arrays(
        step.parent / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert sm["step_sha256"] == am["step_sha256"] == km["sha256"]
    assert sm["footprints_sha256"] == am["footprints_sha256"] == fm["sha256"]
    assert (
        am["sources_sha256"] == km["sources_sha256"]
        and am["measured_sources_sha256"] == ym["sha256"]
    )
    assert km["solution_sha256"] == ym["solution_sha256"] == fm["solution_sha256"]
    assert km["geometry_sha256"] == dm["geometry_sha256"]
    old = k["old_physical_currents"][[0, -1]]
    added = k["fine_coefficients"][[0, -1]]
    added_rows = a["fac_basis_V"].swapaxes(0, 1)
    rows = np.zeros((*added_rows.shape[:2], old.shape[1]))
    seen = [[], []]
    domains = [set(), set()]
    for part in parts:
        t, tm = read_arrays(part, pr, keys=["indices", "original_V"])
        assert (
            tm["geometry_sha256"] == km["geometry_sha256"]
            and tm["footprints_sha256"] == fm["sha256"]
        )
        assert tm["solution_sha256"] == km["solution_sha256"]
        i = ["poloidal", "toroidal"].index(tm["component"])
        if i == 0:
            assert tm["grid_sha256"] == ym["candidate_sha256"]
            rows[:, i] += t["original_V"].sum(axis=0)
        else:
            assert (
                tm["radial_sha256"] == km["radial_sha256"]
                and tm["rule"] == sm["shell_rule"] == km["rule"]
            )
            rows[:, i] += t["original_V"]
        seen[i].extend(t["indices"])
        domains[i].add(tm["count"])
    for ids, count in zip(seen, domains, strict=True):
        if len(count) != 1 or sorted(ids) != list(range(count.pop())):
            raise ValueError("Cover every source interval and shell exactly once.")
    ref = np.stack((s["poloidal_V"], s["toroidal_V"]), axis=1)
    original = current_voltage(rows, old)
    replay = original + current_voltage(added_rows[:, :, : added.shape[1]], added)
    R = np.linalg.qr(np.linalg.cholesky(drive["physical_drive_gram"]).T @ k["drives"], mode="r")
    write_packet(
        output,
        dict(
            apex_longitude_rad=f["apex_longitude_rad"],
            old_source_V=rows,
            fine_source_V=added_rows,
            drives=k["drives"],
            fixed_drive=s["fixed_drive"],
            physical_drive_factor=R.T,
            reference_original_difference_V=original - a["original_V"],
            reference_total_difference_V=replay - ref,
        ),
        dict(
            scope=assemble.__doc__,
            geometry_sha256=km["geometry_sha256"],
            footprints_sha256=fm["sha256"],
            solution_sha256=km["solution_sha256"],
            sources_sha256=ym["sha256"],
            reference_sources_sha256=km["sources_sha256"],
            reference_fac_count=added.shape[1],
            reference_step_sha256=km["sha256"],
            shell_rule=km["rule"],
            radial_sha256=km["radial_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def ring_field_rows(km, a, am):
    """Match each measured magnetic field to its physical sources."""
    assert (
        km["geometry_sha256"] == am["geometry_sha256"]
        and km["solution_sha256"] == am["solution_sha256"]
    )
    assert km["radial_sha256"] == am["radial_sha256"] and km["rule"] == am["shell_rule"]
    # The balance packet verified the reference FACs are the exact
    # prefix of the measured family. Never infer that from shape alone.
    if km["sources_sha256"] == am["sources_sha256"]:
        fine = a["fine_source_V"]
    elif km["sources_sha256"] == am["reference_sources_sha256"]:
        fine = a["fine_source_V"][:, :, : am["reference_fac_count"]]
    else:
        raise ValueError("The measured ring does not contain this source family.")
    return a["old_source_V"], fine


def observe(output, step, observer):
    """Apply the archived ring to every documented switch trial."""
    from closed_switch_work import unit_drive_operator

    pr = {}
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", "fine_coefficients"])
    a, am = read_arrays(observer, pr)
    np.testing.assert_array_equal(k["drives"], a["drives"])
    old, fine = ring_field_rows(km, a, am)
    original = current_voltage(old, k["old_physical_currents"])
    added = current_voltage(fine, k["fine_coefficients"])
    field = original + added
    total = field.sum(axis=1)
    write_packet(
        output,
        dict(
            apex_longitude_rad=a["apex_longitude_rad"],
            fixed_drive=a["fixed_drive"],
            original_V=original,
            fac_V=added,
            poloidal_V=field[:, 0],
            toroidal_V=field[:, 1],
            fixed_drive_V=total @ a["fixed_drive"],
            normalized_drive_span_max_V=np.linalg.norm(
                unit_drive_operator(total, a["physical_drive_factor"]), axis=-1
            ),
        ),
        dict(
            scope=observe.__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=am["geometry_sha256"],
            footprints_sha256=am["footprints_sha256"],
            observer_sha256=am["sha256"],
            states=km["trial_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def fac_mode_observations(output, modes, feedback, observer, ring, enclosures):
    """Measure the FAC modes on independent circuits and patches."""
    pr = {}
    m, mm = read_arrays(modes, pr, keys=["old_physical_currents", "fine_coefficients"])
    g, gm = read_arrays(feedback, pr, keys=["change_in_modes"])
    a, am = read_arrays(observer, pr)
    v, vm = read_arrays(ring, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    p, pm = read_arrays(enclosures, pr)
    assert mm["step_sha256"] == gm["step_sha256"] and vm["step_sha256"] == gm["sha256"]
    assert vm["observer_sha256"] == am["sha256"]
    assert all(
        mm[key] == pm[key] for key in ("solution_sha256", "sources_sha256", "geometry_sha256")
    )
    original, fine = ring_field_rows(mm, a, am)
    x, y = m["old_physical_currents"], m["fine_coefficients"]
    n = len(g["change_in_modes"])
    np.testing.assert_allclose(y[:, :n], y[:, n:], rtol=1e-12, atol=1e-14)
    # Both fields have identical FAC amplitudes. The free response
    # relative to the held solution uses the *readjusted* fields.
    mode_V = (original @ x + fine @ y).sum(axis=1)
    change = mode_V[:, n:, None] * g["change_in_modes"]
    total = v["poloidal_V"] + v["toroidal_V"]
    volume = p["volume_current"] @ x + p["fine_volume_current"] @ y
    sheet = p["sheet_current"] @ x
    write_packet(
        output,
        dict(
            apex_longitude_rad=a["apex_longitude_rad"],
            fixed_drive=v["fixed_drive"],
            held_V=total[:, 0],
            free_V=total[:, -1],
            mode_V=mode_V,
            mode_change_V=change,
            replay_difference_V=change.sum(axis=1) - (total[:, -1] - total[:, 0]),
            volume_current=volume,
            sheet_current=sheet,
            circulation_defect=(p["circulation"] - p["volume_current"] - p["sheet_current"]) @ x
            + (p["fine_circulation"] - p["fine_volume_current"]) @ y,
        ),
        dict(
            scope=fac_mode_observations.__doc__,
            modes_sha256=mm["sha256"],
            field_order=mm["field_order"],
            paths=pm["paths"],
            rules=pm["rules"],
            provenance=pr,
        ),
        source=__file__,
    )


def unreachable_voltage(work, mutual, retained_V, added_V, parent_V):
    """Voltage no amplitudes can cancel under the retained equations.

    H dc + B dy = 0, so the measured field changes only in the
    columns of D = L_new - L_old H^-1 B. Project out their entire
    span. Even if columns coincide, including all singular vectors
    gives a conservative bound. This does not set any model amplitude.
    """
    from green_switch_iteration import magnetic_span_step

    D = added_V + retained_V @ magnetic_span_step(work, mutual)
    U, singular_values, _ = np.linalg.svd(D, full_matrices=False)
    return D, parent_V - U @ (U.T @ parent_V), singular_values


def response_limit(
    output, step, equations, coordinates, observer, responses, *, source_work=None, other_rings=()
):
    """Bound the ring voltage beyond the specified current responses."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work

    pr = {}
    k, km = read_arrays(step, pr)
    keys = ["current_coordinates", "poloidal_current_action"] if source_work is None else []
    e, em = read_arrays(equations, pr, keys=keys)
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert em["step_sha256"] == km["sha256"] and cm["geometry_sha256"] == km["geometry_sha256"]
    old_rows, fine_rows, longitude, observers = [], [], [], []
    for path in (observer, *other_rings):
        a, am = read_arrays(path, pr)
        np.testing.assert_array_equal(k["drives"], a["drives"])
        if not observers:
            drive = a["fixed_drive"]
        else:
            np.testing.assert_array_equal(drive, a["fixed_drive"])
        old, fine = ring_field_rows(km, a, am)
        # Exclude each ring's represented control.
        old_rows.append(old[1:].sum(axis=1))
        fine_rows.append(fine[1:].sum(axis=1))
        longitude.append(a["apex_longitude_rad"][1:])
        observers.append(am["sha256"])
    old, fine = np.vstack(old_rows), np.vstack(fine_rows)
    nold = old.shape[1]
    patterns = []
    for path in responses:
        w, wm = read_arrays(path, pr, keys=["equation_direction"])
        assert wm["candidate_sha256"] == em["candidate_sha256"]
        assert (
            wm["solution_sha256"] == km["solution_sha256"]
            and cm["sha256"] in wm["provenance"].values()
        )
        patterns.append(w["equation_direction"])
    W = np.column_stack(patterns)
    if source_work is None:
        C = e["current_coordinates"]
        Pcross = _signed_work(W.T, e["poloidal_current_action"][:nold])
    else:
        from shared_fac_coverage import retained_poloidal_work

        field, *parent_sources = source_work
        g, gm = read_arrays(field, pr, keys=["source_dual", "source_radii"])
        if len(responses) != 1 or gm["search_sha256"] != wm["sha256"]:
            raise ValueError("The Green field must contain exactly the specified current block.")
        assert gm["candidate_sha256"] == em["candidate_sha256"]
        C, Pcross = retained_poloidal_work(k, km, W, g, gm["candidate_sha256"], parent_sources, pr)
    B = Pcross + _signed_work(W.T, k["old_toroidal_action"])
    parent = _signed_work(old, k["old_physical_currents"][-1]) + fine @ k["fine_coefficients"][-1]
    retained = _signed_work(old, physical_directions(C[:nold], c)) + fine @ C[nold:]
    added = _signed_work(old, physical_directions(W, c))
    D, missing, singular = unreachable_voltage(
        k["poloidal_work"] + k["toroidal_work"], B.T, retained, added, parent
    )
    write_packet(
        output,
        dict(
            apex_longitude_rad=np.concatenate(longitude),
            ring_offsets=np.cumsum([0, *map(len, longitude)]),
            fixed_drive=drive,
            parent_V=parent,
            voltage_per_response=D,
            unreachable_V=missing,
            response_singular_values=singular,
        ),
        dict(
            scope=response_limit.__doc__,
            step_sha256=km["sha256"],
            observer_sha256=observers[0],
            observers_sha256=observers,
            provenance=pr,
        ),
        source=__file__,
    )


def check_response_limit(output, bound, step, rings):
    """Compare newly observed flux with the pre-solve voltage bound."""
    pr = {}
    b, bm = read_arrays(bound, pr)
    k, km = read_arrays(
        step, pr, keys=["span_coefficients", "response_poloidal_volume_difference"]
    )
    assert (
        km["step_sha256"] == bm["step_sha256"]
        and km["response_sha256"] in bm["provenance"].values()
    )
    measured = []
    for path, sha, count in zip(
        rings, bm["observers_sha256"], np.diff(b["ring_offsets"]), strict=True
    ):
        a, am = read_arrays(path, pr, keys=["fixed_drive", "poloidal_V", "toroidal_V"])
        assert am["step_sha256"] == km["sha256"] and am["observer_sha256"] == sha
        np.testing.assert_array_equal(a["fixed_drive"], b["fixed_drive"])
        v = (a["poloidal_V"] + a["toroidal_V"])[1:, -1]
        assert len(v) == count
        measured.append(v)
    V = np.vstack(measured)
    D = b["voltage_per_response"]
    count = len(k["response_poloidal_volume_difference"])
    assert count == D.shape[1]
    # Use the physical amplitudes. Nothing is fitted to a circuit.
    Y = k["span_coefficients"][-1, -count:]
    expected = b["parent_V"] + D @ Y
    Q = np.linalg.svd(D, full_matrices=False)[0]
    write_packet(
        output,
        dict(
            apex_longitude_rad=b["apex_longitude_rad"],
            ring_offsets=b["ring_offsets"],
            fixed_drive=b["fixed_drive"],
            parent_V=b["parent_V"],
            observed_V=V,
            predicted_from_solved_amplitudes_V=expected,
            observed_minus_predicted_V=V - expected,
            unreachable_V=b["unreachable_V"],
            orthogonal_change_V=V - Q @ (Q.T @ V) - b["unreachable_V"],
        ),
        dict(
            scope=check_response_limit.__doc__,
            step_sha256=km["sha256"],
            bound_sha256=bm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    for fn, names in (
        (poloidal, "output trials solution grid"),
        (toroidal, "output trials solution step radial"),
    ):
        cmd = modes.add_parser(fn.__name__, help=fn.__doc__)
        for name in names.split():
            cmd.add_argument(name, type=Path)
        cmd.add_argument("--interval", type=int, nargs=2, required=True)
        if fn is toroidal:
            cmd.add_argument("--field-panels", type=int)
            cmd.add_argument("--fac-sources", type=Path)
            cmd.add_argument("--control-traces", type=Path)
        cmd.set_defaults(function=fn)
    for fn, names in (
        (witness_footprints, "output enclosure"),
        (joint_switch_witnesses, "output mixtures poloidal toroidal base_toroidal"),
        (
            repaired_current_bound,
            "output step normalized mixtures equations poloidal poloidal_rows toroidal_rows",
        ),
        (
            witness_current_bound,
            "output step mixtures enclosure footprints circuits rings native_toroidal coordinates",
        ),
        (assemble, "output trials step survey fac_fields sources"),
        (observe, "output step observer"),
        (refined_perimeters, "output trials step coordinates shells"),
        (response_limit, "output step equations coordinates observer"),
        (check_response_limit, "output bound step"),
        (fac_mode_observations, "output modes feedback observer ring enclosures"),
    ):
        cmd = modes.add_parser(fn.__name__, help=fn.__doc__)
        for name in names.split():
            cmd.add_argument(name, type=Path)
        if fn is witness_footprints:
            cmd.add_argument("footprints", type=Path, nargs="+")
        if fn is joint_switch_witnesses:
            cmd.add_argument(
                "--original-work",
                nargs=2,
                type=Path,
                metavar=("STEP", "ORIGINAL_FACTOR"),
                help="Also observe all original currents solved on the reference work.",
            )
        if fn is repaired_current_bound:
            cmd.add_argument("floors", type=Path, nargs="+")
            cmd.add_argument("--shells", nargs="+", type=Path, default=())
        if fn is witness_current_bound:
            cmd.add_argument("parts", type=Path, nargs="+")
            cmd.add_argument(
                "--poloidal",
                type=Path,
                nargs=2,
                metavar=("CURRENT_ROWS", "TRACED_FLUX"),
                help="Also test independently measured poloidal and toroidal observations together.",
            )
        if fn is assemble:
            cmd.add_argument("parts", type=Path, nargs="+")
        if fn is refined_perimeters:
            cmd.add_argument("rings", type=Path, nargs="+")
            inputs = cmd.add_mutually_exclusive_group()
            inputs.add_argument(
                "--released", type=Path, help="Measure nested rates on the same rings."
            )
            inputs.add_argument(
                "--directions",
                type=Path,
                help="Prepare observation rows before the added currents are solved.",
            )
        if fn is check_response_limit:
            cmd.add_argument("rings", type=Path, nargs="+")
        if fn is response_limit:
            cmd.add_argument("responses", type=Path, nargs="+")
            cmd.add_argument(
                "--other-rings",
                type=Path,
                nargs="+",
                default=(),
                help="Test the same response amplitudes jointly on additional rings.",
            )
            cmd.add_argument(
                "--source-work",
                type=Path,
                nargs="+",
                metavar="PATH",
                help="New Green field, base equations, grid, then (currents, spectra) pairs.",
            )
        cmd.set_defaults(function=fn)
    args = vars(p.parse_args())
    args.pop("function")(**args)
