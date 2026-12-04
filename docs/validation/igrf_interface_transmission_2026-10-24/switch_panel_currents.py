"""Sample a solved switch on one panel for independent Faraday checks.

Use the same solved current before and after releasing a closed sector.
Only the radial integration changes. Save geographic crossing currents
once; closed_ribbon_survey.geographic_toroidal then measures any finite
footprint and magnetic self/mutual work without retracing sources.
Compare that observation with the change in the loaded current
equations, then bound the re-solve using positive magnetic energy.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_current_split import sector_rate_sources
from extend_longitude_potentials import write_packet
from green_apex_fields import closed_apex_spectrum
from green_switch_iteration import _signed_work, magnetic_span_step
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from poloidal_current_spectrum import current_spectrum
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import read_arrays


def measure(solution, step, parent, coordinates, sources, shells, circuits, bounds, order, output):
    """Fix the rates; split the chosen panel at actual FAC knots."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    _, pm = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    x, xm = read_arrays(step, pr, keys=["span_coefficients", "current_coordinates", "drives"])
    k, km = read_arrays(
        parent, pr, keys=["span_coefficients", "old_physical_currents", "fine_coefficients"]
    )
    co, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    g, gm = read_arrays(shells, pr, keys=["radii", "weights"])
    a, am = read_arrays(circuits, pr, keys=["drives", "fixed_drive"])
    geo, native, tubes, gh = physical_current_sources(solution.parent, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, xm, km, cm, gm, ym))
    assert xm["sha256"] == am["step_sha256"] and xm["parent_sha256"] == km["sha256"]
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert km["sources_sha256"] == ym["sha256"] and km["radial_sha256"] == gm["sha256"]
    assert sm["baseline_sha256"] == pm["sha256"] and cm["sha256"] in am["provenance"].values()
    np.testing.assert_array_equal(x["drives"], a["drives"])
    drive = a["fixed_drive"]
    old, fine, _ = sector_rate_sources(x, k, co, drive)
    released = y["fine_currents"] @ fine
    physical = current_spectrum(solution.parent, geo, native, tubes, s, sm, pm, pr, old)
    rr, wr = g["radii"], g["weights"]
    lo, hi = bounds
    native_ix = np.flatnonzero((rr > lo) & (rr < hi))
    np.testing.assert_array_equal(native_ix, np.arange(native_ix[0], native_ix[-1] + 1))
    np.testing.assert_allclose(wr[native_ix].sum(), hi - lo, atol=2e-15, rtol=0)
    radial_hash = gm["sha256"]
    if order:
        knots = y["apex_edges"]
        edges = np.r_[lo, knots[(knots > lo) & (knots < hi)], hi]
        z, w = roots_legendre(order)
        t = (z + 1) / 2
        r = (edges[1:, None] - np.diff(edges)[:, None] * t**2).ravel()
        dr = (np.diff(edges)[:, None] * (t * w)).ravel()
        left, right = native_ix[0], native_ix[-1] + 1
        rr, wr = np.r_[rr[:left], r, rr[right:]], np.r_[wr[:left], dr, wr[right:]]
        ix = np.arange(left, left + len(r))
        rule = output.with_name(output.name + "-radial-rule")
        write_packet(
            rule,
            dict(radii=rr, weights=wr, edges=edges),
            dict(
                scope="Replace one native panel; all other radii are unchanged.",
                native_sha256=gm["sha256"],
                geometry_sha256=gh,
                order=order,
            ),
            source=__file__,
        )
        _, meta = read_arrays(rule.with_suffix(".npz"), pr, keys=[])
        radial_hash = meta["sha256"]
    else:
        ix = native_ix
    basis = SHBasis(208, 208, mean_free=False, legendre_method="scipy")
    current = []
    for i in ix:
        jr = physical(basis, rr[i], component="radial")
        jr += closed_apex_spectrum(
            geo, basis, rr[i], y["apex_edges"], released, 10, 384, components=("radial",)
        )[0]
        # The second source was the change. Save both physical totals.
        jr[:, 1] += jr[:, 0]
        current.append(jr)
        print(f"Observed sector currents: r={rr[i]:.8f}", flush=True)
    jr = np.stack(current)
    positive = basis.n > 0
    write_packet(
        output,
        dict(
            indices=ix,
            radii=rr[ix],
            weights=wr[ix],
            degree=basis.n[positive],
            order=basis.m[positive],
            jr=jr[:, positive, :, None],
            drives=x["drives"] @ drive[:, None],
            net_current=4 * np.pi * rr[ix, None, None] ** 2 * jr[:, ~positive].swapaxes(1, 2),
        ),
        dict(
            scope=__doc__,
            step_sha256=xm["sha256"],
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            radial_sha256=radial_hash,
            native_radial_sha256=gm["sha256"],
            shell_count=len(rr),
            released_fac_quadrature=[10, 384],
            source_refinement=1,
            bounds=list(bounds),
            # shell_count includes the entire gap, not just this panel.
            states=["parent", "new"],
            provenance=pr,
        ),
        source=__file__,
    )


def panel_work(C, mixtures, field, indices, parts, pr):
    """Test one field on all currents and every shell of the panel."""
    seen, rows, G, V = [], 0, 0, 0
    for path in parts:
        z, zm = read_arrays(
            path,
            pr,
            keys=["indices", "work", "volume_work", "old_current_action", "fine_current_action"],
        )
        assert (
            zm["response_sha256"] == mixtures["sha256"]
            and zm["radial_sha256"] == field["radial_sha256"]
        )
        assert (
            zm["geometry_sha256"] == mixtures["geometry_sha256"] and zm["rule"] == mixtures["rule"]
        )
        assert zm["total_shells"] == field["shell_count"]
        seen.extend(z["indices"])
        rows += np.vstack((z["old_current_action"], z["fine_current_action"]))
        G += z["work"]
        V += z["volume_work"]
    np.testing.assert_array_equal(sorted(seen), indices)
    return _signed_work(C.T, rows), G, V


def balance(step, mixtures, circuits, rings, limits, fields, parts, output):
    """Separate panel errors in flux observation and current selection.

    For H(t) = H + t ΔT_panel, the exact initial rate sensitivity is
    x'(0) = -H⁻¹ ΔT_panel x. It is not the re-solved rate at t=1.
    Currents, their mutual work and circuit observations come from
    independently integrated fields, not from fitting circuit voltages.
    """
    pr = {}
    s, sm = read_arrays(
        step, pr, keys=["sizes", "current_coordinates", "poloidal_work", "toroidal_work", "drives"]
    )
    mix, mm = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    a, am = read_arrays(circuits, pr, keys=["circuit_work"])
    r, rm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V", "apex_longitude_rad"])
    v, vm = read_arrays(limits, pr, keys=["observed_V", "fixed_drive"])
    assert all(m["step_sha256"] == sm["sha256"] for m in (mm, am, rm, vm))
    np.testing.assert_array_equal(mix["fixed_drive"], v["fixed_drive"])
    assert sm["geometry_sha256"] == mm["geometry_sha256"]
    H, C = s["poloidal_work"] + s["toroidal_work"], s["current_coordinates"]
    R = np.vstack(
        (am["voltage_unit"] * a["circuit_work"][1:], r["poloidal_V"] + r["native_toroidal_V"])
    )
    sizes = s["sizes"][[0, -1]]
    Y = mix["actual_fields"]  # parent, then new minus parent
    action, source, volume, replay, flux, gram = [], [], [], [], [], []
    cutoffs = np.array([34, 96, 144, 208])
    for file, pieces in zip(fields, parts, strict=True):
        f, fm = read_arrays(
            file, pr, keys=["indices", "radii", "weights", "degree", "jr", "drives"]
        )
        assert fm["step_sha256"] == sm["sha256"] and fm["geometry_sha256"] == mm["geometry_sha256"]
        assert fm["native_radial_sha256"] == mm["radial_sha256"]
        assert fm["states"] == ["parent", "new"]
        if not action:
            bounds = fm["bounds"]
            assert fm["radial_sha256"] == mm["radial_sha256"]
        else:
            np.testing.assert_array_equal(fm["bounds"], bounds)
        np.testing.assert_array_equal(f["drives"], (s["drives"] @ mix["fixed_drive"])[:, None])
        U, G, V = panel_work(C, mm, fm, f["indices"], pieces, pr)
        action.append(U)
        source.append(G)
        volume.append(V)
        replay.append(_signed_work(Y.T, U) - G)
        # A second geometry (geographic harmonics) measures the panel
        # flux and its energy. Difference currents *before* squaring.
        ell = f["degree"]
        if max(cutoffs) > max(ell):
            raise ValueError("The geographic field must contain the reported harmonic cutoffs.")
        j = f["jr"][..., 0].copy()
        j[..., 1] -= j[..., 0]
        omega = 4 * np.pi / ((2 * ell + 1) * ell * (ell + 1))
        gram.append(
            [
                np.einsum(
                    "r,l,rli,rlj->ij",
                    f["weights"] * f["radii"] ** 4,
                    omega * (ell <= L),
                    j,
                    j,
                    optimize=True,
                )
                for L in cutoffs
            ]
        )
        values = []
        for q in (24, 32):
            sites = []
            for name in ("footprints", "other-rings"):
                path = file.with_name(f"{file.stem}-{name}-q{q}.npz")
                t, tm = read_arrays(
                    path,
                    pr,
                    keys=[
                        "indices",
                        "drives",
                        "ring_offsets",
                        "longitude_rad",
                        "toroidal_by_degree_V",
                    ],
                )
                assert tm["step_sha256"] == sm["sha256"] and tm["quadrature"] == q
                assert (
                    tm["radial_sha256"] == fm["radial_sha256"]
                    and fm["sha256"] in tm["provenance"].values()
                )
                np.testing.assert_array_equal(t["indices"], f["indices"])
                np.testing.assert_array_equal(t["drives"], f["drives"])
                # The first circuit of each footprint packet is the
                # shared control, not an independent measurement.
                keep = np.delete(np.arange(len(t["longitude_rad"])), t["ring_offsets"][:-1])
                if name == "footprints":
                    assert tm["footprints_sha256"] == [am["footprints_sha256"]]
                else:
                    np.testing.assert_array_equal(
                        t["longitude_rad"][keep], r["apex_longitude_rad"]
                    )
                sites.append(t["toroidal_by_degree_V"][..., 0].cumsum(0)[cutoffs][:, keep])
            values.append(np.concatenate(sites, axis=1))
        flux.append(values)
    U = np.stack(action)
    flux = np.asarray(flux)
    actual = v["observed_V"][:, [0, -1]] @ mix["fixed_drive"]
    assert R.shape == (flux.shape[-2], len(H)) and R.shape[0] == actual.shape[-1]
    derivative = np.zeros((len(action), len(H), 2))
    for k, n in enumerate(sizes):
        # δT x_new = δT x_parent + δT (x_new-x_parent).
        dU = (U - U[0])[:, :n, : k + 1].sum(axis=-1)
        derivative[:, :n, k] = magnetic_span_step(H[:n, :n], dU.T).T
    write_packet(
        output,
        dict(
            sizes=sizes,
            harmonic_cutoffs=cutoffs,
            footprint_quadratures=[24, 32],
            observed_V=actual,
            geographic_panel_toroidal_V=flux,
            geographic_panel_gram=gram,
            tested_toroidal_action=U,
            joined_source_work=source,
            joined_volume_work=volume,
            tested_minus_source_work=replay,
            rate_derivative=derivative,
            native_voltage_derivative_V=R @ derivative,
        ),
        dict(
            scope=balance.__doc__,
            step_sha256=sm["sha256"],
            geometry_sha256=mm["geometry_sha256"],
            panel_bounds=bounds,
            rules=[f.stem for f in fields],
            geographic_voltage_axes="radial rule, footprint quadrature, SH cutoff, held-out circuit, parent or new rate",
            work_columns="parent rate, new minus parent rate",
            sensitivity_columns="parent rate, new rate",
            provenance=pr,
        ),
        source=__file__,
    )


def voltage_lower_witness(centre, shape):
    """Find a circuit combination witnessing a nonzero voltage.

    For any unit q the signed voltage is at least
    q·centre - sqrt(q·shape·q). The multiplier chooses a good q;
    the inequality does not depend on optimization accuracy.
    """
    from scipy.optimize import minimize_scalar

    w, axes = np.linalg.eigh(shape)
    c = axes.T @ centre
    length = np.linalg.norm(c)
    if not length:
        return np.zeros_like(centre)
    scale = length * np.sqrt(w[-1])
    if not scale:
        return centre / length

    # Dual of the nearest point in centre + sqrt(shape) times the
    # unit ball. The optimal multiplier is no larger than scale.
    def dual(t):
        mu = t * scale
        return mu * (1 - np.sum(c**2 / (w + mu)))

    t = minimize_scalar(dual, bounds=(0, 1), method="bounded").x
    q = axes @ (c / (w + t * scale))
    return q / np.linalg.norm(q)


def enclose_panel_rate(P, scale, trial, residual, K, action, R):
    """Enclose the exact voltage without treating a tangent as a solve.

    K contains physical rate variations, action = H_new K. Galerkin
    stationarity makes the remaining correction orthogonal to these
    measured actions. P is a positive energy lower bound for H_new,
    e.g. its poloidal energy. No circuit enters the trial or K.
    """
    from apex_current_split import unresolved_voltage_ball

    coef = magnetic_span_step(_signed_work(K.T, action), _signed_work(K.T, residual[:, None]))
    trial = trial + (K @ coef)[:, 0]
    residual = residual + (action @ coef)[:, 0]
    shift, sites, load = unresolved_voltage_ball(
        P / np.outer(scale, scale), action / scale[:, None], (residual / scale)[:, None], R / scale
    )
    centre = R @ trial + shift[:, 0]
    radius = np.sqrt(sites.diagonal() * load[0, 0])
    # A joint directional bound can be sharper than combining
    # independent site intervals. Both refer to the same solution.
    lower = np.linalg.norm(np.maximum(abs(centre) - radius, 0))
    length = np.linalg.norm(centre)
    if length:
        along = np.sqrt(max(0.0, centre @ sites @ centre) * load[0, 0]) / length
        lower = max(lower, length - along)
    upper = min(
        np.linalg.norm(abs(centre) + radius),
        length + np.sqrt(np.linalg.eigvalsh(sites)[-1] * load[0, 0]),
    )
    return (
        trial,
        residual,
        centre,
        radius,
        np.array([lower, upper]) / np.sqrt(len(centre)),
        sites,
        load[0, 0],
    )


def enclose(step, comparison, mixtures, correction, circuits, rings, fields, parts, output):
    """Bound a physical one-panel re-solve from fresh current work."""
    pr = {}
    s, sm = read_arrays(
        step, pr, keys=["current_coordinates", "poloidal_work", "toroidal_work", "upper_work"]
    )
    b, bm = read_arrays(
        comparison, pr, keys=["rate_derivative", "tested_toroidal_action", "sizes", "observed_V"]
    )
    y, ym = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    d, dm = read_arrays(correction, pr, keys=["actual_fields", "fixed_drive"])
    a, am = read_arrays(circuits, pr, keys=["circuit_work"])
    r, rm = read_arrays(rings, pr, keys=["poloidal_V", "native_toroidal_V"])
    assert all(m["step_sha256"] == sm["sha256"] for m in (bm, ym, dm, am, rm))
    assert bm["sha256"] in dm["provenance"].values() and dm["fields"] == [
        "parent sensitivity",
        "new sensitivity",
    ]
    np.testing.assert_array_equal(d["fixed_drive"], y["fixed_drive"])
    np.testing.assert_array_equal(d["actual_fields"], b["rate_derivative"][-1])
    P = s["poloidal_work"]
    H = P + s["toroidal_work"]
    G, D = y["actual_fields"], d["actual_fields"]
    upper = s["upper_work"] @ y["fixed_drive"]
    R = np.vstack(
        (am["voltage_unit"] * a["circuit_work"][1:], r["poloidal_V"] + r["native_toroidal_V"])
    )
    measured = []
    for file, chunk, name in zip(fields, parts, (bm["rules"][0], bm["rules"][-1]), strict=True):
        f, fm = read_arrays(file, pr, keys=["indices"])
        assert file.stem == name and fm["sha256"] in bm["provenance"].values()
        measured.append(panel_work(s["current_coordinates"], dm, fm, f["indices"], chunk, pr))
    # ΔT on two physical rates and on their independently measured
    # corrections. No action here assumes a first-order response.
    deltaB = b["tested_toroidal_action"][-1] - b["tested_toroidal_action"][0]
    deltaD = measured[1][0] - measured[0][0]
    # Express both pairs as a parent and a small, independent change.
    corrections = np.column_stack((D[:, 0], D[:, 1] - D[:, 0]))
    correction_work = np.column_stack((deltaD[:, 0], deltaD[:, 1] - deltaD[:, 0]))
    centres, radii, bounds, sites, loads, voltage, replay, residual = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    trials = np.zeros_like(D)
    for k, n in enumerate(b["sizes"]):
        g = G[:n, : k + 1].sum(axis=1)
        delta_g = deltaB[:n, : k + 1].sum(axis=1)
        K = np.column_stack((G[:n, : k + 1], corrections[:n, : k + 1]))
        change = np.column_stack((deltaB[:n, : k + 1], correction_work[:n, : k + 1]))
        action = _signed_work(H[:n, :n], K) + change
        trial = g + D[:n, k]
        force = (
            _signed_work(H[:n, :n], g[:, None])[:, 0]
            + upper[:n]
            + delta_g
            + _signed_work(H[:n, :n], D[:n, [k]])[:, 0]
            + deltaD[:n, k]
        )
        trial, res, mid, span, interval, metric, power = enclose_panel_rate(
            P[:n, :n], np.sqrt(H.diagonal()[:n]), trial, force, K, action, R[:, :n]
        )
        trials[:n, k] = trial
        residual.append(np.pad(res, (0, len(H) - n)))
        centres.append(mid)
        radii.append(span)
        bounds.append(interval)
        sites.append(metric)
        loads.append(power)
        voltage.append(R[:, :n] @ trial)
        replay.append((R[:, :n] @ g) - b["observed_V"][0, k])
    write_packet(
        output,
        dict(
            sizes=b["sizes"],
            trial_rate=trials,
            projected_residual=residual,
            voltage_centre_V=centres,
            voltage_radius_V=radii,
            rms_bounds_V=bounds,
            voltage_site_gram=sites,
            load_radius_squared=loads,
            trial_voltage_V=voltage,
            original_observer_replay_V=replay,
            action_on_trial_change=deltaD,
            joined_work=[t[1] for t in measured],
            volume_work=[t[2] for t in measured],
        ),
        dict(
            scope=enclose.__doc__,
            step_sha256=sm["sha256"],
            comparison_sha256=bm["sha256"],
            assumption="Same poloidal work, and positive toroidal shell work outside and inside the replaced panel.",
            observer="Fixed native 32-site voltage operator on the changed current coefficients.",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("fields", help=measure.__doc__)
    for name in ("solution", "step", "parent", "coordinates", "sources", "shells", "circuits"):
        p.add_argument(name, type=Path)
    p.add_argument("--bounds", nargs=2, type=float, required=True)
    p.add_argument("--order", type=int, default=0, help="Zero keeps the exact native radial rule.")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(action=measure)
    p = sub.add_parser("balance", help=balance.__doc__)
    for name in ("step", "mixtures", "circuits", "rings", "limits", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--fields",
        type=Path,
        nargs="+",
        required=True,
        help="Native panel first, then refinements.",
    )
    p.add_argument(
        "--parts",
        type=Path,
        nargs="+",
        action="append",
        required=True,
        help="One complete panel of native work per field packet, in the same order.",
    )
    p.set_defaults(action=balance)
    p = sub.add_parser("enclose", help=enclose.__doc__)
    for name in ("step", "comparison", "mixtures", "correction", "circuits", "rings", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fields", nargs=2, type=Path, required=True, metavar=("NATIVE", "REFINED"))
    p.add_argument(
        "--parts",
        type=Path,
        nargs="+",
        action="append",
        required=True,
        help="Work on the correction: first native, then refined.",
    )
    p.set_defaults(action=enclose)
    args = vars(parser.parse_args())
    args.pop("action")(**args)
