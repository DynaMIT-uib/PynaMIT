"""Re-solve a block correction with the physical radial Green field.

The current search directions come from the independent equation
defect, not from fitting a voltage. Minimize magnetic work under the
unchanged upper drive in these directions. A projected residual is
not a convergence test: retain both induced fields for application
to all current equations before accepting the updated rates.
"""

import argparse
from math import fsum
from operator import mul
from pathlib import Path

import numpy as np
from closed_footprint_voltage import poloidal_perimeters
from extend_longitude_potentials import write_packet
from grazing_closed_flux import panel_poloidal_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from radial_green_response import green_response, read_spectrum, source_interpolation, volume_work
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import read_arrays


def _signed_work(matrix, currents):
    """Accumulate the few signed FAC test fields without a BLAS sum.

    Nearly cancelling source columns are harmless to the large total
    work, but their roundoff is visible in a small correction Gram.
    """
    columns = currents.T.tolist()
    result = np.empty((len(matrix), len(columns)))
    for i, row in enumerate(matrix):
        weights = row.tolist()
        result[i] = [fsum(map(mul, weights, col)) for col in columns]
    return result


def _direction_sources(parts, grid, radial_hash, direction_hash, pr, *, coefficients=None):
    """Join physical sources, optionally summing the currents first."""
    offsets = grid["offsets"]
    currents = [None] * (len(offsets) - 1)
    for part in parts:
        p, pm = read_arrays(part, pr)
        assert pm["direction_sha256"] == direction_hash and pm["radial_sha256"] == radial_hash
        for key in ("degree", "order", "drives"):
            np.testing.assert_array_equal(p[key], grid[key])
        for i, df, r in zip(
            p["intervals"],
            np.split(p["direction_df"], len(p["intervals"])),
            np.split(p["radii"], len(p["intervals"])),
            strict=True,
        ):
            if currents[i] is not None:
                raise ValueError("A direction source interval was supplied twice.")
            lo, hi = offsets[i : i + 2]
            np.testing.assert_array_equal(r, grid["source_radii"][lo:hi])
            assert pm["source_order"] == len(df) == hi - lo
            currents[i] = df if coefficients is None else df @ coefficients
    if any(item is None for item in currents):
        raise ValueError("A corrected field requires the entire radial gap.")
    return currents


def _green_work(edges, degree, currents, *, keep_dual=True):
    """Return source and volume work, optionally keeping the dual."""
    orders = np.array([len(x) for x in currents])
    qmax = int(max(orders))
    lift = {q: source_interpolation(q, qmax) for q in np.unique(orders) if q < qmax}
    offsets = np.r_[0, orders.cumsum()]
    dual = np.empty((offsets[-1], *currents[0].shape[1:])) if keep_dual else None
    source, volume = [], []
    for ell in np.unique(degree):
        at = np.flatnonzero(degree == ell)
        J = np.stack(
            [
                x[:, at]
                if len(x) == qmax
                else np.einsum("qa,amd->qmd", lift[len(x)], x[:, at], optimize=True)
                for x in currents
            ]
        )
        W, r, dr, S, Sp, owner = green_response(int(ell), edges, J, max(32, qmax + 12))
        source.append(np.einsum("iqmd,iqme->de", J, W))
        volume.append(volume_work(ell, r, dr, S, Sp, owner).sum(0))
        if dual is None:
            continue
        # Work must return to the physical nodes by the transpose of
        # the same interpolation used to evaluate the source.
        for q, lo, hi, work in zip(orders, offsets[:-1], offsets[1:], W, strict=True):
            dual[lo:hi, at] = (
                work if q == qmax else np.einsum("qa,qmd->amd", lift[q], work, optimize=True)
            )
    return np.array(source), np.array(volume), dual


def green_perimeter_weights(geo, sh, endpoints, edges, radii, offsets, intervals):
    """Yield signed flux weights at the actual radial source nodes."""
    rlegs, legs = poloidal_perimeters(geo, sh, endpoints.reshape(-1, 4), 96, 48)
    for i in intervals:
        lo, hi = offsets[i : i + 2]
        nodes, w = panel_poloidal_weights(sh.n, rlegs, legs, edges, hi - lo, intervals=[i])
        np.testing.assert_allclose(nodes, radii[lo:hi], rtol=0, atol=3e-16)
        yield i, w[:, :, ::2] - w[:, :, 1::2]


def flux_by_degree(degree, weights, current):
    """Pair harmonics by degree, retaining source and drive axes."""
    phase = np.einsum("qmr,qm...->mr...", weights, current)
    flux = np.zeros((int(max(degree)) + 1, *phase.shape[1:]))
    # Real sine and cosine harmonics need not be ordered by n.
    np.add.at(flux, degree, phase)
    return flux


def green_perimeter_work(geo, sh, endpoints, edges, source_radii, currents):
    """Signed curved-ribbon flux from the radial Green sources."""
    ends = endpoints.reshape(-1, 2, 4)
    flux = np.zeros((len(ends), currents[0].shape[-1]))
    offsets = np.r_[0, np.cumsum([len(df) for df in currents])]
    weights = green_perimeter_weights(
        geo, sh, ends, edges, source_radii, offsets, range(len(currents))
    )
    for i, signed in weights:
        flux += np.einsum("qmp,qmd->pd", signed, currents[i])
    return flux


def corrected_source_dual(first, directions, second, coefficients):
    """Combine the Green fields on exactly the requested switch rates.

    The old directions are re-equilibrated before the second step;
    simply adding the two saved fields would miss that change.
    """
    prior = np.concatenate((coefficients, directions["coefficient_step"] @ coefficients))
    increment = second["coefficient_step"] @ coefficients
    np.testing.assert_allclose(
        first["equation_basis"] @ prior + directions["equation_direction"] @ increment,
        second["equation_candidate"] @ coefficients,
        rtol=2e-10,
        atol=2e-7,
    )
    return first["source_dual"] @ prior + second["source_dual"] @ increment


def update(
    folder, output, solution, radial, field, factor, direction, lower, original, corrections
):
    """Solve the reduced correction; keep its full field and sources."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "old_indices", "profile", "signed_order"])
    a, am = read_arrays(radial, pr, keys=["source_radii", "radial_edges", "degrees", "paths"])
    f, fm = read_arrays(
        field, pr, keys=["degree", "order", "drives", "equation_rates", "native_work"]
    )
    h0, hm = read_arrays(
        factor, pr, keys=["toroidal_work", "upper_work", "toroidal_perimeter", "paths"]
    )
    v, vm = read_arrays(direction, pr, keys=["equation_direction", "physical_direction", "drives"])
    lo, lm = read_arrays(lower, pr)
    assert all(meta["solution_sha256"] == sm["sha256"] for meta in (am, fm, hm, vm, lm))
    assert fm["radial_sha256"] == lm["radial_sha256"] == am["sha256"]
    assert vm["factor_sha256"] == hm["sha256"]
    np.testing.assert_array_equal(f["drives"], v["drives"])
    np.testing.assert_array_equal(f["drives"], lo["drives"])
    np.testing.assert_array_equal(lo["degree"], f["degree"])
    np.testing.assert_array_equal(lo["order"], f["order"])
    np.testing.assert_array_equal(lo["intervals"], [0])
    edges = a["radial_edges"]
    old = am["source_order"]
    source = read_spectrum(f, fm, a, am, original, pr)
    base = list(np.split(source, len(edges) - 1))
    base[0] = lo["df"]
    qmax = len(base[0])
    if qmax <= old:
        raise ValueError("The lower source interval must be the refined one.")
    lower_r = edges[1] - (np.sqrt(edges[1] - edges[0]) * (1 + roots_legendre(qmax)[0]) / 2) ** 2
    np.testing.assert_array_equal(lower_r, lo["radii"])
    offsets = np.r_[0, np.cumsum([len(x) for x in base])]
    rr = np.r_[lo["radii"], a["source_radii"][old:]]
    grid = dict(f, source_radii=rr, offsets=offsets)
    trial = _direction_sources(corrections, grid, am["sha256"], vm["sha256"], pr)
    currents = [np.concatenate((x, y), axis=-1) for x, y in zip(base, trial, strict=True)]
    poloidal, volume, dual = _green_work(edges, f["degree"], currents)
    nd = f["drives"].shape[1]

    X, V = f["equation_rates"], v["equation_direction"]
    basis = np.column_stack((X, V))
    P = np.sum(poloidal, axis=0)
    H = P + _signed_work(basis.T, _signed_work(h0["toroidal_work"], basis))
    load = P[nd:, :nd] - V.T @ f["native_work"]
    direct = H[nd:, :nd] + V.T @ (h0["upper_work"] @ f["drives"])
    # The archived old solve is not mathematically exact. Enforce the
    # applied boundary work itself; keep the difference as a replay.
    alpha = cho_solve(cho_factor(H[nd:, nd:], lower=True), -direct)

    # Independent curved perimeters: no field or rate fit here.
    # The toroidal term below is the native shell field; it has its
    # own angular convergence test, independent of this radial one.
    geo, _, _, gh = physical_current_sources(folder, pr)
    obs, om = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    assert gh == om["geometry_sha256"] == sm["geometry_sha256"]
    ends = obs["endpoints"][[list(obs["paths"]).index(k) for k in a["paths"]]]
    degree = int(max(a["degrees"]))
    h = SHBasis(degree, degree, legendre_method="scipy")
    np.testing.assert_array_equal(h.n, f["degree"])
    pvolts = sm["voltage_unit"] * green_perimeter_work(geo, h, ends, edges, rr, currents)
    tv = h0["toroidal_perimeter"][[list(h0["paths"]).index(k) for k in a["paths"]]]
    tvolts = sm["voltage_unit"] * tv @ basis
    physical = s["rate"][-1] @ f["drives"] + v["physical_direction"] @ alpha
    write_packet(
        output,
        dict(
            equation_candidate=X + V @ alpha,
            physical_candidate=physical,
            equation_basis=basis,
            coefficient_step=alpha,
            source_dual=dual,
            source_radii=rr,
            radial_edges=edges,
            offsets=offsets,
            degree=f["degree"],
            order=f["order"],
            drives=f["drives"],
            poloidal_by_degree=poloidal,
            volume_by_degree=volume,
            joint_work=H,
            projected_defect=load,
            direct_projected_defect=direct,
            work_reduction=alpha.T @ H[nd:, nd:] @ alpha,
            paths=a["paths"],
            poloidal_V=pvolts,
            toroidal_V=tvolts,
            baseline_V=(pvolts + tvolts)[:, :nd],
            candidate_V=(pvolts + tvolts)[:, :nd] + (pvolts + tvolts)[:, nd:] @ alpha,
        ),
        dict(
            scope=update.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=gh,
            radial_sha256=am["sha256"],
            field_sha256=fm["sha256"],
            factor_sha256=hm["sha256"],
            direction_sha256=vm["sha256"],
            lower_source_sha256=lm["sha256"],
            field_terms=["Green work on original rates", "Green work on search directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def _all_current_work(parts, field, fm, factor, hm, pr):
    """Sum signed equation rows only after covering the complete gap."""
    total, seen = None, []
    for filename in parts:
        p, m = read_arrays(filename, pr)
        assert m["field_sha256"] == fm["sha256"] and m["solution_sha256"] == fm["solution_sha256"]
        assert m["coordinates_sha256"] == hm["coordinates_sha256"]
        np.testing.assert_array_equal(p["replaced"], factor["replaced"])
        np.testing.assert_array_equal(p["drives"], field["drives"])
        seen.extend(p["intervals"])
        if total is None:
            total = p["work"].copy()
        else:
            total += p["work"]
    np.testing.assert_array_equal(sorted(seen), np.arange(len(field["radial_edges"]) - 1))
    return total


def _relative_residual(before, after, applied, factor):
    """Measure both residuals in the original inverse-energy norm."""
    dual = [
        solve_triangular(factor["factor"], r / factor["scale"][:, None], lower=True)
        for r in (before, after, applied)
    ]
    return np.array(
        [np.linalg.norm(t, axis=0) / np.linalg.norm(dual[-1], axis=0) for t in dual[:2]]
    )


def independent_residual(output, candidate, field, factor, pieces):
    """Test both sets of rates on every current equation."""
    pr = {}
    c, cm = read_arrays(
        candidate,
        pr,
        keys=[
            "equation_basis",
            "coefficient_step",
            "joint_work",
            "radial_edges",
            "drives",
            "volume_by_degree",
            "candidate_V",
            "paths",
        ],
    )
    f, fm = read_arrays(field, pr, keys=["native_work", "drives"])
    h, hm = read_arrays(
        factor, pr, keys=["toroidal_work", "upper_work", "factor", "scale", "replaced"]
    )
    assert cm["field_sha256"] == fm["sha256"] and cm["factor_sha256"] == hm["sha256"]
    assert cm["solution_sha256"] == fm["solution_sha256"] == hm["solution_sha256"]
    np.testing.assert_array_equal(c["drives"], f["drives"])
    total = _all_current_work(pieces, c, cm, h, hm, pr)
    applied = h["upper_work"] @ c["drives"]
    tx, tv = np.hsplit(_signed_work(h["toroidal_work"], c["equation_basis"]), 2)
    r0 = (tx + total[0]) + applied
    action = tv + total[1]
    r1 = r0 + action @ c["coefficient_step"]
    work = c["equation_basis"].T @ np.column_stack(total)
    write_packet(
        output,
        dict(
            residual=np.stack((r0, r1)),
            baseline_change_from_old_work=total[0] - f["native_work"],
            current_action_on_directions=action,
            relative_dual_norm=_relative_residual(r0, r1, applied, h),
            work_gram_from_rows=work,
            work_gram_from_field=c["volume_by_degree"].sum(0),
            paths=c["paths"],
            candidate_V=c["candidate_V"],
            drives=c["drives"],
        ),
        dict(
            scope=independent_residual.__doc__,
            geometry_sha256=cm["geometry_sha256"],
            solution_sha256=cm["solution_sha256"],
            candidate_sha256=cm["sha256"],
            factor_sha256=hm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def next_directions(output, candidate, residual, direction, factor, coordinates):
    """Extend the tested current space using the actual boundary force.

    First equilibrate its existing directions with the measured rows.
    Precondition what remains and remove the already solved directions
    in the magnetic-work inner product. No circuit enters either step.
    """
    pr = {}
    c, cm = read_arrays(
        candidate,
        pr,
        keys=["equation_candidate", "physical_candidate", "drives", "coefficient_step"],
    )
    r, rm = read_arrays(residual, pr, keys=["residual", "current_action_on_directions", "drives"])
    v, vm = read_arrays(direction, pr, keys=["equation_direction", "physical_direction", "drives"])
    h, hm = read_arrays(factor, pr, keys=["factor", "scale", "replaced"])
    coord, gm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert cm["sha256"] == rm["candidate_sha256"] and cm["direction_sha256"] == vm["sha256"]
    assert cm["factor_sha256"] == hm["sha256"] == rm["factor_sha256"]
    assert hm["coordinates_sha256"] == gm["sha256"]
    np.testing.assert_array_equal(r["drives"], c["drives"])
    np.testing.assert_array_equal(v["drives"], c["drives"])
    np.testing.assert_array_equal(h["replaced"], coord["replaced"])

    V, AV = v["equation_direction"], r["current_action_on_directions"]
    K = V.T @ AV
    balance = np.linalg.solve(K, -V.T @ r["residual"][1])
    remaining = r["residual"][1] + AV @ balance
    scale = h["scale"][:, None]
    Z = cho_solve((h["factor"], True), -remaining / scale) / scale
    # Use (AV)^T D = 0 directly. This is magnetic conjugacy, not
    # Euclidean orthogonality of poorly scaled source coefficients.
    D = Z - V @ np.linalg.solve(K.T, AV.T @ Z)
    at, R = coord["replaced"], coord["change"]
    physical = D.copy()
    physical[at] = 0
    physical[: len(R)] += R @ D[at]
    write_packet(
        output,
        dict(
            equation_candidate=c["equation_candidate"] + V @ balance,
            physical_candidate=c["physical_candidate"] + v["physical_direction"] @ balance,
            coefficient_step=c["coefficient_step"] + balance,
            rebalance=balance,
            residual=remaining,
            equation_direction=D,
            physical_direction=physical,
            drives=c["drives"],
            old_direction_work=AV.T @ D,
            before_orthogonalization=AV.T @ Z,
            forcing_on_directions=D.T @ remaining,
        ),
        dict(
            scope=next_directions.__doc__,
            solution_sha256=cm["solution_sha256"],
            geometry_sha256=cm["geometry_sha256"],
            candidate_sha256=cm["sha256"],
            residual_sha256=rm["sha256"],
            factor_sha256=hm["sha256"],
            coordinates_sha256=gm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def step(output, direction, field, factor, parts):
    """Re-solve in the newly added magnetic-work directions.

    The old dual field already contains every nonlocal interaction.
    Pair it with the new currents to check the force independently;
    only the new directions need another radial field inversion.
    """
    pr = {}
    d, dm = read_arrays(direction, pr)
    f, fm = read_arrays(
        field,
        pr,
        keys=[
            "source_dual",
            "source_radii",
            "offsets",
            "radial_edges",
            "degree",
            "order",
            "drives",
            "equation_basis",
        ],
    )
    h, hm = read_arrays(factor, pr, keys=["toroidal_work", "upper_work"])
    assert dm["candidate_sha256"] == fm["sha256"] and dm["factor_sha256"] == hm["sha256"]
    assert dm["solution_sha256"] == fm["solution_sha256"] == hm["solution_sha256"]
    np.testing.assert_array_equal(d["drives"], f["drives"])
    J = _direction_sources(parts, f, fm["radial_sha256"], dm["sha256"], pr)
    P, volume, dual = _green_work(f["radial_edges"], f["degree"], J)
    D = d["equation_direction"]
    TD = _signed_work(h["toroidal_work"], D)
    K = P.sum(0) + _signed_work(D.T, TD)
    cross = _signed_work(TD.T, f["equation_basis"])
    for source, lo, hi in zip(J, f["offsets"][:-1], f["offsets"][1:], strict=True):
        cross += np.einsum("qmi,qmj->ij", source, f["source_dual"][lo:hi], optimize=True)
    with_base, with_previous = np.hsplit(cross, 2)
    direct = (
        with_base + with_previous @ d["coefficient_step"] + D.T @ (h["upper_work"] @ d["drives"])
    )
    load = d["forcing_on_directions"]
    beta = cho_solve(cho_factor(K, lower=True), -load)
    write_packet(
        output,
        dict(
            physical_candidate=d["physical_candidate"] + d["physical_direction"] @ beta,
            equation_candidate=d["equation_candidate"] + D @ beta,
            coefficient_step=beta,
            source_dual=dual,
            source_radii=f["source_radii"],
            offsets=f["offsets"],
            radial_edges=f["radial_edges"],
            degree=f["degree"],
            order=f["order"],
            drives=f["drives"],
            poloidal_by_degree=P,
            volume_by_degree=volume,
            joint_work=K,
            previous_mutual_work=cross,
            projected_defect=load,
            direct_projected_defect=direct,
            work_reduction=beta.T @ K @ beta,
        ),
        dict(
            scope=step.__doc__,
            geometry_sha256=dm["geometry_sha256"],
            solution_sha256=dm["solution_sha256"],
            radial_sha256=fm["radial_sha256"],
            factor_sha256=hm["sha256"],
            direction_sha256=dm["sha256"],
            previous_field_sha256=fm["sha256"],
            field_terms=["Green work on the new current directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def check_step(output, candidate, direction, factor, parts):
    """Test the new current fields against every physical equation."""
    pr = {}
    c, cm = read_arrays(
        candidate, pr, keys=["drives", "radial_edges", "coefficient_step", "volume_by_degree"]
    )
    d, dm = read_arrays(direction, pr, keys=["drives", "residual", "equation_direction"])
    h, hm = read_arrays(
        factor, pr, keys=["factor", "scale", "replaced", "toroidal_work", "upper_work"]
    )
    assert cm["direction_sha256"] == dm["sha256"] and cm["factor_sha256"] == hm["sha256"]
    assert cm["solution_sha256"] == dm["solution_sha256"] == hm["solution_sha256"]
    np.testing.assert_array_equal(c["drives"], d["drives"])
    (P,) = _all_current_work(parts, c, cm, h, hm, pr)
    D = d["equation_direction"]
    action = _signed_work(h["toroidal_work"], D) + P
    before = d["residual"]
    after = before + action @ c["coefficient_step"]
    write_packet(
        output,
        dict(
            residual=np.stack((before, after)),
            current_action_on_directions=action,
            relative_dual_norm=_relative_residual(before, after, h["upper_work"] @ c["drives"], h),
            work_gram_from_rows=D.T @ P,
            work_gram_from_field=c["volume_by_degree"].sum(0),
            drives=c["drives"],
        ),
        dict(
            scope=check_step.__doc__,
            geometry_sha256=cm["geometry_sha256"],
            solution_sha256=cm["solution_sha256"],
            candidate_sha256=cm["sha256"],
            direction_sha256=dm["sha256"],
            factor_sha256=hm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def apex_directions(output, solution, rates, factor, residual, poloidal, toroidal):
    """Choose a closed FAC correction from the finer work equations."""
    from apex_height_observation import smooth_switch_test_work
    from apex_height_work import refinement_current_directions

    pr = {}
    folder = solution.parent
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "offsets", "drives"])
    f, fm = read_arrays(factor, pr, keys=["toroidal_work", "upper_work", "replaced"])
    r, rm = read_arrays(residual, pr, keys=["residual", "drives"])
    p, pm = read_arrays(poloidal, pr)
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    native, nm = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"]
    )
    _, currents, _, gh = physical_current_sources(folder, pr)
    assert all(k["geometry_sha256"] == gh for k in (sm, xm, rm, fm, pm, nm, parent))
    assert (
        xm["sha256"] == rm["candidate_sha256"] == pm["candidate_sha256"]
        and xm["factor_sha256"] == fm["sha256"]
    )
    assert xm["solution_sha256"] == sm["sha256"] and parent["sha256"] == sm["baseline_sha256"]
    assert pm["component"] == "poloidal Green source intervals"
    np.testing.assert_array_equal(p["indices"], np.arange(len(x["offsets"]) - 1))
    np.testing.assert_array_equal(x["drives"], r["drives"])
    np.testing.assert_array_equal(x["drives"], p["drives"])
    total = {key: np.zeros_like(p[key]) for key in ("coarse_work", "additional_work", "fine_work")}
    shells = []
    for name in sorted(toroidal.glob("*.npz")):
        t, tm = read_arrays(name, pr)
        assert (
            tm["component"] == "toroidal native shells" and tm["candidate_sha256"] == xm["sha256"]
        )
        np.testing.assert_array_equal(p["apex_edges"], t["apex_edges"])
        np.testing.assert_array_equal(x["drives"], t["drives"])
        shells.extend(t["indices"])
        for key in total:
            total[key] += t[key]
    np.testing.assert_array_equal(shells, np.arange(len(native["radii"])))
    n = x["drives"].shape[1]
    loads = np.column_stack(
        (r["residual"][-1], f["toroidal_work"] @ x["equation_candidate"], f["upper_work"])
    )
    replay = smooth_switch_test_work(
        loads,
        s,
        np.asarray(parent["coarse_edges"]),
        parent["order"],
        sm["old_count"],
        currents["regular"].shape[1],
        f["replaced"],
    )
    old = replay.transpose(2, 0, 1).reshape(loads.shape[1], -1)[:, 1:]
    np.testing.assert_array_equal(old[2 * n :], 0)
    original_t = old[n : 2 * n]
    original_p = old[:n] - original_t
    g = p["additional_work"] + total["additional_work"]
    delta, source = refinement_current_directions(
        np.asarray(sm["apex_edges"]), pm["current_order"], g
    )
    write_packet(
        output,
        dict(
            contrast_currents=delta,
            fine_currents=source,
            apex_edges=p["apex_edges"],
            drives=x["drives"],
            refinement_work=g,
            forcing_on_directions=delta.reshape(-1, n).T @ g.T,
            coarse_poloidal_replay=p["coarse_work"] - original_p,
            coarse_toroidal_replay=total["coarse_work"] - original_t,
            coarse_component_norms=np.stack(
                (np.linalg.norm(original_p, axis=1), np.linalg.norm(original_t, axis=1))
            ),
            fine_poloidal_work=p["fine_work"],
            fine_toroidal_work=total["fine_work"],
        ),
        dict(
            scope=apex_directions.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            current_order=pm["current_order"],
            provenance=pr,
        ),
        source=__file__,
    )


def magnetic_span_step(gram, defect):
    """Solve the correction in normalized magnetic coordinates."""
    scale = np.sqrt(gram.diagonal())
    operator = gram / np.outer(scale, scale)
    step = cho_solve(cho_factor(operator, lower=True), -defect / scale[:, None])
    return step / scale[:, None]


def apex_step(
    output,
    solution,
    rates,
    factor,
    residual,
    directions,
    poloidal,
    toroidal,
    baseline,
    first_field,
    second_directions,
):
    """Re-equilibrate three original responses and three finer FACs.

    The three new directions have no applied upper work. The drive
    and lower boundary data are unchanged. Only after solving do we
    evaluate the curved perimeters; these do not set any amplitude.
    """
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    x, xm = read_arrays(
        rates,
        pr,
        keys=[
            "equation_candidate",
            "physical_candidate",
            "source_dual",
            "source_radii",
            "coefficient_step",
            "drives",
        ],
    )
    f, fm = read_arrays(factor, pr, keys=["upper_work"])
    r, rm = read_arrays(residual, pr, keys=["residual", "drives"])
    y, ym = read_arrays(directions, pr)
    p, pm = read_arrays(
        poloidal,
        pr,
        keys=[
            "paths",
            "drives",
            "current_df",
            "source_radii",
            "source_work",
            "volume_work",
            "perimeter_work",
        ],
    )
    old, om = read_arrays(
        first_field, pr, keys=["source_dual", "equation_basis", "source_radii", "drives"]
    )
    previous, dm = read_arrays(
        second_directions, pr, keys=["coefficient_step", "equation_direction", "drives"]
    )
    native, nm = read_arrays(
        solution.parent / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"]
    )
    assert all(
        m["geometry_sha256"] == sm["geometry_sha256"] for m in (xm, fm, rm, ym, pm, om, dm, nm)
    )
    assert xm["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert (
        pm["directions_sha256"] == ym["sha256"]
        and rm["candidate_sha256"] == ym["candidate_sha256"] == xm["sha256"]
    )
    assert xm["factor_sha256"] == rm["factor_sha256"] == fm["sha256"]
    assert xm["previous_field_sha256"] == om["sha256"] and xm["direction_sha256"] == dm["sha256"]
    for packet in (y, r, p, old, previous):
        np.testing.assert_array_equal(packet["drives"], x["drives"])
    np.testing.assert_array_equal(old["source_radii"], x["source_radii"])
    np.testing.assert_array_equal(p["source_radii"], x["source_radii"])
    n = x["drives"].shape[1]
    toroidal_work = np.zeros((n, n))
    toroidal_flux = np.zeros_like(p["perimeter_work"])
    shells = []
    for name in sorted(toroidal.glob("*.npz")):
        t, tm = read_arrays(
            name, pr, keys=["drives", "shells", "paths", "shell_work", "perimeter_work"]
        )
        assert tm["directions_sha256"] == ym["sha256"] and tm["component"] == "toroidal"
        np.testing.assert_array_equal(t["paths"], p["paths"])
        np.testing.assert_array_equal(t["drives"], x["drives"])
        shells.extend(t["shells"])
        toroidal_work += np.sum(t["shell_work"], axis=0)
        toroidal_flux += np.sum(t["perimeter_work"], axis=0)
    np.testing.assert_array_equal(shells, np.arange(len(native["radii"])))
    X = x["equation_candidate"]
    Y = y["fine_currents"].reshape(-1, n)
    m = ym["current_order"]
    residual_old = r["residual"][-1]
    hx = residual_old - f["upper_work"] @ x["drives"]
    # Direct source integral, independent of the synthesized test work.
    old_dual = corrected_source_dual(old, previous, x, np.eye(n))
    cross_p = np.einsum("qmi,qmj->ij", p["current_df"], old_dual, optimize=True)
    cross_t = Y.T @ y["fine_toroidal_work"][:, 2 * m :].T
    tested_p = Y.T @ y["fine_poloidal_work"][:, 2 * m :].T
    cross = cross_p + cross_t
    Hxx = _signed_work(X.T, hx)
    Hyy = p["source_work"].sum(0) + toroidal_work
    H = np.block([[Hxx, cross.T], [cross, Hyy]])
    old_defect = _signed_work(X.T, residual_old)
    defect = np.vstack((old_defect, cross))
    raw = np.vstack((np.eye(n), np.zeros((n, n))))
    retained = raw.copy()
    retained[:n] += magnetic_span_step(Hxx, old_defect)
    joint = raw + magnetic_span_step(H, defect)

    # These signed flux observations enter neither H nor the drive.
    b, bm = read_arrays(baseline, pr)
    assert bm["candidate_sha256"] == xm["sha256"] and bm["solution_sha256"] == sm["sha256"]
    idx = [b["paths"].tolist().index(k) for k in p["paths"]]
    np.testing.assert_array_equal(x["drives"], b["drives"])
    P = np.column_stack((b["native_poloidal_V"][idx], sm["voltage_unit"] * p["perimeter_work"]))
    T = np.column_stack((b["native_toroidal_V"][idx], sm["voltage_unit"] * toroidal_flux))
    trials = np.stack((raw, retained, joint))
    write_packet(
        output,
        dict(
            drives=x["drives"],
            paths=p["paths"],
            span_coefficients=trials,
            old_equation_currents=X @ joint[:n],
            old_physical_currents=x["physical_candidate"] @ joint[:n],
            fine_apex_currents=y["fine_currents"] @ joint[n:],
            apex_edges=y["apex_edges"],
            gram=H,
            restricted_defect=defect + H @ (trials - raw),
            scaled_gram_condition=np.linalg.cond(
                H / np.sqrt(np.outer(H.diagonal(), H.diagonal()))
            ),
            cross_poloidal=cross_p,
            cross_toroidal=cross_t,
            cross_poloidal_replay=cross_p - tested_p,
            projected_work_replay=cross - y["forcing_on_directions"],
            independent_poloidal_volume=p["volume_work"].sum(0),
            poloidal_work=p["source_work"].sum(0),
            toroidal_work=toroidal_work,
            poloidal_V=P @ trials,
            toroidal_V=T @ trials,
        ),
        dict(
            scope=apex_step.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            candidate_sha256=xm["sha256"],
            solution_sha256=sm["sha256"],
            directions_sha256=ym["sha256"],
            trial_order=[
                "original rates",
                "re-equilibrate original three",
                "original three plus three finer FAC directions",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def old_response_directions(output, solution, rates, factor, residual, step, directions, parts):
    """Let every old FAC and sheet respond to the finer current field.

    The archived inverse chooses search directions, not final rates.
    Their actual Green and toroidal energies must be integrated before
    re-solving. No circuit appears in either right-hand side.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "offsets", "drives"])
    f, fm = read_arrays(factor, pr, keys=["factor", "scale", "replaced", "upper_work"])
    r, rm = read_arrays(residual, pr, keys=["residual", "drives"])
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "cross_poloidal",
            "cross_toroidal",
            "poloidal_V",
            "toroidal_V",
            "paths",
            "span_coefficients",
        ],
    )
    _, ym = read_arrays(directions, pr, keys=[])
    folder = solution.parent
    n, nm = read_arrays(folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"])
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    c, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["replaced", "change", "old_indices"]
    )
    _, native, _, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, xm, fm, rm, km, ym, nm, cm, pm))
    assert pm["sha256"] == sm["baseline_sha256"] and fm["coordinates_sha256"] == cm["sha256"]
    assert xm["solution_sha256"] == sm["sha256"] and xm["factor_sha256"] == fm["sha256"]
    assert (
        rm["candidate_sha256"] == ym["candidate_sha256"] == xm["sha256"]
        and rm["factor_sha256"] == fm["sha256"]
    )
    assert km["directions_sha256"] == ym["sha256"] and km["candidate_sha256"] == xm["sha256"]
    np.testing.assert_array_equal(x["drives"], r["drives"])
    np.testing.assert_array_equal(s["old_indices"], c["old_indices"])
    np.testing.assert_array_equal(c["replaced"], f["replaced"])
    X = x["equation_candidate"]
    blocks = []
    for component, count in (("poloidal", len(x["offsets"]) - 1), ("toroidal", len(n["radii"]))):
        total, seen = np.zeros_like(X), []
        for part in sorted(parts.glob(("p" if component == "poloidal" else "s") + "*.npz")):
            a, am = read_arrays(part, pr)
            assert am["component"] == component and am["directions_sha256"] == ym["sha256"]
            np.testing.assert_array_equal(a["replaced"], c["replaced"])
            np.testing.assert_array_equal(a["drives"], x["drives"])
            total += a["work"]
            seen.extend(a["indices"])
        np.testing.assert_array_equal(seen, np.arange(count))
        blocks.append(total)
    B = sum(blocks)
    U = np.column_stack((r["residual"][-1], B))
    # Columns 0:3 act on the previous residual, 3:6 on the new/old
    # mutual work. Map back to signed physical FAC/sheet amplitudes.
    V = -cho_solve((f["factor"], True), U / f["scale"][:, None]) / f["scale"][:, None]
    physical = V.copy()
    at, R = c["replaced"], c["change"]
    physical[at] = 0
    physical[: len(R)] += R @ V[at]
    # Independent flux of the represented first compact pair. Check
    # this after selecting V; it never enters the correction RHS.
    control = s["old_indices"].tolist().index(native["regular"].shape[1])
    j = k["paths"].tolist().index(0)
    rates6 = k["span_coefficients"][-1]
    nd = X.shape[1]
    upper = f["upper_work"] @ x["drives"]
    np.testing.assert_array_equal(upper[control], 0)
    rows = (r["residual"][-1] - upper) @ rates6[:nd] + upper + B @ rates6[nd:]
    write_packet(
        output,
        dict(
            equation_direction=V,
            physical_direction=physical,
            drives=x["drives"],
            mutual_poloidal=blocks[0],
            mutual_toroidal=blocks[1],
            reciprocity_poloidal=_signed_work(blocks[0].T, X) - k["cross_poloidal"],
            reciprocity_toroidal=_signed_work(blocks[1].T, X) - k["cross_toroidal"],
            restricted_all_old_residual=rows,
            represented_current_V=sm["voltage_unit"] * rows[control],
            represented_perimeter_V=(k["poloidal_V"] + k["toroidal_V"])[-1, j],
        ),
        dict(
            scope=old_response_directions.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            directions_sha256=ym["sha256"],
            factor_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(dest="task", required=True)
    solve = tasks.add_parser(
        "update", help="Correct the rates in the measured current directions."
    )
    for name in (
        "folder",
        "output",
        "solution",
        "radial",
        "field",
        "factor",
        "direction",
        "lower",
    ):
        solve.add_argument(name, type=Path)
    solve.add_argument("--original", type=Path, nargs="+", required=True)
    solve.add_argument("--directions", type=Path, nargs="+", required=True)
    check = tasks.add_parser("residual", help="Test all current equations on the updated rates.")
    for name in ("output", "candidate", "field", "factor"):
        check.add_argument(name, type=Path)
    check.add_argument("pieces", type=Path, nargs="+")
    advance = tasks.add_parser(
        "directions", help="Use the residual outside the tested current space."
    )
    for name in ("output", "candidate", "residual", "direction", "factor", "coordinates"):
        advance.add_argument(name, type=Path)
    expand = tasks.add_parser("step", help="Re-solve on the additional physical current fields.")
    for name in ("output", "direction", "field", "factor"):
        expand.add_argument(name, type=Path)
    expand.add_argument("parts", type=Path, nargs="+")
    verify = tasks.add_parser(
        "check-step", help="Measure the full residual after the added fields."
    )
    for name in ("output", "candidate", "direction", "factor"):
        verify.add_argument(name, type=Path)
    verify.add_argument("parts", type=Path, nargs="+")
    apex = tasks.add_parser("apex-directions", help=apex_directions.__doc__)
    for name in ("output", "solution", "rates", "factor", "residual", "poloidal", "toroidal"):
        apex.add_argument(name, type=Path)
    coupled = tasks.add_parser("apex-step", help=apex_step.__doc__)
    for name in (
        "output",
        "solution",
        "rates",
        "factor",
        "residual",
        "directions",
        "poloidal",
        "toroidal",
        "baseline",
        "first_field",
        "second_directions",
    ):
        coupled.add_argument(name, type=Path)
    respond = tasks.add_parser("old-response", help=old_response_directions.__doc__)
    for name in (
        "output",
        "solution",
        "rates",
        "factor",
        "residual",
        "step",
        "directions",
        "parts",
    ):
        respond.add_argument(name, type=Path)
    a = p.parse_args()
    if a.task == "update":
        update(
            a.folder,
            a.output,
            a.solution,
            a.radial,
            a.field,
            a.factor,
            a.direction,
            a.lower,
            a.original,
            a.directions,
        )
    elif a.task == "residual":
        independent_residual(a.output, a.candidate, a.field, a.factor, a.pieces)
    elif a.task == "directions":
        next_directions(a.output, a.candidate, a.residual, a.direction, a.factor, a.coordinates)
    elif a.task == "step":
        step(a.output, a.direction, a.field, a.factor, a.parts)
    elif a.task == "old-response":
        old_response_directions(
            a.output, a.solution, a.rates, a.factor, a.residual, a.step, a.directions, a.parts
        )
    elif a.task == "apex-step":
        apex_step(
            a.output,
            a.solution,
            a.rates,
            a.factor,
            a.residual,
            a.directions,
            a.poloidal,
            a.toroidal,
            a.baseline,
            a.first_field,
            a.second_directions,
        )
    elif a.task == "apex-directions":
        apex_directions(
            a.output, a.solution, a.rates, a.factor, a.residual, a.poloidal, a.toroidal
        )
    else:
        check_step(a.output, a.candidate, a.direction, a.factor, a.parts)
