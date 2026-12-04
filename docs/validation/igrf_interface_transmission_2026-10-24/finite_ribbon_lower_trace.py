"""Bare lower-sheet flux on finite ribbons, with a spectral tail bound.

For real Schmidt harmonics, omega_l = 4 pi/(2l+1). Let a_lm be the
oriented arc integral of n cross grad(Y_lm) and chi the actual lower
scalar. The spherical single-layer kernel gives sum a_lm chi_lm/(2l+1).
This is just the lower own-sphere term, not all magnetic flux.

Beyond degree L, Cauchy-Schwarz bounds the error by one half the product
of the unresolved test-vector and scalar L2 norms, since
sqrt(l(l+1))/(2l+1) < 1/2. Bound the scalar tail by the directly
integrated difference from any degree-192 scalar (up to a constant).
This bound does not assume that the model's degree-192 coefficients
are the exact projection or that the remote flux equals a local one.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from experiments.igrf.surface_scalar import splines
from extend_longitude_potentials import write_packet
from finite_ribbon_balance import represented_lower_scalar
from kompe import SHBasis
from longitude_trajectory_fields import observed_history, step_response_columns
from scipy.special import roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import (
    ClosedRibbonBundle,
    bundle_radii,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    load_tube_geometry,
    meridian,
    read_arrays,
)
from surface_form import fourier_values


def measure(
    folder,
    terms,
    path_weights,
    output,
    degree,
    nv,
    order,
    arc_order,
    *,
    history,
    save_scalar=False,
):
    """Check the native lower scalar on the supplied histories."""
    pr = {}
    f, fm = read_arrays(terms, pr)
    w, wm = read_arrays(path_weights, pr, keys=["bare_lower_arc", "degrees", "orders"])
    gh = fm["geometry_sha256"]
    assert wm["geometry_sha256"] == gh

    def read(stem, keys, day=19):
        a, m = read_arrays(folder / (stem + f"-202611{day}.npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a

    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = cfg.read_bytes()
    pr[str(cfg)] = hashlib.sha256(raw).hexdigest()
    geom = Path(json.loads(raw)["geometry"])
    with geom.open("rb") as stream:
        pr[str(geom)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(geom)] == gh
    geo = load_tube_geometry(geom)
    old, om = read_arrays(
        folder / "coupled-83-native-lower-current-and-magnetic-traces-20261118.npz",
        pr,
        keys=["hodge"],
    )
    ext, em = read_arrays(
        folder / "physical-lower-return-potentials-all-wide-and-meridional-currents-20261119.npz",
        pr,
        keys=["lower_chi"],
    )
    assert om["geometry_sha256"] == em["geometry_sha256"] == gh
    k, m, _, _, d = om["source_rule"]
    assert (k, m) == (em["lower_rule"]["intervals"], em["lower_rule"]["m"])
    rates, finite_histories, control_histories = [], [], []
    columns = np.arange(8) if history else np.array([2])
    half = columns.tolist().index(2)
    global_trial = "added_current_ids" in f
    if global_trial:
        s, t = observed_history(folder, terms, pr)
        assert not fm["steady_only"] and t["times_s"][1] == 0.5
        rows = [dict(tag=fm["tag"], parent=False, trajectory=t["sha256"])]
        adj, am = read_arrays(
            folder
            / "five-finite-ribbons-and-unrestricted-normal-rates-all-24-histories-L640-20261119.npz",
            pr,
            keys=["native_correction"],
        )
        assert am["geometry_sha256"] == gh and am["bundles"] == wm["bundles"]
        _, v, _, duration = step_response_columns(s, t)
        unit = 1e3 * t["units"]["magnetic_scale_T"] * t["units"]["reference_radius_m"] ** 2
        J = (unit * v[s["current_ids"][:103]] * duration)[:, columns]
        adjoint = f["all_paired_finite"][:, columns]
        rates.append(J)
        # Revert the stored adjoint correction before measuring the
        # same native scalar directly. Compare on all five circuits.
        finite_histories.append(adjoint - adj["native_correction"] @ J)
        control_histories.append(adjoint)
    else:
        assert wm["bundles"] == fm["bundles"]
        rows = fm["rows"]
    for row in [] if global_trial else rows:
        tag = row["tag"]
        stem = (
            "equilibrated-longitude-current-step-P192-" + tag
            if row["parent"]
            else "local-8x32-coupled-" + tag + "-fine"
        )
        s, t = observed_history(folder, folder / (stem + "-20261119.npz"), pr)
        assert t["sha256"] == row["trajectory"] and t["times_s"][1] == 0.5
        _, v, _, duration = step_response_columns(s, t)
        unit = 1e3 * t["units"]["magnetic_scale_T"] * t["units"]["reference_radius_m"] ** 2
        rates.append((unit * v[s["current_ids"][:103]] * duration)[:, columns])
        key = row["observer"] + "_" + tag + ("_parent" if row["parent"] else "_enriched")
        current_finite = f[key + "_finite"][:, columns]
        control_delta = f[key + "_control_native_minus_finite"][:, columns]
        finite_histories.append(current_finite)
        control_histories.append(current_finite[: len(control_delta)] + control_delta)
        np.testing.assert_allclose(current_finite[:, half], row["half_second_finite_mV"])
    J = np.column_stack(rates)
    chi = (
        old["hodge"][:, :, 1] @ J[:83]
        + ext["lower_chi"][:, :, :5] @ J[83:88]
        + ext["lower_chi"][:, :, 10:] @ J[88:103]
    )
    shape = splines(k, d)
    assert chi.shape[:2] == (4 * (len(shape.c) - 1) + 1, 2 * m + 1)
    basis = SHBasis(degree, degree, legendre_method="scipy")
    base = SHBasis(192, 192, legendre_method="scipy")
    np.testing.assert_array_equal(base.m, w["orders"])
    ell = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * ell + 1)
    N = ell * (ell + 1)
    if nv <= 2 * degree:
        raise ValueError("Resolve the observed longitudes on the surface.")
    low = represented_lower_scalar(read, w["degrees"], w["orders"]) @ J
    # Select a scalar approximant's constant independently of Faraday.
    # Center the residual online to retain accuracy in the native gauge.
    area = 0.0
    mean = np.zeros(len(J.T))
    mean_res = mean.copy()
    variance = mean.copy()
    moments = np.zeros((len(ell), len(mean) + 1))
    nodes, weights = roots_legendre(order)
    q_edges = np.unique(shape.t)
    long = 2 * np.pi * np.arange(nv) / nv
    for region in ("closed", "cap"):
        edges = (
            np.arcsin(q_edges * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q_edges**2)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q_edges / 2))
        )
        # These are the known endpoints of the traced chart.
        edges[[0, -1]] = [0.0, np.pi / 2]
        a = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * nodes).ravel() / 2
        da = (np.diff(edges)[:, None] * weights).ravel() / 2
        for start in range(0, len(a), 48):
            ang = a[start : start + 48]
            qa = meridian(ang, region)[0]
            av, vv = np.broadcast_arrays(ang[:, None], long[None, :])
            labels = np.column_stack((av.ravel(), vv.ravel(), np.ones(av.size)))
            points, jac = tube_jacobian(geo[region], labels)
            for leg in (0, 1):
                x = points[:, leg]
                cross = np.cross(jac[:, 0, leg], jac[:, 1, leg])
                ds = (
                    np.repeat(da[start : start + len(ang)], nv) * (2 * np.pi / nv) / INNER**2
                ) * np.linalg.norm(cross, axis=1)
                patch = CHARTS.index((region, leg))
                count = len(shape.c)
                block = chi[patch * (count - 1) : patch * (count - 1) + count]
                if patch < len(CHARTS) // 2:
                    block = block[::-1]
                values = fourier_values(
                    (shape(qa) @ block.reshape(count, -1)).reshape(len(qa), 2 * m + 1, -1), nv
                ).reshape(len(x), -1)
                values0 = source_synthesis(x, base, low, method="ducc")
                delta = values - values0
                size = ds.sum()
                avg = ds @ delta / size
                variance += (
                    np.einsum("p,pj,pj->j", ds, delta - avg, delta - avg)
                    + area * size / (area + size) * (mean_res - avg) ** 2
                )
                mean_res += (avg - mean_res) * size / (area + size)
                mean += (ds @ values / size - mean) * size / (area + size)
                area += size
                moments += source_pairings(
                    x,
                    basis,
                    ds[:, None] * np.column_stack((values, np.ones(len(x)))),
                    method="ducc",
                )
        print("Integrated native lower scalar:", region, flush=True)
    projected = (moments[:, :-1] - moments[:, -1, None] * mean) / norm[:, None]
    bundles = [ClosedRibbonBundle(**b) for b in wm["bundles"]]
    angular = np.zeros((len(bundles), 2, len(ell)))
    power = np.zeros(len(bundles))
    for i, b in enumerate(bundles):
        for tab, dl, omega in b.boundary_arcs(geo, arc_order):
            pair, squared = perimeter_harmonics(tab["points"], dl, omega, basis)
            angular[i] += pair[1:]
            power[i] += squared[1]
    # Compare harmonic bandwidth at fixed surface and arc quadrature.
    limits = np.unique([n for n in (192, 256, 320, 384, 448, 512, degree) if n <= degree])
    by_band = []
    for limit in limits:
        use = ell <= limit
        by_band.append((angular[:, 1, use] / (2 * ell[use] + 1)) @ projected[use])
    measured = by_band[-1]
    finite = w["bare_lower_arc"] @ low
    # CF and DF are orthogonal, so the remaining full tangent-vector
    # power bounds the remaining DF power used by this functional.
    missing = power - np.einsum("bch,h,bch->b", angular, 1 / (N * norm), angular)
    if np.any(missing < 0):
        raise ArithmeticError(
            f"Unresolved test power is negative; check angular integration: {missing}"
        )
    # Orthogonality removes the part of the scalar residual that has
    # actually been measured through L. Compute its total variance in
    # real space first to avoid subtracting two large field norms.
    use = ell <= 192
    np.testing.assert_array_equal(ell[use], np.asarray(base.n))
    np.testing.assert_array_equal(np.asarray(basis.m)[use], np.asarray(base.m))
    resolved_delta = projected.copy()
    resolved_delta[use] -= low
    scalar_tail = variance - np.einsum("hi,h,hi->i", resolved_delta, norm, resolved_delta)
    if np.any(scalar_tail < 0):
        raise ArithmeticError("Negative unresolved scalar power; check the surface quadrature.")
    bound = 0.5 * np.sqrt(missing[:, None] * scalar_tail)
    correction = measured - finite
    signed = np.column_stack(finite_histories) + correction
    controls = np.column_stack(control_histories)
    reports = []
    for i, row in enumerate(rows):
        reports.append(
            dict(
                model=row["tag"],
                parent=row["parent"],
                trajectory=row["trajectory"],
                full_half_second_mV=signed[:, i * len(columns) + half].tolist(),
                lower_own_correction_mV=correction[:, i * len(columns) + half].tolist(),
                omitted_harmonic_bound_mV=bound[:, i * len(columns) + half].tolist(),
                original_control_difference_mV=(
                    signed[: len(controls), i * len(columns) + half]
                    - controls[:, i * len(columns) + half]
                ).tolist(),
            )
        )
    write_packet(
        output,
        dict(
            **({"native_minus_represented_scalar": resolved_delta} if save_scalar else {}),
            arc_total_power=power,
            arc_unresolved_power=missing,
            scalar_residual_L2=np.sqrt(variance),
            scalar_unresolved_L2=np.sqrt(scalar_tail),
            harmonic_limits=limits,
            bare_through_degree=np.stack(by_band).reshape(
                len(limits), len(bundles), len(rows), len(columns)
            ),
            bare_finite=finite.reshape(len(bundles), len(rows), len(columns)),
            signed=signed.reshape(len(bundles), len(rows), len(columns)),
            bare_tail_bound=bound.reshape(len(bundles), len(rows), len(columns)),
            control_difference=(signed[: len(controls)] - controls).reshape(
                len(controls), len(rows), len(columns)
            ),
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            bundles=wm["bundles"],
            terms_history=fm["sha256"],
            rows=reports,
            column_indices=columns.tolist(),
            columns="Steady total; induced at 0+, 0.5, 5, 20 s in mV; induced flux balance on three time intervals in mWb.",
            degree=degree,
            longitudes=nv,
            panel_order=order,
            arc_order=arc_order,
            solid_angle=area,
            bound_scope="Spectral tail of the native lower-scalar pairing only. Its input integrals require quadrature controls; it does not bound the whole model.",
            provenance=pr,
        ),
        source=__file__,
    )


def continue_scalar(folder, history, scalar, output, radial_order, arc_order):
    """Continue the observed lower scalar along both legs at fixed U."""
    pr = {}
    s, sm = observed_history(folder, history, pr)
    native, bm = read_arrays(
        scalar, pr, keys=["native_minus_represented_scalar", "scalar_unresolved_L2"]
    )
    gh = sm["geometry_sha256"]
    assert bm["geometry_sha256"] == gh and bm["rows"][0]["trajectory"] == sm["sha256"]
    w, wm = read_arrays(
        folder / "five-closed-circuits-field-weights-r36-q40-20261119.npz",
        pr,
        keys=["degrees", "orders", "normal_flux", "bare_lower_arc"],
    )
    assert wm["geometry_sha256"] == gh and wm["bundles"] == bm["bundles"]
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = cfg.read_bytes()
    pr[str(cfg)] = hashlib.sha256(raw).hexdigest()
    gfile = Path(json.loads(raw)["geometry"])
    with gfile.open("rb") as stream:
        pr[str(gfile)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert pr[str(gfile)] == gh
    geo = load_tube_geometry(gfile)
    L = bm["degree"]
    basis = SHBasis(L, L, legendre_method="scipy")
    ell = np.asarray(basis.n)
    use = ell <= 192
    np.testing.assert_array_equal(ell[use], w["degrees"])
    np.testing.assert_array_equal(np.asarray(basis.m)[use], w["orders"])
    chi = native["native_minus_represented_scalar"]
    one = np.ones((sum(use), 1))
    br = np.stack([potential_modes(ell[use], r, one, 0 * one)[0, :, 0] for r in (INNER, OUTER)])
    expected = np.einsum("bsh,sh,ht->bt", w["normal_flux"], br, chi[use])
    bands = np.unique([k for k in (192, 256, 384, 512, L) if k <= L])
    inverse_vector_norm = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    data, rows = dict(bands=bands, expected_192=expected), []
    for i, settings in enumerate(wm["bundles"]):
        b = ClosedRibbonBundle(**settings)
        own, legs, images = np.zeros((3, len(ell)))
        norms = np.zeros(3)
        for tab, dl, omega in b.boundary_arcs(geo, arc_order):
            Y, power = perimeter_harmonics(tab["points"], dl, omega, basis)
            own += Y[2] / (2 * ell + 1)
            norms[0] += np.sqrt(power[1])
        ratio = ell / (ell + 1)
        lower_image = own * ratio * (INNER / OUTER) ** (2 * ell + 1)
        # -r Br/[l(l+1)] is the tangential vector-potential coefficient.
        # The first term is the decaying solid harmonic. The second
        # enforces zero CHANGE of the specified upper scalar U.
        radii, weights = bundle_radii([b], radial_order)
        for r, dr in zip(radii, weights, strict=True):
            Y = np.zeros(len(ell))
            norm = 0.0
            for x, dl, omega in b.shell_crossings(geo, r, arc_order):
                n = x / np.linalg.norm(x, axis=1)[:, None]
                tangent = dl - np.einsum("pc,pc->p", dl, n)[:, None] * n
                dual = source_pairings(x, basis, tangent[..., None], vector=True, method="ducc")[
                    ..., 0
                ]
                Y += dual[1]
                # Only unresolved angular weights can see the scalar
                # tail. Orthogonality holds on each leg separately.
                tail_power = np.sum(tangent**2 / omega[:, None]) - np.einsum(
                    "ch,h,ch->", dual[:, use], inverse_vector_norm[use], dual[:, use]
                )
                if tail_power < 0:
                    raise ArithmeticError("Negative leg tail power; refine the angular integral.")
                norm += np.sqrt(tail_power)
            a = dr * Y / (2 * ell + 1)
            legs += a * (INNER / r) ** (ell + 1)
            images += a * ratio * (INNER / OUTER) ** (ell + 1) * (r / OUTER) ** ell
            norms[1] += dr * norm * (INNER / r) ** (L + 2)
            norms[2] += dr * norm * (INNER / OUTER) ** (L + 2) * (r / OUTER) ** (L + 1)
        coeff = np.stack((own, lower_image, legs, images))
        by_band = np.stack([coeff[:, ell <= k] @ chi[ell <= k] for k in bands])
        # The existing observer already includes the own-sphere term.
        delta = by_band[-1, 1:].sum(0)
        upper_tail_factor = (INNER / OUTER) ** (2 * (L + 1) + 1)
        bound = (
            0.5 * (norms[0] * upper_tail_factor + sum(norms[1:])) * native["scalar_unresolved_L2"]
        )
        old = s["all_paired_finite"][i]
        recovered = by_band[0].sum(0) - expected[i]
        data.update(
            {
                f"circuit{i}_" + k: v
                for k, v in dict(
                    pieces_by_band=by_band,
                    extra=delta,
                    extra_tail_bound=bound,
                    normal_control_difference=recovered,
                    bare_only_result=old,
                    continued_result=old + delta,
                ).items()
            }
        )
        rows.append(
            dict(
                circuit=i,
                half_second_mV=float(old[2]),
                extra_mV=float(delta[2]),
                continued_mV=float((old + delta)[2]),
                extra_tail_bound_mV=float(bound[2]),
                calibration_192_mV=float(recovered[2]),
            )
        )
        print(rows[-1], flush=True)
    write_packet(
        output,
        data,
        dict(
            scope="Fixed-state flux change from continuing native minus represented lower chi over the complete circuit at fixed upper scalar U. No new solve.",
            components=[
                "bare lower arc (already counted)",
                "lower image arc",
                "curved legs: decaying field",
                "curved legs: upper image",
            ],
            geometry_sha256=gh,
            trajectory_sha256=sm["sha256"],
            degree=L,
            quadrature=[radial_order, arc_order],
            columns=bm["columns"],
            bundles=wm["bundles"],
            rows=rows,
            provenance=pr,
            bound_scope="Cauchy bound above L for the extra terms only; shell and source quadratures are numerical.",
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("project", help="Measure the native lower scalar and its bare arc flux.")
    for k in ("folder", "terms", "weights", "output"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--history", action="store_true", help="Also check all endpoints and intervals."
    )
    p.add_argument(
        "--save-scalar",
        action="store_true",
        help="Keep the measured scalar coefficients for other physical tests.",
    )
    p.add_argument(
        "--rule",
        nargs=4,
        type=int,
        required=True,
        metavar=("DEGREE", "LONGITUDES", "PANEL", "ARC"),
    )
    c = sub.add_parser("continue", help="Continue a measured scalar around the complete circuit.")
    for k in ("folder", "history", "scalar", "output"):
        c.add_argument(k, type=Path)
    c.add_argument("--rule", nargs=2, type=int, required=True, metavar=("RADIAL", "ARC"))
    a = parser.parse_args()
    if a.operation == "project":
        measure(
            a.folder,
            a.terms,
            a.weights,
            a.output,
            *a.rule,
            history=a.history,
            save_scalar=a.save_scalar,
        )
    else:
        continue_scalar(a.folder, a.history, a.scalar, a.output, *a.rule)
