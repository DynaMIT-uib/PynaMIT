"""Separate radial field and radial source errors on a fixed IGRF rate.

Use the same curved perimeters, geographic harmonics and actual volume
currents for the analytic Dirichlet Green field and three nested radial
spline fields. Change only the radial source interpolant between runs.
These are magnetic measurements, not additional fitted equations.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_footprint_voltage import poloidal_perimeters
from closed_footprint_work import poloidal_test_loads
from closed_switch_work import unit_drive_operator
from common_poloidal_field import radial_trial
from extend_longitude_potentials import write_packet
from grazing_closed_flux import poloidal_weights
from grazing_current_observation import grouped_flux
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import legvander
from periodic_current_observation import physical_flux
from periodic_current_work import control_endpoints, periodic_apex_edges
from regular_cap_enrichment import regular_cap_modes
from scipy.fft import dct
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def radial_source_load(b, n):
    """Map j_DF at Chebyshev nodes to the weak load -∫ r b j_DF dr.

    Interpolate t j_DF in t=sqrt(R-r), as in the independent Green
    field. Integrate the interpolant exactly on each spline interval:
    in t, r*b(r) has degree ≤8 and the interpolant has degree n-1.
    """
    tmax = np.sqrt(OUTER - INNER)
    angle = np.pi * (np.arange(n) + 0.5) / n
    nodes = tmax * (1 + np.cos(angle)) / 2
    transform = (2 / n) * np.cos(np.arange(n)[:, None] * angle)
    transform[0] /= 2
    cuts = np.sqrt(OUTER - np.unique(b.t))[::-1]
    z, w = roots_legendre((n + 9) // 2)
    t = ((cuts[1:] + cuts[:-1])[:, None] + np.diff(cuts)[:, None] * z).ravel() / 2
    dt = (np.diff(cuts)[:, None] * w / 2).ravel()
    r = OUTER - t * t
    integrated = b(r).T @ ((-2 * r * dt)[:, None] * chebvander(2 * t / tmax - 1, n - 1))
    return OUTER - nodes**2, (integrated @ transform) * nodes


def panel_radial_source_load(b, edges, order):
    """Project the Green observer's local current onto radial splines.

    In a source interval ending at h, y=x*j_DF is polynomial in
    x=sqrt(h-r). The weak load is -2∫ r b(r) y(x) dx. Split at the
    *field* knots without changing the source interpolation. For a
    cubic spline the integrand degree in x is at most order+7.
    """
    z, w = roots_legendre(order)
    transform = ((2 * np.arange(order) + 1) / 2)[:, None] * legvander(z, order - 1).T * w
    q, qw = roots_legendre((order + 9) // 2)
    knots = np.unique(b.t)
    radii, loads = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        span = np.sqrt(hi - lo)
        nodes = span * (z + 1) / 2
        cuts = np.sqrt(hi - np.r_[lo, knots[(knots > lo) & (knots < hi)], hi])[::-1]
        x = ((cuts[1:] + cuts[:-1])[:, None] + np.diff(cuts)[:, None] * q).ravel() / 2
        dx = (np.diff(cuts)[:, None] * qw / 2).ravel()
        r = hi - x**2
        interpolate = legvander(2 * x / span - 1, order - 1) @ transform
        loads.append((b(r).T @ ((-2 * r * dx)[:, None] * interpolate)) * nodes)
        radii.extend(hi - nodes**2)
    return np.asarray(radii), np.column_stack(loads)


def radial_test_field(ell, K0, K1, load):
    """Solve the radial Dirichlet equation for each test current."""
    field = np.empty_like(load)
    for degree in np.unique(ell):
        at = ell == degree
        factors = cho_factor(K0 + degree * (degree + 1) * K1, lower=True)
        field[:, at] = cho_solve(factors, load[:, at].reshape(len(K0), -1)).reshape(
            load[:, at].shape
        )
    return field


def spline_poloidal_work(ell, radii, edges, offsets, currents, panels):
    """Magnetic Gram by degree; vary only the radial Dirichlet trial.

    Each source panel keeps its own interpolant of sqrt(h-r) j_DF. For
    every harmonic, contract the weak load with the solved field; this
    is also the positive volume energy of that Galerkin field.
    """
    b, r, w = radial_trial(panels, [], 10)
    V, D = b(r), b(r, nu=1)
    K0 = D.T @ (w[:, None] * D)
    K1 = V.T @ ((w / r**2)[:, None] * V)
    loads = []
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        nodes, load = panel_radial_source_load(b, edges[i : i + 2], end - start)
        np.testing.assert_allclose(nodes, radii[start:end], atol=3e-16, rtol=0)
        loads.append(load)
    load = (np.column_stack(loads) @ currents.reshape(len(radii), -1)).reshape(
        len(K0), len(ell), currents.shape[-1]
    )
    field = radial_test_field(ell, K0, K1, load)
    work = []
    for degree in np.unique(ell):
        at = ell == degree
        norm = 4 * np.pi * degree * (degree + 1) / (2 * degree + 1)
        lhs, rhs = (
            load[:, at].reshape(-1, currents.shape[-1]),
            field[:, at].reshape(-1, currents.shape[-1]),
        )
        work.append(norm * (lhs.T @ rhs))
    return np.asarray(work)


def perimeter_test_load(b, ell, radii, moments):
    """Pull the curved-leg Br integral back to the radial spline field.

    With s=r²Br/[l(l+1)] and angular norm omega, the reciprocal
    source load is the Br moment times b(r)/(omega*r²).
    """
    omega = 4 * np.pi / (2 * ell + 1)
    ends = np.stack(
        [b(r).T @ (m / (r[:, None] ** 2 * omega)) for r, m in zip(radii, moments, strict=True)],
        axis=-1,
    )
    return ends[:, :, ::2] - ends[:, :, 1::2]


def measure(folder, output, n, source="chebyshev"):
    """Hold one physical current rate fixed across radial Green maps."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    geo, native, training, gh = physical_current_sources(folder, pr)
    sol, sm = packet("periodic-current-switch", ["rate", "bands", "trials"])
    check, cm = packet(
        "periodic-current-independent-circuits", ["poloidal_V", "probe_maximizing_physical_drives"]
    )
    native_p, pm = packet("periodic-current-P", ["test_cross"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(s["geometry_sha256"] == gh for s in (sm, cm, pm, gm))
    assert sol["bands"][-1] == 72 and sol["trials"][-1].tolist() == [8, 48]
    unit = sm["voltage_unit"]
    rates = sol["rate"][-1, -1]
    probes = control_endpoints(geo, training, folder, pr)
    h = SHBasis(72, 72, legendre_method="scipy")
    ell = np.asarray(h.n)
    omega = 4 * np.pi / (2 * ell + 1)
    weights, methods = [], []
    if source == "chebyshev":
        levels, rings = poloidal_perimeters(geo, h, probes.reshape(-1, 4), 80, 40)
        rr, analytic = poloidal_weights(ell, levels, rings, n)
        weights.append(analytic[:, :, ::2] - analytic[:, :, 1::2])
        methods.append("analytic Green")
    edges = [v for c in training[:5] for v in (c.apex - c.du, c.apex + c.du)]
    edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
    for panels in (14, 28, 56) if source == "chebyshev" else (14,):
        b, r, dr = radial_trial(panels, edges, 6)
        V, D = b(r), b(r, nu=1)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
        loads = []
        if source == "chebyshev":
            nodes, M = radial_source_load(b, n)
            np.testing.assert_allclose(rr, nodes, atol=3e-16, rtol=0)
        else:
            # Direct Gauss integration of the physical source on
            # its support intervals. No global radial interpolant.
            _, rr, dw = radial_trial(panels, edges, n)
            M = (b(rr) * (-rr * dw)[:, None]).T
        if panels == 14:
            loads.append(poloidal_test_loads(geo, h, b, probes, panels, edges, 6))
            methods.append("14 splines, original test integration")
        if source == "chebyshev":
            loads.append(perimeter_test_load(b, ell, levels, rings))
            methods.append(f"{panels} splines, common perimeter")
        for load in loads:
            field = radial_test_field(ell, K0, K1, load)
            weights.append(
                np.einsum("aj,alk,l->jlk", M, field, omega * ell * (ell + 1), optimize=True)
            )
    tests = np.concatenate(weights, axis=-1)
    reg, modes, _ = regular_cap_modes(folder, geo, pr)
    ang, nv, cap_q, turn_q = (48, 176, 64, 14) if source == "native" else (72, 352, 80, 16)
    global_sources = ((native, 128), (reg.coordinates(modes), ang))
    cap, settings = full_trial(folder, cap_q)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(settings["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    local = grouped_flux(cap)
    idx, _, ctrl = trial_modes()
    idx = idx[len(ctrl) :]
    rows = np.zeros((tests.shape[-1], len(rates)))
    for i, (r, P) in enumerate(zip(rr, tests, strict=True)):
        rows += physical_flux(
            geo, h, r, None, P, global_sources, training, local, idx, ang, nv, turn_q
        )
        if i % 16 == 0:
            print("Radial reconstruction", i + 1, "of", len(rr), flush=True)
    rows = rows.reshape(len(methods), len(probes), -1)
    volts = unit * (rows @ rates)
    reference = unit * (native_p["test_cross"][-1] @ rates)
    L = cholesky(g["physical_drive_gram"], lower=True)
    difference = unit_drive_operator(volts - reference, L)
    drive = check["probe_maximizing_physical_drives"][-1, -1]
    signed = np.einsum("kpd,pd->kp", volts - reference, drive)
    old = np.take(check["poloidal_V"][-1, -1, -1, 0], [0, 7, 8, 9], axis=0)
    replay = np.linalg.norm(unit_drive_operator(volts[0] - old, L), axis=-1)
    if source == "chebyshev" and n == 80:
        np.testing.assert_allclose(volts[0, 1:], old[1:], atol=3e-9, rtol=1e-9)
    if source == "native" and n == 6:
        np.testing.assert_allclose(rows[0], native_p["test_cross"][-1], rtol=3e-7, atol=2e-12)
    write_packet(
        output,
        dict(flux=rows, voltage_V=volts, native_V=reference, drives=drive),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            methods=methods,
            source_rule=source,
            source_radial_nodes=len(rr),
            quadrature_order=n,
            angular_source_rule=[128, ang, nv, cap_q, turn_q, 2],
            field_degree=72,
            current_trial=[8, 48],
            perimeter_rule=[80, 40],
            endpoints=probes.tolist(),
            signed_difference_from_native_V=signed.tolist(),
            difference_from_native_operator_max_V=np.linalg.norm(difference, axis=-1).tolist(),
            first_method_minus_stored_degree72_operator_max_V=replay.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def radial_panels(folder, output, n, apex_panels=0):
    """Locate the mapped-current error on disjoint radial intervals.

    Apply the four actual worst drives to the physical currents first.
    Pair their fields with the same reciprocal currents as before.
    Integrate both source constructions over identical intervals.
    """
    from experiments.igrf.current_harmonics import shell_current_operator
    from grazing_current_observation import mapped_flux_rows

    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)

    def packet(stem, keys):
        data, meta = read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)
        assert meta["geometry_sha256"] == gh
        return data, meta

    a, sm = packet("periodic-current-switch", ["rate"])
    obs, _ = packet("periodic-current-independent-circuits", ["probe_maximizing_physical_drives"])
    old, _ = packet("periodic-source-native-q6", ["flux"])
    fine, _ = packet(f"periodic-radial-field-r{n}", ["flux"])
    _, cm = packet("cap-band1-tensor5-original-higher-q80", [])
    currents = (
        a["rate"][-1, -1, : native["count"]] @ obs["probe_maximizing_physical_drives"][-1, -1].T
    )
    pairs = control_endpoints(geo, training, folder, pr)
    edges = [u for c in training[:5] for u in (c.apex - c.du, c.apex + c.du)]
    edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
    h = SHBasis(72, 72, legendre_method="scipy")
    ell = np.asarray(h.n)
    b, r, w = radial_trial(14, edges, 6)
    V, D = b(r), b(r, nu=1)
    load = poloidal_test_loads(geo, h, b, pairs, 14, edges, 6)
    field = radial_test_field(ell, D.T @ (w[:, None] * D), V.T @ ((w / r**2)[:, None] * V), load)
    field *= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[None, :, None]
    bounds = np.unique(np.r_[b.t, edges])
    if apex_panels:
        # Independent positive Gaussian integration: the apex radius
        # coordinate r=I+(R-I)sin²(a) resolves both ends of the gap.
        # The physical source still follows the actual traced IGRF.
        span = OUTER - INNER
        cuts = np.unique(
            np.r_[
                np.arctan2(np.sqrt(bounds - INNER), np.sqrt(OUTER - bounds)),
                np.linspace(0, np.pi / 2, apex_panels + 1),
            ]
        )
        z, wz = roots_legendre(8)
        angle = ((cuts[1:] + cuts[:-1])[:, None] + np.diff(cuts)[:, None] * z) / 2
        rr = INNER + span * np.sin(angle) ** 2
        dr = span * np.diff(cuts)[:, None] * wz * np.sin(angle) * np.cos(angle)
        rows = np.zeros((len(bounds) - 1, len(pairs), native["count"]))
        for j, (ri, dw) in enumerate(zip(rr.ravel(), dr.ravel(), strict=True)):
            v = (-ri * dw) * (b(ri) @ field.reshape(len(b.c.T), -1)).reshape(len(ell), len(pairs))
            i = np.searchsorted(bounds, ri) - 1
            rows[i] += mapped_flux_rows(geo, h, ri, None, v, ((native, 128),), 176)[0]
            if j % 100 == 0:
                print("Positive apex-angle source quadrature", j + 1, "/", rr.size, flush=True)
        fixed = np.stack(
            (
                a["rate"][-1, -1, : native["count"]],
                packet("periodic-switch-source160-toroidal96", ["rate"])[0]["rate"][
                    -1, -1, : native["count"]
                ],
            )
        )
        G, gm = read_arrays(
            folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
            pr,
            keys=["physical_drive_gram"],
        )
        assert gm["geometry_sha256"] == gh
        L = cholesky(G["physical_drive_gram"], lower=True)
        difference = sm["voltage_unit"] * (
            (rows.sum(axis=0) - fine["flux"][1, :, : native["count"]]) @ fixed
        )
        write_packet(
            output,
            dict(
                interval_flux=rows,
                interval_edges=bounds,
                radii=rr,
                weights=dr,
                difference_from_interpolant_V=difference,
            ),
            dict(
                scope="Direct composite apex-angle check of 83 mapped sources, all 81 drives. No radial source interpolation.",
                geometry_sha256=gh,
                apex_panels=apex_panels,
                gauss_per_panel=8,
                source_nodes=rr.size,
                comparison_radial_interpolant=n,
                cases=["original", "joint re-solve"],
                angular_order=128,
                longitudes=176,
                difference_from_interpolant_max_V=np.linalg.norm(
                    unit_drive_operator(difference, L), axis=-1
                ).tolist(),
                provenance=pr,
            ),
            source=__file__,
        )
        return

    def integrand(ri):
        op, _ = shell_current_operator(
            geo, h, ri, native, order=128, longitudes=176, method="ducc"
        )
        return np.einsum("alp,lp->ap", field, op(currents)[2])

    terms = np.zeros((2, len(bounds) - 1, len(pairs)))
    for i, ri in enumerate(r):
        k = np.searchsorted(bounds, ri) - 1
        terms[0, k] -= ri * w[i] * (V[i] @ integrand(ri))
    tmax = np.sqrt(OUTER - INNER)
    t = tmax * (1 + np.cos(np.pi * (np.arange(n) + 0.5) / n)) / 2
    samples = np.stack([ti * integrand(OUTER - ti**2) for ti in t])
    coef = dct(samples, type=2, axis=0) / n
    coef[0] /= 2
    z, wz = roots_legendre((n + 9) // 2)
    for k, (a0, a1) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        lo, hi = np.sqrt(OUTER - a1), np.sqrt(OUTER - a0)
        t = ((hi + lo) + (hi - lo) * z) / 2
        ri = OUTER - t * t
        represented = np.einsum("ij,jap->iap", chebvander(2 * t / tmax - 1, n - 1), coef)
        terms[1, k] = np.einsum("i,ia,iap->p", -(hi - lo) * wz * ri, b(ri), represented)
    terms *= sm["voltage_unit"]
    expected = (
        sm["voltage_unit"]
        * (fine["flux"][1, :, : native["count"]] - old["flux"][0, :, : native["count"]])
        @ currents
    ).diagonal()
    delta = terms[1] - terms[0]
    np.testing.assert_allclose(delta.sum(axis=0), expected, atol=2e-6)
    write_packet(
        output,
        dict(radial_edges=bounds, panel_V=terms, difference_V=delta),
        dict(
            scope=radial_panels.__doc__,
            geometry_sha256=gh,
            radial_order=n,
            original_order=6,
            angular_order=128,
            longitudes=176,
            heights_above_ionosphere_km=(
                (bounds - INNER) * cm["units"]["reference_radius_m"] / 1000
            ).tolist(),
            signed_sum_V=delta.sum(axis=0).tolist(),
            raw_source_replay_difference_V=(delta.sum(axis=0) - expected).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compare_inherited_sources(folder, output, coarse, fine, switch, test_field=None):
    """Measure radial source quadrature in the poloidal field norm."""
    pr = {}
    _, _, training, gh = physical_current_sources(folder, pr)
    keys = ["loads", "degrees", "columns", "field_values"]
    a, am = read_arrays(coarse, pr, keys=keys)
    b, bm = read_arrays(fine, pr, keys=keys)
    s, sm = read_arrays(switch, pr)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(m["geometry_sha256"] == gh for m in (am, bm, sm, gm))
    for name in ("field_rule", "apex_edges", "integration", "angular_order", "longitudes"):
        assert am[name] == bm[name]
    for name in ("degrees", "columns", "field_values"):
        np.testing.assert_array_equal(a[name], b[name])
    _, panels, q = bm["field_rule"]
    edges = [u for c in training[:5] for u in (c.apex - c.du, c.apex + c.du)]
    radial, r, w = radial_trial(panels, edges + bm["apex_edges"][1:-1], q)
    V, D = radial(r), radial(r, nu=1)
    np.testing.assert_array_equal(V, b["field_values"])
    K0, K1 = D.T @ (w[:, None] * D), V.T @ ((w / r**2)[:, None] * V)
    ell, columns = b["degrees"], b["columns"]
    difference = b["loads"] - a["loads"]
    # The energy of a weak load is S.T K_l^-1 S. Difference the two
    # loads BEFORE squaring: two nearly equal energies can hide error.
    gram = np.zeros((2, len(columns), len(columns)))
    for degree in np.unique(ell):
        at = ell == degree
        N = degree * (degree + 1)
        C = cholesky(K0 + N * K1, lower=True)
        new = b["loads"][:, at]
        for H, load in zip(gram, (difference[:, at], new), strict=True):
            field = solve_triangular(C, load.reshape(len(C), -1), lower=True).reshape(
                -1, len(columns)
            )
            H += (4 * np.pi * N / (2 * degree + 1)) * (field.T @ field)
    rate = s["rate"][-1, -1]
    if "old_indices" in s:
        # Newer trials return retained physical source coordinates.
        # Match their IDs; row i need not be inherited source i.
        _, source_row, rate_row = np.intersect1d(columns, s["old_indices"], return_indices=True)
        inherited = np.zeros((len(columns), rate.shape[-1]))
        inherited[source_row] = rate[rate_row]
    else:
        inherited = rate[columns]
    L = cholesky(g["physical_drive_gram"], lower=True)
    R = unit_drive_operator(inherited, L)
    driven = R.T @ gram @ R
    largest = np.linalg.eigvalsh((driven + driven.swapaxes(-1, -2)) / 2)[:, -1]
    diff, ref = gram.diagonal(axis1=1, axis2=2)
    keep = ref > 0
    assert np.all(diff[~keep] == 0)
    circuits = {}
    if test_field is not None:
        obs, om = read_arrays(test_field, pr, keys=["paths", "poloidal_test_field"])
        assert om["geometry_sha256"] == gh
        Y = obs["poloidal_test_field"]
        assert Y.shape[:2] == difference.shape[:2]
        voltage = (
            sm["voltage_unit"]
            * (Y.reshape(-1, len(obs["paths"])).T @ difference.reshape(-1, len(columns)))
            @ inherited
        )
        circuits = dict(
            paths=obs["paths"],
            circuit_change_V=voltage,
            maximum_circuit_change_V=np.linalg.norm(unit_drive_operator(voltage, L), axis=-1),
        )
    write_packet(
        output,
        dict(
            columns=columns,
            difference_and_fine_gram=gram,
            driven_difference_and_fine_gram=driven,
            **circuits,
        ),
        dict(
            scope=compare_inherited_sources.__doc__,
            geometry_sha256=gh,
            radial_orders=[am["radial_order"], bm["radial_order"]],
            field_rule=bm["field_rule"],
            previous_solve_degree=int(s["bands"][-1]),
            switch_sha256=sm["sha256"],
            zero_poloidal_columns=columns[~keep].tolist(),
            maximum_relative_column_field_change=float(np.sqrt(np.max(diff[keep] / ref[keep]))),
            largest_driven_change_over_largest_fine_field=float(np.sqrt(largest[0] / largest[1])),
            provenance=pr,
        ),
        source=__file__,
    )


def inherited_source_loads(
    folder, output, radial, longitudes, rule, workers, *, degree=None, refine_ends=False
):
    """Integrate the 83 mapped global sources before the magnetic solve.

    Only the source integral changes. The poloidal field, both boundary
    conditions, its radial spline space and the other physical currents
    are unchanged. Return source loads, not an energy correction.
    """
    from concurrent.futures import ThreadPoolExecutor

    from common_poloidal_field import global_source_df

    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    _, m = read_arrays(folder / "periodic-current-P-20261125.npz", pr, keys=[])
    assert m["geometry_sha256"] == gh and native["count"] == 83
    original_degree, panels, field_q, _, _ = m["rule"]
    degree = original_degree if degree is None else degree
    h = SHBasis(degree, degree, legendre_method="scipy")
    edges = [v for c in training[:5] for v in (c.apex - c.du, c.apex + c.du)]
    edges.extend(periodic_apex_edges(refine_ends)[1:-1])
    b, original, _ = radial_trial(panels, edges, field_q)
    if rule == "chebyshev":
        r, M = radial_source_load(b, radial)
    else:
        _, r, w = radial_trial(panels, edges, radial)
        M = (-r * w) * b(r).T
    # Independent shells; batch size bounds memory. Accumulate in
    # radial order even when shell evaluations finish out of order.
    loads = np.zeros((b.c.shape[1], len(h.n), native["count"]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(r), workers):
            stop = min(start + workers, len(r))
            block = pool.map(
                lambda ri: global_source_df(geo, h, ri, native, 128, longitudes), r[start:stop]
            )
            for i, moments in enumerate(block, start):
                for j in np.flatnonzero(M[:, i]):
                    loads[j] += M[j, i] * moments
            if start % (8 * workers) == 0:
                print("Global FAC/sheet radial sources", stop, "of", len(r), flush=True)
    write_packet(
        output,
        dict(
            columns=np.arange(native["count"]),
            loads=loads,
            degrees=np.asarray(h.n),
            field_values=b(original),
            radii=r,
        ),
        dict(
            scope=inherited_source_loads.__doc__,
            geometry_sha256=gh,
            field_rule=[degree, panels, field_q],
            apex_edges=periodic_apex_edges(refine_ends).tolist(),
            integration=rule,
            radial_order=radial,
            angular_order=128,
            longitudes=longitudes,
            provenance=pr,
        ),
        source=__file__,
    )


def compare_source_intervals(folder, output, reference, pieces):
    """Compare two Green-source quadratures over the entire gap.

    Add signed voltages at a fixed physical drive before taking its
    norm. An unchanged perimeter and field are essential: this is
    source sampling, not a second solve or a total Faraday defect.
    """
    pr = {}
    ref, rm = read_arrays(
        reference, pr, keys=["paths", "poloidal_V_per_source_interval", "radial_poloidal_V"]
    )
    assert rm["radial_methods"][0] == "Dirichlet Green"
    before = ref["poloidal_V_per_source_interval"][:, 0]
    fine = np.empty_like(before)
    visited = []
    for j, name in enumerate(pieces):
        a, m = read_arrays(
            name,
            pr,
            keys=["paths", "radial_edges", "selected_intervals", "poloidal_V_per_interval"],
        )
        assert m["solution_sha256"] in rm["provenance"].values()
        for key in ("geometry_sha256", "solve_degree", "perimeter_rule"):
            assert m[key] == rm[key]
        np.testing.assert_array_equal(a["paths"], ref["paths"])
        np.testing.assert_array_equal(a["radial_edges"], rm["source_edges"])
        if j == 0:
            order = m["source_order"]
            solution = m["solution_sha256"]
        assert m["source_order"] == order and m["solution_sha256"] == solution
        ix = a["selected_intervals"]
        fine[ix] = a["poloidal_V_per_interval"]
        visited.extend(ix)
    if sorted(visited) != list(range(len(before))):
        raise ValueError("Each physical source interval must be measured exactly once.")
    if order <= rm["support_order"]:
        raise ValueError("Use a finer source quadrature for the comparison.")
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == rm["geometry_sha256"]
    L = cholesky(g["physical_drive_gram"], lower=True)
    change = unit_drive_operator(fine - before, L)
    combined = change.sum(axis=0)
    worst = np.linalg.norm(combined, axis=-1)
    fixed = np.divide(
        combined, worst[:, None], out=np.zeros_like(combined), where=worst[:, None] != 0
    )
    signed = np.einsum("ipd,pd->ip", change, fixed)
    write_packet(
        output,
        dict(
            paths=ref["paths"],
            radial_edges=rm["source_edges"],
            source_orders=[rm["support_order"], order],
            interval_change_V=fine - before,
            poloidal_V=np.stack((before.sum(axis=0), fine.sum(axis=0))),
            reference_sum_replay_V=before.sum(axis=0) - ref["radial_poloidal_V"][0],
            source_change_max_V=worst,
            interval_change_on_same_drive_V=signed,
            interval_change_max_V=np.linalg.norm(change, axis=-1),
            maximizing_drive_white=fixed,
        ),
        dict(
            scope=compare_source_intervals.__doc__,
            solution_sha256=solution,
            geometry_sha256=gm["geometry_sha256"],
            solve_degree=rm["solve_degree"],
            perimeter_rule=rm["perimeter_rule"],
            provenance=pr,
        ),
        source=__file__,
    )


def matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr, *, source_refinement=1):
    """Work of a radial harmonic test on every physical FAC and sheet.

    Prepare the fixed current layout once. Both the independent
    perimeters and the magnetic-energy assembly then see the same
    source families, coordinates, angular samples and amplitudes.
    """
    from apex_height_observation import nested_flux_rows
    from apex_height_work import height_profiles
    from apex_patch_observation import patch_flux
    from experiments.igrf.closed_tube_currents import apex_prolongation
    from periodic_current_observation import periodic_flux_work
    from periodic_current_work import periodic_labels

    def points(count):
        return int(np.ceil(source_refinement * count))

    coarse = np.asarray(pm["coarse_edges"])
    fine, added, nearby, _ = height_profiles(coarse)
    np.testing.assert_array_equal(fine, sm["apex_edges"])
    knot, order = apex_prolongation(coarse, fine), pm["order"]
    last = int(max(abs(s["signed_order"])))
    labels = periodic_labels(last, fine)
    mode = (labels[:, 1] + 1) // 2
    old = mode <= order
    np.testing.assert_array_equal(labels[~old, 0], s["profile"])
    np.testing.assert_array_equal(np.where(labels[:, 1] % 2, mode, -mode)[~old], s["signed_order"])
    regular, coords, _ = regular_cap_modes(folder, geo, pr)
    mapped = ((native, points(192)), (regular.coordinates(coords), points(96)))
    cap, cfg = full_trial(folder, points(96))
    local = grouped_flux(
        CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
    )
    modes, _, control = trial_modes()
    count, cell = pm["longitude_count"], pm["column_cell"]

    def rows(h, radius, P):
        closed = periodic_flux_work(
            geo, h, radius, None, P, last, points(16), points(384), 2, apex_edges=fine
        )
        periodic, height = nested_flux_rows(closed[:, old], knot, added, nearby, order)
        inherited = physical_flux(
            geo,
            h,
            radius,
            None,
            P,
            mapped,
            tubes,
            local,
            modes[len(control) :],
            points(96),
            points(512),
            points(20),
            order=order,
            apex_edges=coarse,
            periodic=periodic,
        )
        args = geo, h, radius, None, P, coarse, count, points(20), points(18)
        return np.column_stack(
            (
                inherited[:, s["old_indices"]],
                patch_flux(*args),
                patch_flux(*args, column_cell=cell),
                height,
                closed[:, ~old],
            )
        )

    return rows


def matched_source_work(folder, output, solution, paths, source_order, field_panels=None):
    """Separate source projection from radial field error.

    Compare the native spline field, that same trial driven by an
    independent physical FAC integral, and its analytic Dirichlet
    Green field. Change only the radial trial with field_panels.
    Keep the angular degree and curved perimeters fixed.
    Retain the signed current rows per source interval so changing a
    rate or testing a cancellation never requires another integration.
    """
    from grazing_closed_flux import panel_poloidal_weights

    pr = {}
    s, sm = read_arrays(
        solution,
        pr,
        keys=[
            "rate",
            "native_components_V",
            "old_indices",
            "paths",
            "profile",
            "signed_order",
            "current_orders",
        ],
    )
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    obs, om = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    _, fm = read_arrays(folder / "bisected-apex-poloidal-work-20261125.npz", pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, pm, om, fm))
    assert sm["baseline_sha256"] == om["solution_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    rows = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)

    degree, native_panels = fm["rule"][:2]
    panels = native_panels if field_panels is None else field_panels
    assert degree == sm["magnetic_degree"]
    h = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(h.n)
    ends = obs["endpoints"][[list(obs["paths"]).index(i) for i in paths]]
    rr, Br = poloidal_perimeters(geo, h, ends.reshape(-1, 4), 96, 48)
    cuts = [u for tube in tubes[:5] for u in (tube.apex - tube.du, tube.apex + tube.du)]
    edges = np.unique(np.r_[sm["apex_edges"], cuts])
    r, green = panel_poloidal_weights(ell, rr, Br, edges, source_order)
    b, nodes, w = radial_trial(panels, [], 10)
    V, D = b(nodes), b(nodes, nu=1)
    field = radial_test_field(
        ell,
        D.T @ (w[:, None] * D),
        V.T @ ((w / nodes**2)[:, None] * V),
        perimeter_test_load(b, ell, rr, Br),
    )
    check, load = panel_radial_source_load(b, edges, source_order)
    np.testing.assert_allclose(r, check, rtol=0, atol=3e-16)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    spline = np.einsum("aj,alk,l->jlk", load, field, norm, optimize=True)
    fields = np.concatenate((spline, green[:, :, ::2] - green[:, :, 1::2]), axis=-1)
    del green, spline

    work = np.zeros((len(edges) - 1, fields.shape[-1], s["rate"].shape[1]))
    for j, (radius, P) in enumerate(zip(r, fields, strict=True)):
        work[j // source_order] += rows(h, radius, P)
        if (j + 1) % source_order == 0:
            print("Poloidal source interval", j // source_order + 1, "/", len(work), flush=True)
    work = work.reshape(len(work), 2, len(paths), -1)
    voltage = sm["voltage_unit"] * np.einsum(
        "hpc,mcd->mhpd", work.sum(0), s["rate"], optimize=True
    )
    take = [list(s["paths"]).index(i) for i in paths]
    native_P = s["native_components_V"][:, 0][:, take]
    write_packet(
        output,
        dict(
            paths=paths,
            current_orders=s["current_orders"],
            radial_edges=edges,
            work_per_interval=work,
            native_P_V=native_P,
            spline_P_V=voltage[:, 0],
            green_P_V=voltage[:, 1],
        ),
        dict(
            scope=matched_source_work.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            degree=degree,
            native_spline_panels=native_panels,
            spline_panels=panels,
            source_order=source_order,
            perimeter_rule=[96, 48],
            work_methods=["radial spline trial", "analytic Dirichlet Green"],
            voltage_unit=sm["voltage_unit"],
            provenance=pr,
        ),
        source=__file__,
    )


def matched_radial_fields(folder, output, solution, coarse_packet, fine_packet):
    """Compare radial fields and factor their additional work."""
    from common_poloidal_field import additional_radial_fields, radial_prolongation

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["rate", "current_orders"])
    keys = ["paths", "current_orders", "radial_edges", "work_per_interval"]
    coarse, cm = read_arrays(coarse_packet, pr, keys=keys)
    fine, fm = read_arrays(fine_packet, pr, keys=keys)
    for key in ("geometry_sha256", "solution_sha256", "degree", "source_order", "perimeter_rule"):
        assert cm[key] == fm[key]
    assert sm["geometry_sha256"] == cm["geometry_sha256"]
    if sm["sha256"] != cm["solution_sha256"]:
        # The toroidal extension changes only the magnetic field: it
        # retains exactly the reference's physical source coordinates.
        assert sm["compact_field_enrichment"]["reference_sha256"] == cm["solution_sha256"]
    for key in ("paths", "current_orders", "radial_edges"):
        np.testing.assert_array_equal(coarse[key], fine[key])
    np.testing.assert_array_equal(s["current_orders"], coarse["current_orders"])
    a, b = (packet["work_per_interval"].sum(axis=0) for packet in (coarse, fine))
    np.testing.assert_allclose(a[1], b[1], rtol=2e-13, atol=2e-16)
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["geometry_sha256"] == cm["geometry_sha256"]
    L = cholesky(g["physical_drive_gram"], lower=True)
    difference = sm["voltage_unit"] * np.einsum(
        "bpc,mcd->mbpd",
        np.stack((b[1] - a[0], b[1] - b[0], b[0] - a[0])),
        s["rate"],
        optimize=True,
    )

    # Construct the missing *field*, independent of these observed
    # circuits. Every harmonic order m shares one radial Dirichlet
    # operator at degree l. Check all source interpolation nodes, so
    # the factorization applies to any volume or sheet source columns.
    panels = [cm["spline_panels"], fm["spline_panels"]]
    if panels[0] >= panels[1]:
        raise ValueError("Put the coarse radial trial before its refinement.")
    B0, _, _ = radial_trial(panels[0], [], 10)
    B1, r, w = radial_trial(panels[1], [], 10)
    J = radial_prolongation(B0, B1)
    src = coarse["radial_edges"], cm["source_order"]
    nodes, load0 = panel_radial_source_load(B0, *src)
    nodes1, load1 = panel_radial_source_load(B1, *src)
    np.testing.assert_array_equal(nodes, nodes1)
    np.testing.assert_allclose(J.T @ load1, load0, atol=2e-16)
    V, D = B1(r), B1(r, nu=1)
    K0, K1 = D.T @ (w[:, None] * D), V.T @ ((w / r**2)[:, None] * V)
    degrees = np.arange(1, cm["degree"] + 1)
    fields, factors, replay = [], [], []
    for ell in degrees:
        N = ell * (ell + 1)
        K = K0 + N * K1
        phi = additional_radial_fields(K, J)
        factor = phi.T @ load1
        missing = phi @ factor
        complete = cho_solve(cho_factor(K, lower=True), load1)
        original = J @ cho_solve(cho_factor(J.T @ K @ J, lower=True), load0)
        replay.append(np.linalg.norm(complete - original - missing) / np.linalg.norm(missing))
        fields.append(phi)
        factors.append(np.sqrt(4 * np.pi * N / (2 * ell + 1)) * factor)
    write_packet(
        output,
        dict(
            paths=coarse["paths"],
            current_orders=s["current_orders"],
            signed_voltage_difference_V=difference,
            voltage_difference_norm_V=np.linalg.norm(unit_drive_operator(difference, L), axis=-1),
            degrees=degrees,
            radial_edges=src[0],
            source_radii=nodes,
            radial_fields=fields,
            source_energy_factor=factors,
            relative_missing_field_replay=replay,
        ),
        dict(
            scope=matched_radial_fields.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            panels=panels,
            source_order=src[1],
            voltage_steps=["Green minus coarse", "Green minus fine", "fine minus coarse"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--test-field",
        type=Path,
        help="Measure the same source change on saved circuit test fields.",
    )
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--radial", type=int)
    task.add_argument("--matched-source", type=Path, metavar="SWITCH")
    task.add_argument(
        "--compare-fields",
        type=Path,
        nargs=3,
        metavar=("SWITCH", "COARSE", "FINE"),
        help=matched_radial_fields.__doc__,
    )
    p.add_argument("--paths", type=int, nargs="+")
    p.add_argument("--source-order", type=int)
    p.add_argument(
        "--field-panels", type=int, help="Radial field panels in the matched-source test."
    )
    task.add_argument(
        "--compare-intervals",
        type=Path,
        nargs="+",
        metavar="PACKET",
        help="Complete coarse Green reference followed by finer interval packets.",
    )
    task.add_argument(
        "--compare-loads",
        nargs=3,
        type=Path,
        metavar=("COARSE", "FINE", "SWITCH"),
        help=compare_inherited_sources.__doc__,
    )
    p.add_argument("--source", choices=["chebyshev", "native", "composite"], default="chebyshev")
    p.add_argument("--degree", type=int, help="Geographic degree of the mapped current loads.")
    p.add_argument(
        "--refine-ends", action="store_true", help="Use the crossed trial's source panels."
    )
    p.add_argument(
        "--work-longitudes", type=int, help="Build mapped source loads at this longitude count."
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--apex-panels",
        type=int,
        default=0,
        help="Direct source integral in apex angle for the panel audit.",
    )
    p.add_argument(
        "--locate-panels",
        action="store_true",
        help="Resolve the four signed source errors in radius.",
    )
    a = p.parse_args()
    if a.field_panels is not None and (not a.matched_source or a.field_panels < 1):
        p.error("A positive radial field panel count applies only to --matched-source.")
    if a.compare_fields:
        matched_radial_fields(a.folder, a.output, *a.compare_fields)
    elif a.matched_source:
        if not a.paths or not a.source_order or a.source_order < 2:
            p.error("The matched-source check needs circuit IDs and a source order >= 2.")
        matched_source_work(
            a.folder, a.output, a.matched_source, a.paths, a.source_order, a.field_panels
        )
    elif a.compare_intervals:
        compare_source_intervals(
            a.folder, a.output, a.compare_intervals[0], a.compare_intervals[1:]
        )
    elif a.compare_loads:
        compare_inherited_sources(a.folder, a.output, *a.compare_loads, test_field=a.test_field)
    elif a.locate_panels:
        radial_panels(a.folder, a.output, a.radial, a.apex_panels)
    elif a.work_longitudes is None:
        measure(a.folder, a.output, a.radial, a.source)
    else:
        inherited_source_loads(
            a.folder,
            a.output,
            a.radial,
            a.work_longitudes,
            a.source,
            a.workers,
            degree=a.degree,
            refine_ends=a.refine_ends,
        )
