"""Source coverage of unfitted closed test FACs.

In apex coordinates the source separates in radius and longitude;
the Gram is the product of their two Grams, element by element.
On the ionospheric sphere use the traced area and geographic harmonics.
Both are measures of the current density, not the field or its voltage.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_exchange_currents import ClosedExchangeCurrents
from closed_footprint_voltage import observation_endpoints
from experiments.igrf.closed_tube_currents import (
    apex_cell_edges,
    apex_prolongation,
    local_return_factors,
    longitude_transport,
    meridional_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, eigvalsh, solve_triangular
from scipy.special import roots_legendre
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle, _density
from scripts.tools.observe_coupled_faraday import surface_coordinates
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def panel_rule(edges, order):
    """Integrate each smooth piece separately."""
    t, w = roots_legendre(order)
    a, b = edges[:-1, None], edges[1:, None]
    return ((a + b + (b - a) * t) / 2).ravel(), ((b - a) * w / 2).ravel()


def axis_pair_projection(ends, edges, max_order, quadrature):
    """Project a signed footprint density in the measure du dv.

    For either chart direction the density is separable: one factor
    is a unit lobe and the other a difference of two unit lobes.
    A height pair has no apex-integrated return, but its longitude
    factor has a mean. A longitude pair has the converse property.
    Keep that integrated return exactly; least squares acts only on
    the zero-integral meridional functions, not on its amplitude.
    """
    from localized_cap_currents import cell_fourier_moments

    (a, left, hu, hv), (b, right, ku, kv) = ends
    if (hu, hv) != (ku, kv) or (a == b) == (left == right):
        raise ValueError("Separate equal-width footprints along exactly one chart direction.")
    if a == b:
        heights, longitude = np.array([a]), np.array([left, right])
        usign, vsign = np.ones(1), np.array([1.0, -1.0])
    else:
        heights, longitude = np.array([a, b]), np.array([left])
        usign, vsign = np.array([1.0, -1.0]), np.ones(1)
    u, du = panel_rule(np.unique(np.r_[edges, heights - hu, heights + hu]), quadrature)
    target = (_density((u[:, None] - heights) / hu) / hu) @ usign
    w = longitude_transport(u, 0, 1)[1][:, 0]
    U = spline_meridional_transport(u, 0, edges, 0)[1]
    area = usign.sum()
    source = (target - area * w) * np.sqrt(du)
    weighted = U * np.sqrt(du[:, None])
    coeff = np.linalg.lstsq(weighted, source, rcond=None)[0]
    radial_error = np.linalg.norm(source - weighted @ coeff) / np.linalg.norm(target * np.sqrt(du))
    np.testing.assert_allclose(du @ (area * w + U @ coeff), area, atol=4e-13, rtol=0)

    vc = np.r_[0, 2 * np.pi, (longitude - hv) % (2 * np.pi), (longitude + hv) % (2 * np.pi)]
    v, dv = panel_rule(np.unique(vc), quadrature)
    lobes = _density(((v[:, None] - longitude + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
    total = dv @ (lobes @ vsign) ** 2
    moments = vsign @ cell_fourier_moments(longitude, hv, max_order, degree=0)[:, :, 0]
    cosine, sine = np.split(moments[1:] / np.pi, 2)
    mean = vsign.sum() / (2 * np.pi)
    phases = np.r_[mean, np.column_stack((cosine, sine)).ravel()]
    captured = np.pi * (2 * mean**2 + np.cumsum(cosine**2 + sine**2)) / total
    return coeff, phases, area, radial_error, captured


def longitude_pair_projection(ends, edges, max_order, quadrature):
    """Project a longitude return with unit apex integral."""
    if ends[0][0] != ends[1][0]:
        raise ValueError("The longitude pair must have equal apex and support widths.")
    coeff, phases, _, radial_error, captured = axis_pair_projection(
        ends, edges, max_order, quadrature
    )
    return coeff, phases, radial_error, captured


def fractions(U, V, Y, Z):
    """Return the captured fraction in the product source measure."""
    gram = (U.T @ U) * (V.T @ V)
    scale = np.sqrt(gram.diagonal())
    L = cholesky(gram / np.outer(scale, scale), lower=True)
    pair = (U.T @ Y) * (V.T @ Z)
    W = solve_triangular(L, pair / scale[:, None], lower=True)
    return np.sum(W**2, axis=0) / (np.sum(Y**2, axis=0) * np.sum(Z**2, axis=0))


def tensor(radial, phase):
    """Give each apex profile every longitude phase."""
    return np.repeat(radial, phase.shape[1], axis=1), np.tile(phase, (1, radial.shape[1]))


def axis_fraction(basis, tests):
    """Project onto a single coordinate's independently varied span."""
    Q, _ = np.linalg.qr(basis)
    return np.sum((Q.T @ tests) ** 2, axis=0) / np.sum(tests**2, axis=0)


def footprint_power(geo, leg, ends, basis, order):
    """Measure the signed FAC spectrum on one ionospheric leg."""
    a, v, du, dv = np.array(ends).T
    # Put both supports in the same unwrapped longitude chart.
    v[1] = v[0] + (v[1] - v[0] + np.pi) % (2 * np.pi) - np.pi
    u, wu = panel_rule(np.unique(np.r_[a - du, a + du]), order)
    lon, wv = panel_rule(np.unique(np.r_[v - dv, v + dv]), order)
    density = (_density((u[:, None] - a) / du) / du)[:, None, :] * (
        _density((lon[:, None] - v) / dv) / dv
    )
    weights = np.outer(wu, wv)
    np.testing.assert_allclose(np.einsum("ij,ijp->p", weights, density), 1, rtol=0, atol=2e-13)
    signed = (1 - 2 * leg) * (density[..., 0] - density[..., 1])
    i, j = np.nonzero(signed)
    tab, xu, xv = surface_coordinates(geo, leg, u[i], lon[j])
    # dI = signed du dv; dΩ = |Xu × Xv| du dv / a_I².
    J = np.linalg.norm(np.cross(xu, xv), axis=1) / INNER**2
    dI = weights[i, j] * signed[i, j]
    total = dI @ (signed[i, j] / J)
    moments = source_pairings(tab["points"], basis, dI[:, None], method="ducc")[:, 0]
    ell = np.asarray(basis.n)
    power = np.bincount(ell, weights=moments**2 * (2 * ell + 1) / (4 * np.pi))
    return power, total


def geographic_coverage(folder, output):
    """Measure footprint power resolved by the geographic harmonics."""
    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    _, paths = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert gh == paths["geometry_sha256"] == units["geometry_sha256"]
    ids = np.r_[0:6, 7:14]  # 6 repeats 7
    bundles = [ClosedRibbonBundle(**b) for b in paths["paths"]]
    ends = observation_endpoints(geo, bundles, units["units"]["reference_radius_m"] / 1000)[ids]
    h = SHBasis(208, 208, legendre_method="scipy")
    rules = [18, 30]
    power = np.empty((len(rules), len(ids), 2, h.max_degree + 1))
    total = np.empty(power.shape[:-1])
    for k, q in enumerate(rules):
        for i, pair in enumerate(ends):
            for leg in (0, 1):
                power[k, i, leg], total[k, i, leg] = footprint_power(geo, leg, pair, h, q)
    cutoffs = [48, 60, 72, 84, 96, 144, 176, 208]
    fraction = power.cumsum(axis=-1)[..., cutoffs] / total[..., None]
    write_packet(
        output,
        dict(paths=ids, endpoints=ends, degree_power=power, total_power=total, fraction=fraction),
        dict(
            scope=geographic_coverage.__doc__,
            geometry_sha256=gh,
            panel_orders=rules,
            cutoffs=cutoffs,
            paths=ids.tolist(),
            maximum_quadrature_fraction_change=float(np.max(abs(fraction[1] - fraction[0]))),
            measure="Squared signed radial current per solid angle, separately on the two legs. Not magnetic energy or voltage.",
            provenance=pr,
        ),
        source=__file__,
    )


def coverage(folder, output):
    """Check sector charges and independent radial/angular coverage."""
    pr = {}
    _, _, training, gh = physical_current_sources(folder, pr)
    _, obs = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    assert obs["geometry_sha256"] == gh
    paths = [ClosedRibbonBundle(**a) for a in obs["paths"]]
    sources = [*training[:5], *paths]
    c = ClosedExchangeCurrents()
    h = c.half_width
    ue = np.unique(
        np.r_[
            np.linspace(c.radial_knots[0], c.radial_knots[-1], 33),
            [u for b in sources for u in (b.apex - b.du, b.apex + b.du)],
        ]
    )

    def wrap(v):
        return (v + np.pi) % (2 * np.pi) - np.pi

    ve = np.unique(
        np.r_[
            np.linspace(0, 2 * np.pi, 129),
            [
                (b.longitude + s * b.span / 2 + t * b.dv) % (2 * np.pi)
                for b in sources
                for s in (-1, 1)
                for t in (-1, 1)
            ],
        ]
    )
    names = [
        "previous tensor",
        "transfer",
        "all redistributions",
        "combined",
        "combined + edge-centred",
        "combined + within-sector slope",
    ]
    results, radial_coverage, angular_coverage = [], [], []
    cells = [8, 16, 32]
    orders = [8, 16, 24, 32, 48, 64, 80]
    for order in (10, 18):
        u, du = panel_rule(ue, order)
        v, dv = panel_rule(ve, order)
        A = np.column_stack([_density((u - b.apex) / b.du) / b.du for b in sources])
        B = np.column_stack(
            [
                (
                    _density(wrap(v - b.longitude + b.span / 2) / b.dv)
                    - _density(wrap(v - b.longitude - b.span / 2) / b.dv)
                )
                / b.dv
                for b in sources
            ]
        )
        blocks = [(A[:, :5], B[:, :5])]
        mv = v[:, None] * np.arange(1, max(orders) + 1)
        phase = np.stack((np.cos(mv), np.sin(mv)), axis=-1).reshape(len(v), -1)
        blocks.append(
            tensor(
                meridional_transport(u, 0, 5, 0)[1],
                np.column_stack((np.ones(len(v)), phase[:, :10])),
            )
        )
        radial = c.apex_profiles(u)
        blocks.append(tensor(radial[:, :1], phase[:, :32]))
        blocks.append(
            tensor(local_return_factors(u, 0, 8, 32)[0], local_return_factors(0, v, 8, 32)[2])
        )
        y = wrap(v[:, None] - c.centres) / h
        density = c._slope(y) / h
        blocks.append(tensor(radial, density))
        blocks.append(tensor(radial, c._slope(wrap(v[:, None] - c.centres - h) / h) / h))
        # d(y G)/dv is even about its sector centre but still
        # transfers exactly zero charge across both sector edges.
        blocks.append(tensor(radial, (_density(y) + y * c._slope(y)) / h))
        apex, angular = zip(*blocks, strict=True)
        starts = np.cumsum([0, *[a.shape[1] for a in apex]])
        du, dv = np.sqrt(du)[:, None], np.sqrt(dv)[:, None]
        U, V = np.column_stack(apex) * du, np.column_stack(angular) * dv
        Y, Z = A[:, 5:] * du, B[:, 5:] * dv
        radial_coverage.append(
            [
                axis_fraction(
                    np.column_stack((radial[:, 0], local_return_factors(u, 0, n, 32)[0])) * du, Y
                )
                for n in cells
            ]
        )
        angular_coverage.append([axis_fraction(phase[:, : 2 * m] * dv, Z) for m in orders])
        base, full = starts[4], starts[5]
        sectors = len(c.centres)
        indices = [
            np.arange(base),
            np.arange(base + sectors),
            np.r_[:base, base + sectors : full],
            np.arange(full),
            np.arange(starts[6]),
            np.r_[:full, starts[6] : starts[7]],
        ]
        result = np.array([fractions(U[:, ix], V[:, ix], Y, Z) for ix in indices])
        np.testing.assert_allclose(result[:, 0], 1, atol=2e-10)
        results.append(result)
    np.testing.assert_allclose(*results, rtol=3e-9, atol=3e-9)
    np.testing.assert_allclose(*radial_coverage, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(*angular_coverage, rtol=1e-9, atol=1e-9)
    ends = np.r_[c.centres - h, c.centres[0] + 2 * np.pi - h]
    transfer = np.array([np.diff(p._arc_weight(ends)) for p in paths])
    fraction = np.abs(transfer).sum(axis=1) / (
        2 * np.array([p._arc_weight(p.longitude) for p in paths])
    )
    write_packet(
        output,
        dict(
            captured_squared_source_fraction=results[-1],
            net_sector_current=transfer,
            full_tensor_source_fraction=np.array(radial_coverage[-1])[:, None, :]
            * np.array(angular_coverage[-1])[None, :, :],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=obs["paths"],
            spaces=names,
            fraction_of_one_sign_crossing_sector_edges=fraction.tolist(),
            captured_squared_source_fraction=results[-1].tolist(),
            apex_cells=cells,
            apex_cubic_fraction=np.array(radial_coverage[-1]).tolist(),
            fourier_orders=orders,
            longitude_fourier_fraction=np.array(angular_coverage[-1]).tolist(),
            maximum_quadrature_change=float(np.max(np.abs(results[0] - results[1]))),
            provenance=pr,
        ),
        source=__file__,
    )


def periodic_coverage(folder, output):
    """Test both ribbon directions in a balanced periodic space."""
    from closed_footprint_voltage import path_endpoints

    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    _, m = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert gh == m["geometry_sha256"] == units["geometry_sha256"]
    ends = path_endpoints(
        geo, ClosedRibbonBundle(**m["paths"][-1]), units["units"]["reference_radius_m"] / 1e3
    )
    cells = 8
    ue = np.unique(
        np.r_[
            np.linspace(INNER, OUTER, cells + 1),
            (ends[:, :, 0] - ends[:, :, 2]).ravel(),
            (ends[:, :, 0] + ends[:, :, 2]).ravel(),
        ]
    )
    ve = np.unique(
        np.r_[
            np.linspace(0, 2 * np.pi, 129),
            ((ends[:, :, 1] - ends[:, :, 3]) % (2 * np.pi)).ravel(),
            ((ends[:, :, 1] + ends[:, :, 3]) % (2 * np.pi)).ravel(),
        ]
    )
    orders = (8, 16, 24, 32, 48)
    estimates = []
    tails = []
    sectors = ClosedExchangeCurrents()
    for order in (10, 18):
        u, du = panel_rule(ue, order)
        v, dv = panel_rule(ve, order)
        _, redistribution = spline_meridional_transport(u, 0, cells, 0)
        w = longitude_transport(u, 0, 1)[1][:, :1]
        np.testing.assert_allclose(du @ redistribution, 0, atol=2e-14)
        np.testing.assert_allclose(du @ w, 1, atol=2e-14)
        # For m>0 a periodic longitude return supplies w. At m=0
        # only redistributions U-w with zero apex integral are allowed.
        radial = np.column_stack((w, redistribution)) * np.sqrt(du[:, None])
        redistributions = redistribution * np.sqrt(du[:, None])
        mv = v[:, None] * np.arange(1, max(orders) + 1)
        phase = np.stack((np.cos(mv), np.sin(mv)), axis=-1).reshape(len(v), -1) * np.sqrt(
            dv[:, None]
        )
        # The older compact return shapes are not new Fourier degrees
        # of freedom on a finite shell. Measure the angular source
        # information lost if Fourier replaces them, for *any* linear
        # combination within each family, not just a single patch.
        y = ((v[:, None] - sectors.centres + np.pi) % (2 * np.pi) - np.pi) / sectors.half_width
        families = (
            sectors._slope(y) / sectors.half_width,
            local_return_factors(0, v, cells, 32)[2],
        )
        tail = []
        for shapes in families:
            np.testing.assert_allclose(dv @ shapes, 0, atol=3e-14)
            angular = np.sqrt(dv[:, None]) * shapes
            gram = angular.T @ angular
            moments = phase.T @ angular
            tail.append(
                [
                    eigvalsh(gram - moments[: 2 * m].T @ moments[: 2 * m] / np.pi, gram)[[0, -1]]
                    for m in orders
                ]
            )
        tails.append(tail)
        cols = []
        for (a, x, hu, hv), (b, y, _, _) in ends:
            A = _density((u - a) / hu) / hu
            B = _density(((v - x + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
            if a == b:
                B -= _density(((v - y + np.pi) % (2 * np.pi) - np.pi) / hv) / hv
            else:
                assert x == y
                A -= _density((u - b) / hu) / hu
            np.testing.assert_allclose((du @ A) * (dv @ B), 0, atol=2e-14)
            Y, Z = A[:, None] * np.sqrt(du[:, None]), B[:, None] * np.sqrt(dv[:, None])
            r = axis_fraction(radial, Y).item()
            r0 = axis_fraction(redistributions, Y).item()
            mean = axis_fraction(np.sqrt(dv[:, None]), Z).item()
            cols.append(
                [
                    r,
                    r0,
                    mean,
                    *[r * axis_fraction(phase[:, : 2 * m], Z).item() + r0 * mean for m in orders],
                ]
            )
        estimates.append(np.array(cols))
    np.testing.assert_allclose(*estimates, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(*tails, atol=8e-14, rtol=0)
    values = estimates[-1]
    write_packet(
        output,
        dict(fraction=values[:, 3:], compact_angular_tail_extrema=np.array(tails[-1])),
        dict(
            scope=periodic_coverage.__doc__,
            geometry_sha256=gh,
            endpoints=ends.tolist(),
            orders=orders,
            angular_mean_source_fraction=values[:, 2].tolist(),
            radial_fraction=values[:, 0].tolist(),
            zero_integral_radial_fraction=values[:, 1].tolist(),
            coupled_source_fraction=values[:, 3:].tolist(),
            compact_angular_families=[
                "full-circle sector derivatives",
                "quarter-circle spline derivatives",
            ],
            compact_relative_squared_angular_norm_outside_fourier_min_max=np.asarray(
                tails[-1]
            ).tolist(),
            maximum_quadrature_change=float(np.max(abs(estimates[0] - values))),
            provenance=pr,
        ),
        source=__file__,
    )


def end_cell_coverage(folder, output):
    """Screen apex profiles at fixed current per longitude."""
    pr = {}
    _, m = read_arrays(folder / "closed-exchange-directional-coverage-20261125.npz", pr, keys=[])
    # Use t=(u-I)/(R-I), but keep the source measure du dv. The
    # angle-spaced option changes only knot placement, not the density.
    t = np.linspace(0, 1, 9)
    spaces = [
        ("eight uniform", t, 3),
        ("eight angle-spaced", np.sin(np.pi * t / 2) ** 2, 3),
        ("bisect first and last cells", np.sort(np.r_[t, 1 / 16, 15 / 16]), 3),
        (
            "bisect first and last two cells",
            np.sort(np.r_[t, 1 / 16, 3 / 16, 13 / 16, 15 / 16]),
            3,
        ),
        ("allow two C1 endpoint cubics", t, 2),
        ("sixteen uniform", np.linspace(0, 1, 17), 3),
    ]
    centre = np.array([p["apex"] - INNER for p in m["paths"]]) / (OUTER - INNER)
    width = np.array([p["du"] for p in m["paths"]]) / (OUTER - INNER)
    cuts = np.unique(np.concatenate([centre - width, centre + width, *[k for _, k, _ in spaces]]))
    estimates = []
    for q in (8, 12):
        u, du = panel_rule(cuts, q)
        target = _density((u[:, None] - centre) / width) / width
        w = 30 * (u * (1 - u)) ** 2
        np.testing.assert_allclose(du @ target, 1, atol=4e-14, rtol=0)
        values = []
        for _, edges, trim in spaces:
            knots = np.r_[np.zeros(3), edges, np.ones(3)]
            n = len(knots) - 4
            U = BSpline(knots, np.eye(n), 3)(u) * (4 / (knots[4:] - knots[:-4]))
            U = U[:, trim:-trim]
            np.testing.assert_allclose(du @ U, 1, atol=4e-14, rtol=0)
            # Each trial density is w + sum c_i (U_i-w). Its integral
            # stays one. The associated meridional return is its
            # redistribution primitive and vanishes at both boundaries.
            take = np.sqrt(du)[:, None]
            Q, _ = np.linalg.qr((U - w[:, None]) * take)
            rhs = (target - w[:, None]) * take
            values.append(
                np.linalg.norm(rhs - Q @ (Q.T @ rhs), axis=0)
                / np.linalg.norm(take * target, axis=0)
            )
        estimates.append(values)
    radial = np.asarray(estimates[-1])
    np.testing.assert_allclose(radial, estimates[0], rtol=2e-12, atol=2e-14)
    # Fourier projection is orthogonal in longitude. The unresolved
    # longitude norm adds in quadrature, not as a signed voltage.
    angular = np.array(m["longitude_fourier_fraction"])
    product = np.sqrt((1 - angular)[None, :, :] + angular[None, :, :] * radial[:, None, :] ** 2)
    write_packet(
        output,
        dict(radial_relative_source_error=radial, tensor_relative_source_error=product),
        dict(
            scope=end_cell_coverage.__doc__,
            geometry_sha256=m["geometry_sha256"],
            paths=m["paths"],
            spaces=[s for s, _, _ in spaces],
            redistribution_counts=[len(k) + 2 - 2 * i for _, k, i in spaces],
            longitude_orders=m["fourier_orders"],
            radial_relative_source_error=radial.tolist(),
            fraction_of_one_footprint_current_in_last_original_cell=(
                du[u > t[-2]] @ target[u > t[-2]]
            ).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def switch_footprints(folder, output, check, measured, rates):
    """Measure the voltage of the represented part of a closed FAC.

    Project the source, never the measured voltage. Test it on the
    existing switch rates, without inserting a new current equation.
    """
    from apex_height_observation import smooth_switch_test_work

    pr = {}
    _, native, tubes, gh = physical_current_sources(folder, pr)
    s, sm = read_arrays(
        folder / "bisected-apex-compact-incremental-switch-20261126.npz",
        pr,
        keys=["old_indices", "profile", "signed_order"],
    )
    t, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    f, fm = read_arrays(
        folder / "bisected-apex-compact-current-system-factor-20261126.npz",
        pr,
        keys=["upper_work", "toroidal_work", "replaced"],
    )
    r, rm = read_arrays(check, pr, keys=["residual", "drives"])
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "drives"])
    h, hm = read_arrays(
        measured,
        pr,
        keys=[
            "paths",
            "native_poloidal_V",
            "native_toroidal_V",
            "maximizing_coefficients",
            "toroidal_cutoffs",
            "drives",
        ],
    )
    assert all(m["geometry_sha256"] == gh for m in (sm, tm, pm, fm, rm, hm, xm))
    assert rm["candidate_sha256"] == hm["candidate_sha256"] and rm["factor_sha256"] == fm["sha256"]
    assert (
        rm["solution_sha256"] == hm["solution_sha256"] == sm["sha256"]
        and pm["sha256"] == sm["baseline_sha256"]
    )
    np.testing.assert_array_equal(r["drives"], h["drives"])
    np.testing.assert_array_equal(r["drives"], x["drives"])
    assert xm["sha256"] == rm["candidate_sha256"]

    coarse = np.asarray(pm["coarse_edges"])
    knot = apex_prolongation(coarse, np.asarray(sm["apex_edges"]))
    last = int(max(abs(s["signed_order"])))
    n = r["drives"].shape[1]
    loads = np.column_stack(
        (r["residual"][-1], f["toroidal_work"] @ x["equation_candidate"], f["upper_work"])
    )
    compact = native["regular"].shape[1]
    work = smooth_switch_test_work(
        loads, s, coarse, pm["order"], sm["old_count"], compact, f["replaced"]
    )
    np.testing.assert_array_equal(work[:, :, 2 * n :], 0)

    paths = [0, 3, 7]
    ends = t["endpoints"][[list(t["paths"]).index(k) for k in paths]]
    c0 = tubes[0]
    np.testing.assert_allclose(
        ends[0],
        [[c0.apex, c0.longitude + sign * c0.span / 2, c0.du, c0.dv] for sign in (-1, 1)],
        atol=3e-15,
        rtol=0,
    )
    orders = np.unique([8, 16, 32, 48, 64, 72, last, 96, 112, 160, 256, 320])
    subdivisions = (1, 2, 4, 8)
    radial, angular, source_error, projected = [], [], [], []
    for e in ends:
        per_grid, per_voltage = [], []
        for k in subdivisions:
            edges = apex_cell_edges(coarse, subdivisions=k)
            coeff, phase, er, cap = longitude_pair_projection(e, edges, max(orders), 12)
            check_coeff, check_phase, er_check, cap_check = longitude_pair_projection(
                e, edges, max(orders), 18
            )
            np.testing.assert_allclose(check_coeff, coeff, atol=2e-12)
            np.testing.assert_array_equal(check_phase, phase)
            np.testing.assert_allclose(cap_check, cap, rtol=2e-13)
            np.testing.assert_allclose(er_check, er, atol=5e-14)
            per_grid.append(er)
            if k <= 2:
                # Both spectra are tests of the *same* second rates.
                # Use exact knot insertion to test the coarser density.
                a = np.r_[1.0, knot @ coeff if k == 1 else coeff]
                terms = phase[: 2 * last + 1, None] * np.einsum(
                    "i,imd->md", a, work[:, :, : 2 * n]
                )
                per_voltage.append(
                    np.cumsum(terms, axis=0)[2 * orders[orders <= last]] * fm["voltage_unit"]
                )
        radial.append(per_grid)
        angular.append(cap[orders - 1])
        source_error.append(
            np.sqrt(1 - angular[-1] + angular[-1] * np.array(per_grid)[:, None] ** 2)
        )
        projected.append(per_voltage)
    total, toroidal = np.split(np.array(projected), 2, axis=-1)
    write_packet(
        output,
        dict(
            paths=paths,
            apex_cells=(len(coarse) - 1) * np.array(subdivisions),
            orders=orders,
            radial_relative_error=radial,
            angular_squared_fraction=angular,
            relative_source_error=source_error,
            projected_voltage_V=total,
            projected_toroidal_V=toroidal,
            represented_control_V=fm["voltage_unit"]
            * loads[s["old_indices"].tolist().index(compact), :n],
            measured_paths=h["paths"],
            measured_native_V=h["native_poloidal_V"] + h["native_toroidal_V"],
            measured_toroidal_V=h["native_toroidal_V"],
            toroidal_cutoffs=h["toroidal_cutoffs"],
            maximizing_coefficients=h["maximizing_coefficients"],
            drives=r["drives"],
        ),
        dict(
            scope=switch_footprints.__doc__,
            geometry_sha256=gh,
            candidate_sha256=rm["candidate_sha256"],
            coordinates="Apex radius and periodic traced apex longitude; source norm in du dv, not geographic area.",
            voltage_axes="path, apex cells (coarse/fine), retained current order <= solved maximum, physical drive",
            provenance=pr,
        ),
        source=__file__,
    )


def footprint_budget(folder, output, projected, poloidal, apex_profiles, toroidal_parts):
    """Separate shape and quadrature on the same fixed current rates."""
    pr = {}
    s, sm = read_arrays(projected, pr)
    p, pm = read_arrays(poloidal, pr)
    a, am = read_arrays(apex_profiles, pr)
    path = pm["path"]
    assert (
        sm["candidate_sha256"] == pm["candidate_sha256"] == am["candidate_sha256"]
        and am["path"] == path
    )
    np.testing.assert_array_equal(p["node_indices"], a["node_indices"])
    np.testing.assert_array_equal(p["source_radii"], a["source_radii"])
    c = p["drive_coefficients"]
    np.testing.assert_array_equal(c, a["drive_coefficients"])
    j = s["paths"].tolist().index(path)
    measured = s["measured_paths"].tolist().index(path)
    np.testing.assert_array_equal(c, s["maximizing_coefficients"][-1, measured])
    shells, orders, archived = [], [], []
    for part in sorted(toroidal_parts.glob("*.npz")):
        h, hm = read_arrays(part, pr)
        assert hm["candidate_sha256"] == sm["candidate_sha256"] and hm["path"] == path
        np.testing.assert_array_equal(c, h["drive_coefficients"])
        shells.extend(h["shells"])
        orders.extend(h["enrichment_per_order_V"])
        archived.extend(h["archived_enrichment_V"])
    native, nm = read_arrays(
        folder / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"]
    )
    np.testing.assert_array_equal(shells, np.arange(len(native["radii"])))
    assert nm["geometry_sha256"] == sm["geometry_sha256"] == pm["geometry_sha256"]
    orders = np.array(orders)
    base_order = hm["base_field_order"]
    # The base toroidal field contains no longitude order above this
    # limit. Only the five compact enrichment fields can contribute.
    extra = orders[:, base_order + 1 :].sum()
    smooth_total = s["projected_voltage_V"][j, 1, -1] @ c
    smooth_t = s["projected_toroidal_V"][j, 1, -1] @ c
    t = s["measured_toroidal_V"][measured] @ c
    low = p["longitude_bands_V"][-1, :, -1, p["cutoffs"].tolist().index(base_order)].sum()
    direct = p["exact_source_V"][-1].sum()
    physical = np.array([p["perimeter_V"].item(), t])
    smooth = np.array([smooth_total - smooth_t, smooth_t])
    exact_apex = np.array([low, t - extra])
    all_longitudes = np.array([direct, t])
    terms = np.stack(
        (smooth, exact_apex - smooth, all_longitudes - exact_apex, physical - all_longitudes)
    )
    np.testing.assert_allclose(
        terms.sum(), s["measured_native_V"][measured] @ c, atol=2e-13, rtol=0
    )
    write_packet(
        output,
        dict(
            apex_cells=a["apex_cells"],
            poloidal_apex_profile_V=a["smooth_and_physical_V"].sum(0),
            signed_poloidal_toroidal_V=terms,
            angular_source_error=np.sqrt(
                1 - s["angular_squared_fraction"][j, s["orders"].tolist().index(base_order)]
            ),
            apex_source_error=s["radial_relative_error"][j, 1],
            toroidal_enrichment_per_order_V=orders,
            toroidal_shell_replay_V=orders.sum(1) - archived,
            drive_coefficients=c,
        ),
        dict(
            scope=footprint_budget.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            candidate_sha256=sm["candidate_sha256"],
            path=path,
            terms=[
                "Smooth test",
                "Restore physical apex lobe",
                "Restore longitude tail",
                "Curved-perimeter replay",
            ],
            base_order=base_order,
            poloidal_source_quadrature_change_V=float(np.diff(p["exact_source_V"].sum(1)).item()),
            provenance=pr,
        ),
        source=__file__,
    )


def apex_voltage(folder, output, directions, budget):
    """Measure the same physical field with 12, 24 and 48 apex cells."""
    pr = {}
    a, am = read_arrays(
        directions, pr, keys=["fine_poloidal_work", "fine_toroidal_work", "apex_edges", "drives"]
    )
    b, bm = read_arrays(budget, pr, keys=["signed_poloidal_toroidal_V", "drive_coefficients"])
    tr, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    _, sm = read_arrays(
        folder / "bisected-apex-compact-incremental-switch-20261126.npz", pr, keys=[]
    )
    assert (
        am["geometry_sha256"]
        == bm["geometry_sha256"]
        == tm["geometry_sha256"]
        == sm["geometry_sha256"]
    )
    assert (
        am["solution_sha256"] == sm["sha256"] and bm["candidate_sha256"] == am["candidate_sha256"]
    )
    fine, m, paths = a["apex_edges"], am["current_order"], [0, 3, 7]
    assert m == bm["base_order"]
    work = np.stack((a["fine_poloidal_work"], a["fine_toroidal_work"]))
    volts, errors = [], []
    for path in paths:
        ends = tr["endpoints"][tr["paths"].tolist().index(path)]
        v, e = [], []
        for stride in (4, 2, 1):
            coarse = fine[::stride]
            c, phase, er, _ = longitude_pair_projection(ends, coarse, m, 16)
            source = np.outer(np.r_[1, apex_prolongation(coarse, fine) @ c], phase).ravel()[1:]
            v.append(sm["voltage_unit"] * (work @ source))
            e.append(er)
        volts.append(v)
        errors.append(e)
    volts = np.array(volts)
    target = b["signed_poloidal_toroidal_V"][:2].sum(0)
    write_packet(
        output,
        dict(
            paths=paths,
            apex_cells=(len(fine) - 1) // np.array([4, 2, 1]),
            poloidal_toroidal_V=volts,
            apex_density_error=errors,
            drives=a["drives"],
            fixed_drive_V=volts @ b["drive_coefficients"],
            drive_coefficients=b["drive_coefficients"],
            physical_apex_poloidal_toroidal_V=target,
        ),
        dict(
            scope=apex_voltage.__doc__,
            candidate_sha256=am["candidate_sha256"],
            geometry_sha256=am["geometry_sha256"],
            physical_apex_target_path=bm["path"],
            current_order=m,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--both-directions", action="store_true", help=periodic_coverage.__doc__)
    choice.add_argument("--end-cells", action="store_true", help=end_cell_coverage.__doc__)
    choice.add_argument("--geographic", action="store_true", help=geographic_coverage.__doc__)
    choice.add_argument(
        "--apex-voltage",
        nargs=2,
        type=Path,
        metavar=("DIRECTIONS", "BUDGET"),
        help=apex_voltage.__doc__,
    )
    choice.add_argument(
        "--budget",
        nargs=4,
        type=Path,
        metavar=("SMOOTH", "POLOIDAL", "APEX_PROFILES", "TOROIDAL_PARTS"),
        help=footprint_budget.__doc__,
    )
    choice.add_argument(
        "--switch",
        nargs=3,
        type=Path,
        metavar=("FULL_RESIDUAL", "HELD_OUT_WORK", "RATES"),
        help=switch_footprints.__doc__,
    )
    a = p.parse_args()
    if a.apex_voltage:
        apex_voltage(a.folder, a.output, *a.apex_voltage)
    elif a.budget:
        footprint_budget(a.folder, a.output, *a.budget)
    elif a.switch:
        switch_footprints(a.folder, a.output, *a.switch)
    elif a.geographic:
        geographic_coverage(a.folder, a.output)
    elif a.end_cells:
        end_cell_coverage(a.folder, a.output)
    elif a.both_directions:
        periodic_coverage(a.folder, a.output)
    else:
        coverage(a.folder, a.output)
