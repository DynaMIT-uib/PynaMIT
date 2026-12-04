"""Measure magnetic work on finite IGRF ribbon currents.

At the upper-gradient switch a lower-to-lower current has zero applied
work. With its two signed FAC legs as a source, the field it generates
measures both its residual on a solved rate and its own magnetic norm.
Neither the measured voltages nor these test currents enter the solve.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_footprint_work import toroidal_test_load
from extend_longitude_potentials import write_packet
from green_switch_iteration import _green_work
from kompe import SHBasis
from localized_cap_currents import cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_circuit_work import footprint_legs
from scripts.tools.observe_coupled_fields import read_arrays
from shared_switch_work import shell_work
from shell_current import shell_current_source


def ribbon_current_df(geometry, basis, endpoints, radii, quadrature):
    """Project both FACs onto the DF part of the volume current.

    Each lobe carries one unit of signed transport. The Green response
    gives its poloidal field with homogeneous boundary-normal rates;
    setting the entire poloidal field to zero would be incorrect.
    """
    ell = basis.n
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    J = np.zeros((len(radii), len(ell), len(endpoints)))
    for k, r in enumerate(radii):
        for i, pair in enumerate(endpoints):
            xyz, dl = [], []
            for sign, end in zip((1, -1), pair, strict=True):
                for x, line in footprint_legs(geometry, r, end, quadrature):
                    xyz.append(x)
                    dl.append(sign * line)
            if xyz:
                moment = source_pairings(
                    np.concatenate(xyz),
                    basis,
                    np.concatenate(dl)[..., None],
                    vector=True,
                    method="ducc",
                )
                J[k, :, i] = moment[1, :, 0] / (r**2 * norm)
    return J


def poloidal(output, footprints, grid, field, *, quadrature, keep_dual=False):
    """Measure source work on the rates and on the tests themselves."""
    pr = {}
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    g, gm = read_arrays(
        grid, pr, keys=["source_radii", "degree", "order", "radial_edges", "offsets"]
    )
    b, bm = read_arrays(
        field, pr, keys=["source_dual", "degree", "order", "source_radii", "offsets"]
    )
    geo, _, _, gh = physical_current_sources(grid.parent, pr)
    assert gh == fm["geometry_sha256"] == bm["geometry_sha256"] == gm["geometry_sha256"]
    assert fm["solution_sha256"] == gm["solution_sha256"] == bm["solution_sha256"]
    assert gm["sha256"] in bm["provenance"].values() and bm["states"] == ["previous", "new"]
    for key in ("source_radii", "offsets", "degree", "order"):
        np.testing.assert_array_equal(g[key], b[key])
    L = int(g["degree"].max())
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, g["degree"])
    np.testing.assert_array_equal(sh.m, g["order"])
    J = ribbon_current_df(geo, sh, f["endpoints"], g["source_radii"], quadrature)
    # The Green dual already contains the radial weights.
    cross = np.einsum("qmi,qmd->id", J, b["source_dual"], optimize=True)
    source, volume, dual = _green_work(
        g["radial_edges"], sh.n, np.split(J, g["offsets"][1:-1]), keep_dual=keep_dual
    )
    write_packet(
        output,
        dict(
            source_work=source.sum(0),
            volume_work=volume.sum(0),
            rate_work=cross.reshape(len(cross), 2, -1),
            **({"source_dual": dual} if keep_dual else {}),
        ),
        dict(
            component="poloidal",
            quadrature=quadrature,
            grid_sha256=gm["sha256"],
            step_sha256=bm["step_sha256"],
            footprints_sha256=fm["sha256"],
            geometry_sha256=gh,
            provenance=pr,
        ),
        source=__file__,
    )


def source_rows(
    output, dual, grid, fine_field, first, initial_spectra, searches, *, by_degree=False
):
    """Pair curved FAC test fields with physical source spectra."""
    from green_switch_iteration import flux_by_degree
    from shared_fac_coverage import original_spectra, radial_spectra, source_work_rows

    pr = {}
    t, tm = read_arrays(dual, pr, keys=["source_dual"])
    keys = ["source_radii", "equation_candidate"]
    if by_degree:
        keys.append("degree")
    g, gm = read_arrays(grid, pr, keys=keys)
    f, fm = read_arrays(fine_field, pr, keys=["source_radii", "current_df"])
    assert tm["grid_sha256"] == gm["sha256"] == fm["candidate_sha256"]
    assert tm["geometry_sha256"] == fm["geometry_sha256"] == gm["geometry_sha256"]
    np.testing.assert_array_equal(g["source_radii"], f["source_radii"])
    D = t["source_dual"]

    # The dual includes the radial quadrature weights. Contract with
    # sources before combining them into the much larger trial space.
    def work(spectra, count):
        if by_degree:
            return sum(flux_by_degree(g["degree"], D[rows], J) for rows, J in spectra)
        return source_work_rows(D, spectra, count)

    fac = work([(slice(None), f["current_df"])], f["current_df"].shape[-1])
    del f
    banks = original_spectra(g, gm, first, initial_spectra, searches, pr)
    old = []
    for patterns, directory, key, expected in banks:
        bank = radial_spectra(directory, key, g["source_radii"], expected, pr)
        old.append(work(bank, patterns.shape[1]))
    original = np.concatenate(old, axis=-1)
    bands = {}
    if by_degree:
        bands = dict(original_by_degree=original, fac_by_degree=fac)
        original, fac = original.sum(axis=0), fac.sum(axis=0)
    write_packet(
        output,
        dict(
            original_patterns=np.column_stack([entry[0] for entry in banks]),
            original_work=original,
            fac_work=fac,
            **bands,
        ),
        dict(
            scope=source_rows.__doc__,
            geometry_sha256=tm["geometry_sha256"],
            footprints_sha256=tm["footprints_sha256"],
            grid_sha256=gm["sha256"],
            sources_sha256=fm["directions_sha256"],
            solution_sha256=gm["solution_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def extend_source_rows(output, previous, dual, grid, direction, spectra):
    """Pair new physical currents with the unchanged ribbon fields."""
    from green_switch_iteration import flux_by_degree
    from shared_fac_coverage import radial_spectra, source_work_rows

    pr = {}
    b, bm = read_arrays(previous, pr)
    d, dm = read_arrays(dual, pr, keys=["source_dual"])
    by_degree = "original_by_degree" in b
    g, gm = read_arrays(
        grid, pr, keys=["source_radii", "degree"] if by_degree else ["source_radii"]
    )
    w, wm = read_arrays(direction, pr, keys=["equation_direction"])
    assert bm["footprints_sha256"] == dm["footprints_sha256"]
    assert dm["sha256"] in bm["provenance"].values(), "The curved ribbon test field changed."
    assert gm["sha256"] == dm["grid_sha256"] == bm["grid_sha256"] == wm["candidate_sha256"]
    assert bm["sources_sha256"] == wm["sources_sha256"]
    assert bm["geometry_sha256"] == wm["geometry_sha256"] == dm["geometry_sha256"]
    assert bm["solution_sha256"] == wm["solution_sha256"]
    expected = dict(direction_sha256=wm["sha256"], radial_sha256=gm["radial_sha256"])
    bank = radial_spectra(spectra, "direction_df", g["source_radii"], expected, pr)
    new = w["equation_direction"]
    bands = {}
    if by_degree:
        new_bands = sum(flux_by_degree(g["degree"], d["source_dual"][rows], J) for rows, J in bank)
        bands = dict(
            original_by_degree=np.concatenate((b["original_by_degree"], new_bands), axis=-1),
            fac_by_degree=b["fac_by_degree"],
        )
        work = new_bands.sum(axis=0)
    else:
        work = source_work_rows(d["source_dual"], bank, new.shape[1])
    info = {
        key: bm[key]
        for key in (
            "geometry_sha256",
            "footprints_sha256",
            "grid_sha256",
            "sources_sha256",
            "solution_sha256",
        )
    }
    write_packet(
        output,
        dict(
            original_patterns=np.column_stack((b["original_patterns"], new)),
            original_work=np.column_stack((b["original_work"], work)),
            fac_work=b["fac_work"],
            **bands,
        ),
        dict(scope=extend_source_rows.__doc__, **info, provenance=pr),
        source=__file__,
    )


def original_poloidal_rows(
    output, solution, grid, sources, green, raw, equations, mixtures, *, quadrature
):
    """Test the split solutions on five original closed FAC currents.

    The original current equations already give the work against every
    field in the raw trial. Supply the missing broad companion columns
    by integrating the physical test currents, not perimeter voltages.
    Their raw columns provide an independent overlap check.
    """
    from compact_current_complement import original_pairs

    pr = {}
    geo, _, tubes, ids, sm = original_pairs(solution, pr)
    g, gm = read_arrays(grid, pr, keys=["degree", "order", "source_radii", "offsets"])
    _, wm = read_arrays(sources, pr, keys=[])
    b, bm = read_arrays(green, pr, keys=["source_dual", "source_radii"])
    _, km = read_arrays(raw, pr, keys=[])
    a, am = read_arrays(equations, pr, keys=["poloidal_current_action", "applied"])
    z, zm = read_arrays(mixtures, pr, keys=["actual_fields", "fixed_drive"])
    gh = sm["geometry_sha256"]
    assert all(m["geometry_sha256"] == gh for m in (gm, wm, bm, km, zm))
    assert sm["sha256"] == gm["solution_sha256"] == zm["solution_sha256"]
    assert gm["sha256"] == bm["candidate_sha256"] and wm["sha256"] == bm["directions_sha256"]
    assert km["sources_sha256"] == wm["pairs_sha256"] == zm["sources_sha256"]
    assert km["sha256"] == am["step_sha256"] and km["step_sha256"] == wm["step_sha256"]
    np.testing.assert_array_equal(g["source_radii"], b["source_radii"])
    n = b["source_dual"].shape[2] // 2
    sh = SHBasis(int(max(g["degree"])), int(max(g["order"])), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, g["degree"])
    np.testing.assert_array_equal(sh.m, g["order"])
    # Current zero is the 250 km control. The next four displace it
    # in apex radius or longitude, not in distance from the separator.
    ends = np.array(
        [
            [[t.apex, t.longitude + sign * t.span / 2, t.du, t.dv] for sign in (-1, 1)]
            for t in tubes
        ]
    )
    np.testing.assert_array_equal(a["applied"][ids], 0)
    cross = np.zeros((len(ends), 2 * n))
    for lo, hi in zip(g["offsets"][:-1], g["offsets"][1:], strict=True):
        J = ribbon_current_df(geo, sh, ends, g["source_radii"][lo:hi], quadrature)
        cross += np.einsum("qmi,qmd->id", J, b["source_dual"][lo:hi], optimize=True)
    measured = a["poloidal_current_action"][ids]
    Y = z["actual_fields"]
    if Y.shape[0] != measured.shape[1] + n:
        raise ValueError(
            "The joint fields must extend this raw trial with exactly its companions."
        )
    fields = np.column_stack((measured, cross[:, n:])) @ Y
    write_packet(
        output,
        dict(
            endpoints=ends,
            original_indices=ids,
            source_cross=cross,
            raw_source_replay=cross[:, :n] - measured[:, -n:],
            poloidal_test_work=fields,
            fixed_drive=z["fixed_drive"],
        ),
        dict(
            scope=original_poloidal_rows.__doc__,
            geometry_sha256=gh,
            field_mixtures_sha256=zm["sha256"],
            voltage_unit=sm["voltage_unit"],
            quadrature=quadrature,
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal(output, footprints, step, shells, *, interval, sources=None):
    """Measure FAC magnetic work in the solved shell space."""
    pr = {}
    f, fm = read_arrays(footprints, pr, keys=["endpoints"])
    _, km = read_arrays(step, pr, keys=[])
    s, sm = read_arrays(shells, pr, keys=["radii", "weights"])
    geo, native, _, gh = physical_current_sources(shells.parent, pr)
    assert gh == fm["geometry_sha256"] == km["geometry_sha256"]
    assert fm["solution_sha256"] == km["solution_sha256"] and km["radial_sha256"] == sm["sha256"]
    ends = f["endpoints"].reshape(-1, 4)
    rule = km["rule"]
    moments = np.stack(
        [cell_fourier_moments(np.array([v]), dv, rule[1], 0)[0, :, 0] for _, v, _, dv in ends]
    )
    T = np.zeros((len(ends) // 2, len(ends) // 2))
    V = np.zeros_like(T)
    data, meta = {}, {}
    if sources is not None:
        from apex_height_work import height_shell_load
        from experiments.igrf.closed_tube_currents import spline_meridional_transport

        y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
        assert ym["geometry_sha256"] == gh and ym["solution_sha256"] == fm["solution_sha256"]
        A, edges = y["fine_currents"], y["apex_edges"]
        order = (A.shape[1] - 1) // 2
        if order > rule[1]:
            raise ValueError("The shell field must include the requested FAC longitude orders.")
        data["fac_work"] = np.zeros((len(T), A.shape[-1]))
        meta["sources_sha256"] = ym["sha256"]
    lo, hi = interval
    if not 0 <= lo < hi <= len(s["radii"]):
        raise ValueError("Select a nonempty range of physical shells.")
    top = max(ends[:, 0] + ends[:, 2])
    for r, dr in zip(s["radii"][lo:hi], s["weights"][lo:hi], strict=True):
        if r >= top:
            continue
        form = shell_current_source(geo, native, r, rule).form
        J = toroidal_test_load(form, r, ends, moments, rule[-1])
        # Use the same FAC load that tests the solved field.
        psi, work, volume, _ = shell_work(form, J, J)
        T += dr * work
        V += dr * volume
        if sources is not None:
            # Solve for each ribbon, then test its field against every
            # signed FAC. By reciprocity these rows apply to any rates.
            fac = height_shell_load(
                form,
                r,
                edges,
                lambda u: spline_meridional_transport(u, 0, edges, 0)[1],
                order,
                rule[-1],
                A,
            )
            data["fac_work"] += dr * (psi.reshape(-1, len(T)).T @ fac.reshape(-1, A.shape[-1]))
    write_packet(
        output,
        dict(shells=np.arange(lo, hi), source_work=T, volume_work=V, **data),
        dict(
            component="toroidal",
            footprints_sha256=fm["sha256"],
            geometry_sha256=gh,
            radial_sha256=sm["sha256"],
            count=len(s["radii"]),
            rule=rule,
            **meta,
            provenance=pr,
        ),
        source=__file__,
    )


def projected_error_gram(gram, work):
    """Squared magnetic norm visible to the test currents.

    If H(e,t) = -r(t), the Bessel lower bound is r.T G^-1 r for
    G_ij = H(t_i,t_j). Independent drives retain their mutual terms.
    This does not bound the error from above or change the rates.
    """
    scale = np.sqrt(gram.diagonal())
    L = np.linalg.cholesky(gram / np.outer(scale, scale))
    z = solve_triangular(L, work / scale[:, None], lower=True)
    return z.T @ z


def unresolved_circuit_energy(solved, mutual, circuit, rates):
    """Magnetic energy still required by independent closed circuits.

    Corrections leave all solved magnetic-work equations unchanged.
    Subtract the projection of the tests onto those equations before
    bounding the correction by its work on the physical circuits.
    No circuit supplies a current to the simulation.
    """
    remaining = circuit - projected_error_gram(solved, mutual.T)
    return remaining, projected_error_gram(remaining, mutual @ rates)


def balance(output, footprints, step, survey, poloidal, toroidal):
    """Compare work with flux and give an energy lower bound."""
    pr = {}
    _, fm = read_arrays(footprints, pr, keys=[])
    k, km = read_arrays(step, pr, keys=["magnetic_work"])
    o, om = read_arrays(survey, pr, keys=["poloidal_V", "toroidal_V", "fixed_drive"])
    p, pm = read_arrays(poloidal, pr)
    assert km["sha256"] == om["step_sha256"] == pm["step_sha256"]
    assert om["shell_rule"] == km["rule"] and om["radial_sha256"] == km["radial_sha256"]
    assert om["toroidal_test_order"] == km["rule"][-1]
    assert fm["sha256"] == om["footprints_sha256"] == pm["footprints_sha256"]
    assert (
        fm["geometry_sha256"]
        == om["geometry_sha256"]
        == pm["geometry_sha256"]
        == km["geometry_sha256"]
    )
    T = np.zeros_like(p["source_work"])
    V = np.zeros_like(T)
    seen, counts = [], set()
    for part in toroidal:
        t, tm = read_arrays(part, pr)
        assert (
            tm["footprints_sha256"] == fm["sha256"]
            and tm["geometry_sha256"] == fm["geometry_sha256"]
        )
        assert tm["rule"] == km["rule"] and tm["radial_sha256"] == km["radial_sha256"]
        seen.extend(t["shells"])
        counts.add(tm["count"])
        T += t["source_work"]
        V += t["volume_work"]
    if len(counts) != 1 or sorted(seen) != list(range(counts.pop())):
        raise ValueError("Each physical shell must contribute exactly once.")
    unit = fm["voltage_unit"]
    P = p["rate_work"]
    H = p["source_work"] + T
    # Unlike P (FAC source vs curved flux surface), T uses the same weak
    # load for source and perimeter, not a second T observation.
    r = P + o["toroidal_V"] / unit
    bounds = np.stack([projected_error_gram(H, row) for row in r.transpose(1, 0, 2)])
    d = o["fixed_drive"]
    write_packet(
        output,
        dict(
            poloidal_work_V=unit * P,
            total_work_V=unit * r,
            poloidal_work_minus_flux_V=unit * P - o["poloidal_V"],
            poloidal_gram=p["source_work"],
            toroidal_gram=T,
            poloidal_volume_gram=p["volume_work"],
            toroidal_volume_gram=V,
            projected_error_gram=bounds,
            fixed_drive=d,
            fixed_missing_energy_fraction=(d @ bounds @ d) / (d @ k["magnetic_work"][[0, -1]] @ d),
        ),
        dict(
            scope=balance.__doc__,
            step_sha256=km["sha256"],
            footprints_sha256=fm["sha256"],
            geometry_sha256=fm["geometry_sha256"],
            states=["previous", "new"],
            interpretation="Finite magnetic form only; no continuum or voltage upper bound.",
            provenance=pr,
        ),
        source=__file__,
    )


def project_footprints(
    output, footprints, solution, coordinates, sources, *, quadrature=16, geographic_traces=None
):
    """Project test FAC densities into the available current equations.

    Preserve each pair's integrated return and longitude mean.
    Project current per du dv, not the field or a measured voltage.
    """
    from apex_current_split import (
        meridional_current_rates,
        periodic_source_rates,
        split_balanced_density,
    )
    from closed_fac_coverage import axis_pair_projection, panel_rule
    from current_krylov import physical_directions
    from experiments.igrf.closed_tube_currents import (
        apex_prolongation,
        spline_meridional_transport,
    )

    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "signed_order"])
    _, base = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    coord, cm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    f, fm = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    assert sm["baseline_sha256"] == base["sha256"] and sm["sha256"] == fm["solution_sha256"]
    assert sm["geometry_sha256"] == cm["geometry_sha256"] == fm["geometry_sha256"]
    if geographic_traces is None:
        a, am = read_arrays(footprints, pr, keys=["endpoints", "apex_longitude_rad"])
        assert am["solution_sha256"] == sm["sha256"] and am["voltage_unit"] == sm["voltage_unit"]
        endpoints, sites, named = (
            a["endpoints"],
            {"apex_longitude_rad": a["apex_longitude_rad"]},
            {},
        )
    else:
        # Observation path IDs do not index the FAC sources.
        a, am = read_arrays(footprints, pr, keys=["paths", "endpoints"])
        g, gm = read_arrays(geographic_traces, pr, keys=["paths"])
        assert am["solution_sha256"] == base["sha256"]
        assert gm["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
        assert am["geometry_sha256"] == gm["geometry_sha256"] == sm["geometry_sha256"]
        ids = g["paths"].tolist()
        endpoints = a["endpoints"][[a["paths"].tolist().index(i) for i in ids]]
        np.testing.assert_array_equal(endpoints, gm["endpoints"])
        sites, named = {"endpoints": endpoints}, {"paths": ids}
    parent, coarse, fine = (
        np.asarray(v) for v in (base["coarse_edges"], sm["apex_edges"], f["apex_edges"])
    )
    low, high = base["order"], int(max(abs(s["signed_order"])))
    nf = 2 * high + 1
    broad, detailed, phases, errors = [], [], [], []
    for ends in endpoints:
        c, phase, area, err, captured = axis_pair_projection(ends, coarse, high, quadrature)
        d, _, _, _, _ = axis_pair_projection(ends, fine, high, quadrature)
        broad.append(np.outer(c, phase))
        detailed.append(np.outer(d, phase))
        phases.append(area * phase)
        errors.append([err, captured[-1]])
    C, D, phases = (np.stack(v, axis=-1) for v in (broad, detailed, phases))
    idx, stop = s["old_indices"], sm["old_count"]
    Y = periodic_source_rates(parent, low, idx, stop, C, phases)
    # A longitude-independent redistribution in apex still has two
    # opposite FACs. It is not a forbidden net-injecting current.
    mean = np.zeros_like(C)
    mean[:, 0] = C[:, 0]

    # Remove the broad part of each additional physical FAC. Project
    # the remaining footprint density onto these independent patterns.
    F = f["fine_currents"]
    comp, lift = split_balanced_density(coarse, fine, F)
    u, du = panel_rule(fine, quadrature)
    U = spline_meridional_transport(u, 0.0, fine, 0)[1]
    R = np.linalg.cholesky(U.T @ (du[:, None] * U)).T
    weight = np.sqrt(np.pi * np.r_[2.0, np.ones(nf - 1)])

    def weighted(coeff):
        return np.einsum("ij,jmk,m->imk", R, coeff, weight, optimize=True).reshape(
            -1, coeff.shape[-1]
        )

    Fperp = weighted(F - lift)
    target = weighted(D - np.einsum("ij,jmk->imk", apex_prolongation(coarse, fine), C))
    scale = np.linalg.norm(Fperp, axis=0)
    Q, tri = np.linalg.qr(Fperp / scale, mode="reduced")
    Z = solve_triangular(tri, Q.T @ target) / scale[:, None]
    remaining = Y - meridional_current_rates(parent, low, idx, stop, comp) @ Z
    # Both projected patterns omit the archived compensated coordinates;
    # the physical and signed-equation order must agree on these tests.
    for t in (Y, remaining):
        np.testing.assert_array_equal(physical_directions(t, coord), t)
    write_packet(
        output,
        dict(
            periodic_tests=Y,
            periodic_mean_tests=meridional_current_rates(parent, low, idx, stop, mean),
            extended_tests=np.vstack((remaining, Z)),
            radial_relative_error_and_longitude_power=errors,
            captured_fine_density_fraction=np.linalg.norm(Fperp @ Z, axis=0) ** 2
            / np.linalg.norm(target, axis=0) ** 2,
            normalized_fine_singular_values=np.linalg.svd(tri, compute_uv=False),
            **sites,
        ),
        dict(
            scope=project_footprints.__doc__,
            quadrature=quadrature,
            voltage_unit=sm["voltage_unit"],
            footprints_sha256=am["sha256"],
            sources_sha256=fm["sha256"],
            solution_sha256=sm["sha256"],
            source_grid="all periodic original FACs, then these plus independently released FACs; not all possible currents",
            provenance=pr,
            **named,
        ),
        source=__file__,
    )


def projected_balance(output, tests, step, equations, physical=None):
    """Measure projected work before or after observing the field."""
    pr = {}
    t, tm = read_arrays(tests, pr, keys=["periodic_tests", "extended_tests"])
    # A source-first audit measures P and T on the actual free rate.
    # An operator audit instead stores their actions on trial currents.
    with np.load(equations) as packet:
        at_rates = "poloidal_rate_work" in packet.files
    work_keys = (
        ["poloidal_rate_work", "toroidal_rate_work"] if at_rates else ["poloidal_current_action"]
    )
    action_keys = [] if at_rates else ["old_toroidal_action", "fine_toroidal_action"]
    paths = tm.get("paths")
    if physical is not None and paths is not None:
        action_keys += ["paths", "native_poloidal_V", "native_toroidal_V", "drives"]
    k, km = read_arrays(step, pr, keys=["span_coefficients", *action_keys])
    e, em = read_arrays(equations, pr, keys=["current_equation_residual", "applied", *work_keys])
    assert em["step_sha256"] == km["sha256"] and tm["sources_sha256"] == km["sources_sha256"]
    assert tm["solution_sha256"] == km["solution_sha256"]
    n = em["original_current_count"]
    X = k["span_coefficients"][-1]
    unit = tm["voltage_unit"]
    if at_rates:
        P, T = e["poloidal_rate_work"], e["toroidal_rate_work"]
    else:
        P = e["poloidal_current_action"] @ X
        T = np.vstack((k["old_toroidal_action"], k["fine_toroidal_action"])) @ X
    loads = np.column_stack((P, T, e["applied"], e["current_equation_residual"][-1]))
    # Drop the duplicated control on a survey ring. Named paths instead
    # retain the control once alongside the two held-out paths.
    start = 1 if paths is None else 0
    Y, Z = t["periodic_tests"][:, start:], t["extended_tests"][:, start:]
    # Each projected circuit is closed: the original boundary forcing
    # vanishes on it, independently of the measured magnetic response.
    pp, tt, applied, V = np.split(unit * np.stack((Y.T @ loads[:n], Z.T @ loads)), 4, axis=-1)
    fields = dict(
        projected_V=V, projected_poloidal_V=pp, projected_toroidal_V=tt, applied_V=applied
    )
    if paths is not None:
        fields["paths"] = paths
    if physical is not None and paths is not None:
        a, am = read_arrays(physical, pr, keys=["cases", "drives", "fixed_drive", "components_V"])
        assert am["step_sha256"] == km["sha256"] and am["geometry_sha256"] == km["geometry_sha256"]
        np.testing.assert_array_equal(a["drives"], k["drives"])
        if set(paths) != set(a["cases"][:, 0]):
            raise ValueError("Compare the same named paths in the geographic and native fields.")
        rows = [k["paths"].tolist().index(i) for i in paths]
        fields.update(
            native_components_V=np.stack(
                (k["native_poloidal_V"][-1, rows], k["native_toroidal_V"][-1, rows]), axis=1
            ),
            geographic_cases=a["cases"],
            geographic_components_V=a["components_V"][-1],
            fixed_drive=a["fixed_drive"],
        )
    elif physical is not None:
        a, am = read_arrays(
            physical,
            pr,
            keys=[
                "fixed_drive",
                "source_voltage_V",
                "loop_voltage_V",
                "poloidal_work",
                "poloidal_work_minus_perimeter_V",
            ],
        )
        assert (
            am["step_sha256"] == km["sha256"]
            and tm["footprints_sha256"] == am["footprints_sha256"]
        )
        # The curved-leg work and the perimeter are distinct poloidal
        # observations. Recover toroidal flux from the loop perimeter.
        physical_p = unit * (a["poloidal_work"][1:] @ X)
        perimeter_p = physical_p - a["poloidal_work_minus_perimeter_V"][1:] @ X
        fields.update(
            unrepresented_V=a["source_voltage_V"] - V,
            physical_V=a["source_voltage_V"],
            physical_poloidal_V=physical_p,
            physical_toroidal_V=a["loop_voltage_V"] - perimeter_p,
            fixed_drive=a["fixed_drive"],
        )
    write_packet(
        output,
        fields,
        dict(
            scope=projected_balance.__doc__,
            step_sha256=km["sha256"],
            spaces=["periodic", "periodic + released FACs"],
            tests_sha256=tm["sha256"],
            footprints_sha256=tm["footprints_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def check_forecast(output, forecast, forecast_step, measured_step, ring):
    """Unblind projected FAC work on exactly the same current rates."""
    pr = {}
    v, vm = read_arrays(forecast, pr)
    o, om = read_arrays(ring, pr, keys=["fixed_drive", "poloidal_V", "toroidal_V"])
    quantities = ["drives", "old_physical_currents", "fine_coefficients"]
    a, am = read_arrays(forecast_step, pr, keys=quantities)
    b, bm = read_arrays(measured_step, pr, keys=quantities)
    if (
        vm["footprints_sha256"] != om["footprints_sha256"]
        or vm["step_sha256"] != am["sha256"]
        or om["step_sha256"] != bm["sha256"]
    ):
        raise ValueError("Match the prediction and observation to their steps and footprints.")
    if am["sha256"] == bm["sha256"]:
        state = -1
    elif am["sha256"] == bm.get("step_sha256"):
        state = 0  # The child's first field replays its parent's free rates.
    else:
        raise ValueError("The measured step must be the forecast step or its direct extension.")
    np.testing.assert_array_equal(a["drives"], b["drives"])
    for key in ("old_physical_currents", "fine_coefficients"):
        np.testing.assert_array_equal(a[key][-1], b[key][state])
    # Drop the shared represented control. Compare magnetic components
    # before cancellation; the imposed work is zero on these loops.
    P, T = (o[key][1:, state] for key in ("poloidal_V", "toroidal_V"))
    np.testing.assert_array_equal(v["applied_V"], 0)
    write_packet(
        output,
        dict(
            drives=a["drives"],
            fixed_drive=o["fixed_drive"],
            physical_V=P + T,
            projected_V=v["projected_V"],
            physical_minus_projected_V=P + T - v["projected_V"],
            poloidal_minus_projected_V=P - v["projected_poloidal_V"],
            toroidal_minus_projected_V=T - v["projected_toroidal_V"],
        ),
        dict(
            scope=check_forecast.__doc__,
            step_sha256=am["sha256"],
            measured_step_sha256=bm["sha256"],
            footprints_sha256=vm["footprints_sha256"],
            spaces=vm["spaces"],
            provenance=pr,
        ),
        source=__file__,
    )


def trial_flux_rows(C, coordinates, old, fine):
    """Flux per trial pattern in volts: component, ribbon, pattern."""
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work

    n = old.shape[-1]
    physical = physical_directions(C[:n], coordinates)
    return np.stack([_signed_work(old[:, i], physical) + fine[:, i] @ C[n:] for i in range(2)])


def retained_balance(output, step, equations, coordinates, observer, *, extend=None):
    """Propagate retained work defects to independent circuit voltages.

    H is the solved magnetic Gram. Test its free rate by summing work
    on individual physical currents. H dx = -defect gives the response
    in this same trial, not a bound on missing currents. If all test
    columns exist, also solve their equations directly, without imposing
    reciprocity on the measured operator.
    """
    from green_switch_iteration import _signed_work, magnetic_span_step
    from ribbon_source_observer import ring_field_rows
    from shared_fac_coverage import trial_coordinates

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=["drives", "span_coefficients", "poloidal_work", "toroidal_work", "upper_work"],
    )
    a, am = read_arrays(
        equations, pr, keys=["drives", "poloidal_replay", "toroidal_replay", "applied"]
    )
    c, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    o, om = read_arrays(observer, pr)
    assert am["step_sha256"] == km["sha256"] and cm["geometry_sha256"] == km["geometry_sha256"]
    for bank in (a, o):
        np.testing.assert_array_equal(bank["drives"], k["drives"])
    # A summed-field audit records work on the solved rates; the
    # current coordinates belong to the solve, not to that audit.
    with np.load(equations) as packet:
        at_rates = "poloidal_rate_work" in packet
        source = equations if "current_coordinates" in packet else step
    parent, added = (source, None) if extend is None else extend
    C, _ = trial_coordinates(km, parent, pr, added)
    X = k["span_coefficients"][-1]
    if "cases" in o:
        for key in ("geometry_sha256", "solution_sha256", "sources_sha256"):
            assert om[key] == km[key]
        R = trial_flux_rows(C, c, o["old_source_V"], o["fine_source_V"]).sum(0)
        fields = dict(cases=o["cases"], geographic_V=R @ X)
    else:
        R = trial_flux_rows(C, c, *ring_field_rows(km, o, om)).sum(0)[1:]
        fields = dict(native_V=R @ X)
    H = k["poloidal_work"] + k["toroidal_work"]
    upper = _signed_work(C.T, a["applied"])
    P, T = a["poloidal_replay"], a["toroidal_replay"]
    fields["fixed_drive"] = o["fixed_drive"]
    if not at_rates:
        # K can be nonsymmetric. Its skew part is evidence, not a
        # constitutive term to symmetrize or regularize.
        scale = np.sqrt(H.diagonal())
        K = (H + P + T) / np.outer(scale, scale)
        measured = np.linalg.solve(K, -upper / scale[:, None]) / scale[:, None]
        fields["measured_equations_change_V"] = R @ (measured - X)
        L = np.linalg.cholesky(H / np.outer(scale, scale))
        D = solve_triangular(L, (P + T) / np.outer(scale, scale), lower=True)
        D = solve_triangular(L, D.T, lower=True).T
        fields["relative_operator_defect"] = np.linalg.norm(D, ord=2)
        P, T = P @ X, T @ X
    for name, defect in (("poloidal", P), ("toroidal", T), ("load", upper - k["upper_work"])):
        fields[name + "_change_V"] = R @ magnetic_span_step(H, defect)
    fields["solved_equation_change_V"] = R @ magnetic_span_step(H, H @ X + k["upper_work"])
    write_packet(
        output,
        fields,
        dict(
            scope=retained_balance.__doc__,
            step_sha256=km["sha256"],
            observer_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def trial_balance(
    output, step, equations, coordinates, observer, footprints, gram, rows, *, added_response=None
):
    """Measure held-out current work outside the solved space."""
    from ribbon_source_observer import ring_field_rows
    from scipy.linalg import eigh
    from shared_fac_coverage import source_pattern_map, trial_coordinates

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "span_coefficients",
            "upper_work",
            "magnetic_work",
            "drives",
        ],
    )
    C, grid = trial_coordinates(km, equations, pr, added_response)
    x, xm = read_arrays(coordinates, pr, keys=["replaced", "change"])
    o, om = read_arrays(observer, pr)
    _, fm = read_arrays(footprints, pr, keys=[])
    g, gm = read_arrays(
        gram,
        pr,
        keys=["poloidal_volume_gram", "toroidal_volume_gram", "poloidal_gram", "toroidal_gram"],
    )
    p, pm = read_arrays(rows, pr)
    assert (
        xm["geometry_sha256"]
        == km["geometry_sha256"]
        == gm["geometry_sha256"]
        == pm["geometry_sha256"]
    )
    assert (
        om["footprints_sha256"]
        == fm["sha256"]
        == pm["footprints_sha256"]
        == gm["footprints_sha256"]
    )
    assert gm["step_sha256"] == om["reference_step_sha256"] and grid == pm["grid_sha256"]
    assert (
        km["solution_sha256"] == pm["solution_sha256"]
        and km["sources_sha256"] == pm["sources_sha256"]
    )
    np.testing.assert_array_equal(o["drives"], k["drives"])
    old, fine = ring_field_rows(km, o, om)
    n = old.shape[-1]
    selected = source_pattern_map(C[:n], p["original_patterns"])
    P = p["original_work"] @ selected + p["fac_work"] @ C[n:]
    # Toroidal circulation and source work use the same weak load.
    # The poloidal perimeter is an independent observation, not work.
    unit = fm["voltage_unit"]
    flux = trial_flux_rows(C, x, old, fine)
    B = (P + flux[1] / unit)[1:]  # Never count the represented control.
    G = (g["poloidal_volume_gram"] + g["toroidal_volume_gram"])[1:, 1:]
    H = k["poloidal_work"] + k["toroidal_work"]
    # Orthogonally remove the solved current space from each test. Its
    # Gram is S. For zero applied closed-loop work the missing solution
    # must supply the defect on these tests after removing the part
    # already measured by the retained equations.
    scale = np.sqrt(H.diagonal())
    L = np.linalg.cholesky(H / np.outer(scale, scale))
    projection = solve_triangular(L, B.T / scale[:, None], lower=True)
    S = G - projection.T @ projection
    X = k["span_coefficients"][-1]
    r = B @ X
    h = H @ X + k["upper_work"]
    z = solve_triangular(L, h / scale[:, None], lower=True)
    residual_outside = r - projection.T @ z
    eig = eigh(S, G, eigvals_only=True)
    bounds = dict(unconditional_error_gram=projected_error_gram(G, r))
    if eig[0] > 0:
        bounds["conditional_error_gram"] = z.T @ z + projected_error_gram(S, residual_outside)
    write_packet(
        output,
        dict(
            heldout_gram=G,
            unresolved_gram=S,
            unresolved_fractions=eig,
            source_minus_volume_gram=(g["poloidal_gram"] + g["toroidal_gram"])[1:, 1:] - G,
            poloidal_work=P,
            poloidal_work_minus_perimeter_V=unit * P - flux[0],
            source_voltage_V=unit * r,
            loop_voltage_V=flux.sum(0)[1:] @ X,
            magnetic_work=k["magnetic_work"][-1],
            retained_residual=h,
            retained_error_gram=z.T @ z,
            fixed_drive=o["fixed_drive"],
            **bounds,
        ),
        dict(
            scope=trial_balance.__doc__,
            step_sha256=km["sha256"],
            footprints_sha256=fm["sha256"],
            positive_complement=bool(eig[0] > 0),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(required=True)
    q = modes.add_parser("original-poloidal-rows", help=original_poloidal_rows.__doc__)
    for key in ("output", "solution", "grid", "sources", "green", "raw", "equations", "mixtures"):
        q.add_argument(key, type=Path)
    q.add_argument("--quadrature", type=int, required=True)
    q.set_defaults(fn=original_poloidal_rows)
    for fn, args in (
        (poloidal, "output footprints grid field"),
        (toroidal, "output footprints step shells"),
        (balance, "output footprints step survey poloidal"),
        (source_rows, "output dual grid fine_field first initial_spectra"),
        (extend_source_rows, "output previous dual grid direction spectra"),
        (retained_balance, "output step equations coordinates observer"),
        (trial_balance, "output step equations coordinates observer footprints gram rows"),
        (project_footprints, "output footprints solution coordinates sources"),
        (projected_balance, "output tests step equations physical"),
        (check_forecast, "output forecast forecast_step measured_step ring"),
    ):
        sub = modes.add_parser(fn.__name__, help=fn.__doc__)
        for name in args.split():
            if fn is projected_balance and name == "physical":
                sub.add_argument(
                    name, type=Path, nargs="?", help="Optional independent field measurement."
                )
            else:
                sub.add_argument(name, type=Path)
        if fn is poloidal:
            sub.add_argument("--quadrature", type=int, required=True)
            sub.add_argument(
                "--keep-dual",
                action="store_true",
                help="Retain work on each physical Green source node.",
            )
        if fn is source_rows:
            sub.add_argument(
                "--by-degree",
                action="store_true",
                help="Retain signed work by spherical harmonic degree.",
            )
            sub.add_argument(
                "--search", dest="searches", action="append", nargs=2, type=Path, default=[]
            )
        if fn is trial_balance:
            sub.add_argument("--added-response", type=Path)
        if fn is retained_balance:
            sub.add_argument(
                "--extend", type=Path, nargs=2, metavar=("PARENT_EQUATIONS", "ADDED_CURRENTS")
            )
        if fn is project_footprints:
            sub.add_argument("--quadrature", type=int, default=16)
            sub.add_argument(
                "--geographic-traces",
                type=Path,
                help="Select named paths by ID and check both observers' actual footprints.",
            )
        if fn is toroidal:
            sub.add_argument("--interval", type=int, nargs=2, required=True)
            sub.add_argument("--sources", type=Path, help="Also measure these closed FAC fields.")
        if fn is balance:
            sub.add_argument("toroidal", type=Path, nargs="+")
        sub.set_defaults(fn=fn)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
