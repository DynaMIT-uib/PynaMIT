"""Test a common-field switch against every added closed FAC.

Keep the previous and new free magnetic rates fixed. Reconstruct their
summed sources and measure magnetic work on all charge-balanced apex
contrasts, not just the six FACs that were allowed to respond. These
closed test currents have exactly zero applied upper-gradient work.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_observation import nested_flux_rows
from apex_height_work import (
    height_profiles,
    height_shell_load,
    nested_switch_load,
    phase_indices,
    refinement_work_spectrum,
    unit_apex_lobes,
)
from experiments.igrf.closed_tube_currents import (
    _meridian_source_integrals,
    apex_prolongation,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from green_switch_iteration import _green_work
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_current_observation import periodic_flux_work
from scripts.tools.observe_coupled_fields import read_arrays


def poloidal_field(
    output, step, rates, fine_green, spectra, *, increment_energy=False, footprints=None
):
    """Rebuild the Green field from the summed FAC and sheet rates."""
    pr = {}
    keys = ["fine_coefficients"]
    if footprints is None:
        keys += ["span_coefficients", "poloidal_work"]
    k, km = read_arrays(step, pr, keys=keys)
    c, cm = read_arrays(
        rates, pr, keys=["radial_edges", "degree", "order", "source_radii", "offsets"]
    )
    g, gm = read_arrays(fine_green, pr, keys=["current_df", "source_radii"])
    assert gm["directions_sha256"] == km["sources_sha256"]
    assert gm["candidate_sha256"] == cm["sha256"]
    assert cm["solution_sha256"] == gm["solution_sha256"] == km["solution_sha256"]
    r, off = c["source_radii"], c["offsets"]
    np.testing.assert_array_equal(r, g["source_radii"])
    F = np.concatenate(k["fine_coefficients"][[0, -1]], axis=1)
    n = F.shape[1] // 2
    if increment_energy:
        # Reconstruct δJ itself. E(B_new) - E(B_old) also contains
        # mutual work, which large energy differences can mask.
        F[:, n:] -= F[:, :n]
    J = g.pop("current_df") @ F
    # For the observation, keep the released FACs separate from the
    # original currents and sheets; the energy uses their total field.
    if footprints is not None:
        original = np.empty_like(J)
    seen = []
    for part in sorted(spectra.glob("p*.npz")):
        b, bm = read_arrays(part, pr, keys=["intervals", "radii", "df", "degree", "order"])
        assert bm["switch_sha256"] == km["sha256"]
        assert bm["radial_sha256"] == cm["radial_sha256"]
        ix = b["intervals"]
        np.testing.assert_array_equal(ix, np.arange(ix[0], ix[-1] + 1))
        np.testing.assert_array_equal(b["degree"], c["degree"])
        np.testing.assert_array_equal(b["order"], c["order"])
        rows = slice(off[ix[0]], off[ix[-1] + 1])
        np.testing.assert_array_equal(b["radii"], r[rows])
        df = b["df"]
        if increment_energy:
            df[..., n:] -= df[..., :n]
        if footprints is None:
            J[rows] += df
        else:
            original[rows] = df
        seen.extend(ix)
    np.testing.assert_array_equal(seen, np.arange(len(off) - 1))
    if footprints is not None:
        from green_switch_iteration import flux_by_degree, green_perimeter_weights

        f, fm = read_arrays(footprints, pr, keys=["endpoints"])
        geo, _, _, gh = physical_current_sources(step.parent, pr)
        assert gh == fm["geometry_sha256"] == km["geometry_sha256"] and not increment_energy
        assert fm["solution_sha256"] == km["solution_sha256"]
        degree = int(max(c["degree"]))
        sh = SHBasis(degree, degree, legendre_method="scipy")
        np.testing.assert_array_equal(sh.n, c["degree"])
        np.testing.assert_array_equal(sh.m, c["order"])
        weights = green_perimeter_weights(
            geo, sh, f["endpoints"], c["radial_edges"], r, off, range(len(off) - 1)
        )
        flux = []
        for i, W in weights:
            rows = slice(off[i], off[i + 1])
            fields = np.stack((original[rows], J[rows]), axis=2)
            flux.append(flux_by_degree(sh.n, W, fields))
        flux = fm["voltage_unit"] * np.stack(flux)
        flux = flux.reshape(*flux.shape[:-1], 2, n)
        by_degree = flux.sum(axis=(0, 3))
        write_packet(
            output,
            dict(
                poloidal_V=by_degree.sum(axis=0),
                poloidal_by_degree_V=by_degree,
                source_interval_V=flux,
            ),
            dict(
                component="poloidal",
                step_sha256=km["sha256"],
                geometry_sha256=gh,
                footprints_sha256=fm["sha256"],
                source_interval_axes="interval, degree, ribbon, original/released FAC, previous/new rates, drive",
                provenance=pr,
            ),
            source=__file__,
        )
        return
    X = np.concatenate(k["span_coefficients"][[0, -1]], axis=1)
    if increment_energy:
        X[:, n:] -= X[:, :n]
    source, volume, dual = _green_work(
        c["radial_edges"], c["degree"], np.split(J, off[1:-1]), keep_dual=not increment_energy
    )
    fields = {} if increment_energy else dict(source_dual=dual, source_radii=r, offsets=off)
    write_packet(
        output,
        dict(
            **fields,
            degree=c["degree"],
            order=c["order"],
            source_work=source.sum(0),
            volume_work=volume.sum(0),
            solve_work=X.T @ k["poloidal_work"] @ X,
        ),
        dict(
            scope=poloidal_field.__doc__,
            component="poloidal",
            directions_sha256=km["sources_sha256"],
            candidate_sha256=cm["sha256"],
            states=["previous", "increment" if increment_energy else "new"],
            step_sha256=km["sha256"],
            solution_sha256=km["solution_sha256"],
            geometry_sha256=km["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_tests(output, solution, field, interval, quadrature=(10, 384), longitude_order=None):
    """Integrate the actual poloidal field on each traced test pair."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["current_orders"])
    b, bm = read_arrays(
        field, pr, keys=["offsets", "source_radii", "degree", "order", "source_dual"]
    )
    geo, _, _, gh = physical_current_sources(solution.parent, pr)
    assert gh == sm["geometry_sha256"] == bm["geometry_sha256"]
    assert sm["sha256"] == bm["solution_sha256"]
    coarse = np.asarray(sm["apex_edges"])
    edges, added, nearby, _ = height_profiles(coarse)
    order = int(max(s["current_orders"])) if longitude_order is None else longitude_order
    L = int(max(b["degree"]))
    sh = SHBasis(L, L, legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, b["degree"])
    np.testing.assert_array_equal(sh.m, b["order"])
    lo, hi = interval
    off = b["offsets"]
    if not 0 <= lo < hi < len(off):
        raise ValueError("Select a nonempty set of Green source intervals.")
    total = sum(
        periodic_flux_work(geo, sh, r, None, dual, order, *quadrature, 2, apex_edges=edges)
        for r, dual in zip(
            b["source_radii"][off[lo] : off[hi]], b["source_dual"][off[lo] : off[hi]], strict=True
        )
    )
    coarse_work, work = nested_flux_rows(
        total, apex_prolongation(coarse, edges), added, nearby, order
    )
    write_packet(
        output,
        dict(indices=np.arange(lo, hi), coarse_work=coarse_work, work=work),
        dict(
            scope=poloidal_tests.__doc__,
            component="poloidal",
            longitude_test_order=order,
            test_quadrature=list(quadrature),
            count=len(off) - 1,
            field_sha256=bm["sha256"],
            step_sha256=bm["step_sha256"],
            geometry_sha256=gh,
            provenance=pr,
        ),
        source=__file__,
    )


def toroidal_tests(
    output,
    solution,
    step,
    sources,
    shells,
    interval,
    test_order=None,
    field_panels=None,
    footprint_path=None,
    footprints=None,
    longitude_order=None,
):
    """Test a summed field on smooth FACs or physical footprints.

    Changing the shell field mesh holds all physical rates fixed.
    It does not re-solve the upper boundary or the current equations.
    """
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from regular_cap_enrichment import parent_cap_sources
    from shell_current import shell_current_source
    from surface_form import poisson_inverse

    pr = {}
    folder = solution.parent
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    keys = ["old_physical_currents", "fine_coefficients"]
    k, km = read_arrays(step, pr, keys=keys if footprint_path is None else keys + ["paths"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    b, bm = read_arrays(shells, pr, keys=["radii", "weights"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert km["sources_sha256"] == ym["sha256"] and km["radial_sha256"] == bm["sha256"]
    assert parent["sha256"] == sm["baseline_sha256"] and km["geometry_sha256"] == gh
    rule = list(km["rule"])
    if field_panels is not None:
        rule[0] = field_panels
    _, field_order, _, q = rule
    test_q = q if test_order is None else test_order
    coarse = np.asarray(parent["coarse_edges"])
    old, _, _, old_density = height_profiles(coarse)
    np.testing.assert_array_equal(old, sm["apex_edges"])
    fine, added, _, contrasts = height_profiles(old)
    np.testing.assert_array_equal(fine, y["apex_edges"])
    states = [0, -1] if footprint_path is None else [-1]
    old_rate = np.concatenate(k["old_physical_currents"][states], axis=1)
    fac = y["fine_currents"] @ np.concatenate(k["fine_coefficients"][states], axis=1)
    idx = s["old_indices"]
    inherited = np.zeros((idx[-1] + 1, old_rate.shape[1]))
    inherited[idx] = old_rate[: len(idx)]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, parent["order"])
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    nlon = parent["longitude_count"]
    dv = 2 * np.pi / nlon
    angular = cell_fourier_moments(dv * np.arange(nlon), dv, field_order, 0)[:, :, 0]
    source_order = (fac.shape[1] - 1) // 2

    # One longitude return, the original U_i-w, and the extra local
    # contrasts. The uniform phase of the first source cannot inject
    # net charge; omit it when writing the physical test rows.
    def test_densities(u):
        base = unit_apex_lobes(u, old)
        base[:, 1:] -= base[:, :1]
        return np.column_stack((base, contrasts(u)))

    observing = footprint_path is not None or footprints is not None
    if not observing:
        # The rate still uses its original FACs. Widen only the
        # independent closed-current tests of the resulting field.
        test_m = source_order if longitude_order is None else longitude_order
        phases, norm = phase_indices(test_m, field_order)
        work = np.zeros((old_rate.shape[1], 1 + len(fac), len(phases)))
        energy = np.zeros((len(work), len(work)))
    else:
        if longitude_order is not None:
            raise ValueError("Use either the complete footprint or periodic test currents.")
        from closed_footprint_work import footprint_work_by_order, toroidal_test_load

        if footprints is None:
            t, tm = read_arrays(
                folder / "bisected-apex-poloidal-traces-20261126.npz",
                pr,
                keys=["paths", "endpoints"],
            )
            assert tm["geometry_sha256"] == gh and footprint_path in k["paths"]
            ends = t["endpoints"][t["paths"].tolist().index(footprint_path)]
        else:
            t, tm = read_arrays(footprints, pr, keys=["endpoints"])
            assert tm["geometry_sha256"] == gh and tm["solution_sha256"] == sm["sha256"]
            ends = t["endpoints"].reshape(-1, 4)
        moments = np.stack(
            [
                cell_fourier_moments(np.array([v]), half_width, field_order, 0)[0, :, 0]
                for _, v, _, half_width in ends
            ]
        )
        by_order = np.zeros((field_order + 1, len(ends) // 2, old_rate.shape[1]))
    lo, hi = interval
    if not 0 <= lo < hi <= len(b["radii"]):
        raise ValueError("Select a nonempty set of physical shells.")
    for r, dr in zip(b["radii"][lo:hi], b["weights"][lo:hi], strict=True):
        if observing and r >= np.max(ends[:, 0] + ends[:, 2]):
            continue  # This footprint does not reach the shell.
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        J = nested_switch_load(
            src,
            r,
            q,
            tubes,
            cap,
            coarse,
            old,
            old_density,
            angular,
            parent["column_cell"],
            idx,
            inherited,
            old_rate,
            sm["old_count"],
            parent["order"],
            source_order,
        )
        J += height_shell_load(
            form,
            r,
            fine,
            lambda u: spline_meridional_transport(u, 0, fine, 0)[1],
            source_order,
            q,
            fac,
        )
        psi = poisson_inverse(form, rtol=1e-11)[0](J)
        if observing:
            test = toroidal_test_load(form, r, ends, moments, test_q)
            by_order += dr * footprint_work_by_order(test, psi)
            continue
        # One integral per apex profile. Fourier orthogonality selects
        # the matching field phase, even for a finer field basis.
        radial = _meridian_source_integrals(form, r, test_densities, test_q, fine[1:-1])
        work += dr * np.einsum("qi,qmd,m->dim", radial, psi[:, phases], norm, optimize=True)
        energy += dr * (J.reshape(-1, len(work)).T @ psi.reshape(-1, len(work)))
    if not observing:
        result = dict(
            coarse_work=work[:, : -len(added)].reshape(len(work), -1)[:, 1:],
            work=work[:, -len(added) :].reshape(len(work), -1),
            energy=energy,
        )
    elif footprints is None:
        result = dict(footprint_band_V=sm["voltage_unit"] * by_order[:, 0])
    else:
        # Preserve the angular spectrum so a narrow circuit can be
        # compared at the same cutoff as the smooth current tests.
        spectrum = sm["voltage_unit"] * by_order.reshape(field_order + 1, len(ends) // 2, 2, -1)
        result = dict(toroidal_V=spectrum.sum(axis=0), toroidal_by_order_V=spectrum)
    write_packet(
        output,
        dict(indices=np.arange(lo, hi), **result),
        dict(
            scope=toroidal_tests.__doc__,
            component="toroidal",
            longitude_test_order=None if observing else test_m,
            test_quadrature=[test_q],
            count=len(b["radii"]),
            step_sha256=km["sha256"],
            geometry_sha256=gh,
            rule=rule,
            radial_sha256=bm["sha256"],
            footprint_path=footprint_path,
            footprints_sha256=tm["sha256"] if footprints is not None else None,
            provenance=pr,
        ),
        source=__file__,
    )


def balance(output, solution, step, sources, geographic, field, parts, *, toroidal_parts=None):
    """Separate old-current relaxation from finer FAC imbalance."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    k, km = read_arrays(
        step, pr, keys=["span_coefficients", "toroidal_work", "fine_toroidal_action", "drives"]
    )
    y, ym = read_arrays(sources, pr, keys=["contrast_currents"])
    o, om = read_arrays(geographic, pr, keys=["fixed_drive", "drives"])
    b, bm = read_arrays(field, pr, keys=["source_work", "volume_work", "solve_work"])
    assert km["solution_sha256"] == sm["sha256"] and km["sources_sha256"] == ym["sha256"]
    assert om["step_sha256"] == bm["step_sha256"] == km["sha256"]
    np.testing.assert_array_equal(o["drives"], k["drives"])
    work = {}
    t_energy = 0
    for prefix, component in (("p", "poloidal"), ("s", "toroidal")):
        seen = []
        total = 0
        count = None
        directory = (
            toroidal_parts if component == "toroidal" and toroidal_parts is not None else parts
        )
        for part in sorted(directory.glob(prefix + "*.npz")):
            a, am = read_arrays(part, pr)
            assert am["component"] == component and am["step_sha256"] == km["sha256"]
            if component == "poloidal":
                assert am["field_sha256"] == bm["sha256"]
            elif am["rule"] != km["rule"]:
                raise ValueError("A replay of the solved energy must use the solved shell field.")
            if count is not None and count != am["count"]:
                raise ValueError("All parts must use the same radial rule.")
            count = am["count"]
            seen.extend(a["indices"])
            total += a["work"]
            if component == "toroidal":
                t_energy += a["energy"]
        if count is None or seen != list(range(count)):
            raise ValueError(f"The {component} tests must cover the whole gap once.")
        work[component] = total
    residual = work["poloidal"] + work["toroidal"]
    coarse = np.asarray(sm["apex_edges"])
    n = len(k["drives"].T)
    order = (y["contrast_currents"].shape[1] - 1) // 2
    spectra = []
    for W in np.split(residual, 2):
        edges, gram = refinement_work_spectrum(coarse, order, W)
        spectra.append(gram)
    spectra = np.stack(spectra)
    drives = np.column_stack((np.eye(n), o["fixed_drive"]))
    by_order = np.einsum("id,tcmij,jd->tdm", drives, spectra, drives, optimize=True)
    selected = y["contrast_currents"].reshape(-1, y["contrast_currents"].shape[-1])
    X = np.concatenate(k["span_coefficients"][[0, -1]], axis=1)
    # Each longitude-mean cubic integrates to 2π in du dv. Give the
    # two opposing lobes unit total current before converting to volts.
    mean = np.stack((work["poloidal"], work["toroidal"])).reshape(2, 2, n, -1, 2 * order + 1)
    mean_V = mean[..., 0].transpose(1, 0, 3, 2) * (sm["voltage_unit"] / (2 * np.pi))
    write_packet(
        output,
        dict(
            poloidal=work["poloidal"],
            toroidal=work["toroidal"],
            before=residual[:n],
            after=residual[n:],
            mean_pair_component_V=mean_V,
            norm=np.sqrt(by_order.sum(axis=-1)),
            squared_norm_by_order=by_order,
            apex_edges=edges,
            work_gram_by_cell_and_order=spectra,
            selected_equations=selected.T @ residual.T,
            selected_toroidal_replay=selected.T @ work["toroidal"].T
            - k["fine_toroidal_action"] @ X,
            toroidal_energy_replay=t_energy - X.T @ k["toroidal_work"] @ X,
            poloidal_energy_replay=b["source_work"] - b["solve_work"],
            poloidal_volume_replay=b["volume_work"] - b["solve_work"],
            fixed_drive=o["fixed_drive"],
            drives=k["drives"],
        ),
        dict(
            scope=__doc__,
            step_sha256=km["sha256"],
            geometry_sha256=km["geometry_sha256"],
            states=["previous free rates", "new free rates"],
            mean_pair_axes=["state", "poloidal or toroidal", "apex contrast", "drive"],
            norm="dual of L2(du dv) of charge-balanced FAC density",
            provenance=pr,
        ),
        source=__file__,
    )


def original_spectra(x, xm, response, initial, searches, provenance):
    """Identify the original currents in each stored spectrum."""
    v, vm = read_arrays(response, provenance, keys=["equation_direction"])
    initial_currents = np.column_stack((x["equation_candidate"], v["equation_direction"]))
    banks = [
        (
            initial_currents,
            initial,
            "old_df",
            dict(candidate_sha256=xm["sha256"], response_sha256=vm["sha256"]),
        )
    ]
    for direction, directory in searches:
        w, wm = read_arrays(direction, provenance, keys=["equation_direction"])
        banks.append(
            (
                w["equation_direction"],
                directory,
                "direction_df",
                dict(direction_sha256=wm["sha256"], radial_sha256=xm["radial_sha256"]),
            )
        )
    return banks


def source_pattern_map(currents, stored):
    """Match original currents; purely added FACs have no old source."""
    weights = np.zeros((stored.shape[1], currents.shape[1]))
    for j, original in enumerate(currents.T):
        if original.any():
            match = np.flatnonzero((stored == original[:, None]).all(axis=0))
            if len(match) != 1:
                raise ValueError(
                    "Every nonzero original source needs exactly one spectral record."
                )
            weights[match.item(), j] = 1
    return weights


def radial_spectra(directory, key, radii, expected, provenance):
    """Read all source intervals in order on the physical nodes."""
    i = 0
    for path in sorted(directory.glob("p*.npz")):
        p, pm = read_arrays(path, provenance, keys=["radii", key])
        assert all(pm[k] == sha for k, sha in expected.items())
        j = i + len(p["radii"])
        np.testing.assert_array_equal(p["radii"], radii[i:j])
        yield slice(i, j), p[key]
        i = j
    if i != len(radii):
        raise ValueError("Each physical source must cover all Green nodes.")


def source_work_rows(dual, spectra, count):
    """Pair Green test fields with physical current spectra."""
    work = np.zeros((dual.shape[-1], count))
    for rows, sources in spectra:
        work += dual[rows].reshape(-1, len(work)).T @ sources.reshape(-1, count)
    return work


def trial_coordinates(step, equations, provenance, added_response=None):
    """Read the trial currents without waiting for new field tests.

    The parent trial plus its new original-current patterns specifies
    the same sources as the eventual audit, but not their residuals.
    """
    a, am = read_arrays(equations, provenance, keys=["current_coordinates"])
    C = a["current_coordinates"]
    if added_response is None:
        # A source-side solve keeps its actual trial coordinates; an
        # independent equation audit names the step it measured.
        assert am["sha256"] == step["sha256"] or am["step_sha256"] == step["sha256"]
    else:
        w, wm = read_arrays(added_response, provenance, keys=["equation_direction"])
        assert wm["sha256"] == step["response_sha256"] and am["step_sha256"] == step["step_sha256"]
        if wm["step_sha256"] == am["step_sha256"]:
            assert wm["equations_sha256"] == am["sha256"]
        else:
            # The new direction was integrated on another trial.
            # Retain this solve's parent currents, not that trial's.
            assert wm["step_sha256"] == step["response_selection_step_sha256"]
            assert wm["candidate_sha256"] == am["candidate_sha256"]
        W = w["equation_direction"]
        C = np.column_stack((C, np.pad(W, ((0, len(C) - len(W)), (0, 0)))))
    return C, am["candidate_sha256"]


def retained_poloidal_work(k, step, W, green, grid_hash, parent_sources, provenance):
    """Pair new currents with measured and source-only parent fields."""
    from green_switch_iteration import _signed_work

    base, grid, *banks = parent_sources
    if not banks or len(banks) % 2:
        raise ValueError("Supply one current packet per source directory.")
    g, gm = read_arrays(grid, provenance, keys=["source_radii"])
    a, am = read_arrays(base, provenance, keys=["poloidal_current_action", "current_coordinates"])
    assert am["candidate_sha256"] == gm["sha256"] == grid_hash
    np.testing.assert_array_equal(g["source_radii"], green["source_radii"])
    if "current_coordinates" in k:
        C = k["current_coordinates"]
    else:
        # Before the first source-only extension the trial was saved
        # as its base equations and one block of added currents.
        C, _ = trial_coordinates(step, base, provenance, banks[0])
    count = a["current_coordinates"].shape[1]
    np.testing.assert_array_equal(C[:, :count], a["current_coordinates"])
    np.testing.assert_array_equal(C[len(W) :, count:], 0)
    pieces = [_signed_work(W.T, a["poloidal_current_action"][: len(W)])]
    for packet, directory in zip(banks[::2], banks[1::2], strict=True):
        w, wm = read_arrays(packet, provenance, keys=["equation_direction"])
        size = w["equation_direction"].shape[1]
        np.testing.assert_array_equal(C[: len(W), count : count + size], w["equation_direction"])
        expected = dict(direction_sha256=wm["sha256"], radial_sha256=gm["radial_sha256"])
        spectra = radial_spectra(
            directory, "direction_df", g["source_radii"], expected, provenance
        )
        pieces.append(source_work_rows(green["source_dual"], spectra, size))
        count += size
    if count != C.shape[1]:
        raise ValueError("The source spectra must cover every remaining parent current.")
    return C, np.column_stack(pieces)


def sum_source_spectra(
    output,
    step,
    equations,
    rates,
    response,
    initial_spectra,
    searches,
    check=None,
    added_response=None,
):
    """Sum the original source fields without retracing their lines.

    With --check, compare both solutions and their difference with a
    fresh transform of the summed currents; save only the error and
    reference norms. The fine FACs are added in poloidal_field.
    """
    pr = {}
    k, km = read_arrays(step, pr, keys=["span_coefficients"])
    C, candidate = trial_coordinates(km, equations, pr, added_response)
    x, xm = read_arrays(
        rates, pr, keys=["equation_candidate", "source_radii", "offsets", "degree", "order"]
    )
    banks = original_spectra(x, xm, response, initial_spectra, searches, pr)
    assert candidate == xm["sha256"]
    nold = len(x["equation_candidate"])
    W = source_pattern_map(C[:nold], np.column_stack([b[0] for b in banks]))
    W = W @ np.concatenate(k["span_coefficients"][[0, -1]], axis=1)
    r, ell = x["source_radii"], x["degree"]
    J = np.zeros((len(r), len(ell), W.shape[1]))
    start = 0
    for patterns, directory, key, expected in banks:
        stop = start + patterns.shape[1]
        for rows, spectrum in radial_spectra(directory, key, r, expected, pr):
            J[rows] += spectrum @ W[start:stop]
        start = stop
    meta = dict(
        scope=sum_source_spectra.__doc__,
        switch_sha256=km["sha256"],
        radial_sha256=xm["radial_sha256"],
        provenance=pr,
    )
    if check is None:
        data = dict(
            df=J, degree=ell, order=x["order"], radii=r, intervals=np.arange(len(x["offsets"]) - 1)
        )
    else:
        n = J.shape[-1] // 2
        err, ref = [], []
        expected = dict(switch_sha256=km["sha256"], radial_sha256=xm["radial_sha256"])
        for rows, direct in radial_spectra(check, "df", r, expected, pr):
            represented = J[rows]
            # Test the small change as well as the two large fields.
            for sample, norms in ((represented - direct, err), (direct, ref)):
                norm = np.linalg.norm(sample, axis=(0, 1))
                change = np.linalg.norm(sample[..., n:] - sample[..., :n], axis=(0, 1))
                norms.append(np.column_stack((norm[:n], norm[n:], change)))
        data = dict(error_norm=err, direct_norm=ref)
        meta["axes"] = ["radial packet", "drive", "previous, new, increment"]
    write_packet(output, data, meta, source=__file__)


def source_side_switch(
    output,
    step,
    equations,
    sources,
    green,
    rates,
    response,
    coordinates,
    initial_spectra,
    searches,
    shells,
    selection_equations=None,
    retained_green=None,
):
    """Re-solve by pairing the stored sources with the new Green field.

    Use no newly tested original-current rows for the poloidal cross
    terms. This checks the reciprocal assembly independently on the
    same physical nodes. The toroidal part uses the same shell solve.
    """
    from current_krylov import physical_directions
    from green_switch_iteration import _signed_work, magnetic_span_step
    from scipy.linalg import block_diag
    from shared_switch_work import fac_selection_step, integrated_shells

    pr = {}
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "poloidal_work",
            "toroidal_work",
            "upper_work",
            "span_coefficients",
            "drives",
            "old_physical_currents",
        ]
        + (["paths", "basis_poloidal_V", "basis_toroidal_V"] if retained_green else []),
    )
    # A controlled comparison keeps the same selected FACs. The field
    # mesh or the space of induced original currents can change.
    fixed = ["current_coordinates", "applied", "poloidal_current_action"]
    a, am = read_arrays(equations, pr, keys=fixed if selection_equations else fixed[:1])
    band_test, ym = read_arrays(sources, pr, keys=["work_on_parent_V"] if retained_green else [])
    g, gm = read_arrays(
        green,
        pr,
        keys=["source_work", "source_radii", "source_dual"]
        + (["paths", "perimeter_work"] if retained_green else []),
    )
    x, xm = read_arrays(rates, pr, keys=["equation_candidate", "source_radii"])
    banks = original_spectra(x, xm, response, initial_spectra, searches, pr)
    coords, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    if am["sha256"] == km["sha256"] and selection_equations is None:
        selection_sha = km["sha256"]  # current coordinates from the parent solve itself
    else:
        assert am["step_sha256"] == km["sha256"]
        selection_sha = fac_selection_step(
            a, am, selection_equations, len(x["equation_candidate"]), pr
        )
    assert ym["step_sha256"] == selection_sha
    assert gm["directions_sha256"] == ym["sha256"] and gm["candidate_sha256"] == xm["sha256"]
    assert cm["geometry_sha256"] == km["geometry_sha256"]
    r = x["source_radii"]
    np.testing.assert_array_equal(r, g["source_radii"])
    gp = g["source_work"].sum(0)
    if retained_green is None:
        # The source packet contains both old and newly added FACs.
        assert ym["retained_FACs_sha256"] == km["sources_sha256"]
        nf = ym["retained_FAC_count"]
        dual = np.ascontiguousarray(g.pop("source_dual")[..., nf:])
        fac_cross, self_work = gp[:nf, nf:], gp[nf:, nf:]
    else:
        # A new longitude band has separate return sheets. Pair its
        # Green dual with the retained FAC spectra on the same nodes.
        old, om = read_arrays(retained_green, pr, keys=["current_df", "source_radii"])
        assert (
            om["directions_sha256"] == km["sources_sha256"]
            and om["candidate_sha256"] == xm["sha256"]
        )
        assert gm["step_sha256"] == km["sha256"] and gm["geometry_sha256"] == km["geometry_sha256"]
        np.testing.assert_array_equal(old["source_radii"], r)
        J = old.pop("current_df")
        nf = J.shape[-1]
        dual = g.pop("source_dual")
        fac_cross = J.reshape(-1, nf).T @ dual.reshape(-1, dual.shape[-1])
        self_work = gp
    na = dual.shape[-1]

    work = []
    for patterns, directory, key, expected in banks:
        count = patterns.shape[1]
        spectra = radial_spectra(directory, key, r, expected, pr)
        work.append(source_work_rows(dual, spectra, count).T)
    nold = len(x["equation_candidate"])
    C = a["current_coordinates"]
    p_cross = C[nold:].T @ fac_cross
    p_cross += source_pattern_map(C[:nold], np.column_stack([b[0] for b in banks])).T @ np.vstack(
        work
    )
    t, rule = integrated_shells(shells, km["preparation_sha256"], pr, response_hash=ym["sha256"])
    if rule[:2] != (km["rule"], km["radial_sha256"]):
        raise ValueError("Use the same magnetic field in both cross-work assemblies.")
    t_cross = _signed_work(
        C.T, np.vstack((t["old_current_action"], t["fine_current_action"][:nf]))
    )
    P = np.block([[k["poloidal_work"], p_cross], [p_cross.T, self_work]])
    T = np.block([[k["toroidal_work"], t_cross], [t_cross.T, t["work"]]])
    H = P + T
    upper = np.pad(k["upper_work"], ((0, na), (0, 0)))
    x0 = k["span_coefficients"][-1]
    X = np.stack((np.pad(x0, ((0, na), (0, 0))), magnetic_span_step(H, upper)))
    old = np.stack(
        [
            k["old_physical_currents"][-1] + physical_directions(C[:nold] @ (u[:-na] - x0), coords)
            for u in X
        ]
    )
    fac = np.stack([np.vstack((C[nold:] @ u[:-na], u[-na:])) for u in X])
    if retained_green is None:
        fac_fields, extra_meta = dict(fine_coefficients=fac), {}
    else:
        np.testing.assert_array_equal(g["paths"], k["paths"])
        unit = ym["voltage_unit"]
        RP = np.column_stack((k["basis_poloidal_V"], unit * g["perimeter_work"]))
        RT = np.column_stack((k["basis_toroidal_V"], unit * t["perimeter_work"]))
        fac_fields = dict(
            retained_fac_coefficients=fac[:, :nf],
            longitude_band_coefficients=fac[:, nf:],
            poloidal_work=P,
            toroidal_work=T,
            paths=k["paths"],
            basis_poloidal_V=RP,
            basis_toroidal_V=RT,
            native_poloidal_V=RP @ X,
            native_toroidal_V=RT @ X,
            reciprocal_parent_work_V=unit * np.stack((p_cross.T @ x0, t_cross.T @ x0)),
            independent_parent_work_V=band_test["work_on_parent_V"],
        )
        extra_meta = dict(retained_sources_sha256=km["sources_sha256"])
    write_packet(
        output,
        dict(
            drives=k["drives"],
            span_coefficients=X,
            old_physical_currents=old,
            **fac_fields,
            current_coordinates=block_diag(C, np.eye(na)),
            poloidal_cross_work=p_cross,
            toroidal_cross_work=t_cross,
            upper_work=upper,
            magnetic_work=X.swapaxes(-1, -2) @ H @ X,
            projected_equations=upper + H @ X,
        ),
        dict(
            scope=source_side_switch.__doc__,
            geometry_sha256=km["geometry_sha256"],
            solution_sha256=km["solution_sha256"],
            sources_sha256=ym["sha256"],
            candidate_sha256=xm["sha256"],
            radial_sha256=km["radial_sha256"],
            preparation_sha256=km["preparation_sha256"],
            step_sha256=km["sha256"],
            selection_step_sha256=selection_sha,
            **extra_meta,
            trial_order=["previous free solution", "free solve from physical source spectra"],
            rule=km["rule"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("sum-sources", help=sum_source_spectra.__doc__)
    for key in ("output", "step", "equations", "rates", "response", "initial_spectra"):
        p.add_argument(key, type=Path)
    p.add_argument("--search", dest="searches", action="append", type=Path, nargs=2, default=[])
    p.add_argument(
        "--check", type=Path, help="Directly integrated source packets for these rates."
    )
    p.add_argument(
        "--added-response", type=Path, help="Append these patterns to their parent trial."
    )
    p.set_defaults(function=sum_source_spectra)
    p = sub.add_parser("source-side-switch", help=source_side_switch.__doc__)
    for key in (
        "output",
        "step",
        "equations",
        "sources",
        "green",
        "rates",
        "response",
        "coordinates",
        "initial_spectra",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("--search", dest="searches", action="append", type=Path, nargs=2, default=[])
    p.add_argument("--shells", type=Path, nargs="+", required=True)
    p.add_argument(
        "--retained-green",
        type=Path,
        help="Retained FAC spectra when adding a separate longitude band.",
    )
    p.add_argument(
        "--selection-equations",
        type=Path,
        help="Keep the same FACs when refining the toroidal field or the induced currents.",
    )
    p.set_defaults(function=source_side_switch)
    for mode, fn, keys in (
        ("field", poloidal_field, "output step rates fine_green spectra"),
        ("poloidal", poloidal_tests, "output solution field"),
        ("toroidal", toroidal_tests, "output solution step sources shells"),
        ("balance", balance, "output solution step sources geographic field parts"),
    ):
        p = sub.add_parser(mode, help=fn.__doc__)
        for key in keys.split():
            p.add_argument(key, type=Path)
        if mode == "field":
            observation = p.add_mutually_exclusive_group()
            observation.add_argument(
                "--footprints",
                type=Path,
                help="Measure these finite circuit fluxes instead of energy.",
            )
            observation.add_argument(
                "--increment-energy",
                action="store_true",
                help="Measure self and mutual work of the change before forming any energies.",
            )
        if mode in ("poloidal", "toroidal"):
            p.add_argument("--interval", type=int, nargs=2, required=True)
            p.add_argument(
                "--longitude-order",
                type=int,
                help="Largest Fourier order of the closed test currents; does not change the field.",
            )
        if mode == "poloidal":
            p.add_argument(
                "--quadrature", type=int, nargs=2, default=(10, 384), metavar=("Q", "NV")
            )
        if mode == "toroidal":
            observation = p.add_mutually_exclusive_group()
            observation.add_argument(
                "--footprints",
                type=Path,
                help="Measure both rates on this set of finite circuits.",
            )
            observation.add_argument(
                "--footprint-path",
                type=int,
                help="Test the last free rates on this physical circuit by longitude order.",
            )
            p.add_argument(
                "--test-order", type=int, help="Meridional quadrature for the current tests."
            )
            p.add_argument(
                "--field-panels",
                type=int,
                help="Change only the shell field mesh; keep the measured rates.",
            )
        if mode == "balance":
            p.add_argument(
                "--toroidal-parts",
                type=Path,
                help="Reuse identical shells when refining only poloidal testing.",
            )
        p.set_defaults(function=fn)
    args = vars(parser.parse_args())
    args.pop("function")(**args)
