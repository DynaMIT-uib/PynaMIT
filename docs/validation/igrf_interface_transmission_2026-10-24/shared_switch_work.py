"""Re-solve the IGRF switch using one magnetic field for all currents.

Retain the measured FAC and sheet current patterns, including their
signed cancellations, and add the new closed FACs. The upper drive
does no direct work on a closed FAC. Reconstruct the summed current
*before* computing each field. A circuit measures the resulting
flux; it never defines a current amplitude or an energy term.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from current_krylov import read_search_history, retained_sources
from extend_longitude_potentials import write_packet
from green_switch_iteration import (
    _direction_sources,
    _green_work,
    _signed_work,
    magnetic_span_step,
)
from scripts.tools.observe_coupled_fields import read_arrays


def prepare(output, solution, step, rates, response, sources, green, initial_spectra, searches):
    """Integrate the poloidal field of the combined current sources."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    k, km = read_arrays(
        step,
        pr,
        keys=[
            "paths",
            "drives",
            "poloidal_work",
            "basis_poloidal_V",
            "upper_work",
            "span_coefficients",
        ],
    )
    x, xm = read_arrays(
        rates,
        pr,
        keys=[
            "physical_candidate",
            "source_radii",
            "offsets",
            "radial_edges",
            "degree",
            "order",
            "drives",
        ],
    )
    v, vm = read_arrays(response, pr, keys=["physical_direction"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges", "drives"])
    p, pm = read_arrays(
        green, pr, keys=["source_radii", "current_df", "source_work", "perimeter_work", "paths"]
    )
    assert sm["sha256"] == km["solution_sha256"] == ym["solution_sha256"] == pm["solution_sha256"]
    assert xm["sha256"] == km["candidate_sha256"] == ym["candidate_sha256"]
    assert vm["sha256"] == km["response_sha256"] and ym["sha256"] == pm["directions_sha256"]
    assert km["directions_sha256"] == ym["retained_FACs_sha256"]
    for a in (x, y):
        np.testing.assert_array_equal(a["drives"], k["drives"])
    np.testing.assert_array_equal(k["paths"], p["paths"])
    np.testing.assert_array_equal(p["source_radii"], x["source_radii"])
    blocks, hashes = read_search_history([s[0] for s in searches], km, ["physical_direction"], pr)

    # The old part of Z is V. Its *total* source is V+Y. Pure new FACs
    # carry no old current and do not introduce a new boundary drive.
    old = retained_sources(
        x["physical_candidate"], v["physical_direction"], [b["physical_direction"] for b in blocks]
    )
    n = ym["retained_FAC_count"]
    nf = y["fine_currents"].shape[-1]
    na, size = nf - n, old.shape[1]
    assert n == len(k["drives"].T) and size == len(k["upper_work"])
    old = np.pad(old, ((0, 0), (0, na)))
    fine = np.zeros((nf, size + na))
    fine[:n, 3 * n : 4 * n] = np.eye(n)
    fine[n:, size:] = np.eye(na)
    upper = np.pad(k["upper_work"], ((0, na), (0, 0)))

    # Recompute even the retained Gram from the saved *sources*, not
    # from the dual of one increment of a previously corrected field.
    rr, off = x["source_radii"], x["offsets"]
    J = np.empty((len(rr), len(x["degree"]), len(upper)))
    seen = []
    for path in sorted(initial_spectra.glob("p*.npz")):
        b, bm = read_arrays(path, pr, keys=["old_df", "indices", "radii"])
        assert bm["response_sha256"] == vm["sha256"] and bm["candidate_sha256"] == xm["sha256"]
        ix = b["indices"]
        lo, hi = off[ix[0]], off[ix[-1] + 1]
        np.testing.assert_array_equal(ix, np.arange(ix[0], ix[-1] + 1))
        np.testing.assert_array_equal(b["radii"], rr[lo:hi])
        J[lo:hi, :, : 3 * n] = b["old_df"]
        seen.extend(ix)
    np.testing.assert_array_equal(seen, np.arange(len(off) - 1))
    J[:, :, 3 * n : 4 * n] = J[:, :, 2 * n : 3 * n] + p["current_df"][:, :, :n]
    col = 4 * n
    for (_, directory), block, sha in zip(searches, blocks, hashes, strict=True):
        fields = _direction_sources(
            sorted(directory.glob("p*.npz")), x, xm["radial_sha256"], sha, pr
        )
        stop = col + block["physical_direction"].shape[-1]
        for lo, hi, field in zip(off[:-1], off[1:], fields, strict=True):
            J[lo:hi, :, col:stop] = field
        col = stop
    assert col == size
    J[:, :, size:] = p.pop("current_df")[:, :, n:]
    P, volume, _ = _green_work(
        x["radial_edges"], x["degree"], np.split(J, off[1:-1]), keep_dual=False
    )
    P, V = P.sum(0), volume.sum(0)
    # Isolate the previously retained pure FAC as Z minus V.
    pure = np.zeros((len(upper), nf))
    pure[2 * n : 3 * n, :n] = -np.eye(n)
    pure[3 * n : 4 * n, :n] = np.eye(n)
    pure[size:, n:] = np.eye(na)
    write_packet(
        output,
        dict(
            old_sources=old,
            fine_source_coefficients=fine,
            upper_work=upper,
            poloidal_work=P,
            volume_poloidal_work=V,
            retained_poloidal_replay=P[:size, :size] - k["poloidal_work"],
            fine_poloidal_replay=pure.T @ P @ pure - p["source_work"].sum(0),
            basis_poloidal_V=np.column_stack(
                (k["basis_poloidal_V"], sm["voltage_unit"] * p["perimeter_work"][:, n:])
            ),
            old_rates_in_trial=np.pad(k["span_coefficients"][-1], ((0, na), (0, 0))),
            paths=k["paths"],
            drives=k["drives"],
        ),
        dict(
            scope=prepare.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            step_sha256=km["sha256"],
            sources_sha256=ym["sha256"],
            retained_patterns=size,
            current_order=(y["fine_currents"].shape[1] - 1) // 2,
            provenance=pr,
        ),
        source=__file__,
    )


def common_radial_rule(output, step, native, green_grid, physical, sector, *, panel_order):
    """Integrate on the union of Green panels and traced FAC knots."""
    from experiments.igrf.toroidal_energy import gap_shell_quadrature

    pr = {}
    _, sm = read_arrays(step, pr, keys=[])
    n, nm = read_arrays(native, pr, keys=["radii", "weights"])
    g, gm = read_arrays(green_grid, pr, keys=["radial_edges"])
    p, pm = read_arrays(physical, pr, keys=["apex_edges"])
    s, em = read_arrays(sector, pr, keys=["apex_edges"])
    assert em["sha256"] == sm["sources_sha256"] and em["step_sha256"] == sm["parent_sha256"]
    assert (
        pm["sha256"] == em["sources_sha256"]
        and gm["sha256"] == em["candidate_sha256"] == pm["candidate_sha256"]
    )
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (nm, gm, pm, em))
    # Native shell panels are a subset of the Green panels. Check
    # their integrated widths; do not create almost coincident edges
    # from round-off in a cumulative sum.
    starts = np.r_[0, np.flatnonzero(np.diff(n["radii"]) > 0) + 1]
    edges = g["radial_edges"]
    recovered = edges[0] + np.r_[0, np.cumsum(np.add.reduceat(n["weights"], starts))]
    np.testing.assert_allclose(
        edges[abs(recovered[:, None] - edges).argmin(axis=1)], recovered, rtol=0, atol=2e-14
    )
    edges = np.unique(np.r_[edges, p["apex_edges"], s["apex_edges"]])
    r, dr = gap_shell_quadrature(96, apex_edges=edges, min_panel_order=panel_order)
    offsets = np.r_[0, np.flatnonzero(np.diff(r) > 0) + 1, len(r)]
    np.testing.assert_allclose(
        np.add.reduceat(dr, offsets[:-1]), np.diff(edges), rtol=2e-13, atol=0
    )
    write_packet(
        output,
        dict(radii=r, weights=dr, radial_edges=edges, offsets=offsets),
        dict(
            scope=common_radial_rule.__doc__,
            native_sha256=nm["sha256"],
            step_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            radial_order=96,
            min_panel_order=panel_order,
            provenance=pr,
        ),
        source=__file__,
    )


def shell_work(form, load, circuit):
    """Pair the Poisson field with currents, gradients and loops."""
    from closed_shell_energy_bounds import shell_gram
    from surface_form import poisson_inverse

    psi = poisson_inverse(form, rtol=1e-11)[0](load)
    n = psi.shape[-1]
    field = psi.reshape(-1, n)
    volume = np.zeros((n, n))
    for lo in range(0, len(form.q), 32):
        rings = slice(lo, lo + 32)
        volume += shell_gram(form.weights[rings], form.gradient(psi, rings=rings))
    return psi, load.reshape(-1, n).T @ field, volume, circuit.reshape(len(field), -1).T @ field


def toroidal(
    output,
    solution,
    sources,
    preparation,
    reference,
    interval,
    rule,
    response=None,
    added_facs=None,
    free_rates=None,
    rate_mixtures=None,
    footprints=None,
    test_order=None,
    source_work_floor=False,
    closed_test_work=None,
):
    """Use one shell field for all volume and sheet currents."""
    from apex_height_work import (
        angular_band_factors,
        current_work_rows,
        height_profiles,
        height_shell_load,
        nested_switch_load,
        unit_apex_lobes,
    )
    from apex_patch_work import parent_and_cell_load
    from closed_footprint_work import toroidal_test_load
    from experiments.igrf.closed_tube_currents import spline_meridional_transport
    from grazing_current_trials import full_trial
    from green_apex_refinement import added_fac_columns
    from localized_cap_currents import CapFootprints, cell_fourier_moments
    from longitude_current_shell_work import physical_current_sources
    from regular_cap_enrichment import parent_cap_sources
    from shell_current import shell_current_source
    from surface_form import poisson_source_work_floor

    pr = {}
    if source_work_floor and (rate_mixtures is None or footprints or test_order is not None):
        raise ValueError(
            "The energy bound takes physical source columns, not circuit observations."
        )
    if closed_test_work is not None and (
        rate_mixtures is None or not footprints or source_work_floor
    ):
        raise ValueError(
            "A frozen closed-current test needs solved mixtures and their traced circuits."
        )
    folder = solution.parent
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    y, ym = read_arrays(sources, pr, keys=["fine_currents", "apex_edges"])
    a, am = read_arrays(preparation, pr, keys=["paths", "old_sources", "fine_source_coefficients"])
    b, bm = read_arrays(reference, pr, keys=["radii", "weights"])
    _, parent = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
    coord, _ = read_arrays(
        Path(parent["difference_work"]["coordinates"]),
        pr,
        keys=["replaced", "change", "old_indices"],
    )
    traces, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(meta["geometry_sha256"] == gh for meta in (am, sm, ym, bm, tm))
    assert am["solution_sha256"] == sm["sha256"] == ym["solution_sha256"]
    if response is None and added_facs is None and free_rates is None and rate_mixtures is None:
        assert am["sources_sha256"] == ym["sha256"]
    assert tm["solution_sha256"] == sm["baseline_sha256"] == parent["sha256"]
    np.testing.assert_array_equal(s["old_indices"], coord["old_indices"])
    if rule[1] < am["current_order"] or rule[2] <= 2 * rule[1]:
        raise ValueError("Resolve every current phase and distinguish both real Fourier phases.")
    start, stop = interval
    if not 0 <= start < stop <= len(b["radii"]):
        raise ValueError("Choose a nonempty part of the physical radial rule.")
    _, m, _, q = rule
    low = parent["order"]
    idx = s["old_indices"]
    old = a["old_sources"]
    Y = a["fine_source_coefficients"]
    response_meta = {}
    band = None
    if response is not None:
        w, wm = read_arrays(response, pr, keys=["physical_direction"])
        # A current pattern follows the same traced lines on every
        # magnetic field mesh. Only its reconstructed field changes.
        assert wm["preparation_sha256"] == am["sha256"] and wm["sources_sha256"] == ym["sha256"]
        old = w["physical_direction"]
        # Only original currents readjust, but every FAC in the present
        # solve tests the field, including FACs added after preparation.
        Y = np.zeros((y["fine_currents"].shape[-1], old.shape[1]))
        response_meta["response_sha256"] = wm["sha256"]
    elif added_facs is not None:
        # The added closed lines have no original source or upper load.
        # Solve for their fields, testing both old and added FACs.
        expanded, em = read_arrays(added_facs, pr)
        if "signed_order" in expanded:
            # A previously untested periodic band has its own longitude
            # return. The old FACs still test its field with zero drive.
            assert em["geometry_sha256"] == gh and em["solution_sha256"] == sm["sha256"]
            np.testing.assert_array_equal(expanded["apex_edges"], y["apex_edges"])
            signed = expanded["signed_order"]
            first, last = int(signed[0]), int(-signed[-1])
            orders = np.arange(first, last + 1)
            np.testing.assert_array_equal(signed, np.column_stack((orders, -orders)).ravel())
            if first != am["current_order"] + 1 or last > m:
                raise ValueError(
                    "The added FAC band must follow the old order and fit the shell field."
                )
            band = np.vstack((expanded["longitude_return"][None], expanded["meridional_return"]))
            Y = np.zeros((y["fine_currents"].shape[-1], band.shape[-1]))
        else:
            # Preparation fixes the geometry, not the current count.
            columns = added_fac_columns(y, ym, expanded, em)
            assert expanded["fine_currents"].shape[1] == 2 * am["current_order"] + 1
            y = expanded
            size = y["fine_currents"].shape[-1]
            Y = np.eye(size)[:, columns]
        old = np.zeros((len(old), Y.shape[1]))
        response_meta["response_sha256"] = em["sha256"]
    elif free_rates is not None or rate_mixtures is not None:
        # Use either the final free state or explicitly chosen physical
        # source columns. Both fields retain every FAC and sheet.
        path = free_rates if free_rates is not None else rate_mixtures
        k, km = read_arrays(path, pr, keys=["old_physical_currents", "fine_coefficients"])
        assert km["preparation_sha256"] == am["sha256"] and km["sources_sha256"] == ym["sha256"]
        assert km["solution_sha256"] == sm["sha256"]
        # Physical amplitudes are not fields sampled on a shell mesh.
        # They can be integrated on an explicitly identified refinement
        # of the solve's rule without changing a current or its drive.
        if km["radial_sha256"] not in (bm["sha256"], bm.get("native_sha256")):
            raise ValueError("Use the solved radial rule or a refinement of that rule.")
        old, Y = k["old_physical_currents"], k["fine_coefficients"]
        if free_rates is not None:
            old, Y = old[-1], Y[-1]
        response_meta["response_sha256"] = km["sha256"]
    if closed_test_work is not None:
        from green_switch_iteration import _signed_work

        test, test_meta = read_arrays(closed_test_work[0], pr)
        solved, solve_meta = read_arrays(closed_test_work[1], pr, keys=["coefficients"])
        assert km["sha256"] == solve_meta["mixtures_sha256"] and test_meta["geometry_sha256"] == gh
        rate = solved["coefficients"][:, -1:]
        old, Y = _signed_work(old, rate), _signed_work(Y, rate)
        # Each meridional redistribution is one unit lobe minus the
        # longitude-return profile. Retain its signed Fourier phases.
        A, w = test["meridional_facs"], test["longitude_return"]
        coeff = np.concatenate((-A.sum(axis=0, keepdims=True), A))
        coeff[0, 1:] += w
        if len(w) // 2 > m:
            raise ValueError("The toroidal field must contain every test longitude phase.")
        test_edges = test["apex_edges"]
        measured = np.zeros((stop - start, *A.shape[-2:]))
    source_order = am["current_order"]
    inherited = np.zeros((idx[-1] + 1, old.shape[1]))
    inherited[idx] = old[: len(idx)]
    R, at = coord["change"], coord["replaced"]
    mixed = np.zeros((idx[-1] + 1, len(at)))
    mixed[idx] = R[: len(idx)]
    coarse = np.asarray(parent["coarse_edges"])
    edges, _, _, density = height_profiles(coarse)
    np.testing.assert_array_equal(edges, sm["apex_edges"])
    taps = y["apex_edges"]
    full, _ = parent_cap_sources(folder, geo, native, pr)
    cap, cfg = full_trial(folder, low)
    cap = CapFootprints(
        geo, cap.patches[: -len(cfg["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    count = parent["longitude_count"]
    dv = 2 * np.pi / count
    angular = cell_fourier_moments(dv * np.arange(count), dv, m, 0)[:, :, 0]
    cell = parent["column_cell"]
    ends = traces["endpoints"][[traces["paths"].tolist().index(i) for i in a["paths"]]].reshape(
        -1, 4
    )
    test_q = q if test_order is None else test_order
    if footprints:
        held_out, hashes, units = [], [], []
        for path in footprints:
            f, fm = read_arrays(path, pr, keys=["endpoints"])
            assert fm["geometry_sha256"] == gh and fm["solution_sha256"] == sm["sha256"]
            # Each bank starts with the known control; observe only
            # the held-out sites, in their original geometry order.
            held_out.append(f["endpoints"][1:])
            hashes.append(fm["sha256"])
            units.append(fm["voltage_unit"])
        if len(set(units)) != 1:
            raise ValueError("Use one physical voltage unit for the ribbon observations.")
        ends = np.concatenate(held_out).reshape(-1, 4)
        response_meta.update(footprints_sha256=hashes, voltage_unit=units[0])
        if closed_test_work is not None:
            assert (
                hashes == solve_meta["footprints_sha256"]
                and hashes[0] == test_meta["footprints_sha256"]
            )
            assert (
                units[0] == test_meta["voltage_unit"]
                and bm["sha256"] == km["toroidal_rule_sha256"]
            )
            np.testing.assert_array_equal(held_out[0], test["endpoints"])
    phases = np.stack(
        [cell_fourier_moments(np.array([v]), width, m, 0)[0, :, 0] for _, v, _, width in ends]
    )
    n = old.shape[1]
    work = np.zeros((n, n))
    volume = np.zeros_like(work)
    loop = np.zeros((len(ends) // 2, n))
    old_action = np.zeros_like(old)
    fine_action = np.zeros((len(Y), n))
    original_replay = np.zeros_like(work)
    shell_errors = []
    metric_ranges = []
    for i in range(start, stop):
        r, dw = b["radii"][i], b["weights"][i]
        src = shell_current_source(geo, full, r, rule)
        form = src.form
        extra = height_shell_load(
            form,
            r,
            taps,
            lambda u: spline_meridional_transport(u, 0, taps, 0)[1],
            source_order,
            q,
            y["fine_currents"],
        )
        if band is not None:
            radial, phases_band = angular_band_factors(form, r, taps, first, last, q)
            J = np.zeros((*form.shape, n))
            J[:, phases_band] = np.pi * np.einsum("qi,imf->qmf", radial, band, optimize=True)
        elif added_facs is not None:
            J = extra[..., columns]
        else:
            J = nested_switch_load(
                src,
                r,
                q,
                tubes,
                cap,
                coarse,
                edges,
                density,
                angular,
                cell,
                idx,
                inherited,
                old,
                sm["old_count"],
                low,
                source_order,
            )
            if response is None:
                J += extra @ Y
        if source_work_floor:
            floor, ratio = poisson_source_work_floor(form, J)
            work += dw * floor
            metric_ranges.append([ratio.min(), ratio.max()])
            print(f"Shell {i}, r={r:.6f}, maximum metric ratio {ratio.max():.4f}", flush=True)
            del J
            continue
        psi, T, V, L = shell_work(form, J, toroidal_test_load(form, r, ends, phases, test_q))
        work += dw * T
        volume += dw * V
        loop += dw * L
        if closed_test_work is not None:
            loads = height_shell_load(
                form,
                r,
                test_edges,
                lambda u: unit_apex_lobes(u, test_edges),
                len(w) // 2,
                q,
                coeff,
            )
            measured[i - start] = dw * (psi.reshape(1, -1) @ loads.reshape(psi.size, -1)).reshape(
                A.shape[-2:]
            )
            continue
        # Test every physical source, not only the thirty trial columns.
        rows = current_work_rows(
            src,
            psi,
            r,
            q,
            tubes,
            cap,
            coarse,
            edges,
            density,
            angular,
            cell,
            idx,
            added_orders=(low + 1, source_order),
        )
        fy = extra.reshape(-1, len(Y)).T @ psi.reshape(-1, n)
        if band is None:
            direct = old.T @ rows + Y.T @ fy
        else:
            tests = np.pi * np.einsum("qi,qmf->imf", radial, psi[:, phases_band], optimize=True)
            direct = np.einsum("imk,imf->kf", band, tests)
        original_replay += dw * (direct - T)
        # Pair each compensated cell with its *combined* physical load;
        # do not subtract already contracted, nearly cancelling rows.
        mixed_load = parent_and_cell_load(
            src, r, q, tubes, cap, coarse, low, mixed, angular, cell, R[len(idx) :]
        )
        rows[at] = mixed_load.reshape(-1, len(at)).T @ psi.reshape(-1, n)
        old_action += dw * rows
        fine_action += dw * fy
        shell_errors.append(np.linalg.norm(V - T) / np.linalg.norm(T))
        print(
            f"Common toroidal field: shell {i}, r={r:.6f}, work/volume difference {shell_errors[-1]:.3g}",
            flush=True,
        )
    if closed_test_work is not None:
        write_packet(
            output,
            dict(
                indices=np.arange(start, stop),
                projected_V=units[0] * measured,
                physical_V=units[0] * loop[:, 0],
                work=work,
                volume_work=volume,
            ),
            dict(
                scope="Independent traced voltage and projected closed FAC work on one frozen current rate.",
                component="toroidal",
                projected_sha256=test_meta["sha256"],
                solved_sha256=solve_meta["sha256"],
                panel_count=len(b["radii"]),
                rule=list(rule),
                radial_sha256=bm["sha256"],
                provenance=pr,
            ),
            source=__file__,
        )
        return
    if source_work_floor:
        write_packet(
            output,
            dict(
                indices=np.arange(start, stop),
                toroidal_work_floor=work,
                metric_range=metric_ranges,
            ),
            dict(
                scope=poisson_source_work_floor.__doc__,
                geometry_sha256=gh,
                preparation_sha256=am["sha256"],
                rule=list(rule),
                radial_sha256=bm["sha256"],
                total_shells=len(b["radii"]),
                **response_meta,
                provenance=pr,
            ),
            source=__file__,
        )
        return
    write_packet(
        output,
        dict(
            indices=np.arange(start, stop),
            work=work,
            volume_work=volume,
            perimeter_work=loop,
            old_current_action=old_action,
            fine_current_action=fine_action,
            physical_source_replay=original_replay,
            per_shell_relative_energy_error=shell_errors,
        ),
        dict(
            scope=toroidal.__doc__,
            geometry_sha256=gh,
            preparation_sha256=am["sha256"],
            rule=list(rule),
            radial_sha256=bm["sha256"],
            total_shells=len(b["radii"]),
            perimeter_quadrature=test_q,
            **response_meta,
            provenance=pr,
        ),
        source=__file__,
    )


def integrated_shells(parts, preparation_hash, pr, *, response_hash=None):
    """Sum the physical work and traces on one complete radial rule."""
    keys = (
        "work",
        "volume_work",
        "perimeter_work",
        "old_current_action",
        "fine_current_action",
        "physical_source_replay",
    )
    total = {}
    seen = []
    rule = None
    observer = None
    for path in parts:
        b, bm = read_arrays(path, pr)
        assert (
            bm["preparation_sha256"] == preparation_hash
            and bm.get("response_sha256") == response_hash
        )
        definition = (bm["rule"], bm["radial_sha256"], bm["total_shells"])
        if rule is not None and rule != definition:
            raise ValueError("All shells must use the same field and radial rule.")
        measured = (
            bm.get("footprints_sha256"),
            bm.get("perimeter_quadrature", bm["rule"][-1]),
            bm.get("voltage_unit"),
        )
        if observer is not None and observer != measured:
            raise ValueError(
                "All shells must observe the same oriented footprints and quadrature."
            )
        observer = measured
        rule = definition
        if not total:
            total = {key: b[key] for key in keys}
        else:
            for key in keys:
                total[key] += b[key]
        seen.extend(b["indices"])
    if rule is None or sorted(seen) != list(range(rule[2])):
        raise ValueError("Supply every radial shell exactly once before re-solving.")
    return total, rule


def fac_mode_work(output, modes, green, shell_sets, *, degrees):
    """Check the FAC magnetic cost against independent fields.

    For the same physical FAC amplitudes, compare the field before and
    after the original currents readjust. A true minimum is orthogonal
    to the field it removed. Neither test requires re-fitting a current.
    """
    from scipy.linalg import solve_triangular

    pr = {}
    m, mm = read_arrays(
        modes, pr, keys=["solved_poloidal", "solved_toroidal", "relative_fac_work"]
    )
    g, gm = read_arrays(green, pr, keys=["source_work", "volume_work"])
    assert gm["mixtures_sha256"] == mm["sha256"] and gm["geometry_sha256"] == mm["geometry_sha256"]
    L = np.asarray(degrees)
    if len(g["source_work"]) != gm["degree"] or not np.all((L >= 1) & (L <= gm["degree"])):
        raise ValueError("Supply included magnetic degrees; the expansion starts at one.")
    P, PV = (np.cumsum(g[key], axis=0)[L - 1] for key in ("source_work", "volume_work"))
    T, TV, rules = [], [], []
    for parts in shell_sets:
        t, (rule, radial, _) = integrated_shells(
            parts, mm["preparation_sha256"], pr, response_hash=mm["sha256"]
        )
        if rule[1:] != mm["rule"][1:] or radial != mm["radial_sha256"]:
            raise ValueError("Vary the field mesh, not the current, Fourier or radial rule.")
        rules.append(rule)
        T.append(t["work"])
        TV.append(t["volume_work"])
    # Use the volume field for the energy and orthogonality test. The
    # independently calculated source work remains a reciprocity check.
    H = PV[:, None] + np.asarray(TV)
    n = len(m["relative_fac_work"])
    diag = np.diagonal(H, axis1=-2, axis2=-1)
    cosines = np.empty((*H.shape[:2], n))
    for idx in np.ndindex(H.shape[:2]):
        A, B, C = H[idx][:n, :n], H[idx][n:, :n], H[idx][n:, n:]
        # The cross Gram of the new field and the removed field is B-C.
        # Whiten by their own energies; its singular values are cosines
        # independent of units and of how the three modes are mixed.
        new = np.linalg.cholesky((C + C.T) / 2)
        removed = np.linalg.cholesky((A + A.T + C + C.T) / 2 - B - B.T)
        cross = solve_triangular(new, B - C, lower=True)
        cosines[idx] = np.linalg.svd(
            solve_triangular(removed, cross.T, lower=True), compute_uv=False
        )
    write_packet(
        output,
        dict(
            degree=L,
            shell_rules=rules,
            poloidal=P,
            toroidal=T,
            poloidal_volume=PV,
            toroidal_volume=TV,
            poloidal_minus_solve=P - m["solved_poloidal"],
            toroidal_minus_solve=np.asarray(T) - m["solved_toroidal"],
            fixed_mode_energy_ratio=diag[..., n:] / diag[..., :n],
            stationarity_cosines=cosines,
        ),
        dict(scope=fac_mode_work.__doc__, modes_sha256=mm["sha256"], provenance=pr),
        source=__file__,
    )


def toroidal_field_defect(output, step, equations, parts):
    """Change the meridional field resolution at fixed physical rates.

    For H=P+T and the solved rates X, the exact change in the trial's
    equation residual is (T_new - T_old) X. Compute T_new X from the
    field on every original and fine current, not a difference of
    total magnetic energies. No updated equilibrium is implied.
    """
    pr = {}
    k, km = read_arrays(step, pr)
    e, em = read_arrays(equations, pr, keys=["current_coordinates", "current_equation_residual"])
    assert em["step_sha256"] == km["sha256"]
    t, (rule, radial, _) = integrated_shells(
        parts, km["preparation_sha256"], pr, response_hash=km["sha256"]
    )
    if rule[1:] != km["rule"][1:] or radial != km["radial_sha256"]:
        raise ValueError("Change only the meridional field mesh on the same radial rule.")
    X = k["span_coefficients"][-1]
    old = np.vstack((k["old_toroidal_action"], k["fine_toroidal_action"])) @ X
    new = np.vstack((t["old_current_action"], t["fine_current_action"]))
    C = e["current_coordinates"]
    change = new - old
    write_packet(
        output,
        dict(
            drives=k["drives"],
            natural_equation_change=change,
            natural_equation_residual=e["current_equation_residual"][-1] + change,
            trial_equation_change=_signed_work(C.T, change),
            source_work=t["work"],
            volume_work=t["volume_work"],
            source_work_replay=_signed_work((C @ X).T, new) - t["work"],
            old_work=X.T @ k["toroidal_work"] @ X,
        ),
        dict(
            scope=toroidal_field_defect.__doc__,
            step_sha256=km["sha256"],
            solved_rule=km["rule"],
            measured_rule=rule,
            provenance=pr,
        ),
        source=__file__,
    )


def solve(output, solution, preparation, parts):
    """Re-solve both current spaces on the same magnetic field."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    a, am = read_arrays(preparation, pr)
    assert am["solution_sha256"] == sm["sha256"]
    P, V = a["poloidal_work"], a["volume_poloidal_work"]
    upper = a["upper_work"]
    n = len(P)
    t, rule = integrated_shells(parts, am["sha256"], pr)
    T, TV = t["work"], t["volume_work"]
    H = P + T
    HV = V + TV
    retained = am["retained_patterns"]
    trials = np.stack(
        (
            a["old_rates_in_trial"],
            np.pad(
                magnetic_span_step(H[:retained, :retained], upper[:retained]),
                ((0, n - retained), (0, 0)),
            ),
            magnetic_span_step(H, upper),
        )
    )
    last_volume = magnetic_span_step(HV, upper)
    unit = sm["voltage_unit"]
    tp = unit * t["perimeter_work"]
    pp = a["basis_poloidal_V"]
    energy_scale = np.sqrt(np.outer(H.diagonal(), H.diagonal()))
    write_packet(
        output,
        dict(
            drives=a["drives"],
            paths=a["paths"],
            upper_work=upper,
            span_coefficients=trials,
            old_physical_currents=a["old_sources"] @ trials,
            fine_coefficients=a["fine_source_coefficients"] @ trials,
            poloidal_work=P,
            toroidal_work=T,
            volume_poloidal_work=V,
            volume_toroidal_work=TV,
            basis_poloidal_V=pp,
            basis_toroidal_V=tp,
            native_poloidal_V=pp @ trials,
            native_toroidal_V=tp @ trials,
            physical_toroidal_work_replay=t["physical_source_replay"],
            old_toroidal_action=t["old_current_action"],
            fine_toroidal_action=t["fine_current_action"],
            projected_current_equations=upper + H @ trials,
            magnetic_work=trials.swapaxes(-1, -2) @ H @ trials,
            applied_work=-trials.swapaxes(-1, -2) @ upper,
            volume_solve_voltage_change_V=(pp + tp) @ (last_volume - trials[-1]),
            normalized_energy_eigenvalues=np.linalg.eigvalsh((H + H.T) / (2 * energy_scale)),
        ),
        dict(
            scope=solve.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            sources_sha256=am["sources_sha256"],
            preparation_sha256=am["sha256"],
            retained_step_sha256=am["step_sha256"],
            rule=rule[0],
            radial_sha256=rule[1],
            trial_order=[
                "unchanged rates from previous solve",
                "retained sources, re-solved",
                "all six FACs, re-solved",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_test_actions(parts, field_hash, replaced, intervals, pr):
    """Integrate the physical work on every original current."""
    seen = []
    total = None
    for path in parts:
        b, bm = read_arrays(path, pr, keys=["work", "replaced", "indices"])
        assert bm["field_sha256"] == field_hash and bm["component"] == "poloidal"
        np.testing.assert_array_equal(b["replaced"], replaced)
        if total is None:
            total = b["work"]
        else:
            total += b["work"]
        seen.extend(b["indices"])
    if sorted(seen) != list(range(intervals)):
        raise ValueError("Supply every poloidal source interval exactly once.")
    return total


def current_equations(output, step, retained, factor, rates, green, parts):
    """Test the switch on each original current and each finer FAC.

    For a pure finer FAC, reciprocity gives its work against each
    retained source from the independently measured old/new block.
    The old factor defines a common residual norm, not a bound on
    the solution in a different magnetic field.
    """
    pr = {}
    k, km = read_arrays(step, pr)
    old, om = read_arrays(
        retained, pr, keys=["poloidal_current_action", "current_coordinates", "applied", "drives"]
    )
    f, fm = read_arrays(factor, pr, keys=["factor", "scale", "replaced"])
    x, xm = read_arrays(rates, pr, keys=["offsets", "drives"])
    y, ym = read_arrays(green, pr, keys=["source_work"])
    assert km["solution_sha256"] == om["solution_sha256"] == fm["solution_sha256"]
    assert om["step_sha256"] == km["retained_step_sha256"]
    assert (
        ym["directions_sha256"] == km["sources_sha256"] and ym["candidate_sha256"] == xm["sha256"]
    )
    for a in (x, old):
        np.testing.assert_array_equal(a["drives"], k["drives"])

    nold, n = k["old_toroidal_action"].shape
    nf = len(k["fine_toroidal_action"])
    C0, retained_patterns = old["current_coordinates"], old["current_coordinates"].shape[1]
    extra = n - retained_patterns
    assert nf == len(C0) - nold + extra
    C = np.zeros((nold + nf, n))
    C[: len(C0), :retained_patterns] = C0
    C[len(C0) :, retained_patterns:] = np.eye(extra)
    G = poloidal_test_actions(parts, ym["sha256"], f["replaced"], len(x["offsets"]) - 1, pr)
    P = np.empty_like(C)
    P[:nold, :retained_patterns] = old["poloidal_current_action"][:nold]
    P[:nold, retained_patterns:] = G[:, nf - extra :]
    P[nold:] = _signed_work(G.T, C[:nold]) + y["source_work"].sum(axis=0) @ C[nold:]
    applied = np.pad(old["applied"], ((0, extra), (0, 0)))
    current_balance(output, k, km, C, P, applied, f, xm["sha256"], pr)


def current_balance(output, k, km, C, P, applied, f, candidate_hash, pr):
    """Compare the individual and projected current equations."""
    from coupled_apex_response import old_current_load_defects
    from scipy.linalg import solve_triangular

    nold = len(f["scale"])
    T = np.vstack((k["old_toroidal_action"], k["fine_toroidal_action"]))
    action = P + T
    residual = applied + action @ k["span_coefficients"]
    # Hold each physical FAC amplitude fixed in turn and allow all
    # pure-old trial patterns to respond. This separates a missing
    # response to the imposed drive from one to the new magnetic load.
    H = k["poloidal_work"] + k["toroidal_work"]
    contains_fine = C[nold:].any(axis=0)
    pure_old, mixed = np.flatnonzero(~contains_fine), np.flatnonzero(contains_fine)
    # Convert the mixed columns to unit amplitudes of the actual FACs.
    # Any old companion (V in Z = V+Y) can readjust with the old trial.
    F = C[nold:, mixed]
    d0, dy = old_current_load_defects(
        H[np.ix_(pure_old, pure_old)],
        k["upper_work"][pure_old],
        np.linalg.solve(F.T, H[np.ix_(pure_old, mixed)].T).T,
        action[:nold, pure_old],
        applied[:nold],
        np.linalg.solve(F.T, action[:nold, mixed].T).T,
    )
    conditional = np.column_stack((d0, dy))
    conditional_dual = solve_triangular(f["factor"], conditional / f["scale"][:, None], lower=True)
    held_amplitude = C[nold:] @ k["span_coefficients"][-1]
    force = solve_triangular(f["factor"], applied[:nold] / f["scale"][:, None], lower=True)
    dual = np.stack(
        [
            solve_triangular(f["factor"], r[:nold] / f["scale"][:, None], lower=True)
            for r in residual
        ]
    )
    write_packet(
        output,
        dict(
            drives=k["drives"],
            current_coordinates=C,
            poloidal_current_action=P,
            signed_current_action=action,
            applied=applied,
            current_equation_residual=residual,
            poloidal_replay=_signed_work(C.T, P) - k["poloidal_work"],
            toroidal_replay=_signed_work(C.T, T) - k["toroidal_work"],
            upper_work_replay=C.T @ applied - k["upper_work"],
            old_dual_residual_gram=dual.swapaxes(-1, -2) @ dual,
            old_dual_forcing_gram=force.T @ force,
            old_residual_for_unit_loads=conditional,
            old_dual_unit_load_gram=conditional_dual.T @ conditional_dual,
            old_load_decomposition_replay=d0 + dy @ held_amplitude - residual[-1, :nold],
        ),
        dict(
            scope=current_balance.__doc__,
            step_sha256=km["sha256"],
            trial_order=km["trial_order"],
            original_current_count=nold,
            candidate_sha256=candidate_hash,
            unit_load_order="original drives, then individual physical FAC amplitudes",
            provenance=pr,
        ),
        source=__file__,
    )


def extend_closed_work(retained, coordinates, action, added_action):
    """Extend a magnetic Gram by reciprocity, keeping individual rows.

    added_action tests each new field against all natural currents,
    including the new sources themselves. A retained trial can be a
    mixture of original and fine currents; use its full coordinates.
    """
    cross = _signed_work(coordinates.T, added_action[: len(coordinates)])
    self_work = added_action[len(coordinates) :]
    gram = np.block([[retained, cross], [cross.T, self_work]])
    equations = np.block([[action, added_action[: len(coordinates)]], [cross.T, self_work]])
    return gram, equations


def fac_selection_step(current, meta, selection_equations, original_count, provenance):
    """Keep the selected FACs fixed when changing the trial."""
    if selection_equations is None:
        return meta["step_sha256"]
    keys = ["current_coordinates", "applied", "poloidal_current_action"]
    selected, sm = read_arrays(selection_equations, provenance, keys=keys)
    assert sm["candidate_sha256"] == meta["candidate_sha256"]
    np.testing.assert_array_equal(current["applied"], selected["applied"])
    n = selected["current_coordinates"].shape[1]
    for name in ("current_coordinates", "poloidal_current_action"):
        np.testing.assert_array_equal(current[name][:, :n], selected[name])
    # The added columns may change original currents, not the FACs.
    np.testing.assert_array_equal(current["current_coordinates"][original_count:, n:], 0)
    return sm["step_sha256"]


def closed_fac_switch(
    output,
    tested_output,
    step,
    equations,
    sources,
    green,
    rates,
    factor,
    coordinates,
    balance,
    poloidal_parts,
    toroidal_parts,
    *,
    selection_equations=None,
):
    """Release new closed FACs and re-solve all retained amplitudes.

    Closed pairs have zero imposed voltage. Their mutual magnetic
    work supplies their coupling to the rest of the gap. The
    independent wider work audit is replayed only after the solve.
    """
    from current_krylov import physical_directions

    pr = {}
    k, km = read_arrays(step, pr)
    a, am = read_arrays(
        equations, pr, keys=["current_coordinates", "poloidal_current_action", "applied"]
    )
    y, ym = read_arrays(sources, pr, keys=["contrast_currents", "drives"])
    g, gm = read_arrays(green, pr, keys=["source_work", "volume_work", "perimeter_work", "paths"])
    x, xm = read_arrays(rates, pr, keys=["offsets"])
    f, fm = read_arrays(factor, pr, keys=["replaced", "factor", "scale"])
    coords, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    audit, bm = read_arrays(balance, pr, keys=["poloidal", "toroidal"])
    assert am["step_sha256"] == bm["step_sha256"] == km["sha256"]
    selected = fac_selection_step(a, am, selection_equations, len(f["scale"]), pr)
    assert ym["step_sha256"] == selected
    assert (
        ym["retained_FACs_sha256"] == km["sources_sha256"]
        and ym["sha256"] == gm["directions_sha256"]
    )
    assert gm["candidate_sha256"] == xm["sha256"] == am["candidate_sha256"]
    assert (
        fm["coordinates_sha256"] == cm["sha256"] and fm["solution_sha256"] == km["solution_sha256"]
    )
    np.testing.assert_array_equal(f["replaced"], coords["replaced"])
    np.testing.assert_array_equal(k["paths"], g["paths"])
    np.testing.assert_array_equal(k["drives"], y["drives"])
    t, rule = integrated_shells(
        toroidal_parts, km["preparation_sha256"], pr, response_hash=ym["sha256"]
    )
    if rule[:2] != (km["rule"], km["radial_sha256"]):
        raise ValueError("The added FACs must use the retained magnetic field and radial rule.")
    C = a["current_coordinates"]
    nold, nf = len(f["scale"]), ym["retained_FAC_count"]
    assert len(C) == nold + nf
    tested = poloidal_test_actions(
        poloidal_parts, gm["sha256"], f["replaced"], len(x["offsets"]) - 1, pr
    )
    gp = g["source_work"].sum(0)
    P, p_rows = extend_closed_work(
        k["poloidal_work"],
        C,
        a["poloidal_current_action"],
        np.vstack((tested[:, nf:], gp[:, nf:])),
    )
    T, t_rows = extend_closed_work(
        k["toroidal_work"],
        C,
        np.vstack((k["old_toroidal_action"], k["fine_toroidal_action"])),
        np.vstack((t["old_current_action"], t["fine_current_action"])),
    )
    H = P + T
    nret, na = C.shape[1], len(gp) - nf
    upper = np.pad(k["upper_work"], ((0, na), (0, 0)))
    previous = np.pad(k["span_coefficients"][-1], ((0, na), (0, 0)))
    X = np.stack((previous, magnetic_span_step(H, upper)))
    C = np.block([[C, np.zeros((len(C), na))], [np.zeros((na, nret)), np.eye(na)]])
    # Start from the saved physical rates; map only their increments.
    old = np.stack(
        [
            k["old_physical_currents"][-1] + physical_directions(C[:nold] @ (u - previous), coords)
            for u in X
        ]
    )
    unit = fm["voltage_unit"]
    pp = np.column_stack((k["basis_poloidal_V"], unit * g["perimeter_work"][:, nf:]))
    tp = np.column_stack((k["basis_toroidal_V"], unit * t["perimeter_work"]))
    Z = y["contrast_currents"][..., nf:].reshape(-1, na)
    nd = X.shape[-1]
    expected = np.stack([Z.T @ audit[component][-nd:].T for component in ("poloidal", "toroidal")])
    measured = np.stack([rows[-na:] @ previous for rows in (p_rows, t_rows)])
    # rows act on trial amplitudes. The two reconstructions are
    # independent: free-solution fields on all current pairs versus
    # pure-pair fields on the retained source and sheet coordinates.
    data = dict(
        paths=k["paths"],
        drives=k["drives"],
        span_coefficients=X,
        old_physical_currents=old,
        fine_coefficients=C[nold:] @ X,
        upper_work=upper,
        poloidal_work=P,
        toroidal_work=T,
        basis_poloidal_V=pp,
        basis_toroidal_V=tp,
        native_poloidal_V=pp @ X,
        native_toroidal_V=tp @ X,
        magnetic_work=X.swapaxes(-1, -2) @ H @ X,
        applied_work=-X.swapaxes(-1, -2) @ upper,
        projected_current_equations=upper + H @ X,
        old_toroidal_action=t_rows[:nold],
        fine_toroidal_action=t_rows[nold:],
        independent_FAC_work=expected,
        reciprocal_FAC_work=measured,
        poloidal_volume_difference=g["volume_work"].sum(0) - gp,
        toroidal_volume_difference=t["volume_work"] - t["work"],
        toroidal_source_replay=t["fine_current_action"][nf:] - t["work"],
    )
    meta = dict(
        scope=closed_fac_switch.__doc__,
        selection_step_sha256=selected,
        geometry_sha256=km["geometry_sha256"],
        solution_sha256=km["solution_sha256"],
        step_sha256=km["sha256"],
        sources_sha256=ym["sha256"],
        preparation_sha256=km["preparation_sha256"],
        rule=km["rule"],
        radial_sha256=km["radial_sha256"],
        trial_order=["previous free solution", "all amplitudes free with additional closed FACs"],
        provenance=pr.copy(),
    )
    write_packet(output, data, meta, source=__file__)
    pr[str(output.with_suffix(".npz"))] = meta["sha256"]
    applied = np.pad(a["applied"], ((0, na), (0, 0)))
    current_balance(tested_output, data, meta, C, p_rows, applied, f, xm["sha256"], pr)


def join_responses(
    output,
    tested_output,
    step,
    equations,
    other_step,
    other_equations,
    factor,
    coordinates,
    columns,
    *,
    fac_families=None,
):
    """Re-solve with current responses measured in another trial.

    A pure original-current pattern produces the same field before
    and after more FACs are made free. When the earlier trial lacks
    their test rows, use magnetic reciprocity on the new FAC columns;
    all other cross terms can be checked in both directions.
    """
    from current_krylov import physical_directions
    from green_apex_refinement import added_fac_columns

    pr = {}
    a, am = read_arrays(step, pr)
    b, bm = read_arrays(other_step, pr)
    keys = ["current_coordinates", "poloidal_current_action", "applied"]
    x, xm = read_arrays(equations, pr, keys=keys)
    y, ym = read_arrays(other_equations, pr, keys=keys)
    f, fm = read_arrays(factor, pr, keys=["scale", "factor", "replaced"])
    coords, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    assert xm["step_sha256"] == am["sha256"] and ym["step_sha256"] == bm["sha256"]
    field_definition = (
        "solution_sha256",
        "geometry_sha256",
        "sources_sha256",
        "preparation_sha256",
        "radial_sha256",
        "rule",
    )
    for key in field_definition:
        if key == "sources_sha256" and fac_families is not None:
            continue
        if am[key] != bm[key]:
            raise ValueError(
                "Both trials must use identical physical sources and magnetic fields."
            )
    assert xm["candidate_sha256"] == ym["candidate_sha256"]
    assert (
        fm["solution_sha256"] == am["solution_sha256"] and fm["coordinates_sha256"] == cm["sha256"]
    )
    np.testing.assert_array_equal(f["replaced"], coords["replaced"])
    nold = len(f["scale"])
    retained = len(y["applied"])
    C0 = x["current_coordinates"]
    fac_columns = np.array([], dtype=int)
    if fac_families is not None:
        (earlier, em), (present, pm) = (
            read_arrays(path, pr, keys=["apex_edges", "fine_currents"]) for path in fac_families
        )
        assert (em["sha256"], pm["sha256"]) == (bm["sources_sha256"], am["sources_sha256"])
        added_fac_columns(earlier, em, present, pm)
        assert (
            retained == nold + earlier["fine_currents"].shape[-1]
            and len(x["applied"]) == nold + present["fine_currents"].shape[-1]
        )
        new_fac = C0[retained:]
        fac_columns = np.flatnonzero(new_fac.any(axis=0))
        if len(fac_columns) != len(new_fac):
            raise ValueError("New FACs must have independently stored amplitudes.")
        np.testing.assert_array_equal(x["applied"][retained:], 0)
    np.testing.assert_array_equal(x["applied"][:retained], y["applied"])
    for key in ("paths", "drives"):
        np.testing.assert_array_equal(a[key], b[key])
    lo, hi = columns
    if not 0 <= lo < hi <= y["current_coordinates"].shape[1]:
        raise ValueError("Select a nonempty range of measured response columns.")
    take = slice(lo, hi)
    D = y["current_coordinates"][:, take]
    if D[nold:].any():
        raise ValueError("Append original-current responses; the FACs are already free.")
    C = np.column_stack((C0, np.pad(D, ((0, len(fac_columns)), (0, 0)))))
    data, actions = {}, {}
    for field in ("poloidal", "toroidal"):
        if field == "poloidal":
            left, right = x["poloidal_current_action"], y["poloidal_current_action"][:, take]
        else:
            left = np.vstack((a["old_toroidal_action"], a["fine_toroidal_action"]))
            right = np.vstack(
                (b["old_toroidal_action"][:, take], b["fine_toroidal_action"][:, take])
            )
        mutual = _signed_work(D[:nold].T, left[:nold])
        if len(fac_columns):
            # C0.T @ (H D) = (D.T @ H C0).T, separately for each field.
            # Subtract measured work before changing FAC coordinates.
            missing = mutual[:, fac_columns].T - _signed_work(C0[:retained, fac_columns].T, right)
            right = np.vstack((right, np.linalg.solve(new_fac[:, fac_columns].T, missing)))
        key = field + "_work"
        data[key] = np.block([[a[key], mutual.T], [mutual, b[key][take, take]]])
        data[field + "_mutual_replay"] = _signed_work(C0.T, right) - mutual.T
        actions[field] = np.column_stack((left, right))
        key = "basis_" + field + "_V"
        data[key] = np.column_stack((a[key], b[key][:, take]))

    H = data["poloidal_work"] + data["toroidal_work"]
    upper = np.vstack((a["upper_work"], b["upper_work"][take]))
    previous = np.pad(a["span_coefficients"][-1], ((0, hi - lo), (0, 0)))
    X = np.stack((previous, magnetic_span_step(H, upper)))
    old = np.stack(
        [
            a["old_physical_currents"][-1] + physical_directions(C[:nold] @ (v - previous), coords)
            for v in X
        ]
    )
    data.update(
        paths=a["paths"],
        drives=a["drives"],
        span_coefficients=X,
        old_physical_currents=old,
        fine_coefficients=C[nold:] @ X,
        upper_work=upper,
        old_toroidal_action=actions["toroidal"][:nold],
        fine_toroidal_action=actions["toroidal"][nold:],
        native_poloidal_V=data["basis_poloidal_V"] @ X,
        native_toroidal_V=data["basis_toroidal_V"] @ X,
        magnetic_work=X.swapaxes(-1, -2) @ H @ X,
        applied_work=-X.swapaxes(-1, -2) @ upper,
        projected_current_equations=upper + H @ X,
    )
    meta = {key: am[key] for key in field_definition}
    meta.update(
        scope=join_responses.__doc__,
        step_sha256=am["sha256"],
        other_step_sha256=bm["sha256"],
        columns=list(columns),
        reciprocal_FAC_columns=fac_columns.tolist(),
        trial_order=["previous equilibrium", "all measured responses free"],
        provenance=pr.copy(),
    )
    write_packet(output, data, meta, source=__file__)
    pr[str(output.with_suffix(".npz"))] = meta["sha256"]
    current_balance(
        tested_output,
        data,
        meta,
        C,
        actions["poloidal"],
        x["applied"],
        f,
        xm["candidate_sha256"],
        pr,
    )


def screened_switch(
    output, solution, preparation, step, equations, response, green, parts, *, parent_sources=None
):
    """Re-equilibrate the original currents and all free FACs together.

    The new patterns contain only original currents. Their mutual
    energy is the work of either source in the other's field. Keep
    measured columns, and pair any source-only extension against
    the new Green fields directly. All terms use the same field.
    """
    from current_krylov import physical_directions

    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    _, am = read_arrays(preparation, pr, keys=[])
    _, parent = read_arrays(solution.parent / "bisected-apex-switch-20261125.npz", pr, keys=[])
    assert parent["sha256"] == sm["baseline_sha256"]
    coord, cm = read_arrays(
        Path(parent["difference_work"]["coordinates"]), pr, keys=["change", "replaced"]
    )
    assert cm["geometry_sha256"] == sm["geometry_sha256"]
    k, km = read_arrays(step, pr)
    columns = ["poloidal_current_action", "signed_current_action", "current_coordinates"]
    keys = ["poloidal_rate_work"] if parent_sources is not None else columns
    f, fm = read_arrays(equations, pr, keys=["applied", *keys])
    w, wm = read_arrays(response, pr, keys=["equation_direction"])
    field = ["source_dual", "source_radii"] if parent_sources is not None else []
    p, pm = read_arrays(green, pr, keys=["work", "volume_work", "perimeter_work", "paths", *field])
    assert km["preparation_sha256"] == wm["preparation_sha256"] == am["sha256"]
    # The response field belongs to the original currents, but its
    # stored toroidal test rows belong to this particular FAC family.
    assert wm["sources_sha256"] == km["sources_sha256"]
    # The individual actions must belong to the field being solved.
    # The response sources and their Green field belong to each other;
    # they can be held fixed while the toroidal field is refined.
    assert km["sha256"] == fm["step_sha256"] and km["solution_sha256"] == sm["sha256"]
    assert pm["step_sha256"] == wm["step_sha256"] and pm["search_sha256"] == wm["sha256"]
    np.testing.assert_array_equal(p["paths"], k["paths"])
    t, rule = integrated_shells(parts, am["sha256"], pr, response_hash=wm["sha256"])
    if rule[:2] != (km["rule"], km["radial_sha256"]):
        raise ValueError("Reintegrate the response on exactly the retained magnetic field.")

    W = w["equation_direction"]
    nold, nw = W.shape
    Tcross = _signed_work(W.T, k["old_toroidal_action"])
    if parent_sources is None:
        C = f["current_coordinates"]
        Pcross = _signed_work(W.T, f["poloidal_current_action"][:nold])
        replay = dict(
            response_total_cross_replay=_signed_work(W.T, f["signed_current_action"][:nold])
            - Pcross
            - Tcross
        )
    else:
        from shared_fac_coverage import retained_poloidal_work

        assert pm["candidate_sha256"] == wm["candidate_sha256"]
        C, Pcross = retained_poloidal_work(k, km, W, p, pm["candidate_sha256"], parent_sources, pr)
        # Independent opposite pairing exists on the free parent
        # rates even when its individual magnetic columns do not.
        replay = dict(
            response_poloidal_cross_replay_on_rate=_signed_work(
                W.T, f["poloidal_rate_work"][:nold]
            )
            - Pcross @ k["span_coefficients"][-1]
        )
    reciprocal = _signed_work(C.T, np.vstack((t["old_current_action"], t["fine_current_action"])))
    P = np.block([[k["poloidal_work"], Pcross.T], [Pcross, p["work"]]])
    T = np.block([[k["toroidal_work"], Tcross.T], [Tcross, t["work"]]])
    H = P + T
    upper = np.vstack((k["upper_work"], _signed_work(W.T, f["applied"][:nold])))
    # A response can be selected on a different trial. Reconstruct
    # increments in the actual solved currents, not the search trial.
    old = np.column_stack((C[:nold], W))
    fine = np.pad(C[nold:], ((0, 0), (0, nw)))
    previous = np.pad(k["span_coefficients"][-1], ((0, nw), (0, 0)))
    # Isolate old-current readjustment from a change in FAC amplitude.
    # This conditional diagnostic is not a free magnetic equilibrium.
    has_fac = fine.any(axis=0)
    free, fixed = np.flatnonzero(~has_fac), np.flatnonzero(has_fac)
    held = previous.copy()
    held[free] = magnetic_span_step(
        H[np.ix_(free, free)], upper[free] + H[np.ix_(free, fixed)] @ held[fixed]
    )
    X = np.stack((previous, held, magnetic_span_step(H, upper)))
    pp = np.column_stack((k["basis_poloidal_V"], sm["voltage_unit"] * p["perimeter_work"]))
    tp = np.column_stack((k["basis_toroidal_V"], sm["voltage_unit"] * t["perimeter_work"]))
    scale = np.sqrt(np.outer(H.diagonal(), H.diagonal()))
    write_packet(
        output,
        dict(
            paths=k["paths"],
            drives=k["drives"],
            current_coordinates=np.vstack((old, fine)),
            span_coefficients=X,
            # Preserve the parent rates exactly; signed FAC and sheet
            # coefficients can cancel when the full state is rebuilt.
            old_physical_currents=np.stack(
                [
                    k["old_physical_currents"][-1] + physical_directions(old @ dx, coord)
                    for dx in X - previous
                ]
            ),
            fine_coefficients=fine @ X,
            upper_work=upper,
            poloidal_work=P,
            toroidal_work=T,
            basis_poloidal_V=pp,
            basis_toroidal_V=tp,
            native_poloidal_V=pp @ X,
            native_toroidal_V=tp @ X,
            magnetic_work=X.swapaxes(-1, -2) @ H @ X,
            applied_work=-X.swapaxes(-1, -2) @ upper,
            projected_current_equations=upper + H @ X,
            old_toroidal_action=np.column_stack(
                (k["old_toroidal_action"], t["old_current_action"])
            ),
            fine_toroidal_action=np.column_stack(
                (k["fine_toroidal_action"], t["fine_current_action"])
            ),
            response_poloidal_volume_difference=p["volume_work"] - p["work"],
            response_toroidal_volume_difference=t["volume_work"] - t["work"],
            response_toroidal_cross_replay=reciprocal.T - Tcross,
            **replay,
            normalized_energy_eigenvalues=np.linalg.eigvalsh((H + H.T) / (2 * scale)),
        ),
        dict(
            scope=screened_switch.__doc__,
            candidate_sha256=wm["candidate_sha256"],
            geometry_sha256=sm["geometry_sha256"],
            solution_sha256=sm["sha256"],
            sources_sha256=km["sources_sha256"],
            step_sha256=km["sha256"],
            response_sha256=wm["sha256"],
            response_selection_step_sha256=wm["step_sha256"],
            preparation_sha256=am["sha256"],
            rule=rule[0],
            radial_sha256=rule[1],
            trial_order=[
                "previous equilibrium",
                "FAC amplitudes held (diagnostic)",
                "all currents free",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


def write_rate_work(output, k, km, C, P, applied, grid_hash, field_hash, provenance, **checks):
    """Record each current's work at the free rate."""
    X = k["span_coefficients"][-1]
    T = np.vstack((k["old_toroidal_action"], k["fine_toroidal_action"])) @ X
    write_packet(
        output,
        dict(
            drives=k["drives"],
            applied=applied,
            current_equation_residual=(applied + P + T)[None],
            poloidal_rate_work=P,
            toroidal_rate_work=T,
            poloidal_replay=_signed_work(C.T, P) - k["poloidal_work"] @ X,
            toroidal_replay=_signed_work(C.T, T) - k["toroidal_work"] @ X,
            **checks,
        ),
        dict(
            scope=write_rate_work.__doc__,
            step_sha256=km["sha256"],
            candidate_sha256=grid_hash,
            original_current_count=len(k["old_toroidal_action"]),
            trial_order=["all currents free"],
            field_sha256=field_hash,
            provenance=provenance,
        ),
        source=__file__,
    )


def total_rate_equations(output, step, parent_work, field, fac_green, factor, parts):
    """Test both free rates on the summed fields of FACs and sheets.

    Integrate the old FACs and sheets on the curved lines; pair the
    extra FACs with the same Green field on the same source nodes.
    The previous rate independently checks the incremental assembly.
    """
    pr = {}
    k, km = read_arrays(step, pr)
    a, am = read_arrays(parent_work, pr, keys=["applied", "drives", "poloidal_rate_work"])
    p, pm = read_arrays(field, pr, keys=["source_dual", "source_radii", "offsets"])
    g, gm = read_arrays(fac_green, pr, keys=["source_radii", "current_df"])
    f, fm = read_arrays(factor, pr, keys=["replaced"])
    assert pm["step_sha256"] == km["sha256"] and am["step_sha256"] == km["step_sha256"]
    assert gm["directions_sha256"] == pm["directions_sha256"] == km["sources_sha256"]
    assert pm["candidate_sha256"] == gm["candidate_sha256"] == am["candidate_sha256"]
    assert fm["solution_sha256"] == km["solution_sha256"]
    assert pm["states"] == ["previous", "new"]
    np.testing.assert_array_equal(p["source_radii"], g["source_radii"])
    np.testing.assert_array_equal(a["drives"], k["drives"])
    old = poloidal_test_actions(parts, pm["sha256"], f["replaced"], len(p["offsets"]) - 1, pr)
    fine = np.einsum("rmi,rmj->ij", g["current_df"], p["source_dual"], optimize=True)
    previous, current = np.hsplit(np.vstack((old, fine)), 2)
    write_rate_work(
        output,
        k,
        km,
        k["current_coordinates"],
        current,
        a["applied"],
        pm["candidate_sha256"],
        pm["sha256"],
        pr,
        previous_poloidal_difference=previous - a["poloidal_rate_work"],
    )


def screened_equations(
    output, step, previous_equations, response, rates, fac_green, response_green, factor, parts
):
    """Test every current again using the newly reconstructed fields."""
    pr = {}
    k, km = read_arrays(step, pr)
    old, om = read_arrays(
        previous_equations, pr, keys=["poloidal_current_action", "current_coordinates", "applied"]
    )
    w, wm = read_arrays(response, pr, keys=["equation_direction"])
    x, xm = read_arrays(rates, pr, keys=["offsets"])
    y, ym = read_arrays(fac_green, pr, keys=["current_df", "source_radii"])
    p, pm = read_arrays(response_green, pr, keys=["source_dual", "source_radii"])
    rate_steps = pm.get("free_rate_steps_sha256", [])
    f, fm = read_arrays(
        factor, pr, keys=["replaced"] if rate_steps else ["factor", "scale", "replaced"]
    )
    assert km["response_sha256"] == pm["search_sha256"] == wm["sha256"]
    assert om["step_sha256"] == km["step_sha256"] and pm["step_sha256"] == wm["step_sha256"]
    assert (
        ym["directions_sha256"] == km["sources_sha256"]
        and fm["solution_sha256"] == km["solution_sha256"]
    )
    assert xm["sha256"] == ym["candidate_sha256"] == pm["candidate_sha256"]
    np.testing.assert_array_equal(p["source_radii"], y["source_radii"])
    W = w["equation_direction"]
    nf = y["current_df"].shape[-1]
    # The Green dual already contains the quadrature weights and the
    # transpose of the radial source interpolation. Pair at its nodes.
    dual = p["source_dual"]
    added = y["current_df"].reshape(-1, nf).T @ dual.reshape(-1, dual.shape[-1])
    all_old = poloidal_test_actions(parts, pm["sha256"], f["replaced"], len(x["offsets"]) - 1, pr)
    new_poloidal = np.vstack((all_old, added))
    C = np.column_stack((old["current_coordinates"], np.pad(W, ((0, nf), (0, 0)))))
    if rate_steps:
        # Test the actual free state. These fields are not the full
        # operator and cannot be used to select new unit-load responses.
        X = k["span_coefficients"][-1]
        nd = X.shape[1]
        i = rate_steps.index(km["sha256"])
        case = slice(i * nd, (i + 1) * nd)
        y, _ = read_arrays(response_green, pr, keys=["direction_coefficients"])
        np.testing.assert_array_equal(y["direction_coefficients"][:, case], X[-W.shape[1] :])
        P = old["poloidal_current_action"] @ X[: -W.shape[1]] + new_poloidal[:, case]
        write_rate_work(output, k, km, C, P, old["applied"], xm["sha256"], pm["sha256"], pr)
        return
    P = np.column_stack((old["poloidal_current_action"], new_poloidal))
    current_balance(output, k, km, C, P, old["applied"], f, xm["sha256"], pr)


def compare(output, preparation, observer, coarse, fine):
    """Separate current-space and magnetic-field changes.

    All differences use the same geographic circuit. Projecting the
    old currents' response to a new FAC is ordinary block elimination;
    neither the new current nor its screening is set by the circuit.
    """
    from scipy.linalg import eigvalsh

    pr = {}
    a, am = read_arrays(preparation, pr, keys=["old_sources", "fine_source_coefficients"])
    o, om = read_arrays(observer, pr)
    assert am["sources_sha256"] == om["sources_sha256"]
    rows = _signed_work(o["old_source_V"].sum(1), a["old_sources"])
    rows += o["fine_source_V"].sum(1) @ a["fine_source_coefficients"]
    spectra, direct, screening, volume, energies = [], [], [], [], []
    volts, checks, grams, rates, rules, steps = [], [], [], [], [], []
    cut = am["retained_patterns"]
    for path, measurement in (coarse, fine):
        k, km = read_arrays(path, pr)
        c, cm = read_arrays(measurement, pr)
        assert km["preparation_sha256"] == am["sha256"]
        assert cm["step_sha256"] == km["sha256"] and cm["observer_sha256"] == om["sha256"]
        np.testing.assert_array_equal(c["cases"], o["cases"])
        H = k["poloidal_work"] + k["toroidal_work"]
        Hvol = k["volume_poloidal_work"] + k["volume_toroidal_work"]
        x = k["span_coefficients"][1:]  # re-solved retained and enlarged trials
        S = magnetic_span_step(H[:cut, :cut], H[:cut, cut:])
        A = H[cut:, cut:] + H[cut:, :cut] @ S
        spectra.append(eigvalsh((A + A.T) / 2, H[cut:, cut:]))
        direct.append(rows[:, cut:] @ x[1, cut:])
        screening.append(rows[:, :cut] @ (S @ x[1, cut:]))
        delta = x[1] - x[0]
        energies.append(k["magnetic_work"][2] - k["magnetic_work"][1] - delta.T @ H @ delta)
        volume.append(rows @ (magnetic_span_step(Hvol, k["upper_work"]) - x[1]))
        volts.append(c["total_V"][1:])
        checks.append(rows @ x - c["total_V"][1:])
        grams.append(H)
        rates.append(x)
        rules.append(km["rule"])
        steps.append(km["sha256"])
    if not (rules[0][0] < rules[1][0] and rules[0][1:] == rules[1][1:]):
        raise ValueError("Change only the meridional field resolution between solves.")
    # H1 (x1 - x0) = -(H1-H0) x0. This tests the proposed cause of
    # the voltage change, not just whether two voltages differ.
    field_change = []
    for j, n in enumerate((cut, len(grams[0]))):
        dH = (grams[1] - grams[0])[:n, :n]
        dx = magnetic_span_step(grams[1][:n, :n], dH @ rates[0][j, :n])
        field_change.append(rows[:, :n] @ dx)
    V = np.asarray(volts)
    source_change = V[:, 1] - V[:, 0]
    write_packet(
        output,
        dict(
            cases=o["cases"],
            fixed_drive=o["fixed_drive"],
            frozen_check_drive=o["frozen_check_drive"],
            total_V=V,
            source_change_V=source_change,
            field_change_V=V[1] - V[0],
            interaction_V=source_change[1] - source_change[0],
            direct_added_FAC_V=direct,
            induced_retained_currents_V=screening,
            source_change_replay_V=np.asarray(direct) + screening - source_change,
            field_change_replay_V=field_change - (V[1] - V[0]),
            independent_row_replay_V=checks,
            volume_versus_source_V=volume,
            new_current_energy_fractions=spectra,
            current_projection_energy_replay=energies,
        ),
        dict(
            scope=compare.__doc__,
            field_rules=rules,
            steps=steps,
            trial_sizes=[cut, len(grams[0])],
            observer_sha256=om["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def relaxed_fac_fields(gram, fac):
    """Minimize the undriven work at each fixed unit FAC amplitude."""
    pure = np.flatnonzero(~fac.any(axis=0))
    mixed = np.flatnonzero(fac.any(axis=0))
    Z = np.zeros((len(gram), len(fac)))
    Z[mixed] = np.linalg.solve(fac[:, mixed], np.eye(len(fac)))
    Z[pure] = magnetic_span_step(gram[np.ix_(pure, pure)], gram[np.ix_(pure, mixed)] @ Z[mixed])
    return Z


def compare_responses(output, coordinates, observer, response, trials):
    """Explain a free FAC response without fitting a circuit.

    At fixed FAC amplitudes, eliminate the original currents. The
    resulting FAC equation is S y = -g. Allowing more original
    currents changes S as well as g; measure the two effects on
    exactly the same geographic footprints and boundary drives.
    """
    from current_krylov import physical_directions
    from scipy.linalg import eigvalsh
    from shared_fac_coverage import trial_coordinates

    pr = {}
    coord, cm = read_arrays(coordinates, pr, keys=["change", "replaced"])
    w, wm = read_arrays(response, pr, keys=["equation_direction"])
    o, om = read_arrays(observer, pr)
    nold, added = w["equation_direction"].shape
    assert cm["geometry_sha256"] == wm["geometry_sha256"] == om["geometry_sha256"]
    measurements, changes, replay, ratios, rules = [], [], [], [], []
    reference_currents = None
    for state, parent_equations, measurement in trials:
        k, km = read_arrays(state, pr)
        c, vm = read_arrays(measurement, pr, keys=["total_V", "cases", "fixed_drive"])
        assert km["sources_sha256"] == om["sources_sha256"]
        assert vm["step_sha256"] == km["sha256"] and vm["observer_sha256"] == om["sha256"]
        np.testing.assert_array_equal(c["cases"], o["cases"])
        np.testing.assert_array_equal(c["fixed_drive"], o["fixed_drive"])
        C, _ = trial_coordinates(km, parent_equations, pr, response)
        if reference_currents is None:
            reference_currents = C
        else:
            np.testing.assert_array_equal(C, reference_currents)
        n = C.shape[1] - added
        F = C[nold:]
        rows = _signed_work(o["old_source_V"].sum(1), physical_directions(C[:nold], coord))
        rows += o["fine_source_V"].sum(1) @ F
        H, U = k["poloidal_work"] + k["toroidal_work"], k["upper_work"]
        Z0, Z = relaxed_fac_fields(H[:n, :n], F[:, :n]), relaxed_fac_fields(H, F)
        S0, S = Z0.T @ H[:n, :n] @ Z0, Z.T @ H @ Z
        g0, g = Z0.T @ U[:n], Z.T @ U
        y0, y = k["fine_coefficients"][[0, -1]]
        # S (y-y0) = -(g-g0) - (S-S0) y0.
        dy_drive = magnetic_span_step(S, g - g0)
        dy_work = magnetic_span_step(S, (S - S0) @ y0)
        before, held, after = c["total_V"][[0, -2, -1]]
        shifts = np.stack((held - before, rows @ Z @ dy_drive, rows @ Z @ dy_work))
        measurements.append((before, held, after))
        changes.append(shifts)
        replay.append(y - y0 - dy_drive - dy_work)
        ratios.append(eigvalsh((S + S.T) / 2, (S0 + S0.T) / 2))
        rules.append(km["rule"])
    if any(hi[0] <= lo[0] or hi[1:] != lo[1:] for lo, hi in pairwise(rules)):
        raise ValueError("Change only the meridional field resolution between trials.")
    v = np.asarray(measurements)
    write_packet(
        output,
        dict(
            cases=o["cases"],
            fixed_drive=o["fixed_drive"],
            total_V=v,
            changes_V=changes,
            voltage_replay_V=np.sum(changes, axis=1) - (v[:, -1] - v[:, 0]),
            fac_amplitude_replay=replay,
            relative_fac_work=ratios,
        ),
        dict(
            scope=compare_responses.__doc__,
            field_rules=rules,
            response_sha256=wm["sha256"],
            trials=["before", "FAC amplitudes held", "all amplitudes free"],
            changes=[
                "original currents at fixed FAC",
                "effective drive",
                "effective magnetic work",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    p = modes.add_parser("prepare", help=prepare.__doc__)
    for name in (
        "output",
        "solution",
        "step",
        "rates",
        "response",
        "sources",
        "green",
        "initial_spectra",
    ):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--search",
        dest="searches",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("CURRENT_DIRECTIONS", "SPECTRAL_PARTS"),
    )
    p.set_defaults(function=prepare)
    p = modes.add_parser("common-radial-rule", help=common_radial_rule.__doc__)
    for name in ("output", "step", "native", "green_grid", "physical", "sector"):
        p.add_argument(name, type=Path)
    p.add_argument("--panel-order", type=int, required=True)
    p.set_defaults(function=common_radial_rule)
    p = modes.add_parser("toroidal", help=toroidal.__doc__)
    for name in ("output", "solution", "sources", "preparation", "reference"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--range", dest="interval", nargs=2, type=int, required=True, metavar=("FIRST", "STOP")
    )
    p.add_argument(
        "--rule",
        nargs=4,
        type=int,
        required=True,
        metavar=("PANELS", "ORDER", "LONGITUDES", "QUADRATURE"),
    )
    p.set_defaults(function=toroidal)
    p.add_argument(
        "--footprints",
        type=Path,
        nargs="+",
        help="Observe held-out footprints without using them to solve for the field.",
    )
    p.add_argument("--test-order", type=int, help="Meridional quadrature of the observation only.")
    p.add_argument(
        "--closed-test-work",
        type=Path,
        nargs=2,
        metavar=("DENSITIES", "SOLVE"),
        help="Observe the final solved rate with projected closed FACs and the original traced circuits.",
    )
    p.add_argument(
        "--source-work-floor",
        action="store_true",
        help="Bound every mixture's toroidal energy using a separable metric majorant; do not solve or measure flux.",
    )
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--response", type=Path, help="Measure these original-current responses on the same field."
    )
    source.add_argument(
        "--added-facs", type=Path, help="Measure new closed FACs on the retained magnetic field."
    )
    source.add_argument(
        "--free-rates", type=Path, help="Test every natural current on these free rates."
    )
    source.add_argument(
        "--rate-mixtures",
        type=Path,
        help="Test explicit physical current columns on one shell mesh.",
    )
    p = modes.add_parser("fac-mode-work", help=fac_mode_work.__doc__)
    for name in ("output", "modes", "green"):
        p.add_argument(name, type=Path)
    p.add_argument("--degrees", nargs="+", type=int, required=True)
    p.add_argument(
        "--shells", dest="shell_sets", action="append", nargs="+", type=Path, required=True
    )
    p.set_defaults(function=fac_mode_work)
    p = modes.add_parser("toroidal-field-defect", help=toroidal_field_defect.__doc__)
    for name in ("output", "step", "equations"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.set_defaults(function=toroidal_field_defect)
    p = modes.add_parser("solve", help=solve.__doc__)
    for name in ("output", "solution", "preparation"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.set_defaults(function=solve)
    p = modes.add_parser("current-equations", help=current_equations.__doc__)
    for name in ("output", "step", "retained", "factor", "rates", "green"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.set_defaults(function=current_equations)
    p = modes.add_parser("closed-fac-switch", help=closed_fac_switch.__doc__)
    for name in (
        "output",
        "tested_output",
        "step",
        "equations",
        "sources",
        "green",
        "rates",
        "factor",
        "coordinates",
        "balance",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--poloidal-parts", nargs="+", type=Path, required=True)
    p.add_argument("--toroidal-parts", nargs="+", type=Path, required=True)
    p.add_argument(
        "--selection-equations", type=Path, help="Keep the FACs selected on this earlier trial."
    )
    p.set_defaults(function=closed_fac_switch)
    p = modes.add_parser("join-responses", help=join_responses.__doc__)
    for name in (
        "output",
        "tested_output",
        "step",
        "equations",
        "other_step",
        "other_equations",
        "factor",
        "coordinates",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--columns", nargs=2, type=int, required=True, metavar=("FIRST", "STOP"))
    p.add_argument("--fac-families", nargs=2, type=Path, metavar=("EARLIER", "PRESENT"))
    p.set_defaults(function=join_responses)
    p = modes.add_parser("screened-switch", help=screened_switch.__doc__)
    for name in ("output", "solution", "preparation", "step", "equations", "response", "green"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.add_argument(
        "--parent-sources",
        type=Path,
        nargs="+",
        metavar="PATH",
        help="Base equations, Green grid, then (currents, spectra) for each later block.",
    )
    p.set_defaults(function=screened_switch)
    p = modes.add_parser("screened-equations", help=screened_equations.__doc__)
    for name in (
        "output",
        "step",
        "previous_equations",
        "response",
        "rates",
        "fac_green",
        "response_green",
        "factor",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.set_defaults(function=screened_equations)
    p = modes.add_parser("total-rate-equations", help=total_rate_equations.__doc__)
    for name in ("output", "step", "parent_work", "field", "fac_green", "factor"):
        p.add_argument(name, type=Path)
    p.add_argument("parts", nargs="+", type=Path)
    p.set_defaults(function=total_rate_equations)
    p = modes.add_parser("compare", help=compare.__doc__)
    for name in ("output", "preparation", "observer"):
        p.add_argument(name, type=Path)
    for flag in ("--coarse", "--fine"):
        p.add_argument(flag, required=True, nargs=2, type=Path, metavar=("STEP", "CIRCUITS"))
    p.set_defaults(function=compare)
    p = modes.add_parser("compare-responses", help=compare_responses.__doc__)
    for name in ("output", "coordinates", "observer", "response"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--trial",
        dest="trials",
        required=True,
        action="append",
        nargs=3,
        type=Path,
        metavar=("STEP", "PARENT_EQUATIONS", "CIRCUITS"),
    )
    p.set_defaults(function=compare_responses)
    args = vars(parser.parse_args())
    args.pop("function")(**args)
