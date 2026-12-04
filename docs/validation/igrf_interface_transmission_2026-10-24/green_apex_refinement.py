"""Test a uniform apex bisection on the actual switch magnetic field.

Every fine current is a charge-balanced redistribution U_i-w with
its physical return, or a nonconstant longitude transfer w. The
three original drives determine these work columns; no footprint or
observed voltage selects a source. Units are the native magnetic
work units of the switch equations.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from apex_height_observation import nested_flux_rows
from apex_height_work import height_profiles, height_shell_load, nested_switch_load, phase_indices
from compact_field_work import compact_response_load
from experiments.igrf.closed_tube_currents import (
    _meridian_source_integrals,
    apex_prolongation,
    longitude_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from green_switch_iteration import corrected_source_dual
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_current_observation import periodic_flux_work
from scripts.tools.observe_coupled_fields import read_arrays


def measure(folder, output, solution, rates, poloidal, toroidal, readjusted=None, interval=None):
    """Integrate one field's work on all nested closed FAC tests."""
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "current_orders"])
    geo, native, training, gh = physical_current_sources(folder, pr)
    old = np.asarray(sm["apex_edges"])
    fine, added, nearby, _ = height_profiles(old)
    knot = apex_prolongation(old, fine)
    m = int(max(s["current_orders"]))
    if readjusted:
        step, directions, *measured = readjusted
        k, km = read_arrays(
            step,
            pr,
            keys=[
                "drives",
                "span_coefficients",
                "fine_coefficients",
                "old_equation_currents",
                "old_physical_currents",
            ],
        )
        y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges"])
        assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
        assert km["directions_sha256"] == ym["sha256"] and km["geometry_sha256"] == gh
        np.testing.assert_array_equal(y["apex_edges"], fine)
        further_fields = km.get(
            "retained_search_sha256", [km["search_sha256"]] if "search_sha256" in km else []
        )
        if len(measured) != (2 + len(further_fields) if poloidal else 1):
            raise ValueError(
                "For P supply the old, fine and any additional Green fields; for T use the fine shell packet."
            )
    if poloidal:
        c, cm = read_arrays(
            rates,
            pr,
            keys=[
                "source_dual",
                "degree",
                "order",
                "drives",
                "source_radii",
                "offsets",
                "coefficient_step",
                "equation_candidate",
            ],
        )
        a, am = read_arrays(
            poloidal[0], pr, keys=["source_dual", "equation_basis", "drives", "source_radii"]
        )
        v, vm = read_arrays(
            poloidal[1], pr, keys=["coefficient_step", "equation_direction", "drives"]
        )
        assert (
            vm["candidate_sha256"] == am["sha256"] == cm["previous_field_sha256"]
            and cm["direction_sha256"] == vm["sha256"]
        )
        np.testing.assert_array_equal(c["drives"], a["drives"])
        np.testing.assert_array_equal(c["drives"], v["drives"])
        np.testing.assert_array_equal(c["source_radii"], a["source_radii"])
        assert (
            sm["sha256"] == cm["solution_sha256"]
            and gh == cm["geometry_sha256"] == sm["geometry_sha256"]
        )
        n = c["drives"].shape[1]
        if readjusted:
            assert km["candidate_sha256"] == cm["sha256"]
            np.testing.assert_array_equal(k["drives"], c["drives"])
            uv, um = read_arrays(measured[0], pr, keys=["source_dual", "source_radii"])
            fy, fm = read_arrays(measured[1], pr, keys=["source_dual", "source_radii"])
            assert (
                um["response_sha256"] == km["response_sha256"]
                and fm["directions_sha256"] == ym["sha256"]
            )
            for packet in (uv, fy):
                np.testing.assert_array_equal(packet["source_radii"], c["source_radii"])
            coeff = k["span_coefficients"][-1]
            x, u, v_old, z = np.split(coeff[: 4 * n], 4)
            field = corrected_source_dual(a, v, c, x)
            field += uv["source_dual"] @ np.vstack((u, v_old + z)) + fy["source_dual"] @ z
            start = 4 * n
            for path, digest in zip(measured[2:], further_fields, strict=True):
                extra, em = read_arrays(path, pr, keys=["source_dual", "source_radii"])
                assert em["search_sha256"] == digest and em["candidate_sha256"] == cm["sha256"]
                np.testing.assert_array_equal(extra["source_radii"], c["source_radii"])
                stop = start + extra["source_dual"].shape[-1]
                field += extra["source_dual"] @ coeff[start:stop]
                start = stop
            if start != len(coeff):
                raise ValueError("Every re-solved current needs its Green field.")
        else:
            field = corrected_source_dual(a, v, c, np.eye(n))
        sh = SHBasis(int(max(c["degree"])), int(max(c["degree"])), legendre_method="scipy")
        np.testing.assert_array_equal(sh.n, c["degree"])
        np.testing.assert_array_equal(sh.m, c["order"])
        # Work already includes the Green source weights. Do not
        # insert an additional radial weight at these nodes.
        work = []
        first, stop = interval or (0, len(c["offsets"]) - 1)
        if not 0 <= first < stop < len(c["offsets"]):
            raise ValueError("Use a nonempty range of Green source intervals.")
        ids = np.arange(first, stop)
        for i in ids:
            lo, hi = c["offsets"][i : i + 2]
            part = sum(
                periodic_flux_work(geo, sh, r, None, g, m, 10, 384, 2, apex_edges=fine)
                for r, g in zip(c["source_radii"][lo:hi], field[lo:hi], strict=True)
            )
            work.append(part)
            print(
                "Fine apex poloidal tests: interval", i + 1, "/", len(c["offsets"]) - 1, flush=True
            )
        work = np.stack(work)
        label = "poloidal Green source intervals"
    else:
        from grazing_current_trials import full_trial
        from localized_cap_currents import CapFootprints, cell_fourier_moments
        from regular_cap_enrichment import parent_cap_sources
        from regular_cap_magnetic_work import bundle_loads
        from shell_current import shell_current_source
        from surface_form import poisson_inverse

        c, cm = read_arrays(rates, pr, keys=["physical_candidate", "equation_candidate", "drives"])
        a, am = read_arrays(toroidal, pr)
        _, pm = read_arrays(folder / "bisected-apex-switch-20261125.npz", pr, keys=[])
        assert gh == sm["geometry_sha256"] == cm["geometry_sha256"] == am["geometry_sha256"]
        assert sm["sha256"] == cm["solution_sha256"] and pm["sha256"] == sm["baseline_sha256"]
        assert (
            am["sha256"] in sm["provenance"].values()
            and am["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
        )
        coarse = np.asarray(pm["coarse_edges"])
        refined, _, _, density = height_profiles(coarse)
        np.testing.assert_array_equal(refined, old)
        low = pm["order"]
        full, _ = parent_cap_sources(folder, geo, native, pr)
        cap, cfg = full_trial(folder, low)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        idx = s["old_indices"]
        x = c["physical_candidate"]
        equation = c["equation_candidate"]
        if interval:
            raise ValueError("The toroidal input packet specifies its shell indices.")
        if readjusted:
            assert km["candidate_sha256"] == cm["sha256"]
            np.testing.assert_array_equal(k["drives"], c["drives"])
            yfield, fm = read_arrays(measured[0], pr, keys=["shells", "compact_field_coordinates"])
            assert (
                fm["directions_sha256"] == ym["sha256"]
                and am["sha256"] in fm["provenance"].values()
            )
            np.testing.assert_array_equal(a["shells"], yfield["shells"])
            x, equation = k["old_physical_currents"][-1], k["old_equation_currents"][-1]
            fine_rate = y["fine_currents"] @ k["fine_coefficients"][-1]
        inherited = np.zeros((idx[-1] + 1, x.shape[1]))
        inherited[idx] = x[: len(idx)]
        compact_ids = np.array(
            [idx.tolist().index(k) for k in native["regular"].shape[1] + np.arange(5)]
        )
        count = pm["longitude_count"]
        dv = 2 * np.pi / count
        angular = cell_fourier_moments(dv * np.arange(count), dv, m, degree=0)[:, :, 0]
        low_rule, high_rule = am["old_rule"], am["fine_rule"]
        assert low_rule[1] == m
        q = low_rule[-1]
        work = []
        ids = a["shells"]
        for j, i in enumerate(ids):
            r, dw = a["radii"][i], a["weights"][i]
            src = shell_current_source(geo, full, r, low_rule)
            form = src.form
            J = nested_switch_load(
                src,
                r,
                q,
                training,
                cap,
                coarse,
                old,
                density,
                angular,
                pm["column_cell"],
                idx,
                inherited,
                x,
                sm["old_count"],
                low,
                m,
            )
            if readjusted:
                J += height_shell_load(
                    form,
                    r,
                    fine,
                    lambda u: spline_meridional_transport(u, 0, fine, 0)[1],
                    m,
                    q,
                    fine_rate,
                )
            active = np.array(
                [k for k, b in enumerate(training[:5]) if r < b.apex + b.du], dtype=int
            )
            # The enriched field is G0(J - B a) + G1(B a).
            # Only its retained phases enter these order-m source tests.
            if len(active):
                high = shell_current_source(geo, native, r, high_rule).form
                W = a["current_factor"][j, active].copy()
                W[:, a["replaced"]] = a["difference_factor"][j, active]
                B = bundle_loads(high, r, [training[k] for k in active])
                compact_field = W @ equation
                if readjusted:
                    compact_field += (
                        yfield["compact_field_coordinates"][j, active] @ k["fine_coefficients"][-1]
                    )
                current = compact_response_load(B, W[:, compact_ids[active]], compact_field)
                h = high_rule[1]
                phases = np.r_[: m + 1, h + 1 : h + m + 1]
                high_part = poisson_inverse(high, rtol=1e-11)[0](current)[:, phases]
                J -= current[:, phases]
            psi = poisson_inverse(form, rtol=1e-11)[0](J)
            if len(active):
                psi += high_part

            def profiles(u):
                return np.column_stack(
                    (
                        longitude_transport(u, 0, 1)[1][:, 0],
                        spline_meridional_transport(u, 0, fine, 0)[1],
                    )
                )

            radial = _meridian_source_integrals(form, r, profiles, q, fine[1:-1])
            phases, norm = phase_indices(m, m)
            tensor = dw * np.einsum("qi,qmd,m->dim", radial, psi[:, phases], norm, optimize=True)
            work.append(tensor.reshape(len(c["drives"].T), -1)[:, 1:])
            print("Fine apex toroidal tests: shell", i, flush=True)
        work = np.stack(work)
        label = "toroidal native shells"
    total = work.sum(0)
    coarse_rows, new_rows = nested_flux_rows(total, knot, added, nearby, m)
    write_packet(
        output,
        dict(
            indices=ids,
            coarse_work=coarse_rows,
            additional_work=new_rows,
            fine_work=total,
            drives=c["drives"],
            apex_edges=fine,
        ),
        dict(
            scope=__doc__,
            component=label,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=km["sha256"] if readjusted else cm["sha256"],
            current_order=m,
            provenance=pr,
        ),
        source=__file__,
    )


def compare_tests(output, solution, directions, step, circuit, parts):
    """Test every new FAC equation outside and inside the trial."""
    from apex_height_work import refinement_work_spectrum

    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    y, ym = read_arrays(
        directions, pr, keys=["refinement_work", "contrast_currents", "apex_edges", "drives"]
    )
    k, km = read_arrays(step, pr, keys=["drives", "projected_equations"])
    c, cm = read_arrays(circuit, pr, keys=["fixed_drive", "drives"])
    native, nm = read_arrays(
        solution.parent / "bisected-apex-toroidal-work-20261125.npz", pr, keys=["radii"]
    )
    coarse, rm = read_arrays(
        solution.parent / "bisected-apex-Green-second-current-rates-20261126.npz",
        pr,
        keys=["offsets"],
    )
    assert km["directions_sha256"] == ym["sha256"] and cm["step_sha256"] == km["sha256"]
    assert km["solution_sha256"] == ym["solution_sha256"] == sm["sha256"]
    assert all(m["geometry_sha256"] == sm["geometry_sha256"] for m in (km, cm, ym, nm, rm))
    assert km["candidate_sha256"] == rm["sha256"]
    for a in (k, c):
        np.testing.assert_array_equal(a["drives"], y["drives"])
    before = y["refinement_work"]
    m = ym["current_order"]
    blocks = []
    for prefix, label, count in (
        ("p", "poloidal Green source intervals", len(coarse["offsets"]) - 1),
        ("s", "toroidal native shells", len(native["radii"])),
    ):
        part, seen = np.zeros_like(before), []
        for file in sorted(parts.glob(prefix + "*.npz")):
            a, am = read_arrays(
                file, pr, keys=["indices", "drives", "apex_edges", "additional_work"]
            )
            assert (
                am["component"] == label
                and am["candidate_sha256"] == km["sha256"]
                and am["current_order"] == m
            )
            np.testing.assert_array_equal(a["apex_edges"], y["apex_edges"])
            np.testing.assert_array_equal(a["drives"], y["drives"])
            part += a["additional_work"]
            seen.extend(a["indices"])
        np.testing.assert_array_equal(seen, np.arange(count))
        blocks.append(part)
    after = sum(blocks)
    n = before.shape[0]
    used = np.column_stack((np.eye(n), c["fixed_drive"]))
    old, now = used.T @ before, used.T @ after
    coarse_edges = np.asarray(sm["apex_edges"])
    norms, distribution = [], []
    for work in (old, now):
        edges, gram = refinement_work_spectrum(coarse_edges, m, work)
        by_order = gram.diagonal(axis1=-2, axis2=-1)
        norms.append(np.sqrt(by_order.sum((0, 1))))
        distribution.append(by_order)
    selected = y["contrast_currents"].reshape(-1, n).T @ after.T
    retained = (
        k["projected_equations"][-1, 3 * n : 4 * n] - k["projected_equations"][-1, 2 * n : 3 * n]
    )
    write_packet(
        output,
        dict(
            drives=k["drives"],
            fixed_drive=c["fixed_drive"],
            before=before,
            after_poloidal=blocks[0],
            after_toroidal=blocks[1],
            after=after,
            residual_density_dual_norm=norms,
            apex_edges=edges,
            squared_dual_norm_by_apex_cell_and_order=distribution,
            selected_equations=selected,
            selected_equation_replay=selected - retained,
            original_selected_equations=y["contrast_currents"].reshape(-1, n).T @ before.T,
        ),
        dict(
            scope=compare_tests.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            step_sha256=km["sha256"],
            source_coordinate_norm="L2(du dv) of FAC density on traced labels",
            norm_drives="three prescribed drives, then the unchanged degree-384 combination",
            provenance=pr,
        ),
        source=__file__,
    )


def added_fac_columns(retained, retained_meta, expanded, expanded_meta):
    """Select new FACs without changing retained densities or lines."""
    for key in ("geometry_sha256", "solution_sha256", "candidate_sha256"):
        assert expanded_meta[key] == retained_meta[key]
    assert expanded_meta["retained_FACs_sha256"] == retained_meta["sha256"]
    np.testing.assert_array_equal(expanded["apex_edges"], retained["apex_edges"])
    n = retained["fine_currents"].shape[-1]
    if expanded_meta["retained_FAC_count"] != n or expanded["fine_currents"].shape[-1] <= n:
        raise ValueError(
            "The expanded FAC family must retain every previous current and add new ones."
        )
    np.testing.assert_array_equal(expanded["fine_currents"][..., :n], retained["fine_currents"])
    return slice(n, None)


def longitude_band_sources(output, solution, equations):
    """Choose closed FACs from the work beyond the old periodic order.

    Take the negative L² work density on each new longitude phase.
    It defines a trial direction, not its magnetic amplitude. Keep the
    longitude return w as well as the meridional redistributions U_i-w:
    the latter alone cannot transfer current between two longitudes.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["current_orders"])
    a, am = read_arrays(
        equations,
        pr,
        keys=["apex_edges", "drives", "work_density", "poloidal_work_V", "toroidal_work_V"],
    )
    assert am["solution_sha256"] == sm["sha256"] and am["geometry_sha256"] == sm["geometry_sha256"]
    coarse = a["apex_edges"]
    np.testing.assert_array_equal(coarse, sm["apex_edges"])
    fine, added, near, _ = height_profiles(coarse)
    P = apex_prolongation(coarse, fine)
    first = int(max(s["current_orders"])) + 1
    last = (a["work_density"].shape[1] - 1) // 2
    if last < first:
        raise ValueError("Measure current equations beyond the retained periodic order first.")
    band = slice(2 * first - 1, None)
    now = slice(-a["drives"].shape[1], None)
    direction = -a["work_density"][:, band, now] / sm["voltage_unit"]
    # Exact knot insertion: U_coarse-w = (U_fine-w) P. Each additional
    # test is U_fine[added]-U_coarse[near], so w cancels in its lift.
    lift = np.column_stack((P, np.eye(len(P))[:, added] - P[:, near]))
    meridional = np.einsum("ij,jmd->imd", lift, direction[1:], optimize=True)
    work = np.stack((a["poloidal_work_V"][:, band, now], a["toroidal_work_V"][:, band, now]))
    orders = np.arange(first, last + 1)
    write_packet(
        output,
        dict(
            apex_edges=fine,
            signed_order=np.column_stack((orders, -orders)).ravel(),
            longitude_return=direction[0],
            meridional_return=meridional,
            work_on_parent_V=np.einsum("imf,cimd->cfd", direction, work),
            drives=a["drives"],
        ),
        dict(
            scope=longitude_band_sources.__doc__,
            geometry_sha256=sm["geometry_sha256"],
            step_sha256=am["step_sha256"],
            solution_sha256=sm["sha256"],
            voltage_unit=sm["voltage_unit"],
            work_components=["poloidal", "toroidal"],
            phases="positive order: cosine; negative: sine; coefficients multiply FAC density in du dv",
            provenance=pr,
        ),
        source=__file__,
    )


def residual_sources(output, directions, tests, *, fine_work=None, closed_parent=None):
    """Freeze additional charge-balanced FACs from physical test work.

    These sources augment the previous FAC trial. Their amplitudes
    are unknown until the joint magnetic work problem is re-solved.
    No voltage measurement or circuit geometry enters their selection.
    """
    from apex_height_work import lift_apex_pairs, refinement_current_directions
    from scipy.special import roots_legendre

    pr = {}
    y, ym = read_arrays(
        directions, pr, keys=["fine_currents", "contrast_currents", "apex_edges", "drives"]
    )
    edges = y["apex_edges"]
    delta0 = y["contrast_currents"]
    order = (delta0.shape[1] - 1) // 2
    coverage = {}
    if closed_parent is not None:
        from footprint_current_work import fine_work_span

        step, solution = closed_parent
        _, km = read_arrays(step, pr, keys=[])
        _, sm = read_arrays(solution, pr, keys=[])
        a, am = read_arrays(
            tests,
            pr,
            keys=[
                "work_density",
                "gram_by_order",
                "poloidal_work_V",
                "toroidal_work_V",
                "apex_edges",
                "drives",
            ],
        )
        assert km["sha256"] == am["step_sha256"] and km["sources_sha256"] == ym["sha256"]
        assert (
            sm["sha256"] == am["solution_sha256"] == ym["solution_sha256"] == km["solution_sha256"]
        )
        np.testing.assert_array_equal(a["apex_edges"], edges[::2])
        fine_tests = np.s_[-len(delta0) :, : delta0.shape[1], -y["drives"].shape[1] :]
        h = a["work_density"][fine_tests]
        delta = -h / sm["voltage_unit"]
        added = lift_apex_pairs(edges[::2], delta)
        counts = [delta0.shape[-1], delta0.shape[-1] + delta.shape[-1]]
        total, represented = fine_work_span(
            edges, np.concatenate((delta0, delta), axis=-1), h, counts
        )
        nd = delta.shape[-1]
        gram = a["gram_by_order"][:, :, -nd:, -nd:]
        np.testing.assert_allclose(total, gram[1, : order + 1].sum(0), rtol=2e-12)
        coverage = dict(
            fine_work_gram=total,
            represented_fine_work_gram=represented,
            density_work_gram_by_order=gram,
            work_on_parent_V=np.einsum(
                "imf,cimd->cfd",
                delta,
                np.stack((a["poloidal_work_V"][fine_tests], a["toroidal_work_V"][fine_tests])),
            ),
        )
        selection = "Fine part of the full measured work at the retained longitude orders; no circuit input."
    else:
        a, am = read_arrays(tests, pr, keys=["after", "apex_edges", "drives"])
        np.testing.assert_array_equal(a["apex_edges"], edges)
        assert ym["sha256"] in am["provenance"].values()
        if fine_work is None:
            selection = "Work restricted to the local pairs."
            delta, added = refinement_current_directions(edges[::2], order, a["after"])
        else:
            spectrum, solution = fine_work
            s, fm = read_arrays(spectrum, pr, keys=["riesz", "apex_edges", "drives"])
            _, sm = read_arrays(solution, pr, keys=[])
            assert (
                fm["step_sha256"] == am["step_sha256"]
                and am["sha256"] in fm["provenance"].values()
            )
            assert (
                fm["geometry_sha256"] == ym["geometry_sha256"]
                and sm["sha256"] == ym["solution_sha256"]
            )
            for key in ("apex_edges", "drives"):
                np.testing.assert_array_equal(s[key], y[key])
            # D h is a balanced sum of pairs. After removing the coarse
            # part, its density is the unresolved fine Riesz direction.
            nd = a["drives"].shape[1]
            delta = -s["riesz"][-len(delta0) :, :, -nd:] / sm["voltage_unit"]
            added = lift_apex_pairs(edges[::2], delta)
            selection = "Fine component of complete FAC work after orthogonal coarse projection."
    assert am["geometry_sha256"] == ym["geometry_sha256"]
    np.testing.assert_array_equal(a["drives"], y["drives"])
    A = np.concatenate((y["fine_currents"], added), axis=-1)
    # Integrate the actual FAC densities. Four points integrate the
    # product of cell cubics exactly; Fourier phases are orthogonal.
    # This is the source L² Gram, not the magnetic-energy Gram.
    z, w = roots_legendre(4)
    u = (edges[:-1, None] + np.diff(edges)[:, None] * (1 + z) / 2).ravel()
    du = (np.diff(edges)[:, None] * w / 2).ravel()
    density = np.einsum("ui,imk->umk", spline_meridional_transport(u, 0, edges, 0)[1], A)
    phase_norm = np.r_[2 * np.pi, np.full(2 * order, np.pi)]
    gram = np.einsum("u,m,umj,umk->jk", du, phase_norm, density, density, optimize=True)
    write_packet(
        output,
        dict(
            previous_and_added_density_gram=gram,
            contrast_currents=np.concatenate((delta0, delta), axis=-1),
            fine_currents=A,
            net_meridional_current=np.einsum("u,umk->mk", du, density),
            unsigned_meridional_current=np.einsum("u,umk->mk", du, abs(density)),
            apex_edges=edges,
            drives=a["drives"],
            **coverage,
        ),
        dict(
            scope=residual_sources.__doc__,
            geometry_sha256=am["geometry_sha256"],
            solution_sha256=ym["solution_sha256"],
            candidate_sha256=ym["candidate_sha256"],
            step_sha256=am["step_sha256"],
            retained_FACs_sha256=ym["sha256"],
            retained_FAC_count=delta0.shape[-1],
            selection=selection,
            source_coordinates="apex in Earth radii; 1, cos(v), sin(v), ... on traced longitude",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["longitude-band-sources"]:
        for name in ("output", "solution", "equations"):
            parser.add_argument(name, type=Path)
        longitude_band_sources(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["sources"]:
        for name in ("output", "directions", "tests"):
            parser.add_argument(name, type=Path)
        method = parser.add_mutually_exclusive_group()
        method.add_argument(
            "--fine-work",
            type=Path,
            nargs=2,
            metavar=("SPECTRUM", "SOLUTION"),
            help="Select the unresolved fine part of the complete physical work.",
        )
        method.add_argument(
            "--closed-parent",
            type=Path,
            nargs=2,
            metavar=("STEP", "SOLUTION"),
            help="Use the full closed-current equations on this parent, at retained longitude orders.",
        )
        residual_sources(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["compare"]:
        for name in ("output", "solution", "directions", "step", "circuit", "parts"):
            parser.add_argument(name, type=Path)
        compare_tests(**vars(parser.parse_args(sys.argv[2:])))
        sys.exit(0)
    for name in ("folder", "output", "solution", "rates"):
        parser.add_argument(name, type=Path)
    part = parser.add_mutually_exclusive_group(required=True)
    part.add_argument(
        "--poloidal", nargs=2, type=Path, metavar=("FIRST_FIELD", "SECOND_DIRECTIONS")
    )
    part.add_argument("--toroidal", type=Path, metavar="COMPACT_FIELD_PACKET")
    parser.add_argument(
        "--readjusted",
        nargs="+",
        type=Path,
        help="Compensated solve, fine directions, then the matching P or T fields.",
    )
    parser.add_argument(
        "--interval", nargs=2, type=int, help="Subset of radial Green source intervals."
    )
    args = parser.parse_args()
    measure(**vars(args))
