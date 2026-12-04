"""Magnetic work and curved-perimeter flux of new closed FAC directions.

Sources are balanced currents in the refined apex-radius space, selected
before this calculation. Keep the poloidal Green field and the enriched
toroidal shell field of the original switch. A footprint is only an
observation; none appears in the magnetic energy or the upper forcing.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from apex_height_work import height_shell_load
from closed_footprint_work import toroidal_test_load
from experiments.igrf.closed_tube_currents import (
    _longitude_density,
    closed_shell_source_moments,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from green_apex_refinement import added_fac_columns
from green_switch_iteration import _green_work, green_perimeter_work
from kompe import SHBasis
from localized_cap_currents import cell_fourier_moments
from longitude_current_shell_work import physical_current_sources
from regular_cap_magnetic_work import bundle_loads
from regular_cap_weak_faraday import closed_meridian_rule
from scripts.tools.observe_coupled_fields import OUTER, read_arrays
from shell_current import shell_current_source
from surface_form import poisson_inverse


def closed_apex_spectrum(
    geo, sh, radius, edges, currents, order, nv, *, longitude_return=None, components=("df",)
):
    """Shell spectrum of the signed FAC on the two traced legs.

    The meridional sheets supply (U_i-w) on every phase. The optional
    longitude sheet adds w only on cos(v), sin(v), ...: a periodic
    return cannot carry a net (constant) source.
    """
    m = (currents.shape[1] - 1) // 2
    if nv <= 2 * m:
        raise ValueError("Longitude quadrature must distinguish both real current phases.")
    beta, bw = closed_meridian_rule(radius, order, turn_panels=2, apex_edges=edges)
    u = radius + (OUTER - radius) * np.sin(beta) ** 2
    radial = spline_meridional_transport(u, 0, edges, 0)[1]
    a = (radial @ currents.reshape(len(currents), -1)).reshape(len(beta), *currents.shape[1:])
    if longitude_return is not None:
        a[:, 1:] += _longitude_density(u)[:, None, None] * longitude_return
    spectrum = np.empty((len(beta), m + 1, a.shape[-1]), complex)
    spectrum[:, 0] = a[:, 0]
    spectrum[:, 1:] = (a[:, 1::2] - 1j * a[:, 2::2]) / 2
    density = np.fft.irfft(spectrum, n=nv, axis=1, norm="forward").reshape(-1, a.shape[-1])
    delta = np.sqrt(OUTER - radius)
    jr, df = closed_shell_source_moments(
        geo,
        sh,
        lambda u, v: (None, density),
        delta,
        np.repeat(beta, nv),
        np.tile(2 * np.pi * np.arange(nv) / nv, len(beta)),
        np.repeat(bw * (2 * np.pi / nv), nv),
        components=components,
    )
    return jr, None if df is None else df / delta


def compact_work_coordinates(compact_work, mutual):
    """Obtain sqrt(dr) F.T Y from dr B.T (G1-G0) Y by reciprocity.

    F contains the energy-orthonormal added fields of the compact
    sources B; compact_work = sqrt(dr) F.T B. Column normalization
    changes units only; do not discard small nonzero sources.
    """
    scale = np.linalg.norm(compact_work, axis=0)
    return np.linalg.solve((compact_work / scale).T, mutual / scale[:, None])


def green_work_in_place(edges, degree, offsets, spectra, *, modes_per_block):
    """Replace each geographic harmonic by its whole-gap Green dual.

    Geographic harmonics are orthogonal in magnetic energy. Radii and
    physical FACs are not: retain every one in every Green integral.
    Blocking changes memory use, not the source or field resolution.
    """
    degrees = np.unique(degree)
    source = np.zeros((len(degrees), spectra.shape[-1], spectra.shape[-1]))
    volume = np.zeros_like(source)
    for i, ell in enumerate(degrees):
        modes = np.flatnonzero(degree == ell)
        for first in range(0, len(modes), modes_per_block):
            at = modes[first : first + modes_per_block]
            currents = np.split(spectra[:, at], offsets[1:-1])
            work, field, dual = _green_work(edges, degree[at], currents)
            source[i] += work[0]
            volume[i] += field[0]
            spectra[:, at] = dual
        if (i + 1) % 12 == 0:
            print("Whole-gap Green work through degree", ell, flush=True)
    return source, volume


def sector_green_work(output, step, directions, spectra, parent_sources, *, source_rule):
    """Integrate a closed-FAC sector on its physical source nodes.

    Keep only work matrices. Reuse the temporary array for the Green
    dual and test every retained current. Independent flux observations
    still use the original physical spectra.
    """
    from shared_fac_coverage import radial_spectra, retained_poloidal_work

    pr = {}
    k, km = read_arrays(step, pr, keys=["current_coordinates"])
    w, wm = read_arrays(directions, pr, keys=["equation_direction"])
    g, gm = read_arrays(
        parent_sources[1], pr, keys=["source_radii", "radial_edges", "offsets", "degree"]
    )
    assert wm["step_sha256"] == km["sha256"] and wm["candidate_sha256"] == gm["sha256"]
    expected = dict(
        direction_sha256=wm["sha256"],
        candidate_sha256=gm["sha256"],
        radial_sha256=gm["radial_sha256"],
        source_quadrature=list(source_rule),
    )
    W, r = w["equation_direction"], g["source_radii"]
    with TemporaryFile(dir=output.parent) as file:
        buffer = np.memmap(
            file, dtype=np.float64, mode="w+", shape=(len(r), len(g["degree"]), W.shape[1])
        )
        for rows, samples in radial_spectra(spectra, "direction_df", r, expected, pr):
            buffer[rows] = samples
        P, volume = green_work_in_place(
            g["radial_edges"],
            g["degree"],
            g["offsets"],
            buffer,
            modes_per_block=max(1, 2048 // W.shape[1]),
        )
        _, pc = retained_poloidal_work(
            k, km, W, dict(source_radii=r, source_dual=buffer), gm["sha256"], parent_sources, pr
        )
        del buffer
    write_packet(
        output,
        dict(source_radii=r, source_work=P, volume_work=volume, parent_work=pc),
        dict(
            scope=sector_green_work.__doc__,
            directions_sha256=wm["sha256"],
            parent_sha256=km["sha256"],
            candidate_sha256=gm["sha256"],
            radial_sha256=gm["radial_sha256"],
            source_quadrature=list(source_rule),
            geometry_sha256=km["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def sector_source_check(
    output,
    step,
    equations,
    directions,
    green,
    spectra,
    parent_field,
    circuit_field,
    *,
    source_rule,
):
    """Refine only the FAC sources on fixed parent and held-out fields.

    Compare signed work, not a difference of large magnetic norms. No
    observed voltage enters a solve. The circuit rows are retained so
    the change can be evaluated on the subsequently re-solved currents.
    """
    from shared_fac_coverage import radial_spectra, source_work_rows

    pr = {}
    k, km = read_arrays(step, pr, keys=["span_coefficients", "drives"])
    w, wm = read_arrays(
        directions, pr, keys=["fine_currents", "apex_edges", "equation_direction", "drives"]
    )
    p, pm = read_arrays(green, pr, keys=["source_radii", "parent_work"])
    e, em = read_arrays(equations, pr, keys=["poloidal_rate_work", "toroidal_rate_work", "drives"])
    f, fm = read_arrays(parent_field, pr, keys=["source_dual", "source_radii", "degree", "order"])
    t, tm = read_arrays(circuit_field, pr, keys=["source_dual"])
    assert (
        km["sha256"]
        == pm["parent_sha256"]
        == fm["step_sha256"]
        == wm["step_sha256"]
        == em["step_sha256"]
    )
    assert wm["sha256"] == pm["directions_sha256"]
    assert pm["candidate_sha256"] == fm["candidate_sha256"] == tm["grid_sha256"]
    geo, _, _, gh = physical_current_sources(step.parent, pr)
    assert gh == pm["geometry_sha256"] == tm["geometry_sha256"] == fm["geometry_sha256"]
    np.testing.assert_array_equal(k["drives"], e["drives"])
    np.testing.assert_array_equal(k["drives"], w["drives"])
    np.testing.assert_array_equal(p["source_radii"], f["source_radii"])
    sh = SHBasis(int(max(f["degree"])), int(max(abs(f["order"]))), legendre_method="scipy")
    np.testing.assert_array_equal(sh.n, f["degree"])
    np.testing.assert_array_equal(sh.m, f["order"])
    drives = k["drives"].shape[1]
    if fm["states"] != ["previous", "new"] or f["source_dual"].shape[-1] != 2 * drives:
        raise ValueError("Use the physical field of the solved parent rate, not an increment.")
    dual = np.concatenate((f.pop("source_dual")[..., -drives:], t.pop("source_dual")), axis=-1)
    W, A, r = w["equation_direction"], w["fine_currents"], p["source_radii"]
    expected = dict(
        direction_sha256=wm["sha256"],
        radial_sha256=pm["radial_sha256"],
        candidate_sha256=pm["candidate_sha256"],
        source_quadrature=pm["source_quadrature"],
    )
    work = np.zeros((dual.shape[-1], W.shape[1]))
    change = np.zeros_like(work)
    for rows, J in radial_spectra(spectra, "direction_df", r, expected, pr):
        new = np.stack(
            [
                closed_apex_spectrum(geo, sh, radius, w["apex_edges"], A, *source_rule)[1]
                for radius in r[rows]
            ]
        )
        new -= J
        work += source_work_rows(dual, [(rows, J)], W.shape[1])
        change += source_work_rows(dual, [(rows, new)], W.shape[1])
    write_packet(
        output,
        dict(
            drives=k["drives"],
            assembled_parent_work=p["parent_work"] @ k["span_coefficients"][-1],
            parent_equation_work=W.T @ e["poloidal_rate_work"][: len(W)],
            parent_toroidal_work=W.T @ e["toroidal_rate_work"][: len(W)],
            physical_parent_work=work[:drives].T,
            parent_work_change=change[:drives].T,
            circuit_work=work[drives:],
            circuit_work_change=change[drives:],
        ),
        dict(
            scope=sector_source_check.__doc__,
            parent_sha256=km["sha256"],
            green_sha256=pm["sha256"],
            directions_sha256=wm["sha256"],
            footprints_sha256=tm["footprints_sha256"],
            rules=[pm["source_quadrature"], list(source_rule)],
            voltage_unit=wm["voltage_unit"],
            provenance=pr,
        ),
        source=__file__,
    )


def longitude_band_densities(sources):
    """Place both FAC returns on the real Fourier density grid."""
    modes = sources["signed_order"]
    phase = 2 * abs(modes) - (modes > 0)
    nu, _, count = sources["meridional_return"].shape
    meridian = np.zeros((nu, max(phase) + 1, count))
    longitude = np.zeros((max(phase), count))
    meridian[:, phase] = sources["meridional_return"]
    longitude[phase - 1] = sources["longitude_return"]
    return meridian, longitude


def longitude_band_field(
    output,
    sources,
    rates,
    parent_field,
    *,
    source_rule,
    workers,
    native_probes=None,
    energy_degree=None,
):
    """Build the poloidal Green field of the extra periodic FACs.

    Compare their source work in the parent's field with testing
    that field along the traced legs. Keep the new Green dual for
    mutual work against *every* retained current, not just the rate.
    For an energy-degree check, reconstruct the added sources only:
    this is a resolution diagnostic, not a finer coupled re-solve.
    """
    pr = {}
    a, am = read_arrays(sources, pr)
    c, cm = read_arrays(rates, pr, keys=["radial_edges", "source_radii", "offsets", "drives"])
    b, bm = read_arrays(
        parent_field,
        pr,
        keys=["source_radii", "offsets", "degree", "order"]
        + (["source_dual"] if energy_degree is None else []),
    )
    geo, _, _, gh = physical_current_sources(parent_field.parent, pr)
    assert gh == am["geometry_sha256"] == bm["geometry_sha256"] == cm["geometry_sha256"]
    assert cm["sha256"] == bm["candidate_sha256"] and am["step_sha256"] == bm["step_sha256"]
    assert am["solution_sha256"] == bm["solution_sha256"] == cm["solution_sha256"]
    for key in ("source_radii", "offsets"):
        np.testing.assert_array_equal(c[key], b[key])
    np.testing.assert_array_equal(a["drives"], c["drives"])
    native_degree = int(b["degree"].max())
    L = native_degree if energy_degree is None else energy_degree
    if L < native_degree or (energy_degree is not None and native_probes is not None):
        raise ValueError(
            "An energy-only check must include the native field degree and no probes."
        )
    sh = SHBasis(L, L, legendre_method="scipy")
    low = np.asarray(sh.n) <= native_degree
    np.testing.assert_array_equal(sh.n[low], b["degree"])
    np.testing.assert_array_equal(sh.m[low], b["order"])
    meridian, longitude = longitude_band_densities(a)
    n = a["drives"].shape[1]

    def sample(r):
        return closed_apex_spectrum(
            geo, sh, r, a["apex_edges"], meridian, *source_rule, longitude_return=longitude
        )[1]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        J = np.stack(list(pool.map(sample, c["source_radii"])))
    blocks = np.split(J, c["offsets"][1:-1])
    P, energy, dual = _green_work(c["radial_edges"], sh.n, blocks, keep_dual=energy_degree is None)
    fields = {}
    if energy_degree is None:
        mutual = np.einsum("rim,rin->mn", J, b["source_dual"][..., -n:], optimize=True)
        fields.update(
            current_df=J,
            source_dual=dual,
            parent_source_work_V=am["voltage_unit"] * mutual,
            parent_test_work_V=a["work_on_parent_V"][0],
        )
    if native_probes is not None:
        step, traces = native_probes
        k, km = read_arrays(step, pr, keys=["paths"])
        f, fm = read_arrays(traces, pr, keys=["endpoints", "paths"])
        assert km["sha256"] == am["step_sha256"] and fm["geometry_sha256"] == gh
        ends = f["endpoints"][[f["paths"].tolist().index(path) for path in k["paths"]]]
        fields.update(
            paths=k["paths"],
            perimeter_work=green_perimeter_work(
                geo, sh, ends, c["radial_edges"], c["source_radii"], blocks
            ),
        )
    write_packet(
        output,
        dict(
            source_radii=c["source_radii"],
            source_work=P,
            volume_work=energy,
            degree=sh.n,
            order=sh.m,
            **fields,
        ),
        dict(
            scope=longitude_band_field.__doc__,
            component="poloidal",
            geometry_sha256=gh,
            solution_sha256=am["solution_sha256"],
            step_sha256=am["step_sha256"],
            directions_sha256=am["sha256"],
            candidate_sha256=cm["sha256"],
            source_quadrature=list(source_rule),
            native_degree=native_degree,
            provenance=pr,
        ),
        source=__file__,
    )


def fields(
    output,
    solution,
    rates,
    directions,
    toroidal,
    workers,
    *,
    retained_poloidal=None,
    source_rule=(10, 384),
    energy_degree=None,
    source_intervals=None,
):
    """Measure the magnetic energy and perimeter work separately."""
    if source_intervals is not None and (toroidal is not None or energy_degree is not None):
        raise ValueError("Source intervals store native poloidal spectra, not magnetic work.")
    folder, pr = solution.parent, {}
    state, sm = read_arrays(solution, pr, keys=["old_indices", "paths"])
    c, cm = read_arrays(
        rates, pr, keys=["source_radii", "offsets", "radial_edges", "degree", "order", "drives"]
    )
    y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges", "drives"])
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, cm, ym, tm))
    assert sm["sha256"] == ym["solution_sha256"] == cm["solution_sha256"]
    assert (
        cm["sha256"] == ym["candidate_sha256"] and tm["solution_sha256"] == sm["baseline_sha256"]
    )
    np.testing.assert_array_equal(c["drives"], y["drives"])
    paths = [0, 3, 7]  # represented control, held-out narrow and wide footprints
    ends = trace["endpoints"][[trace["paths"].tolist().index(k) for k in paths]].reshape(-1, 4)
    A, edges = y["fine_currents"], y["apex_edges"]
    m, nd = (A.shape[1] - 1) // 2, A.shape[2]
    meta = dict(
        scope=__doc__,
        geometry_sha256=gh,
        candidate_sha256=cm["sha256"],
        solution_sha256=sm["sha256"],
        directions_sha256=ym["sha256"],
        provenance=pr,
    )
    data = dict(paths=paths, drives=c["drives"])
    if toroidal is None:
        native_degree = int(max(c["degree"]))
        degree = native_degree if energy_degree is None else energy_degree
        sh = SHBasis(degree, degree, legendre_method="scipy")
        if energy_degree is None:
            np.testing.assert_array_equal(sh.n, c["degree"])
            np.testing.assert_array_equal(sh.m, c["order"])
        elif degree < native_degree or retained_poloidal is not None:
            raise ValueError("Reproject all physical sources at or above the native degree.")
        J, rr = [], c["source_radii"]
        # Reuse the *source spectra*, not a previous energy matrix:
        # the Green integral must still include every mutual term.
        retained, columns = None, slice(None)
        if retained_poloidal is not None:
            parent, old = read_arrays(
                retained_poloidal[0], pr, keys=["apex_edges", "fine_currents"]
            )
            previous, pm = read_arrays(
                retained_poloidal[1], pr, keys=["source_radii", "current_df"]
            )
            columns = added_fac_columns(parent, old, y, ym)
            assert old["sha256"] == pm["directions_sha256"]
            assert pm["candidate_sha256"] == cm["sha256"]
            if tuple(pm["source_quadrature"]) != tuple(source_rule):
                raise ValueError(
                    "Retained and added current spectra must use the same source quadrature."
                )
            assert pm["component"] == "poloidal"
            np.testing.assert_array_equal(previous["source_radii"], rr)
            retained = previous["current_df"]
            assert retained.shape == (len(rr), len(c["degree"]), columns.start)

        def sample(r):
            return closed_apex_spectrum(geo, sh, r, edges, A[..., columns], *source_rule)[1]

        blocks = len(c["offsets"]) - 1
        first, stop = (0, blocks) if source_intervals is None else source_intervals
        if not 0 <= first < stop <= blocks:
            raise ValueError("Select nonempty Green source intervals within the radial grid.")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(first, stop):
                lo, hi = c["offsets"][i : i + 2]
                added = np.stack(list(pool.map(sample, rr[lo:hi])))
                J.append(
                    added
                    if retained is None
                    else np.concatenate((retained[lo:hi], added), axis=-1)
                )
                print("Fine FAC Green source interval", i + 1, "/", blocks, flush=True)
        if source_intervals is not None:
            # The nonlocal Green integral is not a sum of isolated
            # shell energies. Save the sources, not partial energies.
            write_packet(
                output,
                dict(
                    intervals=np.arange(first, stop),
                    radii=rr[c["offsets"][first] : c["offsets"][stop]],
                    direction_df=np.concatenate(J),
                ),
                dict(
                    **meta,
                    component="poloidal-source",
                    radial_sha256=cm["radial_sha256"],
                    direction_sha256=ym["sha256"],
                    source_quadrature=list(source_rule),
                ),
                source=__file__,
            )
            return
        P, volume, dual = _green_work(c["radial_edges"], sh.n, J, keep_dual=energy_degree is None)
        if energy_degree is not None:
            # Each degree is an independent Green problem. Retain the
            # work by degree, not a second volume of dense coefficients.
            write_packet(
                output,
                dict(source_work=P, volume_work=volume),
                dict(
                    **meta,
                    component="poloidal-energy",
                    degree=degree,
                    native_degree=native_degree,
                    source_quadrature=list(source_rule),
                ),
                source=__file__,
            )
            return
        data.update(
            source_work=P,
            volume_work=volume,
            source_dual=dual,
            current_df=np.concatenate(J),
            source_radii=rr,
            perimeter_work=green_perimeter_work(geo, sh, ends, c["radial_edges"], rr, J),
        )
        meta.update(
            component="poloidal",
            source_quadrature=list(source_rule),
            perimeter_quadrature=[96, 48],
        )
    else:
        if retained_poloidal is not None:
            raise ValueError("Poloidal source reuse does not apply to the shell field.")
        a, am = read_arrays(toroidal, pr)
        assert gh == am["geometry_sha256"] and am["sha256"] in sm["provenance"].values()
        assert am["solution_sha256"] == sm["compact_field_enrichment"]["reference_sha256"]
        low, high = am["old_rule"], am["fine_rule"]
        assert low[1] == m
        if low[0] != high[0] or low[2:] != high[2:]:
            raise ValueError("The field extension must preserve shell geometry and quadrature.")
        subset = np.r_[: m + 1, high[1] + 1 : high[1] + m + 1]
        ids = np.array(
            [
                state["old_indices"].tolist().index(k)
                for k in native["regular"].shape[1] + np.arange(5)
            ]
        )
        obs = [a["paths"].tolist().index(k) for k in paths]
        mu = np.stack(
            [cell_fourier_moments(np.array([v]), dv, m, 0)[0, :, 0] for _, v, _, dv in ends]
        )
        grams, flux, coordinates = [], [], []
        for j, i in enumerate(a["shells"]):
            r, dw = a["radii"][i], a["weights"][i]
            form = shell_current_source(geo, native, r, low).form
            Y = height_shell_load(
                form,
                r,
                edges,
                lambda u: spline_meridional_transport(u, 0, edges, 0)[1],
                m,
                low[-1],
                A,
            )
            psi = poisson_inverse(form, rtol=1e-11)[0](Y)
            test = toroidal_test_load(form, r, ends, mu, low[-1])
            g = np.zeros((5, nd))
            active = np.array([k for k, b in enumerate(tubes[:5]) if r < b.apex + b.du], dtype=int)
            if len(active):
                fine = shell_current_source(geo, native, r, high).form
                B = bundle_loads(fine, r, [tubes[k] for k in active])
                Yfine = np.zeros((*fine.shape, nd))
                Yfine[:, subset] = Y
                delta = poisson_inverse(fine, rtol=1e-11)[0](Yfine)
                delta[:, subset] -= psi
                mutual = dw * (B.reshape(-1, len(active)).T @ delta.reshape(-1, nd))
                C = a["current_factor"][j][np.ix_(active, ids[active])]
                g[active] = compact_work_coordinates(C, mutual)
            gram = dw * (Y.reshape(-1, nd).T @ psi.reshape(-1, nd)) + g.T @ g
            circuit = dw * (test.reshape(-1, len(paths)).T @ psi.reshape(-1, nd))
            circuit += a["circuit_factor"][j][:, obs].T @ g
            grams.append(gram)
            flux.append(circuit)
            coordinates.append(g)
            print("Fine FAC toroidal work: shell", i, flush=True)
        data.update(
            shells=a["shells"],
            shell_work=grams,
            perimeter_work=flux,
            compact_field_coordinates=coordinates,
        )
        meta.update(component="toroidal", old_rule=low, fine_rule=high)
    write_packet(output, data, meta, source=__file__)


def old_current_work(output, solution, rates, directions, field, compact, interval, workers):
    """Apply a measured current field to every original FAC and sheet.

    This supplies the old/new block needed to let all original
    currents readjust. Do not treat three combinations of old rates
    as if they imposed all the original current equations.
    """
    from apex_height_work import current_work_rows, height_profiles
    from apex_patch_work import combined_parent_load, local_shell_loads
    from grazing_current_trials import full_trial
    from localized_cap_currents import CapFootprints
    from periodic_radial_reconstruction import matched_poloidal_sources
    from regular_cap_enrichment import parent_cap_sources

    folder, pr = solution.parent, {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    x, xm = read_arrays(rates, pr, keys=["degree", "order", "offsets", "source_radii", "drives"])
    y, ym = read_arrays(directions, pr, keys=["fine_currents", "apex_edges", "drives"])
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    coords, cm = read_arrays(
        Path(pm["difference_work"]["coordinates"]), pr, keys=["old_indices", "replaced", "change"]
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, xm, ym, pm, cm))
    assert (
        sm["sha256"] == ym["solution_sha256"] == xm["solution_sha256"]
        and sm["baseline_sha256"] == pm["sha256"]
    )
    assert xm["sha256"] == ym["candidate_sha256"]
    idx, at, R = s["old_indices"], coords["replaced"], coords["change"]
    np.testing.assert_array_equal(idx, parent["old_indices"])
    np.testing.assert_array_equal(idx, coords["old_indices"])
    np.testing.assert_array_equal(y["drives"], x["drives"])
    count = sm["old_count"] + len(s["profile"])
    if compact is None:
        p, fm = read_arrays(field, pr, keys=["source_radii", "source_dual"])
        assert fm["component"] == "poloidal" and fm["directions_sha256"] == ym["sha256"]
        np.testing.assert_array_equal(p["source_radii"], x["source_radii"])
        work = np.zeros((count, p["source_dual"].shape[-1]))
        sh = SHBasis(int(max(x["degree"])), int(max(x["degree"])), legendre_method="scipy")
        np.testing.assert_array_equal(sh.n, x["degree"])
        np.testing.assert_array_equal(sh.m, x["order"])
        test = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)

        def node(i):
            w = test(sh, p["source_radii"][i], p["source_dual"][i])
            w[:, at] = w[:, : len(R)] @ R
            return w.T

        first, last = interval or (0, len(x["offsets"]) - 1)
        if not 0 <= first < last < len(x["offsets"]):
            raise ValueError("Use a nonempty range of poloidal source intervals.")
        indices = np.arange(first, last)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k in indices:
                lo, hi = x["offsets"][k : k + 2]
                for w in pool.map(node, range(lo, hi)):
                    work += w
                print("Fine field on old FACs/sheets: Green interval", k, flush=True)
        component = "poloidal"
    else:
        if interval is not None:
            raise ValueError("The toroidal field packet defines its shell range.")
        n_sources = y["fine_currents"].shape[-1]
        work = np.zeros((count, n_sources))
        t, fm = read_arrays(field, pr, keys=["shells", "compact_field_coordinates"])
        a, am = read_arrays(
            compact,
            pr,
            keys=["shells", "radii", "weights", "current_factor", "difference_factor", "replaced"],
        )
        assert fm["component"] == "toroidal" and fm["directions_sha256"] == ym["sha256"]
        assert am["sha256"] in fm["provenance"].values()
        np.testing.assert_array_equal(t["shells"], a["shells"])
        np.testing.assert_array_equal(at, a["replaced"])
        full, _ = parent_cap_sources(folder, geo, native, pr)
        low, rule = pm["order"], am["old_rule"]
        cap, cfg = full_trial(folder, low)
        cap = CapFootprints(
            geo,
            cap.patches[: -len(cfg["held_out_paths"])],
            bands=cap.bands,
            transfers=cap.transfers,
        )
        coarse = np.asarray(pm["coarse_edges"])
        old, _, _, density = height_profiles(coarse)
        np.testing.assert_array_equal(old, sm["apex_edges"])
        fine, A = y["apex_edges"], y["fine_currents"]
        m, q = rule[1], rule[-1]
        dv = 2 * np.pi / pm["longitude_count"]
        angular = cell_fourier_moments(dv * np.arange(pm["longitude_count"]), dv, m, 0)[:, :, 0]
        signed = np.zeros((idx[-1] + 1, len(at)))
        signed[idx] = R[: len(idx)]
        indices = t["shells"]
        for j, i in enumerate(indices):
            r, dw = a["radii"][i], a["weights"][i]
            src = shell_current_source(geo, full, r, rule)
            Y = height_shell_load(
                src.form, r, fine, lambda u: spline_meridional_transport(u, 0, fine, 0)[1], m, q, A
            )
            psi = poisson_inverse(src.form, rtol=1e-11)[0](Y)
            w = current_work_rows(
                src,
                psi,
                r,
                q,
                tubes,
                cap,
                coarse,
                old,
                density,
                angular,
                pm["column_cell"],
                idx,
                added_orders=(low + 1, m),
            )
            # Form nearly cancelling signed current combinations
            # physically on each shell before doing the work integral.
            combined = combined_parent_load(src, r, q, tubes, cap, coarse, low, signed)
            for cols, F in local_shell_loads(src.form, r, coarse, angular, q, pm["column_cell"]):
                combined += F @ R[len(idx) + cols]
            w[at] = combined.reshape(-1, len(at)).T @ psi.reshape(-1, n_sources)
            factors = a["current_factor"][j].copy()
            factors[:, at] = a["difference_factor"][j]
            work += dw * w + factors.T @ t["compact_field_coordinates"][j]
            print("Fine field on old FACs/sheets: toroidal shell", i, flush=True)
        component = "toroidal"
    write_packet(
        output,
        dict(work=work, indices=indices, drives=x["drives"], replaced=at),
        dict(
            scope=old_current_work.__doc__,
            component=component,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            candidate_sha256=xm["sha256"],
            directions_sha256=ym["sha256"],
            field_sha256=fm["sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare_source_rules(output, rates, first, second):
    """Measure only the effect of changing the FAC source quadrature.

    At fixed harmonic and radial resolution, G is the same linear
    Green operator for both current spectra. Reconstruct the change
    directly from the signed source difference: (J2-J1)ᵀ G (J2-J1).
    """
    pr = {}
    x, xm = read_arrays(rates, pr, keys=["source_radii", "offsets", "radial_edges", "degree"])
    keys = ["source_radii", "current_df", "source_work", "volume_work"]
    a, am = read_arrays(first, pr, keys=[*keys, "source_dual"])
    b, bm = read_arrays(second, pr, keys=keys)
    for key in ("geometry_sha256", "solution_sha256", "candidate_sha256", "directions_sha256"):
        assert am[key] == bm[key]
    assert am["component"] == bm["component"] == "poloidal"
    assert xm["sha256"] == bm["candidate_sha256"]
    for packet in (a, b):
        np.testing.assert_array_equal(x["source_radii"], packet["source_radii"])
    n = b["current_df"].shape[-1]
    # A small difference of large energies can lose every useful
    # digit; cross-work and delta self-work are separate observables.
    delta = b.pop("current_df")
    delta -= a.pop("current_df")
    cross = delta.reshape(-1, n).T @ a.pop("source_dual").reshape(-1, n)
    source, volume, _ = _green_work(
        x["radial_edges"], x["degree"], np.split(delta, x["offsets"][1:-1]), keep_dual=False
    )
    self_work = source.sum(0)
    first_work = a["source_work"].sum(0)
    second_work = b["source_work"].sum(0)
    write_packet(
        output,
        dict(
            first_work=first_work,
            second_work=second_work,
            difference_work=self_work,
            difference_volume_work=volume.sum(0),
            difference_on_first=cross,
            work_identity_defect=(second_work - first_work) - (cross + cross.T + self_work),
            first_volume_work=a["volume_work"].sum(0),
            second_volume_work=b["volume_work"].sum(0),
        ),
        dict(
            scope=compare_source_rules.__doc__,
            rules=[am["source_quadrature"], bm["source_quadrature"]],
            directions_sha256=bm["directions_sha256"],
            candidate_sha256=bm["candidate_sha256"],
            geometry_sha256=bm["geometry_sha256"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["sector-source-check"]:
        p = argparse.ArgumentParser(description=sector_source_check.__doc__)
        for name in (
            "output",
            "step",
            "equations",
            "directions",
            "green",
            "spectra",
            "parent_field",
            "circuit_field",
        ):
            p.add_argument(name, type=Path)
        p.add_argument("--source-rule", type=int, nargs=2, required=True)
        sector_source_check(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["sector-work"]:
        p = argparse.ArgumentParser(description=sector_green_work.__doc__)
        for name in ("output", "step", "directions", "spectra"):
            p.add_argument(name, type=Path)
        p.add_argument(
            "parent_sources",
            nargs="+",
            type=Path,
            help="Base current actions, Green grid, then direction/spectrum pairs.",
        )
        p.add_argument("--source-rule", type=int, nargs=2, required=True)
        sector_green_work(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["longitude-band"]:
        p = argparse.ArgumentParser(description=longitude_band_field.__doc__)
        for name in ("output", "sources", "rates", "parent_field"):
            p.add_argument(name, type=Path)
        p.add_argument("--source-rule", type=int, nargs=2, required=True)
        p.add_argument("--workers", type=int, default=1)
        rule = p.add_mutually_exclusive_group()
        rule.add_argument("--native-probes", type=Path, nargs=2, metavar=("STEP", "TRACES"))
        rule.add_argument(
            "--energy-degree",
            type=int,
            help="Measure the FAC energy by degree without changing the parent solve.",
        )
        longitude_band_field(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    if sys.argv[1:2] == ["compare-source-rules"]:
        p = argparse.ArgumentParser(description=compare_source_rules.__doc__)
        for name in ("output", "rates", "first", "second"):
            p.add_argument(name, type=Path)
        compare_source_rules(**vars(p.parse_args(sys.argv[2:])))
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "solution", "rates", "directions"):
        p.add_argument(name, type=Path)
    p.add_argument("--toroidal", type=Path, metavar="COMPACT_FIELD_PACKET")
    p.add_argument("--workers", type=int, default=2, help="Independent poloidal source nodes")
    p.add_argument(
        "--energy-degree", type=int, help="Measure only the poloidal work at this degree."
    )
    p.add_argument(
        "--source-rule",
        type=int,
        nargs=2,
        metavar=("MERIDIONAL_ORDER", "LONGITUDES"),
        help="Poloidal source integration only. Leaves field degree and radial nodes unchanged.",
    )
    p.add_argument(
        "--retained-poloidal",
        type=Path,
        nargs=2,
        metavar=("SOURCES", "FIELD"),
        help="Reuse exactly retained FAC spectra at the same Green nodes.",
    )
    p.add_argument("--old-current-work", type=Path, metavar="FINE_FIELD")
    p.add_argument("--interval", nargs=2, type=int)
    p.add_argument(
        "--source-intervals",
        type=int,
        nargs=2,
        metavar=("FIRST", "STOP"),
        help="Store source spectra on these Green intervals, without evaluating work.",
    )
    a = p.parse_args()
    if a.source_rule is not None and (a.toroidal or a.old_current_work):
        p.error("--source-rule only applies when integrating poloidal FAC sources.")
    if a.energy_degree is not None and (a.toroidal or a.old_current_work):
        p.error("--energy-degree measures poloidal source work, not a toroidal or retained field.")
    if a.old_current_work:
        if a.source_intervals is not None:
            p.error("Choose source spectra or old-current work, not both.")
        old_current_work(
            a.output,
            a.solution,
            a.rates,
            a.directions,
            a.old_current_work,
            a.toroidal,
            a.interval,
            a.workers,
        )
    elif a.interval is not None:
        p.error("--interval selects old-current Green work.")
    else:
        fields(
            a.output,
            a.solution,
            a.rates,
            a.directions,
            a.toroidal,
            a.workers,
            retained_poloidal=a.retained_poloidal,
            source_rule=(10, 384) if a.source_rule is None else a.source_rule,
            energy_degree=a.energy_degree,
            source_intervals=a.source_intervals,
        )
