"""Test closed-line Faraday in two directions at the same scale.

Use the midpoints and widths from a geometry-only longitude survey.
Separate the two lobes either in apex radius or in apex longitude.
Match their great-circle separation on the first ionospheric leg; the
conjugate separation and the angle between chart directions are outputs.
Neither the geometry nor a solve uses the voltages on these circuits.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_footprint_voltage import footprint_separations
from closed_ribbon_survey import geographic_shell_integrals
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from scipy.optimize import brentq
from scripts.tools.observe_coupled_faraday import INNER, OUTER, surface_coordinates
from scripts.tools.observe_coupled_fields import read_arrays


def equal_length_pairs(geometry, centre, separation_km, earth_radius_km):
    """Match two charge-balanced pairs on the first ionospheric leg."""
    u, _, du, dv = centre
    if separation_km <= 0 or min(du, dv) <= 0:
        raise ValueError("Use a positive separation and finite footprint widths.")

    def distance_error(half_span, direction):
        pair = centre + half_span * direction
        return footprint_separations(geometry, pair, earth_radius_km)[0, 0] - separation_km

    pairs = []
    for axis, limit in enumerate((min(u - INNER, OUTER - u) - du, np.pi / 2 - dv)):
        direction = np.zeros((2, 4))
        direction[:, axis] = [-1, 1]
        if limit <= 0 or distance_error(limit, direction) <= 0:
            raise ValueError("The requested separation does not fit a complete closed footprint.")
        half_span = brentq(distance_error, 0, limit, args=(direction,))
        pairs.append(centre + half_span * direction)
    return np.stack(pairs)


def footprints(output, ring, units, *, separation_km):
    """Keep the original first circuit as a signed replay control."""
    pr = {}
    a, am = read_arrays(ring, pr, keys=["endpoints", "apex_longitude_rad"])
    _, um = read_arrays(units, pr, keys=[])
    geometry, _, _, gh = physical_current_sources(ring.parent, pr)
    assert gh == am["geometry_sha256"] == um["geometry_sha256"]
    radius_km = um["units"]["reference_radius_m"] / 1000
    ends = a["endpoints"]
    centres = ends[1:].mean(axis=1)
    centres[:, 1] = a["apex_longitude_rad"][1:]
    np.testing.assert_array_equal(ends[:, 0, [0, 2, 3]], ends[:, 1, [0, 2, 3]])
    pairs = np.stack([equal_length_pairs(geometry, p, separation_km, radius_km) for p in centres])
    _, xu, xv = surface_coordinates(geometry, 0, centres[:, 0], centres[:, 1])
    angle = np.arctan2(np.linalg.norm(np.cross(xu, xv), axis=1), (xu * xv).sum(axis=1))
    distance = footprint_separations(geometry, pairs, radius_km).reshape(len(centres), 2, 2)
    np.testing.assert_allclose(distance[:, :, 0], separation_km, rtol=1e-9)
    write_packet(
        output,
        dict(
            endpoints=np.vstack((ends[:1], pairs.reshape(-1, 2, 4))),
            apex_longitude_rad=np.r_[a["apex_longitude_rad"][0], np.repeat(centres[:, 1], 2)],
            centres=centres,
            separation_km=distance,
            chart_angle_deg=np.rad2deg(angle),
        ),
        dict(
            scope=footprints.__doc__,
            geometry_sha256=gh,
            solution_sha256=am["solution_sha256"],
            ring_sha256=am["sha256"],
            voltage_unit=am["voltage_unit"],
            fwhm_km_at_leg_zero=am["fwhm_km_at_leg_zero"],
            requested_separation_km=separation_km,
            directions=["apex radius", "apex longitude"],
            index_order="original control, then both directions at each successive ring longitude",
            provenance=pr,
        ),
        source=__file__,
    )


def apertures(output, solution, named, *, path, ratios):
    """Narrow a traced footprint without moving either current lobe."""
    pr = {}
    _, sm = read_arrays(solution, pr, keys=[])
    a, am = read_arrays(named, pr, keys=["endpoints"])
    assert am["solution_sha256"] == sm["sha256"] and am["voltage_unit"] == sm["voltage_unit"]
    ratios = np.asarray(ratios)
    if not np.all((ratios > 0) & (ratios < 1)):
        raise ValueError("Narrow each complete lobe by a positive fraction less than one.")
    # At fixed centres the footprint FWHM is linear in each support
    # half-width. Shrinking both preserves charge and the traced pair.
    original = a["endpoints"]
    base = original[am["paths"].index(path)]
    narrow = np.repeat(base[None], len(ratios), axis=0)
    narrow[..., 2:] *= ratios[:, None, None]
    ends = np.concatenate((original, narrow))
    write_packet(
        output,
        dict(
            endpoints=ends,
            source_path=np.r_[am["paths"], np.repeat(path, len(ratios))],
            width_ratio=np.r_[np.ones(len(original)), ratios],
            apex_longitude_rad=np.angle(np.exp(1j * ends[..., 1]).mean(axis=1)) % (2 * np.pi),
        ),
        dict(
            scope=apertures.__doc__,
            solution_sha256=sm["sha256"],
            geometry_sha256=sm["geometry_sha256"],
            voltage_unit=sm["voltage_unit"],
            index_order="original named circuits, then narrower supports on the selected circuit",
            provenance=pr,
        ),
        source=__file__,
    )


def compare(output, geometry, step, reference, perimeter, source_work, parts):
    """Compare both directions and keep the control separate."""
    pr = {}
    g, gm = read_arrays(
        geometry, pr, keys=["centres", "endpoints", "separation_km", "chart_angle_deg"]
    )
    k, km = read_arrays(step, pr, keys=["drives"])
    r, rm = read_arrays(
        reference, pr, keys=["drives", "fixed_drive", "degree", "poloidal_V", "toroidal_V"]
    )
    p, pm = read_arrays(perimeter, pr, keys=["poloidal_V"])
    w, wm = read_arrays(source_work, pr, keys=["rate_work"])
    assert gm["geometry_sha256"] == km["geometry_sha256"] == rm["geometry_sha256"]
    assert gm["solution_sha256"] == km["solution_sha256"]
    assert all(m["step_sha256"] == km["sha256"] for m in (rm, pm, wm))
    assert pm["footprints_sha256"] == wm["footprints_sha256"] == gm["sha256"]
    assert rm["footprints_sha256"][0] == gm["ring_sha256"]
    np.testing.assert_array_equal(r["drives"], k["drives"])
    sums, _, longitude, sm = geographic_shell_integrals(
        parts, km, k["drives"], [gm["sha256"]], [len(g["endpoints"])], pr
    )
    assert sm["source_refinement"] == rm["source_refinement"]
    assert sm["released_fac_quadrature"] == rm["released_fac_quadrature"]
    assert gm["voltage_unit"] == sm["voltage_unit"] == rm["voltage_unit"]
    P = p["poloidal_V"]
    T = sums["toroidal_by_degree_V"].cumsum(axis=0)
    np.testing.assert_array_equal(r["degree"], np.arange(len(T)))
    ns = len(g["centres"])
    np.testing.assert_array_equal(longitude[1:], np.repeat(g["centres"][:, 1], 2))
    shape = (ns, 2, *P.shape[1:])
    site_P = P[1:].reshape(shape)
    site_T = T[:, 1:].reshape(len(T), *shape)
    write_packet(
        output,
        dict(
            centres=g["centres"],
            separation_km=g["separation_km"],
            chart_angle_deg=g["chart_angle_deg"],
            drives=k["drives"],
            fixed_drive=r["fixed_drive"],
            degree=r["degree"],
            poloidal_V=site_P,
            toroidal_V=site_T,
            total_V=site_P + site_T,
            source_minus_perimeter_poloidal_V=(gm["voltage_unit"] * w["rate_work"] - P)[
                1:
            ].reshape(shape),
            control_poloidal_replay_V=P[0] - r["poloidal_V"][0],
            control_toroidal_replay_V=T[:, 0] - r["toroidal_V"][:, 0],
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=gm["geometry_sha256"],
            footprints_sha256=gm["sha256"],
            step_sha256=km["sha256"],
            quadrature=sm["quadrature"],
            source_refinement=sm["source_refinement"],
            site_axes="site, direction, parent/new rate, drive; toroidal and total start with degree",
            directions=gm["directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def radial_band(output, comparison, radial, parts, *, cutoffs):
    """Locate a change of angular cutoff among radial blocks."""
    pr = {}
    a, m = read_arrays(comparison, pr, keys=["degree", "drives", "fixed_drive", "toroidal_V"])
    grid, gm = read_arrays(radial, pr, keys=["radii"])
    radii = grid["radii"]
    low, high = cutoffs
    if not 0 <= low < high <= a["degree"][-1]:
        raise ValueError("Use two increasing cutoffs inside the measured spectrum.")
    measured = a["toroidal_V"][high] - a["toroidal_V"][low]
    recorded = set(m["provenance"].values())
    indices, voltage = [], []
    for path in parts:
        b, bm = read_arrays(path, pr, keys=["indices", "toroidal_by_degree_V"])
        if not {bm["sha256"], pr[str(path.with_suffix(".json"))]} <= recorded:
            raise ValueError("Use the shell contributions of the specified comparison.")
        assert bm["radial_sha256"] == gm["sha256"]
        indices.append(b["indices"])
        # Exclude the control; remaining rows are paired directions.
        voltage.append(
            b["toroidal_by_degree_V"][low + 1 : high + 1, 1:].sum(0).reshape(measured.shape)
        )
    if sorted(i for block in indices for i in block) != list(range(len(radii))):
        raise ValueError("Use every shell of the comparison exactly once.")
    np.testing.assert_allclose(np.sum(voltage, axis=0), measured, rtol=1e-10, atol=1e-13)
    block_at_shell = np.empty(len(radii), dtype=int)
    for block, i in enumerate(indices):
        block_at_shell[i] = block
    write_packet(
        output,
        dict(
            cutoffs=cutoffs,
            radii=radii,
            block_at_shell=block_at_shell,
            block_V=voltage,
            drives=a["drives"],
            fixed_drive=a["fixed_drive"],
        ),
        dict(
            scope=radial_band.__doc__,
            comparison_sha256=m["sha256"],
            directions=m["directions"],
            site_axes="radial block, site, direction, parent/new rate, drive",
            provenance=pr,
        ),
        source=__file__,
    )


def native_toroidal(output, geometry, step, parts):
    """Apply the native shell rows to both free current rates."""
    from ribbon_source_observer import current_voltage

    pr = {}
    g, gm = read_arrays(geometry, pr, keys=["centres", "endpoints"])
    k, km = read_arrays(step, pr, keys=["drives", "old_physical_currents", "fine_coefficients"])
    assert (
        gm["geometry_sha256"] == km["geometry_sha256"]
        and gm["solution_sha256"] == km["solution_sha256"]
    )
    old, fine = 0, 0
    seen, rules = [], set()
    for p in parts:
        a, m = read_arrays(p, pr, keys=["indices", "original_V", "fine_V"])
        assert (
            gm["sha256"] == m["footprints_sha256"] and km["sources_sha256"] == m["sources_sha256"]
        )
        assert (
            km["radial_sha256"] == m["radial_sha256"]
            and km["solution_sha256"] == m["solution_sha256"]
        )
        rules.add((m["count"], tuple(m["rule"])))
        seen.extend(a["indices"])
        old += a["original_V"]
        fine += a["fine_V"]
    if len(rules) != 1 or sorted(seen) != list(range(next(iter(rules))[0])):
        raise ValueError("Use every native shell once on the same field mesh.")
    _, rule = rules.pop()
    T = current_voltage(old, k["old_physical_currents"][[0, -1]]) + current_voltage(
        fine, k["fine_coefficients"][[0, -1]]
    )
    write_packet(
        output,
        dict(
            original_V=old,
            fine_V=fine,
            drives=k["drives"],
            toroidal_V=T[1:].reshape(len(g["centres"]), 2, *T.shape[1:]),
            control_toroidal_V=T[0],
        ),
        dict(
            scope=native_toroidal.__doc__,
            footprints_sha256=gm["sha256"],
            step_sha256=km["sha256"],
            sources_sha256=km["sources_sha256"],
            rule=rule,
            directions=gm["directions"],
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_sweep(output, crossed, field, rows, step, geometry, perimeter, comparison):
    """Measure the re-solved currents at every poloidal field cutoff."""
    from poloidal_degree_switch import circuit_spectrum
    from shared_fac_coverage import source_pattern_map

    pr = {}
    x, xm = read_arrays(crossed, pr, keys=["cases", "drives", "source_coefficients"])
    f, fm = read_arrays(field, pr, keys=["original_currents"])
    b, bm = read_arrays(
        rows, pr, keys=["original_patterns", "original_by_degree", "fac_by_degree"]
    )
    k, km = read_arrays(step, pr, keys=["current_coordinates", "span_coefficients", "drives"])
    g, gm = read_arrays(geometry, pr, keys=["centres"])
    p, pm = read_arrays(perimeter, pr, keys=["poloidal_by_degree_V"])
    a, am = read_arrays(comparison, pr, keys=["drives", "fixed_drive", "poloidal_V"])
    assert xm["reference_step_sha256"] == pm["step_sha256"] == am["step_sha256"] == km["sha256"]
    assert xm["field_sha256"] == fm["sha256"] and fm["candidate_sha256"] == bm["grid_sha256"]
    assert xm["sources_sha256"] == fm["sources_sha256"] == bm["sources_sha256"]
    assert (
        gm["sha256"]
        == bm["footprints_sha256"]
        == pm["footprints_sha256"]
        == am["footprints_sha256"]
    )
    np.testing.assert_array_equal(k["drives"], x["drives"])
    np.testing.assert_array_equal(k["drives"], a["drives"])
    # The earlier perimeter measurement is for the actual two saved
    # rates, not for the endpoint cases of the rebuilt magnetic work.
    C = k["current_coordinates"]
    original = f["original_currents"]
    n = len(original)
    coordinate_map = np.vstack((source_pattern_map(C[:n], original), C[n:]))
    reference = coordinate_map @ k["span_coefficients"][[0, -1]]
    rates = np.concatenate((x["source_coefficients"], reference))
    flux = circuit_spectrum(original, b, rates, gm["voltage_unit"])
    # Drop the represented control. Keep signed sites, not ring RMS.
    sites = len(g["centres"])
    shape = (len(flux), sites, 2, -1, rates.shape[-1])
    flux = flux[:, 1:].reshape(shape)
    direct = p["poloidal_by_degree_V"].cumsum(axis=0)[:, 1:].reshape(shape)
    np.testing.assert_allclose(direct[-1], a["poloidal_V"], rtol=2e-12, atol=2e-13)
    write_packet(
        output,
        dict(
            cases=x["cases"],
            centres=g["centres"],
            drives=k["drives"],
            fixed_drive=a["fixed_drive"],
            degree=np.arange(len(flux)),
            poloidal_V=flux[..., :-2, :],
            reference_poloidal_V=flux[..., -2:, :],
            reference_minus_perimeter_V=flux[..., -2:, :] - direct,
        ),
        dict(
            scope=poloidal_sweep.__doc__,
            step_sha256=km["sha256"],
            crossed_sha256=xm["sha256"],
            footprints_sha256=gm["sha256"],
            directions=gm["directions"],
            axes="observation degree, site, direction, solved case (or actual parent/new), drive",
            provenance=pr,
        ),
        source=__file__,
    )


def faraday_sweep(output, crossed, poloidal, parts):
    """Measure both flux components on the same current rates."""
    from ribbon_source_observer import current_voltage

    pr = {}
    x, xm = read_arrays(
        crossed, pr, keys=["cases", "drives", "old_physical_currents", "fine_coefficients"]
    )
    p, pm = read_arrays(poloidal, pr)
    assert pm["crossed_sha256"] == xm["sha256"]
    np.testing.assert_array_equal(p["cases"], x["cases"])
    np.testing.assert_array_equal(p["drives"], x["drives"])
    P = p["poloidal_V"]
    np.testing.assert_array_equal(p["degree"], np.arange(len(P)))
    # One reading holds the observing field fixed across all solves.
    # The other measures each solve with its own poloidal cutoff.
    matched_P = np.stack([P[ell, :, :, i] for i, (ell, _) in enumerate(x["cases"])], axis=2)
    perimeter_P = p["reference_poloidal_V"][-1] - p["reference_minus_perimeter_V"][-1]
    toroidal, reference, rules = [], [], []
    for path in parts:
        t, m = read_arrays(path, pr)
        assert m["footprints_sha256"] == pm["footprints_sha256"]
        assert m["step_sha256"] == pm["step_sha256"] == xm["reference_step_sha256"]
        assert m["sources_sha256"] == xm["sources_sha256"]
        np.testing.assert_array_equal(t["drives"], x["drives"])
        # Change only the meridional field resolution, not the sources
        # or quadrature. The first row is the represented control.
        assert m["rule"][1:] == xm["rule"][1:]
        rules.append(m["rule"])
        T = current_voltage(t["original_V"][1:], x["old_physical_currents"])
        T += current_voltage(t["fine_V"][1:], x["fine_coefficients"])
        toroidal.append(T.reshape(P.shape[1:]))
        reference.append(perimeter_P + t["toroidal_V"])
    toroidal = np.stack(toroidal)
    write_packet(
        output,
        dict(
            cases=x["cases"],
            centres=p["centres"],
            drives=x["drives"],
            fixed_drive=p["fixed_drive"],
            rules=rules,
            toroidal_V=toroidal,
            fixed_poloidal_cutoff_V=P[-1] + toroidal,
            matched_poloidal_cutoff_V=matched_P + toroidal,
            reference_V=reference,
        ),
        dict(
            scope=faraday_sweep.__doc__,
            footprints_sha256=pm["footprints_sha256"],
            step_sha256=pm["step_sha256"],
            crossed_sha256=xm["sha256"],
            fixed_poloidal_degree=int(p["degree"][-1]),
            directions=pm["directions"],
            axes="native field rule, site, direction, solved case (or actual parent/new), drive",
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for fn, names in (
        (footprints, "output ring units"),
        (apertures, "output solution named"),
        (compare, "output geometry step reference perimeter source_work"),
        (radial_band, "output comparison radial"),
        (native_toroidal, "output geometry step"),
        (poloidal_sweep, "output crossed field rows step geometry perimeter comparison"),
        (faraday_sweep, "output crossed poloidal"),
    ):
        s = sub.add_parser(fn.__name__, help=fn.__doc__)
        for key in names.split():
            s.add_argument(key, type=Path)
        if fn is footprints:
            s.add_argument("--separation-km", type=float, required=True)
        elif fn is apertures:
            s.add_argument("--path", type=int, required=True)
            s.add_argument("--ratios", nargs="+", type=float, required=True)
        elif fn is not poloidal_sweep:
            s.add_argument("parts", nargs="+", type=Path)
        if fn is radial_band:
            s.add_argument("--cutoffs", nargs=2, type=int, required=True, metavar=("LOW", "HIGH"))
        s.set_defaults(fn=fn)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
