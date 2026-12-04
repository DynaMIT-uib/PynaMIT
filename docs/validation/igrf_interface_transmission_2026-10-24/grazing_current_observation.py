"""Observe the added bounded FACs on the same finite Faraday circuits.

Reconstruct the flux from actual volume-current moments with the
independent Green/Poisson observer. Retain the old source columns
measured on exactly the same paths and at the same integration rule.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_current_trials import additional_currents, full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, harmonic_flux_weights
from regular_cap_enrichment import regular_cap_modes
from regular_cap_weak_faraday import closed_rate_moments
from scripts.tools.observe_coupled_fields import OUTER, read_arrays


def grouped_flux(cap):
    """Evaluate shared nodes once, preserving signed return currents."""
    sites = {}
    start = 0
    for leg, a, v, w in cap.patches:
        key = (leg, len(a), a[0], a[-1], v[0], v[-1])
        aa, vv, weights, columns = sites.setdefault(key, (a, v, [], []))
        np.testing.assert_array_equal(aa, a)
        np.testing.assert_array_equal(vv, v)
        weights.append(w)
        columns.extend(range(start, start + w.shape[1]))
        start += w.shape[1]
    patches = [(key[0], a, v, np.column_stack(w)) for key, (a, v, w, _) in sites.items()]
    index = np.argsort([j for _, _, _, cols in sites.values() for j in cols])
    # A block limits the working Cartesian field arrays without
    # changing any physical quadrature point or dropping a mode.
    geo = {"cap": cap.geometry}
    blocks = [CapFootprints(geo, patches[j : j + 14]) for j in range(0, len(patches), 14)]

    def flux(h, r, T, P):
        paired = np.column_stack([b.harmonic_work(h, r, T, P) for b in blocks])
        return cap.balanced(paired[:, index])

    return flux


def measure(folder, output, group, rule):
    """Refine the observed field and its FAC integral separately."""
    pr = {}
    geo, _, bundles, gh = physical_current_sources(folder, pr)
    orders = (64, 80) if rule == "higher" else (64,)
    parents, reports, cells = [], [], []
    for order in orders:
        parent, report = read_arrays(
            folder / f"cap-band1-tensor5-{group}-{rule}-q{order}-20261125.npz",
            pr,
            keys=["flux", "electric"],
        )
        assert report["geometry_sha256"] == gh and report["finite_only"]
        if parents:
            assert reports[0]["paths"] == report["paths"] and reports[0]["rule"] == report["rule"]
            assert reports[0]["current_labels"] == report["current_labels"]
            np.testing.assert_array_equal(parents[0]["electric"], parent["electric"])
        reports.append(report)
        parents.append(parent)
        cap, labels = additional_currents(geo, order)
        cells.append(grouped_flux(cap))
    old = reports[0]
    L, radial, _, _, panel, path_order = old["rule"]
    paths = old["paths"]
    nodes, _ = footprints(
        geo, paths, old["width_km"], old["units"]["reference_radius_m"], path_order
    )
    nodes = nodes[len(paths) :]
    h = SHBasis(L, L, legendre_method="scipy")
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    rr, dr = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    flux = np.zeros((len(orders), len(nodes), len(labels)))
    for k, (r, T, P) in enumerate(harmonic_flux_weights(geo, nodes, h, radial, rr, dr)):
        for f, pair in zip(flux, cells, strict=True):
            f += pair(h, r, T, P)
        if k % 24 == 0:
            print("Independent additional FAC flux", k + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(
            flux=np.stack(
                [np.column_stack((base["flux"], f)) for base, f in zip(parents, flux, strict=True)]
            ),
            electric=parents[0]["electric"],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=paths,
            width_km=old["width_km"],
            surface_and_radial_rule=old["rule"],
            source_orders=orders,
            parent_labels=old["current_labels"],
            added_labels=labels,
            provenance=pr,
        ),
        source=__file__,
    )


def mapped_flux_rows(geo, h, r, T, P, global_sources, nv):
    """Pair the mapped global FACs and sheets with a test field."""
    zero = np.zeros_like(P if T is None else T)
    work = np.stack((zero if T is None else T, zero, zero if P is None else P))
    global_flux = []
    for sources, order in global_sources:
        op, _ = shell_current_operator(
            geo, h, r, sources, order=order, longitudes=nv, method="ducc"
        )
        global_flux.append(op.adjoint()(work).T)
    return global_flux


def physical_flux_rows(geo, h, r, T, P, global_sources, bundles, local_flux, *, shell_rule):
    """Evaluate one set of flux functionals on every physical source."""
    angular, nv, closed_order = shell_rule
    global_flux = mapped_flux_rows(geo, h, r, T, P, global_sources, nv)
    jr, df = closed_rate_moments(geo, h, r, np.eye(90), bundles, closed_order, nv, angular)
    closed = (0 if T is None else T.T @ jr) + (0 if P is None else P.T @ df / np.sqrt(OUTER - r))
    return np.column_stack((global_flux[0], closed, global_flux[1], local_flux(h, r, T, P)))


def spectral_band(folder, output, group, degrees, *, poloidal_only):
    """Measure a disjoint magnetic band on the same physical paths."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    _, m = read_arrays(folder / f"cap-band1-tensor5-{group}-higher-q80-20261125.npz", pr, keys=[])
    assert m["geometry_sha256"] == gh
    _, radial, angular, nv, panel, path_order = m["rule"]
    paths = m["paths"]
    nodes, _ = footprints(geo, paths, m["width_km"], m["units"]["reference_radius_m"], path_order)
    first, last = degrees
    h = SHBasis(last, last, min_degree=first, legendre_method="scipy")
    edges = [x for b in bundles[:5] for x in (b.apex - b.du, b.apex + b.du)]
    rr, dr = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    basis, modes, _ = regular_cap_modes(folder, geo, pr)
    smooth = basis.coordinates(modes)
    cap, settings = full_trial(folder, 80)
    trial = CapFootprints(
        geo, cap.patches[: -len(settings["held_out_paths"])], transfers=cap.transfers
    )
    local_flux = grouped_flux(trial)
    result = np.zeros((len(paths), native["count"] + 90 + smooth["count"] + trial.count))
    fields = harmonic_flux_weights(geo, nodes[len(paths) :], h, radial, rr, dr)
    for k, (r, T, P) in enumerate(fields):
        if poloidal_only:
            T = np.zeros_like(T)
        result += physical_flux_rows(
            geo,
            h,
            r,
            T,
            P,
            ((native, 128), (smooth, angular)),
            bundles,
            local_flux,
            shell_rule=(angular, nv, panel + 2),
        )
        if k % 24 == 0:
            print("Independent spectral increment", k + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(increment=result),
        dict(
            scope=spectral_band.__doc__,
            geometry_sha256=gh,
            paths=paths,
            rule=m["rule"],
            degrees=degrees,
            components="poloidal only" if poloidal_only else "toroidal and poloidal",
            global_source_orders=[128, angular],
            local_order=80,
            current_labels=settings["current_labels"],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--group", choices=["original", "new", "fresh"], required=True)
    parser.add_argument(
        "--rule", choices=["high", "higher", "increment", "poloidal"], required=True
    )
    parser.add_argument("--degrees", nargs=2, type=int, metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    if args.rule == "poloidal":
        if not args.degrees:
            parser.error("--poloidal requires its magnetic --degrees FIRST LAST")
        spectral_band(args.folder, args.output, args.group, args.degrees, poloidal_only=True)
    elif args.rule == "increment":
        spectral_band(args.folder, args.output, args.group, [145, 176], poloidal_only=False)
    else:
        measure(args.folder, args.output, args.group, args.rule)
