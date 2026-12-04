"""Test both components of closed IGRF mapping at the gradient switch.

Both lower arcs have zero incremental electric work. In the gauge
A_t = -r Br (n x grad Y)/N, their magnetic line integrals also vanish
because the lower Br-rate increment is zero. Thus each closed voltage is
the difference of two finite-footprint integrals of dot(A) from leg 0 to
leg 1. This simplification does not apply to a general trajectory.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from closed_current_completion import trial_modes
from closed_exchange_currents import ClosedExchangeCurrents, closed_test_density
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import meridional_transport
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_closed_flux import panel_poloidal_weights, poloidal_weights
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import regular_cap_modes
from regular_cap_weak_faraday import closed_meridian_rule, distributed_closed_fac
from scipy.linalg import cholesky
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_circuit_work import footprint_legs
from scripts.tools.closed_ribbon_bundle import (
    INNER,
    OUTER,
    ClosedRibbonBundle,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_faraday import surface_coordinates
from scripts.tools.observe_coupled_fields import read_arrays


def path_endpoints(geo, control, radius_km):
    """One existing control; two directions at a new, fixed location."""
    u, v = (INNER + OUTER) / 2, 5 * np.pi / 6
    _, xu, xv = surface_coordinates(geo, 0, u, v)
    # Same physical footprint for both orientations. Set the separation
    # to 600 km in the local leg-0 metric, then report actual distances.
    su, sv = 600 / (radius_km * np.array([np.linalg.norm(xu), np.linalg.norm(xv)]))
    b = ClosedRibbonBundle.at_footprint(geo, u, v, sv, fwhm_km=500, earth_radius_km=radius_km)
    pairs = []
    for a, lon, dx, dy, du, dv in (
        (control.apex, control.longitude, 0, control.span, control.du, control.dv),
        (u, v, su, 0, b.du, b.dv),
        (u, v, 0, sv, b.du, b.dv),
    ):
        pairs.append([(a + s * dx, lon + s * dy, du, dv) for s in (-0.5, 0.5)])
    return np.asarray(pairs)


def observation_endpoints(geo, bundles, radius_km):
    """Locate the original circuits and four shifted footprints."""
    shifted = [
        ClosedRibbonBundle.at_footprint(
            geo,
            INNER + t * (OUTER - INNER),
            v,
            np.pi / 24,
            fwhm_km=width,
            earth_radius_km=radius_km,
        )
        for t, width in ((5 / 8, 250), (7 / 8, 100))
        for v in (3 * np.pi / 4, 7 * np.pi / 4)
    ]

    def ends(paths):
        return [
            [[b.apex, b.longitude + s * b.span, b.du, b.dv] for s in (-0.5, 0.5)] for b in paths
        ]

    # IDs 6 and 7 are two independent observations of the same path.
    return np.concatenate(
        (ends(bundles), path_endpoints(geo, bundles[-1], radius_km), ends(shifted))
    )


def footprint_separations(geo, pairs, radius_km):
    """Great-circle centre separation [km] on each ionospheric leg."""
    ends = np.reshape(pairs, (-1, 4))
    distance = []
    for leg in (0, 1):
        x = surface_coordinates(geo, leg, ends[:, 0], ends[:, 1])[0]["points"]
        a, b = x[::2], x[1::2]
        angle = np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))
        distance.append(INNER * radius_km * angle)
    return np.column_stack(distance)


def check_tube_geometry(folder, output, footprints=()):
    """Check field alignment and B flux on the observed tubes."""
    from scripts.tools.check_igrf_mapping import igrf_snapshot
    from scripts.tools.check_igrf_tube_field import tube_jacobian

    pr = {}
    geo, _, _, gh = physical_current_sources(folder, pr)
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert units["geometry_sha256"] == gh
    radius_km = units["units"]["reference_radius_m"] / 1e3
    if footprints:
        # Read the footprints actually used by the observer. Agreement
        # on some other traced field lines is not the same check.
        ids, ends = [], []
        for name in footprints:
            _, m = read_arrays(name, pr, keys=[])
            assert m["geometry_sha256"] == gh
            ids.extend(m["paths"])
            ends.extend(m["endpoints"])
        assert len(ids) == len(set(ids))
        ids, ends = np.asarray(ids), np.asarray(ends)
    else:
        _, m = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
        assert m["geometry_sha256"] == gh
        ids = np.array([0, 7, 8, 9, 1, 2, 3, 4, 5, 10, 11, 12, 13])
        bundles = [ClosedRibbonBundle(**p) for p in m["paths"]]
        ends = observation_endpoints(geo, bundles, radius_km)[ids]
    offsets = np.array([[0, 0], [-0.5, 0], [0.5, 0], [0, -0.5], [0, 0.5]])
    uv = ends[:, :, None, :2] + ends[:, :, None, 2:] * offsets
    beta = np.arcsin(np.sqrt((uv[..., 0] - INNER) / (OUTER - INNER)))
    s = np.linspace(0, 1, 7)
    labels = np.stack(np.broadcast_arrays(beta[..., None], uv[..., 1, None], s), axis=-1)
    x, J = tube_jacobian(geo["closed"], labels.reshape(-1, 3))
    B = igrf_snapshot()(x)[0]
    tangent = J[:, 2]
    angle = np.linalg.norm(np.cross(B, tangent), axis=-1) / (
        np.linalg.norm(B, axis=-1) * np.linalg.norm(tangent, axis=-1)
    )
    # The two label tangents span an actual tube cross-section. At
    # the apex this is not a patch on a sphere of constant radius.
    flux = (B * np.cross(J[:, 0], J[:, 1])).sum(axis=-1).reshape(*labels.shape[:-1], 2)
    relative = abs((flux - flux[..., :1, :]) / flux[..., :1, :])
    write_packet(
        output,
        dict(
            paths=ids,
            footprints=ends,
            geodesic_separation_km=footprint_separations(geo, ends, radius_km),
            offsets=offsets,
            fraction=s,
            sine_alignment_error=angle.reshape(flux.shape),
            background_flux_per_label_area=flux,
        ),
        dict(
            scope=check_tube_geometry.__doc__,
            geometry_sha256=gh,
            maximum_sine=float(angle.max()),
            maximum_relative_flux_change=float(relative.max()),
            samples=int(angle.size),
            provenance=pr,
        ),
        source=__file__,
    )


def poloidal_perimeters(geo, h, ends, radial, path_order):
    """Measure the radial-field functional on each curved perimeter."""
    ell = np.asarray(h.n)
    N = ell * (ell + 1)
    radii, moments = [], []
    for end in ends:
        a, _, du, _ = end
        rr, dr = gap_shell_quadrature(radial, apex_edges=(a - du, a + du), min_panel_order=36)
        valid = rr < a + du
        rr, dr = rr[valid], dr[valid]
        moment = np.zeros((len(rr), len(ell)))
        for i, r in enumerate(rr):
            for x, dl in footprint_legs(geo, r, end, path_order):
                moment[i] += perimeter_harmonics(x, dl, None, h)[0][2]
        radii.append(rr)
        moments.append((-dr * rr)[:, None] * moment / N)
    return radii, moments


def footprint_weights(geo, training, h, pairs, part, radial, path_order, *, source_panels=None):
    """Traced-leg magnetic flux, optionally split at source edges."""
    ell = np.asarray(h.n)
    ends = pairs.reshape(-1, 4)
    N = ell * (ell + 1)
    compact = [u for b in training[:5] for u in (b.apex - b.du, b.apex + b.du)]
    edges, order = ([], 10) if source_panels is None else source_panels
    edges = np.unique(np.r_[INNER, compact, edges, OUTER])
    if part == "poloidal":
        radii, moments = poloidal_perimeters(geo, h, ends, radial, path_order)
        if source_panels is None:
            rr, W = poloidal_weights(ell, radii, moments, radial)
        else:
            rr, W = panel_poloidal_weights(ell, radii, moments, edges, order)
        weights = zip(rr, W, strict=True)
    else:
        edges = np.r_[edges, ends[:, 0] - ends[:, 2], ends[:, 0] + ends[:, 2]]
        rr, dr = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=order)
        inside = rr < max(ends[:, 0] + ends[:, 2])
        rr, dr = rr[inside], dr[inside]

        def toroidal(r, w):
            rows = np.zeros((len(ell), len(ends)))
            for j, end in enumerate(ends):
                for x, dl in footprint_legs(geo, r, end, path_order):
                    normal = x / np.linalg.norm(x, axis=1)[:, None]
                    line = np.sum(dl * normal, axis=1)
                    rows[:, j] += source_pairings(x, h, line[:, None], method="ducc")[:, 0]
            return (w * r * r / N)[:, None] * rows

        weights = ((r, toroidal(r, w)) for r, w in zip(rr, dr, strict=True))
    return rr, weights


def distributed_footprint_work(geo, h, r, T, P, idx, *, order=16, nv=352):
    """Pair the refined distributed closed FACs with a test field."""
    beta, bw = closed_meridian_rule(r, order, turn_panels=2)
    b = np.repeat(beta, nv)
    v = np.tile(2 * np.pi * np.arange(nv) / nv, len(beta))
    u = r + (OUTER - r) * np.sin(b) ** 2
    fac = np.column_stack(
        (distributed_closed_fac(u, v), meridional_transport(u, v, 5, 5)[1][:, idx])
    )
    tests = closed_test_density(geo, h, r, b, v, T, P)
    return tests.T @ ((np.repeat(bw, nv) * (2 * np.pi / nv))[:, None] * fac)


def measure(folder, output, part):
    """Measure switch voltages without using magnetic work rows."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    _, cm = read_arrays(folder / "closed-exchange-closed-check-20261125.npz", pr, keys=[])
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert gh == cm["geometry_sha256"] == units["geometry_sha256"]
    for path in (
        Path("scripts/tools/closed_circuit_work.py"),
        Path(__file__).with_name("closed_exchange_currents.py"),
    ):
        pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    radius_km = units["units"]["reference_radius_m"] / 1e3
    pairs = path_endpoints(geo, ClosedRibbonBundle(**cm["paths"][-1]), radius_km)
    distances = footprint_separations(geo, pairs, radius_km).T.tolist()
    degrees, radial, path_order = (72, 144), 80, 40
    h = SHBasis(max(degrees), max(degrees), legendre_method="scipy")
    ell = np.asarray(h.n)
    rr, weights = footprint_weights(geo, training, h, pairs, part, radial, path_order)
    reg, modes, _ = regular_cap_modes(folder, geo, pr)
    src = ((native, 128), (reg.coordinates(modes), 72))
    cap, settings = full_trial(folder, 80)
    cap = CapFootprints(
        geo,
        cap.patches[: -len(settings["held_out_paths"])],
        bands=cap.bands,
        transfers=cap.transfers,
    )
    local = grouped_flux(cap)
    idx, _, controls = trial_modes()
    idx = idx[len(controls) :]
    exchange = ClosedExchangeCurrents()
    n = native["count"] + 90 + src[1][0]["count"] + cap.count + len(idx) + len(exchange.labels)
    flux = np.zeros((len(degrees) * len(pairs), n))
    for i, (r, field) in enumerate(weights):
        W = field[:, ::2] - field[:, 1::2]
        W = np.column_stack([W * (ell <= degree)[:, None] for degree in degrees])
        T, P = (None, W) if part == "poloidal" else (W, None)
        first = physical_flux_rows(geo, h, r, T, P, src, training, local, shell_rule=(72, 352, 12))
        # Reintegrate all smooth closed FACs with the same refined
        # physical sources as the independent 500 km longitude control.
        closed = distributed_footprint_work(geo, h, r, T, P, idx)
        first[:, 88:173] = closed[:, :85]
        flux += np.column_stack(
            (first, closed[:, 85:], exchange.flux_work(geo, h, r, T, P, 14, 40))
        )
        if i % 24 == 0:
            print("Closed footprint voltage", part, i + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(flux=flux.reshape(len(degrees), len(pairs), n)),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            component=part,
            degrees=degrees,
            endpoints=pairs.tolist(),
            paths=[
                "previous remote longitude control",
                "held-out apex height",
                "held-out longitude",
            ],
            fwhm_km=500,
            geodesic_separation_km=distances,
            radial_order=radial,
            path_order=path_order,
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output, *, refined=False):
    """Compare signed physical circuits on the same switch rates."""
    pr = {}

    def read(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    P, pm = read("closed-footprint-voltage-poloidal", ["flux"])
    T, tm = read("closed-footprint-voltage-toroidal", ["flux"])
    nominal, sm = read("closed-exchange-switch", ["rate"])
    reference, cm = read("closed-exchange-closed-check", ["poloidal_V", "toroidal_V"])
    G, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert pm["endpoints"] == tm["endpoints"] and pm["degrees"] == tm["degrees"] == cm["degrees"]
    assert all(m["geometry_sha256"] == pm["geometry_sha256"] for m in (tm, sm, cm, gm))
    L = cholesky(G["physical_drive_gram"], lower=True)
    unit = sm["voltage_unit"]
    calibration = []
    for F, key in ((P["flux"], "poloidal_V"), (T["flux"], "toroidal_V")):
        voltage = unit * (F[:, 0] @ nominal["rate"])
        calibration.append(
            np.linalg.norm(
                unit_drive_operator(voltage - reference[key][:, -1, :, -1, :], L), axis=-1
            ).tolist()
        )
    rate = nominal["rate"]
    if refined:
        a, m = read("closed-exchange-refined-source-switch", ["rate"])
        assert m["geometry_sha256"] == pm["geometry_sha256"] and m["spaces"] == cm["spaces"]
        rate = a["rate"]
    p = unit * np.einsum("dpc,scj->sdpj", P["flux"], rate, optimize=True)
    t = unit * np.einsum("dpc,scj->sdpj", T["flux"], rate, optimize=True)
    Z = unit_drive_operator(p + t, L)
    write_packet(
        output,
        dict(poloidal_V=p, toroidal_V=t),
        dict(
            scope=compare.__doc__,
            geometry_sha256=pm["geometry_sha256"],
            spaces=cm["spaces"],
            degrees=pm["degrees"],
            paths=pm["paths"],
            endpoints=pm["endpoints"],
            geodesic_separation_km=pm["geodesic_separation_km"],
            refined_source_solve=refined,
            per_loop_max_V=np.linalg.norm(Z, axis=-1).tolist(),
            signed_observer_step_max_V=np.linalg.norm(Z[:, 1] - Z[:, 0], axis=-1).tolist(),
            nominal_control_replay_max_V=calibration,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=["poloidal", "toroidal", "compare", "compare-refined", "geometry"]
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--footprints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.task.startswith("compare"):
        compare(args.folder, args.output, refined=args.task == "compare-refined")
    elif args.task == "geometry":
        check_tube_geometry(args.folder, args.output, args.footprints)
    else:
        measure(args.folder, args.output, args.task)
