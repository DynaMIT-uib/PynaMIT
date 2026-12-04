"""Independent whole-sphere work for changing a footprint return.

The curl-free return from x0 to x1 is grad_y(G(y,x1)-G(y,x0)),
where -Delta_S G = delta - 1/area. Integrate E against that actual
current distribution. No electric Hodge decomposition is used here.
The lower solenoidal sheet has A(x) = int K_DF(y)/(4 pi |x-y|) dS:
the scalar zonal single layer commutes with angular rotation, so A is
tangential and coexact even on an open arc. Include native and tied
sheet currents. This is independent of the Poisson-charge/Stokes
representation of that magnetic term used by the gap observer.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from circuit_sheet_work import chart_gradients, sheet_current_potentials
from closed_hodge_check import CHARTS, dual_vectors, fourier, meridian, splines
from experiments.igrf.boundary_geometry import lower_potential_coefficients, lower_potential_traces
from magnetic_fields import read_arrays
from patch_grid import surface_coordinates
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_tube_field import tube_jacobian
from steady_check import INNER, OUTER, igrf_snapshot, read_steady

UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def electrode_work(nx, n, E, W):
    """Pair E with grad_y G(y,x) at each electrode."""
    Et = E - n[..., None] * np.einsum("vc,vcf->vf", n, E)[:, None, :]
    delta = nx[:, None, :] - n
    chord2 = np.einsum("pvc,pvc->pv", delta, delta)
    return np.einsum("pvc,vcf,pv->pf", delta, Et, W / (2 * np.pi * INNER * chord2), optimize=True)


def footprint_sources(h, g, fields, edges, lon, rule, path_order, longitude_order):
    """Pair E and the changing sheet current on the sphere."""
    intervals, m, nv, order = rule
    nfields = fields.shape[1]
    nt = nfields // 2
    C = sheet_current_potentials(h, g, fields, *rule)[0]
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    native = lower_potential_coefficients(
        trial, trial["projection"], fields[: int(trial["upper_interface_start"])]
    )
    field = igrf_snapshot()
    basis = splines(intervals)
    z, w = roots_legendre(path_order)
    u = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
    wu = (np.diff(edges)[:, None] * w).ravel() / 2
    endpoints = []
    points = []
    tangents = []
    for leg in (0, 1):
        endpoints.extend(surface_coordinates(g, leg, edges, lon)[0]["points"])
        tab, du, _ = surface_coordinates(g, leg, u, lon)
        points.extend(tab["points"])
        tangents.extend(du * wu[:, None])
    points, dt, nx = np.asarray(points), np.asarray(tangents), np.asarray(endpoints) / INNER
    end_p = np.zeros((len(nx), nt))
    magnetic = np.zeros((len(dt), nt))
    native_knots = np.linspace(0, 1, int(trial["lower_interface_intervals"]) + 1)
    obs_q = meridian(np.arcsin(np.sqrt((np.r_[edges, u] - INNER) / (OUTER - INNER))), "closed")[0]
    za, wa = roots_legendre(order)
    t, wt = roots_legendre(longitude_order)
    t, wt = (t + 1) / 2, wt / 2
    v = lon + np.r_[-np.pi * t * t, np.pi * t * t]
    wv = np.tile(2 * np.pi * t * wt, 2)
    V, Vv = fourier(v, m)
    for region, leg in CHARTS:
        cap = region == "cap"
        cap_knots = np.union1d(native_knots, trial.get("lower_cap_knots", ()))
        knots = (
            cap_knots**2 / (1 + np.sqrt(1 - cap_knots**2))
            if cap
            else np.r_[native_knots, trial.get("lower_closed_knots", []), obs_q]
        )
        q = np.union1d(np.unique(basis.t), knots)
        aedges = (
            2 * np.arcsin(np.sqrt(q / 2))
            if cap
            else np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
        )
        angles = ((aedges[1:] + aedges[:-1])[:, None] + np.diff(aedges)[:, None] * za).ravel() / 2
        wa_all = (np.diff(aedges)[:, None] * wa).ravel() / 2
        for a, da in zip(angles, wa_all, strict=True):
            labels = np.column_stack((np.full_like(v, a), v, np.ones_like(v)))
            x, J = tube_jacobian(g[region], labels)
            x, J = x[:, leg], J[:, :2, leg]
            n = x / INNER
            q, dq = meridian(a, region)
            dual, area = dual_vectors(J)
            dual[:, 0] *= dq
            W = da * wv * area
            tab = dict(
                points=x,
                labels=labels,
                region=np.full(len(v), int(cap)),
                leg=np.full(len(v), leg),
                surface_jacobian=J,
            )
            _, free = lower_potential_traces(
                trial, g, tab, trial["projection"], coefficients=native, include_scalar=False
            )
            grad = chart_gradients(C, (region, leg), basis, q, dual, V, Vv)
            df = np.cross(n[..., None], free + grad[:, :, 1 + nfields :], axis=1)
            K = df[:, :, :nt] + grad[:, :, 1 : 1 + nt]
            _, E, _ = boundary_electric(field, x, K, sheet_current=K)
            end_p += electrode_work(nx, n, E, W)
            distance = np.linalg.norm(points[:, None, :] - x, axis=-1)
            potential = ((W / (4 * np.pi * distance)) @ df[:, :, nt:].reshape(len(v), -1)).reshape(
                len(dt), 3, nt
            )
            magnetic += np.einsum("pc,pcf->pf", dt, potential)
    return (
        UNIT * np.diff(end_p.reshape(2, len(edges), nt), axis=1),
        UNIT * magnetic.reshape(2, len(edges) - 1, path_order, nt).sum(axis=2),
    )


def main():
    """Observe both lower returns independently of the gap integral."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--arcs", type=Path, required=True)
    parser.add_argument("--rule", type=int, nargs=4, required=True)
    parser.add_argument("--path-order", type=int, required=True)
    parser.add_argument("--longitude-order", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output.")
    pr = {}
    hist, hr = read_arrays(args.history, pr)
    arc = json.loads(args.arcs.read_text())
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if hr["sha256"] != arc["history_sha256"] or parent["sha256"] != hr["reference_sha256"]:
        parser.error("Mismatched trajectory.")
    edges = np.unique([r["apex_bounds"] for r in arc["rows"]])
    (lon,) = {r["longitude"] for r in arc["rows"]}
    times = sorted({r["time_s"] for r in arc["rows"]})
    ix = [hist["times"].tolist().index(t) for t in times]
    E, A = footprint_sources(
        h,
        g,
        np.column_stack((hist["state"][ix].T, hist["rate"][ix].T)),
        edges,
        lon,
        args.rule,
        args.path_order,
        args.longitude_order,
    )
    rows = [
        dict(
            time_s=t,
            longitude=lon,
            apex_bounds=[a, b],
            gradient_return_V=E[:, j, i].tolist(),
            lower_sheet_arc_V=A[:, j, i].tolist(),
        )
        for j, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True))
        for i, t in enumerate(times)
    ]
    for p in (args.arcs, Path(__file__), Path(sheet_current_potentials.__code__.co_filename)):
        pr[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                rows=rows,
                rule=args.rule,
                path_order=args.path_order,
                longitude_order=args.longitude_order,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(rows, flush=True)


if __name__ == "__main__":
    main()
