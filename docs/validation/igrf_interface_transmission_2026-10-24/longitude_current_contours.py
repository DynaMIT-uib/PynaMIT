"""Check the added closed currents on independent finite contours.

At the lower sheet integrate K across the edge and E along it. Compare
current outflow with the integrated transported FAC. In the gap,
compare it with the circulation of reconstructed B on three spheres.
These smooth closed returns carry no upper or separator current.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    closed_return_current,
    local_longitude_shell_load,
    local_longitude_transport,
    local_return_patch_current,
    longitude_patch_current,
    longitude_shell_load,
    longitude_transport,
)
from experiments.igrf.surface_scalar import splines
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.observe_coupled_faraday import (
    observation_knots,
    patch_grid,
    surface_coordinates,
)
from scripts.tools.observe_coupled_fields import (
    INNER,
    OUTER,
    CurrentBasis,
    igrf_snapshot,
    load_tube_geometry,
)
from scripts.tools.observe_interior_current_loops import shell_contour
from scripts.tools.observe_native_toroidal_electric import shell_potential_gradient
from shell_current import shell_current_source


def measure(
    folder, reference, output, *, local_grid=None, global_meridional=False, longitude_order=None
):
    """Measure K outflow, FAC influx and volume magnetic circulation."""
    pr = {}

    def metadata(path):
        raw = path.read_bytes()
        pr[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    src = metadata(
        folder / "coupled-free-boundaries-physical-snapshots-and-startup-refinements-20261118.json"
    )
    ref = metadata(reference)
    patch = metadata(
        folder / "meridional-independent-finite-patch-current-and-circulation-20261119.json"
    )
    path = Path(src["geometry"])
    with path.open("rb") as f:
        pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    gh = pr[str(path)]
    assert gh == src["geometry_sha256"] == ref["geometry_sha256"] == patch["geometry_sha256"]
    geo = load_tube_geometry(path)
    patches = patch["patches"]
    knots = observation_knots(src["options"])
    field = igrf_snapshot()
    direction = "longitude"
    if global_meridional:
        from experiments.igrf.closed_tube_currents import (
            meridional_patch_current,
            meridional_shell_load,
        )
        from global_current_refinement import extension_modes, transport

        keep, modes = extension_modes()
        direction = "apex"
        n = len(modes)

        def patch_current(apex, lon, leg):
            return meridional_patch_current(apex, lon, leg, 3, 3)[keep]

        def shell_load(form, r, *, quadrature_order):
            return meridional_shell_load(form, r, 3, 3, quadrature_order=quadrature_order)[
                ..., keep
            ]

    elif local_grid is None:
        last = 8 if longitude_order is None else longitude_order
        first = 0 if longitude_order is None else 16
        n = 2 * last - first

        def transport(apex, lon):
            return tuple(a[..., first:] for a in longitude_transport(apex, lon, last))

        def patch_current(apex, lon, leg):
            return longitude_patch_current(apex, lon, leg, last)[first:]

        def shell_load(form, r, *, quadrature_order):
            return longitude_shell_load(form, r, last, quadrature_order=quadrature_order)[
                ..., first:
            ]
    else:
        nu, nv = local_grid
        grid = dict(radial_cells=nu, longitude_cells=nv)
        transport = partial(local_longitude_transport, **grid)
        patch_current = partial(local_return_patch_current, **grid)
        shell_load = partial(local_longitude_shell_load, **grid)
        n = (nu - 3) * (nv // 4 - 3)
    groups = sorted({(p["strip"], p["leg"]) for p in patches})
    data = {}
    for order in (12, 24):
        edge = np.zeros((len(patches), n))
        emf = np.zeros_like(edge)
        fac = np.zeros_like(edge)
        for si, leg in groups:
            ids = [
                i
                for i, p in enumerate(patches)
                if (p["side"], p["strip"], p["leg"]) == ("lower", si, leg)
            ]
            edges = np.unique([u for i in ids for u in patches[i]["apex_bounds"]])
            vs = patches[ids[0]]["longitude_bounds"]
            tab, dl, inc, cells = patch_grid(geo, leg, edges, vs, knots, order=order)
            K = closed_return_current(tab, transport, direction=direction)
            _, E, _ = boundary_electric(field, tab["points"], K, sheet_current=K)
            edge[ids] = inc.T @ np.einsum("pc,pcf->pf", np.cross(dl, tab["points"] / INNER), K)
            emf[ids] = inc.T @ np.einsum("pc,pcf->pf", dl, E)
            for i, (a, b) in zip(ids, cells, strict=True):
                lo, hi = edges[[a, b]]
                assert (
                    patches[i]["apex_bounds"] == [lo, hi] and patches[i]["longitude_bounds"] == vs
                )
                if lo < OUTER:
                    tab, xu, xv = surface_coordinates(
                        geo, leg, (lo + min(hi, OUTER)) / 2, np.mean(vs)
                    )
                    orient = np.sign(tab["points"][0] @ np.cross(xu[0], xv[0]))
                    fac[i] = orient * patch_current([lo, hi], vs, leg)
        data[f"q{order}_surface"] = edge
        data[f"q{order}_electric"] = emf
        data[f"q{order}_volume"] = fac

    # Compare magnetic circulation with transported current, not the
    # Galerkin equation that defined the shell scalar.
    rule = ref["shell_rule"]
    knots = np.unique(splines(rule[0], 7).t)
    geom_current = CurrentBasis(geo, **src["current_basis"]).coordinates()
    geom_current = dict(
        geom_current,
        regular=geom_current["regular"][:, :1],
        logarithmic=geom_current["logarithmic"][:, :1],
    )
    settings = ref["path_settings"]
    lines = np.empty((len(settings), n))
    for r in ref["radii"]:
        form = shell_current_source(geo, geom_current, r, rule, degree=7).form
        rhs = shell_load(form, r, quadrature_order=rule[-1])
        form.factor()
        psi = form.solve(rhs)
        labels, weights, lengths, ids = [], [], [], []
        for j, s in enumerate(settings):
            if s["radius"] != r:
                continue
            pt, dl, uv, w = shell_contour(
                geo, r, s["leg"], s["apex"], s["longitude"], knots, s["edge_order"]
            )
            np.testing.assert_allclose(
                np.linalg.norm(dl, axis=1).sum() * src["benchmark_units"]["reference_radius_m"],
                s["length_m"],
                rtol=1e-12,
            )
            labels.extend(uv)
            weights.append(w)
            lengths.append(len(pt))
            ids.append(j)
        nodes = list(dict.fromkeys(labels))
        ix = dict(zip(nodes, range(len(nodes)), strict=True))
        grad = shell_potential_gradient(form, psi, r, nodes)
        line = np.einsum("pa,paf->pf", np.concatenate(weights), grad[[ix[key] for key in labels]])
        lines[ids] = np.add.reduceat(line, np.cumsum([0] + lengths[:-1]), axis=0)
    data["contour"] = lines
    panel = np.array([s["patch"] for s in settings])
    data["transported_FAC"] = data["q24_volume"][panel]
    data["patch_indices"] = panel
    with output.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **data)
    with output.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    high = np.array([s["edge_order"] == 8 for s in settings])
    with output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                geometry_sha256=gh,
                patches=patches,
                path_settings=settings,
                shell_rule=rule,
                local_grid=local_grid,
                global_meridional=global_meridional,
                longitude_order=longitude_order,
                provenance=pr,
                surface_edge_plus_area_max=float(
                    abs(data["q24_surface"] + data["q24_volume"]).max()
                ),
                volume_circulation_minus_FAC_max=float(
                    abs((lines - data["transported_FAC"])[high]).max()
                ),
                volume_FAC_max=float(abs(data["transported_FAC"][high]).max()),
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("original_contours", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--local-grid", nargs=2, type=int)
    p.add_argument("--global-meridional", action="store_true")
    p.add_argument(
        "--longitude-order", type=int, help="Observe added periodic pairs above order eight."
    )
    args = p.parse_args()
    measure(
        args.folder,
        args.original_contours,
        args.output,
        local_grid=args.local_grid,
        global_meridional=args.global_meridional,
        longitude_order=args.longitude_order,
    )
