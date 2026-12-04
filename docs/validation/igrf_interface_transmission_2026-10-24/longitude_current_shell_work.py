"""Magnetic work of closed longitude returns on joined IGRF shells.

Integrate the complete toroidal self and mutual energies for a global
Fourier return or a local cubic return grid. Reciprocity gives mutual
work against every retained current without repeating older solves.
Three old sources and direct gradient integration check the result.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    local_longitude_shell_load,
    longitude_shell_load,
    meridional_shell_load,
)
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import (
    INNER,
    OUTER,
    CurrentBasis,
    load_tube_geometry,
    read_arrays,
)
from shell_current import shell_current_source


def physical_current_sources(folder, inputs):
    """Read the physical FACs, sheets and closed circuits."""

    def previous(stem):
        return read_arrays(folder / (stem + "-20261118.npz"), inputs)

    history, meta = previous("coupled-free-boundaries-physical-snapshots-and-startup-refinements")
    space, sm = previous("coupled-balanced-current-potential-response-space")
    cap, cm = previous("coupled-broad-upper-connected-current-trial-and-parent-equations")
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    raw = cfg.read_bytes()
    inputs[str(cfg)] = hashlib.sha256(raw).hexdigest()
    ref = json.loads(raw)
    nc = len(cap["P"])
    A = np.column_stack(
        (space["basis"][:nc, :37], space["broad_current"], np.zeros((nc, 2)), cap["P"])
    )
    np.testing.assert_allclose(
        A @ history["coordinates"][:83], history["amplitudes"], rtol=2e-10, atol=1e-14
    )
    assert sm["sha256"] == ref["coupled_space_sha256"] and cm["sha256"] == ref["cap_trial_sha256"]
    cfg = folder / "closed-circuit-physical-trial-sources-L64-k96-q16-20261119.json"
    raw = cfg.read_bytes()
    inputs[str(cfg)] = hashlib.sha256(raw).hexdigest()
    bm = json.loads(raw)
    bundles = [ClosedRibbonBundle(**x) for x in bm["bundles"]]
    geom = Path(meta["geometry"])
    with geom.open("rb") as f:
        inputs[str(geom)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert inputs[str(geom)] == meta["geometry_sha256"] == bm["geometry_sha256"]
    geometry = load_tube_geometry(geom)
    current = CurrentBasis(geometry, **meta["current_basis"]).coordinates(A)
    for path in (
        Path(__file__),
        Path("experiments/igrf/closed_tube_currents.py"),
        Path("scripts/tools/closed_ribbon_bundle.py"),
        folder / "shell_current.py",
        folder / "surface_form.py",
    ):
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return geometry, current, bundles, inputs[str(geom)]


def assemble(
    folder,
    cache,
    baseline,
    rule,
    lane,
    lanes,
    *,
    local_grid=None,
    periodic_cache=None,
    global_meridional=False,
    longitude_order=None,
):
    """Checkpoint the complete self, mutual and observation forms."""
    K, M, V, Q, radial, local = rule
    inputs = {}
    geometry, current, bundles, geometry_sha = physical_current_sources(folder, inputs)
    if (local_grid is None) != (periodic_cache is None):
        raise ValueError("Local work needs the prior global-return controls on the same shells.")
    extra_bundles = []
    extended = global_meridional or longitude_order is not None
    if extended:
        from global_current_refinement import extension_modes

        if local_grid is not None or (global_meridional and longitude_order is not None):
            raise ValueError("The global refinement retains the entire 8 by 32 local trial.")
        parent_file = baseline / "lane-0.json"
        tests = folder / "five-closed-circuits-field-weights-r36-q40-20261119.json"
        for f in (parent_file, tests, folder / "global_current_refinement.py"):
            inputs[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        meta = json.loads(parent_file.read_text())
        check = json.loads(tests.read_text())
        assert meta["geometry_sha256"] == check["geometry_sha256"] == geometry_sha
        assert list(rule) == meta["rule"]
        if global_meridional:
            assert meta["local_grid"] == [8, 32]
        else:
            assert meta["global_meridional"] and longitude_order > 8
        extra_bundles = [ClosedRibbonBundle(**b) for b in check["bundles"]]
    key = hashlib.sha256(
        json.dumps([rule, local_grid, longitude_order, inputs], sort_keys=True).encode()
    ).hexdigest()
    edges = np.unique(
        [INNER, OUTER, *[u for b in bundles for u in (b.apex - b.du, b.apex + b.du)]]
    )
    radii, weights = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=local)
    control = [0, 5, 9]
    for i in range(lane, len(radii), lanes):
        r = float(radii[i])
        dest = cache / (r.hex() + ".npz")
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["key"]) == key
            continue
        src = shell_current_source(geometry, current, r, (K, M, V, Q), degree=7)
        form = src.form
        compact = np.stack(
            [b.shell_source_load(form, r, meridian_order=10, longitude_order=32) for b in bundles],
            axis=-1,
        )
        meridional = meridional_shell_load(form, r, 2, 2, quadrature_order=Q)
        periodic = longitude_shell_load(form, r, 8, quadrature_order=Q)
        original = [src.source_load(np.eye(83))[..., 0, :], compact[..., :5], meridional]
        if extended:
            original.extend(
                (periodic, local_longitude_shell_load(form, r, 8, 32, quadrature_order=Q))
            )
            added = meridional_shell_load(form, r, 3, 3, quadrature_order=Q)[
                ..., extension_modes()[0]
            ]
            if longitude_order is not None:
                original.append(added)
                added = longitude_shell_load(form, r, longitude_order, quadrature_order=Q)[
                    ..., 16:
                ]
        elif local_grid is None:
            added = periodic
        else:
            original.append(periodic)
            added = local_longitude_shell_load(form, r, *local_grid, quadrature_order=Q)
        n = added.shape[-1]
        loads = np.concatenate((added, compact[..., control]), axis=-1)
        form.factor()
        psi = form.solve(loads)
        flat = psi.reshape(-1, psi.shape[-1])
        # F_test.T K^-1 F_original = (K^-1 F_test).T F_original.
        mutual = flat.T @ np.concatenate(original, axis=-1).reshape(len(flat), -1)
        self_work = flat[:, :n].T @ added.reshape(len(flat), n)
        perimeter = compact.reshape(len(flat), len(bundles)).T @ flat[:, :n]
        if extra_bundles:
            extra = np.stack(
                [
                    b.shell_source_load(form, r, meridian_order=10, longitude_order=32)
                    for b in extra_bundles
                ],
                axis=-1,
            )
            perimeter = np.vstack((perimeter, extra.reshape(len(flat), -1).T @ flat[:, :n]))
        rhs = loads.reshape(flat.shape).copy()
        rhs[form.fixed] = 0
        gradient_self = np.empty_like(self_work)
        squared_error = 0.0
        # The gradient is a Cartesian field on a full shell. Only the
        # contractions are retained. Limit the simultaneous fields.
        for start in range(0, loads.shape[-1], 6):
            stop = min(start + 6, loads.shape[-1])
            grad = form.gradient_work(form.gradient(psi[..., start:stop])).reshape(len(flat), -1)
            grad[form.fixed] = 0
            squared_error += np.linalg.norm(grad - rhs[:, start:stop]) ** 2
            if start < n:
                last = min(stop, n)
                gradient_self[:, start:last] = flat[:, :n].T @ grad[:, : last - start]
        if extended:
            with np.load(baseline / dest.name) as bank:
                assert str(bank["key"]) == meta["key"] and float(bank["weight"]) == weights[i]
                cross_ref = np.column_stack((bank["original_control"], bank["perimeter"][control]))
        else:
            reference = baseline / f"k{K}-m{M}-v{V}-q{Q}-r{r.hex()}.npz"
            bank, info = read_arrays(reference, {})
            assert info["geometry_sha256"] == geometry_sha
            cross_ref = bank["perimeter_toroidal"][control]
        if periodic_cache is not None:
            with np.load(periodic_cache / dest.name) as z:
                assert float(z["radius"]) == r and float(z["weight"]) == weights[i]
                cross_ref = np.column_stack((cross_ref, z["perimeter"][control]))
        with dest.open("xb") as f:
            np.savez_compressed(
                f,
                key=key,
                radius=r,
                weight=weights[i],
                mutual=mutual[:n],
                self_work=self_work,
                gradient_self=gradient_self,
                perimeter=perimeter,
                original_control_error=mutual[n:] - cross_ref,
                original_control=cross_ref,
                gradient_residual=np.sqrt(squared_error) / np.linalg.norm(rhs),
                net_shell_current=abs(added[:, 0].sum(axis=0)).max(),
            )
        if i % 10 == lane:
            print(i, len(radii), flush=True)
    manifest = cache / f"lane-{lane}.json"
    if not manifest.exists():
        with manifest.open("x") as f:
            json.dump(
                dict(
                    key=key,
                    rule=rule,
                    local_grid=local_grid,
                    global_meridional=global_meridional,
                    longitude_order=longitude_order,
                    geometry_sha256=geometry_sha,
                    count=len(radii),
                    provenance=inputs,
                    source=Path(__file__).read_text(),
                ),
                f,
                indent=2,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument(
        "--rule", nargs=6, required=True, type=int, metavar=("K", "M", "V", "Q", "RADIAL", "LOCAL")
    )
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--local-grid", type=int, nargs=2, metavar=("APEX", "LONGITUDE"))
    p.add_argument("--periodic-cache", type=Path)
    p.add_argument(
        "--longitude-order",
        type=int,
        help="Retain all 157 prior fields and add periodic FAC pairs beyond order eight.",
    )
    p.add_argument(
        "--global-meridional",
        action="store_true",
        help="Extend the previous 144 physical fields; baseline is their local shell cache.",
    )
    a = p.parse_args()
    assemble(
        a.case,
        a.cache,
        a.baseline,
        a.rule,
        a.lane,
        a.lanes,
        local_grid=a.local_grid,
        periodic_cache=a.periodic_cache,
        global_meridional=a.global_meridional,
        longitude_order=a.longitude_order,
    )
