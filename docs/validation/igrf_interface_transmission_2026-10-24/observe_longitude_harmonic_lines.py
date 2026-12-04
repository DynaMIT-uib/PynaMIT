"""Observe harmonic boundary fields on traced circuits and finite cells.

E and K are observed on the actual edges. Inner and outer voltages
use their own physical load. These are not time-evolution rows.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_faraday import (
    map_upper,
    observation_knots,
    patch_grid,
    ribbon_paths,
)
from scripts.tools.observe_coupled_fields import (
    INNER,
    OUTER,
    boundary_electric,
    igrf_snapshot,
    load_tube_geometry,
    read_arrays,
)


def measure(folder, output):
    """Build line integrals for the high boundary-potential bands."""
    pr = {}

    def doc(n):
        f = folder / (n + ".json")
        raw = f.read_bytes()
        pr[str(f)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def packet(n):
        return read_arrays(folder / (n + "-20261119.npz"), pr)

    cfg = doc("coupled-regular-cap-n083-L096-20261118")
    path = Path(cfg["geometry"])
    with path.open("rb") as f:
        pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    gh = cfg["geometry_sha256"]
    assert pr[str(path)] == gh
    g = load_tube_geometry(path)
    kn = observation_knots(cfg["options"])
    B = igrf_snapshot()
    basis = SHBasis(192, 192, legendre_method="scipy")
    p = doc("meridional-independent-finite-patch-current-and-circulation-20261119")
    info = doc("closed-circuit-physical-trial-sources-L192-k192-q32-20261119")
    ip = doc("twelve-physical-circuits-with-finite-and-native-sheet-observers-20261119")
    old_v, vm = packet("independent-harmonic-electric-ribbons-L128")
    old_k, km = packet("independent-harmonic-electric-patches-L128")
    assert all(a["geometry_sha256"] == gh for a in (p, info, ip, vm, km))
    patches = p["patches"]
    paths = ip["paths"]
    groups = sorted({(s["strip"], s["leg"]) for s in patches})
    circuits = [0, 1, 2, 3, 4, 5, 6, 9]
    units = doc("free-boundaries-and-closed-currents-L024-q9-20261119")["units"]
    unit = units["reference_radius_m"] ** 2 * units["magnetic_scale_T"]

    def trace(side, pt, line, inc, with_current):
        R = (INNER, OUTER)[side]
        n = pt / R
        tan = np.eye(3) - n[:, :, None] * n[:, None, :]
        if side:
            _, E, _ = boundary_electric(B, pt, np.cross(n[..., None], tan, axis=1))
        else:
            _, E, _ = boundary_electric(B, pt, tan, sheet_current=tan)
        dual = np.einsum("pc,pck->pk", line, E)
        vec = dual[:, :, None] * inc[:, None, :]
        if with_current:
            vec = np.concatenate((vec, np.cross(line, n)[:, :, None] * inc[:, None, :]), axis=2)
        return source_pairings(pt, basis, vec, vector=True, method="ducc")[1].T / R

    data = dict(degrees=basis.n, orders=basis.m)
    res = []
    for k, (q, qw, qpatch) in enumerate(((24, 32, 12), (64, 48, 24))):
        E = np.zeros((len(paths) + len(circuits), 2, len(basis.n)))
        for i, (reg, leg, _, _, ub, vb) in enumerate(paths):
            for side, t, dl in ribbon_paths(g, reg, leg, ub, vb, kn, order=q)[0]:
                E[i, int(side)] += trace(int(side), t["points"], dl, np.ones((len(dl), 1)), False)[
                    0
                ]
        for i, j in enumerate(circuits, len(paths)):
            for t, dl, _ in ClosedRibbonBundle(**info["bundles"][j]).boundary_arcs(g, qw):
                E[i, 0] += trace(0, t["points"], dl, np.ones((len(dl), 1)), False)[0]
        data[f"q{k}_voltage"] = unit * E
        at = basis.n <= 128
        original = np.r_[np.arange(12), 17, 18, 19]
        control = {
            "ribbon_V": float(
                abs(data[f"q{k}_voltage"][original][:, :, at] - old_v[f"q{k}_voltage"]).max()
            )
        }
        patchE = np.zeros((len(patches), len(basis.n)))
        patchK = np.zeros_like(patchE)
        for si, leg in groups:
            ids = [
                i
                for i, p in enumerate(patches)
                if (p["side"], p["strip"], p["leg"]) == ("lower", si, leg)
            ]
            ed = np.unique([u for i in ids for u in patches[i]["apex_bounds"]])
            vs = patches[ids[0]]["longitude_bounds"]
            tb, dl, inc, cells = patch_grid(g, leg, ed, vs, kn, order=qpatch)
            for side in (0, 1):
                mask = tb["region"] == 1 if side else np.ones(len(dl), bool)
                if not np.any(mask):
                    continue
                tab = {j: v[mask] for j, v in tb.items()}
                line = dl[mask]
                if side:
                    tab, line = map_upper(g, tab, line)
                v, j = np.split(trace(side, tab["points"], line, inc[mask], True), 2, axis=0)
                cellids = [
                    i
                    for i, s in enumerate(patches)
                    if (s["side"], s["strip"], s["leg"]) == (("lower", "upper")[side], si, leg)
                ]
                use = [ii for ii, (a, b) in enumerate(cells) if not side or ed[a] >= OUTER]
                assert len(use) == len(cellids)
                for i, ix in zip(cellids, use, strict=True):
                    assert patches[i]["apex_bounds"] == ed[list(cells[ix])].tolist()
                    patchE[i], patchK[i] = v[ix], j[ix]
        data[f"q{qpatch}_surface"] = patchK
        data[f"q{qpatch}_electric"] = patchE
        control["patch_electric"] = float(abs(patchE[:, at] - old_k[f"q{qpatch}_electric"]).max())
        control["patch_surface"] = float(abs(patchK[:, at] - old_k[f"q{qpatch}_surface"]).max())
        res.append(control)
    with output.with_suffix(".npz").open("xb") as f:
        np.savez_compressed(f, **data)
    with output.with_suffix(".npz").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    with output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                sha256=sha,
                geometry_sha256=gh,
                paths=paths,
                wide_indices=circuits,
                patches=patches,
                controls=res,
                provenance=pr,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
    print(output, res, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    measure(a.folder, a.output)
