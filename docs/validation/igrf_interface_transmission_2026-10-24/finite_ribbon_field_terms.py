"""Independent line integrals on finite-width, closed IGRF ribbons.

Use the same physical family of loops for the boundary electric work
and the poloidal vector potential. The toroidal contribution is a
separate shell measurement. Width is a property of the observation:
no sheet is widened and no circuit is clipped at the separator.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    closed_return_current,
    local_longitude_transport,
    longitude_transport,
    meridional_return_current,
)
from experiments.igrf.spectral_energy import potential_modes
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.closed_ribbon_bundle import (
    ClosedRibbonBundle,
    bundle_radii,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    hodge_fields,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    read_arrays,
)
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments


def field_weights(folder, tests, destination, shell_order, arc_order):
    """Measure the physical electric and magnetic path functionals."""
    provenance = {}

    def doc(path):
        blob = path.read_bytes()
        provenance[str(path)] = hashlib.sha256(blob).hexdigest()
        return json.loads(blob)

    cfg = doc(folder / "coupled-regular-cap-n083-L096-20261118.json")
    test = doc(tests)
    gpath = Path(cfg["geometry"])
    with gpath.open("rb") as stream:
        gh = provenance[str(gpath)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert test["geometry_sha256"] == cfg["geometry_sha256"] == gh
    geo = load_tube_geometry(gpath)
    old, om = read_arrays(
        folder / "coupled-83-native-lower-current-and-magnetic-traces-20261118.npz",
        provenance,
        keys=["hodge"],
    )
    assert om["geometry_sha256"] == gh
    k, m, _, _, degree = om["source_rule"]
    hodge = old["hodge"].reshape(*old["hodge"].shape[:2], -1)
    bank = doc(folder / "closed-circuit-physical-trial-sources-L128-k144-q24-20261119.json")
    compact = [ClosedRibbonBundle(**b) for b in bank["bundles"][:5]]
    bs = [ClosedRibbonBundle(**b) for b in test["bundles"]]
    periodic = partial(longitude_transport, order=8)
    local = partial(local_longitude_transport, radial_cells=8, longitude_cells=32)
    basis = SHBasis(192, 192, legendre_method="scipy")
    ell = np.asarray(basis.n)
    N = ell * (ell + 1)
    one = np.ones((len(ell), 1))
    zero = np.zeros_like(one)
    bkg = igrf_snapshot()
    Q = len(bs)
    E = np.zeros((Q, 144))
    H = np.zeros((Q, len(ell)))
    lift = np.zeros((Q, 2, len(ell)))
    radii = []
    radial_flux = []
    trace_arc = []
    breaks = np.unique(
        np.r_[
            np.linspace(INNER, OUTER, 9),
            [u for b in compact for u in (b.apex - b.du, b.apex + b.du)],
        ]
    )
    for i, b in enumerate(bs):
        r, w = bundle_radii([b], shell_order)
        r = np.r_[INNER, r]
        shifted = np.zeros((len(r), len(ell)))
        for tab, dl, _ in b.boundary_arcs(geo, arc_order, apex_breaks=breaks):
            shifted[0] += perimeter_harmonics(tab["points"], dl, None, basis)[0][2]
            for start in range(0, len(dl), 512):
                take = slice(start, start + 512)
                loc = {key: a[take] for key, a in tab.items()}
                pt = loc["points"]
                n = pt / INNER
                tangent = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
                _, R, _ = boundary_electric(bkg, pt, tangent, sheet_current=tangent)
                line = np.einsum("pi,pij->pj", dl[take], R)
                _, cf, df = hodge_fields(
                    hodge,
                    loc,
                    k,
                    m,
                    charts=CHARTS,
                    coordinate=meridian,
                    radius=INNER,
                    degree=degree,
                )
                K = np.concatenate(
                    (
                        cf + df,
                        np.stack([s.lower_current(loc) for s in compact], axis=2),
                        meridional_return_current(loc, 2, 2),
                        closed_return_current(loc, periodic, direction="longitude"),
                        closed_return_current(loc, local, direction="longitude"),
                    ),
                    axis=-1,
                )
                E[i] += np.einsum("pc,pcj->j", line, K)
                H[i] += (
                    source_pairings(pt, basis, line[..., None], vector=True, method="ducc")[
                        1, :, 0
                    ]
                    / INNER
                )
        trace_arc.append(shifted[0].copy() / (2 * ell + 1))
        for j, (rr, dr) in enumerate(zip(r[1:], w, strict=True), 1):
            for x, line, _ in b.shell_crossings(geo, rr, arc_order):
                shifted[j] += dr * perimeter_harmonics(x, line, None, basis)[0][2]
        # A_pol = -r Br (n x grad_Omega Y)/[ell(ell+1)].
        # The inner row includes both return arcs. The remaining rows
        # are both curved FAC legs, with Stokes orientation.
        fr = -(r[:, None] / N) * shifted
        model = np.zeros((2, len(ell)))
        for rr, ww in zip(r, fr, strict=True):
            model[0] += ww * potential_modes(ell, rr, one, zero)[0, :, 0]
            model[1] += ww * potential_modes(ell, rr, zero, one)[0, :, 0]
        lift[i] = normal_flux_moments(ell, model[None])[0]
        radii.append(r)
        radial_flux.append(fr)
        print("Observed finite ribbon", i + 1, "of", len(bs), flush=True)
    write_packet(
        destination,
        dict(
            radii=np.stack(radii),
            radial_flux=np.stack(radial_flux),
            electric_current=E,
            electric_potential=H,
            normal_flux=lift,
            bare_lower_arc=np.stack(trace_arc),
            degrees=ell,
            orders=basis.m,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            bundles=test["bundles"],
            controls=test["controls"],
            shell_order=shell_order,
            arc_order=arc_order,
            provenance=provenance,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "tests", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--quadrature", type=int, nargs=2, required=True, metavar=("RADIAL", "ARC"))
    a = p.parse_args()
    field_weights(a.folder, a.tests, a.output, *a.quadrature)
