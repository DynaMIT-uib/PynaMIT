"""Test current resolution on a fixed dyadic apex/longitude grid.

The grid lives on the whole closed-apex interval and a longitude
quadrant. It is defined independently of the positions and voltages of
the circuits. Observe both the transported FAC and its actual sheet
return, using the same coefficients for the two. No dynamics are
inferred from this spatial approximation check.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_current_coverage import panels
from experiments.igrf.closed_tube_currents import local_return_factors
from scipy.linalg import qr, solve_triangular
from scipy.special import betainc
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER


def measure(bundles, ids, order):
    """Project the FAC, then evaluate its tied surface return."""
    ae = np.unique(
        np.r_[
            np.linspace(INNER, OUTER, 65),
            [b.apex - b.du for b in bundles],
            [b.apex + b.du for b in bundles],
        ]
    )
    ve = np.unique(
        np.r_[
            np.linspace(0, np.pi / 2, 129),
            0,
            2 * np.pi,
            [
                (b.longitude + s * b.span / 2 + t * b.dv) % (2 * np.pi)
                for b in bundles
                for s in (-1, 1)
                for t in (-1, 1)
            ],
        ]
    )
    u, wu = panels(ae, order)
    v, wv = panels(ve, order)
    rho = np.column_stack(
        [35 / 32 * np.maximum(1 - ((u - b.apex) / b.du) ** 2, 0) ** 3 / b.du for b in bundles]
    )
    end = []
    arc = []
    for b in bundles:
        # Wrap the circuit centre once. Wrapping its two ends separately
        # gives the integrated return an unphysical arc at the antipode.
        delta = (v - b.longitude + np.pi) % (2 * np.pi) - np.pi
        t = (delta[:, None] + np.array([0.5, -0.5]) * b.span) / b.dv
        g = 35 / 32 * np.maximum(1 - t**2, 0) ** 3 / b.dv
        end.append(g[:, 0] - g[:, 1])
        primitive = betainc(4, 4, np.clip((t + 1) / 2, 0, 1))
        arc.append(primitive[:, 0] - primitive[:, 1])
    end, arc = np.array(end).T, np.array(arc).T
    np.testing.assert_allclose(wv @ arc, [b.span for b in bundles], rtol=2e-13)
    np.testing.assert_allclose(wv @ end, 0, atol=2e-13)
    wr = np.sqrt(wu)[:, None]
    wlon = np.sqrt(wv)[:, None]
    XX = (rho.T @ (wu[:, None] * rho)) * (end.T @ (wv[:, None] * end))
    ZZ = (rho.T @ (wu[:, None] * rho)) * (arc.T @ (wv[:, None] * arc))
    rows = []
    for nr, nv in [
        (8, 32),
        (8, 64),
        (16, 64),
        (16, 128),
        (32, 128),
        (32, 256),
        (64, 256),
        (64, 512),
    ]:
        U, V, D = local_return_factors(u, v, nr, nv)
        qu, ru = qr(wr * U, mode="economic")
        qv, rv = qr(wlon * D, mode="economic")
        au = qu.T @ (wr * rho)
        av = qv.T @ (wlon * end)
        G = (au.T @ au) * (av.T @ av)
        # These are the same trial coefficients for FAC and return.
        rr = U @ solve_triangular(ru, au)
        vv = V @ solve_triangular(rv, av)
        rx = rho.T @ (wu[:, None] * rr)
        vv_inner = arc.T @ (wv[:, None] * vv)
        az = (rr.T @ (wu[:, None] * rr)) * (vv.T @ (wv[:, None] * vv))
        induced = ZZ + az - rx * vv_inner - (rx * vv_inner).T
        ss = XX - G
        # The five existing localized currents can accompany the grid.
        cross = ss[:5, 5:]
        omitted = np.diag(ss)[5:] - np.sum(cross * np.linalg.solve(ss[:5, :5], cross), axis=0)
        rows.append(
            dict(
                cells=[nr, nv],
                active_coordinates=U.shape[1] * V.shape[1],
                FAC_relative=np.sqrt(np.diag(ss) / np.diag(XX)).tolist(),
                sheet_return_with_same_coefficients_relative=np.sqrt(
                    np.diag(induced) / np.diag(ZZ)
                ).tolist(),
                withheld_FAC_with_five_localized_patterns_relative=np.sqrt(
                    omitted / np.diag(XX)[5:]
                ).tolist(),
            )
        )
    return dict(order=order, columns=ids, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle_file", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    raw = a.bundle_file.read_bytes()
    m = json.loads(raw)
    ids = [0, 1, 2, 3, 4, 5, 6, 9]
    bs = [ClosedRibbonBundle(**m["bundles"][i]) for i in ids]
    with a.output.open("x") as f:
        json.dump(
            dict(
                scope=__doc__,
                geometry_sha256=m["geometry_sha256"],
                bundle_file_sha256=hashlib.sha256(raw).hexdigest(),
                integrations=[measure(bs, ids, q) for q in (8, 14)],
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
