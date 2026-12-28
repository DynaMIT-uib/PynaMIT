"""Direct quadratic perturbation power on the IGRF replay surface."""

from datetime import datetime

import numpy as np

from experiments.gap_native import sc_replay as sc
from pynamit.geomagnetism.kaiju_geopack import kaiju_geopack_sm


def raw_power(archive, cols=24, rows=18):
    """Mean GW by region, corrected start/stop seconds and km/s.

    Use the outward IGRF tangent and the replay reference and clock.
    The split measures directional power given a reference speed.
    """
    chart = sc.background("igrf", cols, epoch=sc.EPOCH)
    caps, high = [], []
    pole = kaiju_geopack_sm(datetime(2011, 10, 24, 18, 25)).sm_to_geo_matrix[:, 2]
    for side in (1, -1):
        leg = sc.geometry(chart, sc.RM, rows, 2, True, side, arc_top=sc.TOP, separatrix=sc.SEP)
        caps.append(sc.surface(chart, leg))
        th, ph = np.radians([leg["sheet"][k] for k in ("theta", "phi")])
        foot = np.column_stack((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
        high.append(abs(foot @ pole) >= np.sin(np.radians(60)))
    mesh = sc.Surface(*(np.concatenate(x) for x in zip(*caps, strict=True)))
    clock = sc.TIMES + 45
    sample = np.r_[sc.TIMES[0], sc.TIMES[(clock >= 1800) & (clock < 1980)]]
    b, e = sc.dong_fields(mesh.xyz, sample, archive)
    b, e = b[1:] - b[0], e[1:] - e[0]
    t, n = mesh.line, mesh.normal

    def dot(x, y):
        return np.einsum("...i,...i->...", x, y)

    net = dot(e, np.cross(n, b)) / sc.MU0
    transverse = e - dot(e, t)[..., None] * t
    along = dot(t, n) * dot(e, np.cross(t, b)) / sc.MU0
    result = {}
    for speed in (500, 1000, 2000):
        v = 1000.0 * speed
        h = v * np.cross(t, b)
        scale = dot(t, n) / (4 * sc.MU0 * v)
        inward = scale * dot(transverse + h, transverse + h)
        outward = scale * dot(transverse - h, transverse - h)
        np.testing.assert_allclose(inward - outward, along, atol=1e-13)
        fields = np.stack((net, inward, outward, net - along), axis=-1)
        for region, area in (("all", mesh.area), ("high", mesh.area * np.concatenate(high))):
            gw = np.einsum("tni,n->ti", fields, area) * 1e-9
            for lo, hi in ((1800, 1980), (1860, 1890), (1890, 1980)):
                take = (sample[1:] + 45 >= lo) & (sample[1:] + 45 < hi)
                values = gw[take].mean(axis=0)
                result[region, lo, hi, speed] = dict(
                    net=values[0],
                    inward=values[1],
                    outward=values[2],
                    remainder=values[3],
                    ratio=values[2] / values[1] if values[1] else np.nan,
                )
    return result
