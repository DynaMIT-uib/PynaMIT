"""Outward FAC averaged over flux tubes and sampled near RM.

The free sheet stream has identically zero divergence. Use only
the line contribution in the flux integral, and the full sheet
in the electric field that drives the polarization current.
"""

import numpy as np

from experiments.gap_native.continuity_maps import edge_apices
from experiments.gap_native.continuity_return import RM, differences, sample_radii, traces
from experiments.gap_native.fac_map import current_integrals, footprint_grid
from experiments.gap_native.global_fields import RI


def probes():
    """Return apex radii in metres for all bin edges and rim probes."""
    return np.r_[edge_apices(37), sample_radii(RM).ravel()]


def map_values(model, state, s, *, sample_rim=True, longitude_bins=24):
    """Evaluate FAC in nA/m² and the signed strip mismatch in A/rad.

    Area is field-normal in m². The rim axes are hemisphere, side
    of RM, offset and longitude. Use the same longitudes in
    the point comparisons and 37 latitude bins in the area integral.
    """
    chi = state["z"][-len(model["f"]) :]
    edges = edge_apices(37)
    legs, sheets, line, total = [], [], [], []
    for leg, x in zip(model["legs"], state["current"], strict=True):
        foot = leg["foot"]
        K = (leg["X"] @ x[..., None])[..., 0] / RI
        line.append(K)
        total.append(K + (foot["stream"] @ chi) / RI)

        # Keep ordinary quadrature rays and exact latitude edges.
        # The tightly clustered rim probes serve only the secants.
        patch = edges[(edges > model["space"]["rm"]) == (leg["terminal"] is not None)]
        on_edge = abs(leg["apex"][:, None] / patch - 1) < 1e-12
        if not np.all(on_edge.any(axis=0)):
            raise ValueError("Assemble with sample_apex=probes() for direct edge samples.")
        take = (leg["w"] != 0) | on_edge.any(axis=1)
        keys = ("area", "field", "jump", "polar", "radial", "wind_radial")
        legs.append(dict(leg, q=leg["q"][take], foot={k: foot[k][take] for k in keys}))
        sheets.append(np.stack((K[take], total[-1][take]), axis=-1))

    grid = footprint_grid(dict(model, legs=legs), latitude_bins=37, longitude_bins=longitude_bins)
    radial, polar = current_integrals(grid, sheets)
    area = grid["normal_area"]
    fac = (radial[0] - s * polar[1]) / area

    if not sample_rim:
        return dict(fac=1e9 * fac, area=area)
    fields = traces(model, total, s, RM)
    flux = fields[0, :, 0] - fields[0, :, 1]
    fields[:2] = traces(model, line, s, RM)[:2]
    rim = differences(fields)["fac"]
    if rim.shape[-1] % longitude_bins:
        raise ValueError("Choose a bin count dividing the native longitude count for rim samples.")
    step = rim.shape[-1] // longitude_bins
    return dict(fac=1e9 * fac, area=area, rim=rim[..., ::step], flux=flux[..., ::step])
