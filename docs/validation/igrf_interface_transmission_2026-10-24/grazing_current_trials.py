"""Test bounded FAC traces against interior and poleward enrichment.

Every trial retains the same 1,156 physical currents on traced IGRF
lines. No upper voltage or measured ribbon is used to construct the
new sources. All added profiles transport zero net current.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from common_poloidal_field import assemble as assemble_poloidal_work
from localized_cap_currents import CapFootprints, cell_modes, ring_pairs
from localized_cap_validation import assemble_toroidal_work, footprint_trial
from scripts.tools.observe_coupled_fields import read_arrays


def additional_currents(geo, order):
    """Return the four disjoint physical controls and their labels."""
    width = np.pi / 8
    # On the first band the parent has meridional powers 0..2-j
    # at longitude degree j=0,1,2. Give the matched interior trial
    # two more powers per j, but preserve a cubic zero at grazing.
    trace = [(i, j, 1) for j in range(3) for i in (1, 2)]
    interior = [(i, j, 1) for j in range(3) for i in (3 - j, 4 - j)]
    # Separately complete Q3 on the first band; its other modes are
    # already in the parent or the matched interior control.
    angular = [(i, 3, 1) for i in range(4)] + [(3, 2, 1)]
    poleward = cell_modes(3)[6:]
    rows, patches, bands = [], [], []
    for family, band, count, modes in (
        ("trace", 0, 16, trace),
        ("interior", 0, 16, interior),
        ("angular", 0, 16, angular),
        ("poleward", 2, 8, poleward),
        ("poleward", 3, 4, poleward),
    ):
        bounds = (
            (0, width)
            if not band
            else ((band - 0.25) * width, min((band + 1.25) * width, np.pi / 2))
        )
        h = np.pi / 6 * (16 / count)
        edge = family == "trace"
        bands.append((count, bounds, h, modes, edge))
        patches.extend(ring_pairs(count, order, modes, bounds, h, grazing=edge))
        rows.extend(
            [family, band, k, leg, i, j]
            for k in range(count)
            for leg in (0, 1)
            for i, j, _ in modes
        )
    cap = CapFootprints(geo, patches, bands=bands)
    np.testing.assert_allclose(cap.charge, 0, atol=2e-14)
    return cap, rows


def full_trial(folder, order):
    """Append new currents before the eight unenforced test fields."""
    parent, settings = footprint_trial(folder, 16, order, True, True, (1, 5))
    geo = {"cap": parent.geometry}
    extra, labels = additional_currents(geo, order)
    ntest = len(settings["held_out_paths"])
    patches = parent.patches[:-ntest] + extra.patches + parent.patches[-ntest:]
    cap = CapFootprints(geo, patches, transfers=parent.transfers, bands=parent.bands + extra.bands)
    settings["parent_count"] = settings["train"]
    settings["train"] += len(labels)
    settings["current_labels"] = settings["current_labels"] + labels
    settings["source_sha256"][Path(__file__).name] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    np.testing.assert_allclose(cap.charge, 0, atol=2e-14)
    return cap, settings


def assemble(folder, output, component, rule, order, inherited_orders=(), poloidal_band=None):
    """Construct magnetic work using the complete, unchanged sources."""
    cap, settings = full_trial(folder, order)
    if component == "poloidal":
        _, ref = read_arrays(
            folder / f"poloidal-all-physical-currents-{rule}-20261125.npz", {}, keys=[]
        )
        degree, *numerical = ref["rule"]
        first, middle, last = (1, None, degree) if poloidal_band is None else poloidal_band
        assemble_poloidal_work(
            folder,
            output,
            last,
            *numerical,
            footprints=cap,
            footprint_settings=settings,
            inherited_orders=inherited_orders,
            first_degree=first,
            intermediate_degree=middle,
        )
    else:
        finer = rule == "refined"
        assemble_toroidal_work(
            folder,
            output,
            "fine" if finer else rule,
            cap,
            settings,
            surface_rule=[48, 48, 224, 10] if finer else None,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=["poloidal", "toroidal"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rule", choices=["coarse", "fine", "refined"], required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--inherited-orders", nargs="+", type=int, default=())
    parser.add_argument("--poloidal-band", type=int, nargs=3, metavar=("FIRST", "MIDDLE", "LAST"))
    assemble(**vars(parser.parse_args()))
