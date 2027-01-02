"""Conservation checks for the native boundary experiments."""

import shutil
import time

import numpy as np
import pytest
from experiments.gap_native import apex_shells as A
from experiments.gap_native import operators as O
from experiments.gap_native import production
from experiments.gap_native import production_boundary as B
from experiments.gap_native.igrf_pairing import RI, RM, fields

from pynamit.simulation.electrodynamics import gap_inductance as G

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_shell_guard_rejects_oversized_worker(tmp_path, monkeypatch):
    """A worker over the limit must leave the shell unpublished."""
    monkeypatch.setattr(production, "peak_mib", lambda: 681.0)
    with pytest.raises(MemoryError, match="Reduce the shell batch"):
        production._save(tmp_path, "correction", 0, time.perf_counter())
    assert not (tmp_path / "correction-0.npz").exists()


@pytest.mark.skipif(shutil.which("cc") is None, reason="The native CPU experiments use cc.")
def test_closure_correction_uses_footprint_longitudes(tmp_path, monkeypatch):
    """Compare off-production row widths to full kernel integration."""
    # The guard assumes a fresh worker. A shared pytest process
    # counts peaks from previous tests, unrelated to this small grid.
    monkeypatch.setattr(production, "peak_mib", lambda: 0.0)
    field, reference = fields(fixed_igrf=True)
    items = O.gap_current_items(2, 4, 4)
    columns = 12
    parts, sheets = next(A.quadratures(field, items, RI, RM, [RI], 8, 6, columns))
    caps = G.gap_cap_footprints(reference, items[:1], RI, RM, 8, columns)
    ref = G.gap_shell_quadrature(reference, items[:1], RI, RM, RI, caps, 6)
    x, q = G._shell_points(parts, sheets, RI)
    u, _ = G._shell_points(*ref, RI)
    expected = G._correction_potential(x, u, q, columns)
    for i, p in enumerate(parts + sheets):
        grid = p.pop("grid")
        np.savez(tmp_path / f"part-{i}.npz", **p, theta=grid.theta, phi=grid.phi)
    blocks = []
    for first in range(0, len(items), B.CORRECTION_BATCH):
        B.closure_potential(tmp_path, items, ref)
        with np.load(tmp_path / f"correction-{first}.npz") as d:
            blocks.append(d["potential"])
    err = np.linalg.norm(np.hstack(blocks) - expected, axis=0)
    assert np.all(err < 2e-10 * np.linalg.norm(expected, axis=0))
    np.savez(tmp_path / "correction-0.npz", columns=2 * columns)
    with pytest.raises(ValueError, match="fresh matching grid"):
        B.closure_currents(tmp_path, items, ref)
