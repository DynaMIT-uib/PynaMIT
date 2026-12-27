"""Integrate the IGRF correction with bounded source and target blocks.

The dense longitude rule on R_I would allocate 186 MiB for a single
array of distances from one source row to all targets. Retain the
two-step test and resolved integration from gap_inductance. Stream
one source row at a time and bound both target blocks and offsets.
Also support distinct sets of test latitudes at common longitudes.
"""

import ctypes
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pynamit.simulation.electrodynamics import gap_inductance as G


@cache
def _chords():
    """Build the native double-precision chord kernel."""
    with TemporaryDirectory() as folder:
        source = Path(__file__).with_suffix(".c")
        lib = Path(folder) / "chords.so"
        flags = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
        subprocess.run(["cc", *flags, str(source), "-o", str(lib)], check=True)
        kernel = ctypes.CDLL(str(lib)).chord_ratio
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS")
    kernel.argtypes = [ctypes.c_size_t, ctypes.c_size_t, indices, *([array] * 5)]
    kernel.restype = None
    return kernel


def _shifted(row, offsets):
    """Resolve all shifted points of one source row in blocks."""
    size = len(row)
    batch = max(1, 32768 // size)
    result = np.empty((size, len(offsets), 3))
    for first in range(0, len(offsets), batch):
        block = slice(first, first + batch)
        result[:, block] = G._row_offsets(row, size, offsets[block])[0]
    return result


@cache
def longitude_rule(columns):
    """Share the source interpolation at fixed longitude resolution."""
    offsets, weights = G._row_rule(columns)
    cardinal = G._cardinal_rows(columns, offsets)
    midpoint = G._cardinal_rows(columns, np.arange(columns) + 0.5)
    return offsets, weights, cardinal, midpoint


def correction(x, u, q, columns, *, targets=None):
    """Evaluate the potential at aligned test and source longitudes.

    x and u are Cartesian unit vectors on the traced and reference
    spheres, q is the signed measure per item. The independent
    targets, when supplied, have the same longitude labels as the
    sources but may have any number of rows. The near rule compares
    distance with two longitude steps of the target row as in H.
    """
    x, u = np.ascontiguousarray(x, float), np.ascontiguousarray(u, float)
    a, b = (x, u) if targets is None else tuple(np.ascontiguousarray(z, float) for z in targets)
    if (
        x.shape != (len(x), 3)
        or x.shape != u.shape
        or a.shape != (len(a), 3)
        or a.shape != b.shape
        or columns < 3
        or len(x) % columns
        or len(a) % columns
        or q.shape[1] != len(x)
    ):
        raise ValueError("Expected complete rows of unit vectors and current measures.")
    evaluate = _chords()
    offsets, weights, cardinal, midpoint = longitude_rule(columns)
    columns_at_node = np.arange(len(a), dtype=np.uintp) % columns
    steps = np.roll(a.reshape(-1, columns, 3), -1, axis=1).reshape(-1, 3) - a
    threshold = 4 * np.einsum("ij,ij->i", steps, steps)
    zero = np.zeros(len(a), dtype=np.uintp)
    potential = np.zeros((len(a), len(q)))
    block = min(len(a), max(1, 524288 // max(columns, len(q))))
    batch = max(1, 262144 // len(offsets))
    far = np.empty((block, columns))
    shifted = np.empty_like(far)
    near = np.empty((batch, len(offsets)))
    for start in range(0, len(x), columns):
        row = slice(start, start + columns)
        X, U = _shifted(x[row], offsets), _shifted(u[row], offsets)
        xm, um = G._row_positions(x[row], midpoint), G._row_positions(u[row], midpoint)
        for first in range(0, len(a), block):
            stop = min(first + block, len(a))
            test = slice(first, stop)
            size = stop - first
            kernel = far[:size]
            evaluate(size, columns, zero, a[test], b[test], x[row], u[row], kernel)
            np.log(kernel, out=kernel)
            half = shifted[:size]
            evaluate(size, columns, zero, a[test], b[test], xm, um, half)
            np.log(half, out=half)
            kernel += half @ midpoint
            kernel *= 0.5
            separation = x[row][columns_at_node[test]] - a[test]
            close = np.flatnonzero(np.einsum("ij,ij->i", separation, separation) < threshold[test])
            for offset in range(0, close.size, batch):
                ids = close[offset : offset + batch]
                index = first + ids
                j = columns_at_node[index]
                values = near[: len(j)]
                evaluate(len(j), len(offsets), j, a[index], b[index], X, U, values)
                np.log(values, out=values)
                values *= weights
                cols = (j[:, None] + np.arange(columns, dtype=np.uintp)) % columns
                kernel[ids[:, None], cols] = values @ cardinal
            potential[test] += kernel @ q[:, row].T
    potential /= 4 * np.pi
    return potential
