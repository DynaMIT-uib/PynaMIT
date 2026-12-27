"""Contract native gap currents with all equivalent sheet modes.

The general Kompe evaluation of one degree-80 boundary took
123 s in 1 MiB blocks. Use the same Legendre coefficients in a
CPU kernel that evaluates the work directly. At most one block
of pointwise work values is needed. Keep the Kompe calculation
as the independent reference for this fixed native experiment.
"""

import ctypes
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pynamit.simulation.electrodynamics.gap_inductance import _poloidal_measures


@cache
def _kernel():
    """Build the serial double-precision native work integral."""
    with TemporaryDirectory() as folder:
        source = Path(__file__).with_suffix(".c")
        lib = Path(folder) / "sheets.so"
        flags = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
        subprocess.run(["cc", *flags, str(source), "-o", str(lib)], check=True)
        kernel = ctypes.CDLL(str(lib)).sheet_work
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    kernel.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        *([array] * 5),
        ctypes.c_int,
        ctypes.c_int,
        array,
    ]
    kernel.restype = None
    return kernel


def sheet_blocks(basis, grid, tangent=None, *, batch=256, scalar=False):
    """Yield K in (south, east) order or B_t.K/B_r on a shell.

    With scalar=True append Y for radial field observations.
    Reuse the same recurrence and avoid storing one-use grids.

    The fixed-size CPU loop needs all orders and the recurrence of
    a real mean-free SHBasis. No pole lies on these IGRF rules.
    """
    n = int(basis.max_degree)
    count = n * (n + 2)
    if basis.max_order != n or basis.n.size != count or not basis.omits_constant_mode():
        raise ValueError("Specify the complete mean-free harmonic basis.")
    a, b = basis._legendre_forward, basis._legendre_backward
    if a.size != (n + 1) * (n + 2) // 2 or b.size != a.size:
        raise ValueError("Incompatible Legendre recurrence.")
    theta = np.ascontiguousarray(np.deg2rad(grid.theta), dtype=float).ravel()
    phi = np.ascontiguousarray(np.deg2rad(grid.phi), dtype=float).ravel()
    if theta.size != phi.size or not np.all((theta > 0) & (theta < np.pi)):
        raise ValueError("Specify paired nonpolar coordinates.")
    project = tangent is not None
    if project and scalar:
        raise ValueError("Request the full sheet components when also evaluating Y.")
    if project and tangent.shape != (2, theta.size):
        raise ValueError("Specify both field ratios at every point.")
    for start in range(0, theta.size, batch):
        rows = slice(start, start + batch)
        B = np.ascontiguousarray(tangent[:, rows], dtype=float) if project else np.empty(0)
        shape = (theta[rows].size, count)
        work = np.empty(shape if project else (3 if scalar else 2, *shape))
        _kernel()(shape[0], n, a, b, theta[rows], phi[rows], B, project, scalar, work)
        yield rows, work


def poloidal_source(parts, sheets, basis, radius, norms):
    """Integrate j_h.K over the sphere with each sheet separately."""
    source = np.zeros((parts[0]["jr"].shape[0], basis.n.size))
    for part, measure in _poloidal_measures(parts, sheets, radius):
        # A row carries only the currents of its own region.
        active = np.flatnonzero(np.any(measure, axis=1))
        B = part["field"].reshape(3, -1)
        current = measure[active]
        block = np.zeros((active.size, basis.n.size))
        for rows, work in sheet_blocks(basis, part["grid"], B[1:] / B[0]):
            block += current[:, rows] @ work
        source[active] += block
    return source / (norms * basis.n * (basis.n + 1))
