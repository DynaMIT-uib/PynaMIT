"""Evaluate the 2020 ppigrf field in bounded memory for native runs."""

import ctypes
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ppigrf import ppigrf

from pynamit.geomagnetism import MainField


@cache
def _synthesis():
    """Compile the serial kernel once in a temporary directory."""
    with TemporaryDirectory() as folder:
        library = Path(folder) / "igrf.so"
        source = Path(__file__).with_suffix(".c")
        flags = ["-O3", "-ffp-contract=off", "-fPIC", "-shared"]
        subprocess.run(["cc", *flags, str(source), "-o", str(library)], check=True)
        synthesis = ctypes.CDLL(str(library)).igrf_field
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    synthesis.argtypes = (ctypes.c_size_t, array, array, array, array, array)
    synthesis.restype = None
    return synthesis


class FixedIGRF(MainField):
    """Reuse ppigrf's 2020 coefficients for the native IGRF studies.

    The default ppigrf evaluation reads and interpolates the entire
    coefficient series at every Runge-Kutta stage. Here 2020 is an
    exact table entry. A serial CPU kernel evaluates the same internal
    potential through degree 13 without point-by-harmonic arrays.
    Field-line tracing, apex labels and quadratures are unchanged.
    """

    def __init__(self, ionosphere_height_km):
        super().__init__(kind="igrf", epoch=2020, ionosphere_height_km=ionosphere_height_km)
        g, h = ppigrf.read_shc(ppigrf.shc_fn)
        g, h = g.loc[self.epoch_datetime], h.loc[self.epoch_datetime]
        if max(n for n, _ in g.index) != 13:
            raise ValueError("The fixed-epoch kernel requires degree-13 IGRF coefficients.")
        # Store g and h in tesla with Schmidt factors, and the
        # associated Legendre recurrence coefficient k, by (m, n).
        self._coefficients = np.zeros((14, 14, 3))
        zonal = 1e-9
        for n in range(1, 14):
            zonal *= (2 * n - 1) / n
            schmidt = zonal
            for m in range(n + 1):
                if m:
                    schmidt *= np.sqrt((n - m + 1) * (2 if m == 1 else 1) / (n + m))
                k = ((n - 1) ** 2 - m**2) / ((2 * n - 1) * (2 * n - 3))
                self._coefficients[m, n] = (schmidt * g[n, m], schmidt * h[n, m], k)
        self._synthesis = _synthesis()

    def field_components(self, r, theta, phi):
        """Return geocentric (radial, south, east) components in T."""
        r, theta, phi = np.broadcast_arrays(
            np.asarray(r, float), np.asarray(theta, float), np.asarray(phi, float)
        )
        out = np.empty((3,) + r.shape)
        self._synthesis(
            r.size,
            self._coefficients,
            np.ascontiguousarray(ppigrf.RE * 1e3 / r, dtype=float),
            np.ascontiguousarray(np.deg2rad(theta), dtype=float),
            np.ascontiguousarray(np.deg2rad(phi), dtype=float),
            out,
        )
        return tuple(out)
