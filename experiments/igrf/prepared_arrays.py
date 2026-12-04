"""Read-only disk backing for large, prepared CPU integration arrays.

These files are regenerable numerical storage, not validation results.
They keep the exact dtype and values; mapping changes no approximation.
The caller owns the fresh directory and its lifetime. Existing files
are never overwritten or silently reused with different geometry.
"""

from pathlib import Path

import numpy as np


def disk_array(values, path):
    """Write one new NPY array and reopen it as a read-only memory map.

    The OS can reclaim clean mapped pages between operator actions,
    instead of keeping every radial shell's geometry in anonymous RAM.
    Application work arrays still need a separate memory budget.
    """
    path = Path(path)
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
    return np.load(path, mmap_mode="r", allow_pickle=False)
