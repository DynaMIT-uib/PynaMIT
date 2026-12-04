"""Disk-backed preparation preserves exact arrays and file ownership."""

import numpy as np
import pytest
from experiments.igrf.prepared_arrays import disk_array


@pytest.mark.parametrize("dtype", [np.float64, np.complex128, np.int64])
def test_prepared_array_is_exact_read_only_and_cannot_overwrite(tmp_path, dtype):
    """Preserve noncontiguous input values without a lossy encoding."""
    original = np.arange(84).reshape(7, 12).astype(dtype)[:, ::3]
    if np.iscomplexobj(original):
        original += 1j * original[::-1]
    path = tmp_path / "metric.npy"
    mapped = disk_array(original, path)
    assert isinstance(mapped, np.memmap)
    assert mapped.dtype == original.dtype
    np.testing.assert_array_equal(mapped, original)
    assert not mapped.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        mapped[0, 0] = 9
    with pytest.raises(FileExistsError):
        disk_array(original + 2, path)
    np.testing.assert_array_equal(np.load(path), original)
