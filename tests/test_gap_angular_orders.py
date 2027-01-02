"""Vary sheet longitude order without moving the magnetic tests."""

import numpy as np
import pytest
from experiments.gap_native.global_drivers import cap_signal
from experiments.gap_native.global_fields import background
from experiments.gap_native.global_induction import assemble, condense, diagnose, recover, solve
from experiments.gap_native.matched_study import delays
from experiments.gap_native.reduced import discretization
from experiments.gap_native.surface_modes import current_trace

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_independent_sheet_order():
    """Check nested work, field moments and an exact default limit."""
    chart = background("dipole", 12)
    opts = discretization(3, 2, rows=12, cells=8)
    opts.update(
        vacuum_degree=16,
        fast_modes=(3, 2),
        flux_modes=(2, 1),
        order=0,
        speed=0,
        incoming=cap_signal,
        trace_modes=(16, 5),
        equatorial_knots=(0.043, 0.085),
        zonal_excess=lambda t, f: 120 * np.exp(-(((t - 90) / 3) ** 2)),
    )
    base = assemble(chart, **opts)
    same = assemble(chart, **opts, sheet_order=2)
    fine = assemble(chart, **opts, sheet_order=4)
    s = 0.04 + 0.16j
    tau = delays(base)
    ref = solve(base, s, return_time=tau)
    np.testing.assert_array_equal(base["H"], same["H"])
    np.testing.assert_array_equal(ref["z"], solve(same, s, return_time=tau)["z"])
    np.testing.assert_array_equal(fine["space"]["low"], base["space"]["low"])
    np.testing.assert_array_equal(delays(fine), tau)
    added = 4 * len(fine["space"]["sheet_spline"].c)
    assert len(fine["H"]) - len(base["H"]) == added
    for x, y in zip(base["legs"], fine["legs"], strict=True):
        np.testing.assert_array_equal(x["B"], y["B"])
    # Restrict columns and equations together before solving.
    coeff = condense(fine, s, return_time=tau)
    keep = np.arange(len(fine["H"])) < len(base["H"])
    coarse = recover(*coeff, keep=keep)
    np.testing.assert_allclose(
        current_trace(fine, coarse), current_trace(base, ref), rtol=2e-9, atol=1e-7
    )
    for key in ("joule", "magnetic", "open"):
        a, b = diagnose(fine, coarse, s)[key], diagnose(base, ref, s)[key]
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)
    assert diagnose(fine, recover(*coeff), s)["error"] < 1e-11


def test_unresolved_sheet_order():
    """Reject Nyquist, invalid orders and use without local panels."""
    chart = background("dipole", 12)
    for value in [-1, 6, 7, 1.5, True]:
        with pytest.raises(ValueError, match="sheet order"):
            assemble(chart, sheet_order=value, sheet_panels=(4, 1, 1, 1))
    with pytest.raises(ValueError, match="sheet order"):
        assemble(chart, sheet_order=1)
