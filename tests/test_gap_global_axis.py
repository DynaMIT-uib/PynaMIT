"""Compare global induction to two scalar dipole line transfers."""

import numpy as np
import pytest
from experiments.gap_native.global_axis import compare
from experiments.gap_native.global_fields import RE, background
from experiments.gap_native.global_induction import assemble, diagnose, solve

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


@pytest.mark.parametrize("cut", [None, 1.4 * RE])
def test_dipole_reduces_to_scalar_elements(cut):
    """Match both branches with and without an internal cut."""
    rows, columns, cells = 8, 6, 12
    chart = background("dipole", columns=columns)
    model = assemble(
        chart,
        rows=rows,
        cells=cells,
        order=cells,
        degree=2,
        radial=2,
        hall=0,
        wind_order=0,
        cut=cut,
    )
    for period in (10, 60, 600):
        s = (1 + 2j * np.pi) / period
        state = solve(model, s)
        values = diagnose(model, state, s)
        # Neither the global magnetic projection nor the sheet stream
        # has a source in this axisymmetric Hall-free experiment.
        current = np.linalg.norm(state["current"][2][:, 0])
        assert np.linalg.norm(state["z"]) < 1e-10 * current
        assert values["error"] < 1e-11
        assert values["div"] < 1e-11
        errors = compare(state, values, s, rows, cells, columns, linear=True)
        assert max(errors) < 1e-10


def test_dipole_convergence():
    """Check trial reduction against a finer exponential propagator."""
    chart = background("dipole", columns=6)
    errors = []
    s = (1 + 2j * np.pi) / 10
    for order in (2, 4, 8):
        model = assemble(
            chart, rows=8, cells=24, order=order, degree=2, radial=2, hall=0, wind_order=0
        )
        state = solve(model, s)
        values = diagnose(model, state, s)
        errors.append(compare(state, values, s, 8, 512, 6))
    assert np.all(np.diff(errors, axis=0) < 0)
    assert max(errors[-1][:2]) < 0.009
    assert errors[-1][2] < 0.001
