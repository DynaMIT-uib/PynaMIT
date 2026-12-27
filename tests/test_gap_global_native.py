"""Analytic and line integral checks on the native sheet coupling."""

import numpy as np
import pytest
from experiments.gap_native.global_induction import assemble
from experiments.gap_native.global_native import (
    block_errors,
    energy_error,
    path_mutual,
    projected_ribbon,
    ribbon_reference,
)
from kompe import SHBasis
from kompe.constants import MU0
from scipy.special import hyp2f1

from pynamit import InputPreparation
from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.igrf_trace import IGRFTraceField
from pynamit.simulation.electrodynamics.gap_crossing_chart import _join_apices
from pynamit.simulation.electrodynamics.gap_tubes import traced_tube_chart

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])
RI, RM = 6500e3, 2.98 * 6371.2e3


@pytest.mark.parametrize("apex", [1.1 * RI, RM])
def test_dipole_mutual(apex):
    """Integrate the angular factor of the degree-one sheet exactly."""
    basis = SHBasis(4, 4)
    chart = traced_tube_chart(MainField(B0=3e-5), RI, np.arange(24) * 15.0)
    native = ribbon_reference(chart, basis, apex)
    path = path_mutual(chart, basis, apex, native["labels"])
    np.testing.assert_allclose(path, native["mutual_H"], atol=1e-13)
    # Positive stream sin(theta) cos(phi) and sine ribbon. The
    # beta integral of -h(q) sqrt(q) / sqrt(1-a²q) gives 2F1.
    a = np.sqrt(1 - RI / apex)
    value = 2 * np.pi * MU0 * RI * a**3 / 3 * (4 / 35) * hyp2f1(0.5, 2.5, 4.5, a**2)
    i = basis.cosine_index_pairs.index((1, 1))
    j = len(basis.cosine_index_pairs) + basis.sine_index_pairs.index((1, 1))
    np.testing.assert_allclose(path[i], [0, 0, value], atol=1e-13)
    np.testing.assert_allclose(path[j], [0, -value, 0], atol=1e-13)
    np.testing.assert_allclose(path[:, 0], 0, atol=1e-13)
    # Integrating the energy of the uniform internal field and
    # the corresponding dipole outside yields 8 pi mu0 RI / 9.
    assert native["sheet_H"][i] == pytest.approx(8 * np.pi * MU0 * RI / 9, rel=1e-13)


def test_traced_paths():
    """Compare all IGRF mutual terms to vector potential linkage."""
    basis = SHBasis(4, 4)
    inputs = InputPreparation(
        Nmax=3, Mmax=3, Ncs=4, RI=RI, RM=RM, main_field_kind="igrf", main_field_epoch=2020.0
    )
    field = IGRFTraceField(inputs.main_field, RI)
    chart = traced_tube_chart(field, RI, np.arange(24) * 15.0, radial=10, latitude=20)
    chart["tables"] = _join_apices(chart, RI)
    native = ribbon_reference(chart, basis, RM)
    path = path_mutual(chart, basis, RM, native["labels"])
    assert np.linalg.norm(path[:, 0]) > 0.01
    np.testing.assert_allclose(path, native["mutual_H"], atol=1e-9)
    gram = np.block([[np.diag(native["sheet_H"]), path], [path.T, native["arc_H"]]])
    assert np.linalg.eigvalsh(gram)[0] > 0

    # The same signed current pair is representable on the full
    # whole-line grid, by constant current on each leg.
    chart["r0"] = 1.0
    model = assemble(chart, rows=12, cells=40, degree=4, radial=6, order=1, rm=RM)
    projected = projected_ribbon(model, chart["phi"], native["labels"])
    assert max(block_errors(projected, native).values()) < 1e-3
    assert energy_error(projected, native) < 0.003
    assert energy_error(projected, native, omit_mutual=True) > 0.1


def test_dipole_projection():
    """Check convergence and cut invariance of the energy blocks."""
    basis = SHBasis(3, 3)
    chart = traced_tube_chart(MainField(B0=3e-5), RI, np.arange(24) * 15.0)
    chart["r0"] = 1.0
    native = ribbon_reference(chart, basis, RM)

    def trial(cells, cut=None):
        model = assemble(chart, rows=12, cells=cells, degree=3, radial=4, order=1, rm=RM, cut=cut)
        return projected_ribbon(model, chart["phi"], native["labels"])

    coarse = trial(12)
    fine = trial(24)
    recut = trial(24, 1.57 * RI)
    for key in ("sheet_H", "mutual_H", "arc_H"):
        np.testing.assert_allclose(fine[key], recut[key], rtol=1e-12, atol=1e-12)
        assert block_errors(fine, native)[key] < 0.4 * block_errors(coarse, native)[key]
    assert energy_error(fine, native) < 0.002
