"""Independent volume and boundary identities for poloidal work."""

import numpy as np
import pytest
from experiments.igrf.spectral_energy import poloidal_source_energy_blocks, potential_modes
from kompe import SHBasis
from scripts.tools.observe_coupled_fields import field_and_energy
from scripts.tools.observe_coupled_mass_transfer import (
    INNER,
    OUTER,
    poloidal_coupling_work,
    radial_energy_blocks,
    selected_df_columns,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def test_full_poloidal_work_has_true_volume_pairings_and_normal_traces():
    """Check both signs, the lower ball, upper image and mixed terms."""
    basis = SHBasis(3, 3, legendre_method="scipy")
    ell = np.asarray(basis.n)
    nr, n = 8, 4
    rng = np.random.default_rng(14197)
    traces = rng.normal(size=(2, len(ell), n))
    source = np.zeros((nr, 3, len(ell), n))
    source[:, 2] = rng.normal(size=(nr, len(ell), n))
    controls = dict(green_order=64, energy_order=80)
    blocks = radial_energy_blocks(np.unique(ell), nr, **controls)
    work = poloidal_coupling_work(ell, blocks, traces, source[:, 2])

    currents = dict(
        basis=basis, source="independent-segments", current_field="free", coefficients=source
    )
    _, free, energy = field_and_energy(currents, *traces, radii=[1.17], **controls)
    norm = 4 * np.pi / (2 * ell + 1)
    dl = INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    du = OUTER * norm * ell
    own = traces[0].T @ (dl[:, None] * traces[0]) + traces[1].T @ (du[:, None] * traces[1])
    x = np.concatenate((traces, source[:, 2]))
    np.testing.assert_allclose(
        np.einsum("ikf,ikg->fg", x, work),
        np.asarray(energy["direct"]) - own,
        atol=2e-10,
        rtol=2e-11,
    )
    # Green's identity: a lower jump tests -a² Br(a); the upper
    # potential tests +R² Br(R), even with nonzero volume currents.
    chi, upper = traces
    image = upper - OUTER * free[1, 1]
    for side, r, d, sign in ((0, INNER, dl, -1), (1, OUTER, du, 1)):
        nr_total = free[side, 0] + potential_modes(ell, r, chi, image)[0]
        np.testing.assert_allclose(
            work[side] + d[:, None] * traces[side],
            sign * r * r * norm[:, None] * nr_total,
            atol=2e-11,
        )


def test_streamed_source_keeps_selected_columns_and_axis_order(tmp_path):
    """Do not expand multi-gigabyte observers for one or two fields."""
    x = np.arange(5 * 3 * 7 * 4).reshape(5, 3, 7, 4)
    p = tmp_path / "field.npz"
    np.savez_compressed(p, coefficients=x)
    np.testing.assert_array_equal(selected_df_columns(p, [3, 0]), x[:, 2][:, :, [3, 0]])


@pytest.mark.parametrize("degree", [1, 5, 12])
def test_source_energy_and_both_boundary_mutuals_of_a_manufactured_flux(degree):
    """A known flux with nonzero Br obeys both endpoint conditions."""
    from scipy.fft import dct
    from scipy.special import roots_legendre

    a, R, ell = INNER, OUTER, degree
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    c = (ell + 1) / ((ell + 1) * (R - a) ** 2 + 2 * R * (R - a))

    def flux(r):
        return r ** (ell + 1) * (1 - c * (r - a) ** 2)

    k = 2 * ell + 4
    t = np.sqrt(R - a) * (1 + np.cos(np.pi * (np.arange(k) + 0.5) / k)) / 2
    r = R - t**2
    # j_DF=(f''-N*f/r²)/r, from the manufactured field.
    current = -2 * c * r**ell - 4 * c * (ell + 1) * r ** (ell - 1) * (r - a)
    coefficients = dct(t * current) / k
    coefficients[0] /= 2
    _, work, mixed = next(poloidal_source_energy_blocks([ell], k, quadrature_order=80))

    z, w = roots_legendre(64)
    r = (R + a + (R - a) * z) / 2
    derivative = (ell + 1) * flux(r) / r - 2 * c * (r - a) * r ** (ell + 1)
    ball = (ell + 1) * flux(a) ** 2 / a
    gap = (R - a) / 2 * (w @ (derivative**2 + N * (flux(r) / r) ** 2))
    field_energy = N * norm * (ball + gap)
    np.testing.assert_allclose(coefficients @ work @ coefficients, field_energy, rtol=2e-12)
    np.testing.assert_allclose(
        coefficients @ mixed, N * norm * np.array([-flux(a), flux(R)]), rtol=2e-12
    )
