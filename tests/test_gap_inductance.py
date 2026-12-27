"""Inductive gap, step 2: inductance H, linkage F and closure sheets.

Centered dipole. The standalone reference in experiments/gap is an
independent implementation of the same energies (its own geometry,
quadrature and Legendre functions); the axisymmetric shielding, the
frozen flux and the field-energy identities are exact checks.
"""

import functools

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
)
from pynamit.simulation.electrodynamics.gap_inductance import (
    _correction_potential,
    gap_cap_footprints,
    gap_closure_sheet,
    gap_closure_sheet_by_subtraction,
    gap_inductance,
    gap_poloidal_sources,
    gap_radial_rule,
    gap_shell_quadrature,
    gap_toroidal_inductance,
    gap_upper_sheet_work,
    shell_current_pairing,
    shell_current_pairing_by_subtraction,
)
from pynamit.simulation.electrodynamics.gap_voltage import _line_correction

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

# The reference's geometry: R_I, R_M and the equatorial surface field.
RI, RM, BE, RE = 6500e3, 9567.15e3, 3.0e-5, 6371.2e3
DEGREE = 80


def _field(kind="dipole"):
    return MainField(kind=kind, epoch=2020, B0=BE)


@functools.cache
def _order_one():
    """One azimuthal order, the reference's production-like level."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(DEGREE, 1)
    result = gap_inductance(field, items, RI, RM, basis, equivalent_degree=DEGREE)
    return field, items, basis, result


@functools.cache
def _reference(order):
    from experiments.gap import dipole_reference_hp as HP

    basis = HP.HPBasis(order, 6, np.array([0.0, 1.0]), 6, l_eq=DEGREE)
    H, P_RM = HP.assemble(basis, l_max=DEGREE)
    r, sig, W, drds, _, _ = HP.radial_rule(basis.tau_nodes, 16, DEGREE)
    count = int(np.sum(basis.fac))
    toroidal = np.zeros((count, count))
    for k in range(r.size):
        parts = HP.shell_parts(r[k], sig[k], basis.tau_nodes, 56, 48)
        energy = np.real(HP.shell_toroidal(basis, r[k], sig[k], parts))
        toroidal += MU0 * W[k] * drds[k] * r[k] ** 4 * energy[:count, :count]
    return basis, H, P_RM, toroidal


def _to_reference(items, order):
    """Native cosine items of one order and their map to the reference.

    Native and reference currents agree up to a factor per item: the
    reference field points outward in the north (the native dipole is
    Earth-like), and its sheet amplitude A carries B_E R_E^3 / R_M^2 A
    per radian through the footprint (outward in the north).
    """
    selected = [i for i, item in enumerate(items) if item[2] == order and item[3] == "cos"]
    sheet = RM**2 / (BE * RE**3)
    scale = {"closed": -1.0, "north": -1.0, "south": -1.0, "sheet_north": sheet}
    scale["sheet_south"] = -sheet
    factors = np.array([scale[items[i][0]] for i in selected])
    # Complex reference fields exp(i m phi) carry twice the real energy.
    half = 0.5 if order else 1.0
    return selected, factors, half


def _jacobi_difference(native, expected, scale=None):
    """Largest difference relative to sqrt(scale_ii scale_jj).

    The scale defaults to the expected matrix.
    """
    d = np.sqrt(np.abs(np.diag(expected if scale is None else scale)))
    return np.max(np.abs(native - expected) / np.outer(d, d))


def _shielded_fraction(result, k):
    """U*/(||h||^2/2) for the unit external radial field of mode k."""
    f = result["F"][:, k]
    degree = result["degree"][k]
    energy = 0.5 * f @ np.linalg.solve(result["H"], f)
    weight = RM**3 * (2 * degree + 1) / (MU0 * degree * (degree + 1))
    field_energy = 0.5 * result["norms"][k] * weight
    return energy / field_energy


def test_toroidal_energy_matches_the_standalone_reference():
    """Exact shell inverse Laplacian against the reference (m = 1)."""
    _, items, _, result = _order_one()
    basis, _, _, toroidal = _reference(1)
    selected, factors, half = _to_reference(items, 1)
    expected = half * factors[:, None] * toroidal * factors[None, :]
    native = result["toroidal"][np.ix_(selected, selected)]
    assert _jacobi_difference(native, expected) < 1e-9


def test_current_free_axisymmetric_toroidal_energy_matches_the_reference():
    """Axisymmetric order on current-free circuits, same radial rule."""
    field = _field()
    items = gap_current_items(max_order=0, closed_count=6, cap_degree=6)
    rule = gap_radial_rule(RI, RM, DEGREE)
    result = gap_inductance(
        field, items, RI, RM, SHBasis(4, 0), equivalent_degree=4, radial_rule=rule
    )
    basis, _, _, toroidal = _reference(0)
    from experiments.gap import dipole_reference_hp as HP

    selected, factors, half = _to_reference(items, 0)
    net = -np.real(HP.drive(basis, lambda x: np.ones_like(x)))[: len(selected)] * factors
    free = current_free_basis(net)
    expected = free.T @ (half * factors[:, None] * toroidal * factors[None, :]) @ free
    native = free.T @ result["toroidal"][np.ix_(selected, selected)] @ free
    assert _jacobi_difference(native, expected) < 1e-9


def test_full_inductance_matches_the_standalone_reference():
    """Poloidal parts, equivalent currents and F vs the reference."""
    _, items, basis, result = _order_one()
    ref_basis, H_ref, P_RM, _ = _reference(1)
    selected, factors, half = _to_reference(items, 1)
    count = len(selected)
    expected = half * factors[:, None] * np.real(H_ref[:count, :count]) * factors[None, :]
    native = result["H"][np.ix_(selected, selected)]
    assert _jacobi_difference(native, expected) < 1e-6
    # Field-aligned block after eliminating every equivalent current.
    H, n = result["H"], len(items)
    coupling = H[np.ix_(selected, range(n, H.shape[0]))]
    native_schur = native - coupling @ np.linalg.solve(H[n:, n:], coupling.T)
    eq = [i for i, (kind, _) in enumerate(ref_basis.items) if kind == "eq"]
    schur = H_ref[:count, :count] - H_ref[:count][:, eq] @ np.linalg.solve(
        H_ref[np.ix_(eq, eq)], H_ref[eq][:, :count]
    )
    expected_schur = half * factors[:, None] * np.real(schur) * factors[None, :]
    assert _jacobi_difference(native_schur, expected_schur) < 1e-6
    # Shielded fractions; the complex framework doubles U.
    from experiments.gap import dipole_reference_hp as HP
    from experiments.gap import external_jump as EJ

    for degree in (1, 2, 3, 4):
        reference = HP.solve(H_ref, EJ.load_vector(P_RM, 1, {degree: 1.0}))["U"]
        reference = reference / EJ.norm_h2({degree: 1.0}, 1)
        for k in np.flatnonzero((basis.n == degree) & (basis.m == 1)):
            fraction = _shielded_fraction({**result, "degree": basis.n}, k)
            assert fraction == pytest.approx(reference, rel=2e-6)


def test_axisymmetric_shielding_is_exact():
    """Order 0: the sheet alone shields a fraction (R_I/R_M)^(2l+1)."""
    items = gap_current_items(max_order=0, closed_count=4, cap_degree=3)
    basis = SHBasis(6, 0)
    result = gap_inductance(_field(), items, RI, RM, basis, equivalent_degree=6)
    for k in range(basis.n.size):
        fraction = _shielded_fraction({**result, "degree": basis.n}, k)
        assert fraction == pytest.approx((RI / RM) ** (2 * basis.n[k] + 1), rel=1e-12)


def test_external_jump_freezes_the_flux_through_the_ionosphere():
    """H dy = -F de leaves no radial field change on R_I (B.7)."""
    _, items, basis, result = _order_one()
    degree = np.asarray(basis.n, dtype=float)
    N = degree * (degree + 1)
    for k in np.flatnonzero(degree <= 4):
        dy = -np.linalg.solve(result["H"], result["F"][:, k])
        self_field = N * (dy @ result["P_inner"]) / RI
        external = np.zeros(degree.size)
        external[k] = (RI / RM) ** (degree[k] - 1)
        assert np.max(np.abs(self_field + external)) < 1e-10 * external[k]


def test_poloidal_energy_equals_the_field_energy():
    """The free-space kernel equals int |b|^2/mu0 over all space.

    P(r) and d(rP)/dr are rebuilt from the sources on the radial nodes,
    the regions below R_I and above R_M are integrated analytically.
    """
    _, items, basis, result = _order_one()
    rule, sources = result["radial_rule"], result["sources"]
    r, w = rule["radius"], rule["weight"]
    n, size = len(items), result["H"].shape[0]
    degree = np.asarray(basis.n, dtype=float)
    energy = np.zeros((size, size))
    rho = (r / RM)[:, None]
    for ell in np.unique(degree):
        for k in np.flatnonzero(degree == ell):
            # P = mu0/(2l+1) [r^(-l-1) int_<r r'^(l+2) Q
            #                 + r^l int_>r r'^(1-l) Q],
            # scaled by R_M to avoid overflow at high degree.
            f = sources[:, :, k] * (r**2)[:, None]  # (shells, items)
            below = rho ** (-ell - 1) * (rule["below"] @ (f * rho**ell)) / RM
            above = rho**ell * (rule["above"] @ (f * rho ** (-ell - 1))) / RM
            P = np.zeros((r.size, size))
            dP = np.zeros((r.size, size))  # d(rP)/dr
            P[:, :n], dP[:, :n] = below + above, -ell * below + (ell + 1) * above
            for j in np.flatnonzero(result["equivalent_index"] == k):
                P[:, n + j] = RI * (RI / r) ** (ell + 1)
                dP[:, n + j] = -ell * RI * (RI / r) ** (ell + 1)
            P, dP = MU0 / (2 * ell + 1) * P, MU0 / (2 * ell + 1) * dP
            Nl = ell * (ell + 1)
            gap = (P / r[:, None]).T @ (w[:, None] * r[:, None] ** 2 * Nl**2 * P / r[:, None])
            gap += (dP / r[:, None]).T @ (w[:, None] * r[:, None] ** 2 * Nl * dP / r[:, None])
            P_I, P_M = result["P_inner"][:, k], result["P_outer"][:, k]
            inner = np.outer(P_I, P_I) * Nl * (ell + 1) * RI
            outer = np.outer(P_M, P_M) * Nl * ell * RM
            energy += result["norms"][k] * (gap + inner + outer) / MU0
    # Scale by the full H: order-0 currents have no poloidal field.
    assert _jacobi_difference(energy, result["poloidal"], result["H"]) < 1e-8


def test_inductance_is_positive_definite_on_current_free_circuits():
    """Jacobi-scaled H > 0 on the current-free space (B.9: 3.7e3)."""
    field, items, _, result = _order_one()
    grids = gap_footprint_grids(field, RI, RM, 2000)
    free = current_free_basis(net_radial_current(items, field, grids, RI, RM))
    extra = result["H"].shape[0] - len(items)
    basis = np.block(
        [[free, np.zeros((len(items), extra))], [np.zeros((extra, free.shape[1])), np.eye(extra)]]
    )
    H = basis.T @ result["H"] @ basis
    np.testing.assert_allclose(H, H.T, rtol=0, atol=1e-12 * np.max(np.abs(H)))
    d = np.sqrt(np.diag(H))
    eigenvalues = np.linalg.eigvalsh(H / np.outer(d, d))
    assert eigenvalues[0] > 0
    assert eigenvalues[-1] / eigenvalues[0] < 1e5


def test_inductance_does_not_depend_on_the_dipole_frame():
    """Kaiju's GEO-frame dipole gives the MAG-frame dipole's H."""
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=2)
    kwargs = {"equivalent_degree": 6, "cap_count": 24, "closed_count": 24}
    rule = gap_radial_rule(RI, RM, 8)
    dipole = gap_inductance(_field(), items, RI, RM, SHBasis(8, 8), radial_rule=rule, **kwargs)
    kaiju = gap_inductance(
        _field("kaiju_dipole"), items, RI, RM, SHBasis(8, 8), radial_rule=rule, **kwargs
    )
    # The equivalent currents are harmonics of each model frame and
    # differ; the field-aligned circuits are the same currents.
    n = len(items)
    assert _jacobi_difference(kaiju["toroidal"], dipole["toroidal"]) < 1e-10
    assert _jacobi_difference(kaiju["H"][:n, :n], dipole["H"][:n, :n]) < 1e-8


@pytest.mark.parametrize(
    ("radius", "boundary"), [(RI, "inner"), (0.5 * (RI + RM), "inner"), (RM, "outer")]
)
def test_closure_sheet_closes_the_radial_current(radius, boundary):
    """div_S K_I = -jr on R_I, div_S K_M = +jr on R_M, weakly.

    Also int |K|^2 dS equals the shell pairing <jr, (-Lap_S)^-1 jr>. On
    R_M the separatrix sheets arrive at the grazing curve.
    """
    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=3)
    caps = gap_cap_footprints(field, items, RI, RM, 56, 8)
    parts, sheets = gap_shell_quadrature(field, items, RI, RM, radius, caps, 48)
    K = gap_closure_sheet(parts, sheets, radius, boundary)
    pairing = shell_current_pairing(parts, sheets, radius)
    energy = sum(
        np.einsum("cipl,cjpl,pl->ij", k, k, p["solid_angle"])
        for k, p in zip(K, parts, strict=True)
    )
    # Closed-band items carry no current on R_M.
    active = np.diag(pairing) > 0
    assert np.all(energy[~active] == 0.0)
    energy, pairing = energy[active][:, active], pairing[active][:, active]
    assert _jacobi_difference(radius**2 * energy, pairing) < 1e-11
    basis = SHBasis(30, 2)
    divergence, source = 0.0, 0.0
    for k, part in zip(K, parts, strict=True):
        if part["grid"] is None:  # no closed lines on R_M
            continue
        gradient = basis.surface_gradient_operator(part["grid"], persist=False).to_array()
        gradient = np.asarray(gradient)
        Y = np.asarray(basis.scalar_evaluation_operator(part["grid"], persist=False).to_array())
        weights = part["solid_angle"].ravel()
        divergence = divergence + radius * np.einsum(
            "cip,cpk->ik", k.reshape(2, len(items), -1), gradient * weights[None, :, None]
        )
        current = (part["jr"] * part["solid_angle"][None]).reshape(len(items), -1)
        source = source + radius**2 * current @ Y
    for sheet in sheets:
        Y = np.asarray(basis.scalar_evaluation_operator(sheet["grid"], persist=False).to_array())
        source = source + (sheet["current"] * sheet["line_weight"]) @ Y
    # int K.grad_S Y dS = -int div_S(K) Y dS = +-int jr Y dS. On R_M the
    # crossings crowd the grazing curve, which costs a few digits.
    sign, tolerance = (1.0, 1e-12) if boundary == "inner" else (-1.0, 1e-10)
    assert np.max(np.abs(divergence - sign * source)) < tolerance * np.max(np.abs(source))


def test_horizontal_cap_current_at_grazing():
    """Integrate the first two dipole cap profiles up to the fold.

    For degree and order one the latitude factor is sqrt(1 - x²),
    x² = sigma² + rho tau², rho = r/R_M. Including the current's
    own latitude factor leaves the moments of (1 - tau²)/x.
    The odd cap polynomial checks the row order in both caps.
    """
    items = [(side, j, 1, "cos") for side in ("north", "south") for j in (0, 1)]
    basis = SHBasis(2, 1)
    sigma = np.array([1e-5, 1e-3, 0.04, 0.4])
    rho = 1 - sigma**2
    radius = rho * RM
    result = gap_poloidal_sources(
        _field(),
        items,
        RI,
        RM,
        basis,
        {"radius": radius, "weight": np.ones_like(radius)},
        cap_count=24,
        closed_count=12,
    )
    i0 = np.arcsinh(np.sqrt(rho) / sigma) / np.sqrt(rho)
    i1 = 1 / (1 + sigma)
    i2 = (1 - sigma**2 * i0) / (2 * rho)
    i3 = (1 - 2 * sigma**2 * i1) / (3 * rho)
    first = i0 - i2
    second = np.sqrt(3) * (2 * (i1 - i3) - first)
    scale = -3 * BE * RE**3 * np.sqrt(rho) / (8 * RM * radius**2)
    expected = scale[:, None] * np.column_stack((first, second, first, second))
    dipole, quadrupole = np.flatnonzero(basis.m == 1)[-2:]
    np.testing.assert_allclose(result[:, :, dipole], expected, rtol=3e-7, atol=0)
    # P_2^1 = sqrt(3) x sqrt(1-x²). Its x cancels the pole,
    # so the two remaining moments are ordinary polynomials.
    regular = (
        scale[:, None]
        * (5 * np.sqrt(3) / 9)
        * np.array([2 / 3, -np.sqrt(3) / 6, -2 / 3, np.sqrt(3) / 6])
    )
    np.testing.assert_allclose(result[:, :, quadrupole], regular, rtol=3e-10, atol=0)


def test_poloidal_source_matches_the_reference_pointwise():
    """Q synthesized on a shell matches the reference in sign and size.

    Energies cannot see a global sign of Q; its synthesized field can.
    Both are truncated at the same degree, so they agree everywhere.
    """
    from experiments.gap import dipole_reference_hp as HP
    from experiments.gap.upper_load_dipole import legendre_norm

    _, items, basis, result = _order_one()
    ref_basis, _, _, _ = _reference(1)
    selected, factors, _ = _to_reference(items, 1)
    shell = result["radial_rule"]["radius"].size // 2
    radius = result["radial_rule"]["radius"][shell]
    sigma = np.sqrt(1.0 - radius / RM)
    parts = HP.shell_parts(radius, sigma, ref_basis.tau_nodes, 56, 48)
    reference = HP.shell_poloidal_source(ref_basis, radius, sigma, parts, DEGREE)
    x = np.array([-0.8, -0.3, 0.1, 0.45, 0.9])
    longitude = np.array([0.0, 50.0, 140.0, 260.0])
    X, L = np.meshgrid(x, longitude, indexing="ij")
    grid = SphericalGrid(theta=np.rad2deg(np.arccos(X.ravel())), phi=L.ravel())
    Y = np.asarray(basis.scalar_evaluation_operator(grid, persist=False).to_array())
    native = result["sources"][shell][selected] @ Y.T
    P, _ = legendre_norm(DEGREE, 1, X.ravel())
    phase = np.exp(1j * np.deg2rad(L.ravel())) / np.sqrt(2.0 * np.pi)
    expected = factors[:, None] * np.real((reference[: len(selected)] @ P) * phase)
    scale = np.max(np.abs(expected), axis=1, keepdims=True)
    np.testing.assert_allclose(native / scale, expected / scale, rtol=0, atol=1e-7)


def _traced_shells(field, radius, counts=(24, 16, 24)):
    """Return shell quadratures of a field and the centered dipole."""
    cap_count, longitudes, closed_count = counts
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    dipole = _field()
    caps = gap_cap_footprints(field, items, RI, RM, cap_count, longitudes)
    reference = gap_cap_footprints(dipole, items, RI, RM, cap_count, longitudes)
    shell = gap_shell_quadrature(field, items, RI, RM, radius, caps, closed_count)
    base = gap_shell_quadrature(dipole, items, RI, RM, radius, reference, closed_count)
    return shell, base


def test_traced_shells_reproduce_the_dipole_shells():
    """Nodes placed by tracing equal the dipole label identity's."""
    traced = TracedMainField(_field(), RI)
    for radius in (RI, 8000e3, 9500e3, RM):
        (parts, sheets), (reference, reference_sheets) = _traced_shells(traced, radius)
        for part, base in zip(parts, reference, strict=True):
            if base["grid"] is None:
                continue
            np.testing.assert_allclose(part["grid"].theta, base["grid"].theta, atol=1e-5)
            scale = np.max(base["solid_angle"])
            np.testing.assert_allclose(part["solid_angle"], base["solid_angle"], atol=1e-5 * scale)
        exact = shell_current_pairing(reference, reference_sheets, radius)
        value = shell_current_pairing(parts, sheets, radius)
        np.testing.assert_allclose(value, exact, rtol=0, atol=1e-6 * np.abs(exact).max())


def test_row_kernel_pairs_the_same_circuit_combinations():
    """Combine circuits before and after the latitude solve."""
    field = _field()
    items = gap_current_items(max_order=3, closed_count=5, cap_degree=6)
    caps = gap_cap_footprints(field, items, RI, RM, 16, 12)
    # Balance the A/radian sheet sources and A/(m^2 T) amplitudes.
    combine = np.random.default_rng(14).normal(size=(len(items), 6))
    combine[[entry[0].startswith("sheet") for entry in items]] *= 1e8
    for r in (RI, 8000e3, RM):
        parts, sheets = gap_shell_quadrature(field, items, RI, RM, r, caps, 12)
        full = shell_current_pairing(parts, sheets, r)
        area = [{**p, "jr": np.einsum("ij,ikl->jkl", combine, p["jr"])} for p in parts]
        rims = [{**s, "current": combine.T @ s["current"]} for s in sheets]
        direct = shell_current_pairing(area, rims, r)
        assert _jacobi_difference(combine.T @ full @ combine, direct) < 5e-13


def test_pairing_by_subtraction_is_exact_on_rotated_dipoles():
    """Correction vanishes for the dipole and a tilted dipole."""
    for kind in ("dipole", "kaiju_dipole"):
        traced = TracedMainField(_field(kind), RI)
        for radius in (6600e3, 9500e3):
            (parts, sheets), (reference, reference_sheets) = _traced_shells(traced, radius)
            exact = shell_current_pairing(parts, sheets, radius)
            value = shell_current_pairing_by_subtraction(
                parts, sheets, reference, reference_sheets, radius
            )
            np.testing.assert_allclose(value, exact, rtol=0, atol=1e-6 * np.abs(exact).max())


def test_ring_potential_across_near_row_threshold():
    """Resolve both phases just inside and outside two grid steps."""
    columns = 24
    phi = 2 * np.pi * np.arange(columns) / columns
    mode = 6
    phases = np.stack((np.cos(mode * phi), np.sin(mode * phi)))
    q = np.hstack((np.zeros_like(phases), phases)) * (2 * np.pi / columns)
    # At the equator the squared chord to Mercator latitude s is
    # 2 (1 - sech s). Prescribe an exact order-six ring potential.
    threshold = np.arccosh(1 / (1 - 8 * np.sin(np.pi / columns) ** 2))
    longitude = 37.0
    angle = np.deg2rad(longitude)
    target = np.array([np.cos(angle), np.sin(angle), 0.0])

    def rings(s):
        z = np.array([0.0, s])[:, None]
        xyz = np.stack(np.broadcast_arrays(np.cos(phi), np.sin(phi), np.sinh(z)), axis=-1)
        return (xyz / np.cosh(z)[..., None]).reshape(-1, 3)

    reference = 0.69
    u = rings(reference)
    for s in (threshold - 1e-8, threshold + 1e-8):
        x = rings(s)
        factor = (np.exp(-mode * s) - np.exp(-mode * reference)) / (2 * mode)
        nodes = _correction_potential(x, u, q, columns)
        point = _line_correction(x, u, q, columns, target, target, longitude)
        phase = np.array([np.cos(mode * angle), np.sin(mode * angle)])
        np.testing.assert_allclose(nodes[:columns], factor * phases.T, atol=5e-12, rtol=0)
        np.testing.assert_allclose(point, factor * phase, atol=5e-12, rtol=0)


def test_row_integration_matches_the_difference_of_two_ring_potentials():
    """All rows interact across batches, including each ring itself.

    The order-m potential of a ring at Mercator latitude s' is
    exp(-m |s - s'|)/(2m). Stretch the spacing between the rings and
    keep their current per radian unchanged.
    """
    columns = 16
    phi = np.arange(columns) * (2.0 * np.pi / columns)
    s = np.linspace(-0.2, 0.2, 84)
    stretched = 1.2 * s

    def rings(latitude):
        z = np.broadcast_to(np.tanh(latitude)[:, None], (s.size, columns))
        rho = 1.0 / np.cosh(latitude)[:, None]
        return np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=-1).reshape(-1, 3)

    profiles = np.stack((np.cos(phi), np.sin(2 * phi)))
    q = np.tile(profiles, s.size) * (2.0 * np.pi / columns) / s.size
    change = _correction_potential(rings(stretched), rings(s), q, columns)
    # On a source ring, between columns, use the same analytic
    # potential. Resolve the logarithms around the fractional target.
    longitude = 37.0
    angle = np.deg2rad(longitude)
    j = 7

    def point(latitude):
        return np.array([np.cos(angle), np.sin(angle), np.sinh(latitude)]) / np.cosh(latitude)

    between = _line_correction(
        rings(stretched), rings(s), q, columns, point(stretched[j]), point(s[j]), longitude
    )
    distance = np.abs(s[:, None] - s)
    for m, profile in enumerate(profiles, 1):
        kernel = (np.exp(-1.2 * m * distance) - np.exp(-m * distance)) / (2 * m)
        expected = kernel.mean(axis=1)[:, None] * profile
        np.testing.assert_allclose(change[:, m - 1], expected.ravel(), rtol=0.0, atol=1e-9)
        value = np.cos(angle) if m == 1 else np.sin(2 * angle)
        np.testing.assert_allclose(between[m - 1], kernel[j].mean() * value, atol=1e-9, rtol=0)


def test_pairing_is_exact_for_harmonics_up_to_high_orders():
    """Single harmonics Y_l^m on dipole shells, orders up to 63.

    The pairing is delta int Y^2 dOmega / (l (l + 1)). The shell rules
    resolve these harmonics, so every order the longitude rule carries
    (128 longitudes) must reproduce it; passes that integrated
    ((1 + x)/(1 - x))^(m/2) times the density lost everything to
    round-off at high orders.
    """
    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    caps = gap_cap_footprints(field, items, RI, RM, 56, 128)
    harmonics = [(2, 1), (9, 8), (22, 20), (65, 63), (66, 63)]
    nodes, weights = np.polynomial.legendre.leggauss(200)

    def latitude_part(degree, order, x):
        derivative = np.polynomial.legendre.legder(np.eye(degree + 1)[degree], order)
        return (1.0 - x**2) ** (order / 2.0) * np.polynomial.legendre.legval(x, derivative)

    # int Y^2 dOmega for Y = latitude_part cos(m phi).
    expected = np.diag(
        [np.pi * weights @ latitude_part(n, m, nodes) ** 2 / (n * (n + 1.0)) for n, m in harmonics]
    )
    for radius in (6600e3, 8000e3, 9500e3):
        parts, sheets = gap_shell_quadrature(field, items, RI, RM, radius, caps, 48)
        harmonic_parts = []
        for part in parts:
            q = part["rule"]
            jr = [
                latitude_part(n, m, q["x"])[:, None] * np.cos(m * q["longitude"])[None, :]
                for n, m in harmonics
            ]
            harmonic_parts.append({**part, "jr": np.array(jr).reshape(len(harmonics), -1, 128)})
        silent = [{**sheet, "current": np.zeros((len(harmonics), 128))} for sheet in sheets]
        value = shell_current_pairing(harmonic_parts, silent, radius)
        assert _jacobi_difference(value, radius**4 * expected) < 1e-12


def test_pairing_does_not_amplify_irregular_high_orders():
    """Noise of 1e-10 in jr changes the pairing by about as much.

    Order-m passes that integrated ((1 + x)/(1 - x))^(m/2) times the
    density amplified content that does not vanish like
    (1 - x^2)^(m/2) at the poles (tracing noise) by up to
    exp(m (s_max - s_min)); with 32 longitudes such noise changed the
    pairing by 2e-3 to 0.2. Checked here with 128 (orders up to 63).
    """
    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    caps = gap_cap_footprints(field, items, RI, RM, 56, 128)
    rng = np.random.default_rng(0)
    for radius in (6600e3, 9500e3):
        parts, sheets = gap_shell_quadrature(field, items, RI, RM, radius, caps, 48)
        noisy = []
        for part in parts:
            if part["grid"] is not None:
                noise = 1.0 + 1e-10 * rng.standard_normal(part["jr"].shape)
                part = {**part, "jr": part["jr"] * noise}
            noisy.append(part)
        exact = shell_current_pairing(parts, sheets, radius)
        value = shell_current_pairing(noisy, sheets, radius)
        assert _jacobi_difference(value, exact) < 1e-9


def test_relative_energy_retains_the_sheet_when_current_units_change():
    """The reference energy is a^2 + (a + b)^2 with sheet current b.

    A change of 0.01 b^2 reaches 2 % at a = -b/2, in any units.
    The raw coefficients differ by about 1e9 on the gap shells.
    """
    from experiments.gap_native.operators import energy_difference

    for factor in (1.0, 1e9):
        reference = np.array([[2 * factor**2, factor], [factor, 1.0]])
        result = energy_difference(np.diag([0.0, 0.01]), reference)
        assert result["resolved"] == 2
        assert result["energy min"] == pytest.approx(0.0, abs=1e-15)
        assert result["energy max"] == pytest.approx(0.02, abs=1e-15)
        assert result["epsilon"] == pytest.approx(0.02, abs=1e-15)


def test_pairing_by_subtraction_on_a_deformed_dipole():
    """A traced dipole plus a 10 % axial octupole.

    Its shells are products, so the exact pairing applies and is the
    reference. Near rows are integrated along the rows: the result does
    not depend on the number of longitudes, and the remaining error is
    the tau rule's (second order in its spacing; 24 nodes here).
    """
    from experiments.gap_native.hybrid_dynamics import Octupole

    traced = TracedMainField(Octupole(), RI, step=1e-2)
    for radius in (7000e3, 9000e3):
        values = []
        for longitudes in (16, 32):
            shells = _traced_shells(traced, radius, (24, longitudes, 24))
            (parts, sheets), (reference, reference_sheets) = shells
            exact = shell_current_pairing(parts, sheets, radius)
            value = shell_current_pairing_by_subtraction(
                parts, sheets, reference, reference_sheets, radius
            )
            assert _jacobi_difference(value, exact) < 5e-3
            values.append(value)
        assert _jacobi_difference(values[1], values[0]) < 1e-5


def test_exact_pairing_refuses_shells_without_product_structure():
    """Traced rows that are not latitude circles need subtraction.

    The deformed dipole tilted by 30 degrees with labels in the
    untilted frame: its rows are tilted circles with nodes at nonuniform
    longitudes, so the exact pairing must refuse them instead of
    returning a wrong value.
    """
    from experiments.gap_native.tilted_pairing import fields

    misaligned, aligned = fields(30.0)
    for field, product in ((misaligned, False), (aligned, True)):
        (parts, sheets), _ = _traced_shells(field, 8000e3, (16, 16, 16))
        assert all(p["rule"]["product"] == product for p in (*parts, *sheets))
        if product:
            shell_current_pairing(parts, sheets, 8000e3)
        else:
            with pytest.raises(NotImplementedError):
                shell_current_pairing(parts, sheets, 8000e3)


def test_inductance_assembles_from_shell_subsets():
    """H and F from toroidal parts and sources of shell subsets.

    Shells computed apart (in parallel, or cached) and assembled give
    the inductance computed in one call.
    """
    field = _field()
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=2)
    basis = SHBasis(6, 1)
    rule = gap_radial_rule(RI, RM, 6)
    kwargs = {"cap_count": 24, "closed_count": 24, "longitude_count": 6}
    whole = gap_inductance(
        field, items, RI, RM, basis, equivalent_degree=6, radial_rule=rule, **kwargs
    )
    count = rule["radius"].size
    halves = (range(0, count // 2), range(count // 2, count))
    toroidal = sum(
        gap_toroidal_inductance(field, items, RI, RM, rule, shells=half, **kwargs)
        for half in halves
    )
    sources = np.concatenate(
        [
            gap_poloidal_sources(field, items, RI, RM, basis, rule, shells=half, **kwargs)
            for half in halves
        ]
    )
    for magnetic, projected in ((toroidal, sources), (toroidal, None), (None, sources)):
        parts = gap_inductance(
            field,
            items,
            RI,
            RM,
            basis,
            equivalent_degree=6,
            radial_rule=rule,
            toroidal=magnetic,
            sources=projected,
            **kwargs,
        )
        for name in ("H", "F", "P_inner", "P_outer"):
            np.testing.assert_allclose(parts[name], whole[name], rtol=1e-12, atol=0.0)


def _l2(values, parts):
    """Return the area-weighted squared norm per item of sheets."""
    return sum(
        np.einsum("cipl,cipl,pl->i", k, k, p["solid_angle"])
        for k, p in zip(values, parts, strict=True)
    )


def test_closure_sheet_by_subtraction_is_exact_on_rotated_dipoles():
    """Traced dipoles, aligned and tilted: the exact closure sheets."""
    for kind in ("dipole", "kaiju_dipole"):
        traced = TracedMainField(_field(kind), RI)
        (parts, sheets), (reference, reference_sheets) = _traced_shells(traced, RI)
        exact = gap_closure_sheet(parts, sheets, RI, "inner")
        value = gap_closure_sheet_by_subtraction(
            parts, sheets, reference, reference_sheets, RI, "inner"
        )
        difference = [v - e for v, e in zip(value, exact, strict=True)]
        assert np.max(_l2(difference, parts) / _l2(exact, parts)) < 1e-12


def test_closure_sheet_by_subtraction_closes_the_radial_current():
    """Weak divergence on the tilted dipole with untilted labels.

    int K.grad Y dS equals int jr Y dS plus the sheets' line currents
    for harmonics the rules resolve. For sheet items the source is the
    line current alone, so this checks the jump of the normal closure
    current across the separatrix; area items carry the tau rule's
    error (second order in its spacing, 24/24 nodes here).
    """
    from experiments.gap_native.tilted_pairing import fields

    misaligned, _ = fields(30.0)
    (parts, sheets), (reference, reference_sheets) = _traced_shells(misaligned, RI)
    closure = gap_closure_sheet_by_subtraction(
        parts, sheets, reference, reference_sheets, RI, "inner"
    )
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(6, 6)
    divergence, source = 0.0, 0.0
    for k, part in zip(closure, parts, strict=True):
        grid = part["grid"]
        gradient = np.asarray(basis.surface_gradient_operator(grid, persist=False).to_array())
        Y = np.asarray(basis.scalar_evaluation_operator(grid, persist=False).to_array())
        weights = part["solid_angle"].ravel()
        divergence = divergence + RI * np.einsum(
            "cip,cpk->ik", k.reshape(2, len(items), -1), gradient * weights[None, :, None]
        )
        current = (part["jr"] * part["solid_angle"][None]).reshape(len(items), -1)
        source = source + RI**2 * current @ Y
    for sheet in sheets:
        Y = np.asarray(basis.scalar_evaluation_operator(sheet["grid"], persist=False).to_array())
        source = source + (sheet["current"] * sheet["line_weight"]) @ Y
    error = np.max(np.abs(divergence - source), axis=1) / np.max(np.abs(source), axis=1)
    sheet_items = [i for i, item in enumerate(items) if item[0].startswith("sheet")]
    assert np.max(error[sheet_items]) < 3e-4
    assert np.max(error) < 2e-2


def test_radial_precision():
    """Reject a magnetic shell rounded onto the upper boundary."""
    with pytest.raises(ValueError, match="distinct and interior"):
        gap_radial_rule(RI, RM, 8, nodes_per_piece=128)


def test_closed_shell_just_inside_upper_boundary():
    """Keep closed rows on the regular side of the separatrix."""
    field = _field()
    outer = 2.5 * 6378.1e3
    radius = gap_radial_rule(RI, outer, 8, nodes_per_piece=32)["radius"][0]
    assert 0 < outer - radius < 1e-5
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=2)
    caps = gap_cap_footprints(field, items, RI, outer, 56, 6)
    parts, sheets = gap_shell_quadrature(field, items, RI, outer, radius, caps, 48)
    cap_items = [kind != "closed" for kind, *_ in items]
    for part in parts[1:3]:
        np.testing.assert_array_equal(part["jr"][cap_items], 0.0)
        np.testing.assert_allclose(part["jr"][0], part["field"][0])
    assert np.isfinite(shell_current_pairing(parts, sheets, radius)).all()


def test_upper_sheet_energy_increment():
    """Recover the change in magnetic energy of each superposition."""
    rng = np.random.default_rng(842)
    ell = np.array([1, 2, 2, 3, 4])
    norms = 4 * np.pi / (2 * ell + 1)
    outer, moments = rng.normal(size=(2, 7, len(ell)))
    saved = np.stack((outer, moments))
    work, delta = gap_upper_sheet_work(ell, norms, outer, moments, RM)
    np.testing.assert_array_equal(np.stack((outer, moments)), saved)
    np.testing.assert_allclose(work, work.T, atol=0.05, rtol=1e-13)
    for x in rng.normal(size=(8, len(outer))):
        p = x @ outer
        current = x @ moments
        sheet = MU0 * RM * current / (4 * np.pi * ell * (ell + 1))
        np.testing.assert_allclose(x @ delta, sheet, atol=1e-14)
        # Twice the mutual energy plus the sheet's self energy.
        expected = RM**2 * ((2 * p + sheet) @ current)
        np.testing.assert_allclose(x @ work @ x, expected, rtol=1e-13)
