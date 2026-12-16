"""Inductive gap, step 3: ionospheric coupling D_ion and wind forcing.

Centered dipole. The standalone reference in experiments/gap is an
independent implementation of the same forms (its own geometry,
quadrature and closure sheets). The steady mapping, the mirror symmetry
and the frame independence are exact properties of the continuum.
"""

import functools

import numpy as np
import pytest
from kompe import SHBasis, SphericalGrid

from pynamit.geomagnetism import MainField
from pynamit.geomagnetism.field_lines import TracedMainField, separatrix_magnetic_latitude
from pynamit.simulation.electrodynamics.gap_currents import (
    current_free_basis,
    gap_current_items,
    gap_footprint_grids,
    net_radial_current,
)
from pynamit.simulation.electrodynamics.gap_ionosphere import (
    gap_ionosphere_currents,
    gap_ionospheric_action,
    gap_ionospheric_forcing,
    gap_ionospheric_load,
    gap_sheet_tensors,
)
from pynamit.simulation.electrodynamics.ionospheric_closure import (
    conductance_to_resistance,
    perpendicular_resistance_tensor,
    wind_to_vector_E_tensor,
)

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])

# The reference's geometry: R_I, R_M and the equatorial surface field.
RI, RM, BE, RE = 6500e3, 9567.15e3, 3.0e-5, 6371.2e3
# Equivalent currents the reference's R_I quadrature integrates exactly
# (to 1e-13; 1e-9 at degree 40).
REFERENCE_DEGREE = 30


def _field(kind="dipole"):
    return MainField(kind=kind, epoch=2020, B0=BE)


def _jacobi_difference(native, expected, scale=None):
    """Largest difference relative to sqrt(scale_ii scale_jj)."""
    d = np.sqrt(np.abs(np.diag(expected if scale is None else scale)))
    return np.max(np.abs(native - expected) / np.outer(d, d))


def _circuits(field, items, currents):
    """Current-free field-aligned circuits and equivalent currents."""
    grids = gap_footprint_grids(field, RI, RM, 2000)
    free = current_free_basis(net_radial_current(items, field, grids, RI, RM))
    extra = currents["current"].shape[1] - len(items)
    return np.block(
        [[free, np.zeros((len(items), extra))], [np.zeros((extra, free.shape[1])), np.eye(extra)]]
    )


def _resistance(currents, etaP, etaH):
    """Tangential resistance tensor (2, 2, nodes) at the quadrature."""
    field = currents["field"]
    unit = field / np.linalg.norm(field, axis=0)
    return np.asarray(perpendicular_resistance_tensor(etaP, etaH, unit))[1:, 1:]


def _magnetic(currents):
    """Magnetic latitude and longitude (radians); dipole-frame nodes."""
    grid = currents["grid"]
    return np.deg2rad(90.0 - grid.theta), np.deg2rad(grid.phi)


@functools.cache
def _order_one():
    """Native and reference operators for one azimuthal order."""
    from experiments.gap import dipole_reference_hp as HP
    from experiments.gap import trajectory as TR

    field = _field()
    items = gap_current_items(max_order=1, closed_count=6, cap_degree=6)
    basis = SHBasis(REFERENCE_DEGREE, 1)
    currents = gap_ionosphere_currents(
        field, items, RI, RM, basis, equivalent_degree=REFERENCE_DEGREE
    )
    reference_basis = HP.HPBasis(1, 6, np.array([0.0, 1.0]), 6, l_eq=REFERENCE_DEGREE)
    reference = TR.ionosphere(reference_basis)
    reference["wind"] = TR.wind_drive(reference, 1, 2, 3)
    columns, T = _reference_map(items, basis, currents, reference_basis)
    return items, currents, reference_basis, reference, columns, T


def _reference_map(items, basis, currents, reference_basis, order=1):
    """Native circuits of one order and their reference amplitudes.

    A native cosine (sine) circuit is the real part of the reference's
    exp(i m phi) circuit with complex amplitude f (-i f). For
    field-aligned items f is the factor of
    ``test_gap_inductance._to_reference``; for the harmonics it relates
    the two normalizations (reference: orthonormal Legendre functions,
    exp(i m phi) / sqrt(2 pi)).
    """
    from experiments.gap.upper_load_dipole import legendre_norm

    sheet = RM**2 / (BE * RE**3)
    factor = {"closed": -1.0, "north": -1.0, "south": -1.0}
    factor.update({"sheet_north": sheet, "sheet_south": -sheet})
    phase = {"cos": 1.0, "sin": -1j}
    columns, rows, values = [], [], []
    for parity in ("cos", "sin"):
        native = [i for i, item in enumerate(items) if item[2] == order and item[3] == parity]
        for row, i in enumerate(native):
            columns.append(i)
            rows.append(row)
            values.append(factor[items[i][0]] * phase[parity])
    x = np.array([0.31, -0.57, 0.74])
    probes = SphericalGrid(
        theta=np.rad2deg(np.arccos(np.tile(x, 2))), phi=np.repeat([0.0, 90.0 / order], x.size)
    )
    Y = np.asarray(basis.scalar_evaluation_operator(probes, persist=False).to_array())
    P, _ = legendre_norm(int(np.max(basis.n)), order, x)
    position = {
        degree: k for k, (kind, degree) in enumerate(reference_basis.items) if kind == "eq"
    }
    for j, k in enumerate(currents["equivalent_index"]):
        if basis.m[k] != order:
            continue
        cosine, sine = Y[: x.size, k], Y[x.size :, k]
        parity = "cos" if np.max(np.abs(cosine)) > np.max(np.abs(sine)) else "sin"
        values_k = cosine if parity == "cos" else sine
        f = np.linalg.lstsq(P[basis.n[k] - order][:, None], values_k, rcond=None)[0][0]
        columns.append(len(items) + j)
        rows.append(position[basis.n[k]])
        values.append(f * np.sqrt(2.0 * np.pi) * phase[parity])
    T = np.zeros((len(reference_basis.items), len(columns)), dtype=complex)
    T[rows, np.arange(len(columns))] = values
    return np.array(columns), T


def test_load_matches_the_standalone_reference():
    """Pedersen and Hall forms of all circuits against the reference.

    The reference field points outward in the north; reversing B
    reverses the Hall term. A real form is half the complex one.
    """
    _, currents, _, reference, columns, T = _order_one()
    block = np.ix_(columns, columns)
    pedersen = gap_ionospheric_load(currents, 1.0, 0.0)[block]
    hall = gap_ionospheric_load(currents, 0.0, 1.0)[block]
    expected_pedersen = 0.5 * np.real(T.conj().T @ reference["DP"] @ T)
    expected_hall = 0.5 * np.real(T.conj().T @ -reference["DH"] @ T)
    assert _jacobi_difference(pedersen, expected_pedersen) < 1e-9
    assert _jacobi_difference(hall, expected_hall, expected_pedersen) < 1e-9


def test_wind_forcing_matches_the_standalone_reference():
    """Forcing and steady response: a potential and a rotational field.

    The reference's fields: E = -grad_S P_2^1 and rhat x grad_S P_3^1
    (orthonormal, exp(i phi) / sqrt(2 pi), 1 V). A rotational field does
    no work on the curl-free closure sheets. Steady state with 5 S
    Pedersen and 10 S Hall conductance.
    """
    from experiments.gap.upper_load_dipole import legendre_norm

    items, currents, reference_basis, reference, columns, T = _order_one()
    latitude, longitude = _magnetic(currents)
    # x = cos(colatitude); sine = sin(colatitude).
    x, sine = np.sin(latitude), np.cos(latitude)
    P, dP = legendre_norm(3, 1, x)
    etaP, etaH = conductance_to_resistance(5.0, 10.0)
    load = gap_ionospheric_load(currents, etaP, etaH)[np.ix_(columns, columns)]
    reference_load = etaP * reference["DP"] - etaH * reference["DH"]
    count = int(np.sum(reference_basis.fac))
    for label, degree in (("potential", 2), ("rotational", 3)):
        f = P[degree - 1] / np.sqrt(2.0 * np.pi)
        df = dP[degree - 1] / np.sqrt(2.0 * np.pi)
        # grad_S of f cos(phi), (theta, phi) components.
        g = np.stack((-sine * df * np.cos(longitude), -f * np.sin(longitude) / sine)) / RI
        E = -g if label == "potential" else np.stack((-g[1], g[0]))
        forcing = gap_ionospheric_forcing(currents, E)[columns]
        expected = 0.5 * np.real(T.conj().T @ reference["wind"][label])
        scale = np.max(np.abs(expected))
        assert np.max(np.abs(forcing - expected)) < 1e-9 * scale
        if label == "rotational":
            field_aligned = [i for i, c in enumerate(columns) if c < len(items)]
            assert np.max(np.abs(forcing[field_aligned])) < 1e-11 * scale
        steady = T @ np.linalg.solve(load, forcing)
        expected_steady = np.linalg.solve(reference_load, reference["wind"][label])
        error = np.max(np.abs(steady[:count] - expected_steady[:count]))
        assert error < 1e-9 * np.max(np.abs(expected_steady[:count]))


@pytest.mark.parametrize("degree", [80, 112])
def test_equivalent_current_work(degree):
    """Compare equivalent-sheet work with a global Gauss rule.

    Against a global Gauss-Legendre rule: their integrands are smooth.
    """
    field = _field()
    items = gap_current_items(max_order=1, closed_count=2, cap_degree=2)
    basis = SHBasis(degree, 1)
    currents = gap_ionosphere_currents(field, items, RI, RM, basis, equivalent_degree=degree)
    etaP, etaH = 0.1, 0.05
    native = gap_ionospheric_load(currents, etaP, etaH)[len(items) :, len(items) :]
    indices = currents["equivalent_index"]
    del currents

    # Keep the independent 400 by 8 global quadrature. Evaluate
    # the vector harmonics on a few latitude rings at a time.
    x, w = np.polynomial.legendre.leggauss(400)
    longitude = np.arange(8) * 45.0
    expected = np.zeros_like(native)
    for latitude, weight in zip(np.split(x, 10), np.split(w, 10), strict=True):
        X, L = np.meshgrid(latitude, longitude, indexing="ij")
        grid = SphericalGrid(theta=np.rad2deg(np.arccos(X.ravel())), phi=L.ravel())
        area = np.repeat(RI**2 * weight * 2.0 * np.pi / longitude.size, longitude.size)
        B = np.asarray(field.evaluate(grid, RI))
        R = np.asarray(perpendicular_resistance_tensor(etaP, etaH, B / np.linalg.norm(B, axis=0)))
        harmonics = np.asarray(basis.rhat_cross_gradient_operator(grid, persist=False).to_array())
        K = -harmonics[:, :, indices].transpose(0, 2, 1)
        expected += np.einsum("aip,abp,bjp,p->ij", K, R[1:, 1:], K, area)
    assert _jacobi_difference(native, expected) < 1e-10


def test_tangential_resistance_and_perpendicular_work():
    """Check both signs of tilt and a field tangent to the sheet."""
    field = 1e-5 * np.array([[2, 0, -2], [3, 4, 3], [-4, 3, -4]])
    unit = field / np.linalg.norm(field, axis=0)
    etaP = np.array([0.2, 0.25, 0.3])
    etaH = np.array([0.4, 0.5, 0.6])
    resistance, pedersen = gap_sheet_tensors(field, etaP, etaH)
    full = perpendicular_resistance_tensor(etaP, etaH, unit)
    np.testing.assert_allclose(resistance, full[1:, 1:])

    # The Pedersen work is etaP |K x b|². At the middle point
    # a sheet current parallel to the main field does no work.
    current = np.array([[0, 0, 0], [3, 4, -8], [-2, 3, -6]])
    perpendicular = np.cross(current, unit, axis=0)
    expected = etaP * np.sum(perpendicular**2, axis=0)
    work = np.einsum("ip,ijp,jp->p", current[1:], resistance, current[1:])
    heat = etaP * np.einsum("ip,ijp,jp->p", current[1:], pedersen, current[1:])
    assert expected[1] < 1e-28
    np.testing.assert_allclose(heat, expected, atol=2e-15)
    np.testing.assert_allclose(work, expected, atol=2e-15)


def test_pedersen_work_is_positive_and_hall_work_vanishes():
    """Pedersen work is positive on all circuits; Hall work vanishes.

    Nonuniform, hemispherically asymmetric conductances.
    """
    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=3)
    currents = gap_ionosphere_currents(field, items, RI, RM, SHBasis(12, 4), equivalent_degree=12)
    latitude, longitude = _magnetic(currents)
    SigmaP = 6.0 + 3.0 * np.sin(latitude) + 2.0 * np.cos(latitude) * np.cos(longitude - 0.3)
    SigmaH = 9.0 + 2.0 * np.sin(latitude) - 3.0 * np.cos(latitude) ** 2 * np.sin(2 * longitude)
    etaP, etaH = conductance_to_resistance(SigmaP, SigmaH)
    pedersen = gap_ionospheric_load(currents, etaP, 0.0)
    hall = gap_ionospheric_load(currents, 0.0, etaH)
    assert np.max(np.abs(hall + hall.T)) < 1e-13 * np.max(np.abs(hall))
    assert np.max(np.abs(pedersen - pedersen.T)) < 1e-13 * np.max(np.abs(pedersen))
    Q = _circuits(field, items, currents)
    work = Q.T @ pedersen @ Q
    d = np.sqrt(np.diag(work))
    eigenvalues = np.linalg.eigvalsh(work / np.outer(d, d))
    assert eigenvalues[0] > 0
    assert eigenvalues[-1] / eigenvalues[0] < 1e5


def test_steady_state_maps_a_field_line_constant_potential():
    """Steady mapping: D y = s against a field-line-constant potential.

    Phi is equal at conjugate footprints of closed lines and constant on
    both caps: without the upper load (R_A = 0, g_M = 0) the gradient
    part of E on R_M vanishes, so a steady R_M carries one potential.
    Such a field does no work on any current-free circuit.
    With E_wind = -grad Phi - R K(y*) for circuit currents y*, the
    steady state is y*, and the ionospheric field R K + E_wind is
    -grad Phi everywhere: every ribbon of conjugate arcs balances.
    Nonuniform, hemispherically asymmetric conductances; V0 = 1 kV.
    """
    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=3)
    currents = gap_ionosphere_currents(field, items, RI, RM, SHBasis(12, 4), equivalent_degree=12)
    latitude, longitude = _magnetic(currents)
    SigmaP = 6.0 + 3.0 * np.sin(latitude) + 2.0 * np.cos(latitude) * np.cos(longitude - 0.3)
    SigmaH = 9.0 + 2.0 * np.sin(latitude) - 3.0 * np.cos(latitude) ** 2 * np.sin(2 * longitude)
    etaP, etaH = conductance_to_resistance(SigmaP, SigmaH)
    load = gap_ionospheric_load(currents, etaP, etaH)
    R = _resistance(currents, etaP, etaH)
    # Phi = V0 (c + (1 - u) g(u, phi)), u = tan^2(lat)/tan^2(separatrix)
    # on closed lines (conjugate footprints share u), V0 c on the caps,
    # for any constant c: only grad Phi enters.
    V0 = 1.0e3
    separatrix = np.deg2rad(separatrix_magnetic_latitude(field, RI, RM))
    closed = np.abs(latitude) < separatrix
    u = np.tan(latitude) ** 2 / np.tan(separatrix) ** 2
    g = 0.7 + 0.5 * u + 0.6 * np.cos(longitude) + 0.3 * u * np.sin(2 * longitude)
    dPhi_du = V0 * (-g + (1.0 - u) * (0.5 + 0.3 * np.sin(2 * longitude)))
    dPhi_dlon = V0 * (1.0 - u) * (-0.6 * np.sin(longitude) + 0.6 * u * np.cos(2 * longitude))
    du_dlat = 2.0 * np.tan(latitude) / (np.cos(latitude) * np.tan(separatrix)) ** 2
    gradient = (
        np.where(closed, np.stack((-dPhi_du * du_dlat, dPhi_dlon / np.cos(latitude))), 0.0) / RI
    )
    Q = _circuits(field, items, currents)
    K = np.einsum("aip,ik->akp", currents["current"], Q)
    area = currents["area"]
    norms = np.sqrt(np.einsum("akp,akp,p->k", K, K, area))
    norm_E = np.sqrt(np.sum(area * gradient**2))
    work = Q.T @ gap_ionospheric_forcing(currents, -gradient)
    assert np.max(np.abs(work) / norms) < 1e-10 * norm_E
    # Circuit currents whose ohmic field is as large as grad Phi.
    amplitude = np.random.default_rng(3).normal(size=Q.shape[1])
    ohmic = np.einsum("abp,bp->ap", R, np.einsum("akp,k->ap", K, amplitude))
    ratio = np.max(np.abs(gradient)) / np.max(np.abs(ohmic))
    amplitude, ohmic = ratio * amplitude, ratio * ohmic
    E_wind = -gradient - ohmic
    reduced = Q.T @ load @ Q
    d = np.sqrt(np.diag(reduced))
    forcing = Q.T @ gap_ionospheric_forcing(currents, E_wind)
    steady = np.linalg.solve(reduced / np.outer(d, d), forcing / d) / d
    assert np.max(np.abs((steady - amplitude) * d)) < 1e-8 * np.max(np.abs(amplitude * d))
    E = np.einsum("abp,bp->ap", R, np.einsum("akp,k->ap", K, steady)) + E_wind
    defect = np.linalg.norm(E + gradient, axis=0) * RI
    assert np.max(defect) < 1e-8 * V0
    assert np.sqrt(np.sum(area * defect**2) / np.sum(area)) < 1e-9 * V0


def test_symmetric_winds_drive_no_interhemispheric_current():
    """Mirror-symmetric winds and conductances: no closed-line current.

    Under the equatorial mirror, B_r is odd, so -u x B and the steady
    currents keep the symmetry of the wind. Closed lines then carry no
    current; the caps carry mirror currents (y_north = -y_south, equal
    sheets). An antisymmetric wind drives closed lines.
    """
    field = _field()
    items = gap_current_items(max_order=2, closed_count=4, cap_degree=3)
    currents = gap_ionosphere_currents(field, items, RI, RM, SHBasis(12, 4), equivalent_degree=12)
    latitude, longitude = _magnetic(currents)
    x, cosine = np.sin(latitude), np.cos(latitude)
    SigmaP = 6.0 + 2.0 * x**2 + 2.0 * cosine * np.cos(longitude - 0.3)
    SigmaH = 9.0 - 3.0 * cosine**2 * np.sin(2 * longitude)
    etaP, etaH = conductance_to_resistance(SigmaP, SigmaH)
    Q = _circuits(field, items, currents)
    reduced = Q.T @ gap_ionospheric_load(currents, etaP, etaH) @ Q
    d = np.sqrt(np.diag(reduced))
    wind_to_E = np.asarray(wind_to_vector_E_tensor(currents["field"]))
    U = 100.0
    winds = {
        1.0: (x * (1.0 + 0.5 * np.cos(longitude)), cosine + 0.4 * x**2 * np.sin(2 * longitude)),
        -1.0: (cosine * (1.0 + 0.5 * np.cos(longitude)), x * (1.0 + 0.3 * np.sin(longitude))),
    }
    index = {item: i for i, item in enumerate(items)}
    pairs = {
        kind: [(index[item], index[(partner, *item[1:])]) for item in items if item[0] == kind]
        for kind, partner in (("north", "south"), ("sheet_north", "sheet_south"))
    }
    closed = [i for i, item in enumerate(items) if item[0] == "closed"]
    for symmetry, (u_theta, u_phi) in winds.items():
        E = np.einsum("abp,bp->ap", wind_to_E, U * np.stack((u_theta, u_phi)))
        forcing = Q.T @ gap_ionospheric_forcing(currents, E)
        y = Q @ (np.linalg.solve(reduced / np.outer(d, d), forcing / d) / d)
        north, south = (y[list(side)] for side in zip(*pairs["north"], strict=True))
        sheet_north, sheet_south = (
            y[list(side)] for side in zip(*pairs["sheet_north"], strict=True)
        )
        cap = np.max(np.abs(north))
        sheet = np.max(np.abs(sheet_north))
        # Symmetric jr: cap alpha is odd (Br is), sheets (outward) even.
        # Cap functions ~1/tau are evaluated at rounded footprints; at
        # the innermost nodes tau^2 ~ 1e-7: symmetry to about 1e-9.
        assert np.max(np.abs(north + symmetry * south)) < 1e-6 * cap
        assert np.max(np.abs(sheet_north - symmetry * sheet_south)) < 1e-6 * sheet
        if symmetry > 0:
            assert np.max(np.abs(y[closed])) < 1e-6 * cap
        else:
            assert np.max(np.abs(y[closed])) > 0.1 * cap


def test_load_does_not_depend_on_the_dipole_frame():
    """Kaiju's GEO-frame dipole gives the MAG-frame field-aligned load.

    Closure sheets are rotated to the model frame, where the main field
    enters the resistance tensor; conductances vary with magnetic
    latitude.
    """
    items = gap_current_items(max_order=2, closed_count=3, cap_degree=2)
    loads = []
    for kind in ("dipole", "kaiju_dipole"):
        field = _field(kind)
        currents = gap_ionosphere_currents(
            field, items, RI, RM, SHBasis(4, 4), equivalent_degree=4
        )
        grid = currents["grid"]
        sine = np.sin(np.deg2rad(field.magnetic_latitude(RI, grid.theta, grid.phi)))
        SigmaP = 4.0 + 6.0 * sine**2 + 2.0 * sine
        etaP, etaH = conductance_to_resistance(SigmaP, 2.0 * SigmaP)
        loads.append(gap_ionospheric_load(currents, etaP, etaH)[: len(items), : len(items)])
    assert _jacobi_difference(loads[1], loads[0]) < 1e-9


def test_ionospheric_load_by_subtraction_on_a_traced_dipole():
    """Closure sheets by subtraction (the IGRF route) give the same D.

    On a traced centered dipole the subtraction against the dipole's
    own shells must reproduce the exact closure sheets, hence the
    Pedersen-Hall load and the forcing.
    """
    field = TracedMainField(_field(), RI)
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=2)
    basis = SHBasis(6, 1)
    kwargs = {"equivalent_degree": 6, "cap_count": 24, "closed_count": 24, "longitude_count": 8}
    exact = gap_ionosphere_currents(field, items, RI, RM, basis, **kwargs)
    kwargs["reference_field"] = _field()
    value = gap_ionosphere_currents(field, items, RI, RM, basis, **kwargs)
    expected = gap_ionospheric_load(exact, 1.0, 0.5)
    assert _jacobi_difference(gap_ionospheric_load(value, 1.0, 0.5), expected) < 1e-7


def test_ionospheric_action_on_mixed_currents():
    """Recover Hall and Pedersen work across multiple node blocks."""
    field = _field()
    items = gap_current_items(max_order=1, closed_count=3, cap_degree=3)
    basis = SHBasis(10, 10)
    options = dict(cap_count=16, closed_count=12, longitude_count=24)
    closure = gap_ionosphere_currents(field, items, RI, RM, basis, equivalent_degree=0, **options)
    full = gap_ionosphere_currents(field, items, RI, RM, basis, equivalent_degree=10, **options)
    etaP, etaH = conductance_to_resistance(5.0, 8.0)
    D = gap_ionospheric_load(full, etaP, etaH)
    Q = _circuits(field, items, full)
    states = np.cos(np.arange(2 * Q.shape[1]).reshape(-1, 2))
    y = Q @ (states / np.sqrt(np.diag(Q.T @ D @ Q))[:, None])
    E, work = gap_ionospheric_action(closure, basis, etaP, etaH, y[: len(items)], y[len(items) :])
    K = full["current"].transpose(0, 2, 1) @ y
    R = _resistance(full, etaP, etaH)
    np.testing.assert_allclose(E, np.einsum("abp,bpd->apd", R, K), rtol=1e-11, atol=1e-19)
    scale = np.sqrt(np.diag(D))[:, None]
    np.testing.assert_allclose(work / scale, (D @ y) / scale, atol=1e-11)
    # The antisymmetric Hall part contributes no power.
    power = np.sum(K * E * full["area"][None, :, None], axis=(0, 1))
    np.testing.assert_allclose(power, np.sum(y * work, axis=0), rtol=1e-13)
