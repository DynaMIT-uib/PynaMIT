"""Independent checks of the lower plasma and exchange surface."""

import numpy as np
import pytest
from experiments.gap_native.lower_coupling import (
    RE,
    exchange,
    load_matrix,
    paths,
    plasma,
    reduced_load,
    sheet_port,
    solve,
    wind_system,
)
from experiments.gap_native.lower_lines import (
    lower_fractions,
    spans,
    terminals,
    terminate,
    transfer,
    wave_line,
)
from experiments.gap_native.lower_tensor import reduce_leg
from scipy.linalg import expm

from pynamit.simulation.inductive_gap import gap_interface_forcing, gap_interface_state

pytestmark = pytest.mark.parametrize(("backend", "data_source"), [("numpy", "fallback")])


def stack():
    """Form two oblique rays with changing principal directions."""
    a = np.array([[[1.0, 0.3], [0.3, 1.1]], [[0.9, 0.1], [0.1, 1.2]], [[2.0, -0.4], [-0.4, 0.9]]])
    M = a / np.sqrt(np.linalg.det(a))[:, None, None]
    data = dict(
        M=np.array([M, M[::-1]]),
        length=np.full((2, 3), 2e6),
        B=np.full((2, 3), 2e-6),
        knots=np.array([[0.8, 0.5, 0.2, 0.0], [0.8, 0.5, 0.2, 0.0]]),
        apex=np.array([2.0, 3.0]) * RE,
    )
    return wave_line(data, np.array([[4.0, 9.0, 2.0], [4.0, 1.0, 3.0]]) * 1e-18)


def test_layer_composition():
    """Test exact first-order propagators with an interior cell cut."""
    line = stack()
    s = 0.1 + 0.3j
    a, b = spans(line, s, 1.7 * RE)
    T = transfer(line, s)
    np.testing.assert_allclose(a @ b, T, rtol=1e-12, atol=1e-12)
    # Propagate independent near and far voltages back to the same
    # physical terminals. This catches a swapped pair of self blocks.
    A, B, D = terminals(T)
    u = np.array([1.0, 2j])
    v = np.array([-0.3j, 0.1])
    current = A @ u + B @ v
    returning = B.swapaxes(1, 2) @ u + D @ v
    state = np.concatenate((np.broadcast_to(v, current.shape), -returning), axis=1)
    expected = np.concatenate((np.broadcast_to(u, current.shape), current), axis=1)
    np.testing.assert_allclose((T @ state[..., None])[..., 0], expected, atol=5e-13)
    for j in range(len(T)):
        whole = np.eye(4)
        for L, C in zip(line["L"][j], line["C"][j], strict=True):
            whole = whole @ expm(s * np.block([[np.zeros((2, 2)), L], [C, np.zeros((2, 2))]]))
        np.testing.assert_allclose(T[j], whole, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(lower_fractions(line, 2.0 * RE)[0], 1)
    a, b = spans(line, s, 2.0 * RE)
    np.testing.assert_array_equal(b[0], np.eye(4))
    mixed, _ = spans(line, s, 2.0 * RE, vacuum_below=[False, True])
    empty, _ = spans(line, s, 2.0 * RE, vacuum_below=True)
    np.testing.assert_allclose(mixed[0], a[0])
    np.testing.assert_allclose(mixed[1], empty[1])
    with pytest.raises(ValueError, match="cut"):
        spans(line, s, vacuum_below=True)


def test_current_and_voltage_modes():
    """Recover integrated polarization and a matched outgoing wave."""
    line = stack()
    s = 1e-6
    T = transfer(line, s)
    # Apply equal voltages. The first current derivative is sum C.
    A, B, D = terminals(T)
    np.testing.assert_allclose((A + B + B.swapaxes(-1, -2) + D) / s, line["C"].sum(1), rtol=2e-4)
    # Purely magnetic loading has identical end compliance.
    a, _ = spans(line, s, 4.0 * RE, vacuum_below=True)
    np.testing.assert_allclose(a[:, :2, 2:] / s, line["L"].sum(1), rtol=1e-12, atol=1e-12)
    for k in ("L", "C", "dt"):
        line[k] = np.repeat(line[k][:, :1], 3, axis=1)
    load = line["C"][:, 0] / line["dt"][:, 0, None, None]
    np.testing.assert_allclose(terminate(transfer(line, 0.01 + 0.3j), load), load, atol=2e-13)


def test_native_and_moving_interfaces():
    """Match the native load and both traces."""
    system = wind_system()
    port = sheet_port(system)
    native = system["interface"]
    K = native["K"]
    H, D, wind = system["H"], system["D"], system["forcing"][:, 0]
    s = (1 + 2j * np.pi) / 60
    scale = np.sqrt(np.diag(D))
    old = np.linalg.solve((D + s * H) / np.outer(scale, scale), wind / scale) / scale
    x = solve(system, port, K, s)
    # Near the thin-layer limit there are almost-null internal
    # circulations. Check the equation and the delivered currents.
    assert np.linalg.norm((D + s * H) @ x["y"] - wind) < 1e-9 * np.linalg.norm(wind)
    assert np.linalg.norm(port["J"] @ old - x["current"]) < 1e-9 * np.linalg.norm(x["current"])
    ray, legs = paths(system, cells=24)
    assert max(leg["gram_error"] for leg in legs) < 2e-5
    med = plasma(ray, legs)
    Y, _ = load_matrix(system, ray, legs, med, s)
    result = solve(system, port, Y, s)
    np.testing.assert_allclose(Y, Y.T, rtol=1e-9, atol=1e-8)
    assert np.linalg.eigvalsh(Y.real).min() > 0
    models = [reduce_leg(wave, 2) for wave in med[0]]
    reduced = reduced_load(system, ray, legs, med, models, s)
    other = solve(system, port, reduced, s)
    assert np.linalg.norm(other["sheet"] - result["sheet"]) < 1e-6 * np.linalg.norm(
        result["sheet"]
    )
    # Equivalent incident voltage in the existing public interface.
    drop = np.linalg.solve(K, result["current"])
    generator = result["voltage"] - drop
    bulk, edge = (native[key].T @ generator for key in ("values", "edge_values"))

    def forcing(w):
        return gap_interface_forcing(system, w(bulk), w(edge))

    rhs = wind + forcing(np.real) + 1j * forcing(np.imag)
    np.testing.assert_allclose((D + s * H) @ result["y"], rhs, rtol=1e-8, atol=1e-7)

    def state(w):
        return gap_interface_state(
            system, w(result["y"]), potential=w(bulk), edge_potential=w(edge)
        )["coefficients"]

    np.testing.assert_allclose(state(np.real) + 1j * state(np.imag), drop, rtol=1e-8, atol=1e-8)
    for cut in [1.1 * RE, 1.5 * RE, legs[0]["apex"][120], 2.98 * RE]:
        load, segments = load_matrix(system, ray, legs, med, s, cut)
        x = solve(system, port, load, s)
        for name in ["current", "voltage", "sheet"]:
            v = result[name]
            assert np.linalg.norm(x[name] - v) < 1e-9 * np.linalg.norm(v)
        samples = exchange(x, ray, legs, med, segments)
        assert len(samples[0]["ix"]) == np.count_nonzero(legs[0]["apex"] > cut)
        assert max(max(m["error"]) for m in samples) < 1e-9
        assert min(min(m["upper_work"], m["lower_work"]) for m in samples) > -1e-9 * x["wind"]
        assert sum(m["input_work"] for m in samples) == pytest.approx(x["flow"], rel=1e-10)
        assert x["error"] < 1e-10 and x["defect"] < 1e-9
    with pytest.raises(ValueError, match="fixed boundaries"):
        load_matrix(system, ray, legs, med, s, RE)
