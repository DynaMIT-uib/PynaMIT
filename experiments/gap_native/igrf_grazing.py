"""Measure the oblique grazing angle and magnetic work of a line.

On a sphere of unit radius put q b delta_Gamma on the grazing
curve. Retain its divergence-free projection, take the regular
and decaying magnetic potentials on the two sides and sum their
work. No radial integration, field-line current or volume
quadrature enters this independent test of the limiting sheet.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid

from experiments.gap_native import apex_shells as A
from experiments.gap_native import sheet_work
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics.gap_grazing import oblique_grazing_curve

DEGREES = [32, 64, 128, 256]


def grazing_electric_integral(curve, basis, radius, radial_change, potential_integral):
    """Evaluate the resolved upper trace along B, in V s/m.

    For a smooth ideal trace the rotational electric field must
    cancel the incoming gradient at grazing. The passive potential
    has zero slope along B there. Use changes in total B_r (T)
    from the initial state and time integrals of g (V s), both
    with shape (harmonic, time). This finite-band observation
    is unbounded in magnetic energy on an oblique curve.
    """
    grid = curve["grid"]
    bt, bp = curve["direction"]
    south = basis.scalar_evaluation_array(grid, gradient_component="theta", persist=False)
    east = basis.scalar_evaluation_array(grid, gradient_component="phi", persist=False)
    gradient = bt[:, None] * south + bp[:, None] * east
    rotated = bp[:, None] * south - bt[:, None] * east
    n = np.asarray(basis.n)
    stream = radius * radial_change / (n * (n + 1))[:, None]
    return rotated @ stream - gradient @ potential_integral / radius


def fold_bounds(radius):
    """Bound the nondipole terms with the Schmidt addition theorem.

    Divide B by the dipole equatorial strength and B_r by
    twice that strength. The directional angular derivative
    of a degree-n unit coefficient vector has norm at most
    sqrt(n(n+1)/2). Apply this to both potentials and B_r.
    """
    from ppigrf import ppigrf

    g, h = ppigrf.read_shc(ppigrf.shc_fn)
    g, h = g.loc["2020-01-01"], h.loc["2020-01-01"]
    n = np.arange(1, 14)
    norm = np.array([np.sqrt(sum(g[k, m] ** 2 + h[k, m] ** 2 for m in range(k + 1))) for k in n])
    relative = norm / norm[0] * (ppigrf.RE * 1e3 / radius) ** (n - 1)
    relative[0] = 0
    gradient = np.sqrt(n * (n + 1) / 2)
    radial = relative * (n + 1) / 2
    a, b, c = radial.sum(), gradient @ radial, gradient @ relative
    return dict(radial=a, radial_gradient=b, horizontal=c, margin=1 - a**2 - b**2 - c**2)


def line_work(basis, grid, density, degrees):
    """Sum work by degree for vector line weights including ds.

    density has axes (case, south/east, point). Divide work by
    mu0 R^3 for a sheet in A/m and dimensionless arclength.
    """
    n = basis.n
    moments = np.zeros((len(density), len(n)))
    for rows, sheets in sheet_work.sheet_blocks(basis, grid, batch=12):
        moments += density[:, :, rows].reshape(len(density), -1) @ sheets.reshape(-1, len(n))
    # (2n+1) times the squared norm of a Schmidt harmonic is 4 pi.
    work = moments**2 / (4 * np.pi * n * (n + 1))
    return np.column_stack([work[:, n <= limit].sum(axis=1) for limit in degrees])


def sampled_curve(fraction, count):
    """Find the curve at fixed dipole longitude, differentiate in 3D."""
    field, _ = fields(fixed_igrf=True)
    field.base._coefficients[:, 2:, :2] *= fraction
    phi = np.arange(count) * (2 * np.pi / count)
    x, _ = A.apex_surface(field, np.full(count, RM), np.rad2deg(phi))
    grid = A._grid(x)
    up = x / RM
    frequency = np.fft.fftfreq(count, d=1 / count)
    velocity = np.fft.ifft(1j * frequency[:, None] * np.fft.fft(up, axis=0), axis=0).real
    speed = np.linalg.norm(velocity, axis=1)
    tangent = velocity / speed[:, None]
    p = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    south = np.cross(east, up)
    along = np.stack([(tangent * axis).sum(axis=1) for axis in (south, east)])
    br, bt, bp = field.field_components(RM, grid.theta, grid.phi)
    direction = np.stack((bt, bp)) / np.hypot(bt, bp)
    sine = (direction * along).sum(axis=0)
    angle = np.rad2deg(np.arcsin(sine))
    assert np.max(abs(br) / np.hypot(bt, bp)) < 1e-12
    if fraction:
        repeated = SphericalGrid(theta=np.tile(grid.theta, 2), phi=np.tile(grid.phi, 2))
        curve = oblique_grazing_curve(field, dict(radius=RM, sheet_grid=repeated))
        np.testing.assert_allclose(curve["angle"], angle, atol=2e-7)
    return grid, phi, speed * (2 * np.pi / count), direction, along, sine


def compare(basis, fraction, count):
    """Compare exact degree sums and the local logarithmic slope."""
    grid, phi, ds, direction, along, sine = sampled_curve(fraction, count)
    tangent = sine * along
    q = np.array([np.ones_like(phi), np.cos(phi)])
    weights = np.stack((direction, direction - tangent, tangent))
    density = np.einsum("cap,ip,p->ciap", weights, q, ds).reshape(-1, 2, count)
    work = line_work(basis, grid, density, DEGREES).reshape(3, 2, -1)
    slope = ((q * sine) ** 2 @ ds) / (2 * np.pi)
    angle = np.rad2deg(np.arcsin(sine))
    if not fraction:
        # A rigid rotation preserves the pure m=1 work.
        odd = np.arange(1, DEGREES[-1], 2)
        central = np.cumprod(np.r_[1.0, 1 - 0.5 / np.arange(1, len(odd))])
        exact = np.cumsum((np.pi / 2) * (central / (odd + 1)) ** 2)
        np.testing.assert_allclose(
            work[0, 1], exact[np.array(DEGREES) // 2 - 1], atol=1e-13, rtol=0
        )
        assert np.max(abs(angle)) < 1e-8
    return dict(
        fraction=fraction,
        points=count,
        peak_deg=max(abs(angle)),
        rms_deg=np.sqrt(np.mean(angle**2)),
        sign_changes=int(np.sum(np.roll(sine, 1) * sine < 0)) if fraction else None,
        total=work[0].tolist(),
        normal=work[1].tolist(),
        tangent=work[2].tolist(),
        predicted_slope=slope.tolist(),
        measured_slope=((work[2, :, -1] - work[2, :, -2]) / np.log(2)).tolist(),
    )


def wind_radial(path, y, degree, n, outer, inner):
    """Recover the upper radial field and its two current sources."""
    with np.load(path) as model:
        Q = model["Q"]
    fac = Q @ y[: Q.shape[1]]
    keep = n <= degree
    sheet = np.zeros_like(n, dtype=complex)
    sheet[keep] = y[Q.shape[1] :]
    scalar = fac.real @ outer + 1j * (fac.imag @ outer)
    radial = (n * (n + 1) / RM) * scalar + inner * sheet
    radial[~keep] = 0
    return radial, fac, sheet


def wind_trace(main, study):
    """Compare the wind's resolved upper EMF with magnetic work.

    Reconstruct radial field on R_M from the outer scalar. Use
    the production trace operator and compare its response to
    three smooth line tests with F times their incident fields.
    Work per R_M^2 has the opposite sign to the electric integral
    since the equivalent sheet is -rhat cross grad Y.
    """
    from kompe.constants import MU0

    from experiments.gap_native.igrf_heating import PERIOD

    basis = SHBasis(80, 80)
    grid, phi, ds, direction, _, _ = sampled_curve(1, 256)
    curve = dict(grid=grid, direction=direction)
    tests = np.stack((np.ones_like(phi), np.cos(phi), np.sin(phi))) * ds
    line = np.zeros((3, len(basis.n)))
    for points, sheets in sheet_work.sheet_blocks(basis, grid, batch=32):
        line += tests[:, points] @ np.einsum("ap,apk->pk", direction[:, points], sheets)
    n = basis.n
    line_field = MU0 * line.T / (4 * np.pi)
    inner = MU0 * n * (n + 1) * (RI / RM) ** (n + 2) / (2 * n + 1)
    metric = 4 * np.pi * RM**3 / (MU0 * n * (n + 1))
    joint = study / "model-8-2.npz"
    with np.load(main / "poloidal-0.npz") as magnetic:
        outer = magnetic["P_outer"]
        F = magnetic["F"]
        pairing = {d: F @ ((n <= d)[:, None] * line_field) for d in (24, 48, 80)}
        del F
    result = {}
    for name, degree, path in (
        ("degree-24", 24, joint),
        ("degree-48", 48, joint),
        ("joint-2", 80, joint),
        ("upper-2", 80, joint),
        ("main-0", 80, main / "model-8-0.npz"),
        ("main-1", 80, main / "model-8-1.npz"),
        ("main-2", 80, main / "model-8-2.npz"),
    ):
        y = np.load(study / f"{name}-wind.npy")
        radial, fac, sheet = wind_radial(path, y, degree, n, outer, inner)
        integral = grazing_electric_integral(
            curve, basis, RM, radial[:, None], np.zeros((len(n), 1))
        )[:, 0]
        mutual = fac @ pairing[degree] + (sheet * inner * metric) @ line_field
        electric = tests @ integral
        error = np.linalg.norm(electric + mutual / RM**2) / np.linalg.norm(electric)
        assert error < 1e-8
        rms = np.sqrt(ds @ abs(integral) ** 2 / (2 * ds.sum())) * (2 * np.pi / PERIOD)
        result[name] = dict(work_error=error, rms_mV_m=1e3 * rms)
    return result


if __name__ == "__main__":
    basis = SHBasis(DEGREES[-1], DEGREES[-1])
    bounds = fold_bounds(RM)
    print(bounds)
    bounds["gap_nondipole_bound"] = fold_bounds(RI)["horizontal"]
    if bounds["margin"] <= 0 or bounds["gap_nondipole_bound"] >= 1:
        raise ValueError(f"Insufficient coefficient bounds {bounds}")
    results = []
    for fraction, points in ((0, 1024), (0.25, 1024), (1, 512), (1, 1024)):
        case = compare(basis, fraction, points)
        print(case)
        results.append(case)
    for case in results[1:]:
        np.testing.assert_allclose(case["predicted_slope"], case["measured_slope"], rtol=0.01)
    for key in ("total", "normal", "tangent"):
        np.testing.assert_allclose(results[-1][key], results[-2][key], atol=1e-12, rtol=0)
    result = dict(RM_m=RM, degrees=DEGREES, bounds=bounds, cases=results)
    if len(sys.argv) == 3:
        result["wind"] = wind_trace(Path(sys.argv[2]), Path(sys.argv[1]))
    (Path(sys.argv[1]) / "grazing.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
