"""Independent axisymmetric check with meridional sheet current only.

Use a dipole, symmetric day profile, eastward wind, zero Hall,
zero pressure. With those inputs the field from each meridional
current is azimuthal and divergence-free, so every global scalar
potential must decouple. Both branches have identical forcing and
the closed apex has zero current. Each ray can be solved directly.
"""

import numpy as np
from kompe.constants import MU0
from scipy.constants import c
from scipy.special import roots_legendre

from experiments.gap_native.global_fields import RE, RI, background
from experiments.gap_native.global_induction import assemble, diagnose, solve
from experiments.gap_native.lower_density import mass_density, open_density

RM = 2.98 * RE


def scalar_response(s, rows, cells, opened, *, linear=False):
    """Solve the loaded meridional line in SI with scalar transfers.

    Use the same physical surface and Gauss rays. The default
    integrates each homogeneous cell exactly. Set linear=True for
    the two-terminal response of linear current trial functions.
    """
    z, w = roots_legendre(rows)
    q = (z + 1) / 2
    if opened:
        L = RM / np.cos(np.pi * q / 2) ** 2
        dL = np.pi * L * np.tan(np.pi * q / 2)
        stop = np.pi * q / 2
    else:
        a2 = 1 - RI / RM
        L = RI / (1 - a2 * q**2)
        dL = 2 * a2 * q * L**2 / RI
        stop = np.zeros_like(L)
    start = np.arccos(np.sqrt(RI / L))
    fraction = np.linspace(0, 1, cells + 1) ** 2
    angle = start[:, None] + (stop - start)[:, None] * fraction
    mid = (angle[:, 1:] + angle[:, :-1]) / 2
    du = np.cos(mid) * (angle[:, :-1] - angle[:, 1:])
    r = L[:, None] * np.cos(mid) ** 2 / RE
    density = open_density(r) if opened else mass_density(L[:, None] / RE, r, short=True)
    D2 = 1 + 3 * np.sin(mid) ** 2
    B2 = (3e-5 / r**3) ** 2 * D2
    inductance = MU0 * dL[:, None] * du
    capacitance = (density / B2 + 1 / (MU0 * c**2)) * (L**2 / dL)[:, None] * D2 * du

    # The positive direction is away from the sheet. The amplitude
    # is arbitrary until we impose the driven sheet equation.
    if opened:
        V = MU0 * 1e6 * dL / (L * np.sqrt(1 + 3 * np.sin(stop) ** 2))
        current = np.ones_like(L)
    else:
        V, current = np.ones_like(L), np.zeros_like(L)
    for j in range(cells - 1, -1, -1):
        ell, cap = inductance[:, j], capacitance[:, j]
        if linear:
            z2 = s**2 * ell * cap
            a = (1 + z2 / 3) / (1 - z2 / 6)
            b = s * ell * (1 + z2 / 12) / (1 - z2 / 6)
            d = s * cap / (1 - z2 / 6)
        else:
            t = np.sqrt(ell * cap)
            a = np.cosh(s * t)
            b = np.sinh(s * t) * ell / t
            d = np.sinh(s * t) * cap / t
        V, current = a * V + b * current, d * V + a * current

    # Conductance 5 S and eastward speed 100 cos²(lambda_I) m/s.
    u = np.sin(start)
    B0 = 3e-5 * (RE / RI) ** 3
    Z = (dL / L) * 2 * u / (5 * (1 + 3 * u**2))
    forcing = 100 * RI * B0 * (dL / L) * np.cos(start) ** 3
    amplitude = forcing / (V + Z * current)
    base = amplitude * current
    # Area of a north ring, both meridional and longitude weights.
    area = np.pi * w * RI * dL / (2 * u * L**2)
    K = -base / (RI * np.cos(start))
    power = 2 * np.pi * (w @ (Z * abs(base) ** 2))
    return dict(north=K, area=area, joule=power, top=amplitude)


def compare(state, values, s, rows, cells, columns, *, linear=False):
    """Compare closed and cap responses on identical sheet nodes."""
    ref = [scalar_response(s, rows, cells, i, linear=linear) for i in (False, True)]
    errors = []
    for index, row in enumerate(ref):
        error = 0.0
        for side, sheet in zip((1, -1), values["sheet"][2 * index : 2 * index + 2], strict=True):
            south, east = sheet.reshape(rows, columns, 2).transpose(2, 0, 1)
            delta = south - side * row["north"][:, None]
            error += row["area"] @ (abs(delta) ** 2 + abs(east) ** 2).mean(axis=1)
        errors.append(float(np.sqrt(error / (2 * (row["area"] @ abs(row["north"]) ** 2)))))
    heat = values["joule"] / sum(r["joule"] for r in ref) - 1
    V = state["apex"][:, 0].reshape(rows, columns)
    exact = np.broadcast_to(ref[0]["top"][:, None], V.shape)
    voltage = np.linalg.norm(V - exact) / np.linalg.norm(exact)
    return np.array([*errors, abs(heat), voltage])


def study():
    """Print trial and mesh errors at three Laplace frequencies."""
    rows, columns = 8, 6
    chart = background("dipole", columns=columns)
    print("Cells, order, reference, closed, cap, heat, apex voltage")
    for cells, order in [
        (24, 2),
        (24, 4),
        (24, 8),
        (24, 12),
        (24, 24),
        (8, 8),
        (16, 16),
        (32, 32),
        (64, 64),
    ]:
        model = assemble(
            chart, rows=rows, cells=cells, order=order, degree=2, radial=2, wind_order=0, hall=0
        )
        errors = []
        for period in (10, 60, 600):
            s = (1 + 2j * np.pi) / period
            state = solve(model, s)
            values = diagnose(model, state, s)
            errors.append(
                [
                    compare(state, values, s, rows, n, columns, linear=linear)
                    for n, linear in [(cells, True), (cells, False), (2048, False)]
                ]
            )
        for label, maxima in zip(("linear", "exact", "fine"), np.max(errors, axis=0), strict=True):
            print(cells, order, label, maxima)


if __name__ == "__main__":
    study()
