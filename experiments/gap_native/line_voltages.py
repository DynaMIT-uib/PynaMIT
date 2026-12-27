"""Check IGRF field-line voltages independently of the evolution.

Use footprint latitudes and apex longitudes in degrees. Potentials
are in volts and have one arbitrary additive constant per sphere.
Closed lines run south to north. Upper-reaching legs run outwards.
See the native field notes for commands and the saved wind inputs.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.linalg import cho_factor, expm, null_space

from experiments.gap_native import (
    apex_shells,
    common_ribbons,
    local_fields,
    ribbon_flux,
    steady_longitude,
)
from experiments.gap_native.cap_extension import ITEMS
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.igrf_trajectory import wind_inputs
from experiments.gap_native.regional_response import CASES
from experiments.gap_native.rim_igrf import sheet_factor
from pynamit.geomagnetism.field_lines import (
    apex_radius,
    crossing_cosine,
    separatrix_magnetic_latitude,
)
from pynamit.simulation import inductive_gap as gap
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_reconstruction as F
from pynamit.simulation.electrodynamics.gap_potential import project_voltage, voltage_at_points
from pynamit.simulation.electrodynamics.gap_voltage import _traced_potential

LATITUDE = np.array([15.0, 21.0, 55.0, -50.0])
LONGITUDE = np.array([36.0, 120.0, 27.0, 45.0])

# Magnetic degree -> cap degree, closed count and upper voltage space.
CONTROL = {
    2: dict(cap_degree=3, closed_count=3, load_degree=8, load_order=3),
    5: dict(cap_degree=6, closed_count=6, load_degree=12, load_order=7),
}


def potential(data, x, phi, radius, degree):
    """Use both spatial phases of the recovered tangential fields."""
    W = -radius * (data["E"][-2:] + data["A"])
    edge = np.sqrt(1 - RI / RM) if radius == RI else 0.0
    c, _, _ = project_voltage(
        data["x"].ravel(), edge, data["J"], data["w"], np.dstack((W.real, W.imag)), degree
    )
    values = np.column_stack(
        [voltage_at_points(x, phi, edge, degree, c[..., j : j + 1]) for j in range(c.shape[-1])]
    )
    real, imag = np.split(values, 2, axis=1)
    return real + 1j * imag


def footprints(lower, latitude, longitude, edge, degree):
    """Sum the oriented ionospheric voltages and return cap labels."""
    cap = abs(latitude) > edge
    phi = np.deg2rad(longitude)
    rim = np.sqrt(1 - RI / RM)
    u = -abs(np.sin(np.deg2rad(latitude))) * rim / np.sin(np.deg2rad(edge))
    t = np.sign(latitude[cap]) * crossing_cosine(latitude[cap], edge)
    u[cap] = np.sign(t) * np.sqrt(rim**2 + (RI / RM) * t**2)
    start = potential(lower, np.r_[u, -u[~cap]], np.r_[phi, phi[~cap]], RI, degree)
    delta = -start[: len(u)]
    delta[~cap] += start[len(u) :]
    return delta, t, phi[cap]


def endpoints(lower, upper, latitude, longitude, edge, degree):
    """Subtract the start voltage on each leg from its end value."""
    delta, t, phi = footprints(lower, latitude, longitude, edge, degree)
    delta[abs(latitude) > edge] += potential(upper, t, phi, RM, degree)
    return delta


def line_integrals(
    field, base, latitude, longitude, items, current, profile, n, rule, source, sampling
):
    """Integrate dA/dt along field lines using common shells.

    Contract sources before evaluating the Green functions. Trace
    downwards from the apex, independently of the production probe
    which starts from the ionosphere. For a closed line integrate
    both legs on the same shells, reversing the northern leg.
    """
    edge = separatrix_magnetic_latitude(field, RI, RM)

    def integrate(latitude, longitude):
        """Use a common apex for a closed ring or RM on the caps."""
        heights = apex_radius(field, latitude, RI)
        cap = np.all(abs(latitude) > edge)
        top = RM if cap else heights[0]
        if not cap:
            np.testing.assert_allclose(heights, top)
        rows, belt, columns, nodes = sampling
        z, w = G._unit_gauss(nodes)
        radii = top - (top - RI) * z**2
        dr = 2 * (top - RI) * z * w
        P, _ = ribbon_flux.poloidal_rates(
            SHBasis(n, n).n, source["source"], source["lower"], source["upper"], rule, radii
        )
        apex, _ = apex_shells.apex_surface(field, heights, longitude)
        paths = apex_shells.descending_crossings(field, apex, radii)
        caps = G.gap_cap_footprints(base, items[:1], RI, RM, rows, columns)
        shells = apex_shells.quadratures(field, items[:1], RI, RM, radii, rows, belt, columns)
        phases = np.column_stack((current.real, current.imag))
        tor = np.zeros((len(heights), current.shape[1]), complex)
        pol = np.zeros_like(tor)
        for i, (r, legs, shell) in enumerate(zip(radii, paths, shells, strict=True)):
            ref = G.gap_shell_quadrature(base, items[:1], RI, RM, r, caps, belt)
            common_ribbons.traced_sources(field, items, shell, r, columns, phases, profile)
            parts, sheets = shell
            parts[0]["rule"] = {"longitude": ref[0][0]["rule"]["longitude"]}
            tau = (
                crossing_cosine(latitude, edge)
                if cap
                else z[i] * abs(np.sin(np.deg2rad(latitude)))
            )
            for side, grid in zip((-1, 1), legs, strict=True):
                mask = (side * latitude > 0) if cap else np.ones(len(heights), bool)
                if not np.any(mask):
                    continue
                step = dr[i] if cap else -side * dr[i]
                pts = SphericalGrid(theta=grid.theta[mask], phi=grid.phi[mask])
                region = (0 if cap else 1) if side < 0 else (3 if cap else 2)
                chi = _traced_potential(
                    parts,
                    sheets,
                    base,
                    ref,
                    r,
                    pts,
                    np.full(pts.size, region),
                    tau[mask],
                    longitude[mask],
                )
                a, b = np.split(chi, 2, axis=1)
                tor[mask] += MU0 * r * r * step * (a + 1j * b)
                B = np.asarray(field.evaluate(pts, r))
                A = local_fields.vector_rate(pts, n, P[i].T)
                pol[mask] += step * np.einsum("ij,ijt->jt", B[1:] / B[0], A)
        return tor, pol

    tor, pol = [], []
    count = len(latitude) // 4
    for group in (slice(0, count), slice(count, 2 * count), slice(2 * count, None)):
        a, b = integrate(latitude[group], longitude[group])
        tor.append(a)
        pol.append(b)
    return np.vstack(tor), np.vstack(pol)


def restrict(s, order, cap, closed):
    """Remove selected currents and their matching voltage tests."""
    keep = set(gap.gap_current_items(order, closed, cap))
    drop = [j for j, it in enumerate(s["items"]) if it not in keep]
    # Q enforces flux balance. Equilibrate BEFORE taking the
    # null space. Mixing unscaled sheet and volume currents can
    # destroy the weak directions of H in the restricted matrix.
    scale = np.sqrt(np.diag(s["H"]))
    Q = s["Q"] / scale
    H, D = (s[key] / np.outer(scale, scale) for key in ("H", "D"))
    f = s["forcing"][:, 0] / scale
    if drop:
        rows = Q[drop]
        T = null_space(rows / np.linalg.norm(rows, axis=1, keepdims=True))
        Q = Q @ T
        H, D = T.T @ H @ T, T.T @ D @ T
        f = T.T @ f
    # Check the production time integrator against a constant
    # wind step in independently scaled coordinates. The entries
    # of H span many decades in physical current units.
    step = gap.gap_linkage_evolution(
        H,
        np.zeros((len(f), 1)),
        D,
        [0.0, 0.5],
        np.zeros((1, 2)),
        np.column_stack((f, f)),
        [0.5],
        initial_amplitudes=np.zeros_like(f),
    )["amplitudes"][:, 0]
    y = np.linalg.solve(D, f)
    A = np.linalg.solve(H, D)
    z = expm(-0.5 * A) @ y
    states = np.column_stack((y, step))
    rates = np.column_stack((np.zeros_like(z), np.linalg.solve(H, f - D @ step)))
    norm = np.linalg.norm
    equation = norm(H @ rates + D @ states - f[:, None]) / norm(f)
    state_error = norm(y - z - step) / norm(step)
    rate_error = norm(A @ z - rates[:, 1]) / norm(rates[:, 1])
    return Q @ states, Q @ rates, (equation, state_error, rate_error)


def control(folder, degree, nodes):
    """Keep the fitted wind fixed as more currents are allowed."""
    if degree == 2:
        cases = [(1, 3, 3), (2, 3, 3)]
    elif degree == 5:
        cases = [(m, p, p) for m in range(1, 6) for p in (3, 6)] + [
            (5, 3, 6),
            (5, 6, 3),
            (5, 5, 5),
        ]
    else:
        raise ValueError("Use magnetic degree two or five.")
    inputs = wind_inputs(degree=degree)
    s = gap.assemble_gap(
        inputs,
        [0.0, 0.5, 2.0],
        upper_closure="common",
        alfven_speed=1e6,
        max_order=degree,
        **CONTROL[degree],
        stream_degree=12,
        stream_order=6,
        radial_nodes_per_piece=nodes,
        reconstruct=True,
    )
    lower, mag = s["currents"], s["magnetic"]
    # Save the forms once. Keep the matrix exponentials and the
    # independent line probes out of the magnetic assembly worker.
    np.savez(
        folder / f"forms-{degree}-{nodes}",
        H=s["H"],
        D=s["D"],
        Q=s["Q"],
        forcing=s["forcing"],
        cases=cases,
        current=lower["current"],
        resistance=s["resistance"],
        lift=s["lift"],
        offset=s["offset"][:, :1],
        wind=gap._wind_field(inputs, lower, [0.0]),
        source=mag["sources"],
        sheet=mag["P_upper_sheet"],
        inner=s["P_inner"].T,
        outer=s["P_outer"].T,
        theta=lower["grid"].theta,
        phi=lower["grid"].phi,
        w=lower["area"] / RI**2,
        J=lower["gradient_map"],
        u=lower["label_x"],
        stiffness=s["load"]["K"],
        flux=s["load"]["J"],
    )


def check_control(folder, degree, nodes):
    """Use one set of line integrals for all nested subspaces."""
    n = degree
    field, base = fields(fixed_igrf=True)
    edge = separatrix_magnetic_latitude(field, RI, RM)
    size = CONTROL[n]
    items = gap.gap_current_items(n, size["closed_count"], size["cap_degree"])
    b = SHBasis(n, n)
    with np.load(folder / f"forms-{degree}-{nodes}.npz") as data:
        s = dict(data)
    s["items"] = items
    solutions = [restrict(s, *case) for case in s["cases"]]
    states, rates, errors = zip(*solutions, strict=True)
    check = np.max(errors, axis=0)
    print("Equation, state and rate errors", check, flush=True)
    if np.any(~np.isfinite(check)) or check.max() > 1e-7:
        raise ArithmeticError("Check the time evolution before interpreting line voltages.")
    states, rates = np.hstack(states), np.hstack(rates)
    K = s.pop("current").transpose(0, 2, 1) @ (s["lift"] @ states + s["offset"])
    E_I = np.einsum("abp,bpt->apt", s["resistance"], K) + s["wind"]
    x = states[: len(items)]
    rate = rates[: len(items)]
    inner, outer = s["inner"] @ rates, s["outer"] @ rates
    top = gap.gap_upper_boundary(
        field, items, RI, RM, cap_count=64, longitude_count=32, flux_weighted_sheets=True
    )
    top["gradient_map"] = gap.gap_grazing_gradient(top, 32)
    attrs = dict(alfven_speed_m_s=1e6, load_basis="jacobi", **size)
    load = dict(K=s["stiffness"], J=s["flux"])
    run = SimpleNamespace(
        basis=b, system=dict(load=load, upper=top, attrs=attrs), load_factor=cho_factor(load["K"])
    )
    Br = (b.n * (b.n + 1) / RM)[:, None] * outer
    electric = []
    for a, d, r in zip(x.T, rate.T, Br.T, strict=True):
        _, E, _ = F.upper_fields(run, np.column_stack((a, d)), np.zeros(len(b.n)), r)
        electric.append(E)
    grid = SphericalGrid(theta=s["theta"], phi=s["phi"])
    lower = dict(E=E_I, A=local_fields.vector_rate(grid, n, inner), w=s["w"], J=s["J"], x=s["u"])
    upper = dict(
        E=np.stack(electric, axis=-1)[1:],
        A=local_fields.vector_rate(top["grid"], n, outer),
        w=top["area"] / RM**2,
        J=top["gradient_map"],
        x=(top["branch"] * top["tau"])[::32],
    )
    delta = {}
    for fit in (24, 38):
        v = endpoints(lower, upper, LATITUDE, LONGITUDE, edge, fit).real
        v[2:] -= v[2].copy()
        delta[fit] = v
    rule = G.gap_radial_rule(RI, RM, n, nodes_per_piece=nodes)
    current = rate[:, 1::2]
    source = dict(
        source=np.einsum("sih,it->sth", s["source"], current),
        lower=(MU0 * RI / (2 * b.n + 1)) * rates[len(items) :, 1::2].T,
        upper=current.T @ s["sheet"],
    )
    profile = sheet_factor(field, 32)
    tor, pol = line_integrals(
        field,
        base,
        LATITUDE,
        LONGITUDE,
        items,
        current,
        profile / profile[0],
        n,
        rule,
        source,
        (28, 48, 32, 12),
    )
    error = delta[24][:, 1::2] + (tor + pol).real
    error[2:] -= error[2].copy()
    return dict(
        order_cap_closed=s["cases"].tolist(),
        relative_errors=dict(equation=check[0], state=check[1], rate=check[2]),
        steady_V=delta[24][[0, 1, 3], ::2].T.tolist(),
        half_second_V=error[[0, 1, 3]].T.tolist(),
        fit_change_V=float(abs(delta[24] - delta[38]).max()),
    )


def sample(study, saved, folder, n, fine):
    """Run the independent line check on six wind solutions."""
    field, base = fields(fixed_igrf=True)
    edge = separatrix_magnetic_latitude(field, RI, RM)
    count = 40
    lat = np.repeat(LATITUDE, count)
    lon = (np.repeat(LONGITUDE, count) + np.tile(np.arange(count) * 360 / count, 4)) % 360
    with (
        np.load(saved / f"lower-{n}-40/fields.npz") as lower,
        np.load(saved / f"upper-{n}-40/fields.npz") as upper,
    ):
        v = endpoints(lower, upper, lat, lon, edge, 32)
        test = endpoints(lower, upper, lat, lon, edge, 48)
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    current, _ = ribbon_flux.current_rates(study, n)
    sampling = (72, 48, 80, 20) if fine else (56, 32, 64, 12)
    with np.load(study / f"ribbons/source-{n}.npz") as source:
        tor, pol = line_integrals(
            field,
            base,
            lat,
            lon,
            steady_longitude.profiles(True, ITEMS),
            current,
            sheet_factor(field, sampling[2]),
            n,
            rule,
            dict(source),
            sampling,
        )
    np.savez(
        folder / f"wind-{n}-{sampling[3]}",
        surface=v,
        check=test,
        tor=tor,
        pol=pol,
        sampling=sampling,
    )


def stationary(study, order, closed):
    """Compare against the actual steady upper load potential."""
    if order < 12:
        root = study / f"ribbons/refined/volume-all/m{order}"
    elif closed < 8:
        root = study / f"closed-{closed}"
    else:
        root = study
    field, _ = fields(fixed_igrf=True)
    edge = separatrix_magnetic_latitude(field, RI, RM)
    lat, lon = LATITUDE, LONGITUDE
    with TemporaryDirectory() as folder:
        local_fields.lower(root, Path(folder), 28, 40)
        with np.load(Path(folder) / "fields.npz") as data:
            lower = dict(data)
    delta, t, phi = footprints(lower, lat, lon, edge, 44)
    with np.load(root / "n28/sheets-40.npz") as data:
        x = data["amplitude"][:, 0]
    with np.load(study / "surface.npz") as data:
        degree, m, p = (int(data[k]) for k in ("degree", "order", "piece"))
        T = data["phi"]
        coefficients = T @ x.real + 1j * (T @ x.imag)
    spline = local_fields.voltage_space(degree, p, "uniform")
    top = dict(
        tau=abs(t),
        branch=np.sign(t),
        longitude=phi,
        # Only the scalar basis values enter this comparison.
        sheet_longitude=np.zeros(1),
        gradient_map=np.zeros((2, 2, len(t))),
        radius=RM,
    )
    values, _, _ = local_fields.load_functions(top, slice(None), m, degree, spline=spline)
    delta[2:, 0] += values.T @ coefficients
    return dict(
        order=order,
        closed=closed,
        steady_V=abs(np.r_[delta[:2, 0], delta[3, 0] - delta[2, 0]]).tolist(),
    )


def statistics(folder, n, nodes):
    """Resolve the voltage error in longitude, including both phases."""

    def rings(x):
        return x.reshape(4, -1, len(CASES))

    def rms(x):
        return np.sqrt(np.mean(abs(x) ** 2, axis=1))

    def loops(x):
        return abs(np.vstack((x[:2, 0], x[3, 0] - x[2, 0])))

    def centre(x):
        x[2:] -= np.mean(x[2:], axis=(0, 1))
        return x

    with np.load(folder / f"wind-{n}-{nodes}.npz") as data:
        v = centre(rings(data["surface"]))
        integral = centre(rings(data["tor"] + data["pol"]))
        fit_change = centre(rings(data["check"])) - v
        sampling = data["sampling"].tolist()
    residual = v + integral
    count = v.shape[1]
    inside = abs(np.fft.fftfreq(count, 1 / count)) <= 12
    modes = np.fft.fft(residual, axis=1, norm="forward")
    power = np.sum(abs(modes[:, inside]) ** 2, axis=1)
    return dict(
        sampling=sampling,
        loop_V=loops(residual).tolist(),
        induction_V=loops(integral).tolist(),
        rms_V=rms(residual).tolist(),
        resolved_rms_V=np.sqrt(power).tolist(),
        induction_rms_V=rms(integral).tolist(),
        fit_change_V=float(abs(fit_change).max()),
    ), residual


def report(folder):
    """Collect the native checks and compare identical lines."""
    data = dict(
        cases=CASES,
        latitude=LATITUDE.tolist(),
        longitude=LONGITUDE.tolist(),
        control={},
        winds={},
        steady=[],
    )
    data["degree_two"] = json.loads((folder / "test-2-16.json").read_text())
    for nodes in (8, 24, 32):
        data["control"][nodes] = json.loads((folder / f"test-5-{nodes}.json").read_text())
    for m, k in [(6, 8), (8, 8), (10, 8), (12, 4), (12, 6), (12, 8)]:
        data["steady"].append(json.loads((folder / f"steady-{m}-{k}.json").read_text()))
    for n in (20, 24, 28):
        data["winds"][n], coarse = statistics(folder, n, 12)
    data["refined"], fine = statistics(folder, 28, 20)
    data["integration_change_rms_V"] = np.sqrt(np.mean(abs(fine - coarse) ** 2, axis=1)).tolist()
    # The steady comparison also evaluates the upper load
    # potential directly, bypassing its gradient reconstruction.
    np.testing.assert_allclose(
        np.array(data["refined"]["loop_V"])[:, 0], data["steady"][-1]["steady_V"], atol=0.002
    )
    for nodes in (8, 32):
        np.testing.assert_allclose(
            data["control"][nodes]["steady_V"], data["control"][24]["steady_V"], atol=1e-6, rtol=0
        )
    data["radius_m"] = [RI, RM]
    return data


if __name__ == "__main__":
    mode, destination, *args = sys.argv[1:]
    out = Path(destination)
    if mode == "control":
        control(out, int(args[0]), int(args[1]))
    elif mode == "sample":
        if args[3] not in ("12", "20"):
            raise ValueError("Choose the 12 or 20 node sampling rule.")
        sample(Path(args[0]), Path(args[1]), out, int(args[2]), int(args[3]) == 20)
    else:
        if mode == "check":
            result = check_control(out, int(args[0]), int(args[1]))
            name = f"test-{args[0]}-{args[1]}"
        elif mode == "steady":
            result = stationary(Path(args[0]), int(args[1]), int(args[2]))
            name = f"steady-{args[1]}-{args[2]}"
        elif mode == "report":
            result = report(out)
            name = "line_voltages_2026-12-16"
        else:
            raise ValueError("Use control, check, sample, steady or report.")
        (out / f"{name}.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
