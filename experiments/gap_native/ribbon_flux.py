"""Check conjugate voltages against magnetic flux on closed tubes.

Use only the rate of the current solution for the magnetic side.
The background field fixes the ribbon. Traverse the northern arc
in increasing longitude, then the field line from north to south.
The comparison voltage is minus the time derivative of this flux.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0

from experiments.gap_native import apex_shells as A
from experiments.gap_native import conjugate_voltage as V
from experiments.gap_native import magnetic_tail as T
from experiments.gap_native import poloidal_resolution as P
from experiments.gap_native import steady_longitude as S
from experiments.gap_native.cap_bands import restore_currents
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.order_study import balance_pivot
from experiments.gap_native.production import peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G

DEGREES = (20, 24, 28)


def current_rates(root, n):
    """Restore the flux-balanced rate including both line currents."""
    with np.load(root / "balance.npz") as data:
        net = data["net"]
    with np.load(root / f"n{n}/wind-12-40.npz") as data:
        rate = data["rate"]
    pivot = balance_pivot(net)
    count = len(net) - 1
    return restore_currents(net, pivot, rate[:count]), rate[count:]


def poloidal_rates(degree, source, lower, upper, rule, radii):
    """Return P-dot and d(r P-dot)/dr, in T m/s.

    Below the observation radius each source contributes a
    decaying solid harmonic. Above it the harmonic grows with
    radius. The two moving-endpoint terms cancel in the slope.
    The two boundary inputs are P-dot on their own spheres.
    """
    above, below = G._radial_rows(rule, radii)
    r = np.asarray(radii)[:, None]
    dtype = np.result_type(lower, upper, source, float)
    low = (RI / r)[:, None] ** (degree + 1) * np.asarray(lower, dtype)
    high = (r / RM)[:, None] ** degree * np.asarray(upper, dtype)
    radius = rule["radius"]
    for n in np.unique(degree):
        use = degree == n
        weight = MU0 * radius**2 / ((2 * n + 1) * r)
        part = source[:, :, use].reshape(len(radius), -1)
        shape = (len(r), source.shape[1], int(use.sum()))
        low[:, :, use] += ((weight * below * (radius / r) ** n) @ part).reshape(shape)
        high[:, :, use] += ((weight * above * (r / radius) ** (n + 1)) @ part).reshape(shape)
    return low + high, (degree + 1) * high - degree * low


def sources(root, folder):
    """Project the three wind solutions in the same shell quadrature."""
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    full = SHBasis(T.MAXIMUM, T.MAXIMUM).n
    rates = [current_rates(root, n) for n in DEGREES]
    currents = np.hstack([fac for fac, _ in rates])
    phases = np.column_stack((currents.real, currents.imag))
    source = np.empty((len(rule["radius"]), currents.shape[1], len(full)), complex)
    previous = 0
    for degree, columns, block in P.source_columns(
        folder / "chart", rule, range(1, T.MAXIMUM + 1), pairs=144
    ):
        if degree != previous:
            print(degree, peak_mib())
            previous = degree
        # Use the same real projection for both wind phases.
        real, imag = np.split(phases.T @ block, 2, axis=1)
        source[:, :, columns] = real + 1j * imag
        del block
    with np.load(root / "surface.npz") as data:
        moments = data["moment"]
    for n, (fac, sheet), volume in zip(
        DEGREES, rates, np.split(source, len(rates), axis=1), strict=True
    ):
        degree = full[full <= n]
        volume = volume[:, :, full <= n]
        lower = sheet.T * (MU0 * RI / (2 * degree + 1))
        upper = (fac.T @ moments[:, full <= n]) * (MU0 * RM / (4 * np.pi * degree * (degree + 1)))
        inner = poloidal_rates(degree, volume, lower, upper, rule, [RI])[0][0]
        with np.load(root / f"n{n}/sheets-40.npz") as data:
            target = data["potential_rate"].T
        scale = np.linalg.norm(target)
        error = np.linalg.norm(inner - target) / scale
        print(n, "relative inner trace error", error)
        if not error < 1e-9:
            raise ArithmeticError("The magnetic sources do not recover the lower field.")
        np.savez(folder / f"source-{n}", source=volume, lower=lower, upper=upper, error=error)


def toroidal(root, folder, radial, targets, rows, columns, first, last):
    """Sample the toroidal magnetic flux primitive on closed tubes.

    At constant radius the normal flux density is the longitude
    derivative of mu0 r² chi. Integrate in longitude by taking
    endpoint differences. Retain its south-minus-north primitive
    on a product grid in sqrt(R_M-r) and closed crossing cosine
    divided by the rim crossing cosine. With targets=0 evaluate
    the two legs directly on the separating surface.
    """
    from experiments.gap_native import common_ribbons as B
    from experiments.gap_native import rim_igrf

    field, base = fields(fixed_igrf=True)
    items = S.profiles(True, T.ITEMS)
    fac = np.hstack([current_rates(root, n)[0] for n in DEGREES])
    phases = np.column_stack((fac.real, fac.imag))
    profile = rim_igrf.sheet_factor(field, columns)
    sigma = G._unit_gauss(radial)[0][first:last]
    radii = RM - (RM - RI) * sigma**2
    fraction = G._unit_gauss(targets)[0] if targets else np.ones(1)
    caps = G.gap_cap_footprints(base, items[:1], RI, RM, rows, columns)
    shells = A.quadratures(field, items[:1], RI, RM, radii, rows, rows // 2, columns)
    tag = f"tor-{radial}-{targets}-{rows}-{columns}"
    for i, (r, shell) in enumerate(zip(radii, shells, strict=True), first):
        tick = perf_counter()
        reference = G.gap_shell_quadrature(base, items[:1], RI, RM, r, caps, rows // 2)
        width = shell[0][1]["rule"]["tau_max"]
        if targets:
            pair, _ = A.shell_rows(field, r, width, targets, columns, [r])
            grids = next(pair)
        else:
            # The stream is continuous right on the sheet.
            grids = [line["grid"] for line in shell[1]]
        x = fraction * reference[0][1]["rule"]["tau_max"]
        values = B.project_toroidal(
            shell, reference, r, phases, profile, x, x, True, grids, columns, traced=(field, items)
        )
        if targets:
            sample = (values[:, 0] - values[:, 1]).transpose(1, 2, 0)
        else:
            sample = values[:, :, 0].transpose(1, 2, 0)
        np.save(folder / f"{tag}-{i}", sample)
        print(i, round(perf_counter() - tick, 2), peak_mib())


def apex_labels(folder, field):
    """Map the paired footprint rows to apex radii, in metres."""
    with np.load(folder / "electric-28.npz") as data:
        labels = data["labels"]
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    # The observer stores dipole labels at the same fraction of
    # the belt width. The physical apex uses the IGRF radius offset.
    x = np.sin(np.deg2rad(labels))
    tau = x * np.sqrt(RM / (RM + offset))
    return RI + (RI + offset) * tau**2 / (1 - tau**2)


def legs(apex, nodes):
    """Integrate from the ionosphere towards the turn in sqrt(a-r)."""
    z, w = G._unit_gauss(nodes)
    return apex - (apex - RI) * z**2, 2 * (apex - RI) * z * w


def difference(primitive, width):
    """Difference a periodic field at the ends of a centred arc."""
    m = np.fft.fftfreq(len(primitive), 1 / len(primitive))
    # The Nyquist cosine has equal values at the two offsets.
    if len(m) % 2 == 0:
        m[len(m) // 2] = 0
    return np.fft.ifft(
        (2j * np.sin(m * width / 2))[:, None] * np.fft.fft(primitive, axis=0), axis=0
    )


def flux_densities(basis, grid, radius, tangent, tilt, scalar, slope):
    """Return poloidal flux rate and the two vector potential rates.

    Use south and east components. The ribbon is parameterized
    by longitude and outward radius. Its area per radian per
    metre is tangent cross (1, B_theta/B_r, B_phi/B_r).
    """
    from experiments.gap_native.sheet_work import sheet_blocks

    n = basis.n
    u, v = tangent
    h, k = tilt
    radial = (scalar * (n * (n + 1) / radius)).T
    area = u * k - v * h
    result = np.empty((3, grid.size, len(scalar)), complex)
    for sl, (south, east, Y) in sheet_blocks(basis, grid, scalar=True):
        # (south,east) represents -rhat cross grad_Omega Y.
        arc = south * u[sl, None] + east * v[sl, None]
        leg = south * h[sl, None] + east * k[sl, None]
        result[0, sl] = (Y @ radial) * area[sl, None] - arc @ (slope.T / radius)
        result[1, sl] = leg @ scalar.T
        result[2, sl] = arc @ scalar.T
    return result


def poloidal(folder, nodes, columns, first, last, *, rim=False):
    """Integrate the poloidal field over the surface and around it."""
    from experiments.gap_native.common_ribbons import tangent

    field, _ = fields(fixed_igrf=True)
    labels = [RM] if rim else apex_labels(folder, field)
    basis = SHBasis(T.MAXIMUM, T.MAXIMUM)
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    states = []
    for degree in DEGREES:
        with np.load(folder / f"source-{degree}.npz") as data:
            states.append(dict(data))
    angles = np.arange(columns) * 360 / columns
    for i in range(first, last):
        apex = labels[i]
        top, _ = A.apex_surface(field, np.full(columns, apex), angles)
        r, weight = legs(apex, nodes)
        radii = np.r_[r, RI]
        evaluation = np.r_[radii, RM] if rim else radii
        Pdot = np.zeros(
            (len(evaluation), len(states), len(states[0]["upper"]), len(basis.n)), complex
        )
        slope = np.zeros_like(Pdot)
        for j, (n, model) in enumerate(zip(DEGREES, states, strict=True)):
            keep = basis.n <= n
            p, d = poloidal_rates(
                basis.n[keep], model["source"], model["lower"], model["upper"], rule, evaluation
            )
            Pdot[:, j][:, :, keep] = p
            slope[:, j][:, :, keep] = d
            del p, d
        Pdot = Pdot.reshape(len(evaluation), -1, len(basis.n))
        slope = slope.reshape(Pdot.shape)
        direct = np.zeros((2, columns, Pdot.shape[1]), complex)
        boundary = np.zeros_like(direct)
        lower = np.zeros_like(direct)
        drop = (apex - RI) * G._unit_gauss(nodes)[0][0] ** 2
        crossings = A.descending_crossings(field, top, radii, first_drop=np.full(columns, drop))
        for k, (radius, pair) in enumerate(zip(radii, crossings, strict=True)):
            for side, grid in enumerate(pair):
                B = np.asarray(field.evaluate(grid, radius))
                area, leg, arc = flux_densities(
                    basis,
                    grid,
                    radius,
                    tangent(grid, columns, radius),
                    B[1:] / B[0],
                    Pdot[k],
                    slope[k],
                )
                if k < nodes:
                    direct[side] += weight[k] * area
                    boundary[side] += weight[k] * leg
                else:
                    lower[side] += arc
        if rim:
            from experiments.gap_native.common_ribbons import gradient_rotation

            # On a single leg the upper arc closes the contour.
            edge = A._grid(top)
            rotation = gradient_rotation(basis, edge, Pdot[-1].T)
            lower -= np.einsum("ip,ikp->pk", tangent(edge, columns, RM), rotation)
        del Pdot, slope
        if rim:
            np.savez(
                folder / f"field-rim-{nodes}-{columns}",
                direct=direct,
                boundary=boundary,
                lower=lower,
            )
        else:
            # Minus the flux rate is the outward southern
            # integral minus the outward northern integral.
            np.savez(
                folder / f"field-{nodes}-{columns}-{i}",
                direct=direct[0] - direct[1],
                boundary=boundary[0] - boundary[1],
                lower=lower[0] - lower[1],
            )
        print(i, apex)


def toroidal_integral(field, table, apex, nodes):
    """Return the outward primitive difference integrated along r."""
    r, weight = legs(apex, nodes)
    offset = field.apex.RE * 1e3 - EARTH_RADIUS_M
    sigma = np.sqrt((RM - r) / (RM - RI))
    fraction = np.sqrt((apex - r) / (apex + offset) * (RM + offset) / (RM - r))
    a = G._interpolation_rows(table.shape[0], 2 * sigma - 1)
    b = G._interpolation_rows(table.shape[1], 2 * fraction - 1)
    moments = a.T @ (weight[:, None] * b)
    return np.tensordot(moments, table, axes=2)


def compare(folder, radial, targets, rows, columns, nodes, meridians):
    """Compare the magnetic and electric integrals for every ribbon."""
    from scipy.signal import resample

    field, _ = fields(fixed_igrf=True)
    labels = apex_labels(folder, field)
    width = np.pi / 12
    tag = f"tor-{radial}-{targets}-{rows}-{columns}"
    table = np.stack([np.load(folder / f"{tag}-{i}.npy") for i in range(radial)])
    components = []
    for i, apex in enumerate(labels):
        tor = difference(toroidal_integral(field, table, apex, 96), width)
        coarse = difference(toroidal_integral(field, table, apex, 48), width)
        with np.load(folder / f"field-{nodes}-{meridians}-{i}.npz") as data:
            pol = V.arc(data["direct"], width)
            around = V.arc(data["lower"], width) + difference(data["boundary"], width)
        values = np.stack([resample(x, 80, axis=0) for x in (tor, pol, around, tor - coarse)])
        components.append(values.reshape(4, 80, len(DEGREES), -1))
    tor, pol, around, radial_change = np.stack(components, axis=1)
    observations = []
    for n in DEGREES:
        with np.load(folder / f"electric-{n}.npz") as obs:
            observations.append(obs["loop"])
    electric = np.stack(observations, axis=2)
    if not (tor.shape == pol.shape == around.shape == electric.shape):
        raise ValueError("Use the same field-line labels and winds.")
    for name, x in (
        ("radial refinement", radial_change),
        ("electric", electric),
        ("toroidal", tor),
        ("poloidal", pol),
        ("Stokes", pol - around),
        ("Faraday", electric - tor - pol),
    ):
        print(name, "near the separatrix", V.rms(x[-1:]))
    np.savez(
        folder / f"flux-{radial}-{targets}-{rows}-{columns}-{nodes}-{meridians}",
        tor=tor,
        pol=pol,
        around=around,
        electric=electric,
        radial_change=radial_change,
    )


def electric(root, folder, n):
    """Recover the observable from the ionospheric solution."""
    with TemporaryDirectory(dir=folder) as tmp:
        labels, voltage, magnetic = V.footprint_voltages(root, Path(tmp), n, 40, 112, 80)
    use = (labels >= 10) & (labels <= 25)
    south, north = V.arc(voltage, np.pi / 12)
    original = np.load(root / f"n{n}/ribbon-40.npy")
    np.testing.assert_allclose((north - south)[use], original, rtol=1e-10, atol=1e-7)
    np.savez(
        folder / f"electric-{n}",
        labels=labels,
        loop=north - south,
        full_ring=2 * np.pi * (voltage - magnetic).mean(axis=2),
    )


def upper_voltage(root, folder, n):
    """Recover E dot dX/dlambda at R_M using the common sheet law."""
    from experiments.gap_native import common_pole as pole
    from experiments.gap_native import common_trace
    from experiments.gap_native.local_voltage import voltage_space
    from experiments.gap_native.paired_boundary import paired_grid

    with np.load(root / "s128-60/signed-128-64.npz") as top:
        grid = paired_grid(top, 64)
        geo = pole.rim_coefficients(top, grid, 1)
    longitude = grid[-1]
    keep = SHBasis(T.MAXIMUM, T.MAXIMUM).n <= n
    ell = SHBasis(n, n).n
    rule = G.gap_radial_rule(RI, RM, 16, nodes_per_piece=48)
    with np.load(folder / f"source-{n}.npz") as model:
        Pdot = poloidal_rates(ell, model["source"], model["lower"], model["upper"], rule, [RM])[0][
            0
        ]
    radial_rate = (ell * (ell + 1) / RM)[:, None] * Pdot.T
    with np.load(root / f"n{n}/sheets-40.npz") as sheets:
        current = sheets["amplitude"]
    with np.load(root / "surface.npz") as load:
        degree, order, piece = (int(load[key]) for key in ("degree", "order", "piece"))
        spline = voltage_space(degree, piece, "uniform")
        fixed = pole.potential_series(
            load["phi"], longitude, order, degree, spline=spline, amplitudes=current
        )
        changing = pole.potential_series(
            load["psi"][:, keep], longitude, order, degree, spline=spline, amplitudes=radial_rate
        )
    _, circulation = pole.density_limit(geo, changing)
    along = -fixed[0] + common_trace.IMPEDANCE**2 * RM * circulation
    with np.load(root / f"n{n}/wind-12-40.npz") as wind:
        np.testing.assert_allclose(along[1] - along[0], wind["along"], atol=1e-6, rtol=1e-8)
    return along


def rim_voltages(root, folder, n, rows, columns):
    """Obtain both one-sided lower tangential voltages at each rim."""
    from experiments.gap_native.common_ribbons import tangent

    with TemporaryDirectory(dir=folder) as tmp:
        grid, E = V.lower_electric(root, Path(tmp), n, 40, rows, columns)
    along = np.einsum("ip,ipt->pt", tangent(grid, columns, RI), E).reshape(4, rows, columns, -1)
    cap = np.stack((along[0, ::-1], along[3]))
    belt = np.stack((along[1], along[2, ::-1]))
    lower = np.stack((cap, belt))
    np.savez(
        folder / f"electric-rim-{n}-{rows}-{columns}",
        lower=lower,
        upper=upper_voltage(root, folder, n),
    )


def rim_flux(folder, radial, rows, columns, nodes, meridians):
    """Integrate the field on each leg directly on the separatrix.

    The line source changes the tangential magnetic field. The
    flux uses only the normal field. The toroidal part depends
    on the continuous scalar at the line, never on its slope
    across the sheet.
    """
    from scipy.signal import resample

    width = np.pi / 12
    tag = f"tor-{radial}-0-{rows}-{columns}"
    table = np.stack([np.load(folder / f"{tag}-{i}.npy") for i in range(radial)])
    _, weight = legs(RM, radial)
    primitive = np.tensordot(weight, table, axes=1)
    tor = np.stack([difference(leg, width) for leg in primitive])
    with np.load(folder / f"field-rim-{nodes}-{meridians}.npz") as data:
        pol = V.arc(data["direct"], width)
        around = V.arc(data["lower"], width) + np.stack(
            [difference(leg, width) for leg in data["boundary"]]
        )
    return tuple(
        resample(x, 80, axis=1).reshape(2, 80, len(DEGREES), -1) for x in (tor, pol, around)
    )


def rim_arcs(folder, n, rows, columns, points):
    """Compare the one-sided arcs on both spheres."""
    from scipy.signal import resample

    from experiments.gap_native.regional_response import edge_weights

    with np.load(folder / f"electric-rim-{n}-{rows}-{columns}.npz") as data:
        lower = np.einsum(
            "i,abipt->abpt", edge_weights(rows, points), data["lower"][:, :, :points]
        )
        upper = data["upper"]
    cap, belt = resample(V.arc(lower, np.pi / 12), 80, axis=2)
    return cap, belt, resample(V.arc(upper, np.pi / 12), 80, axis=1)


if __name__ == "__main__":
    action, run, destination, *args = sys.argv[1:]
    root, folder = Path(run), Path(destination)
    if action == "sources":
        sources(root, folder)
    elif action == "toroidal":
        toroidal(root, folder, *map(int, args))
    elif action == "poloidal":
        poloidal(folder, *map(int, args))
    elif action == "rim":
        poloidal(folder, *map(int, args), 0, 1, rim=True)
    elif action == "compare":
        compare(folder, *map(int, args))
    elif action == "electric":
        electric(root, folder, int(args[0]))
    elif action == "voltages":
        rim_voltages(root, folder, *map(int, args))
    else:
        raise ValueError(action)
