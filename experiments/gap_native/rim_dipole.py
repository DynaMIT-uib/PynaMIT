"""Resolve the signed 180 s dipole fields on either side of grazing.

The degree-two wind has order one. Use both real phases and the
native lower and upper sheets. For the independent magnetic check
integrate the horizontal current at a single meridian, do longitude
analytically, and concentrate nodes at the cap edge by tau = v**3.
Keep just the nonzero order-one blocks to bound resident memory.

Run with the serial launcher as in rim_dipole.zsh. Fields are complex
amplitudes at longitude zero with time dependence exp(i omega t).
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import cho_factor, cho_solve

from experiments.gap_native import common_trace as T
from experiments.gap_native import operators as O
from experiments.gap_native.igrf_pairing import RI, RM
from pynamit.geomagnetism import MainField
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_alfven import gap_alfven_load, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.gap_ionosphere import gap_ionosphere_currents
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

FIELD = MainField(kind="dipole", epoch=2020, B0=O.BE)
OMEGA = np.array([T.OMEGA, -T.OMEGA])


def meridian_sources(
    rule, degree, cap, closed, rows, band, power, *, outer_radius=RM, cap_rule=None
):
    """Project cosine FACs onto sine harmonics, in A/m².

    At x = sin(latitude), B_theta/B_r = sqrt(1 - x²)/(2x).
    The east gradient cancels the square root. A cap tube carries
    2 B_E R_E³/R_M times its normalized profile per d tau d lon.
    The sine source is the negative cosine projection by rotation.
    """
    n = np.arange(1, degree + 1)
    parity = (-1.0) ** (n + 1)

    def latitude(x):
        # Schmidt P_n^1 without the Condon-Shortley phase.
        x = np.atleast_1d(x)[:, None]
        y = legvander(x[:, 0], degree)
        return (y[:, :-1] - x * y[:, 1:]) * np.sqrt(2 * n / (n + 1) / (1 - x**2))

    moment = O.BE * O.RE**3
    if cap_rule is None:
        v, w = leggauss(rows)
        v = (1 + v) / 2
        tau = v**power
        w *= power * v ** (power - 1) / 2
        profile = legvander(2 * tau - 1, cap) * np.sqrt(2 * np.arange(cap + 1) + 1)
    else:
        tau, w, profile = cap_rule
    current = -moment / outer_radius * profile.T * (w * np.sqrt(1 - tau**2))
    v, w = leggauss(band)
    # Use the actual radial abscissa next to the upper sphere.
    edges = rule["edges"]
    sigma = np.concatenate(
        [G._piece_sigma(edges, rule["nodes_per_piece"], k)[0] for k in range(len(edges) - 1)]
    )
    source = np.empty((len(sigma), 2 * (cap + 2) + closed, degree))
    for i, (r, width) in enumerate(zip(rule["radius"], sigma, strict=True)):
        x = np.hypot(width, np.sqrt(r / outer_radius) * tau)
        north = current @ (latitude(x) / x[:, None])
        z = (1 + v) * width / 2
        height = (r / (1 - z**2) - RI) / (outer_radius - RI)
        legs = -moment / r * legvander(2 * height - 1, closed - 1).T
        belt = legs @ ((w * width / 2)[:, None] * latitude(z))
        sheet = latitude(width) / (2 * width)
        source[i] = np.vstack(
            (belt * (1 + parity), north, north * parity, sheet, -sheet * parity)
        ) * ((2 * n + 1) / (4 * n * (n + 1) * r**2))
    return source


def aligned(path, degree, cap, closed, tor_rows, band, radial, rows, power, *, outer_radius=RM):
    """Save the magnetic terms per degree, before either sheet."""
    items = [i for i in gap_current_items(1, closed, cap) if i[2:] == (1, "cos")]
    rule = G.gap_radial_rule(RI, outer_radius, degree, nodes_per_piece=radial)
    tor = G.gap_toroidal_inductance(
        FIELD,
        items,
        RI,
        outer_radius,
        rule,
        cap_count=tor_rows,
        closed_count=band,
        longitude_count=4,
    )
    source = meridian_sources(
        rule, degree, cap, closed, rows, band, power, outer_radius=outer_radius
    )
    pol, inner, outer = poloidal(source, rule, outer_radius)
    np.savez(
        path,
        outer_radius=outer_radius,
        parameters=[degree, cap, closed, tor_rows, band, radial, rows, power],
        tor=tor,
        pol=pol,
        inner=inner,
        outer=outer,
    )


def poloidal(source, rule, outer_radius):
    """Integrate each order-one poloidal degree independently."""
    _, count, degree = source.shape
    pol = np.empty((degree, count, count))
    inner = np.empty((count, degree))
    outer = np.empty_like(inner)
    for k in range(degree):
        norm = np.array([4 * np.pi / (2 * k + 3)])
        energy, low, high = G.gap_poloidal_terms(
            source[:, :, k : k + 1], k + 1, norm, RI, outer_radius, rule
        )
        pol[k] = energy
        inner[:, k] = low[:, 0]
        outer[:, k] = high[:, 0]
    return pol, inner, outer


def connect(data, basis, degree, moments, *, outer_radius=RM):
    """Close the aligned currents through both spheres.

    Truncate only the poloidal FAC and upper-sheet field. Each
    lower harmonic has its own self energy. Retain lower harmonics
    through the requested ionospheric degree when solving.
    """
    tor, low, high = data["tor"], data["inner"], data["outer"]
    m = len(tor)
    n = np.asarray(basis.n)
    norm = 4 * np.pi / (2 * n + 1)
    H = np.zeros((2 * m + len(n),) * 2)
    P = np.zeros((len(H), len(n)))
    H[:m, :m] = H[m : 2 * m, m : 2 * m] = tor + data["pol"][:degree].sum(axis=0)
    # A cosine current produces a sine P, a sine current minus cosine.
    cosine, sine = np.split(np.flatnonzero((basis.m == 1) & (n <= degree)), 2)
    for phase, modes, sign in ((slice(0, m), sine, 1), (slice(m, 2 * m), cosine, -1)):
        work = RI**2 * norm[modes] * n[modes] * (n[modes] + 1)
        P[phase, modes] = sign * high[:, :degree]
        H[phase, 2 * m + modes] = sign * low[:, :degree] * work
    H[2 * m :, : 2 * m] = H[: 2 * m, 2 * m :].T
    k = np.arange(len(n))
    P[2 * m + k, k] = MU0 * RI / (2 * n + 1) * (RI / outer_radius) ** (n + 1)
    H[2 * m + k, 2 * m + k] = MU0 * RI**3 / (2 * n + 1) * norm * n * (n + 1)
    sheet = np.zeros_like(P)
    sheet[: 2 * m] = moments * (n <= degree)
    added, delta = G.gap_upper_sheet_work(n, norm, P, sheet, outer_radius)
    return H + added, P + delta


def rim_fields(phi, psi, size):
    """Return load and circulation contributions in mV/m at lon=0.

    The first Jacobi factor at the rim is (k+1)(k+2)/2. Use the
    meridional second derivative of phi and the common psi trace.
    The order-zero block has 2(N-1) rows. The cosine and sine
    phases of order one have a shared rim and N-1 rows per side.
    """
    first = 2 * (size - 1)
    k = np.arange(1, size)
    result = []
    for side in (-1, 1):
        offset = first + 1 + (size - 1) * (side < 0)
        load = phi[first] / 2 - (k * (k + 1) / 2) @ phi[offset : offset + size - 1]
        loop = -side * T.IMPEDANCE * psi[first + 2 * size - 1]
        result.append(np.stack((load, loop), axis=-1))
    return 1e3 * np.stack(result, axis=1) / RM


def green_fields(top, basis, fac, outer, *, outer_rate=None):
    """Integrate the exact m=1 Green function to the rim in mV/m.

    In signed u with du/d tau = branch * |b_r|/(1-tau²), the
    two scalar equations have operator -d²/du² + 1. The kernel
    from either side to u=0 is exp(-|u|)/2. Its two derivatives
    at a line source have opposite signs. Use only the FAC and
    radial magnetic field, independently of the scalar solves.
    """
    tau = top["tau"]
    kernel = 3 * np.sqrt(1 - tau**2) / (2 + np.sqrt(1 + 3 * tau**2))
    angle = top["longitude"]
    weight = top["area"] * kernel / np.pi
    difference = (weight * np.cos(angle) * top["branch"]) @ (top["jr"].T @ fac)
    rim = top["sheet_weight"] * np.cos(top["sheet_longitude"])
    line = rim @ (top["sheet_current"].T @ fac) / np.pi
    n = basis.n
    Y = np.asarray(basis.scalar_evaluation_array(top["grid"], persist=False))
    if outer_rate is None:
        outer_rate = 1j * OMEGA * outer
    flux_rate = (weight * np.sin(angle)) @ Y @ ((n * (n + 1) / RM)[:, None] * outer_rate)
    sides = np.array([-1, 1])
    load = T.IMPEDANCE * (line[:, None] - difference[:, None] * sides)
    loop = flux_rate[:, None] * sides
    return 1e3 * np.stack((load, loop), axis=-1) / (2 * RM)


def ground(items, basis, caps, band, columns):
    """Integrate lower Pedersen and Hall work in both regions."""
    currents = gap_ionosphere_currents(
        FIELD,
        items,
        RI,
        RM,
        basis,
        equivalent_degree=basis.max_degree,
        cap_count=caps,
        closed_count=band,
        longitude_count=columns,
    )
    grid = currents["grid"]
    field = currents["field"]
    unit = field / np.linalg.norm(field, axis=0)
    resistance = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
    current = currents["current"]

    def work(area):
        # One pair of components at a time to bound workspace.
        return sum(
            (current[i] * (area * resistance[i, j])) @ current[j].T
            for i in range(2)
            for j in range(2)
        )

    ion = work(currents["area"])
    closed = work(currents["area"] * currents["closed"])
    model = dict(
        currents=currents,
        order=1,
        latitude=90 - grid.theta,
        longitude=np.deg2rad(grid.phi),
        Q=np.eye(len(ion)),
    )
    _, wind = O.neutral_wind(model, 100)
    return ion, closed, wind


def rim_modes(cap, order, collar):
    """Concentrate the additional cap currents in a rim interval.

    In the normalized shifted Legendre basis, the eigenvalues
    of the restricted Gram matrix measure the fraction of the
    squared polynomial norm inside the interval.
    """
    nodes, weights = leggauss(order + 1)
    modes = np.arange(cap + 1, order + 1)
    values = legvander(collar * (nodes + 1) - 1, order)[:, modes] * np.sqrt(2 * modes + 1)
    fraction, change = np.linalg.eigh((values.T * (weights * collar / 2)) @ values)
    return modes, change[:, fraction >= 0.5]


def selection(items, basis, lower, cap, closed, collar):
    """Select the current space, optionally enriching only the rim.

    Above the cap cut retain combinations concentrated in
    0 <= tau <= collar. Diagonalize the restricted Gram matrix
    in the normalized Legendre basis of cap currents per d tau.
    The same test applies independently to each cap and phase.
    """
    keep = [j < closed if kind == "closed" else j <= cap for kind, j, _, _ in items]
    mask = np.r_[keep, (basis.m == 1) & (basis.n <= lower)]
    projection = np.eye(len(mask))[:, mask]
    if collar:
        order = max(j for kind, j, _, _ in items if kind == "north")
        modes, vectors = rim_modes(cap, order, collar)
        for name in ("north", "south"):
            for phase in ("cos", "sin"):
                index = [items.index((name, k, 1, phase)) for k in modes]
                add = np.zeros((len(mask), vectors.shape[1]))
                add[index] = vectors
                projection = np.column_stack((projection, add))
    return projection


def response(H, D, wind, Q):
    """Solve both wind directions in energy-scaled coordinates."""
    magnetic = Q.T @ H @ Q
    scale = np.sqrt(magnetic.diagonal())
    magnetic /= np.outer(scale, scale)
    loss = (Q.T @ D @ Q) / np.outer(scale, scale)
    forcing = Q.T @ wind / scale
    states = []
    errors = []
    for omega in OMEGA:
        A = loss + 1j * omega * magnetic
        y = np.linalg.solve(A, forcing)
        errors.append(np.linalg.norm(A @ y - forcing) / np.linalg.norm(forcing))
        states.append(Q @ (y / scale))
    return np.column_stack(states), max(errors)


def report(top, basis, load, size, y, P, ion, closed, wind):
    """Check the field by two methods and the cycle mean work in MW."""
    fac = y[: top["item_count"]]
    outer = P.T @ y
    inverse = cho_factor(load["K"])
    phi = cho_solve(inverse, load["J"] @ fac)
    flux, monopole = T.magnetic_moments(top, basis, outer, 1, size)
    psi = cho_solve(inverse, -1j * OMEGA * flux) / T.IMPEDANCE**2
    terms = rim_fields(phi, psi, size)
    green = green_fields(top, basis, fac, outer)
    total = terms.sum(axis=-1)

    def power(a, b):
        return 0.5e-6 * (a.conj() * b).sum(axis=0).real

    loss = power(y, ion @ y)
    band = power(y, closed @ y)
    upper = power(fac, load["D"] @ fac)
    supplied = power(y, wind[:, None])
    balance = abs((loss + upper - supplied) / supplied)
    if max(balance) > 1e-8:
        raise ArithmeticError("Check the driven work budget.")
    result = dict(
        terms_mVm=np.stack((terms.real, terms.imag), axis=-1).tolist(),
        amplitudes_mVm=abs(total).tolist(),
        jumps_mVm=abs(total[:, 1] - total[:, 0]).tolist(),
        green_max_mVm=float(np.max(abs(green - terms))),
        monopole=float(max(monopole)),
        power_MW=np.column_stack((band, loss - band, upper, supplied)).tolist(),
        balance=float(max(balance)),
    )
    return result


def sweep(folder, output, size, upper, caps, band, columns, *, direct=False):
    """Refine one space at a time on fixed integration grids."""
    with np.load(folder) as archive:
        data = dict(archive)
    n, p, c, tor, h, r, rows, power = map(int, data["parameters"])
    items = [item for item in gap_current_items(1, c, p) if item[2]]
    basis = SHBasis(n, 1)
    top = gap_upper_boundary(FIELD, items, RI, RM, cap_count=upper, longitude_count=columns)
    density = np.sum(top["field"] ** 2, axis=0) / (MU0 * 1e12)
    load = gap_alfven_load(top, density, load_degree=size, sheet_basis=basis)
    ion, closed, wind = ground(items, basis, caps, band, columns)
    D = ion.copy()
    D[: len(items), : len(items)] += load["D"]

    cases = [
        (n, n, k, c, 0) for k in (12, 18, 24, 30, 36, 40, 48, 54, 60, 66, 72, 76, 80, 84) if k <= p
    ]
    if p >= 60 and not direct:
        cases += [(n, n, p, j, 0) for j in (12, 18, 24, 30, 36) if j < c]
        cases += [(n, n, 24, c, d) for d in (0.05, 0.15, 0.3, 0.5)]
        cases += [(n, j, p, c, 0) for j in (40, 56, 64, 80, 96) if j < n]
        cases += [(j, 40, p, c, 0) for j in (40, 56, 64, 80, 96) if j < n]
        cases += [(j, 80, p, c, 0) for j in (80, 96) if 80 <= j < n]
    if (n, n, p, c, 0) not in cases:
        cases.append((n, n, p, c, 0))
    runs = []
    degree = None
    for magnetic, lower, cap, count, collar in sorted(set(cases)):
        if degree != magnetic:
            degree = magnetic
            if direct:
                full = G.gap_inductance(
                    FIELD,
                    items,
                    RI,
                    RM,
                    basis,
                    equivalent_degree=n,
                    cap_count=tor,
                    closed_count=h,
                    longitude_count=columns,
                    radial_rule=G.gap_radial_rule(RI, RM, n, nodes_per_piece=r),
                    upper_moments=load["sheet_moments"],
                )
                H, P = full["H"], full["P_outer"]
                del full
            else:
                H, P = connect(data, basis, magnetic, load["sheet_moments"])
        Q = selection(items, basis, lower, cap, count, collar)
        y, error = response(H, D, wind, Q)
        result = report(top, basis, load, size, y, P, ion, closed, wind)
        runs.append(
            dict(
                magnetic=magnetic,
                lower=lower,
                cap=cap,
                closed=count,
                collar=collar,
                circuits=Q.shape[1],
                residual=float(error),
                **result,
            )
        )
        if (magnetic, lower, cap, count, collar) == (n, n, p, c, 0):
            print(output.stem, np.round(result["amplitudes_mVm"], 7), result["green_max_mVm"])
    settings = dict(
        n=n,
        p=p,
        c=c,
        tor=tor,
        h=h,
        radial=r,
        rows=rows,
        power=power,
        direct=direct,
        size=size,
        upper=upper,
        caps=caps,
        band=band,
        columns=columns,
    )
    output.write_text(json.dumps(dict(settings=settings, runs=runs), indent=2) + "\n")


def archive(folder, output, names):
    """Archive full reference ladders and matched single changes.

    Term axes are direction, side, contribution, complex component.
    Keep the complex fields as well as their amplitudes. A small
    change in amplitude can obscure a large phase change.
    """
    result = dict(
        period_s=180,
        wind_m_s=100,
        conductances_S=[5, 8],
        speed_m_s=1e6,
        radii_m=[RI, RM],
        direction=["east", "west"],
        side=["south", "north"],
        contribution=["load", "circulation"],
        complex=["real", "imaginary"],
        power=["closed", "cap", "upper", "wind"],
        columns=[
            "magnetic",
            "lower",
            "cap",
            "closed",
            "collar",
            "circuits",
            "terms_mVm",
            "amplitudes_mVm",
            "jumps_mVm",
            "green_max_mVm",
            "power_MW",
            "balance",
            "monopole",
            "residual",
        ],
        studies={},
    )
    for name in names:
        study = json.loads((folder / f"{name}.json").read_text())
        settings = study["settings"]
        runs = []
        for run in study["runs"]:
            if name not in ("s48", "ref", "large"):
                if (
                    run["closed"] != settings["c"]
                    or run["lower"] != settings["n"]
                    or run["collar"]
                ):
                    continue
                if settings["p"] > 36 and run["cap"] not in (60, 72, 76, settings["p"]):
                    continue
            runs.append([run[k] for k in result["columns"]])
        result["studies"][name] = dict(settings=settings, runs=runs)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    action, file, *args = sys.argv[1:]
    if action == "archive":
        destination, *names = args
        archive(Path(file), Path(destination), names)
    elif action == "aligned":
        aligned(Path(file), *map(int, args))
    elif action == "radius":
        factor, *resolution = args
        aligned(Path(file), *map(int, resolution), outer_radius=float(factor) * O.RE)
    elif action in ("sweep", "direct"):
        destination, *args = args
        sweep(Path(file), Path(destination), *map(int, args), direct=action == "direct")
    else:
        raise ValueError(action)
