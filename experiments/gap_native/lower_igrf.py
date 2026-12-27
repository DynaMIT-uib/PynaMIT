"""Test a continuous lower stream on IGRF footprint coordinates.

Transport currents by the surface Piola transform. This preserves
flux across every curve in the label sphere, including a moving
footprint. The particular current supplies the specified divergence.
The variational solve determines all the solenoidal currents, with
independent slopes on either side of each footprint.
"""

import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import MU0
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dgemm

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_checks as C
from experiments.gap_native import common_ribbons as B
from experiments.gap_native import common_trace as T
from experiments.gap_native import lower_reference as L
from experiments.gap_native import operators as O
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import rim_igrf as I
from experiments.gap_native import sheet_work as W
from experiments.gap_native.igrf_pairing import RI, RM, fields
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import current_free_basis, gap_current_items
from pynamit.simulation.electrodynamics.gap_stream import footprint_jacobian
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor


def particular(parts, lines, *, polar=False):
    """Close radial sources in reference coordinates (A/m).

    Integrate d_x(s K_south) = R_I j_r + d_phi(K_east/s)
    from the south pole, with line increments Lambda/R_I.
    Remove the accumulated current I(phi) by returning it in
    longitude over the belt. For a mean-free source the periodic
    primitive of I is single-valued. A quadrature monopole and
    an even-grid Nyquist mode are monitored separately.
    """
    cumulative = np.zeros_like(lines[0]["current"])
    values = []
    for i, part in enumerate(parts):
        if i in (1, 3):
            cumulative += lines[i // 2]["current"] / RI
        rule = part["rule"]
        density = RI * part["jr"] * rule["dx"][:, None]
        values.append(cumulative[:, None] + rule["cumulative"] @ density)
        cumulative += rule["weights"] @ density
        if polar and i in (0, 3):
            # The odd longitude orders approach the pole as
            # sqrt(1-t). Integrate those modes from the pole.
            columns = density.shape[-1]
            if columns % 2:
                raise ValueError("Polar integration needs opposite meridians.")
            t, weights = G._unit_gauss(len(rule["x"]))
            tail = A.odd_tail(t)
            partial = tail[1:, ::-1][::-1] if i == 0 else tail[0] - tail[1:]
            total = tail[0, ::-1] if i == 0 else tail[0]
            odd = (density - np.roll(density, columns // 2, axis=-1)) / 2
            values[-1] += (partial - rule["cumulative"]) @ odd
            cumulative += (total - weights) @ odd

    columns = cumulative.shape[1]
    modes = np.fft.rfftfreq(columns, 1 / columns)
    wave = np.fft.rfft(cumulative)
    omitted = np.linalg.norm(wave[:, [0, -1]], axis=0)
    error = omitted / max(np.linalg.norm(wave), 1e-30)
    wave[:, [0, -1]] = 0
    wave[:, 1:] /= 1j * modes[1:]
    primitive = np.fft.irfft(wave, n=columns)
    for part, F in zip(parts, values, strict=True):
        x = part["rule"]["x"]
        s = np.sqrt(1 - x**2)
        t = np.clip((1 + x / L.EDGE) / 2, 0, 1)
        h, derivative = t**2 * (3 - 2 * t), 3 * t * (1 - t) / L.EDGE
        south = (F - h[:, None] * cumulative[:, None]) / s[:, None]
        east = -(s * derivative)[:, None] * primitive[:, None]
        yield np.stack((south, east)).reshape(2, len(F), -1).transpose(0, 2, 1), error


def graded_slopes(x, closed, degree, cap_degree, rim_slope):
    """Integrate cap stream slopes df/d(z²) in the FAC coordinate.

    Each call uses one complete footprint region. On a cap
    z = a t + (1-a) t² and x² = edge² + (1-edge²) z².
    The Gauss rows run from south to north. The edge values
    and the closed belt retain their original basis.
    """
    f, slope = L.primitives(x, closed, degree)
    zeros = np.zeros((len(x), 2 * cap_degree))
    f = np.column_stack((f[:, : degree + 1], zeros))
    slope = np.column_stack((slope[:, : degree + 1], zeros))
    if np.all(closed):
        return f, slope
    if np.any(closed) or len(x) < cap_degree + 3:
        raise ValueError("Use a complete cap with enough rows for the polynomial integral.")
    t, _ = G._unit_gauss(len(x))
    z, jac = A.cap_map(t, rim_slope)
    south = x[0] < 0
    order = slice(None, None, -1 if south else 1)
    expected = np.sqrt(L.EDGE**2 + (1 - L.EDGE**2) * z**2)
    if not np.allclose(x[order], -expected if south else expected, rtol=1e-12, atol=1e-14):
        raise ValueError("Inconsistent footprint and cap coordinates.")
    start = 1 + degree + (0 if south else cap_degree)
    block = slice(start, start + cap_degree)
    profiles = np.polynomial.legendre.legvander(2 * t - 1, cap_degree - 1)
    f[order, block] = G.cumulative_matrix(len(t)) @ ((z * jac)[:, None] * profiles)
    slope[order, block] = 2 * x[order, None] / (1 - L.EDGE**2) * profiles
    return f, slope


def stream_modes(x, closed, degree, *, cap_splines=0, cap_degree=None, rim_slope=1):
    """Specify the meridional factors of -J grad(s^a f exp(im phi)).

    Take a=1 for odd m, 2 for positive even m. This includes
    regular spherical polynomials without ill-conditioned high
    powers near a pole. Axisymmetric currents depend only on
    the slope. Drop one edge value to fix the constant gauge.
    """
    if cap_degree is None:
        f, slope = L.primitives(x, closed, degree, cap_splines=cap_splines)
    else:
        f, slope = graded_slopes(x, closed, degree, cap_degree, rim_slope)
    s = np.sqrt(1 - x[:, None] ** 2)
    z = x[:, None]
    south = [np.zeros_like(f[:, 1:])]
    east = [s * slope[:, 1:]]
    for a in (1, 2):
        south.append(s ** (a - 1) * f)
        east.append(s ** (a - 1) * (s**2 * slope - a * z * f))
    return south, east


def stream(south, east, rows, longitude, order):
    """Synthesize one block in m=0, cos m, sin m order."""
    columns = (2 * order + 1) * east[1].shape[1] - 1
    out = np.empty((2, rows.size, columns))
    start = east[0].shape[1]
    out[0, :, :start] = 0
    out[1, :, :start] = east[0][rows]
    for m in range(1, order + 1):
        a = 2 - m % 2
        v, w = m * south[a][rows], east[a][rows]
        c, s = np.cos(m * longitude)[:, None], np.sin(m * longitude)[:, None]
        end = start + v.shape[1]
        out[0, :, start:end] = -s * v
        out[1, :, start:end] = c * w
        out[0, :, end : end + v.shape[1]] = c * v
        out[1, :, end : end + v.shape[1]] = s * w
        start = end + v.shape[1]
    return out


def active(maximum, degree, order):
    """Select nested belt and cap polynomials for each phase."""
    indices = np.arange(1 + 3 * degree)
    for i in (1, 2):
        indices[1 + i * degree :] += maximum - degree
    return (indices + (1 + 3 * maximum) * np.arange(2 * order + 1)[:, None]).ravel()[1:] - 1


def chart(parts, lines, reference, degree, *, cap_splines=0, polar=False):
    """Yield the particular and free currents and a flux map."""
    labels, source, rim = G._pulled_back(parts, lines, *reference)
    for i, (part, label, (current, removed)) in enumerate(
        zip(parts, labels, particular(source, rim, polar=polar), strict=True)
    ):
        rule = label["rule"]
        x = rule["x"]
        closed = np.full(len(x), i in (1, 2))
        modes = stream_modes(x, closed, degree, cap_splines=cap_splines)
        J = footprint_jacobian(part["grid"], rule, L.EDGE)
        jac = (part["solid_angle"] / label["solid_angle"]).ravel()
        det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        if np.any(det <= 0):
            raise ArithmeticError("The footprint chart lost orientation.")
        error = abs(det / jac - 1)
        yield (
            current,
            modes,
            J / det,
            rule["longitude"],
            np.r_[removed, error.max(), np.sqrt(np.mean(error**2))],
        )


def footprints(items, rows, columns, free, slope):
    """Trace the lower currents and their reference coordinates."""
    field, base = fields(fixed_igrf=True)
    caps = A.reference_caps(base, items[:1], RI, RM, rows, columns, slope)
    reference = G.gap_shell_quadrature(base, items[:1], RI, RM, RI, caps, rows)
    traced = A.shell_rows(field, RM, 1, rows, columns, [RI], rim=True, slope=slope)
    parts, lines = next(
        A.quadratures(field, items, RI, RM, [RI], rows, rows, columns, cap_rows=traced)
    )
    B.compact(parts, lines, free, I.sheet_factor(field, columns))
    return parts, lines, reference


def lower_work(system, rows, columns, degree, order, *, free=None, slope=1):
    """Assemble both regional work forms and the magnetic projection."""
    if free is None:
        free = current_free_basis(system["net"])
    basis = system["basis"]
    parts, lines, reference = footprints(system["items"], rows, columns, free, slope)
    sections = zip(parts, chart(parts, lines, reference, degree), strict=True)
    return sheet_integrals(basis, free, sections, degree, order)


def sheet_fields(grid, field, area):
    """Return horizontal resistance in ohms and wind field in V/m."""
    B0 = field.reshape(3, -1)
    unit = B0 / np.linalg.norm(B0, axis=0)
    resistance = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
    samples = dict(field=B0, current=np.empty((2, 0, grid.size)), area=area)
    model = dict(
        order=1,
        latitude=90 - grid.theta,
        longitude=np.deg2rad(grid.phi),
        currents=samples,
        Q=np.empty((0, 0)),
    )
    wind, _ = O.neutral_wind(model, 100)
    return resistance, wind


def surface_samples(grid, chart, order, profiles, blocks):
    """Map the particular and free currents onto physical area."""
    current, modes, piola, phi, _ = chart
    if profiles is not None:
        # Keep both edge values, then the slopes of this region.
        # In the zonal stream the constant gauge is absent.
        modes = tuple(
            [component[0][:, profiles[1:] - 1], *(a[:, profiles] for a in component[1:])]
            for component in modes
        )
    for sl, smooth in blocks:
        row, col = divmod(np.arange(grid.size)[sl], len(phi))
        extra = stream(*modes, row, phi[col], order)
        if isinstance(current, Path):
            # The archive stores complete maps by current. Release
            # each mapped group after reading this patch of the sheet.
            count = np.load(current, mmap_mode="r").shape[0]
            local = np.empty((2, len(row), count))
            for first in range(0, count, 256):
                group = slice(first, first + 256)
                local[..., group] = np.load(current, mmap_mode="r")[group, :, sl].transpose(
                    1, 2, 0
                )
        else:
            local = current[:, sl]
        sheet = np.concatenate((local, extra), axis=2)
        K = np.einsum("abp,bpk->apk", piola[:, :, sl], sheet)
        yield sl, smooth, K


def sheet_integrals(
    basis,
    free,
    sections,
    degree,
    order,
    *,
    first=0,
    profiles=None,
    cap_degree=None,
    piece=0,
    pieces=1,
    initial=None,
):
    """Integrate the lower projection, power and wind, part by part."""
    nf = free.shape[1]
    width = 1 + degree + 2 * (degree if cap_degree is None else cap_degree)
    if profiles is not None:
        width = len(profiles)
    count = nf + width * (2 * order + 1) - 1
    if initial is None:
        D = np.zeros((count, count), order="F")
        force = np.zeros(count, complex)
        Q = None if basis is None else np.zeros((len(basis.n), count), order="F")
    else:
        D, force, Q = initial
        if D.shape != (count, count) or (basis is not None and Q.shape != (len(basis.n), count)):
            raise ValueError("The preceding integral uses different currents or harmonics.")
    # Regional integrations already separate the caps and belt.
    belt = np.zeros_like(D) if profiles is None else None
    if basis is not None:
        n = basis.n
        norm = RI**2 * 4 * np.pi * n * (n + 1) / (2 * n + 1)
    errors = []
    for i, (part, chart) in enumerate(sections, first):
        error = chart[-1]
        grid = part["grid"]
        area = RI**2 * part["solid_angle"].ravel()
        resistance, wind = sheet_fields(grid, part["field"], area)
        if basis is None:
            # In equilibrium all magnetic voltages vanish.
            blocks = ((slice(j, j + 96), None) for j in range(0, grid.size, 96))
        elif basis.max_order == basis.max_degree:
            batch = 192 if profiles is None else 96
            blocks = W.sheet_blocks(basis, grid, batch=batch)
            if pieces > 1:
                count_blocks = (grid.size + batch - 1) // batch
                blocks = islice(
                    blocks, piece * count_blocks // pieces, (piece + 1) * count_blocks // pieces
                )
        else:
            # The small dipole benchmark retains only two orders.
            blocks = [(slice(None), -basis.rhat_cross_gradient_array(grid, persist=False))]
        for sl, smooth, K in surface_samples(grid, chart, order, profiles, blocks):
            if smooth is not None:
                for v, sheet in zip(smooth, K, strict=True):
                    test = (v.T * area[sl]) / norm[:, None]
                    Q = dgemm(1.0, test, sheet.T, trans_b=1, beta=1.0, c=Q, overwrite_c=1)
            Rk = np.einsum("abp,bpk->apk", resistance[:, :, sl], K)
            for a, b, e in zip(K, Rk, wind[:, sl], strict=True):
                work = a.T * area[sl]
                # Accumulate K.T W R K directly in the work array.
                D = dgemm(1.0, work, b.T, trans_b=1, beta=1.0, c=D, overwrite_c=1)
                if belt is not None and i in (1, 2):
                    belt = dgemm(1.0, work, b.T, trans_b=1, beta=1.0, c=belt, overwrite_c=1)
                force -= work @ e
        errors.append(error)
        print(i, error, B.peak_mib(), flush=True)
    if Q is not None and len(free):
        combined = np.zeros((len(free) + len(Q), count))
        combined[: len(free), :nf] = free
        combined[len(free) :] = Q
        Q = combined
    return Q, D, belt, force, np.max(errors, axis=0)


def upper_state(system, fields):
    """Recover both traces and the inductive part of the upper field."""
    basis = system["basis"]
    n = basis.n
    items = system["items"]
    nf = len(items)
    magnetic = system["magnetic"]
    rate = fields * (1j * np.tile(R.OMEGA, fields.shape[1] // 2))
    P = magnetic["P_outer"].T @ rate
    br = (n * (n + 1) / RM)[:, None] * P
    psi = -cho_solve(cho_factor(system["K"]), system["flux"] @ br) / T.IMPEDANCE**2
    return dict(
        upper=P,
        lower=magnetic["P_inner"].T @ rate,
        phi=system["phi"] @ fields[:nf],
        psi=psi,
        rate=rate,
        wind=fields,
        basis=basis,
        items=items,
        source=np.stack([rate[:nf].T @ block for block in magnetic["sources"]]),
        rotation=magnetic["P_upper_sheet"].T @ rate[:nf],
        incident=np.zeros_like(P),
    )


def magnetic_basis(count):
    """Recover a complete mean-free basis from the archive width."""
    degree = int(np.sqrt(1 + count) - 1)
    if degree < 1 or degree * (degree + 2) != count:
        raise ValueError("Require a complete magnetic harmonic basis.")
    return SHBasis(degree, degree)


def open_magnetic_terms(base, n, active):
    """Combine shell and lower terms before upper closure."""
    # The older operator archives retain traces through degree
    # 24. A graded run stores only the computed harmonics.
    with np.load(base / "traces.npz") as traces:
        count = traces["outer"].shape[1]
    full = magnetic_basis(count)
    if full.max_degree < n:
        raise ValueError("The requested harmonics exceed the archive degree.")
    basis = SHBasis(n, n)
    nf = len(active)
    keep = np.flatnonzero(full.n <= n)
    if not (np.array_equal(full.n[keep], basis.n) and np.array_equal(full.m[keep], basis.m)):
        raise ArithmeticError("Inconsistent harmonic order.")
    # Reuse the degree-by-degree magnetic integrals. A lower
    # rotated harmonic has the following two surface values of P.
    ell = basis.n
    norm = 4 * np.pi / (2 * ell + 1)
    weight = RI**2 * norm * ell * (ell + 1)
    low = MU0 * RI / (2 * ell + 1)
    high = low * (RI / RM) ** (ell + 1)
    size = nf + len(keep)
    inner = np.zeros((size, len(keep)))
    outer = np.zeros_like(inner)
    with np.load(base / "traces.npz") as traces:
        inner[:nf] = traces["inner"][np.ix_(active, keep)]
        outer[:nf] = traces["outer"][np.ix_(active, keep)]
    k = np.arange(len(keep))
    inner[nf + k, k] = low
    outer[nf + k, k] = high
    H = np.zeros((size, size))
    H[:nf, :nf] = np.load(base / f"magnetic-{n}.npy")[np.ix_(active, active)]
    H[:nf, nf:] = inner[:nf] * weight
    H[nf:, :nf] = H[:nf, nf:].T
    H[nf + k, nf + k] = low * weight

    return keep, H, inner, outer


def closed_magnetic_terms(base, n, active, load_file):
    """Combine shell integrals, lower harmonics and upper sheet work."""
    keep, H, inner, outer = open_magnetic_terms(base, n, active)
    nf = len(active)
    ell = SHBasis(n, n).n
    norm = 4 * np.pi / (2 * ell + 1)
    with np.load(load_file) as data:
        net = data["net"][active]
        moments = np.zeros_like(outer)
        moments[:nf] = data["moment"][np.ix_(active, keep)]
    added, delta = G.gap_upper_sheet_work(ell, norm, outer, moments, RM)
    H += added
    inner += delta * (RI / RM) ** ell
    outer += delta

    return keep, net, H, inner, outer, delta


def magnetic_terms(base, n, active, load_file):
    """Include the upper voltage and loss operators for wind solves."""
    keep, net, H, inner, outer, delta = closed_magnetic_terms(base, n, active, load_file)
    with np.load(load_file) as data:
        K = data["K"]
        phi = data["phi"][:, active]
        flux = data["flux"][:, keep]
    load = (K @ phi).T @ phi
    return keep, net, K, phi, flux, load, H, inner, outer, delta


def prepare(folder, archive, n, m, p, c, profiles):
    """Isolate the large magnetic shell arrays from the work solve."""
    folder.mkdir(parents=True)
    base = archive / "r24"
    items = gap_current_items(m, c, p)
    available = gap_current_items(*profiles)
    active = np.array([available.index(i) for i in items])
    basis = SHBasis(n, n)
    nf = len(items)
    load_file = base / "load-44-8-64-64.npz"
    keep, net, K, phi, flux, load, H, inner, outer, delta = magnetic_terms(
        base, n, active, load_file
    )

    # Use exactly the same smooth control before changing the sheet.
    index = np.r_[active, len(available) + keep]
    with np.load(base / "ground-24.npz") as data:
        ion = data["ion"][np.ix_(index, index)]
        closed = data["closed"][np.ix_(index, index)]
        wind = data["wind"][index]
    system = dict(items=items, net=net, basis=basis, magnetic=dict(H=H))
    Q = C.circuits(system, m, p, c)
    D = Q.T @ ion @ Q + Q[:nf].T @ load @ Q[:nf]
    y, _ = L.solve(Q.T @ H @ Q, D, Q.T @ wind)
    field = Q @ y
    work = np.column_stack(
        (
            C.power(field, closed),
            C.power(field, ion),
            C.power(field[:nf], load),
            (wind.conj() @ field).real,
        )
    )
    np.savez(folder / "smooth", wind=field, work=0.5e-6 * work)
    np.savez(folder / "work", settings=[n, m, p, c], profiles=profiles, net=net, load=load, H=H)
    # Only the voltage observer needs the individual shells.
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    sources = np.empty((len(rule["radius"]), nf, len(keep)))
    for j, block in enumerate(sources):
        block[:] = np.load(base / f"source-{j}.npy", mmap_mode="r")[np.ix_(active, keep)]
    np.savez(
        folder / "voltage",
        phi=phi,
        K=K,
        flux=flux,
        P_inner=inner,
        P_outer=outer,
        P_upper_sheet=delta[:nf],
        sources=sources,
    )


def assemble(folder, rows, columns, cases):
    """Integrate the lower work before allocating the complex solve."""
    with np.load(folder / "work.npz") as saved:
        n, m, p, c = map(int, saved["settings"])
        system = dict(basis=SHBasis(n, n), items=gap_current_items(m, c, p), net=saved["net"])
    degree, order = np.max(cases, axis=0).tolist()
    Q, D, belt, force, errors = lower_work(system, rows, columns, degree, order)
    np.savez(
        folder / "sheet",
        quadrature=[rows, columns],
        cases=cases,
        Q=Q,
        D=D,
        belt=belt,
        force=force,
        errors=errors,
    )


def compute(folder):
    """Compare nested stream spaces at one magnetic resolution."""
    with np.load(folder / "work.npz") as saved:
        system = dict(saved)
    n, m, p, c = map(int, system["settings"])
    system.update(basis=SHBasis(n, n), items=gap_current_items(m, c, p))
    with np.load(folder / "sheet.npz") as sheet:
        rows, columns = map(int, sheet["quadrature"])
        cases = sheet["cases"]
        Q, D, belt, force, errors = [sheet[key] for key in ("Q", "D", "belt", "force", "errors")]
    degree, order = np.max(cases, axis=0).tolist()
    runs = []
    results = []
    streams = []
    nf = len(system["items"]) - 1
    load = Q[: nf + 1, :nf].T @ system["load"] @ Q[: nf + 1, :nf]
    for d, k in cases.tolist():
        idx = active(degree, d, k)
        select = np.r_[np.arange(nf), nf + idx]
        q = Q[:, select]
        H = q.T @ system["H"] @ q
        A = D[np.ix_(select, select)]
        A[:nf, :nf] += load
        f = force[select]
        y, residual = L.solve(H, A, f)
        current = np.zeros((len(Q.T), 2), complex)
        current[select] = y
        projected = q @ y
        results.append(projected)
        streams.append(current[nf:])
        closed = 0.5e-6 * C.power(current, belt)
        total = 0.5e-6 * C.power(current, D)
        passive = 0.5e-6 * C.power(y[:nf], load)
        supplied = 0.5e-6 * (f.conj() @ y).real
        balance = max(abs(total + passive - supplied) / supplied)
        runs.append(
            dict(
                kind="free",
                degree=d,
                order=k,
                closed_MW=closed.tolist(),
                sheet_MW=total.tolist(),
                load_MW=passive.tolist(),
                balance=float(balance),
                residual=residual,
            )
        )
        print(d, k, closed, total, residual, balance, B.peak_mib(), flush=True)
    report = dict(
        n=n,
        m=m,
        p=p,
        c=c,
        rows=rows,
        columns=columns,
        degree=degree,
        order=order,
        chart_error=errors.tolist(),
        runs=runs,
    )
    del D, Q, belt, H, A
    with np.load(folder / "voltage.npz") as saved:
        system.update(magnetic=saved, **{key: saved[key] for key in ("K", "phi", "flux")})
        data = upper_state(system, np.hstack(results))
    L.save_paths(folder, data, m, c, p, 24, 20)
    np.savez(
        folder / "solved",
        stream=np.hstack(streams),
        **{key: data[key] for key in ("lower", "upper", "phi", "psi", "wind", "incident")},
    )
    (folder / "solution.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


def limits(folder, archive):
    """Compare the two upper radial fields at identical longitudes."""
    report = json.loads((folder / "solution.json").read_text())
    n, m, p, c = [report[k] for k in ("n", "m", "p", "c")]
    items = gap_current_items(m, c, p)
    with np.load(folder / "work.npz") as saved:
        available = gap_current_items(*map(int, saved["profiles"]))
    take = [available.index(i) for i in items]
    with np.load(archive / "r24" / "top-64-64.npz") as saved:
        top = dict(saved)
    for k in ("jr", "sheet_current"):
        top[k] = top[k][take]
    with np.load(folder / "smooth.npz") as smooth, np.load(folder / "solved.npz") as free:
        states = np.hstack((smooth["wind"], free["wind"]))
        work = smooth["work"]
    with np.load(folder / "voltage.npz") as saved:
        system = dict(
            magnetic=saved,
            basis=SHBasis(n, n),
            items=items,
            **{key: saved[key] for key in ("K", "phi", "flux")},
        )
        data = upper_state(system, states)
    coefficients = np.vstack((data["phi"].T, data["psi"].T))
    values = I.radial_limits(top, states[: len(items)].T, coefficients, 44, 8, 64, 64)
    terms = values["terms"]
    total = terms.sum(axis=1)
    difference = I.rms(values["other"] - terms[:, :, None]).max(axis=(1, 2, 3))
    flux = I.rms(values["jump"]) / I.rms(values["flux"]).max(axis=1)
    runs = []
    for i in range(0, len(total), 2):
        section = slice(i, i + 2)
        runs.append(
            dict(
                jump_mVm=I.rms(total[section, 1] - total[section, 0]).tolist(),
                amplitude_mVm=I.rms(total[section]).tolist(),
                terms_mVm=I.rms(terms[section]).tolist(),
                disagreement_mVm=difference[section].tolist(),
                flux_residual=flux[section].tolist(),
            )
        )
        print(i // 2, runs[-1]["jump_mVm"], runs[-1]["disagreement_mVm"])
    result = dict(smooth_MW=work.tolist(), runs=runs)
    (folder / "limits.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def observe(folder, rows, columns, steps=2, starts=8, joined=False):
    """Evaluate direct and detour voltages off the solve grid."""
    report = json.loads((folder / "solution.json").read_text())
    n, m, p, c, degree, order = [report[k] for k in ("n", "m", "p", "c", "degree", "order")]
    with np.load(folder / "solved.npz") as d:
        data = dict(d)
    field, base = fields(fixed_igrf=True)
    basis = SHBasis(n, n)
    data["items"] = gap_current_items(m, c, p)

    def sheet(parts, lines, reference):
        pieces = []
        charts = chart(parts, lines, reference, degree, cap_splines=report.get("cap_splines", 0))
        for current, modes, piola, phi, _ in charts:
            a, b = np.split(current, 2, axis=2)
            K = a + 1j * b
            for start in range(0, K.shape[1], 192):
                sl = slice(start, start + 192)
                row, col = divmod(np.arange(K.shape[1])[sl], columns)
                K[:, sl] += stream(*modes, row, phi[col], order) @ data["stream"]
            pieces.append(np.einsum("abp,bpk->apk", piola, K))
        return np.concatenate(pieces, axis=1)

    bottom, detour, seam, raw = B.lower(
        field, base, basis, data, rows, columns, sheet=sheet, steps=steps, starts=starts
    )
    load_order, load_degree = report.get("loads", (8, 44))
    top, ideal, work = B.upper(
        field,
        base,
        basis,
        data,
        rows,
        columns,
        order=load_order,
        degree=load_degree,
        steps=steps,
        starts=starts,
        joined=joined,
    )
    prefix = {2: "arcs", 1: "eighths", 0.5: "sixteenths"}[steps]
    np.savez(
        folder / f"{prefix}-{rows}-{columns}",
        bottom=bottom,
        detour=detour,
        seam=seam,
        raw=raw,
        top=top,
        ideal=ideal,
        work=work,
    )
    print("trace", np.sqrt(np.mean(abs(seam[:, 1]) ** 2, axis=2)), B.peak_mib(), flush=True)


if __name__ == "__main__":
    stage, root, *args = sys.argv[1:]
    folder = Path(root) / "igrf"
    if stage == "prepare":
        prepare(folder, Path(args[0]), *map(int, args[1:5]), tuple(map(int, args[5:])))
    elif stage == "assemble":
        assemble(folder, *map(int, args[:2]), np.array(args[2:], int).reshape(-1, 2))
    elif stage == "solve":
        compute(folder)
    elif stage == "limits":
        limits(folder, Path(args[0]))
    elif stage in ("arcs", "joined"):
        observe(folder, *map(int, args), joined=stage == "joined")
    else:
        raise ValueError(stage)
