"""Test Faraday voltages on adjacent magnetic meridians.

Each ribbon joins lines separated by 90 degrees in apex longitude.
The two surface arcs follow a common apex height. Keep the toroidal
and poloidal vector potentials separate, and integrate the electric
field on both spheres, including the non-gradient upper term.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M, MU0
from scipy.interpolate import BarycentricInterpolator

from experiments.gap_native import apex_shells as A
from experiments.gap_native import common_trace as T
from experiments.gap_native import current_convergence as C
from experiments.gap_native import operators as O
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import rim_igrf as I
from experiments.gap_native import row_work
from experiments.gap_native import sheet_work as W
from experiments.gap_native.grazing_overlap import potential_derivative
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_voltage as V
from pynamit.simulation.electrodynamics.gap_alfven import gap_grazing_gradient, gap_upper_boundary
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items
from pynamit.simulation.electrodynamics.ionospheric_closure import perpendicular_resistance_tensor

CAP = np.array([0.0, 0.06, 0.42])
CLOSED = np.array([0.5, 0.98])


def states(folder):
    """Collect columns by nested level, then by excitation."""
    keep = []
    cases = json.loads((folder / "nested.json").read_text())["runs"]
    for case in cases:
        degree = case["label"]
        with np.load(folder / f"responses-{degree}.npz") as data:
            keep.append(dict(data))
    values = {k: np.hstack([d[k] for d in keep]) for k in keep[0]}
    values["phi"] = np.hstack([np.pad(d["phi"], ((0, 0), (0, 4))) for d in keep])
    last = cases[-1]
    values["items"] = gap_current_items(last["order"], last["closed"], last["cap"])
    return values


def gradient_rotation(basis, grid, amplitudes):
    """Apply -n cross grad_Omega to every harmonic column."""
    if basis.max_degree == basis.max_order:
        out = np.empty((2, amplitudes.shape[1], grid.size), complex)
        for take, rot in W.sheet_blocks(basis, grid, batch=256):
            out[:, :, take] = (rot @ amplitudes).transpose(0, 2, 1)
        return out
    rot = basis.rhat_cross_gradient_array(grid, persist=False)
    return -(rot @ amplitudes).transpose(0, 2, 1)


def tangent(grid, columns, radius):
    """Return south and east metres per radian of label longitude."""
    position = G._shell_vectors(grid)
    p = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    south = np.cross(east, position)
    modes = np.fft.fftfreq(columns, 1 / columns)
    coefficients = np.fft.fft(position.reshape(-1, columns, 3), axis=1)
    direction = np.fft.ifft(coefficients * (1j * modes[:, None]), axis=1).real.reshape(-1, 3)
    return radius * np.stack([(v * direction).sum(axis=1) for v in (south, east)])


def arc(voltage, columns, steps=2, starts=8):
    """Integrate in eighths of a turn from equally spaced starts."""
    if steps * starts % 8 or starts < 8 or starts % 8 or columns % starts:
        raise ValueError("The longitude grid must resolve all starts and eighth turns.")
    modes = np.fft.fftfreq(columns, 1 / columns)
    angle = steps * np.pi / 4
    primitive = angle * np.sinc(modes * steps / 8) * np.exp(0.5j * modes * angle)
    rows = voltage.reshape(*voltage.shape[:-1], -1, columns)
    value = np.fft.ifft(np.fft.fft(rows) * primitive)
    return value[..., :: columns // starts]


def sample(values, nodes, target):
    """Interpolate each leg separately, including one-sided limits."""
    samples = []
    for x in target:
        near = np.sort(np.argsort(abs(nodes - x))[:12])
        rule = BarycentricInterpolator(nodes[near], values[..., near, :], axis=-2, rng=0)
        samples.append(rule(float(x)))
    return np.stack(samples, axis=-2)


def upper_arc(values, tau):
    """Interpolate high-order fields including the polar factor.

    Opposite arcs differ by pi in label longitude. Their odd
    part vanishes like sqrt(1 - tau**2) at the pole. Factoring
    this out lets all Gauss rows resolve the 44 load modes.
    """
    opposite = np.roll(values, values.shape[-1] // 2, axis=-1)
    even = (values + opposite) / 2
    odd = (values - opposite) / (2 * np.sqrt(1 - tau**2)[:, None])
    a = BarycentricInterpolator(tau, even, axis=-2, rng=0)
    b = BarycentricInterpolator(tau, odd, axis=-2, rng=0)
    return a(CAP) + np.sqrt(1 - CAP**2)[:, None] * b(CAP)


def footprint_arc(values, tau, width, degree):
    """Estimate the two near-edge arcs on one open cap.

    Differentiating a potential on the lower cap divides a
    label derivative by a factor proportional to tau. Fit the
    arc in tau with residual weighted by that factor to avoid
    extrapolating the amplified errors of the first two rows.
    The two observers vary both width and polynomial degree.
    No jump or magnetic information enters this estimate.
    """
    use = tau < width
    weight = tau[use]
    modes = np.polynomial.legendre.legvander(2 * weight / width - 1, degree)
    targets = np.polynomial.legendre.legvander(2 * CAP[:2] / width - 1, degree)
    rows = np.linalg.lstsq((weight[:, None] * modes).T, targets.T, rcond=None)[0].T
    return (rows * weight) @ values[..., use, :]


def compact(parts, lines, coefficients, profile):
    """Contract the source measures before solving for the field."""
    for part in parts:
        jr = part["jr"]
        part["jr"] = (coefficients.T @ jr.reshape(len(jr), -1)).reshape(-1, *jr.shape[1:])
    for line in lines:
        line["current"] = (coefficients.T @ line["current"]) * profile


def traced_sources(field, items, shell, radius, columns, coefficients, profile):
    """Contract the active area and line currents of each region."""
    parts, lines = shell
    for region, part in zip(C.REGIONS[:4], parts, strict=True):
        active, density = C.active_current(field, items, region, radius, part, columns)
        current = coefficients[active].T @ density
        part["jr"] = current.reshape(-1, *part["solid_angle"].shape)
    longitude = np.arange(columns) * (360.0 / columns)
    for (_, name), line in zip(C.REGIONS[4:], lines, strict=True):
        line["current"] = (
            coefficients.T @ G.sheet_current_matrix(items, longitude, name).T
        ) * profile


def meridian(grid, rule, fields, nodes, target, columns, steps, starts):
    """Integrate along a meridian of the footprint chart.

    Use the Cartesian tangent, then project into model south and
    east. The label t increases from zero to one on each part,
    towards the pole, on both legs. Only integrate to the listed
    target heights, keeping all cap arcs away from the poles.
    """
    position = G._shell_vectors(grid)
    derivative, _ = G._label_gradient(position.T.reshape(3, -1, columns), rule)
    scale = rule["sign"] * rule["tau_max"] * rule["dx"] / np.sqrt(1 - rule["x"] ** 2)
    direction = RI * (derivative * scale[:, None]).reshape(3, -1).T
    p = np.deg2rad(grid.phi)
    east = np.column_stack((-np.sin(p), np.cos(p), np.zeros_like(p)))
    south = np.cross(east, position)
    ds = np.stack([(v * direction).sum(axis=1) for v in (south, east)])
    value = np.einsum("iajp,ap->ijp", fields, ds).reshape(2, fields.shape[2], len(nodes), columns)
    difference = (value - np.roll(value, -int(columns * steps / 8), axis=-1))[
        ..., :: columns // starts
    ]
    x, w = np.polynomial.legendre.leggauss(len(nodes))
    # The endpoint x=1 is regular on a closed part. In the
    # cap interior interpolate locally before integrating.
    if target[-1] == 1:
        if nodes[0] > nodes[-1]:
            difference = difference[..., ::-1, :]
        return (G._cumulative_rows(len(nodes), 2 * target - 1) / 2) @ difference
    values = []
    for end in target:
        if end == 0:
            values.append(np.zeros_like(difference[..., 0, :]))
        else:
            quad = sample(difference, nodes, (1 + x) * end / 2)
            values.append((w * end / 2) @ quad)
    return np.stack(values, axis=2)


def lower(field, base, basis, data, rows, columns, *, sheet=None, steps=2, starts=8):
    """Integrate Ohm's law and dA/dt on each footprint arc.

    An independent sheet may supply local values (south, east)
    at all the points, or evaluate them on the traced parts.
    Otherwise recover the closure and smooth rotational current.
    """
    traced = base is not None
    items = data["items"]
    caps = G.gap_cap_footprints(
        base if traced else field, items[:1] if traced else items, RI, RM, rows, columns
    )
    reference = G.gap_shell_quadrature(
        base if traced else field, items[:1] if traced else items, RI, RM, RI, caps, rows
    )
    nf = len(items)
    fac = data["wind"][:nf]
    real = np.column_stack((fac.real, fac.imag))
    if traced:
        parts, lines = next(A.quadratures(field, items[:1], RI, RM, [RI], rows, rows, columns))
        traced_sources(
            field, items, (parts, lines), RI, columns, real, I.sheet_factor(field, columns)
        )
    else:
        parts, lines = reference
        compact(parts, lines, real, 1.0)
    if sheet is None:
        if traced:
            x, q = G._shell_points(parts, lines, RI)
            u, _ = G._shell_points(*reference, RI)
            correction = row_work.correction(x, u, q, columns)
            K = G.gap_closure_sheet_by_subtraction(
                parts, lines, *reference, RI, "inner", correction=correction
            )
        else:
            K = G.gap_closure_sheet(parts, lines, RI, "inner")
    elif callable(sheet):
        sheet = sheet(parts, lines, reference)
    n = basis.n
    P = data["lower"] + (RI * (RI / RM) ** (n - 1) / (n * (n + 1)))[:, None] * data["incident"]
    height = RI + (RM - RI) * np.r_[CLOSED, 1.0]
    shift = field.apex.RE * 1e3 - EARTH_RADIUS_M if traced else 0.0
    target = np.sqrt((height - RI) / (height + shift) * (RM + shift) / (RM - RI))
    result, paths, origin, raw = [], [], [], []
    offset = 0
    for i, part in enumerate(parts):
        grid = part["grid"]
        field_I = part["field"].reshape(3, -1)
        unit = field_I / np.linalg.norm(field_I, axis=0)
        resistance = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
        if sheet is None:
            closure = K[i].reshape(2, len(real.T), -1)
            a, b = np.split(closure, 2, axis=1)
            current = a + 1j * b + gradient_rotation(basis, grid, data["wind"][nf:])
        else:
            current = sheet[:, offset : offset + grid.size].transpose(0, 2, 1)
            offset += grid.size
        source = dict(field=field_I, current=np.empty((2, 0, grid.size)), area=np.ones(grid.size))
        model = dict(
            order=1,
            latitude=90 - grid.theta,
            longitude=np.deg2rad(grid.phi),
            currents=source,
            Q=np.empty((0, 0)),
        )
        emf, _ = O.neutral_wind(model, 100)
        E = np.zeros((2, P.shape[1], grid.size), complex)
        wind = data.get(
            "wind_columns",
            np.ones(E.shape[1], bool)
            if fac.shape[1] == E.shape[1]
            else np.arange(E.shape[1]) % 6 < 2,
        )
        E[:, wind] = np.einsum("abp,bjp->ajp", resistance, current) + emf[:, None, :]
        induced = gradient_rotation(basis, grid, P)
        ds = tangent(grid, columns, RI)
        voltage = arc(
            np.einsum("iapj,aj->ipj", np.stack((E, induced)), ds), columns, steps, starts
        )
        tau = (1 + np.polynomial.legendre.leggauss(rows)[0]) / 2
        if i < 2:
            tau = tau[::-1]
        targets = CAP if i in (0, 3) else target
        measured = sample(voltage, tau, targets)
        if i in (0, 3):
            raw.append(measured[0].copy())
            if traced and sheet is None:
                window = (0.12, 4) if rows == 56 else (0.16, 5)
                measured[0, :, :2] = footprint_arc(voltage[0], tau, *window)
        result.append(measured)
        paths.append(
            meridian(
                grid,
                reference[0][i]["rule"],
                np.stack((E, induced)),
                tau,
                targets,
                columns,
                steps,
                starts,
            )
        )
        if i in (1, 2):
            origin.append(sample(voltage, tau, [0.0]))
    # Each closed ribbon traverses the north arc in increasing
    # longitude and returns along the south arc. A cap leg starts
    # on the lower boundary and crosses the upper sphere.
    direct = np.concatenate((result[2] - result[1], -result[0], -result[3]), axis=2)
    equator = (origin[0] + origin[1]) / 2
    alternate = np.concatenate(
        (
            paths[1] - paths[2],
            paths[1][:, :, -1:] + paths[0] - equator,
            paths[2][:, :, -1:] + paths[3] - equator,
        ),
        axis=2,
    )
    # For finitely many smooth equivalent modes the only jump
    # in K_I is normal to the footprint. Compare its predicted
    # voltage with the difference between the two actual arcs.
    seam = []
    for d, cap, band, line in ((-1, 0, 1, lines[0]), (1, 3, 2, lines[1])):
        unit = line["field"] / np.linalg.norm(line["field"], axis=0)
        resistance = np.asarray(perpendicular_resistance_tensor(5 / 89, 8 / 89, unit))[1:, 1:]
        direction = tangent(line["grid"], columns, RI)
        direction /= np.linalg.norm(direction, axis=0)
        normal = d * T.rotate(direction)
        cross = np.einsum("ap,abp,bp->p", direction, resistance, normal)
        a, b = np.split(line["current"], 2)
        predicted = arc(-(a + 1j * b) * cross, columns, steps, starts)[:, 0]
        observed = result[cap][0, wind, 0] - result[band][0, wind, -1]
        seam.append(np.stack((predicted, observed)))
    return direct, alternate, np.stack(seam), -np.concatenate(raw, axis=1)


def upper(
    field, base, basis, data, rows, columns, *, order, degree=44, steps=2, starts=8, joined=False
):
    """Reconstruct the full upper electric and magnetic voltage."""
    traced = base is not None
    items = data["items"]
    if traced:
        top = A.upper_crossings(field, items[:1], RI, RM, rows, columns)
        if joined:
            top["gradient_map"] = gap_grazing_gradient(top, columns)
    else:
        top = gap_upper_boundary(field, items[:1], RI, RM, cap_count=rows, longitude_count=columns)
    grid = top["grid"]
    b = top["field"] / np.linalg.norm(top["field"], axis=0)
    ds = tangent(grid, columns, RM)
    P = data["upper"]
    magnetic = gradient_rotation(basis, grid, P)
    ncases = P.shape[1]
    potential = np.zeros((ncases, grid.size), complex)
    rotation = np.zeros_like(potential)
    ideal = np.zeros(ncases)
    work = np.zeros(ncases)
    areas = top["area"]
    for start in range(0, grid.size, 256):
        sl = slice(start, start + 256)
        values = []
        for g in top["gradient_map"]:
            gradient = potential_derivative(
                top["tau"][sl], top["branch"][sl], top["longitude"][sl], g[:, sl], order, degree
            )
            values.append(gradient.T)
        gradient = np.stack(values)
        load = data["phi"].T @ gradient
        stream = data["psi"].T @ gradient
        E, radial, K, _ = T.total_field(b[:, None, sl], load, stream)
        projection = (E * b[1:, None, sl]).sum(axis=0) + b[0, sl] * radial
        ideal = np.maximum(ideal, np.max(abs(projection), axis=1))
        work += np.sum(K.conj() * E, axis=0).real @ areas[sl]
        potential[:, sl] = (load * ds[:, None, sl]).sum(axis=0)
        rotation[:, sl] = ((E - load) * ds[:, None, sl]).sum(axis=0)
    induced = (magnetic * ds[:, None, :]).sum(axis=0)
    values = arc(np.stack((potential, rotation, induced)), columns, steps, starts)
    tau = top["tau"][::columns]
    voltage = []
    for side, sl in ((-1, slice(0, rows)), (1, slice(rows, None))):
        local = upper_arc(values[..., sl, :], tau[sl])
        longitude = np.arange(starts) * (2 * np.pi / starts)
        for j in (1, 2) if data["wind"].shape[1] < ncases else ():
            g = 1000 * O.compatible_pattern(side * CAP[:, None], longitude, j)
            switches = (
                data["switch_columns"][:, j - 1]
                if "switch_columns" in data
                else slice(3 + j, None, 6)
            )
            local[0, switches] += g - np.roll(g, -int(steps * starts / 8), axis=-1)
        voltage.append(local)
    return np.concatenate(voltage, axis=2), ideal, work


def surfaces(root, geometry, rows, columns):
    """Save the three surface contributions and their signs."""
    folder = root / geometry
    state = states(folder)
    basis = SHBasis(16, 16 if geometry in ("igrf", "igrf_order") else 2)
    field, base = (
        fields(fixed_igrf=True) if geometry in ("igrf", "igrf_order") else (R.FIELD, None)
    )
    bottom, detour, seam, raw = lower(field, base, basis, state, rows, columns)
    top, ideal, work = upper(
        field, base, basis, state, rows, columns, order=8 if base is not None else 2
    )
    np.savez(
        folder / f"arcs-{rows}-{columns}",
        bottom=bottom,
        raw=raw,
        seam=seam,
        detour=detour,
        top=top,
        ideal=ideal,
        work=work,
    )
    print(geometry, rows, columns, np.max(ideal), peak_mib())


def project_toroidal(
    shell, reference, r, coefficients, profile, tau, x, closed, points, columns, *, traced=None
):
    """Evaluate mu_0 r^2 chi with both line and area sources."""
    parts, lines = shell
    if traced is None:
        compact(parts, lines, coefficients, profile)
    else:
        traced_sources(*traced, shell, r, columns, coefficients, profile)
    if reference is None:
        pulled, rim = parts, lines
    else:
        _, pulled, rim = G._pulled_back(parts, lines, *reference)
    sign = np.array([-1, 1])[:, None]
    cosine = sign * x
    longitudes = np.arange(columns) * (360 / columns)
    ids = [1, 2] if closed else [0, 3]
    coeff = np.zeros((2, len(x), columns, coefficients.shape[1]))
    for m in range(G._product_structure(pulled, rim) + 1):
        passes = G._green_passes(pulled, rim, r, m)
        phase = np.exp(1j * m * np.deg2rad(longitudes))
        for j, index in enumerate(ids):
            for k, t in enumerate(tau):
                value = G._green_at(pulled, passes, m, index, t, cosine[j, k])
                coeff[j, k] += (1 if m == 0 else 2) * np.real(phase[:, None] * value)
    if reference is not None:
        v, q = G._shell_points(parts, lines, r)
        u, _ = G._shell_points(*reference, r)
        actual = np.vstack([G._shell_vectors(grid) for grid in points])
        labels = np.repeat(np.rad2deg(np.arcsin(cosine.ravel())), columns)
        grid, _ = G._shell_crossings(R.FIELD, labels, np.tile(longitudes, cosine.size), r)
        target = G._shell_vectors(grid)
        correction = row_work.correction(v, u, q, columns, targets=(actual, target))
        coeff += correction.reshape(coeff.shape)
    a, b = np.split(coeff, 2, axis=-1)
    return MU0 * r**2 * np.moveaxis(a + 1j * b, -1, 0)


def line_voltage(root, geometry, level, rows, columns, nodes, batch, *, state=None, starts=8):
    """Integrate each leg outwards in r, regularizing the apex.

    Use r = top - (top - R_I) z^2 and the same z rule for each
    line family. The upper-connected paths all share one set of
    shells. Integrate separately to the two lower closed apexes.
    """
    folder = root / geometry
    traced = geometry in ("igrf", "igrf_order")
    field, base = fields(fixed_igrf=True) if traced else (R.FIELD, None)
    basis = SHBasis(16, 16 if traced else 2) if state is None else state["basis"]
    n = basis.n
    closed = level < len(CLOSED)
    top = RI + (RM - RI) * CLOSED[level] if closed else RM
    shift = field.apex.RE * 1e3 - EARTH_RADIUS_M if traced else 0.0
    apex = np.array([top]) if closed else top + (RM + shift) * CAP**2 / (1 - CAP**2)
    tag = f"paths-{level}-{rows}-{columns}-{nodes}"
    indices = [k for k in range(nodes) if not (folder / f"{tag}-{k}.npz").exists()][:batch]
    if not indices:
        return
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = (1 + x[indices]) / 2
    dr = (top - RI) * z * w[indices]
    radii = top - (top - RI) * z**2
    if state is None:
        state = states(folder)
    items = state["items"]
    rate = state["rate"]
    fac = rate[: len(items)]
    coeff = np.column_stack((fac.real, fac.imag))
    space = dict(
        sources=state["source"],
        radial_rule=state["rule"]
        if "rule" in state
        else G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20),
        degree=n,
        P_upper_sheet=state["rotation"].T,
    )
    # _poloidal_scalar stores real arrays for circuit columns.
    real = dict(space, sources=space["sources"].real, P_upper_sheet=space["P_upper_sheet"].real)
    imag = dict(space, sources=space["sources"].imag, P_upper_sheet=space["P_upper_sheet"].imag)
    P = V._poloidal_scalar(real, radii, RM) + 1j * V._poloidal_scalar(imag, radii, RM)
    P += ((MU0 * RI / (2 * n + 1)) * (RI / radii[:, None]) ** (n + 1))[:, None, :] * rate[
        len(items) :
    ].T
    P += ((RM / (n * (n + 1))) * (radii[:, None] / RM) ** n)[:, None, :] * state["incident"].T
    angles = np.tile(np.arange(columns) * (360 / columns), len(apex))
    caps = G.gap_cap_footprints(
        base if traced else field, items[:1] if traced else items, RI, RM, rows, columns
    )
    band = rows * 3 // 4
    profile = 1.0
    if traced:
        xyz, _ = A.apex_surface(field, np.repeat(apex, columns), angles)
        points = A.descending_crossings(field, xyz, radii)
        stream = A.quadratures(field, items[:1], RI, RM, radii, rows, band, columns)
        profile = I.sheet_factor(field, columns)
    for i, (k, r) in enumerate(zip(indices, radii, strict=True)):
        reference = G.gap_shell_quadrature(
            base if traced else field, items[:1] if traced else items, RI, RM, r, caps, band
        )
        if closed:
            fraction = np.sqrt((apex - r) / (apex + shift) * (RM + shift) / (RM - r))
            tau = fraction * reference[0][1]["rule"]["tau_max"]
            cosine = tau
        else:
            tau = CAP
            cosine = np.sqrt(1 - r / RM * (1 - CAP**2))
        if traced:
            pair = next(points)
            shell = next(stream)
        else:
            pair = [
                G._shell_crossings(
                    field, d * np.repeat(np.rad2deg(np.arcsin(cosine)), columns), angles, r
                )[0]
                for d in (-1, 1)
            ]
            shell = reference
            reference = None
        tor = project_toroidal(
            shell,
            reference,
            r,
            coeff,
            profile,
            tau,
            cosine,
            closed,
            pair,
            columns,
            traced=(field, items) if traced else None,
        )
        pol = np.empty_like(tor)
        for j, grid in enumerate(pair):
            B = field.evaluate(grid, r)
            horizontal = gradient_rotation(basis, grid, P[i].T)
            pol[:, j] = np.sum((B[1:] / B[0])[:, None] * horizontal, axis=0).reshape(
                len(fac.T), -1, columns
            )
        voltage = dr[i] * np.stack((tor, pol))
        if closed:
            voltage = voltage[:, :, 0] - voltage[:, :, 1]
        else:
            voltage = voltage.reshape(2, len(fac.T), -1, columns)
        np.savez(folder / f"{tag}-{k}", line=voltage[..., :: columns // starts])
        print(geometry, level, k, peak_mib())
        if peak_mib() > 450:
            break


def loops(folder, arcs, rule, route="bottom", *, steps=2):
    """Sum both oriented line integrals and the two actual arcs."""
    sides, columns, nodes = rule
    prefix = "arcs" if steps == 2 else "eighths"
    with np.load(folder / f"{prefix}-{arcs[0]}-{arcs[1]}.npz") as d:
        bottom, top = d[route], d["top"]
    legs = []
    for level in range(3):
        tag = f"paths-{level}-{sides}-{columns}-{nodes}"
        total = 0.0
        for i in range(nodes):
            with np.load(folder / f"{tag}-{i}.npz") as data:
                total = total + data["line"]
        legs.append(total)
    graze = legs[-1][:, :, :1] - legs[-1][:, :, len(CAP) : len(CAP) + 1]
    paths = np.concatenate((*legs[:2], graze, legs[-1]), axis=2)
    tor, pol = paths - np.roll(paths, -steps, axis=-1)
    pol += bottom[1]
    electric = bottom[0].copy()
    electric[:, 3:] += top[0]
    old = electric + tor + pol
    pol[:, 3:] += top[2]
    electric[:, 3:] += top[1]
    return np.stack((tor, pol, electric, old))


def compare(root, geometry, a, b):
    """Normalize per family by rms of the larger flux rate."""
    folder = root / geometry
    coarse = loops(folder, a[:2], a[2:])
    fine = loops(folder, b[:2], b[2:])
    through_equator = loops(folder, b[:2], b[2:], "detour")
    other = loops(folder, a[:2], a[2:], "detour")

    def rms(x):
        return np.sqrt(np.mean(abs(x) ** 2, axis=(-2, -1)))

    results = {}
    for name, sl in (("closed", slice(0, 3)), ("south", slice(3, 6)), ("north", slice(6, 9))):
        tor, pol, E, old = fine[:, :, sl]
        scale = rms(np.maximum(abs(tor), abs(pol)))
        residual = tor + pol + E
        delta = residual - np.sum(coarse[:3, :, sl], axis=0)
        detour = through_equator[:3, :, sl].sum(axis=0)
        test = detour - other[:3, :, sl].sum(axis=0)
        result = dict(
            scale=scale,
            detour=rms(detour) / scale,
            detour_worst=np.max(abs(detour), axis=(-2, -1)) / scale,
            detour_observer=rms(test) / scale,
            path=rms(detour - residual) / scale,
            rms=rms(residual) / scale,
            worst=np.max(abs(residual), axis=(-2, -1)) / scale,
            observer=rms(delta) / scale,
            original=rms(old) / scale,
        )
        results[name] = {key: x.reshape(-1, 6).tolist() for key, x in result.items()}
        for key in ("rms", "worst", "observer", "original", "detour", "detour_observer"):
            print(name, key, np.round(results[name][key][-1], 7))
    cases = json.loads((folder / "nested.json").read_text())["runs"]
    expected = np.array([x["wind_MW"] for x in cases])[:, :, 2]
    for rows, columns in (a[:2], b[:2]):
        with np.load(folder / f"arcs-{rows}-{columns}.npz") as data:
            predicted, observed = np.moveaxis(data["seam"], 1, 0)
            shift = (data["raw"] - data["bottom"][0, :, 3:])[-6:-4, ::3]
            raw = observed[:, -2:] - shift.transpose(1, 0, 2)
            work = 0.5e-6 * data["work"].reshape(-1, 6)[:, :2]
            results[f"surface_{rows}_{columns}"] = dict(
                trace_V=np.sqrt(np.mean(abs(predicted[:, -2:]) ** 2, axis=2)).tolist(),
                raw_trace_error_V=np.sqrt(
                    np.mean(abs(raw - predicted[:, -2:]) ** 2, axis=2)
                ).tolist(),
                trace_error_V=np.sqrt(
                    np.mean(abs(observed[:, -2:] - predicted[:, -2:]) ** 2, axis=2)
                ).tolist(),
                work_difference=(work / expected - 1).tolist(),
                max_ideal_projection=data["ideal"].reshape(-1, 6).max(axis=0).tolist(),
            )
    (folder / "ribbons.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    stage, root, geometry, *args = sys.argv[1:]
    if stage == "arcs":
        surfaces(Path(root), geometry, *map(int, args))
    elif stage == "legs":
        line_voltage(Path(root), geometry, *map(int, args))
    elif stage == "compare":
        compare(Path(root), geometry, *np.asarray(args, int).reshape(2, 5))
    else:
        raise ValueError(stage)
