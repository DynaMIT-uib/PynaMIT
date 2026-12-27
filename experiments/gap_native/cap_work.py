"""Resolve the upper-leg Faraday work on common radial shells."""

import numpy as np
from kompe import SphericalGrid
from kompe.constants import MU0

from experiments.gap_native import row_work
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics import gap_voltage


def toroidal_legs(
    field,
    reference,
    inner,
    outer,
    radius,
    parts,
    sheets,
    base,
    amplitudes,
    feet,
    lines,
    tau,
    *,
    crossings=None,
):
    """Evaluate the radial A on lines, independently of the energy sum.

    Contract the source with the actual jump and switch first. Reuse
    each Fourier sweep at all requested cap latitudes. The traced and
    reference shells correspond by cap coordinate and longitude.
    The two rim legs stay separate, including the signs of the source.
    """
    source = []
    for part in parts:
        jr = (amplitudes.T @ part["jr"].reshape(len(amplitudes), -1)).reshape(
            (-1,) + part["solid_angle"].shape
        )
        source.append(dict(part, jr=jr))
    jumps = [dict(s, current=amplitudes.T @ s["current"]) for s in sheets]
    ref, pulled, rim = G._pulled_back(source, jumps, *base)
    latitude, longitude = lines.T
    sign = np.sign(latitude)
    if crossings is None:
        apex = np.where(tau == 0.0, outer, G.apex_radius(field, latitude, inner))
        crossings = G._traced_crossings(field, feet, inner, radius, apex)
    x = sign * np.sqrt(1.0 - radius / outer * (1 - tau**2))
    grid, _ = G._shell_crossings(reference, np.rad2deg(np.arcsin(x)), longitude, radius)
    chi = np.zeros((latitude.size, amplitudes.shape[1]))
    labels, first, inverse = np.unique(latitude, return_index=True, return_inverse=True)
    for order in range(G._product_structure(pulled, rim) + 1):
        passes = G._green_passes(pulled, rim, radius, order)
        values = np.stack(
            [
                G._green_at(pulled, passes, order, 3 if label > 0 else 0, abs(tau[i]), x[i])
                for label, i in zip(labels, first, strict=True)
            ]
        )
        phase = np.exp(1j * order * np.deg2rad(longitude))
        chi += (1 if order == 0 else 2) * np.real(values[inverse] * phase[:, None])

    positions, q = G._shell_points(source, jumps, radius)
    original, _ = G._shell_points(ref, base[1], radius)
    columns = parts[0]["solid_angle"].shape[1]
    targets = G._shell_vectors(crossings), G._shell_vectors(grid)
    labels = np.arange(columns) * (360.0 / columns)
    if longitude.size % columns == 0 and np.all(longitude.reshape(-1, columns) == labels):
        chi += row_work.correction(positions, original, q, columns, targets=targets)
    else:
        for j, (point, origin) in enumerate(zip(*targets, strict=True)):
            chi[j] += gap_voltage._line_correction(
                positions, original, q, columns, point, origin, longitude[j]
            )
    return MU0 * radius**2 * chi


def poloidal_legs(field, inner, outer, basis, model, amplitudes, feet, lines, count):
    """Integrate the induced poloidal and incident voltages together.

    Use the variable z = sqrt((apex - r)/(apex - R_I)) on each
    leg, independently of the radial energy and toroidal rules.
    The incident term is the unit model-x field.
    """
    latitude = lines[:, 0]
    rim = G.separatrix_magnetic_latitude(field, inner, outer)
    k = np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]
    nodes, w = np.polynomial.legendre.leggauss(count)
    induced = np.empty((latitude.size, amplitudes.shape[1]))
    external = np.empty(latitude.size)
    for label in np.unique(abs(latitude)):
        ids = np.flatnonzero(abs(latitude) == label)
        foot = SphericalGrid(theta=feet.theta[ids], phi=feet.phi[ids])
        apex = outer if label == rim else float(G.apex_radius(field, label, inner))
        top = np.sqrt((apex - outer) / (apex - inner))
        z = top + (1 - top) * (nodes + 1) / 2
        r = inner + (apex - inner) * (1 - z**2)
        dr = w * (1 - top) * (apex - inner) * z
        theta, phi, tangent = [], [], []
        for radius in r:
            grid = G._traced_crossings(field, foot, inner, radius, np.full(ids.size, apex))
            B = np.asarray(field.evaluate(grid, radius))
            theta.append(grid.theta)
            phi.append(grid.phi)
            tangent.append(B[1:] / B[0])
        grid = SphericalGrid(theta=np.concatenate(theta), phi=np.concatenate(phi))
        weights = np.broadcast_to(dr[:, None], (count, len(ids)))
        chi = np.zeros((count, len(ids), model["toroidal"].shape[0]))
        c, e = gap_voltage._leg_integrals(
            model, basis, inner, outer, r, weights, grid, -dr[:, None, None] * tangent, chi
        )
        induced[ids] = c @ amplitudes
        external[ids] = e[:, k]
    return induced, external


def cap_paths(field, items, inner, outer, radii, count, columns):
    """Return upper labels, independent signed tube currents and grids.

    Order each branch from the rim towards the pole. The first
    row on each branch carries only the line measure. The remaining
    rows carry alpha times the flux of the apex surface, outward
    positive. Each line is traced just once for all test shells.
    """
    from experiments.gap_native import apex_shells as A

    positions, flux = A.shell_rows(field, outer, 1.0, count, columns, radii, rim=True)
    sep = G.separatrix_magnetic_latitude(field, inner, outer)
    longitude = np.arange(columns) * (360.0 / columns)
    tau = 0.5 * (1 + np.polynomial.legendre.leggauss(count)[0])
    rule = dict(tau=tau, longitude=longitude)
    latitude = np.rad2deg(np.arccos(np.cos(np.deg2rad(sep)) * np.sqrt(1 - tau**2)))
    current = []
    for side, sign in (("south", 1), ("north", -1)):
        sheet = G.sheet_current_matrix(items, longitude, "sheet_" + side)
        current.append(sheet.T * (2 * np.pi / columns))
        alpha = G.fac_rule_matrix(items, rule, side, sep)
        current.append(sign * alpha.T * flux[columns:])
    lat = np.r_[sep, latitude]
    label = np.column_stack(
        (np.repeat(np.r_[-lat, lat], columns), np.tile(longitude, 2 * lat.size))
    )
    signed = np.repeat(np.r_[0.0, -tau, 0.0, tau], columns)
    return label, signed, np.hstack(current), positions


def toroidal_work(
    field, reference, items, inner, outer, radii, amplitudes, cap, closed, columns, test_counts
):
    """Integrate upper test currents against A_r at common radii.

    Each output is a list of work arrays in raw FAC coordinates.
    Multiply by the radial weights before summing. A test count
    equal to the source cap count supplies the matched control.
    """
    from experiments.gap_native import apex_shells as A

    rows = [cap_paths(field, items, inner, outer, radii, n, columns) for n in test_counts]
    lines = np.vstack([path[0] for path in rows])
    tau = np.concatenate([path[1] for path in rows])
    weights = [path[2] for path in rows]
    split = np.cumsum([flux.shape[1] for flux in weights])[:-1]
    sources = A.quadratures(field, items, inner, outer, radii, cap, closed, columns)
    base = G.gap_cap_footprints(reference, items[:1], inner, outer, cap, columns)
    for radius, (parts, sheets) in zip(radii, sources, strict=True):
        grids = [grid for path in rows for grid in next(path[3])]
        crossings = SphericalGrid(
            theta=np.concatenate([g.theta for g in grids]),
            phi=np.concatenate([g.phi for g in grids]),
        )
        ref = G.gap_shell_quadrature(reference, items[:1], inner, outer, radius, base, closed)
        voltage = toroidal_legs(
            field,
            reference,
            inner,
            outer,
            radius,
            parts,
            sheets,
            ref,
            amplitudes,
            None,
            lines,
            tau,
            crossings=crossings,
        )
        yield [flux @ v for flux, v in zip(weights, np.split(voltage, split), strict=True)]


def control_response(items, basis, inductance, upper, Q):
    """Return the two physical responses and normalized work tests."""
    from experiments.gap_native import traced_verification as V
    from pynamit.simulation.electrodynamics.gap_evolution import gap_energy_factor

    Z = np.linalg.solve(gap_energy_factor(Q.T @ inductance["H"] @ Q), Q.T).T
    k = np.flatnonzero((basis.n == 1) & (basis.m == 1))[0]
    switch = V.gap_upper_potential_forcing(
        upper,
        V._drive(upper["tau"] * upper["branch"], upper["longitude"]),
        np.zeros_like(upper["sheet_weight"]),
        equivalent_count=basis.n.size,
    )
    impulse = Z.T @ np.column_stack((-inductance["F"][:, k], switch))
    return Z @ impulse, Z[: len(items)], np.linalg.norm(impulse, axis=0)


def source_control(folder, field, reference, items, basis, rule):
    """Rebuild one shell of the original degree-six work test."""
    import time

    from experiments.gap_native.igrf_pairing import RI, RM
    from experiments.gap_native.production import _save

    for i, r in enumerate(rule["radius"]):
        if (folder / f"original-{i}.npz").exists():
            continue
        start = time.perf_counter()
        caps = G.gap_cap_footprints(field, items, RI, RM, 28, 24)
        base = G.gap_cap_footprints(reference, items, RI, RM, 28, 24)
        parts, sheets = G.gap_shell_quadrature(field, items, RI, RM, r, caps, 24)
        ref = G.gap_shell_quadrature(reference, items, RI, RM, r, base, 24)
        T = MU0 * rule["weight"][i] * G._shell_pairing(parts, sheets, r, ref)
        norms = 4 * np.pi / (2 * basis.n + 1)
        source = G._poloidal_source(parts, sheets, basis, r, norms)
        _save(folder, "original", i, start, T=T, source=source)
        return
    print("original complete")


def control_state(folder, field, items, basis, rule):
    """Recover the original constrained impulse and switch states."""
    from experiments.gap_native import operators as O
    from experiments.gap_native.igrf_pairing import RI, RM

    T, sources = np.zeros((len(items), len(items))), []
    for i in range(len(rule["radius"])):
        with np.load(folder / f"original-{i}.npz") as d:
            T += d["T"]
            sources.append(d["source"])
    model = G.gap_inductance(
        field, items, RI, RM, basis, equivalent_degree=6, toroidal=T, sources=np.array(sources)
    )
    upper = O.gap_upper_boundary(field, items, RI, RM, cap_count=O.CAP_COUNT, longitude_count=32)
    Q, _, _ = O.circuit_basis(field, items, RI, RM, basis.n.size, upper=upper)
    return model, *control_response(items, basis, model, upper, Q)


def latitude_control(folder, field, reference, items, fac, Z, scale, n):
    """Vary both test and source rules at the same current state."""
    import time

    from experiments.gap_native.igrf_pairing import RI, RM
    from experiments.gap_native.production import _save, peak_mib

    tag = f"test-{n}"
    indices = [i for i in range(8) if not (folder / f"{tag}-{i}.npz").exists()][:2]
    if not indices:
        print(tag, "complete")
        return
    start = time.perf_counter()
    radial = G.gap_radial_rule(RI, RM, 6, nodes_per_piece=8)
    counts = (48, n, 96) if n == 112 else (24, n, 48)
    rows = toroidal_work(
        field,
        reference,
        items,
        RI,
        RM,
        radial["radius"][indices],
        fac,
        n,
        n * 24 // 28,
        32,
        counts,
    )
    for i, values in zip(indices, rows, strict=True):
        work = np.array([Z.T @ a * radial["weight"][i] / scale for a in values])
        _save(folder, tag, i, start, work=work, counts=counts)
        if peak_mib() > 480:
            break
        start = time.perf_counter()


if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path

    from kompe import SHBasis

    from experiments.gap_native import weak_faraday as W
    from experiments.gap_native.igrf_pairing import RI, RM, fields, gap_current_items
    from experiments.gap_native.production import _save

    folder, stage = Path(sys.argv[1]), sys.argv[2]
    folder.mkdir(exist_ok=True)
    basis = SHBasis(6, 6)
    field, reference = fields(fixed_igrf=True)
    items = gap_current_items(3, 6, 6)
    rule = G.gap_radial_rule(RI, RM, 6)
    if stage == "original":
        source_control(folder, field, reference, items, basis, rule)
    elif stage in ("prepare", "legs"):
        start = time.perf_counter()
        model, y, Z, scale = control_state(folder, field, items, basis, rule)
        up = np.array([a[0] != "closed" for a in items])
        fac = y[: len(items)]
        if stage == "prepare":
            T = Z.T @ (up[:, None] * (model["toroidal"] @ fac)) / scale
            _save(folder, "state", 0, start, fac=fac, Z=Z, scale=scale, T=T)
        else:
            expected = (model["poloidal"][: len(items)] @ y) * up[:, None]
            for count in (12, 24):
                test = W.footprint_rule(field, items, RI, RM, count, 2, 32)
                mask = test["region"] != "closed"
                lines = test["lines"][mask]
                feet, _ = G._shell_crossings(field, *lines.T, RI)
                for nodes in (8, 16):
                    P, _ = poloidal_legs(field, RI, RM, basis, model, y, feet, lines, nodes)
                    work = Z.T @ (test["current"][:, mask] @ P - expected) / scale
                    print(count, nodes, np.linalg.norm(work, axis=0))
    elif stage == "check":
        with np.load(folder / "state-0.npz") as d:
            original = d["T"]
        for n in (28, 56, 112):
            work = np.zeros((3, *original.shape))
            for i in range(8):
                with np.load(folder / f"test-{n}-{i}.npz") as d:
                    work += d["work"]
                    counts = d["counts"]
            print(n, counts, "original", np.linalg.norm(work - original, axis=1))
            print(n, counts, "matched", np.linalg.norm(work - work[1], axis=1))
    else:
        with np.load(folder / "state-0.npz") as d:
            latitude_control(
                folder, field, reference, items, d["fac"], d["Z"], d["scale"], int(stage)
            )
