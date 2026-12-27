"""Match the regular wind solution to narrow IGRF current sheets.

This experiment keeps the leading local work at the two footprints
and in the gap. It includes both orders of mixed Hall work. The
upper mixed voltage varies across the resolved rows. The remaining
approximation to surface inductance is the long-range log kernel
of grazing_layer. No radial cutoff is used in this calculation.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_sylvester, sqrtm

from experiments.gap_native.grazing_response import profiles

WIDTH = 0.008


def half_line(Z, E, log_term, surface, drive):
    """Solve the projected integral equation on 0 <= x < infinity.

    E adds the two upper currents. The voltage has the form

        Z u + E.T (surface F + log_term K E u)
          = E.T drive[0] + sum(exp(-k x) drive[k]),

    where K has kernel min(x,y) and F is the integral of E u.
    Arguments include i omega where appropriate. Use columns
    for separate drives. The principal square root selects the
    decaying solution. The slow part of u is U exp(-rate x) b.
    """
    response = np.linalg.solve(Z, E.T)
    parallel = np.linalg.inv(E @ response)
    rate = sqrtm((E @ response) @ log_term)
    if not np.all(np.linalg.eigvals(rate).real > 0):
        raise ValueError("The projected tail must decay on every mode.")
    U = response @ parallel @ rate
    smooth = []
    rhs = drive[0].copy()
    for k, v in enumerate(drive[1:], 1):
        p = np.linalg.solve(Z - E.T @ log_term @ E / k**2, v)
        smooth.append(p)
        rhs -= (surface + log_term / k) @ E @ p / k
    b = np.linalg.solve(parallel @ rate + surface, rhs)
    return U, rate, b, smooth


def integrals(E, U, rate, b, smooth):
    """Give the total upper moment and the exponential moments of u."""
    total = b.copy()
    moments = []
    for k, p in enumerate(smooth, 1):
        total += (E @ p) / k
        moment = U @ np.linalg.solve(rate + k * np.eye(len(rate)), b)
        for j, q in enumerate(smooth, 1):
            moment += q / (k + j)
        moments.append(moment)
    return total, moments


def gram(U, rate, b, smooth):
    """Integrate u u* for one phasor, including cross terms."""
    slow = solve_sylvester(rate, rate.conj().T, np.outer(b, b.conj()))
    result = U @ slow @ U.conj().T
    for k, p in enumerate(smooth, 1):
        moment = U @ np.linalg.solve(rate + k * np.eye(len(rate)), b)
        cross = np.outer(moment, p.conj())
        result += cross + cross.conj().T
        for j, q in enumerate(smooth, 1):
            result += np.outer(p, q.conj()) / (k + j)
    return result


def local_blocks(layer, foot, m):
    """Project local sheet, passive and volume work on the rim.

    Use (f_s,k_s,f_n,k_n,f_c,k_cs,k_cn). The f's have upper
    direction b_t, the k's are free lower tangential sheets.
    The closed pair has one common transported amplitude.
    """
    P = profiles(layer["phi"], (m - 1) // 2)
    ds = layer["ds"]
    local = foot["local"]
    stride = len(ds) // local.shape[1]
    ion = np.zeros((7 * m, 7 * m))
    passive = np.zeros_like(ion)
    volume = np.zeros_like(ion)
    E = np.zeros((m, 7 * m))
    for leg in range(2):
        upper = slice(2 * leg * m, (2 * leg + 1) * m)
        E[:, upper] = np.eye(m)
        passive[upper, upper] = P.T @ ((ds * layer["load"])[:, None] * P)
        for normal, tangent in ((2 * leg, 2 * leg + 1), (4, 5 + leg)):
            block = slice(normal * m, (normal + 1) * m)
            volume[block, block] += P.T @ ((ds * layer["volume"][leg])[:, None] * P)
            for a, i in enumerate((normal, tangent)):
                for b, j in enumerate((normal, tangent)):
                    weight = ds[::stride] * stride * local[leg, :, a, b]
                    ion[i * m : (i + 1) * m, j * m : (j + 1) * m] += P[::stride].T @ (
                        weight[:, None] * P[::stride]
                    )
    C = P.T @ ((ds * layer["log_work"])[:, None] * P)
    return E, ion, passive, volume, C


def mixed_rows(main, folder, index, layer, out, degree, m, coarse=False):
    """Pair narrow tests with the free ordinary coefficients.

    Divide work by R_M^2 and express ordinary currents divided
    by R_M. Keep this calculation independent of the magnetic
    scaling used by the iterative solver.
    """
    from kompe import SHBasis
    from kompe.constants import MU0

    from experiments.gap_native.igrf_pairing import RI, RM

    with np.load(folder / f"model-8-{index}.npz") as model:
        Q = model["Q"]
    with np.load(layer / f"moments-{degree}.npz") as data:
        rim = data["coupling"].T[:m] / RM
    with np.load(out / f"top-{degree}.npz") as data:
        passive = data["passive"][:, :, :m] @ Q
        unit = data["unit"][:, :, :m]
        field = data["magnetic"][:, :, :m]
        top = np.concatenate((field[..., : len(Q)] @ Q, field[..., len(Q) :]), axis=-1)
    n = SHBasis(80, 80).n
    keep = n <= degree
    with np.load(main / "poloidal-0.npz") as data:
        inner = data["P_inner"][:, keep]
    T = np.load(out / ("volume-32-12.npy" if coarse else "volume-64-24.npy"))
    grid = "64-24" if coarse else ("128-40" if degree == 80 else "128-48")
    with np.load(out / f"P-{grid}-{degree}.npz") as d:
        fac, sheet = d["fac"], d["sheet"]
        surface = d["surface"][:, :m, :m]
        sheet_rim = d["inner"][:m]
    with np.load(out / "foot-64.npz") as foot:
        work = foot["work"]
        moment = foot["moment"]
        wind = foot["wind"]
    del field
    lower = np.zeros((2, 7 * m, rim.shape[1]))
    magnetic = np.zeros_like(lower[0])
    source = np.zeros(7 * m, complex)
    ribbon = np.zeros((7 * m, m))
    for leg in range(2):
        test = moment[leg, 1, :m][:, keep]
        potential = test * (MU0 * RI / (2 * n[keep] + 1))
        tangent_work = np.column_stack((test @ inner.T @ Q, potential))
        for side, (normal, tangent) in enumerate(((2 * leg, 2 * leg + 1), (4, 5 + leg))):
            f = slice(normal * m, (normal + 1) * m)
            k = slice(tangent * m, (tangent + 1) * m)
            # Transported T already accounts for the lower n x T.
            flux = (T[side, leg, :m] + fac[leg, :m]) @ Q
            magnetic[f] += np.column_stack((flux, sheet[leg, :m]))
            magnetic[k] = tangent_work
            ribbon[f] += surface[leg]
            ribbon[k] = test @ sheet_rim.T
            for shape, rows in enumerate((f, k)):
                source[rows] += wind[leg, shape, :m]
                cross = work[leg, :, shape, :m]
                drop = cross[:, :, side * len(Q) : (side + 1) * len(Q)] @ Q
                lower[:, rows] += np.concatenate(
                    (drop, cross[:, :, 2 * len(Q) :][:, :, keep]), axis=2
                )
    # The gradient return extends over both regions, whatever the
    # side of the narrow sheet. Magnetic rotational work is unchanged.
    del inner, T, fac, sheet, work, moment, cross
    closed = lower[:, 4 * m :].sum(axis=0)
    band = np.zeros_like(lower[0])
    band[4 * m :] = closed
    with np.load(out / ("return-6.npz" if coarse else "return-10.npz")) as d:
        returns = d["work"]
        emf = d["wind"]
    for leg in range(2):
        start = leg * (len(emf) // 2)
        cols = slice(start, start + m)
        fields = returns[:, :, cols]
        correction = np.concatenate(
            (fields[..., : len(Q)] @ Q, fields[..., len(Q) :][..., keep]), axis=-1
        )
        for tangent in (2 * leg + 1, 5 + leg):
            rows = slice(tangent * m, (tangent + 1) * m)
            lower[:, rows] -= correction.sum(axis=1)
            source[rows] -= emf[cols]
            band[rows] -= correction[:, 1].sum(axis=0)
    for block in (passive, top, lower, magnetic, band):
        block *= RM
    return dict(
        rim=rim,
        passive=passive,
        top=top,
        lower=lower,
        magnetic=magnetic,
        source=source,
        band=band,
        unit=unit,
        ribbon=ribbon,
    )


def projected_field(folder, index, rows):
    """Represent the known part of each test field in the ordinary H."""
    from experiments.gap_native import linkage

    top = rows["top"].reshape(-1, rows["rim"].shape[1])
    tests = np.vstack((rows["rim"], rows["magnetic"], top))
    with np.load(folder / f"model-8-{index}.npz") as data:
        H = {key: data[key] for key in ("fac", "mutual", "sheet")}
    return linkage.magnetic_solve(H, tests.T)


def overlap_fraction(load, unit, ratio):
    """Bound the fraction of passive work shared with local currents."""
    from scipy.linalg import solve_triangular, svdvals

    factor = np.linalg.cholesky(load)
    powers = np.arange(1, len(unit) + 1)
    weight = np.linalg.cholesky(1 / (powers[:, None] + powers))
    smooth = np.array(
        [solve_triangular(factor, row.reshape(len(load), -1), lower=True) for row in unit]
    )
    integrated = weight.T @ (ratio ** powers[:, None] * smooth.reshape(len(powers), -1))
    return svdvals(integrated.reshape(len(load) * len(unit), -1))[0] ** 2


def magnetic_overlap(volume, projection, W, ribbon, m, powers):
    """Check magnetic work after subtracting the ordinary projection.

    Surface work W already contains the rim-rim block. A pure
    upper sheet pairs with volume currents through its poloidal
    field only. A lower rotational sheet is represented exactly
    in the retained magnetic harmonics. Its self and mutual work
    are therefore given by its projection.
    """
    from scipy.linalg import cholesky

    S = W - projection[:m, :m]
    np.linalg.cholesky(S)
    tangent = m + np.r_[m : 2 * m, 3 * m : 4 * m, 5 * m : 7 * m]
    work = np.zeros_like(projection)
    work[tangent] = projection[tangent]
    work[:, tangent] = projection[:, tangent]
    np.testing.assert_allclose(work[tangent, :m], ribbon[tangent - m], atol=2e-9)
    work[m : 8 * m, :m] = ribbon
    work[:m, m : 8 * m] = ribbon.T
    # The log kernel is positive. A sufficient test drops it,
    # eliminates the total moment as a free variable, then uses
    # the exact Gram matrix of the remaining exponential tests.
    regular = np.r_[m : 2 * m, 3 * m : 4 * m, 5 * m : 6 * m, 8 * m : len(work)]
    cross = (projection - work)[regular, :m]
    needed = projection[regular][:, regular] + cross @ np.linalg.solve(S, cross.T)
    f = np.r_[0:m, 2 * m : 3 * m, 4 * m : 5 * m]
    inverse = np.linalg.inv(volume[f][:, f])
    idx = [np.arange(3 * m)] + [np.arange(2 * m)] * (powers - 1)
    gram = np.block(
        [[inverse[i][:, j] / (k + h) for h, j in enumerate(idx, 1)] for k, i in enumerate(idx, 1)]
    )
    root = cholesky(gram, lower=True)
    fraction = np.linalg.eigvalsh(root.T @ needed @ root)[-1]
    return work, fraction, tangent


def matching(layer, foot, rows, m, omega, width, *, cut=256, powers=6, terms="all", bounded=False):
    """Form the local operator and the two mixed voltage maps."""
    if not 0 < width <= WIDTH:
        raise ValueError("Match within the sampled interval.")
    E, ion, load, volume, C = local_blocks(layer, foot, m)
    W = layer[f"work_{cut}"][:m, :m] - C * (np.euler_gamma + np.log(cut * width))
    iw = 1j * omega
    Z = ion + load + iw * volume
    # Every power above the first acts on just the two upper f's.
    cap = np.r_[0:m, 2 * m : 3 * m]
    active = [np.arange(7 * m)] + [cap] * (powers - 1)
    total = m + sum(map(len, active))
    left = np.zeros((total, rows["rim"].shape[1]), complex)
    source = np.zeros(total, complex)
    field = np.zeros((left.shape[1], total))
    field[:, :m] = rows["projection"][:, :m]
    left[:m] = iw * rows["rim"]
    fraction = 0.0
    if terms in ("all", "upper"):
        fraction = overlap_fraction(load[cap][:, cap], rows["unit"][:powers], width / WIDTH)
        if fraction >= 1:
            raise ArithmeticError(f"Upper overlap too large {fraction}")
        start = m
        for k, idx in enumerate(active, 1):
            target = start + (cap if k == 1 else np.arange(2 * m))
            scale = (width / WIDTH) ** k
            start_top = (6 + 2 * k) * m
            field[:, target] = scale * rows["projection"][:, start_top : start_top + 2 * m]
            left[target] = scale * iw * rows["top"][k - 1].reshape(2 * m, -1)
            upper = rows["passive"][k - 1].reshape(2 * m, -1)
            left[target, : upper.shape[1]] += scale * upper
            start += len(idx)
    right = left.copy()
    if terms == "all":
        first = slice(m, 8 * m)
        field[:, first] += width * rows["projection"][:, first]
        source[first] = width * rows["source"]
        left[first] += width * (rows["lower"][1] + iw * rows["magnetic"])
        right[first] += width * (rows["lower"][0] + iw * rows["magnetic"])
    elif terms not in ("rim", "upper"):
        raise ValueError(terms)
    ident = np.eye(total, dtype=complex)
    drive = [ident[:m]]
    start = m
    for idx in active:
        v = np.zeros((7 * m, total), complex)
        v[idx] = ident[start : start + len(idx)]
        drive.append(v)
        start += len(idx)
    tail = half_line(Z, E, iw * C, iw * W, drive)
    if bounded:
        tail[2].fill(0)
    F, moments = integrals(E, *tail)
    transfer = np.vstack([F] + [v[idx] for v, idx in zip(moments, active, strict=True)])
    projection = (left.imag / omega) @ field
    projection = (projection + projection.T) / 2
    ribbon = width * rows["ribbon"] if terms == "all" else np.zeros_like(rows["ribbon"])
    work, required, tangent = magnetic_overlap(volume, projection, W, ribbon, m, powers)
    feedback = iw * work
    transfer = np.linalg.solve(ident + transfer @ feedback, transfer)
    return dict(
        E=E,
        ion=ion,
        load=load,
        volume=volume,
        C=C,
        W=W,
        left=left,
        right=right,
        fraction=fraction,
        source=source,
        transfer=transfer,
        tail=tail,
        field=field[:, tangent],
        tangent=tangent,
        required=required,
        feedback=feedback,
    )


def reconstruct(system, y, source):
    """Recover the local currents and the represented magnetic field."""
    drive = source - system["right"] @ y
    z = system["transfer"] @ drive
    corrected = drive - system["feedback"] @ z
    U, rate, B, parts = system["tail"]
    field = y + system["field"] @ z[system["tangent"]]
    return U, rate, B @ corrected, [p @ corrected for p in parts], field


def lower_factor(D):
    """Factor the symmetric lower resistance in the real buffer."""
    from scipy.linalg import cho_factor

    for j in range(0, len(D), 64):
        block = slice(j, j + 64)
        D[j:, block] = (D[j:, block] + D[block, j:].T) / 2
    scale = np.sqrt(np.diag(D))
    D /= scale[:, None]
    D /= scale
    factor = cho_factor(D, lower=True, overwrite_a=True, check_finite=False)
    if not np.shares_memory(factor[0], D):
        raise RuntimeError("Expected an in-place resistance factor.")
    return factor, scale


def separation(folder, lower, index, out, degree):
    """Compare the voltage error bound with the slow-mode distance.

    With the half-line response eliminated analytically, only
    the ordinary residual remains. Compute its dual norm for
    lower dissipation. The magnetic and Hall terms do no real
    work. The upper load passed an independent positivity test.
    """
    import json

    from scipy.linalg import cho_solve

    from experiments.gap_native import linkage, response_convergence

    with np.load(out / f"balance-{degree}.npz") as data:
        state = data["state"]
        drive = data["drive"]
        omega = data["omega"]
    with np.load(folder / f"model-8-{index}.npz") as model:
        H = {k: model[k] for k in ("fac", "mutual", "sheet")}
        flux = linkage.magnetic_flux(H, state.real) + 1j * linkage.magnetic_flux(H, state.imag)
        n = len(H["fac"])
        del H
        D = response_convergence.matrix(lower, model, len(state) - n)
        voltage = D @ state.real.copy() + 1j * (D @ state.imag.copy()) + 1j * omega * flux - drive
        D[:n, :n] -= model["upper"]
    factor, scale = lower_factor(D)
    r = voltage / scale[:, None]
    # Keep the degree-80 factor real for both quadratures.
    norm = np.sqrt(
        sum(
            (part * cho_solve(factor, part, check_finite=False)).sum(axis=0)
            for part in (r.real, r.imag)
        )
    )
    path = out / f"check-{degree}.json"
    reports = json.loads(path.read_text())
    ratios = []
    for case, error in zip(reports, norm, strict=True):
        if case["tag"].endswith("-bounded"):
            continue
        bound = error / (1 - np.sqrt(case["lower_overlap"]))
        ratio = bound / case["distance"]
        if not ratio < 1:
            raise ArithmeticError("The solve does not separate the slow mode.")
        ratios.append(ratio)
        case["error_over_distance"] = ratio
    if ratios:
        print("maximum error / distance", max(ratios))
    path.write_text(json.dumps(reports, indent=2, allow_nan=False))


def lower_overlap(folder, lower, index, layer, out, degree, order, suffix):
    """Find the width allowed by the symmetric lower resistance.

    Use one ordinary real factor, symmetrized in blocks. No
    assumptions about a minimum eigenvalue of the Hall part.
    """
    from scipy.linalg import cho_solve, eigvalsh

    from experiments.gap_native.response_convergence import matrix

    m = 2 * order + 1
    with np.load(folder / f"model-8-{index}.npz") as model:
        n = len(model["upper"])
        D = matrix(lower, model, len(model["sheet"]))
        D[:n, :n] -= model["upper"]
    factor, scale = lower_factor(D)
    with np.load(out / f"mixed-{degree}-{m}{suffix}.npz") as d:
        rows = d["lower"].mean(axis=0) / scale
    projection = rows @ cho_solve(factor, rows.T, check_finite=False)
    del D, factor
    with np.load(layer / "layer.npz") as d, np.load(out / "foot-64.npz") as foot:
        ion = local_blocks(d, foot, m)[1]
    spectrum = eigvalsh(projection, (ion + ion.T) / 2)
    return np.sqrt(2 / spectrum[-1])


def case(study, degree):
    """Locate the corresponding joint current and load spaces."""
    return (study / "upper-2", 2) if degree == 80 else (study / f"degree-{degree}", degree)


def reduce(system, transform):
    """Eliminate the local currents and scale the FAC columns."""
    left = system["left"]
    right = system["right"]
    n = len(transform)
    for rows in (left, right):
        rows[:, :n] = rows[:, :n] @ transform
    force = left.T @ (system["transfer"] @ system["source"])
    return dict(left=left.T, right=-(system["transfer"] @ right), force=force)


def solve(folder, lower, index, layer, out, tags):
    """Reuse the real stage in a worker without geometry imports."""
    from experiments.gap_native import linkage, response_convergence

    with np.load(layer / "layer.npz") as data:
        omega = float(data["omega"])
        radius = float(data["radius"])
    with np.load(folder / f"model-8-{index}.npz") as model:
        wind = model["wind"] / radius
    with np.load(folder / f"scaled-8-{index}.npz") as scaled:
        n = len(scaled["fac"])
        transform = scaled["transform"]
        wind[:n] = transform.T @ wind[:n]
        D = response_convergence.matrix(lower, scaled, len(wind) - n)
        H = {key: scaled[key] for key in ("fac", "mutual", "sheet")}
    stage = linkage.stage_factor(H, D, 20.0)
    for tag in tags:
        with np.load(out / f"match-{index}-{tag}.npz") as data:
            left, right, force = data["left"], data["right"], data["force"]
        states = []
        for sign in (1, -1):
            # The passive and magnetic kernels are real in time.
            # Conjugate the wind instead of duplicating the maps.
            if sign < 0:
                with np.load(out / f"match-{index}-{tag}.npz") as data:
                    force = data["reverse"]
            rhs = (wind if sign > 0 else wind.conj()) - force
            y = linkage.harmonic_response(H, stage, 20.0, omega, rhs, extra_voltage=(left, right))
            y[:n] = transform @ y[:n]
            states.append(y if sign > 0 else y.conj())
        del left, right
        np.save(out / f"states-{index}-{tag}.npy", np.column_stack(states) * radius)
        print(tag, flush=True)


def config(tag):
    """Select the matching distance and one change at a time."""
    label, _, option = tag.removesuffix("-bounded").partition("-")
    settings = dict(
        width=float(label) * 1e-6, order=8, coarse=False, bounded=tag.endswith("-bounded")
    )
    if option in ("rim", "upper"):
        settings["terms"] = option
    elif option == "coarse":
        settings["coarse"] = True
    elif option:
        key = {"m": "order", "p": "powers", "n": "cut"}[option[0]]
        settings[key] = int(option[1:])
    return settings


def assemble(layer, out, degree, settings):
    """Read mixed slopes and form the positive-frequency equations."""
    m = 2 * settings["order"] + 1
    options = {k: v for k, v in settings.items() if k not in ("order", "coarse")}
    suffix = "-coarse" if settings["coarse"] else ""
    with np.load(out / f"mixed-{degree}-{m}{suffix}.npz") as d:
        rows = dict(d)
    with np.load(layer / "layer.npz") as d, np.load(out / "foot-64.npz") as foot:
        system = matching(d, foot, rows, m, float(d["omega"]), **options)
    key = str(settings["order"]) + suffix
    limit = float(np.load(out / f"loss-{degree}-{key}.npy"))
    system["lower_fraction"] = (
        (settings["width"] / limit) ** 2 if options.get("terms", "all") == "all" else 0.0
    )
    return system, rows


if __name__ == "__main__":
    main, lower, layer, study, out = map(Path, sys.argv[1:6])
    stage = sys.argv[6]
    degree = int(sys.argv[7])
    tags = sys.argv[8:]
    folder, index = case(study, degree)
    if stage == "bound":
        separation(folder, lower if degree == 80 else folder, index, out, degree)
    elif stage == "loss":
        for tag in tags:
            order, _, suffix = tag.partition("-")
            limit = lower_overlap(
                folder,
                lower if degree == 80 else folder,
                index,
                layer,
                out,
                degree,
                int(order),
                "-coarse" if suffix else "",
            )
            print("lower limit", degree, tag, limit)
            np.save(out / f"loss-{degree}-{tag}.npy", limit)
    elif stage == "rows":
        for key in tags:
            number, _, coarse = key.partition("-")
            m = 2 * int(number) + 1
            suffix = "-coarse" if coarse else ""
            rows = mixed_rows(main, folder, index, layer, out, degree, m, bool(coarse))
            rows["projection"] = projected_field(folder, index, rows)
            np.savez(out / f"mixed-{degree}-{m}{suffix}.npz", **rows)
            del rows
    elif stage == "range":
        for tag in tags:
            system, rows = assemble(layer, out, degree, config(tag))
            print(degree, tag, *[system[k] for k in ("fraction", "lower_fraction", "required")])
            del system, rows
    elif stage == "project":
        with np.load(folder / f"scaled-8-{index}.npz") as scaled:
            transform = scaled["transform"]
        for tag in tags:
            system, rows = assemble(layer, out, degree, config(tag))
            del rows
            if max(system[k] for k in ("fraction", "lower_fraction", "required")) >= 1:
                raise ArithmeticError(f"Outside the work bounds at {tag}.")
            low_rank = reduce(system, transform)
            reverse = low_rank["left"] @ (system["transfer"] @ system["source"].conj())
            np.savez(out / f"match-{index}-{tag}.npz", reverse=reverse, **low_rank)
            del system, low_rank
    elif stage == "solve":
        solve(folder, lower if degree == 80 else folder, index, layer, out, tags)
    else:
        raise ValueError(stage)
