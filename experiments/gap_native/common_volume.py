"""Integrate point fields independently of the circuit pairing.

Use the saved nested state with 20 cap and 12 closed profiles,
orders 0 to 2 and degree 16. Angular orthogonality reduces the
smooth poloidal part to one radial integral per harmonic. The
toroidal part needs the actual current distribution on each shell.
Its angular cross term with every poloidal field is zero.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis, SphericalGrid
from kompe.constants import MU0
from scipy.linalg import eigvalsh

from experiments.gap_native import apex_shells as A
from experiments.gap_native import rim_dipole as R
from experiments.gap_native import rim_igrf as I
from experiments.gap_native import row_work
from experiments.gap_native.igrf_pairing import RI, RM, fields
from experiments.gap_native.production import peak_mib
from pynamit.simulation.electrodynamics import gap_inductance as G
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def radial_fields(rule, sample, above, below, k):
    """Return the gap and sheet fields and their energy weights."""
    s, r = rule["radius"], sample["radius"]
    norm = 4 * np.pi / (2 * k + 1)
    weight = norm * k * (k + 1)
    factor = MU0 / (2 * k + 1)
    low = factor * s[None, :] * (s[None, :] / r[:, None]) ** (k + 1) * below
    high = factor * s[None, :] * (r[:, None] / s[None, :]) ** k * above
    boundary = factor * s * rule["weight"]
    inner = boundary * (RI / s) ** k
    outer = boundary * (s / RM) ** (k + 1)
    kernel = np.vstack((low + high, (k + 1) * high - k * low, inner, outer))
    w = (weight / MU0) * np.r_[
        k * (k + 1) * sample["weight"], sample["weight"], RI * (k + 1), RM * k
    ]
    # Jump of tangential B fixes each sheet amplitude.
    L = factor * RI * (RI / r) ** (k + 1)
    U = factor * RM * (r / RM) ** k
    L = np.r_[L, -k * L, factor * RI, factor * RI * (RI / RM) ** (k + 1)]
    U = np.r_[U, (k + 1) * U, factor * RM * (RI / RM) ** k, factor * RM]
    return kernel, w, L, U, weight


def poloidal(folder, points):
    """Integrate B_r and B_t of the three poloidal sources.

    The component along grad_Omega Y has radial factor (rP)'/r.
    The radial field has factor n(n+1)P/r. Evaluate both at
    different radii from the magnetic assembly, and integrate
    the regular and decaying vacuum fields analytically.
    """
    with np.load(folder / "volume.npz") as data:
        n, source, moment = data["n"], data["source"], data["moment"]
    nf = len(moment)
    rule = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=20)
    sample = G.gap_radial_rule(RI, RM, 24, nodes_per_piece=points)
    s = rule["radius"]
    r = sample["radius"]
    above, below = G._radial_rows(rule, r)
    # Include both vacuum integrals as two additional rows.
    # Keep upper and lower currents separate until the last sum.
    result = np.zeros((nf + len(n), nf + len(n)))
    with np.load(folder / "responses-20.npz") as data:
        y = data["rate"]
    groups = np.zeros((6, 3, 3))
    external = np.zeros((len(result), len(n)))
    # Keep coefficients at one radius for the local rank test.
    i = int(np.argmin(abs(r - (RI + RM) / 2)))
    local = np.zeros((2, len(result), len(n)))
    for k in np.unique(n):
        index = np.flatnonzero(n == k)
        kernel, w, L, U, weight = radial_fields(rule, sample, above, below, k)
        for first in range(0, len(index), 8):
            take = index[first : first + 8]
            count = len(take)
            currents = source[:, :, take].reshape(len(s), -1)
            field = (kernel @ currents).reshape(len(w), nf, count)
            upper = moment[:, take] / weight
            # Resolve all self and cross terms in six test states.
            components = np.stack(
                (
                    np.einsum("rij,ib->rbj", field, y[:nf]),
                    L[:, None, None] * y[nf + take].T,
                    U[:, None, None] * (y[:nf].T @ upper),
                )
            )
            groups += np.einsum(
                "irbj,krbj->bik",
                components.conj() * w[None, :, None, None],
                components,
                optimize=True,
            ).real
            field += U[:, None, None] * upper
            # Unit incident Br has P(R_M)=R_M/[k(k+1)].
            # Its decaying continuation outside is only a test
            # field for the all-space inner product.
            regular = U * ((2 * k + 1) / (MU0 * k * (k + 1)))
            external[:nf, take] = np.einsum("r,rij->ij", w * regular, field)
            external[nf + take, take] = (w * regular) @ L
            for axis, j in enumerate((i, i + len(r))):
                scale = (k * (k + 1) if axis == 0 else 1.0) / r[i]
                local[axis, :nf, take] = scale * field[j].T
                local[axis, nf + take, take] = scale * L[j]
            F = field.transpose(1, 0, 2).reshape(nf, -1)
            result[:nf, :nf] += (F * np.repeat(w, count)) @ F.T
            result[:nf, nf + take] = np.einsum("r,rij->ij", w * L, field)
            result[nf + take, nf + take] = (w * L) @ L
    result[nf:, :nf] = result[:nf, nf:].T
    np.savez(
        folder / f"poloidal-{points}",
        matrix=result,
        external=external,
        groups=groups,
        local=local,
        radius=r[i],
    )


def toroidal_fields(geometry, rows, radii):
    """Evaluate both toroidal B components on four shell patches."""
    items = gap_current_items(2, 12, 20)
    n = len(items)
    traced = geometry == "igrf"
    columns = 20 if traced else 10
    band = rows * 3 // 4
    field, base = fields(fixed_igrf=True) if traced else (R.FIELD, R.FIELD)
    caps = G.gap_cap_footprints(base, items[:1] if traced else items, RI, RM, rows, columns)
    if traced:
        stream = A.quadratures(field, items, RI, RM, radii, rows, band, columns)
        profile = I.sheet_factor(field, columns)
    for r in radii:
        angular = None
        reference = G.gap_shell_quadrature(
            base, items[:1] if traced else items, RI, RM, r, caps, band
        )
        if traced:
            parts, sheets = next(stream)
            for line in sheets:
                line["current"] = line["current"] * profile
            x, q = G._shell_points(parts, sheets, r)
            u, _ = G._shell_points(*reference, r)
            potential = row_work.correction(x, u, q, columns)
            if rows >= 64:
                _, pulled, rim = G._pulled_back(parts, sheets, *reference)
                angular = G.shell_current_pairing(pulled, rim, r)
                correction = q @ potential
                angular += 0.5 * r**4 * (correction + correction.T)
                del pulled, rim
            del q
        else:
            parts, sheets = reference
        B = np.empty((n, 2 * sum(p["grid"].size for p in parts)))
        for first in range(0, n, 32):
            take = slice(first, first + 32)
            local = [dict(part, jr=part["jr"][take]) for part in parts]
            lines = [dict(line, current=line["current"][take]) for line in sheets]
            if traced:
                K = G.gap_closure_sheet_by_subtraction(
                    local, lines, *reference, r, "inner", correction=potential[:, take]
                )
            else:
                K = G.gap_closure_sheet(local, lines, r, "inner")
            B[take] = MU0 * np.hstack(
                [
                    np.hstack((k[1].reshape(k.shape[1], -1), -k[0].reshape(k.shape[1], -1)))
                    for k in K
                ]
            )
        yield parts, B, angular
        del B, parts, sheets


def toroidal(folder, geometry, rows, order, batch):
    """Integrate B_T = -mu_0 n cross K over the gap."""
    rule = G.gap_radial_rule(RI, RM, 10, nodes_per_piece=order)
    tag = f"toroidal-{rows}-{order}"
    ids = [i for i in range(len(rule["radius"])) if not (folder / f"{tag}-{i}.npy").exists()][
        :batch
    ]
    if not ids:
        return
    fields = toroidal_fields(geometry, rows, rule["radius"][ids])
    for i, (parts, B, angular) in zip(ids, fields, strict=True):
        r = rule["radius"][i]
        if angular is not None:
            np.save(folder / f"pair-{rows}-{order}-{i}", angular * (MU0 * rule["weight"][i]))
        area = r**2 * np.concatenate([np.tile(part["solid_angle"].ravel(), 2) for part in parts])
        gram = (B * area) @ B.T * (rule["weight"][i] / MU0)
        np.save(folder / f"{tag}-{i}", gram)
        del B, parts
        print(geometry, tag, i, peak_mib())
        if peak_mib() > 480:
            break


def local_test(folder, geometry, rows):
    """Test magnetic rank and both actual jump fields."""
    with np.load(folder / "poloidal-28.npz") as d:
        radial, tangent = d["local"]
        r = float(d["radius"])
    with np.load(folder / "volume.npz") as d:
        nf = len(d["toroidal"])
        Q = d["Q"][:nf, : nf - 1]
        H = Q.T @ d["H"][:nf, :nf] @ Q
        incident = d["external"]
    with np.load(folder / "responses-20.npz") as d:
        jump = d["rate"][:, 2:4].real
    parts, tor, _ = next(toroidal_fields(geometry, rows, [r]))
    basis = SHBasis(16, 2 if geometry == "dipole" else 16)
    n = basis.n
    applied = (r / RM) ** (n - 1)
    factor = np.linalg.cholesky(H)
    singular, cosines = [], []
    offset = 0
    for part in parts:
        grid = part["grid"]
        take = np.arange(0, grid.size, 31)
        sample = SphericalGrid(theta=grid.theta[take], phi=grid.phi[take])
        Y = basis.scalar_evaluation_array(sample, persist=False)
        grad = basis.surface_gradient_array(sample, persist=False)
        B = np.concatenate(((Y @ radial.T)[None], grad @ tangent.T))
        patch = tor[:, offset : offset + 2 * grid.size].reshape(nf, 2, -1)
        B[1:, :, :nf] += patch.transpose(1, 2, 0)[:, take]
        offset += 2 * grid.size
        # Energy normalization only sets the norm of evaluation.
        free = B[:, :, :nf] @ Q
        weighted = np.linalg.solve(factor, free.reshape(-1, len(H)).T).T.reshape(free.shape)
        sigma = np.linalg.svd(weighted.transpose(1, 0, 2), compute_uv=False)
        singular.extend(sigma[:, -1] / sigma[:, 0])
        total = B @ jump + np.concatenate((Y[None], grad / n)) @ (applied[:, None] * incident)
        dot = np.einsum("cik,cij->ikj", total, free)
        scale = (
            np.linalg.norm(total, axis=0)[:, :, None] * np.linalg.norm(free, axis=0)[:, None, :]
        )
        cosines.append(np.max(abs(dot) / scale, axis=(0, 2)))
    return dict(
        radius_m=r,
        samples=len(singular),
        min_sigma_ratio=float(min(singular)),
        max_cosine=np.max(cosines, axis=0).tolist(),
    )


def current_spaces(folder, H, differences):
    """Test cancellation with separate cap and closed cutoffs."""
    from pynamit.simulation.electrodynamics.gap_currents import current_free_basis

    items = gap_current_items(2, 12, 20)
    available = gap_current_items(4, 16, 28)
    active = [available.index(k) for k in items]
    with np.load(folder.parent / "r24" / "load-44-8-64-64.npz") as data:
        net = data["net"][active]
    nf = len(net)
    # For an error only on the FAC block the worst combination
    # minimizes magnetic energy over all equivalent currents.
    mutual = H[:nf, nf:]
    reduced = H[:nf, :nf] - (mutual / H.diagonal()[nf:]) @ mutual.T
    result = {}
    for cap, closed in ((4, 4), (8, 6), (12, 8), (16, 10), (20, 12), (4, 12), (20, 4)):
        keep = [items.index(k) for k in gap_current_items(2, closed, cap)]
        Q = current_free_basis(net[keep])
        M = Q.T @ reduced[np.ix_(keep, keep)] @ Q
        scale = np.sqrt(M.diagonal())
        Q /= scale
        M /= np.outer(scale, scale)
        result[f"cap{cap}_closed{closed}"] = [
            float(max(abs(eigvalsh(Q.T @ diff[np.ix_(keep, keep)] @ Q, M))))
            for diff in differences
        ]
    return result


def compare(folder, tests):
    """Measure relative energy errors over all allowed circuits."""
    with np.load(folder / "volume.npz") as data:
        Q = data["Q"]
        H = data["H"]
        T = data["toroidal"]
        e = data["external"]
        F = data["F"]
    with np.load(folder / "responses-20.npz") as d:
        wind = d["wind"]
        jump = d["rate"][:, 2:4].real
        states = d["rate"]
    metric = Q.T @ H @ Q
    nf = len(T)

    def bounds(diff):
        extremes = eigvalsh(Q.T @ diff @ Q, metric)
        return [float(extremes.min()), float(extremes.max())]

    result = {}
    for points in (16, 28):
        with np.load(folder / f"poloidal-{points}.npz") as data:
            measured = data["matrix"]
            applied = data["external"]
            groups = data["groups"]
        result[f"incident_{points}"] = float(
            np.linalg.norm(Q.T @ (applied - F)) / np.linalg.norm(Q.T @ F)
        )
        independent = np.diag(states.conj().T @ measured @ states).real
        np.testing.assert_allclose(groups.sum(axis=(1, 2)), independent, rtol=2e-10)
        plus = measured.copy()
        plus[:nf, :nf] += T
        result[f"poloidal_{points}"] = bounds(plus - H)
    for nodes in (32, 48):
        result[f"local_{nodes}"] = local_test(folder, folder.name, nodes)
    result["poloidal_fractions"] = (groups / independent[:, None, None]).tolist()
    for rows, order in tests:
        volume = measured.copy()
        for i in range(2 * order):
            volume[:nf, :nf] += np.load(folder / f"toroidal-{rows}-{order}-{i}.npy")
        if (folder / f"pair-{rows}-{order}-0.npy").exists():
            paired = measured.copy()
            for i in range(2 * order):
                paired[:nf, :nf] += np.load(folder / f"pair-{rows}-{order}-{i}.npy")
            result[f"pair_{rows}_{order}"] = bounds(paired - H)
            result[f"field_{rows}_{order}"] = bounds(volume - paired)
            result[f"spaces_{rows}_{order}"] = current_spaces(
                folder, H, (paired - H, volume - paired, volume - H)
            )
        # Independently integrate projection on the two jump states.
        dual = Q.T @ (volume @ jump + applied @ e)
        relative = abs(dual) / np.sqrt(np.diag(metric)[:, None] * np.diag(jump.T @ H @ jump))
        result[f"volume_{rows}_{order}"] = dict(
            extrema=bounds(volume - H),
            wind=(
                np.diag(wind.conj().T @ (volume - H) @ wind).real
                / np.diag(wind.conj().T @ H @ wind).real
            ).tolist(),
            jump_dual=float(relative.max()),
            jump_dual_norm=np.sqrt(
                np.sum(dual * np.linalg.solve(metric, dual), axis=0) / np.diag(jump.T @ H @ jump)
            ).tolist(),
        )
    (folder / "energy.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(folder.name, {k: v for k, v in result.items() if k != "poloidal_fractions"})


if __name__ == "__main__":
    stage, root, geometry, *params = sys.argv[1:]
    folder = Path(root) / geometry
    if stage == "toroidal":
        toroidal(folder, geometry, *map(int, params))
    elif stage == "poloidal":
        poloidal(folder, int(params[0]))
    elif stage == "compare":
        compare(folder, np.array(params, int).reshape(-1, 2))
    else:
        raise ValueError(stage)
