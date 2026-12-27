"""Use the grazing identity as a trial-space relation for a wind.

The pole of the volume current is tied to the magnetic field and
the sheet voltages of the *unknown* solution. Keep the line terms.
Use the same subspace for tests and trials at each frequency, then
measure the unprojected equations and an independent edge estimate.
"""

import json
import sys
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.constants import EARTH_RADIUS_M
from scipy.linalg import block_diag, cho_factor, cho_solve, solve

from experiments.gap_native import common_pole as P
from experiments.gap_native import common_trace as T
from experiments.gap_native import graded_currents as C
from experiments.gap_native import lower_igrf as L
from experiments.gap_native import order_study as S
from experiments.gap_native import paired_traces as R
from experiments.gap_native.igrf_pairing import RM, fields
from experiments.gap_native.paired_boundary import paired_grid
from experiments.gap_native.rim_dipole import OMEGA
from pynamit.simulation.electrodynamics.gap_currents import gap_current_items


def change_load(base, folder, output, upper):
    """Replace upper work after eliminating the lower stream."""
    with np.load(folder / "reduced.npz") as data:
        D, f = data["D"], data["f"]
    with np.load(base / "load-12-48.npz") as data:
        free = S.balanced(data["net"])
    nf = free.shape[1]
    for degree, sign in ((48, -1), (upper, 1)):
        with np.load(base / f"load-12-{degree}.npz") as data:
            phi = data["phi"]
            loss = (data["K"] @ phi).T @ phi
        D[:nf, :nf] += sign * (free.T @ loss @ free)
    np.savez(output / "reduced", D=D, f=f)


def surface_maps(base, output, order, degree, upper=48, *, magnetic_degree=16):
    """Eliminate the upper voltage before evaluating edge fields."""
    items = gap_current_items(order, 8, degree)
    nf = len(items)
    basis = SHBasis(magnetic_degree, magnetic_degree)
    load = base / f"load-12-{upper}.npz"
    keep, net, H, _, outer, _ = L.closed_magnetic_terms(base, magnetic_degree, np.arange(nf), load)
    free = S.balanced(net)
    Q = block_diag(free, np.eye(len(basis.n)))
    beta = basis.n[:, None] * (outer.T @ Q)
    magnetic = Q.T @ H @ Q
    del H, outer
    with np.load(load) as data:
        K = data["K"]
        flux = data["flux"][:, keep]
        phi = data["phi"][:, :nf]
    psi = -cho_solve(cho_factor(K.T, overwrite_a=True), flux) / T.IMPEDANCE**2
    del K, flux
    psi = psi @ (((basis.n + 1) / RM)[:, None] * beta)
    phi = phi @ Q[:nf]
    if upper != 48:
        # Evaluate the subspace on the common degree-48 chart.
        selected = S.load_indices(12, upper)
        shape = (len(S.load_indices(12, 48)), len(magnetic))
        padded = np.zeros(shape)
        padded[selected] = phi
        phi = padded
        padded = np.zeros(shape)
        padded[selected] = psi
        psi = padded
    np.savez(output / "maps", phi=phi, psi=psi, beta=beta, H=magnetic, net=net)


def traces(base, output, order, degree, *, magnetic_degree=16):
    """Map a balanced current to the two sides of the trace law."""
    items = gap_current_items(order, 8, degree)
    nf = len(items)
    basis = SHBasis(magnetic_degree, magnetic_degree)
    with np.load(output / "maps.npz") as data:
        free = S.balanced(data["net"])
        phi, psi, beta, magnetic = (data[k] for k in ("phi", "psi", "beta", "H"))
    pivot = np.argmax(np.count_nonzero(free, axis=1))
    Q = block_diag(free, np.eye(len(basis.n)))
    # The volume density can be singular. Only the chart
    # and line terms are required for the upper traces.
    with np.load(base / "signed-64-64.npz") as raw:
        top = {key: raw[key] for key in raw.files if key != "jr"}
    grid = paired_grid(top, 64)
    _, z, _, longitude = grid
    field, _ = fields(fixed_igrf=True)
    scale = RM + field.apex.RE * 1e3 - EARTH_RADIUS_M
    resistance, inductance = P.leg_impedances(field, longitude, 32)
    geometry = [P.rim_coefficients(top, grid, j) for j in (1, 2)]
    direct = C.limits(items, longitude, 1)[0] @ Q[:nf]
    # All static operators are real. The westward map is the
    # complex conjugate of the eastward map, at fixed current.
    expected = np.empty((2, *direct.shape), complex)
    for start in range(0, len(magnetic), 48):
        cut = slice(start, start + 48)
        values = P.upper_limits(
            top, grid, phi[:, cut], 1j * OMEGA[0] * psi[:, cut], beta[:, cut], basis
        )
        for i, geo in enumerate(geometry):
            rim = {k: R.edge(v, z, i + 1) for k, v in values.items()}
            terms = P.prediction(geo, rim, resistance, inductance, scale, OMEGA[0])
            expected[i, ..., cut] = terms.sum(axis=0) / geo["br"][..., None]
    heights = np.array([0.01, 1.0, 100.0, 1000.0])
    bands = np.stack([C.bands(field, items, longitude, 1, scale, h) @ Q[:nf] for h in heights])
    line = (top["sheet_current"].T @ Q[:nf]).reshape(direct.shape)
    np.savez(
        output / "trace",
        direct=direct,
        prediction=expected,
        br=geometry[0]["br"],
        heights=heights,
        bands=bands,
        line=line,
        H=magnetic,
        pivot=pivot,
        longitude=longitude,
    )


def longitude_modes(longitude, order):
    """Give the real orthonormal rows for a uniform periodic grid."""
    angle = np.arange(1, order + 1)[:, None] * longitude
    return np.vstack(
        (np.ones(len(longitude)), np.sqrt(2) * np.cos(angle), np.sqrt(2) * np.sin(angle))
    ) / np.sqrt(len(longitude))


def solve_wind(A, force, constraint):
    """Keep all virtual work within the trace-compatible space.

    Use a Schur complement for the constraint C x = 0. For a
    nonsymmetric Hall load the correction solves A, not A*.
    """
    norm = np.linalg.norm(constraint, axis=1)
    C = constraint / norm[:, None]
    states = solve(A, np.column_stack((force, C.conj().T)))
    free, lift = states[:, : -len(C)], states[:, -len(C) :]
    if force.ndim == 1:
        free = free[:, 0]
    reaction = solve(C @ lift, C @ free)
    constrained = free - lift @ reaction
    return free, constrained, C.conj().T @ reaction


def longitude_rms(v):
    """Take a complex rms over the last, longitude axis."""
    return np.sqrt(np.mean(abs(v) ** 2, axis=-1))


def current_indices(data, order, cap, degree, retained, *, magnetic_count=16 * 18, closed_count=8):
    """Select a nested space while preserving the balance pivot.

    The cap degree may be common or specified per longitude order.
    """
    degree = np.broadcast_to(degree, (order + 1,))
    if degree.dtype.kind not in "iu" or np.any((degree < 0) | (degree > cap)):
        raise ValueError("Use integer cap degrees in the assembled range.")
    if not 1 <= closed_count <= 8:
        raise ValueError("Choose one to eight closed-field profiles.")
    items = gap_current_items(order, 8, cap)
    pivot = int(data["pivot"])
    use = [
        m <= retained
        and (kind not in ("north", "south") or k <= degree[m])
        and (kind != "closed" or k < closed_count)
        for kind, k, m, _ in items
    ]
    if not use[pivot]:
        raise ValueError("The balancing current is absent.")
    return np.flatnonzero(np.r_[np.delete(use, pivot), np.ones(magnetic_count, bool)])


def measure(data, folder, order, cap, degree, retained):
    """Compare directly computed, projected and held-out currents."""
    keep = current_indices(data, order, cap, degree, retained)
    take = np.ix_(keep, keep)
    H = data["H"][take]
    with np.load(folder / "reduced.npz") as raw:
        D, f = raw["D"][take], raw["f"][keep]
    scale = np.sqrt(D.diagonal())
    force = f / scale
    H /= np.outer(scale, scale)
    D /= np.outer(scale, scale)
    metric = (D + D.T) / 2 + abs(OMEGA[0]) * H
    factor = cho_factor(metric)
    modes = longitude_modes(data["longitude"], retained)
    direct = data["direct"][:, :, keep] / scale
    prediction = data["prediction"][..., keep] / scale
    report = dict(order=retained, cap=degree, cases=[])
    for omega in OMEGA:
        A = D + 1j * omega * H
        maps = prediction if omega > 0 else prediction.conj()
        restriction = (modes @ (direct - maps[0])).reshape(-1, len(force))
        free, x, reaction = solve_wind(A, force, restriction)
        delta = x - free
        residual = A @ x - force
        # Test the discarded equations in the work norm, retaining
        # the conjugate forcing and both work terms independently.
        untested = np.vdot(residual, cho_solve(factor, residual)).real
        input_norm = np.vdot(force, cho_solve(factor, force)).real
        # A bounded volume current has zero pole, with the
        # same two lines. Use it as a falsification control.
        _, regular, _ = solve_wind(A, force, (modes @ direct).reshape(-1, len(force)))
        omitted = A @ regular - force
        work = np.vdot(x, D @ x)
        result = dict(
            original_equation=np.linalg.norm(A @ free - force) / np.linalg.norm(force),
            projected_equation=np.linalg.norm(residual + reaction) / np.linalg.norm(force),
            balance=abs(np.vdot(x, force).real / work.real - 1),
            work_residual=np.sqrt(untested / input_norm),
            bounded_residual=np.sqrt(
                np.vdot(omitted, cho_solve(factor, omitted)).real / input_norm
            ),
            bounded_predicted_nA_m2=(
                1e9 * longitude_rms(data["br"] * (maps[0] @ regular))
            ).tolist(),
            change=np.sqrt(
                np.vdot(delta, metric @ delta).real / np.vdot(free, metric @ free).real
            ),
            restriction=np.linalg.norm(restriction @ x) / np.linalg.norm(restriction @ free),
            loss_relative=work.real / np.vdot(free, D @ free).real - 1,
        )
        for label, y in (("free", free), ("constrained", x)):
            intercept = direct @ y
            raw = data["br"] * intercept
            expected = data["br"] * (maps[0] @ y)
            check = data["br"] * (maps[1] @ y)
            result[label] = dict(
                direct_nA_m2=(1e9 * longitude_rms(raw)).tolist(),
                complex=np.stack((raw.real, raw.imag), axis=-1).tolist(),
                trace_shift=(longitude_rms(check - expected) / longitude_rms(expected)).tolist(),
                expected_nA_m2=(1e9 * longitude_rms(expected)).tolist(),
                relative=(longitude_rms(raw - expected) / longitude_rms(raw)).tolist(),
                shifted_relative=(longitude_rms(raw - check) / longitude_rms(raw)).tolist(),
            )
        for name in ("bands", "line"):
            op = data[name][..., keep] / scale
            value = op @ x
            baseline = op @ free
            result[name] = dict(
                A_rad=longitude_rms(value).tolist(),
                change=(longitude_rms(value - baseline) / longitude_rms(baseline)).tolist(),
                complex=np.stack((value.real, value.imag), axis=-1).tolist(),
            )
        report["cases"].append(result)
    return report


def sweep(output, folder, order, cap, first, last, *, longitude=False):
    """Report levels in small batches of dense complex solves."""
    with np.load(output / "trace.npz") as archive:
        data = dict(archive)
    for level in range(first, last + 1, 2):
        degree, retained = (cap, level) if longitude else (level, order)
        result = measure(data, folder, order, cap, degree, retained)
        tag = f"m{retained}" if longitude else f"p{degree}"
        print(
            tag,
            [
                (v["work_residual"], v["change"], v["constrained"]["relative"])
                for v in result["cases"]
            ],
        )
        (output / f"{tag}.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    stage, directory, archive, *args = sys.argv[1:]
    root, base = Path(directory), Path(archive)
    root.mkdir(exist_ok=True)
    if stage == "load":
        change_load(base, Path(args[0]), root, int(args[1]))
    elif stage == "maps":
        surface_maps(base, root, *map(int, args))
    elif stage == "traces":
        traces(base, root, *map(int, args))
    elif stage in ("sweep", "longitude"):
        sweep(root, base, *map(int, args), longitude=stage == "longitude")
    else:
        raise ValueError(stage)
