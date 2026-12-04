"""Test a drive-independent refinement of the upper-connected FACs.

Use ordinary bounded tube profiles already available in CurrentBasis.
Measure the *same* alpha at both ends using the local IGRF B_r and
surface Jacobian. Compare the work on the full smooth voltage family,
not just the manufactured null drive. This is source preparation and
a necessary coverage test, not a re-solved magnetic trajectory.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from closed_local_sources import labels_fourier
from current_basis import CurrentBasis
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from scipy.linalg import cholesky, solve_triangular, svdvals
from scipy.special import roots_legendre
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def endpoint_work(geo, basis, modes, p, m, seed, order, nv):
    """Integrate regular FAC, its norm and work at both mapped ends."""
    z, w = roots_legendre(order)
    angle, wa = (z + 1) * np.pi / 4, w * np.pi / 4
    v = np.arange(nv) * 2 * np.pi / nv
    V = labels_fourier(v, m)
    primitive = basis.embedding @ modes
    width = 2 * m + 1
    main, coeff = igrf_coefficients()
    g = (main.n + 1) * coeff
    work = np.zeros((2, modes.shape[1], len(seed.n)))
    net = np.zeros((2, 2, modes.shape[1]))
    absolute = np.zeros_like(net)
    gram = np.zeros((modes.shape[1], modes.shape[1]))
    for leg in (0, 1):
        name = f"cap{leg}"
        C = primitive[basis.slices[name]].reshape(*basis.shapes[name], -1)[1 : p + 3, :width]
        for start in range(0, order, 8):
            a = angle[start : start + 8]
            aa, vv = np.broadcast_arrays(a[:, None], v)
            # beta = sin(a) alpha. All nodes are strictly interior.
            Q = (
                basis.cap_polynomials.values(a, phases=np.arange(width))[:, 1 : p + 3]
                / np.sin(a)[:, None, None]
            )
            alpha = (V @ np.einsum("qpm,pmk->qmk", Q, C, optimize=True)).reshape(aa.size, -1)
            for end, r in enumerate((OUTER, INNER)):
                pts, J = tube_jacobian(
                    geo["cap"], np.column_stack((aa.ravel(), vv.ravel(), np.full(aa.size, end)))
                )
                x, J = pts[:, leg], J[:, :2, leg]
                area = (
                    np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=1)
                    * np.repeat(wa[start : start + 8], nv)
                    * 2
                    * np.pi
                    / nv
                )
                Br = source_synthesis(x, main, (g * r ** (-main.n - 2))[:, None], method="ducc")[
                    :, 0
                ]
                j = Br[:, None] * alpha
                flux = area[:, None] * j
                if end == 0:
                    # Phi is a function on the upper sphere, carried
                    # unaltered to each conjugate lower endpoint.
                    potential = (
                        Br[:, None] ** 2 * spherical_arrays(x, seed, include_gradient=False)[2]
                    )
                    gram += j.T @ flux
                net[end, leg] += flux.sum(0)
                absolute[end, leg] += abs(flux).sum(0)
                work[end] -= flux.T @ potential
    return work, gram, net, absolute


def prepare(folder, coverage, output):
    """Measure nested regular source spaces before magnetic assembly."""
    pr = {}
    tests, tm = read_arrays(coverage, pr)
    _, pm = read_arrays(folder / "coupled-regular-cap-n083-L096-20261118.npz", pr, keys=[])
    path = Path(pm["geometry"])
    with path.open("rb") as f:
        pr[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert pr[str(path)] == pm["geometry_sha256"] == tm["geometry_sha256"]
    geo = load_tube_geometry(path)
    basis = CurrentBasis(geo, **pm["current_basis"])
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    np.testing.assert_array_equal(seed.m, tests["seed_order"])
    pmax, mmax = 5, 5
    modes = basis.regular_cap_modes(pmax, mmax)
    labels = np.indices((2, pmax + 1, 2 * mmax + 1)).reshape(3, -1).T[1:]
    measures = [
        endpoint_work(geo, basis, modes, pmax, mmax, seed, q, v) for q, v in ((48, 192), (80, 288))
    ]
    A, G, net, absolute = measures[-1]
    R = cholesky(tests["physical_drive_gram"])
    raw = tests["raw_current_load"]
    old = raw[-1, 0, tests["active"]]
    reference = solve_triangular(R.T, old.T, lower=True).T
    Rn = np.linalg.norm(reference, axis=1)
    Z = tests["seed8_invisible_space"]
    rows = []
    for p, m in ((0, 1), (1, 2), (2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (5, 5)):
        idx = np.flatnonzero((labels[:, 1] <= p) & (labels[:, 2] <= 2 * m))
        # Same current directions as the smaller construction, not an
        # interpolation or change of initial conditions.
        np.testing.assert_allclose(
            modes[:, idx], basis.regular_cap_modes(p, m), rtol=2e-13, atol=2e-13
        )
        L = cholesky(G[np.ix_(idx, idx)], lower=True)
        Fn = solve_triangular(L, A[0, idx], lower=True)
        Fn0 = solve_triangular(L, measures[0][0][0, idx], lower=True)
        sig = svdvals(Fn @ Z) / (np.sqrt(4 * np.pi) * OUTER**2)
        delta = np.linalg.norm((Fn - Fn0) @ Z, 2) / (np.sqrt(4 * np.pi) * OUTER**2)
        # All 81 input gradients: whiten by physical E RMS. Normalize
        # each test row before the rank comparison (not in the ODE).
        extra = solve_triangular(R.T, Fn.T, lower=True).T
        additional_norm = np.linalg.norm(extra, axis=1)

        def augmented(work, previous, factor=L, row_scale=additional_norm):
            new = solve_triangular(factor, work, lower=True)
            upper = solve_triangular(R.T, previous.T, lower=True).T
            added = solve_triangular(R.T, new.T, lower=True).T
            return np.vstack((upper / Rn[:, None], added / row_scale[:, None]))

        full = augmented(A[0, idx], old)
        sv = svdvals(full)
        variations = [
            np.linalg.norm(full - augmented(work, previous), 2)
            for work, previous in (
                (measures[0][0][0, idx], raw[0, 0, tests["active"]]),
                (A[1, idx], raw[-1, 1, tests["active"]]),
            )
        ]
        rows.append(
            dict(
                radial_degree=p,
                longitude_order=m,
                added=len(idx),
                minimum_missing_space_coupling=0.0 if len(idx) < Z.shape[1] else float(sig[-1]),
                maximum_missing_space_coupling=float(sig[0]),
                missing_space_rule_change=float(delta),
                all_81_minimum_singular_value=0.0 if len(full) < len(seed.n) else float(sv[-1]),
                all_81_rule_change=variations[0],
                all_81_endpoint_and_flux_change=variations[1],
            )
        )
    save = dict(
        native_cap_modes=modes,
        labels_leg_p_phase=labels,
        upper_and_lower_work=A,
        current_gram=G,
        net_by_leg=net,
        absolute_by_leg=absolute,
        coarse_upper_and_lower_work=measures[0][0],
        coarse_current_gram=measures[0][1],
    )
    total = np.maximum(absolute[0], absolute[1])
    carrying = total > 0
    write_packet(
        output,
        save,
        dict(
            scope=__doc__,
            geometry_sha256=tm["geometry_sha256"],
            original_trajectory_sha256=tm["original_trajectory_sha256"],
            coverage_sha256=tm["sha256"],
            current_basis=pm["current_basis"],
            rules=[[48, 192], [80, 288]],
            rows=rows,
            charge_relative=float(np.max(abs(net.sum(1)) / absolute.sum(1))),
            transported_flux_relative=float(
                np.max(abs(net[0] - net[1])[carrying] / total[carrying])
            ),
            mapped_work_relative=float(np.linalg.norm(A[1] - A[0]) / np.linalg.norm(A[0])),
            provenance=pr,
        ),
        source=__file__,
    )
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "coverage", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    prepare(args.folder, args.coverage, args.output)
