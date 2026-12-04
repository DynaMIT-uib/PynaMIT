"""Identify smooth upper voltages invisible to the current space.

For a pure gradient drive, work is -int Phi j_r, including line FAC.
Neither a closed current nor a current-free magnetic potential can
receive it. Use Phi = B_r^2 Y_lm: its tangential gradient vanishes
linearly at grazing, so the ideal normal extension remains bounded.
Select the smoothest undriven combination without using ANY circuit,
then apply it to the coupled ODE and measure the physical arc voltages.
This is a manufactured challenge to the trial space, not an MHD drive
prediction or a replacement forcing for the three rotation trajectories.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.surface_scalar import fourier
from extend_longitude_potentials import write_packet
from kompe import SHBasis, gauss_legendre_grid
from local_current_convergence import restrict_form
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cholesky, eigh, solve_triangular, svd
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_faraday import observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import (
    OUTER,
    UPPER_CHARTS,
    boundary_quadrature,
    read_arrays,
    splines,
)
from scripts.tools.solve_coupled_current_potential import magnetic_step
from upper_fac_transfer import upper_current_measures


def load_moments(geo, src, modes, br, order, nv):
    """Pair upper voltages against volume and line currents."""
    main, field = br
    work = np.zeros((3, src["regular"].shape[1], len(modes.n)))
    for x, measures in upper_current_measures(geo, src, order, nv):
        radial = source_synthesis(x, main, field, method="ducc")
        values = radial**2 * spherical_arrays(x, modes, include_gradient=False)[2]
        for part, dI in measures:
            work[part] -= dI.T @ values
    return work[:2] + work[2]


def magnetic_gradient_work(geo, options, bank, rule, Y, potentials, order, nv):
    """Measure -C Delta_S Phi using the native magnetic trace."""
    k, m, _, _, p = rule
    basis = splines(k, p)
    nb = len(basis.c)
    V = fourier(np.arange(nv) * 2 * np.pi / nv, m)[0]
    nodal = np.zeros((*bank.shape[:2], potentials.shape[1]))
    lap = (Y.n * (Y.n + 1) / OUTER**2)[:, None] * potentials
    for tab, weight in boundary_quadrature(options, geo, upper=True, order=order, longitudes=nv):
        chart = UPPER_CHARTS.index(("cap", int(tab["leg"][0])))
        rows = chart * (nb - 1) + np.arange(nb)
        if chart == 0:
            rows = rows[::-1]
        u = tab["labels"][::nv, 0] * 2 / np.pi
        D = source_synthesis(tab["points"], Y, lap, method="ducc") * weight[:, None]
        moments = D.reshape(len(u), nv, -1).transpose(0, 2, 1) @ V
        nodal[rows] += (basis(u).T @ moments.transpose(0, 2, 1).reshape(len(u), -1)).reshape(
            nb, 2 * m + 1, -1
        )
    return bank[:, :, 0].reshape(-1, bank.shape[-1]).T @ nodal.reshape(-1, potentials.shape[1])


def compare(folder, assembly, rotations, ribbons, output):
    """Test drive coverage, bounded sources and coupled evolutions."""
    pr = {}
    s, hm = read_arrays(
        assembly,
        pr,
        keys=[
            "parent_retained",
            "added_current_ids",
            "all_paired_transform",
            "mass",
            "work",
            "times",
            "voltage",
            "flux",
        ],
    )
    _, rm = read_arrays(rotations, pr, keys=[])
    obs, om = read_arrays(ribbons, pr, keys=["q64_electric_V", "q64_flux_Wb"])
    geo, src, _, gh = physical_current_sources(folder, pr)
    bank, bm = read_arrays(
        folder / "coupled-83-native-upper-current-and-magnetic-traces-20261118.npz", pr
    )
    _, base = read_arrays(folder / "coupled-regular-cap-n083-L096-20261118.npz", pr, keys=[])
    rot, rotm = read_arrays(
        folder / "three-rigid-rotation-drive-strength-and-work-q8-v384-20261119.npz", pr
    )
    assert all(p["geometry_sha256"] == gh for p in (hm, rm, om, base, bm, rotm))
    assert hm["sha256"] == rm["original_z_history"] == om["trajectory_sha256"]
    assert base["sha256"] == bm["trajectory_sha256"]
    keep, n, T = s["parent_retained"], s["added_current_ids"][0], s["all_paired_transform"]
    raw = src["regular"]
    block = (src["degree"] + 1) * (2 * src["m"] + 1)
    native = keep[keep < raw.shape[1]]
    active = native[np.any(raw[block:, native] != 0, axis=0)]

    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    main, coeff = igrf_coefficients()
    br = (main, ((main.n + 1) * OUTER ** (-main.n - 2) * coeff)[:, None])
    max_degree = 2 * main.max_degree + seed.max_degree
    Y = SHBasis(max_degree, max_degree, min_degree=0, legendre_method="scipy")
    grid = gauss_legendre_grid(max_degree + 3)
    a, v = np.deg2rad(grid.theta), np.deg2rad(grid.phi)
    normal = np.column_stack((np.sin(a) * np.cos(v), np.sin(a) * np.sin(v), np.cos(a)))
    radial = source_synthesis(normal, *br, method="ducc")[:, 0]
    values = radial[:, None] ** 2 * spherical_arrays(normal, seed, include_gradient=False)[2]
    w = grid.area_weights
    ell = Y.n
    N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    phi = source_pairings(normal, Y, w[:, None] * values) / omega[:, None]
    gram = phi.T @ ((N * omega / (4 * np.pi * OUTER**2))[:, None] * phi)
    rough = phi.T @ ((N * N * omega / (4 * np.pi * OUTER**2))[:, None] * phi)
    # A complementary *source* family on these tubes: j_r = Br^2
    # (Phi-<Phi>_Br^2), alpha = Br (Phi-<Phi>_Br^2). Every mode is
    # balanced and tends to zero at grazing; no new sheet is needed.
    weight = w * radial**2
    bounded = values - (weight @ values) / np.sum(weight)
    complement = bounded.T @ (weight[:, None] * bounded)
    np.testing.assert_allclose(weight @ bounded, 0, atol=2e-14)

    loads = np.stack([load_moments(geo, src, seed, br, q, nv) for q, nv in ((56, 224), (96, 320))])
    u = rm["units"]
    # One step has tangential RMS 0.15 mV/m. Electric integrals use
    # B*L^2, not B*L: dl is in units of the reference radius.
    strength = 0.15e-3 / (u["magnetic_scale_T"] * u["reference_radius_m"])
    unit = u["magnetic_scale_T"] * u["reference_radius_m"] ** 2
    rows, chosen, data = [], [], {}
    for order in (7, 8):
        idx = np.flatnonzero(seed.n <= order)
        # Keep the guaranteed algebraic null of the rectangular matrix:
        # no threshold on singular values, and no truncation of the ODE.
        R = cholesky(gram[np.ix_(idx, idx)])
        B = solve_triangular(R.T, loads[-1, 0][active][:, idx].T, lower=True).T
        row_norm = np.linalg.norm(B, axis=1)
        assert np.all(row_norm > 0) and len(idx) > len(active)
        _, sv, Vh = svd(B / row_norm[:, None], full_matrices=True)
        Z = solve_triangular(R, Vh[len(active) :].T)
        smoothness, directions = eigh(Z.T @ rough[np.ix_(idx, idx)] @ Z)
        null = np.zeros((len(seed.n), Z.shape[1]))
        null[idx] = Z
        c = null @ directions[:, 0]
        c *= np.sign(c[np.argmax(abs(c))])
        chosen.append(c)
        spectrum = np.bincount(ell, weights=N * omega * (phi @ c) ** 2)
        cumulative = np.cumsum(spectrum) / spectrum.sum()
        # This projection measures how much of each original rotation
        # lies in these invisible applied gradients; it is not a claim
        # that this accounts for the original closed-loop discrepancy.
        low = (ell > 0) & (ell <= 24)
        np.testing.assert_array_equal(Y.m[low], rot["orders"])
        pair = (phi[low] @ null).T @ rot["harmonic_direct"][0] / (4 * np.pi * OUTER**2)
        fraction = np.sum(pair**2, axis=0) / np.diag(rot["tangential_E_RMS_gram"])
        # Strict positive definiteness comes from a weighted covariance:
        # Br^2 Y cannot be constant except for the zero combination.
        cholesky(complement[np.ix_(idx, idx)])
        rows.append(
            dict(
                seed_degree=order,
                dimension=len(idx),
                active_source_count=len(active),
                guaranteed_null_dimension=null.shape[1],
                drive_null_row_error=float(
                    abs((B / row_norm[:, None]) @ Vh[len(active) :].T).max()
                ),
                ell_effective=float((np.sqrt(1 + 4 * smoothness[0]) - 1) / 2),
                ell_90=int(np.searchsorted(cumulative, 0.90)),
                ell_99=int(np.searchsorted(cumulative, 0.99)),
                null_fraction_of_rotation_E_squared=fraction.tolist(),
                smallest_row_normalized_singular_value=float(sv[-1]),
            )
        )
        data[f"seed{order}_electric_energy_fraction_by_degree"] = spectrum / spectrum.sum()
        data[f"seed{order}_invisible_space"] = null
    currents = np.column_stack(chosen)
    selected = strength * (phi @ currents)
    source = strength * (loads @ currents)
    independent = [
        magnetic_gradient_work(
            geo, base["options"], bank["hodge"], bm["source_rule"], Y, selected, q, v
        )
        for q, v in ((3, 224), (6, 320))
    ]

    # Signed endpoint difference is exact for this gradient. Check it
    # once by integrating the actual tangential field along each arc.
    paths = om["paths"][:12]
    arc, direct = np.zeros((20, len(chosen))), np.zeros((20, len(chosen)))
    knots = observation_knots(base["options"])
    for i, (region, leg, _, _, ub, vb) in enumerate(paths):
        if region == "cap":
            labels = np.column_stack((np.arcsin(np.sqrt(1 - OUTER / np.array(ub))), vb, [0, 0]))
            x = tube_jacobian(geo["cap"], labels)[0][:, leg]
            ends = source_synthesis(x, Y, selected, method="direct")
            arc[i] = unit * (ends[0] - ends[1])
            for is_upper, tab, dl in ribbon_paths(geo, region, leg, ub, vb, knots, order=36)[0]:
                if is_upper:
                    # The l=0 potential contributes exactly no gradient.
                    pos = ell > 0
                    Ys = SHBasis(max_degree, max_degree, legendre_method="scipy")
                    grad = source_synthesis(
                        tab["points"],
                        Ys,
                        np.stack((selected[pos], np.zeros_like(selected[pos]))),
                        vector=True,
                        method="ducc",
                    )
                    direct[i] = unit * np.einsum("pck,pc->k", grad, dl) / OUTER
    np.testing.assert_allclose(direct, arc, rtol=2e-7, atol=2e-6)
    E = np.vstack((obs["q64_electric_V"], unit * s["voltage"]))
    F = np.vstack((obs["q64_flux_Wb"], unit * s["flux"]))
    E, F = [np.column_stack((A[:, keep], A[:, n:] @ T)) for A in (E, F)]
    H, W = [restrict_form(s[key], n, keep, T) for key in ("mass", "work")]
    forcing = np.zeros((len(H), len(chosen)))
    forcing[np.flatnonzero(keep < raw.shape[1])] = independent[-1][native]
    # These are step-induced changes about the already equilibrated
    # physical state. Do not replace the residual by the imposed arc.
    for j, row in enumerate(rows):
        x, v, _, _ = magnetic_step(H, W, -forcing[:, j], s["times"])
        electric = E @ x + arc[:, [j]]
        magnetic = F @ v
        cap = np.array([p[0] == "cap" for p in paths] + [False] * 8)
        row.update(
            cap_endpoint_RMS_V=float(np.sqrt(np.mean(arc[cap, j] ** 2))),
            cap_induced_faraday_RMS_V=np.sqrt(
                np.mean((electric[cap] + magnetic[cap]) ** 2, axis=0)
            ).tolist(),
            max_electrical_response_V=float(abs(E @ x).max()),
            max_flux_rate_response_V=float(abs(magnetic).max()),
            max_direct_arc_error_V=float(abs((arc - direct)[:, j]).max()),
        )
        data.update(
            {
                f"seed{row['seed_degree']}_{k}": val
                for k, val in dict(
                    induced_state=x, induced_rate=v, electric_V=electric, magnetic_V=magnetic
                ).items()
            }
        )
    write_packet(
        output,
        dict(
            **data,
            times=s["times"],
            parent_indices=keep,
            transform=T,
            active=active,
            raw_current_load=loads,
            selected_source_load=source,
            selected_magnetic_load=np.array(independent),
            harmonic_degree=ell,
            harmonic_order=Y.m,
            selected_sh_potential=selected,
            seed_degree=seed.n,
            seed_order=seed.m,
            selected_seed=currents,
            current_completion_gram=complement,
            physical_drive_gram=gram,
            arc_V=arc,
            direct_arc_V=direct,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            original_trajectory_sha256=rm["sha256"],
            assembly_sha256=hm["sha256"],
            source_rules=[[56, 224], [96, 320]],
            magnetic_rules=[[3, 224], [6, 320]],
            RMS_step_mV_per_m=0.15,
            axes="Source controls: tube flux and alpha B_r; same explicit grazing line. Rows use separate pure-gradient steps.",
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "assembly", "rotations", "ribbons", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    compare(args.folder, args.assembly, args.rotations, args.ribbons, args.output)
