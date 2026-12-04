"""Measure upper radial FAC by magnetic trace, tube flux and alpha B_r.

For g = -n x b on the normalized upper sphere, div_S g = j_r. An
arriving sheet is a line measure in j_r, not a large volume density.
With g = grad_S C + n x grad_S D, integration against a harmonic Y
gives int Y j_r dS = -l(l+1)/R^2 int Y C dS. Neither D nor an
independent solid harmonic carries normal current. Compare actual
states and rates, and the two independent virtual ribbon tests. Also
measure the effect of the difference on the three physical drives.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_local_sources import labels_fourier
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from local_current_convergence import restrict_form
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.observe_coupled_fields import (
    OUTER,
    UPPER_CHARTS,
    boundary_quadrature,
    read_arrays,
)
from surface_form import fourier_values, splines
from upper_current_integrity import grazing_line_sources


def upper_current_measures(geo, src, order, nv):
    """Yield conserved FAC, IGRF FAC and the signed grazing sheet."""
    main, coeff = igrf_coefficients()
    br = ((main.n + 1) * OUTER ** (-main.n - 2) * coeff)[:, None]
    P, M, cap = src["degree"], src["m"], src["cap_basis"]
    width, size = 2 * M + 1, (P + 1) * (2 * M + 1)
    raw = src["regular"]
    phases = labels_fourier(np.arange(nv) * (2 * np.pi / nv), cap.order)
    z, w = roots_legendre(order)
    angles, wa, v = (z + 1) * np.pi / 4, w * np.pi / 4, np.arange(nv) * (2 * np.pi / nv)
    # Separate conserved tube flux, alpha B_r, and the signed grazing
    # sheet. Both volume observations use the same physical numerator;
    # B_r is evaluated from IGRF, not reconstructed from tube flux.
    for leg in (0, 1):
        C = raw[(1 + leg) * size : (2 + leg) * size].reshape(P + 1, width, raw.shape[1])[
            : cap.degree + 1, : 2 * cap.order + 1
        ]
        for start in range(0, order, 8):
            angle, weights = angles[start : start + 8], wa[start : start + 8]
            aa, vv = np.broadcast_arrays(angle[:, None], v)
            labels = np.column_stack((aa.ravel(), vv.ravel(), np.zeros(aa.size)))
            x, J = tube_jacobian(geo["cap"], labels)
            x, J = x[:, leg], J[:, :2, leg]
            area = np.linalg.norm(np.cross(J[:, 0], J[:, 1]), axis=1)
            beta = (
                phases @ np.einsum("qpm,pmf->qmf", cap.values(angle), C, optimize=True)
            ).reshape(-1, raw.shape[1])
            flux = current_flux_density(
                geo["cap"]["boundaries"][OUTER],
                aa,
                vv,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
            )[:, 0]
            radial = source_synthesis(x, main, br, method="ducc")[:, 0]
            q = np.repeat(weights, nv) * (2 * np.pi / nv)
            yield (
                x,
                (
                    (0, (q * (1 - 2 * leg) * flux)[:, None] * beta),
                    (1, (q * radial * area / np.sin(aa.ravel()))[:, None] * beta),
                ),
            )
    line, signed, _ = grazing_line_sources(geo, M, nv)
    dI = signed @ (raw[3 * size : 3 * size + width] - raw[3 * size + width :])
    yield line, ((2, dI),)


def compare(folder, history, rotations, drive, output, *, order, nv, trace_order, degree):
    """Test arriving FAC on physical fields and virtual circuits."""
    provenance = {}
    geo, src, _, gh = physical_current_sources(folder, provenance)
    s, hm = read_arrays(
        history,
        provenance,
        keys=["mass", "flux", "added_current_ids", "parent_retained", "all_paired_transform"],
    )
    a, rm = read_arrays(rotations, provenance)
    force, fm = read_arrays(drive, provenance)
    bank, bm = read_arrays(
        folder / "coupled-83-native-upper-current-and-magnetic-traces-20261118.npz", provenance
    )
    _, old = read_arrays(
        folder / "coupled-regular-cap-n083-L096-20261118.npz", provenance, keys=[]
    )
    assert (
        gh
        == hm["geometry_sha256"]
        == rm["geometry_sha256"]
        == fm["geometry_sha256"]
        == bm["geometry_sha256"]
    )
    assert rm["original_z_history"] == hm["sha256"] and bm["trajectory_sha256"] == old["sha256"]
    keep, n, T = s["parent_retained"], s["added_current_ids"][0], s["all_paired_transform"]
    np.testing.assert_array_equal(keep, a["parent_indices"])
    np.testing.assert_array_equal(T, a["order16_transform"])
    # Use the saved embedding: the solve drops four redundant parent
    # coordinates. Every new closed current has zero upper normal FAC.
    native_indices = np.flatnonzero(keep < 83)
    H = restrict_form(s["mass"], n, keep, T)
    F = np.column_stack((s["flux"][-2:, keep], s["flux"][-2:, n:] @ T))
    scale = np.sqrt(np.diag(H))
    Z = solve((H / np.outer(scale, scale)).T, F.T / scale[:, None]) / scale[:, None]
    fields = [*Z[native_indices].T, a["order16_reference_state"][native_indices, 0]]
    names = ["virtual_100km", "virtual_250km", "steady"]
    for axis in rm["axes"]:
        for field in ("state", "rate"):
            difference = a[f"order16_{axis}_{field}"] - a["order16_reference_" + field]
            for time, column in zip(a["times"], difference[native_indices].T, strict=True):
                if field == "rate" or time > 0:
                    names.append(f"{axis}_{field}_{time:g}s")
                    fields.append(column)
    X = np.zeros((83, len(fields)))
    X[keep[native_indices]] = np.column_stack(fields)

    # The CF part of a rigid rotation is grad_S Phi. Its coefficients
    # follow from measured gradient moments, not a fit to the FAC or
    # the ribbons. The product R^-2 in the gradients cancels R^2 dOmega.
    low = SHBasis(24, 24, legendre_method="scipy")
    np.testing.assert_array_equal(low.n, force["degrees"])
    np.testing.assert_array_equal(low.m, force["orders"])
    phi = (
        force["harmonic_direct"][0] / (4 * np.pi * low.n * (low.n + 1) / (2 * low.n + 1))[:, None]
    )
    Y = SHBasis(degree, degree, min_degree=0, legendre_method="scipy")
    current = np.zeros((3, len(Y.n), X.shape[1]))
    work = np.zeros((3, 83, 3))
    for x, measures in upper_current_measures(geo, src, order, nv):
        potentials = source_synthesis(x, low, phi, method="ducc")
        for i, dI in measures:
            work[i] -= dI.T @ potentials
            current[i] += source_pairings(x, Y, dI @ X, method="ducc")

    # Integrate the continuous magnetic trace in its actual joined
    # representation. Integration by parts on the WHOLE sphere includes
    # any distributional divergence without differentiating a sheet.
    k, m, _, _, p = bm["source_rule"]
    spline = splines(k, p)
    nb = len(spline.c)
    C = bank["hodge"][:, :, 0] @ X
    magnetic = np.zeros_like(current[0])
    for tab, weight in boundary_quadrature(
        old["options"], geo, upper=True, order=trace_order, longitudes=nv
    ):
        patch = UPPER_CHARTS.index(("cap", int(tab["leg"][0])))
        rows = C[patch * (nb - 1) : patch * (nb - 1) + nb]
        if patch == 0:
            rows = rows[::-1]
        u = tab["labels"][::nv, 0] * (2 / np.pi)
        value = (spline(u) @ rows.reshape(nb, -1)).reshape(len(u), 2 * m + 1, -1)
        scalar = fourier_values(value, nv).reshape(len(weight), -1)
        magnetic += source_pairings(tab["points"], Y, weight[:, None] * scalar, method="ducc")
    magnetic *= (-Y.n * (Y.n + 1) / OUTER**2)[:, None]
    native = force["native_direct"][0]
    unit = (
        1e3
        * (rm["drive_scale"] - 1)
        * rm["units"]["magnetic_scale_T"]
        * rm["units"]["reference_radius_m"] ** 2
    )
    restored = work[:2] + work[2]
    change = -unit * (X[:, :2].T @ (restored - native))
    np.testing.assert_allclose(
        -unit * X[:, :2].T @ native, a["order16_upper_CF_DF_step_mV"][0, -2:], rtol=1e-7, atol=2e-3
    )
    positive = Y.n != 0
    norm = np.sqrt((2 * Y.n[positive] + 1) / (4 * np.pi))[:, None]
    signed = current[:2] + current[2]
    amplitudes = np.linalg.norm(norm * signed[0, positive], axis=0)
    error = np.linalg.norm(norm * (signed[:, positive] - magnetic[positive]), axis=1)
    assert np.all(amplitudes > 0)
    relative = error / amplitudes
    write_packet(
        output,
        dict(
            current_moments=current,
            magnetic_moments=magnetic,
            native_work=native,
            current_work=work,
            fields=X,
            names=names,
            degrees=Y.n,
            orders=Y.m,
            projected_error=error,
            projected_source=amplitudes,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            trajectory_sha256=rm["sha256"],
            parent_assembly_sha256=hm["sha256"],
            rule=[order, nv, trace_order],
            probe_degree=degree,
            columns=names,
            source_axes=["conserved cap FAC", "IGRF alpha B_r cap FAC", "signed common sheet"],
            work_sign="int g.grad Phi = -int Phi j_r",
            current_units="Normalized integrated current; multiply by B*L/mu0 for A on physical states, A/s on rates. First two columns are virtual tests.",
            native_current_work_relative=[
                float(np.linalg.norm(f - native) / np.linalg.norm(native)) for f in restored
            ],
            remote_switch_change_mV=change.tolist(),
            current_relative_by_field=relative.tolist(),
            max_net_current_by_source=np.max(abs(signed[:, ~positive]), axis=(1, 2)).tolist(),
            provenance=provenance,
        ),
        source=__file__,
    )
    print("CF switch change (mV, conserved and IGRF):", change.tolist(), flush=True)
    print("Worst resolved projected current errors:", relative.max(axis=1).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "history", "rotations", "drive", "output"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--rule", type=int, nargs=3, required=True, metavar=("SOURCE", "LONGITUDES", "TRACE")
    )
    p.add_argument("--degree", type=int, default=24)
    opts = p.parse_args()
    compare(
        opts.folder,
        opts.history,
        opts.rotations,
        opts.drive,
        opts.output,
        order=opts.rule[0],
        nv=opts.rule[1],
        trace_order=opts.rule[2],
        degree=opts.degree,
    )
