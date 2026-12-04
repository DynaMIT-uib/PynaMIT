"""Check the poloidal current field at both physical boundaries.

The switch field has zero normal traces; its horizontal poloidal
field is grad_Omega(Y) s'/r. Compare point derivatives of the radial
spline and its variational boundary flux with independent continuation
from the two particular normal fields. All three use the same volume
FACs and sheets. No boundary electric law is adjusted in this test.
"""

import argparse
from pathlib import Path

import numpy as np
from common_poloidal_field import global_source_df, physical_source_df, radial_trial
from experiments.igrf.spectral_energy import (
    poloidal_current_boundary_kernels,
    potential_traces_from_normal,
)
from extend_longitude_potentials import write_packet
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from regular_cap_enrichment import regular_cap_modes
from scipy.interpolate import BSpline
from scipy.linalg import cholesky, solve, solve_triangular, svdvals
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays


def radial_trace_weights(b, r, w, ell):
    """Map f dr to the point and variational values of s' at I,M.

    Here -s''+N s/r²=f and s(I)=s(M)=0. The variational weights are
    discrete homogeneous lifts, equal to one at the chosen endpoint
    and zero at the other. They include work on the two endpoint
    functions omitted from the Dirichlet trial.
    """
    V, D = b(r), b(r, nu=1)
    ends = BSpline(b.t, np.eye(len(b.t) - b.k - 1)[:, [0, -1]], b.k)
    N = ell * (ell + 1)
    A = D.T @ (w[:, None] * D) + N * V.T @ ((w / r**2)[:, None] * V)
    cross = D.T @ (w[:, None] * ends(r, nu=1)) + N * V.T @ ((w / r**2)[:, None] * ends(r))
    point = (V @ solve(A, b([INNER, OUTER], nu=1).T, assume_a="pos")).T
    lifts = ends(r) - V @ solve(A, cross, assume_a="pos")
    return np.stack((point, np.array([1, -1])[:, None] * lifts.T))


def measure(folder, output, degrees):
    """Measure traces on all switch currents, separately from energy."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    basis, modes, _ = regular_cap_modes(folder, geo, pr)
    smooth = basis.coordinates(modes)
    cells, settings = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cells.patches[: -len(settings["held_out_paths"])], transfers=cells.transfers
    )
    h = SHBasis(degrees[1], degrees[1], min_degree=degrees[0], legendre_method="scipy")
    ell = np.asarray(h.n)
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
    coarse, _, _ = radial_trial(14, edges, 6)
    fine, r, w = radial_trial(28, edges, 6)
    levels, inverse = np.unique(ell, return_inverse=True)
    weight = np.array(
        [[radial_trace_weights(b, r, w, lev) for lev in levels] for b in (coarse, fine)]
    )
    # Axes: radial trial, point/work, boundary, harmonic, source.
    count = native["count"] + 90 + smooth["count"] + cap.count
    traces = np.zeros((2, 2, 2, len(ell), count))
    normal = np.zeros((2, len(ell), count))
    for i, (radius, dr) in enumerate(zip(r, w, strict=True)):
        main = global_source_df(geo, h, radius, native, 128, 176)
        broad = global_source_df(geo, h, radius, smooth, 48, 176)
        jdf = physical_source_df(geo, h, radius, main, broad, bundles, cap, (48, 176, 8))
        # Reaction and strong derivative of the SAME radial source.
        wr = np.moveaxis(weight[..., i][:, inverse], 1, -1)
        traces += (-radius * dr) * wr[..., None] * jdf
        normal += dr * poloidal_current_boundary_kernels(ell, radius)[..., None] * jdf
        if i % 32 == 0:
            print("Two-boundary current traces", i + 1, "/", len(r), flush=True)
    # In the particular-field convention the lower scalar jump and
    # upper scalar trace vanish. Subtract its natural normal fields:
    # the signed correcting potential traces are s'(I), s'(M).
    continued = np.stack(potential_traces_from_normal(ell, -normal))
    write_packet(
        output,
        dict(
            spline_traces=traces,
            solid_harmonic_traces=continued,
            natural_normal=normal,
            degree=ell,
            order=h.m,
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            current_labels=settings["current_labels"],
            degrees=degrees,
            radial_panels=[14, 28],
            shells=len(r),
            source_quadrature=dict(inherited=128, regular=48, compact=64, longitude=176),
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output, trace_packet):
    """Compare both horizontal traces on the final switch rates."""
    pr = {}
    b, bm = read_arrays(
        trace_packet, pr, keys=["degree", "spline_traces", "solid_harmonic_traces"]
    )
    a, am = read_arrays(
        folder / "cap-trace-switch-fine-refined-q64-i128-L72-20261125.npz", pr, keys=["rate"]
    )
    d, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert bm["geometry_sha256"] == am["geometry_sha256"] == dm["geometry_sha256"]
    assert bm["current_labels"] == am["parent_labels"] + am["added_labels"]
    L = cholesky(d["physical_drive_gram"], lower=True)
    rate = solve_triangular(L, a["rate"][-1].T, lower=True).T
    ell = b["degree"]
    weight = np.sqrt(ell * (ell + 1) / (2 * ell + 1))
    # grad_Omega(Y) s'/r, sphere RMS in real Schmidt harmonics.
    factor = weight[None, :, None] / np.array([INNER, OUTER])[:, None, None]
    reference = factor * (b["solid_harmonic_traces"] @ rate)
    field = factor * (b["spline_traces"] @ rate)
    error = field - reference
    norm = np.array([svdvals(z)[0] for z in reference])
    relative = np.linalg.svd(error, compute_uv=False)[..., 0] / norm
    write_packet(
        output,
        dict(continued_trace=reference, difference=error, operator_relative=relative),
        dict(
            scope="Actual switch rates only. Two radial discretizations with the same volume current; point spline slope, variational work and particular-field continuation. Not an electric boundary law or a steady solve.",
            geometry_sha256=bm["geometry_sha256"],
            degrees=bm["degrees"],
            radial_panels=bm["radial_panels"],
            axes=["radial trial", "point / variational", "lower / upper"],
            operator_relative=relative.tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--degrees", type=int, nargs=2, metavar=("FIRST", "LAST"))
    mode.add_argument("--compare", type=Path, metavar="TRACES")
    args = p.parse_args()
    if args.compare:
        compare(args.folder, args.output, args.compare)
    else:
        measure(args.folder, args.output, args.degrees)
