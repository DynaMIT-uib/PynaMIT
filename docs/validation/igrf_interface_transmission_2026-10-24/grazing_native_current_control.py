"""Resolve inherited FAC and sheet flux before testing shell Ampère.

Hold longitude fixed while resolving the actual degree-64 source in
the meridional coordinate, then vary longitude separately. These are
integrals of the conserved currents, not fits to the magnetic field.
"""

import argparse
from pathlib import Path

import numpy as np
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from open_cap_observer import footprints, harmonic_flux_weights
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.observe_coupled_fields import read_arrays


def measure(folder, output):
    """Measure low-degree moments of the 83 inherited sources."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    h = SHBasis(8, 8, legendre_method="scipy")
    radii = [1.08, 1.30, 1.49]
    rules = [(32, 256), (64, 256), (96, 256), (128, 256), (128, 384)]
    identity = np.eye(native["regular"].shape[1])
    source = []
    for r in radii:
        rows = []
        for q, nv in rules:
            op, _ = shell_current_operator(
                geo, h, r, native, order=q, longitudes=nv, method="ducc"
            )
            rows.append(np.column_stack([op(C)[0] for C in np.array_split(identity, 8, axis=1)]))
            print(f"Direct radial current: r={r}, meridional={q}, longitude={nv}", flush=True)
        source.append(rows)
    write_packet(
        output,
        dict(source_jr=source, degrees=h.n, orders=h.m),
        dict(scope=__doc__, geometry_sha256=gh, radii=radii, source_rules=rules, provenance=pr),
        source=__file__,
    )


def ribbon_flux(folder, output, group):
    """Vary inherited-source integration on fixed circuits."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)
    old, meta = read_arrays(
        folder / f"cap-band1-tensor5-{group}-higher-q80-20261125.npz", pr, keys=["flux"]
    )
    assert meta["geometry_sha256"] == gh
    degree, radial, angular, nv, panel, path_order = meta["rule"]
    paths = meta["paths"]
    nodes, _ = footprints(
        geo, paths, meta["width_km"], meta["units"]["reference_radius_m"], path_order
    )
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    rr, dr = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    h = SHBasis(degree, degree, legendre_method="scipy")
    orders = [96, 128]
    flux = np.zeros((len(orders), len(paths), 83))
    fields = harmonic_flux_weights(geo, nodes[len(paths) :], h, radial, rr, dr)
    for k, (r, T, P) in enumerate(fields):
        for q, result in zip(orders, flux, strict=True):
            op, _ = shell_current_operator(
                geo, h, r, native, order=q, longitudes=nv, method="ducc"
            )
            result += op.adjoint()(np.stack((T, np.zeros_like(T), P))).T
        if k % 24 == 0:
            print("Inherited current, independent flux", k + 1, "/", len(rr), flush=True)
    write_packet(
        output,
        dict(flux=np.concatenate((old["flux"][None, :, :83], flux))),
        dict(
            scope=ribbon_flux.__doc__,
            geometry_sha256=gh,
            paths=paths,
            rule=meta["rule"],
            inherited_orders=[angular, *orders],
            provenance=pr,
        ),
        source=__file__,
    )


def source_budget(folder, output):
    """Attribute shell flux integration error at fixed current rate."""
    pr = {}
    geo, native, _, gh = physical_current_sources(folder, pr)
    src, sm = read_arrays(folder / "cap-trace-native-radial-current-control-20261125.npz", pr)
    parent, pm = read_arrays(
        folder / "cap-band1-tensor5-switch-fine-q64-20261125.npz", pr, keys=["rate"]
    )
    drive, dm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gh == sm["geometry_sha256"] == dm["geometry_sha256"] == pm["geometry_sha256"]
    rate = parent["rate"][-1, :83]
    h = SHBasis(8, 8, legendre_method="scipy")
    L = cholesky(drive["physical_drive_gram"], lower=True)
    schmidt = 1 / np.sqrt(2 * np.asarray(h.n) + 1)
    p, m = native["degree"], native["m"]
    width = 2 * m + 1
    size = (p + 1) * width
    intervals = [(0, 8), (9, 16), (17, 32), (33, 48), (49, p)]
    labels = [
        f"{region} p{lo}:{hi}"
        for region in ("closed", "north cap", "south cap")
        for lo, hi in intervals
    ] + ["sheet 0", "sheet 1", "closed logarithm"]
    budgets, closure = [], []
    drives = []
    for i, r in enumerate(sm["radii"]):
        # Each shell has its own fixed drive and current rate. Choose
        # the largest measured error, then keep both singular vectors
        # fixed while separating the source terms, so they add exactly.
        low = 1 if i == 0 else 0
        diff = src["source_jr"][i, low] - src["source_jr"][i, 2]
        A = solve_triangular(L, ((schmidt[:, None] * diff) @ rate).T, lower=True).T
        u, sv, vh = np.linalg.svd(A, full_matrices=False)
        x = solve_triangular(L.T, vh[0])
        drives.append(x)
        amplitude = rate @ x
        regular, logarithmic = (native[k] @ amplitude for k in ("regular", "logarithmic"))
        C = np.zeros((len(regular), len(labels)))
        G = np.zeros((len(logarithmic), len(labels)))
        j = 0
        for region in range(3):
            for lo, hi in intervals:
                sl = slice(region * size + lo * width, region * size + (hi + 1) * width)
                C[sl, j] = regular[sl]
                j += 1
        for leg in (0, 1):
            sl = slice(3 * size + leg * width, 3 * size + (leg + 1) * width)
            C[sl, j] = regular[sl]
            j += 1
        G[:, -1] = logarithmic
        parts = dict(native, regular=C, logarithmic=G)
        measured = []
        for q, nv in (sm["source_rules"][low], sm["source_rules"][2]):
            op, _ = shell_current_operator(geo, h, r, parts, order=q, longitudes=nv, method="ducc")
            measured.append(op(np.eye(len(labels)))[0])
        paired = (u[:, 0] * schmidt) @ (measured[0] - measured[1])
        # This is the difference of two transforms, each evaluated
        # to an absolute accuracy relative to its source amplitudes.
        # At the outer shell their difference is nearly zero.
        scale = (
            abs(u[:, 0] * schmidt)
            @ (abs(src["source_jr"][i, low]) + abs(src["source_jr"][i, 2]))
            @ abs(amplitude)
        )
        np.testing.assert_allclose(paired.sum(), sv[0], rtol=1e-7, atol=3e-13 * scale)
        closure.append(float((paired.sum() - sv[0]) / sv[0]))
        budgets.append(paired / sv[0])
    write_packet(
        output,
        dict(signed_fraction=budgets, fractional_sum_error=closure, drives=drives),
        dict(
            scope=source_budget.__doc__,
            geometry_sha256=gh,
            radii=sm["radii"],
            labels=labels,
            meridional_rules=[[64, 96], [32, 96], [32, 96]],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        p.add_argument(key, type=Path)
    control = p.add_mutually_exclusive_group()
    control.add_argument("--ribbon-group", choices=["original", "new", "fresh"])
    control.add_argument("--source-budget", action="store_true")
    args = p.parse_args()
    if args.ribbon_group:
        ribbon_flux(args.folder, args.output, args.ribbon_group)
    elif args.source_budget:
        source_budget(args.folder, args.output)
    else:
        measure(args.folder, args.output)
