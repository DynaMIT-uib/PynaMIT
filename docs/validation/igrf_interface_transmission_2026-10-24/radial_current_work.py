"""Poloidal energy of traced IGRF currents in additional radial fields.

Apply the missing radial Dirichlet inverse to the actual spherical
current harmonics. Add radial load factors *before* taking their Gram:
self and signed mutual work, including work across shells, then follow
from the same field. Degree/order batches are independent; radial
intervals of a given harmonic are not.
"""

import argparse
from pathlib import Path

import numpy as np
from common_poloidal_field import radial_trial
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from periodic_radial_reconstruction import matched_poloidal_sources, panel_radial_source_load
from scipy.linalg import cho_factor, cho_solve
from scripts.tools.observe_coupled_fields import read_arrays


def radial_current_factors(folder, output, solution, radial, degree, order, intervals):
    """Apply the additional radial fields to every current and sheet.

    Partial radial packets carry *loads*. They must be added before
    taking products: the field of a current on one sphere also stores
    energy with currents on other spheres.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices", "profile", "signed_order"])
    a, am = read_arrays(
        radial, pr, keys=["degrees", "radial_edges", "source_radii", "source_energy_factor"]
    )
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    c, cm = read_arrays(Path(pm["difference_work"]["coordinates"]), pr)
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    assert all(m["geometry_sha256"] == gh for m in (sm, am, pm, cm))
    assert sm["sha256"] == am["solution_sha256"] and sm["baseline_sha256"] == pm["sha256"]
    np.testing.assert_array_equal(s["old_indices"], parent["old_indices"])
    np.testing.assert_array_equal(s["old_indices"], c["old_indices"])
    if degree not in a["degrees"] or not 0 <= order <= degree:
        raise ValueError("Select one represented positive degree and orders up to that degree.")
    q = am["source_order"]
    first, stop = (0, len(a["radial_edges"]) - 1) if intervals is None else intervals
    if not 0 <= first < stop < len(a["radial_edges"]):
        raise ValueError("Use a nonempty range of physical source intervals.")
    h = SHBasis(degree, order, min_degree=degree, legendre_method="scipy")
    np.testing.assert_array_equal(h.n, np.full(2 * order + 1, degree))
    rows = matched_poloidal_sources(folder, geo, native, tubes, s, sm, pm, pr)
    factor = a["source_energy_factor"][a["degrees"].tolist().index(degree)]
    probe = np.eye(len(h.n))
    R, at = c["change"], c["replaced"]
    count = sm["old_count"] + len(s["profile"])
    current = np.zeros((len(factor), len(h.n), count))
    difference = np.zeros((*current.shape[:2], len(at)))
    for i in range(first * q, stop * q):
        amplitudes = rows(h, a["source_radii"][i], probe)
        weight = factor[:, i, None, None]
        current += weight * amplitudes
        difference += weight * (amplitudes[:, : len(R)] @ R)
        if (i + 1) % q == 0:
            print(
                "Radial current work: interval",
                (i + 1) // q,
                "of",
                len(a["radial_edges"]) - 1,
                flush=True,
            )
    write_packet(
        output,
        dict(
            current_factor=current,
            difference_factor=difference,
            replaced=at,
            degree=h.n,
            order=h.m,
            is_sine=np.arange(len(h.m)) >= len(h.cosine_index_pairs),
            intervals=np.arange(first, stop),
            radial_edges=a["radial_edges"],
        ),
        dict(
            scope=radial_current_factors.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            coordinates_sha256=cm["sha256"],
            radial_sha256=am["sha256"],
            panels=am["panels"],
            provenance=pr,
        ),
        source=__file__,
    )


def check_current_work(folder, output, solution, radial, packets):
    """Check self and mutual work with an independent forward solve.

    Use three fixed current mixtures, unrelated to the observing loops.
    Integrate their j_DF harmonics in the forward direction; solve the
    14- and 28-panel radial equations independently. Compare the Gram
    difference to the signed shell factors from the adjoint assembly.
    """
    pr = {}
    s, sm = read_arrays(solution, pr, keys=["old_indices"])
    a, am = read_arrays(radial, pr, keys=["source_radii", "radial_edges"])
    geo, native, _, gh = physical_current_sources(folder, pr)
    assert sm["geometry_sha256"] == am["geometry_sha256"] == gh
    assert sm["sha256"] == am["solution_sha256"]
    take = np.flatnonzero(s["old_indices"] < native["regular"].shape[1])
    z = 1.0 + np.arange(len(take))
    mixture = np.column_stack((np.sin(z), np.cos(z / 3), np.cos(0.7 * z)))
    physical = np.zeros((native["regular"].shape[1], len(mixture.T)))
    physical[s["old_indices"][take]] = mixture
    intervals, increments = [], []
    for j, filename in enumerate(packets):
        p, pm = read_arrays(filename, pr)
        assert pm["solution_sha256"] == sm["sha256"] and pm["radial_sha256"] == am["sha256"]
        if j == 0:
            ell, order = int(p["degree"][0]), int(max(p["order"]))
            h = SHBasis(ell, order, min_degree=ell, legendre_method="scipy")
        np.testing.assert_array_equal(p["degree"], h.n)
        np.testing.assert_array_equal(p["order"], h.m)
        intervals.extend(p["intervals"])
        increments.append((p["current_factor"][:, :, take] @ mixture).reshape(-1, len(mixture.T)))
    if len(set(intervals)) != len(intervals):
        raise ValueError("A physical source interval cannot be counted twice.")
    q, N = am["source_order"], ell * (ell + 1)
    ids = np.concatenate([np.arange(i * q, (i + 1) * q) for i in sorted(intervals)])
    current = []
    for r in a["source_radii"][ids]:
        op, _ = shell_current_operator(geo, h, r, native, order=192, longitudes=512, method="ducc")
        current.append(op(physical)[2])
    grams = []
    for count in am["panels"]:
        b, r, w = radial_trial(count, [], 10)
        nodes, load = panel_radial_source_load(b, a["radial_edges"], q)
        np.testing.assert_array_equal(nodes, a["source_radii"])
        V, D = b(r), b(r, nu=1)
        K = D.T @ (w[:, None] * D) + N * V.T @ ((w / r**2)[:, None] * V)
        B = np.einsum("ir,rmc->imc", load[:, ids], current)
        f = cho_solve(cho_factor(K, lower=True), B.reshape(len(K), -1)).reshape(B.shape)
        grams.append(4 * np.pi * N / (2 * ell + 1) * np.einsum("imc,imd->cd", f, B))
    Z = np.sum(increments, axis=0)
    added = Z.T @ Z
    separate = sum(z.T @ z for z in increments)
    write_packet(
        output,
        dict(
            intervals=sorted(intervals),
            degree=h.n,
            order=h.m,
            is_sine=np.arange(len(h.m)) >= len(h.cosine_index_pairs),
            retained_ids=s["old_indices"][take],
            physical_mixtures=mixture,
            direct_grams=grams,
            added_gram=added,
            mutual_between_packets=added - separate,
            relative_added_work_error=np.linalg.norm(added - (grams[1] - grams[0]), 2)
            / np.linalg.norm(added, 2),
        ),
        dict(
            scope=check_current_work.__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            panels=am["panels"],
            source_order=q,
            full_radial_range=len(intervals) == len(a["radial_edges"]) - 1,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("solution", type=Path)
    p.add_argument("radial_fields", type=Path)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--degree", type=int)
    task.add_argument(
        "--check", type=Path, nargs="+", help="Independently check these radial load packets."
    )
    p.add_argument("--max-order", type=int)
    p.add_argument("--intervals", type=int, nargs=2, metavar=("FIRST", "STOP"))
    a = p.parse_args()
    if a.check:
        if a.max_order is not None or a.intervals:
            p.error("--check takes its harmonics and intervals from the packets.")
        check_current_work(a.folder, a.output, a.solution, a.radial_fields, a.check)
    else:
        radial_current_factors(
            a.folder,
            a.output,
            a.solution,
            a.radial_fields,
            a.degree,
            a.degree if a.max_order is None else a.max_order,
            a.intervals,
        )
