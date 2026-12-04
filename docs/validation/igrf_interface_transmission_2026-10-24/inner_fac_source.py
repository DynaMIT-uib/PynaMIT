"""Resolve the poloidal voltage from the first radial FAC interval.

Keep the actual magnetic switch rates and traced perimeters fixed.
Measure the closed regular/log FACs, both open caps and both directed
separating sheets independently in the same geographic Green integral.
Subdivide only the lowest source interval, without moving the sheet,
discarding an endpoint layer, or changing a solved current.
"""

import argparse
from pathlib import Path

import numpy as np
from closed_footprint_voltage import poloidal_perimeters
from closed_switch_work import unit_drive_operator
from experiments.igrf.current_harmonics import shell_current_operator
from extend_longitude_potentials import write_packet
from grazing_closed_flux import panel_poloidal_weights
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from scipy.linalg import cholesky
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.observe_coupled_fields import read_arrays


def split_mapped_current(native):
    """Expose the six physical contributions to each mapped current."""
    w = 2 * native["m"] + 1
    size = w * (native["degree"] + 1)
    regular, log = native["regular"], native["logarithmic"]
    n = regular.shape[1]
    group = np.repeat([0, 2, 3, 4, 5], [size, size, size, w, w])
    R, L = np.zeros((len(group), 6, n)), np.zeros((log.shape[0], 6, n))
    R[np.arange(len(group)), group] = regular
    L[:, 1] = log
    return dict(
        native, regular=R.reshape(-1, 6 * n), logarithmic=L.reshape(-1, 6 * n), count=6 * n
    )


def measure(folder, output, rules, *, paths=None, cutoffs=None, longitudes=512):
    """Compare radial rules on the same FACs in disjoint SH bands."""
    pr = {}
    s, sm = read_arrays(
        folder / "bisected-apex-matched-m80-switch-20261126.npz",
        pr,
        keys=["old_indices", "rate", "current_orders"],
    )
    o, om = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices", "rate"]
    )
    ref, rm = read_arrays(
        folder / "bisected-apex-lowest-source-q8-20261126.npz",
        pr,
        keys=["paths", "radial_edges", "poloidal_V_per_interval_and_family"],
    )
    trace, tm = read_arrays(
        folder / "bisected-apex-poloidal-traces-20261126.npz", pr, keys=["paths", "endpoints"]
    )
    geo, native, _, gh = physical_current_sources(folder, pr)
    assert sm["baseline_sha256"] == tm["solution_sha256"] == rm["solution_sha256"] == om["sha256"]
    assert all(m["geometry_sha256"] == gh for m in (sm, om, rm, tm))
    np.testing.assert_array_equal(s["old_indices"], o["old_indices"])
    n = native["regular"].shape[1]
    keep = np.flatnonzero(s["old_indices"] < n)
    rates = np.zeros((1 + len(s["rate"]), n, s["rate"].shape[-1]))
    rates[:, s["old_indices"][keep], :] = np.concatenate(
        (o["rate"][-1, -1, keep][None], s["rate"][:, keep])
    )
    source = split_mapped_current(native)
    cutoffs = np.asarray([sm["magnetic_degree"]] if cutoffs is None else cutoffs)
    if cutoffs[0] < 1 or np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Use positive increasing geographic degrees.")
    h = SHBasis(int(cutoffs[-1]), int(cutoffs[-1]), legendre_method="scipy")
    ell = np.asarray(h.n)
    bands = [
        (ell > lo) & (ell <= hi) for lo, hi in zip(np.r_[0, cutoffs[:-1]], cutoffs, strict=True)
    ]
    paths = ref["paths"] if paths is None else np.asarray(paths)
    ends = trace["endpoints"][[list(trace["paths"]).index(k) for k in paths]]
    rr, Br = poloidal_perimeters(geo, h, ends.reshape(-1, 4), *rm["perimeter_rule"])
    lo, hi = ref["radial_edges"][:2]
    assert lo == INNER
    measured, source_work = [], []
    for q, divisions, angular in rules:
        # Each bisection splits the interval touching the lower sheet.
        # Their union is exactly [I,hi], independent of the perimeter.
        edges = np.r_[lo, lo + (hi - lo) * 0.5 ** np.arange(divisions, 0, -1), hi, OUTER]
        r, G = panel_poloidal_weights(ell, rr, Br, edges, q, intervals=np.arange(len(edges) - 2))
        rows = np.zeros((len(bands), len(paths), 6, n))
        for radius, W in zip(r, G, strict=True):
            P = W[:, ::2] - W[:, 1::2]
            op, _ = shell_current_operator(
                geo, h, radius, source, order=angular, longitudes=longitudes, method="ducc"
            )
            work = np.zeros((3, len(ell), len(bands) * len(paths)))
            work[2] = np.column_stack([P * keep[:, None] for keep in bands])
            rows += op.adjoint()(work).T.reshape(rows.shape)
        voltage = sm["voltage_unit"] * np.einsum("bpfn,snd->sbpfd", rows, rates, optimize=True)
        if (q, divisions, angular, longitudes) == (8, 0, 192, 512) and sm[
            "magnetic_degree"
        ] in cutoffs:
            _, here, there = np.intersect1d(paths, ref["paths"], return_indices=True)
            if len(here):
                inherited = voltage[0, cutoffs <= sm["magnetic_degree"]].sum(axis=0)
                np.testing.assert_allclose(
                    inherited[here].sum(axis=1),
                    ref["poloidal_V_per_interval_and_family"][0, 0, there],
                    atol=2e-8,
                    rtol=2e-11,
                )
        measured.append(voltage)
        source_work.append(rows)
        print(
            "Lowest interval (order, bisections, angular nodes):",
            q,
            divisions,
            angular,
            flush=True,
        )
    measured = np.asarray(measured)
    write_packet(
        output,
        dict(
            paths=paths,
            endpoints=ends,
            rules=rules,
            cutoffs=cutoffs,
            voltage_per_band_V=measured,
            work_per_band_and_family=source_work,
            mapped_ids=np.arange(n),
            voltage_V=measured.sum(axis=2),
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            solutions=[om["sha256"], sm["sha256"]],
            states=[
                "previous order-64 field",
                *[f"matched field, FAC {k}" for k in s["current_orders"]],
            ],
            families=[
                "closed regular",
                "closed logarithmic",
                "cap 0",
                "cap 1",
                "sheet 0",
                "sheet 1",
            ],
            source_interval=[float(lo), float(hi)],
            degree=int(cutoffs[-1]),
            longitudes=longitudes,
            perimeter_rule=rm["perimeter_rule"],
            provenance=pr,
        ),
        source=__file__,
    )


def compare(folder, output, measurement):
    """Replace only the measured FAC source in the total loop voltage.

    All currents, the harmonic cutoff, and both boundary laws stay
    fixed. Distinguish the maximum over drives from additive signed
    contributions on a single drive.
    """
    pr = {}
    a, am = read_arrays(measurement, pr)
    geo, gm = read_arrays(folder / "bisected-apex-m80-independent-q8-0_3_7-20261126.npz", pr)
    s, sm = read_arrays(
        folder / "bisected-apex-matched-m80-switch-20261126.npz",
        pr,
        keys=["paths", "native_components_V"],
    )
    gram, um = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert gm["solution_sha256"] == am["solutions"][-1] == sm["sha256"]
    assert am["solutions"][0] == sm["baseline_sha256"]
    assert all(m["geometry_sha256"] == am["geometry_sha256"] for m in (sm, gm, um))
    np.testing.assert_array_equal(geo["paths"], a["paths"])
    L = cholesky(gram["physical_drive_gram"], lower=True)
    first = a["rules"].tolist().index([8, 0, 192])
    final = a["rules"].tolist().index([8, 3, 192])
    before = unit_drive_operator(
        np.concatenate((geo["original_geographic_V"][-1, None], geo["geographic_V"][:, -1])), L
    )
    change = unit_drive_operator(a["voltage_V"] - a["voltage_V"][first], L)
    combined = before + change.sum(axis=-2)
    maxima = np.linalg.norm(combined, axis=-1)
    old_drive = before / maxima[first, ..., None]
    signed_change = np.einsum("kspfd,spd->kspf", change, old_drive)
    # Use one drive per loop for *every* term in its final budget.
    fixed = combined[final, -1] / maxima[final, -1, :, None]
    idx = [s["paths"].tolist().index(i) for i in a["paths"]]
    native = unit_drive_operator(s["native_components_V"][-1][:, idx], L)
    pol, tor = unit_drive_operator(geo["geographic_components_V"][:, -1, -1], L)
    parts = np.stack(
        (native.sum(axis=0), pol + change[final, -1].sum(axis=-2) - native[0], tor - native[1])
    )
    signed = np.einsum("hpd,pd->ph", parts, fixed)
    np.testing.assert_allclose(signed.sum(axis=1), maxima[final, -1], atol=2e-11)
    write_packet(
        output,
        dict(
            paths=a["paths"],
            rules=a["rules"],
            max_V=maxima,
            signed_change_V=signed_change,
            initial_drive_white=old_drive,
            final_drive_white=fixed,
            final_parts_V=signed,
        ),
        dict(
            scope=compare.__doc__,
            geometry_sha256=am["geometry_sha256"],
            solution_sha256=sm["sha256"],
            states=am["states"],
            families=am["families"],
            final_rule=a["rules"][final].tolist(),
            parts=[
                "solved total",
                "poloidal reconstruction difference",
                "toroidal reconstruction difference",
            ],
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--paths", type=int, nargs="+", help="Physical circuit IDs to measure.")
    parser.add_argument(
        "--cutoffs", type=int, nargs="+", help="Upper degrees of disjoint geographic bands."
    )
    parser.add_argument(
        "--longitudes", type=int, default=512, help="Mapped FAC source quadrature."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", type=Path, metavar="SOURCE_PACKET")
    mode.add_argument(
        "--rule",
        dest="rules",
        type=int,
        nargs=3,
        action="append",
        metavar=("ORDER", "BISECTIONS", "ANGULAR"),
    )
    args = parser.parse_args()
    if args.compare:
        compare(args.folder, args.output, args.compare)
    else:
        measure(
            args.folder,
            args.output,
            args.rules,
            paths=args.paths,
            cutoffs=args.cutoffs,
            longitudes=args.longitudes,
        )
