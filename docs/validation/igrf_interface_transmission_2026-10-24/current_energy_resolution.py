"""Probe magnetic resolution on retained current directions.

A small energy tail on one steady solution is not a bound on the mass
acting on every current or rate. Hold the actual current basis and
geometry fixed and observe independent current directions on several
physical shells. The exact toroidal relation is
b_DF=-r*j_r/[l(l+1)]; retain the full mixed shell-energy Gram.

The shell control separates angular observation from radial sampling.
With --radial-order, sample the same currents at Chebyshev radii and
also integrate their poloidal gap-plus-ball energy. Neither control
changes boundary potentials or solves time evolution. No eigenvalues
are altered; finite harmonic energy is not a complete dynamic mass.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.spectral_energy import poloidal_current_energy
from kompe import SHBasis
from magnetic_fields import read_arrays
from scipy.fft import dct
from scipy.sparse import csc_array
from scripts.tools.check_igrf_current_reconstruction import magnetic_field_coefficients
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry


def main():
    """Vary magnetic observation of the same physical modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[48, 96, 192, 384])
    parser.add_argument("--source-order", type=int, default=256)
    parser.add_argument("--longitudes", type=int, default=1024)
    radii = parser.add_mutually_exclusive_group()
    radii.add_argument("--fractions", type=float, nargs="+", default=[0.08, 0.5, 0.94])
    radii.add_argument("--radial-order", type=int)
    parser.add_argument("--green-orders", type=int, nargs="+", default=[48, 96])
    parser.add_argument("--energy-order", type=int, default=96)
    parser.add_argument(
        "--all-families",
        action="store_true",
        help="Also test logarithms, grazing residues, sheets and the saved state.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parts = args.output.with_suffix(".parts")
    if args.output.exists() or parts.exists():
        parser.error("Preserve completed or partial evidence; choose a fresh output.")
    if min(args.degrees) < 1 or min(args.fractions) <= 0 or max(args.fractions) >= 1:
        parser.error("Use positive harmonic degrees and strictly interior shell fractions.")
    if (
        args.radial_order is not None
        and min(args.radial_order, args.energy_order, *args.green_orders) < 1
    ):
        parser.error("Use positive radial, Green and energy integration orders.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    geometry_hash = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    if geometry_hash != report["provenance"][str(geometry_path)]:
        parser.error("Changed geometry.")
    provenance[str(geometry_path)] = geometry_hash
    geometry = load_tube_geometry(geometry_path)
    current = CurrentBasis(geometry, **report["current_basis"])
    closed, cap = current.closed, current.cap
    if args.longitudes <= 2 * (max(args.degrees) + max(closed[1], cap[1])):
        parser.error("Resolve both the current and observer longitude bandwidths.")
    probes = [
        ("closed", closed[0] // 2, 0),
        ("closed", closed[0], 0),
        ("closed", closed[0], closed[1] // 2),
        ("closed", closed[0], closed[1]),
        ("cap0", cap[0] // 2, 0),
        ("cap0", cap[0], 0),
        ("cap0", cap[0], cap[1] // 2),
        ("cap0", cap[0], cap[1]),
        ("cap1", cap[0], cap[1] // 2),
    ]
    if args.all_families:
        probes += [
            ("logarithm", 0, 0),
            ("logarithm", 0, current.log_order),
            ("cap0", 0, 0),
            ("cap0", 0, cap[1]),
            ("cap1", 0, cap[1]),
            ("sheet0", 0, 0),
            ("sheet0", 0, cap[1]),
            ("sheet1", 0, cap[1]),
        ]
    amplitudes = np.zeros((current.count, len(probes) + int(args.all_families)))
    for column, (region, degree, order) in enumerate(probes):
        phase = 0 if order == 0 else 2 * order - 1  # Real cosine ordering.
        primitive = current.slices[region].start + degree * current.shapes[region][1] + phase
        retained = np.flatnonzero(current.keep == primitive)
        if len(retained) != 1:
            parser.error("A probe coincides with the eliminated current-balance anchor.")
        amplitudes[retained[0], column] = 1
    if args.all_families:
        amplitudes[:, -1] = saved["amplitudes"]
        probes.append(("saved-state", None, None))
    maps = current.coordinates()
    raw, logs, lifting = (maps[k] @ amplitudes for k in ("regular", "logarithmic", "lifting"))
    # Tied DF traces enter the poloidal energy, not this toroidal part.
    # The original bounded-only control has none; full-family probes
    # retain them explicitly rather than requiring them to vanish.
    if not args.all_families:
        np.testing.assert_array_equal(logs, 0)
        np.testing.assert_array_equal(lifting, 0)
    net = current.net_flux @ (current.embedding @ amplitudes)
    np.testing.assert_allclose(net, 0, atol=1e-13)
    maps = dict(
        maps, regular=csc_array(raw), logarithmic=csc_array(logs), lifting=csc_array(lifting)
    )
    basis = SHBasis(max(args.degrees), max(args.degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    parts.mkdir()
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    for path in (
        Path(__file__),
        Path(shell_current_operator.__code__.co_filename),
        Path(CurrentBasis.__init__.__code__.co_filename),
        Path("scripts/tools/check_igrf_spectral_energy.py"),
        Path("scripts/tools/check_igrf_tube_field.py"),
        Path(poloidal_current_energy.__code__.co_filename),
        Path(magnetic_field_coefficients.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (parts / "inputs.json").write_text(
        json.dumps(dict(options=options, provenance=provenance), indent=2) + "\n"
    )
    fractions = np.asarray(args.fractions)
    if args.radial_order is not None:
        z = np.cos(np.pi * (np.arange(args.radial_order) + 0.5) / args.radial_order)
        fractions = 1 - ((1 + z) / 2) ** 2
    results, checkpoints, samples = [], {}, []
    for index, fraction in enumerate(fractions):
        radius = INNER + fraction * (OUTER - INNER)
        shell, size = shell_current_operator(
            geometry,
            basis,
            radius,
            maps,
            order=args.source_order,
            longitudes=args.longitudes,
            method="ducc",
        )
        values = shell(np.eye(len(probes)))
        if args.radial_order is not None:
            t = np.sqrt(OUTER - radius)
            samples.append(values * np.array([1, t, t])[:, None, None])
        jr = values[0]
        metric = radius**4 * (4 * np.pi / (2 * ell + 1)) / (ell * (ell + 1))
        grams = []
        for degree in args.degrees:
            keep = ell <= degree
            grams.append(jr[keep].T @ (metric[keep, None] * jr[keep]))
        grams = np.array(grams)
        path = parts / f"shell-{index:02d}.npz"
        np.savez_compressed(path, current=values, degrees=ell, grams=grams, amplitudes=amplitudes)
        checkpoints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        row = dict(
            fraction=fraction,
            radius=radius,
            preparation=size,
            energy_diagonal=np.diagonal(grams, axis1=1, axis2=2).tolist(),
            relative_deficit_to_finest=(
                1 - np.diagonal(grams, axis1=1, axis2=2) / np.diag(grams[-1])
            ).tolist(),
            elapsed_seconds=perf_counter() - started,
        )
        path.with_suffix(".json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        results.append(row)
        print(
            f"Completed current shell {index + 1}/{len(fractions)}: "
            f"r={radius:.12g}, elapsed={row['elapsed_seconds']:.1f}s",
            flush=True,
        )
        del shell, values
    poloidal = []
    if args.radial_order is not None:
        coefficients = dct(np.asarray(samples), type=2, axis=0) / args.radial_order
        coefficients[0] /= 2
        del samples
        grams, traces = [], []
        for degree in args.degrees:
            observer = SHBasis(degree, degree, legendre_method="scipy")
            np.testing.assert_array_equal(np.asarray(observer.n), ell[ell <= degree])
            for order in args.green_orders:
                gram, boundary = poloidal_current_energy(
                    observer.n,
                    coefficients[:, 2, ell <= degree],
                    source="independent-segments",
                    radial_order=args.energy_order,
                    green_order=order,
                )
                grams.append(gram)
                traces.append(boundary)
                row = dict(
                    degree=degree,
                    green_order=order,
                    energy_diagonal=np.diag(gram).tolist(),
                    raw_relative_asymmetry=float(
                        np.linalg.norm(gram - gram.T) / np.linalg.norm(gram)
                    ),
                    elapsed_seconds=perf_counter() - started,
                )
                poloidal.append(row)
                print("Poloidal gap-plus-ball energy", row, flush=True)
        path = parts / "poloidal.npz"
        np.savez_compressed(
            path,
            coefficients=coefficients,
            degrees=ell,
            grams=grams,
            **{f"boundary_{i}": value for i, value in enumerate(traces)},
        )
        checkpoints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed input: " + path)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                options=options,
                state_sha256=report["sha256"],
                current_basis=report["current_basis"],
                probes=probes,
                results=results,
                poloidal=poloidal,
                maximum_net_current=float(np.max(abs(net))),
                provenance=provenance,
                checkpoints=checkpoints,
                elapsed_seconds=perf_counter() - started,
                full_model_accepted=False,
                full_current_energy=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
