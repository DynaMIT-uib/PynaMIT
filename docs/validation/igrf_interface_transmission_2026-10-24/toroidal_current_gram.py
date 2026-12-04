"""Toroidal energy of every saved FAC: integral F.T K^-1 F dr.

On each radial sphere K is the joined, mean-free surface Laplacian;
F integrates the volume FACs and the true separating line currents on
that sphere. The integration coordinate is radial, the currents are not.
No trajectory, magnetic test voltage, or measured residual is an input.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from circuit_toroidal_work import sheet_current_curves, shell_current_samples
from closed_hodge_check import splines, surface_poisson
from lower_work_fields import digest
from scipy.special import roots_legendre
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def shell_gram(g, r, regular, log, degree, m, intervals, fourier, nv, order):
    """Integrate one sphere with sheets on the common chart traces."""
    dv = 2 * np.pi / nv
    v = dv * np.arange(nv)
    width = 2 * m + 1
    sheets = regular[3 * (degree + 1) * width :].reshape(2, width, -1)
    samples = shell_current_samples(g, regular, log, degree, m, r, splines(intervals), v, order)
    _, _, charges = sheet_current_curves(g["cap"], r, v, sheets, longitude_degree=m)
    lines = [(("cap", leg), 0.0, dv * charge) for leg, charge in enumerate(charges)]
    return surface_poisson(
        samples,
        intervals,
        fourier,
        nv,
        source="current_flux",
        line_sources=lines,
        current_gram=True,
    )


def main():
    """Assemble all shell Grams, checkpointing the radial integral."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=5,
        metavar=("RADII", "INTERVALS", "FOURIER", "LONGITUDES", "GAUSS"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output.")
    h, g, reference = read_steady(args.reference)
    regular, log = saved_current_coordinates(h)
    nr, intervals, fourier, nv, order = args.rule
    if min(args.rule) < 2 or nv <= 2 * fourier:
        parser.error("Use positive integration orders and resolve both Fourier phases.")
    geometry_hash = reference["provenance"][reference["geometry"]]
    paths = [
        Path(__file__),
        *(
            Path(__file__).with_name(s + ".py")
            for s in (
                "closed_hodge_check",
                "circuit_toroidal_work",
                "volume_sources",
                "steady_check",
            )
        ),
        Path("experiments/igrf/toroidal_energy.py"),
        *(
            Path("scripts/tools") / (s + ".py")
            for s in ("check_igrf_loaded", "check_igrf_tube_field", "check_igrf_boundary_field")
        ),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    manifest = dict(
        reference_sha256=reference["sha256"],
        geometry_sha256=geometry_hash,
        rule=args.rule,
        provenance={str(p): digest(p) for p in paths},
    )
    name = args.output.with_suffix(".partial.npz")
    if name.exists():
        with np.load(name) as part:
            if json.loads(str(part["manifest"])) != manifest:
                parser.error("Checkpoint inputs changed.")
            gram, start = part["gram"], int(part["shells"])
    else:
        gram = np.zeros((regular.shape[1],) * 2)
        start = 0
    z, w = roots_legendre(nr)
    t = (1 + z) / 2
    started = perf_counter()
    for i in range(start, nr):
        r = OUTER - (OUTER - INNER) * t[i] ** 2
        gram += (
            (OUTER - INNER)
            * t[i]
            * w[i]
            * shell_gram(
                g,
                r,
                regular,
                log,
                int(h["current_degree"]),
                int(h["current_longitude_degree"]),
                intervals,
                fourier,
                nv,
                order,
            )
        )
        pending = name.with_suffix(".pending.npz")
        np.savez(pending, gram=gram, shells=i + 1, manifest=json.dumps(manifest))
        pending.replace(name)
        print(
            "Toroidal shell",
            i + 1,
            "of",
            nr,
            "seconds",
            round(perf_counter() - started, 1),
            flush=True,
        )
    np.savez_compressed(args.output, current_toroidal_energy=gram)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(manifest, sha256=digest(args.output), current_count=len(gram), scope=__doc__),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
