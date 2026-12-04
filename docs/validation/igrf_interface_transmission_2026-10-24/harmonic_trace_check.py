"""Check SH continuation of unchanged coupled IGRF boundary traces.

Vary only physical integration rules, retaining the same scalar knots,
coefficients, geometry and harmonic band. Independently compare scalar
moments with gradient moments by integration by parts on each sphere.
This checks a required magnetic projection, not a new trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from experiments.igrf.spectral_energy import scalar_harmonic_operator
from fractional_igrf_check import sphere_form
from kompe import SHBasis
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from surface_form import SurfaceForm


def main():
    """Keep physical trace data fixed and expose integration errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=2,
        action="append",
        required=True,
        metavar=("ORDER", "LONGITUDES"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; choose a fresh output.")
    started, provenance = perf_counter(), {}
    saved, report = read_arrays(args.solve.with_suffix(".npz"), provenance)
    geometry_path = Path(report["geometry"])
    inputs = [
        geometry_path,
        Path(__file__),
        Path(sphere_form.__code__.co_filename),
        Path(scalar_harmonic_operator.__code__.co_filename),
        Path(source_pairings.__code__.co_filename),
        Path(SurfaceForm.__init__.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
        Path("experiments/igrf/surface_scalar.py"),
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    if provenance[str(geometry_path)] != report["provenance"][str(geometry_path)]:
        raise ValueError("The geometry differs from the saved coupled solution.")
    geometry = load_tube_geometry(geometry_path)
    harmonics = SHBasis(args.degree, args.degree, legendre_method="scipy")
    ell = np.asarray(harmonics.n)
    N, norm = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
    rows, coefficients, gradients = [], [], []
    for upper, name in enumerate(("lower", "upper")):
        k, m, _, _, p = report["options"][name + "_source"]
        ks, ms, ps = report["options"][name + "_scalar"]
        if (ks, ps) != (k, p) or ms > m:
            raise ValueError(
                "This control requires matching native knots/degree and resolved phases."
            )
        total = saved[name + "_source"][..., 1:].copy()
        scalar = saved[name + "_scalar"]
        radius, sign = (OUTER, -1) if upper else (INNER, 1)
        total[:, : ms + 1] += sign * scalar[:, : ms + 1]
        total[:, m + 1 : m + 1 + ms] += sign * scalar[:, ms + 1 :]
        metric = norm * radius * (ell if upper else N / (2 * ell + 1))
        boundary_rows, traces, slopes = [], [], []
        for order, longitudes in args.rule:
            before = perf_counter()
            form = sphere_form(
                geometry,
                upper=upper,
                intervals=k,
                m=m,
                degree=p,
                order=order,
                longitudes=longitudes,
            )
            P, free = scalar_harmonic_operator(form, harmonics, radius=radius, method="ducc")
            trace = P(total.reshape(-1)[free])
            physical_gradient = form.gradient(total).reshape(-1, 3, 1)
            paired = source_pairings(
                (radius * form.normal).reshape(-1, 3),
                harmonics,
                form.weights.reshape(-1, 1, 1) * physical_gradient,
                vector=True,
                method="ducc",
            )[0, :, 0] / (radius * N * norm)
            norm_squared = float(np.sum(metric * trace**2))
            error_squared = float(np.sum(metric * (paired - trace) ** 2))
            boundary_rows.append(
                dict(
                    boundary=name,
                    order=order,
                    longitudes=longitudes,
                    scalar_self_energy_in_band=norm_squared,
                    gradient_pairing_relative_energy_norm=float(
                        np.sqrt(error_squared / norm_squared)
                    ),
                    elapsed_seconds=perf_counter() - before,
                )
            )
            traces.append(trace)
            slopes.append(paired)
            print("Completed boundary projection", boundary_rows[-1], flush=True)
            del P, form, physical_gradient
        reference = traces[-1]
        for row, trace in zip(boundary_rows, traces, strict=True):
            row["relative_energy_norm_change_to_last"] = float(
                np.sqrt(np.sum(metric * (trace - reference) ** 2) / np.sum(metric * reference**2))
            )
        rows.extend(boundary_rows)
        coefficients.append(traces)
        gradients.append(slopes)
    for path, expected in provenance.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError("Changed projection input or numerical source: " + path)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(arrays, traces=coefficients, gradient_moments=gradients, degrees=ell)
    result = dict(
        scope=__doc__,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        state_sha256=report["sha256"],
        provenance=provenance,
        results=rows,
        sha256=hashlib.sha256(arrays.read_bytes()).hexdigest(),
        ducc_version=__import__("ducc0").__version__,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
