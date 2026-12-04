"""Locate potential quadrature error by separating source curves.

The fields are the already saved tests and trajectory rate. This only
decomposes their integral; every free and tied curve remains present.
The source-curve axis is diagnostic bookkeeping, not additional physics.
Omit the target selection to integrate the complete test moment instead.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from potential_source_energy import source_curve_energy
from scipy.signal import resample
from scripts.tools.check_igrf_currents import INNER
from source_pairing import curve_pairing, relative_curve_pairing


def main():
    """Compare fixed physical source pairings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument(
        "--targets", type=int, nargs="+", help="Omit to pair all active test curves."
    )
    rule = parser.add_mutually_exclusive_group(required=True)
    rule.add_argument("--kernel-order", type=int)
    rule.add_argument("--relative-tolerance", type=float)
    rule.add_argument("--relative-order", type=int)
    parser.add_argument("--absolute-tolerance", type=float, default=0)
    parser.add_argument("--longitudes", type=int, help="Fourier resampling of the saved curves.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.targets is None and args.relative_tolerance is None and args.relative_order is None:
        parser.error("The complete direct check requires a relative-longitude rule.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh control output.")
    with np.load(args.sources) as data:
        p, t, q = (data[f"free_{k}"] for k in ("points", "tangents", "charges"))
        source_p = np.concatenate((p, data["tied_points"]))
        source_t = np.concatenate((t, data["tied_tangents"]))
        source_q = np.concatenate((q[:, :, -1:], data["tied_charges"]))
    if args.longitudes is not None:
        original_n = p.shape[1]
        p, t, q, source_p, source_t, source_q = (
            resample(a, args.longitudes, axis=1) for a in (p, t, q, source_p, source_t, source_q)
        )
        q *= original_n / args.longitudes
        source_q *= original_n / args.longitudes
    n = p.shape[1]
    started = perf_counter()
    pairing = np.zeros((len(args.targets or [None]), q.shape[-1] - 1, len(source_p)))
    uncertainty, evaluations = 0.0, 0
    if args.targets is None:
        targets, sources = (p, t, q[:, :, :-1]), (source_p, source_t, source_q)
        if args.relative_order is None:
            value, info = relative_curve_pairing(
                targets,
                sources,
                radius=INNER,
                rtol=args.relative_tolerance,
                atol=args.absolute_tolerance,
                batch_size=128,
            )
            uncertainty, evaluations = info["absolute_error_estimate"], info["evaluations"]
        else:
            value = curve_pairing(
                targets,
                sources,
                radius=INNER,
                method="relative",
                order=args.relative_order,
                checkpoint=args.output.with_suffix(".progress.npz"),
            )
        pairing = value[None]
    for i, target in enumerate(args.targets or []):
        for start in range(0, len(source_p), 16):
            stop = min(start + 16, len(source_p))
            # Independent columns retain each curve's contribution.
            densities = source_q[start:stop] * np.eye(stop - start)[:, None, :]
            targets = (
                p[target : target + 1],
                t[target : target + 1],
                q[target : target + 1, :, :-1],
            )
            sources = source_p[start:stop], source_t[start:stop], densities
            if args.relative_order is not None:
                value = curve_pairing(
                    targets, sources, radius=INNER, method="relative", order=args.relative_order
                )
            elif args.relative_tolerance is None:
                value = source_curve_energy(
                    *targets, source_curves=sources, radius=INNER, order=args.kernel_order
                )
            else:
                value, info = relative_curve_pairing(
                    targets,
                    sources,
                    radius=INNER,
                    rtol=args.relative_tolerance,
                    atol=args.absolute_tolerance
                    / (len(args.targets) * int(np.ceil(len(source_p) / 16))),
                )
                uncertainty += info["absolute_error_estimate"]
                evaluations += info["evaluations"]
            pairing[i, :, start:stop] = value
        print("Completed target", target, "seconds", perf_counter() - started, flush=True)
    np.savez_compressed(args.output.with_suffix(".npz"), pairing=pairing)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_sha256=hashlib.sha256(args.sources.read_bytes()).hexdigest(),
        longitudes=n,
        free_curve_count=len(p),
        totals=pairing.sum(axis=-1).tolist(),
        seconds=perf_counter() - started,
        absolute_error_estimate=uncertainty if args.relative_tolerance is not None else None,
        evaluations=evaluations,
        executed_source=Path(__file__).read_text(),
        kernel_sha256=hashlib.sha256(
            Path(__file__).with_name("potential_source_energy.py").read_bytes()
        ).hexdigest(),
        pairing_sha256=hashlib.sha256(
            Path(__file__).with_name("source_pairing.py").read_bytes()
        ).hexdigest(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
