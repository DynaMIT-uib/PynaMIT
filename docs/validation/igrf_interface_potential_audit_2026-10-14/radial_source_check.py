"""Separate source-preparation error from radial interpolation error.

Evaluate the saved current polynomial at its ORIGINAL Chebyshev nodes
and compare fresh source integrals there, on the same saved states and
rates. Interpolation reproduces its data at these nodes. A discrepancy
there cannot be attributed to interpolation between nodes. This is a
diagnostic of the prepared band, not a corrected trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import refined_current_coordinates
from kompe import SHBasis
from numpy.polynomial import chebyshev as cheb
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_spectral_energy import shell_current_moments


def main():
    """Reintegrate original nodes with unchanged physical sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--band", type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--orders", nargs="+", type=int, default=[64, 96])
    parser.add_argument("--longitudes", type=int, default=224)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite source-node evidence.")
    history_report = json.loads(args.history.with_suffix(".json").read_text())
    band_report = json.loads(args.band.read_text())
    source_path = args.band.with_suffix(".sources.npz")
    paths = [args.history, args.history.with_suffix(".json"), args.band, source_path]
    for path, expected in (
        (args.history, history_report["sha256"]),
        (source_path, band_report["source_sha256"]),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f"Changed input: {path}")
    with np.load(args.history) as data:
        h = {k: data[k] for k in ("coordinates", "cap_coordinates", "state", "rate", "times")}
    steady_path = Path(history_report["options"]["steady"])
    options = json.loads(steady_path.read_text())["options"]
    geometry_path = Path(options["geometry"])
    paths += [steady_path, geometry_path]
    for path in (steady_path, geometry_path):
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != history_report["provenance"][str(path)]
        ):
            parser.error(f"Changed trajectory input: {path}")
    if (
        band_report["provenance"][str(geometry_path)]
        != history_report["provenance"][str(geometry_path)]
    ):
        parser.error("Band and trajectory use different geometry.")
    S, p, m = refined_current_coordinates(
        h["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        h["cap_coordinates"],
        options["cap_longitude_degree"],
    )
    amplitudes = np.column_stack((h["state"].T, h["rate"].T))[-S.shape[1] :]
    with np.load(source_path) as data:
        np.testing.assert_array_equal(data["coordinates"], S)
        lo, hi = int(data["min_degree"]), int(data["degree"])
        coefficients = data["coefficients"] @ amplitudes
    basis = SHBasis(hi, hi, min_degree=lo, legendre_method="scipy")
    ell = np.asarray(basis.n)
    count, nt = len(coefficients), len(h["times"])
    if any(not 0 <= i < count for i in args.indices):
        parser.error("Indices must name original radial source nodes.")
    geometry = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                INNER: dict(
                    radius=INNER,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_inner"],
                )
            }
            geometry[region] = g
    rows = []
    for index in args.indices:
        z = np.cos(np.pi * (index + 0.5) / count)
        t = np.sqrt(OUTER - INNER) * (z + 1) / 2
        r = OUTER - t**2
        saved = cheb.chebval(z, coefficients) / np.array([1, t, t])[:, None, None]
        metric = r**2 * 4 * np.pi / (2 * ell + 1)
        metric = metric * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
        previous = None
        for order in args.orders:
            fresh = shell_current_moments(
                geometry,
                basis,
                r,
                radial_degree=p,
                longitude_degree=m,
                order=order,
                longitudes=args.longitudes,
                coordinates=S @ amplitudes,
            )
            for name, columns in (("state", slice(0, nt)), ("rate", slice(nt + 1, None))):
                scale = np.sqrt(np.sum(metric[..., None] * fresh[..., columns] ** 2))
                error = np.sqrt(
                    np.sum(metric[..., None] * (saved - fresh)[..., columns] ** 2, axis=(1, 2))
                )
                row = dict(
                    index=index,
                    radius=float(r),
                    fraction=float((r - INNER) / (OUTER - INNER)),
                    order=order,
                    quantity=name,
                    relative_component_errors=(error / scale).tolist(),
                    relative_current_error=float(np.linalg.norm(error) / scale),
                )
                if previous is not None:
                    row["relative_source_quadrature_change"] = float(
                        np.sqrt(np.sum(metric[..., None] * (fresh - previous)[..., columns] ** 2))
                        / scale
                    )
                rows.append(row)
                print(row, flush=True)
            previous = fresh
    paths += [
        Path(__file__),
        Path(__file__).with_name("trace_energy.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=history_report["sha256"],
                degrees=[lo, hi],
                radial_order=count,
                times=h["times"].tolist(),
                results=rows,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
