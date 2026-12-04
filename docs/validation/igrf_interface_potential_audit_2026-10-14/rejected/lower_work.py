"""Archived failed lower-work experiment; not an evolution input.

The surface Green function gives K_cf=grad_S chi, where the harmonic
coefficient of chi is the outward endpoint-current moment divided by
l(l+1)||Y_lm||^2. The DF lifting uses the same relation with weighted
source moments. Integrate the complete physical resistance form, with
all cross terms. This avoids interpolating a coarse Green-field table
when changing the free lower potential space. Source and work cutoffs
are numerical integration controls, not new state variables.

This is a diagnostic comparison, not an accepted replacement of direct
work integration. A truncated source expansion loses source--source
work; replacing only that block can destroy discrete passivity. The
coupled solver must reject such a matrix before evolving it.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import boundary_flux_moments


def main():
    """Compare spectral and direct work; do not assert convergence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lower-degrees", type=int, nargs="+", default=[12, 16, 24])
    parser.add_argument("--source-degrees", type=int, nargs="+", default=[32, 48])
    parser.add_argument("--moments", type=Path)
    parser.add_argument(
        "--source-work",
        type=Path,
        help="Direct lower source maps for source--source work. Smooth pairings still use the independently refined moment calculation.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite completed work matrices.")
    root = Path(__file__).parents[1]
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    energy_path = root.parent / "igrf_work_resolution_audit_2026-10-14/energy-fine-l48.sources.npz"
    with np.load(energy_path) as d:
        Q = d["coordinates"]
        lower = d["lower_moments"]
    basis = SHBasis(48, 48, legendre_method="scipy")
    if args.moments:
        with np.load(args.moments) as data:
            moments = data["moments"]
    else:
        geometry = {}
        with np.load(geometry_path) as data:
            for region in ("closed", "cap"):
                g = dict(
                    region=region,
                    **{
                        k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")
                    },
                )
                g["boundaries"] = {
                    r: dict(
                        radius=r,
                        region=region,
                        orders=g["orders"],
                        coefficients=data[f"{region}_{name}"],
                    )
                    for r, name in [(INNER, "inner")]
                    + ([(OUTER, "upper")] if region == "cap" else [])
                }
                geometry[region] = g
        moments = boundary_flux_moments(
            geometry, basis, INNER, radial_degree=3, longitude_degree=12, order=80, longitudes=128
        )
        np.savez_compressed(args.output.with_suffix(".moments.npz"), moments=moments)
        print("Prepared conserved lower endpoint moments", flush=True)
    field = igrf_snapshot()
    source_work = None
    if args.source_work:
        with np.load(args.source_work) as data:
            table = {
                k.removeprefix("inner_"): data[k] for k in data.files if k.startswith("inner_")
            }
        normal = table["points"] / INNER
        K = np.concatenate(
            (
                np.cross(
                    normal, table["footprint_potential"][:, 4:7].transpose(2, 0, 1)
                ).transpose(1, 2, 0),
                table["sheet_current"] @ Q,
            ),
            axis=-1,
        )
        _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
        source_work = np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
    result = {}
    for degree in args.source_degrees:
        keep = np.asarray(basis.n) <= degree
        b = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(b.n)
        norm = 4 * np.pi / (2 * ell + 1)
        cf = moments[keep] @ Q / (INNER * norm * ell * (ell + 1))[:, None]
        df = lower[keep] / (INNER * norm * ell * (ell + 1))[:, None]
        maximum = max(args.lower_degrees)
        indices = np.flatnonzero(ell <= maximum)
        smooth = len(indices)
        Cf = np.column_stack((np.zeros((len(ell), smooth + lower.shape[1])), cf))
        Df = np.column_stack((np.zeros((len(ell), smooth)), df, np.zeros_like(cf)))
        Df[indices, np.arange(smooth)] = -(2 * ell[indices] + 1) / (
            ell[indices] * (ell[indices] + 1)
        )
        order = degree + 16
        mu, w = roots_legendre(order)
        v = np.arange(2 * order) * np.pi / order
        mu, v = np.broadcast_arrays(mu[:, None], v)
        x = INNER * np.stack(
            (np.sqrt(1 - mu**2) * np.cos(v), np.sqrt(1 - mu**2) * np.sin(v), mu), axis=-1
        ).reshape(-1, 3)
        weights = np.repeat(w, 2 * order) * np.pi / order * INNER**2
        D = np.zeros((Cf.shape[1], Cf.shape[1]))
        for begin in range(0, len(x), 256):
            part = slice(begin, begin + 256)
            _, n, _, G = spherical_arrays(x[part], b)
            K = G @ Cf + np.cross(n, (G @ Df).transpose(2, 0, 1)).transpose(1, 2, 0)
            _, E, _ = boundary_electric(field, x[part], K, sheet_current=K)
            D += np.einsum("pci,pcj,p->ij", K, E, weights[part], optimize=True)
        if source_work is not None:
            # A smooth test resolves the low harmonic moments of K.
            # The product of two singular source traces instead needs
            # the source-conforming direct quadrature, not a squared
            # truncated spherical expansion. Keep BOTH Hall cross
            # blocks: this is a non-symmetric resistance form.
            D[smooth:, smooth:] = source_work
        for lower_degree in args.lower_degrees:
            selected = np.r_[
                np.flatnonzero(ell[indices] <= lower_degree), np.arange(smooth, len(D))
            ]
            result[f"D_l{lower_degree}_q{degree}"] = D[np.ix_(selected, selected)]
        print("Integrated complete lower work", degree, order, flush=True)
    np.savez_compressed(args.output, **result, source_moments=moments, coordinates=Q)
    paths = [
        Path(__file__),
        geometry_path,
        energy_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    paths.extend(p for p in (args.moments, args.source_work) if p is not None)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                lower_degrees=args.lower_degrees,
                source_degrees=args.source_degrees,
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
