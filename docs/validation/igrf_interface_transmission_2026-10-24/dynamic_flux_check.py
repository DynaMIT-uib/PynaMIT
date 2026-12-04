"""Separate magnetic-observer refinement from re-solving the dynamics.

Reuse the independently integrated electric perimeters on one saved
trajectory. Vary only the reconstructed magnetic-flux rate, using
complete baseline traces and an optional disjoint contracted band.
The latter contains both potential and particular-current contributions.
No electric field, ODE rate or residual is fitted or time-differenced.
--degrees compares cutoffs within one unchanged coefficient array;
it does not change the physical trial or re-solve the evolution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from dynamic_patch_checks import faraday_balance
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from patch_grid import patch_area, potential_knots
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import INNER, OUTER, read_steady


def band_normal_rate(band, count):
    """Total Br rate; subtract the particular upper tangential trace."""
    ell = band["degrees"]
    upper = band["upper_total"] - OUTER * band["current_boundary"][1, 1]
    return (
        potential_modes(ell, INNER, band["lower_jump"][:, count:], upper[:, count:])[0]
        + band["current_boundary"][0, 0, :, count:]
    )


def main():
    """Compare flux observers on verified, identical electric loops."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-report", type=Path, required=True)
    parser.add_argument(
        "--field-directory",
        type=Path,
        help="Saved strips; defaults to the report's .parts directory.",
    )
    parser.add_argument("--energies", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--degrees",
        type=int,
        nargs="+",
        help="Observe cutoffs within ONE saved energy artifact, without changing its coefficients.",
    )
    parser.add_argument("--band", type=Path)
    parser.add_argument("--flux-order", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    if args.degrees is not None and (
        len(args.energies) != 1 or args.band is not None or min(args.degrees) < 1
    ):
        parser.error(
            "Cutoff controls require one energy artifact, no added band and positive degrees."
        )
    patch_report = json.loads(args.patch_report.read_text())
    history = Path(patch_report["options"]["history"])
    hr = json.loads(history.with_suffix(".json").read_text())
    if hr["sha256"] != patch_report["history_sha256"]:
        parser.error("Electric fields belong to a different trajectory.")
    provenance = {}

    def verify(path, expected):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Changed evidence: {path}")
        provenance[str(path)] = digest

    verify(history, hr["sha256"])
    reference = Path(hr["options"]["reference"])
    h, geometry, parent = read_steady(reference)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("History and geometry must use the identical physical trial.")
    with np.load(history) as saved:
        states, rates, times = saved["state"], saved["rate"], saved["times"]
    bases, modes, degrees = [], [], []
    for path in args.energies:
        report = json.loads(path.with_suffix(".json").read_text())
        verify(path, report["sha256"])
        if (
            report["reference_sha256"] != hr["reference_sha256"]
            or report["geometry_sha256"] != hr["geometry_sha256"]
        ):
            parser.error("Every observer must use the same physical trial and geometry.")
        with np.load(path) as saved:
            degree = int(saved["energy_degree"])
            basis = SHBasis(degree, degree, legendre_method="scipy")
            nc = saved["current_normal"].shape[-1]
            normal = potential_modes(
                np.asarray(basis.n),
                INNER,
                saved["lower_jump"] @ rates.T,
                saved["upper_trace"] @ rates.T,
            )[0]
            normal += saved["current_normal"][0] @ rates[:, -nc:].T
        cutoffs = [degree] if args.degrees is None else args.degrees
        if max(cutoffs) > degree:
            parser.error("Requested cutoff exceeds the saved magnetic coefficients.")
        for cutoff in cutoffs:
            bases.append(SHBasis(cutoff, cutoff, legendre_method="scipy"))
            modes.append(normal[np.asarray(basis.n) <= cutoff])
            degrees.append(cutoff)
    if args.band is not None:
        report = json.loads(args.band.with_suffix(".json").read_text())
        verify(args.band, report["sha256"])
        if (
            report["reference_sha256"] != hr["reference_sha256"]
            or report["geometry_sha256"] != hr["geometry_sha256"]
        ):
            parser.error("The added band must use the identical physical trial.")
        low, high = report["band"]
        if low != degrees[-1] + 1:
            parser.error("The added band must immediately follow the last baseline.")
        with np.load(args.band) as saved:
            np.testing.assert_array_equal(
                saved["state_amplitudes"], np.column_stack((states.T, rates.T))
            )
            modes.append(band_normal_rate(saved, len(times)))
        bases.append(SHBasis(high, high, min_degree=low, legendre_method="scipy"))
        degrees.append(high)
    rows, fluxes = [], {}
    edges = OUTER + np.asarray(patch_report["options"]["offsets"])
    order = patch_report["options"]["flux_order"] if args.flux_order is None else args.flux_order
    knots = potential_knots(h)
    directory = args.field_directory or args.patch_report.with_suffix(".parts")
    for name, digest in patch_report["provenance"].items():
        path = Path(name)
        if path.parent != directory or path.suffix != ".npz":
            continue
        verify(path, digest)
        with np.load(path) as saved:
            table = dict(saved)
        bounds = (table["labels"][:, 1].min(), table["labels"][:, 1].max())
        leg = int(table["leg"][0])
        for column, (i, j) in enumerate(table["patches"]):
            key = (leg, bounds, i, j)
            if key not in fluxes:
                interior, area = patch_area(
                    geometry, leg, edges[[i, j]], bounds, knots, order=order
                )
                dS = np.einsum("pc,pc->p", area, interior["points"] / INNER)
                flux = []
                for basis, normal in zip(bases, modes, strict=True):
                    Y = spherical_arrays(interior["points"], basis, include_gradient=False)[2]
                    flux.append((dS @ Y) @ normal)
                if args.band is not None:
                    flux[-1] += flux[-2]
                fluxes[key] = flux
            flux = fluxes[key]
            selected = table["incidence"][:, column] != 0
            tangent = table["tangent"][selected] * table["incidence"][selected, column, None]
            for degree, value in zip(degrees, flux, strict=True):
                values = faraday_balance(
                    table["points"][selected], tangent, table["electric"][selected], value
                )
                rows.append(
                    dict(
                        field_file=name,
                        apex_bounds=edges[[i, j]].tolist(),
                        leg=leg,
                        degree=degree,
                        flux_order=order,
                        **values,
                    )
                )
    for path in (
        args.patch_report,
        history.with_suffix(".json"),
        reference,
        reference.with_suffix(".json"),
        Path(__file__),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                history_sha256=hr["sha256"],
                times=times.tolist(),
                options={
                    k: [str(p) if isinstance(p, Path) else p for p in v]
                    if isinstance(v, list)
                    else str(v)
                    if isinstance(v, Path)
                    else v
                    for k, v in vars(args).items()
                },
                rows=rows,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for degree in degrees:
        errors = np.array([r["normalized_faraday_defect"] for r in rows if r["degree"] == degree])
        print(
            "Observer",
            degree,
            "maximum Faraday percent by time",
            np.max(abs(errors), axis=0) * 100,
            flush=True,
        )


if __name__ == "__main__":
    main()
