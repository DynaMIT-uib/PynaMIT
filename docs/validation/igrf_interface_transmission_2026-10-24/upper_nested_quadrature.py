"""Control upper refinement quadrature without new current integrals.

Evaluate the saved free-potential corrections analytically on successive
upper rules. Compare harmonic curl moments, separating sampling error
in the correction from the fixed current-field representation.
The initial field and its source quadrature are NOT refined here.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_geometry import potential_boundary_modes, upper_potential_traces
from kompe import SHBasis
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, boundary_electric, chart_quadrature, igrf_snapshot
from upper_chart_hodge import CHARTS, meridian
from upper_hodge_check import harmonic_hodge
from upper_nested_control import radial_extension
from upper_refinement import upper_embedding


def main():
    """Observe the same correction with independent sampling rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--rules", nargs="+", default=["96:128", "144:192", "192:256"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cf-work-control", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Choose a fresh output.")
    extension = json.loads(args.extension.read_text())
    iterate = Path(extension["options"]["iterate"])
    observed = json.loads(iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    paths = [
        args.extension,
        args.extension.with_suffix(".npz"),
        iterate,
        prep,
        prep.with_suffix(".npz"),
        geometry_path,
        Path(__file__),
    ]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            potential_boundary_modes,
            spherical_arrays,
            load_tube_geometry,
            boundary_electric,
            chart_quadrature,
            harmonic_hodge,
            upper_potential_traces,
            radial_extension,
            upper_embedding,
            hodge_fields,
            tube_jacobian,
            meridian,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    if provenance[str(args.extension.with_suffix(".npz"))] != extension["arrays_sha256"]:
        raise ValueError("Changed potential corrections.")
    for p in paths[2:6]:
        if provenance[str(p)] != extension["provenance"][str(p)]:
            raise ValueError("Changed input.")
    with np.load(prep.with_suffix(".npz")) as saved:
        trial = {k.removeprefix("trial_"): saved[k] for k in saved.files if k.startswith("trial_")}
    with np.load(args.extension.with_suffix(".npz")) as saved:
        corrections = dict(saved)
    degrees = extension["options"]["degrees"]
    basis = SHBasis(max(degrees), max(degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    old = np.column_stack([corrections[f"old_delta_{d}"] for d in degrees])
    if args.cf_work_control:
        observed_arrays = iterate.with_suffix(".npz")
        provenance[str(observed_arrays)] = digest(observed_arrays)
        if provenance[str(observed_arrays)] != observed["arrays_sha256"]:
            raise ValueError("Changed observed electric potentials.")
        intervals = max(observed["options"]["intervals"])
        with np.load(observed_arrays) as saved:
            upper_hodge = saved[f"upper_hodge_k{intervals}"]
    radial = extension["options"].get("radial_only", False)
    regional = extension["options"].get("refine_interface", False)
    candidate = dict(
        trial, upper_potential_degree=max(degrees), upper_interface_longitude_degree=max(degrees)
    )
    if radial:
        first = int(trial["upper_interface_radial_degree"]) + 2
        longitude = extension["options"]["longitude"]
        extra_degrees = np.tile(np.arange(first, max(degrees) + 1), 2 * (2 * longitude + 1))
        extra_indices = np.arange(len(extra_degrees))
    elif regional:
        labels = np.r_[
            basis.n,
            np.tile(
                np.r_[0, np.repeat(np.arange(1, max(degrees) + 1), 2)],
                int(trial["upper_interface_radial_degree"]) + 2,
            ),
        ]
        extra_indices = np.setdiff1d(np.arange(len(labels)), upper_embedding(trial, candidate))
        extra_degrees = labels[extra_indices]
    else:
        extra_indices = np.flatnonzero(ell > trial["upper_potential_degree"])
        extra_degrees = ell[extra_indices]
    extra = np.zeros((len(extra_degrees), len(degrees)))
    for j, degree in enumerate(degrees):
        extra[extra_degrees <= degree, j] = corrections[f"extra_coefficients_{degree}"]
    rows, arrays = [], {}
    for rule in args.rules:
        order, nv = map(int, rule.split(":"))
        table = chart_quadrature(
            geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
        )
        E = np.empty((len(table["points"]), 3, len(degrees)))
        magnetic = np.empty_like(E)
        cf_work, correction_work = np.zeros(len(degrees)), np.zeros(len(degrees))
        for start in range(0, len(E), 256):
            sl = slice(start, start + 256)
            local = {k: v[sl] for k, v in table.items()}
            B = potential_boundary_modes(
                trial, geometry, local, trial["projection"], lower=False, amplitudes=old
            )
            if radial:
                G = radial_extension(geometry, local, first, max(degrees), longitude)
            elif regional:
                G = upper_potential_traces(candidate, geometry, local)[1][..., extra_indices]
            else:
                r, _, _, gradient = spherical_arrays(local["points"], basis)
                G = gradient[..., extra_indices] / r[:, None, None]
            B += G @ extra
            magnetic[sl] = B
            load, E[sl], _ = boundary_electric(field, local["points"], B)
            correction_work += np.einsum("pci,pci,p->i", load, E[sl], local["weights"])
            if args.cf_work_control:
                _, J = tube_jacobian(geometry["cap"], local["labels"])
                local["surface_jacobian"] = J[np.arange(len(J)), :2, local["leg"]]
                _, cf, _ = hodge_fields(
                    upper_hodge,
                    local,
                    intervals,
                    56,
                    charts=CHARTS,
                    coordinate=meridian,
                    radius=OUTER,
                )
                cf_work += np.einsum("pci,pc,p->i", load, cf[..., 1], local["weights"])
        test_degree = max(int(trial["upper_potential_degree"]) + 12, max(degrees) + 4)
        hb, hc, control = harmonic_hodge(
            table, np.concatenate((E, magnetic), axis=-1), test_degree
        )
        n = np.asarray(hb.n)
        norms = np.sqrt(4 * np.pi * n * (n + 1) / (2 * n + 1))
        moment = hc[:, 2 * len(degrees) : 3 * len(degrees)] * norms[:, None]
        magnetic_curl = hc[:, 3 * len(degrees) :] * norms[:, None]
        magnetic_norm = np.sqrt(np.einsum("pci,pci,p->i", magnetic, magnetic, table["weights"]))
        moment *= MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
        arrays[rule] = moment
        arrays[f"magnetic_curl_{rule}"] = magnetic_curl
        row = dict(
            rule=rule,
            peak_curl_change_V=np.max(abs(moment), axis=0).tolist(),
            difference_from_first_V=np.max(abs(moment - arrays[args.rules[0]]), axis=0).tolist(),
            harmonic_control=control,
            potential_curl_normalized=np.max(abs(magnetic_curl), axis=0).tolist(),
            potential_curl_relative=(np.max(abs(magnetic_curl), axis=0) / magnetic_norm).tolist(),
            potential_gradient_norm=magnetic_norm.tolist(),
            correction_dissipation=correction_work.tolist(),
            cf_work_to_correction_dissipation=(cf_work / correction_work).tolist()
            if args.cf_work_control
            else None,
        )
        rows.append(row)
        print(row, flush=True)
    if any(digest(Path(p)) != v for p, v in provenance.items()):
        raise ValueError("Changed immutable input.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                records=rows,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
