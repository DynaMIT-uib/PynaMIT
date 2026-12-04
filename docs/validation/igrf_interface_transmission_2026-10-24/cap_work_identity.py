"""Separate equation residuals from endpoint reconstruction errors.

For a bounded cap-current test, both boundary loads are curl-free.
With E_CF=grad(chi) and signed outward FAC flux s*rho, integration
by parts gives W_lower=s*integral(rho*chi_lower) and
W_upper=-s*integral(rho*chi_upper). Rotational E contributes no work.
Consequently W_total=-s*integral(rho*(chi_upper-chi_lower)).
Neither displacement current nor time differencing enters this identity.

Compare the saved physical-work residual with that scalar expression,
separating the two boundaries. Only the saved steady state is observed.
Well-conditioned test combinations retain the exact bounded source span.
The source-flux normalization is not the physical dissipation norm.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from cap_mapping_stability import conditioned_moments, mapping_samples
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from sheet_source_work import current_work_moments
from steady_check import INNER


def main():
    """Check physical work and CF source work on the identical state."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribution", type=Path, required=True)
    parser.add_argument("--intervals", type=int, default=128)
    parser.add_argument("--orders", type=int, nargs="+", default=[0, 1, 20, 21, 24])
    parser.add_argument("--quadrature", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve completed evidence; use a fresh output.")
    observed = json.loads(args.attribution.read_text())
    validation_path = Path(observed["options"]["validation"])
    validation = json.loads(validation_path.read_text())
    state_path = Path(validation["options"]["steady"])
    report = json.loads(state_path.with_suffix(".json").read_text())
    checkpoint, geometry_path = Path(report["final_work_checkpoint"]), Path(report["geometry"])
    expected = {
        args.attribution.with_suffix(".npz"): observed["arrays_sha256"],
        validation_path: observed["provenance"][str(validation_path)],
        state_path: report["sha256"],
        checkpoint: report["work_checkpoints"][str(checkpoint)],
        geometry_path: report["provenance"][str(geometry_path)],
    }
    for path, value in expected.items():
        if digest(path) != value:
            raise ValueError(f"Changed observation input: {path}")
    with np.load(state_path) as saved:
        h = dict(saved)
    with np.load(checkpoint) as saved:
        np.testing.assert_array_equal(saved["state"], h["steady"])
        total_work, potentials = saved["work"], saved["potentials"]
    with np.load(args.attribution.with_suffix(".npz")) as saved:
        upper = (
            saved[f"coefficients_k{args.intervals}"][..., 1:2],
            args.intervals,
            observed["options"]["longitude_degree"],
        )
    lower = (potentials[..., :1], *report["physical_work_rule"][:2])
    paths = [args.attribution, state_path.with_suffix(".json"), Path(__file__), *expected]
    paths += [
        Path(f.__code__.co_filename)
        for f in (conditioned_moments, mapping_samples, current_work_moments, current_flux_density)
    ]
    provenance = {str(p): digest(p) for p in paths}
    geometry, started = load_tube_geometry(geometry_path), perf_counter()
    lower_work = current_work_moments(h, geometry, potentials, report["physical_work_rule"])[:, 0]
    nv = report["physical_work_rule"][2]
    mu, v, W, delta = mapping_samples(lower, upper, nv, args.quadrature)
    lo = -mapping_samples(lower, (np.zeros_like(upper[0]), *upper[1:]), nv, args.quadrature)[-1]
    up = delta + lo
    degree, m = int(h["cap_degree"]), int(h["cap_longitude_degree"])
    if min(args.orders) < 0 or max(args.orders) > m:
        parser.error("The physical residual is available only for retained orders.")
    angle = np.arcsin(mu)
    density = (
        current_flux_density(
            geometry["cap"]["boundaries"][INNER],
            np.repeat(angle, nv),
            np.tile(v, len(mu)),
            radial_degree=0,
            longitude_degree=m,
            cap_profile="grazing",
        )
        / np.repeat(np.cos(angle), nv)[:, None]
    )
    constant = 2 * np.repeat(mu, nv) * density[:, 0]
    polynomial = np.repeat(
        legvander(2 * mu - 1, degree)[:, 4:] - (-1.0) ** np.arange(4, degree + 1), nv, axis=0
    )
    C, width = h["cap_coordinates"], 2 * m + 1
    first = (
        int(h["trial_upper_interface_start"]) + h["trial_upper_potential_coordinates"].shape[-1]
    )
    cap_start = h["current_amplitudes"].shape[1] - 2 * C.shape[1]
    factor = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2 / np.sqrt(2 * np.pi)
    rows, arrays = [], {}
    for order in args.orders:
        for column in [0] if order == 0 else [2 * order - 1, 2 * order]:
            raw_rows = np.arange(4, degree + 1) * width + column
            indices = np.argmax(abs(C[raw_rows]), axis=1)
            np.testing.assert_array_equal(C[raw_rows][:, indices], np.eye(len(indices)))
            source = polynomial * density[:, column, None] + constant[:, None] * C[width, indices]
            _, stable, transform, checks = conditioned_moments(
                source, W, np.column_stack((lo, up))
            )
            lower_cf = stable[:, :2] * np.array([1, -1])
            upper_cf = -stable[:, 2:] * np.array([1, -1])
            native_lower = np.stack(
                [lower_work[cap_start + leg * C.shape[1] + indices] for leg in (0, 1)], axis=-1
            )
            native_total = np.stack(
                [total_work[first + cap_start + leg * C.shape[1] + indices] for leg in (0, 1)],
                axis=-1,
            )
            lower_native, total_native = transform.T @ native_lower, transform.T @ native_total
            terms = dict(
                total_work=total_native,
                cf_mapping_work=lower_cf + upper_cf,
                lower_identity_defect=lower_native - lower_cf,
                upper_identity_defect=total_native - lower_native - upper_cf,
            )
            name = f"m{order}-column{column}"
            arrays.update({name + "-" + key: value * factor for key, value in terms.items()})
            row = dict(
                order=order,
                column=column,
                **checks,
                norms_V={
                    k: (np.linalg.norm(a, axis=0) * factor).tolist() for k, a in terms.items()
                },
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
    if any(digest(Path(p)) != expected for p, expected in provenance.items()):
        raise ValueError("Changed source or checkpoint during observation.")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                changes_state=False,
                full_model_accepted=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                state_sha256=report["sha256"],
                rows=rows,
                provenance=provenance,
                arrays_sha256=digest(args.output.with_suffix(".npz")),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
