"""Separate steady ribbon defects using both endpoint Hodge fields.

Recover the upper tangential field from its immutable sample factors:
F=sqrt(W) sqrt(Z) G, d=sqrt(W) invsqrt(Z) E_drive, so
E_t=invsqrt(W) sqrt(Z) (F x+d). No inverse of the grazing impedance
and no new current integral is needed. Independently project CF and DF
onto Schmidt harmonics using their exact sphere gradient norms.

The decomposition is diagnostic, not a change to either physical load.
Its reconstruction error on the saved physical paths remains explicit.
Harmonic refinement cannot remove errors in the fixed sampling rule.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from boundary_error_budget import edge_voltages
from closed_hodge_check import hodge_fields
from experiments.igrf.boundary_work import upper_work_factor
from kompe import SHBasis
from kompe.constants import MU0
from lower_work_fields import digest
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from steady_check import OUTER, chart_quadrature, igrf_snapshot, read_steady


def factor_electric(normal, direction, rate, weights, samples):
    """Apply sqrt(Z/W) to weighted samples, without dividing by B_r."""
    electric, _ = upper_work_factor(
        normal, direction, rate, 1 / weights, samples, np.zeros_like(normal)
    )
    return electric.reshape(samples.shape)


def harmonic_hodge(table, electric, degree):
    """Whole-sphere weak Hodge projection plus manufactured controls.

    Schmidt harmonics have grad Gram 4*pi*l*(l+1)/(2*l+1),
    independent of the sphere radius. A harmonic gradient and rotated
    gradient supply CF/DF zero-leakage controls at low and high degree.
    All vectors are Cartesian; weights are physical surface areas.
    """
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1)
    count = electric.shape[-1]
    rhs = np.zeros((len(ell), 2 * count))
    control_indices = np.array([0, len(ell) // 3, len(ell) - 1])
    control = np.zeros((len(ell), 6))
    for start in range(0, len(electric), 256):
        sl = slice(start, start + 256)
        r, n, _, gradient = spherical_arrays(table["points"][sl], basis)
        gradient /= r[:, None, None]
        rotated_load = np.cross(electric[sl], n[..., None], axis=1)
        load = np.concatenate((electric[sl], rotated_load), axis=-1)
        W = table["weights"][sl]
        rhs += gradient.reshape(-1, len(ell)).T @ (load * W[:, None, None]).reshape(-1, 2 * count)
        test = gradient[..., control_indices]
        rotated_test = np.cross(test, n[..., None], axis=1)
        control += gradient.reshape(-1, len(ell)).T @ (
            np.concatenate((test, rotated_test), axis=-1) * W[:, None, None]
        ).reshape(-1, 6)
    expected = np.zeros_like(control)
    expected[control_indices, np.arange(3)] = norm[control_indices]
    error = (control - expected) / np.sqrt(
        norm[:, None] * norm[control_indices][None, [0, 1, 2, 0, 1, 2]]
    )
    return (
        basis,
        rhs / norm[:, None],
        dict(
            indices=control_indices.tolist(),
            degrees=ell[control_indices].tolist(),
            maximum_normalized_error=np.max(abs(error), axis=0).tolist(),
        ),
    )


def harmonic_fields(points, basis, coefficients, degree):
    """Evaluate CF and DF separately, without subtraction."""
    r, n, _, gradient = spherical_arrays(points, basis)
    selected = np.asarray(basis.n) <= degree
    fields = (gradient[..., selected] @ coefficients[selected]) / r[:, None, None]
    cf, df = np.split(fields, 2, axis=-1)
    return cf, np.cross(n[..., None], df, axis=1)


def main():
    """Recover sampled fields and retain decomposition uncertainty."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[24, 36, 48])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.validation.read_text())
    path = Path(observed["options"]["steady"])
    h, geometry, report = read_steady(path)
    states_path = Path(observed["states"])
    if (
        report["sha256"] != observed["reference_sha256"]
        or digest(states_path) != observed["states_sha256"]
    ):
        raise ValueError("Use the exact observed state batch.")
    with np.load(states_path) as saved:
        states = saved["states"]
    if states.shape != (len(h["steady"]), 2):
        raise ValueError("This comparison requires the seed and final states.")
    factors = Path(report["upper_factor_directory"])
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    order, nv, _ = report["physical_upper_work_rule"]
    if min(args.degrees) < 1 or 2 * max(args.degrees) >= nv:
        parser.error("Keep observer degrees below the native longitude Nyquist order.")
    table = chart_quadrature(
        geometry, "upper", order=order, longitudes=nv, coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    field, started = igrf_snapshot(), perf_counter()
    electric = np.empty((len(table["points"]), 3, states.shape[1]))
    paths = [
        args.validation,
        path,
        path.with_suffix(".json"),
        states_path,
        Path(report["geometry"]),
        factors / "upper-indices.npz",
        factors / "inputs.json",
        Path(__file__),
    ]
    provenance = {str(p): digest(p) for p in paths}
    for p in (factors / "upper-indices.npz", factors / "inputs.json"):
        if digest(p) != report["provenance"][str(p)]:
            raise ValueError("Changed upper factor coordinates or rule.")
    for j in range(nv):
        p = factors / f"upper-{j:03d}.npy"
        expected = report["provenance"][str(p)]
        if digest(p) != expected:
            raise ValueError("Changed upper sample factor.")
        provenance[str(p)] = expected
        block = np.load(p, mmap_mode="r")
        take = membership == j
        x, W = table["points"][take], table["weights"][take]
        normal = x / OUTER
        B0 = field(x)[0]
        magnitude = np.linalg.norm(B0, axis=1)
        rate = (
            MAGNETIC_SCALE_T
            * magnitude
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * magnitude / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        samples = (block[:, :-1] @ states[indices] + block[:, -1, None]).reshape(len(x), 3, -1)
        electric[take] = factor_electric(normal, B0 / magnitude[:, None], rate, W, samples)
    print("Recovered upper fields", len(electric), "seconds", perf_counter() - started, flush=True)
    lower_coefficients = []
    for column, key in enumerate(("seed_work_checkpoint", "final_work_checkpoint")):
        p = Path(report[key])
        if digest(p) != report["work_checkpoints"][str(p)]:
            raise ValueError("Changed lower Hodge fields.")
        with np.load(p) as saved:
            np.testing.assert_array_equal(saved["state"], states[:, column])
            lower_coefficients.append(saved["potentials"])
        provenance[str(p)] = digest(p)
    lower_coefficients = np.concatenate(lower_coefficients, axis=-1)[..., [0, 2, 1, 3]]
    basis, coefficients, control = harmonic_hodge(table, electric, max(args.degrees))
    print("Projected upper Hodge fields", control, "seconds", perf_counter() - started, flush=True)
    checks = []
    for item in observed["observations"]:
        p = Path(item["path"])
        if digest(p) != item["sha256"]:
            raise ValueError("Changed endpoint observation.")
        provenance[str(p)] = item["sha256"]
        with np.load(p) as saved:
            endpoint = dict(saved)
        if "upper_electric" not in endpoint:
            continue
        _, lcf, ldf = hodge_fields(lower_coefficients, endpoint, *report["physical_work_rule"][:2])
        lower = edge_voltages(endpoint, endpoint["electric"])
        upper = edge_voltages(endpoint, endpoint["upper_electric"], upper=True)
        lcf, ldf = edge_voltages(endpoint, lcf), edge_voltages(endpoint, ldf)
        for degree in args.degrees:
            ucf, udf = harmonic_fields(endpoint["upper_points"], basis, coefficients, degree)
            ucf, udf = (edge_voltages(endpoint, f, upper=True) for f in (ucf, udf))
            checks.append(
                dict(
                    observation=str(p),
                    degree=degree,
                    ribbon_V=(upper - lower).tolist(),
                    cf_mismatch_V=(ucf - lcf).tolist(),
                    rotational_difference_V=(udf - ldf).tolist(),
                    upper_df_V=udf.tolist(),
                    upper_reconstruction_error_V=(ucf + udf - upper).tolist(),
                    lower_reconstruction_error_V=(lcf + ldf - lower).tolist(),
                )
            )
    for function in (spherical_arrays, upper_work_factor, hodge_fields, chart_quadrature):
        p = Path(function.__code__.co_filename)
        provenance[str(p)] = digest(p)
    arrays = args.output.with_suffix(".npz")
    np.savez_compressed(
        arrays, **table, electric=electric, coefficients=coefficients, states=states
    )
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                changes_state=False,
                cases=observed["cases"],
                upper_rule=report["physical_upper_work_rule"],
                degrees=args.degrees,
                sphere_area_relative_error=float(
                    table["weights"].sum() / (4 * np.pi * OUTER**2) - 1
                ),
                manufactured_control=control,
                checks=checks,
                provenance=provenance,
                arrays_sha256=digest(arrays),
                elapsed_seconds=perf_counter() - started,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        "Completed upper decomposition",
        args.output,
        "seconds",
        perf_counter() - started,
        flush=True,
    )


if __name__ == "__main__":
    main()
