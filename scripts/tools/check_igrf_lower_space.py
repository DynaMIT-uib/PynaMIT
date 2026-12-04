"""Isolate lower electrostatic closure with the loaded FAC held fixed.

At a steady state curl_S E_I must vanish. Keep the actual solved FAC and
its singular transmission lifting, and solve only for the remaining
smooth divergence-free sheet current. This tests the potential space
without redoing magnetic reconstruction or adding physical assumptions.
It is a conditional boundary problem, NOT a new full gap trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from kompe.math import backend_context
from scripts.tools.check_igrf_boundary_work import surface_curl_coefficients
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian


def steady_lower_potential(field, points, weights, fixed_current, basis):
    """Solve curl_S R(K_fixed + n cross grad_Omega psi)=0 weakly.

    Test with the same divergence-free harmonics. There is no penalty,
    spectral cutoff within the requested space, or fit to probe values.
    The Hall term is kept; use a general solve, not Cholesky of R.
    """
    _, n, _, gradient = spherical_arrays(points, basis)
    K = np.cross(n, gradient.transpose(2, 0, 1)).transpose(1, 2, 0)
    _, E, _ = boundary_electric(field, points, K, sheet_current=K)
    _, fixed_E, _ = boundary_electric(
        field, points, fixed_current[..., None], sheet_current=fixed_current[..., None]
    )
    D = np.einsum("pci,pcj,p->ij", K, E, weights, optimize=True)
    rhs = -np.einsum("pci,pc,p->i", K, fixed_E[..., 0], weights, optimize=True)
    coefficients = np.linalg.solve(D, rhs)
    return coefficients, E @ coefficients + fixed_E[..., 0]


def main():
    """Compare potential degrees using saved current maps and probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--loads", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--probe-options", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--degrees", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a previous experiment.")
    paths = [
        args.history,
        args.loads,
        args.probes,
        args.probe_options,
        args.geometry,
        Path(__file__),
        Path("scripts/tools/check_igrf_boundary_work.py"),
        Path("scripts/tools/check_igrf_source_solve.py"),
    ]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    saved, loads, probes = (dict(np.load(p)) for p in (args.history, args.loads, args.probes))
    probe_options = json.loads(args.probe_options.read_text())
    geometries = {}
    with np.load(args.geometry) as data:
        for region in ("closed", "cap"):
            geometries[region] = {
                key: data[f"{region}_{key}"] for key in ("coefficients", "derivatives", "orders")
            }
            geometries[region]["region"] = region
    count = int(saved["potential_count"])
    extra = loads["footprint_potential"].shape[-1]
    state = saved["state"][0]
    Q = saved["coordinates"]
    field = igrf_snapshot()
    normal = loads["points"] / np.linalg.norm(loads["points"], axis=-1)[:, None]
    fixed = loads["sheet_current"] @ Q @ state[count:] + np.cross(
        normal, loads["footprint_potential"][:, 4:7] @ state[count - extra : count]
    )
    results = []
    with backend_context("numpy"):
        for degree in args.degrees:
            basis = SHBasis(degree, degree, legendre_method="scipy")
            coefficients, E = steady_lower_potential(
                field, loads["points"], loads["weights"], fixed, basis
            )
            check_basis = SHBasis(degree + 4, degree + 4, legendre_method="scipy")
            curl = surface_curl_coefficients(loads["points"], loads["weights"], E, check_basis)
            n = np.asarray(check_basis.n)
            checks = []
            for item in probe_options["checks"]:
                if item["domain"] != "inner":
                    continue
                region, leg = item["region"], item["leg"]
                # Named maps allow several probes on the same leg. The
                # original five-probe file uses one map per domain/leg.
                key = item.get("probe_key", f"inner_{region}_{leg}")
                x = probes[key + "_points"]
                _, normal, _, gradient = spherical_arrays(x, basis)
                K = probes[key + "_sheet_current"] @ Q @ state[count:] + np.cross(
                    normal,
                    probes[key + "_footprint"][:, 4:7] @ state[count - extra : count]
                    + gradient @ coefficients,
                )
                _, electric, _ = boundary_electric(
                    field, x, K[..., None], sheet_current=K[..., None]
                )
                stencil = electric[1:, :, 0].reshape(2, 4, 3)
                derivative = (
                    stencil[:, 0] - 8 * stencil[:, 1] + 8 * stencil[:, 2] - stencil[:, 3]
                ) / (12 * probe_options["difference_step"])
                _, jac = tube_jacobian(geometries[region], np.array([item["labels"]]))
                jac = jac[0, :, leg]
                value = (jac[1] @ derivative[0] - jac[0] @ derivative[1]) / (
                    normal[0] @ np.cross(jac[0], jac[1])
                )
                checks.append(
                    dict(
                        region=region,
                        leg=leg,
                        labels=item["labels"],
                        steady_normal_faraday=float(value),
                    )
                )
            results.append(
                dict(
                    degree=degree,
                    coefficients=coefficients.tolist(),
                    checks=checks,
                    curl_rms_by_degree=[
                        float(np.sqrt(np.sum(curl[n == k] ** 2 / (2 * k + 1))))
                        for k in range(1, n.max() + 1)
                    ],
                )
            )
    report = dict(
        full_model_accepted=False,
        scope="Conditional steady lower closure: FAC and its transmission lifting held at the supplied initial state; not a re-solved gap trajectory.",
        results=results,
        provenance=provenance,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([dict(degree=r["degree"], checks=r["checks"]) for r in results]), flush=True)


if __name__ == "__main__":
    main()
