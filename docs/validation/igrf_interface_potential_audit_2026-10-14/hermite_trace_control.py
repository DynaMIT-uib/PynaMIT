"""Rebuild lower scalar traces with an analytically removed gauge.

The same local bubbles, logarithms, shared physical value/slope traces,
native harmonics, FACs and sheets are retained. Polynomial Hermite
extensions replace mixed-coordinate extensions. Their partition of
unity contains the constant exactly; grad(1)=0 removes one coordinate.
No small singular value or physical current is discarded.

This solves the full steady boundary system. Magnetic energy and a new
trajectory must subsequently use these SAME recorded potential shapes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import potential_boundary_modes, regional_traces
from kompe import SHBasis
from scipy.linalg import solve, solve_triangular
from scripts.tools.check_igrf_boundary_work import evaluate_lower_source_interpolant
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    spherical_arrays,
)


def main():
    """Re-solve the scalar trial without changing current sources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--longitudes", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed re-solve.")
    prior = json.loads(args.history.with_suffix(".json").read_text())
    if hashlib.sha256(args.history.read_bytes()).hexdigest() != prior["sha256"]:
        parser.error("Changed history.")
    steady_path = Path(prior["options"]["steady"])
    if (
        hashlib.sha256(steady_path.read_bytes()).hexdigest()
        != prior["provenance"][str(steady_path)]
    ):
        parser.error("Changed steady trial.")
    report = json.loads(steady_path.read_text())
    options = report["options"]
    paths = [
        args.history,
        args.history.with_suffix(".json"),
        steady_path,
        Path(__file__),
        Path(__file__).with_name("steady_geometry.py"),
        Path(__file__).with_name("lower_enrichment.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    for key in ("geometry", "lower", "closed_current_sources", "cap_current_sources"):
        p = Path(options[key])
        if hashlib.sha256(p.read_bytes()).hexdigest() != report["provenance"][str(p)]:
            parser.error(f"Changed boundary data: {p}")
        paths.append(p)
    paths += list(Path("scripts/tools").glob("check_igrf_*.py"))
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    old = dict(np.load(args.history))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    if bool(h.get("lower_interface_hermite_traces", False)):
        parser.error("This control requires the preceding mixed-coordinate scalar trial.")
    h["lower_interface_hermite_traces"] = np.array(True)
    geometry = {}
    with np.load(options["geometry"]) as data:
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                r: dict(
                    radius=r,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{key}"],
                )
                for r, key in [(INNER, "inner")] + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometry[region] = g
    rule = chart_quadrature(
        geometry,
        "inner",
        order=args.order,
        longitudes=args.longitudes,
        coordinate="endpoint_mu",
        radial_intervals=int(h["lower_interface_intervals"]),
    )
    basis = SHBasis(
        int(h["lower_potential_degree"]), int(h["lower_potential_degree"]), legendre_method="scipy"
    )
    ell = np.asarray(basis.n)
    native = len(ell)
    gradients = None
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        _, G = regional_traces(
            table,
            geometry,
            int(h["lower_interface_order"]),
            logarithmic=bool(h["lower_interface_logarithmic"]),
            shared_footprints=True,
            radial_intervals=int(h["lower_interface_intervals"]),
            longitude_degree=int(h["lower_interface_longitude_degree"]),
            hermite_traces=True,
        )
        if gradients is None:
            gradients = np.empty((len(rule["points"]), 3, G.shape[-1]))
            projection = np.zeros((native, G.shape[-1]))
        gradients[start : start + 256] = G
        Gsh = spherical_arrays(table["points"], basis)[3] / INNER
        projection += np.einsum("pci,pcj,p->ij", Gsh, G, table["weights"], optimize=True)
    projection /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
    for start in range(0, len(rule["points"]), 256):
        gradients[start : start + 256] -= (
            spherical_arrays(rule["points"][start : start + 256], basis)[3] @ projection / INNER
        )
    gradients *= np.sqrt(rule["weights"])[:, None, None]
    print("QR-normalizing gauge-free physical gradients", gradients.shape, flush=True)
    R = np.linalg.qr(gradients.reshape(-1, gradients.shape[-1]), mode="r")
    del gradients
    condition = float(np.linalg.cond(R))
    if condition * np.finfo(float).eps >= 1:
        raise ArithmeticError(f"Physical trial remains numerically unresolved: {condition}")
    h["lower_interface_coordinates"] = solve_triangular(R, np.eye(len(R)))
    lc = native + len(R)
    old_lc = int(h["upper_interface_start"])
    h["upper_interface_start"] = np.array(lc)
    uc = len(h["upper_potential_coordinates"])
    first = lc + uc
    size = lc + len(old["D"]) - old_lc
    D = np.zeros((size, size))
    f = np.zeros(size)
    # Every upper/current block and drive remains exactly the saved one.
    D[lc:, lc:] = old["D"][old_lc:, old_lc:]
    f[lc:] = old["f"][old_lc:]
    count = old["coordinates"].shape[1]
    source, closed, cap = [
        dict(np.load(options[k]))
        for k in ("lower", "closed_current_sources", "cap_current_sources")
    ]
    Ksource = source["sheet_current"] @ old["coordinates"]
    lifting_gradient = source["footprint_potential"][:, 4:7] @ old["lifting"]
    Ksource = np.concatenate(
        (Ksource, closed["closed_current"], cap["inner_cap_current"]), axis=-1
    )
    field = igrf_snapshot()
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        Kp = potential_boundary_modes(h, geometry, table, projection, lower=True)
        Kc = evaluate_lower_source_interpolant(
            Ksource, source, table["labels"], table["region"], table["leg"]
        )
        gradient = evaluate_lower_source_interpolant(
            lifting_gradient, source, table["labels"], table["region"], table["leg"]
        )
        Kc[..., :count] += np.cross(
            table["points"] / INNER, gradient.transpose(2, 0, 1)
        ).transpose(1, 2, 0)
        _, Ep, _ = boundary_electric(field, table["points"], Kp, sheet_current=Kp)
        _, Ec, _ = boundary_electric(field, table["points"], Kc, sheet_current=Kc)
        w = table["weights"]
        D[:lc, :lc] += np.einsum("pci,pcj,p->ij", Kp, Ep, w, optimize=True)
        D[:lc, first:] += np.einsum("pci,pcj,p->ij", Kp, Ec, w, optimize=True)
        D[first:, :lc] += np.einsum("pci,pcj,p->ij", Kc, Ep, w, optimize=True)
    scale = np.sqrt(np.diag(D))
    scaled = D / scale[:, None] / scale[None, :]
    minimum = float(np.linalg.eigvalsh((scaled + scaled.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Boundary work is not passive: {minimum}")
    state = solve(scaled, -f / scale) / scale
    print("Re-solved", size, "coordinates; scaled work minimum", minimum, flush=True)
    arrays = dict(
        D=D,
        f=f,
        state=state,
        coordinates=old["coordinates"],
        lifting=old["lifting"],
        cap_coordinates=old["cap_coordinates"],
        trial_projection=projection,
        **{"trial_" + k: v for k, v in h.items() if k != "projection"},
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                dynamic_validation=False,
                options=dict(options, lower_order=args.order, lower_longitudes=args.longitudes),
                history_sha256=prior["sha256"],
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                gradient_coordinate_condition=condition,
                minimum_scaled_work_eigenvalue=minimum,
                relative_algebraic_residual=float(
                    np.linalg.norm(D @ state + f) / np.linalg.norm(f)
                ),
                provenance=dict(report["provenance"], **provenance),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
