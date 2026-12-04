"""Test upper curl with complete cap polynomial gradient blocks.

Use psi=mu^2 P_k(2mu-1) cos(a)^m cos(mv), and its sine partner,
independently on each cap. These traces and their gradients vanish at
the separating curve, so they change no interface jump. Weighted QR
tests the whole radial span, without a Gram matrix or mode deletion.
Gradient-L2-normalized moments are voltage diagnostics, not ribbons.
The upper fields and quadrature come from one immutable saved iterate.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cap_mapping_stability import conditioned_moments
from closed_hodge_check import dual_vectors
from kompe.constants import MU0
from lower_work_fields import digest
from numpy.polynomial.legendre import legder, legval, legvander
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_jacobian
from steady_check import OUTER, chart_quadrature, igrf_snapshot
from upper_hodge_check import factor_electric


def radial_gradients(angle, longitude, dual, degree, order, sine):
    """C1 cap traces with analytic physical gradients."""
    mu = np.sin(angle)
    P = legvander(2 * mu - 1, degree - 2)
    dP = 2 * legval(2 * mu - 1, legder(np.eye(degree - 1))).T
    radial = mu[:, None] ** 2 * P
    radial_a = np.cos(angle[:, None]) * (2 * mu[:, None] * P + mu[:, None] ** 2 * dP)
    F = np.sin(order * longitude) if sine else np.cos(order * longitude)
    Fv = order * np.cos(order * longitude) if sine else -order * np.sin(order * longitude)
    polar = np.cos(angle) ** order
    polar_a = -order * np.sin(angle) * np.cos(angle) ** max(0, order - 1)
    da = radial_a * (polar * F)[:, None] + radial * (polar_a * F)[:, None]
    dv = radial * (polar * Fv)[:, None]
    return dual[:, 0, :, None] * da[:, None] + dual[:, 1, :, None] * dv[:, None]


def main():
    """Locate unresolved meridional content by longitude block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterate", type=Path, required=True)
    parser.add_argument("--degrees", type=int, nargs="+", default=[10, 16, 24])
    parser.add_argument("--longitude", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve evidence; choose a fresh output.")
    observed = json.loads(args.iterate.read_text())
    prep = Path(observed["options"]["preparation"])
    factors = Path(observed["options"]["upper_work"])
    geometry_path = Path(json.loads(prep.read_text())["geometry"])
    rule = json.loads((factors / "inputs.json").read_text())["upper_rule"]
    paths = [args.iterate, args.iterate.with_suffix(".npz"), Path(__file__)]
    paths += [
        Path(f.__code__.co_filename)
        for f in (
            conditioned_moments,
            dual_vectors,
            load_tube_geometry,
            tube_jacobian,
            chart_quadrature,
            factor_electric,
        )
    ]
    provenance = {str(p): digest(p) for p in paths}
    if digest(args.iterate.with_suffix(".npz")) != observed["arrays_sha256"]:
        raise ValueError("Changed observed state.")
    for p in (prep, geometry_path, factors / "inputs.json", factors / "upper-indices.npz"):
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed calculation inputs.")
    with np.load(args.iterate.with_suffix(".npz")) as saved:
        states = saved["states"]
    with np.load(factors / "upper-indices.npz") as saved:
        indices = saved["indices"]
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    table = chart_quadrature(
        geometry, "upper", order=rule[0], longitudes=rule[1], coordinate="endpoint_mu"
    )
    _, membership = np.unique(table["labels"][:, 1], return_inverse=True)
    electric = np.empty((len(table["points"]), 3, 2))
    for j in range(rule[1]):
        p = factors / f"upper-{j:03d}.npy"
        provenance[str(p)] = digest(p)
        if provenance[str(p)] != observed["provenance"][str(p)]:
            raise ValueError("Changed sample factor.")
        F = np.load(p, mmap_mode="r")
        take = membership == j
        x, W = table["points"][take], table["weights"][take]
        B = field(x)[0]
        mag = np.linalg.norm(B, axis=1)
        rate = (
            MAGNETIC_SCALE_T
            * mag
            / np.sqrt(MU0 * 2e-18 + (MAGNETIC_SCALE_T * mag / 1e6) ** 2)
            / REFERENCE_RADIUS_M
        )
        y = (F[:, :-1] @ states[indices] + F[:, -1, None]).reshape(len(x), 3, 2)
        electric[take] = factor_electric(x / OUTER, B / mag[:, None], rate, W, y)
    records = []
    for leg in (0, 1):
        take = table["leg"] == leg
        labels = table["labels"][take]
        _, J = tube_jacobian(geometry["cap"], labels)
        dual, _ = dual_vectors(J[:, :2, leg])
        n = table["points"][take] / OUTER
        E = electric[take].reshape(-1, 2)
        W = np.repeat(table["weights"][take], 3)
        for order in range(args.longitude + 1):
            for sine in range(1 + int(order > 0)):
                G = radial_gradients(
                    labels[:, 0], labels[:, 1], dual, max(args.degrees), order, sine
                )
                load = -np.cross(n[..., None], G, axis=1).reshape(-1, G.shape[-1])
                for degree in args.degrees:
                    _, moments, _, control = conditioned_moments(load[:, : degree - 1], W, E)
                    values = (
                        np.linalg.norm(moments, axis=0) * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
                    )
                    records.append(
                        dict(
                            leg=leg,
                            order=order,
                            sine=sine,
                            degree=degree,
                            maximum_functional_V=values.tolist(),
                            control=control,
                        )
                    )
        print("Tested cap", leg, flush=True)
    if any(digest(Path(p)) != v for p, v in provenance.items()):
        raise ValueError("Changed immutable input.")
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                records=records,
                provenance=provenance,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for degree in args.degrees:
        rows = [r for r in records if r["degree"] == degree]
        print(
            "Peak radial block",
            degree,
            max(rows, key=lambda r: r["maximum_functional_V"][1]),
            flush=True,
        )


if __name__ == "__main__":
    main()
