"""Isolate the geometry in the steady, boundary-loaded IGRF problem.

At steady state D x = -f: magnetic energy and volume quadrature do not
enter. Rebuild both boundary loads with one geometry, retain every free
potential and current, and test curl(E)=0 and endpoint mapping directly.
This is not a dynamic trajectory or a full-model acceptance check.

The preceding QR coordinates and lower SH subtraction are invertible
basis changes inside the retained potential space. Reusing them does
not reuse old geometric integrals. Current balance and the particular
transmission lifting are rebuilt from the supplied geometry.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_checks import steady_checks
from experiments.igrf.boundary_geometry import boundary_modes, regional_traces
from kompe import SHBasis
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_sources,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    current_coordinates,
    spherical_arrays,
)


def main():
    """Reassemble, solve and independently check the steady trial."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "harmonics", "geometry", "lower", "upper", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lower-order", type=int, default=16)
    parser.add_argument("--lower-longitudes", type=int, default=128)
    parser.add_argument("--upper-order", type=int, default=48)
    parser.add_argument("--upper-longitudes", type=int, default=128)
    parser.add_argument(
        "--lower-intervals", type=int, help="Refine only the lower local potential space."
    )
    parser.add_argument(
        "--lower-longitude-degree",
        type=int,
        help="Lower potential Fourier order; currents are unchanged.",
    )
    parser.add_argument("--probe-orders", type=int, nargs="+", default=[16, 24])
    parser.add_argument("--step", type=float, default=2e-4)
    parser.add_argument("--reproduce-reference", action="store_true")
    args = parser.parse_args()
    destination = args.output.with_suffix(".npz")
    if args.output.exists() or destination.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    h = dict(np.load(args.reference))
    h.setdefault("lower_interface_longitude_degree", np.array(12))
    if int(h["radial_degree"]) != 3 or int(h["longitude_degree"]) != 12:
        parser.error("This controlled comparison retains the p3/m12 current trial.")
    geometry = {}
    with np.load(args.geometry) as data:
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
    geometry_hash = hashlib.sha256(args.geometry.read_bytes()).hexdigest()
    for path in (args.lower, args.upper):
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["provenance"].get(str(args.geometry)) != geometry_hash:
            parser.error(f"Source {path} was not prepared with this geometry.")
        if metadata["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            parser.error(f"Source {path} does not match its recorded hash.")
    Q, balance = current_coordinates(geometry, radial_degree=3, longitude_degree=12)
    lifting = Q[-250:].copy()
    lifting[:200] = cap_residue_lifting(lifting[:200].reshape(2, 4, 25, -1)).reshape(200, -1)
    with np.load(args.harmonics) as data:
        basis = SHBasis(int(data["degree"]), int(data["degree"]), legendre_method="scipy")
        projection = data["coefficients"][np.asarray(basis.n) <= int(h["lower_potential_degree"])]
    np.testing.assert_array_equal(
        projection @ h["lower_interface_coordinates"], h["lower_interface_projection"]
    )
    lower_space = None
    if args.lower_intervals is not None or args.lower_longitude_degree is not None:
        if args.reproduce_reference:
            parser.error("A changed potential space cannot reproduce the reference matrix.")
        if args.lower_intervals is not None:
            h["lower_interface_intervals"] = np.array(args.lower_intervals)
        if args.lower_longitude_degree is not None:
            h["lower_interface_longitude_degree"] = np.array(args.lower_longitude_degree)
        intervals, longitude_degree = (
            int(h["lower_interface_intervals"]),
            int(h["lower_interface_longitude_degree"]),
        )
        rule = chart_quadrature(
            geometry,
            "inner",
            order=args.lower_order,
            longitudes=args.lower_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=intervals,
        )
        degree = int(h["lower_potential_degree"])
        basis = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(basis.n)
        gradients, projection = None, None
        # Subtract only retained harmonic gradients, then QR-normalize
        # the full regional remainder. This is an invertible change of
        # potential coordinates, not a truncation or residual fit.
        for first in range(0, len(rule["points"]), 256):
            table = {k: v[first : first + 256] for k, v in rule.items()}
            _, G = regional_traces(
                table,
                geometry,
                int(h["lower_interface_order"]),
                logarithmic=bool(h["lower_interface_logarithmic"]),
                shared_footprints=bool(h["lower_interface_shared_footprints"]),
                radial_intervals=intervals,
                longitude_degree=longitude_degree,
            )
            if gradients is None:
                gradients = np.empty((len(rule["points"]), 3, G.shape[-1]))
                projection = np.zeros((basis.coefficient_count, G.shape[-1]))
            gradients[first : first + 256] = G
            Gsh = spherical_arrays(table["points"], basis)[3] / INNER
            projection += np.einsum("pci,pcj,p->ij", Gsh, G, table["weights"], optimize=True)
        projection /= (ell * (ell + 1) * 4 * np.pi / (2 * ell + 1))[:, None]
        for first in range(0, len(rule["points"]), 256):
            gradients[first : first + 256] -= (
                spherical_arrays(rule["points"][first : first + 256], basis)[3]
                @ projection
                / INNER
            )
        gradients *= np.sqrt(rule["weights"])[:, None, None]
        R = np.linalg.qr(gradients.reshape(-1, gradients.shape[-1]), mode="r")
        condition = float(np.linalg.cond(R))
        if condition * np.finfo(float).eps >= 1:
            raise ArithmeticError(
                f"Lower potential gradients are numerically unresolved: {condition}"
            )
        h["lower_interface_coordinates"] = solve_triangular(R, np.eye(len(R)))
        h["lower_interface_projection"] = projection @ h["lower_interface_coordinates"]
        h["upper_interface_start"] = np.array(basis.coefficient_count + len(R))
        lower_space = dict(
            intervals=intervals,
            longitude_degree=longitude_degree,
            native_degree=degree,
            regional_size=len(R),
            gradient_coordinate_condition=condition,
        )
        print("Prepared local lower space", lower_space, flush=True)
        del gradients, rule, R
    lower_count, upper_count = (
        int(h["upper_interface_start"]),
        len(h["upper_potential_coordinates"]),
    )
    free_count = lower_count + upper_count
    size = free_count + Q.shape[1]
    current = free_count + np.arange(Q.shape[1])
    D, f = np.zeros((size, size)), np.zeros(size)
    field = igrf_snapshot()
    for lower, source_path in ((True, args.lower), (False, args.upper)):
        source = dict(np.load(source_path))
        work = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=args.lower_order if lower else args.upper_order,
            longitudes=args.lower_longitudes if lower else args.upper_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(h["lower_interface_intervals"]) if lower else None,
        )
        if lower:
            for key in ("sheet_current", "footprint_potential"):
                work[key] = interpolate_lower_sources(source[key], source, work)
            active = np.r_[np.arange(lower_count), current]
        else:
            q, nv = (len(np.unique(source["labels"][:, i])) for i in (0, 1))
            mu = np.sin(
                work["labels"][
                    : args.upper_order * args.upper_longitudes : args.upper_longitudes, 0
                ]
            )
            work["source_field"] = interpolate_upper_sources(
                upper_boundary_source_field(source).reshape(2, q, nv, 3, -1),
                mu,
                args.upper_longitudes,
            ).reshape(len(work["points"]), 3, -1)
            active = np.r_[lower_count + np.arange(upper_count), current]
        block, drive_work = np.zeros((len(active), len(active))), np.zeros(len(active))
        for first in range(0, len(work["points"]), 256):
            table = {k: v[first : first + 256] for k, v in work.items()}
            modes = boundary_modes(h, geometry, table, projection, Q, lifting, lower=lower)
            load, electric, drive = boundary_electric(
                field, table["points"], modes, sheet_current=modes if lower else None
            )
            block += np.einsum("pci,pcj,p->ij", load, electric, table["weights"], optimize=True)
            drive_work += np.einsum("pci,pc,p->i", load, drive, table["weights"], optimize=True)
        D[np.ix_(active, active)] += block
        f[active] += drive_work
        print("Assembled", "lower" if lower else "upper", len(work["points"]), flush=True)
        del source, work
    reproduction = None
    if args.reproduce_reference:
        T = h["evolution_coordinates"]
        np.testing.assert_allclose(Q, h["coordinates"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(
            lifting, T[free_count : -len(current), -len(current) :], atol=1e-14, rtol=0
        )
        old_D, old_f = T.T @ h["D"] @ T, T.T @ h["f"]
        reproduction = dict(
            work_max_error=float(np.max(abs(D - old_D))),
            forcing_max_error=float(np.max(abs(f - old_f))),
            work_relative_frobenius_error=float(np.linalg.norm(D - old_D) / np.linalg.norm(old_D)),
            forcing_relative_error=float(np.linalg.norm(f - old_f) / np.linalg.norm(old_f)),
        )
        # The saved assembly predates atan2-based polar coordinates.
        # Its overlapping upper columns amplify small rounding changes.
        # Check both the form and the actual steady load below, rather
        # than demanding identical small cancelling matrix entries.
        assert reproduction["work_relative_frobenius_error"] < 1e-10
        assert reproduction["forcing_relative_error"] < 1e-10
    minimum = float(np.linalg.eigvalsh((D + D.T) / 2)[0])
    if minimum <= 0:
        raise ArithmeticError(f"Steady work is not passive: {minimum}")
    state = np.linalg.solve(D, -f)
    if reproduction is not None:
        old_state = np.linalg.solve(old_D, -old_f)
        difference = state - old_state
        reproduction["state_relative_work_norm"] = float(
            np.sqrt((difference @ old_D @ difference) / (old_state @ old_D @ old_state))
        )
        assert reproduction["state_relative_work_norm"] < 1e-7
        print("Reproduced reference", reproduction, flush=True)
    # Save the actual trial as well as its coefficients. A refined
    # steady solution must not be evaluated with its parent's basis.
    trial = {
        "trial_" + k: h[k]
        for k in (
            "lower_potential_degree",
            "lower_interface_order",
            "lower_interface_logarithmic",
            "lower_interface_shared_footprints",
            "lower_interface_intervals",
            "lower_interface_longitude_degree",
            "lower_interface_coordinates",
            "upper_interface_start",
            "upper_interface_radial_degree",
            "upper_potential_coordinates",
        )
    }
    np.savez_compressed(
        destination,
        D=D,
        f=f,
        state=state,
        coordinates=Q,
        lifting=lifting,
        trial_projection=projection,
        **trial,
    )
    checks = []
    for order in args.probe_orders:
        checks.extend(
            steady_checks(
                h, geometry, projection, Q, lifting, state, source_order=order, step=args.step
            )
        )
    paths = [
        Path(__file__),
        Path(__file__).with_name("lower_enrichment.py"),
        args.reference,
        args.harmonics,
        args.geometry,
        args.lower,
        args.upper,
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    result = dict(
        scope=__doc__,
        full_model_accepted=False,
        dynamic_validation=False,
        options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        reproduction=reproduction,
        lower_space=lower_space,
        minimum_symmetric_work_eigenvalue=minimum,
        relative_algebraic_residual=float(np.linalg.norm(D @ state + f) / np.linalg.norm(f)),
        relative_net_current_defect=float(np.linalg.norm(balance @ Q) / np.linalg.norm(balance)),
        checks=checks,
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
