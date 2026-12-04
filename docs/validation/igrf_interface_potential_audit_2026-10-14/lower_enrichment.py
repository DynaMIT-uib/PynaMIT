"""Coupled lower footprint potentials with complete magnetic energy.

Add C1 scalar jumps, not current sources or fitted electric corrections.
The upper scalar trace is zero. Green's identity gives every new energy
pairing, including the lower ball and all current/potential cross terms.
Integrate the complete lower work on one common rule. This experiment
requires independent boundary and current checks on its saved history.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.boundary_geometry import regional_traces
from kompe import SHBasis
from scipy.linalg import solve_triangular
from scripts.tools.check_igrf_boundary_work import interpolate_lower_sources
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_regular_cap import cap_residue_lifting
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    spherical_arrays,
)
from scripts.tools.check_igrf_spectral_energy import energy_modes


def lower_currents(table, basis, coordinates):
    """Free lower potential, footprint lifting, then transported FAC."""
    _, n, _, G = spherical_arrays(table["points"], basis)
    ell = np.asarray(basis.n)
    order = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    smooth = -np.cross(n, (G * ((2 * ell + 1) / (ell * (ell + 1)))).transpose(2, 0, 1)).transpose(
        1, 2, 0
    )[..., order]
    return np.concatenate(
        (
            smooth,
            np.cross(n, table["footprint_potential"][:, 4:7].transpose(2, 0, 1)).transpose(
                1, 2, 0
            ),
            table["sheet_current"] @ coordinates,
        ),
        axis=-1,
    )


def lower_energy(h, basis, coefficients, energies):
    """Add the complete gap-plus-ball pairings -integral(chi * b_r).

    Keep the current and upper-boundary energy from the supplied
    baseline. The new lower scalar jumps have zero upper trace.
    Include their self-energy and all current/potential cross terms.
    This assembly can also check a second cutoff on a fixed history;
    that check needs no second time integration.
    """
    degree = int(h["energy_degree"])
    lower_degree = int(h["lower_potential_degree"])
    start = int(h["upper_interface_start"])
    stop = start + h["upper_interface_coefficients"].shape[1]
    extra, size = coefficients.shape[1], len(h["H"])
    retained = np.r_[np.arange(start), np.arange(start, size) + extra]
    rows = start + np.arange(extra)
    eb = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(eb.n)
    keep = np.asarray(SHBasis(48, 48, legendre_method="scipy").n) <= degree
    current = dict(
        basis=eb,
        source="independent-segments",
        current_field="free",
        coefficients=energies["coefficients"][:, :, keep],
        current_coordinates=h["coordinates"],
    )
    normal = (
        energy_modes(
            current,
            12,
            INNER,
            energies["lower_moments"][keep],
            energies["upper_moments"][keep],
            upper_degree=16,
        )[0]
        @ h["reference_embedding"]
    )
    regular = ell / INNER * (INNER / OUTER) ** ell
    upper_keep = (
        np.asarray(
            SHBasis(
                int(h["upper_interface_degree"]),
                int(h["upper_interface_degree"]),
                legendre_method="scipy",
            ).n
        )
        <= degree
    )
    normal[:, start:stop] = regular[:, None] * h["upper_interface_coefficients"][upper_keep]
    normal += regular[:, None] * h["boundary_correction_coefficients"]
    added = np.flatnonzero((ell > 12) & (ell <= lower_degree))
    normal[added, 168 + np.arange(len(added))] = 1 + ell[added] / (ell[added] + 1) * (
        INNER / OUTER
    ) ** (2 * ell[added] + 1)
    scalar = coefficients[np.asarray(basis.n) <= degree]
    norm = INNER**2 * 4 * np.pi / (2 * ell + 1)
    q = -ell[:, None] * (ell[:, None] + 1) / (INNER * (2 * ell[:, None] + 1)) * scalar
    new_normal = (1 + ell / (ell + 1) * (INNER / OUTER) ** (2 * ell + 1))[:, None] * q
    H = np.zeros((size + extra, size + extra))
    H[np.ix_(retained, retained)] = h["H"]
    cross = -scalar.T @ (norm[:, None] * normal)
    H[np.ix_(rows, retained)] = cross
    H[np.ix_(retained, rows)] = cross.T
    H[np.ix_(rows, rows)] = -scalar.T @ (norm[:, None] * new_normal)
    return H


def main():
    """Enrich lower potentials and save the coupled physical solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--logarithmic", action="store_true")
    parser.add_argument("--shared-footprints", action="store_true")
    parser.add_argument("--radial-intervals", type=int)
    parser.add_argument("--pole-vanishing-lifting", action="store_true")
    parser.add_argument("--work-order", type=int, default=40)
    parser.add_argument("--work-longitudes", type=int, default=96)
    parser.add_argument("--harmonics", type=Path)
    parser.add_argument(
        "--replace-bounded-cap",
        action="store_true",
        help="Replace the older bounded cap-potential corrections; retain every transported current and prescribed singular residue.",
    )
    parser.add_argument("--projection-degree", type=int, default=64)
    parser.add_argument("--projection-order", type=int, default=64)
    parser.add_argument("--projection-longitudes", type=int, default=160)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    maximum_lower_degree = 0
    for path in args.history:
        with np.load(path) as data:
            maximum_lower_degree = max(maximum_lower_degree, int(data["lower_potential_degree"]))
            if "lower_interface_coefficients" in data.files:
                parser.error(
                    "Supply the original boundary-coordinate histories, not an already enriched space."
                )
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    sources_path = root / "lower-direct-q24.npz"
    energy_path = previous / "energy-fine-l48.sources.npz"
    geometries = {}
    with np.load(geometry_path) as data:
        for region in ("closed", "cap"):
            geometries[region] = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
    basis = SHBasis(args.projection_degree, args.projection_degree, legendre_method="scipy")
    retained = np.asarray(basis.n) <= maximum_lower_degree
    if args.harmonics is None:
        rule = chart_quadrature(
            geometries,
            "inner",
            order=args.projection_order,
            longitudes=args.projection_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=args.radial_intervals,
        )
        C = None
        gram = np.zeros((basis.coefficient_count, np.sum(retained)))
        for begin in range(0, len(rule["points"]), 256):
            table = {k: v[begin : begin + 256] for k, v in rule.items()}
            _, gradient = regional_traces(
                table,
                geometries,
                args.order,
                logarithmic=args.logarithmic,
                shared_footprints=args.shared_footprints,
                radial_intervals=args.radial_intervals,
            )
            G = spherical_arrays(table["points"], basis)[3] / INNER
            # Integration by parts projects the SAME C1 scalar jump:
            # c_lm = integral(grad Y_lm . grad chi) / (l(l+1)||Y||^2).
            # It is independent of chi's arbitrary additive constant.
            # Large constant gauges must not alias into magnetic modes.
            term = np.einsum("pci,pcj,p->ij", G, gradient, table["weights"], optimize=True)
            C = term if C is None else C + term
            gram += np.einsum(
                "pci,pcj,p->ij", G, G[..., retained], table["weights"], optimize=True
            )
        ell = np.asarray(basis.n)
        norm = ell * (ell + 1) * 4 * np.pi / (2 * ell + 1)
        C /= norm[:, None]
        gram /= norm[:, None]
        harmonic_path = args.output.with_suffix(".harmonics.npz")
        np.savez_compressed(
            harmonic_path,
            coefficients=C,
            degree=args.projection_degree,
            order=args.order,
            logarithmic=args.logarithmic,
            shared_footprints=args.shared_footprints,
            radial_intervals=args.radial_intervals or 0,
            retained_harmonic_gram=gram,
            retained_degree=maximum_lower_degree,
            quadrature_order=args.projection_order,
            quadrature_longitudes=args.projection_longitudes,
            projection_method="gradient",
        )
        print("Prepared lower scalar-jump harmonics", C.shape, flush=True)
    else:
        harmonic_path = args.harmonics
        with np.load(harmonic_path) as data:
            if (
                "retained_harmonic_gram" not in data
                or int(data["retained_degree"]) < maximum_lower_degree
                or str(data.get("projection_method", "")) != "gradient"
            ):
                raise ValueError(
                    "Reprepare harmonics with their same-rule retained-harmonic Gram matrix."
                )
            gram = data["retained_harmonic_gram"]
            retained = np.asarray(basis.n) <= int(data["retained_degree"])
            if int(data["degree"]) != args.projection_degree or int(data["order"]) < args.order:
                raise ValueError("The prepared harmonic space differs.")
            C = data["coefficients"]
            if bool(data.get("logarithmic", False)) != args.logarithmic:
                raise ValueError("Prepare harmonics for the requested logarithmic space.")
            if bool(data.get("shared_footprints", False)) != args.shared_footprints:
                raise ValueError("Prepare harmonics for the requested footprint traces.")
            if int(data.get("radial_intervals", 0)) != (args.radial_intervals or 0):
                raise ValueError("Prepare harmonics on the requested radial knots.")
            prepared_order = int(data["order"])
            if prepared_order != args.order:
                if args.radial_intervals is not None:
                    raise ValueError("Local spline harmonics must use the same polynomial degree.")
                width = 25
                block = (prepared_order + 1) * width
                selected = np.concatenate(
                    [i * block + np.arange((args.order + 1) * width) for i in range(4)]
                    + [np.arange(4 * block, C.shape[1])]
                )
                C = C[:, selected]
    gram_degrees = np.asarray(basis.n)[retained]
    sources = dict(np.load(sources_path))
    work = chart_quadrature(
        geometries,
        "inner",
        order=args.work_order,
        longitudes=args.work_longitudes,
        coordinate="endpoint_mu",
        radial_intervals=args.radial_intervals,
    )
    for key in ("sheet_current", "footprint_potential"):
        work[key] = interpolate_lower_sources(sources[key], sources, work)
    field = igrf_snapshot()
    energies = dict(np.load(energy_path))
    paths = [
        Path(__file__),
        geometry_path,
        sources_path,
        energy_path,
        harmonic_path,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
        Path("experiments/igrf/boundary_geometry.py"),
    ]
    report = dict(
        full_model_accepted=False,
        options={
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "history"
        },
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        histories=[],
    )
    lower_work_cache = {}
    for path in args.history:
        h = dict(np.load(path))
        degree = int(h["energy_degree"])
        lower_degree = int(h["lower_potential_degree"])
        start = int(h["upper_interface_start"])
        stop = start + h["upper_interface_coefficients"].shape[1]
        extra = C.shape[1]
        size = len(h["H"])
        lower_count = lower_degree * (lower_degree + 2)
        energy_count = degree * (degree + 2)
        if lower_count + extra > energy_count:
            raise ValueError(
                f"Energy cutoff {degree} has only {energy_count} scalar modes for "
                f"{lower_count + extra} independent lower potentials. Its energy "
                "matrix is necessarily rank deficient; increase the integration "
                "cutoff, not a regularization parameter."
            )
        retained = np.r_[np.arange(start), np.arange(start, size) + extra]
        rows = start + np.arange(extra)
        lower_rows = np.r_[np.arange(start), np.arange(stop, size)]
        if lower_degree not in lower_work_cache:
            b = SHBasis(lower_degree, lower_degree, legendre_method="scipy")
            # Remove only the component already represented by the
            # retained SH potentials. This is an exact basis change,
            # not filtering. Normalize the independent remainder before
            # forming energy; avoid subtracting nearly equal energies.
            low = np.asarray(basis.n) <= lower_degree
            projection = C[low]
            # Project the ACTUAL residual V-Y_low*projection. Replacing
            # this sampled Gram matrix by the exact identity silently
            # amplifies quadrature aliasing when the normalization S
            # cancels large low-harmonic components. This is the same
            # quadrature applied to the same physical potential, not
            # a filter or a fit to a measured Faraday residual.
            residual = C - gram[:, gram_degrees <= lower_degree] @ projection
            Kregional = np.empty((len(work["points"]), 3, extra))
            for begin in range(0, len(work["points"]), 256):
                part = slice(begin, begin + 256)
                table = {k: v[part] for k, v in work.items()}
                _, G = regional_traces(
                    table,
                    geometries,
                    args.order,
                    logarithmic=args.logarithmic,
                    shared_footprints=args.shared_footprints,
                    radial_intervals=args.radial_intervals,
                )
                _, n, _, Gsh = spherical_arrays(table["points"], b)
                G -= Gsh @ projection / INNER
                Kregional[part] = np.cross(n, G.transpose(2, 0, 1)).transpose(1, 2, 0)
            R = np.linalg.qr(
                (Kregional * np.sqrt(work["weights"])[:, None, None]).reshape(-1, extra), mode="r"
            )
            S = solve_triangular(R, np.eye(extra))
            Kregional = Kregional @ S
            coefficients = residual @ S
            matrices = []
            for samples, enriched in ((sources, False), (work, True)):
                count = len(lower_rows) + (extra if enriched else 0)
                D = np.zeros((count, count))
                for begin in range(0, len(samples["points"]), 256):
                    table = {k: v[begin : begin + 256] for k, v in samples.items()}
                    K = lower_currents(table, b, h["coordinates"])
                    if enriched:
                        Knew = Kregional[begin : begin + 256]
                        K = np.concatenate((K[:, :, :start], Knew, K[:, :, start:]), axis=-1)
                    _, E, _ = boundary_electric(field, table["points"], K, sheet_current=K)
                    D += np.einsum("pci,pcj,p->ij", K, E, table["weights"], optimize=True)
                matrices.append(D)
            lower_work_cache[lower_degree] = (*matrices, coefficients, S, projection @ S)
            print("Prepared complete lower work", lower_degree, flush=True)
        old_work, new_work, coefficients, S, projection = lower_work_cache[lower_degree]
        Dold = h["D"].copy()
        Dold[np.ix_(lower_rows, lower_rows)] -= old_work
        D = np.zeros((size + extra, size + extra))
        D[np.ix_(retained, retained)] = Dold
        new_lower_rows = np.r_[np.arange(start + extra), np.arange(stop + extra, size + extra)]
        D[np.ix_(new_lower_rows, new_lower_rows)] += new_work
        # The removed lower load has no free-upper rows. Its smooth
        # lower rows must cancel independently of the new enrichment.
        np.testing.assert_allclose(Dold[:start], 0, atol=3e-14, rtol=0)
        H = lower_energy(h, basis, coefficients, energies)
        T = np.zeros((size + extra, h["evolution_coordinates"].shape[1] + extra))
        reduced_retained = np.r_[
            np.arange(start), np.arange(start, h["evolution_coordinates"].shape[1]) + extra
        ]
        T[np.ix_(retained, reduced_retained)] = h["evolution_coordinates"]
        T[rows, rows] = 1
        if args.replace_bounded_cap:
            bounded = 2 * int(h["radial_degree"]) * (2 * int(h["longitude_degree"]) + 1)
            np.testing.assert_array_equal(T[: stop + extra, -bounded:], 0)
            np.testing.assert_array_equal(T[-h["coordinates"].shape[1] :, -bounded:], 0)
            width = 2 * int(h["longitude_degree"]) + 1
            cap = T[
                stop + extra : stop + extra + 2 * (int(h["radial_degree"]) + 1) * width, -bounded:
            ].reshape(2, int(h["radial_degree"]) + 1, width, bounded)
            np.testing.assert_array_equal(
                np.einsum("p,lpmk->lmk", (-1.0) ** np.arange(int(h["radial_degree"]) + 1), cap), 0
            )
            T = T[:, :-bounded]
        if args.pole_vanishing_lifting:
            p, width = int(h["radial_degree"]), 2 * int(h["longitude_degree"]) + 1
            cap = slice(stop + extra, stop + extra + 2 * (p + 1) * width)
            T[cap] = cap_residue_lifting(T[cap].reshape(2, p + 1, width, -1)).reshape(
                -1, T.shape[1]
            )
        f = np.zeros(size + extra)
        f[retained] = h["f"]
        Hr, Dr, fr = T.T @ H @ T, T.T @ D @ T, T.T @ f
        minimum_H = float(np.linalg.eigvalsh(Hr)[0])
        minimum_D = float(np.linalg.eigvalsh((Dr + Dr.T) / 2)[0])
        resolution = energy_resolution(Hr)
        if minimum_H <= 0 or minimum_D <= 0 or not resolution["numerically_resolved"]:
            report["rejected_form"] = dict(
                history=str(path),
                energy_degree=degree,
                energy_resolution=resolution,
                minimum_energy_eigenvalue=minimum_H,
                minimum_work_eigenvalue=minimum_D,
                time_integration_started=False,
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            raise ArithmeticError(
                f"Unresolved or nonpositive energy/work form at cutoff {degree}: "
                f"{resolution['unresolved_coordinates']} unresolved coordinates, "
                f"energy minimum {minimum_H}, work minimum {minimum_D}. "
                "Check the harmonic projection and energy integration before "
                "evolving; no regularization has been applied."
            )
        print("Evolving", path.name, "energy/work minima", minimum_H, minimum_D, flush=True)
        evolution = np.linalg.solve(Hr, -np.column_stack((Dr, fr)))
        state, rate = trajectory(
            dict(H=Hr, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"]
        )
        saved = dict(
            h,
            H=H,
            D=D,
            f=f,
            state=state @ T.T,
            rate=rate @ T.T,
            evolution_coordinates=T,
            upper_interface_start=np.array(start + extra),
            lower_interface_start=np.array(start),
            lower_interface_order=np.array(args.order),
            lower_interface_logarithmic=np.array(args.logarithmic),
            lower_interface_shared_footprints=np.array(args.shared_footprints),
            lower_interface_degree=np.array(args.projection_degree),
            lower_interface_coefficients=coefficients,
            lower_interface_coordinates=S,
            lower_interface_projection=projection,
            lower_replaces_bounded_cap=np.array(args.replace_bounded_cap),
            cap_pole_vanishing_lifting=np.array(args.pole_vanishing_lifting),
            lower_harmonic_projection=np.array("gradient same-rule residual"),
        )
        if args.radial_intervals is not None:
            saved["lower_interface_intervals"] = np.array(args.radial_intervals)
        for key in (
            "reference_embedding",
            "boundary_correction_coefficients",
            "outer_exterior_potential_coefficients",
        ):
            value = np.zeros((h[key].shape[0], size + extra))
            value[:, retained] = h[key]
            saved[key] = value
        destination = args.output.with_name(args.output.stem + f"-s{lower_degree}-l{degree}.npz")
        if destination.exists():
            raise FileExistsError(destination)
        np.savez_compressed(destination, **saved)
        report["histories"].append(
            dict(
                history=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                minimum_energy_eigenvalue=minimum_H,
                minimum_work_eigenvalue=minimum_D,
                energy_resolution=resolution,
                algebraic_energy=energy_check(
                    saved, saved["state"], saved["rate"], saved["times"]
                ),
            )
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("Saved", destination, flush=True)


if __name__ == "__main__":
    main()
