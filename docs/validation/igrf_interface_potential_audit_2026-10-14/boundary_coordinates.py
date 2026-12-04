"""Re-solve using the total upper scalar potential trace.

On the upper sphere g=-n cross b and div_S(g)=j_r. Write g=-K_cf
-n cross grad_S(Phi), where div_S(K_cf)=-j_r. K_cf follows directly
from the transported endpoint currents. Phi includes the full grazing
transmission cusp and an independent C1 potential. Absorbing the old
particular field's curl-free magnetic trace into Phi changes a harmonic
potential, not FAC, the boundary impedance or the physical energy law.

The same regular harmonic correction is included in gap/ball magnetic
energy, including ALL cross terms. Its angular cutoff is an integration
control, not a current truncation or an additional state. Lower sheet
currents are unchanged by a regular whole-ball potential. This remains
an experimental solve requiring independent boundary validation.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_boundary_work import (
    interpolate_lower_sources,
    interpolate_upper_sources,
    upper_boundary_source_field,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import (
    enriched_potential_traces,
    potential_energy_pairings,
)
from scripts.tools.check_igrf_loaded import trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import (
    boundary_electric,
    chart_quadrature,
    energy_check,
    spherical_arrays,
)
from scripts.tools.check_igrf_spectral_energy import energy_modes
from scripts.tools.check_igrf_tube_field import tube_jacobian


def main():
    """Assemble matching energy and boundary work, then evolve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--energy-degrees", type=int, nargs="+", default=[32, 48])
    parser.add_argument(
        "--energy-prefix",
        type=Path,
        default=Path(__file__).parent / "mixed-final",
        help="Prefix of the matching full-energy histories, before -pN-lL.npz.",
    )
    parser.add_argument("--work-order", type=int, default=48)
    parser.add_argument("--work-longitudes", type=int, default=128)
    parser.add_argument("--lower-degree", type=int, default=12)
    parser.add_argument("--lower-work-order", type=int)
    parser.add_argument("--lower-work-longitudes", type=int, default=96)
    parser.add_argument(
        "--lower-maps",
        type=Path,
        help="Direct lower current/lifting maps on one common work rule.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed solve.")
    if args.lower_degree < 12 or args.lower_degree > min(args.energy_degrees):
        parser.error("The lower degree must be between 12 and both energy cutoffs.")
    if args.lower_degree != 12 and args.lower_maps is None:
        parser.error("Lower enrichment requires separately resolved lower work.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    maps_path = previous / "matched-mu16-lower12.maps.npz"
    energy_path = previous / "energy-fine-l48.sources.npz"
    sources = dict(np.load(args.sources))
    energy = dict(np.load(energy_path))
    with np.load(geometry_path) as data:
        geometries = {
            region: dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            for region in ("closed", "cap")
        }
    geometry = geometries["cap"]
    with np.load(maps_path if args.lower_maps is None else args.lower_maps) as data:
        inner = (
            {k.removeprefix("inner_"): data[k] for k in data.files if k.startswith("inner_")}
            if args.lower_maps is None
            else dict(data)
        )
    if args.lower_work_order is not None:
        target = chart_quadrature(
            geometries,
            "inner",
            order=args.lower_work_order,
            longitudes=args.lower_work_longitudes,
            coordinate="endpoint_mu",
        )
        for key in ("sheet_current", "footprint_potential"):
            target[key] = interpolate_lower_sources(inner[key], inner, target)
        inner = target
    work = chart_quadrature(
        {"cap": geometry},
        "upper",
        order=args.work_order,
        longitudes=args.work_longitudes,
        coordinate="endpoint_mu",
    )
    q, nv = (len(np.unique(sources["labels"][:, i])) for i in (0, 1))
    mu = np.sin(work["labels"][: args.work_order * args.work_longitudes : args.work_longitudes, 0])
    values = interpolate_upper_sources(
        upper_boundary_source_field(sources).reshape(2, q, nv, 3, -1), mu, args.work_longitudes
    ).reshape(len(work["points"]), 3, -1)
    field = igrf_snapshot()
    full_basis = SHBasis(48, 48, legendre_method="scipy")
    nfull = np.asarray(full_basis.n)
    paths = [
        Path(__file__),
        args.sources,
        geometry_path,
        maps_path,
        energy_path,
        *args.history,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    if args.lower_maps is not None:
        paths.append(args.lower_maps)
    basis = SHBasis(args.lower_degree, args.lower_degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    order = np.r_[np.flatnonzero(ell <= 12), np.flatnonzero(ell > 12)]
    size = len(ell) + inner["footprint_potential"].shape[-1] + energy["coordinates"].shape[1]
    lower_work = np.zeros((size, size))
    # One physical K and one quadrature for ALL resistance pairings.
    # Mixing a truncated spectral block with direct source--source work
    # broke passivity; that rejected option is no longer a solve path.
    for begin in range(0, len(inner["points"]), 256):
        part = slice(begin, begin + 256)
        _, n, _, G = spherical_arrays(inner["points"][part], basis)
        smooth = -np.cross(
            n, (G * ((2 * ell + 1) / (ell * (ell + 1)))).transpose(2, 0, 1)
        ).transpose(1, 2, 0)[..., order]
        K = np.concatenate(
            (
                smooth,
                np.cross(n, inner["footprint_potential"][part, 4:7].transpose(2, 0, 1)).transpose(
                    1, 2, 0
                ),
                inner["sheet_current"][part] @ energy["coordinates"],
            ),
            axis=-1,
        )
        _, E, _ = boundary_electric(field, inner["points"][part], K, sheet_current=K)
        lower_work += np.einsum("pci,pcj,p->ij", K, E, inner["weights"][part], optimize=True)
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        work_order=args.work_order,
        work_longitudes=args.work_longitudes,
        lower_work_order=args.lower_work_order,
        lower_work_longitudes=args.lower_work_longitudes
        if args.lower_work_order is not None
        else None,
        histories=[],
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    for path in args.history:
        h = dict(np.load(path))
        start = int(h["upper_interface_start"])
        stop = start + h["upper_interface_coefficients"].shape[1]
        Q, T, V = h["coordinates"], h["evolution_coordinates"], h["reference_embedding"]
        size = len(h["H"])
        D = np.zeros((size, size))
        f = np.zeros(size)
        active = np.r_[np.arange(start, stop), np.arange(size - Q.shape[1], size)]
        for begin in range(0, len(work["points"]), 256):
            part = slice(begin, begin + 256)
            x, labels, legs = (work[k][part] for k in ("points", "labels", "leg"))
            _, J = tube_jacobian(geometry, labels)
            _, G = enriched_potential_traces(
                x,
                labels,
                legs,
                J[np.arange(len(x)), :, legs],
                SHBasis(16, 16, legendre_method="scipy"),
                interface_order=int(h["upper_interface_radial_degree"]),
                longitude_degree=12,
            )
            B = np.concatenate((G @ h["upper_potential_coordinates"], values[part] @ Q), axis=-1)
            g, E, drive = boundary_electric(field, x, B)
            w = work["weights"][part]
            D[np.ix_(active, active)] += np.einsum("pci,pcj,p->ij", g, E, w, optimize=True)
            f[active] += np.einsum("pci,pc,p->i", g, drive, w, optimize=True)
        extra = (
            SHBasis(
                args.lower_degree, args.lower_degree, legendre_method="scipy"
            ).coefficient_count
            - start
        )
        retained = np.r_[np.arange(start), np.arange(start, size) + extra]
        new_start = start + extra
        Vnew = np.zeros((V.shape[0], size + extra))
        Vnew[:, retained] = V
        Tnew = np.zeros((size + extra, T.shape[1] + extra))
        reduced_retained = np.r_[np.arange(start), np.arange(start, T.shape[1]) + extra]
        Tnew[np.ix_(retained, reduced_retained)] = T
        Tnew[start + np.arange(extra), start + np.arange(extra)] = 1
        Dnew = np.zeros((size + extra, size + extra))
        Dnew[np.ix_(retained, retained)] = D
        fnew = np.zeros(size + extra)
        fnew[retained] = f
        lower_rows = np.r_[np.arange(new_start), np.arange(stop + extra, size + extra)]
        Dnew[np.ix_(lower_rows, lower_rows)] += lower_work
        reduced_work = Tnew.T @ Dnew @ Tnew
        minimum_work = float(np.linalg.eigvalsh((reduced_work + reduced_work.T) / 2)[0])
        if minimum_work <= 0:
            report["rejected_work"] = dict(
                history=str(path), minimum_symmetric_eigenvalue=minimum_work
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            raise ArithmeticError(
                "The discretized boundary work is not passive; refine its integration, never shift its spectrum."
            )
        metrics = []
        histories = []
        checks = []
        for degree in args.energy_degrees:
            keep = nfull <= degree
            basis = SHBasis(degree, degree, legendre_method="scipy")
            ell = np.asarray(basis.n)
            currents = dict(
                basis=basis,
                source="independent-segments",
                current_field="free",
                coefficients=energy["coefficients"][:, :, keep],
                current_coordinates=Q,
            )
            modes = (
                energy_modes(
                    currents,
                    12,
                    OUTER,
                    energy["lower_moments"][keep],
                    energy["upper_moments"][keep],
                    upper_degree=16,
                )
                @ V
            )
            C = h["upper_interface_coefficients"][
                np.asarray(
                    SHBasis(
                        int(h["upper_interface_degree"]),
                        int(h["upper_interface_degree"]),
                        legendre_method="scipy",
                    ).n
                )
                <= degree
            ]
            modes[0, :, start:stop] = ell[:, None] / OUTER * C
            modes[1, :, start:stop] = C / OUTER
            half = np.zeros((len(ell), size))
            width = energy["upper_moments"].shape[1]
            half[:, -Q.shape[1] :] = (
                ((2 * ell + 1) / (4 * np.pi * ell * (ell + 1)))[:, None]
                * energy["upper_moments"][keep]
                @ (Q[-2 * width : -width] - Q[-width:])
            )
            nonfree = np.r_[np.arange(start), np.arange(stop, size)]
            identity = (
                modes[0] + (ell + 1)[:, None] * modes[1] - (2 * ell + 1)[:, None] / OUTER * half
            )
            np.testing.assert_allclose(identity[:, nonfree], 0, atol=2e-12, rtol=0)
            correction = -OUTER * modes[1] + 2 * half
            correction[:, start:stop] = 0
            exterior = OUTER * modes[1] - half
            exterior[:, start:stop] = 0
            old_path = args.energy_prefix.with_name(
                args.energy_prefix.name
                + f"-p{int(h['upper_interface_radial_degree'])}-l{degree}.npz"
            )
            report["provenance"][str(old_path)] = hashlib.sha256(old_path.read_bytes()).hexdigest()
            with np.load(old_path) as old:
                np.testing.assert_array_equal(old["reference_embedding"], V)
                np.testing.assert_array_equal(
                    old["upper_interface_coefficients"], h["upper_interface_coefficients"]
                )
                H = old["H"].copy()
            self_energy, cross = potential_energy_pairings(correction, basis, modes[0])
            H += self_energy + cross + cross.T
            inner_modes = (
                energy_modes(
                    currents,
                    12,
                    INNER,
                    energy["lower_moments"][keep],
                    energy["upper_moments"][keep],
                    upper_degree=16,
                )[0]
                @ V
            )
            regular_normal = ell / INNER * (INNER / OUTER) ** ell
            inner_modes[:, start:stop] = regular_normal[:, None] * C
            inner_modes += regular_normal[:, None] * correction
            new_H = np.zeros_like(Dnew)
            new_H[np.ix_(retained, retained)] = H
            added = np.flatnonzero((ell > 12) & (ell <= args.lower_degree))
            rows = start + np.arange(extra)
            factor = 4 * np.pi * INNER**3 / (ell[added] * (ell[added] + 1))
            pair = factor[:, None] * inner_modes[added]
            new_H[np.ix_(rows, retained)] = pair
            new_H[np.ix_(retained, rows)] = pair.T
            new_H[rows, rows] = factor * (
                1 + ell[added] / (ell[added] + 1) * (INNER / OUTER) ** (2 * ell[added] + 1)
            )
            correction_new = np.zeros((len(ell), size + extra))
            correction_new[:, retained] = correction
            exterior_new = np.zeros_like(correction_new)
            exterior_new[:, retained] = exterior
            H = new_H
            reduced = Tnew.T @ H @ Tnew
            minimum = float(np.linalg.eigvalsh(reduced)[0])
            if minimum <= 0:
                raise ArithmeticError("The complete physical energy is not positive.")
            evolution = np.linalg.solve(reduced, -np.column_stack((reduced_work, Tnew.T @ fnew)))
            state, rate = trajectory(
                dict(H=reduced, A=evolution[:, :-1], forcing=evolution[:, -1]), h["times"]
            )
            saved = dict(
                h,
                H=H,
                D=Dnew,
                f=fnew,
                state=state @ Tnew.T,
                rate=rate @ Tnew.T,
                energy_degree=np.array(degree),
                evolution_coordinates=Tnew,
                reference_embedding=Vnew,
                upper_interface_start=np.array(new_start),
                lower_potential_degree=np.array(args.lower_degree),
                boundary_correction_coefficients=correction_new,
                outer_exterior_potential_coefficients=exterior_new,
                boundary_correction_degree=np.array(degree),
                upper_boundary_representation=np.array("total-potential-trace"),
            )
            destination = args.output.with_name(
                args.output.stem + f"-p{int(h['upper_interface_radial_degree'])}-l{degree}.npz"
            )
            if destination.exists():
                raise FileExistsError(destination)
            np.savez_compressed(destination, **saved)
            check = dict(
                history=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                energy_degree=degree,
                minimum_energy_eigenvalue=minimum,
                minimum_work_eigenvalue=minimum_work,
                exterior_identity_max=float(abs(identity[:, nonfree]).max()),
                algebraic_energy=energy_check(
                    saved, saved["state"], saved["rate"], saved["times"]
                ),
            )
            print(destination.name, "energy minimum", minimum, flush=True)
            metrics.append(H)
            histories.append(saved)
            checks.append(check)
        for saved, check in zip(histories, checks, strict=True):
            check["finest_energy_same_history"] = energy_check(
                dict(saved, H=metrics[-1]), saved["state"], saved["rate"], saved["times"]
            )
            check["coarsest_energy_same_history"] = energy_check(
                dict(saved, H=metrics[0]), saved["state"], saved["rate"], saved["times"]
            )
        report["histories"].extend(checks)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
