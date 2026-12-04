"""Gap-plus-ball energy from scalar boundary traces and current fields.

For b=grad(psi), chi=psi_gap(a)-psi_ball(a) and U=psi_gap(R).
Normal continuity at a fixes the irregular solid harmonic. Green's
identity gives all potential pairings, including cross terms with any
solenoidal particular current field. Only current--current energy needs
a volume integral. These functions do not approximate a boundary load,
discard modes, or make an unresolved energy matrix positive.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import (
    continuity_radial_coefficients,
    magnetic_field_coefficients,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_loaded import energy_resolution, trajectory
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_source_solve import chart_quadrature, energy_check, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import (
    potential_source_moments,
    prepare_energy_currents,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian


def contracted_current_sources(report, amplitudes, degree):
    """Load disjoint current bands, contracting states before joining.

    Harmonic order is cosine then sine, not a concatenation of bands.
    All bands describe the same current coordinates and use the same
    Chebyshev radial coordinate, but may resolve it at different orders.
    Apply each band's continuity refinement at its own source nodes,
    then zero-pad for their common evaluation. Padding does not add or
    resample any source data. Hashes and coverage are checked here.
    """
    basis = SHBasis(degree, degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    paths = [Path(report["options"]["sources"])] + [
        Path(p).with_suffix(".sources.npz") for p in report.get("energy_bands", [])
    ]
    coefficients, coordinates, closed_log_coordinates = None, None, None
    covered = np.zeros(len(ell), dtype=bool)
    interpolation = report.get("radial_current_interpolation")
    if interpolation not in (None, "continuity-hermite"):
        raise ValueError(f"Unknown radial current interpolation: {interpolation}")
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != report["provenance"][str(path)]:
            raise ValueError(f"Current band differs from the saved trajectory: {path}")
        with np.load(path) as data:
            lo = int(data["min_degree"]) if "min_degree" in data else 1
            hi = int(data["degree"])
            selected = (ell >= lo) & (ell <= hi)
            if not np.any(selected):
                continue
            if np.any(covered[selected]):
                raise ValueError("Current integration bands overlap.")
            if coordinates is None:
                coordinates = data["coordinates"]
                closed_log_coordinates = data.get("closed_log_coordinates")
            else:
                np.testing.assert_array_equal(data["coordinates"], coordinates)
                if not np.array_equal(data.get("closed_log_coordinates"), closed_log_coordinates):
                    raise ValueError("Current bands use different logarithmic FAC coordinates.")
            values = data["coefficients"] @ amplitudes[-coordinates.shape[1] :]
            source_basis = SHBasis(hi, hi, min_degree=lo)
            values = values[:, :, np.asarray(source_basis.n) <= degree]
            if interpolation == "continuity-hermite":
                values = continuity_radial_coefficients(values, ell[selected])
            if coefficients is None:
                coefficients = np.zeros((*values.shape[:2], len(ell), values.shape[-1]))
            elif len(values) > len(coefficients):
                coefficients = np.pad(
                    coefficients, ((0, len(values) - len(coefficients)), (0, 0), (0, 0), (0, 0))
                )
            coefficients[: len(values), :, selected] = values
            covered[selected] = True
    if not np.all(covered):
        raise ValueError("Current integration bands leave missing harmonics.")
    return dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=coefficients,
        current_coordinates=coordinates,
        **(
            {"closed_log_coordinates": closed_log_coordinates}
            if closed_log_coordinates is not None
            else {}
        ),
    )


def potential_modes(degrees, radius, lower_jump, upper_trace):
    """Return (Br,Bcf,Bdf) for independent chi and U harmonic arrays.

    Arrays retain (harmonic, state) axes. Bcf multiplies grad_Omega Y;
    Bdf multiplies n cross grad_Omega Y. The regular lower ball has
    the same Br(a). There is no current in either potential region.
    """
    ell = np.asarray(degrees)[:, None]
    at_upper = ell / (2 * ell + 1) * (INNER / OUTER) ** (ell + 1) * lower_jump
    regular = (radius / OUTER) ** ell * (upper_trace - at_upper)
    irregular = ell / (2 * ell + 1) * (INNER / radius) ** (ell + 1) * lower_jump
    return np.stack(
        (
            (ell * regular - (ell + 1) * irregular) / radius,
            (regular + irregular) / radius,
            np.zeros_like(regular),
        )
    )


def poloidal_current_energy(currents, *, radial_order, green_order):
    """Integrate the free current field's poloidal gap-plus-ball energy.

    Br and Bcf come from the same radial Green reconstruction. The
    lower regular ball contributes a^3*|Br(a)|^2/l per harmonic; the
    gap contributes integral r^2*(|Br|^2+l(l+1)*|Bcf|^2) dr. Include
    all current-coordinate cross terms before any potential pairing.
    Toroidal energy is deliberately excluded: its complete source
    integral is prepared separately, without a harmonic tail cutoff.
    Return the form and its two boundary poloidal traces (r,cf).
    """
    if currents.get("current_field") != "free":
        raise ValueError("Potential/current energy requires the free particular field.")
    ell = np.asarray(currents["basis"].n)
    norm = 4 * np.pi / (2 * ell + 1)
    traces = magnetic_field_coefficients(currents, [INNER, OUTER], quadrature_order=green_order)[
        :, :2
    ]
    br = traces[0, 0]
    gram = br.T @ ((INNER**3 * norm / ell)[:, None] * br)
    z, w = roots_legendre(radial_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for radius, weight in zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True):
        b = magnetic_field_coefficients(currents, [radius], quadrature_order=green_order)[0, :2]
        metric = weight * radius**2 * norm * np.array([np.ones_like(ell), ell * (ell + 1)])
        gram += np.einsum("cki,ckj,ck->ij", b, b, metric, optimize=True)
    return gram, traces


def magnetic_energy(
    degrees,
    lower_jump,
    upper_trace,
    current_normal,
    current_energy,
    *,
    lower_free_space_gram=None,
    current_amplitudes=None,
):
    """Complete gap-plus-ball Gram matrix, including every cross term.

    current_normal has axes (inner/outer, harmonic, current coordinate).
    current_energy includes the gap and the regular lower ball, but no
    exterior region. lower_jump and upper_trace describe ALL potential
    corrections, including those tied to current amplitudes. In
    particular U must subtract the particular field's upper scalar
    trace when total upper potential is the chosen coordinate.

    By default, all potential terms use the supplied harmonic moments.
    An independently integrated lower_free_space_gram instead supplies
    the entire all-space energy of chi, including the current-tied
    lifting and its cross terms. It is NOT an additive correction or a
    replacement of only the free-potential diagonal block. Harmonics
    then evaluate the reflected field and the upper/current pairings;
    their convergence must still be checked separately.

    current_amplitudes maps the requested fields to current coordinates.
    Omit it for the original ordering (potentials, currents). Supply it
    for contracted fields or trials with potentials after the currents.
    No energy floor, discarded direction or symmetrization is applied.
    """
    ell = np.asarray(degrees)
    norm = 4 * np.pi / (2 * ell + 1)
    free_metric = INNER * norm * ell * (ell + 1) / (2 * ell + 1)
    if lower_free_space_gram is None:
        H = lower_jump.T @ (free_metric[:, None] * lower_jump)
    else:
        if np.shape(lower_free_space_gram) != (lower_jump.shape[1],) * 2:
            raise ValueError("The lower all-space Gram must cover every supplied field.")
        H = np.array(lower_free_space_gram, copy=True)
    # Green's identity, completed square:
    # Hpot = H_infinity(chi) - sum a*N/(2l+1)*(a/R)^(2l+1)*chi²
    #        + sum l*R*[U-(a/R)^(l+1)*chi]².
    # These are physical finite-domain terms, not a fitted tail model.
    # Completing the square also preserves cancellation in U directly.
    attenuation = (INNER / OUTER) ** (ell + 1)
    reflected = free_metric * (INNER / OUTER) ** (2 * ell + 1)
    H -= lower_jump.T @ (reflected[:, None] * lower_jump)
    regular = upper_trace - attenuation[:, None] * lower_jump
    H += regular.T @ ((OUTER * norm * ell)[:, None] * regular)

    cross = -lower_jump.T @ ((INNER**2 * norm)[:, None] * current_normal[0])
    cross += upper_trace.T @ ((OUTER**2 * norm)[:, None] * current_normal[1])
    if current_amplitudes is None:
        start = len(H) - len(current_energy)
        H[:, start:] += cross
        H[start:, :] += cross.T
        H[start:, start:] += current_energy
    else:
        if np.shape(current_amplitudes) != (len(current_energy), len(H)):
            raise ValueError("Current amplitudes must map every supplied field to its currents.")
        pairing = cross @ current_amplitudes
        H += pairing + pairing.T
        H += current_amplitudes.T @ current_energy @ current_amplitudes
    return H


def boundary_trace_coefficients(degrees, lower_jump, upper_trace, current_field):
    """Boundary loads of the SAME magnetic trial used by energy.

    current_field has axes (inner/outer,r/cf/df,harmonic,current).
    Return (inner/outer,cf/df,harmonic,state): lower sheet current
    n cross (b_plus-b_minus), or upper tangential magnetic field.
    The regular lower ball has Bcf=Br/l and Bdf=0. Audit units use
    mu0=1 in the magnetic jump; the load laws restore SI factors.
    """
    ell = np.asarray(degrees)[:, None]
    fields = np.stack(
        [potential_modes(degrees, radius, lower_jump, upper_trace) for radius in (INNER, OUTER)]
    )
    fields[..., -current_field.shape[-1] :] += current_field
    lower, upper = fields
    return np.stack((np.stack((-lower[2], lower[1] - lower[0] / ell)), upper[1:]))


def refined_current_coordinates(Q, closed_degree, closed_m, cap_coordinates, cap_m):
    """Embed the actual current trial in one Legendre/Fourier family.

    All regions reuse one raw shape layout; zeros select the different
    retained spaces. Shared closed-line amplitudes, independent cap
    legs, global balance and both separating sheets are unchanged.
    This is an exact embedding, not a projection of currents.
    """
    cap_degree = len(cap_coordinates) // (2 * cap_m + 1) - 1
    degree, m = max(3, closed_degree, cap_degree), max(12, closed_m, cap_m)
    width, size = 2 * m + 1, (degree + 1) * (2 * m + 1)
    grid = np.arange(size).reshape(degree + 1, width)
    old_rows = np.concatenate(
        [region * size + grid[:4, :25].ravel() for region in range(3)]
        + [3 * size + np.arange(25), 3 * size + width + np.arange(25)]
    )
    closed = grid[: closed_degree + 1, : 2 * closed_m + 1]
    added = np.ones_like(closed, dtype=bool)
    added[:4, :25] = False
    nold, nclosed, ncap = Q.shape[1], int(added.sum()), cap_coordinates.shape[1]
    S = np.zeros((3 * size + 2 * width, nold + nclosed + 2 * ncap))
    S[old_rows, :nold] = Q
    S[closed[added], nold + np.arange(nclosed)] = 1
    for leg in (0, 1):
        rows = (1 + leg) * size + grid[: cap_degree + 1, : 2 * cap_m + 1].ravel()
        columns = nold + nclosed + leg * ncap + np.arange(ncap)
        S[np.ix_(rows, columns)] = cap_coordinates
    return S, degree, m


def main():
    """Prepare current integrals, or evolve their matched trial."""
    from lower_enrichment import regional_traces

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--reuse-sources",
        type=Path,
        help="During preparation, reuse identical current columns on the same geometry and quadrature.",
    )
    parser.add_argument(
        "--cap-sources",
        type=Path,
        help="For preparation only: take cap coordinates from this source table before its boundary re-solve is finished.",
    )
    parser.add_argument("--degree", type=int, default=64)
    parser.add_argument("--radial-order", type=int, default=32)
    parser.add_argument("--source-order", type=int, default=80)
    parser.add_argument("--source-longitudes", type=int, default=160)
    parser.add_argument("--projection-order", type=int, default=32)
    parser.add_argument("--upper-projection-order", type=int, default=64)
    parser.add_argument("--projection-longitudes", type=int, default=160)
    parser.add_argument(
        "--lower-traces",
        type=Path,
        help="Reuse lower free-potential harmonics from a matching saved assembly.",
    )
    parser.add_argument("--energy-order", type=int, default=48)
    parser.add_argument("--green-order", type=int, default=48)
    parser.add_argument("--times", type=float, nargs="+", default=[0, 1, 5, 20, 60])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.steady.read_text())
    options = report["options"]
    if options.get("paired_potential_count"):
        parser.error("The rejected component-interpolated potential trial is not an energy basis.")
    paths = [args.steady, args.steady.with_suffix(".npz"), Path(options["geometry"])]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if provenance[str(paths[1])] != report["sha256"]:
        parser.error("Steady state does not match its recorded hash.")
    if provenance[str(paths[2])] != report["provenance"][str(paths[2])]:
        parser.error("Geometry differs from the steady solve.")
    old = dict(np.load(paths[1]))
    h = {k.removeprefix("trial_"): v for k, v in old.items() if k.startswith("trial_")}
    geometry = {}
    with np.load(paths[2]) as data:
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
    if args.cap_sources is not None:
        if not args.prepare:
            parser.error("An assembled trajectory must use its saved current coordinates.")
        cap = dict(np.load(args.cap_sources))
        if str(cap["geometry_hash"]) != provenance[str(paths[2])]:
            parser.error("Cap source coordinates use different geometry.")
        cap_coordinates, cap_m = cap["coordinates"], int(cap["longitude_degree"])
        paths.append(args.cap_sources)
    else:
        cap_coordinates, cap_m = old["cap_coordinates"], options["cap_longitude_degree"]
    S, p, m = refined_current_coordinates(
        old["coordinates"],
        options["closed_degree"],
        options["closed_longitude_degree"],
        cap_coordinates,
        cap_m,
    )
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    if args.prepare:
        if args.sources.exists() or args.sources.with_suffix(".json").exists():
            parser.error("Refusing to overwrite current integrals.")
        reused = None
        if args.reuse_sources is not None:
            previous_report = json.loads(args.reuse_sources.with_suffix(".json").read_text())
            if (
                previous_report["sha256"]
                != hashlib.sha256(args.reuse_sources.read_bytes()).hexdigest()
                or previous_report["provenance"][str(paths[2])] != provenance[str(paths[2])]
                or any(
                    previous_report["options"][key] != getattr(args, key)
                    for key in ("degree", "radial_order", "source_order", "source_longitudes")
                )
            ):
                parser.error("Reused sources require identical geometry and integration rules.")
            previous_steady_path = Path(previous_report["options"]["steady"])
            if (
                hashlib.sha256(previous_steady_path.read_bytes()).hexdigest()
                != previous_report["provenance"][str(previous_steady_path)]
            ):
                parser.error("Reused source trial no longer matches its preparation.")
            previous_options = json.loads(previous_steady_path.read_text())["options"]
            previous_p = max(3, previous_options["closed_degree"], previous_options["cap_degree"])
            previous_m = max(
                12,
                previous_options["closed_longitude_degree"],
                previous_options["cap_longitude_degree"],
            )
            if (previous_p, previous_m) != (p, m):
                parser.error("Reused coordinates must use the same raw Legendre/Fourier family.")
            reused = dict(np.load(args.reuse_sources))
            by_column = {column.tobytes(): i for i, column in enumerate(reused["coordinates"].T)}
            matches = np.array([by_column.get(column.tobytes(), -1) for column in S.T])
            missing = np.flatnonzero(matches < 0)
            if not len(missing):
                parser.error("No new current columns: use the existing source preparation.")
            paths += [
                args.reuse_sources,
                args.reuse_sources.with_suffix(".json"),
                previous_steady_path,
            ]
            print(
                "Reusing",
                int(np.sum(matches >= 0)),
                "current columns; integrating",
                len(missing),
                flush=True,
            )
        else:
            missing = np.arange(S.shape[1])
        currents = prepare_energy_currents(
            geometry,
            basis,
            S[:, missing],
            radial_order=args.radial_order,
            radial_degree=p,
            longitude_degree=m,
            order=args.source_order,
            longitudes=args.source_longitudes,
        )
        if reused is None:
            lower, upper = potential_source_moments(
                igrf_snapshot(),
                geometry,
                basis,
                radial_degree=3,
                longitude_degree=12,
                order=args.source_order,
                longitudes=args.source_longitudes,
            )
            coefficients = currents["coefficients"]
        else:
            coefficients = np.empty((*currents["coefficients"].shape[:-1], S.shape[1]))
            coefficients[..., missing] = currents["coefficients"]
            retained = np.flatnonzero(matches >= 0)
            coefficients[..., retained] = reused["coefficients"][..., matches[retained]]
            lower, upper = reused["lower_moments"], reused["upper_moments"]
        np.savez_compressed(
            args.sources,
            coefficients=coefficients,
            coordinates=S,
            lower_moments=lower,
            upper_moments=upper,
            degree=args.degree,
        )
        paths += [Path(__file__), *Path("scripts/tools").glob("check_igrf_*.py")]
        args.sources.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    scope="Current energy sources only; no trajectory or model acceptance.",
                    options={
                        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                    },
                    provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                    sha256=hashlib.sha256(args.sources.read_bytes()).hexdigest(),
                ),
                indent=2,
            )
            + "\n"
        )
        return
    if args.reuse_sources is not None:
        parser.error("--reuse-sources is only for current preparation.")
    if args.output is None:
        parser.error("Energy assembly requires --output.")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Refusing to overwrite a completed energy assembly.")
    source_report = json.loads(args.sources.with_suffix(".json").read_text())
    if source_report["provenance"][str(paths[2])] != provenance[str(paths[2])]:
        parser.error("Current energy was prepared on different geometry.")
    if source_report["sha256"] != hashlib.sha256(args.sources.read_bytes()).hexdigest():
        parser.error("Current integrals differ from their recorded hash.")
    source = dict(np.load(args.sources))
    np.testing.assert_array_equal(source["coordinates"], S)
    if int(source["degree"]) < args.degree:
        parser.error("Requested energy cutoff exceeds prepared current moments.")
    full = SHBasis(int(source["degree"]), int(source["degree"]), legendre_method="scipy")
    keep = np.asarray(full.n) <= args.degree
    currents = dict(
        basis=basis,
        source="independent-segments",
        current_field="free",
        coefficients=source["coefficients"][:, :, keep],
        current_coordinates=S,
    )
    ell, count = np.asarray(basis.n), len(old["state"])
    lc, uc = int(h["upper_interface_start"]), len(h["upper_potential_coordinates"])
    first = lc + uc
    if count != first + S.shape[1]:
        raise ValueError("Current/potential coordinate layout differs from the saved state.")
    chi, U = np.zeros((len(ell), count)), np.zeros((len(ell), count))
    native = np.flatnonzero(ell <= int(h["lower_potential_degree"]))
    ordered = np.r_[native[ell[native] <= 12], native[ell[native] > 12]]
    chi[ordered, np.arange(len(native))] = (
        -INNER * (2 * ell[ordered] + 1) / (ell[ordered] * (ell[ordered] + 1))
    )
    if args.lower_traces is not None:
        previous = json.loads(args.lower_traces.with_suffix(".json").read_text())
        if (
            hashlib.sha256(args.lower_traces.read_bytes()).hexdigest() != previous["sha256"]
            or previous["provenance"][str(paths[2])] != provenance[str(paths[2])]
        ):
            parser.error("Cached lower traces belong to different geometry or trial coordinates.")
        with np.load(args.lower_traces) as data:
            if bool(data.get("trial_lower_interface_hermite_traces", False)) != bool(
                h.get("lower_interface_hermite_traces", False)
            ):
                parser.error("Cached lower traces use different scalar shapes.")
            # These are lower potential integrals, not an experiment
            # history cache. Changed FAC amplitudes/spaces may reuse
            # them when the actual potential shapes are identical.
            for key in (
                "lower_potential_degree",
                "lower_interface_order",
                "lower_interface_logarithmic",
                "lower_interface_shared_footprints",
                "lower_interface_intervals",
                "lower_interface_longitude_degree",
                "lower_interface_coordinates",
                "projection",
                "upper_interface_start",
            ):
                np.testing.assert_array_equal(data["trial_" + key], h[key])
            if int(data["energy_degree"]) < args.degree:
                parser.error("Cached lower traces do not reach the requested harmonic degree.")
            old_basis = SHBasis(
                int(data["energy_degree"]), int(data["energy_degree"]), legendre_method="scipy"
            )
            chi[:, :lc] = data["lower_jump"][np.asarray(old_basis.n) <= args.degree, :lc]
        paths += [args.lower_traces, args.lower_traces.with_suffix(".json")]
    for lower in (True, False):
        if lower and args.lower_traces is not None:
            continue
        rule = chart_quadrature(
            geometry,
            "inner" if lower else "upper",
            order=args.projection_order if lower else args.upper_projection_order,
            longitudes=args.projection_longitudes,
            coordinate="endpoint_mu",
            radial_intervals=int(h["lower_interface_intervals"]) if lower else None,
        )
        projected = np.zeros((len(ell), lc - len(native) if lower else uc))
        for begin in range(0, len(rule["points"]), 256):
            table = {k: v[begin : begin + 256] for k, v in rule.items()}
            G = spherical_arrays(table["points"], basis)[3] / (INNER if lower else OUTER)
            if lower:
                _, gradient = regional_traces(
                    table,
                    geometry,
                    int(h["lower_interface_order"]),
                    logarithmic=bool(h["lower_interface_logarithmic"]),
                    shared_footprints=bool(h["lower_interface_shared_footprints"]),
                    radial_intervals=int(h["lower_interface_intervals"]),
                    longitude_degree=int(h["lower_interface_longitude_degree"]),
                    hermite_traces=bool(h.get("lower_interface_hermite_traces", False)),
                )
                gradient = (gradient - G[..., native] @ h["projection"]) @ h[
                    "lower_interface_coordinates"
                ]
            else:
                _, J = tube_jacobian(geometry["cap"], table["labels"])
                _, gradient = enriched_potential_traces(
                    table["points"],
                    table["labels"],
                    table["leg"],
                    J[np.arange(len(J)), :, table["leg"]],
                    SHBasis(16, 16, legendre_method="scipy"),
                    interface_order=int(h["upper_interface_radial_degree"]),
                    longitude_degree=12,
                )
                gradient = gradient @ h["upper_potential_coordinates"]
            projected += np.einsum("pci,pcj,p->ij", G, gradient, table["weights"], optimize=True)
        projected /= (4 * np.pi * ell * (ell + 1) / (2 * ell + 1))[:, None]
        if lower:
            chi[:, len(native) : lc] = projected
        else:
            U[:, lc:first] = projected
        print(
            "Projected normalized", "lower" if lower else "upper", "potential traces", flush=True
        )
    factor = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    chi[:, first : first + old["coordinates"].shape[1]] = factor[:, None] * (
        source["lower_moments"][keep] @ old["lifting"]
    )
    Q = old["coordinates"]
    U[:, first : first + Q.shape[1]] = (
        2 * factor[:, None] * (source["upper_moments"][keep] @ (Q[-50:-25] - Q[-25:]))
    )
    traces = magnetic_field_coefficients(
        currents, [INNER, OUTER], quadrature_order=args.green_order
    )
    U[:, first:] -= OUTER * traces[1, 1]
    norm = 4 * np.pi / (2 * ell + 1)
    J = traces[0, 0].T @ ((INNER**3 * norm / ell)[:, None] * traces[0, 0])
    z, w = roots_legendre(args.energy_order)
    t = np.sqrt(OUTER - INNER) * (z + 1) / 2
    for i, (r, weight) in enumerate(
        zip(OUTER - t**2, np.sqrt(OUTER - INNER) * t * w, strict=True)
    ):
        b = magnetic_field_coefficients(currents, [r], quadrature_order=args.green_order)[0]
        metric = (
            weight * r**2 * norm * np.array([np.ones_like(ell), ell * (ell + 1), ell * (ell + 1)])
        )
        J += np.einsum("cki,ckj,ck->ij", b, b, metric, optimize=True)
        print("Current energy sphere", i + 1, "/", args.energy_order, flush=True)
    H = magnetic_energy(ell, chi, U, traces[:, 0], J)
    resolution = energy_resolution(H)
    saved = dict(
        old,
        H=H,
        lower_jump=chi,
        upper_trace=U,
        current_energy=J,
        current_normal=traces[:, 0],
        energy_degree=args.degree,
    )
    checks = None
    if resolution["numerically_resolved"]:
        print("Energy rank check passed; evolving finite-cutoff audit", len(H), flush=True)
        rhs = np.linalg.solve(H, -np.column_stack((old["D"], old["f"])))
        times = np.asarray(args.times)
        state, rate = trajectory(dict(H=H, A=rhs[:, :-1], forcing=rhs[:, -1]), times)
        saved.update(state=state, rate=rate, times=times)
        checks = energy_check(saved, state, rate, times)
    np.savez_compressed(args.output.with_suffix(".npz"), **saved)
    paths += [
        Path(__file__),
        args.sources,
        args.sources.with_suffix(".json"),
        Path(__file__).with_name("lower_enrichment.py"),
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                full_model_accepted=False,
                energy_resolution=resolution,
                algebraic_energy=checks,
                independent_dynamic_boundary_validation=False,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
                provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved energy assembly", args.output, resolution, flush=True)


if __name__ == "__main__":
    main()
