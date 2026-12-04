"""Observe each potential's own-sphere flux on patches and ribbon arcs.

For L=-Delta_Omega the lower jump chi has F=(1+4L)^(-1/2) chi;
the upper trace U has F=2/(sqrt(1+4L)+1) U. Their self fields have
vector potentials +n cross grad_Omega F below and -n cross grad_Omega F
above. In both cases the already verified scalar self-energy work is
radius*K*F. Reuse that work and the joined sphere Poisson inverse.

Replace ONLY this boundary's finite-band self contribution. Keep the
saved electric field, currents, other-boundary/reflection fields and
ODE rates unchanged. The same linear map observes rates and magnetic
endpoint changes. It does not complete the interior continuation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scripts.tools.observe_coupled_energy import total_scalar_trace
from scripts.tools.observe_coupled_faraday import map_upper, observation_knots, ribbon_paths
from scripts.tools.observe_coupled_fields import hodge_fields, meridian, upper_meridian

# isort: split
# The observers above locate the unchanged experiment's numerical code.
from fractional_igrf_check import sphere_form
from magnetic_fields import read_arrays
from patch_grid import patch_grid
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from surface_form import poisson_inverse
from surface_resolvent import energy_work, sphere_operators


def potential_flux_scalar(form, trace, *, upper, order, rtol):
    """Return F from physical self-energy work, with its own residual.

    Keep the constant in the shifted fractional solves. Only the final
    Poisson inverse fixes a gauge, which has no effect on curl A or
    oriented flux. No eigenvalue clipping or refitting is performed.
    """
    radius = OUTER if upper else INNER
    K, M, inverse, free, _ = sphere_operators(form, radius)
    coefficients = trace.reshape(np.prod(form.shape), -1)[free]
    work, solves = energy_work(
        K, M, inverse, coefficients, radius, upper=upper, order=order, rtol=rtol
    )
    loads = np.zeros((*form.shape, coefficients.shape[-1]))
    loads.reshape(-1, coefficients.shape[-1])[free] = work / radius
    inverse, _ = poisson_inverse(form, rtol=rtol)
    scalar = inverse(loads)
    actual = np.column_stack(
        [
            form.gradient_work(form.gradient(scalar[..., i])).ravel()
            for i in range(scalar.shape[-1])
        ]
    )
    rhs = loads.reshape(-1, coefficients.shape[-1]).copy()
    net_load = loads[:, 0].sum(axis=0)
    actual[form.fixed], rhs[form.fixed] = 0, 0
    return scalar, dict(
        fractional_solves=solves,
        net_scalar_load=net_load.tolist(),
        poisson_residual_norm=np.linalg.norm(actual - rhs, axis=0).tolist(),
        source_norm=np.linalg.norm(rhs, axis=0).tolist(),
    )


def boundary_vector_potential(form, scalar, table, *, upper):
    """Self A on its own sphere, in geographic Cartesian components."""
    radius = OUTER if upper else INNER
    _, _, rotated = hodge_fields(
        np.concatenate((np.zeros_like(scalar), scalar), axis=-1),
        table,
        form.local_count - form.degree,
        (form.width - 1) // 2,
        degree=form.degree,
        charts=form.charts,
        coordinate=upper_meridian if upper else meridian,
        radius=radius,
    )
    return (-1 if upper else 1) * radius * rotated


def self_flux_on_arcs(form, scalar, basis, finite, arcs, *, upper):
    """Integrate native and harmonic A on the same oriented arcs."""
    native_flux, finite_flux = np.zeros((2, scalar.shape[-1]))
    for table, dl in arcs:
        native_flux += np.einsum(
            "pc,pcf->f", dl, boundary_vector_potential(form, scalar, table, upper=upper)
        )
        for start in range(0, len(dl), 32):
            take = slice(start, start + 32)
            _, normal, _, gradient = spherical_arrays(table["points"][take], basis)
            vector = (-1 if upper else 1) * np.einsum(
                "pck,kf->pcf", np.cross(normal[..., None], gradient, axis=1), finite
            )
            finite_flux += np.einsum("pc,pcf->f", dl[take], vector)
    return native_flux, finite_flux


def main():
    """Save signed sector comparisons, never a corrected trajectory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), required=True)
    parser.add_argument("--orders", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Preserve earlier evidence; choose fresh output files.")
    if min(args.orders) < 2:
        parser.error("Use path quadrature orders >=2.")
    started = perf_counter()
    observed = json.loads(args.observation.read_text())
    provenance = dict(observed["provenance"])
    for name, digest in provenance.items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
    saved, report = read_arrays(Path(observed["options"]["trajectory"]), provenance)
    magnetic = Path(observed["options"]["magnetic"])
    mr = json.loads(magnetic.read_text())
    if (report["sha256"], mr["sha256"], mr["trajectory_sha256"]) != (
        observed["trajectory_sha256"],
        observed["magnetic_sha256"],
        report["sha256"],
    ):
        raise ValueError("The physical observations must belong to this same trajectory.")
    np.testing.assert_array_equal(saved["times"], observed["times_s"])
    # Only boundary traces enter here; leave the much larger volume
    # field on disk. Verify the same archive used in the full observer.
    magnetic_arrays = magnetic.with_suffix(".npz")
    with magnetic_arrays.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != mr["sha256"]:
        raise ValueError("Changed magnetic observation.")
    provenance[str(magnetic_arrays)] = digest
    geometry_path = Path(report["geometry"])
    provenance[str(geometry_path)] = report["provenance"][str(geometry_path)]
    paths = [Path(__file__), args.observation, args.controls, magnetic]
    paths += [
        Path(f.__code__.co_filename)
        for f in (total_scalar_trace, sphere_form, energy_work, poisson_inverse, hodge_fields)
    ]
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for name, digest in provenance.items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
    upper = args.boundary == "upper"
    geometry = load_tube_geometry(geometry_path)
    rule = json.loads(args.controls.read_text())[args.boundary]
    form = sphere_form(
        geometry,
        upper=upper,
        degree=report["options"][args.boundary + "_source"][-1],
        **{key: rule[key] for key in ("intervals", "m", "order", "longitudes")},
    )
    nt = len(saved["times"])
    trace = total_scalar_trace(saved, report["options"], form, upper=upper)
    trace = np.concatenate((trace[..., nt:], np.diff(trace[..., :nt], axis=-1)), axis=-1)
    scalar, detail = potential_flux_scalar(
        form, trace, upper=upper, order=rule["resolvent_order"], rtol=rule["rtol"]
    )
    print("Prepared native potential flux", args.boundary, perf_counter() - started, flush=True)
    # Include auxiliary knots in path integration, without changing
    # the physical fields or the patch boundaries.
    options = dict(report["options"])
    options[args.boundary + "_scalar"] = [rule["intervals"], rule["m"], form.degree]
    knots = observation_knots(options)
    basis = SHBasis(mr["options"]["degree"], mr["options"]["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    with np.load(magnetic_arrays) as arrays:
        np.testing.assert_array_equal(arrays["times"], saved["times"])
        np.testing.assert_array_equal(arrays["degrees"], ell)
        finite = arrays["traces"][int(upper), 0]
    finite = np.concatenate((finite[:, nt:], np.diff(finite[:, :nt], axis=-1)), axis=1)
    finite = finite / (ell + 1 if upper else 2 * ell + 1)[:, None]
    rows = [
        row
        for row in observed["patches"]
        if row["upper"] == upper
        and row["order"] == max(observed["options"]["orders"])
        and row["flux_order"] == max(observed["options"]["flux_orders"])
    ]
    ribbons = [
        row
        for row in observed["ribbons"]
        if row["order"] == max(observed["options"]["orders"])
        and row["flux_order"] == max(observed["options"]["flux_orders"])
    ]
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    results, ribbon_arcs = [], []
    for order in args.orders:
        for row in rows:
            width, longitude = observed["options"]["longitude_width"], row["longitude"]
            table, dl, incidence, _ = patch_grid(
                geometry,
                row["leg"],
                row["apex_bounds"],
                (longitude - width / 2, longitude + width / 2),
                knots,
                order=order,
            )
            if upper:
                table, dl = map_upper(geometry, table, dl)
            native_flux, finite_flux = self_flux_on_arcs(
                form, scalar, basis, finite, [(table, dl * incidence[:, :1])], upper=upper
            )
            change = unit * (native_flux - finite_flux)
            results.append(
                dict(
                    order=order,
                    longitude=longitude,
                    leg=row["leg"],
                    apex_bounds=row["apex_bounds"],
                    native_self_flux_rate_V=(unit * native_flux[:nt]).tolist(),
                    finite_self_flux_rate_V=(unit * finite_flux[:nt]).tolist(),
                    self_flux_change_V=change[:nt].tolist(),
                    native_self_endpoint_flux_change_Wb=(unit * native_flux[nt:]).tolist(),
                    finite_self_endpoint_flux_change_Wb=(unit * finite_flux[nt:]).tolist(),
                    unchanged_electric_circulation_V=row["electric_circulation_V"],
                    previous_faraday_defect_V=row["faraday_defect_V"],
                    faraday_defect_with_native_self_V=(
                        np.asarray(row["faraday_defect_V"]) + change[:nt]
                    ).tolist(),
                )
            )
        for row in ribbons:
            path = {k: row[k] for k in ("region", "leg", "apex_bounds", "longitude_bounds")}
            arcs, _, _, _ = ribbon_paths(
                geometry,
                path["region"],
                path["leg"],
                path["apex_bounds"],
                path["longitude_bounds"],
                knots,
                order=order,
            )
            native_flux, finite_flux = self_flux_on_arcs(
                form,
                scalar,
                basis,
                finite,
                [(table, dl) for is_upper, table, dl in arcs if is_upper == upper],
                upper=upper,
            )
            ribbon_arcs.append(
                dict(
                    **path,
                    direction=row["direction"],
                    longitude=row["longitude"],
                    order=order,
                    native_self_flux_rate_V=(unit * native_flux[:nt]).tolist(),
                    finite_self_flux_rate_V=(unit * finite_flux[:nt]).tolist(),
                    native_self_endpoint_flux_change_Wb=(unit * native_flux[nt:]).tolist(),
                    finite_self_endpoint_flux_change_Wb=(unit * finite_flux[nt:]).tolist(),
                )
            )
        print("Observed potential boundary flux", args.boundary, order, flush=True)
    for name, digest in provenance.items():
        with Path(name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation source or input: " + name)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        scalar=scalar[..., :nt],
        scalar_endpoint_change=scalar[..., nt:],
        times=saved["times"],
    )
    result = dict(
        scope=__doc__,
        options={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        rule=rule,
        trajectory_sha256=report["sha256"],
        magnetic_sha256=mr["sha256"],
        provenance=provenance,
        times_s=saved["times"].tolist(),
        scalar_solve=detail,
        patches=results,
        ribbon_arcs=ribbon_arcs,
        elapsed_seconds=perf_counter() - started,
        full_model_accepted=False,
        sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Completed native boundary self-flux control", args.output, flush=True)


if __name__ == "__main__":
    main()
