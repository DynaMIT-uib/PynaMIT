"""Measure lower-ionosphere electric work across the FAC sheet.

Use nonnegative weights from the *existing* scalar trial. Neither the
current, the load, nor a measured residual selects a coefficient. The
same scalar tests both the independent electric circulation and, through
Green's identity, the magnetic normal rate and the lower ODE rows.
The localized tests are not replacements for the sharp physical patch.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    boundary_fields,
    boundary_quadrature,
    hodge_fields,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    read_arrays,
    source_pairings,
    splines,
)

# isort: split
from surface_resolvent import prolong


def crossing_test(rule, resolution, *, leg, longitude, edges, half_width):
    """Build a positive test of the given apex-coordinate patch.

    On each chart, the spline coefficients select Greville points inside
    the patch. Its longitude weight is the Fejér mean of a periodic box:
    it preserves the integrated width and does not ring. Knot insertion
    embeds the test exactly; it does not refit the physical field.
    """
    fine, m, degree = rule
    k, modes = resolution
    if fine % k or not 1 <= modes <= m or not INNER < edges[0] < OUTER < edges[1]:
        raise ValueError("Use nested knot intervals, retained Fourier modes and a crossing patch.")
    base = splines(k, degree)
    q = np.array([np.mean(base.t[i + 1 : i + degree + 1]) for i in range(len(base.c))])
    lo = meridian(np.arcsin(np.sqrt((edges[0] - INNER) / (OUTER - INNER))), "closed")[0]
    hi = meridian(np.arcsin(np.sqrt(1 - OUTER / edges[1])), "cap")[0]
    meridional = np.zeros(len(CHARTS) * (len(q) - 1) + 1)
    for patch, (region, endpoint) in enumerate(CHARTS):
        if endpoint == leg:
            inside = q >= lo if region == "closed" else q <= hi
            sl = slice(patch * (len(q) - 1), patch * (len(q) - 1) + len(q))
            meridional[sl] = inside[::-1] if patch < len(CHARTS) // 2 else inside
    layers = len(CHARTS)
    coeff = prolong(meridional, (base,) * layers, (splines(fine, degree),) * layers)
    phases = np.zeros(2 * m + 1)
    phases[0] = half_width / np.pi
    j = np.arange(1, modes + 1)
    box = 2 * np.sin(j * half_width) / (np.pi * j) * (1 - j / (modes + 1))
    phases[j] = box * np.cos(j * longitude)
    phases[m + j] = box * np.sin(j * longitude)
    return coeff[:, None] * phases


def main():
    """Measure electric work, magnetic moments and physical areas."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--order", type=int, required=True)
    parser.add_argument("--longitudes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dst = args.output
    if dst.suffix != ".npz" or dst.exists() or dst.with_suffix(".json").exists():
        parser.error("Preserve existing observations; use a fresh NPZ/JSON pair.")
    if args.longitudes <= 2 * args.degree:
        parser.error("Resolve the observing magnetic longitude band.")
    pr, cases, groups = {}, [], []
    start = 0
    for path in args.trajectories:
        fields, tr = read_arrays(path, pr)
        if not cases:
            opts, gp, params = tr["options"], Path(tr["geometry"]), tr["units"]
            with gp.open("rb") as stream:
                gh = pr[str(gp)] = hashlib.file_digest(stream, "sha256").hexdigest()
        if (tr["options"], tr["geometry"], tr["provenance"][str(gp)], tr["units"]) != (
            opts,
            str(gp),
            gh,
            params,
        ):
            raise ValueError("Keep the physical geometry, scalar/current space and units fixed.")
        times = fields["times"]
        for prefix in ("", "mean_"):
            if prefix and "mean_lower_source" not in fields:
                continue
            z = {
                k: fields[prefix + k]
                for k in ("lower_source", "lower_scalar", "lower_scalar_rate")
            }
            groups.append(z)
            n = z["lower_scalar"].shape[-1]
            cases.append(
                dict(
                    trajectory_sha256=tr["sha256"],
                    path=str(path),
                    times_s=times.tolist(),
                    interval_mean=bool(prefix),
                    columns=[start, start + n],
                )
            )
            start += n
    batch = {name: np.concatenate([z[name] for z in groups], axis=-1) for name in groups[0]}
    geometry, field = load_tube_geometry(gp), igrf_snapshot()
    rule = opts["lower_scalar"]
    patch = dict(
        leg=0, longitude=0.7, edges=[OUTER - 0.0125, OUTER + 0.0125], half_width=np.pi / 48
    )
    resolutions = [(24, 12), (48, 32), (96, 64)]
    tests = np.stack([crossing_test(rule, s, **patch) for s in resolutions], axis=-1)
    coeff = np.concatenate((tests, np.zeros_like(tests)), axis=-1)
    basis = SHBasis(args.degree, args.degree, legendre_method="scipy")
    moments = np.zeros((len(basis.n), len(resolutions)))
    electric = np.zeros((len(resolutions), start))
    unit = params["magnetic_scale_T"] * params["reference_radius_m"] ** 2
    area = np.zeros(len(resolutions))
    # Only one leg is supported. Reject exactly zero B-spline support
    # before evaluating the loads; do not threshold a physical field.
    for table, ds in boundary_quadrature(
        opts,
        geometry,
        upper=False,
        order=args.order,
        longitudes=args.longitudes,
        harmonic_degree=args.degree,
    ):
        if table["leg"][0] != patch["leg"]:
            continue
        eta, grad, _ = hodge_fields(coeff, table, *rule[:2], degree=rule[2])
        eta = eta[:, : len(resolutions)]
        keep = np.any(eta != 0, axis=1) | np.any(grad != 0, axis=(1, 2))
        if not keep.any():
            continue
        table = {k: a[keep] for k, a in table.items()}
        eta, grad, ds = eta[keep], grad[keep], ds[keep]
        _, E, _ = boundary_fields(batch, opts, table, upper=False, field=field)
        rotated = np.cross(table["points"][..., None] / INNER, grad, axis=1)
        electric -= unit * np.einsum("p,pci,pcj->ij", ds, rotated, E[..., :start], optimize=True)
        moments += source_pairings(table["points"], basis, ds[:, None] * eta, method="ducc")
        area += ds @ eta
    with dst.open("xb") as f:
        np.savez_compressed(
            f,
            tests=tests,
            moments=moments,
            degrees=np.asarray(basis.n),
            electric_V=electric,
            area_m2=area * params["reference_radius_m"] ** 2,
        )
    for fn in (main, hodge_fields, boundary_fields, boundary_quadrature, prolong):
        f = Path(fn.__code__.co_filename)
        pr[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    result = dict(
        scope=__doc__,
        sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        geometry_sha256=gh,
        cases=cases,
        patch=patch,
        tests=resolutions,
        scalar_rule=rule,
        degree=args.degree,
        quadrature=[args.order, args.longitudes],
        area_km2=(area * (params["reference_radius_m"] / 1000) ** 2).tolist(),
        units=params,
        provenance=pr,
        full_model_accepted=False,
    )
    with dst.with_suffix(".json").open("x") as f:
        json.dump(result, f, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
