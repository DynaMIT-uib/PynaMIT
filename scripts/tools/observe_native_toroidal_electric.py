"""Observe pointwise electric induction from the native toroidal field.

In the gauge A_T.dx = psi dr, curl(A_T) corresponds to d(psi) wedge dr.
Its contribution to the mapped electric covector on a traced leg is

    e_i(end) - e_i(start) = integral [partial_i psi_dot]_r dr.

The derivative is at fixed radius and fixed other field-line label. This
identity also holds at a variable-radius apex: the terms proportional to
its derivative cancel. Differentiate the shell's actual splines and
Fourier modes; do not difference adjacent lines or times. Subtract the
original harmonic toroidal field integrated on its original ribbon.
Keep the poloidal field, boundary loads, trajectory and geometry fixed.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_electric import leg_ribbon

# isort: split
# Use the experiment's own current sources and surface Poisson inverse.
from current_basis import CurrentBasis
from experiments.igrf.surface_scalar import fourier
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_current_reconstruction import factored_current
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from shell_current import cap_coordinate, shell_current_source
from surface_form import poisson_inverse


def shell_covectors(geometry, coordinates, radius, legs, rule):
    """Evaluate (partial_angle, partial_longitude) psi at fixed r."""
    source = shell_current_source(
        geometry,
        coordinates,
        radius,
        (rule["intervals"], rule["m"], rule["longitudes"], rule["order"]),
        degree=rule["degree"],
    )
    form = source.form
    count = coordinates["regular"].shape[1]
    rhs = source.source_load(np.eye(count))[..., 0, :]
    inverse, _ = poisson_inverse(form, rtol=rule["rtol"])
    return shell_potential_gradient(form, inverse(rhs), radius, legs)


def shell_meridian(region, radius, u):
    """Shell chart coordinate and its derivative in source angle."""
    if region == "cap":
        return cap_coordinate(np.arcsin(np.sqrt(1 - OUTER / u)), radius)
    q = np.sqrt(OUTER * (u - radius) / (u * (OUTER - radius)))
    du_da = 2 * np.sqrt((u - INNER) * (OUTER - u))
    return q, OUTER * radius * du_da / (2 * q * (OUTER - radius) * u**2)


def shell_potential_gradient(form, psi, radius, legs):
    """Differentiate a shell scalar at fixed-radius tube labels."""
    result = np.empty((len(legs), 2, psi.shape[-1]))
    for patch, (region, leg) in enumerate(form.charts):
        take = [i for i, edge in enumerate(legs) if edge[:2] == (region, leg)]
        if not take:
            continue
        u, v = np.asarray([legs[i][2:] for i in take]).T
        q, dq_da = shell_meridian(region, radius, u)
        start = patch * (form.local_count - 1)
        c = psi[start : start + form.local_count]
        if patch < len(form.charts) // 2:
            c = c[::-1]
        meridian = BSpline(form.bases[patch].t, c, form.degree)
        V, Vv = fourier(v, (form.shape[1] - 1) // 2)
        result[take, 0] = np.einsum("pm,pmf->pf", V, meridian(q, nu=1)) * dq_da[:, None]
        result[take, 1] = np.einsum("pm,pmf->pf", Vv, meridian(q))
    return result


def native_covectors(geometry, coordinates, legs, top, rule, order):
    """Integrate on traced legs, splitting at endpoints and apices."""
    z, w = roots_legendre(order)
    result = np.zeros((len(legs), 2, coordinates["regular"].shape[1]))
    bounds = np.unique(np.r_[INNER, top])
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        # r = hi - s² removes the closed-leg turning singularity.
        ids = np.flatnonzero(top >= hi)
        active = [legs[i] for i in ids]
        s = np.sqrt(hi - lo) * (1 + z) / 2
        for r, weight in zip(hi - s**2, w * s * np.sqrt(hi - lo), strict=True):
            result[ids] += weight * shell_covectors(geometry, coordinates, r, active, rule)
        print("Integrated label gradients to radius", hi, "order", order, flush=True)
    return result


def harmonic_covectors(ribbon, points, radii, basis, coefficients):
    """Integrate the original toroidal field over the ribbon area."""
    degree = np.asarray(basis.n)
    current = dict(source="independent-segments", coefficients=coefficients)
    field = np.empty((len(points), 3, coefficients.shape[-1]))
    for start in range(0, len(points), 24):
        take = slice(start, start + 24)
        radius, index = np.unique(radii[take], return_inverse=True)
        jr = factored_current(current, radius)
        bdf = -radius[:, None, None] * jr / (degree * (degree + 1))[:, None]
        _, normal, _, gradient = spherical_arrays(points[take], basis)
        field[take] = np.einsum(
            "pck,pkf->pcf", np.cross(normal[..., None], gradient, axis=1), bdf[index]
        )
    area = ribbon["area_weights"]
    return -np.einsum("acpq,pqcf->paf", area, field.reshape(*area.shape[2:], 3, -1))


def main():
    """Compare the two toroidal contributions on one saved history."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--electric", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--radial-orders", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.radial_orders) < 2:
        parser.error("Use a fresh output and radial orders >=2.")
    start, provenance = perf_counter(), {}
    electric, er = read_arrays(args.electric.with_suffix(".npz"), provenance)
    saved, tr = read_arrays(Path(er["options"]["trajectory"]).with_suffix(".npz"), provenance)
    mp = Path(er["options"]["magnetic"])
    mr = json.loads(mp.read_text())
    gp = Path(tr["geometry"])
    for p in (
        mp,
        mp.with_suffix(".npz"),
        gp,
        args.controls,
        Path(__file__),
        *(
            Path(f.__code__.co_filename)
            for f in (
                leg_ribbon,
                cap_coordinate,
                shell_current_source,
                poisson_inverse,
                factored_current,
                fourier,
                spherical_arrays,
            )
        ),
    ):
        with p.open("rb") as stream:
            provenance[str(p)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not (
        er["trajectory_sha256"] == mr["trajectory_sha256"] == tr["sha256"]
        and er["magnetic_sha256"] == mr["sha256"] == provenance[str(mp.with_suffix(".npz"))]
        and provenance[str(gp)] == er["provenance"][str(gp)] == tr["provenance"][str(gp)]
    ):
        raise ValueError(
            "Electric fields, current rates and magnetic fields must use the same trajectory and geometry."
        )
    times = saved["times"]
    np.testing.assert_array_equal(electric["times"], times)
    basis = SHBasis(mr["options"]["degree"], mr["options"]["degree"], legendre_method="scipy")
    with np.load(mp.with_suffix(".npz")) as archive:
        np.testing.assert_array_equal(archive["times"], times)
        np.testing.assert_array_equal(archive["degrees"], basis.n)
        coefficients = np.ascontiguousarray(archive["coefficients"][:, 0, :, len(times) :])
    geometry = load_tube_geometry(gp)
    coordinates = CurrentBasis(geometry, **tr["current_basis"]).coordinates()
    rates = saved["amplitude_rates"]
    coordinates = dict(
        coordinates,
        regular=coordinates["regular"] @ rates,
        logarithmic=coordinates["logarithmic"] @ rates,
    )
    rule = json.loads(args.controls.read_text())["toroidal"]
    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"]
    legs, tops, groups = [], [], []
    q = max(er["options"]["orders"])
    for row in er["rows"]:
        if row["order"] != q:
            continue
        region, side, r = row["region"], row["leg"], row["radius"]
        u, v = np.asarray(row["apex"]), np.asarray(row["longitude"])
        cap = region == "cap"
        a = np.arcsin(np.sqrt(1 - OUTER / u if cap else (u - INNER) / (OUTER - INNER)))
        top = np.full(len(a), r) if r is not None else (np.full(len(a), OUTER) if cap else u)
        if r is None:
            fraction = np.zeros_like(a)
        elif cap:
            g = np.sqrt(u - OUTER)
            fraction = (
                (OUTER - r) / (OUTER - INNER) * (np.sqrt(u - INNER) + g) / (np.sqrt(u - r) + g)
            )
        else:
            fraction = np.sqrt((u - r) / (u - INNER))
        ribbon, ends, points, radii = leg_ribbon(
            geometry, region, side, a, v, 1, fraction, order=q
        )
        key = f"q{q}_{region}_leg{side}_r{r}"
        np.testing.assert_allclose(
            ends["points"][1], electric[key + "_points"], rtol=0, atol=2e-14
        )
        finite = harmonic_covectors(ribbon, points, radii, basis, coefficients)
        subset = slice(len(legs), len(legs) + len(u))
        legs.extend((region, side, ui, vi) for ui, vi in zip(u, v, strict=True))
        tops.extend(top)
        groups.append(
            (key, subset, finite, ribbon["endpoint_gradients"][1], ends["jacobian"][1, :, 1])
        )
        print("Separated finite-band toroidal contribution", key, flush=True)
    result = dict(
        scope=__doc__,
        trajectory_sha256=tr["sha256"],
        magnetic_sha256=mr["sha256"],
        times_s=times.tolist(),
        electric=str(args.electric),
        rule=rule,
        provenance=provenance,
        unit="Cartesian electric fields in V/m; covectors in V per label radian.",
        refinements=[],
        completed=False,
        full_model_accepted=False,
    )
    for order in args.radial_orders:
        native = native_covectors(geometry, coordinates, legs, np.asarray(tops), rule, order)
        fields = {}
        for key, ids, finite, dual, tangent in groups:
            change = unit * np.einsum("acp,paf->pcf", dual, native[ids] - finite)
            original = electric[key + "_electric_V_per_m"]
            fields[key] = dict(
                original_V_per_m=original.tolist(),
                change_V_per_m=change.tolist(),
                with_native_T_V_per_m=(original + change).tolist(),
                longitude_tangent_in_reference_radii=tangent.tolist(),
                finite_T_covector_V_per_rad=(
                    unit * tr["units"]["reference_radius_m"] * finite
                ).tolist(),
                native_T_covector_V_per_rad=(
                    unit * tr["units"]["reference_radius_m"] * native[ids]
                ).tolist(),
            )
        result["refinements"].append(dict(radial_order=order, fields=fields))
        result["elapsed_seconds"] = perf_counter() - start
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, digest in provenance.items():
        with Path(name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Changed observation input: " + name)
    result["completed"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
