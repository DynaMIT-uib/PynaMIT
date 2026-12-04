"""Compare mapped endpoint E with the voltage of a closed ribbon.

The cap perimeter runs forward on the lower arc and back on the upper.
Thus integral (E_mapped - E_upper).dx_upper equals perimeter voltage
plus magnetic flux rate. On closed lines the two lower-to-apex maps
enter with signs -leg0,+leg1. This agreement must hold even for a
history which violates Faraday. The physical defect is a separate test.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_electric import leg_ribbon, magnetic_values
from scripts.tools.observe_coupled_fields import boundary_fields

from pynamit.simulation.electrodynamics.field_line_induction import ribbon_electric_field_operators

# isort: split
# Import the same physical chart and boundary laws as the two observers.
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import igrf_snapshot


def label_quadrature(row, order):
    """Integrate along chart angle or apex longitude."""
    u = np.asarray(row["apex_bounds"])
    angle = np.arcsin(
        np.sqrt((u - INNER) / (OUTER - INNER) if row["region"] == "closed" else 1 - OUTER / u)
    )
    longitude = row["longitude_bounds"]
    axis = 0 if row["direction"] == "apex" else 1
    left, right = (angle, longitude)[axis]
    z, w = roots_legendre(order)
    q, weight = (left + right) / 2 + (right - left) / 2 * z, (right - left) / 2 * w
    if axis == 0:
        return q, np.full_like(q, longitude[0]), axis, weight
    return np.full_like(q, angle[0]), q, axis, weight


def mapped_arc_voltages(ribbon, ends, rate, lower, prescribed, axis, weight):
    """Integrate the reconstructed Cartesian E on an endpoint arc."""
    transport, induction = ribbon_electric_field_operators(ribbon)
    lifted = np.asarray(transport(lower.swapaxes(0, 1))).swapaxes(0, 1)
    induced = np.asarray(induction(rate.swapaxes(0, 1))).swapaxes(0, 1)
    dl = ends["jacobian"][:, :, axis] * weight[None, :, None]
    return np.stack(
        [
            np.einsum("pc,pct->t", dl[0], lower),
            np.einsum("pc,pct->t", dl[1], lifted),
            np.einsum("pc,pct->t", dl[1], prescribed),
            np.einsum("pc,pct->t", dl[1], induced),
            np.einsum("pc,pct->t", dl[1], lifted + induced - prescribed),
        ]
    )


def main():
    """Compare two independent evaluations on a saved physical path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", required=True, type=Path)
    parser.add_argument("--segment", choices=("closed", "cap0", "cap1"), required=True)
    parser.add_argument("--direction", choices=("apex", "longitude"), required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--label-orders", nargs="+", type=int, required=True)
    parser.add_argument("--line-orders", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(*args.label_orders, *args.line_orders) < 2:
        parser.error("Use a fresh output and quadrature orders of at least two.")
    started = perf_counter()
    original = json.loads(args.observation.read_text())
    opts = original["options"]
    region = "closed" if args.segment == "closed" else "cap"
    leg = None if region == "closed" else int(args.segment[-1])
    rows = [
        row
        for row in original["ribbons"]
        if (row["region"], row["leg"], row["direction"], row["longitude"])
        == (region, leg, args.direction, args.longitude)
    ]
    if not rows:
        parser.error("This physical path is absent from the reference observer.")
    row = max(rows, key=lambda r: (r["order"], r["flux_order"]))
    E_perimeter = np.asarray(row["electric_voltage_V"])
    A_perimeter = np.asarray(row["poloidal_flux_rate_V"]) + row["toroidal_flux_rate_V"]
    np.testing.assert_allclose(E_perimeter + A_perimeter, row["faraday_defect_V"], atol=1e-11)
    provenance = {}
    saved, tr = read_arrays(Path(opts["trajectory"]), provenance)
    magnetic = Path(opts["magnetic"])
    mr = json.loads(magnetic.read_text())
    geometry_path = Path(tr["geometry"])
    for path in (
        args.observation,
        magnetic,
        magnetic.with_suffix(".npz"),
        geometry_path,
        Path(__file__),
        *(
            Path(f.__code__.co_filename)
            for f in (leg_ribbon, boundary_fields, ribbon_electric_field_operators)
        ),
    ):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    if not (
        tr["sha256"] == mr["trajectory_sha256"] == original["trajectory_sha256"]
        and mr["sha256"]
        == original["magnetic_sha256"]
        == provenance[str(magnetic.with_suffix(".npz"))]
        and provenance[str(geometry_path)]
        == mr["provenance"][str(geometry_path)]
        == tr["provenance"][str(geometry_path)]
    ):
        raise ValueError("Mismatch in the trajectory, field observer or geometry.")
    geometry, field = load_tube_geometry(geometry_path), igrf_snapshot()
    nt = len(saved["times"])
    degree = mr["options"]["degree"]
    basis = SHBasis(degree, degree, legendre_method="scipy")
    with np.load(magnetic.with_suffix(".npz")) as observed:
        np.testing.assert_array_equal(saved["times"], observed["times"])
        np.testing.assert_array_equal(saved["times"], original["times_s"])
        np.testing.assert_array_equal(basis.n, observed["degrees"])
        currents = dict(
            basis=basis,
            source="independent-segments",
            current_field="free",
            coefficients=np.ascontiguousarray(observed["coefficients"][..., nt:]),
        )
        traces = observed["traces"][..., nt:]
    unit = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    results = []
    for q in args.label_orders:
        angle, v, axis, weight = label_quadrature(row, q)
        for order in args.line_orders:
            terms = np.zeros((5, nt))
            for side, sign in ((0, -1), (1, 1)) if region == "closed" else ((leg, 1),):
                ribbon, ends, points, radii = leg_ribbon(
                    geometry, region, side, angle, v, 1, 0, order=order
                )
                endpoints = []
                for k in range(2 if region == "cap" else 1):
                    table = dict(
                        points=ends["points"][k],
                        labels=ends["labels"][k],
                        surface_jacobian=ends["jacobian"][k, :, :2],
                        region=np.full(q, region == "cap"),
                        leg=np.full(q, side),
                    )
                    _, E, _ = boundary_fields(
                        saved,
                        tr["options"],
                        table,
                        upper=bool(k),
                        field=field,
                        drive_scale=tr["controls"]["drive_scale"],
                    )
                    endpoints.append(E[..., :nt])
                if region == "closed":
                    endpoints.append(
                        np.zeros_like(endpoints[0])
                    )  # opposite mapped leg, not an apex load
                rate = magnetic_values(
                    currents, traces, points, radii, green_order=opts["green_order"]
                )
                terms += (
                    sign * unit * mapped_arc_voltages(ribbon, ends, rate, *endpoints, axis, weight)
                )
            lower, lifted, upper, flux, defect = terms
            result = dict(
                label_order=q,
                line_order=order,
                lower_arc_V=lower.tolist(),
                lifted_lower_arc_V=lifted.tolist(),
                upper_load_arc_V=upper.tolist(),
                area_flux_rate_V=flux.tolist(),
                mapped_endpoint_defect_V=defect.tolist(),
                boundary_voltage_difference_V=(lower - upper - E_perimeter).tolist(),
                area_minus_perimeter_flux_V=(flux - A_perimeter).tolist(),
                endpoint_minus_perimeter_defect_V=(defect - E_perimeter - A_perimeter).tolist(),
                knot_resolved_boundary_plus_area_V=(E_perimeter + flux).tolist(),
            )
            results.append(result)
            print(
                q,
                order,
                "area minus perimeter (V)",
                result["area_minus_perimeter_flux_V"],
                "endpoint defect (V)",
                result["mapped_endpoint_defect_V"],
                flush=True,
            )
    for path, expected in provenance.items():
        with Path(path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Changed diagnostic input: " + path)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                provenance=provenance,
                trajectory_sha256=tr["sha256"],
                magnetic_sha256=mr["sha256"],
                times_s=saved["times"].tolist(),
                original_path=row,
                results=results,
                elapsed_seconds=perf_counter() - started,
                full_model_accepted=False,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
