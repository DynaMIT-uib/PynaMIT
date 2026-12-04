"""Ampere's law on finite IGRF flux-tube patches inside the gap.

Integrate the actual native toroidal field around a closed path on
an interior sphere. Transport the independently integrated physical
FAC and sheet flux from the same patch on the ionosphere. The tube
sidewalls carry no through-current. Thus the two numbers should be
equal at finite aperture, with no extrapolation across the sheet.
All poloidal tangential fields are surface gradients; their closed
circulation is zero. This test is independent of electric work.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scipy.special import roots_legendre
from scripts.tools.observe_native_toroidal_electric import shell_covectors

# isort: split
from closed_hodge_check import dual_vectors
from current_basis import CurrentBasis
from experiments.igrf.surface_scalar import splines
from magnetic_fields import read_arrays
from scripts.tools.check_igrf_tube_field import (
    INNER,
    OUTER,
    load_tube_geometry,
    tube_jacobian,
    tube_radial_jacobian,
    tube_radius,
)


def shell_contour(geometry, r, leg, ub, vb, knots, order):
    """Positive (u,v) perimeter; split at the sheet and scalar knots.

    Return actual points, directed dl, the two field-line labels,
    and weights contracting d(psi) with dl via b_T=-n cross grad psi.
    No line of integration passes through the gap along a radius.
    """
    zl, wl = roots_legendre(order)
    zv, wv = roots_legendre(4 * order)
    xall, dlall, labels, weights = [], [], [], []

    def edge(reg, a, v, da, dv):
        cap = reg == "cap"
        u = OUTER / np.cos(a) ** 2 if cap else INNER + (OUTER - INNER) * np.sin(a) ** 2
        if cap:
            lin = -tube_radius(reg, a, 0)[1]
            frac = (
                2 * (OUTER - r) / (lin + np.sqrt(lin**2 + 4 * (OUTER - INNER - lin) * (OUTER - r)))
            )
        else:
            frac = np.sqrt((u - r) / (u - INNER))
        x, J = tube_jacobian(geometry[reg], np.column_stack((a, v, frac)))
        dr = tube_radial_jacobian(reg, a, frac)
        # Both coordinate tangents are at fixed radius, NOT fixed frac.
        tangents = J[:, :2, leg] - (dr[:, :2] / dr[:, 2:])[:, :, None] * J[:, 2:3, leg]
        dual, _ = dual_vectors(tangents)
        dl = da[:, None] * tangents[:, 0] + dv[:, None] * tangents[:, 1]
        x = x[:, leg]
        xall.append(x)
        dlall.append(dl)
        weights.append(np.einsum("pc,pac->pa", np.cross(x / r, dl), dual))
        labels.extend((reg, leg, ui, vi) for ui, vi in zip(u, v, strict=True))

    lo, hi = ub
    left, right = vb
    if not (r < lo < hi and lo != OUTER and hi != OUTER and left < right):
        raise ValueError("Patch edges must cross this shell away from a turning point.")
    for reg, a0, a1 in (("closed", lo, min(OUTER, hi)), ("cap", max(OUTER, lo), hi)):
        if a1 <= a0:
            continue
        cap = reg == "cap"
        us = np.array([a0, a1])
        aa = np.arcsin(np.sqrt(1 - OUTER / us if cap else (us - INNER) / (OUTER - INNER)))
        if cap:
            ak = np.pi * knots / 2
        else:
            uk = OUTER * r / (OUTER - (OUTER - r) * knots**2)
            ak = np.arcsin(np.sqrt((uk[1:-1] - INNER) / (OUTER - INNER)))
        cuts = np.r_[aa[0], ak[(ak > aa[0]) & (ak < aa[1])], aa[1]]
        a = ((cuts[:-1, None] + cuts[1:, None] + np.diff(cuts)[:, None] * zl) / 2).ravel()
        measure = (np.diff(cuts)[:, None] * wl / 2).ravel()
        for longitude, sign in ((left, 1), (right, -1)):
            edge(reg, a, np.full_like(a, longitude), sign * measure, np.zeros_like(a))
        # The common interface edge is interior to a crossing patch.
        v = (left + right + (right - left) * zv) / 2
        for u, aedge, sign in ((a0, aa[0], -1), (a1, aa[1], 1)):
            if u != OUTER:
                edge(
                    reg,
                    np.full_like(v, aedge),
                    v,
                    np.zeros_like(v),
                    sign * (right - left) * wv / 2,
                )
    return np.concatenate(xall), np.concatenate(dlall), labels, np.concatenate(weights)


def main():
    """Check transported currents, including their independent rates."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--boundary", type=Path, required=True)
    p.add_argument("--radii", type=float, nargs="+", required=True)
    p.add_argument(
        "--rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("INTERVALS", "M", "LONGITUDES", "ORDER"),
    )
    p.add_argument("--path-orders", type=int, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.output.suffix != ".json" or min(a.path_orders) < 2:
        p.error("Use a fresh JSON output and path orders >=2.")
    prov = {}
    br = json.loads(a.boundary.read_text())
    trp = Path(br["options"]["trajectory"])
    state, tr = read_arrays(trp, prov)
    gp = Path(tr["geometry"])
    for path in (
        gp,
        a.boundary,
        Path(__file__),
        *(
            Path(f.__code__.co_filename)
            for f in (
                shell_covectors,
                dual_vectors,
                tube_jacobian,
                tube_radial_jacobian,
                CurrentBasis.coordinates,
            )
        ),
    ):
        with path.open("rb") as stream:
            prov[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not (
        tr["sha256"] == br["trajectory_sha256"] and prov[str(gp)] == tr["provenance"][str(gp)]
    ):
        raise ValueError("The patch currents must belong to the same geometry and trajectory.")
    times = state["times"]
    np.testing.assert_array_equal(times, br["times_s"])
    geo = load_tube_geometry(gp)
    cb = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    amp = np.column_stack((state["amplitudes"], state["amplitude_rates"]))
    cb.update(regular=cb["regular"] @ amp, logarithmic=cb["logarithmic"] @ amp)
    rule = dict(
        zip(("intervals", "m", "longitudes", "order"), a.rule, strict=True), degree=7, rtol=1e-11
    )
    eo, fo = max(br["options"]["orders"]), max(br["options"]["flux_orders"])
    patches = [
        dict(
            leg=row["leg"],
            apex_bounds=row["apex_bounds"],
            longitude=row["longitude"],
            transported_volume_sheet=np.vstack(
                (row["volume_sheet_flux_A"], row["volume_sheet_rate_A_per_s"])
            ),
        )
        for row in br["patches"]
        if not row["upper"] and row["order"] == eo and row["flux_order"] == fo
    ]
    out = interior_loop_currents(
        geo,
        cb,
        patches,
        br["options"]["longitude_width"],
        a.radii,
        rule,
        a.path_orders,
        tr["units"],
    )
    a.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                trajectory_sha256=tr["sha256"],
                times_s=times.tolist(),
                columns="States in A, then independent ODE rates in A/s. Volumes and line sheets are separate source columns.",
                rule=rule,
                path_orders=a.path_orders,
                rows=out,
                provenance=prov,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


def interior_loop_currents(geo, cb, patches, longitude_width, radii, rule, path_orders, units):
    """Compare Ampère circulation with transported gap currents.

    Source and patch columns describe the same fields. Different states
    or rates can share one shell solve.
    """
    knots = np.unique(splines(rule["intervals"], rule["degree"]).t)
    radius_m = units["reference_radius_m"]
    current_unit = radius_m * units["magnetic_scale_T"] / MU0
    out = []
    for r in radii:
        data, lengths, labels, sums = [], [], [], []
        for row in patches:
            ub = row["apex_bounds"]
            if ub[0] <= r:
                continue  # a closed bounding line does not reach this sphere
            v = row["longitude"]
            vb = v + np.array([-0.5, 0.5]) * longitude_width
            for q in path_orders:
                _, dl, legs, weight = shell_contour(geo, r, row["leg"], ub, vb, knots, q)
                labels.extend(legs)
                sums.append(weight)
                lengths.append(len(dl))
                data.append(
                    dict(
                        radius=r,
                        leg=row["leg"],
                        apex_bounds=ub,
                        longitude_bounds=vb.tolist(),
                        path_order=q,
                        path_length_m=float(radius_m * np.linalg.norm(dl, axis=1).sum()),
                        transported_volume_sheet=np.asarray(
                            row["transported_volume_sheet"]
                        ).tolist(),
                    )
                )
        if not labels:
            raise ValueError("No complete physical patch reaches the requested sphere.")
        # Solve once on this actual sphere. Only the observations differ
        # across patches and edge orders. Share identical label samples.
        unique = dict.fromkeys(labels)
        indices = dict(zip(unique, range(len(unique)), strict=True))
        covectors = shell_covectors(geo, cb, r, list(unique), rule)
        covectors = covectors[[indices[label] for label in labels]]
        line = np.einsum("pa,paf->pf", np.concatenate(sums), covectors)
        values = current_unit * np.add.reduceat(line, np.cumsum([0] + lengths[:-1]), axis=0)
        for row, value in zip(data, values, strict=True):
            row["line_current"] = value.tolist()
            row["ampere_defect"] = (
                value - np.sum(row["transported_volume_sheet"], axis=1)
            ).tolist()
        out.extend(data)
        print("Observed closed magnetic paths on shell", r, flush=True)
    return out


if __name__ == "__main__":
    main()
