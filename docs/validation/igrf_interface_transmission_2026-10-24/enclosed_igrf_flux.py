"""Test the transported source in a finite-patch Ampère check.

On a wholly closed patch, evaluate the prescribed IGRF at the actual
points on the observation sphere. Its signed flux per du dv should
equal the stored apex flux F. Integrate every solved current with
both measures, including their signed cancellation. No shell Poisson
solution enters either integral. No current sheet crosses these
patches; crossing patches require a separate line measure.
"""

import argparse
from pathlib import Path

import numpy as np
from apex_height_observation import nested_flux_rows
from apex_height_work import height_profiles
from closed_current_completion import trial_modes
from closed_switch_work import unit_drive_operator
from experiments.igrf.closed_tube_currents import (
    apex_patch_longitudes,
    apex_patch_profiles,
    apex_prolongation,
    longitude_transport,
    meridional_transport,
    spline_meridional_transport,
)
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.legendre import legvander
from periodic_current_work import periodic_labels
from regular_cap_weak_faraday import distributed_closed_fac
from scipy.linalg import cholesky
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import _endpoint_series
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radial_jacobian
from scripts.tools.closed_ribbon_bundle import _density
from scripts.tools.observe_coupled_fields import read_arrays


def patch_nodes(bounds, edges, order):
    """Interior Gauss nodes on each source polynomial's support."""
    lo, hi = bounds
    interior = np.asarray(edges)
    cut = np.unique(np.r_[lo, interior[(lo < interior) & (interior < hi)], hi])
    z, w = roots_legendre(order)
    return ((cut[:-1] + cut[1:])[:, None] / 2 + np.diff(cut)[:, None] * z / 2).ravel(), (
        np.diff(cut)[:, None] * w / 2
    ).ravel()


def measure(folder, output, measurement, orders):
    """Measure the same enclosed currents using both flux measures."""
    pr = {}
    measured, mm = read_arrays(measurement, pr, keys=["volume_current", "sheet_current"])
    s, sm = read_arrays(
        folder / "bisected-apex-matched-m80-switch-20261126.npz",
        pr,
        keys=["old_indices", "rate", "profile", "signed_order", "current_orders"],
    )
    a, am = read_arrays(
        folder / "bisected-apex-matched-meridian-current-20261126.npz",
        pr,
        keys=["defect", "defect_max"],
    )
    gram, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    geo, native, tubes, gh = physical_current_sources(folder, pr)
    parent, pm = read_arrays(
        folder / "bisected-apex-switch-20261125.npz", pr, keys=["old_indices"]
    )
    archive, cm = read_arrays(
        folder / "cap-trace-complete-refined-current-enclosures-20261125.npz",
        pr,
        keys=["volume_current"],
    )
    assert gh == mm["geometry_sha256"] == sm["geometry_sha256"] == gm["geometry_sha256"]
    assert am["solution_sha256"] == sm["sha256"] and mm["sha256"] in am["provenance"].values()
    assert pm["sha256"] == sm["baseline_sha256"] and cm["geometry_sha256"] == gh
    np.testing.assert_array_equal(parent["old_indices"], s["old_indices"])
    assert mm["paths"] == am["paths"]
    field, foot = igrf_snapshot(), geo["closed"]["boundaries"][INNER]
    L = cholesky(gram["physical_drive_gram"], lower=True)
    indices = s["old_indices"]
    coarse = np.array(sm["coarse_edges"])
    fine, added, nearby, _ = height_profiles(coarse)
    knot = apex_prolongation(coarse, fine)
    low, last = pm["order"], max(s["current_orders"])
    labels = periodic_labels(last, fine)
    mode = (labels[:, 1] + 1) // 2
    lower = mode <= low
    np.testing.assert_array_equal(labels[~lower, 0], s["profile"])
    np.testing.assert_array_equal(
        np.where(labels[:, 1] % 2, mode, -mode)[~lower], s["signed_order"]
    )
    modes, _, controls = trial_modes()
    extra = modes[len(controls) :]
    count, cell = pm["longitude_count"], pm["column_cell"]
    p, m = native["degree"], native["m"]
    size = (p + 1) * (2 * m + 1)
    # Pick both legs' worst original closed contour at each radius.
    paths = mm["paths"]
    closed = [i for i in am["finest_paths"] if paths[i]["apex"][1] <= OUTER]
    groups = sorted({(paths[i]["radius"], paths[i]["leg"]) for i in closed})
    selected = []
    for r, leg in groups:
        ids = [i for i in closed if (paths[i]["radius"], paths[i]["leg"]) == (r, leg)]
        selected.append(ids[np.argmax(a["defect_max"][-1, -1, ids])])
    Ucuts = np.r_[
        fine,
        np.linspace(INNER, OUTER, 9),
        [b.apex + sign * b.du for b in tubes[:5] for sign in (-1, 1)],
    ]
    Vcuts = np.r_[
        2 * np.pi * np.arange(count + 1) / count,
        [
            b.longitude + leg * b.span / 2 + side * b.dv
            for b in tubes[:5]
            for leg in (-1, 1)
            for side in (-1, 1)
        ],
    ]
    measured_rows, field_errors = [], []
    for order in orders:
        rows, errors = [], []
        for i in selected:
            path = paths[i]
            leg, r = path["leg"], path["radius"]
            U, wu = patch_nodes(path["apex"], Ucuts, order)
            V, wv = patch_nodes(path["longitude"], Vcuts, order)
            u, v = (x.ravel() for x in np.broadcast_arrays(U[:, None], V))
            angle = np.arctan2(np.sqrt(u - INNER), np.sqrt(OUTER - u))
            frac = np.sqrt((u - r) / (u - INNER))
            x, J = tube_jacobian(geo["closed"], np.column_stack((angle, v, frac)))
            dr = tube_radial_jacobian("closed", angle, frac)
            # Area at fixed physical radius, not fixed trace fraction.
            tangents = J[:, :2, leg] - (dr[:, :2] / dr[:, 2, None])[:, :, None] * J[:, 2:3, leg]
            area = (
                np.cross(tangents[:, 0], tangents[:, 1])
                / ((OUTER - INNER) * np.sin(2 * angle))[:, None]
            )
            direction = (1 - 2 * leg) * np.sign(np.einsum("pc,pc->p", x[:, leg], area))
            F = (
                _endpoint_series(foot["coefficients"][..., 6:], foot["orders"], angle, v)[:, 0]
                / u**2
            )
            direct = np.einsum("pc,pc->p", field(x[:, leg])[0], area)
            relative = direct / (direction * F) - 1
            errors.append(np.max(abs(relative)))
            # Test with 1 and with the *difference* of the two flux
            # measures. Tiny differences need not be recovered by
            # subtracting already integrated, cancelling source terms.
            w = np.outer(wu, wv) * direction.reshape(len(U), len(V))
            W = np.stack((w, w * relative.reshape(w.shape)))

            def product(weights, radial, phase):
                return np.einsum("kij,ip,jm->kpm", weights, radial, phase, optimize=True).reshape(
                    2, -1
                )

            phase = source_profile("sheet", None, V, 0, max(m, last))
            WF = W * F.reshape(w.shape)
            poly = legvander((2 * U - INNER - OUTER) / (OUTER - INNER), p)
            mapped = product(WF, poly, phase[:, : 2 * m + 1]) @ native["regular"][:size]
            log = np.log((OUTER - U) / (OUTER - INNER))[:, None]
            mapped += (
                product(WF, log, phase[:, : len(native["logarithmic"])]) @ native["logarithmic"]
            )
            compact = []
            for b in tubes[:5]:
                offset = (V - b.longitude + np.pi) % (2 * np.pi) - np.pi
                lobes = (
                    _density((offset + b.span / 2) / b.dv) - _density((offset - b.span / 2) / b.dv)
                ) / b.dv
                compact.append(
                    product(W, (_density((U - b.apex) / b.du) / b.du)[:, None], lobes[:, None])
                )
            distrib = W.reshape(2, -1) @ distributed_closed_fac(u, v)
            meridian = W.reshape(2, -1) @ meridional_transport(u, v, 5, 5)[1][:, extra]
            base = longitude_transport(U, 0, 1)[1][:, :1]
            spline = spline_meridional_transport(U, 0, fine, 0)[1]
            periodic = product(W, np.column_stack((base, spline)), phase[:, : 2 * last + 1])[:, 1:]
            inherited, height = nested_flux_rows(periodic[:, lower], knot, added, nearby, low)
            # Open cap modes have identically zero support here.
            original = np.zeros((2, archive["volume_current"].shape[1]))
            closed_rows = np.column_stack((mapped, *compact, distrib))
            original[:, : closed_rows.shape[1]] = closed_rows
            old = np.column_stack((original, meridian, inherited))
            lobes = apex_patch_profiles(U, coarse)[0]
            G = apex_patch_longitudes(V, count)
            patch = product(W, lobes[:, :-1] - lobes[:, 1:], G)
            bridge = product(W, lobes[:, cell : cell + 1], G[:, :-1] - G[:, 1:])
            rows.append(
                np.column_stack((old[:, indices], patch, bridge, height, periodic[:, ~lower]))
            )
        measured_rows.append(rows)
        field_errors.append(errors)
    rows = np.asarray(measured_rows)
    assert not np.any(measured["sheet_current"][selected])
    saved = measured["volume_current"][selected]
    np.testing.assert_allclose(rows[-1, :, 0], saved, rtol=2e-9, atol=2e-12)
    # Preserve the whole physical drive operator, not just its maximum.
    rate = s["rate"][-1]
    difference = rows[:, :, 1] @ rate
    replay = (rows[:, :, 0] - saved[None]) @ rate

    def norm(x):
        return np.linalg.norm(unit_drive_operator(x, L), axis=-1)

    write_packet(
        output,
        dict(
            paths=selected,
            orders=orders,
            source_rows=rows,
            pointwise_flux_error=field_errors,
            geometry_current_change=difference,
            source_replay_error=replay,
            geometry_change_norm=norm(difference),
            source_replay_norm=norm(replay),
            circulation_defect_norm=a["defect_max"][-1, -1, selected],
        ),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            solution_sha256=sm["sha256"],
            provenance=pr,
            patch_geometry=[paths[i] for i in selected],
            components=["conserved apex flux", "IGRF at observation sphere minus conserved flux"],
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output", "measurement"):
        p.add_argument(key, type=Path)
    p.add_argument("--orders", nargs="+", type=int, required=True)
    args = p.parse_args()
    measure(args.folder, args.output, args.measurement, args.orders)
