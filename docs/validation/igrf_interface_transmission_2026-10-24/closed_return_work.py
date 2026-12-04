"""Separate sheet-only work from the Faraday work of a closed FAC.

Write a test loop's longitude transport as rho(u) G(v). With w the
model's unit-integral periodic profile, put D'=rho-w, D(a)=D(R)=0.
Apex transport D G' and longitude transport w G have the same FAC as
the loop. The sheet-only difference (-D G', D' G) has stream D G.
Its magnetic work needs only the normal field on the lower footprints:
- sum_leg sign_leg integral D G dot(Br) n.(x_a cross x_v) da dv.
This compares actual fields from the same evolution, not an ODE row.
"""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from closed_current_coverage import panels
from experiments.igrf.closed_tube_currents import (
    closed_return_current,
    local_longitude_transport,
    longitude_transport,
    meridional_return_current,
)
from extend_longitude_potentials import write_packet
from global_current_refinement import transport
from kompe import SHBasis
from longitude_trajectory_fields import (
    free_boundary_scalars,
    observed_history,
    step_response_columns,
)
from scipy.special import betainc
from scripts.tools.check_igrf_source_solve import boundary_electric
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import tube_jacobian
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import (
    CHARTS,
    INNER,
    OUTER,
    hodge_fields,
    igrf_snapshot,
    load_tube_geometry,
    meridian,
    read_arrays,
    splines,
)


def observe(
    folder, history, normal_check, scalar_check, output, *, angle_order, arc_order, winding=False
):
    """Measure the physical sheet-stream work and its complement."""
    pr = {}
    s, sm = observed_history(folder, history, pr)
    gh = sm["geometry_sha256"]

    def read(path, keys=None):
        a, m = read_arrays(path, pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    norm, nm = read(
        normal_check, ["q9_required_normal", "q9_missing_normal", "q5_missing_normal", "orders"]
    )
    native, bm = read(scalar_check, ["native_minus_represented_scalar", "scalar_unresolved_L2"])
    assert sm["sha256"] == nm["trajectory_sha256"] == bm["rows"][0]["trajectory"] and bm[
        "column_indices"
    ] == list(range(8))
    old, om = read(
        folder / "coupled-83-native-lower-current-and-magnetic-traces-20261118.npz", ["hodge"]
    )
    weights, _ = read(
        folder / "physical-normal-partner-potentials-25-128-20261119.npz",
        ["orders", "free_potentials"],
    )
    cfg = folder / "coupled-regular-cap-n083-L096-20261118.json"
    compact = folder / "closed-circuit-physical-trial-sources-L128-k144-q24-20261119.json"
    geo_file = Path(json.loads(cfg.read_bytes())["geometry"])
    for p in (cfg, compact, geo_file):
        with p.open("rb") as f:
            pr[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    assert pr[str(geo_file)] == gh
    geo = load_tube_geometry(geo_file)
    field = igrf_snapshot()
    bank = [ClosedRibbonBundle(**b) for b in json.loads(compact.read_bytes())["bundles"][:5]]
    X, _, _, duration = step_response_columns(s, sm)
    J = X[s["old_current_ids"]]
    hodge = old["hodge"] @ J[:83]
    hodge = hodge.reshape(*hodge.shape[:2], -1)
    k, m, _, _, degree = om["source_rule"]
    q = np.unique(splines(k, degree).t)
    knots = np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q * q)))
    knots[[0, -1]] = 0, np.pi / 2
    retained = SHBasis(192, 192, legendre_method="scipy")
    high = SHBasis(bm["degree"], bm["degree"], legendre_method="scipy")
    ls = np.asarray(high.n)
    modeled = ls <= 192
    np.testing.assert_array_equal(np.asarray(high.m)[modeled], norm["orders"])
    phi = free_boundary_scalars(s, sm, np.asarray(retained.n), np.asarray(retained.m), X, weights)[
        0
    ]
    unit = 1e3 * sm["units"]["magnetic_scale_T"] * sm["units"]["reference_radius_m"] ** 2
    br = norm["q9_required_normal"][0] - norm["q9_missing_normal"][0]
    periodic = partial(longitude_transport, order=8)
    local = partial(local_longitude_transport, radial_cells=8, longitude_cells=32)

    def sheet_current(tab):
        _, cf, df = hodge_fields(
            hodge, tab, k, m, charts=CHARTS, coordinate=meridian, radius=INNER, degree=degree
        )
        K = cf + df
        K += np.stack([bb.lower_current(tab) for bb in bank], axis=-1) @ J[83:88]
        K += meridional_return_current(tab, 2, 2) @ J[88:103]
        K += closed_return_current(tab, periodic, direction="longitude") @ J[103:119]
        K += closed_return_current(tab, local, direction="longitude") @ J[119:]
        return (
            K
            + closed_return_current(tab, transport, direction="apex") @ X[s["global_current_ids"]]
        )

    if winding:
        # G has longitude mean span/(2 pi), independent of the finite
        # footprint widths. Its FAC is exactly zero. Choose the sheet
        # stream F_w(u)-1: zero on the separator, constant on the shared
        # grazing line where the two oriented boundary terms cancel.
        span = bm["bundles"][3]["span"]
        assert span == bm["bundles"][4]["span"]
        gbar = span / (2 * np.pi)
        edges = np.unique(
            np.r_[
                np.linspace(0, 2 * np.pi, 65),
                [
                    (b.longitude + h * b.span / 2 + j * b.dv) % (2 * np.pi)
                    for b in bank
                    for h in (-1, 1)
                    for j in (-1, 1)
                ],
            ]
        )
        v, wv = panels(edges, arc_order)
        bounds = np.unique(
            np.r_[
                np.linspace(INNER, OUTER, 9),
                [u for b in bank for u in (b.apex - b.du, b.apex + b.du)],
            ]
        )
        ak = np.union1d(knots, np.arcsin(np.sqrt((bounds - INNER) / (OUTER - INNER))))
        aa, wa = panels(ak, angle_order)
        seam = np.column_stack((np.zeros(len(v)), v, np.ones(len(v))))
        sx, sj = tube_jacobian(geo["closed"], seam)
        seam_position = np.max(np.linalg.norm(sx[:, 0] - sx[:, 1], axis=1))
        seam_tangent = np.max(np.linalg.norm(sj[:, 1, 0] - sj[:, 1, 1], axis=1))
        E = np.zeros(len(duration))
        pts, dual, area_stream = [], [], []
        power = 0.0
        for angle, weight in zip(aa, wa, strict=True):
            labels = np.column_stack((np.full(len(v), angle), v, np.ones(len(v))))
            points, jac = tube_jacobian(geo["closed"], labels)
            t = np.sin(angle) ** 2
            density = 30 * (t * (1 - t)) ** 2 * np.sin(2 * angle)
            psi = gbar * (betainc(3, 3, t) - 1)
            for leg, sign in ((0, -1), (1, 1)):
                pt, dv = points[:, leg], weight * wv
                n = pt / np.linalg.norm(pt, axis=1)[:, None]
                cross = np.cross(jac[:, 0, leg], jac[:, 1, leg])
                dl = (sign * gbar * density * dv)[:, None] * jac[:, 1, leg]
                tab = dict(
                    points=pt,
                    region=np.zeros(len(v), int),
                    leg=np.full(len(v), leg),
                    labels=labels,
                    surface_jacobian=jac[:, :2, leg],
                )
                plane = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
                _, R, _ = boundary_electric(field, pt, plane, sheet_current=plane)
                line = np.einsum("pi,pij->pj", dl, R)
                E += np.einsum("pc,pct->t", line, sheet_current(tab))
                pts.append(pt)
                dual.append(line)
                area_stream.append(sign * psi * dv * np.einsum("pc,pc->p", n, cross))
                power += np.sum(
                    np.einsum("pc,pc->p", dl, dl) / (dv * np.linalg.norm(cross, axis=1))
                )
        points = np.concatenate(pts)
        E += (
            source_pairings(
                points, retained, np.concatenate(dual)[..., None], vector=True, method="ducc"
            )[1, :, 0]
            @ phi
            / INNER
        )
        E *= unit * duration
        check = SHBasis(256, 256, legendre_method="scipy")
        ell = np.asarray(check.n)
        N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
        within = ls <= 256
        use = ell <= 192
        np.testing.assert_array_equal(ell, ls[within])
        np.testing.assert_array_equal(np.asarray(check.m), np.asarray(high.m)[within])
        kern = source_pairings(points, check, np.concatenate(area_stream)[:, None], method="ducc")[
            :, 0
        ]
        magnetic = -unit * (kern[use] @ br) * duration
        chi = native["native_minus_represented_scalar"]
        correction = (kern * N / (INNER * (2 * ell + 1))) @ chi[within]
        # Removing only gradient modes <= 64 gives a conservative
        # bound for the >256 tail without near-exact norm subtraction.
        low = ell <= 64
        tail_g = power - np.dot(kern[low] ** 2, N[low] / (INNER**4 * omega[low]))
        if tail_g < 0:
            raise ArithmeticError("Negative open-band winding gradient power.")
        tail_chi = (
            native["scalar_unresolved_L2"] ** 2
            + (4 * np.pi / (2 * ls[~within] + 1)) @ chi[~within] ** 2
        )
        bound = INNER / 2 * np.sqrt(tail_g * tail_chi)
        required = unit * (kern[use] @ norm["q9_required_normal"][0]) * duration
        result = E + magnetic + correction
        write_packet(
            output,
            dict(
                electric=E,
                magnetic=magnetic,
                native_correction=correction,
                winding=result,
                tail_bound=bound,
                electric_minus_projected=E - required,
            ),
            dict(
                scope="Longitude mean of the wG return; zero volume FAC.",
                geometry_sha256=gh,
                trajectory_sha256=sm["sha256"],
                span=span,
                quadrature=[angle_order, arc_order],
                degree=256,
                seam_position=float(seam_position),
                seam_tangent=float(seam_tangent),
                half_second_mV=float(result[2]),
                lower_scalar_tail_bound_mV=float(bound[2]),
                provenance=pr,
            ),
            source=__file__,
        )
        print(
            "Winding work and lower-scalar tail bound at 0.5 s (mV):",
            result[2],
            bound[2],
            flush=True,
        )
        return

    rows, data = [], {}
    for i in (3, 4):
        b = ClosedRibbonBundle(**bm["bundles"][i])
        bnds = np.r_[
            [h for bb in [b, *bank] for h in (bb.apex - bb.du, bb.apex + bb.du)],
            np.linspace(INNER, OUTER, 9),
        ]
        aa, wa = panels(
            np.union1d(knots, np.arcsin(np.sqrt((bnds - INNER) / (OUTER - INNER)))), angle_order
        )
        (v, gw, wv), (_, dg, _) = b.longitude_rule(arc_order)
        E = np.zeros((3, X.shape[1]))
        pts, normals, dual, arcs = [], [], [], []
        gradient_power = 0.0
        arc_power = np.zeros(2)
        for inds in np.array_split(np.arange(len(aa)), (len(aa) + 5) // 6):
            a, lon = (s.ravel() for s in np.broadcast_arrays(aa[inds, None], v[None, :]))
            u = INNER + (OUTER - INNER) * np.sin(a) ** 2
            t = (u - INNER) / (OUTER - INNER)
            d = (u - b.apex) / b.du
            rho = 35 / 32 * np.maximum(1 - d * d, 0) ** 3 / b.du
            w = 30 * (t * (1 - t)) ** 2 / (OUTER - INNER)
            D = betainc(4, 4, np.clip((d + 1) / 2, 0, 1)) - betainc(3, 3, t)
            du = (OUTER - INNER) * np.sin(2 * a)
            labels = np.column_stack((a, lon, np.ones(len(a))))
            x, jac = tube_jacobian(geo["closed"], labels)
            dv, arc, end = (np.outer(wa[inds], val).ravel() for val in (wv, gw, dg))
            for leg, sign in ((0, -1), (1, 1)):
                pt = x[:, leg]
                xa, xv = jac[:, 0, leg], jac[:, 1, leg]
                cross = np.cross(xa, xv)
                n = pt / np.linalg.norm(pt, axis=1)[:, None]
                area = np.linalg.norm(cross, axis=1)
                tab = dict(
                    points=pt,
                    region=np.zeros(len(a), int),
                    leg=np.full(len(a), leg),
                    labels=labels,
                    surface_jacobian=jac[:, :2, leg],
                )
                K = sheet_current(tab)
                test = sign * np.stack(
                    (
                        (rho * du * arc)[:, None] * xv,
                        (w * du * arc)[:, None] * xv,
                        (D * end)[:, None] * xa,
                    ),
                    axis=-1,
                )
                plane = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
                _, R, _ = boundary_electric(field, pt, plane, sheet_current=plane)
                work = R.swapaxes(1, 2) @ test
                E += np.einsum("pcg,pct->gt", work, K)
                pts.append(pt)
                dual.append(work)
                tangent = plane @ test[:, :, :2]
                arcs.append(tangent)
                arc_power += INNER**2 * np.einsum(
                    "pcj,pcj,p->j", tangent, tangent, 1 / (area * dv)
                )
                normals.append(sign * D * arc * np.einsum("pi,pi->p", n, cross))
                stream = test[:, :, 0] - test[:, :, 1] - test[:, :, 2]
                gradient_power += np.sum(np.einsum("pc,pc->p", stream, stream) / (area * dv))
        points = np.concatenate(pts)
        E += (
            source_pairings(points, retained, np.concatenate(dual), vector=True, method="ducc")[
                1
            ].T
            @ phi
            / INNER
        )
        E *= unit * duration
        kern = source_pairings(points, high, np.concatenate(normals)[:, None], method="ducc")[:, 0]
        kernel = kern[modeled]
        magnetic = -unit * (kernel @ br) * duration
        electric = E[0] - E[1] - E[2]
        from_harmonics = unit * (kernel @ norm["q9_missing_normal"][0]) * duration
        # For native chi minus its modeled degree-192 scalar, the lower
        # sheet's own field has Br_lm = -l(l+1)chi_lm/[a(2l+1)].
        # Upper images and the other fields retain the model's own band.
        N = ls * (ls + 1)
        chi = native["native_minus_represented_scalar"]
        native_correction = (kern * N / (INNER * (2 * ls + 1))) @ chi
        omega = 4 * np.pi / (2 * ls + 1)
        # The native bare lower-sheet single layer acts on tangential
        # line weight, not on the volume FAC. Column 0 is the original
        # circuit; column 1 has the same apex-integrated FAC.
        arc = source_pairings(points, high, np.concatenate(arcs), vector=True, method="ducc")
        bare = (arc[1].T / (2 * ls + 1)) @ chi
        unresolved = arc_power - np.einsum("chj,h,chj->j", arc, 1 / (N * omega), arc)
        if np.any(unresolved < 0):
            raise ArithmeticError("Negative unresolved arc power; refine the arc quadrature.")
        bare_bound = 0.5 * np.sqrt(unresolved[:, None]) * native["scalar_unresolved_L2"]
        tail = gradient_power - np.dot(kern**2, N / (INNER**4 * omega))
        if tail < 0:
            raise ArithmeticError(
                "Unresolved stream gradient power is negative; refine its integral."
            )
        bound = INNER / 2 * np.sqrt(tail) * native["scalar_unresolved_L2"]
        R = electric + magnetic + native_correction
        original = s["all_paired_finite"][i]
        applied = unit * (s["voltage"][i] @ X) * duration
        for key, val in dict(
            electric_components=E,
            magnetic=magnetic,
            native_lower_correction=native_correction,
            stream=electric + magnetic,
            stream_native=R,
            stream_harmonic=from_harmonics,
            native_tail_bound=bound,
            lower_arc_native_correction=bare,
            lower_arc_tail_bound=bare_bound,
            fac_return_remainder=original - R,
            original=original,
            original_electric_difference=E[0] - applied,
        ).items():
            data[f"circuit{i}_{key}"] = val
        rows.append(
            dict(
                circuit=i,
                half_second_mV=float(original[2]),
                sheet_stream_mV=float(R[2]),
                fac_returns_mV=float(original[2] - R[2]),
                sheet_electric_mV=float(electric[2]),
                sheet_normal_flux_rate_mV=float(magnetic[2] + native_correction[2]),
                native_tail_bound_mV=float(bound[2]),
                arc_electric_replay_difference_mV=float((E[0] - applied)[2]),
                unresolved_stream_gradient_power=float(tail),
                gradient_power=float(gradient_power),
            )
        )
        print(rows[-1], flush=True)
    write_packet(
        output,
        data,
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            trajectory_sha256=sm["sha256"],
            quadrature=[angle_order, arc_order],
            columns="Steady; 0+, 0.5, 5, 20 s in mV; three intervals in mWb.",
            rows=rows,
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "history", "normal_check", "scalar_check", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--quadrature", nargs=2, type=int, required=True, metavar=("APEX", "LONGITUDE"))
    p.add_argument(
        "--winding", action="store_true", help="Measure the mean, zero-FAC longitude return."
    )
    a = p.parse_args()
    observe(
        a.folder,
        a.history,
        a.normal_check,
        a.scalar_check,
        a.output,
        angle_order=a.quadrature[0],
        arc_order=a.quadrature[1],
        winding=a.winding,
    )
