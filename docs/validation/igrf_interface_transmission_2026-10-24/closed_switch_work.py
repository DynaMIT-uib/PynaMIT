"""Separate closed current transport from redistribution in apex radius.

For f(u,v)=rho(u) G'(v), split the current, not the measured voltage:
w(u) G'(v) carries its entire apex integral; the remainder has zero
integral at each longitude. Test the two remote finite ribbons. Only
their physical source fields are reused, never an earlier history.

Separately, widen the lower footprints at fixed apex locations and
measure the geographic Green/Poisson flux. A point near the separator
is not a replacement for a circuit of the stated physical width.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from cap_toroidal_observer import physical_current_pairings
from closed_current_completion import trial_modes
from common_poloidal_field import field_work, radial_trial
from experiments.igrf.closed_tube_currents import (
    closed_shell_source_moments,
    longitude_shell_load,
    meridional_shell_load,
    meridional_transport,
)
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from grazing_closed_flux import poloidal_weights, toroidal_weights
from grazing_current_observation import grouped_flux, physical_flux_rows
from grazing_current_trials import full_trial
from kompe import SHBasis
from localized_cap_currents import CapFootprints
from longitude_current_shell_work import physical_current_sources
from numpy.polynomial.chebyshev import chebvander
from regular_cap_enrichment import parent_cap_sources, regular_cap_modes
from regular_cap_magnetic_work import bundle_loads, closed_shell_loads
from regular_cap_weak_faraday import closed_shell_nodes
from scipy.linalg import cholesky, solve_triangular
from scripts.tools.closed_ribbon_bundle import (
    ClosedRibbonBundle,
    bundle_radii,
    perimeter_harmonics,
)
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from shell_current import shell_current_source


def longitude_weights(probes, order):
    """Fourier coefficients of the apex-integrated signed FAC."""
    m = np.arange(1, order + 1)
    weights = []
    for b in probes:
        _, (v, ends, _) = b.longitude_rule(40)
        z = (ends @ np.exp(1j * v[:, None] * m)) / np.pi
        weights.append(np.column_stack((z.real, z.imag)).ravel())
    return np.array(weights).T


def measure(folder, output, part):
    """Apply the split test currents to every updated magnetic rate."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    geo, native, training, gh = physical_current_sources(folder, pr)
    rates, m = packet("closed-global-5x5-nested-switch", ["rate", "labels"])
    assert m["geometry_sha256"] == gh
    paths = m["closed_bundles"][-2:]
    probes = [ClosedRibbonBundle(**b) for b in paths]
    idx, labels, controls = trial_modes()
    new = idx[len(controls) :]
    np.testing.assert_array_equal(labels[len(controls) :], rates["labels"])
    cap, cm = full_trial(folder, 64)
    cap = CapFootprints(
        geo, cap.patches[: -len(cm["held_out_paths"])], bands=cap.bands, transfers=cap.transfers
    )
    n = rates["rate"].shape[1]
    if part == "toroidal":
        full, _ = parent_cap_sources(folder, geo, native, pr)
        rule = packet("cap-trace-T-refined", [])[1]["rule"]
        radial, rm = packet("regular-open-cap-p3m5-toroidal-fine", ["radii", "weights"])
        assert gh == rm["geometry_sha256"]
        coeff = longitude_weights(probes, rule[1])
        work = np.zeros((4, n))
        for i, (r, dr) in enumerate(zip(radial["radii"], radial["weights"], strict=True)):
            src = shell_current_source(geo, full, r, rule)
            form = src.form
            form.factor()
            winding = longitude_shell_load(form, r, rule[1], quadrature_order=rule[-1]) @ coeff
            tests = np.concatenate((winding, bundle_loads(form, r, probes)), axis=-1)
            psi = form.solve(tests)
            parent = physical_current_pairings(
                src, psi, closed_shell_loads(form, r, rule[-1], training), cap.shell_load(form, r)
            )
            load = meridional_shell_load(form, r, 5, 5, quadrature_order=rule[-1])[..., new]
            extra = psi.reshape(-1, 4).T @ load.reshape(-1, len(new))
            work += dr * np.column_stack((parent, extra))
            if i % 32 == 0:
                print("Toroidal split", i + 1, "/", len(radial["radii"]), flush=True)
        ref = packet("cap-trace-T-refined", ["flux"])[0]["flux"][-2:, : n - len(new)]
        ex = packet("closed-global-5x5-T", ["closed_flux"])[0]["closed_flux"][-2:, len(controls) :]
        np.testing.assert_allclose(work[2:], np.column_stack((ref, ex)), rtol=2e-8, atol=2e-12)
    else:
        pm = packet("cap-trace-P-fine-q64-L49-72", [])[1]
        assert pm["geometry_sha256"] == gh
        degree, panels, panel, angular, nv = pm["rule"]
        h = SHBasis(degree, degree, legendre_method="scipy")
        ell = np.asarray(h.n)
        N, omega = ell * (ell + 1), 4 * np.pi / (2 * ell + 1)
        edges = [x for b in training[:5] for x in (b.apex - b.du, b.apex + b.du)]
        edges.extend(np.linspace(INNER, OUTER, 9)[1:-1])
        b, r, dr = radial_trial(panels, edges, panel)
        V, D = b(r), b(r, nu=1)
        K0, K1 = D.T @ (dr[:, None] * D), V.T @ ((dr / r**2)[:, None] * V)
        gap = np.sqrt(OUTER - r)
        loads = []
        for rule in ("coarse", "fine"):
            store = folder / f"two-closed-FAC-apex-marginals-{rule}-20261119.parts"
            config = store / "df.json"
            raw = config.read_bytes()
            pr[str(config)] = hashlib.sha256(raw).hexdigest()
            src = json.loads(raw)
            assert src["geometry_sha256"] == gh and src["bundles"] == paths
            assert src["columns"] == ["w100", "w250", "rho100", "rho250"]
            for path in (store / "df.npy", store / "df-traces.npz"):
                with path.open("rb") as stream:
                    pr[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
                assert pr[str(path)] == src["provenance"][str(path)]
            with np.load(store / "df-traces.npz") as trace:
                keep = trace["degrees"] <= degree
                np.testing.assert_array_equal(trace["degrees"][keep], ell)
                np.testing.assert_array_equal(trace["orders"][keep], h.m)
            moments = np.load(store / "df.npy", mmap_mode="r")[:, keep, :]
            T = chebvander(2 * gap / np.sqrt(OUTER - INNER) - 1, len(moments) - 1)
            # The archived physical source is sqrt(R-r) j_DF, not s.
            Q = (V.T * (-r * dr / gap)) @ T
            loads.append((Q @ moments.reshape(len(moments), -1)).reshape(len(K0), len(ell), 4))
        loads = np.concatenate(loads, axis=-1)
        field = np.empty_like(loads)
        for lev in np.unique(ell):
            use = ell == lev
            sol, _ = field_work(K0 + lev * (lev + 1) * K1, loads[:, use].reshape(len(K0), -1))
            field[:, use] = sol.reshape(len(K0), -1, 8)
        basis, modes, _ = regular_cap_modes(folder, geo, pr)
        sources = ((native, 128), (basis.coordinates(modes), angular))
        local = grouped_flux(cap)
        work = np.zeros((8, n))

        def transport(u, v):
            return None, meridional_transport(u, v, 5, 5)[1][:, new]

        for i, (rr, w) in enumerate(zip(r, dr, strict=True)):
            s = (V[i] @ field.reshape(len(K0), -1)).reshape(len(ell), 8)
            P = (-rr * w * omega * N)[:, None] * s
            parent = physical_flux_rows(
                geo,
                h,
                rr,
                np.zeros_like(P),
                P,
                sources,
                training,
                local,
                shell_rule=(angular, nv, panel + 2),
            )
            _, df = closed_shell_source_moments(
                geo,
                h,
                transport,
                gap[i],
                *closed_shell_nodes(rr, panel + 2, nv),
                components=("df",),
            )
            work += np.column_stack((parent, P.T @ df / gap[i]))
            if i % 24 == 0:
                print("Poloidal split", i + 1, "/", len(r), flush=True)
    write_packet(
        output,
        dict(work=work, voltage_V=m["voltage_unit"] * (work @ rates["rate"])),
        dict(
            scope=__doc__,
            component=part,
            geometry_sha256=gh,
            bundles=paths,
            spaces=[item["space"] for item in m["results"]],
            columns=[
                "apex integral, 100 km",
                "apex integral, 250 km",
                "actual, 100 km",
                "actual, 250 km",
            ],
            source_rules=["native"] if part == "toroidal" else ["coarse", "fine"],
            provenance=pr,
        ),
        source=__file__,
    )


def footprint_scale(folder, output, part):
    """Widen two closed footprints at fixed centres and fixed drive."""
    pr = {}
    geo, native, training, gh = physical_current_sources(folder, pr)
    a, m = read_arrays(
        folder / "closed-global-5x5-nested-switch-20261125.npz", pr, keys=["rate", "labels"]
    )
    _, units = read_arrays(
        folder / "cap-band1-tensor5-original-higher-q80-20261125.npz", pr, keys=[]
    )
    assert gh == m["geometry_sha256"] == units["geometry_sha256"]
    radius_km = units["units"]["reference_radius_m"] / 1e3
    paths = [ClosedRibbonBundle(**m["closed_bundles"][j]) for j in (0, -1)]
    probes = [
        ClosedRibbonBundle.at_footprint(
            geo, b.apex, b.longitude, b.span, fwhm_km=width, earth_radius_km=radius_km
        )
        for width in (250, 500)
        for b in paths
    ]
    for old, control in zip(paths, probes[:2], strict=True):
        np.testing.assert_allclose([control.du, control.dv], [old.du, old.dv], rtol=1e-12)
    h = SHBasis(144, 144, legendre_method="scipy")
    ell = np.asarray(h.n)
    ctrl = (72, 144)
    if part == "poloidal":
        radii, functionals = [], []
        for b in probes:
            r, dr = bundle_radii([b], 36)
            # The inner arcs have Br-rate zero at this switch. Keep
            # their signed perimeter row in the same Green functional.
            rr = np.r_[INNER, r]
            mom = np.zeros((len(rr), len(ell)))
            for tab, dl, _ in b.boundary_arcs(geo, 40):
                mom[0] += perimeter_harmonics(tab["points"], dl, None, h)[0][2]
            for j, (rad, w) in enumerate(zip(r, dr, strict=True), 1):
                for x, dl, _ in b.shell_crossings(geo, rad, 40):
                    mom[j] += w * perimeter_harmonics(x, dl, None, h)[0][2]
            radii.append(rr)
            functionals.append((-rr[:, None] / (ell * (ell + 1))) * mom)
        rr, weights = poloidal_weights(ell, radii, functionals, 80)
        rules = zip(rr, weights, strict=True)
    else:
        existing = [ClosedRibbonBundle(**p) for p in m["closed_bundles"]]
        edges = [
            u for b in (*training[:5], *existing, *probes) for u in (b.apex - b.du, b.apex + b.du)
        ]
        rr, dr = gap_shell_quadrature(80, apex_edges=edges, min_panel_order=8)
        rules = (
            (r, toroidal_weights(geo, h, r, w, probes, 40))
            for r, w in zip(rr, dr, strict=True)
            if r < max(b.apex + b.du for b in probes)
        )
    basis, modes, _ = regular_cap_modes(folder, geo, pr)
    sources = ((native, 128), (basis.coordinates(modes), 72))
    cap, cm = full_trial(folder, 80)
    local = grouped_flux(
        CapFootprints(geo, cap.patches[: -len(cm["held_out_paths"])], transfers=cap.transfers)
    )
    idx, labels, controls = trial_modes()
    np.testing.assert_array_equal(labels[len(controls) :], a["labels"])
    new = idx[len(controls) :]

    def transport(u, v):
        return None, meridional_transport(u, v, 5, 5)[1][:, new]

    flux = np.zeros((len(ctrl) * len(probes), a["rate"].shape[1]))
    for i, (r, W) in enumerate(rules):
        W = np.column_stack([W * (ell <= deg)[:, None] for deg in ctrl])
        zero = np.zeros_like(W)
        T, P = (W, zero) if part == "toroidal" else (zero, W)
        old = physical_flux_rows(
            geo, h, r, T, P, sources, training, local, shell_rule=(72, 352, 12)
        )
        gap = np.sqrt(OUTER - r)
        jr, df = closed_shell_source_moments(
            geo,
            h,
            transport,
            gap,
            *closed_shell_nodes(r, 12, 352),
            components=("radial",) if part == "toroidal" else ("df",),
        )
        extra = T.T @ jr if part == "toroidal" else P.T @ df / gap
        flux += np.column_stack((old, extra))
        if i % 24 == 0:
            print("Width comparison", part, i + 1, "/", len(rr), flush=True)
    v = (m["voltage_unit"] * (flux @ a["rate"])).reshape(
        len(a["rate"]), len(ctrl), len(probes), -1
    )
    calibrations = []
    for i, deg in enumerate(ctrl):
        ref, rm = read_arrays(
            folder / f"closed-global-5x5-independent-closed-L{deg}-20261125.npz", pr, keys=[part]
        )
        assert rm["geometry_sha256"] == gh and rm["bundles"] == m["closed_bundles"]
        calibrations.append(v[:, i, :2] - ref[part][:, [0, -1]])
    write_packet(
        output,
        dict(
            flux=flux.reshape(len(ctrl), len(probes), -1),
            voltage_V=v,
            control_change_V=np.stack(calibrations, axis=1),
        ),
        dict(
            scope=footprint_scale.__doc__,
            component=part,
            geometry_sha256=gh,
            degrees=ctrl,
            spaces=[row["space"] for row in m["results"]],
            widths_km=[250, 250, 500, 500],
            bundles=[asdict(b) for b in probes],
            provenance=pr,
        ),
        source=__file__,
    )


def unit_drive_operator(maps, factor):
    """Express voltage maps on upper drives of unit surface RMS."""
    unit = solve_triangular(factor, maps.reshape(-1, len(factor)).T, lower=True)
    return unit.T.reshape(maps.shape)


def compare(folder, output):
    """Compare signed work on fixed drives and on all unit drives."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    t, tm = packet("closed-switch-transport-vs-redistribution-toroidal", ["voltage_V"])
    p, pm = packet("closed-switch-transport-vs-redistribution-poloidal", ["voltage_V"])
    a, am = packet("closed-global-5x5-nested-switch", ["closed_flux_rate_V"])
    fixed, fm = packet("closed-global-5x5-fixed-drives", ["drive"])
    basis, bm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(m["geometry_sha256"] == pm["geometry_sha256"] for m in (tm, am, fm, bm))
    assert tm["spaces"] == pm["spaces"] == fm["spaces"]
    assert tm["bundles"] == pm["bundles"] == am["closed_bundles"][-2:]
    n = len(fm["spaces"])
    work = p["voltage_V"].reshape(n, 2, 4, -1) + t["voltage_V"][:, None, :, :]
    marginal, actual = np.split(work, 2, axis=2)
    redistribution = actual - marginal
    calibration = actual - a["closed_flux_rate_V"][:, None, -2:, :]
    # Compare the physical test-current work to the independently
    # measured perimeter; their difference is not silently assigned to
    # either part of the current. Each term is a signed map into volts.
    parts = np.stack((marginal, redistribution, actual, calibration), axis=2)
    signed = parts @ fixed["drive"]
    L = cholesky(basis["physical_drive_gram"], lower=True)
    unit = unit_drive_operator(parts, L)
    write_packet(
        output,
        dict(signed_operators_V=parts, fixed_drive_V=signed),
        dict(
            scope=compare.__doc__,
            geometry_sha256=pm["geometry_sha256"],
            spaces=fm["spaces"],
            drives=fm["drives"],
            bundles=pm["bundles"],
            axes=["trial", "coarse/fine physical poloidal source", "work term", "loop", "drive"],
            terms=[
                "apex integral",
                "apex redistribution",
                "actual FAC",
                "actual FAC minus native perimeter",
            ],
            per_loop_max_V=np.linalg.norm(unit, axis=-1).tolist(),
            paired_max_rms_V=(np.linalg.svd(unit, compute_uv=False)[..., 0] / np.sqrt(2)).tolist(),
            source_refinement_per_loop_max_V=np.linalg.norm(
                unit[:, 1] - unit[:, 0], axis=-1
            ).tolist(),
            fixed_drive_source_rule="fine",
            fixed_drive_V=signed[:, 1].tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


def compare_widths(folder, output):
    """Compare 250 and 500 km at the same two apex locations."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + "-20261125.npz"), pr, keys=keys)

    p, pm = packet("closed-switch-footprints-250-500-poloidal", ["voltage_V", "control_change_V"])
    t, tm = packet("closed-switch-footprints-250-500-toroidal", ["voltage_V", "control_change_V"])
    d, dm = packet("closed-global-5x5-fixed-drives", ["drive"])
    g, gm = read_arrays(
        folder / "smooth-upper-gradient-current-coverage-k64-m80-20261119.npz",
        pr,
        keys=["physical_drive_gram"],
    )
    assert all(pm[k] == tm[k] for k in ("bundles", "spaces", "widths_km", "degrees"))
    assert (
        pm["geometry_sha256"]
        == tm["geometry_sha256"]
        == dm["geometry_sha256"]
        == gm["geometry_sha256"]
    )
    volts = p["voltage_V"] + t["voltage_V"]
    L = cholesky(g["physical_drive_gram"], lower=True)
    unit = unit_drive_operator(volts, L)
    changes = np.stack([x["control_change_V"] for x in (p, t)])
    write_packet(
        output,
        dict(total_V=volts, fixed_drive_V=volts @ d["drive"]),
        dict(
            scope=compare_widths.__doc__,
            geometry_sha256=pm["geometry_sha256"],
            spaces=pm["spaces"],
            widths_km=pm["widths_km"],
            degrees=pm["degrees"],
            bundles=pm["bundles"],
            drives=dm["drives"],
            independently_held_out=[False, True, True, True],
            per_loop_max_V=np.linalg.norm(unit, axis=-1).tolist(),
            observer_change_per_loop_max_V=np.linalg.norm(
                unit[:, 1] - unit[:, 0], axis=-1
            ).tolist(),
            pair_500km_max_rms_V=(
                np.linalg.svd(unit[:, :, 2:], compute_uv=False)[..., 0] / np.sqrt(2)
            ).tolist(),
            control_max_V=np.linalg.norm(unit_drive_operator(changes, L), axis=-1)
            .max(axis=(1, 2, 3))
            .tolist(),
            fixed_drive_V=(volts @ d["drive"]).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "component",
        choices=("poloidal", "toroidal", "compare", "width-poloidal", "width-toroidal", "widths"),
    )
    args = parser.parse_args()
    if args.component == "compare":
        compare(args.folder, args.output)
    elif args.component == "widths":
        compare_widths(args.folder, args.output)
    elif args.component.startswith("width-"):
        footprint_scale(args.folder, args.output, args.component.removeprefix("width-"))
    else:
        measure(args.folder, args.output, args.component)
