"""Measure toroidal flux on the same sharp and finite IGRF circuits.

A shell scalar is reconstructed from all radial currents, including
the separating sheets. Its oriented difference on each ribbon's legs
integrates to the toroidal flux. Solve the adjoint Poisson problem for
the paths only: the resulting linear observation applies to every
trajectory, without changing its dynamics. In particular it does not
assume the native and degree-192 fields have the same thin-ribbon flux.
"""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from experiments.igrf.closed_tube_currents import (
    local_longitude_shell_load,
    longitude_shell_load,
    meridional_shell_load,
)
from experiments.igrf.surface_scalar import fourier
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from longitude_current_shell_work import physical_current_sources
from longitude_trajectory_fields import observed_history, step_response_columns
from scripts.tools.closed_ribbon_bundle import ClosedRibbonBundle
from scripts.tools.observe_coupled_fields import INNER, OUTER, read_arrays
from scripts.tools.observe_native_ribbon_flux import ribbon_edges
from scripts.tools.prepare_toroidal_ribbon_flux import leg_difference_loads
from shell_current import shell_current_source


def integrate(folder, cache, rule, lane, lanes, *, apex_average=False, extension_order=None):
    """Pair physical path loads with every current on each shell."""
    provenance = {}
    geo, coordinates, bank, gh = physical_current_sources(folder, provenance)
    reference = (
        folder / "full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80-20261119.json"
    )
    raw = reference.read_bytes()
    provenance[str(reference)] = hashlib.sha256(raw).hexdigest()
    reference = json.loads(raw)
    assert reference["geometry_sha256"] == gh
    source = folder / "coupled-regular-cap-n083-L096-20261118.json"
    radius_km = json.loads(source.read_bytes())["units"]["reference_radius_m"] / 1000
    paths = reference["paths"]
    edges, incidence = ribbon_edges(
        [
            dict(region=region, leg=leg, apex_bounds=u, longitude_bounds=v)
            for region, leg, _, _, u, v in paths
        ]
    )
    top = np.array([u if region == "closed" else OUTER for region, _, u, _ in edges])
    # Calibrate the measurement on three previously observed bundles.
    # At the outer apex 250 km crosses the separator, so test 100 km
    # there and 250 km farther inside the closed zone.
    controls = [0, 5, 7]
    bundles = [bank[i] for i in controls] + [
        ClosedRibbonBundle.at_footprint(
            geo, u, 4.6, np.pi / 24, fwhm_km=width, earth_radius_km=radius_km
        )
        for u, width in ((1.45625, 100), (1.35, 250))
    ]
    cuts = np.unique(
        np.r_[
            top,
            np.linspace(INNER, OUTER, 9),
            [u for b in bank[:5] + bundles for u in (b.apex - b.du, b.apex + b.du)],
        ]
    )
    K, M, V, Q, radial, local = rule
    if apex_average or extension_order:
        from global_current_refinement import extension_modes

        extra = Path(extension_modes.__code__.co_filename)
        provenance[str(extra)] = hashlib.sha256(extra.read_bytes()).hexdigest()
    if apex_average:
        # In the marginal current w(u) G'(v), only G' depends on
        # longitude. Its first two Fourier controls are retained FACs.
        phase = []
        for b in bundles[-2:]:
            v, w, _ = b.longitude_rule(48)[1]
            phase.append(w @ fourier(v, M)[0])
        phase = np.column_stack(phase)
        cuts = np.unique(
            np.r_[
                np.linspace(INNER, OUTER, 9),
                [u for b in bank[:5] for u in (b.apex - b.du, b.apex + b.du)],
            ]
        )
    radii, weights = gap_shell_quadrature(radial, apex_edges=cuts, min_panel_order=local)
    for path in (
        Path(__file__),
        Path(leg_difference_loads.__code__.co_filename),
        Path(ribbon_edges.__code__.co_filename),
        Path(gap_shell_quadrature.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    configuration = dict(
        rule=rule,
        paths=paths,
        bundles=[asdict(b) for b in bundles],
        controls=controls,
        apex_average=apex_average,
        extension_order=extension_order,
        test_rows=(
            ["apex-average 100 km", "apex-average 250 km", "periodic cos v", "periodic sin v"]
            if apex_average
            else ["12 sharp ribbons, then five finite circuits in bundle order"]
        ),
        geometry_sha256=gh,
        provenance=provenance,
        shells=len(radii),
    )
    key = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    for i in range(lane, len(radii), lanes):
        r = radii[i]
        target = cache / f"shell-{i:04d}.npz"
        if target.exists():
            with np.load(target) as saved:
                assert (
                    str(saved["key"]) == key
                    and saved["radius"] == r
                    and saved["weight"] == weights[i]
                )
            continue
        src = shell_current_source(geo, coordinates, r, (K, M, V, Q), degree=7)
        form = src.form
        if apex_average:
            pair = longitude_shell_load(form, r, 1, quadrature_order=Q)
            radial_w = pair[:, 1, 0] / np.pi
            load = np.concatenate((radial_w[:, None, None] * phase[None, :, :], pair), axis=-1)
        else:
            below = np.flatnonzero(r < top)
            sharp = leg_difference_loads(form, r, [edges[j] for j in below], incidence[below])
            wide = np.stack(
                [
                    b.shell_source_load(form, r, meridian_order=12, longitude_order=40)
                    for b in bundles
                ],
                axis=-1,
            )
            load = np.concatenate((sharp, wide), axis=-1)
        active = np.any(load != 0, axis=(0, 1))
        rhs = load[..., active]
        form.factor()
        phi = form.solve(rhs)
        test = phi.reshape(-1, phi.shape[-1]).T
        if extension_order:
            # Two old Fourier columns calibrate the new calculation on
            # every path. Do not reconstruct all 144 old fields again.
            old = np.empty((len(test), 0))
            periodic = longitude_shell_load(form, r, extension_order, quadrature_order=Q)
            physical = [
                periodic[..., :2],
                meridional_shell_load(form, r, 3, 3, quadrature_order=Q)[
                    ..., extension_modes()[0]
                ],
                periodic[..., 16:],
            ]
        else:
            field = np.zeros((*form.shape, 2, phi.shape[-1]))
            field[..., 0, :] = phi
            old = src.source_adjoint(field).T
            compact = np.stack(
                [
                    b.shell_source_load(form, r, meridian_order=12, longitude_order=40)
                    for b in bank[:5]
                ],
                axis=-1,
            )
            physical = [
                compact,
                meridional_shell_load(form, r, 2, 2, quadrature_order=Q),
                longitude_shell_load(form, r, 8, quadrature_order=Q),
                local_longitude_shell_load(form, r, 8, 32, quadrature_order=Q),
            ]
            if apex_average:
                physical.append(
                    meridional_shell_load(form, r, 3, 3, quadrature_order=Q)[
                        ..., extension_modes()[0]
                    ]
                )
        flux = np.zeros((len(active), old.shape[1] + sum(f.shape[-1] for f in physical)))
        flux[active] = np.column_stack(
            [old, *(test @ a.reshape(test.shape[1], -1) for a in physical)]
        )
        net = float(np.max(abs(rhs[:, 0].sum(axis=0))))
        assert net < 1e-10
        g = form.gradient_work(form.gradient(phi[..., 0:1])).ravel()
        b = rhs[..., 0].ravel().copy()
        g[form.fixed], b[form.fixed] = 0, 0
        residual = np.linalg.norm(g - b) / np.linalg.norm(b)
        temporary = target.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                key=key,
                radius=r,
                weight=weights[i],
                flux=flux,
                gradient_residual=residual,
                net=net,
            )
        temporary.replace(target)
        if i % (16 * lanes) == lane:
            print("Toroidal flux shell", i + 1, "/", len(radii), flush=True)
    manifest = cache / f"lane-{lane}.json"
    if not manifest.exists():
        with manifest.open("x") as stream:
            json.dump(dict(configuration, key=key), stream, indent=2)


def integrated_flux(directory, provenance):
    """Sum the shell fluxes and verify their geometry and quadrature."""
    manifest = directory / "lane-0.json"
    raw = manifest.read_bytes()
    provenance[str(manifest)] = hashlib.sha256(raw).hexdigest()
    config = json.loads(raw)
    total = None
    error = net = 0.0
    radii = []
    for i in range(config["shells"]):
        file = directory / f"shell-{i:04d}.npz"
        with file.open("rb") as stream:
            provenance[str(file)] = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(file) as z:
            assert str(z["key"]) == config["key"] and z["weight"] > 0
            radii.append(float(z["radius"]))
            flux = z["weight"] * z["flux"]
            total = flux if total is None else total + flux
            error = max(error, float(z["gradient_residual"]))
            net = max(net, float(z["net"]))
    assert len(np.unique(radii)) == config["shells"]
    return config, total, error, net


def compare(folder, caches, output):
    """Change only toroidal flux, keeping E and the states fixed."""
    provenance = {}

    def read(stem, keys):
        return read_arrays(folder / (stem + "-20261119.npz"), provenance, keys=keys)

    old, om = read("full-103-native-toroidal-flux-on-the-original-twelve-k48-rad80", ["flux"])
    periodic, pm = read("longitude-current-twelve-curved-ribbon-flux-q64", ["flux"])
    local, lm = read("local-8x32-twelve-independent-ribbon-flux-q64", ["flux"])
    assert om["paths"] == pm["paths"] == lm["paths"]
    # The saved thin observer uses native toroidal fields for the first
    # 103 currents and the radial SH reconstruction for the next 41.
    original = np.column_stack(
        (old["flux"], periodic["flux"][:, 1].sum(0), local["flux"][:, 1].sum(0))
    )
    rows = []
    arrays = {}
    for directory in caches:
        config, total, error, net = integrated_flux(directory, provenance)
        assert (
            config["geometry_sha256"] == om["geometry_sha256"] and config["paths"] == om["paths"]
        )
        K, M, *_ = config["rule"]
        prefix = f"k{K}-m{M}"
        assert not config.get("apex_average", False)
        assert total.shape == (len(om["paths"]) + len(config["bundles"]), len(original.T))
        arrays[prefix + "_flux"] = total
        for tag in ("k48-m48", "k64-m80"):
            for parent in (True, False):
                history = (
                    "equilibrated-longitude-current-step-P192-" + tag
                    if parent
                    else "local-8x32-coupled-" + tag + "-fine"
                )
                s, tr = observed_history(folder, folder / (history + "-20261119.npz"), provenance)
                fixed, fm = read(
                    (
                        "P192-same-history-ribbons-" + tag
                        if parent
                        else "local-8x32-independent-ribbons-" + tag + "-fine"
                    ),
                    ["both_q64_total", "both_q64_induced"],
                )
                assert (
                    fm["trajectory_sha256"] == tr["sha256"] and fm["paths"][:12] == config["paths"]
                )
                _, v, _, dt = step_response_columns(s, tr)
                rates = v[s["current_ids"]]
                if not parent:
                    rates = np.vstack((rates, v[s["local_current_ids"]]))
                unit = (
                    1e3 * tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
                )
                terms = []
                for lo, hi in ((0, 103), (103, 119), (119, len(rates))):
                    change = (total[:12, lo:hi] - original[:, lo:hi]) @ rates[lo:hi]
                    terms.append(unit * change * dt)
                fixed = np.column_stack(
                    (fixed["both_q64_total"][:12, 0], fixed["both_q64_induced"][:12])
                )
                updated = fixed + sum(terms)
                stem = prefix + "_" + tag + ("_parent" if parent else "_enriched")
                arrays[stem + "_toroidal_change"] = np.stack(terms)
                arrays[stem + "_faraday_mV_then_mWb"] = updated
                arrays[stem + "_bundle_toroidal_mV_then_mWb"] = (
                    unit * (total[12:, : len(rates)] @ rates) * dt
                )
                rows.append(
                    dict(
                        observer=prefix,
                        trajectory=tr["sha256"],
                        model=tag,
                        parent=parent,
                        paths=config["paths"],
                        bundles=config["bundles"],
                        gradient_residual=error,
                        net_test_current=net,
                        half_second_before_mV=fixed[:, 2].tolist(),
                        half_second_after_mV=updated[:, 2].tolist(),
                    )
                )
    write_packet(
        output,
        arrays,
        dict(
            scope=__doc__,
            geometry_sha256=om["geometry_sha256"],
            rows=rows,
            provenance=provenance,
            columns="steady; induced at 0+, 0.5, 5, 20 s; three interval integrals",
            finite_width_scope="These new distant bundle entries are toroidal flux only, not full Faraday.",
        ),
        source=__file__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    a = sub.add_parser("integrate")
    for k in ("folder", "cache"):
        a.add_argument(k, type=Path)
    a.add_argument("--rule", nargs=6, type=int, required=True)
    a.add_argument("--lane", type=int, default=0)
    a.add_argument("--lanes", type=int, default=1)
    group = a.add_mutually_exclusive_group()
    group.add_argument(
        "--apex-average",
        action="store_true",
        help="Measure the broad-apex FAC work and two periodic controls on the 157-current trial.",
    )
    group.add_argument(
        "--extension-order",
        type=int,
        choices=[16],
        help="Measure the added 13+16 currents and calibrate two old phases.",
    )
    a = sub.add_parser("compare")
    a.add_argument("folder", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("caches", nargs="+", type=Path)
    args = parser.parse_args()
    if args.operation == "integrate":
        integrate(
            args.folder,
            args.cache,
            args.rule,
            args.lane,
            args.lanes,
            apex_average=args.apex_average,
            extension_order=args.extension_order,
        )
    else:
        compare(args.folder, args.caches, args.output)
