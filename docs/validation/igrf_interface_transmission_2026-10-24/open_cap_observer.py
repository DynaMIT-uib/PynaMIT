"""Faraday on IGRF ribbons with finite upper-boundary footprints.

Average both ends of each existing cap ribbon over the same compact
translation in its two field-line labels. The lower footprints follow
the IGRF lines, not a radial projection. Also observe the sharp limit
with this independent magnetic calculation to test its accuracy.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from current_basis import CurrentBasis
from experiments.igrf.current_harmonics import shell_current_operator
from experiments.igrf.toroidal_energy import gap_shell_quadrature
from extend_longitude_potentials import write_packet
from kompe import SHBasis
from longitude_current_shell_work import physical_current_sources
from regular_cap_weak_faraday import closed_rate_moments
from scipy.fft import dct
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.check_igrf_mapping import igrf_coefficients
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_synthesis
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radius
from scripts.tools.closed_ribbon_bundle import _density, perimeter_harmonics
from scripts.tools.observe_coupled_fields import INNER, OUTER, load_tube_geometry, read_arrays


def footprints(geo, paths, width_km, radius_m, order):
    """Oriented unit currents on sharp and distributed ribbon legs."""
    z, w = roots_legendre(order)
    w *= _density(z)
    np.testing.assert_allclose(w.sum(), 1, atol=1e-13)
    az, vz = np.meshgrid(z, z, indexing="ij")
    halfmax = np.sqrt(1 - 2 ** (-1 / 3))
    nodes, spans = [], []
    for width in (0, width_km):
        for region, leg, _, _, ub, vb in paths:
            if region != "cap":
                continue
            a = np.arcsin(np.sqrt(1 - OUTER / np.asarray(ub)))
            v = np.asarray(vb)
            if width:
                center = np.array([[a.mean(), v.mean(), 0.0]])
                jac = tube_jacobian(geo["cap"], center)[1][0, :2, leg]
                da, dv = width * 1e3 / (radius_m * 2 * halfmax * np.linalg.norm(jac, axis=-1))
                if min(a) - da <= 0 or max(a) + da >= np.pi / 2:
                    raise ValueError("The entire requested footprint must fit within the cap.")
                da, dv, weight = da * az.ravel(), dv * vz.ravel(), np.outer(w, w).ravel()
            else:
                da, dv, weight = np.zeros(1), np.zeros(1), np.ones(1)
                both = []
                for end, r in ((0, OUTER), (1, INNER)):
                    pt = tube_jacobian(geo["cap"], np.c_[a, v, [end, end]])[0][:, leg]
                    n = pt / np.linalg.norm(pt, axis=1)[:, None]
                    both.append(
                        2 * r * radius_m * 1e-3 * np.arcsin(np.linalg.norm(n[1] - n[0]) / 2)
                    )
                spans.append(both)
            # The upper electric arc runs from endpoint 1 to 0.
            # At the top the magnetic circuit therefore has inward
            # current at 0 and outward current at 1.
            nodes.append(
                (
                    leg,
                    np.r_[a[0] + da, a[1] + da],
                    np.r_[v[0] + dv, v[1] + dv],
                    np.r_[-weight, weight],
                )
            )
    return nodes, np.array(spans)


def independent_cap_paths(geo, radius_m, *, prospective=False):
    """Place equal-scale circuits without using any computed field."""
    centres = [(a, v) for a in (np.pi / 16, np.pi / 5) for v in (11 * np.pi / 24, 25 * np.pi / 24)]
    if prospective:
        # Two untouched locations inside the enriched band and two
        # beyond it; both legs and both orientations at every location.
        centres = [
            (a * np.pi / 8, v * np.pi / 24) for a, v in ((1.25, 5), (1.75, 37), (2.5, 17), (3, 41))
        ]
    paths = []
    for a, v in centres:
        _, jac = tube_jacobian(geo["cap"], np.array([[a, v, 0.0]]))
        for leg in (0, 1):
            # Target 1200 km upper arc length in each direction.
            da, dv = 0.6e6 / (radius_m * np.linalg.norm(jac[0, :2, leg], axis=-1))
            for name, aa, vv in (
                ("apex", [a - da, a + da], [v, v]),
                ("longitude", [a, a], [v - dv, v + dv]),
            ):
                paths.append(["cap", leg, name, v, (OUTER / np.cos(aa) ** 2).tolist(), vv])
    return paths


def harmonic_flux_weights(geo, nodes, h, radial, radii, weights):
    """Independent Dirichlet Green and spectral Poisson test fields."""
    degree = h.max_degree
    ell = np.asarray(h.n)
    omega, N = 4 * np.pi / (2 * ell + 1), ell * (ell + 1)

    def circuit_sources(r):
        jr, df = [], []
        for leg, a, v, weight in nodes:
            linear = -tube_radius("cap", a, 0)[1]
            quadratic = (OUTER - INNER) - linear
            f = 2 * (OUTER - r) / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - r)))
            xyz, jac = tube_jacobian(geo["cap"], np.c_[a, v, f])
            _, slope = tube_radius("cap", a, f)
            dl = jac[:, 2, leg] * (weight / slope)[:, None]
            modes, _ = perimeter_harmonics(xyz[:, leg], dl, None, h)
            jr.append(modes[0] / (r**2 * omega))
            df.append(modes[2] / (r**2 * omega * N))
        return np.stack(jr, axis=1), np.stack(df, axis=1)

    # Only the observer current needs a radial interpolant. Its open
    # legs have smooth sources and never hit a turning apex in the gap.
    t = np.sqrt(OUTER - INNER) * (1 + np.cos(np.pi * (np.arange(radial) + 0.5) / radial)) / 2
    df = dct(np.stack([u * circuit_sources(OUTER - u * u)[1] for u in t]), type=2, axis=0) / radial
    df[0] /= 2
    green = poloidal_green_array(
        np.arange(1, degree + 1),
        radial,
        radii,
        source="independent-segments",
        current_field="zero-normal",
        quadrature_order=max(48, 2 * radial),
    )
    for i, (r, dr) in enumerate(zip(radii, weights, strict=True)):
        br = np.empty((len(ell), len(nodes)))
        for k in range(degree):
            ix = ell == k + 1
            br[ix] = np.tensordot(green[i, 0, k], df[:, ix], axes=1)
        jt = circuit_sources(r)[0]
        pol = -dr * r**3 * omega[:, None] * br
        tor = (dr * r**4 * omega / N)[:, None] * jt
        yield r, tor, pol


def measure(folder, output, degree, radial, angular, longitudes, panel, width, path_order):
    """Measure work by the flux of the complete zero-normal field."""
    pr = {}
    geo, native, bundles, gh = physical_current_sources(folder, pr)

    def packet(stem, keys):
        a, m = read_arrays(folder / (stem + ".npz"), pr, keys=keys)
        assert m["geometry_sha256"] == gh
        return a, m

    cov, cm = packet(
        "regular-open-cap-current-coverage-20261119", ["native_cap_modes", "labels_leg_p_phase"]
    )
    w, _ = packet("regular-open-cap-independent-work-fine-20261125", ["test_coefficients"])
    fix, _ = packet("regular-open-cap-fixed-p3m5-20261125", ["test_coefficients"])
    _, hist = packet("periodic-FAC-m9-16-coupled-k64-m80-fine-20261119", [])
    _, pm = packet("regular-open-cap-common-switch-k64-m80-fine-20261125", [])
    rs = hist["units"]["reference_radius_m"]
    nodes, spans = footprints(geo, pm["paths"], width, rs, path_order)
    h = SHBasis(degree, degree, legendre_method="scipy")
    main, c = igrf_coefficients()
    seed = SHBasis(8, 8, min_degree=0, legendre_method="scipy")
    brU = ((main.n + 1) * OUTER ** (-main.n - 2) * c)[:, None]
    direct = []
    for leg, a, v, ww in nodes:
        pt = tube_jacobian(geo["cap"], np.c_[a, v, np.zeros_like(a)])[0][:, leg]
        voltage = (
            source_synthesis(pt, main, brU, method="ducc") ** 2
            * spherical_arrays(pt, seed, include_gradient=False)[2]
        )
        direct.append(-ww @ voltage)
    direct = np.stack(direct)
    lab = cov["labels_leg_p_phase"]
    old = (lab[:, 1] <= 2) & (lab[:, 2] <= 6)
    extensions = np.column_stack((w["test_coefficients"][:, 2:], fix["test_coefficients"][:, 2:]))
    cap = np.column_stack((cov["native_cap_modes"][:, old], cov["native_cap_modes"] @ extensions))
    full = dict(native)
    base = CurrentBasis(geo, **cm["current_basis"]).coordinates()
    for key in ("regular", "logarithmic"):
        full[key] = np.column_stack((native[key], base[key] @ cap))
    edges = [s for b in bundles[:5] for s in (b.apex - b.du, b.apex + b.du)]
    radii, weights = gap_shell_quadrature(radial, apex_edges=edges, min_panel_order=panel)
    flux = np.zeros((len(nodes), full["regular"].shape[1] + 90))
    for i, (r, tor, pol) in enumerate(
        harmonic_flux_weights(geo, nodes, h, radial, radii, weights)
    ):
        test = np.stack((tor, np.zeros_like(tor), pol))
        src, _ = shell_current_operator(
            geo, h, r, full, order=angular, longitudes=longitudes, method="ducc"
        )
        native_work = src.adjoint()(test).T
        jr, dj = closed_rate_moments(
            geo, h, r, np.eye(90), bundles, panel + 2, longitudes, angular
        )
        closed = tor.T @ jr + pol.T @ dj / np.sqrt(OUTER - r)
        flux += np.column_stack((native_work[:, :83], closed, native_work[:, 83:]))
        if i % 16 == 0:
            print("Upper ribbon shell", i + 1, "/", len(radii), flush=True)
    write_packet(
        output,
        dict(flux=flux, endpoint_potential=direct, endpoint_separation_km=spans),
        dict(
            scope=__doc__,
            geometry_sha256=gh,
            paths=[p for p in pm["paths"] if p[0] == "cap"],
            units=hist["units"],
            width_km=width,
            ordering="Eight sharp then eight finite ribbons. Currents: original 173, regular 41, targeted 2, fixed m4 and m5, p3.",
            rule=[degree, radial, angular, longitudes, panel, path_order],
            provenance=pr,
        ),
        source=__file__,
    )


def footprint_voltage(folder, output):
    """Measure surface voltage interpolation without magnetic work."""
    pr = {}

    def packet(stem, keys):
        return read_arrays(folder / (stem + ".npz"), pr, keys=keys)

    cov, cm = packet(
        "regular-open-cap-current-coverage-20261119",
        [
            "native_cap_modes",
            "labels_leg_p_phase",
            "current_gram",
            "upper_and_lower_work",
            "coarse_current_gram",
            "coarse_upper_and_lower_work",
        ],
    )
    _, gm = packet("coupled-regular-cap-n083-L096-20261118", [])
    solution, sm = packet("common-field-switch-p3m5-fine-20261125", ["selected_seed"])
    drive, dm = packet(
        "smooth-upper-gradient-current-coverage-k64-m80-20261119", ["selected_seed"]
    )
    runs, rm = packet("regular-cap-switch-validation-20261125", ["open_ribbon_balance_V"])
    geometry = Path(gm["geometry"])
    with geometry.open("rb") as stream:
        gh = pr[str(geometry)] = hashlib.file_digest(stream, "sha256").hexdigest()
    assert all(m["geometry_sha256"] == gh for m in (gm, sm, rm, cm, dm))
    np.testing.assert_array_equal(drive["selected_seed"], solution["selected_seed"])
    geo = load_tube_geometry(geometry)
    basis = CurrentBasis(geo, **cm["current_basis"])
    main, coefficients = igrf_coefficients()
    br = ((main.n + 1) * OUTER ** (-main.n - 2) * coefficients)[:, None]
    labels, seeds = cov["labels_leg_p_phase"], solution["selected_seed"]
    trials = [(2, 3), (2, 4), (2, 5), (3, 5), (4, 5), (5, 5)]
    applied, outside = [], []
    for rule, prefix in (("coarse", "coarse_"), ("fine", "")):
        obs, om = packet("open-cap-500km-flux-" + rule + "-20261125", ["endpoint_potential"])
        assert om["geometry_sha256"] == gh
        radius = om["units"]["reference_radius_m"]
        # Pair a unit footprint current with each regular upper radial
        # current density in the surface L² inner product.
        nodes, _ = footprints(geo, om["paths"], om["width_km"], radius, om["rule"][-1])
        D = []
        for leg, a, v, w in nodes[len(om["paths"]) :]:
            xyz = tube_jacobian(geo["cap"], np.c_[a, v, np.zeros_like(a)])[0][:, leg]
            Br = source_synthesis(xyz, main, br, method="ducc")[:, 0]
            beta = basis.source_profiles(cov["native_cap_modes"], "cap", a, v, leg=leg)[0]
            D.append((w * Br / np.sin(a)) @ beta)
        D = np.stack(D)
        voltage_unit = radius * 1e-3 * dm["RMS_step_mV_per_m"]
        direct = voltage_unit * obs["endpoint_potential"][len(D) :] @ seeds
        applied.append(direct)
        G = cov[prefix + "current_gram"]
        work = cov[prefix + "upper_and_lower_work"][0] @ seeds
        error = []
        for p, m in trials:
            k = (labels[:, 1] <= p) & (labels[:, 2] <= 2 * m)
            # G c = -∫j Phi dS. D c is the projected electric work;
            # no magnetic energy enters this split.
            c = solve(G[np.ix_(k, k)], work[k], assume_a="pos")
            error.append(direct - voltage_unit * D[:, k] @ c)
        outside.append(error)
    outside = np.array(outside)
    unmatched = runs["open_ribbon_balance_V"][1, 1, :, 1] - outside[1, :4]
    write_packet(
        output,
        dict(
            applied_V=np.stack(applied),
            outside_regular_voltage_V=outside,
            faraday_minus_outside_V=unmatched,
        ),
        dict(
            scope=footprint_voltage.__doc__,
            geometry_sha256=gh,
            trials=trials,
            surface_rules=["coarse", "fine"],
            axes="rule, trial, upper footprint pair, drive",
            outside_RMS_V=np.sqrt(np.mean(outside**2, axis=-2)).tolist(),
            remaining_RMS_V=np.sqrt(np.mean(unmatched**2, axis=-2)).tolist(),
            provenance=pr,
        ),
        source=__file__,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(required=True)
    flux = cmds.add_parser("flux", help=measure.__doc__)
    voltage = cmds.add_parser("voltage", help=footprint_voltage.__doc__)
    for cmd, action in ((flux, measure), (voltage, footprint_voltage)):
        for key in ("folder", "output"):
            cmd.add_argument(key, type=Path)
        cmd.set_defaults(action=action)
    for key in ("degree", "radial", "angular", "longitudes", "panel", "path-order", "width"):
        flux.add_argument("--" + key, type=int, required=True)
    args = vars(p.parse_args())
    args.pop("action")(**args)
