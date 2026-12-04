"""Toroidal mutual energy of a closed test, without a harmonic cutoff.

With G the mean-free spherical inverse Laplacian and dI=j_r dS,
the pairing is integral dr double_integral dI_test G dI_rate.
Only the observer has exclusively closed sources. The rate includes
closed, cap and zero-width separating-sheet currents and logarithms.
Never form a full current Gram matrix for a single circuit test.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_circuit_work import circuit_coordinates
from closed_hodge_check import CHARTS, dual_vectors, fourier, meridian, splines, surface_poisson
from magnetic_fields import read_arrays
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_radial_jacobian, tube_radius
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates

# isort: split
# The steady audit exposes the archived geometry/Green implementation.
from experiments.igrf.toroidal_energy import (
    periodic_green_action,
    sheet_current_curves,
    volume_current_curve,
)


def toroidal_pairing(geometry, regular, log, degree, m, radial_order, order, nv):
    """Integrate signed source families over the actual closed test."""
    z, w = roots_legendre(order)

    def rule(lo, hi):
        return (lo + hi + (hi - lo) * z) / 2, (hi - lo) * w / 2

    xt, wt = roots_legendre(radial_order)
    t = (xt + 1) / 2
    radii = OUTER - (OUTER - INNER) * t * t
    wr = (OUTER - INNER) * t * wt
    v = 2 * np.pi * np.arange(nv) / nv
    width = 2 * m + 1
    size = (degree + 1) * width
    closed = np.stack([regular[:size]] * 2)
    cap = regular[size : 3 * size, 1:].reshape(2, size, -1)
    sheet = regular[3 * size :, 1:].reshape(2, width, -1)
    out = np.zeros((3, regular.shape[1] - 1))
    for idx, (r, dr) in enumerate(zip(radii, wr, strict=True)):

        def curve(a, region, r=r):
            return volume_current_curve(
                geometry[region],
                r,
                a,
                v,
                closed if region == "closed" else cap,
                radial_degree=degree,
                longitude_degree=m,
                closed_log_amplitudes=log if region == "closed" else None,
            )

        sources = []
        cap_a, cap_w = rule(0, np.pi / 2)
        for a, da in zip(cap_a, cap_w, strict=True):
            sources.append((1, da, curve(a, "cap")))
        sources.append(
            (2, 1.0, sheet_current_curves(geometry["cap"], r, v, sheet, longitude_degree=m))
        )

        def pair(obs, src):
            result = np.zeros(out.shape[1])
            for n, nt, j in zip(*obs, strict=True):
                for ns, nts, js in zip(*src, strict=True):
                    phi = periodic_green_action(n, ns, nts, js, target_tangents=nt)
                    result += j[:, 0] @ phi
            return result

        targets, weights = rule(0, np.pi / 2)
        for a, da in zip(targets, weights, strict=True):
            obs = curve(a, "closed")
            measure = dr * da * 2 * np.pi / nv
            for k, ds, src in sources:
                out[k] += measure * ds * pair(obs, src)
            for lo, hi in ((0.0, a), (a, np.pi / 2)):
                s, ws = rule(0, 1)
                if hi == np.pi / 2:
                    s, ws = s * (2 - s), ws * 2 * (1 - s)
                for angle, dangle in zip(lo + (hi - lo) * s, (hi - lo) * ws, strict=True):
                    n, nt, j = curve(angle, "closed")
                    out[0] += measure * dangle * pair(obs, (n, nt, j[:, :, 1:]))
        if (idx + 1) % 4 == 0:
            print("Toroidal shell", idx + 1, "of", radial_order, flush=True)
    return out * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)


def shell_current_samples(geometry, regular, log, degree, m, r, basis, v, order):
    """Stream current measures and metric on the traced shell charts."""
    width = 2 * m + 1
    size = (degree + 1) * width
    nv = len(v)
    dv = 2 * np.pi / nv
    knots = np.unique(basis.t)
    z, w = roots_legendre(order)
    for region, leg in CHARTS:
        cap = region == "cap"
        edges = (
            2 * np.arcsin(np.sqrt(knots / 2))
            if cap
            else np.arcsin(knots * np.sqrt(r / (OUTER - (OUTER - r) * knots**2)))
        )
        angles = ((edges[1:] + edges[:-1])[:, None] + np.diff(edges)[:, None] * z).ravel() / 2
        weights = (np.diff(edges)[:, None] * w).ravel() / 2
        k = 1 + leg if cap else 0
        profiles = regular[k * size : (k + 1) * size]
        active = np.flatnonzero(
            np.any(profiles, axis=0) | (np.any(log, axis=0) if not cap else False)
        )
        local = profiles[:, active].reshape(degree + 1, width * len(active))
        for start in range(0, len(angles), 12):
            eta = angles[start : start + 12]
            weight = weights[start : start + 12]
            q, dq = meridian(eta, region, radius=r)
            if cap:
                a = eta
                da = np.ones_like(a)
                linear = -tube_radius(region, a, 0)[1]
                quad = OUTER - INNER - linear
                f = 2 * (OUTER - r) / (linear + np.sqrt(linear**2 + 4 * quad * (OUTER - r)))
                jr = tube_radial_jacobian(region, a, f)
                df = -jr[:, 0] / jr[:, 2]
            else:
                gap = np.sqrt(OUTER - r)
                distance = np.sqrt(r - INNER + (gap * np.sin(eta)) ** 2)
                a = np.arctan2(distance, gap * np.cos(eta))
                f = gap * np.sin(eta) / distance
                da = f
                df = gap * np.cos(eta) * (r - INNER) / distance**3
            aa, vv, ff = np.broadcast_arrays(a[:, None], v, f[:, None])
            pos, jac = tube_jacobian(
                geometry[region], np.column_stack((aa.ravel(), vv.ravel(), ff.ravel()))
            )
            n = (pos[:, leg] / r).reshape(-1, nv, 3)
            jac = (jac[:, :, leg] / r).reshape(-1, nv, 3, 3)
            # On this sphere f varies with a: hold r, not f, fixed.
            tangent = (jac[:, :, 0] * da[:, None, None] + jac[:, :, 2] * df[:, None, None]) / dq[
                :, None, None
            ]
            dual, area = dual_vectors(np.stack((tangent, jac[:, :, 1]), axis=2))
            W = area * (dq * weight)[:, None] * dv
            coord = 2 * (np.sin(a) if cap else np.sin(a) ** 2) - 1
            flux = current_flux_density(
                geometry[region]["boundaries"][INNER],
                aa,
                vv,
                radial_degree=0,
                longitude_degree=m,
                cap_profile="grazing",
            ).reshape(len(a), nv, width)
            # Only the active saved current columns enter a chart.
            radial = np.polynomial.legendre.legvander(coord, degree) @ local
            charge = flux @ radial.reshape(len(a), width, len(active))
            if not cap:
                charge += (flux[:, :, : len(log)] @ log[:, active]) * (2 * np.log(np.cos(a)))[
                    :, None, None
                ]
            charge *= ((1, -1)[leg] * weight * da * dv)[:, None, None]
            for i in range(len(a)):
                current = np.zeros((nv, regular.shape[1]))
                current[:, active] = charge[i]
                yield (region, leg), q[i], dual[i], n[i], W[i], current


def shell_poisson_pairing(
    geometry, regular, log, degree, m, nr, intervals, fourier_order, nv, order
):
    """Solve for the smooth test; pair its potential with rate currents.

    Columns are [test, rates...]. Sheets enter as line measures and
    logarithmic volume FACs as integrable sources.
    This formulation avoids near-coincident Green point pairs.
    """
    width = 2 * m + 1
    size = (degree + 1) * width
    sheets = regular[3 * size :].reshape(2, width, -1)
    dv = 2 * np.pi / nv
    v = dv * np.arange(nv)
    V = fourier(v, fourier_order)[0]
    basis = splines(intervals)
    count = len(basis.c)
    t, wt = roots_legendre(nr)
    t = (t + 1) / 2
    out = np.zeros((3, regular.shape[1] - 1))
    for r, dr in zip(OUTER - (OUTER - INNER) * t**2, (OUTER - INNER) * t * wt, strict=True):
        samples, rates = [], []
        for chart, q, dual, n, W, charge in shell_current_samples(
            geometry, regular, log, degree, m, r, basis, v, order
        ):
            samples.append((chart, q, dual, n, W, charge[:, :1]))
            rates.append(charge[:, 1:])
        _, _, density = sheet_current_curves(geometry["cap"], r, v, sheets, longitude_degree=m)
        sheet_charges = dv * density
        lines = [(("cap", leg), 0.0, js[:, :1]) for leg, js in enumerate(sheet_charges)]
        C = surface_poisson(
            samples, intervals, fourier_order, nv, source="current_flux", line_sources=lines
        )[:, :, 0]
        charts = {}
        for k, chart in enumerate(CHARTS):
            block = C[k * (count - 1) : k * (count - 1) + count]
            charts[chart] = block[::-1] if k < 2 else block
        terms = np.zeros_like(out)
        currents = np.zeros_like(out)
        integral = area = 0.0
        for (chart, q, _, _, W, _), js in zip(samples, rates, strict=True):
            phi = V @ (basis(q) @ charts[chart])
            integral += W @ phi
            area += W.sum()
            family = int(chart[0] == "cap")
            terms[family] += phi @ js
            currents[family] += js.sum(axis=0)
        for leg, js in enumerate(sheet_charges[:, :, 1:]):
            terms[2] += (V @ charts["cap", leg][0]) @ js
            currents[2] += js.sum(axis=0)
        # Use the mean-free Green convention for each signed family.
        out += dr * (terms - (integral / area) * currents)
    return out * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)


def main():
    """Compare the source integral with the assembled toroidal block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--projection", type=Path, help="Use the projected regular closed FAC.")
    rules = parser.add_mutually_exclusive_group(required=True)
    rules.add_argument("--rule", type=int, nargs=3, metavar=("RADII", "ANGLES", "LONGITUDES"))
    rules.add_argument(
        "--poisson-rule",
        type=int,
        nargs=5,
        metavar=("RADII", "INTERVALS", "FOURIER", "LONGITUDES", "GAUSS"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rule = args.poisson_rule or args.rule
    if args.output.exists() or min(rule) < 2 or (args.poisson_rule and rule[3] <= 2 * rule[2]):
        parser.error("Use a fresh report and valid orders.")
    pr = {}
    history, hr = read_arrays(args.history, pr)
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different trial.")
    coords, log = saved_current_coordinates(h)
    q, definition = circuit_coordinates(
        h,
        g,
        projection=args.projection,
        history_sha256=hr["sha256"],
        reference=(hr["options"]["reference"], parent["sha256"]),
    )
    test = np.pad(q, (0, coords.shape[1] - len(q)))
    ix = [history["times"].tolist().index(t) for t in (5, 20)]
    rates = history["rate"][ix, -len(test) :].T
    ampl = np.column_stack((test, rates))
    method = shell_poisson_pairing if args.poisson_rule else toroidal_pairing
    parts = method(
        g,
        coords @ ampl,
        log @ ampl,
        int(h["current_degree"]),
        int(h["current_longitude_degree"]),
        *rule,
    )
    ep = Path(hr["options"]["energy"])
    er = json.loads(ep.with_suffix(".json").read_text())
    cp = Path(er["options"]["current_energy"])
    with cp.open("rb") as f:
        pr[str(cp)] = hashlib.file_digest(f, "sha256").hexdigest()
    if er["sha256"] != hr["provenance"][str(ep)] or pr[str(cp)] != er["provenance"][str(cp)]:
        parser.error("Changed assembly.")
    with np.load(cp) as a:
        ref = (
            (test @ a["current_toroidal_energy"])
            @ rates
            * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)
        )
    for fun in (
        main,
        periodic_green_action,
        circuit_coordinates,
        volume_current_curve,
        surface_poisson,
        tube_jacobian,
    ):
        path = Path(fun.__code__.co_filename)
        pr[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                times=[5, 20],
                test=definition,
                method=method.__name__,
                rule=rule,
                closed_cap_sheet_V=parts.tolist(),
                toroidal_V=parts.sum(axis=0).tolist(),
                matrix_toroidal_V=ref.tolist(),
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(parts.sum(axis=0), ref, flush=True)


if __name__ == "__main__":
    main()
