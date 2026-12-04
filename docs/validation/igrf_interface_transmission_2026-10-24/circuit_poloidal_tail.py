"""Resolve poloidal mutual work without dense point-by-harmonic arrays.

For a pure closed FAC test, M_pol = -int r^3 j_df,test Br_rate dr
(with the harmonic norm). Keep the free particular field, its upper
image, the lower scalar, and the prescribed upper trace separate.
Only this optional audit uses ducc0's nonuniform adjoint transform.
All inputs are the actual curved FAC and sheet measures.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from closed_circuit_work import circuit_coordinates
from experiments.igrf.boundary_geometry import upper_potential_traces
from kompe import SHBasis
from magnetic_fields import read_arrays
from numpy.polynomial.legendre import legval
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import chart_quadrature
from scripts.tools.check_igrf_tube_field import (
    tube_curve,
    tube_jacobian,
    tube_radius,
    tube_sheet_geometry,
)
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def schmidt_moments(basis, points, measure, threads):
    """Integrate Y or grad_Omega Y against weighted point measures.

    Convert the complex orthonormal coefficients (Condon-Shortley) to
    real Schmidt cosines followed by sines, in Kompe order. Weights
    already contain physical area or line measure, not pixel areas.
    """
    from ducc0.sht import adjoint_synthesis_general

    ell, m = np.asarray(basis.n, dtype=int), np.asarray(basis.m, dtype=int)
    L = int(ell.max())
    ix = m * (2 * L + 1 - m) // 2 + ell
    factor = (-1.0) ** m * np.sqrt(4 * np.pi * np.where(m == 0, 1, 2) / (2 * ell + 1))
    cosine = np.arange(len(ell)) < basis.cosine_degree.size
    n = points / np.linalg.norm(points, axis=1)[:, None]
    phi = np.mod(np.arctan2(n[:, 1], n[:, 0]), 2 * np.pi)
    loc = np.column_stack((np.arctan2(np.hypot(n[:, 0], n[:, 1]), n[:, 2]), phi))
    derivative = measure.ndim == 3
    if derivative:
        east = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
        maps = np.stack([np.einsum("pc,pcf->pf", d, measure) for d in (np.cross(east, n), east)])
    else:
        maps = measure[None]
    out = np.empty((len(ell), maps.shape[-1]))
    for i in range(maps.shape[-1]):
        a = adjoint_synthesis_general(
            map=np.ascontiguousarray(maps[:, :, i]),
            loc=loc,
            lmax=L,
            spin=int(derivative),
            mode="DERIV1" if derivative else "STANDARD",
            epsilon=1e-11,
            nthreads=threads,
        )[0, ix]
        out[:, i] = factor * np.where(cosine, a.real, -a.imag)
    return out


def shell_df(g, basis, r, regular, log, degree, m, order, nv, threads):
    """Form volume and sheet current moments on one sphere."""
    z, w = roots_legendre(order)
    s, w = (z + 1) / 2, w / 2
    v = 2 * np.pi * np.arange(nv) / nv
    dv = 2 * np.pi / nv
    width = 2 * m + 1
    size = (degree + 1) * width
    points = []
    vectors = []
    for region in ("closed", "cap"):
        if region == "closed":
            eta = np.pi / 2 * s * (2 - s)
            gap = np.sqrt(OUTER - r)
            inner = np.sqrt(r - INNER + (gap * np.sin(eta)) ** 2)
            a = np.arctan2(inner, gap * np.cos(eta))
            f = gap * np.sin(eta) / inner
            wa = np.pi * (1 - s) * w * f
        else:
            eps = np.sqrt((OUTER - r) / OUTER)
            split = np.sqrt(eps * np.pi / 2)
            extent = np.arcsinh(split / eps)
            a = np.r_[eps * np.sinh(extent * s), split + (np.pi / 2 - split) * s]
            wa = np.r_[w * extent * eps * np.cosh(extent * s), w * (np.pi / 2 - split)]
            linear = -tube_radius("cap", a, 0)[1]
            f = (
                2
                * (OUTER - r)
                / (linear + np.sqrt(linear**2 + 4 * (OUTER - INNER - linear) * (OUTER - r)))
            )
            # At the requested orders the analytic cap-log integral is
            # resolved directly; check the integrated singular factor.
            if abs(wa @ (1 / np.sqrt(a * a + eps**2)) - np.arcsinh(np.pi / (2 * eps))) > 1e-9:
                raise ArithmeticError("Unresolved grazing logarithm.")
        for i in range(0, len(a), 16):
            sl = slice(i, i + 16)
            aa, vv, ff = np.broadcast_arrays(a[sl, None], v, f[sl, None])
            labels = np.column_stack((aa.ravel(), vv.ravel(), ff.ravel()))
            x, tangent = tube_curve(g[region], labels)
            flux = current_flux_density(
                g[region]["boundaries"][INNER],
                aa,
                vv,
                radial_degree=0,
                longitude_degree=m,
                cap_profile="grazing",
            ).reshape(len(a[sl]), nv, width)
            t = 2 * (np.sin(a[sl]) ** 2 if region == "closed" else np.sin(a[sl])) - 1
            weight = wa[sl] * dv / abs(tube_radius(region, a[sl], f[sl])[1])
            for leg, sign in ((0, -1), (1, 1)):
                k = 0 if region == "closed" else 1 + leg
                block = regular[k * size : (k + 1) * size].reshape(degree + 1, width, -1)
                q = np.einsum("ivm,mki->ivk", flux, legval(t, block))
                if region == "closed":
                    q += (flux[:, :, : len(log)] @ log) * (2 * np.log(np.cos(a[sl])))[
                        :, None, None
                    ]
                q *= (sign * weight)[:, None, None]
                points.append(x[:, leg])
                vectors.append(
                    np.cross(tangent[:, leg], x[:, leg] / r)[:, :, None] * q.reshape(len(x), 1, -1)
                )
    sheet = tube_sheet_geometry(g["cap"])
    F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    labels = np.column_stack(
        (np.zeros_like(v), v, np.full_like(v, np.sqrt((OUTER - r) / (OUTER - INNER))))
    )
    x, tangent = tube_curve(g["cap"], labels)
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, m)
    for leg, sign in ((0, -1), (1, 1)):
        q = (profile @ regular[3 * size + leg * width : 3 * size + (leg + 1) * width]) * (
            sign * dv * F / abs(tube_radius("cap", 0, labels[:, 2])[1])
        )[:, None]
        points.append(x[:, leg])
        vectors.append(np.cross(tangent[:, leg], x[:, leg] / r)[:, :, None] * q[:, None, :])
    ell = np.asarray(basis.n)
    return (
        schmidt_moments(basis, np.concatenate(points), np.concatenate(vectors), threads)
        * ((2 * ell + 1) / (4 * np.pi * r * r * ell * (ell + 1)))[:, None]
    )


def upper_scalar(h, g, rates, basis, order, nv, threads):
    """Observe the upper trace including its line source."""
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    Q = trial["upper_potential_coordinates"]
    first = lc + Q.shape[1]
    raw = Q @ rates[lc:first]
    tab = chart_quadrature(
        g, "upper", order=order, longitudes=nv, coordinate="endpoint_mu", radial_intervals=1
    )
    gradient = []
    for i in range(0, len(tab["points"]), 256):
        part = {k: v[i : i + 256] for k, v in tab.items()}
        gradient.append(upper_potential_traces(trial, g, part)[1] @ raw)
    moments = schmidt_moments(
        basis,
        tab["points"],
        np.concatenate(gradient) * (tab["weights"] / OUTER)[:, None, None],
        threads,
    )
    v = 2 * np.pi * np.arange(nv) / nv
    x, J = tube_jacobian(g["cap"], np.column_stack((np.zeros_like(v), v, np.zeros_like(v))))
    tangent = J[:, 1, 0] / np.linalg.norm(J[:, 1, 0], axis=1)[:, None]
    ratio = np.sum(J[:, 2, 1] * tangent, axis=1) / np.sum(
        J[:, 2, 1] * np.cross(tangent, x[:, 0] / OUTER), axis=1
    )
    sh = tube_sheet_geometry(g["cap"])
    F = (np.exp(1j * v[:, None] * sh["orders"]) @ sh["flux"]).real
    Q = h["coordinates"]
    amplitudes = (Q[-50:-25] - Q[-25:]) @ rates[first : first + Q.shape[1]]
    values = source_profile("sheet", np.full_like(v, OUTER), v, 0, 12) @ amplitudes
    moments += schmidt_moments(
        basis, x[:, 0], values * (2 * np.pi / nv * F * ratio)[:, None], threads
    )
    ell = np.asarray(basis.n)
    return moments * ((2 * ell + 1) / (4 * np.pi * ell * (ell + 1)))[:, None]


def poloidal_action(ell, x, weight, jdf, chi, trace):
    """Apply the radial Green matrices shared by each degree."""
    radius = OUTER - (OUTER - INNER) * x * x
    dr = 2 * (OUTER - INNER) * x * weight
    z, w = roots_legendre(max(64, len(x) + 12))
    interp = BarycentricInterpolator(x, np.eye(len(x)), rng=0)
    target = np.r_[x, 0.0]
    r = OUTER - (OUTER - INNER) * target**2
    kernel = []
    for lo, hi in ((np.zeros_like(target), target), (target, np.ones_like(target))):
        s = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] * z / 2
        ws = (OUTER - INNER) * (hi - lo)[:, None] * w
        kernel.append(((OUTER - (OUTER - INNER) * s * s) / r[:, None], ws, interp(s)))
    action = np.zeros((int(ell.max()) + 1, 4, jdf.shape[-1] - 1))
    for degree in np.unique(ell):
        modes = ell == degree
        N = degree * (degree + 1)
        src = (x[:, None, None] * jdf[:, modes, 1:]).reshape(len(x), -1)
        green = sum(
            np.einsum("rq,rqn->rn", ws * ratio**power, ip, optimize=True)
            for (ratio, ws, ip), power in zip(kernel, (1 - degree, degree + 2), strict=True)
        )
        particular = (-N / (2 * degree + 1) * (green @ src)).reshape(len(r), -1, jdf.shape[-1] - 1)
        reg = degree / radius * (radius / OUTER) ** degree
        low = -N / ((2 * degree + 1) * radius) * (INNER / radius) ** (
            degree + 1
        ) - reg * degree / (2 * degree + 1) * (INNER / OUTER) ** (degree + 1)
        test = jdf[:, modes, 0] * (-dr * radius**3 * 4 * np.pi / (2 * degree + 1))[:, None]
        action[degree, 0] = np.einsum("rk,rkf->f", test, particular[:-1])
        action[degree, 1] = (reg @ test) @ (OUTER * particular[-1] / (degree + 1))
        action[degree, 2] = (low @ test) @ chi[modes]
        action[degree, 3] = (reg @ test) @ trace[modes]
    return action * (MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2)


def main():
    """Inspect convergence of each physical poloidal contribution."""
    import ducc0

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("history", "projection", "lower-fields", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=4,
        required=True,
        metavar=("DEGREE", "RADII", "ANGLE", "LONGITUDE"),
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report.")
    pr = {}
    hist, hr = read_arrays(args.history, pr)
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        raise ValueError("Different trial.")
    times = [5, 20]
    ix = [hist["times"].tolist().index(t) for t in times]
    rates = hist["rate"][ix].T
    q, definition = circuit_coordinates(
        h,
        g,
        projection=args.projection,
        history_sha256=hr["sha256"],
        reference=(hr["options"]["reference"], parent["sha256"]),
    )
    coords, log = saved_current_coordinates(h)
    test = np.pad(q, (0, coords.shape[1] - len(q)))
    amp = np.column_stack((test, rates[-len(test) :]))
    regular, log = coords @ amp, log @ amp
    L, nr, no, nv = args.rule
    basis = SHBasis(L, L)
    ell = np.asarray(basis.n, dtype=int)
    lower, lr = read_arrays(args.lower_fields, pr)
    if lr["history_sha256"] != hr["sha256"] or lr["times"] != times:
        raise ValueError("Mismatched lower sources.")
    chi = (
        schmidt_moments(basis, lower["x"], lower["q"], args.threads)
        * ((2 * ell + 1) / (4 * np.pi * ell * (ell + 1)))[:, None]
    )
    del lower
    trace = upper_scalar(h, g, rates, basis, no, nv, args.threads)
    x, w = roots_legendre(nr)
    x, w = (1 + x) / 2, w / 2
    shells = []
    for i, t in enumerate(x):
        shells.append(
            shell_df(
                g,
                basis,
                OUTER - (OUTER - INNER) * t * t,
                regular,
                log,
                int(h["current_degree"]),
                int(h["current_longitude_degree"]),
                no,
                nv,
                args.threads,
            )
        )
        if (i + 1) % 8 == 0:
            print("Poloidal shell", i + 1, "of", nr, flush=True)
    action = poloidal_action(ell, x, w, np.array(shells), chi, trace)
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                test=definition,
                times=times,
                rule=args.rule,
                ducc_version=ducc0.__version__,
                components=[
                    "particular",
                    "upper current image",
                    "lower plus reflection",
                    "upper total trace",
                ],
                action_by_degree_V=action.tolist(),
                provenance=pr,
                executed_source=Path(__file__).read_text(),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(action.sum(axis=(0, 1)), flush=True)


if __name__ == "__main__":
    main()
