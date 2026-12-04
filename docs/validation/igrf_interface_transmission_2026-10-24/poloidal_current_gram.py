"""Reciprocal poloidal energy in a disjoint harmonic band.

In one real Schmidt harmonic let A_l(r)=int_a^r (s/r)^(l+2) j_df(s) ds.
The free-space radial Green kernel is (rs)^(l+2) max(r,s)^(-2l-1).
Writing its last factor as R^(-2l-1) + int_max^R (2l+1)t^(-2l-2) dt
gives a volume Gram in r*A_l. The homogeneous upper image adds l/(l+1)
times the upper endpoint Gram. No measured trajectory enters the result.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from check_blas_concurrency import verify_worker_environment
from lower_work_fields import digest
from numpy.polynomial.legendre import legvander
from scipy.fft import fft
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse import csr_matrix
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_tube_field import tube_curve, tube_radius, tube_sheet_geometry
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def radial_energy_factor(ell, x, w):
    """Factor the radial energy of j_df, including its upper image."""
    span = OUTER - INNER
    y = np.r_[x, 0.0]
    r = OUTER - span * y * y
    z, wz = roots_legendre(max(64, len(x) + 12))
    s = (1 + y[:, None] + (1 - y[:, None]) * z) / 2
    kernel = span * (1 - y[:, None]) * wz * ((OUTER - span * s * s) / r[:, None]) ** (ell + 2)
    interp = BarycentricInterpolator(x, np.eye(len(x)), rng=0)
    # Interpolate x*jdf, which is finite at the turning point.
    A = np.einsum("rq,rqi->ri", kernel, interp(s)) * x
    norm = 4 * np.pi * ell * (ell + 1) / (2 * ell + 1) ** 2
    weight = np.r_[
        (2 * ell + 1) * (2 * span * x * w) * r[:-1] ** 2, (1 + ell / (ell + 1)) * OUTER**3
    ]
    return np.sqrt(norm * weight)[:, None] * A


def shell_geometry(g, r, degree, m, order, nv):
    """Tangent weights of the curved FAC and sheet measures."""
    z, w = roots_legendre(order)
    s, w = (z + 1) / 2, w / 2
    v = 2 * np.pi * np.arange(nv) / nv
    native_order = np.r_[0, np.repeat(np.arange(1, m + 1), 2)]
    rings = []

    def ring(x, J, weighted_flux, poly, envelope, source):
        n = x / r
        sin = np.hypot(n[..., 0], n[..., 1])
        phi = np.arctan2(n[..., 1], n[..., 0])
        east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
        rotated = np.cross(J, n) * weighted_flux[..., None]
        # Both derivatives below carry a factor 1/sin(theta).
        weight = np.stack([np.sum(rotated * u, axis=-1) / sin for u in (np.cross(east, n), east)])
        rings.append((n[..., 2], sin, phi, weight, poly, envelope, source))

    for region in ("closed", "cap", "sheet"):
        if region == "sheet":
            a = np.array([0.0])
            f = np.array([np.sqrt((OUTER - r) / (OUTER - INNER))])
            sh = tube_sheet_geometry(g["cap"])
            flux = (np.exp(1j * v[:, None] * sh["orders"]) @ sh["flux"]).real[None]
            wa = np.ones(1)
        elif region == "closed":
            eta = np.pi / 2 * s * (2 - s)
            gap = np.sqrt(OUTER - r)
            distance = np.sqrt(r - INNER + (gap * np.sin(eta)) ** 2)
            a = np.arctan2(distance, gap * np.cos(eta))
            f = gap * np.sin(eta) / distance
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
        chart = "closed" if region == "closed" else "cap"
        aa, vv, ff = np.broadcast_arrays(a[:, None], v, f[:, None])
        x, tangent = tube_curve(g[chart], np.column_stack((aa.ravel(), vv.ravel(), ff.ravel())))
        x = x.reshape(len(a), nv, 2, 3)
        tangent = tangent.reshape(len(a), nv, 2, 3)
        if region != "sheet":
            flux = current_flux_density(
                g[chart]["boundaries"][INNER],
                aa,
                vv,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
            ).reshape(aa.shape)
        measure = flux * (wa * 2 * np.pi / nv / abs(tube_radius(chart, a, f)[1]))[:, None]
        t = 2 * (np.sin(a) ** 2 if chart == "closed" else np.sin(a)) - 1
        poly = legvander(t, degree) if region != "sheet" else np.ones((1, 1))
        if region == "closed":
            poly = np.column_stack((poly, 2 * np.log(np.cos(a))))
        envelope = (
            np.cos(a[:, None]) ** native_order
            if region == "cap"
            else np.ones((1, len(native_order)))
        )
        for leg, sign in ((0, -1), (1, 1)):
            source = 0 if region == "closed" else (1 if region == "cap" else 3) + leg
            ring(x[:, :, leg], tangent[:, :, leg], sign * measure, poly, envelope, source)
    return rings


def order_moments(rings, r, lo, hi, k, m, embeddings):
    """Evaluate FAC moments of geographic order k (cosine then sine).

    Evaluate harmonics in geographic coordinates. The FFT integrates
    source longitude on the traced ring, not geographic longitude.
    Contracting the radial polynomials gives every saved FAC profile.
    """
    degrees = np.arange(max(k, lo), hi + 1)
    values = np.zeros((len(degrees), 1 + int(k > 0), embeddings[0].shape[1]))
    for cost, sint, phi, W, poly, envelope, source in rings:
        # No Condon-Shortley phase: Schmidt P_11=sin(theta).
        diag = (
            np.prod(np.sqrt((2 * np.arange(2, k + 1) - 1) / (2 * np.arange(2, k + 1))))
            if k > 1
            else 1.0
        )
        cur = diag * sint**k
        prev = np.zeros_like(cur)
        phase = np.exp(1j * k * phi)
        # Keep one harmonic work array instead of a list plus its copy.
        angular = np.empty((len(degrees), *cost.shape), dtype=complex)
        for ell in range(k, hi + 1):
            back = np.sqrt(ell**2 - k**2)
            if ell >= lo:
                angular[ell - degrees[0]] = phase * (
                    (ell * cost * cur - back * prev) * W[0] + (1j * k) * cur * W[1]
                )
            forward = np.sqrt((ell + 1) ** 2 - k**2)
            prev, cur = cur, ((2 * ell + 1) * cost * cur - back * prev) / forward
        coeff = fft(angular, axis=-1)
        # Unnormalized longitude sums against real source cos/sin.
        native = np.empty((*coeff.shape[:2], 2 * m + 1), complex)
        native[:, :, 0] = coeff[:, :, 0]
        if m:
            plus, minus = coeff[:, :, 1 : m + 1], coeff[:, :, -1 : -m - 1 : -1]
            native[:, :, 1::2] = (plus + minus) / 2
            native[:, :, 2::2] = (minus - plus) / (2j)
        raw = np.einsum("ad,lam->ldm", poly, native * envelope, optimize=True)
        flat = raw.reshape(len(degrees), -1)
        values[:, 0] += embeddings[source].T.dot(flat.real.T).T
        if k:
            values[:, 1] += embeddings[source].T.dot(flat.imag.T).T
    scale = (2 * degrees + 1) / (4 * np.pi * r * r * degrees * (degrees + 1))
    return scale[:, None, None] * values


def source_embeddings(regular, log, degree, m):
    """Map saved coordinates to the five physical current families."""
    width = 2 * m + 1
    size = (degree + 1) * width
    closed_log = np.zeros((width, regular.shape[1]))
    if log is not None:
        closed_log[: len(log)] = log
    return [
        csr_matrix(a)
        for a in (
            np.vstack((regular[:size], closed_log)),
            regular[size : 2 * size],
            regular[2 * size : 3 * size],
            regular[3 * size : 3 * size + width],
            regular[3 * size + width :],
        )
    ]


def main():
    """Integrate all current pairs one azimuthal order at a time."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--rule",
        nargs=5,
        type=int,
        metavar=("MIN_DEGREE", "MAX_DEGREE", "RADII", "ANGLES", "LONGITUDES"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent radial shells; the harmonic sum stays in order.",
    )
    args = parser.parse_args()
    thread_environment = verify_worker_environment(args.workers)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Use a fresh output.")
    lo, hi, nr, order, nv = args.rule
    h, g, parent = read_steady(args.reference)
    P, M = int(h["current_degree"]), int(h["current_longitude_degree"])
    if not 1 <= lo <= hi or nv <= 2 * M or min(nr, order) < 2 or args.workers < 1:
        parser.error("Invalid band or underresolved native longitude rule.")
    regular, log = saved_current_coordinates(h)
    embed = source_embeddings(regular, log, P, M)
    paths = [
        Path(__file__),
        Path(__file__).with_name("steady_check.py"),
        Path(__file__).with_name("volume_sources.py"),
        *(
            Path("scripts/tools") / (s + ".py")
            for s in ("check_igrf_loaded", "check_igrf_tube_field", "check_igrf_boundary_field")
        ),
        Path("experiments/igrf/boundary_checks.py"),
        Path("experiments/igrf/boundary_geometry.py"),
        Path("experiments/igrf/scalar_sources.py"),
        Path("experiments/igrf/spectral_energy.py"),
    ]
    manifest = dict(
        reference_sha256=parent["sha256"],
        geometry_sha256=parent["provenance"][parent["geometry"]],
        rule=args.rule,
        provenance={str(p): digest(p) for p in paths},
    )
    name = args.output.with_suffix(".partial.npz")
    if name.exists():
        with np.load(name) as part:
            if json.loads(str(part["manifest"])) != manifest:
                parser.error("Checkpoint inputs changed.")
            gram, start = part["gram"], int(part["next_order"])
    else:
        gram = np.zeros((regular.shape[1],) * 2)
        start = 0
    x, w = roots_legendre(nr)
    x, w = (1 + x) / 2, w / 2
    radii = OUTER - (OUTER - INNER) * x**2
    radial = {ell: radial_energy_factor(ell, x, w) for ell in range(lo, hi + 1)}
    shells = []
    for i, r in enumerate(radii):
        shells.append(shell_geometry(g, r, P, M, order, nv))
        if (i + 1) % 8 == 0 or i + 1 == len(radii):
            print("Prepared current shell", i + 1, "of", len(radii), flush=True)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in range(start, hi + 1):
            moments = partial(order_moments, lo=lo, hi=hi, k=k, m=M, embeddings=embed)
            j = np.array(list(pool.map(moments, shells, radii)))
            # Pair the radial primitives for every current including
            # their mutual energies, not just the diagonal.
            features = []
            for i, ell in enumerate(range(max(k, lo), hi + 1)):
                block = j[:, i]
                features.append((radial[ell] @ block.reshape(nr, -1)).reshape(-1, gram.shape[0]))
            F = np.concatenate(features)
            gram += F.T @ F
            if k % 4 == 3 or k == hi:
                pending = name.with_suffix(".pending.npz")
                np.savez(pending, gram=gram, next_order=k + 1, manifest=json.dumps(manifest))
                pending.replace(name)
                print(
                    "Poloidal order",
                    k,
                    "of",
                    hi,
                    "seconds",
                    round(perf_counter() - started, 1),
                    flush=True,
                )
    np.savez_compressed(args.output, current_with_image=gram)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                manifest,
                sha256=digest(args.output),
                scope=__doc__,
                current_count=len(gram),
                workers=args.workers,
                thread_environment=thread_environment,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
