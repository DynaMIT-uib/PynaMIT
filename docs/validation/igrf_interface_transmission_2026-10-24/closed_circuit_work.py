"""Independent magnetic and electric work of a resolved FAC circuit.

The test has only closed regular FACs, a curl-free sheet return and
zero upper tangential field. For this test integration by parts gives

    int_(ball+gap) b_test . bdot = int_gap j_test . A_dot .

Use A_r=r²*j_r/[l(l+1)] and A_df=-r*Br/[l(l+1)] in audit units.
The lower test sheet is a gradient, orthogonal to the solenoidal
tangential A; the upper integration-by-parts term vanishes. Check
the identity by integrating the total magnetic fields themselves,
including the regular lower ball. Electrically integrate K_test.E on
the entire sheet. Neither observed term reads H or D. This probes
one smooth representable circuit, not a longitude line or all FACs.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from magnetic_energy import free_potential_harmonics
from magnetic_fields import read_arrays
from numpy.polynomial import Legendre, Polynomial
from potential_source_energy import lifting_sources
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density, endpoint_sources
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import drive_amplitude, source_profile
from scripts.tools.check_igrf_source_solve import boundary_electric, spherical_arrays
from scripts.tools.check_igrf_spectral_energy import (
    potential_source_moments,
    shell_current_moments,
)
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry
from steady_check import INNER, OUTER, igrf_snapshot, read_steady
from volume_sources import saved_current_coordinates


def circuit_coordinates(
    h, geometry, longitude=0.7, *, projection=None, history_sha256=None, reference=None
):
    """Flux-balanced radial lobes with a cos^8 longitude envelope.

    t=(u-a)/(R-a), alpha = t^4(1-t)^2(t-c) cos^8((v-v0)/2).
    Choose c from conserved tube flux, not voltages or the ODE.
    Normalize the positive lobe to one unit of current on a leg.
    Degree 7 / Fourier order 4 is exact in the saved degree 7 space.
    For a saved apex-width projection use its regular radial shape
    unchanged and a unit-integral, nonnegative Fejer longitude window.
    """
    if projection is not None:
        content = projection.read_bytes()
        report = json.loads(content)
        if report["history_sha256"] != history_sha256:
            # Reuse spatial coefficients on the identical trial.
            # Rates always come from the history under test.
            if reference is None or report["input_sha256"].get(str(reference[0])) != reference[1]:
                raise ValueError(
                    "Use the same trajectory or exactly the same verified reference trial."
                )
        (probe,) = [r for r in report["profiles"] if r["profile"] == "beta" and r["scale"] == 1]
        radial = np.asarray(probe["regular_polynomial"]["radial_coefficients"])
        longitude = report["longitude"]
        m = int(h["current_longitude_degree"])
        if len(radial) != report["closed_degree"] + 1 or m != report["closed_longitude_order"]:
            raise ValueError("Different closed current space.")
        k = np.arange(1, m + 1)
        phase = np.column_stack((np.cos(k * longitude), np.sin(k * longitude)))
        coefficients = 2 * (1 - k / (m + 1))[:, None] * phase
        fourier = np.r_[1, coefficients.ravel()] / (2 * np.pi)
        q = regular_closed_coordinates(h, radial, fourier)
        # Measure the actual one-leg currents. The radial fit was
        # balanced at v0, not at every longitude in IGRF. Do not refit.
        poly = Legendre(radial)
        roots = poly.roots()
        real = roots[np.isreal(roots)].real
        breaks = np.sort(real[abs(real) < 1])
        knots = np.r_[0, np.arcsin(np.sqrt((1 + breaks) / 2)), np.pi / 2]
        v = 2 * np.pi * np.arange(192) / 192
        window = (1 + 2 * np.cos((v - longitude)[:, None] * k) @ (1 - k / (m + 1))) / (2 * np.pi)
        z, w = roots_legendre(32)
        currents = np.zeros(2)
        for left, right in zip(knots[:-1], knots[1:], strict=True):
            a = (left + right + (right - left) * z[:, None]) / 2
            F = current_flux_density(
                geometry["closed"]["boundaries"][INNER],
                a,
                v,
                radial_degree=0,
                longitude_degree=0,
                cap_profile="grazing",
            ).reshape(len(z), len(v))
            alpha = poly(2 * np.sin(a) ** 2 - 1) * window
            charge = (right - left) / 2 * w[:, None] * (2 * np.pi / len(v)) * F * alpha
            currents += [np.maximum(charge, 0).sum(), np.minimum(charge, 0).sum()]
        return q, dict(
            radial_legendre=radial.tolist(),
            fejer_order=m,
            longitude=longitude,
            forward_flux=currents[0],
            return_flux=currents[1],
            net_per_leg=currents.sum(),
            projection_sha256=hashlib.sha256(content).hexdigest(),
        )
    z, w = roots_legendre(64)
    v = 2 * np.pi * np.arange(128) / 128
    window = np.cos((v - longitude) / 2) ** 8

    def measure(lo, hi):
        a = (lo + hi + (hi - lo) * z[:, None]) / 2
        t = np.sin(a) ** 2
        flux = current_flux_density(
            geometry["closed"]["boundaries"][INNER],
            a,
            v,
            radial_degree=0,
            longitude_degree=0,
            cap_profile="grazing",
        ).reshape(len(z), len(v))
        weight = (
            w[:, None]
            * (hi - lo)
            / 2
            * (2 * np.pi / len(v))
            * flux
            * (t**4 * (1 - t) ** 2)
            * window
        )
        return t, weight

    t, weight = measure(0, np.pi / 2)
    c = np.sum(weight * t) / np.sum(weight)
    split = np.arcsin(np.sqrt(c))
    t, weight = measure(split, np.pi / 2)
    forward = np.sum(weight * (t - c))
    t, weight = measure(0, split)
    return_flux = np.sum(weight * (t - c)) / forward
    t = Polynomial([0.5, 0.5])
    radial = (t**4 * (1 - t) ** 2 * (t - c) / forward).convert(kind=Legendre).coef
    m = int(h["current_longitude_degree"])
    width = 2 * m + 1
    # cos^8(v/2) = (35+56 cos(v)+28 cos(2v)+8 cos(3v)+cos(4v))/128
    fourier = np.zeros(width)
    fourier[0] = 35 / 128
    for k, a in enumerate((56, 28, 8, 1), 1):
        fourier[2 * k - 1 : 2 * k + 1] = (
            a / 128 * np.array([np.cos(k * longitude), np.sin(k * longitude)])
        )
    return regular_closed_coordinates(h, radial, fourier), dict(
        c=float(c),
        forward_flux=1.0,
        return_flux=float(return_flux),
        normalizer=float(forward),
        longitude=longitude,
    )


def regular_closed_coordinates(h, radial, fourier):
    """Embed a physical product FAC without cap, sheet or tied loads."""
    Q = h["current_amplitudes"]
    target = np.zeros(len(Q))
    target[: len(radial) * len(fourier)] = (radial[:, None] * fourier).ravel()
    coord = np.zeros(Q.shape[1])
    # The net-current QR mixes only the constant closed row with
    # other families. Its normalized row is the pure monopole dual.
    q = Q[0]
    coord += target[0] * q / (q @ q)
    for k in np.flatnonzero(target[1:]) + 1:
        (j,) = np.flatnonzero(Q[k])
        coord[j] += target[k] / Q[k, j]
    np.testing.assert_allclose(Q @ coord, target, atol=2e-13 * max(abs(target)), rtol=2e-13)
    base = h["coordinates"].shape[1]
    np.testing.assert_allclose(h["lifting"] @ coord[:base], 0, atol=2e-13 * max(abs(target)))
    return coord


def source_moments(basis, points, charges):
    """Analyze signed source measures, without a surface field fit."""
    result = np.zeros((basis.coefficient_count, charges.shape[-1]))
    for i in range(0, len(points), 256):
        part = slice(i, i + 256)
        Y = spherical_arrays(points[part], basis, include_gradient=False)[2]
        result += Y.T @ charges[part]
    return result


def lower_cf_scalar(geometry, basis, regular, log, P, M, order, nlon):
    """-Delta_S psi=j_r including both sheet line measures."""
    z, w = roots_legendre(order)
    s = (z + 1) / 2
    v = 2 * np.pi * np.arange(nlon) / nlon
    width = 2 * M + 1
    size = (P + 1) * width
    result = np.zeros((basis.coefficient_count, regular.shape[1]))
    for region in ("closed", "cap"):
        a, wa = (
            (np.pi / 2 * s * (2 - s), np.pi * (1 - s) * w / 2)
            if region == "closed"
            else (np.pi / 2 * s, np.pi * w / 4)
        )
        a, vv = np.broadcast_arrays(a[:, None], v)
        geom = geometry[region]["boundaries"][INNER]
        # Separate the radial polynomial before forming current fields.
        x, flux = endpoint_sources(
            geom, a, vv, radial_degree=P, longitude_degree=M, cap_profile="grazing"
        )
        for leg in (0, 1):
            k = 0 if region == "closed" else 1 + leg
            q = flux[:, leg] @ regular[k * size : (k + 1) * size]
            if region == "closed":
                _, extra = endpoint_sources(
                    geom,
                    a,
                    vv,
                    radial_degree=0,
                    longitude_degree=(len(log) - 1) // 2,
                    cap_profile="grazing",
                    closed_profile="logarithmic",
                )
                q += extra[:, leg] @ log
            q *= np.repeat(wa * 2 * np.pi / nlon, nlon)[:, None]
            result += source_moments(basis, x[:, leg], q)
    labels = np.column_stack((np.zeros_like(v), v, np.ones_like(v)))
    x, _ = tube_jacobian(geometry["cap"], labels)
    sheet = tube_sheet_geometry(geometry["cap"])
    F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    profile = source_profile("sheet", np.full_like(v, OUTER), v, 0, M)
    for leg in (0, 1):
        q = (profile @ regular[3 * size + leg * width : 3 * size + (leg + 1) * width]) * (
            (1, -1)[leg] * F * 2 * np.pi / nlon
        )[:, None]
        result += source_moments(basis, x[:, leg], q)
    ell = np.asarray(basis.n)
    return result * ((2 * ell + 1) / (4 * np.pi * ell * (ell + 1)))[:, None]


def magnetic_pairings(ell, x, w, moments, chi, upper_total):
    """Compute source action and volume pairing from fresh shells.

    x=sqrt((R-r)/(R-a)) runs from 0 to 1. Interpolate x*jdf on
    these open Gauss nodes and integrate the radial Green kernel on
    either side of its kink. No saved radial interpolant is reused.
    Columns: circuit, then the magnetic rates tested against it.
    """
    span = OUTER - INNER
    r = OUTER - span * x**2
    norm = 4 * np.pi / (2 * ell + 1)
    N = ell * (ell + 1)
    interp = BarycentricInterpolator(x, np.eye(len(x)), rng=0)
    z, wg = roots_legendre(max(48, len(x) + 8))
    g = x[:, None, None] * moments[:, 2]
    free = []
    for t in np.r_[x, 1.0, 0.0]:
        ri = OUTER - span * t * t
        parts = []
        for lo, hi, p in ((0, t, 1 - ell), (t, 1, ell + 2)):
            s = (lo + hi + (hi - lo) * z) / 2
            kernel = (2 * span * (hi - lo) / 2 * wg)[:, None] * (
                (OUTER - span * s[:, None] ** 2) / ri
            ) ** p
            parts.append(
                -np.einsum(
                    "mk,mkf->kf", kernel, np.einsum("mr,rkf->mkf", interp(s), g, optimize=True)
                )
                / (2 * ell[:, None] + 1)
            )
        reg, irr = parts
        free.append(
            np.stack((N[:, None] * (reg + irr), (ell + 1)[:, None] * reg - ell[:, None] * irr))
        )
    upper = upper_total - OUTER * free[-1][1]
    B = np.array(
        [
            val + potential_modes(ell, ri, chi, upper)[:2]
            for val, ri in zip(free, np.r_[r, INNER, OUTER], strict=True)
        ]
    )
    dr = 2 * span * x * w
    jr = moments[:, 0]
    tor = np.einsum("r,k,rk,rkf->f", dr * r**4, norm / N, jr[:, :, 0], jr[:, :, 1:])
    pol = -np.einsum("r,k,rk,rkf->f", dr * r**3, norm, moments[:, 2, :, 0], B[:-2, 0, :, 1:])
    ball = np.einsum("k,k,kf->f", INNER**3 * norm / ell, B[-2, 0, :, 0], B[-2, 0, :, 1:])
    gap_pol = np.einsum("r,k,rk,rkf->f", dr * r * r, norm, B[:-2, 0, :, 0], B[:-2, 0, :, 1:])
    gap_pol += np.einsum("r,k,rk,rkf->f", dr * r * r, norm * N, B[:-2, 1, :, 0], B[:-2, 1, :, 1:])
    return dict(
        toroidal=tor,
        poloidal_action=pol,
        poloidal_gap=gap_pol,
        ball=ball,
        source_action=tor + pol,
        volume=tor + gap_pol + ball,
    )


def electric_pairing(basis, psi, chi, nlat, nlon):
    """Pedersen/Hall work of the full state on the test sheet."""
    mu, w = roots_legendre(nlat)
    lon = 2 * np.pi * np.arange(nlon) / nlon
    mu, lon = np.broadcast_arrays(mu[:, None], lon)
    n = np.stack(
        (np.sqrt(1 - mu**2) * np.cos(lon), np.sqrt(1 - mu**2) * np.sin(lon), mu), axis=-1
    ).reshape(-1, 3)
    weights = np.repeat(w, nlon) * 2 * np.pi * INNER**2 / nlon
    field = igrf_snapshot()
    result = np.zeros(psi.shape[1] - 1)
    for start in range(0, len(n), 128):
        part = slice(start, start + 128)
        points = INNER * n[part]
        G = spherical_arrays(points, basis)[3] / INNER
        K = G @ psi + np.cross(n[part, :, None], G @ chi, axis=1)
        _, E, drive = boundary_electric(field, points, K[:, :, 1:], sheet_current=K[:, :, 1:])
        np.testing.assert_array_equal(drive, 0)
        result += np.einsum("pc,pcf,p->f", K[:, :, 0], E, weights[part])
    return result


def main():
    """Evaluate both physical terms before comparing the matrix row."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--projection", type=Path, help="Broadest regular profile from the apex-width report."
    )
    parser.add_argument(
        "--rule",
        nargs=4,
        type=int,
        metavar=("DEGREE", "RADII", "ANGLE", "LONGITUDE"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cutoffs", type=int, nargs="*", default=[])
    parser.add_argument(
        "--min-degree",
        type=int,
        default=1,
        help="Disjoint magnetic-only increment when greater than one.",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.rule) < 2
        or not 1 <= args.min_degree <= args.rule[0]
        or args.workers < 1
    ):
        parser.error("Use a fresh report and positive quadrature orders.")
    provenance = {}
    history, hr = read_arrays(args.history, provenance)
    ref, ep = (Path(hr["options"][k]) for k in ("reference", "energy"))
    h, geo, parent = read_steady(ref)
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Different current trial.")
    trial = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
    lc = int(trial["upper_interface_start"])
    first = lc + trial["upper_potential_coordinates"].shape[-1]
    p, m = int(h["current_degree"]), int(h["current_longitude_degree"])
    coords, logmap = saved_current_coordinates(h)
    q, definition = circuit_coordinates(
        h,
        geo,
        projection=args.projection,
        history_sha256=hr["sha256"],
        reference=(hr["options"]["reference"], parent["sha256"]),
    )
    test = np.zeros(len(h["steady"]))
    test[first : first + len(q)] = q
    ix = [history["times"].tolist().index(t) for t in (5, 20)]
    # The three columns of each batch have the same scientific meaning.
    rates = np.column_stack((test, history["rate"][ix].T))
    states = np.column_stack((test, history["state"][ix].T))
    increment = args.min_degree > 1
    both = rates if increment else np.column_stack((states, rates[:, 1:]))
    degree, nr, angle, nlon = args.rule
    basis = SHBasis(degree, degree, min_degree=args.min_degree, legendre_method="scipy")
    ell = np.asarray(basis.n)
    factor = (2 * ell + 1) / (4 * np.pi * ell * (ell + 1))
    field = igrf_snapshot()
    chi = free_potential_harmonics(
        trial,
        geo,
        basis,
        lower=True,
        order=max(12, angle // 2),
        longitudes=nlon,
        amplitudes=both[:lc],
    )
    points, _, charges = lifting_sources(h, geo, field, both[first:], order=angle, longitudes=nlon)
    chi += factor[:, None] * source_moments(
        basis, points.reshape(-1, 3), charges.reshape(-1, both.shape[1])
    )
    upper = free_potential_harmonics(
        trial, geo, basis, lower=False, order=angle, longitudes=nlon, amplitudes=rates[lc:first]
    )
    _, shear = potential_source_moments(
        field, geo, basis, radial_degree=3, longitude_degree=12, order=angle, longitudes=nlon
    )
    Q = h["coordinates"]
    upper += (
        2
        * factor[:, None]
        * (shear @ ((Q[-50:-25] - Q[-25:]) @ rates[first : first + Q.shape[1]]))
    )
    if not increment:
        psi = lower_cf_scalar(
            geo, basis, coords @ states[first:], logmap @ states[first:], p, m, angle, nlon
        )
    rate_chi = chi if increment else chi[:, [0, 3, 4]]
    if any(k < args.min_degree or k > degree for k in args.cutoffs):
        parser.error("Every cutoff must be within the computed harmonic space.")
    x, w = roots_legendre(nr)
    x, w = (x + 1) / 2, w / 2
    current = coords @ rates[first:]
    log = logmap @ rates[first:]

    def sample(t):
        return shell_current_moments(
            geo,
            basis,
            OUTER - (OUTER - INNER) * t * t,
            radial_degree=p,
            longitude_degree=m,
            order=angle,
            longitudes=nlon,
            coordinates=current,
            closed_log_coordinates=log,
        )

    samples = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, s in enumerate(pool.map(sample, x)):
            samples.append(s)
            if (i + 1) % 4 == 0:
                print("Direct shells", i + 1, "of", nr, flush=True)
    samples = np.array(samples)
    with ep.open("rb") as f:
        provenance[str(ep)] = hashlib.file_digest(f, "sha256").hexdigest()
    if provenance[str(ep)] != hr["provenance"][str(ep)]:
        parser.error("Changed evolution energy.")
    with np.load(ep) as a:
        MH = (test @ a["H"]) @ rates[:, 1:]
    with np.load(ref) as a:
        DE = (test @ a["D"]) @ states[:, 1:] + (test @ a["f"]) * drive_amplitude(np.array([5, 20]))
    unit = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2
    checks = {}
    for cutoff in sorted(set([degree, *args.cutoffs])):
        keep = ell <= cutoff
        reduced = SHBasis(cutoff, cutoff, min_degree=args.min_degree, legendre_method="scipy")
        np.testing.assert_array_equal(np.asarray(basis.m)[keep], reduced.m)
        obs = magnetic_pairings(ell[keep], x, w, samples[:, :, keep], rate_chi[keep], upper[keep])
        if increment:
            out = {k: (v * unit).tolist() for k, v in obs.items()}
            checks[cutoff] = out
            continue
        E = electric_pairing(
            reduced, psi[keep], chi[keep, :3], max(48, 2 * cutoff + 4), max(96, 4 * cutoff + 8)
        )
        out = {
            k: (v * unit).tolist()
            for k, v in dict(
                **obs,
                electric=E,
                matrix_magnetic=MH,
                matrix_electric=DE,
                magnetic_difference=obs["source_action"] - MH,
                electric_difference=E - DE,
                direct_residual=E + obs["source_action"],
                matrix_residual=MH + DE,
            ).items()
        }
        checks[cutoff] = out
        print("Cutoff", cutoff, "independent residual (V):", out["direct_residual"], flush=True)
    provenance[str(ref)] = parent["sha256"]
    for fun in (
        main,
        shell_current_moments,
        boundary_electric,
        free_potential_harmonics,
        lifting_sources,
        potential_modes,
    ):
        path = Path(fun.__code__.co_filename)
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                times=[5, 20],
                rule=args.rule,
                band=[args.min_degree, degree],
                test=definition,
                volts_per_unit_test_current=out,
                cutoff_comparisons=checks,
                provenance=provenance,
                executed_source=Path(__file__).read_text(),
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(out, flush=True)


if __name__ == "__main__":
    main()
