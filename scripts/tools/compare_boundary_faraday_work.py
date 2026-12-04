"""Compare local Faraday with the corresponding full scalar work rows.

On either sphere use a positive, band-limited spherical window h. Its
physical voltage is integral h (dBr/dt + curl_S E) dS: the magnetic
and electric coefficients come from independent field observations.
As a variation of the free magnetic scalar, the same h tests the
negative of this voltage in H xdot + W x + f. Compare each signed
term, not just their sum. Neither side sets the other to zero.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.surface_scalar import fourier, splines
from kompe import SHBasis
from numpy.polynomial.legendre import legvander
from scipy.linalg import solve
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import map_upper_area, observation_knots, patch_area
from scripts.tools.observe_coupled_fields import CHARTS, UPPER_CHARTS

# isort: split
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_source_solve import spherical_arrays
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_curve_grid


def spherical_windows(cosine, orders):
    """Peak-normalized Fejér-squared windows, degrees 2*(m-1)."""
    half_angle = np.arccos(np.clip(cosine, -1, 1))[..., None] / (2 * np.pi)
    return (np.sinc(half_angle * orders) / np.sinc(half_angle)) ** 4


def window_moments(centres, orders, basis):
    """Integrate each window times each Schmidt harmonic exactly."""
    maximum = 2 * (max(orders) - 1)
    if maximum > basis.max_degree:
        raise ValueError("The magnetic observer does not resolve the test window.")
    # Funk–Hecke: 2 pi Y_lm(centre) integral h(mu) P_l(mu) dmu.
    z, w = roots_legendre(maximum + 1)
    transform = 2 * np.pi * legvander(z, maximum).T @ (w[:, None] * spherical_windows(z, orders))
    ell = np.asarray(basis.n)
    multiplier = np.zeros((len(orders), len(ell)))
    for i, m in enumerate(orders):
        take = ell <= 2 * (m - 1)
        multiplier[i, take] = transform[ell[take], i]
    Y = spherical_arrays(centres, basis, include_gradient=False)[2]
    return (Y[:, None] * multiplier).reshape(-1, len(ell))


def native_window_coordinates(geometry, rule, values_on_sphere, *, upper, longitudes):
    """Interpolate the same physical windows in the native scalar space.

    Return free coordinates in solver order. Check joins before using
    their single shared scalar; check interpolation off the fitting
    nodes. Removing the pole gauge does not change curl or normal flux
    on a closed, monopole-free sphere.
    """
    intervals, m, degree = rule
    if longitudes <= 2 * m:
        raise ValueError("The interpolation grid must resolve the native Fourier order.")
    spline = splines(intervals, degree)
    n = len(spline.c)
    q = np.array([spline.t[i + 1 : i + 1 + degree].mean() for i in range(n)])
    v = 2 * np.pi * np.arange(longitudes) / longitudes
    charts = UPPER_CHARTS if upper else CHARTS
    radius = OUTER if upper else INNER

    def physical(region, leg, q, v):
        if upper:
            angle = np.pi / 2 * q
        elif region == "cap":
            angle = 2 * np.arcsin(np.sqrt(q / 2))
        else:
            angle = np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
        x = tube_curve_grid(geometry[region], angle, v, [int(not upper)])[0][:, :, 0, leg]
        return values_on_sphere(x / radius).reshape(len(q), len(v), -1)

    parts = []
    for region, leg in charts:
        values = physical(region, leg, q, v)
        c = np.fft.rfft(values, axis=1)[:, : m + 1] / len(v)
        coeff = np.concatenate((c[:, :1].real, 2 * c[:, 1:].real, -2 * c[:, 1:].imag), axis=1)
        native = solve(spline(q), coeff.reshape(n, -1)).reshape(coeff.shape)
        parts.append(native[::-1] if leg == 1 else native)
    join = np.max(
        [np.abs(a[-1] - b[0]).max(axis=0) for a, b in zip(parts[:-1], parts[1:], strict=True)],
        axis=0,
    )
    joined = np.concatenate([parts[0], *(p[1:] for p in parts[1:])])
    pole = np.abs(joined[[0, -1], 1:]).max(axis=(0, 1))
    joined[[0, -1], 1:] = 0
    gauge = joined[0, 0].copy()
    joined[:, 0] -= gauge

    knots = np.unique(spline.t)
    check_q = knots[:-1] + 0.37 * np.diff(knots)
    check_v = 2 * np.pi * (np.arange(2 * m + 3) + 0.37) / (2 * m + 3)
    B, F = spline(check_q), fourier(check_v, m)[0]
    error = np.zeros(len(gauge))
    for i, (region, leg) in enumerate(charts):
        local = joined[i * (n - 1) : i * (n - 1) + n]
        if leg == 1:
            local = local[::-1]
        fitted = np.einsum("qn,nmk,vm->qvk", B, local, F, optimize=True) + gauge
        error = np.maximum(
            error, np.abs(fitted - physical(region, leg, check_q, check_v)).max(axis=(0, 1))
        )
    # All coefficients at the first pole and only nonconstant modes at
    # the last pole are fixed. This includes the scalar gauge once.
    width = 2 * m + 1
    free = joined.reshape(-1, len(gauge))[width : (len(joined) - 1) * width + 1]
    return free.T, dict(
        join_mode_max=join.tolist(), pole_mode_max=pole.tolist(), held_out_value_max=error.tolist()
    )


def main():
    """Compare physical and scalar work on both spheres."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faraday", nargs="+", type=Path, required=True)
    parser.add_argument("--orders", nargs="+", type=int, default=[8, 24, 40, 64])
    parser.add_argument("--patch-degrees", nargs="+", type=int)
    parser.add_argument("--longitudes", nargs="+", type=float, default=[0.7, 4.6])
    parser.add_argument("--fit-longitudes", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json" or min(args.orders) < 2:
        parser.error("Use a new JSON output and window orders of at least two.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return provenance[str(path)]

    def report(path):
        digest(path)
        return json.loads(path.read_text())

    def artifact(path):
        doc = report(path.with_suffix(".json"))
        if digest(path) != doc["sha256"]:
            raise ValueError(f"Changed numerical artifact: {path}")
        return doc

    orders = np.asarray(args.orders)
    paths = [p.with_suffix(".npz") for p in args.faraday]
    observers = [artifact(p) for p in paths]
    runs = [Path(r["options"]["trajectory"]) for r in observers]
    histories = [artifact(p) for p in runs]
    tr = histories[0]
    gp = Path(tr["geometry"])
    geometry_hash = digest(gp)
    geometry = load_tube_geometry(gp)
    for observer, hist in zip(observers, histories, strict=True):
        if (
            hist["sha256"] != observer["trajectory_sha256"]
            or hist["geometry"] != str(gp)
            or hist["provenance"][str(gp)] != geometry_hash
            or observer["provenance"][str(gp)] != geometry_hash
            or hist["options"] != tr["options"]
            or hist["units"] != tr["units"]
        ):
            raise ValueError("The observations and native scalar spaces must match.")
    degrees = np.asarray(args.patch_degrees or [], dtype=int)
    if np.any(degrees < 1):
        parser.error("Patch test degrees must be positive.")
    max_degree = max(2 * (max(orders) - 1), *degrees, 1)
    test_basis = SHBasis(int(max_degree), int(max_degree), legendre_method="scipy")
    ell_test = np.asarray(test_basis.n)
    tests, moments, fit, labels = [], [], [], []
    for upper in (False, True):
        name, radius = ("upper", OUTER) if upper else ("lower", INNER)
        directions, names = [], []
        for lon in args.longitudes:
            arcs = [("cap", 0.0), ("cap", 0.25)]
            if not upper:
                arcs.append(("closed", np.pi / 2 - 0.25))
            for region, angle in arcs:
                x = tube_curve_grid(geometry[region], [angle], [lon], [int(not upper)])[0][0, 0, 0]
                for leg in range(1 if upper and angle == 0 else 2):
                    directions.append(x[leg] / radius)
                    names.extend(
                        [
                            dict(
                                region=region,
                                leg=leg,
                                angle_rad=angle,
                                apex_longitude=lon,
                                window_order=int(m),
                            )
                            for m in orders
                        ]
                    )
        centres = np.array(directions)
        smooth = window_moments(centres, orders, test_basis)
        projected = []
        # Use the same oriented rectangular patches as the sharp-loop
        # observer. A cutoff changes the TEST, not the solved fields.
        if len(degrees):
            options = observers[0]["options"]
            if any(
                o["options"][k] != options[k]
                for o in observers
                for k in ("offsets", "longitude_width")
            ):
                raise ValueError("Patch observations must use identical edges.")
            offsets = np.sort(options["offsets"])
            bounds = OUTER + (
                offsets[offsets > 0][:2]
                if upper
                else np.array([max(offsets[offsets < 0]), min(offsets[offsets > 0])])
            )
            half = options["longitude_width"] / 2
            knots = observation_knots(tr["options"])
            for lon in args.longitudes:
                for leg in (0, 1):
                    tab, area = patch_area(
                        geometry, leg, bounds, (lon - half, lon + half), knots, order=48
                    )
                    if upper:
                        tab, area = map_upper_area(geometry, tab, area)
                    domega = np.einsum("pc,pc->p", area, tab["points"]) / radius**3
                    raw = source_pairings(
                        tab["points"], test_basis, domega[:, None], method="ducc"
                    )[:, 0]
                    projected.extend(raw * (ell_test <= d) for d in degrees)
                    names.extend(
                        dict(
                            leg=leg,
                            apex_longitude=lon,
                            apex_bounds=bounds.tolist(),
                            patch_degree=int(d),
                        )
                        for d in degrees
                    )
        physical_moments = np.vstack([smooth, *projected])
        moments.append(physical_moments)
        patch_coeff = (
            np.array(projected).T * ((2 * ell_test + 1) / (4 * np.pi))[:, None]
            if projected
            else None
        )

        def values_on_sphere(x, centres=centres, patch_coeff=patch_coeff):
            shape = x.shape[:-1]
            peak = spherical_windows(x @ centres.T, orders).reshape(*shape, -1)
            if patch_coeff is None:
                return peak
            patch = source_synthesis(
                x.reshape(-1, 3), test_basis, patch_coeff, method="ducc"
            ).reshape(*shape, -1)
            return np.concatenate((peak, patch), axis=-1)

        rule = tr["options"][name + "_scalar"]
        test, quality = native_window_coordinates(
            geometry, rule, values_on_sphere, upper=upper, longitudes=args.fit_longitudes
        )
        tests.append(test)
        fit.append(quality)
        labels.append(names)

    results = []
    for path, observer, run, hist in zip(paths, observers, runs, histories, strict=True):
        manifest = report(run.parent / "inputs.json")
        seed_path = Path(manifest["solve"]).with_suffix(".npz")
        seed_report = artifact(seed_path)
        if hist["provenance"][str(seed_path)] != seed_report["sha256"]:
            raise ValueError("Initial steady-state mismatch.")
        with np.load(seed_path) as s:
            scale, seed, steady_residual = s["scale"], s["state"], s["residual"]
        gamma = hist["controls"]["drive_scale"]
        with np.load(run) as s:
            times, nc = s["times"], len(s["amplitudes"])
            augmented = np.column_stack((s["state"] - gamma * seed[:, None], s["rate"]))
        np.testing.assert_array_equal(times, observer["times_s"])
        nt = len(times)
        slices = (slice(nc, nc + tests[0].shape[1]), slice(nc + tests[0].shape[1], None))
        # Recover the actual saved state and rate coordinates. Only V,
        # HV and WV are used; no inversion of H or time differencing.
        scaled = scale[:, None] * augmented
        rebuilt = np.zeros_like(scaled)
        mass = [np.zeros((len(T), nt)) for T in tests]
        work = [
            np.tile((gamma * (T @ steady_residual[sl]))[:, None], (1, nt))
            for T, sl in zip(tests, slices, strict=True)
        ]
        for j in range(1, hist["dimension"] + 1):
            dp = run.parent / f"direction-{j:03d}.npz"
            artifact(dp)
            with np.load(dp) as d:
                v = scale * d["V"]
                z = v @ scaled
                rebuilt += v[:, None] * z
                h, w = d["HV"], d["WV"]
            for i, (T, sl) in enumerate(zip(tests, slices, strict=True)):
                mass[i] += (T @ h[sl])[:, None] * z[nt:]
                work[i] += (T @ w[sl])[:, None] * z[:nt]
        error = np.linalg.norm(rebuilt - scaled, axis=0) / np.linalg.norm(scaled, axis=0)
        if np.max(error) > 1e-9:
            raise ArithmeticError("Stored directions do not reproduce the saved states and rates.")
        unit = hist["units"]["reference_radius_m"] ** 2 * hist["units"]["magnetic_scale_T"]
        group = []
        with np.load(path) as arrays:
            ell = arrays["weak_faraday_degrees"]
            basis = SHBasis(int(max(ell)), int(max(ell)), legendre_method="scipy")
            np.testing.assert_array_equal(basis.n, ell)
            np.testing.assert_array_equal(basis.m, arrays["weak_faraday_orders"])
            selected = ell <= max_degree
            np.testing.assert_array_equal(ell[selected], ell_test)
            np.testing.assert_array_equal(np.asarray(basis.m)[selected], test_basis.m)
            for i, radius in enumerate((INNER, OUTER)):
                pair = (unit * radius**2) * moments[i]
                q = max(observer["options"]["orders"])
                prefix = f"weak_faraday_q{q}_upper{i}"
                physical_b = pair @ arrays[prefix + "_normal_rate"][selected]
                physical_e = pair @ arrays[prefix + "_curl"][selected]
                tested_b, tested_e = -unit * mass[i], -unit * work[i]
                group.append(
                    dict(
                        physical_normal_flux_rate_V=physical_b.tolist(),
                        physical_electric_curl_V=physical_e.tolist(),
                        scalar_test_magnetic_V=tested_b.tolist(),
                        scalar_test_electric_V=tested_e.tolist(),
                        physical_faraday_V=(physical_b + physical_e).tolist(),
                        scalar_test_faraday_V=(tested_b + tested_e).tolist(),
                    )
                )
        results.append(
            dict(
                trajectory_sha256=hist["sha256"],
                observer_path=str(path),
                magnetic_degree=int(max(ell)),
                directions=hist["dimension"],
                times_s=times.tolist(),
                scaled_replay_relative=error.tolist(),
                boundaries=group,
            )
        )
    digest(Path(__file__))
    out = dict(
        scope="Physical full-sphere integrals on positive band-limited windows versus full native scalar work tested on their interpolants. Test sign is minus on both spheres: lower potential jump is +h, total upper potential variation is -h. All physical components come from saved independent observations, not from H or W. A window is not the sharp rectangular loop; compare like with like, track native interpolation and both signed terms separately.",
        boundary_order=["lower", "upper"],
        windows=labels,
        fit=fit,
        fit_longitudes=args.fit_longitudes,
        histories=results,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
