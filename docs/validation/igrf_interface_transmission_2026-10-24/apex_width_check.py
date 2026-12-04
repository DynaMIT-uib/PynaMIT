"""Radial width and representability of the matched-FAC Faraday test.

Lobes carry one unit of current per sign; their mean apex labels are
fixed. Compare the actual circuit to its flux-weighted radial
least-squares projection at the observed longitude. The projection
is a diagnostic, not an operation on the simulated FAC or trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from apex_line_work import CENTERS, LONGITUDE
from numpy.polynomial.legendre import legvander
from scipy.interpolate import CubicSpline
from scipy.linalg import eigvalsh
from scipy.special import betaln, expit, roots_legendre, xlog1py, xlogy
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import REFERENCE_RADIUS_M
from steady_check import INNER, OUTER, load_tube_geometry, tube_jacobian

GAP = OUTER - INNER
MEANS = (CENTERS - INNER) / GAP


def fejer(n):
    """Positive interpolatory weights in t on the nested open grid."""
    theta = np.arange(1, n) * np.pi / n
    odd = np.arange(1, n, 2)
    w = 2 / n * np.sin(theta) * (np.sin(theta[:, None] * odd) @ (1 / odd))
    return np.sin(theta / 2) ** 2, w


def flux_measure(geometry, t):
    """Conserved current per dt for unit alpha at fixed longitude."""
    a = np.arcsin(np.sqrt(t))
    flux = current_flux_density(
        geometry["closed"]["boundaries"][INNER],
        a,
        LONGITUDE,
        radial_degree=0,
        longitude_degree=0,
        cap_profile="bounded",
    )
    return flux[:, 0] / np.sin(2 * a)


def lobe_density(t, kind, scale):
    """Unit-current densities per dt, returned as low/high columns."""
    if kind == "cosine":
        h = scale / GAP
        z = (t[:, None] - MEANS) / h
        return np.where(abs(z) < 1, np.cos(np.pi * z / 2) ** 2 / h, 0)
    # A common concentration gives stochastically ordered lobes of
    # exactly the prescribed means, without trimming an open-line tail.
    k = scale / (1 - MEANS[1])
    a, b = k * MEANS, k * (1 - MEANS)
    return np.exp(xlogy(a - 1, t[:, None]) + xlog1py(b - 1, -t[:, None]) - betaln(a, b))


def radial_basis(t, degree, log):
    """Evaluate regular modes and the optional closed-side logarithm."""
    columns = legvander(2 * t - 1, degree)
    return np.column_stack((columns, np.log1p(-t))) if log else columns


def footprint_displacements(geometry, t, order=65):
    """Signed distance along each footprint meridian, in kilometres."""
    a = np.linspace(0, np.pi / 2, order)
    labels = np.column_stack((a, np.full_like(a, LONGITUDE), np.ones_like(a)))
    _, J = tube_jacobian(geometry["closed"], labels)
    length = CubicSpline(a, np.linalg.norm(J[:, 0], axis=-1), axis=0).antiderivative()
    return (
        REFERENCE_RADIUS_M
        / 1000
        * (length(np.arcsin(np.sqrt(t)))[:, None, :] - length(np.arcsin(np.sqrt(MEANS))))
    )


def projection(geometry, kind, scale, degree, log, order):
    """Best balanced radial FAC in L2 of conserved magnetic flux."""
    boundaries = np.r_[0, MEANS, 1]
    if kind == "cosine":
        boundaries = np.r_[boundaries, MEANS - scale / GAP, MEANS + scale / GAP]
    else:
        k = scale / (1 - MEANS[1])
        crossing = expit(
            np.diff(betaln(k * MEANS, k * (1 - MEANS))).item() / (k * np.diff(MEANS).item())
        )
        boundaries = np.r_[boundaries, crossing]
    edges = np.unique(np.sqrt(1 - boundaries))
    z, w = roots_legendre(order)
    s = ((edges[:-1] + edges[1:])[:, None] + np.diff(edges)[:, None] * z) / 2
    t = (1 - s**2).ravel()
    dt = (np.diff(edges)[:, None] * w * s).ravel()
    F = flux_measure(geometry, t)
    lobes = lobe_density(t, kind, scale)
    g = lobes[:, 1] - lobes[:, 0]
    mu = dt * F
    B = radial_basis(t, degree, log)
    mean = (mu @ B[:, 1:]) / mu.sum()
    centered = B[:, 1:] - mean
    # Project each positive lobe separately. The constant and linear
    # tests preserve its mass and centroid, not its positivity.
    c = np.linalg.lstsq(
        np.sqrt(mu)[:, None] * centered,
        np.sqrt(mu)[:, None] * (lobes / F[:, None] - 1 / mu.sum()),
        rcond=None,
    )[0]
    pair_coeff = np.vstack((1 / mu.sum() - mean @ c, c))
    coeff = pair_coeff[:, 1] - pair_coeff[:, 0]
    projected_lobes = F[:, None] * (B @ pair_coeff)
    err = np.sqrt(np.sum(mu * (g / F - B @ coeff) ** 2) / np.sum(dt * g**2 / F))
    mass = dt @ lobes
    np.testing.assert_allclose(mass, 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose((dt * t) @ lobes, MEANS, atol=1e-10, rtol=0)
    rms = GAP * np.sqrt(np.sum(dt[:, None] * lobes * (t[:, None] - MEANS) ** 2, axis=0))
    distance = footprint_displacements(geometry, t)
    return dict(
        relative_L2_error=err,
        active_current=dt @ np.maximum(g, 0),
        effective_negative_positive_centers=INNER
        + GAP
        * np.array(
            [
                (dt * t) @ np.maximum(-g, 0) / (dt @ np.maximum(-g, 0)),
                (dt * t) @ np.maximum(g, 0) / (dt @ np.maximum(g, 0)),
            ]
        ),
        radial_coefficients=coeff,
        rms_radius_reference_units=rms,
        rms_footprint_km=np.sqrt(np.einsum("i,ie,iel->el", dt, lobes, distance**2)),
        negative_current_in_projected_lobes=dt @ np.maximum(-projected_lobes, 0),
        projected_lobe_mass=dt @ projected_lobes,
        projected_lobe_mean_t=(dt * t) @ projected_lobes,
    )


def sample(rows, u):
    """Select observed lines without spatial interpolation."""
    points = np.array([r["apex_radius"] for r in rows])
    ids = np.array([np.argmin(abs(points - v)) for v in u])
    np.testing.assert_allclose(points[ids], u, atol=2e-15, rtol=0)
    return np.array(
        [[rows[i][k] for k in ("electric_V", "magnetic_V", "line_balance_V")] for i in ids]
    )


def projected_work(t, w, F, obs, degree, log, coeff):
    """Pair the representable part with the independently observed line.

    The exact signed source has zero net current. Remove a common
    potential zero and retain the quadrature mass as a diagnostic.
    """
    mu = w * F
    charges = mu * (radial_basis(t, degree, log) @ coeff)
    centered = obs - np.einsum("i,ikt->kt", mu, obs) / mu.sum()
    return np.einsum("i,ikt->kt", charges, centered), charges.sum()


def quantile_rms(weights, values):
    """RMS of low/high line pairs matched by cumulative current."""
    c = np.cumsum(weights, axis=0)
    c /= c[-1]
    edges = np.unique(np.r_[0, c.ravel(), 1])
    mid = (edges[:-1] + edges[1:]) / 2
    i, j = (np.searchsorted(x, mid) for x in c.T)
    return np.sqrt(np.diff(edges) @ ((values[j] - values[i]) ** 2))


def positive_centroid_limit(geometry, degree, order=128):
    """Find the sharp upper centroid of a nonnegative regular FAC."""
    # dt=2*sin(a)*cos(a) da; integrate the actual traced flux.
    z, w = roots_legendre(order)
    a = (z + 1) * np.pi / 4
    t = np.sin(a) ** 2
    mu = w * np.pi / 4 * np.sin(2 * a) * flux_measure(geometry, t)
    odd = degree % 2
    k = degree // 2 + 1
    P = legvander(2 * t - 1, k - 1)
    weighted = mu * t**odd
    interior = eigvalsh(P.T @ ((weighted * t)[:, None] * P), P.T @ (weighted[:, None] * P))
    # For odd degree append t=0 (Radau); even degree uses Gauss.
    # Either positive rule integrates t*alpha as well as alpha.
    nodes = np.r_[0, interior] if odd else interior
    weights = np.linalg.solve(
        legvander(2 * nodes - 1, len(nodes) - 1).T, mu @ legvander(2 * t - 1, len(nodes) - 1)
    )
    if np.any(weights <= 0):
        raise ArithmeticError("Nonpositive quadrature weight.")
    moments = legvander(2 * t - 1, degree + 1)
    np.testing.assert_allclose(
        weights @ legvander(2 * nodes - 1, degree + 1), mu @ moments, atol=1e-12, rtol=1e-12
    )
    # This degree-p nonnegative shape vanishes at all but the last node.
    alpha = t**odd * np.prod((t[:, None] - interior[:-1]) ** 2, axis=1)
    actual = (mu * t) @ alpha / (mu @ alpha)
    np.testing.assert_allclose(actual, nodes[-1], atol=2e-13, rtol=0)
    return dict(
        nodes_t=nodes,
        degree=degree,
        weights=weights,
        max_centroid_radius=INNER + GAP * actual,
        target_radius=CENTERS[1],
        shortfall_km=(MEANS[1] - actual) * GAP * REFERENCE_RADIUS_M / 1000,
    )


def positive_trial_control(geometry, certificate, rows, n):
    """Move only the unattainable centroid for a positive P7 control."""
    t, w = fejer(n)
    F = flux_measure(geometry, t)
    nodes = certificate["nodes_t"][1:]
    # Positive cardinal lobes have centroids at the Radau nodes.
    # Mix the two outer ones to preserve the original lower centroid.
    laws = np.column_stack(
        [
            t * np.prod((t[:, None] - np.delete(nodes, j)) ** 2, axis=1)
            for j in (len(nodes) - 2, len(nodes) - 1)
        ]
    )
    mass = w[:, None] * F[:, None] * laws
    mass /= mass.sum(axis=0)
    fraction = (nodes[-1] - MEANS[0]) / (nodes[-1] - nodes[-2])
    if not 0 <= fraction <= 1:
        raise ValueError("The compensating mixture would not be positive.")
    mass[:, 0] = fraction * mass[:, 0] + (1 - fraction) * mass[:, 1]
    obs = sample(rows, INNER + GAP * t)
    values = np.einsum("i,ikt->kt", mass[:, 1] - mass[:, 0], obs)
    return dict(
        centers=INNER + GAP * (t @ mass),
        electric_V=values[0],
        magnetic_V=values[1],
        signed_residual_V=values[2],
        individual_rms_V=quantile_rms(mass, obs[:, -1]),
        common_current_fraction=np.sum(mass.min(axis=1)),
        signed_V_per_surviving_unit=values[2] / (1 - np.sum(mass.min(axis=1))),
        inner_mixture_fraction=fraction,
    )


def assess(rows, geometry, degree, n, step, models):
    """Measure pencil, broadened and projected tests on one grid."""
    t, w = fejer(n)
    F = flux_measure(geometry, t)
    obs = sample(rows, INNER + GAP * t)
    result = []
    for (kind, scale), model in models.items():
        if kind == "cosine":
            count = round(2 * scale / step)
            offsets = np.linspace(-scale, scale, count + 1)
            pair = np.diff(np.stack([sample(rows, c + offsets) for c in CENTERS]), axis=0)[0]
            # Integrate the known lobe on every sampled interval. Even
            # the three-node control retains its prescribed variance.
            z, wz = roots_legendre(8)
            s = ((offsets[1:] + offsets[:-1])[:, None] + np.diff(offsets)[:, None] * z).ravel() / 2
            weights = (
                (np.diff(offsets)[:, None] * wz).ravel()
                / 2
                * np.cos(np.pi * s / (2 * scale)) ** 2
                / scale
            )
            sampled = CubicSpline(offsets, pair, axis=0)(s)
            measured = np.einsum("i,ikt->kt", weights, sampled)
            rms = np.sqrt(weights @ (sampled[:, -1] ** 2))
            mass = np.full(2, weights.sum())
            mean_radius = CENTERS
        else:
            weights = w[:, None] * lobe_density(t, kind, scale)
            mass = weights.sum(axis=0)
            weights /= mass
            measured = np.einsum("i,ikt->kt", weights[:, 1] - weights[:, 0], obs)
            mean_radius = INNER + GAP * (t @ weights)
            rms = quantile_rms(weights, obs[:, -1])
        np.testing.assert_allclose(measured[0] + measured[1], measured[2], atol=1e-12, rtol=0)
        fits = {}
        for log in (False, True):
            fit = model[log]
            work, net = projected_work(t, w, F, obs, degree, log, fit["radial_coefficients"])
            fits["polynomial_plus_log" if log else "regular_polynomial"] = dict(
                electric_V=work[0],
                magnetic_V=work[1],
                projected_residual_V=work[2],
                residual_outside_radial_span_V=measured[2] - work[2],
                quadrature_net_current=net,
            )
        result.append(
            dict(
                profile=kind,
                scale=scale,
                apex_rms_km=model[False]["rms_radius_reference_units"] * REFERENCE_RADIUS_M / 1000,
                electric_V=measured[0],
                magnetic_V=measured[1],
                signed_residual_V=measured[2],
                signed_V_per_surviving_unit=measured[2] / model[False]["active_current"],
                individual_rms_V=rms,
                raw_lobe_quadrature_mass=mass,
                mean_radius=mean_radius,
                projection=fits,
            )
        )
    return result


def main():
    """Compare the field rule, radial sampling and spatial fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--fine", type=Path, nargs="+", required=True)
    parser.add_argument("--pencil", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output.")
    source = {}
    merged = []
    metas = []
    for paths in (args.base, args.fine):
        rows = []
        hashes = set()
        for path in paths:
            buf = path.read_bytes()
            source[path.name] = hashlib.sha256(buf).hexdigest()
            d = json.loads(buf)
            meta = d["fields"]
            hashes.add(meta["sha256"])
            rows.extend(d["rows"])
        if len(hashes) != 1 or len({r["apex_radius"] for r in rows}) != len(rows):
            parser.error("Mixed or duplicated samples.")
        metas.append(meta)
        merged.append(rows)
    old = json.loads(args.pencil.read_bytes())
    source[args.pencil.name] = hashlib.sha256(args.pencil.read_bytes()).hexdigest()
    base, fine = metas
    if (
        base["history_sha256"] != fine["history_sha256"]
        or old["history_sha256"] != base["history_sha256"]
        or base["refined"]
        or not fine["refined"]
    ):
        parser.error("Rules must use the identical trajectory.")
    geo = Path(base["geometry"])
    if hashlib.sha256(geo.read_bytes()).hexdigest() != base["geometry_sha256"]:
        parser.error("Changed geometry.")
    source[str(geo)] = base["geometry_sha256"]
    g = load_tube_geometry(geo)
    degree = base["radial_degree"]
    hr = json.loads(args.history.with_suffix(".json").read_text())
    ref = Path(hr["options"]["reference"])
    with ref.open("rb") as fp:
        source[str(ref)] = hashlib.file_digest(fp, "sha256").hexdigest()
    if (
        hashlib.sha256(args.history.read_bytes()).hexdigest() != base["history_sha256"]
        or source[str(ref)] != base["reference_sha256"]
    ):
        parser.error("Check the coordinate span on the same saved trial.")
    with np.load(ref) as h:
        Q = h["current_amplitudes"]
        m = int(h["current_longitude_degree"])
        width = 2 * m + 1
        size = (int(h["current_degree"]) + 1) * width
        pure = np.all(Q[size:] == 0, axis=0)
        pure[: h["coordinates"].shape[1]] &= np.all(h["lifting"] == 0, axis=0)
        phase = np.arange(1, m + 1) * LONGITUDE
        v = np.r_[1, np.column_stack((np.cos(phase), np.sin(phase))).ravel()]
        restricted = np.einsum("dmk,m->dk", Q[:size, pure].reshape(-1, width, pure.sum()), v)
        rank = int(np.linalg.matrix_rank(restricted))
        if rank != degree + 1 or np.any(restricted[degree + 1 :]):
            parser.error("The assumed regular radial span differs from the pure closed columns.")
        log_tied = bool(h["closed_log_steady_lifting"])
    models = {}
    for kind, scales in (("cosine", [0.003, 0.006, 0.012]), ("beta", [16, 8, 4, 2, 1])):
        for s in scales:
            models[kind, s] = {
                log: projection(g, kind, s, degree, log, 96) for log in (False, True)
            }
    pencils = [np.diff(sample(rs, CENTERS), axis=0)[0] for rs in merged]
    ref = [
        r["fine"]["curl_free_residual_V"]
        for r in old["rows"]
        if r["apex_bounds"] == CENTERS.tolist()
    ]
    # All terms are freshly observed. Compare the independently built
    # line difference against the archived open-path circuit.
    np.testing.assert_allclose(pencils[1][-1], ref, rtol=0, atol=1e-9)
    studies = {}
    certificate = positive_centroid_limit(g, degree)
    limits = [certificate]
    while limits[-1]["max_centroid_radius"] < CENTERS[1]:
        limits.append(positive_centroid_limit(g, limits[-1]["degree"] + 1))
    positive_controls = {}
    for name, rows, n, dt in (
        ("base_31", merged[0], 32, 0.003),
        ("base_63", merged[0], 64, 0.0015),
        ("base_127", merged[0], 128, 0.0015),
        ("fine_31", merged[1], 32, 0.003),
        ("fine_63", merged[1], 64, 0.0015),
    ):
        studies[name] = assess(rows, g, degree, n, dt, models)
        positive_controls[name] = positive_trial_control(g, certificate, rows, n)
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=base["history_sha256"],
                times_s=base["times"],
                centers=CENTERS,
                longitude=LONGITUDE,
                pencil_electric_magnetic_sum_V=dict(base=pencils[0], fine=pencils[1]),
                profiles=[
                    dict(
                        profile=k,
                        scale=s,
                        regular_polynomial=f[False],
                        polynomial_plus_log=f[True],
                    )
                    for (k, s), f in models.items()
                ],
                studies=studies,
                positive_regular_centroid_certificate=certificate,
                regular_centroid_limits=[
                    {k: r[k] for k in ("degree", "max_centroid_radius", "shortfall_km")}
                    for r in limits
                ],
                shifted_positive_regular_control=positive_controls,
                closed_degree=degree,
                regular_pure_closed_columns=int(pure.sum()),
                conditional_radial_rank=rank,
                closed_longitude_order=m,
                logarithmic_family_has_tied_lifting=log_tied,
                field_rules=metas,
                input_sha256=source,
                full_model_accepted=False,
                executed_source=Path(__file__).read_text(),
            ),
            default=lambda a: a.tolist(),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for r in studies["fine_63"]:
        print(
            r["profile"],
            r["scale"],
            "mV",
            r["signed_residual_V"] * 1000,
            "projection error",
            models[r["profile"], r["scale"]][True]["relative_L2_error"],
        )


if __name__ == "__main__":
    main()
