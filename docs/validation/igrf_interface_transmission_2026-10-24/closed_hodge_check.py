"""Separate steady endpoint fields by a global surface Hodge solve.

On the complete ionospheric sphere solve, with one scalar gauge,
  (grad h, grad chi) = (grad h, E),
  (grad h, grad psi) = (n x grad h, E).
Then Phi=-chi, E_CF=grad chi and E_DF=n x grad psi. Both right-hand
sides use the measured field; neither component is a subtraction
from the other. A common scalar trace joins the four field-line
charts, not the two endpoints of an arbitrary closed line. No current
test, evolution matrix, or imposed mapping condition is used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from experiments.igrf.surface_scalar import fourier, splines
from lower_work_fields import digest
from numpy.polynomial.chebyshev import chebder, chebval
from numpy.polynomial.legendre import legder, legval, legvander
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import cholesky_banded, solve_triangular, solveh_banded
from scipy.signal import resample
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import load_tube_geometry
from steady_check import INNER, OUTER, tube_jacobian
from steady_mapping_spectrum import endpoint_tables

# Follow a meridian from one pole to the other. Reverse the first two
# charts' scalar node ordering. Longitude always increases as traced.
CHARTS = (("cap", 1), ("closed", 1), ("closed", 0), ("cap", 0))
UNIT = MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def meridian(angle, region, radius=INNER):
    """Chart coordinate and derivative on a fixed-radius sphere."""
    s, c = np.sin(angle), np.cos(angle)
    if region == "cap":
        return 2 * np.sin(angle / 2) ** 2, s
    u = radius + (OUTER - radius) * s**2
    return s * np.sqrt(OUTER / u), radius * np.sqrt(OUTER) * c / u**1.5


def dual_vectors(J):
    """Contravariant chart tangents, without dividing by radial B."""
    ja, jv = J[..., 0, :], J[..., 1, :]
    area = np.cross(ja, jv)
    size = np.linalg.norm(area, axis=-1)
    dual = np.stack((np.cross(jv, area), np.cross(area, ja)), axis=-2) / size[..., None, None] ** 2
    return dual, size


def interpolate_chart(angle, electric, target, region, panels, source_order):
    """Interpolate only inside original knot panels; preserve jumps."""
    mu = meridian(angle, region)[0] if region == "closed" else np.sin(angle)
    s = 2 / np.pi * np.arcsin(np.sqrt(mu))
    mu = meridian(target, region)[0] if region == "closed" else np.sin(target)
    t = 2 / np.pi * np.arcsin(np.sqrt(mu))
    edges = 2 / np.pi * np.arcsin(np.sqrt(np.linspace(0, 1, panels + 1)))
    result = np.empty((len(t), *electric.shape[1:]))
    source_panel = np.searchsorted(edges[1:-1], s)
    target_panel = np.searchsorted(edges[1:-1], t)
    for panel in range(panels):
        src = np.flatnonzero(source_panel == panel)
        dest = target_panel == panel
        if len(src) < source_order:
            raise ValueError("Insufficient original samples in a panel.")
        src = src[np.round(np.linspace(0, len(src) - 1, source_order)).astype(int)]
        result[dest] = BarycentricInterpolator(s[src], electric[src])(t[dest])
    return result


def chart_geometry_rows(geometry, region, leg, angle, q_weights, v):
    """Tangent gradients and surface measure along meridional rows."""
    dqda = meridian(angle, region)[1]
    for start in range(0, len(angle), 16):
        sl = slice(start, start + 16)
        aa, vv = np.broadcast_arrays(angle[sl, None], v)
        labels = np.column_stack((aa.ravel(), vv.ravel(), np.ones(aa.size)))
        x, J = tube_jacobian(geometry[region], labels)
        J = J[:, :2, leg].reshape(*aa.shape, 2, 3)
        J[:, :, 0] /= dqda[sl, None, None]
        dual, area = dual_vectors(J)
        n = x[:, leg].reshape(*aa.shape, 3) / INNER
        W = area * q_weights[sl, None] * (2 * np.pi / len(v))
        for k in range(len(aa)):
            yield start + k, dual[k], n[k], W[k]


def chart_samples(surface, geometry, intervals, nv, order, source_order):
    """Independent observer quadrature of the saved physical fields."""
    z, w = roots_legendre(order)
    v = 2 * np.pi * np.arange(nv) / nv
    panels = surface["panels"]
    for region, leg in CHARTS:
        selected = (surface["region"][0] == (region == "cap")) & (surface["leg"][0] == leg)
        a = surface["labels"][0, selected, 0]
        original_v = surface["labels"][:, selected, 1]
        np.testing.assert_allclose(
            original_v[:, 0], 2 * np.pi * np.arange(len(original_v)) / len(original_v), atol=1e-14
        )
        # Integrate each observer spline and source panel separately.
        mu_edges = np.linspace(0, 1, panels + 1)
        q_edges = mu_edges if region == "closed" else mu_edges**2 / (1 + np.sqrt(1 - mu_edges**2))
        edges = np.union1d(q_edges, splines(intervals).t)
        mid, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
        q, weights = (mid[:, None] + half[:, None] * z).ravel(), (half[:, None] * w).ravel()
        angle = (
            np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q**2)))
            if region == "closed"
            else 2 * np.arcsin(np.sqrt(q / 2))
        )
        E = interpolate_chart(
            a, surface["electric"][:, selected].swapaxes(0, 1), angle, region, panels, source_order
        )
        E = resample(E, nv, axis=1)
        # Evaluate geometry directly; interpolate only the sampled E.
        for i, dual, n, W in chart_geometry_rows(geometry, region, leg, angle, weights, v):
            yield (region, leg), q[i], dual, n, W, E[i]


def surface_poisson(
    samples,
    intervals,
    m,
    nv,
    *,
    source,
    line_sources=(),
    current_gram=False,
    charts=CHARTS,
    degree=3,
):
    """Solve weak Poisson equations on the complete joined sphere.

    Electric data supply gradient and rotated-gradient work. A normal
    current instead supplies the signed flux jr*dS for -Delta psi=jr.
    Optional line measures enter the scalar RHS on their actual chart
    trace without an artificial width or a surface metric at the seam.
    Charts follow one pole-to-pole meridian: the first half run in
    reverse local order. Adjacent charts share a single scalar value.
    """
    if source not in ("electric", "current_flux"):
        raise ValueError("Choose electric fields or integrated current flux.")
    basis = splines(intervals, degree)
    count = len(basis.c)
    width = 2 * m + 1
    nodes = len(charts) * (count - 1) + 1
    V, Vv = fourier(2 * np.pi * np.arange(nv) / nv, m)
    # Only degree+1 meridional splines overlap. Dense longitude blocks
    # preserve the non-axisymmetric metric and all cross terms.
    blocks = np.zeros((nodes, degree + 1, width, width))
    rhs = None
    if current_gram:
        if source != "current_flux":
            raise ValueError("A current energy Gram requires signed current fluxes.")
        area_function = np.zeros((nodes, width))
    for chart, q, dual, n, w, data in samples:
        local = basis(q)
        take = np.flatnonzero(local)
        b, db = local[take], basis(q, nu=1)[take]
        patch = charts.index(chart)
        rows = patch * (count - 1) + (count - 1 - take if patch < len(charts) // 2 else take)
        g = (dual @ dual.transpose(0, 2, 1)) * w[:, None, None]
        qq = V.T @ (g[:, 0, 0, None] * V)
        qv = V.T @ (g[:, 0, 1, None] * Vv)
        vv = Vv.T @ (g[:, 1, 1, None] * Vv)
        for i, row in enumerate(rows):
            for j, col in enumerate(rows):
                if row >= col:
                    blocks[row, row - col] += (
                        db[i] * db[j] * qq
                        + b[i] * b[j] * vv
                        + db[i] * b[j] * qv
                        + b[i] * db[j] * qv.T
                    )
        if source == "electric":
            F = np.concatenate((data, np.cross(data, n[..., None], axis=1)), axis=-1)
            weighted = (dual @ F) * w[:, None, None]
            contribution = db[:, None, None] * (V.T @ weighted[:, 0]) + b[:, None, None] * (
                Vv.T @ weighted[:, 1]
            )
        else:
            contribution = b[:, None, None] * (V.T @ data)
            if current_gram:
                area_function[rows] += b[:, None] * (w @ V)
        if rhs is None:
            rhs = np.zeros((nodes, width, contribution.shape[-1]))
        rhs[rows] += contribution
    for chart, q, charge in line_sources:
        if source != "current_flux":
            raise ValueError("Line charges require a scalar Poisson source.")
        local = basis(q)
        take = np.flatnonzero(local)
        patch = charts.index(chart)
        rows = patch * (count - 1) + (count - 1 - take if patch < len(charts) // 2 else take)
        rhs[rows] += local[take, None, None] * (V.T @ charge)
    # Pack the lower triangle for the SPD band solver. Longitude modes
    # vanish at both poles except for one common value; the first
    # pole's value is the scalar gauge, not a physical boundary law.
    band = np.zeros(((degree + 1) * width, nodes * width), order="F")
    for d in range(degree + 1):
        for j in range(width):
            i = np.arange(j if d == 0 else 0, width)
            cols = np.arange(nodes - d) * width + j
            band[(d * width + i - j)[:, None], cols] = blocks[d:, d, :, j][:, i].T
    flat = rhs.reshape(nodes * width, -1)
    if current_gram:
        # The Green function is mean free. Project the constant source
        # before fixing the gauge; do not attach a return to a pole.
        mean = rhs[:, 0].sum(axis=0) / area_function[:, 0].sum()
        flat -= area_function.ravel()[:, None] * mean
    fixed = np.r_[np.arange(width), np.arange((nodes - 1) * width + 1, nodes * width)]
    for c in fixed:
        band[:, c] = 0
        k = np.arange(1, min(c + 1, len(band)))
        band[k, c - k] = 0
        band[0, c] = 1
        flat[c] = 0
    if current_gram:
        # K=L L.T, so the full reciprocal work F.T K^-1 F is Y.T Y.
        L = cholesky_banded(band, lower=True, overwrite_ab=True)
        # Work on one spline node (all Fourier modes and loads) at once.
        for i in range(nodes):
            row = np.arange(i * width, (i + 1) * width)
            col = np.arange(max(0, i - degree) * width, i * width)
            if len(col):
                flat[row] -= L[row[:, None] - col, col] @ flat[col]
            diagonal = L[np.maximum(row[:, None] - row, 0), row]
            flat[row] = solve_triangular(diagonal, flat[row], lower=True, check_finite=False)
        return flat.T @ flat
    return solveh_banded(band, flat, lower=True, overwrite_ab=True).reshape(rhs.shape)


def hodge_fields(
    coeff, table, intervals, m, *, charts=CHARTS, coordinate=meridian, radius=INNER, degree=3
):
    """Evaluate both measured Hodge parts on arbitrary sphere points.

    Return chi/psi scalars and the CF/DF electric fields, in audit
    units. Neither part is inferred by subtracting the other from E.
    The table supplies physical chart tangents, including orientation.
    Coordinate returns q(angle) and dq/dangle for each chart region.
    """
    basis = splines(intervals, degree)
    count = len(basis.c)
    fields = coeff.shape[-1] // 2
    if coeff.shape != (len(charts) * (count - 1) + 1, 2 * m + 1, 2 * fields):
        raise ValueError(
            "Hodge coefficients must match the chart count, spline degree and Fourier order."
        )
    values = np.empty((len(table["points"]), 2 * fields))
    gradients = np.empty((len(values), 3, 2 * fields))
    for patch, (region, leg) in enumerate(charts):
        take = (table["region"] == (region == "cap")) & (table["leg"] == leg)
        if not np.any(take):
            continue
        a, v = table["labels"][take, :2].T
        q, dq = coordinate(a, region)
        block = coeff[patch * (count - 1) : patch * (count - 1) + count]
        if patch < len(charts) // 2:
            block = block[::-1]
        indices = np.flatnonzero(take)
        for start in range(0, len(q), 512):
            part = slice(start, start + 512)
            rows = indices[part]
            # Contract the meridian first. Repeated latitude rings
            # share one contraction; arbitrary paths use the same
            # exact expression. Blocking bounds temporary storage.
            unique, inverse = np.unique(q[part], return_inverse=True)
            modes = np.einsum("pi,imf->pmf", basis(unique), block, optimize=True)[inverse]
            slopes = np.einsum("pi,imf->pmf", basis(unique, nu=1), block, optimize=True)[inverse]
            V, Vv = fourier(v[part], m)
            values[rows] = np.einsum("pmf,pm->pf", modes, V)
            da = np.einsum("pmf,pm->pf", slopes, V) * dq[part, None]
            dv = np.einsum("pmf,pm->pf", modes, Vv)
            dual = dual_vectors(table["surface_jacobian"][rows])[0]
            gradients[rows] = dual[:, 0, :, None] * da[:, None] + dual[:, 1, :, None] * dv[:, None]
    cf, stream = np.split(gradients, 2, axis=-1)
    df = np.cross(table["points"][..., None] / radius, stream, axis=1)
    return values, cf, df


def endpoints(coeff, geometry, apex, v, intervals, m):
    """Return chi, psi and independently synthesized CF/DF covectors."""
    result = []
    for table, du, dv in endpoint_tables(geometry, apex, v, cap_leg=1):
        value, cf, df = hodge_fields(coeff, table, intervals, m)
        tangents = np.stack((du, dv), axis=1)
        chi, psi = np.split(value, 2, axis=-1)
        result.append(
            dict(
                voltage=-UNIT * chi,
                stream=UNIT * psi,
                cf=UNIT * (tangents @ cf),
                df=UNIT * (tangents @ df),
            )
        )
    return {key: np.stack([leg[key] for leg in result]) for key in result[0]}


def voltage_moments(x, weight, voltage, degree):
    """Legendre/Fourier coefficients of flux times conjugate voltage.

    x is the affine apex radius in [-1,1]. Normalize flux density
    by its mean over (u,v); use mean-normalized complex Fourier modes.
    Thus coefficients retain voltage units. Their squared norm is not
    the separately reported mean-square voltage in the flux measure.
    """
    longitude = np.fft.rfft(weight[..., None] * voltage, axis=1) / weight.sum()
    return (
        np.einsum("ip,imf->pmf", legvander(x, degree), longitude)
        * (2 * np.arange(degree + 1) + 1)[:, None, None]
    )


def closed_voltage_check(coeff, geometry, intervals, m, nv, order, *, degree=3):
    """Test the independent scalar against actual closed FAC moments."""
    basis = splines(intervals, degree)
    edges = np.unique(basis.t)
    z, w = roots_legendre(order)
    q = ((edges[1:] + edges[:-1])[:, None] / 2 + np.diff(edges)[:, None] * z / 2).ravel()
    dq = (np.diff(edges)[:, None] * w / 2).ravel()
    angle = np.arcsin(q * np.sqrt(INNER / (OUTER - (OUTER - INNER) * q * q)))
    u = INNER + (OUTER - INNER) * np.sin(angle) ** 2
    v = 2 * np.pi * np.arange(nv) / nv
    a, vv = np.broadcast_arrays(angle[:, None], v)
    flux = current_flux_density(
        geometry["closed"]["boundaries"][INNER],
        a,
        vv,
        radial_degree=0,
        longitude_degree=0,
        cap_profile="bounded",
    )
    weight = flux[:, 0].reshape(a.shape) * (dq / meridian(angle, "closed")[1])[:, None]
    n = len(basis.c) - 1
    chi, _ = np.split(coeff, 2, axis=-1)
    difference = chi[2 * n : 3 * n + 1] - chi[n : 2 * n + 1][::-1]
    voltage = -UNIT * np.einsum(
        "ik,kmf,vm->ivf", basis(q), difference, fourier(v, m)[0], optimize=True
    )
    modal = voltage_moments((2 * u - INNER - OUTER) / (OUTER - INNER), weight, voltage, 40)
    # Report every observed longitude, not the original FAC cutoff 28.
    # A real Nyquist cosine has no negative-frequency partner.
    power = abs(modal) ** 2 / (2 * np.arange(41) + 1)[:, None, None]
    power[:, 1:] *= 2
    if nv % 2 == 0:
        power[:, -1] /= 2
    summary = dict(
        mean_flux=float(weight.sum() / (nv * (OUTER - INNER))),
        flux_weighted_rms_V=np.sqrt(
            np.einsum("iv,ivf->f", weight, voltage**2) / weight.sum()
        ).tolist(),
        observed_radial_degree=40,
        observed_longitude_degree=nv // 2,
        flux_times_voltage_bands_V={
            f"{p}:{h}": np.sqrt(power[p : h + 1].sum(axis=(0, 1))).tolist()
            for p, h in [(0, 5), (6, 7), (8, 15), (16, 40)]
        },
    )
    return modal, summary


def radial_band_gradients(modal, boundary, mean_flux, u, v):
    """Differentiate the voltage, not the flux-weighted moments.

    Undo the spatially varying flux factor before interpreting a band
    as a contribution to the measured -d(Delta Phi)/du. The saved
    geometry represents |F|u^2. Differentiate it analytically.
    """
    width = OUTER - INNER
    x = (2 * u - INNER - OUTER) / width
    a = np.arcsin(np.sqrt((u - INNER) / width))
    t = 4 * a / np.pi - 1
    c = boundary["coefficients"][..., 6]
    geo = np.exp(1j * v[:, None] * boundary["orders"])
    flux = (geo @ chebval(t, c)).real / u**2
    slope = (geo @ chebval(t, chebder(c))).real * 4 / (
        np.pi * width * np.sin(2 * a) * u**2
    ) - 2 * flux / u
    # Exclude the sampled Nyquist mode. Leave the unresolved tail in
    # the reported difference from the direct spline derivative.
    k = np.arange(modal.shape[1] - 1)
    phase = np.exp(1j * v[:, None] * k) * np.where(k, 2, 1)
    groups = [(0, 5, 0, 28), (6, 7, 0, 28), (8, 15, 0, 28), (16, 40, 0, 28), (0, 40, 29, k[-1])]
    parts = []
    for p, h, lo, hi in groups:
        use = (k >= lo) & (k <= hi)
        band = modal[: h + 1, : len(k)][:, use].copy()
        band[:p] = 0
        value = (phase[:, use] @ legval(x, band)).real
        derivative = (phase[:, use] @ legval(x, legder(band))).real * 2 / width
        parts.append(mean_flux / flux[:, None] * (value * (slope / flux)[:, None] - derivative))
    return np.stack(parts, axis=-1)


def main():
    """Refine the observer, keeping every physical field fixed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument(
        "--rule",
        nargs=4,
        type=int,
        metavar=("INTERVALS", "M", "LONGITUDES", "ORDER"),
        required=True,
    )
    parser.add_argument("--source-order", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("Use a fresh output.")
    config = json.loads(args.surface.with_suffix(".json").read_text())
    if (
        digest(args.surface) != config["sha256"]
        or digest(Path(config["geometry"])) != config["geometry_sha256"]
    ):
        parser.error("Changed electric fields or geometry.")
    attribution_path = Path(config["attribution"])
    if digest(attribution_path) != config["attribution_sha256"]:
        parser.error("Changed mode attribution.")
    attribution = json.loads(attribution_path.read_text())
    ring_path = Path(attribution["options"]["spectrum"])
    ring = json.loads(ring_path.read_text())
    if digest(ring_path) != attribution["provenance"][str(ring_path)]:
        parser.error("Changed source ring report.")
    with np.load(args.surface) as z:
        surface = {k: z[k] for k in ("labels", "region", "leg", "electric")}
    surface["panels"] = surface["labels"].shape[1] // (4 * config["work_rule"]["lower_order"])
    geometry = load_tube_geometry(Path(config["geometry"]))
    intervals, m, nv, order = args.rule
    if nv <= 2 * m or min(intervals, m, order) < 1:
        parser.error("Resolve the Fourier trial with positive integration orders.")
    samples = chart_samples(surface, geometry, intervals, nv, order, args.source_order)
    coeff = surface_poisson(samples, intervals, m, nv, source="electric")
    v = 2 * np.pi * np.arange(ring["options"]["samples"]) / ring["options"]["samples"]
    data = endpoints(coeff, geometry, OUTER + ring["options"]["apex_offset"], v, intervals, m)
    cases = [ring["spatial_states"]["cases"].index(k) for k in config["cases"]]
    bands = [attribution["bands"].index(k) for k in config["bands"]]
    field_file = attribution_path.with_suffix(".fields.npz")
    original = ring_path.with_suffix(".npz")
    with np.load(original) as s, np.load(field_file) as f:
        direct = np.concatenate(
            (s["voltage_covector_difference"][..., cases], f["responses"][..., bands]), axis=-1
        )
        direct_ends = UNIT * np.stack(
            [s[f"endpoint{leg}_covectors"][..., cases] for leg in (0, 1)]
        )
    cf, df = (data[k][0] - data[k][1] for k in ("cf", "df"))

    def rms(x):
        return np.sqrt(np.mean(x**2, axis=0)).tolist()

    modal, voltage_check = closed_voltage_check(coeff, geometry, intervals, m, nv, order)
    contributions = radial_band_gradients(
        modal,
        geometry["closed"]["boundaries"][INNER],
        voltage_check["mean_flux"],
        OUTER + ring["options"]["apex_offset"],
        v,
    )
    data.update(
        coefficients=coeff,
        direct=direct,
        direct_state_endpoints=direct_ends,
        voltage_moments=modal,
        radial_band_gradients=contributions,
        meridional_knots=splines(intervals).t,
    )
    np.savez_compressed(args.output.with_suffix(".npz"), **data)
    report = dict(
        scope=__doc__,
        rule=args.rule,
        source_order=args.source_order,
        columns=config["cases"] + config["bands"],
        direct_rms=rms(direct),
        cf_rms=rms(cf),
        df_rms=rms(df),
        unreconstructed_rms=rms(cf + df - direct),
        voltage_difference_rms=rms(data["voltage"][0] - data["voltage"][1]),
        closed_voltage=voltage_check,
        radial_band_order=[
            "p0:5 m0:28",
            "p6:7 m0:28",
            "p8:15 m0:28",
            "p16:40 m0:28",
            "p0:40 m>28 (no Nyquist)",
        ],
        radial_band_rms=rms(contributions),
        p6_to_15_combined_rms=rms(contributions[..., 1] + contributions[..., 2]),
        radial_band_unrepresented_rms=rms(contributions.sum(axis=-1) - cf[:, 0]),
        state_endpoint_reconstruction_rms=[
            rms(data["cf"][i, ..., :2] + data["df"][i, ..., :2] - direct_ends[i]) for i in (0, 1)
        ],
        surface_sha256=config["sha256"],
        ring_sha256=digest(original),
        attribution_fields_sha256=digest(field_file),
        executed_source=Path(__file__).read_text(),
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("RMS unrepresented endpoint covectors:", report["unreconstructed_rms"], flush=True)


if __name__ == "__main__":
    main()
