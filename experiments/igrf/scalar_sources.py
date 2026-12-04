"""Scalar sources, footprint derivatives and their saved representation.

Interpret the saved scalar convention at this boundary. Evaluating a
different Green source is a separate diagnostic, not a fallback.
"""

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.interpolate import BarycentricInterpolator
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_work import (
    evaluate_lower_source_interpolant,
    lower_potential_endpoints,
)
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_source_solve import chart_quadrature, spherical_arrays
from scripts.tools.check_igrf_tube_field import tube_jacobian, tube_sheet_geometry


def lower_footprint_derivatives(
    geometry,
    source,
    gradients,
    endpoints,
    sheet_amplitudes,
    *,
    source_weight=None,
    footprint_side=None,
):
    """Scalar derivative traces obeying the sheet-current jump law.

    A continuous surface Green potential has [grad(psi).nu]=-j_sheet.
    Its mean normal derivative is extrapolated from the independently
    integrated Green gradients; its jump is the transported source flux.
    The tangential derivative comes from the single scalar trace. No
    boundary residual, trajectory, or constitutive law enters this step.
    For a source smooth only on the cap side, footprint_side="cap"
    uses that one-sided normal trace and the prescribed sheet jump.

    Return the closed mu derivative and cap mu second derivative.
    Both use analytic curvature of the SAME traced coordinate chart:
    mu_closed''(pi/2)=-a/R, while mu_cap'(0)=1.
    """
    if footprint_side not in (None, "cap"):
        raise ValueError("Choose the averaged footprint trace or the regular cap side.")
    phi = np.unique(source["labels"][:, 1])
    count, fields = len(phi), gradients.shape[-1]
    traces, frames = [], []
    for region, angle in (("closed", np.pi / 2), ("cap", 0.0)):
        g = geometry[region]
        c = g["coefficients"].sum(axis=1)
        z = 4 * angle / np.pi - 1
        phase = np.exp(1j * phi[:, None] * g["orders"])
        q = np.einsum("pv,vlc->plc", phase, cheb.chebval(z, c)).real
        qa = np.einsum("pv,vlc->plc", phase, cheb.chebval(z, cheb.chebder(c)) * (4 / np.pi)).real
        qaa = np.einsum(
            "pv,vlc->plc", phase, cheb.chebval(z, cheb.chebder(c, m=2)) * (4 / np.pi) ** 2
        ).real
        norm = np.linalg.norm(q, axis=-1)[..., None]
        n = q / norm
        na = (qa - n * np.sum(n * qa, axis=-1)[..., None]) / norm
        naa = (qaa - n * np.sum(n * qaa, axis=-1)[..., None]) / norm
        naa -= 2 * np.sum(n * qa, axis=-1)[..., None] / norm * na
        naa -= np.sum(na**2, axis=-1)[..., None] * n
        labels = np.column_stack((np.full(count, angle), phi, np.ones(count)))
        points, J = tube_jacobian(g, labels)
        curvature = INNER * naa * (-OUTER / INNER if region == "closed" else 1)
        tangent = J[:, 1]
        length = np.linalg.norm(tangent, axis=-1)
        tangent = tangent / length[..., None]
        # Both frames point from the closed region into the cap.
        conormal = np.cross(tangent, n)
        conormal *= np.sign(np.sum(conormal * curvature, axis=-1))[..., None]
        trace = np.empty((count, 2, fields))
        for leg in (0, 1):
            selected = (source["region"] == int(region == "cap")) & (source["leg"] == leg)
            samples = gradients[selected].reshape(-1, count, 3, fields)
            nodes = roots_legendre(len(samples))[0]
            if region == "cap" and footprint_side == "cap":
                # Cartesian gradients are smooth in the traced angle,
                # not necessarily in mu=sin(angle) near the far pole.
                # Use the same regular coordinate as the cap scalar.
                nodes = 4 * np.arcsin((nodes + 1) / 2) / np.pi - 1
            near = slice(-12, None) if region == "closed" else slice(None, 12)
            endpoint = 1.0 if region == "closed" else -1.0
            # Degree eleven, matching the scalar Hermite pieces, using
            # only the adjacent half-chart. The distant polar endpoint
            # must not pollute this one-sided limit.
            local = nodes[near]
            differences = local[:, None] - local
            np.fill_diagonal(differences, 1)
            value = BarycentricInterpolator(
                local, samples[near], wi=1 / np.prod(differences, axis=1)
            )(endpoint)
            trace[:, leg] = np.einsum("pc,pcf->pf", conormal[:, leg], value)
        traces.append(trace)
        frames.append((points, tangent, conormal, length, curvature))
    mean = (traces[0] + traces[1]) / 2
    sheet = tube_sheet_geometry(geometry["cap"])
    flux = (np.exp(1j * phi[:, None] * sheet["orders"]) @ sheet["flux"]).real
    m = (sheet_amplitudes.shape[1] - 1) // 2
    profiles = source_profile("sheet", np.full(count, OUTER), phi, 0, m)
    density = np.einsum("pm,lmf->plf", profiles, sheet_amplitudes)
    density *= flux[:, None, None] * np.array([1, -1])[None, :, None]
    density /= frames[0][3][..., None]
    if source_weight is not None:
        points, tangent, _, length, _ = frames[0]
        density *= source_weight(
            points.reshape(-1, 3), (tangent * length[..., None]).reshape(-1, 3)
        ).reshape(count, 2, 1)
    if footprint_side == "cap":
        # cap=mean-j_sheet/2, closed=mean+j_sheet/2. The one-sided
        # choice changes only the extrapolation, never the jump law.
        mean = traces[1] + density / 2
    modes = np.fft.fftfreq(count, 1 / count)
    dphi = np.fft.ifft(
        1j * modes[None, :, None] * np.fft.fft(endpoints[0, :, 1], axis=1), axis=1
    ).real
    result = np.empty((2, 2, count, fields))
    for region, (_, tangent, conormal, length, curvature) in enumerate(frames):
        normal_trace = mean + (0.5 if region == 0 else -0.5) * density
        gradient = conormal[..., None] * normal_trace[:, :, None]
        gradient += tangent[..., None] * (dphi.transpose(1, 0, 2) / length[..., None])[:, :, None]
        result[region] = np.einsum("plc,plcf->lpf", curvature, gradient)
    return result


def read_lower_scalar_sources(saved, *, kinds=("current", "lifting")):
    """Read scalar-source arrays without the dense evolution matrices.

    The interpolation coordinate is part of the saved mathematics.
    Normalize the first angle preparation's spelling at this file
    boundary; unmarked historical preparations still mean mu. A
    lifting-only energy check need not inflate the current arrays.
    """
    if str(saved.get("lower_source_representation", "")) == "direct-green":
        raise ValueError(
            "Direct Green sources have no scalar interpolant; integrate the physical sources."
        )
    prefixes = ("lower_source_", *(f"lower_{kind}_" for kind in kinds))
    arrays = {key: saved[key] for key in saved if key.startswith(prefixes)}
    coordinate = str(
        saved.get("lower_source_cap_coordinate", saved.get("lower_cap_coordinate", "mu"))
    )
    if "lower_cap_coordinate" in saved and str(saved["lower_cap_coordinate"]) != coordinate:
        raise ValueError("Conflicting saved lower cap coordinates.")
    arrays["lower_source_cap_coordinate"] = np.array(coordinate)
    return arrays


def lower_scalar_source(h, source, *, kind="lifting", columns=None, amplitudes=None):
    """Contract one saved scalar source and its interpolation data.

    Values, slopes and shared traces always undergo the same linear
    combination. Work, Green fields and energy then differentiate or
    integrate this identical scalar, rather than separate components.
    Select source columns before contracting a batch of amplitudes;
    a slice selects fields without constructing a dense selection map.
    The legacy scalar-only history remains readable for comparisons.
    """
    if str(h.get("lower_source_representation", "")) == "direct-green":
        raise ValueError(
            "Direct Green sources have no scalar interpolant; integrate the physical sources."
        )
    key = f"lower_{kind}_values"
    if key in h:
        grid = {k: h[f"lower_source_{k}"] for k in ("points", "labels", "region", "leg")}
        values = h[key]
        parameters = dict(
            mu_derivatives=h[f"lower_{kind}_slopes"], endpoint_values=h[f"lower_{kind}_endpoints"]
        )
        if f"lower_{kind}_footprint_derivatives" in h:
            parameters["footprint_derivatives"] = h[f"lower_{kind}_footprint_derivatives"]
    else:
        if kind != "lifting":
            raise ValueError("This history has no scalar current source.")
        grid = source
        values = source["footprint_potential"][:, 3] @ h["lifting"]
        parameters = dict(endpoint_values=lower_potential_endpoints(values, source))
    if columns is not None:
        values = values[..., columns]
        parameters = {k: v[..., columns] for k, v in parameters.items()}
    if amplitudes is not None:
        values = values @ amplitudes
        parameters = {k: v @ amplitudes for k, v in parameters.items()}
    # The coordinate belongs to the saved source, alongside its values
    # and slopes. Keep it when loading only lower_source_* fields.
    # The first angle-based steady artifact used the shorter key;
    # accept that spelling only here, at the stored-source boundary.
    parameters["cap_coordinate"] = str(
        h.get("lower_source_cap_coordinate", h.get("lower_cap_coordinate", "mu"))
    )
    return values, grid, parameters


def lower_lifting_columns(h, source):
    """Factor the retained cap residue and sheet shapes without SVD.

    The cubic lifting uses one fixed radial cap profile per
    longitude, plus the independent sheet profiles. Integrate each
    residue or sheet Fourier mode, then apply the coordinate map.
    This removes duplicated source evaluations, not any FAC coordinate.
    Return (source, scalar/gradient, shape) values and their map.
    """
    if "lower_lifting_values" in h:
        # Already expressed in the retained current coordinates. No
        # numerical rank reduction of the new source is introduced.
        values = h["lower_lifting_values"]
        return values[:, None], np.eye(values.shape[-1])
    footprint = source["footprint_potential"][:, 3:7]
    profile = np.array([2 / 3, -1 / 2, -1 / 6, 0.0])
    width = h["lifting"].shape[0] // 10
    cap_count = 8 * width
    cap = h["lifting"][:cap_count].reshape(2, 4, width, -1)
    cap_map = cap[:, 0] / profile[0]
    np.testing.assert_allclose(
        cap, profile[None, :, None, None] * cap_map[:, None], atol=1e-15, rtol=1e-14
    )
    values = np.einsum(
        "...lpm,p->...lm",
        footprint[..., :cap_count].reshape(*footprint.shape[:2], 2, 4, width),
        profile,
    )
    values = np.concatenate(
        (values.reshape(*footprint.shape[:2], 2 * width), footprint[..., cap_count:]), axis=-1
    )
    return values, np.vstack((cap_map.reshape(2 * width, -1), h["lifting"][cap_count:]))


def lifting_moments(
    values,
    source,
    geometry,
    basis,
    *,
    order,
    longitudes,
    intervals,
    interpolation=None,
    radial_breakpoints=(),
):
    """Project the conforming scalar, not a different source law."""
    if interpolation is None:
        interpolation = dict(endpoint_values=lower_potential_endpoints(values, source))
    rule = chart_quadrature(
        geometry,
        "inner",
        order=order,
        longitudes=longitudes,
        coordinate="endpoint_mu",
        radial_intervals=intervals,
        radial_breakpoints=radial_breakpoints,
    )
    coefficients = np.zeros((basis.coefficient_count, values.shape[-1]))
    mean, harmonic_mean = np.zeros(values.shape[-1]), np.zeros(basis.coefficient_count)
    for start in range(0, len(rule["points"]), 256):
        table = {k: v[start : start + 256] for k, v in rule.items()}
        scalar = evaluate_lower_source_interpolant(
            values, source, table["labels"], table["region"], table["leg"], **interpolation
        )
        if start == 0:
            origin = scalar[0].copy()
        scalar -= origin
        Y = spherical_arrays(table["points"], basis, include_gradient=False)[2]
        weighted = table["weights"][:, None] * scalar
        coefficients += Y.T @ weighted
        mean += weighted.sum(axis=0)
        harmonic_mean += table["weights"] @ Y
    coefficients -= np.outer(harmonic_mean, mean / rule["weights"].sum())
    norm = INNER**2 * 4 * np.pi / (2 * np.asarray(basis.n) + 1)
    return coefficients / norm[:, None]
