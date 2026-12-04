"""Poloidal ribbon flux from volume FAC and sheet line elements.

For a source J at s*m and observer r*n let w=m cross J and c=n.m.
In audit units r*Br = d_m(1/|x-y|)[w]/(4*pi). The toroidal vector
potential of this poloidal field is n cross grad_Omega(Delta^-1 rBr).
The inverse Laplacian of the Coulomb kernel can be differentiated in
closed form. This bypasses radial interpolation AND angular truncation.

At R the free particular has Bcf=-Br/(l+1). Keeping the prescribed
TOTAL upper scalar requires a regular potential -R*Bcf. Its vector
potential is the degree-l free value at R times (r/R)^l*l/(l+1).
Report this response separately; do not add it twice to the balance.
No endpoint voltage, work equation or trajectory adjustment is used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_ribbon_observer import CLOSED_APEX_BOUNDS, ribbon_loop, ribbon_path_parts
from magnetic_fields import read_arrays
from numpy.polynomial.legendre import legval
from scipy.special import roots_legendre
from scripts.tools.check_igrf_boundary_field import current_flux_density
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_curve_grid, tube_radius, tube_sheet_geometry
from steady_check import INNER, OUTER, read_steady
from volume_sources import saved_current_coordinates


def unit_rule(order):
    """Open Gauss nodes and weights on [0,1]."""
    z, w = roots_legendre(order)
    return (1 + z) / 2, w / 2


def poloidal_kernel(point, dl, sources, tangents, image_rule):
    """Return free and upper-image A.dl per signed source line element.

    With t=min(r,s)/max(r,s), D²=(1-t)²+t*|m-n|², the first
    c-derivative of the inverse angular Laplacian kernel is
    S=t/(D+1-t*c); S'=S²*(1+1/D). The two angular derivatives
    act on (n.w)*S. The reflected series uses t=r*s/R² and
    l/(l+1), i.e. S(t)-integral_0^1 S(t*z) dz. This last integral
    is smooth for our closed ribbons strictly inside the upper sphere.

    Even at separated angles the free kernel's radial derivative
    jumps at r=s: the spherical poloidal projection is nonlocal.
    Source quadrature must split on that sphere as well as treating
    the integrable coincident-point singularity.
    With image_rule=None return only the free component (last axis 1).
    This permits independent image integration without evaluating it
    at every source pair; it does not mean the physical image is zero.
    """
    r = np.linalg.norm(point, axis=-1)
    n = point / r[..., None]
    s = np.linalg.norm(sources, axis=-1)
    m = sources / s[..., None]
    w = np.cross(m, tangents)
    delta = m - n
    h = np.sum(delta**2, axis=-1) / 2
    conormal = np.cross(dl, n)
    first = np.sum(w * conormal, axis=-1)
    second = -np.sum(delta * conormal, axis=-1) * np.sum(delta * w, axis=-1)

    def derivative(t):
        d = np.sqrt((1 - t) ** 2 + 2 * t * h)
        if np.any(d == 0):
            raise ValueError("Coincident point and source require integrated quadrature.")
        S = t / (d + (1 - t) + t * h)
        return S * (first + S * (1 + 1 / d) * second)

    scale = np.maximum(r, s)
    free = derivative(np.minimum(r, s) / scale) / scale
    if image_rule is None:
        return -free[..., None] / (4 * np.pi)
    t = r * s / OUTER**2
    image = derivative(t)
    z, weights = image_rule
    for u, weight in zip(z, weights, strict=True):
        image -= weight * derivative(t * (1 - u**2)) * (2 * u)
    return -np.stack((free, image / OUTER), axis=-1) / (4 * np.pi)


def ribbon_current_flux(
    geometry,
    lon,
    knots,
    regular,
    log,
    degree,
    m,
    rule,
    *,
    apex_bounds=CLOSED_APEX_BOUNDS,
    by_path=False,
    footprint_kernel=None,
):
    """Trace the sources; split integration at the observation radius.

    The angular panels include the observed tube, the shell turning
    point and the log-FAC endpoint. On each source tube split at r=s
    before integrating its actual Cartesian tangent. Both physical
    legs and the two zero-width sheets retain their own signed fluxes.
    With by_path, retain each oriented footprint and the gap separately.
    A footprint_kernel instead observes one surface normal primitive
    on the two sphere arcs, using the same physical source measures.
    """
    _, x, dl, labels = ribbon_loop(
        geometry, lon, knots, rule[0], with_labels=True, apex_bounds=apex_bounds
    )
    result = poloidal_path_flux(
        geometry,
        lon,
        x,
        dl,
        labels,
        regular,
        log,
        degree,
        m,
        rule[1:],
        footprint_kernel=footprint_kernel,
    )
    return result if by_path else result.sum(axis=0)


def poloidal_path_flux(
    geometry, lon, x, dl, labels, regular, log, degree, m, source_rule, *, footprint_kernel=None
):
    """Integrate the FAC field and its upper image on oriented paths."""
    angle_order, along_order, longitude_order, image_order = source_rule
    z, w = unit_rule(angle_order)
    f, wf = unit_rule(along_order)
    vv, wv = unit_rule(longitude_order)
    v = lon + np.r_[-np.pi * vv**2, np.pi * vv**2]
    wv = np.tile(2 * np.pi * vv * wv, 2)
    image_rule = unit_rule(image_order)
    width = 2 * m + 1
    size = (degree + 1) * width
    raw = (
        np.stack((regular[:size], regular[:size])),
        regular[size : 3 * size].reshape(2, size, -1),
    )
    raw = [v.reshape(2, degree + 1, width, -1) for v in raw]
    sheet = tube_sheet_geometry(geometry["cap"])
    F = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    sheet_density = np.einsum(
        "vm,lmk,v,l->vlk",
        source_profile("sheet", np.full_like(v, OUTER), v, 0, m),
        regular[3 * size :].reshape(2, width, -1),
        wv * F,
        [-1, 1],
    )
    x, dl = x.reshape(2, -1, 3), dl.reshape(2, -1, 3)
    part = ribbon_path_parts(labels)
    kernel_at = poloidal_kernel if footprint_kernel is None else footprint_kernel
    components = 2 if footprint_kernel is None else 1
    result = np.zeros((3, 3, components, regular.shape[-1]))
    for j, (a_obs, _, f_obs) in enumerate(labels):
        if footprint_kernel is not None and f_obs != 1:
            continue
        radius = tube_radius("closed", a_obs, f_obs)[0]
        turn = np.arcsin(np.sqrt((radius - INNER) / (OUTER - INNER)))
        for k in range(3):
            chart = geometry["closed" if k == 0 else "cap"]
            if k == 2:
                angular = [(0.0, 1.0)]
            else:
                breaks = np.unique([0.0, turn, a_obs, np.pi / 2]) if k == 0 else [0.0, np.pi / 2]
                angular = []
                for left, right in zip(breaks[:-1], breaks[1:], strict=True):
                    zz, ww = (
                        (z * (2 - z), 2 * (1 - z) * w) if k == 0 and right == np.pi / 2 else (z, w)
                    )
                    angular.extend(
                        zip(left + (right - left) * zz, (right - left) * ww, strict=True)
                    )
            for a, wa in angular:
                if k == 2:
                    density = sheet_density
                else:
                    u = 2 * np.sin(a) ** 2 - 1 if k == 0 else 2 * np.sin(a) - 1
                    amplitude = legval(u, raw[k].swapaxes(0, 1))
                    fourier = current_flux_density(
                        chart["boundaries"][INNER],
                        a,
                        v,
                        radial_degree=0,
                        longitude_degree=m,
                        cap_profile="grazing",
                    )
                    flux = np.einsum("vm,lmk->vlk", fourier, amplitude)
                    if k == 0 and log is not None:
                        extra = current_flux_density(
                            chart["boundaries"][INNER],
                            a,
                            v,
                            radial_degree=0,
                            longitude_degree=(len(log) - 1) // 2,
                            closed_profile="logarithmic",
                            cap_profile="grazing",
                        )
                        flux += (extra @ log)[:, None]
                    density = flux * (wv * wa)[:, None, None] * np.array([-1, 1])[None, :, None]
                top = tube_radius(chart["region"], a, 0.0)[0]
                if INNER < radius < top:
                    if k == 0:
                        split = np.sqrt((top - radius) / (top - INNER))
                    else:
                        linear = -tube_radius("cap", a, 0.0)[1]
                        quadratic = OUTER - INNER - linear
                        split = (
                            2
                            * (OUTER - radius)
                            / (linear + np.sqrt(linear**2 + 4 * quadratic * (OUTER - radius)))
                        )
                    fractions = np.r_[split * f, split + (1 - split) * f]
                    weights = np.r_[split * wf, (1 - split) * wf]
                else:
                    fractions, weights = f, wf
                y, J = tube_curve_grid(chart, np.array([a]), v, fractions)
                for segment, p, d in zip(part[:, j], x[:, j], dl[:, j], strict=True):
                    kernel = kernel_at(p, d, y[0], J[0], image_rule)
                    result[segment, k] += np.einsum(
                        "vflc,vlk,f->ck", kernel, density, weights, optimize=True
                    )
    return result * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2


def main():
    """Observe both saved rates without using a radial current table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=5,
        required=True,
        metavar=("PATH", "ANGLE", "ALONG", "LONGITUDE", "IMAGE"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.rule) < 2:
        parser.error("Use a fresh output and orders >= 2.")
    provenance = {}
    states, hr = read_arrays(args.history, provenance)
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("History/reference mismatch.")
    coord, log = saved_current_coordinates(h)
    intervals = int(h["trial_lower_interface_intervals"])
    knots = (np.arange(1, intervals) / intervals,) * 2
    rows = []
    for lon, time in ((0.7, 5), (4.6, 20)):
        idx = states["times"].tolist().index(time)
        rate = states["rate"][idx, -coord.shape[1] :, None]
        flux = ribbon_current_flux(
            g,
            lon,
            knots,
            coord @ rate,
            None if log is None else log @ rate,
            int(h["current_degree"]),
            int(h["current_longitude_degree"]),
            args.rule,
        )[:, :, 0]
        rows.append(
            dict(
                longitude=lon,
                time_s=time,
                free_V=flux[:, 0].sum(),
                upper_image_V=flux[:, 1].sum(),
                by_source_V=dict(zip(("closed", "cap", "sheet"), flux.tolist(), strict=True)),
            )
        )
        print(rows[-1], flush=True)
    provenance[hr["options"]["reference"]] = parent["sha256"]
    for p in (
        Path(__file__),
        Path(ribbon_loop.__code__.co_filename),
        Path(tube_curve_grid.__code__.co_filename),
        Path(current_flux_density.__code__.co_filename),
    ):
        provenance[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                rows=rows,
                history_sha256=hr["sha256"],
                rule=args.rule,
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
