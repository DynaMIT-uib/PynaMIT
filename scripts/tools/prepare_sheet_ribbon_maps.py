"""Map a zero-width IGRF sheet to inductive electric covectors.

Only the sheet's poloidal magnetic field is evaluated here. The
toroidal part is already observed from the radial current on spheres.
The two Green terms are the free field and the regular continuation
that leaves the TOTAL upper poloidal potential unchanged. No electric
boundary law or time trajectory is used to prepare these maps.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_electric import INNER, OUTER, leg_ribbon, load_tube_geometry

# isort: split
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_tube_field import tube_curve_grid, tube_sheet_geometry


def poloidal_current_field(point, source, current, *, upper_radius, inside):
    """Free and image poloidal B from a directed J dV, with mu0=1.

    Let r*n and s*m be the observation and source positions. Write
    w=n.(m x J), h=n.m and D=|n-t*m| for t=min(r,s)/max(r,s).
    The radial Green series sums to w/D^3 inside, and t^3*w/D^3
    outside, in units of 1/(4*pi*s^2). Solenoidality gives the
    corresponding gradient-harmonic coefficient: B_r/l inside
    and -B_r/(l+1) outside. Their angular kernels are respectively
    (1+D)*G and G, where G=1/[D*(1+D-t*h)]. The upper image uses
    t=r*s/R^2; its radial multiplier l/(l+1) leaves tangential B
    zero at R while allowing radial B there to respond.

    The last axis is Cartesian. 'inside' selects the trace r<s,
    not the side of the physical separating sheet. It is specified
    by the source integration panel even when r=s to roundoff.
    """
    r = np.linalg.norm(point, axis=-1)
    s = np.linalg.norm(source, axis=-1)
    n, m = point / r[..., None], source / s[..., None]
    delta = m - n
    one_minus_h = np.sum(delta * delta, axis=-1) / 2
    k = np.cross(m, current)
    # m.k=0. Difference form retains the small radial projection.
    w = -np.sum(delta * k, axis=-1)
    grad_w = k - w[..., None] * n
    grad_h = delta + one_minus_h[..., None] * n

    def kernel(t):
        d = np.sqrt((1 - t) ** 2 + 2 * t * one_minus_h)
        if np.any(d == 0):
            raise ValueError("Coincident sheet and field probe need a singular integral.")
        denominator = d + (1 - t) + t * one_minus_h
        G = 1 / (d * denominator)
        dG = G * (t / d**2 + t * (1 + 1 / d) / denominator)
        return d, G, dG

    t = np.minimum(r, s) / np.maximum(r, s)
    d, G, dG = kernel(t)
    coefficient = np.where(inside, (1 + d) * G, -(t**3) * G)
    derivative = np.where(inside, (1 + d) * dG - (t / d) * G, -(t**3) * dG)
    radial = np.where(inside, 1.0, t**3) / d**3
    free = (w * radial)[..., None] * n + coefficient[..., None] * grad_w
    free += (w * derivative)[..., None] * grad_h

    d, G, dG = kernel(r * s / upper_radius**2)
    image = (w * (d**-3 - G))[..., None] * n + G[..., None] * grad_w
    image += (w * dG)[..., None] * grad_h
    scale = 1 / (4 * np.pi * s**2)
    return scale[..., None] * free, (scale * (s / upper_radius) ** 3)[..., None] * image


def sheet_ribbon_map(geometry, region, apex, longitude, m, rule):
    """Integrate -B.(dx/df cross dx/dq) on each actual traced leg.

    Return maps [observed leg, free/image, field-line label, source leg,
    Fourier mode] and upper/apex duals [observed leg, label, Cartesian].
    The source and observation legs are independent. Neither is radial.
    """
    path_order, along_order, azimuth_order = rule
    a = np.arcsin(
        np.sqrt(1 - OUTER / apex if region == "cap" else (apex - INNER) / (OUTER - INNER))
    )
    paths = [
        leg_ribbon(geometry, region, leg, a, longitude, 1, 0, order=path_order) for leg in (0, 1)
    ]
    radii = paths[0][3]
    np.testing.assert_array_equal(radii, paths[1][3])
    dual = np.stack([arc["endpoint_gradients"][1, :, :, 0] for arc, *_ in paths])

    # Grade both sides of the nearby apex longitude. This is an open
    # quadrature on a periodic circle; no source or probe is displaced.
    v, wv = roots_legendre(azimuth_order)
    v = (1 + v) / 2
    wv = np.tile(np.pi * v * wv, 2)
    v = longitude + np.pi * np.r_[-(v**2), v**2]
    chart = geometry["cap"]
    sheet = tube_sheet_geometry(chart)
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    modes = source_profile("sheet", np.full_like(v, OUTER), v, 0, m) * (wv * flux)[:, None]
    z, wz = roots_legendre(along_order)
    z = (1 + z) / 2
    wz = wz * z  # d(z^2), including the interval map
    result = np.zeros((2, 2, 2, 2, 2 * m + 1))
    inside = np.array([True, False])[None, None, :, None, None]
    for start in range(0, path_order, 4):
        sl = slice(start, start + 4)
        # At sheet fraction fs the source radius equals the probe
        # radius. The spherical poloidal kernel has different traces.
        fs = np.sqrt((OUTER - radii[sl]) / (OUTER - INNER))
        extent = np.column_stack((fs, 1 - fs))
        f = fs[:, None, None] + extent[..., None] * np.array([-1, 1])[None, :, None] * z**2
        wf = extent[..., None] * wz
        source, tangent = tube_curve_grid(chart, [0.0], v, f.ravel())
        shape = (len(v), len(fs), 2, along_order, 2, 3)
        source, tangent = source.reshape(shape), tangent.reshape(shape)
        for leg, (arc, _, points, _) in enumerate(paths):
            x = points[sl][None, :, None, None, None]
            area = arc["area_weights"][:, :, 0, sl]
            for term, B in enumerate(
                poloidal_current_field(x, source, tangent, upper_radius=OUTER, inside=inside)
            ):
                work = np.einsum("acq,vqihlc,qih->avl", area, B, wf, optimize=True)
                result[leg, term] -= np.einsum(
                    "avl,vm,l->alm", work, modes, [-1, 1], optimize=True
                )
    return result, dual


def main():
    """Prepare reusable sheet maps on the declared off-sheet probes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--electric", type=Path, required=True, help="Defines only the probe geometry"
    )
    parser.add_argument("--fourier-order", type=int, required=True)
    parser.add_argument(
        "--rule",
        nargs=3,
        type=int,
        action="append",
        required=True,
        metavar=("PATH", "SHEET_ALONG", "HALF_LONGITUDE"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.with_suffix(".npz")
    if args.output.exists() or dest.exists() or args.output.suffix != ".json":
        parser.error("Use a fresh JSON output.")
    if args.fourier_order < 0 or min(map(min, args.rule)) < 2:
        parser.error("Use a nonnegative Fourier order and quadrature orders >=2.")
    provenance = {}

    def digest(p):
        with p.open("rb") as f:
            provenance[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(p)]

    digest(args.electric)
    observed = json.loads(args.electric.read_text())
    tr = Path(observed["options"]["trajectory"]).with_suffix(".json")
    digest(tr)
    gp = Path(json.loads(tr.read_text())["geometry"])
    if digest(gp) != observed["provenance"][str(gp)]:
        raise ValueError("Changed probe geometry.")
    geo = load_tube_geometry(gp)
    q = max(observed["options"]["orders"])
    probes = [
        (r["region"], u, v)
        for r in observed["rows"]
        if r["radius"] is None and r["leg"] == 0 and r["order"] == q
        for u, v in zip(r["apex"], r["longitude"], strict=True)
    ]
    if not probes or any(u == OUTER for _, u, _ in probes):
        raise ValueError("The observation must have off-separator endpoint probes.")
    arrays = {}
    for i, rule in enumerate(args.rule):
        values = [
            sheet_ribbon_map(geo, reg, u, v, args.fourier_order, rule) for reg, u, v in probes
        ]
        maps, dual = (np.stack(a) for a in zip(*values, strict=True))
        arrays[f"rule_{i}"] = maps
        if i:
            np.testing.assert_allclose(dual, arrays["endpoint_duals"], atol=0, rtol=0)
        arrays["endpoint_duals"] = dual
        print("Integrated sheet field on traced legs", rule, flush=True)
    for fn in (leg_ribbon, source_profile, tube_curve_grid, tube_sheet_geometry):
        digest(Path(fn.__code__.co_filename))
    digest(Path(__file__))
    np.savez_compressed(dest, **arrays)
    args.output.write_text(
        json.dumps(
            dict(
                scope=__doc__,
                geometry=str(gp),
                geometry_sha256=provenance[str(gp)],
                probes=probes,
                rules=args.rule,
                fourier_order=args.fourier_order,
                axes="probe, observed leg, free/image, field-line label, sheet leg, Fourier mode",
                units="Dimensionless covectors; contract with Fourier current rates and endpoint duals, then multiply by reference radius times magnetic scale for V/m.",
                sha256=digest(dest),
                provenance=provenance,
                full_model_accepted=False,
            ),
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
