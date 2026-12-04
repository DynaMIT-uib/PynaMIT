"""Magnetic flux through lower patches crossing the FAC separator.

Prepare flux per sheet-current Fourier amplitude. The geometry is fixed:
the same weights act on any state, rate, or difference of states. The
physical source is a zero-width sheet on each actual traced field-line
leg. No electric boundary law enters this calculation.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from kompe import SHBasis
from scipy.special import roots_legendre
from scripts.tools.observe_sheet_patch_flux import spherical_loop_weights

# isort: split
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_spectral_energy import source_pairings, source_synthesis
from scripts.tools.check_igrf_tube_field import (
    load_tube_geometry,
    tube_curve_grid,
    tube_jacobian,
    tube_sheet_geometry,
)


def corner_pyramids(lengths, unit_rule):
    """Cover a corner box by three tensor rules at each Duffy radius.

    In each pyramid one normalized coordinate is t and the others
    are t*p and t*q. Their measures supply the t² Jacobian. This
    integrates the Coulomb singularity, without displacing any point.
    """
    z, w = unit_rule
    for t, wt in zip(z, w, strict=True):
        for leading in range(3):
            yield [
                (np.array([h * t]), np.array([h * wt])) if i == leading else (h * t * z, h * t * w)
                for i, h in enumerate(lengths)
            ]


def _chart_angle(u, cap):
    return (
        np.arcsin(np.sqrt((u - OUTER) / u))
        if cap
        else np.arccos(np.sqrt((OUTER - u) / (OUTER - INNER)))
    )


def lower_strip_weights(
    geometry, order, leg, longitude, bounds, width, *, corner_order, smooth_rule, degrees
):
    """Raw patch flux weights for one strip, ordered by its apex edges.

    The native primitive at u is the positive longitude edge plus the
    difference of the two meridian integrals from the separator to u.
    Subtract primitives at two edges to get a closed contour. No arc
    *on* the separator is evaluated or assigned a value. Finite bands
    are computed independently from the normal field over each cell.
    """
    edges = np.asarray(bounds, dtype=float)
    if (
        len(edges) < 2
        or np.any(np.diff(edges) <= 0)
        or np.any(edges <= INNER)
        or np.any(edges == OUTER)
    ):
        raise ValueError("Use increasing lower-sphere patch edges off the separator.")
    path_order, along_order, nv = smooth_rule
    z, w = roots_legendre(corner_order)
    z, w = (1 + z) / 2, w / 2
    lo, hi = longitude - width / 2, longitude + width / 2
    h = min(width, 1.0)
    sheet = tube_sheet_geometry(geometry["cap"])
    # Exact restriction to angle zero. Convert d/d(sqrt(R-r)) to d/df.
    chart = dict(
        region="cap",
        orders=sheet["orders"],
        coefficients=sheet["coefficients"].swapaxes(1, 2)[None],
        derivatives=np.sqrt(OUTER - INNER) * sheet["derivatives"].swapaxes(1, 2)[None],
    )
    width_m = 2 * order + 1
    signs = np.array([-1, 1])

    def panel(a, b):
        count = max(1, int(np.ceil((b - a) / h)))
        left = np.linspace(a, b, count + 1)[:-1, None]
        step = (b - a) / count
        return (left + step * z).ravel(), np.tile(step * w, count)

    def source(v, fraction):
        x, tangent = tube_curve_grid(chart, np.zeros(1), v, fraction)
        flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
        modes = flux[:, None] * source_profile("sheet", np.full_like(v, OUTER), v, 0, order)
        return x[0], tangent[0], modes

    def tensor_work(paths, v_rule, y_rule):
        # Source coordinates are longitude and y=1-f. The measure is
        # positive; the actual field-line direction is in dx/df and
        # the two signed legs, independent of the quadrature ordering.
        v, wv = v_rule
        y, wy = y_rule
        out = np.zeros((len(paths), 2, 2, width_m))
        for start in range(0, len(v), 96):
            part = slice(start, start + 96)
            x, tangent, modes = source(v[part], 1 - y)
            for i, (target, dl) in enumerate(paths):
                work = spherical_loop_weights(target, dl, x.reshape(-1, 3), INNER, OUTER).reshape(
                    2, *x.shape
                )
                weights = np.einsum("avflc,vflc,f->avl", work, tangent, wy, optimize=True)
                out[i] += np.einsum(
                    "avl,vm,v,l->alm", weights, modes, wv[part], signs, optimize=True
                )
        return out

    def footprint(region, a, v):
        a, v = np.broadcast_arrays(a, v)
        x, J = tube_jacobian(
            geometry[region], np.column_stack((a.ravel(), v.ravel(), np.ones(a.size)))
        )
        return x[:, leg], J[:, :2, leg]

    def meridian(cap, centre, xrule):
        offset, weights = xrule
        a = offset if cap else np.pi / 2 - offset
        target, J = footprint("cap" if cap else "closed", a, centre)
        return target, J[:, 0] * (weights[:, None] if cap else -weights[:, None])

    def shifted(rule, centre, direction):
        dv, weights = rule
        return centre + direction * dv, weights

    qx, qw = roots_legendre(path_order)
    path_v = longitude + (width / 2) * qx
    arcs = []
    for edge in edges:
        cap = edge > OUTER
        target, J = footprint("cap" if cap else "closed", _chart_angle(edge, cap), path_v)
        arcs.append((target, J[:, 1] * ((width / 2) * qw[:, None])))
    f, wf = roots_legendre(along_order)
    fractions = (1 + f) / 2
    # Rotate the periodic rule with the physical strip. Axisymmetric
    # geometry must not acquire a preferred grid longitude.
    v = longitude + 2 * np.pi * np.arange(nv) / nv
    primitive = tensor_work(arcs, (v, np.full(nv, 2 * np.pi / nv)), (1 - fractions, wf / 2))
    for ve, orientation in ((lo, 1), (hi, -1)):
        for i, edge in enumerate(edges):
            cap = edge > OUTER
            extent = (
                _chart_angle(edge, True)
                if cap
                else np.arcsin(np.sqrt((OUTER - edge) / (OUTER - INNER)))
            )
            hx = min(h, extent)

            # Split all three coordinates at the crossing. Outside the
            # corner ordinary tensor integration covers the remainder.
            whole = meridian(cap, ve, panel(0, extent))
            for direction in (-1, 1):
                local_v = shifted(panel(0, h), ve, direction)
                value = tensor_work([whole], shifted(panel(h, np.pi), ve, direction), panel(0, 1))[
                    0
                ]
                value += tensor_work([whole], local_v, panel(h, 1))[0]
                if hx < extent:
                    value += tensor_work(
                        [meridian(cap, ve, panel(hx, extent))], local_v, panel(0, h)
                    )[0]
                for xr, vr, yr in corner_pyramids((hx, h, h), (z, w)):
                    value += tensor_work([meridian(cap, ve, xr)], shifted(vr, ve, direction), yr)[
                        0
                    ]
                primitive[i] += orientation * value

    # A second calculation: signed magnetic Br over each patch area.
    # The finite spherical Green trace is smooth across the sheet.
    basis = SHBasis(max(degrees), max(degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    apertures = []
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        points, areas = [], []
        parts = (left, OUTER, right) if left < OUTER < right else (left, right)
        for a, b in zip(parts[:-1], parts[1:], strict=True):
            cap = a >= OUTER
            aa, bb = _chart_angle(a, cap), _chart_angle(b, cap)
            angle = (aa + bb) / 2 + ((bb - aa) / 2) * qx
            target, J = footprint("cap" if cap else "closed", angle[:, None], path_v)
            dS = np.sum(np.cross(J[:, 0], J[:, 1]) * target, axis=1) / INNER
            areas.append(dS * ((bb - aa) * width / 4 * qw[:, None] * qw).ravel())
            points.append(target)
        apertures.append(
            source_pairings(
                np.vstack(points), basis, np.concatenate(areas)[:, None], method="ducc"
            )[:, 0]
        )
    apertures = np.array(apertures)
    finite = np.zeros((len(edges) - 1, len(degrees), 2, width_m))
    for fraction, weight in zip(fractions, wf / 2, strict=True):
        x, tangent, mode = source(v, np.array([fraction]))
        s = OUTER - (OUTER - INNER) * fraction**2
        # The sheet's regular image preserves the TOTAL upper trace.
        green = -(
            (INNER / s) ** (ell - 1)
            + ell / (ell + 1) * (INNER / OUTER) ** (ell - 1) * (s / OUTER) ** (ell + 2)
        ) / (4 * np.pi * s * s)
        test = apertures[:, None, :] * green * (ell <= np.asarray(degrees)[:, None])
        df = test.reshape(-1, len(ell)).T
        field = source_synthesis(
            x.reshape(-1, 3), basis, np.stack((np.zeros_like(df), df)), vector=True, method="ducc"
        )
        paired = np.einsum("vlct,vlc->vlt", field.reshape(len(v), 2, 3, -1), tangent[:, 0])
        works = np.einsum("vlt,vm,l->tlm", paired, mode, signs, optimize=True)
        finite += works.reshape(finite.shape) * (weight * 2 * np.pi / nv)
    return np.diff(primitive, axis=0), finite


def main():
    """Save geometry weights, not a particular trajectory's fluxes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--fourier-order", type=int, required=True)
    parser.add_argument("--leg", choices=(0, 1), type=int, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--width", type=float, required=True)
    parser.add_argument("--edges", nargs="+", type=float, required=True)
    parser.add_argument("--corner-order", type=int, required=True)
    parser.add_argument(
        "--smooth-rule",
        nargs=3,
        type=int,
        required=True,
        metavar=("PERIMETER", "ALONG", "LONGITUDES"),
    )
    parser.add_argument("--degrees", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    data = a.output.with_suffix(".npz")
    if (
        a.output.suffix != ".json"
        or a.output.exists()
        or data.exists()
        or not 0 < a.width < np.pi
        or min(a.corner_order, *a.smooth_rule) < 2
        or a.fourier_order < 0
        or min(np.diff([0, *a.degrees])) <= 0
    ):
        parser.error("Use fresh outputs, positive rules and increasing finite bands.")

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    started = perf_counter()
    geometry_hash = digest(a.geometry)
    native, finite = lower_strip_weights(
        load_tube_geometry(a.geometry),
        a.fourier_order,
        a.leg,
        a.longitude,
        a.edges,
        a.width,
        corner_order=a.corner_order,
        smooth_rule=a.smooth_rule,
        degrees=a.degrees,
    )
    np.savez(data, native=native, finite=finite)
    functions = (
        lower_strip_weights,
        spherical_loop_weights,
        tube_jacobian,
        tube_curve_grid,
        source_synthesis,
        source_profile,
    )
    sources = {Path(f.__code__.co_filename) for f in functions}
    with a.output.open("x") as stream:
        json.dump(
            dict(
                scope=__doc__,
                options={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                geometry_sha256=geometry_hash,
                sha256=digest(data),
                provenance={str(p): digest(p) for p in sorted(sources)},
                axes=dict(
                    native=[
                        "adjacent patch",
                        "free/image",
                        "directed leg",
                        "sheet Fourier amplitude",
                    ],
                    finite=[
                        "adjacent patch",
                        "harmonic cutoff",
                        "directed leg",
                        "sheet Fourier amplitude",
                    ],
                ),
                elapsed_s=perf_counter() - started,
                full_model_accepted=False,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
