"""Measure the toroidal flux of a closed ribbon directly from FACs.

In audit units mu0=1: -Delta_Omega A_r = r² j_r, curl(A_r n) = B_tor.
Consequently its ribbon flux is the line integral of A_r dr on the
field-line sides. The ionospheric arcs have dr=0; the common apex is
internal. The logarithmic Green function acts on the signed physical
current measure j_r dS, including the zero-width sheets. The difference
between the two legs cancels the arbitrary constant in A_r.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from closed_ribbon_observer import CLOSED_APEX_BOUNDS
from magnetic_fields import read_arrays
from scipy.special import roots_legendre
from scripts.tools.check_igrf_evolution import MAGNETIC_SCALE_T, REFERENCE_RADIUS_M
from scripts.tools.check_igrf_tube_field import tube_radius
from steady_check import INNER, OUTER, read_steady, tube_jacobian
from volume_sources import saved_current_coordinates

# isort: split
# steady_check adds the archived source geometry to the audit path.
from experiments.igrf.toroidal_energy import sheet_current_curves, volume_current_curve


def paired_green(observed, source, density, weights):
    """Compute A_r(leg 1) - A_r(leg 0) without harmonic truncation."""
    chord2 = np.sum((source[None] - observed[:, None, None]) ** 2, axis=-1)
    if np.any(chord2 == 0):
        raise ValueError("A point source on the target requires integrated quadrature.")
    kernel = np.log(chord2[0] / chord2[1]) / (4 * np.pi)
    return np.einsum("lv,lvk,v->k", kernel, density, weights)


def toroidal_line_work(
    geometry,
    apex,
    longitude,
    regular,
    log,
    degree,
    m,
    *,
    path_order,
    source_order,
    longitude_order,
):
    """Toroidal work on one closed line, oriented leg 0 minus leg 1."""

    def zw(order):
        z, w = roots_legendre(order)
        return (z + 1) / 2, w / 2

    f, wf = zw(path_order)
    t, wt = zw(source_order)
    s, ws = zw(longitude_order)
    v = longitude + np.r_[-np.pi * s * s, np.pi * s * s]
    wv = np.tile(2 * np.pi * s * ws, 2)
    size = (degree + 1) * (2 * m + 1)
    raw = (
        np.stack((regular[:size], regular[:size])),
        regular[size : 3 * size].reshape(2, size, -1),
    )
    sheets = regular[3 * size :].reshape(2, 2 * m + 1, -1)
    result = np.zeros((3, regular.shape[1]))
    a = np.arcsin(np.sqrt((apex - INNER) / (OUTER - INNER)))
    labels = np.column_stack((np.full_like(f, a), np.full_like(f, longitude), f))
    x, _ = tube_jacobian(geometry["closed"], labels)
    radius, dr = tube_radius("closed", a, f)
    for j, r in enumerate(radius):
        n = x[j] / r
        # sqrt(u-r) is proportional to f. Retain this factor
        # rather than subtracting nearly equal radii near the apex.
        split = np.arcsin(f[j] * np.sqrt((apex - INNER) / (OUTER - r)))
        measure = -wf[j] * dr[j]
        for k, region in enumerate(("closed", "cap")):
            # Split exactly at the observed closed flux surface.
            # Grade the last closed panel toward the log-FAC end.
            panels = [(0, split), (split, np.pi / 2)] if k == 0 else [(0, np.pi / 2)]
            for lo, hi in panels:
                t1, w1 = (t * (2 - t), 2 * (1 - t) * wt) if k == 0 and hi == np.pi / 2 else (t, wt)
                for angle, weight in zip(lo + (hi - lo) * t1, (hi - lo) * w1, strict=True):
                    source, _, density = volume_current_curve(
                        geometry[region],
                        r,
                        angle,
                        v,
                        raw[k],
                        radial_degree=degree,
                        longitude_degree=m,
                        closed_log_amplitudes=log if k == 0 else None,
                    )
                    result[k] += measure * weight * paired_green(n, source, density, wv)
        source, _, density = sheet_current_curves(
            geometry["cap"], r, v, sheets, longitude_degree=m
        )
        result[2] += measure * paired_green(n, source, density, wv)
    return result


def current_ribbon(
    geometry,
    longitude,
    regular,
    log,
    degree,
    m,
    *,
    path_order,
    source_order,
    longitude_order,
    apex_bounds=CLOSED_APEX_BOUNDS,
):
    """Take the oriented difference between the two closed lines."""
    low, high = (
        toroidal_line_work(
            geometry,
            u,
            longitude,
            regular,
            log,
            degree,
            m,
            path_order=path_order,
            source_order=source_order,
            longitude_order=longitude_order,
        )
        for u in apex_bounds
    )
    return high - low


def main():
    """Evaluate the two prescribed probes from the unchanged rates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument(
        "--rule", nargs=3, type=int, required=True, metavar=("PATH", "SOURCE", "LONGITUDE")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.rule) < 2:
        parser.error("Choose a fresh output and quadrature orders of at least two.")
    provenance = {}
    states, hr = read_arrays(args.history, provenance)
    h, g, parent = read_steady(Path(hr["options"]["reference"]))
    if parent["sha256"] != hr["reference_sha256"]:
        parser.error("Current coordinates differ from the saved history.")
    provenance[hr["options"]["reference"]] = parent["sha256"]
    regular, log = saved_current_coordinates(h)
    rows = []
    for lon, time in ((0.7, 5), (4.6, 20)):
        ti = states["times"].tolist().index(time)
        rates = states["rate"][ti, -regular.shape[1] :, None]
        flux = current_ribbon(
            g,
            lon,
            regular @ rates,
            log @ rates,
            int(h["current_degree"]),
            int(h["current_longitude_degree"]),
            path_order=args.rule[0],
            source_order=args.rule[1],
            longitude_order=args.rule[2],
        )
        closed, cap, sheet = (flux[:, 0] * MAGNETIC_SCALE_T * REFERENCE_RADIUS_M**2).tolist()
        rows.append(
            dict(
                longitude=lon,
                time_s=time,
                closed_FAC_V=closed,
                cap_FAC_V=cap,
                sheet_V=sheet,
                toroidal_flux_V=closed + cap + sheet,
            )
        )
        print(rows[-1], flush=True)
    for path in (
        Path(__file__),
        Path(volume_current_curve.__code__.co_filename),
        Path(tube_jacobian.__code__.co_filename),
    ):
        provenance[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.write_text(
        json.dumps(
            dict(
                history_sha256=hr["sha256"],
                rule=args.rule,
                provenance=provenance,
                rows=rows,
                full_model_accepted=False,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
