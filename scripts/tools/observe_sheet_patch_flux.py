"""Observe separating-sheet flux on closed loops on either sphere.

Integrate the directed sheet currents without a cutoff or thickness.
Compare against explicit harmonic cutoffs on the same sources.
The ordinary quadrature here is for patches whose perimeter misses the
separator; a loop crossing a sheet requires a singular quadrature.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre
from scripts.tools.observe_coupled_faraday import map_upper, map_upper_area, patch_area, patch_grid
from scripts.tools.observe_coupled_fields import CurrentBasis

# isort: split
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_loaded import source_profile
from scripts.tools.check_igrf_spectral_energy import source_pairings
from scripts.tools.check_igrf_tube_field import load_tube_geometry, tube_curve, tube_sheet_geometry


def spherical_loop_weights(points, dl, sources, radius, upper_radius):
    """Free and upper-image flux weights for J dV, in units with mu0=1.

    Stokes gives the free flux from the Cartesian vector potential;
    J need not be tangential. To preserve the total upper scalar trace,
    the regular image in degree l has l/(l+1) times the free upper Br,
    continued inward as (r/R)^(l-1). For a fixed angular aperture this
    gives the free exterior flux at R²/r times (r/R)*l/(l+1). The
    1/(l+1) term integrates the generating function from 0 to t=r*s/R².
    Its integral divided by t is the logarithm below.

    dl includes orientation and quadrature weights. Sources are at s>0.
    Returns (free/image, source, Cartesian). Only the integral around
    a closed contour has this magnetic-flux interpretation.
    """
    distance = cdist(points, sources)
    t = radius * np.linalg.norm(sources, axis=1) / upper_radius**2
    d = cdist(points / radius, radius * sources / upper_radius**2)
    if np.any(distance == 0) or np.any(d == 0):
        raise ValueError("A coincident sheet and contour require integrated quadrature.")
    mean = np.log1p(2 * t / ((1 - t) + d)) / t
    return np.stack(((1 / distance).T @ dl, ((1 / d - mean) / upper_radius).T @ dl)) / (4 * np.pi)


def sheet_patch_flux(geometry, order, sheet_modes, patches, width, degrees, rule):
    """Integrate sheet flux directly and in matching finite bands.

    sheet_modes[leg, Fourier phase, field] contains the amplitudes
    before applying the (-,+) orientations. Return dimensionless
    magnetic fluxes; convert to Wb or V only at output.
    """
    path_order, along_order, longitudes = rule
    basis = SHBasis(max(degrees), max(degrees), legendre_method="scipy")
    ell = np.asarray(basis.n)
    no_scalar_knots = (np.empty(0), np.empty(0))  # The source is the sheet alone.
    contours, apertures = [], []
    for upper, leg, longitude, bounds in patches:
        radius = OUTER if upper else INNER
        lon = np.array([longitude - width / 2, longitude + width / 2])
        tab, dl, signs, _ = patch_grid(
            geometry, leg, bounds, lon, no_scalar_knots, order=path_order
        )
        dl = dl * signs[:, :1]
        area, ds = patch_area(geometry, leg, bounds, lon, no_scalar_knots, order=path_order)
        if upper:
            tab, dl = map_upper(geometry, tab, dl)
            area, ds = map_upper_area(geometry, area, ds)
        da = np.sum(ds * area["points"], axis=1) / radius
        apertures.append(source_pairings(area["points"], basis, da[:, None], method="ducc")[:, 0])
        contours.append((radius, tab["points"], dl))

    v = 2 * np.pi * np.arange(longitudes) / longitudes
    chart = geometry["cap"]
    sheet = tube_sheet_geometry(chart)
    flux = (np.exp(1j * v[:, None] * sheet["orders"]) @ sheet["flux"]).real
    phase = source_profile("sheet", np.full_like(v, OUTER), v, 0, order)
    density = (
        np.einsum("vm,lmk->vlk", phase, sheet_modes)
        * (flux * 2 * np.pi / longitudes)[:, None, None]
    )
    density *= np.array([-1, 1])[None, :, None]
    density = density.reshape(-1, sheet_modes.shape[-1])
    native = np.zeros((len(patches), 2, sheet_modes.shape[-1]))
    finite = np.zeros((len(patches), len(degrees), sheet_modes.shape[-1]))
    nodes, weights = roots_legendre(along_order)
    for fraction, w in zip((nodes + 1) / 2, weights / 2, strict=True):
        labels = np.column_stack((np.zeros_like(v), v, np.full_like(v, fraction)))
        points, dx_df = tube_curve(chart, labels)
        points, dx_df = points.reshape(-1, 3), dx_df.reshape(-1, 3)
        s = OUTER - (OUTER - INNER) * fraction**2
        # J dV = directed tube current times dx/df df dv.
        moments = source_pairings(
            points,
            basis,
            (w * dx_df[:, :, None]) * density[:, None, :],
            vector=True,
            method="ducc",
        )[1]
        for i, (radius, x, dl) in enumerate(contours):
            work = spherical_loop_weights(x, dl, points, radius, OUTER)
            native[i] += w * np.einsum("arc,rc->ar", work, dx_df) @ density
            # Radial Green traces of j_DF. N=l(l+1) cancels against the
            # vector norm; the Schmidt scalar norm is 4*pi/(2*l+1).
            at_upper = (s / OUTER) ** (ell + 2)
            free = at_upper if radius == OUTER else (radius / s) ** (ell - 1)
            image = ell / (ell + 1) * (radius / OUTER) ** (ell - 1) * at_upper
            weight = -apertures[i] * (free + image) / (4 * np.pi * s**2)
            for j, cutoff in enumerate(degrees):
                keep = ell <= cutoff
                finite[i, j] += weight[keep] @ moments[keep]
    return native, finite


def main():
    """Compare direct and finite-band flux on named physical patches."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faraday", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument(
        "--patch",
        nargs=5,
        action="append",
        required=True,
        metavar=("BOUNDARY", "LEG", "LONGITUDE", "APEX0", "APEX1"),
    )
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument(
        "--rule",
        type=int,
        nargs=3,
        action="append",
        required=True,
        metavar=("CONTOUR", "ALONG_SHEET", "LONGITUDES"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    patches = []
    for side, leg, longitude, left, right in args.patch:
        a, b = float(left), float(right)
        if (
            side not in ("upper", "lower")
            or not INNER < a < b
            or a <= OUTER <= b
            or (side == "upper" and a < OUTER)
        ):
            parser.error("Choose an off-separator patch on the specified sphere.")
        patches.append((side == "upper", int(leg), float(longitude), (a, b)))
    if (
        args.output.exists()
        or min(np.diff([0, *args.degrees])) <= 0
        or min(map(min, args.rule)) < 2
    ):
        parser.error("Use a fresh output, increasing positive degrees and quadrature orders >= 2.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    obs, surface = read(args.faraday), read(args.surface)
    path = Path(obs["options"]["trajectory"])
    tr = read(path.with_suffix(".json"))
    geom = Path(tr["geometry"])
    if not (
        digest(path) == tr["sha256"] == obs["trajectory_sha256"] == surface["trajectory_sha256"]
        and digest(geom) == tr["provenance"][str(geom)] == obs["provenance"][str(geom)]
        and obs["magnetic_sha256"] in {s["sha256"] for s in surface["fields"]}
    ):
        raise ValueError("The physical patches, trajectory and traced geometry must match.")
    geometry = load_tube_geometry(geom)
    coords = CurrentBasis(geometry, **tr["current_basis"]).coordinates()
    width = 2 * coords["m"] + 1
    with np.load(path) as ar:
        np.testing.assert_array_equal(ar["times"], surface["times_s"])
        states = np.concatenate((ar["amplitude_rates"], np.diff(ar["amplitudes"], axis=1)), axis=1)
    modes = (coords["regular"][-2 * width :] @ states).reshape(2, width, -1)
    scale = tr["units"]["magnetic_scale_T"] * tr["units"]["reference_radius_m"] ** 2
    rows = {
        (v["upper"], v["leg"], v["longitude"], tuple(v["apex_bounds"])): v for v in surface["rows"]
    }
    nt = len(surface["times_s"])
    results = []
    for rule in args.rule:
        native, finite = sheet_patch_flux(
            geometry,
            coords["m"],
            modes,
            patches,
            obs["options"]["longitude_width"],
            args.degrees,
            rule,
        )
        native *= scale
        finite *= scale
        measured = []
        for i, key in enumerate(patches):
            trace = rows[key]
            corrected = []
            for j, degree in enumerate(args.degrees):
                values = [s for s in trace["samples"] if s["degree"] == degree]
                if not values:
                    continue
                s = max(values, key=lambda s: s["area_order"])
                replacement = native[i].sum(0) - finite[i, j]
                endpoints = np.asarray(s["magnetic_flux_with_native_self"])[nt:]
                corrected.append(
                    dict(
                        degree=degree,
                        old_faraday_V=s["native_faraday_V"],
                        new_faraday_V=(s["native_faraday_V"] + replacement[:nt]).tolist(),
                        magnetic_endpoint_change_Wb=(
                            (endpoints + replacement[nt:]).tolist() if endpoints.size else None
                        ),
                    )
                )
            measured.append(
                dict(
                    patch=key,
                    native_free_image=native[i].tolist(),
                    finite_sheet=finite[i].tolist(),
                    matched=corrected,
                )
            )
        results.append(dict(rule=rule, rows=measured))
        print("Completed sheet flux rule", rule, flush=True)
    for fn in (
        sheet_patch_flux,
        tube_curve,
        tube_sheet_geometry,
        patch_grid,
        map_upper,
        source_pairings,
        CurrentBasis.coordinates,
    ):
        digest(Path(fn.__code__.co_filename))
    with args.output.open("x") as stream:
        json.dump(
            dict(
                scope=__doc__,
                trajectory_sha256=tr["sha256"],
                times_s=surface["times_s"],
                columns="Magnetic rates in V, then direct endpoint changes in Wb",
                degrees=args.degrees,
                results=results,
                provenance=provenance,
                full_model_accepted=False,
            ),
            stream,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
