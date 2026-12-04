"""Gap-ribbon flux of the zero-normal poloidal field of the currents.

At fixed FAC and separating-sheet currents, the remaining magnetic
field is the harmonic lift of the two physical boundary normals. Here
we prepare only the current part. Its vector potential vanishes on both
boundary spheres: the integral is along the curved field-line legs.
No electric voltages or solved magnetic fields enter these weights.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scipy.fft import dct
from scripts.tools.check_igrf_current_reconstruction import poloidal_green_array
from scripts.tools.observe_coupled_faraday import (
    INNER,
    OUTER,
    CurrentBasis,
    load_tube_geometry,
    observation_knots,
    ribbon_paths,
    spherical_arrays,
)
from scripts.tools.observe_coupled_fields import shell_current_operator


def poloidal_ribbon_moments(basis, perimeter, *, radial_order, green_order):
    """Flux per radial Chebyshev and angular harmonic coefficient.

    The radial Green kernel enforces zero B_r at both spheres. Stokes'
    theorem uses A = -r B_r (n x grad_Omega Y)/[l(l+1)] on the edges.
    The input coefficients expand sqrt(R-r)*j_DF; keeping both axes
    lets an observation vary angular and radial resolution separately.
    """
    ell = np.asarray(basis.n)
    degrees = np.arange(1, ell.max() + 1)
    groups = [np.flatnonzero(ell == degree) for degree in degrees]
    points, radius, dl = perimeter
    edge = (radius != INNER) & (radius != OUTER)
    points, radius, dl = points[edge], radius[edge], dl[edge]
    r, inv = np.unique(radius, return_inverse=True)
    green = poloidal_green_array(
        degrees,
        radial_order,
        r,
        source="independent-segments",
        current_field="zero-normal",
        quadrature_order=green_order,
    )[:, 0]
    weights = np.zeros((radial_order, len(ell)))
    for start in range(0, len(points), 24):
        ids = slice(start, start + 24)
        _, normal, _, grad = spherical_arrays(points[ids], basis)
        angular = np.einsum("pc,pch->ph", np.cross(dl[ids], normal), grad)
        angular *= -radius[ids, None] / (ell * (ell + 1))
        for j, modes in enumerate(groups):
            weights[:, modes] += green[inv[ids], j].T @ angular[:, modes]
    return weights


def shell_flux_moments(basis, perimeters, *, radial_order, green_order):
    """Flux weights on j_DF sampled at the Chebyshev shell radii."""
    t = (
        np.sqrt(OUTER - INNER)
        * (1 + np.cos(np.pi * (np.arange(radial_order) + 0.5) / radial_order))
        / 2
    )
    weights = np.empty((radial_order, basis.coefficient_count, len(perimeters)))
    for i, perimeter in enumerate(perimeters):
        modes = poloidal_ribbon_moments(
            basis, perimeter, radial_order=radial_order, green_order=green_order
        )
        # Transpose of the normalized transform of t*j_DF.
        weights[:, :, i] = (t / radial_order)[:, None] * dct(modes, type=3, axis=0)
    return OUTER - t**2, weights


def current_flux_weights(geometry, basis, coordinates, radii, moments, *, order, longitudes):
    """Flux per independent volume or sheet current coordinate."""
    count = coordinates["regular"].shape[1]
    weights = np.zeros((moments.shape[-1], count))
    work = np.zeros((3, basis.coefficient_count, moments.shape[-1]))
    for radius, df in zip(radii, moments, strict=True):
        source, _ = shell_current_operator(
            geometry, basis, radius, coordinates, order=order, longitudes=longitudes, method="ducc"
        )
        work[2] = df
        weights += source.rmatmat(work.reshape(-1, moments.shape[-1])).T
    return weights


def main():
    """Prepare an observable for one geometry and current space."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paths", "trajectory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in (
        "degree",
        "radial-order",
        "green-order",
        "perimeter-order",
        "source-order",
        "longitudes",
    ):
        parser.add_argument("--" + name, type=int, required=True)
    a = parser.parse_args()
    binary = a.output.with_suffix(".npz")
    if a.output.suffix != ".json" or binary.exists() or a.output.exists():
        parser.error("Choose a fresh JSON/NPZ pair.")
    trfile = a.trajectory.with_suffix(".json")
    tr, paths = (json.loads(p.read_text()) for p in (trfile, a.paths))
    gp = Path(tr["geometry"])
    provenance = {}
    for path in (
        trfile,
        a.paths,
        gp,
        Path(__file__),
        *(
            Path(fn.__code__.co_filename)
            for fn in (
                poloidal_green_array,
                shell_current_operator,
                ribbon_paths,
                spherical_arrays,
                load_tube_geometry,
            )
        ),
    ):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        provenance[str(gp)] != tr["provenance"][str(gp)]
        or provenance[str(gp)] != paths["geometry_sha256"]
    ):
        raise ValueError("Use the same traced geometry for the current space and ribbons.")
    geo, knots = load_tube_geometry(gp), observation_knots(tr["options"])
    basis = SHBasis(a.degree, a.degree, legendre_method="scipy")
    coordinates = CurrentBasis(geo, **tr["current_basis"]).coordinates()
    if a.longitudes <= 2 * max(a.degree, coordinates["m"]):
        parser.error("Resolve both harmonic and current longitude modes.")
    perimeters = [
        ribbon_paths(geo, reg, leg, u, v, knots, order=a.perimeter_order)[1:]
        for reg, leg, _, _, u, v in paths["paths"]
    ]
    radii, moments = shell_flux_moments(
        basis, perimeters, radial_order=a.radial_order, green_order=a.green_order
    )
    weights = current_flux_weights(
        geo, basis, coordinates, radii, moments, order=a.source_order, longitudes=a.longitudes
    )
    with binary.open("xb") as stream:
        np.savez_compressed(stream, weights=weights)
    with binary.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(
        scope=__doc__,
        paths=paths["paths"],
        current_basis=tr["current_basis"],
        geometry_sha256=provenance[str(gp)],
        provenance=provenance,
        sha256=sha,
        controls={k: v for k, v in vars(a).items() if isinstance(v, int)},
        units="Dimensionless flux per current coordinate; multiply by B_scale R_ref² for Wb.",
    )
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=1, allow_nan=False)
        stream.write("\n")
    print("Saved zero-normal poloidal current flux weights:", a.output, flush=True)


if __name__ == "__main__":
    main()
