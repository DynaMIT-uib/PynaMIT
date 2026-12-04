"""Magnetic flux through an IGRF ribbon from the two potential traces.

These are magnetic, not electric, potentials. The lower input is the
potential jump at the sheet; the upper input is the total poloidal
trace. A particular FAC field and its upper image must therefore be
counted together, outside these two maps. No electric or time history
is needed to prepare the maps.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import potential_modes
from kompe import SHBasis
from scripts.tools.observe_coupled_faraday import (
    INNER,
    OUTER,
    load_tube_geometry,
    observation_knots,
    ribbon_paths,
    source_pairings,
    spherical_arrays,
)


def potential_flux_moments(basis, points, radii, tangents):
    """Integrate each potential's A.dl around an oriented perimeter.

    Return the full flux moments and the own-sphere terms already
    replaced by the native surface operators. In particular, the
    lower potential's regular image is NOT an own-sphere term.
    For a poloidal field, A = -r Br/(l(l+1)) n cross grad_Omega Y.
    """
    ell = np.asarray(basis.n)
    degrees = np.arange(1, ell.max() + 1)
    lower, upper = np.broadcast_to(np.eye(2)[:, None], (2, len(degrees), 2))

    def radial_weights(r):
        br = potential_modes(degrees, r, lower, upper)[0]
        return (-r / (degrees * (degrees + 1)))[:, None] * br

    full = np.zeros((2, len(ell)))
    own = np.zeros_like(full)
    for side, r in enumerate((INNER, OUTER)):
        select = radii == r
        if np.any(select):
            moment = source_pairings(
                points[select], basis, tangents[select, :, None], vector=True, method="ducc"
            )[1, :, 0]
            full += radial_weights(r)[ell - 1].T * moment
            own[side] = moment / (2 * ell + 1) if side == 0 else -moment / (ell + 1)

    ids = np.flatnonzero((radii != INNER) & (radii != OUTER))
    for start in range(0, len(ids), 12):
        take = ids[start : start + 12]
        _, normal, _, grad = spherical_arrays(points[take], basis)
        moment = np.einsum("pc,pck->pk", np.cross(tangents[take], normal), grad)
        weights = np.stack([radial_weights(r) for r in radii[take]])
        full += np.einsum("pk,pks->sk", moment, weights[:, ell - 1])
    return full, own


def main():
    """Prepare one trajectory-independent set of flux moments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True, help="Signed physical ribbon list")
    parser.add_argument("--trajectory", type=Path, required=True, help="Geometry and trace knots")
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--orders", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    binary = a.output.with_suffix(".npz")
    if a.output.suffix != ".json" or binary.exists() or a.output.exists():
        parser.error("Choose a fresh JSON/NPZ pair.")
    paths = json.loads(a.paths.read_text())
    tr = json.loads(a.trajectory.with_suffix(".json").read_text())
    geometry_file = Path(tr["geometry"])
    provenance = {}
    for path in (
        a.paths,
        a.trajectory.with_suffix(".json"),
        geometry_file,
        Path(__file__),
        *(
            Path(fn.__code__.co_filename)
            for fn in (potential_modes, ribbon_paths, source_pairings, spherical_arrays)
        ),
    ):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    if provenance[str(geometry_file)] != tr["provenance"][str(geometry_file)]:
        raise ValueError("Changed trajectory geometry.")
    if paths["geometry_sha256"] != provenance[str(geometry_file)]:
        raise ValueError("The paths and the geometry do not match.")
    geo, knots = load_tube_geometry(geometry_file), observation_knots(tr["options"])
    basis = SHBasis(a.degree, a.degree, legendre_method="scipy")
    arrays = {"degrees": np.asarray(basis.n), "orders": np.asarray(basis.m)}
    for q in a.orders:
        flux = []
        for region, leg, _, _, ub, vb in paths["paths"]:
            _, x, r, dl = ribbon_paths(geo, region, leg, ub, vb, knots, order=q)
            flux.append(potential_flux_moments(basis, x, r, dl))
        arrays[f"rule_{q}"] = np.asarray(flux)
        print("Integrated lower and upper potential fluxes:", q, flush=True)
    np.savez_compressed(binary, **arrays)
    with binary.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(
        scope=__doc__,
        degree=a.degree,
        perimeter_orders=a.orders,
        paths=paths["paths"],
        axes="ribbon, full/own-sphere, lower jump/upper total trace, real Schmidt harmonic",
        geometry_sha256=provenance[str(geometry_file)],
        provenance=provenance,
        sha256=digest,
    )
    a.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
