"""Own-boundary magnetic flux of a family of fixed, oriented ribbons.

The lower jump and upper total magnetic potential have opposite signs
in their own-sphere vector potentials. For either, the flux is the
potential trace paired with H_self.T K^-1 D.T / r, where D evaluates
the signed unit-sphere surface curl on the physical arc and K is the
joined surface Poisson form. Prepare once, before choosing a history.
This is only the own-sphere term, not the continuation along a field
line. A closed ribbon has no arc on the upper sphere.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.igrf.spectral_energy import scalar_trace_operator
from scripts.tools.observe_native_boundary_flux import (
    INNER,
    OUTER,
    load_tube_geometry,
    meridian,
    observation_knots,
    poisson_inverse,
    ribbon_paths,
    sphere_form,
    upper_meridian,
)

# isort: split
from surface_resolvent import potential_self_operator


def arc_curl_loads(form, ribbons, *, upper):
    """Pair n cross grad_Omega of each scalar test with oriented dl.

    The result is the surface work of a unit current on each circuit.
    Dividing by the radius gives its physical-gradient load. Upper
    magnetic-potential signs belong to the continuation, not here.
    """
    radius = OUTER if upper else INNER
    arcs = [
        (j, table, dl)
        for j, path in enumerate(ribbons)
        for side, table, dl in path
        if side == upper
    ]
    loads = np.zeros((np.prod(form.shape), len(ribbons)))
    for j, table, dl in arcs:
        # Other circuits carry no current here. Accumulate the one
        # physical column rather than storing all their zero weights.
        trace, free = scalar_trace_operator(
            form, table, coordinate=upper_meridian if upper else meridian, radius=radius
        )
        tangents = np.column_stack((np.zeros(len(dl)), dl))
        loads[free, j] += trace.rmatvec(tangents.ravel())
    return loads, np.unique([j for j, _, _ in arcs]).astype(int)


def boundary_self_flux_weights(form, ribbons, *, upper, order, rtol):
    """Return scalar-node and Fourier weights for each list of arcs."""
    radius = OUTER if upper else INNER
    loads, active = arc_curl_loads(form, ribbons, upper=upper)
    work = np.zeros_like(loads)
    if active.size:
        inverse, _ = poisson_inverse(form, rtol=rtol)
        scalar = inverse.rmatmat(loads[:, active])
        energy, keep = potential_self_operator(form, radius, upper=upper, order=order, rtol=rtol)
        sign = -1 if upper else 1
        work[np.ix_(keep, active)] = sign * energy.rmatmat(scalar[keep]) / radius
    return work.reshape(*form.shape, len(ribbons))


def main():
    """Prepare one sphere's flux map on the named ribbons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True, help="Geometry and trace spaces")
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--boundary", choices=("lower", "upper"), required=True)
    parser.add_argument("--order", type=int, required=True, help="Boundary path quadrature")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.output.with_suffix(".npz")
    if args.order < 2 or args.output.suffix != ".json" or args.output.exists() or binary.exists():
        parser.error("Choose a fresh JSON/NPZ pair and a path order >= 2.")
    tr_path = args.trajectory.with_suffix(".json")
    tr = json.loads(tr_path.read_bytes())
    paths = json.loads(args.paths.read_bytes())
    geometry = Path(tr["geometry"])
    sources = (args.paths, tr_path, geometry, args.controls, Path(__file__))
    functions = (
        sphere_form,
        scalar_trace_operator,
        poisson_inverse,
        potential_self_operator,
        ribbon_paths,
        observation_knots,
        meridian,
        upper_meridian,
    )
    provenance = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in {*sources, *(Path(f.__code__.co_filename) for f in functions)}
    }
    if not (
        provenance[str(geometry)] == tr["provenance"][str(geometry)] == paths["geometry_sha256"]
    ):
        raise ValueError("The traces and the ribbon labels must use the same field-line geometry.")
    upper = args.boundary == "upper"
    geo = load_tube_geometry(geometry)
    rule = json.loads(args.controls.read_bytes())[args.boundary]
    options = dict(tr["options"])
    degree = options[args.boundary + "_source"][-1]
    form = sphere_form(
        geo,
        upper=upper,
        degree=degree,
        **{k: rule[k] for k in ("intervals", "m", "order", "longitudes")},
    )
    # Include the auxiliary knots in the oriented arc integral.
    options[args.boundary + "_scalar"] = [rule["intervals"], rule["m"], degree]
    knots = observation_knots(options)
    arcs = [
        ribbon_paths(geo, region, leg, u, v, knots, order=args.order)[0]
        for region, leg, _, _, u, v in paths["paths"]
    ]
    weights = boundary_self_flux_weights(
        form, arcs, upper=upper, order=rule["resolvent_order"], rtol=rule["rtol"]
    )
    np.savez_compressed(binary, weights=weights)
    with binary.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(
        scope=__doc__,
        boundary=args.boundary,
        rule=rule,
        path_order=args.order,
        degree=degree,
        paths=paths["paths"],
        geometry_sha256=provenance[str(geometry)],
        provenance=provenance,
        sha256=checksum,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
