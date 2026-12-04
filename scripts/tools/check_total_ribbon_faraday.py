"""Check electric circulation and induction on traced ribbons.

All terms refer to one saved trajectory and the same oriented paths.
Use the native toroidal flux, the two native potential self fields on
their own spheres, and the directly integrated poloidal sheet flux.
Remove each corresponding finite-band term exactly once. The rest of
the poloidal field, including the distributed FAC and both potential
continuations inside the gap, remains at the stated magnetic degree.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.observe_coupled_faraday import (
    load_tube_geometry,
    observation_knots,
    ribbon_paths,
    source_pairings,
)


def path_key(row):
    """Identify the oriented physical ribbon, not its quadrature."""
    return (
        row["region"],
        row["leg"],
        row["direction"],
        row["longitude"],
        tuple(row["apex_bounds"]),
        tuple(row["longitude_bounds"]),
    )


def matched_rows(paths, rows, **rule):
    """Require exactly one observation per physical path."""
    selected = [r for r in rows if all(r[k] == v for k, v in rule.items())]
    by_path = {path_key(r): r for r in selected}
    if len(selected) != len(paths) or by_path.keys() != set(paths):
        raise ValueError("Different or repeated physical paths.")
    return [by_path[path] for path in paths]


def main():
    """Save both signed instantaneous and time-integrated Faraday."""
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("faraday", "intervals", "toroidal", "sheet", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--self-flux", nargs=2, type=Path, required=True, metavar=("LOWER", "UPPER")
    )
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a fresh output.")
    provenance = {}

    def digest(path):
        with path.open("rb") as stream:
            provenance[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    far, interval, tor, sheet = (read(p) for p in (a.faraday, a.intervals, a.toroidal, a.sheet))
    sides = [read(p) for p in a.self_flux]
    tr = read(Path(far["options"]["trajectory"]).with_suffix(".json"))
    magpath = Path(far["options"]["magnetic"])
    mag = read(magpath)
    gp = Path(tr["geometry"])
    if not (
        all(
            d["trajectory_sha256"] == tr["sha256"]
            for d in (far, interval, tor, sheet, mag, *sides)
        )
        and mag["sha256"] == far["magnetic_sha256"] == interval["magnetic_sha256"]
        and digest(magpath.with_suffix(".npz")) == mag["sha256"]
        and digest(gp) == sheet["geometry_sha256"] == tr["provenance"][str(gp)]
        and tor["completed"]
        and [s["options"]["boundary"] for s in sides] == ["lower", "upper"]
    ):
        raise ValueError("Use the same trajectory, geometry, magnetic observation and boundaries.")
    time = np.asarray(far["times_s"])
    nt = len(time)
    for data in (interval, tor, sheet, *sides):
        np.testing.assert_array_equal(data["times_s"], time)
    paths = [
        (reg, leg, way, v, tuple(ub), tuple(vb)) for reg, leg, way, v, ub, vb in sheet["paths"]
    ]
    opts = mag["options"]
    if any(
        opts[k] != sheet["bands"][k]
        for k in ("degree", "radial_order", "longitudes", "green_order")
    ):
        raise ValueError(
            "The sheet correction must subtract this observer's field, not another band."
        )
    basis = SHBasis(opts["degree"], opts["degree"], legendre_method="scipy")
    ell = np.asarray(basis.n)
    with np.load(magpath.with_suffix(".npz")) as z:
        np.testing.assert_array_equal(z["times"], time)
        np.testing.assert_array_equal(z["degrees"], ell)
        trace = z["traces"][:, 0]
    trace = np.concatenate((trace[..., nt:], np.diff(trace[..., :nt], axis=-1)), axis=-1)
    # Own-sphere vector potentials in the rotated-gradient convention.
    own = [trace[0] / (2 * ell + 1)[:, None], -trace[1] / (ell + 1)[:, None]]
    unit = tr["units"]["reference_radius_m"] ** 2 * tr["units"]["magnetic_scale_T"]
    geo, knots = load_tube_geometry(gp), observation_knots(tr["options"])
    q = max(far["options"]["orders"])
    orders = sorted(far["options"]["flux_orders"])
    raw = matched_rows(paths, far["ribbons"], order=q, flux_order=orders[-1])
    integ = matched_rows(paths, interval["ribbons"], order=q, flux_order=orders[-1])

    def columns(left, right, key1, key2):
        return np.column_stack(([r[key1] for r in left], [r[key2] for r in right]))

    electric = columns(raw, integ, "electric_voltage_V", "integrated_voltage_Wb")
    poloidal = columns(raw, integ, "poloidal_flux_rate_V", "poloidal_flux_change_Wb")
    measured = matched_rows(paths, tor["refinements"][-1]["rows"])
    toroidal = columns(
        measured,
        measured,
        "native_toroidal_flux_rate_V",
        "native_toroidal_endpoint_flux_change_Wb",
    )
    native, finite = [], []
    for upper, data in enumerate(sides):
        qself = max(data["options"]["orders"])
        measured = matched_rows(paths, data["ribbon_arcs"], order=qself)
        native.append(
            columns(
                measured,
                measured,
                "native_self_flux_rate_V",
                "native_self_endpoint_flux_change_Wb",
            )
        )
        integrals = np.zeros_like(poloidal)
        for i, (region, leg, _, _, ub, vb) in enumerate(paths):
            arcs = ribbon_paths(geo, region, leg, ub, vb, knots, order=qself)[0]
            for is_upper, table, dl in arcs:
                if is_upper == bool(upper):
                    moment = source_pairings(
                        table["points"], basis, dl[..., None], vector=True, method="ducc"
                    )[1, :, 0]
                    integrals[i] += unit * moment @ own[upper]
        finite.append(integrals)
    before = electric + poloidal + toroidal + (np.array(native) - finite).sum(axis=0)
    tail = np.asarray(sheet["predicted_sheet_tail"])
    total = before + tail
    controls = {}
    for order in orders[:-1]:
        lo = matched_rows(paths, far["ribbons"], order=q, flux_order=order)
        li = matched_rows(paths, interval["ribbons"], order=q, flux_order=order)
        controls[str(order)] = (
            poloidal - columns(lo, li, "poloidal_flux_rate_V", "poloidal_flux_change_Wb")
        ).tolist()
    for func in (main, ribbon_paths, source_pairings):
        digest(Path(func.__code__.co_filename))
    result = dict(
        scope=__doc__,
        trajectory_sha256=tr["sha256"],
        magnetic_sha256=mag["sha256"],
        geometry_sha256=sheet["geometry_sha256"],
        times_s=time.tolist(),
        paths=paths,
        columns="Instantaneous voltages in V, then changes and integrals in Wb.",
        degree=opts["degree"],
        perimeter_orders=orders,
        physical_electric=electric.tolist(),
        finite_poloidal=poloidal.tolist(),
        native_toroidal=toroidal.tolist(),
        native_self=np.asarray(native).tolist(),
        finite_self=np.asarray(finite).tolist(),
        before_sheet_replacement=before.tolist(),
        prospective_sheet_tail=tail.tolist(),
        full_faraday=total.tolist(),
        max_abs=np.max(abs(total), axis=0).tolist(),
        poloidal_perimeter_changes=controls,
        provenance=provenance,
        full_model_accepted=False,
    )
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
