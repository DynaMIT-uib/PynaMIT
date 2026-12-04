"""Compare live boundary responses before a new volume field is ready.

The same boundary laws and physical paths act on two independently
saved histories. Integrate the actual electric circulation on each
and check horizontal current outflow against transported volume FAC
and sheet current. This does not infer magnetic induction from E.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe.constants import MU0
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.observe_coupled_faraday import (
    CurrentBasis,
    boundary_fields,
    electric_path_integrals,
    igrf_snapshot,
    load_tube_geometry,
    map_upper,
    observation_knots,
    patch_grid,
    stable_current_flux,
)


def main():
    """Replay a reference and compare a second saved checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-faraday", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("Choose a new JSON result.")
    provenance = {}

    def digest(path):
        with path.open("rb") as f:
            provenance[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        return provenance[str(path)]

    def read(path):
        digest(path)
        return json.loads(path.read_text())

    ref = read(args.reference_faraday)
    paths = [Path(ref["options"]["trajectory"]), args.trial]
    reports = [read(p.with_suffix(".json")) for p in paths]
    old, new = reports
    if any(old[k] != new[k] for k in ("geometry", "current_basis", "options", "units")):
        raise ValueError("Boundary comparison requires identical physical spaces and units.")
    gamma = old["controls"]["drive_scale"]
    gp = Path(old["geometry"])
    gh = digest(gp)
    for p, r in zip(paths, reports, strict=True):
        if (
            digest(p) != r["sha256"]
            or r["provenance"][str(gp)] != gh
            or r["controls"]["drive_scale"] != gamma
        ):
            raise ValueError("Changed trajectory, geometry or drive step.")
    if old["sha256"] != ref["trajectory_sha256"] or ref["provenance"][str(gp)] != gh:
        raise ValueError("Reference paths belong to a different calculation.")
    times = np.asarray(ref["times_s"])
    nt = len(times)
    unit = old["units"]["reference_radius_m"] ** 2 * old["units"]["magnetic_scale_T"]
    current_unit = unit / (MU0 * old["units"]["reference_radius_m"])
    geo, field = load_tube_geometry(gp), igrf_snapshot()
    basis = CurrentBasis(geo, **old["current_basis"])
    opt = old["options"]
    half = ref["options"]["longitude_width"] / 2
    order, flux_order = max(ref["options"]["orders"]), max(ref["options"]["flux_orders"])
    records = {
        (r["upper"], r["leg"], r["longitude"], tuple(r["apex_bounds"])): r
        for r in ref["patches"]
        if r["order"] == order and r["flux_order"] == flux_order
    }
    edges = np.array(sorted({e for *_, pair in records for e in pair}))
    rows = []
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        for data in (a, b):
            np.testing.assert_array_equal(data["times"], times)
        delta = np.column_stack(
            (b["amplitudes"] - a["amplitudes"], b["amplitude_rates"] - a["amplitude_rates"])
        )
        for upper, radius in [(False, INNER), (True, OUTER)]:
            name = "upper" if upper else "lower"
            observed = {
                name + suffix: np.concatenate((a[name + suffix], b[name + suffix]), axis=-1)
                for suffix in ("_source", "_scalar", "_scalar_rate")
            }
            for leg in (0, 1):
                for lon in ref["options"]["longitudes"]:
                    bounds = (lon - half, lon + half)
                    tab, dl, inc, cells = patch_grid(
                        geo, leg, edges, bounds, observation_knots(opt), order=order
                    )
                    if upper:
                        keep = tab["region"] == 1
                        tab, dl = map_upper(geo, {k: v[keep] for k, v in tab.items()}, dl[keep])
                        inc = inc[keep]
                    K, E, _ = boundary_fields(
                        observed, opt, tab, upper=upper, field=field, drive_scale=gamma
                    )
                    for col, (lo, hi) in enumerate(cells):
                        key = upper, leg, lon, (edges[lo], edges[hi])
                        if key not in records:
                            continue
                        r = records[key]
                        take = inc[:, col] != 0
                        tangent = dl[take] * inc[take, col, None]
                        pts = tab["points"][take]
                        electric = E[take, :, : 2 * nt]
                        batched = np.concatenate(
                            (electric, electric[..., nt:] - electric[..., :nt]), axis=-1
                        )
                        voltage, length, sq = electric_path_integrals(
                            pts, tangent, batched, radius=radius
                        )
                        voltage *= unit
                        np.testing.assert_allclose(
                            voltage[:nt], r["electric_circulation_V"], atol=3e-10, rtol=1e-10
                        )
                        current_change = (
                            np.array(
                                [
                                    stable_current_flux(
                                        basis,
                                        d,
                                        geo,
                                        leg,
                                        edges[[lo, hi]],
                                        bounds,
                                        radius=radius,
                                        order=flux_order,
                                    )
                                    for d in delta.T
                                ]
                            )
                            * current_unit
                        )
                        tube = np.vstack(
                            (r["volume_sheet_flux_A"], r["volume_sheet_rate_A_per_s"])
                        )
                        flow = current_unit * np.einsum(
                            "pc,pcf->f", np.cross(tangent, pts / radius), K[take]
                        )
                        # Values of both histories precede their rates.
                        flow = flow.reshape(2, 2, nt).transpose(1, 0, 2).reshape(2, 2 * nt)
                        sign = -1 if upper else 1
                        defect = flow + sign * np.stack((tube, tube + current_change)).sum(axis=-1)
                        np.testing.assert_allclose(
                            defect[0],
                            np.r_[r["current_defect_A"], r["current_rate_defect_A_per_s"]],
                            atol=6e-9,
                        )
                        rows.append(
                            dict(
                                patch=key,
                                voltage_V=voltage[: 2 * nt].reshape(2, nt).tolist(),
                                change_V=voltage[2 * nt :].tolist(),
                                tangential_change_scale_V=(
                                    unit * np.sqrt(length * sq[2 * nt :])
                                ).tolist(),
                                volume_sheet_current_change=current_change.tolist(),
                                current_defects=defect.tolist(),
                            )
                        )
    digest(Path(__file__))
    result = dict(
        scope=__doc__,
        times_s=times.tolist(),
        trajectories=[r["sha256"] for r in reports],
        dimensions=[r["dimension"] for r in reports],
        current_columns="States (A) then their analytic ODE rates (A/s); transported volume and sheet contributions retain their signs.",
        rows=rows,
        provenance=provenance,
        full_model_accepted=False,
    )
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
