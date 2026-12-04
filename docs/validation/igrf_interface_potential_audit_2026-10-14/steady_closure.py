"""Separate steady boundary closure from source integration.

Report each physical contribution to curl(E), not only their sum. Refine
the lower Green integrals independently of the spatial difference and
the potential trial space. This is a diagnostic on one unchanged state;
it does not turn a conditional boundary fit into a coupled solution.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from kompe import SHBasis
from scripts.tools.check_igrf_currents import INNER, OUTER
from scripts.tools.check_igrf_interface_potential import enriched_potential_traces
from scripts.tools.check_igrf_mapping import igrf_snapshot
from scripts.tools.check_igrf_ribbon_history import history_fields
from scripts.tools.check_igrf_source_solve import boundary_electric, lower_potential_array
from scripts.tools.check_igrf_tube_field import lower_sheet_current_array, tube_jacobian


def electric_components(field, table, history, reference, geometry, *, lower):
    """Separate smooth fields, lower lifting, FACs and sheets."""
    start = int(history["upper_interface_start"])
    stop = start + history["upper_interface_coefficients"].shape[1]
    Q = history["coordinates"]
    state = history["state"][0]
    raw = Q @ state[-Q.shape[1] :]
    width = 2 * int(history["longitude_degree"]) + 1
    volume = (int(history["radial_degree"]) + 1) * width
    B, K = history_fields(reference, table, SHBasis(12, 12, legendre_method="scipy"))
    normal = table["points"] / np.linalg.norm(table["points"], axis=1)[:, None]
    old = history["reference_embedding"] @ state
    smooth = (K if lower else B)[..., :start] @ old[:start]
    smooth += (K if lower else B)[..., start : 2 * start] @ old[start : 2 * start]
    if lower:
        source = table["sheet_current"]
        footprint = np.cross(normal, table["footprint"][:, 4:7] @ state[stop : -Q.shape[1]])
        free = np.zeros_like(smooth)
    else:
        source = table["magnetic"].copy()
        source[..., -2 * width : -width] += table["upper_potential"][:, :3]
        source[..., -width:] -= table["upper_potential"][:, :3]
        footprint = table["footprint"][:, :3] @ state[stop : -Q.shape[1]]
        _, jac = tube_jacobian(geometry, table["labels"])
        legs = table["leg"]
        _, gradient = enriched_potential_traces(
            table["points"],
            table["labels"],
            legs,
            jac[np.arange(len(jac)), :, legs],
            SHBasis(16, 16, legendre_method="scipy"),
            interface_order=int(history["upper_interface_radial_degree"]),
            longitude_degree=int(history["upper_interface_longitude_degree"]),
        )
        free = gradient @ history["upper_potential_coordinates"] @ state[start:stop]
    values = np.stack(
        [smooth, free, footprint]
        + [
            source[..., lo:hi] @ raw[lo:hi]
            for lo, hi in ((0, volume), (volume, 3 * volume), (3 * volume, 3 * volume + 2 * width))
        ],
        axis=-1,
    )
    _, E, drive = boundary_electric(
        field, table["points"], values, sheet_current=values if lower else None
    )
    return np.concatenate((E, drive[..., None]), axis=-1)


def main():
    """Use independent source rules on the same initial amplitudes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--lower-orders", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite a completed experiment.")
    root = Path(__file__).parent
    previous = root.parent / "igrf_work_resolution_audit_2026-10-14"
    reference_path = previous / "dynamic-fine-l48.npz"
    probe_path = previous / "boundary-probes.maps.npz"
    geometry_path = root.parent / "igrf_trace_audit_2026-10-13/geometry.npz"
    history, reference = (dict(np.load(p)) for p in (args.history, reference_path))
    with np.load(geometry_path) as data:
        geometries = {}
        for region in ("closed", "cap"):
            g = dict(
                region=region,
                **{k: data[f"{region}_{k}"] for k in ("coefficients", "derivatives", "orders")},
            )
            g["boundaries"] = {
                radius: dict(
                    radius=radius,
                    region=region,
                    orders=g["orders"],
                    coefficients=data[f"{region}_{name}"],
                )
                for radius, name in [(INNER, "inner")]
                + ([(OUTER, "upper")] if region == "cap" else [])
            }
            geometries[region] = g
    field = igrf_snapshot()
    names = (
        "lower_potential",
        "upper_potential",
        "footprint_potential",
        "closed_FAC",
        "cap_FAC",
        "separating_sheets",
        "drive",
    )
    tables = []
    with np.load(probe_path) as data:
        for region, leg, lower in (
            ("cap", 0, False),
            ("cap", 0, True),
            ("closed", 0, True),
            ("closed", 1, True),
        ):
            prefix = f"{region}_{leg}_{int(lower)}_0.0002_"
            table = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
            table["leg"] = np.full(len(table["points"]), leg)
            tables.append((region, leg, lower, table))
    for leg, name in (
        (0, "igrf-upper-direct-0-0.015.npz"),
        (1, "igrf-upper-direct-1-0.08.npz"),
        (0, "igrf-upper-direct-0-0.8.npz"),
    ):
        table = dict(np.load(root / name))
        table["leg"] = np.full(len(table["points"]), leg)
        tables.append(("cap", leg, False, table))
    paths = [
        Path(__file__),
        args.history,
        reference_path,
        probe_path,
        geometry_path,
        *Path("scripts/tools").glob("check_igrf_*.py"),
    ]
    report = dict(
        scope=__doc__,
        full_model_accepted=False,
        results=[],
        provenance={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    for region, leg, lower, table in tables:
        _, J = tube_jacobian(geometries[region], table["labels"][:1])
        ja, jv = J[0, :2, leg]
        n = table["points"][0] / np.linalg.norm(table["points"][0])
        area = n @ np.cross(ja, jv)
        step = table["labels"][0, 0] - table["labels"][2, 0]
        for order in [None] + (args.lower_orders if lower else []):
            if order is not None:
                source = dict(
                    order=order,
                    radial_degree=int(history["radial_degree"]),
                    longitude_degree=int(history["longitude_degree"]),
                )
                table = dict(table)
                table["sheet_current"] = lower_sheet_current_array(geometries, table, **source)
                table["footprint"], _ = lower_potential_array(
                    field,
                    geometries,
                    table,
                    **source,
                    inner_trace=True,
                    transmission_lifting=True,
                    grazing_lifting=True,
                )
                np.savez_compressed(
                    args.output.with_name(args.output.stem + f"-{region}-{leg}-q{order}.npz"),
                    **table,
                )
            E = electric_components(
                field, table, history, reference, geometries[region], lower=lower
            )
            derivative = np.einsum("s,ascf->acf", [1, -8, 8, -1], E[1:].reshape(2, 4, 3, -1)) / (
                12 * step
            )
            curls = (jv @ derivative[0] - ja @ derivative[1]) / area
            row = dict(
                region=region,
                leg=leg,
                lower=lower,
                labels=table["labels"][0].tolist(),
                source_order=order,
                component_curls=dict(zip(names, curls.tolist(), strict=True)),
                total_curl=float(curls.sum()),
            )
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    main()
