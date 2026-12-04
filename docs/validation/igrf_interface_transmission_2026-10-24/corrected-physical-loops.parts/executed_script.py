"""Finite-patch Faraday checks of the corrected physical lower field.

Hold the saved FACs, sheets, tied potentials and upper boundary fixed.
Reintegrate their Green fields at independent perimeter points. Add
either the parent or the consistently corrected free lower potential.
Compare complete electric circulations on the SAME physical patches.
No reconstructed electric potential, smoothing, fitted residual or
retained matrix test supplies the circulation.

Each rule specifies perimeter Gauss order and source quadrature order.
Separate refinements of those rules expose their errors independently.
Normalize both states by the parent tangential-electric RMS times the
loop perimeter. Keep raw circulations and fields as reusable evidence.
This is a steady fixed-current control, not a coupled trajectory,
volume/ribbon reconstruction or magnetic-energy validation.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from resolved_scale_checks import loop_quadrature
from scripts.tools.check_igrf_currents import REFERENCE_RADIUS_M
from steady_check import (
    INNER,
    boundary_electric,
    boundary_values,
    igrf_snapshot,
    potential_boundary_modes,
    read_steady,
)


def loop_balance(points, tangent, electric):
    """Complete circulation with one shared, tangential-field scale.

    Electric axes are (point, Cartesian, state), parent first. Tangent
    includes signed path quadrature weights in Earth-radius units.
    A radial E component contributes neither circulation nor scale.
    """
    n = points / INNER
    horizontal = electric - n[..., None] * np.einsum("pc,pck->pk", n, electric)[:, None]
    weights = np.linalg.norm(tangent, axis=1)
    perimeter = weights.sum()
    rms = np.sqrt(np.einsum("pck,pck,p->k", horizontal, horizontal, weights) / perimeter)
    if rms[0] == 0:
        raise ValueError("A zero reference field cannot define a relative loop residual.")
    circulation = np.einsum("pc,pck->k", tangent, electric) * REFERENCE_RADIUS_M
    change = horizontal[..., 1] - horizontal[..., 0]
    return dict(
        circulation_V=circulation.tolist(),
        reference_tangential_rms_V_per_m=float(rms[0]),
        tangential_rms_V_per_m=rms.tolist(),
        normalized_circulation=(circulation / (perimeter * REFERENCE_RADIUS_M * rms[0])).tolist(),
        relative_tangential_field_change=float(
            np.sqrt(np.einsum("pc,pc,p->", change, change, weights) / perimeter) / rms[0]
        ),
    )


def main():
    """Compare unchanged physical fields with independent quadrature."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--longitudes", nargs="+", type=float, default=[2.7])
    parser.add_argument("--half-widths", nargs="+", type=float, default=[0.0375, 0.075])
    parser.add_argument("--rules", nargs="+", default=["12:24", "24:24", "24:32"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path; completed evidence is retained.")
    if args.workers < 1 or any(not 0 < w < 0.25 for w in args.half_widths):
        parser.error("Use positive workers and apex half-widths between zero and .25.")
    rules = [tuple(map(int, rule.split(":"))) for rule in args.rules]
    if any(len(rule) != 2 or min(rule) < 2 for rule in rules):
        parser.error("Each rule is perimeter-order:source-order, both >= 2.")
    correction = json.loads(args.correction.read_text())
    for path, digest in correction["provenance"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            parser.error(f"Changed correction input: {path}")
    source_manifest = args.correction.with_suffix(".parts") / "inputs.json"
    manifest = json.loads(source_manifest.read_text())
    for path, digest in manifest["provenance"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            parser.error(f"Changed numerical dependency: {path}")
    parent_path, refined_path = (Path(correction["options"][k]) for k in ("parent", "refined"))
    parent, geometry, before = read_steady(parent_path)
    refined, _, after = read_steady(refined_path)
    if (
        after["parent_steady_sha256"] != before["sha256"]
        or after["geometry"] != before["geometry"]
    ):
        parser.error("Parent and correction must share the same state and geometry.")
    with np.load(args.correction.with_suffix(".npz")) as saved:
        corrected = saved["lower_potential"]
    trial = {k.removeprefix("trial_"): v for k, v in refined.items() if k.startswith("trial_")}
    if corrected.shape != (int(trial["upper_interface_start"]),):
        parser.error("Corrected amplitudes do not match the saved potential space.")
    old_count = int(parent["trial_upper_interface_start"])
    source = dict(parent, steady=parent["steady"].copy())
    source["steady"][:old_count] = 0
    edges = np.arange(1, int(trial["lower_interface_intervals"])) / int(
        trial["lower_interface_intervals"]
    )
    knots = (edges, edges)
    longitude_width = np.pi / int(trial["lower_interface_longitude_degree"])
    field = igrf_snapshot()
    directory = args.output.with_suffix(".parts")
    directory.mkdir(exist_ok=True)
    paths = [
        args.correction,
        args.correction.with_suffix(".npz"),
        source_manifest,
        Path(__file__),
        Path(__file__).with_name("resolved_scale_checks.py"),
    ]
    provenance = dict(manifest["provenance"])
    provenance.update(correction["provenance"])
    provenance.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    signature = dict(
        provenance=provenance,
        longitudes=args.longitudes,
        half_widths=args.half_widths,
        rules=args.rules,
        longitude_width=longitude_width,
    )
    manifest_path = directory / "inputs.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != signature:
            parser.error("Saved loop fields belong to different inputs or numerical code.")
    else:
        manifest_path.write_text(json.dumps(signature, indent=2) + "\n")

    def calculate(job):
        vi, wi, leg, order, source_order = job
        longitude, half_width = args.longitudes[vi], args.half_widths[wi]
        name = f"v{vi}-w{wi}-leg{leg}-q{order}-s{source_order}.npz"
        path = directory / name
        started = perf_counter()
        table, tangent, dimensions = loop_quadrature(
            geometry, leg, longitude, half_width, longitude_width, knots, order=order
        )
        if path.exists():
            with np.load(path) as saved:
                for key, value in table.items():
                    np.testing.assert_array_equal(saved[key], value)
                np.testing.assert_array_equal(saved["tangent"], tangent)
                electric = saved["electric"]
        else:
            print("Preparing physical loop", name, "points", len(tangent), flush=True)
            current, source_E, components = boundary_values(
                source,
                geometry,
                field,
                table,
                lower=True,
                source_order=source_order,
                cap_m=int(parent["cap_longitude_degree"]),
            )
            potentials = []
            for h, amplitudes in ((parent, parent["steady"][:old_count]), (refined, corrected)):
                t = {k.removeprefix("trial_"): v for k, v in h.items() if k.startswith("trial_")}
                K = potential_boundary_modes(
                    t, geometry, table, t["projection"], lower=True, amplitudes=amplitudes[:, None]
                )
                potentials.append(
                    boundary_electric(field, table["points"], K, sheet_current=K)[1][..., 0]
                )
            electric = source_E[..., None] + np.stack(potentials, axis=-1)
            if not np.isfinite(electric).all():
                raise FloatingPointError(f"Nonfinite physical loop fields in {name}")
            pending = path.with_suffix(".pending.npz")
            np.savez_compressed(
                pending,
                **table,
                tangent=tangent,
                electric=electric,
                source_current=current,
                source_electric=source_E,
                source_components=components,
            )
            pending.replace(path)
        row = dict(
            longitude=longitude,
            leg=leg,
            apex_half_width=half_width,
            perimeter_order=order,
            source_order=source_order,
            points=len(tangent),
            **dimensions,
            **loop_balance(table["points"], tangent, electric),
            seconds=perf_counter() - started,
            field_file=str(path),
            field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        return row

    jobs = [
        (vi, wi, leg, order, source_order)
        for order, source_order in rules
        for vi in range(len(args.longitudes))
        for wi in range(len(args.half_widths))
        for leg in (0, 1)
    ]
    output = dict(
        scope=__doc__,
        full_model_accepted=False,
        coupled_solution=False,
        states=["parent", "consistent fixed-current correction"],
        rows=[],
        provenance=provenance,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(calculate, jobs):
            output["rows"].append(row)
            args.output.with_suffix(".progress.json").write_text(
                json.dumps(output, indent=2, allow_nan=False) + "\n"
            )
            print("Physical loop", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
